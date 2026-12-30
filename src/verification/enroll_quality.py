"""Quality of an enrollment recording: speech length, level, clipping, noise, one voice throughout.

Errors reject the recording, warnings only inform. Used by the API for every way of adding a
template and by src.eval.enroll_quality, which measures the thresholds (api.enroll_quality).
Nothing here enters a verification decision.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.data.audio import _vad_frames, speech_level_snr, speech_seconds
from src.verification.scoring import cosine_score

SPEECH_TOO_SHORT, TOO_QUIET, CLIPPING = "speech_too_short", "too_quiet", "clipping"
NOISY, MIXED_VOICES = "noisy", "mixed_voices"
# refused before any measurement: decoder error or too short a file, digital silence
UNDECODABLE, NO_SPEECH = "undecodable", "no_speech"
REASONS = (SPEECH_TOO_SHORT, TOO_QUIET, CLIPPING, NOISY, MIXED_VOICES, UNDECODABLE, NO_SPEECH)


@dataclass(frozen=True)
class Quality:
    metrics: dict[str, float | None]
    errors: tuple[str, ...]
    warnings: tuple[str, ...]


def signal_metrics(raw: np.ndarray, audio: np.ndarray, cfg: dict[str, Any]) -> dict[str, float | None]:
    """Metrics that need no model.

    `raw` is the decoded signal before any processing, (n,) or (n, channels); `audio` the mono,
    resampled, peak-normalized signal the embedder gets. Levels are dB re full scale of `raw`.
    """
    a, q = cfg["audio"], cfg["api"]["enroll_quality"]
    sr, eps = int(a["sample_rate"]), float(a["eps"])
    peak = float(np.max(np.abs(raw))) if raw.size else 0.0
    level, _, snr = speech_level_snr(audio, sr, a["vad"], eps, float(q["noise_percentile"]))
    peak_out = float(np.max(np.abs(audio))) if audio.size else 0.0
    known = peak > eps and np.isfinite(level)
    return {
        "speech_seconds": speech_seconds(audio, sr, a["vad"], eps),
        "speech_dbfs": float(level + 20.0 * np.log10(peak / peak_out)) if known else None,
        "snr_db": float(snr) if known else None,
        "clip_fraction": float(np.mean(np.abs(raw) >= float(q["clip_level"]))) if raw.size else 0.0,
    }


def speech_parts(audio: np.ndarray, cfg: dict[str, Any]) -> list[np.ndarray]:
    """Consecutive parts with equal amounts of VAD speech, at least segment_speech_seconds each."""
    a, q = cfg["audio"], cfg["api"]["enroll_quality"]
    sr = int(a["sample_rate"])
    kept, frame, hop = _vad_frames(audio, sr, a["vad"], float(a["eps"]))
    on = np.flatnonzero(kept)
    total = speech_seconds(audio, sr, a["vad"], float(a["eps"]))
    n = min(int(total // float(q["segment_speech_seconds"])), int(q["max_segments"]))
    if n < 2:
        return []
    return [audio[c[0] * hop:c[-1] * hop + frame] for c in np.array_split(on, n)]


def voice_consistency(parts: list[np.ndarray], embed: Callable[[np.ndarray], np.ndarray]
                      ) -> float | None:
    """Lowest cosine between one part and the mean embedding of the others; None for < 2 parts."""
    if len(parts) < 2:
        return None
    e = [embed(p) for p in parts]
    e = [x / np.linalg.norm(x) for x in e]
    return min(cosine_score(np.mean([y for j, y in enumerate(e) if j != i], axis=0), x)
               for i, x in enumerate(e))


def _failed(m: dict[str, float | None], limits: dict[str, Any]) -> list[str]:
    def below(key: str, limit: str) -> bool:
        return m[key] is not None and m[key] < float(limits[limit])

    out = []
    if below("speech_dbfs", "min_speech_dbfs"):
        out.append(TOO_QUIET)
    if m["clip_fraction"] > float(limits["max_clip_fraction"]):
        out.append(CLIPPING)
    if below("snr_db", "min_snr_db"):
        out.append(NOISY)
    if below("consistency", "min_consistency"):
        out.append(MIXED_VOICES)
    return out


def judge(m: dict[str, float | None], cfg: dict[str, Any]) -> Quality:
    """Errors and warnings of measured metrics (a reason is never both)."""
    q = cfg["api"]["enroll_quality"]
    errors = _failed(m, q["error"])
    if m["speech_seconds"] < float(cfg["api"]["min_enroll_speech_seconds"]):
        errors.insert(0, SPEECH_TOO_SHORT)
    return Quality(m, tuple(errors),
                   tuple(r for r in _failed(m, q["warning"]) if r not in errors))


def assess(raw: np.ndarray, audio: np.ndarray, embed: Callable[[np.ndarray], np.ndarray],
           cfg: dict[str, Any]) -> Quality:
    """Full check; the voice comparison is skipped if the signal is already rejected."""
    m = {**signal_metrics(raw, audio, cfg), "consistency": None}
    if judge(m, cfg).errors:
        return judge(m, cfg)
    m["consistency"] = voice_consistency(speech_parts(audio, cfg), embed)
    return judge(m, cfg)
