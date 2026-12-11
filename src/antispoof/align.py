"""Source alignment of replay clips (offline confound control for stage 5).

A replay clip is a bona fide source clip played back and re-recorded, with extra silence,
key clicks or rumble around it. Cross-correlating the replay with its source locates the
played content; the replay is then cut at the source clip's VAD speech span: mode `speech`
keeps the span (bona fide and replay cover the same speech and nothing outside it), mode
`nonspeech` keeps only what lies outside it (silences, clicks, rumble). Needs the source
clip, so it is an offline control only (the API never sees the source).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import fftconvolve

from src.data.audio import highpass, peak_normalize, vad_bounds


def waveform_lag(replay: np.ndarray, source: np.ndarray) -> int:
    """Lag (samples) of `source` inside `replay` at the cross-correlation peak (|xcorr| max).

    Positive lag: source sample 0 is at replay sample `lag`.
    """
    cc = fftconvolve(replay.astype(np.float64), source[::-1].astype(np.float64), mode="full")
    return int(np.argmax(np.abs(cc))) - (source.size - 1)


def _envelope(x: np.ndarray, sr: int, vad_cfg: dict[str, Any], eps: float) -> np.ndarray:
    """Frame log-energy (audio.vad framing), floored at max + threshold_db, z-normalized."""
    frame, hop = int(sr * vad_cfg["frame_ms"] / 1000), int(sr * vad_cfg["hop_ms"] / 1000)
    if x.size < frame:
        return np.zeros(0)
    n = 1 + (x.size - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    db = 10.0 * np.log10(np.mean(x[idx].astype(np.float64) ** 2, axis=1) + eps)
    db = np.maximum(db, db.max() + float(vad_cfg["threshold_db"]))
    return (db - db.mean()) / max(float(db.std()), eps)


def envelope_lag(replay: np.ndarray, source: np.ndarray, sr: int, vad_cfg: dict[str, Any],
                 eps: float) -> int:
    """Independent lag estimate (samples, hop resolution) from energy-envelope correlation."""
    er, es = _envelope(replay, sr, vad_cfg, eps), _envelope(source, sr, vad_cfg, eps)
    if er.size == 0 or es.size == 0:
        raise ValueError("envelope_lag: clip shorter than one VAD frame")
    hop = int(sr * vad_cfg["hop_ms"] / 1000)
    return (int(np.argmax(np.correlate(er, es, mode="full"))) - (es.size - 1)) * hop


ALIGN_MODES = ("none", "speech", "nonspeech")


def _cut(x: np.ndarray, c0: int, c1: int, mode: str, cfg: dict[str, Any]) -> np.ndarray:
    """speech: x[c0:c1], re-peak-normalized like the loader (audio.normalize), so a click
    outside the span no longer sets the level. nonspeech: x outside [c0, c1), concatenated,
    level as loaded (normalizing near-silence would only amplify it)."""
    a = cfg["audio"]
    if mode == "nonspeech":
        return np.concatenate([x[:c0], x[c1:]])
    crop = x[c0:c1]
    return peak_normalize(crop, float(a["peak_target"]), float(a["eps"])) if a["normalize"] else crop


def aligned_crop(
    replay: np.ndarray, source: np.ndarray, cfg: dict[str, Any], mode: str = "speech"
) -> tuple[np.ndarray, dict[str, float]]:
    """Cut `replay` at the VAD speech span of `source`, located by cross-correlation.

    mode speech keeps the span, nonspeech everything outside it (see `_cut`). Both signals
    are high-passed (antispoof.replay.align) before correlation so that low-frequency rumble
    cannot drive the peak. Returns (audio, info) with lag and the envelope cross-check in
    seconds and the part of the source span missing from the replay (`clamped_s`).
    """
    if mode not in ALIGN_MODES[1:]:
        raise ValueError(f"aligned_crop: mode must be one of {ALIGN_MODES[1:]}")
    a, al = cfg["audio"], cfg["antispoof"]["replay"]["align"]
    sr, eps = int(a["sample_rate"]), float(a["eps"])
    span = vad_bounds(source, sr, a["vad"], eps)
    if span is None:
        raise ValueError("aligned_crop: source clip has no speech")
    hp_r = highpass(replay, sr, float(al["highpass_hz"]), int(al["highpass_order"]))
    hp_s = highpass(source, sr, float(al["highpass_hz"]), int(al["highpass_order"]))
    lag = waveform_lag(hp_r, hp_s)
    lag_env = envelope_lag(hp_r, hp_s, sr, a["vad"], eps)
    b0, b1 = span[0] + lag, span[1] + lag
    c0, c1 = max(0, b0), min(replay.size, b1)
    if c1 <= c0:
        raise ValueError("aligned_crop: source speech span lies outside the replay clip")
    out = _cut(replay, c0, c1, mode, cfg)
    info = {"lag_s": lag / sr, "envelope_lag_s": lag_env / sr,
            "lag_disagreement_s": abs(lag - lag_env) / sr,
            "clamped_s": ((c0 - b0) + (b1 - c1)) / sr, "out_s": out.size / sr}
    return out, info


def bonafide_crop(source: np.ndarray, cfg: dict[str, Any], mode: str = "speech") -> np.ndarray:
    """Bona fide counterpart of `aligned_crop`: cut at the clip's own VAD span."""
    if mode not in ALIGN_MODES[1:]:
        raise ValueError(f"bonafide_crop: mode must be one of {ALIGN_MODES[1:]}")
    a = cfg["audio"]
    span = vad_bounds(source, int(a["sample_rate"]), a["vad"], float(a["eps"]))
    if span is None:
        raise ValueError("bonafide_crop: clip has no speech")
    return _cut(source, span[0], span[1], mode, cfg)
