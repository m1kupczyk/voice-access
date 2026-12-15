"""Audio loading: read, mono, resample, peak-normalize, energy-based VAD trim."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt


def to_mono(wav: np.ndarray) -> np.ndarray:
    """Average channels. Accepts (n,) or (n, channels); returns (n,)."""
    if wav.ndim == 1:
        return wav
    return wav.mean(axis=1)


def resample(wav: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Polyphase resampling of a 1-D signal from sr_in to sr_out."""
    if sr_in == sr_out:
        return wav
    ratio = Fraction(sr_out, sr_in)
    return resample_poly(wav, ratio.numerator, ratio.denominator).astype(np.float32)


def peak_normalize(wav: np.ndarray, peak: float, eps: float) -> np.ndarray:
    """Scale so that max |x| equals `peak`. Silent input is returned unchanged."""
    m = float(np.max(np.abs(wav))) if wav.size else 0.0
    if m < eps:
        return wav
    return (wav * (peak / m)).astype(np.float32)


def _vad_frames(
    wav: np.ndarray, sr: int, vad_cfg: dict[str, Any], eps: float
) -> tuple[np.ndarray, int, int]:
    """Per-frame speech flags (kept runs only), frame length and hop in samples.

    A frame is speech if its energy is within `threshold_db` of the loudest frame and it lies
    in a speech run of at least `min_speech_ms`. Returns an empty flag array if the input is
    shorter than one frame or digital silence.
    """
    frame = int(sr * vad_cfg["frame_ms"] / 1000)
    hop = int(sr * vad_cfg["hop_ms"] / 1000)
    if wav.size < frame:
        return np.zeros(0, dtype=bool), frame, hop
    n_frames = 1 + (wav.size - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n_frames)[:, None]
    energy = np.mean(wav[idx].astype(np.float64) ** 2, axis=1)
    if energy.max() < eps:  # digital silence
        return np.zeros(n_frames, dtype=bool), frame, hop
    db = 10.0 * np.log10(energy + eps)
    is_speech = db >= db.max() + vad_cfg["threshold_db"]

    # Find runs of speech frames and keep those long enough.
    edges = np.diff(np.concatenate(([0], is_speech.astype(np.int8), [0])))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]  # ends exclusive
    min_frames = max(1, int(round(vad_cfg["min_speech_ms"] / vad_cfg["hop_ms"])))  # noqa: RUF046 - int() kept for numpy scalars
    kept = np.zeros(n_frames, dtype=bool)
    for a, b in zip(starts, ends):
        if b - a >= min_frames:
            kept[a:b] = True
    return kept, frame, hop


def vad_bounds(
    wav: np.ndarray, sr: int, vad_cfg: dict[str, Any], eps: float = 1e-8
) -> tuple[int, int] | None:
    """Sample range [begin, end) kept by `vad_trim`, or None if no speech is found."""
    kept, frame, hop = _vad_frames(wav, sr, vad_cfg, eps)
    if not kept.any():
        return None
    on = np.flatnonzero(kept)
    first, last = on[0], on[-1] + 1
    pad = int(sr * vad_cfg["pad_ms"] / 1000)
    return max(0, first * hop - pad), min(wav.size, (last - 1) * hop + frame + pad)


def vad_trim(wav: np.ndarray, sr: int, vad_cfg: dict[str, Any], eps: float = 1e-8) -> np.ndarray:
    """Trim leading/trailing silence with a frame-energy VAD.

    A frame is speech if its energy is within `threshold_db` of the loudest
    frame. Speech runs shorter than `min_speech_ms` are dropped; the signal is
    cut from the first to the last remaining run, padded by `pad_ms`.
    Returns an empty array if no speech is found.
    """
    b = vad_bounds(wav, sr, vad_cfg, eps)
    return wav[:0] if b is None else wav[b[0]:b[1]]


def speech_seconds(wav: np.ndarray, sr: int, vad_cfg: dict[str, Any], eps: float = 1e-8) -> float:
    """Seconds covered by the VAD speech frames (kept runs, frames merged, no padding).

    Unlike the `vad_trim` span, pauses between speech runs do not count. 0.0 for silence.
    """
    kept, frame, hop = _vad_frames(wav, sr, vad_cfg, eps)
    on = np.flatnonzero(kept)
    if on.size == 0:
        return 0.0
    covered = np.zeros(wav.size, dtype=bool)
    for i in on:
        covered[i * hop:i * hop + frame] = True
    return float(covered.sum()) / sr


def speech_level_snr(
    wav: np.ndarray, sr: int, vad_cfg: dict[str, Any], eps: float, noise_percentile: float
) -> tuple[float, float, float]:
    """Speech level, noise floor and SNR (all dB re full scale power) of a waveform.

    Frames follow `vad_cfg`. Speech level = mean power of the VAD speech frames; noise floor =
    `noise_percentile`-th percentile of frame energies (pauses, leading/trailing silence);
    SNR = speech level - noise floor. NaNs if the input has no speech frame.
    """
    kept, frame, hop = _vad_frames(wav, sr, vad_cfg, eps)
    if not kept.any():
        return float("nan"), float("nan"), float("nan")
    idx = np.arange(frame)[None, :] + hop * np.arange(kept.size)[:, None]
    energy = np.mean(wav[idx].astype(np.float64) ** 2, axis=1)
    speech = 10.0 * np.log10(energy[kept].mean() + eps)
    floor = float(np.percentile(10.0 * np.log10(energy + eps), noise_percentile))
    return float(speech), floor, float(speech - floor)


def highpass(wav: np.ndarray, sr: int, cutoff_hz: float, order: int) -> np.ndarray:
    """Zero-phase Butterworth high-pass (sosfiltfilt); returns float32."""
    if not 0.0 < cutoff_hz < sr / 2:
        raise ValueError("highpass: need 0 < cutoff_hz < sample_rate / 2")
    sos = butter(int(order), cutoff_hz, btype="highpass", fs=sr, output="sos")
    if wav.size <= 3 * (2 * sos.shape[0] + 1):  # sosfiltfilt default padlen
        return wav.astype(np.float32)
    return sosfiltfilt(sos, wav.astype(np.float64)).astype(np.float32)


def load_audio(path: str | Path, cfg: dict[str, Any], vad: bool | None = None) -> np.ndarray:
    """Load an audio file as float32 mono at cfg['audio']['sample_rate'].

    Steps follow the config: mono, resample, peak normalization, VAD trim.
    `vad` overrides cfg['audio']['vad']['enabled'] when given.
    """
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return process_audio(wav, sr, cfg, vad=vad)


def process_audio(
    wav: np.ndarray, sr: int, cfg: dict[str, Any], vad: bool | None = None
) -> np.ndarray:
    """Apply the loader pipeline to an in-memory array (n,) or (n, channels)."""
    a = cfg["audio"]
    if a["mono"]:
        wav = to_mono(wav)
    wav = resample(wav.astype(np.float32), sr, int(a["sample_rate"]))
    if a["normalize"]:
        wav = peak_normalize(wav, a["peak_target"], a["eps"])
    use_vad = a["vad"]["enabled"] if vad is None else vad
    if use_vad:
        wav = vad_trim(wav, int(a["sample_rate"]), a["vad"], a["eps"])
    return wav
