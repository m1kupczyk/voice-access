"""LFCC (linear-frequency cepstral coefficients) + delta + delta-delta for replay detection.

Pipeline: pre-emphasis -> power STFT -> linearly spaced triangular filterbank -> log ->
DCT-II (orthonormal) -> first n_lfcc coefficients (optionally without c0) -> optional deltas
-> optional CMVN.
"""

from __future__ import annotations

from typing import Any

import librosa
import numpy as np
from scipy.fft import dct

from src.features.mfcc import cmvn


def feature_dim(cfg: dict[str, Any]) -> int:
    """Dimension of the feature vector produced by `extract_lfcc`."""
    c = cfg["features"]["lfcc"]
    n_static = int(c["n_lfcc"]) - (1 if c.get("drop_c0", False) else 0)
    return n_static * (3 if c["deltas"] else 1)


def linear_filterbank(
    sr: int, n_fft: int, n_filters: int, fmin: float, fmax: float
) -> np.ndarray:
    """Triangular filters with centres equally spaced in Hz; shape (n_filters, n_fft // 2 + 1)."""
    if not 0.0 <= fmin < fmax <= sr / 2:
        raise ValueError("lfcc: need 0 <= fmin_hz < fmax_hz <= sample_rate / 2")
    freqs = np.linspace(0.0, sr / 2, n_fft // 2 + 1)
    edges = np.linspace(fmin, fmax, n_filters + 2)
    lo, centre, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    up = (freqs[None, :] - lo) / (centre - lo)
    down = (hi - freqs[None, :]) / (hi - centre)
    return np.maximum(0.0, np.minimum(up, down))


def extract_lfcc(wav: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Compute LFCC features of a mono waveform at the configured sample rate.

    Returns float32 array (n_frames, feature_dim). Input shorter than n_fft gives (0, dim).
    """
    sr = int(cfg["audio"]["sample_rate"])
    c = cfg["features"]["lfcc"]
    dim = feature_dim(cfg)
    n_fft = int(c["n_fft"])
    win = int(sr * c["frame_ms"] / 1000)
    hop = int(sr * c["hop_ms"] / 1000)
    n_lfcc, n_filters = int(c["n_lfcc"]), int(c["n_filters"])
    drop_c0 = bool(c.get("drop_c0", False))  # absent in models saved before the key existed
    if win > n_fft or n_lfcc > n_filters:
        raise ValueError("lfcc: need frame length <= n_fft and n_lfcc <= n_filters")
    if drop_c0 and n_lfcc < 2:
        raise ValueError("lfcc: drop_c0 needs n_lfcc >= 2")
    if wav.size < n_fft:
        return np.zeros((0, dim), dtype=np.float32)
    x = wav.astype(np.float64)
    pe = float(c["pre_emphasis"])
    if pe > 0:
        x = np.append(x[0], x[1:] - pe * x[:-1])
    power = np.abs(librosa.stft(x, n_fft=n_fft, hop_length=hop, win_length=win,
                                window=c["window"])) ** 2
    fmax = float(c["fmax_hz"]) if c["fmax_hz"] is not None else sr / 2
    fb = linear_filterbank(sr, n_fft, n_filters, float(c["fmin_hz"]), fmax)
    log_e = np.log(fb @ power + float(c["log_floor"]))
    lfcc = dct(log_e, type=2, axis=0, norm="ortho")[int(drop_c0):n_lfcc]
    if c["deltas"]:
        w = int(c["delta_width"])
        d1 = librosa.feature.delta(lfcc, width=w, order=1, mode="nearest")
        d2 = librosa.feature.delta(lfcc, width=w, order=2, mode="nearest")
        lfcc = np.concatenate([lfcc, d1, d2], axis=0)
    feats = cmvn(lfcc.T, bool(c["cmvn_mean"]), bool(c["cmvn_var"]), float(cfg["audio"]["eps"]))
    return feats.astype(np.float32)
