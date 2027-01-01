"""Does a fresh replay contain the whole speech of its source clip? Sound patterns only.

Loudness per frequency band and frame of the replay is compared with the source clips of the same
session and condition. The operator gets a warning if another clip fits better, if none fits
clearly, or if the start or end of the speech is missing. The speaker model, the recogniser and
the replay detector are never used, no number is shown, and nothing is rejected.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
from scipy.signal import fftconvolve

EPS = 1e-12
OUTSIDE_DB = -200.0      # stands for source speech that lies outside the recording


@dataclass
class _Source:
    bands: np.ndarray    # dB, frames x bands
    start: int           # speech, in frames
    end: int


class ReplayCheck:
    """Source clips of one session and condition, ready to be compared with their replays."""

    def __init__(self, sources: Mapping[str, np.ndarray], sample_rate: int,
                 cfg: Mapping[str, Any]) -> None:
        self._sr, self._cfg = int(sample_rate), cfg
        self._hop = int(sample_rate * cfg["hop_ms"] / 1000)
        self._win = int(sample_rate * cfg["frame_ms"] / 1000)
        edges = np.geomspace(*cfg["band_range_hz"], int(cfg["n_bands"]) + 1)
        freq = np.fft.rfftfreq(self._win, 1 / self._sr)
        self._filters = np.array([(freq >= a) & (freq < b)
                                  for a, b in pairwise(edges)], dtype=float)
        self._sources = {}
        for name, wav in sources.items():
            if (span := self._speech(wav)) is not None:
                self._sources[name] = _Source(self._bands(wav), *span)

    def warnings(self, wav: np.ndarray, name: str) -> list[str]:
        """Messages about the replay `wav` of the source clip `name`; empty if it looks complete."""
        if name not in self._sources:
            return [f"no clear speech in the source {name}, nothing to compare: listen to the clip"]
        bands = self._bands(wav)
        fits = {k: self._match(bands, s) for k, s in self._sources.items()}
        best = max(fits, key=lambda k: fits[k][0])
        if fits[best][0] < self._cfg["min_match"]:
            return [f"this does not clearly match {name} or any other clip of the session"]
        if best != name:
            return [f"this sounds like {best}, not {name}: WRONG CLIP?"]
        limit = self._cfg["max_missing_seconds"]
        return [f"the {edge} of the speech in {name} is missing"
                for edge, lost in zip(("START", "END"), self._missing(bands, self._sources[name],
                                                                      fits[name][1]), strict=True)
                if lost >= limit]

    def _frames(self, wav: np.ndarray, size: int) -> np.ndarray:
        """Overlapping frames centred on multiples of the hop."""
        x = np.pad(np.asarray(wav, dtype=np.float64), size // 2)
        return np.lib.stride_tricks.sliding_window_view(x, size)[:: self._hop]

    def _bands(self, wav: np.ndarray) -> np.ndarray:
        spec = np.abs(np.fft.rfft(self._frames(wav, self._win) * np.hanning(self._win), axis=1))
        return 10 * np.log10(spec**2 @ self._filters.T + EPS)

    def _speech(self, wav: np.ndarray) -> tuple[int, int] | None:
        """First and last frame of the speech: voiced sound and the loud sound close to it.

        A knock or a click is loud but not voiced, so one after the digits is not their end.
        """
        c = self._cfg["speech"]
        low, high = (int(self._sr / f) for f in reversed(c["pitch_hz"]))
        frames = self._frames(wav, 2 * high)
        frames = frames - frames.mean(axis=1, keepdims=True)
        size = frames.shape[1]
        corr = np.fft.irfft(np.abs(np.fft.rfft(frames, 2 * size, axis=1)) ** 2, axis=1)
        db = 10 * np.log10(corr[:, 0] / size + EPS)
        periodic = (corr[:, low:high] / (1 - np.arange(low, high) / size)).max(axis=1)
        loud = db > max(np.percentile(db, self._cfg["noise_percentile"]) + c["above_noise_db"],
                        db.max() - c["below_peak_db"])
        voiced = loud & (periodic > c["min_periodicity"] * corr[:, 0])
        edges = np.flatnonzero(np.diff(np.concatenate([[0], voiced, [0]]).astype(int)))
        runs = [(a, b) for a, b in zip(edges[::2], edges[1::2], strict=True)
                if (b - a) * self._cfg["hop_ms"] >= c["min_voiced_ms"]]
        if not runs:
            return None
        gap, at = int(c["max_gap_ms"] / self._cfg["hop_ms"]), np.flatnonzero(loud)
        start, end = runs[0][0], runs[-1][1]
        while len(near := at[(at < start) & (at >= start - gap)]):
            start = near[0]
        while len(near := at[(at >= end) & (at < end + gap)]):
            end = near[-1] + 1
        return int(start), int(end)

    def _noise(self, bands: np.ndarray) -> np.ndarray:
        return np.percentile(bands, self._cfg["noise_percentile"], axis=0)

    def _match(self, replay: np.ndarray, source: _Source) -> tuple[float, int]:
        """Highest correlation of the source speech with the replay, and where the speech starts."""
        def active(b: np.ndarray) -> np.ndarray:
            return np.maximum(b - self._noise(b) - self._cfg["active_db"], 0)

        s = active(source.bands)[source.start:source.end]
        s, n = s - s.mean(axis=0), len(s)
        r = np.pad(active(replay), ((n // 2, n // 2), (0, 0)))      # speech may hang over the edges
        if len(r) < n:
            return 0.0, 0
        cross = fftconvolve(r, s[::-1], mode="valid", axes=0).sum(axis=1)
        sums, squares = (np.concatenate([np.zeros((1, r.shape[1])), np.cumsum(x, axis=0)])
                         for x in (r, r**2))
        power = ((squares[n:] - squares[:-n]) - (sums[n:] - sums[:-n]) ** 2 / n).sum(axis=1)
        own = (s**2).sum()
        score = np.where(power > self._cfg["min_power_ratio"] * own,
                         cross / np.sqrt(np.maximum(power, EPS) * own + EPS), 0.0)
        k = int(score.argmax())
        return float(score[k]), k - n // 2

    def _missing(self, replay: np.ndarray, source: _Source, lag: int) -> tuple[float, float]:
        """Seconds of audible source speech that the replay lacks at its start and at its end."""
        c = self._cfg
        s = source.bands[source.start:source.end]
        at = np.arange(len(s)) + lag
        inside = (at >= 0) & (at < len(replay))
        r = np.full_like(s, OUTSIDE_DB)
        r[inside] = replay[at[inside]]
        noise = self._noise(replay)
        clear = s > self._noise(source.bands) + c["audible_db"]
        heard = clear & (r > noise + c["active_db"])
        # typical level change of every band between source and replay; unknown bands are left out
        change = np.array([np.median((r - s)[h, b]) if (h := heard[:, b]).sum() >= c["min_heard_frames"]
                           else -np.inf for b in range(s.shape[1])])
        expected = s + change
        audible = clear & (expected > noise + c["audible_db"])
        n_audible = audible.sum(axis=1)
        need = int(c["min_present_ms"] / c["hop_ms"])

        def missing(edge: str) -> float:
            lost = (audible & (r < expected - c["missing_db"][edge])).sum(axis=1)
            x = (lost >= c["missing_band_share"] * n_audible)[n_audible >= c["min_bands"]]
            x = x if edge == "start" else x[::-1]
            k = next((i for i in range(len(x)) if not x[i:i + need].any()), len(x))
            return float(x[:k].sum() * c["hop_ms"] / 1000)

        return missing("start"), missing("end")
