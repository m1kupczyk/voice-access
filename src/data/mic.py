"""Microphone capture that shows the cue only once samples really arrive, and a clip edge check.

Opening the input device takes time, most of all at the first use. The stream is therefore opened
before the countdown, its sound is thrown away, and the clip starts at the cue. The same stream can
play a signal, so replays through the default output start when the microphone already records.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from typing import Any, Self

import numpy as np

# Sound captured before the cue but delivered after it is cut using the clock of the driver. A
# larger lag than this is a wrong clock, not a real delay: then nothing is cut.
MAX_INPUT_LAG_SECONDS = 0.5


class MicrophoneError(RuntimeError):
    """The input device cannot be opened or stops delivering samples."""


class Microphone:
    """Mono float32 input stream of the system device, with optional playback in the same stream.

    `begin` marks the start of the clip (and of the playback); earlier sound is never kept.
    """

    def __init__(self, sample_rate: int, timeout: float, play: np.ndarray | None = None) -> None:
        import sounddevice as sd  # imported lazily: not needed for tests

        self._sr, self._timeout, self._play = int(sample_rate), float(timeout), play
        self._news = threading.Condition()
        self._blocks: list[np.ndarray] = []
        self._kept = self._cut = self._played = self._calls = 0
        self._signal = self._recording = self._overflow = False
        self._cue_time = 0.0
        self._sd_error = sd.PortAudioError
        kw = {"samplerate": self._sr, "channels": 1, "dtype": "float32"}
        self.opened_at = time.perf_counter()
        self.first_block_s: float | None = None    # from opening to the first samples
        try:
            self._stream = (sd.InputStream(callback=self._on_input, **kw) if play is None
                            else sd.Stream(callback=self._on_duplex, **kw))
        except self._sd_error as e:
            raise MicrophoneError(f"cannot open the microphone: {e}") from e

    def __enter__(self) -> Self:
        try:
            self._stream.start()
        except self._sd_error as e:
            self._stream.close()
            raise MicrophoneError(f"cannot start the microphone: {e}") from e
        return self

    def __exit__(self, *exc: object) -> None:
        self._stream.abort()
        self._stream.close()

    def _on_input(self, indata: np.ndarray, frames: int, t: Any, status: Any) -> None:
        self._store(indata[:, 0], t, status)

    def _on_duplex(self, indata: np.ndarray, outdata: np.ndarray, frames: int, t: Any,
                   status: Any) -> None:
        outdata.fill(0)
        if self._recording and self._play is not None:
            part = self._play[self._played:self._played + frames]
            outdata[:len(part), 0] = part
            self._played += len(part)
        self._store(indata[:, 0], t, status)

    def _store(self, x: np.ndarray, t: Any, status: Any) -> None:
        with self._news:
            if self.first_block_s is None:
                self.first_block_s = time.perf_counter() - self.opened_at
            self._calls += 1
            self._signal = self._signal or bool(np.any(x))
            if self._recording:
                self._overflow = self._overflow or bool(status and status.input_overflow)
                if self._kept == 0:
                    x = x[self._before_cue(len(x), t.inputBufferAdcTime):]
                self._blocks.append(x.copy())
                self._kept += len(x)
            self._news.notify_all()

    def _before_cue(self, n: int, captured_at: float) -> int:
        """How many samples at the start of a block of `n` were captured before the cue."""
        lag, limit = self._cue_time - captured_at, int(MAX_INPUT_LAG_SECONDS * self._sr)
        if not 0 < lag <= MAX_INPUT_LAG_SECONDS:
            return 0
        cut = min(n, int(lag * self._sr), limit - self._cut)
        self._cut += cut
        return cut

    def wait_ready(self) -> None:
        """Return once the microphone delivers sound; raise MicrophoneError if nothing arrives.

        A muted input (or one without the system permission) sends zeros: that is only reported.
        """
        with self._news:
            if self._news.wait_for(lambda: self._signal, self._timeout):
                return
            if self._calls == 0:
                raise MicrophoneError(f"no samples from the microphone for {self._timeout:g} s; "
                                      "check the input device and the microphone permission")
        print("  WARNING: the microphone sends only zeros (muted, or no microphone permission?)")

    def begin(self) -> None:
        """Start the clip now."""
        with self._news:
            self._cue_time = self._stream.time
            self._recording = True

    def read(self, frames: int) -> np.ndarray:
        """The first `frames` samples after `begin`; raise MicrophoneError if the input stops."""
        with self._news:
            while self._kept < frames:
                before = self._calls
                if not self._news.wait_for(lambda n=before: self._calls > n, self._timeout):
                    raise MicrophoneError(f"the microphone stopped: no samples for "
                                          f"{self._timeout:g} s")
            if self._overflow:
                print("  WARNING: the computer was too slow and lost some samples of this clip")
            return np.concatenate(self._blocks)[:frames]


def record_clip(seconds: float, sample_rate: int, timeout: float, cue: str = "SPEAK",
                countdown: int = 0, play: np.ndarray | None = None,
                on_ready: Callable[[Microphone], None] | None = None) -> np.ndarray:
    """Record `seconds` of mono audio from the default input device, starting at `cue`.

    `play` is sent to the default output from the cue on; the clip is then as long as `play`, not
    `seconds`. `on_ready` gets the opened microphone
    just before the cue (used by the microphone test).
    """
    with Microphone(sample_rate, timeout, play) as mic:
        for i in range(countdown, 0, -1):
            print(f"  {i}...", end=" ", flush=True)
            time.sleep(1)
        mic.wait_ready()
        if on_ready is not None:
            on_ready(mic)
        mic.begin()
        print(cue, flush=True)
        return mic.read(int(seconds * sample_rate) if play is None else len(play))


def loud_runs(wav: np.ndarray, sample_rate: int, cfg: Mapping[str, Any]) -> list[tuple[float, float]]:
    """(start, end) in seconds of every stretch that is loud for at least `min_loud_ms`.

    Loud: RMS above both the noise floor + `above_noise_db` and the loudest frame -
    `below_peak_db`. Shorter stretches (a click at the start of a stream) are left out. The noise
    floor needs some quiet: a clip that is loud from beginning to end has no loud stretch.
    """
    n = int(sample_rate * cfg["frame_ms"] / 1000)
    x = np.asarray(wav, dtype=np.float64)[: len(wav) // n * n].reshape(-1, n)
    if len(x) == 0 or not np.any(x):
        return []
    db = 20 * np.log10(np.sqrt((x**2).mean(axis=1)) + 1e-10)
    limit = max(np.percentile(db, cfg["noise_percentile"]) + cfg["above_noise_db"],
                db.max() - cfg["below_peak_db"])
    edges = np.flatnonzero(np.diff(np.concatenate([[0], db > limit, [0]]).astype(int)))
    need = cfg["min_loud_ms"] / cfg["frame_ms"]
    return [(a * n / sample_rate, b * n / sample_rate)
            for a, b in zip(edges[::2], edges[1::2], strict=True) if b - a >= need]


def edge_warnings(wav: np.ndarray, sample_rate: int, cfg: Mapping[str, Any],
                  end: bool = True) -> list[str]:
    """Messages if the clip is loud at its start or end. Loudness only; nothing is rejected.

    `end=False` for free speech, which normally lasts until the recording stops.
    """
    runs, margin = loud_runs(wav, sample_rate, cfg), float(cfg["window_seconds"])
    out = []
    if runs and runs[0][0] < margin:
        out.append(f"sound from {runs[0][0]:.2f} s on: the START may be cut off")
    if end and runs and runs[-1][1] > len(wav) / sample_rate - margin:
        out.append("sound until the end of the clip: the END may be cut off")
    return out
