"""Microphone capture that shows the cue only once samples really arrive, and a clip edge check.

Opening the input device takes time, most of all at the first use. The stream is therefore opened
before the countdown, its sound is thrown away, and the clip starts at the cue. For replays through
the default output a second stream sends silence until the cue and the signal from then on.

How a stream ends matters on macOS: stopping it from another thread can deadlock with the audio
thread (each holds the lock the other one needs). A stream here is never stopped or aborted from
outside. Its own callback ends it (`CallbackStop`), and it is closed after `finished_callback`.
Input and output are two streams for the same reason: PortAudio ends a combined one from the thread
of one device, which stops the other device from outside. Every call that can block runs in a
helper thread with a time limit, so a stuck driver blocks neither the program nor Ctrl+C.
"""

from __future__ import annotations

import atexit
import os
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Self

import numpy as np

# Sound captured before the cue but delivered after it is cut using the clock of the driver. A
# larger lag than this is a wrong clock, not a real delay: then nothing is cut.
MAX_INPUT_LAG_SECONDS = 0.5
SIGNAL_CHECK_SECONDS = 0.1      # Ctrl+C is noticed at least this often while waiting for the driver

_stuck: list[str] = []      # what the driver never finished; no stream is opened after that


class MicrophoneError(RuntimeError):
    """The audio device cannot be opened, stops delivering samples or is stuck."""


def stuck() -> str:
    """What the driver did not finish in time in this process, or an empty string."""
    return _stuck[0] if _stuck else ""


def _quit_now() -> None:
    """End the process without the clean-up of the audio library, which would block again."""
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)


def _give_up(what: str) -> None:
    if not _stuck:
        atexit.register(_quit_now)      # runs before the exit handler of sounddevice
    _stuck.append(what)


def _await(done: threading.Event, timeout: float, what: str) -> None:
    """Wait for `done`; MicrophoneError after `timeout`. Ctrl+C works while waiting.

    Something left unfinished (too slow, or Ctrl+C) marks the driver as stuck.
    """
    end = time.perf_counter() + timeout
    try:
        # short waits: a signal that another thread receives does not wake a long one
        while not done.is_set() and (left := end - time.perf_counter()) > 0:
            done.wait(min(left, SIGNAL_CHECK_SECONDS))
    finally:
        if not done.is_set():
            _give_up(what)
    if not done.is_set():
        raise MicrophoneError(f"{what} took longer than {timeout:.1f} s")


def _in_time(call: Callable[[], Any], timeout: float, what: str) -> Any:
    """Result of `call`, run in a helper thread and waited for with `_await`."""
    result: list[Any] = []
    error: list[Exception] = []
    done = threading.Event()

    def run() -> None:
        try:
            result.append(call())
        except Exception as e:  # noqa: BLE001 - raised again in the calling thread
            error.append(e)
        finally:
            done.set()

    threading.Thread(target=run, daemon=True).start()
    _await(done, timeout, what)
    if error:
        raise error[0]
    return result[0]


@dataclass
class _OpenStream:
    name: str
    stream: Any
    finished: threading.Event
    started: bool = False


class Microphone:
    """Mono float32 input stream of the system device, with optional playback to the default output.

    `begin` marks the start of the clip (and of the playback); earlier sound is never kept.
    `timeout` limits every single step, `limit` all of them together.
    """

    def __init__(self, sample_rate: int, timeout: float, play: np.ndarray | None = None,
                 limit: float | None = None) -> None:
        import sounddevice as sd  # imported lazily: not needed for tests

        self._sd, self._sr, self._timeout, self._play = sd, int(sample_rate), float(timeout), play
        self._news = threading.Condition()
        self._blocks: list[np.ndarray] = []
        self._wanted = self._kept = self._cut = self._played = self._calls = 0
        self._signal = self._recording = self._overflow = self._ending = False
        self._speaker_ready = play is None
        self._cue_time = 0.0
        self._streams: list[_OpenStream] = []
        self.opened_at = time.perf_counter()
        self._deadline = float("inf") if limit is None else self.opened_at + limit
        self.first_block_s: float | None = None    # from opening to the first samples
        self.close_s: float | None = None          # from the end of the clip to the closed device

    def _left(self) -> float:
        return max(0.0, min(self._timeout, self._deadline - time.perf_counter()))

    def _open(self, name: str, kind: Callable[..., Any], callback: Callable[..., None]) -> None:
        done = threading.Event()
        try:
            stream = _in_time(lambda: kind(samplerate=self._sr, channels=1, dtype="float32",
                                           callback=callback, finished_callback=done.set),
                              self._left(), f"opening the {name}")
            s = _OpenStream(name, stream, done)
            self._streams.append(s)
            s.started = True        # also if Ctrl+C comes while it starts
            try:
                _in_time(stream.start, self._left(), f"starting the {name}")
            except self._sd.PortAudioError:
                s.started = False
                raise
        except self._sd.PortAudioError as e:
            raise MicrophoneError(f"cannot open the {name}: {e}") from e

    def __enter__(self) -> Self:
        if stuck():
            raise MicrophoneError(f"the sound system is stuck since {stuck()}. Start the program "
                                  "again: saved clips are kept and skipped")
        try:
            self._open("microphone", self._sd.InputStream, self._on_input)
            if self._play is not None:
                self._open("speaker", self._sd.OutputStream, self._on_output)
        except BaseException:
            self._close(complete=False)
            raise
        return self

    def __exit__(self, kind: object, *exc: object) -> None:
        self._close(complete=kind is None)

    def _close(self, complete: bool) -> None:
        """Let the streams end themselves, then close them. Never blocks and never raises for a
        stuck driver: a recorded clip must not be lost."""
        t = time.perf_counter()
        self._ending = True         # read by the callbacks; no lock, so this cannot wait
        for s in self._streams:
            if stuck():
                break
            try:
                if s.started:
                    _await(s.finished, self._left(), f"stopping the {s.name}")
                _in_time(s.stream.close, self._left(), f"closing the {s.name}")
            except MicrophoneError as e:
                print(f"  WARNING: {e}." + (" The recording is complete and can be kept. After it, "
                                            "start the program again." if complete else ""))
            except BaseException:       # Ctrl+C: leave the rest to the end of the process
                _give_up(f"closing the {s.name}")
                raise
        self.close_s = time.perf_counter() - t

    def _on_input(self, indata: np.ndarray, frames: int, t: Any, status: Any) -> None:
        self._store(indata[:, 0], t, status)
        if self._ending:
            raise self._sd.CallbackStop

    def _on_output(self, outdata: np.ndarray, frames: int, t: Any, status: Any) -> None:
        """Silence until the cue, then the signal, then silence until the clip is complete."""
        outdata.fill(0)
        with self._news:
            if self._recording and self._play is not None:
                part = self._play[self._played:self._played + frames]
                outdata[:len(part), 0] = part
                self._played += len(part)
            self._speaker_ready = True
            self._news.notify_all()
        if self._ending:
            raise self._sd.CallbackStop

    def _store(self, x: np.ndarray, t: Any, status: Any) -> None:
        with self._news:
            if self.first_block_s is None:
                self.first_block_s = time.perf_counter() - self.opened_at
            self._calls += 1
            self._signal = self._signal or bool(np.any(x))
            if self._recording and self._kept < self._wanted:
                self._overflow = self._overflow or bool(status and status.input_overflow)
                if self._kept == 0:
                    x = x[self._before_cue(len(x), t.inputBufferAdcTime):]
                self._blocks.append(x.copy())
                self._kept += len(x)
                if self._kept >= self._wanted:
                    self._ending = True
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
        wait = self._left()
        with self._news:
            if self._news.wait_for(lambda: self._signal and self._speaker_ready, wait):
                return
            if self._calls == 0:
                raise MicrophoneError(f"no samples from the microphone for {wait:.1f} s; "
                                      "check the input device and the microphone permission")
            if not self._speaker_ready:
                raise MicrophoneError(f"the speaker did not start in {wait:.1f} s; "
                                      "check the output device")
        print("  WARNING: the microphone sends only zeros (muted, or no microphone permission?)")

    def begin(self, frames: int) -> None:
        """Start the clip of `frames` samples now; the streams end by themselves after it."""
        now = self._streams[0].stream.time
        with self._news:
            self._cue_time, self._wanted, self._recording = now, frames, True

    def read(self) -> np.ndarray:
        """The clip started by `begin`; raise MicrophoneError if the input stops before its end."""
        with self._news:
            while self._kept < self._wanted:
                before, wait = self._calls, self._left()
                if not self._news.wait_for(lambda n=before: self._calls > n, wait):
                    raise MicrophoneError(f"the microphone stopped: no samples for {wait:.1f} s")
            if self._overflow:
                print("  WARNING: the computer was too slow and lost some samples of this clip")
            return np.concatenate(self._blocks)[:self._wanted]


def record_clip(seconds: float, sample_rate: int, timeout: float, cue: str | None = "SPEAK",
                countdown: int = 0, play: np.ndarray | None = None,
                on_ready: Callable[[Microphone], None] | None = None,
                limit: float | None = None) -> np.ndarray:
    """Record `seconds` of mono audio from the default input device, starting at `cue`.

    `play` is sent to the default output from the cue on; the clip is then as long as `play`, not
    `seconds`. `on_ready` gets the opened microphone just before the cue (used by the microphone
    test). `timeout` limits each step of the device, `limit` the whole call.
    """
    with Microphone(sample_rate, timeout, play, limit) as mic:
        for i in range(countdown, 0, -1):
            print(f"  {i}...", end=" ", flush=True)
            time.sleep(1)
        mic.wait_ready()
        if on_ready is not None:
            on_ready(mic)
        mic.begin(int(seconds * sample_rate) if play is None else len(play))
        if cue is not None:
            print(cue, flush=True)
        return mic.read()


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
