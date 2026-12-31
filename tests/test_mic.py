"""Microphone capture on a fake sounddevice, and the loudness check at the clip edges."""

from __future__ import annotations

import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.config import load_config
from src.data import mic, mic_test, record
from tests.test_record_replay import SR, FakeSD, answers, real_sleep, sd  # noqa: F401

EDGE = load_config()["own_corpus"]["recording"]["edge"]


def first_index(wav: np.ndarray, level: float) -> int:
    """Position in the fake input of the first sample of a clip."""
    return round(float(wav[0]) / level) - 1


def test_clip_starts_at_the_cue(sd: FakeSD, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
                                capsys: pytest.CaptureFixture[str]) -> None:
    seen: list[str] = []
    monkeypatch.setattr(mic.time, "sleep", lambda s: real_sleep(0.02))   # samples keep coming
    at: list[int] = []

    def on_ready(m: mic.Microphone) -> None:
        seen.append(capsys.readouterr().out)
        assert m.first_block_s is not None
        at.append(m._streams[0].stream.pos)

    wav = mic.record_clip(0.5, SR, 5.0, countdown=3, on_ready=on_ready)
    assert "3..." in seen[0] and "SPEAK" not in seen[0]      # samples first, cue second
    assert capsys.readouterr().out == "SPEAK\n"
    assert wav.dtype == np.float32 and wav.shape == (SR // 2,)
    assert at[0] > 0 and first_index(wav, sd.level) >= at[0]  # the countdown is not in the clip
    np.testing.assert_allclose(np.diff(wav), sd.level, rtol=0.6)   # no gap inside
    assert sd.opened == sd.closed == 1


@pytest.mark.parametrize(("lag", "cut"), [(0.02, 320), (3.0, 0), (-0.1, 0)])
def test_late_delivery_is_cut_but_a_wrong_clock_is_not(sd: FakeSD, lag: float, cut: int) -> None:  # noqa: F811
    m = mic.Microphone(SR, 5.0)
    m._cue_time, m._recording, m._wanted = 10.0, True, 10**6
    t = type("T", (), {"inputBufferAdcTime": 10.0 - lag})
    x = np.arange(1, 1001, dtype=np.float32)
    m._store(x, t, None)
    assert abs(m._blocks[0][0] - (cut + 1)) <= 1


def test_silent_driver_ends_with_an_error(sd: FakeSD, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """A driver without callbacks cannot end the stream: it is left alone, not closed by force."""
    sd.dies_after = 0
    with pytest.raises(mic.MicrophoneError, match="no samples"):
        mic.record_clip(0.5, SR, 0.05)
    assert "stopping the microphone" in mic.stuck() and "mic close" not in sd.log
    monkeypatch.setattr(mic, "_stuck", [])
    sd.dies_after = 1600                                      # dies during the clip
    with pytest.raises(mic.MicrophoneError, match="stopped"):
        mic.record_clip(0.5, SR, 0.05)


@pytest.mark.parametrize("playback", [False, True])
def test_stream_ends_itself_and_is_closed_after_that(sd: FakeSD, playback: bool) -> None:  # noqa: F811
    play = np.full(8000, 0.1, np.float32) if playback else None
    assert len(mic.record_clip(0.5, SR, 5.0, play=play)) == 8000
    names = ["mic", "speaker"] if playback else ["mic"]
    assert len(sd.log) == 3 * len(names) and sd.closed == len(names)
    for n in names:
        assert [x for x in sd.log if x.startswith(n)] == [f"{n} start", f"{n} ends", f"{n} close"]
    assert mic.stuck() == ""


@pytest.mark.parametrize("playback", [False, True])
@pytest.mark.parametrize("where", ["countdown", "clip"])
def test_ctrl_c_closes_the_same_way(sd: FakeSD, monkeypatch: pytest.MonkeyPatch, where: str,  # noqa: F811
                                    playback: bool) -> None:
    def interrupt(*a: Any) -> None:
        raise KeyboardInterrupt

    if where == "countdown":
        monkeypatch.setattr(mic.time, "sleep", interrupt)
    else:
        monkeypatch.setattr(mic.Microphone, "read", interrupt)
    with pytest.raises(KeyboardInterrupt):
        mic.record_clip(5.0, SR, 5.0, countdown=1,
                        play=np.full(80000, 0.1, np.float32) if playback else None)
    assert sd.opened == sd.closed == 1 + playback and mic.stuck() == ""


@pytest.mark.parametrize("step", ["mic ends", "mic close", "speaker ends", "speaker close"])
def test_stuck_closing_keeps_the_clip(sd: FakeSD, step: str,  # noqa: F811
                                      capsys: pytest.CaptureFixture[str]) -> None:
    sd.hangs_at = step
    play = np.full(1600, 0.1, np.float32)
    assert len(mic.record_clip(0.0, SR, 0.3, play=play)) == 1600     # returned, not lost
    assert "recording is complete and can be kept" in capsys.readouterr().out
    assert mic.stuck()
    with pytest.raises(mic.MicrophoneError, match="Start the program again"):
        mic.record_clip(0.1, SR, 0.3)                                # nothing is opened on top


@pytest.mark.parametrize("step", ["mic start", "speaker start"])
def test_stuck_start_ends_with_an_error(sd: FakeSD, step: str) -> None:  # noqa: F811
    sd.hangs_at = step
    with pytest.raises(mic.MicrophoneError, match="starting the .* took longer"):
        mic.record_clip(0.1, SR, 0.2, play=np.zeros(1600, np.float32))


def test_ctrl_c_works_while_closing_is_stuck(sd: FakeSD) -> None:  # noqa: F811
    """A real SIGINT, with a limit far longer than the test."""
    sd.hangs_at = "mic close"

    def send() -> None:
        sd.hanging.wait()
        real_sleep(0.1)
        signal.raise_signal(signal.SIGINT)

    before = signal.signal(signal.SIGINT, signal.default_int_handler)   # ignored in background jobs
    try:
        threading.Thread(target=send, daemon=True).start()
        start = time.perf_counter()
        with pytest.raises(KeyboardInterrupt):
            mic.record_clip(0.1, SR, 15.0)
        assert time.perf_counter() - start < 10 and mic.stuck()
    finally:
        signal.signal(signal.SIGINT, before)


def test_process_ends_although_the_driver_is_stuck() -> None:
    """The exit handler of the audio library would block; the saved output must still appear."""
    code = """
import atexit, sys, threading
from tests.test_record_replay import SR, FakeSD
fake = FakeSD()
fake.hangs_at = "mic close"
sys.modules["sounddevice"] = fake
atexit.register(threading.Event().wait)      # stands for Pa_Terminate on a stuck stream
from src.data import mic
print("clip", len(mic.record_clip(0.1, SR, 0.3)))
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30,
                       check=False)
    assert "clip 1600" in r.stdout and r.returncode == 1, r.stderr


def test_device_error_is_readable(sd: FakeSD, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    def broken(**kw: Any) -> None:
        raise sd.PortAudioError("no device")

    monkeypatch.setattr(sd, "InputStream", broken)
    with pytest.raises(mic.MicrophoneError, match="cannot open the microphone: no device"):
        mic.record_clip(0.5, SR, 0.05)


def test_muted_microphone_is_reported(sd: FakeSD, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    sd.level = 0.0
    assert not mic.record_clip(0.1, SR, 0.05).any()
    assert "only zeros" in capsys.readouterr().out


def test_playback_starts_with_the_clip(sd: FakeSD) -> None:  # noqa: F811
    play = np.linspace(0.1, 0.2, 1000, dtype=np.float32)
    wav = mic.record_clip(0.0, SR, 5.0, countdown=1, play=play)
    assert len(wav) == len(play)
    np.testing.assert_array_equal(sd.played[0], play)


def clip(start: float, end: float, seconds: float = 6.0) -> np.ndarray:
    """Noise floor with a loud stretch from `start` to `end` seconds."""
    x = 1e-4 * np.random.default_rng(0).standard_normal(int(seconds * SR))
    x[int(start * SR):int(end * SR)] *= 1000
    return x


@pytest.mark.parametrize(("start", "end", "words"), [
    (1.0, 4.0, []), (0.0, 3.0, ["START"]), (0.1, 3.0, ["START"]), (2.0, 6.0, ["END"])])
def test_edge_warnings(start: float, end: float, words: list[str]) -> None:
    out = mic.edge_warnings(clip(start, end), SR, EDGE)
    assert [re.search(r"START|END", w)[0] for w in out] == words


def test_both_edges() -> None:
    x = clip(0.05, 2.0) + clip(4.0, 5.95)
    assert len(mic.edge_warnings(x, SR, EDGE)) == 2


def test_edge_ignores_clicks_silence_and_the_end_of_free_speech() -> None:
    x = clip(1.0, 4.0)
    x[:SR // 50] *= 1000                                      # 20 ms click at the start
    assert mic.edge_warnings(x, SR, EDGE) == []
    assert mic.edge_warnings(np.zeros(SR), SR, EDGE) == []
    assert mic.edge_warnings(clip(1.0, 6.0), SR, EDGE, end=False) == []


@pytest.mark.parametrize("key", ["", "s"])
def test_warning_never_decides(key: str, monkeypatch: pytest.MonkeyPatch,
                               capsys: pytest.CaptureFixture[str]) -> None:
    left = answers(monkeypatch, [key])
    wav = clip(0.0, 3.0)
    out = record._record_with_retry(lambda: wav, SR, EDGE)
    assert left == [] and "WARNING" in capsys.readouterr().out
    assert out is (None if key == "s" else wav)


def test_mic_test_saves_nothing(sd: FakeSD, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
                                capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    clips = iter([clip(0.3, 1.0, 2.0), clip(0.0, 1.0, 2.0), np.zeros(2 * SR)] + [clip(0.3, 1.0, 2.0)] * 2)
    real = mic.record_clip

    def fake(*args: Any, **kw: Any) -> np.ndarray:
        real(*args, **kw)
        return next(clips)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mic_test, "record_clip", fake)
    assert mic_test.main([]) == 1                      # default config: no freeze asked for
    out = capsys.readouterr().out
    assert "3/5 rounds whole, 1 cut off, 1 without speech" in out and "ready after" in out
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("extra", [[], ["--playback"]])
def test_cycles(sd: FakeSD, extra: list[str], monkeypatch: pytest.MonkeyPatch,  # noqa: F811
                capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    assert mic_test.main(["--cycles", "12", *extra]) == 0
    out = capsys.readouterr().out
    assert "12/12 cycles complete" in out and "closing: median" in out and "SPEAK" not in out
    assert sd.opened == sd.closed == 12 * (1 + len(extra)) and len(sd.played) == 12 * len(extra)
    assert all(np.abs(p).max() <= 0.05 + 1e-6 for p in sd.played)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(("fault", "words"), [
    ({"hangs_at": "mic close"}, "closing the microphone"), ({"dies_after": 160}, "no samples"),
    ({"level": 0.0}, "only zeros")])
def test_cycles_stop_at_the_first_failure(sd: FakeSD, fault: dict[str, Any], words: str,  # noqa: F811
                                          capsys: pytest.CaptureFixture[str]) -> None:
    for k, v in fault.items():
        setattr(sd, k, v)
    rec = load_config()["own_corpus"]["recording"] | {"mic_timeout_seconds": 0.2}
    assert mic_test.run_cycles(rec, SR, 5, playback=False) == 1
    out = capsys.readouterr().out
    assert "0/5 cycles" in out and "STOPPED in cycle 1" in out and words in out.splitlines()[-1]


def test_cycle_limit_covers_all_steps(sd: FakeSD) -> None:  # noqa: F811
    sd.dies_after = 0
    start = time.perf_counter()
    with pytest.raises(mic.MicrophoneError):
        mic.record_clip(0.1, SR, 60.0, limit=0.3)
    assert time.perf_counter() - start < 5
