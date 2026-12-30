"""Microphone capture on a fake sounddevice, and the loudness check at the clip edges."""

from __future__ import annotations

import re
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
        at.append(m._stream.pos)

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
    m._cue_time, m._recording = 10.0, True
    t = type("T", (), {"inputBufferAdcTime": 10.0 - lag})
    x = np.arange(1, 1001, dtype=np.float32)
    m._store(x, t, None)
    assert abs(m._blocks[0][0] - (cut + 1)) <= 1


def test_silent_driver_ends_with_an_error(sd: FakeSD) -> None:  # noqa: F811
    sd.dies_after = 0
    with pytest.raises(mic.MicrophoneError, match="no samples"):
        mic.record_clip(0.5, SR, 0.05)
    sd.dies_after = 1600                                      # dies during the clip
    with pytest.raises(mic.MicrophoneError, match="stopped"):
        mic.record_clip(0.5, SR, 0.05)
    assert sd.opened == sd.closed == 2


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
