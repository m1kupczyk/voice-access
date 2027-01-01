"""Comparison of a replay with its source, on made-up voices (harmonic bursts, no recordings)."""

from __future__ import annotations

import copy
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import butter, sosfilt

from src.config import load_config
from src.data import record, record_replay
from src.data.own import index_path
from src.data.replay_check import ReplayCheck
from tests.test_record_replay import SR, FakeSD, answers, cfg, run, sd  # noqa: F401

CHECK = load_config()["own_corpus"]["replay"]["check"]
NAMES = ["digits_01.wav", "digits_02.wav", "digits_03.wav"]
START = 1.0                    # s, where the made-up speech begins


def voice(seed: int, seconds: float = 6.0) -> np.ndarray:
    """Four 'digits': each a few syllables with their own pitch, formants and length."""
    rng = np.random.default_rng(seed)
    x, t = 1e-4 * rng.standard_normal(int(seconds * SR)), START
    for _ in range(4):
        for _ in range(int(rng.integers(1, 4))):
            n = int(rng.uniform(0.12, 0.3) * SR)
            k = np.arange(1, 60)
            f0, formants = rng.uniform(90, 140), rng.uniform([300, 900, 2200], [800, 2000, 3500])
            amp = sum(np.exp(-((k * f0 - f) / 250) ** 2) for f in formants) + 0.01
            tone = (amp[:, None] * np.sin(2 * np.pi * f0 * k[:, None] * np.arange(n) / SR)).sum(axis=0)
            a = int(t * SR)
            x[a:a + n] += 0.05 * tone * np.minimum(1, np.minimum(np.arange(n), n - np.arange(n)) / 160)
            t += n / SR + rng.uniform(0.02, 0.06)
        t += rng.uniform(0.1, 0.25)
    return x


def replayed(x: np.ndarray, delay: float = 1.3, seconds: float = 10.0) -> np.ndarray:
    """Quieter, band-limited, later and noisier, with a short echo."""
    rng = np.random.default_rng(99)
    echo = np.zeros(int(0.15 * SR))
    echo[0], echo[1:] = 1.0, 0.02 * rng.standard_normal(len(echo) - 1) * np.exp(-np.arange(1, len(echo)) / 600)
    y = np.convolve(sosfilt(butter(2, [250, 5000], "bandpass", fs=SR, output="sos"), 0.3 * x), echo)
    out, a = 2e-4 * rng.standard_normal(int(seconds * SR)), int(delay * SR)
    part = y[:len(out) - a]
    out[a:a + len(part)] += part
    return out


@pytest.fixture(scope="module")
def clips() -> dict[str, np.ndarray]:
    return {n: voice(i) for i, n in enumerate(NAMES)}


@pytest.fixture(scope="module")
def check(clips: dict[str, np.ndarray]) -> ReplayCheck:
    return ReplayCheck(clips, SR, CHECK)


def silenced(x: np.ndarray, until: float) -> np.ndarray:
    """A loudspeaker that wakes up late: nothing is played before `until`, the rest keeps its time."""
    y = x.copy()
    y[:int(until * SR)] = 0
    return y


@pytest.mark.parametrize("name", NAMES)
def test_whole_replay_has_no_warning(check: ReplayCheck, clips: dict[str, np.ndarray],
                                     name: str) -> None:
    start = time.perf_counter()
    assert check.warnings(replayed(clips[name]), name) == []
    assert time.perf_counter() - start < 1
    assert check.warnings(replayed(clips[name], delay=3.0), name) == []


def test_wrong_clip_is_named(check: ReplayCheck, clips: dict[str, np.ndarray]) -> None:
    for played in NAMES:
        for name in set(NAMES) - {played}:
            (w,) = check.warnings(replayed(clips[played]), name)
            assert f"sounds like {played}, not {name}" in w


def test_no_clear_match(check: ReplayCheck) -> None:
    noise = 0.01 * np.random.default_rng(5).standard_normal(10 * SR)
    for wav in (replayed(voice(50)), noise, np.zeros(10 * SR), np.zeros(0)):
        (w,) = check.warnings(wav, NAMES[0])
        assert "does not clearly match" in w


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("cut", [0.1, 0.2, 0.3])
def test_missing_start_after_silence(check: ReplayCheck, clips: dict[str, np.ndarray], name: str,
                                     cut: float) -> None:
    (w,) = check.warnings(replayed(silenced(clips[name], START + cut)), name)
    assert f"START of the speech in {name} is missing" in w


@pytest.mark.parametrize("name", NAMES)
def test_speech_outside_the_recording(check: ReplayCheck, clips: dict[str, np.ndarray],
                                      name: str) -> None:
    wav, end = replayed(clips[name]), check._sources[name].end / 100 + 1.3
    assert "START" in check.warnings(wav[int((1.3 + START + 0.2) * SR):], name)[0]
    assert "END" in check.warnings(wav[:int((end - 0.2) * SR)], name)[0]
    assert check.warnings(wav[:int((end + 0.1) * SR)], name) == []


@pytest.mark.parametrize("name", NAMES)
def test_playback_stopped_before_the_end(check: ReplayCheck, clips: dict[str, np.ndarray],
                                         name: str) -> None:
    x = clips[name].copy()
    x[int((check._sources[name].end / 100 - 0.25) * SR):] = 0
    assert "END" in check.warnings(replayed(x), name)[0]


def test_knock_after_the_digits_is_not_their_end(clips: dict[str, np.ndarray]) -> None:
    x = clips[NAMES[0]].copy()
    k = int(5.3 * SR)
    x[k:k + SR // 10] += 0.1 * np.random.default_rng(1).standard_normal(SR // 10)
    with_knock = ReplayCheck({**clips, NAMES[0]: x}, SR, CHECK)
    assert with_knock._sources[NAMES[0]].end == ReplayCheck(clips, SR, CHECK)._sources[NAMES[0]].end
    assert with_knock.warnings(replayed(x), NAMES[0]) == []
    assert with_knock.warnings(replayed(clips[NAMES[0]]), NAMES[0]) == []      # knock not played


def test_source_without_speech(clips: dict[str, np.ndarray]) -> None:
    c = ReplayCheck({**clips, "silent.wav": np.zeros(6 * SR)}, SR, CHECK)
    assert "nothing to compare" in c.warnings(replayed(clips[NAMES[0]]), "silent.wav")[0]


# in the recorder

@pytest.fixture
def session(cfg: dict[str, Any], clips: dict[str, np.ndarray],  # noqa: F811
            monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Three source clips on disk; `cfg["takes"]` holds what the microphone hears next."""
    c = copy.deepcopy(cfg)
    for n, name in enumerate(NAMES, 1):
        record._save(c, "spk01", 1, "digits", n, "1234", "laptop_mic", clips[name])
    c["takes"] = []
    monkeypatch.setattr(record_replay, "record_clip", lambda *a, **k: c["takes"].pop(0))
    return c


PHONE = ("--device", "phone", "--distance", "20", "--manual")


def test_wrong_clip_then_redo(session: dict[str, Any], sd: FakeSD, tmp_path: Path,  # noqa: F811
                              clips: dict[str, np.ndarray], monkeypatch: pytest.MonkeyPatch,
                              capsys: pytest.CaptureFixture[str]) -> None:
    a, b, c = (replayed(clips[n]) for n in NAMES)
    session["takes"] = [b, a, b, replayed(silenced(clips[NAMES[2]], START + 0.2))]
    left = answers(monkeypatch, ["", "r", "", "", "", "", "", ""])
    assert run(session, tmp_path, *PHONE) == 0 and left == []
    warned = [x for x in capsys.readouterr().out.splitlines() if "WARNING" in x]
    assert len(warned) == 2                       # the redone clip is clean, the cut one is kept
    assert "sounds like spk01/s1/digits_02.wav, not spk01/s1/digits_01.wav" in warned[0]
    assert "START of the speech in spk01/s1/digits_03.wav" in warned[1]
    for w in warned:                              # no measure is shown
        assert not re.search(r"\d", re.sub(r"spk01/s1/digits_\d+\.wav", "", w))
    saved = sf.read(Path(session["paths"]["own_root"]) / "spk01/s1/replay_phone_20_01.wav")[0]
    np.testing.assert_allclose(saved, a, atol=1e-4)
    assert len(c) == 10 * SR


@pytest.mark.parametrize("broken", ["__init__", "warnings"])
def test_failed_check_never_loses_the_clip(session: dict[str, Any], sd: FakeSD,  # noqa: F811
                                           tmp_path: Path, clips: dict[str, np.ndarray], broken: str,
                                           monkeypatch: pytest.MonkeyPatch,
                                           capsys: pytest.CaptureFixture[str]) -> None:
    def fail(*a: Any) -> None:
        raise MemoryError("made up")

    monkeypatch.setattr(ReplayCheck, broken, fail)
    session["takes"] = [replayed(clips[n]) for n in NAMES]
    answers(monkeypatch, [""] * 6)
    assert run(session, tmp_path, *PHONE) == 0
    assert capsys.readouterr().out.count("could not be compared with its source") == 3
    assert index_path(session).read_text().count(",replay,") == 3


def test_only_sound_is_used() -> None:
    """No model can take part: the module sees nothing but numpy and scipy."""
    code = Path("src/data/replay_check.py").read_text()
    found = re.findall(r"^\s*(?:from|import) (\S+)", code, flags=re.MULTILINE)
    assert {x.split(".")[0] for x in found} <= {"__future__", "collections", "dataclasses",
                                                "itertools", "typing", "numpy", "scipy"}
