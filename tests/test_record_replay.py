"""record_replay CLI on a mocked sounddevice: index rows must pass own.replay_corpus."""

from __future__ import annotations

import copy
import sys
import types
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from src.config import load_config
from src.data import record, record_replay
from src.data.own import INDEX_COLUMNS, index_path, load_own_manifest, replay_corpus

SR = 16000


class FakeSD(types.ModuleType):
    """sounddevice stand-in: playrec returns an attenuated copy, rec returns noise."""

    def __init__(self) -> None:
        super().__init__("sounddevice")
        self.played: list[np.ndarray] = []
        self.rec_frames: list[int] = []

    def playrec(self, data: np.ndarray, samplerate: int, channels: int, dtype: str) -> np.ndarray:
        assert data.ndim == 2 and data.shape[1] == 1 and samplerate == SR and channels == 1
        self.played.append(data[:, 0].copy())
        return (0.5 * data).astype(np.float32)

    def rec(self, frames: int, samplerate: int, channels: int, dtype: str) -> np.ndarray:
        self.rec_frames.append(frames)
        return np.full((frames, channels), 0.01, dtype=np.float32)

    def wait(self) -> None:
        pass

    def query_devices(self, kind: str) -> dict[str, str]:
        return {"name": f"fake {kind}"}


@pytest.fixture
def cfg(tmp_path: Path) -> dict[str, Any]:
    c = copy.deepcopy(load_config())
    c["paths"]["own_root"] = str(tmp_path / "own")
    c["audio"]["sample_rate"] = SR
    c["own_corpus"]["closed"] = False
    return c


@pytest.fixture
def sd(monkeypatch: pytest.MonkeyPatch) -> FakeSD:
    fake = FakeSD()
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    monkeypatch.setattr(record.time, "sleep", lambda s: None)
    return fake


def answers(monkeypatch: pytest.MonkeyPatch, keys: list[str]) -> list[str]:
    """Feed `keys` to input(); returns the remaining list (empty when all consumed)."""
    it: Iterator[str] = iter(keys)
    left = list(keys)

    def fake_input(prompt: str = "") -> str:
        left.pop(0)
        return next(it)

    monkeypatch.setattr("builtins.input", fake_input)
    return left


def bona_fide_session(cfg: dict[str, Any], speaker: str = "spk01", session: int = 1,
                      n_digits: int = 2) -> list[str]:
    """Write a free clip and digit clips with record._save (old 7-column index)."""
    rng = np.random.default_rng(0)
    paths = []
    for kind, n in [("free", 1)] + [("digits", i) for i in range(1, n_digits + 1)]:
        wav = (0.1 * rng.standard_normal(SR // 2)).astype(np.float32)
        record._save(cfg, speaker, session, kind, n, "123456" if kind == "digits" else "",
                     "laptop_mic", wav)
        paths.append(f"{speaker}/s{session}/{kind}_{n:02d}.wav")
    return paths


def run(cfg: dict[str, Any], tmp_path: Path, *extra: str) -> int:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(record_replay, "load_config", lambda *a: cfg)
        return record_replay.main(["--speaker", "spk01", "--session", "1", *extra])


def test_replay_rows_pass_replay_corpus(cfg: dict[str, Any], sd: FakeSD, tmp_path: Path,
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    src = bona_fide_session(cfg)
    assert pd.read_csv(index_path(cfg)).columns.tolist() == INDEX_COLUMNS
    answers(monkeypatch, ["", "", ""])
    assert run(cfg, tmp_path, "--device", "laptop_speaker", "--distance", "20") == 0
    rc = cfg["own_corpus"]["replay"]
    pad = int((rc["pre_margin_seconds"] + rc["post_margin_seconds"]) * SR)
    assert [len(p) for p in sd.played] == [SR // 2 + pad] * 3

    df, missing = load_own_manifest(cfg)
    assert missing == []
    corpus = replay_corpus(df, ["free", "digits"])
    rp = corpus[corpus["label"] == 0]
    root = Path(cfg["paths"]["own_root"])
    assert len(rp) == 3 and (corpus["label"] == 1).sum() == 3
    assert set(rp["device"]) == {"laptop_speaker"} and set(rp["distance"]) == {"20"}
    assert sorted(rp["group"]) == sorted(str(root / p) for p in src)
    assert sorted(Path(p).name for p in rp["path"]) == [
        f"replay_laptop_speaker_20_{n:02d}.wav" for n in (1, 2, 3)]
    assert set(rp["src_session"].astype(int)) == {1}
    assert set(rp["date"]) == {date.today().isoformat()}
    wav, sr = sf.read(rp["path"].iloc[0])
    assert sr == SR and len(wav) == SR // 2 + pad

    # bona fide rows appended after the header upgrade still load, then a second device
    record._save(cfg, "spk01", 2, "free", 1, "", "laptop_mic", np.zeros(SR // 4, np.float32))
    answers(monkeypatch, ["", "", ""])
    assert run(cfg, tmp_path, "--device", "phone", "--distance", "100") == 0
    corpus = replay_corpus(load_own_manifest(cfg)[0], ["free", "digits"])
    assert (corpus["label"] == 0).sum() == 6 and (corpus["label"] == 1).sum() == 4
    assert set(corpus.loc[corpus["label"] == 0, "distance"]) == {"20", "100"}


def test_redo_skip_and_resume(cfg: dict[str, Any], sd: FakeSD, tmp_path: Path,
                              monkeypatch: pytest.MonkeyPatch) -> None:
    bona_fide_session(cfg)
    left = answers(monkeypatch, ["r", "", "s", ""])  # clip1 redo+keep, clip2 skip, clip3 keep
    assert run(cfg, tmp_path, "--device", "bt_speaker", "--distance", "20") == 0
    assert left == [] and len(sd.played) == 4
    df = pd.read_csv(index_path(cfg), dtype=str, keep_default_na=False)
    assert sorted(df.loc[df["kind"] == "replay", "path"].map(lambda p: Path(p).name)) == [
        "replay_bt_speaker_20_01.wav", "replay_bt_speaker_20_03.wav"]

    left = answers(monkeypatch, [""])  # rerun records only the skipped clip
    assert run(cfg, tmp_path, "--device", "bt_speaker", "--distance", "20") == 0
    assert left == [] and len(sd.played) == 5
    corpus = replay_corpus(load_own_manifest(cfg)[0], ["free", "digits"])
    assert (corpus["label"] == 0).sum() == 3


def test_manual_mode_records_microphone(cfg: dict[str, Any], sd: FakeSD, tmp_path: Path,
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    bona_fide_session(cfg, n_digits=0)
    left = answers(monkeypatch, ["", "r", "", ""])  # start, redo, start again, keep
    assert run(cfg, tmp_path, "--device", "phone", "--distance", "100", "--manual") == 0
    rc = cfg["own_corpus"]["replay"]
    secs = 0.5 + rc["manual_extra_seconds"] + rc["post_margin_seconds"]
    assert left == [] and sd.played == [] and sd.rec_frames == [int(secs * SR)] * 2
    corpus = replay_corpus(load_own_manifest(cfg)[0], ["free"])
    assert corpus.loc[corpus["label"] == 0, "device"].tolist() == ["phone"]


@pytest.mark.parametrize("extra", [["--device", "Phone X", "--distance", "20"],
                                   ["--device", "phone", "--distance", "0"]])
def test_rejects_bad_labels(cfg: dict[str, Any], sd: FakeSD, tmp_path: Path,
                            extra: list[str]) -> None:
    bona_fide_session(cfg)
    assert run(cfg, tmp_path, *extra) == 2
    assert sd.played == []


def test_no_session_clips(cfg: dict[str, Any], sd: FakeSD, tmp_path: Path) -> None:
    assert run(cfg, tmp_path, "--device", "phone", "--distance", "20") == 1
