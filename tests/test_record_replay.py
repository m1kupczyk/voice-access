"""record_replay CLI on a mocked sounddevice: index rows must pass own.replay_corpus."""

from __future__ import annotations

import copy
import sys
import threading
import time
import types
from collections.abc import Callable, Iterator
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from src.config import load_config
from src.data import mic, record, record_replay
from src.data.own import INDEX_COLUMNS, index_path, load_own_manifest, replay_corpus

SR = 16000
real_sleep = time.sleep


class FakeStream:
    """Input or output stream; the thread of `FakeSD` feeds all running streams in step.

    Input sample i is `sd.level * (i + 1)`. As in PortAudio, the audio thread itself ends the stream
    when the callback raises CallbackStop. Stopping, aborting or closing it from outside while it runs
    can deadlock on macOS, so here that is written to `sd.forbidden`.
    """

    BLOCK = 160

    def __init__(self, sd: FakeSD, name: str, samplerate: int, channels: int, dtype: str,
                 callback: Callable[..., None], finished_callback: Callable[[], None]) -> None:
        assert samplerate == SR and channels == 1 and dtype == "float32"
        self.sd, self.name = sd, name
        self.callback, self.finished_callback = callback, finished_callback
        self.pos, self.played, self.running, self.ended = 0, [], False, False

    @property
    def time(self) -> float:
        return 1.0 + self.pos / SR

    def step(self, what: str) -> bool:
        """Log one step; True if the test wants it to hang."""
        self.sd.log.append(f"{self.name} {what}")
        return f"{self.name} {what}" == self.sd.hangs_at

    def tick(self) -> None:
        """One block of sound."""
        t = types.SimpleNamespace(inputBufferAdcTime=self.time + self.sd.adc_offset)
        i = np.arange(self.pos, self.pos + self.BLOCK, dtype=np.float32)
        out = np.zeros((self.BLOCK, 1), np.float32)
        x = (self.sd.level * (i + 1))[:, None] if self.name == "mic" else out
        try:
            self.callback(x, self.BLOCK, t, None)
        except self.sd.CallbackStop:
            self.ended = True
            if not self.step("ends"):          # a hanging end: finished_callback never comes
                self.running = False
                self.finished_callback()
        self.played.append(out[:, 0])
        self.pos += self.BLOCK

    def start(self) -> None:
        if self.step("start"):
            self.sd.hang()
        self.running = True
        self.sd.run(self)

    def abort(self) -> None:
        self.sd.forbidden.append(f"{self.name} abort")

    def stop(self) -> None:
        self.sd.forbidden.append(f"{self.name} stop")

    def close(self) -> None:
        if self.running:
            self.sd.forbidden.append(f"{self.name} closed while running")
        if self.step("close"):
            self.sd.hang()
        self.sd.closed += 1
        if self.name == "speaker":
            self.sd.played.append(np.trim_zeros(np.concatenate(self.played)))


class FakeSD(types.ModuleType):
    """sounddevice stand-in with working streams."""

    PortAudioError = type("PortAudioError", (Exception,), {})
    CallbackStop = type("CallbackStop", (Exception,), {})

    def __init__(self) -> None:
        super().__init__("sounddevice")
        self.played: list[np.ndarray] = []     # what each output stream played
        self.log: list[str] = []
        self.forbidden: list[str] = []
        self.hangs_at, self.hanging = "", threading.Event()
        self.opened = self.closed = 0
        self.level, self.adc_offset, self.dies_after = 1e-6, 0.0, 10**9
        self.streams: list[FakeStream] = []
        self.lock = threading.Lock()

    def hang(self) -> None:
        self.hanging.set()
        threading.Event().wait()

    def run(self, stream: FakeStream) -> None:
        with self.lock:
            self.streams.append(stream)
            if len(self.streams) == 1:
                threading.Thread(target=self.feed, daemon=True).start()

    def feed(self) -> None:
        while True:
            with self.lock:
                self.streams = [s for s in self.streams if not s.ended and s.pos < self.dies_after]
                if not self.streams:
                    return
                now = list(self.streams)
            for s in now:
                s.tick()
            real_sleep(0)

    def InputStream(self, **kw: Any) -> FakeStream:
        self.opened += 1
        return FakeStream(self, "mic", **kw)

    def OutputStream(self, **kw: Any) -> FakeStream:
        self.opened += 1
        return FakeStream(self, "speaker", **kw)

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
def sd(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeSD]:
    fake = FakeSD()
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    monkeypatch.setattr(mic.time, "sleep", lambda s: None)
    monkeypatch.setattr(mic, "_stuck", [])
    monkeypatch.setattr(mic.atexit, "register", lambda f: None)    # a stuck fake must not end pytest
    yield fake
    assert fake.forbidden == []        # in every test: no stop or abort of a running stream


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
    assert [len(p) for p in sd.played] == [SR // 2] * 3 and sd.opened == sd.closed == 6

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
    assert left == [] and sd.played == [] and sd.opened == sd.closed == 2
    corpus = replay_corpus(load_own_manifest(cfg)[0], ["free"])
    assert corpus.loc[corpus["label"] == 0, "device"].tolist() == ["phone"]
    info = sf.info(corpus.loc[corpus["label"] == 0, "path"].iloc[0])
    assert (info.frames, info.samplerate, info.channels, info.subtype) == (
        int(secs * SR), SR, 1, "PCM_16")


@pytest.mark.parametrize("extra", [["--device", "Phone X", "--distance", "20"],
                                   ["--device", "phone", "--distance", "0"]])
def test_rejects_bad_labels(cfg: dict[str, Any], sd: FakeSD, tmp_path: Path,
                            extra: list[str]) -> None:
    bona_fide_session(cfg)
    assert run(cfg, tmp_path, *extra) == 2
    assert sd.played == []


def test_no_session_clips(cfg: dict[str, Any], sd: FakeSD, tmp_path: Path) -> None:
    assert run(cfg, tmp_path, "--device", "phone", "--distance", "20") == 1
