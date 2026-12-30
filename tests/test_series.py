"""New recording series: separation from the first corpus, session gap, freeze, live log, bounds."""

from __future__ import annotations

import copy
import csv
import json
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.api.db import Database
from src.api.template_crypto import TemplateCipher
from src.config import load_config
from src.data import freeze, own, record, record_replay
from src.data.own import (
    check_condition,
    index_path,
    load_own_manifest,
    series_config,
    session_gaps,
)
from src.eval import criteria, live_log
from tests.test_record_replay import FakeSD, answers, sd  # noqa: F401 - sd is a fixture

SERIES = "multi1"


@pytest.fixture
def cfg(tmp_path: Path) -> dict[str, Any]:
    c = copy.deepcopy(load_config())
    c["paths"]["own_root"] = str(tmp_path / "own")
    c["paths"]["manifests_dir"] = str(tmp_path / "manifests")
    s = c["own_corpus"]["series"][SERIES]
    s["root"] = str(tmp_path / "multi")
    s["freeze_dir"] = str(tmp_path / "freeze")
    s["digit_strings"] = {1: {"main": 2}, 2: {"main": 4, "other_mic": 2}}
    s["replay_source_strings"] = 2
    s["recording"]["seconds_free_speech"] = 1
    return c


@pytest.fixture
def ready(cfg: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """CLIs read `cfg`; the freeze check is stubbed (it has its own tests)."""
    for m in (record, record_replay, own, live_log):
        monkeypatch.setattr(m, "load_config", lambda *a: cfg)
    monkeypatch.setattr(freeze, "check_freeze", lambda c: None)
    return cfg


def index(cfg: dict[str, Any]) -> pd.DataFrame:
    return pd.read_csv(index_path(series_config(cfg, SERIES)), dtype=str, keep_default_na=False)


def rec(*extra: str, session: int = 1) -> int:
    return record.main(["--series", SERIES, "--speaker", "spk02", "--session", str(session),
                        "--consent", *extra])


def shift_index(cfg: dict[str, Any], hours: float) -> None:
    """Move every recorded_at (and date) of the series index into the past."""
    df = index(cfg)
    t = [datetime.fromisoformat(x) - timedelta(hours=hours) for x in df["recorded_at"]]
    df["recorded_at"] = [x.isoformat() for x in t]
    df["date"] = [x.date().isoformat() for x in t]
    df.to_csv(index_path(series_config(cfg, SERIES)), index=False)


# --------------------------------------------------------------------------- recording
def test_strings_follow_api_challenge_rules() -> None:
    c = load_config()
    a = record.make_challenge_strings(c, "multi1-spk02-2-main", 30)
    assert a == record.make_challenge_strings(c, "multi1-spk02-2-main", 30)
    assert a != record.make_challenge_strings(c, "multi1-spk03-2-main", 30)
    assert len(set(a)) == 30 and all(len(x) == 4 and len(set(x)) == 4 for x in a)


def test_first_corpus_is_closed(ready: dict[str, Any], sd: FakeSD) -> None:  # noqa: F811
    assert record.main(["--speaker", "spk01", "--session", "3", "--consent"]) == 2
    assert record_replay.main(["--speaker", "spk01", "--session", "1", "--device", "phone",
                               "--distance", "20"]) == 2
    assert sd.rec_frames == [] and not Path(ready["paths"]["own_root"]).exists()
    same = copy.deepcopy(ready)
    same["own_corpus"]["series"][SERIES]["root"] = same["paths"]["own_root"]
    with pytest.raises(ValueError, match="own_root"):
        series_config(same, SERIES)


def test_session_flow(ready: dict[str, Any], sd: FakeSD, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
                      capsys: pytest.CaptureFixture[str]) -> None:
    assert rec(session=2) == 2 and "no session 1" in capsys.readouterr().out
    left = answers(monkeypatch, ["", "", "s"])            # free, digits 1, digits 2 skipped
    assert rec() == 0 and left == []
    left = answers(monkeypatch, [""])                      # rerun: only the skipped clip
    assert rec() == 0 and left == []
    df = index(ready)
    assert df["path"].tolist() == ["spk02/s1/free_01.wav", "spk02/s1/digits_01.wav",
                                   "spk02/s1/digits_02.wav"]
    assert set(df["series"]) == {SERIES} and set(df["condition"]) == {"main"}
    assert set(df["mic"]) == {"laptop_mic"} and set(df["room"]) == {"room_a"}
    assert datetime.fromisoformat(df["recorded_at"][0]).tzinfo is not None
    assert not Path(ready["paths"]["own_root"]).exists()   # first corpus untouched

    assert rec(session=2) == 2 and "need 3.0 h" in capsys.readouterr().out
    shift_index(ready, 24)
    assert rec() == 2 and "another day" in capsys.readouterr().out
    left = answers(monkeypatch, [""] * 6)
    assert rec(session=2) == 0
    assert rec("--condition", "other_mic", "--device", "ext_mic", session=2) == 0 and left == []

    # replays: the first two main strings, then the other-microphone ones; paths never collide
    left = answers(monkeypatch, [""] * 4)
    base = ["--series", SERIES, "--speaker", "spk02", "--session", "2", "--distance", "20",
            "--device"]
    assert record_replay.main([*base, "bt_speaker"]) == 0
    assert left == ["", ""]
    assert record_replay.main([*base, "phone", "--condition", "other_mic"]) == 0 and left == []
    assert record_replay.main([*base, "tablet", "--condition", "other_mic"]) == 2
    assert record_replay.main([*base, "laptop_speaker"]) == 2
    df = index(ready)
    rp = df[df["kind"] == "replay"].set_index("path")
    assert rp.loc["spk02/s2/replay_bt_speaker_20_02.wav", "source_clip"] == "spk02/s2/digits_02.wav"
    other = rp.loc["spk02/s2/replay_other_mic_phone_20_01.wav"]
    assert (other["mic"], other["condition"], other["device"]) == ("ext_mic", "other_mic", "phone")
    assert df["path"].is_unique

    man, missing = load_own_manifest(series_config(ready, SERIES))
    assert missing == [] and len(man) == 3 + 6 + 4
    g = session_gaps(man).iloc[0]
    assert g["day_type"] == "different_day" and g["gap_hours"] == pytest.approx(24, abs=0.1)
    assert own.main(["--series", SERIES]) == 0
    assert (Path(ready["paths"]["manifests_dir"]) / "multi1_own_manifest.csv").is_file()


@pytest.mark.parametrize("condition,mic,room,ok", [
    ("main", "laptop_mic", "room_a", True), ("other_mic", "ext_mic", "room_a", True),
    ("other_room", "laptop_mic", "room_b", True), ("other_mic", "ext_mic", "room_b", False),
    ("other_room", "laptop_mic", "room_a", False), ("main", "ext_mic", "room_a", False),
    ("noise", "laptop_mic", "room_a", False)])
def test_one_factor_at_a_time(condition: str, mic: str, room: str, ok: bool) -> None:
    s = load_config()["own_corpus"]["series"][SERIES]
    if ok:
        check_condition(s, condition, mic, room)
    else:
        with pytest.raises(ValueError):
            check_condition(s, condition, mic, room)


def test_no_recording_without_freeze(cfg: dict[str, Any], sd: FakeSD,  # noqa: F811
                                     monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(record, "load_config", lambda *a: cfg)
    assert rec() == 2 and sd.rec_frames == []


# --------------------------------------------------------------------------- freeze
def test_freeze_write_and_check(cfg: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    sc = series_config(cfg, SERIES)
    s = sc["own_corpus"]["active_series"]
    f = s["frozen"]
    state = {"code": {"src": "a"}, "speaker_threshold": f["speaker_threshold"],
             "cm_threshold": f["cm_threshold"], "sha256": {"cm_model": f["cm_model_sha256"]}}
    monkeypatch.setattr(freeze, "system_state", lambda c: copy.deepcopy(state))
    dirty: list[str] = []
    monkeypatch.setattr(freeze, "dirty_system_files", lambda: dirty)
    with pytest.raises(ValueError, match="start_approved"):
        freeze.write_freeze(sc)
    s["start_approved"] = True
    with pytest.raises(ValueError, match="no freeze"):
        freeze.check_freeze(sc)
    state["cm_threshold"] += 0.1
    with pytest.raises(ValueError, match="cm_threshold"):
        freeze.write_freeze(sc)
    state["cm_threshold"] = f["cm_threshold"]
    path = freeze.write_freeze(sc)
    assert json.loads(path.read_text())["state"] == state and (path.parent / "config.yaml").is_file()
    freeze.check_freeze(sc)
    with pytest.raises(FileExistsError):
        freeze.write_freeze(sc)
    state["code"]["src"] = "b"
    with pytest.raises(ValueError, match="code.src"):
        freeze.check_freeze(sc)
    state["code"]["src"] = "a"
    dirty.append("src/x.py")
    with pytest.raises(ValueError, match="src/x.py"):
        freeze.check_freeze(sc)


@pytest.mark.requires_assets
def test_current_system_matches_analysis_plan() -> None:
    sc = series_config(load_config(), SERIES)
    run = Path(sc["api"]["replay"]["model_path"])
    frozen = sc["own_corpus"]["active_series"]["frozen"]
    assert freeze.sha256_file(run / "models/unseen_device_gmm.npz") == frozen["cm_model_sha256"]


# --------------------------------------------------------------------------- live log
def test_impostor_design_is_balanced() -> None:
    live = load_config()["own_corpus"]["series"][SERIES]["live"]
    speakers = [s for g in live["groups"] for s in g]
    hits = Counter(t for s in speakers for t in live_log.impostor_targets(live, s))
    assert set(hits) == set(speakers) and set(hits.values()) == {live["impostor_accounts"]}
    assert all(s not in live_log.impostor_targets(live, s) for s in speakers)
    five = {**live, "groups": [["a", "b", "c", "d", "e"]]}
    assert live_log.impostor_targets(five, "d") == ["e", "a", "b"]
    with pytest.raises(ValueError, match="more than 3"):
        live_log.impostor_targets({**live, "groups": [["a", "b", "c"]]}, "a")


def attempt(db: Database, user: int, scenario: str, score: float | None = 0.5,
            reason: str | None = None) -> int:
    return db.log_attempt(user_id=user, created_at=1e9, accepted=0, scenario=scenario, score=score,
                          reject_reason=reason, source="operator")


def test_live_log(ready: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                  cipher: TemplateCipher) -> None:
    path = tmp_path / "api.db"
    db = Database(path, cipher)
    ids = {n: db.create_user(n, 0.0) for n in ("spk01", "spk02", "spk03", "spk04")}
    attempt(db, ids["spk02"], "genuine")                   # before the block: ignored
    args = ["--series", SERIES, "--speaker", "spk02", "--db", str(path), "--block"]
    assert live_log.main([*args, "impostor"]) == 2         # accounts not enrolled yet
    for i in ids.values():
        db.add_embedding(i, "m", np.ones(3, np.float32), 0.0)
    assert live_log.main([*args, "replay_old"]) == 2       # playback device missing
    assert live_log.main([*args, "genuine", "--playback", "phone", "--distance", "20"]) == 2

    steps: list[tuple[list[tuple[Any, ...]], str]] = [
        ([], ""),                                                        # nothing to log
        ([], "technical"),                                               # upload failed, no attempt
        ([("spk03", "impostor", None, "expired")], ""),                  # expired -> invalid
        ([("spk03", "impostor")], ""),                                   # valid, still first scored
        ([("spk02", "impostor")], ""),                                   # own account -> wrong_setup
        ([("spk04", "impostor"), ("spk01", "impostor")], "no_audio"),    # noted late
        ([], "typo"), ([], "q"), ([], ""), ([], "q"),                    # q refused while one waits
    ]
    it = iter(steps)

    def fake_input(prompt: str = "") -> str:
        new, ans = next(it)
        for n, *rest in new:
            attempt(db, ids[n], *rest)
        return ans

    monkeypatch.setattr("builtins.input", fake_input)
    assert live_log.main([*args, "impostor", "--first-after-start"]) == 0
    assert next(it, None) is None
    out = Path(ready["own_corpus"]["series"][SERIES]["root"]) / "live_log.csv"
    with open(out, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [(r["claimed"], r["valid"], r["reason"], r["late"], r["first_after_start"])
            for r in rows] == [
        ("", "0", "technical", "0", "0"), ("spk03", "0", "expired", "0", "1"),
        ("spk03", "1", "", "0", "1"), ("spk02", "0", "wrong_setup", "0", "0"),
        ("spk04", "0", "no_audio", "1", "0"), ("spk01", "1", "", "0", "0")]
    db.close()


# --------------------------------------------------------------------------- criteria
def test_upper_bound() -> None:
    assert criteria.upper_bound(0, 59, 1, 0.1, 0.95) == pytest.approx(1 - 0.05 ** (1 / 59))
    assert criteria.upper_bound(3, 100, 10, 0.0, 0.95) == pytest.approx(0.0757, abs=1e-3)
    assert criteria.effective_n(150, 30, 0.1) == pytest.approx(150 / 3.9)
    assert criteria.effective_n(150, 30, 1.0) == pytest.approx(5)     # one trial per speaker
    b = [criteria.upper_bound(0, 150, 30, r, 0.95) for r in (0.05, 0.1, 0.2)]
    assert b == sorted(b) and 0 < b[0]
    assert criteria.upper_bound(5, 5, 1, 0.1, 0.95) == 1.0
    n = criteria.max_errors(210, 30, 0.1, 0.95, 0.1)
    assert criteria.upper_bound(n, 210, 30, 0.1, 0.95) <= 0.1
    assert criteria.upper_bound(n + 1, 210, 30, 0.1, 0.95) > 0.1
    assert criteria.max_errors(60, 30, 0.1, 0.95, 0.1) == -1


def test_verdicts() -> None:
    assert criteria.verdict(0, 100, 0.08, 0.1) == "met"
    assert criteria.verdict(5, 100, 0.12, 0.1) == "not_demonstrated"
    assert criteria.verdict(11, 100, 0.2, 0.1) == "not_met"


def test_estimate_icc() -> None:
    spk = np.repeat(np.arange(4), 25)
    assert criteria.estimate_icc(np.zeros(100), spk) is None          # zero errors: not estimable
    assert criteria.estimate_icc((spk == 0).astype(int), spk) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    many = np.repeat(np.arange(400), 25)
    p = rng.beta(0.9, 8.1, 400)                                       # icc = 1 / (0.9 + 8.1 + 1)
    assert criteria.estimate_icc(rng.random(10000) < p[many], many) == pytest.approx(0.1, abs=0.03)


def test_design_table_covers_all_criteria() -> None:
    c = load_config()["criteria"]
    rows = criteria.design_table(c)
    assert len(rows) == len(c["limits"]) * len(c["new_speakers"])
    far = next(r for r in rows if r["id"] == "WN-01" and r["new_speakers"] == 7)
    assert far["n"] == 30 * 7 * 7
    live = load_config()["own_corpus"]["series"][SERIES]["live"]
    assert c["limits"]["WN-02"]["n_per_speaker"] == (
        live["impostor_accounts"] * live["impostor_per_account"])
    assert sum(load_config()["auth"]["test_series"]["targets"].values()) == (
        c["limits"]["WN-09"]["n_per_speaker"])
    assert "| WN-01 |" in criteria.table_md(rows, c)


def test_failed_enrollment_is_left_out_of_impostor_targets() -> None:
    live = {"groups": [["a", "b", "c", "d"]], "impostor_accounts": 3}
    assert live_log.impostor_targets({**live, "not_enrolled": ["c"]}, "a") == ["b", "d"]
    assert live_log.impostor_targets({**live, "not_enrolled": ["c"]}, "d") == ["a", "b"]
