"""Live attempt statistics: reason categories, aggregation, CSV export, DB migration, CLI."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from src.api.db import Database
from src.challenge.pipeline import REJECT_REASONS, rejection_reason
from src.eval.live_stats import (
    CSV_COLUMNS,
    OTHER_REASON,
    UNLABELED,
    aggregate,
    attempts_csv,
    block_stats,
    main,
    parse_block,
)

SCENARIOS = ["genuine", "wrong_digits", "impostor", "replay"]


def row(scenario: str | None, accepted: bool, score: float | None = None,
        latency: float | None = None, reason: str | None = None, **kw: Any) -> dict[str, Any]:
    return {"scenario": scenario, "accepted": int(accepted), "score": score,
            "latency_s": latency, "reject_reason": reason, **kw}


@pytest.mark.parametrize("digits_ok,score_ok,cm_ok,expected", [
    (True, True, True, None),
    (True, False, True, "speaker"),
    (False, True, True, "digits"),
    (False, False, True, "both"),
    (True, True, False, "replay_cm"),
    (False, False, False, "replay_cm"),
])
def test_rejection_reason(digits_ok: bool, score_ok: bool, cm_ok: bool,
                          expected: str | None) -> None:
    assert rejection_reason(digits_ok, score_ok, cm_ok) == expected
    assert expected is None or expected in REJECT_REASONS


def test_aggregate() -> None:
    rows = [
        row("genuine", True, 0.8, 1.0),
        row("genuine", True, 0.6, 2.0),
        row("genuine", False, 0.1, 3.0, "speaker"),
        row("genuine", False, None, None, "expired"),
        row("impostor", False, 0.2, 1.0, "speaker"),
        row("impostor", False, 0.3, 2.0, "both"),
        row("wrong_digits", False, 0.9, 4.0, "digits"),
        row(None, False, None, None, None),
    ]
    out = aggregate(rows, SCENARIOS)
    assert out["n_attempts"] == len(rows)
    by = {s["scenario"]: s for s in out["scenarios"]}
    assert list(by) == [*SCENARIOS, UNLABELED]

    g = by["genuine"]
    assert (g["n_attempts"], g["n_accepted"], g["n_scored"]) == (4, 2, 3)
    assert g["accept_rate"] == pytest.approx(0.5)
    assert g["score_mean"] == pytest.approx(0.5)
    assert g["score_median"] == pytest.approx(0.6)
    assert g["latency_mean_s"] == pytest.approx(2.0)
    assert g["reject_reasons"] == {"speaker": 1, "digits": 0, "both": 0, "expired": 1,
                                   "replay_cm": 0, OTHER_REASON: 0}

    imp = by["impostor"]
    assert imp["accept_rate"] == 0.0 and imp["score_median"] == pytest.approx(0.25)
    assert imp["reject_reasons"]["speaker"] == 1 and imp["reject_reasons"]["both"] == 1

    r = by["replay"]
    assert r["n_attempts"] == 0 and r["accept_rate"] is None and r["score_mean"] is None
    assert by[UNLABELED]["reject_reasons"][OTHER_REASON] == 1


def att(i: int, accepted: bool, digits_ok: bool, score_ok: bool, cm_ok: bool | None,
        reason: str | None = None, scenario: str = "replay") -> dict[str, Any]:
    return row(scenario, accepted, 0.5, 1.0, reason, id=i, digits_ok=int(digits_ok),
               score_ok=int(score_ok), cm_ok=None if cm_ok is None else int(cm_ok),
               cm_score=None if cm_ok is None else (2.0 if cm_ok else -1.0))


def test_parse_block() -> None:
    assert parse_block("replay_B:32-52") == ("replay_B", 32, 52)
    assert parse_block("a:b:7-7") == ("a:b", 7, 7)
    for bad in ("x", "x:5", "x:9-3", ":1-2", "x:a-b"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_block(bad)


def test_block_stats() -> None:
    rows = [
        att(1, True, True, True, True, scenario="genuine"),       # outside block
        att(2, False, True, True, False, "replay_cm"),             # would pass without CM
        att(3, True, True, True, True),                            # accepted
        att(4, False, True, False, True, "speaker"),               # CM pass, speaker fail
        att(5, False, False, False, False, "replay_cm"),
        att(7, False, False, True, False, "replay_cm", scenario="genuine"),
    ]
    b = block_stats("B", 2, 7, rows, 0.95, excluded=[1, 6])
    assert b["n_attempts"] == 5 and b["excluded_ids"] == [6]
    assert b["scenario_labels"] == {"replay": 4, "genuine": 1}
    assert b["accepted"]["k"] == 1 and b["accepted"]["n"] == 5 and b["accepted_ids"] == [3]
    assert b["cm_accepted_ids"] == [3, 4] and b["cm_accepted"]["rate"] == pytest.approx(0.4)
    assert b["would_pass_without_cm_ids"] == [2, 3]
    assert b["reject_reasons"]["replay_cm"] == 3 and b["reject_reasons"]["speaker"] == 1
    lo, hi = b["accepted"]["ci"]
    assert lo == pytest.approx(0.0050508, abs=1e-6) and hi == pytest.approx(0.7164179, abs=1e-6)
    empty = block_stats("E", 100, 200, rows, 0.95)
    assert empty["n_attempts"] == 0 and empty["accepted"] is None
    no_cm = block_stats("G", 1, 1, [att(1, True, True, True, None)], 0.95)
    assert no_cm["n_cm_scored"] == 0 and no_cm["cm_accepted"]["k"] == 0


def test_attempts_csv() -> None:
    rows = [row("genuine", True, 0.7, 1.5, None, id=1, user_id=1, created_at=0.0,
                asr_text="jeden dwa", vector=b"\0")]
    text = attempts_csv(rows)
    parsed = list(csv.DictReader(io.StringIO(text)))
    assert tuple(parsed[0]) == CSV_COLUMNS
    assert parsed[0]["decision"] == "accepted" and parsed[0]["scenario"] == "genuine"
    assert parsed[0]["created_at_iso"].startswith("1970-01-01T00:00:00")
    assert "vector" not in parsed[0] and not any("audio" in c for c in CSV_COLUMNS)


OLD_ATTEMPTS = """
CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE,
                    created_at REAL NOT NULL);
CREATE TABLE attempts (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL,
    challenge_id INTEGER, created_at REAL NOT NULL, expected TEXT, asr_text TEXT,
    recognized TEXT, digits_ok INTEGER, score REAL, threshold REAL, score_ok INTEGER,
    cm_score REAL, cm_ok INTEGER, accepted INTEGER NOT NULL, reason TEXT, latency_s REAL);
INSERT INTO users (name, created_at) VALUES ('spk01', 0);
INSERT INTO attempts (user_id, created_at, accepted, score) VALUES (1, 0, 1, 0.9);
"""


def test_migrates_existing_db(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as c:
        c.executescript(OLD_ATTEMPTS)
    for _ in range(2):  # idempotent
        db = Database(path)
        rows = db.list_attempts()
        db.close()
    assert len(rows) == 1 and rows[0]["score"] == 0.9
    assert rows[0]["scenario"] is None and rows[0]["reject_reason"] is None
    by = {s["scenario"]: s for s in aggregate(rows, SCENARIOS)["scenarios"]}
    assert by[UNLABELED]["n_accepted"] == 1


def test_cli(tmp_path: Path) -> None:
    path = tmp_path / "api.db"
    db = Database(path)
    uid = db.create_user("spk01", 0.0)
    db.log_attempt(user_id=uid, created_at=1.0, accepted=0, score=0.1, latency_s=1.0,
                   scenario="impostor", reject_reason="speaker", asr_text="jeden")
    db.close()
    out = tmp_path / "live" / "run1"
    main(["--out", str(out), "--db", str(path)])
    stats = json.loads((out / "stats.json").read_text())
    assert stats["kind"] == "live_acceptance_test" and stats["n_attempts"] == 1
    imp = next(s for s in stats["scenarios"] if s["scenario"] == "impostor")
    assert imp["reject_reasons"]["speaker"] == 1
    lines = (out / "attempts.csv").read_text().splitlines()
    assert len(lines) == 2 and "impostor" in lines[1]
    assert stats["excluded_ids"] == [] and "blocks" not in stats
    with pytest.raises(FileExistsError):
        main(["--out", str(out), "--db", str(path)])
    with pytest.raises(SystemExit):
        main(["--out", str(tmp_path / "x"), "--db", str(tmp_path / "missing.db")])


def test_cli_blocks_exclude(tmp_path: Path) -> None:
    path = tmp_path / "api.db"
    db = Database(path)
    uid = db.create_user("spk01", 0.0)
    for i in range(4):
        db.log_attempt(user_id=uid, created_at=float(i), accepted=int(i == 0), score=0.9,
                       latency_s=1.0, scenario="genuine" if i < 2 else "replay",
                       digits_ok=1, score_ok=1, cm_score=1.0, cm_ok=int(i == 0),
                       reject_reason=None if i == 0 else "replay_cm")
    db.close()
    out = tmp_path / "run"
    main(["--out", str(out), "--db", str(path), "--block", "G:1-2", "--block", "B:3-4",
          "--exclude", "4"])
    stats = json.loads((out / "stats.json").read_text())
    assert stats["excluded_ids"] == [4] and stats["n_attempts"] == 3
    assert stats["n_attempts_logged"] == 4
    by = {b["block"]: b for b in stats["blocks"]}
    assert by["G"]["accepted"]["k"] == 1 and by["G"]["n_attempts"] == 2
    assert by["B"]["n_attempts"] == 1 and by["B"]["excluded_ids"] == [4]
    assert by["B"]["would_pass_without_cm"]["k"] == 1 and by["B"]["cm_accepted"]["k"] == 0
    assert len((out / "attempts.csv").read_text().splitlines()) == 5  # full log
    with pytest.raises(SystemExit):
        main(["--out", str(tmp_path / "x"), "--db", str(path), "--exclude", "99"])
    with pytest.raises(SystemExit):
        main(["--out", str(tmp_path / "y"), "--db", str(path), "--block", "G:1-2",
              "--block", "G:3-4"])
