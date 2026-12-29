"""Deletion of one person's data, on temporary files and databases only."""

from __future__ import annotations

import copy
import csv
import json
import shutil
import sqlite3
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.api.auth import write_audit
from src.api.db import Database
from src.api.template_crypto import TemplateCipher
from src.config import load_config
from src.data import delete_person as dp
from src.data.own import series_config
from src.eval.live_log import COLUMNS

T0 = 1_800_000_000.0


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fill_db(path: Path, cipher: TemplateCipher) -> dict[str, int]:
    """Accounts spk02 and spk03, attempts on both and audit entries."""
    path.parent.mkdir(parents=True, exist_ok=True)
    db = Database(path, cipher)
    ids = {n: db.create_user(n, T0) for n in ("spk02", "spk03")}
    for n, uid in ids.items():
        db.add_embedding(uid, "m", np.ones(4, np.float32), T0)
        db.log_enrollment(n, "enroll", T0, [], [], {})
        write_audit(db, T0, None, "admin", "create_user", f"user:{uid}", new={"name": n})
        write_audit(db, T0, None, "admin", "enroll_request_reject", f"user:{uid}",
                    new={"note": f"private note about {n}"})
    for i in range(4):   # 1, 3 on spk02; 2, 4 on spk03
        db.log_attempt(user_id=ids["spk02" if i % 2 == 0 else "spk03"], created_at=T0 + i + 0.4,
                       accepted=0, latency_s=1.0)
    db.close()
    return ids


@pytest.fixture
def world(tmp_path: Path, cipher: TemplateCipher, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Series data of spk02 and spk03 under tmp_path; returns the series config."""
    base = copy.deepcopy(load_config())
    base["paths"].update(own_root=str(tmp_path / "data/own"), results_dir=str(tmp_path / "results"),
                         manifests_dir=str(tmp_path / "data/manifests"))
    base["api"]["db_path"] = str(tmp_path / "data/api/main.db")
    base["own_corpus"]["series"]["multi1"]["root"] = str(tmp_path / "data/own_multi1")
    base["resource_usage"]["session_log"] = str(tmp_path / "data/manifests/multi1_resources.csv")
    base["delete_person"]["reports_dir"] = str(tmp_path / "data/reports")
    root = tmp_path / "data/own_multi1"
    for spk in ("spk02", "spk03", "spk020"):
        (root / spk / "s1").mkdir(parents=True)
        (root / spk / "s1/digits_01.wav").write_bytes(b"x")
    index = [{"speaker_id": s, "path": f"{s}/s1/digits_01.wav"} for s in ("spk02", "spk03", "spk020")]
    write_csv(root / "recordings.csv", index)
    write_csv(root / "recordings.bak.csv", index)
    write_csv(tmp_path / "data/manifests/multi1_own_manifest.csv", index)
    write_csv(tmp_path / "data/manifests/own_manifest.csv", index)   # first corpus
    write_csv(tmp_path / "data/manifests/multi1_resources.csv",
              [{"time": "t", "label": f"{s}_s1"} for s in ("spk02", "spk03")])

    def entry(i: int, speaker: str, claimed: str) -> dict[str, Any]:
        at = datetime.fromtimestamp(T0 + i - 1).astimezone().isoformat(timespec="seconds")
        return dict.fromkeys(COLUMNS, "") | {"attempt_id": i, "speaker": speaker,
                                             "claimed": claimed, "attempt_at": at}

    write_csv(root / "live_log.csv", [entry(1, "spk02", "spk02"), entry(2, "spk02", "spk03"),
                                      entry(3, "spk03", "spk02"), entry(4, "spk03", "spk03")])
    ids = fill_db(tmp_path / "data/api/main.db", cipher)
    shutil.copy(tmp_path / "data/api/main.db", tmp_path / "data/api/main.plaintext-1.db")
    run = tmp_path / "results/ecapa/multi1_main"
    run.mkdir(parents=True)
    (run / "metrics.json").write_text("{}")
    (run / "scores.csv").write_text("speaker\nspk02\n")
    (run / "tracked.md").write_text("aggregate")
    first = tmp_path / "results/ecapa/own_spk02"
    first.mkdir()
    (first / "scores.csv").write_text("published")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", str(run / "tracked.md")], cwd=tmp_path, check=True)
    monkeypatch.setattr(dp, "load_api_config", lambda _: copy.deepcopy(base))
    monkeypatch.setattr(dp, "server_running", lambda: False)
    cfg = series_config(base, "multi1")
    cfg["paths"]["first_own_root"] = base["paths"]["own_root"]
    return {"cfg": cfg, "tmp": tmp_path, "root": root, "run": run, "ids": ids, "first": first}


ARGS = ["--series", "multi1", "--speaker", "spk02"]


def state(tmp: Path) -> dict[str, bytes]:
    return {str(p): p.read_bytes() for p in sorted(tmp.rglob("*"))
            if p.is_file() and ".git" not in p.parts}


def test_preview_changes_nothing(world: dict[str, Any], capsys: pytest.CaptureFixture[str]) -> None:
    before = state(world["tmp"])
    assert dp.main(ARGS) == 0
    assert state(world["tmp"]) == before
    out = capsys.readouterr().out
    assert "attempts_on_other_accounts 1" in out and "Preview only" in out


@pytest.mark.parametrize("typed", ["", "spk03", "yes", "SPK02"])
def test_wrong_confirmation_changes_nothing(world: dict[str, Any], typed: str,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    before = state(world["tmp"])
    monkeypatch.setattr("builtins.input", lambda _: typed)
    assert dp.main([*ARGS, "--delete"]) == 1
    assert state(world["tmp"]) == before


def test_deletes_everything_of_one_person(world: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
                                          capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr("builtins.input", lambda _: "spk02")
    assert dp.main([*ARGS, "--delete"]) == 0
    root, tmp = world["root"], world["tmp"]
    assert not (root / "spk02").exists() and (root / "spk03/s1/digits_01.wav").exists()
    assert (root / "spk020/s1/digits_01.wav").exists()   # not a prefix match
    for f in (root / "recordings.csv", root / "recordings.bak.csv",
              tmp / "data/manifests/multi1_own_manifest.csv"):
        assert [r["speaker_id"] for r in read_csv(f)] == ["spk03", "spk020"]
    assert [r["attempt_id"] for r in read_csv(root / "live_log.csv")] == ["4"]
    assert len(read_csv(tmp / "data/manifests/multi1_resources.csv")) == 1
    # untouched: first corpus, tracked and aggregate files
    assert len(read_csv(tmp / "data/manifests/own_manifest.csv")) == 3
    assert (world["first"] / "scores.csv").exists()
    assert sorted(p.name for p in world["run"].iterdir()) == ["metrics.json", "tracked.md"]
    for name in ("main.db", "main.plaintext-1.db"):
        path = tmp / "data/api" / name
        assert b"spk02" not in path.read_bytes()
        with sqlite3.connect(path) as con:
            assert con.execute("SELECT name FROM users").fetchall() == [("spk03",)]
            assert con.execute("SELECT id FROM attempts").fetchall() == [(4,)]
            assert con.execute("SELECT COUNT(*) FROM embeddings").fetchone() == (1,)
            assert con.execute("SELECT name FROM enroll_attempts").fetchall() == [("spk03",)]
            audit = con.execute("SELECT action, target, new_value FROM audit_log ORDER BY id")
            rows = audit.fetchall()
        assert len(rows) == 4   # anonymized, not deleted
        assert rows[0] == ("create_user", dp.REMOVED, None)
        assert rows[1] == ("enroll_request_reject", dp.REMOVED, None)
        assert json.loads(rows[2][2]) == {"name": "spk03"}
    report = next((tmp / "data/reports").iterdir())
    text = report.name + report.read_text()
    assert "spk02" not in text and str(world["ids"]["spk02"]) + '"' not in text
    r = json.loads(report.read_text())
    assert r["still_named_in"] == [] and r["to_do_by_hand"]
    assert r["deleted"]["accounts"] == 2 and r["deleted"]["attempts_on_other_accounts"] == 2
    assert "spk02" not in capsys.readouterr().out.split('"generated_at"')[1]
    assert dp.main([*ARGS, "--delete"]) == 0   # nothing left, no question asked
    assert "Nothing found." in capsys.readouterr().out


def test_interrupted_run_is_finished_by_the_next(world: dict[str, Any],
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    clean, calls = dp.clean_database, []

    def fail_on_second(path: Path, *a: Any) -> None:
        calls.append(path)
        if len(calls) == 2:
            raise sqlite3.OperationalError("disk full")
        clean(path, *a)

    monkeypatch.setattr("builtins.input", lambda _: "spk02")
    monkeypatch.setattr(dp, "clean_database", fail_on_second)
    assert dp.main([*ARGS, "--delete"]) == 2
    assert len(read_csv(world["root"] / "live_log.csv")) == 4   # still names the attempts
    monkeypatch.setattr(dp, "clean_database", clean)
    assert dp.main([*ARGS, "--delete"]) == 0
    assert dp.leftovers(world["cfg"], "spk02") == []


def test_attempt_numbers_of_another_database_do_not_match(world: dict[str, Any],
                                                          cipher: TemplateCipher) -> None:
    other = world["tmp"] / "data/api/rehearsal.db"
    fill_db(other, cipher)
    with sqlite3.connect(other) as con:
        con.execute("UPDATE attempts SET created_at = created_at + 5000")
    p = dp.make_plan(world["cfg"], "spk02", "spk02")
    assert p.databases[other]["attempts_on_other_accounts"] == 0


def test_account_already_deleted_in_the_panel(world: dict[str, Any], cipher: TemplateCipher) -> None:
    path = world["tmp"] / "data/api/main.db"
    db = Database(path, cipher)
    db.delete_user(world["ids"]["spk02"])
    db.close()
    c = dp.make_plan(world["cfg"], "spk02", "spk02").databases[path]
    assert c["accounts"] == 0 and c["audit_entries_to_anonymize"] == 2


def test_refusals(world: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
                  capsys: pytest.CaptureFixture[str]) -> None:
    before = state(world["tmp"])
    assert dp.main(["--series", "multi1", "--speaker", "../own"]) == 2
    assert dp.main(["--series", "nope", "--speaker", "spk02"]) == 2
    monkeypatch.setattr(dp, "server_running", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "spk02")
    assert dp.main([*ARGS, "--delete"]) == 2
    assert "stop the API server" in capsys.readouterr().out
    assert state(world["tmp"]) == before


def test_first_corpus_and_loose_files_are_reported(world: dict[str, Any]) -> None:
    (Path(world["cfg"]["paths"]["first_own_root"]) / "spk02").mkdir(parents=True)
    (world["root"] / "_rejected").mkdir()
    (world["root"] / "_rejected/digits_03.wav").write_bytes(b"x")
    notes = " ".join(dp.make_plan(world["cfg"], "spk02", "spk02").notes)
    assert "first corpus" in notes and "1 rejected recordings" in notes
