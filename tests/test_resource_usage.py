"""Resource sampling: split into attempts and idle, session log."""

from __future__ import annotations

import csv
import os
import sqlite3
from pathlib import Path

import psutil
import pytest

from src.eval import resource_usage as ru


def row(t: float, cpu: float) -> dict[str, float]:
    return {"time": t, "cpu_percent": cpu, "rss_mb": 100.0, "available_mb": 1.0,
            "swap_used_mb": 2.0, "pageins": t}


def test_samples_are_split_by_attempts() -> None:
    s = ru.summarize([row(t, c) for t, c in ((1, 5), (2, 300), (3, 350), (4, 5), (5, 6))],
                     [(1.2, 2.9)], 1.0)
    assert s["n_attempts"] == 1 and s["pageins"] == 4
    assert s["during_attempts"]["n_samples"] == 2 and s["idle"]["n_samples"] == 3
    assert s["during_attempts"]["cpu_percent"]["mean"] == 325 and s["idle"]["cpu_percent"]["max"] == 6
    assert ru.summarize([row(1, 5)], [], 1.0)["during_attempts"]["cpu_percent"] is None


def test_attempt_windows_read_only(tmp_path: Path) -> None:
    db = tmp_path / "a.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE attempts (created_at REAL, latency_s REAL)")
    con.executemany("INSERT INTO attempts VALUES (?, ?)", [(10, 2), (11, None), (99, 1)])
    con.commit()
    con.close()
    assert ru.attempt_windows(db, 0, 50) == [(8.0, 10.0)]
    assert ru.attempt_windows(tmp_path / "none.db", 0, 50) == []


def test_watch_this_process(tmp_path: Path) -> None:
    cfg = {"resource_usage": {"interval_seconds": 0.05}, "api": {"db_path": tmp_path / "none.db"}}
    out = ru.watch(cfg, psutil.Process(os.getpid()), 0.2)
    assert out["samples"] and out["summary"]["all"]["rss_mb"]["max"] > 1


def test_snapshot_appends(tmp_path: Path) -> None:
    cfg = {"resource_usage": {"session_log": str(tmp_path / "d" / "log.csv")}}
    ru.snapshot(cfg, "a")
    ru.snapshot(cfg, "b")
    with open(tmp_path / "d" / "log.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["label"] for r in rows] == ["a", "b"] and float(rows[0]["available_mb"]) > 0


def test_ambiguous_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(psutil, "process_iter", lambda _: iter(()))
    with pytest.raises(SystemExit, match="0 running"):
        ru.find_server()


def test_memory_counters_read_vm_stat(monkeypatch: pytest.MonkeyPatch) -> None:
    text = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
            "Decompressions:                   128.\nSwapins:                           64.\n")
    monkeypatch.setattr(ru.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(ru.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": text}))
    assert ru.memory_counters() == {"decompressed_mb": 2.0, "swapped_in_mb": 1.0}
    monkeypatch.setattr(ru.platform, "system", lambda: "Linux")
    assert ru.memory_counters() == {}
