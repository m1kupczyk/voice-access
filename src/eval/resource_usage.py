"""CPU and memory of the running API server, and the state of the computer before a session.

    python -m src.eval.resource_usage watch --run-id <id> --seconds 120 [--config PATH] [--pid N]
    python -m src.eval.resource_usage snapshot --label <session>

`watch` samples a server started separately (this process only reads counters) while attempts are
made, and splits the samples into attempts and idle time using the attempt log. 100 % CPU is one
core. `snapshot` appends available memory, swap and power source to resource_usage.session_log.
Memory compression is on in macOS, so the resident size can be below what the process allocated.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import sqlite3
import subprocess
import time
from collections.abc import Sequence
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from src.config import DEFAULT_CONFIG_PATH, load_api_config
from src.repro import make_run_dir

MB = 1024.0 * 1024.0
SERVER_MODULE = "src.api.main"
FIELDS = ("time", "cpu_percent", "rss_mb", "available_mb", "swap_used_mb", "pageins")


def memory_counters() -> dict[str, float]:
    """MB read back since boot, whole system (macOS vm_stat): from the memory compressor and from
    swap on disk. Empty elsewhere. psutil has neither (its macOS `sin` counts file reads)."""
    if platform.system() != "Darwin":
        return {}
    text = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
    page = int(re.search(r"page size of (\d+) bytes", text).group(1))
    counts = dict(re.findall(r'^"?([A-Za-z -]+)"?:\s+(\d+)\.', text, flags=re.MULTILINE))
    return {"decompressed_mb": int(counts["Decompressions"]) * page / MB,
            "swapped_in_mb": int(counts["Swapins"]) * page / MB}


def find_server() -> psutil.Process:
    """The only running `python -m src.api.main` of this user."""
    found = []
    for p in psutil.process_iter(["cmdline"]):
        if SERVER_MODULE in (p.info["cmdline"] or []):
            found.append(p)
    if len(found) != 1:
        raise SystemExit(f"{len(found)} running API servers found; give --pid")
    return found[0]


def system_state() -> dict[str, Any]:
    """Memory, swap and power source of the computer."""
    mem, swap = psutil.virtual_memory(), psutil.swap_memory()
    battery = psutil.sensors_battery()
    return {"available_mb": mem.available / MB, "memory_percent": mem.percent,
            "swap_used_mb": swap.used / MB, "swap_total_mb": swap.total / MB,
            "on_mains": None if battery is None else battery.power_plugged}


def sample(proc: psutil.Process) -> dict[str, float]:
    """One sample; ffmpeg children are included. cpu_percent covers the time since the last call."""
    info = proc.memory_info()
    cpu, rss = proc.cpu_percent(), info.rss
    for c in proc.children(recursive=True):
        try:
            rss += c.memory_info().rss
        except psutil.Error:   # the decoder has already finished
            continue
    s = system_state()
    return {"time": time.time(), "cpu_percent": cpu, "rss_mb": rss / MB,
            "available_mb": s["available_mb"], "swap_used_mb": s["swap_used_mb"],
            "pageins": float(getattr(info, "pageins", 0))}


def attempt_windows(db_path: str | Path, start: float, end: float) -> list[tuple[float, float]]:
    """(begin, end) of the scored attempts that ended in [start, end]; the database is only read."""
    if not Path(db_path).is_file():
        return []
    with closing(sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True)) as con:
        rows = con.execute("SELECT created_at, latency_s FROM attempts WHERE latency_s IS NOT NULL "
                           "AND created_at BETWEEN ? AND ?", (start, end)).fetchall()
    return [(t - lat, t) for t, lat in rows]


def summarize(samples: Sequence[dict[str, float]], windows: Sequence[tuple[float, float]],
              interval: float) -> dict[str, Any]:
    """Statistics of all samples, those overlapping an attempt and the others."""
    def busy(t: float) -> bool:   # the CPU figure of a sample covers the interval before it
        return any(t >= a and t - interval <= b for a, b in windows)

    def stat(rows: list[dict[str, float]]) -> dict[str, Any]:
        out: dict[str, Any] = {"n_samples": len(rows)}
        for k in ("cpu_percent", "rss_mb", "available_mb", "swap_used_mb"):
            x = [r[k] for r in rows]
            out[k] = {"mean": float(np.mean(x)), "p95": float(np.quantile(x, 0.95)),
                      "min": min(x), "max": max(x)} if x else None
        return out

    on = [r for r in samples if busy(r["time"])]
    return {"n_attempts": len(windows), "all": stat(list(samples)), "during_attempts": stat(on),
            "idle": stat([r for r in samples if not busy(r["time"])]),
            "pageins": samples[-1]["pageins"] - samples[0]["pageins"] if samples else None}


def watch(cfg: dict[str, Any], proc: psutil.Process, seconds: float) -> dict[str, Any]:
    """Sample `proc` for `seconds`; stops early when it exits."""
    interval = float(cfg["resource_usage"]["interval_seconds"])
    proc.cpu_percent()   # starts the CPU counter
    start, samples = time.time(), []
    while time.time() - start < seconds:
        time.sleep(interval)
        try:
            samples.append(sample(proc))
        except psutil.NoSuchProcess:
            break
    windows = attempt_windows(cfg["api"]["db_path"], start, time.time())
    return {"samples": samples, "summary": {
        "interval_seconds": interval, "cpu_count": psutil.cpu_count(),
        "memory_total_mb": psutil.virtual_memory().total / MB, **summarize(samples, windows, interval)}}


def snapshot(cfg: dict[str, Any], label: str) -> dict[str, Any]:
    """Append the state of the computer to the session log and return it."""
    row = {"time": datetime.now(UTC).isoformat(timespec="seconds"), "label": label,
           **{k: round(v, 1) if isinstance(v, float) else v for k, v in system_state().items()}}
    path = Path(cfg["resource_usage"]["session_log"])
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.is_file()
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow(row)
    return row


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="config of the measured server")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("watch")
    w.add_argument("--run-id", required=True)
    w.add_argument("--seconds", type=float, required=True)
    w.add_argument("--pid", type=int, default=None)
    s = sub.add_parser("snapshot")
    s.add_argument("--label", required=True, help="session, e.g. spk02_s1")
    args = ap.parse_args(argv)
    try:
        cfg = load_api_config(args.config)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    if args.cmd == "snapshot":
        row = snapshot(cfg, args.label)
        print(json.dumps(row))
        if row["on_mains"] is False:
            print("WARNING: running on battery; connect the power supply")
        return
    out = watch(cfg, psutil.Process(args.pid) if args.pid else find_server(), args.seconds)
    if not out["samples"]:
        raise SystemExit("the server exited before the first sample")
    run_dir = make_run_dir(cfg, cfg["resource_usage"]["results_experiment"], args.run_id)
    (run_dir / "metrics.json").write_text(json.dumps(out["summary"], indent=2) + "\n",
                                          encoding="utf-8")
    with open(run_dir / "samples.csv", "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        wr.writeheader()
        wr.writerows(out["samples"])
    print(json.dumps(out["summary"], indent=1))
    print(run_dir)


if __name__ == "__main__":
    main()
