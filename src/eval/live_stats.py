"""Live attempt statistics from the API database.

An acceptance test of the running prototype, not a replacement for the offline evaluation:
scenario labels are set by the operator and the attempts are not a controlled trial list.

Run: python -m src.eval.live_stats --out results/live/<run-id>/ [--user-id N] [--db PATH]
     [--config PATH]
     [--block NAME:FIRST-LAST ...] [--exclude ID ...]

--block adds per-block statistics over operator-logged attempt id ranges (inclusive);
--exclude drops invalid attempts from all statistics (attempts.csv keeps the full log).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from src.challenge.pipeline import REJECT_REASONS
from src.eval.metrics import rate_with_ci

UNLABELED = "unlabeled"     # attempts logged before the scenario column existed
OTHER_REASON = "other"      # rejected without a category (reused / foreign challenge, no enrollment)

CSV_COLUMNS = (
    "id", "user_id", "challenge_id", "created_at", "created_at_iso", "scenario", "expected",
    "asr_text", "recognized", "digits_ok", "score", "threshold", "score_ok", "cm_score", "cm_ok",
    "accepted", "decision", "reject_reason", "reason", "latency_s",
    "receive_s", "decode_s", "wait_s", "cm_s", "asr_s", "speaker_s", "duration_s",
    "recording_s", "request_s", "stop_to_decision_s", "click_to_decision_s",
)
SERVER_TIMES = ("receive_s", "decode_s", "wait_s", "cm_s", "asr_s", "speaker_s", "latency_s")
CLIENT_TIMES = ("recording_s", "request_s", "stop_to_decision_s", "click_to_decision_s")


def _mean(xs: list[float]) -> float | None:
    return float(np.mean(xs)) if xs else None


def _median(xs: list[float]) -> float | None:
    return float(np.median(xs)) if xs else None


def scenario_stats(scenario: str, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts, accept rate, speaker score mean/median, mean latency and rejection reasons."""
    scores = [float(r["score"]) for r in rows if r["score"] is not None]
    latencies = [float(r["latency_s"]) for r in rows if r["latency_s"] is not None]
    n_acc = sum(int(r["accepted"]) for r in rows)
    reasons = _reject_reasons(rows)
    return {
        "scenario": scenario, "n_attempts": len(rows), "n_accepted": n_acc,
        "accept_rate": n_acc / len(rows) if rows else None, "n_scored": len(scores),
        "score_mean": _mean(scores), "score_median": _median(scores),
        "latency_mean_s": _mean(latencies), "reject_reasons": reasons,
    }


def _reject_reasons(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    reasons = dict.fromkeys((*REJECT_REASONS, OTHER_REASON), 0)
    for r in rows:
        if not r["accepted"]:
            key = r["reject_reason"] or OTHER_REASON
            reasons[key] = reasons.get(key, 0) + 1
    return reasons


def parse_block(spec: str) -> tuple[str, int, int]:
    """'NAME:FIRST-LAST' -> (name, first, last); attempt id range, inclusive."""
    try:
        name, rng = spec.rsplit(":", 1)
        first, last = (int(x) for x in rng.split("-"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"block must be NAME:FIRST-LAST, got {spec!r}") from None
    if not name or first > last:
        raise argparse.ArgumentTypeError(f"invalid block {spec!r}")
    return name, first, last


def block_stats(name: str, first: int, last: int, rows: Sequence[Mapping[str, Any]],
                level: float, excluded: Sequence[int] = ()) -> dict[str, Any]:
    """Statistics of the attempts with first <= id <= last (rows already exclude `excluded`).

    accepted: final decision; cm_accepted: CM said bona fide (cm_ok);
    would_pass_without_cm: digits_ok and score_ok, i.e. the decision with the CM removed.
    Rates carry exact Clopper-Pearson CIs (None when the block is empty).
    """
    rs = [r for r in rows if first <= int(r["id"]) <= last]
    n = len(rs)
    acc = [int(r["id"]) for r in rs if r["accepted"]]
    cm_acc = [int(r["id"]) for r in rs if r["cm_ok"]]
    no_cm = [int(r["id"]) for r in rs if r["digits_ok"] and r["score_ok"]]
    labels: dict[str, int] = {}
    for r in rs:
        key = r["scenario"] or UNLABELED
        labels[key] = labels.get(key, 0) + 1

    def rate(ids: list[int]) -> dict[str, Any] | None:
        return rate_with_ci(len(ids), n, level) if n else None

    return {
        "block": name, "first_id": first, "last_id": last,
        "excluded_ids": sorted(i for i in excluded if first <= i <= last),
        "n_attempts": n, "scenario_labels": labels,
        "n_cm_scored": sum(r["cm_score"] is not None for r in rs),
        "accepted": rate(acc), "accepted_ids": acc,
        "cm_accepted": rate(cm_acc), "cm_accepted_ids": cm_acc,
        "would_pass_without_cm": rate(no_cm), "would_pass_without_cm_ids": no_cm,
        "reject_reasons": _reject_reasons(rs),
    }


def cm_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Current api.replay settings and the CM threshold the API would use (no model load)."""
    r = dict(cfg["api"]["replay"])
    threshold = r.get("threshold")
    if r.get("enabled") and threshold is None and r.get("model_path"):
        mp = Path(r["model_path"])
        mp = mp / "metrics.json" if mp.is_dir() else mp
        if mp.is_file():
            with open(mp, encoding="utf-8") as f:
                m = json.load(f)
            threshold = m["splits"][r["split"]]["detectors"][r["detector"]]["threshold"]
    return {**r, "threshold_used": threshold,
            "note": "read from config.yaml at stats time, not stored per attempt"}


def aggregate(rows: Iterable[Mapping[str, Any]], scenarios: Sequence[str]) -> dict[str, Any]:
    """Per-scenario statistics; configured scenarios always appear, unknown labels are appended."""
    groups: dict[str, list[Mapping[str, Any]]] = {s: [] for s in scenarios}
    for r in rows:
        groups.setdefault(r["scenario"] or UNLABELED, []).append(r)
    per = [scenario_stats(s, rs) for s, rs in groups.items()]
    return {"n_attempts": sum(p["n_attempts"] for p in per), "scenarios": per}


def enrollment_stats(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Recordings offered as enrollments: rejected by the quality check, reasons, accounts.

    `n_accounts_without_success` counts names whose every recording was rejected. Aggregate counts
    only; the names stay in the database.
    """
    rows = list(rows)
    ok = {r["name"] for r in rows if r["accepted"]}

    def count(field: str) -> dict[str, int]:
        return dict(sorted(Counter(x for r in rows for x in r[field].split(",") if x).items()))

    return {"n_recordings": len(rows), "n_rejected": sum(not r["accepted"] for r in rows),
            "reasons": count("reasons"), "warnings": count("warnings"),
            "n_accounts": len({r["name"] for r in rows}),
            "n_accounts_without_success": len({r["name"] for r in rows} - ok)}


def timing_stats(rows: Iterable[Mapping[str, Any]],
                 timings: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Mean, median, p95 and maximum of every measured time (s) over scored attempts.

    `n` differs between times: attempts logged before a time existed, or whose browser did not
    report, lack it. transfer_s = request_s - latency_s: sending, queueing and the answer.
    """
    scored = [dict(r) for r in rows if dict(r).get("latency_s") is not None]
    client = {int(t["attempt_id"]): dict(t) for t in timings}
    for r in scored:
        c = client.get(int(r["id"]), {})
        r.update({k: c.get(k) for k in CLIENT_TIMES})
        r["transfer_s"] = c["request_s"] - r["latency_s"] if c else None

    def stat(key: str) -> dict[str, Any]:
        x = [float(r[key]) for r in scored if r.get(key) is not None]
        return {"n": len(x), "mean": _mean(x), "median": _median(x),
                "p95": float(np.quantile(x, 0.95)) if x else None, "max": max(x, default=None)}

    return {"n_scored": len(scored), "server": {k: stat(k) for k in SERVER_TIMES},
            "browser": {k: stat(k) for k in (*CLIENT_TIMES, "transfer_s")}}


def attempts_csv(rows: Iterable[Mapping[str, Any]],
                 timings: Iterable[Mapping[str, Any]] = ()) -> str:
    """Attempt metadata, scores, ASR text, decision and times as CSV (the DB never holds audio)."""
    client = {int(t["attempt_id"]): t for t in timings}
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for r in rows:
        d = dict(r)
        if int(d["id"]) in client:
            d.update({k: client[int(d["id"])][k] for k in CLIENT_TIMES})
        d["created_at_iso"] = datetime.fromtimestamp(float(d["created_at"]), UTC).isoformat()
        d["decision"] = "accepted" if d["accepted"] else "rejected"
        w.writerow(d)
    return buf.getvalue()


def main(argv: Sequence[str] | None = None) -> None:
    from src.api.db import Database
    from src.config import DEFAULT_CONFIG_PATH, load_api_config
    from src.repro import git_commit_hash

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", required=True, type=Path, help="output dir, e.g. results/live/<run-id>/")
    p.add_argument("--db", default=None, help="SQLite path (default: api.db_path)")
    p.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="e.g. a rehearsal config")
    p.add_argument("--user-id", type=int, default=None, help="only attempts of this user")
    p.add_argument("--block", action="append", type=parse_block, default=[],
                   metavar="NAME:FIRST-LAST", help="per-block stats over an attempt id range")
    p.add_argument("--exclude", action="append", type=int, default=[], metavar="ID",
                   help="attempt id left out of all statistics (invalid attempt)")
    args = p.parse_args(argv)
    try:
        cfg = load_api_config(args.config)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    db_path = args.db or cfg["api"]["db_path"]
    names = [b[0] for b in args.block]
    if len(set(names)) != len(names):
        p.error(f"duplicate block names: {names}")

    if not Path(db_path).is_file():
        raise SystemExit(f"database not found: {db_path}")
    db = Database(db_path)
    try:
        rows = db.list_attempts(args.user_id)
        enrollments = db.list_enrollments()
        timings = db.list_client_timings()
    finally:
        db.close()

    missing = sorted(set(args.exclude) - {int(r["id"]) for r in rows})
    if missing:
        raise SystemExit(f"--exclude ids not in the attempts: {missing}")
    excluded = sorted(set(args.exclude))
    kept = [r for r in rows if int(r["id"]) not in excluded]
    level = float(cfg["eval"]["rate_ci"]["level"])

    args.out.mkdir(parents=True, exist_ok=False)
    stats = {
        "kind": "live_acceptance_test",
        "note": "operator-labelled live attempts; not a replacement for the offline evaluation",
        "generated_at": datetime.now(UTC).isoformat(), "db_path": str(db_path),
        "user_id": args.user_id, "git_commit": git_commit_hash(),
        "replay_cm": cm_config(cfg),
        "excluded_ids": excluded, "n_attempts_logged": len(rows),
        **aggregate(kept, cfg["api"]["scenarios"]),
        "timing": timing_stats(kept, timings),
        "enrollment": enrollment_stats(enrollments),   # all accounts, also with --user-id
    }
    if args.block:
        stats["rate_ci_level"] = level
        stats["blocks"] = [block_stats(n, a, b, kept, level, excluded) for n, a, b in args.block]
    with open(args.out / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    with open(args.out / "attempts.csv", "w", encoding="utf-8", newline="") as f:
        f.write(attempts_csv(rows, timings))
    print(f"{stats['n_attempts']} attempts -> {args.out}")


if __name__ == "__main__":
    main()
