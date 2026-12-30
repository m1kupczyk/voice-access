"""Operator log of live attempts of a series: who spoke, attack block, validity.

The API stores the claimed account only, so the person speaking and the validity of an attempt are
noted here right after it. Start one log per speaker and block. Every new attempt is shown with its
number, time and scenario, never with its result; then press Enter if it was valid or type a reason
from the closed list (own_corpus.series.<id>.live.invalid_reasons).

`expired` of a numbered attempt comes from the database only. Digits that ran out before anything was
sent, and silent recordings, leave no attempt: type `expired` or `no_audio` while nothing waits.

    python -m src.eval.live_log --series multi1 --speaker spk02 --block genuine --first-after-start
    python -m src.eval.live_log --series multi1 --speaker spk02 --block replay_challenge \
        --playback phone --distance 20

The attempts database is opened read-only. `late` = 1 if a newer attempt already existed when the
entry was written; the analysis does not accept a late exclusion.
"""

from __future__ import annotations

import argparse
import csv
import select
import sqlite3
import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import DEFAULT_CONFIG_PATH, load_config
from src.data.own import series_config

COLUMNS = ("attempt_id", "speaker", "claimed", "block", "playback", "distance", "valid", "reason",
           "late", "first_after_start", "attempt_at", "logged_at")
EXPIRED = "expired"
TECHNICAL = "technical"      # refused before scoring for another reason, e.g. digits already used


def impostor_targets(live: dict[str, Any], speaker: str) -> list[str]:
    """Accounts `speaker` attacks: the next `impostor_accounts` of the group, cyclically.

    Within a group every account is attacked equally often, by that many different speakers.
    Accounts in live["not_enrolled"] (failed enrollment) are left out and not replaced.
    """
    out = live.get("not_enrolled", ())
    n = int(live["impostor_accounts"])
    for g in live["groups"]:
        if speaker in g:
            if len(g) <= n:
                raise ValueError(f"group of {speaker} needs more than {n} speakers, has {len(g)}")
            i = g.index(speaker)
            return [t for k in range(1, n + 1) if (t := g[(i + k) % len(g)]) not in out]
    raise ValueError(f"{speaker} is in no group (own_corpus.series.*.live.groups)")


def query(db_path: str | Path, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    """Read-only query on the API database."""
    uri = f"{Path(db_path).resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as con:
        con.row_factory = sqlite3.Row
        return [dict(r) for r in con.execute(sql, params)]


def enrolled_accounts(db_path: str | Path) -> set[str]:
    """Names of accounts with at least one voice template."""
    return {r["name"] for r in query(
        db_path, "SELECT DISTINCT u.name FROM users u JOIN embeddings e ON e.user_id = u.id")}


def attempts_after(db_path: str | Path, attempt_id: int) -> list[dict[str, Any]]:
    """Operator attempts with a larger id, oldest first, with the claimed account name."""
    return query(db_path, "SELECT a.id, a.scenario, a.created_at, a.score, a.reject_reason, "
                          "u.name AS claimed FROM attempts a JOIN users u ON u.id = a.user_id "
                          "WHERE a.id > ? AND a.source = 'operator' ORDER BY a.id", (attempt_id,))


def last_id(db_path: str | Path) -> int:
    """Largest attempt id in the database (0 if none)."""
    return int(query(db_path, "SELECT COALESCE(MAX(id), 0) AS m FROM attempts")[0]["m"])


def setup_error(a: dict[str, Any], speaker: str, block: str, live: dict[str, Any]) -> str | None:
    """Why the attempt does not fit the block (scenario label or account); None if it does."""
    if a["scenario"] != live["blocks"][block]:
        return f"label '{a['scenario']}', block '{block}' needs '{live['blocks'][block]}'"
    allowed = impostor_targets(live, speaker) if block == "impostor" else [speaker]
    if a["claimed"] not in allowed:
        return f"account {a['claimed']}, expected {' / '.join(allowed)}"
    return None


def append(path: Path, row: dict[str, Any]) -> None:
    """Append one entry, writing the header for a new file."""
    new = not path.is_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


def read_line(seconds: float) -> str | None:
    """One line typed by the operator, None if nothing was typed for `seconds`."""
    if not select.select([sys.stdin], [], [], seconds)[0]:
        return None
    line = sys.stdin.readline()
    if not line:
        raise EOFError
    return line.strip()


def describe(a: dict[str, Any]) -> str:
    """Number, time, scenario and account of an attempt; never a score, a decision or a reason."""
    at = datetime.fromtimestamp(a["created_at"]).astimezone()
    return f"#{a['id']}, {at:%H:%M:%S}, scenario {a['scenario']}, account {a['claimed']}"


def reason_of(a: dict[str, Any], ans: str, speaker: str, block: str, live: dict[str, Any]) -> str:
    """Reason to store for an attempt: facts of the database first, then the operator's word."""
    if a["reject_reason"] == EXPIRED:
        return EXPIRED
    if a["score"] is None:
        return ans or TECHNICAL
    if err := setup_error(a, speaker, block, live):
        print(f"  #{a['id']}: {err} -> wrong_setup")
        return "wrong_setup"
    return ans


def run_block(db_path: str | Path, out: Path, live: dict[str, Any], speaker: str, block: str,
              playback: str, distance: str, first_after_start: bool) -> int:
    """Interactive loop over the new attempts of one block; returns the number of valid ones."""
    reasons = live["invalid_reasons"]
    seen, n_valid, first = last_id(db_path), 0, first_after_start
    base = {"speaker": speaker, "block": block, "playback": playback, "distance": distance}

    def now() -> str:
        return datetime.now().astimezone().isoformat(timespec="seconds")

    def known(ans: str) -> bool:
        if ans and ans not in reasons:
            print(f"  unknown reason '{ans}'; use {' | '.join(reasons)}")
            return False
        return True

    print("Each new attempt is shown here. Then: [Enter] valid, or a reason: "
          f"{' | '.join(reasons)}.")
    print("Nothing was sent, or the panel heard no voice: type expired or no_audio while waiting. "
          "q = end of block.")
    while True:
        # nothing waits: watch the database and the keyboard
        print(f"{speaker}/{block} ({n_valid} valid), waiting for an attempt...", flush=True)
        while not (new := attempts_after(db_path, seen)):
            ans = read_line(live["poll_seconds"])
            if ans is None:
                continue
            if attempts_after(db_path, seen):
                print(f"  '{ans}' not used: a new attempt has just arrived, see below")
            elif ans == "q":
                return n_valid
            elif not ans:
                print("  no new attempt in the database")
            elif known(ans):
                append(out, dict.fromkeys(COLUMNS, "") | base | {
                    "valid": 0, "reason": ans, "late": 0, "first_after_start": 0,
                    "logged_at": now()})
                print(f"  noted without an attempt number: {ans}")

        # the oldest attempt waits for an answer
        a = new[0]
        if len(new) > 1:
            waiting = ", ".join(f"#{x['id']}" for x in new)
            print(f"  !!! {len(new)} ATTEMPTS NOT LOGGED: {waiting}. "
                  "Make no new attempt until they are logged.\n"
                  "  !!! All but the last count as late: their reasons will not exclude them.")
        ans = input(f"  {describe(a)}: ").strip()
        if ans == "q":
            print(f"  not logged yet: {[x['id'] for x in attempts_after(db_path, seen)]}; "
                  "log them before ending")
            continue
        if not known(ans):
            continue
        if ans == EXPIRED and a["reject_reason"] != EXPIRED:
            print(f"  refused: #{a['id']} did not expire according to the database. Digits that ran "
                  "out before sending have no number: log this attempt first, then type expired.")
            continue
        reason = reason_of(a, ans, speaker, block, live)
        late = len(attempts_after(db_path, seen)) > 1
        append(out, base | {
            "attempt_id": a["id"], "claimed": a["claimed"], "valid": int(not reason),
            "reason": reason, "late": int(late), "first_after_start": int(first),
            "attempt_at": datetime.fromtimestamp(a["created_at"]).astimezone().isoformat(
                timespec="seconds"),
            "logged_at": now()})
        # an unscored attempt runs no model, so the next one is still the first after the start
        first = first and a["score"] is None
        seen, n_valid = a["id"], n_valid + int(not reason)
        print(f"  #{a['id']} {'valid' if not reason else 'INVALID: ' + reason}"
              f"{' (late)' if late else ''}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--series", required=True)
    ap.add_argument("--speaker", required=True, help="person who speaks (or whose clip is played)")
    ap.add_argument("--block", required=True)
    ap.add_argument("--playback", default="", help="playback device, replay blocks only")
    ap.add_argument("--distance", type=int, default=None, help="playback distance in cm")
    ap.add_argument("--first-after-start", action="store_true",
                    help="the next attempt is the first one since the server was started")
    ap.add_argument("--not-enrolled", action="append", default=[], metavar="SPEAKER",
                    help="impostor block: person whose enrollment failed, so has no account")
    ap.add_argument("--db", default=None, help="default: api.db_path")
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="e.g. a rehearsal config")
    args = ap.parse_args(argv)
    from src.data.freeze import check_freeze

    try:
        cfg = series_config(load_config(args.config), args.series)
        s = cfg["own_corpus"]["active_series"]
        live, db = s["live"], args.db or cfg["api"]["db_path"]
        if args.block not in live["blocks"]:
            raise ValueError(f"block must be one of {list(live['blocks'])}")
        is_replay = live["blocks"][args.block] == "replay"
        if is_replay != bool(args.playback) or is_replay != (args.distance is not None):
            raise ValueError("--playback and --distance belong to replay blocks, and only to them")
        if is_replay and args.playback not in s["replay_plan"]["main"]["devices"]:
            raise ValueError(f"unknown playback device '{args.playback}'")
        if not Path(db).is_file():
            raise ValueError(f"database not found: {db}")
        if args.block == "impostor":
            live["not_enrolled"] = args.not_enrolled
            enrolled = enrolled_accounts(db)
            if wrong := sorted(set(args.not_enrolled) & enrolled):
                raise ValueError(f"--not-enrolled names enrolled accounts: {wrong}")
            targets = impostor_targets(live, args.speaker)
            if missing := sorted(set(targets) - enrolled):
                raise ValueError(f"impostor block needs enrolled accounts first: {missing}")
            print(f"Attack {live['impostor_per_account']} times each: {', '.join(targets)}")
        check_freeze(cfg)
    except ValueError as e:
        print(f"live_log: {e}")
        return 2
    out = Path(s["root"]) / live["log_file"]
    n = run_block(db, out, live, args.speaker, args.block, args.playback,
                  "" if args.distance is None else str(args.distance), args.first_after_start)
    print(f"{n} valid attempts. Log: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
