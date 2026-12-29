"""Delete all local data of one speaker of a series (consent withdrawn), RECORDING_PROTOCOL.md.

    python -m src.data.delete_person --series multi1 --speaker spk02            # preview only
    python -m src.data.delete_person --series multi1 --speaker spk02 --delete   # asks for the id

Covers the recordings, their rows in every index and log, the account with everything attached, the
attempts of the person on other accounts (numbers from live_log.csv) in every database next to
api.db_path, and local per-attempt results and models of the series. Audit entries stay, without
anything about the person. The first corpus and tracked result files are never touched. The final
report names what is left to do by hand and does not contain the identifier.

An interrupted run is finished by running it again: every step finds what is still there, and the
live log, which names the attempts on other accounts, is changed last.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil

from src.config import DEFAULT_CONFIG_PATH, load_api_config
from src.data.own import series_config

ID_COLUMNS = ("speaker", "speaker_id", "claimed", "label")   # columns that name a person
REMOVED = "user:removed"
MASK = "<person>"
MANUAL = (
    "clips and voice memos on the phone and the tablet, also in 'recently deleted'",
    "backups and cloud copies of this computer, if any were made (Time Machine, disk images)",
    "the person's row in the key sheet; write the deletion date there",
    "aggregate metrics already published stay in the repository history",
)


@dataclass
class Plan:
    """What would be deleted; paths and names, for the preview only."""

    directories: list[Path] = field(default_factory=list)
    files: list[Path] = field(default_factory=list)
    csv_rows: dict[Path, int] = field(default_factory=dict)
    databases: dict[Path, dict[str, int]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def empty(self) -> bool:
        return not (self.directories or self.files or self.csv_rows
                    or any(sum(c.values()) for c in self.databases.values()))


def token(speaker: str) -> re.Pattern[str]:
    """The identifier as a whole word: spk01 must not match spk010."""
    return re.compile(rf"(?<![A-Za-z0-9]){re.escape(speaker)}(?![A-Za-z0-9])")


# CSV files

def _is_persons(row: dict[str, str], pat: re.Pattern[str]) -> bool:
    return any(pat.search(row.get(c) or "") for c in ID_COLUMNS)


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]], str]:
    text = path.read_bytes().decode("utf-8")
    rows = csv.DictReader(io.StringIO(text, newline=""))
    return list(rows.fieldnames or []), list(rows), "\r\n" if "\r\n" in text else "\n"


def remove_rows(path: Path, pat: re.Pattern[str]) -> int:
    """Rewrite the file without the person's rows (atomic replace); return how many were removed."""
    columns, rows, eol = _read_csv(path)
    keep = [r for r in rows if not _is_persons(r, pat)]
    if len(keep) < len(rows):
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=columns, lineterminator=eol)
            w.writeheader()
            w.writerows(keep)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    return len(rows) - len(keep)


# databases

def live_attempts(log: Path, speaker: str) -> list[tuple[int, str, float]]:
    """(attempt id, claimed account, time) of the attempts this person made, from the live log."""
    if not log.is_file():
        return []
    return [(int(r["attempt_id"]), r["claimed"],
             datetime.fromisoformat(r["attempt_at"]).timestamp())
            for r in _read_csv(log)[1] if r["speaker"] == speaker and r["attempt_id"]]


def _tables(con: sqlite3.Connection) -> set[str]:
    return {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


def _select(con: sqlite3.Connection, account: str, attempts: Sequence[tuple[int, str, float]],
            tolerance: float) -> dict[str, list[int]]:
    """Row ids to delete or anonymize. An attempt must match by number, account and time, because
    the numbers of another database (a rehearsal, an old copy) mean other attempts."""
    t = _tables(con)
    out: dict[str, list[int]] = {"users": [], "attempts_on_other_accounts": [],
                                 "enroll_attempts": [], "audit_log": []}
    if "users" in t:
        out["users"] = [r[0] for r in con.execute("SELECT id FROM users WHERE name = ?", (account,))]
    if {"users", "attempts"} <= t:
        for i, claimed, at in attempts:
            out["attempts_on_other_accounts"] += [r[0] for r in con.execute(
                "SELECT a.id FROM attempts a JOIN users u ON u.id = a.user_id WHERE a.id = ? "
                "AND u.name = ? AND u.name != ? AND ABS(a.created_at - ?) <= ?",
                (i, claimed, account, at, tolerance))]
    if "enroll_attempts" in t:
        out["enroll_attempts"] = [r[0] for r in con.execute(
            "SELECT id FROM enroll_attempts WHERE name = ?", (account,))]
    if "audit_log" in t:
        rows = con.execute("SELECT id, target, old_value, new_value FROM audit_log").fetchall()

        def named(*values: str | None) -> bool:
            return any(isinstance(d := json.loads(v), dict) and d.get("name") == account
                       for v in values if v)

        # an account deleted in the panel is known only from the entries that name it
        targets = {f"user:{i}" for i in out["users"]}
        targets |= {r[1] for r in rows if r[1] and r[1] != REMOVED and named(r[2], r[3])}
        out["audit_log"] = [r[0] for r in rows if r[1] in targets]
    return out


def database_counts(path: Path, account: str, attempts: Sequence[tuple[int, str, float]],
                    tolerance: float) -> dict[str, int]:
    """Preview of one database, opened read-only."""
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as con:
        ids = _select(con, account, attempts, tolerance)
        n_own = sum(con.execute("SELECT COUNT(*) FROM attempts WHERE user_id = ?", (u,)).fetchone()[0]
                    for u in ids["users"])
    return {"accounts": len(ids["users"]), "attempts_on_the_account": n_own,
            "attempts_on_other_accounts": len(ids["attempts_on_other_accounts"]),
            "enrollment_log_entries": len(ids["enroll_attempts"]),
            "audit_entries_to_anonymize": len(ids["audit_log"])}


def clean_database(path: Path, account: str, attempts: Sequence[tuple[int, str, float]],
                   tolerance: float) -> None:
    """Delete the person's rows in one transaction, then rewrite the file without free pages."""
    with closing(sqlite3.connect(path, isolation_level=None)) as con:
        con.execute("PRAGMA foreign_keys = ON")   # accounts take their dependent rows with them
        con.execute("PRAGMA secure_delete = ON")
        con.execute("BEGIN EXCLUSIVE")
        try:
            ids = _select(con, account, attempts, tolerance)
            if ids["audit_log"]:
                con.executemany(
                    "UPDATE audit_log SET target = ?, old_value = NULL, new_value = NULL "
                    "WHERE id = ?", [(REMOVED, i) for i in ids["audit_log"]])
            for table, key in (("attempts", "attempts_on_other_accounts"),
                               ("enroll_attempts", "enroll_attempts"), ("users", "users")):
                if ids[key]:
                    con.executemany(f"DELETE FROM {table} WHERE id = ?", [(i,) for i in ids[key]])
            con.execute("COMMIT")
        except BaseException:
            con.execute("ROLLBACK")
            raise
        con.execute("VACUUM")


# plan

def tracked_files(directory: Path) -> set[Path]:
    """Files under `directory` that git tracks."""
    out = subprocess.run(["git", "ls-files", "-z", "--", "."], cwd=directory, capture_output=True,
                         text=True, check=True).stdout
    return {(directory / p).resolve() for p in out.split("\0") if p}


def database_files(cfg: dict[str, Any]) -> list[Path]:
    """api.db_path and every other database next to it (copies, backups)."""
    main = Path(cfg["api"]["db_path"])
    return sorted({p for p in (main, *main.parent.glob("*.db*")) if p.is_file()
                   and p.read_bytes()[:15] == b"SQLite format 3"})


def make_plan(cfg: dict[str, Any], speaker: str, account: str) -> Plan:
    """Find the person's data; nothing is changed. `cfg` comes from series_config()."""
    s, series = cfg["own_corpus"]["active_series"], cfg["own_corpus"]["active_series"]["id"]
    pat, root, p = token(speaker), Path(s["root"]), Plan()
    recordings = root / speaker
    if recordings.is_symlink():
        raise ValueError(f"{recordings} is a link; delete it by hand")
    if recordings.is_dir():
        p.directories.append(recordings)
    if root.is_dir():
        p.files += [f for f in sorted(root.rglob("*")) if f.is_file()
                    and not f.is_relative_to(recordings) and pat.search(str(f.relative_to(root)))]
        loose = [f for f in root.rglob("*") if f.is_file() and f.suffix != ".csv"
                 and f.name != ".DS_Store" and not pat.search(str(f.relative_to(root)))
                 and "rejected" in str(f.relative_to(root))]
        if loose:
            p.notes.append(f"{len(loose)} rejected recordings of the series do not say who speaks; "
                           "listen to them and delete the person's ones")
    manifests = Path(cfg["paths"]["manifests_dir"])
    tables = [*sorted(root.glob("*.csv*")), *sorted(manifests.glob(f"{series}_*.csv*")),
              Path(cfg["resource_usage"]["session_log"])]
    for f in dict.fromkeys(tables):
        if f.is_file() and (n := sum(_is_persons(r, pat) for r in _read_csv(f)[1])):
            p.csv_rows[f] = n
    attempts = live_attempts(root / s["live"]["log_file"], speaker)
    tolerance = float(cfg["delete_person"]["attempt_time_tolerance_seconds"])
    for db in database_files(cfg):
        p.databases[db] = database_counts(db, account, attempts, tolerance)
    n_main = p.databases.get(Path(cfg["api"]["db_path"]), {}).get("attempts_on_other_accounts", 0)
    n_logged = sum(claimed != account for _, claimed, _ in attempts)
    if n_main < n_logged:
        p.notes.append(f"{n_logged - n_main} logged attempts on other accounts are no longer in "
                       "the main database")
    local: list[Path] = []
    for d in sorted(Path(cfg["paths"]["results_dir"]).glob(f"*/{series}_*")):
        if d.is_dir():
            keep = tracked_files(d)
            local += [f for f in sorted(d.rglob("*")) if f.is_file() and f.resolve() not in keep
                      and f.name not in cfg["delete_person"]["public_result_files"]]
    if local:
        p.files += local
        p.notes.append("local results and models of the series are deleted for everybody; run the "
                       "analysis again without this person")
    if (Path(cfg["paths"]["first_own_root"]) / speaker).exists():
        p.notes.append("the person is also in the first corpus, which this tool does not touch: "
                       "published results depend on it")
    return p


def leftovers(cfg: dict[str, Any], speaker: str) -> list[str]:
    """Places in the series data and results that still name the person, with the name masked."""
    s, pat = cfg["own_corpus"]["active_series"], token(speaker)
    series = s["id"]
    roots = [Path(s["root"]), *Path(cfg["paths"]["results_dir"]).glob(f"*/{series}_*"),
             Path(cfg["paths"]["manifests_dir"]), Path(cfg["api"]["db_path"]).parent]
    out = []
    for f in sorted({f for r in roots if r.is_dir() for f in r.rglob("*") if f.is_file()}):
        first_corpus = f.parent == Path(cfg["paths"]["manifests_dir"]) \
            and not f.name.startswith(f"{series}_")
        if not first_corpus and (pat.search(str(f))
                                 or pat.search(f.read_bytes().decode("utf-8", "ignore"))):
            out.append(pat.sub(MASK, str(f)))
    return out


# deletion

def delete(cfg: dict[str, Any], speaker: str, account: str) -> dict[str, Any]:
    """Delete everything in the plan and return the report (without the identifier)."""
    p = make_plan(cfg, speaker, account)
    s, pat = cfg["own_corpus"]["active_series"], token(speaker)
    log = Path(s["root"]) / s["live"]["log_file"]
    attempts = live_attempts(log, speaker)
    tolerance = float(cfg["delete_person"]["attempt_time_tolerance_seconds"])
    for db, counts in p.databases.items():
        if sum(counts.values()):
            clean_database(db, account, attempts, tolerance)
    n_recordings = sum(f.is_file() for d in p.directories for f in d.rglob("*"))
    for f in p.files:
        f.unlink()
    for d in p.directories:
        shutil.rmtree(d)
    for f in sorted(p.csv_rows, key=lambda f: f == log):   # the live log last, see module docstring
        remove_rows(f, pat)
    totals = {k: sum(c[k] for c in p.databases.values())
              for k in next(iter(p.databases.values()), {})}
    names = re.compile("|".join({token(speaker).pattern, token(account).pattern}))
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "deleted": {"recording_files": n_recordings, "local_result_and_other_files": len(p.files),
                    "index_and_log_rows": sum(p.csv_rows.values()),
                    "databases_changed": sum(bool(sum(c.values())) for c in p.databases.values()),
                    **totals},
        "still_named_in": [names.sub(MASK, x) for x in leftovers(cfg, speaker)],
        "to_do_by_hand": [*p.notes, *MANUAL]}


def server_running() -> bool:
    """True if an API server of this user is running (it would keep writing to the database)."""
    return any("src.api.main" in (q.info["cmdline"] or []) for q in psutil.process_iter(["cmdline"]))


def show(p: Plan) -> None:
    """Print the preview."""
    for d in p.directories:
        print(f"directory  {d}  ({sum(f.is_file() for f in d.rglob('*'))} files)")
    for f in p.files:
        print(f"file       {f}")
    for f, n in p.csv_rows.items():
        print(f"rows       {f}: {n}")
    for db, c in p.databases.items():
        print(f"database   {db}: " + ", ".join(f"{k} {v}" for k, v in c.items()))
    for n in p.notes:
        print(f"note       {n}")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--series", required=True)
    ap.add_argument("--speaker", required=True, help="identifier, e.g. spk02")
    ap.add_argument("--account", default=None, help="account name if it differs from the identifier")
    ap.add_argument("--delete", action="store_true", help="delete after typing the identifier")
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="e.g. a rehearsal config")
    args = ap.parse_args(argv)
    try:
        base = load_api_config(args.config)
        if not re.fullmatch(rf"{re.escape(base['own_corpus']['speaker_id_prefix'])}\d+", args.speaker):
            raise ValueError("--speaker must look like spk02")
        cfg = series_config(base, args.series)
        cfg["paths"]["first_own_root"] = base["paths"]["own_root"]
        account = args.account or args.speaker
        plan = make_plan(cfg, args.speaker, account)
        show(plan)
        if plan.empty():
            print("Nothing found.")
            return 0
        if not args.delete:
            print("Preview only, nothing was changed. Add --delete to delete.")
            return 0
        if server_running():
            raise ValueError("stop the API server first")
        print("This cannot be undone.")
        if input("Type the identifier to delete the data above: ").strip() != args.speaker:
            print("The identifier does not match; nothing was changed.")
            return 1
        report = delete(cfg, args.speaker, account)
    except (ValueError, sqlite3.Error) as e:
        print(f"delete_person: {e}")
        return 2
    out = Path(cfg["delete_person"]["reports_dir"])
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"deletion_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Report: {path}")
    return 0 if not report["still_named_in"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
