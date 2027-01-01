"""CLI recorder for own-corpus collection.

Example:
    python -m src.data.record --series multi1 --speaker spk02 --session 1 --consent
    python -m src.data.record --series multi1 --speaker spk02 --session 2 --condition other_mic \\
        --device ext_mic --consent

A series (own_corpus.series) has its own root and index, reads the digit strings from the API
challenge generator and needs a freeze (src.data.freeze). A rerun records only missing clips.
"""

from __future__ import annotations

import argparse
import csv
import random
import zlib
from collections.abc import Callable, Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf

from src.challenge.digits import challenge_from_config
from src.config import load_config
from src.data.mic import MicrophoneError, edge_warnings, record_clip
from src.data.own import (
    INDEX_COLUMNS,
    MAIN_CONDITION,
    OPTIONAL_COLUMNS,
    SERIES_COLUMNS,
    check_condition,
    index_path,
    load_own_manifest,
    series_config,
    session_times,
)


def make_digit_strings(seed: Any, n: int, length: int) -> list[str]:
    """Reproducible digit prompts for one (speaker, session)."""
    rng = random.Random(str(seed))
    return ["".join(rng.choice("0123456789") for _ in range(length)) for _ in range(n)]


def make_challenge_strings(cfg: dict[str, Any], key: str, n: int) -> list[str]:
    """`n` different digit prompts from the API challenge generator, reproducible for `key`."""
    rng = np.random.default_rng([int(cfg["seed"]), zlib.crc32(key.encode())])
    out: list[str] = []
    while len(out) < n:
        c = challenge_from_config(cfg, rng)
        if c not in out:
            out.append(c)
    return out


def input_device_name() -> str:
    """Name of the system input device the recorder will use."""
    import sounddevice as sd  # imported lazily: not needed for tests

    return str(sd.query_devices(kind="input")["name"])


def indexed_paths(cfg: dict[str, Any]) -> set[str]:
    """Paths already in the recordings index (clips a rerun must not touch)."""
    idx = index_path(cfg)
    if not idx.is_file():
        return set()
    with open(idx, newline="", encoding="utf-8") as f:
        return {r["path"] for r in csv.DictReader(f)}


def session_error(cfg: dict[str, Any], speaker: str, session: int, now: datetime) -> str | None:
    """Why this session of a series must not be recorded now; None if it may."""
    s = cfg["own_corpus"]["active_series"]
    if session not in s["digit_strings"]:
        return f"series {s['id']} has sessions {sorted(s['digit_strings'])}, got {session}"
    df, _ = load_own_manifest(cfg)
    t = session_times(df) if len(df) else pd.DataFrame(columns=["speaker_id", "session"])
    t = t[t["speaker_id"] == speaker]
    if session == 1:
        # the break counts from the last clip of session 1, so one recorded now would make it negative
        return (f"session 2 of {speaker} has already begun, session 1 cannot be continued"
                if (t["session"] == 2).any() else None)
    first = t[t["session"] == 1]
    if len(first) == 0:
        return f"{speaker} has no session 1 (enrollment) in {index_path(cfg)}"
    gap = (now - first["end"].iloc[0]).total_seconds() / 3600
    if gap < float(s["min_session_gap_hours"]):
        return (f"session 1 of {speaker} ended {gap:.2f} h ago, "
                f"need {s['min_session_gap_hours']} h")
    return None


def other_day_warning(cfg: dict[str, Any], speaker: str, session: int, now: datetime
                      ) -> str | None:
    """Warning if a begun session of a series goes on on another day; the operator decides."""
    df, _ = load_own_manifest(cfg)
    if not len(df):
        return None
    t = session_times(df)
    begun = t.loc[(t["speaker_id"] == speaker) & (t["session"] == session), "start"]
    if not len(begun) or begun.iloc[0].date() == now.date():
        return None
    return (f"session {session} of {speaker} was begun on {begun.iloc[0].date()}, "
            f"today is {now.date()}. The recording goes on")


def append_index(cfg: dict[str, Any], row: dict[str, Any]) -> None:
    """Append one row to the recordings index, writing the header if new.

    If the row carries optional columns (replay rows) missing from an existing header,
    the index is rewritten once with the extended header; older rows get empty values.
    """
    idx = index_path(cfg)
    idx.parent.mkdir(parents=True, exist_ok=True)
    header: list[str] = []
    if idx.is_file():
        with open(idx, newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
    needed = set(header) | set(row)
    fields = [c for c in (*INDEX_COLUMNS, *OPTIONAL_COLUMNS, *SERIES_COLUMNS) if c in needed]
    if header and fields != header:
        with open(idx, newline="", encoding="utf-8") as f:
            old_rows = list(csv.DictReader(f))
        with open(idx, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval="")
            w.writeheader()
            w.writerows(old_rows)
    with open(idx, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        if not header:
            w.writeheader()
        w.writerow(row)


def series_fields(cfg: dict[str, Any], condition: str, mic: str, room: str) -> dict[str, str]:
    """SERIES_COLUMNS of one index row; empty for the first corpus."""
    s = cfg["own_corpus"].get("active_series")
    if s is None:
        return {}
    return {"series": s["id"], "recorded_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "condition": condition, "mic": mic, "room": room}


def clip_rel_path(speaker: str, session: int, kind: str, n: int,
                  condition: str = MAIN_CONDITION) -> Path:
    """Index path of one live clip; clips outside the main condition carry it in the name."""
    tag = "" if condition == MAIN_CONDITION else f"_{condition}"
    return Path(speaker) / f"s{session}" / f"{kind}{tag}_{n:02d}.wav"


def _save(cfg, speaker, session, kind, n, prompt, device, wav,
          condition: str = MAIN_CONDITION, room: str = "") -> None:
    root = Path(cfg["paths"]["own_root"])
    rel = clip_rel_path(speaker, session, kind, n, condition)
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    sf.write(root / rel, wav, int(cfg["audio"]["sample_rate"]))
    append_index(cfg, {"speaker_id": speaker, "session": session, "date": date.today().isoformat(),
                       "kind": kind, "prompt": prompt, "device": device, "path": str(rel),
                       **series_fields(cfg, condition, device, room)})


def _record_with_retry(capture: Callable[[], np.ndarray], sr: int, edge: Mapping[str, Any],
                       check_end: bool = True,
                       check: Callable[[np.ndarray], list[str]] | None = None) -> np.ndarray | None:
    """Record one clip with `capture`; Enter accepts, 'r' re-records, 's' skips.

    Sound at the edge of the clip and the messages of `check` are shown before the question; the
    operator decides.
    """
    while True:
        wav = capture()
        for w in edge_warnings(wav, sr, edge, end=check_end):
            print(f"  WARNING: {w}. If speech is missing, press r.")
        for w in check(wav) if check else ():
            print(f"  WARNING: {w}.")
        ans = input("  [Enter] keep, [r] redo, [s] skip: ").strip().lower()
        if ans == "r":
            continue
        return None if ans == "s" else wav


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Record one own-corpus session.")
    ap.add_argument("--series", default=None, help="own_corpus.series id, e.g. multi1")
    ap.add_argument("--speaker", required=True, help="Pseudonymized ID, e.g. spk01")
    ap.add_argument("--session", required=True, type=int)
    ap.add_argument("--device", default=None, help="Recording device label for the manifest")
    ap.add_argument("--condition", default=MAIN_CONDITION,
                    help="series only: main | other_mic | other_room")
    ap.add_argument("--room", default=None, help="series only: room label (default: main room)")
    ap.add_argument("--consent", action="store_true",
                    help="Confirm an adult speaker signed the consent form")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    if not args.consent:
        print("Refusing to record: pass --consent after the speaker signed the consent form.")
        return 2

    cfg = load_config(args.config) if args.config else load_config()
    if not args.speaker.startswith(cfg["own_corpus"]["speaker_id_prefix"]):
        print(f"Speaker ID must start with '{cfg['own_corpus']['speaker_id_prefix']}' "
              "(pseudonymized).")
        return 2
    if args.series is None and cfg["own_corpus"]["closed"]:
        print("The first corpus is closed; pass --series <id> (own_corpus.series).")
        return 2
    room = args.room or ""
    try:
        cfg = series_config(cfg, args.series)
        s = cfg["own_corpus"].get("active_series")
        device = args.device or (s["main_mic"] if s else cfg["own_corpus"]["recording"]["devices"][0])
        if s:
            from src.data.freeze import check_freeze

            room = args.room or s["main_room"]
            check_condition(s, args.condition, device, room)
            err = session_error(cfg, args.speaker, args.session, datetime.now().astimezone())
            if err is None and args.condition not in s["digit_strings"][args.session]:
                err = f"session {args.session} has no '{args.condition}' recordings"
            if err:
                raise ValueError(err)
            check_freeze(cfg)
            if w := other_day_warning(cfg, args.speaker, args.session, datetime.now().astimezone()):
                print(f"WARNING: {w}")
    except ValueError as e:
        print(f"Refusing to record: {e}")
        return 2
    rec, sr = cfg["own_corpus"]["recording"], int(cfg["audio"]["sample_rate"])

    print(f"Speaker {args.speaker}, session {args.session}, device {device}")
    print(f"System input: {input_device_name()}")
    if s:
        n_free = int(args.session in s["free_speech_sessions"] and args.condition == MAIN_CONDITION)
        prompts = make_challenge_strings(
            cfg, f"{s['id']}-{args.speaker}-{args.session}-{args.condition}",
            int(s["digit_strings"][args.session][args.condition]))
        print(f"Series {s['id']}, condition {args.condition}, room {room}")
    else:
        n_free = 1
        prompts = make_digit_strings(f"{cfg['seed']}-{args.speaker}-{args.session}",
                                     rec["n_digit_strings"], rec["digit_string_length"])
    done = indexed_paths(cfg)

    def take(seconds: float, check_end: bool = True) -> np.ndarray | None:
        return _record_with_retry(
            lambda: record_clip(seconds, sr, rec["mic_timeout_seconds"],
                                countdown=rec["countdown_seconds"]),
            sr, rec["edge"], check_end)

    def is_done(kind: str, n: int) -> bool:
        return str(clip_rel_path(args.speaker, args.session, kind, n, args.condition)) in done

    if n_free and not is_done("free", 1):
        print("Free speech: talk about anything for "
              f"{rec['seconds_free_speech']} s (enrollment material).")
        wav = take(rec["seconds_free_speech"], check_end=False)
        if wav is not None:
            _save(cfg, args.speaker, args.session, "free", 1, "", device, wav,
                  args.condition, room)

    for n, p in enumerate(prompts, 1):
        if is_done("digits", n):
            continue
        print(f"Digits {n}/{len(prompts)}: read aloud in Polish:  {' '.join(p)}")
        secs = len(p) * rec["seconds_per_digit"] + rec["digit_extra_seconds"]
        wav = take(secs)
        if wav is not None:
            _save(cfg, args.speaker, args.session, "digits", n, p, device, wav,
                  args.condition, room)
    print(f"Done. Index: {index_path(cfg)}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except MicrophoneError as err:
        raise SystemExit(f"Recording stopped: {err}") from None
