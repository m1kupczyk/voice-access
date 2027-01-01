"""CLI re-recorder for the own replay corpus (stage 5).

Each bona fide clip of one (speaker, session) is played back and re-recorded with the
system microphone. Default: playback through the default audio output while recording.
--manual: the operator plays the clip on another device after pressing Enter. In the series all
devices are played by hand; the Bluetooth speaker is connected to the phone, not to the computer.

Example:
    python -m src.data.record_replay --series multi1 --speaker spk02 --session 2 \\
        --device bt_speaker --distance 20 --manual
    python -m src.data.record_replay --series multi1 --speaker spk02 --session 2 \\
        --device phone --distance 100 --manual

In a series only the first `replay_source_strings` digit clips of the chosen condition are replayed
and the devices and distances must be in its `replay_plan`.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf

from src.config import load_config
from src.data.mic import MicrophoneError, record_clip
from src.data.own import (
    BONAFIDE_KINDS,
    MAIN_CONDITION,
    REPLAY_KIND,
    index_path,
    series_config,
)
from src.data.record import (
    _record_with_retry,
    append_index,
    input_device_name,
    series_fields,
)
from src.data.replay_check import ReplayCheck

LABEL_RE = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*$")


def play_and_record(wav: np.ndarray, sample_rate: int, gain: float,
                    pre_s: float, post_s: float, timeout: float, countdown: int = 0) -> np.ndarray:
    """Play `wav` on the default output and record the default input at the same time.

    The played signal is padded with `pre_s` s of silence before and `post_s` s after,
    so the recording covers playback start latency and room decay. Playback starts only when the
    microphone already delivers samples.
    """
    out = np.concatenate([np.zeros(int(pre_s * sample_rate), dtype=np.float32),
                          np.clip(wav.astype(np.float32) * gain, -1.0, 1.0),
                          np.zeros(int(post_s * sample_rate), dtype=np.float32)])
    return record_clip(len(out) / sample_rate, sample_rate, timeout, cue="PLAYING",
                       countdown=countdown, play=out)


def session_sources(cfg: dict[str, Any], speaker: str, session: int,
                    condition: str = MAIN_CONDITION) -> pd.DataFrame:
    """Bona fide index rows of one (speaker, session), in index order; `path` stays relative.

    In a series: the first `replay_source_strings` digit clips of `condition`.
    """
    idx = index_path(cfg)
    if not idx.is_file():
        return pd.DataFrame()
    df = pd.read_csv(idx, dtype=str, keep_default_na=False)
    keep = ((df["speaker_id"] == speaker) & (df["session"].astype(int) == session)
            & df["kind"].isin(BONAFIDE_KINDS))
    s = cfg["own_corpus"].get("active_series")
    if s is not None:
        keep &= (df["condition"] == condition) & (df["kind"] == "digits")
        return df[keep].sort_values("path").head(int(s["replay_source_strings"])).reset_index(
            drop=True)
    return df[keep].reset_index(drop=True)


def source_check(cfg: dict[str, Any], speaker: str, session: int, condition: str
                 ) -> Callable[[np.ndarray, str], list[str]]:
    """Comparison of a replay with all source clips of the session and condition (`ReplayCheck`).

    A failure of the comparison is only reported: a recorded clip must never be lost because of it.
    """
    root, check, problem = Path(cfg["paths"]["own_root"]), None, ""
    try:
        df = pd.read_csv(index_path(cfg), dtype=str, keep_default_na=False)
        keep = ((df["speaker_id"] == speaker) & (df["session"].astype(int) == session)
                & df["kind"].isin(BONAFIDE_KINDS))
        if "condition" in df:
            keep &= df["condition"] == condition
        clips = {p: sf.read(root / p, dtype="float32", always_2d=True)[0].mean(axis=1)
                 for p in df.loc[keep, "path"] if (root / p).is_file()}
        check = ReplayCheck(clips, int(cfg["audio"]["sample_rate"]),
                            cfg["own_corpus"]["replay"]["check"])
    except Exception as e:  # noqa: BLE001 - see the docstring
        problem = repr(e)

    def warnings(wav: np.ndarray, name: str) -> list[str]:
        if check is None:
            return [f"the clip could not be compared with its source ({problem}): listen to it"]
        try:
            return check.warnings(wav, name)
        except Exception as e:  # noqa: BLE001 - see the docstring
            return [f"the clip could not be compared with its source ({e!r}): listen to it"]

    return warnings


def done_sources(cfg: dict[str, Any], device: str, distance: str) -> set[str]:
    """source_clip values already re-recorded with this device and distance."""
    idx = index_path(cfg)
    if not idx.is_file():
        return set()
    df = pd.read_csv(idx, dtype=str, keep_default_na=False)
    if "source_clip" not in df:
        return set()
    m = (df["kind"] == REPLAY_KIND) & (df["device"] == device) & (df["distance"] == distance)
    return set(df.loc[m, "source_clip"])


def replay_rel_path(speaker: str, session: int, device: str, distance: str, n: int,
                    condition: str = MAIN_CONDITION) -> Path:
    """Index path (relative to own_root) of one replay clip."""
    tag = "" if condition == MAIN_CONDITION else f"_{condition}"
    return Path(speaker) / f"s{session}" / f"{REPLAY_KIND}{tag}_{device}_{distance}_{n:02d}.wav"


def save_replay(cfg: dict[str, Any], src: pd.Series, device: str, distance: str, n: int,
                wav: np.ndarray) -> Path:
    """Write the replay clip and append its index row (format read by own.replay_corpus)."""
    root = Path(cfg["paths"]["own_root"])
    session = int(src["session"])
    condition = src.get("condition") or MAIN_CONDITION
    rel = replay_rel_path(src["speaker_id"], session, device, distance, n, condition)
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    sf.write(root / rel, wav, int(cfg["audio"]["sample_rate"]))
    append_index(cfg, {"speaker_id": src["speaker_id"], "session": session,
                       "date": date.today().isoformat(), "kind": REPLAY_KIND,
                       "prompt": src["prompt"], "device": device, "path": str(rel),
                       "distance": distance, "source_clip": src["path"],
                       **series_fields(cfg, condition, src.get("mic", ""), src.get("room", ""))})
    return rel


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Re-record one own-corpus session as replays.")
    ap.add_argument("--series", default=None, help="own_corpus.series id, e.g. multi1")
    ap.add_argument("--condition", default=MAIN_CONDITION,
                    help="series only: recording condition of the source clips")
    ap.add_argument("--speaker", required=True, help="Pseudonymized ID, e.g. spk01")
    ap.add_argument("--session", required=True, type=int)
    ap.add_argument("--device", required=True, help="Playback device label, e.g. laptop_speaker")
    ap.add_argument("--distance", required=True, type=int, help="Playback distance in cm")
    ap.add_argument("--manual", action="store_true",
                    help="Play each clip yourself (e.g. from a phone) instead of the default output")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config) if args.config else load_config()
    if args.series is None and cfg["own_corpus"]["closed"]:
        print("The first corpus is closed; pass --series <id> (own_corpus.series).")
        return 2
    try:
        cfg = series_config(cfg, args.series)
        if args.series:
            from src.data.freeze import check_freeze

            s = cfg["own_corpus"]["active_series"]
            plan = s["replay_plan"].get(args.condition)
            if plan is None or args.device not in plan["devices"] \
                    or args.distance not in plan["distances_cm"]:
                raise ValueError(f"not in replay_plan: condition '{args.condition}', "
                                 f"{args.device} at {args.distance} cm")
            if args.session != int(s["replay_session"]):
                raise ValueError(f"series {s['id']} replays session {s['replay_session']} only")
            check_freeze(cfg)
    except ValueError as e:
        print(f"Refusing to record: {e}")
        return 2
    sr = int(cfg["audio"]["sample_rate"])
    rc, rec = cfg["own_corpus"]["replay"], cfg["own_corpus"]["recording"]
    if not LABEL_RE.match(args.device):
        print("Device label must be lowercase letters, digits and single underscores.")
        return 2
    if args.distance <= 0:
        print("Distance must be a positive number of cm.")
        return 2
    if args.device not in rc["devices"]:
        print(f"warning: device '{args.device}' not in own_corpus.replay.devices {rc['devices']}")
    if args.distance not in rc["distances_cm"]:
        print(f"warning: distance {args.distance} not in own_corpus.replay.distances_cm "
              f"{rc['distances_cm']}")
    distance = str(args.distance)

    src = session_sources(cfg, args.speaker, args.session, args.condition)
    if src.empty:
        print(f"No bona fide clips for {args.speaker} session {args.session} in {index_path(cfg)}")
        return 1
    today = date.today().isoformat()
    if set(src["date"]) != {today}:
        print(f"WARNING: the source clips were recorded on {', '.join(sorted(set(src['date'])))}, "
              f"today is {today}. The same day is recommended, the same room is required. "
              "The recording goes on")

    root = Path(cfg["paths"]["own_root"])
    done = done_sources(cfg, args.device, distance)
    print(f"Speaker {args.speaker}, session {args.session}, playback {args.device} at "
          f"{distance} cm, {'manual' if args.manual else 'default output'}; "
          f"{len(src)} clips, {len(done & set(src['path']))} already done")
    print(f"System input: {input_device_name()}")
    compare = source_check(cfg, args.speaker, args.session, args.condition)
    n_saved = 0
    for n, row in src.iterrows():
        if row["path"] in done:
            continue
        clip_path = root / row["path"]
        if not clip_path.is_file():
            print(f"  missing on disk, skipped: {row['path']}")
            continue
        clip, clip_sr = sf.read(clip_path, dtype="float32", always_2d=True)
        if clip_sr != sr:
            raise ValueError(f"{clip_path}: sample rate {clip_sr}, expected {sr}")
        clip = clip.mean(axis=1)
        print(f"Clip {n + 1}/{len(src)}: {row['path']} ({row['kind']}, {len(clip) / sr:.1f} s)")
        if args.manual:
            secs = len(clip) / sr + rc["manual_extra_seconds"] + rc["post_margin_seconds"]
            def manual_capture(s: float = secs, p: str = row["path"]) -> np.ndarray:
                input(f"  Have {p} ready on '{args.device}'. [Enter] start recording, "
                      "then play it: ")
                return record_clip(s, sr, rec["mic_timeout_seconds"],
                                   cue=f"  RECORDING {s:.1f} s: PLAY NOW")

            capture = manual_capture
        else:
            def capture(c: np.ndarray = clip) -> np.ndarray:
                return play_and_record(c, sr, rc["playback_gain"], rc["pre_margin_seconds"],
                                       rc["post_margin_seconds"], rec["mic_timeout_seconds"],
                                       rec["countdown_seconds"])
        wav = _record_with_retry(capture, sr, rec["edge"],
                                 check=lambda w, p=row["path"]: compare(w, p))
        if wav is not None:
            save_replay(cfg, row, args.device, distance, n + 1, wav)
            n_saved += 1
    print(f"Saved {n_saved} replay clips. Index: {index_path(cfg)}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except MicrophoneError as err:
        raise SystemExit(f"Recording stopped: {err}") from None
