"""CLI re-recorder for the own replay corpus (stage 5).

Each bona fide clip of one (speaker, session) is played back and re-recorded with the
system microphone. Default: playback through the default audio output while recording
(sounddevice.playrec). --manual: the operator plays the clip on another device (phone)
after pressing Enter.

Example:
    python -m src.data.record_replay --speaker spk01 --session 1 --device laptop_speaker --distance 20
    python -m src.data.record_replay --speaker spk01 --session 1 --device phone --distance 100 --manual
"""

from __future__ import annotations

import argparse
import re
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf

from src.config import load_config
from src.data.own import BONAFIDE_KINDS, REPLAY_KIND, index_path
from src.data.record import _record_with_retry, append_index, record_clip

LABEL_RE = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*$")


def play_and_record(wav: np.ndarray, sample_rate: int, gain: float,
                    pre_s: float, post_s: float) -> np.ndarray:
    """Play `wav` on the default output and record the default input at the same time.

    The played signal is padded with `pre_s` s of silence before and `post_s` s after,
    so the recording covers playback start latency and room decay.
    """
    import sounddevice as sd  # imported lazily: not needed for tests

    out = np.concatenate([np.zeros(int(pre_s * sample_rate), dtype=np.float32),
                          np.clip(wav.astype(np.float32) * gain, -1.0, 1.0),
                          np.zeros(int(post_s * sample_rate), dtype=np.float32)])
    data = sd.playrec(out[:, None], samplerate=sample_rate, channels=1, dtype="float32")
    sd.wait()
    return data[:, 0]


def session_sources(cfg: dict[str, Any], speaker: str, session: int) -> pd.DataFrame:
    """Bona fide index rows of one (speaker, session), in index order; `path` stays relative."""
    idx = index_path(cfg)
    if not idx.is_file():
        return pd.DataFrame()
    df = pd.read_csv(idx, dtype=str, keep_default_na=False)
    keep = ((df["speaker_id"] == speaker) & (df["session"].astype(int) == session)
            & df["kind"].isin(BONAFIDE_KINDS))
    return df[keep].reset_index(drop=True)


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


def replay_rel_path(speaker: str, session: int, device: str, distance: str, n: int) -> Path:
    """Index path (relative to own_root) of one replay clip."""
    return Path(speaker) / f"s{session}" / f"{REPLAY_KIND}_{device}_{distance}_{n:02d}.wav"


def save_replay(cfg: dict[str, Any], src: pd.Series, device: str, distance: str, n: int,
                wav: np.ndarray) -> Path:
    """Write the replay clip and append its index row (format read by own.replay_corpus)."""
    root = Path(cfg["paths"]["own_root"])
    session = int(src["session"])
    rel = replay_rel_path(src["speaker_id"], session, device, distance, n)
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    sf.write(root / rel, wav, int(cfg["audio"]["sample_rate"]))
    append_index(cfg, {"speaker_id": src["speaker_id"], "session": session,
                       "date": date.today().isoformat(), "kind": REPLAY_KIND,
                       "prompt": src["prompt"], "device": device, "path": str(rel),
                       "distance": distance, "source_clip": src["path"]})
    return rel


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Re-record one own-corpus session as replays.")
    ap.add_argument("--speaker", required=True, help="Pseudonymized ID, e.g. spk01")
    ap.add_argument("--session", required=True, type=int)
    ap.add_argument("--device", required=True, help="Playback device label, e.g. laptop_speaker")
    ap.add_argument("--distance", required=True, type=int, help="Playback distance in cm")
    ap.add_argument("--manual", action="store_true",
                    help="Play each clip yourself (e.g. from a phone) instead of the default output")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config) if args.config else load_config()
    sr = int(cfg["audio"]["sample_rate"])
    rc, countdown = cfg["own_corpus"]["replay"], cfg["own_corpus"]["recording"]["countdown_seconds"]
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

    src = session_sources(cfg, args.speaker, args.session)
    if src.empty:
        print(f"No bona fide clips for {args.speaker} session {args.session} in {index_path(cfg)}")
        return 1
    today = date.today().isoformat()
    if set(src["date"]) != {today}:
        print(f"warning: session {args.session} was recorded on {sorted(set(src['date']))}, "
              f"today is {today}; replays should be recorded the same day in the same room")

    root = Path(cfg["paths"]["own_root"])
    done = done_sources(cfg, args.device, distance)
    print(f"Speaker {args.speaker}, session {args.session}, playback {args.device} at "
          f"{distance} cm, {'manual' if args.manual else 'default output'}; "
          f"{len(src)} clips, {len(done & set(src['path']))} already done")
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
                print(f"  RECORDING {s:.1f} s: PLAY NOW")
                return record_clip(s, sr)

            wav = _record_with_retry(secs, sr, 0, capture=manual_capture, cue="")
        else:
            wav = _record_with_retry(
                0.0, sr, countdown, cue="PLAYING",
                capture=lambda c=clip: play_and_record(c, sr, rc["playback_gain"],
                                                       rc["pre_margin_seconds"],
                                                       rc["post_margin_seconds"]))
        if wav is not None:
            save_replay(cfg, row, args.device, distance, n + 1, wav)
            n_saved += 1
    print(f"Saved {n_saved} replay clips. Index: {index_path(cfg)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
