"""Count the warnings of the replay check (src/data/replay_check.py) in the first corpus.

The first corpus was recorded before the check existed. Every stored digit replay is compared with
the source clips of its session exactly as the recorder does it, and the warnings are counted per
playback device and distance. A count of warnings is not a count of faults, so a second part asks
whether the speech really is missing, without the check: source and replay are aligned by their
waveforms, and the level of the replay relative to its source in the first moments of the speech is
compared with the rest of the same clip. Recordings are only read; only aggregates are stored.

    python -m src.eval.replay_check_stats --run-id <id>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import fftconvolve

from src.config import load_config
from src.data.mic import loud_runs
from src.data.own import BONAFIDE_KINDS, REPLAY_KIND, index_path
from src.data.replay_check import ReplayCheck
from src.repro import make_run_dir, set_seed

KINDS = {"WRONG CLIP": "wrong_clip", "does not clearly match": "no_clear_match",
         "the START": "start_missing", "the END": "end_missing",
         "no clear speech": "source_without_speech"}
NOTES = {
    "warnings": "Number of replays with a warning of the check, not a number of confirmed faults.",
    "verification": "Separate from the check: source and replay aligned by waveform "
                    "cross-correlation; start_drop_db = level of the replay minus level of its "
                    "source in the first verify_seconds of the speech, minus the same difference "
                    "(median) over the rest of the speech. About 0: the start was played like the "
                    "rest. Strongly negative: the start is not there. n_as_low_as_warned: replays "
                    "without a warning whose start is as quiet as in a replay with a start "
                    "warning, so the count of warnings may miss very short cuts."}


def warning_kind(message: str) -> str:
    """Short name of a message of `ReplayCheck.warnings`."""
    for text, kind in KINDS.items():
        if text in message:
            return kind
    raise ValueError(f"unknown warning: {message}")


def start_drop_db(source: np.ndarray, replay: np.ndarray, sample_rate: int, edge: dict[str, Any],
                  seconds: float) -> float | None:
    """How much quieter the start of the speech is in the replay than the rest, both vs the source.

    Uses plain levels and the waveform alignment only. None without loud sound in the source or
    with less than two stretches of `seconds` of it inside the replay.
    """
    runs = loud_runs(source, sample_rate, edge)
    if not runs:
        return None
    a, b = (int(t * sample_rate) for t in (runs[0][0], runs[-1][1]))
    speech = np.asarray(source[a:b], dtype=np.float64)
    full = fftconvolve(np.asarray(replay, dtype=np.float64), speech[::-1])
    lag = int(np.abs(full).argmax()) - len(speech) + 1       # of the start of the speech
    n = int(seconds * sample_rate)

    def level(x: np.ndarray) -> float:
        return float(10 * np.log10(np.mean(np.square(x, dtype=np.float64)) + 1e-12))

    quiet = level(speech) - edge["below_peak_db"]            # pauses say nothing about the playback
    diff = [level(replay[lag + i:lag + i + n]) - s
            for i in range(0, len(speech) - n + 1, n)
            if lag + i >= 0 and lag + i + n <= len(replay)
            and ((s := level(speech[i:i + n])) > quiet or i == 0)]
    return diff[0] - float(np.median(diff[1:])) if len(diff) > 1 and lag >= 0 else None


def check_corpus(cfg: dict[str, Any], speaker: str, seconds: float) -> pd.DataFrame:
    """One row per digit replay of the speaker: device, distance, kinds of warning, start drop."""
    root, sr = Path(cfg["paths"]["own_root"]), int(cfg["audio"]["sample_rate"])
    df = pd.read_csv(index_path(cfg), dtype=str, keep_default_na=False)
    df = df[df["speaker_id"] == speaker]
    digits = set(df.loc[df["kind"] == "digits", "path"])

    def read(path: str) -> np.ndarray:
        return sf.read(root / path, dtype="float32", always_2d=True)[0].mean(axis=1)

    rows = []
    for _, g in df.groupby("session"):
        clips = {p: read(p) for p in g.loc[g["kind"].isin(BONAFIDE_KINDS), "path"]}
        check = ReplayCheck(clips, sr, cfg["own_corpus"]["replay"]["check"])
        for r in g[(g["kind"] == REPLAY_KIND) & g["source_clip"].isin(digits)].itertuples():
            wav = read(r.path)
            rows.append({
                "device": r.device, "distance": int(r.distance),
                "kinds": [warning_kind(m) for m in check.warnings(wav, r.source_clip)],
                "start_drop_db": start_drop_db(clips[r.source_clip], wav, sr,
                                               cfg["own_corpus"]["recording"]["edge"], seconds)})
    return pd.DataFrame(rows)


def _drops(x: pd.Series) -> dict[str, Any]:
    v = x.dropna().to_numpy(dtype=float)
    q = np.quantile(v, (0, .5, 1)).tolist() if len(v) else [None] * 3
    return {"n": len(x), "n_measured": len(v),
            "start_drop_db": dict(zip(("min", "median", "max"), q, strict=True))}


def summarize(rows: pd.DataFrame) -> dict[str, Any]:
    """Counts per device and distance, and the separate check of the missing starts."""
    def counts(g: pd.DataFrame) -> dict[str, int]:
        return {"n_replays": len(g), "n_with_warning": int((g["kinds"].str.len() > 0).sum()),
                **{k: int(g["kinds"].map(lambda ks, k=k: k in ks).sum()) for k in KINDS.values()}}

    flagged = rows["kinds"].map(lambda ks: "start_missing" in ks)
    highest = rows.loc[flagged, "start_drop_db"].max()       # NaN without any start warning
    return {
        "warnings": {"note": NOTES["warnings"], "total": counts(rows),
                     "by_device_distance": [{"device": d, "distance_cm": int(cm), **counts(g)}
                                            for (d, cm), g in rows.groupby(["device", "distance"])]},
        "verification": {"note": NOTES["verification"],
                         "replays_with_start_warning": _drops(rows.loc[flagged, "start_drop_db"]),
                         "replays_without_warning": {
                             d: {**_drops(g["start_drop_db"]),
                                 "n_as_low_as_warned": int((g["start_drop_db"] <= highest).sum())}
                             for d, g in rows[rows["kinds"].str.len() == 0].groupby("device")}}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args(argv)
    cfg = load_config()
    c = cfg["replay_check_stats"]
    set_seed(int(cfg["seed"]))
    rows = check_corpus(cfg, c["speaker"], float(c["verify_seconds"]))
    metrics = {"corpus": "first own corpus, digit replays", "n_speakers": 1, **summarize(rows)}
    run_dir = make_run_dir(cfg, c["results_experiment"], args.run_id)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(metrics["warnings"]["by_device_distance"]).to_string(index=False))
    print(json.dumps(metrics["verification"], indent=1))
    print(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
