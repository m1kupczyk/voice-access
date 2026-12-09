"""Stage 5: replay countermeasure EER on the own corpus (GMM pair and SVM on LFCC).

Splits: unseen_device always (replays by playback device, bona fide by session); in
speaker_disjoint mode (>= own_corpus.min_speakers_disjoint speakers) also a speaker- and
device-disjoint split. A source clip and all its replays are always in the same fold.
Detectors are trained on dev; the threshold is selected on dev out-of-fold scores
(grouped by source clip) and reported on eval.

Usage:
    python -m src.eval.run_replay [--run-id <id>] [--detectors gmm svm]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from src.threads import (
    apply_num_threads,
    limit_threads,
    num_threads_from_config,
    peek_num_threads,
)

if __name__ == "__main__":
    from src.config import DEFAULT_CONFIG_PATH

    apply_num_threads(peek_num_threads(DEFAULT_CONFIG_PATH))

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.antispoof.replay import make_detector, out_of_fold_scores
from src.config import load_config
from src.data.audio import load_audio
from src.data.own import detector_splits, load_own_manifest, replay_corpus, split_info
from src.eval.metrics import transfer_threshold
from src.features.lfcc import feature_dim
from src.repro import make_run_dir, set_seed

LABELS = "label 1 = bona fide, 0 = replay; higher score = bona fide; accept if score >= threshold"
SPLIT_DESCRIPTIONS = {
    "unseen_device": "replay by playback device, bona fide by session (per speaker); "
                     "source clip and its replays in one fold, cross-fold replays dropped",
    "speaker_disjoint": "speakers and playback devices disjoint between dev and eval; "
                        "source clip and its replays in one fold, cross-fold replays dropped",
}


def fold_counts(corpus: pd.DataFrame, fold: pd.Series) -> dict[str, Any]:
    """Clip counts per fold and class."""
    out: dict[str, Any] = {}
    for f in ("dev", "eval"):
        m = fold == f
        out[f] = {"bonafide": int((m & (corpus["label"] == 1)).sum()),
                  "replay": int((m & (corpus["label"] == 0)).sum()),
                  "source_clips": int(corpus.loc[m, "group"].nunique())}
    out["dropped_replays"] = int((fold == "dropped").sum())
    return out


def check_split_usable(name: str, counts: dict[str, Any]) -> None:
    """Raise ValueError with a readable message if dev or eval lacks a class or groups."""
    for f in ("dev", "eval"):
        c = counts[f]
        if c["bonafide"] == 0 or c["replay"] == 0:
            raise ValueError(f"split '{name}': {f} has {c['bonafide']} bona fide and "
                             f"{c['replay']} replay clips; record more sessions/devices")
    if counts["dev"]["source_clips"] < 2:
        raise ValueError(f"split '{name}': dev needs >= 2 source clips for out-of-fold scores")


def accept_rate_by(df: pd.DataFrame, col: str, threshold: float) -> dict[str, Any]:
    """Per value of `col`: count and fraction with score >= threshold."""
    return {str(k): {"n": len(g), "accept_rate": float((g["score"] >= threshold).mean())}
            for k, g in df.groupby(col)}


def evaluate_split(
    name: str, corpus: pd.DataFrame, fold: pd.Series, feats: list[np.ndarray],
    detectors: list[str], cfg: dict[str, Any], run_dir: Path,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Train each detector on dev, threshold on dev out-of-fold scores, report on eval."""
    r = cfg["antispoof"]["replay"]
    seed = int(cfg["seed"])
    dev = np.flatnonzero((fold == "dev").to_numpy())
    ev = np.flatnonzero((fold == "eval").to_numpy())
    y = corpus["label"].to_numpy()
    groups = corpus["group"].to_numpy()
    dev_feats, ev_feats = [feats[i] for i in dev], [feats[i] for i in ev]
    block: dict[str, Any] = {"description": SPLIT_DESCRIPTIONS[name],
                             "counts": fold_counts(corpus, fold), "detectors": {}}
    rp = corpus["label"] == 0
    block["dev_devices"] = sorted(corpus.loc[rp & (fold == "dev"), "device"].unique())
    block["eval_devices"] = sorted(corpus.loc[rp & (fold == "eval"), "device"].unique())
    rows: list[pd.DataFrame] = []
    for det_name in detectors:
        oof = out_of_fold_scores(lambda d=det_name: make_detector(d, cfg), dev_feats, y[dev],
                                 groups[dev], int(r["threshold_cv_folds"]), seed)
        det = make_detector(det_name, cfg).fit(dev_feats, y[dev])
        ev_scores = np.array([det.score_features(f) for f in ev_feats])
        tr = transfer_threshold(y[dev], oof, y[ev], ev_scores, r["threshold_method"],
                                float(r["far_target"]))
        model_rel = Path("models") / f"{name}_{det_name}.npz"
        (run_dir / model_rel).parent.mkdir(parents=True, exist_ok=True)
        det.save(run_dir / model_rel)
        part = pd.concat([
            corpus.iloc[dev].assign(fold="dev", score=oof, score_type="out_of_fold"),
            corpus.iloc[ev].assign(fold="eval", score=ev_scores, score_type="dev_model"),
        ])
        part.insert(0, "detector", det_name)
        part.insert(0, "split", name)
        ev_rp = part[(part["fold"] == "eval") & (part["label"] == 0)]
        block["detectors"][det_name] = {
            "model_path": str(model_rel), "threshold": tr["threshold"],
            "dev_scores": "out_of_fold", "eval_eer": tr["eval_eer"],
            "threshold_transfer": tr,
            "eval_replay_accept_by_device": accept_rate_by(ev_rp, "device", tr["threshold"]),
            "eval_replay_accept_by_distance": accept_rate_by(ev_rp, "distance", tr["threshold"]),
        }
        rows.append(part)
    return block, pd.concat(rows, ignore_index=True)


def _rel(p: str, root: str) -> str:
    return os.path.relpath(p, root) if p else ""


def run(cfg: dict[str, Any], detectors: list[str], run_id: str | None) -> Path:
    n_threads = num_threads_from_config(cfg)
    apply_num_threads(n_threads)
    limit_threads(n_threads)
    seed = int(cfg["seed"])
    set_seed(seed)
    r = cfg["antispoof"]["replay"]

    # Validate data and splits before creating the run directory.
    df, missing = load_own_manifest(cfg)
    if df.empty:
        raise SystemExit(f"run_replay: own corpus is empty (no index at "
                         f"{cfg['paths']['own_root']}); record bona fide and replay clips first")
    try:
        corpus = replay_corpus(df, r["bonafide_kinds"])
        splits = detector_splits(corpus, cfg, seed)
        counts = {n: fold_counts(corpus, f) for n, f in splits.items()}
        for n, c in counts.items():
            check_split_usable(n, c)
        for d in detectors:
            make_detector(d, cfg)
    except ValueError as e:
        raise SystemExit(f"run_replay: {e}") from None
    info = split_info(corpus, cfg)

    vad = bool(cfg["ecapa"]["vad"])  # same preprocessing as the API (decode_audio)
    det0 = make_detector(detectors[0], cfg)
    feats = [det0.features(load_audio(p, cfg, vad=vad))
             for p in tqdm(corpus["path"], desc="LFCC")]
    empty = [p for p, f in zip(corpus["path"], feats) if f.shape[0] == 0]
    if empty:
        raise SystemExit(f"run_replay: {len(empty)} clips have no frames after VAD, "
                         f"e.g. {empty[0]}")
    run_dir = make_run_dir(cfg, r["results_experiment"], run_id)

    root = cfg["paths"]["own_root"]
    out = corpus.assign(clip=corpus["path"].map(lambda p: _rel(p, root)),
                        source_clip=corpus["source_clip"].map(lambda p: _rel(p, root)))
    blocks, score_parts = {}, []
    for name, fold in splits.items():
        blocks[name], part = evaluate_split(name, out, fold, feats, detectors, cfg, run_dir)
        score_parts.append(part)
    skipped = {} if "speaker_disjoint" in splits else {
        "speaker_disjoint": f"needs >= {cfg['own_corpus']['min_speakers_disjoint']} speakers, "
                            f"found {info['n_speakers']}"}
    rp = corpus[corpus["label"] == 0]
    metrics: dict[str, Any] = {
        "corpus": "own", **info, "seed": seed, "device": cfg["device"],
        "num_threads": n_threads, "label_convention": LABELS,
        "features": {"type": "lfcc", "dim": feature_dim(cfg), "vad": bool(r["vad"])},
        "bonafide_kinds": list(r["bonafide_kinds"]),
        "n_bonafide": int((corpus["label"] == 1).sum()), "n_replay": len(rp),
        "n_indexed_missing_on_disk": len(missing),
        "playback_devices": sorted(rp["device"].unique()),
        "distances": sorted(rp["distance"].astype(str).unique()),
        "threshold_method": r["threshold_method"],
        "model_paths_relative_to": "run directory",
        "splits": blocks, "skipped_splits": skipped,
    }
    cols = ["split", "detector", "fold", "score_type", "clip", "speaker_id", "session", "kind",
            "device", "distance", "source_clip", "label", "score"]
    pd.concat(score_parts, ignore_index=True)[cols].to_csv(
        run_dir / "scores.csv", index=False, float_format="%.10g")
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return run_dir


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--detectors", nargs="+", default=None, help="default: antispoof.replay.detectors")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    if args.seed is not None:
        cfg["seed"] = args.seed
    run(cfg, list(args.detectors or cfg["antispoof"]["replay"]["detectors"]), args.run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
