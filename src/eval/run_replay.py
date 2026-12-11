"""Stage 5: replay countermeasure EER on the own corpus (GMM pair and SVM on LFCC).

Splits: unseen_device always (replays by playback device, bona fide by session); in
speaker_disjoint mode (>= own_corpus.min_speakers_disjoint speakers) also a speaker- and
device-disjoint split. A source clip and all its replays are always in the same fold.
Detectors are trained on dev; the threshold is selected on dev out-of-fold scores
(grouped by source clip) and reported on eval.

Reported per detector: dev out-of-fold threshold, eval EER and eval APCER / BPCER
(ISO/IEC 30107-3) at that threshold with exact Clopper-Pearson CIs, broken down by playback
device, distance and session. Secondary (antispoof.replay.rotation): the same over every
(dev sessions, dev devices) assignment; the configured split stays the primary result.
Confound controls are driven by antispoof.replay keys (highpass_hz, align_crop) and
the `shortcut` detector; set them per run with --set.

Usage:
    python -m src.eval.run_replay [--run-id <id>] [--detectors gmm svm] [--set key=value ...]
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

from src.antispoof.align import aligned_crop, bonafide_crop
from src.antispoof.replay import (
    ReplayDetector,
    feature_config,
    input_level,
    make_detector,
    out_of_fold_scores,
)
from src.config import apply_overrides, load_config
from src.data.audio import load_audio
from src.data.own import (
    detector_splits,
    load_own_manifest,
    replay_corpus,
    split_info,
    unseen_device_assignments,
    unseen_device_fold,
)
from src.eval.metrics import rate_with_ci, transfer_threshold
from src.features.lfcc import feature_dim
from src.repro import make_run_dir, set_seed

LABELS = "label 1 = bona fide, 0 = replay; higher score = bona fide; accept if score >= threshold"
SPLIT_DESCRIPTIONS = {
    "unseen_device": "replay by playback device, bona fide by session (per speaker); "
                     "source clip and its replays in one fold, cross-fold replays dropped",
    "speaker_disjoint": "speakers and playback devices disjoint between dev and eval; "
                        "source clip and its replays in one fold, cross-fold replays dropped",
}


BREAKDOWN = ("device", "distance", "session")


def fold_counts(corpus: pd.DataFrame, fold: pd.Series) -> dict[str, Any]:
    """Clip counts per fold and class, and per class by device, distance and session."""
    out: dict[str, Any] = {}
    for f in ("dev", "eval"):
        m = fold == f
        c = corpus[m]
        out[f] = {"bonafide": int((c["label"] == 1).sum()),
                  "replay": int((c["label"] == 0).sum()),
                  "source_clips": int(c["group"].nunique())}
        for lab, cls in ((1, "bonafide"), (0, "replay")):
            cc = c[c["label"] == lab]
            out[f][f"{cls}_by"] = {col: {str(k): int(v) for k, v in
                                         cc[col].astype(str).value_counts().sort_index().items()}
                                   for col in (*BREAKDOWN, "src_kind")}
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


def error_rates(ev: pd.DataFrame, threshold: float, level: float) -> dict[str, Any]:
    """ISO/IEC 30107-3 APCER (replays accepted) and BPCER (bona fide rejected) at `threshold`,
    with exact CIs, overall and broken down by device, distance and session."""
    acc = ev["score"] >= threshold
    rp, bf = ev["label"] == 0, ev["label"] == 1

    def by(mask: pd.Series, err: pd.Series, cols: tuple[str, ...]) -> dict[str, Any]:
        return {col: {str(k): rate_with_ci(int(err[g.index].sum()), len(g), level)
                      for k, g in ev[mask].groupby(ev.loc[mask, col].astype(str))}
                for col in cols}

    return {"apcer": rate_with_ci(int((acc & rp).sum()), int(rp.sum()), level),
            "bpcer": rate_with_ci(int((~acc & bf).sum()), int(bf.sum()), level),
            "apcer_by": by(rp, acc, BREAKDOWN),
            "bpcer_by": by(bf, ~acc, ("session", "src_kind"))}


def fit_score(det_name: str, feats: list[np.ndarray], y: np.ndarray, groups: np.ndarray,
              dev: np.ndarray, ev: np.ndarray, cfg: dict[str, Any]
              ) -> tuple[ReplayDetector, np.ndarray, np.ndarray, dict[str, Any]]:
    """Dev out-of-fold scores, dev-trained model, eval scores and threshold transfer."""
    r = cfg["antispoof"]["replay"]
    dev_feats = [feats[i] for i in dev]
    oof = out_of_fold_scores(lambda: make_detector(det_name, cfg), dev_feats, y[dev],
                             groups[dev], int(r["threshold_cv_folds"]), int(cfg["seed"]))
    det = make_detector(det_name, cfg).fit(dev_feats, y[dev])
    ev_scores = np.array([det.score_features(feats[i]) for i in ev])
    tr = transfer_threshold(y[dev], oof, y[ev], ev_scores, r["threshold_method"],
                            float(r["far_target"]))
    return det, oof, ev_scores, tr


def evaluate_split(
    name: str, corpus: pd.DataFrame, fold: pd.Series, feats: dict[str, list[np.ndarray]],
    detectors: list[str], cfg: dict[str, Any], run_dir: Path,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Train each detector on dev, threshold on dev out-of-fold scores, report on eval."""
    level = float(cfg["eval"]["rate_ci"]["level"])
    dev = np.flatnonzero((fold == "dev").to_numpy())
    ev = np.flatnonzero((fold == "eval").to_numpy())
    y = corpus["label"].to_numpy()
    groups = corpus["group"].to_numpy()
    block: dict[str, Any] = {"description": SPLIT_DESCRIPTIONS[name],
                             "counts": fold_counts(corpus, fold), "detectors": {}}
    rp = corpus["label"] == 0
    block["dev_devices"] = sorted(corpus.loc[rp & (fold == "dev"), "device"].unique())
    block["eval_devices"] = sorted(corpus.loc[rp & (fold == "eval"), "device"].unique())
    block["dev_sessions"] = sorted(int(x) for x in corpus.loc[fold == "dev", "session"].unique())
    block["eval_sessions"] = sorted(int(x) for x in corpus.loc[fold == "eval", "session"].unique())
    rows: list[pd.DataFrame] = []
    for det_name in detectors:
        det, oof, ev_scores, tr = fit_score(det_name, feats[det_name], y, groups, dev, ev, cfg)
        model_rel = Path("models") / f"{name}_{det_name}.npz"
        (run_dir / model_rel).parent.mkdir(parents=True, exist_ok=True)
        det.save(run_dir / model_rel)
        part = pd.concat([
            corpus.iloc[dev].assign(fold="dev", score=oof, score_type="out_of_fold"),
            corpus.iloc[ev].assign(fold="eval", score=ev_scores, score_type="dev_model"),
        ])
        part.insert(0, "detector", det_name)
        part.insert(0, "split", name)
        block["detectors"][det_name] = {
            "model_path": str(model_rel), "threshold": tr["threshold"],
            "dev_scores": "out_of_fold", "dev_oof_eer": tr["dev_eer"],
            "eval_eer": tr["eval_eer"], "threshold_transfer": tr,
            "eval_at_dev_threshold": error_rates(part[part["fold"] == "eval"], tr["threshold"],
                                                 level),
        }
        rows.append(part)
    return block, pd.concat(rows, ignore_index=True)


def select_detector(block: dict[str, Any], detectors: list[str],
                    candidates: list[str]) -> dict[str, Any] | None:
    """Dev-only rule: among `candidates` (antispoof.replay.detectors) present in the run,
    lowest dev out-of-fold EER; ties broken by candidate order. Baselines are never chosen."""
    pool = [d for d in candidates if d in detectors]
    if not pool:
        return None
    dev_eer = {d: block["detectors"][d]["dev_oof_eer"] for d in pool}
    best = min(pool, key=lambda d: (dev_eer[d], pool.index(d)))
    return {"rule": "among antispoof.replay.detectors: lowest dev out-of-fold EER; ties -> "
                    "first in that order (eval not used)", "dev_oof_eer": dev_eer,
            "detector": best}


def rotation(corpus: pd.DataFrame, feats: dict[str, list[np.ndarray]], detectors: list[str],
             cfg: dict[str, Any], primary: pd.Series) -> tuple[dict[str, Any], pd.DataFrame]:
    """Secondary result: every valid (dev sessions, dev devices) assignment, same settings."""
    r = cfg["antispoof"]["replay"]
    level = float(cfg["eval"]["rate_ci"]["level"])
    y, groups = corpus["label"].to_numpy(), corpus["group"].to_numpy()
    rows, skipped = [], []
    assignments = unseen_device_assignments(corpus, float(r["dev_fraction"]),
                                            int(r["rotation"]["max_assignments"]),
                                            int(cfg["seed"]))
    for k, (dev_devices, dev_sessions) in enumerate(assignments):
        fold = unseen_device_fold(corpus, set(dev_devices), set(dev_sessions))
        desc = {"assignment": k, "dev_devices": "+".join(sorted(dev_devices)),
                "dev_sessions": "+".join(f"{s}:{x}" for s, x in sorted(dev_sessions)),
                "is_primary": bool(fold.equals(primary))}
        try:
            check_split_usable("rotation", fold_counts(corpus, fold))
        except ValueError as e:
            skipped.append({**desc, "reason": str(e)})
            continue
        dev = np.flatnonzero((fold == "dev").to_numpy())
        ev = np.flatnonzero((fold == "eval").to_numpy())
        for d in detectors:
            _, _, ev_scores, tr = fit_score(d, feats[d], y, groups, dev, ev, cfg)
            er = error_rates(corpus.iloc[ev].assign(score=ev_scores), tr["threshold"], level)
            rows.append({**desc, "detector": d, "n_dev": tr["n_dev"], "n_eval": tr["n_eval"],
                         "threshold": tr["threshold"], "dev_oof_eer": tr["dev_eer"],
                         "eval_eer": tr["eval_eer"], "eval_apcer": er["apcer"]["rate"],
                         "eval_bpcer": er["bpcer"]["rate"]})
    table = pd.DataFrame(rows)
    summary = {}
    for d in detectors:
        t = table[table["detector"] == d] if len(table) else table
        summary[d] = {"n_assignments": len(t)} | ({
            f"{m}_{f}": float(getattr(t[m], f)()) for m in ("eval_eer", "eval_apcer", "eval_bpcer")
            for f in ("mean", "min", "max")} if len(t) else {})
    return {"description": "secondary: all (dev sessions, dev devices) assignments of the "
                           "unseen_device split, same seed and settings; primary is the "
                           "configured split", "n_assignments": len(assignments),
            "skipped": skipped, "per_detector": summary, "table": "rotation.csv"}, table


def load_inputs(corpus: pd.DataFrame, cfg: dict[str, Any]
                ) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Audio per clip as the detectors see it, plus alignment statistics.

    Loader preprocessing follows the API (`decode_audio`: ecapa.vad); with align_crop each
    replay is cut at its source clip's VAD span and each bona fide clip at its own.
    """
    r = cfg["antispoof"]["replay"]
    mode = str(r["align_crop"])
    audio = [load_clip(p, cfg) for p in tqdm(corpus["path"], desc="load")]
    if mode == "none":
        return audio, {}
    pos = {p: i for i, p in enumerate(corpus["path"])}
    out, infos = [], []
    for i, row in enumerate(tqdm(list(corpus.itertuples(index=False)), desc="align")):
        if row.label == 1:
            out.append(bonafide_crop(audio[i], cfg, mode))
            continue
        src = audio[pos[row.source_clip]] if row.source_clip in pos else load_clip(
            row.source_clip, cfg)
        crop, info = aligned_crop(audio[i], src, cfg, mode)
        out.append(crop)
        infos.append(info)
    t = pd.DataFrame(infos)
    lim = float(r["align"]["max_lag_disagreement_ms"]) / 1000
    bad = int((t["lag_disagreement_s"] > lim).sum())
    if bad:
        raise SystemExit(f"run_replay: {bad} replays: waveform and envelope lags disagree by "
                         f"more than {lim} s; alignment unreliable")
    stats = {"mode": mode, "n_replays": len(t), "max_lag_disagreement_ms_limit": lim * 1000,
             **{f"{c}_{f}": float(getattr(t[c], f)()) for c in
                ("lag_s", "lag_disagreement_s", "clamped_s") for f in ("min", "median", "max")},
             "n_clamped": int((t["clamped_s"] > 0).sum())}
    return out, stats


def load_clip(path: str, cfg: dict[str, Any]) -> np.ndarray:
    """Load a clip with the API preprocessing (decode_audio uses vad = ecapa.vad)."""
    return load_audio(path, cfg, vad=bool(cfg["ecapa"]["vad"]))


def input_durations(corpus: pd.DataFrame, feats: list[np.ndarray], hop_s: float
                    ) -> dict[str, Any]:
    """Seconds of LFCC frames per clip (after cropping/VAD/frame selection) by class and kind."""
    t = corpus.assign(sec=[f.shape[0] * hop_s for f in feats],
                      cls=corpus["label"].map({1: "bonafide", 0: "replay"}))
    return {f"{c}/{k}": {"n": len(g), "mean": float(g["sec"].mean()),
                         "min": float(g["sec"].min()), "max": float(g["sec"].max())}
            for (c, k), g in t.groupby(["cls", "src_kind"])}


def input_levels(corpus: pd.DataFrame, levels: np.ndarray) -> dict[str, Any]:
    """Mean/min/max speech level, noise floor and SNR (dB) of the LFCC input by class and kind."""
    t = corpus.assign(cls=corpus["label"].map({1: "bonafide", 0: "replay"}),
                      speech_db=levels[:, 0], floor_db=levels[:, 1], snr_db=levels[:, 2])
    return {f"{c}/{k}": {"n": len(g), **{f"{m}_{f}": float(getattr(g[m], f)())
                                         for m in ("speech_db", "floor_db", "snr_db")
                                         for f in ("mean", "min", "max")}}
            for (c, k), g in t.groupby(["cls", "src_kind"])}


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

    audio, align_stats = load_inputs(corpus, cfg)
    feats: dict[str, list[np.ndarray]] = {}
    for d in detectors:
        det = make_detector(d, cfg)
        same = next((o for o in feats if type(make_detector(o, cfg)).features
                     is type(det).features), None)
        feats[d] = feats[same] if same else [det.features(a) for a in tqdm(audio, desc=d)]
    fcfg = feature_config(cfg)
    q = float(r["level_stats"]["noise_percentile"])
    levels = np.array([input_level(a, fcfg, q) for a in tqdm(audio, desc="level")])
    empty = np.array([any(feats[d][i].shape[0] == 0 for d in detectors)
                      for i in range(len(corpus))])
    excluded: list[str] = []
    if empty.any():
        if r["align_crop"] != "nonspeech":
            raise SystemExit(f"run_replay: {int(empty.sum())} clips have no frames, e.g. "
                             f"{corpus['path'][int(np.argmax(empty))]}")
        # Non-speech control: a clip whose VAD span covers it entirely has nothing to score.
        excluded = sorted(_rel(p, cfg["paths"]["own_root"]) for p in corpus.loc[empty, "path"])
        keep = np.flatnonzero(~empty)
        corpus = corpus.iloc[keep].reset_index(drop=True)
        feats = {d: [f[i] for i in keep] for d, f in feats.items()}
        levels = levels[keep]
        try:
            splits = detector_splits(corpus, cfg, seed)
            for n, f in splits.items():
                check_split_usable(n, fold_counts(corpus, f))
        except ValueError as e:
            raise SystemExit(f"run_replay: after excluding empty clips: {e}") from None
    run_dir = make_run_dir(cfg, r["results_experiment"], run_id)

    root = cfg["paths"]["own_root"]
    out = corpus.assign(clip=corpus["path"].map(lambda p: _rel(p, root)),
                        source_clip=corpus["source_clip"].map(lambda p: _rel(p, root)))
    blocks, score_parts = {}, []
    for name, fold in splits.items():
        blocks[name], part = evaluate_split(name, out, fold, feats, detectors, cfg, run_dir)
        score_parts.append(part)
    rot = None
    if r["rotation"]["enabled"]:
        rot, rot_table = rotation(out, feats, detectors, cfg, splits["unseen_device"])
        rot_table.to_csv(run_dir / "rotation.csv", index=False, float_format="%.10g")
    hop_s = float(cfg["features"]["lfcc"]["hop_ms"]) / 1000
    lfcc_det = next((d for d in detectors if d != "shortcut"), None)
    skipped = {} if "speaker_disjoint" in splits else {
        "speaker_disjoint": f"needs >= {cfg['own_corpus']['min_speakers_disjoint']} speakers, "
                            f"found {info['n_speakers']}"}
    rp = corpus[corpus["label"] == 0]
    metrics: dict[str, Any] = {
        "corpus": "own", **info, "seed": seed, "device": cfg["device"],
        "num_threads": n_threads, "label_convention": LABELS,
        "features": {"type": "lfcc", "dim": feature_dim(cfg), "vad": bool(r["vad"]),
                     "drop_c0": bool(cfg["features"]["lfcc"]["drop_c0"]),
                     "highpass_hz": r["highpass_hz"], "highpass_order": int(r["highpass_order"]),
                     "align_crop": str(r["align_crop"])},
        "lfcc_input_seconds": (input_durations(corpus, feats[lfcc_det], hop_s)
                               if lfcc_det else None),
        "lfcc_input_level_db": {"noise_percentile": q, "by_class": input_levels(corpus, levels),
                                "note": "dB re full scale; the loader peak-normalizes clips (audio.peak_target)"},
        "alignment": align_stats or None,
        "excluded_no_frames": excluded,
        "bonafide_kinds": list(r["bonafide_kinds"]),
        "n_bonafide": int((corpus["label"] == 1).sum()), "n_replay": len(rp),
        "n_indexed_missing_on_disk": len(missing),
        "playback_devices": sorted(rp["device"].unique()),
        "distances": sorted(rp["distance"].astype(str).unique()),
        "threshold_method": r["threshold_method"],
        "model_paths_relative_to": "run directory",
        "splits": blocks, "skipped_splits": skipped,
        "selected_detector": select_detector(blocks["unseen_device"], detectors,
                                             list(r["detectors"])),
        "rotation": rot,
        "terms": "ISO/IEC 30107-3: APCER = replay presentations accepted as bona fide, "
                 "BPCER = bona fide presentations rejected; CIs exact Clopper-Pearson",
    }
    cols = ["split", "detector", "fold", "score_type", "clip", "speaker_id", "session", "kind",
            "src_kind", "device", "distance", "source_clip", "label", "score"]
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
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                    help="override existing config keys, e.g. antispoof.replay.highpass_hz=120")
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    try:
        apply_overrides(cfg, args.set)
    except ValueError as e:
        raise SystemExit(f"run_replay: {e}") from None
    if args.seed is not None:
        cfg["seed"] = args.seed
    run(cfg, list(args.detectors or cfg["antispoof"]["replay"]["detectors"]), args.run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
