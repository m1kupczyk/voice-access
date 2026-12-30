"""Optional new training of the replay detector on a series (docs/ANALYSIS_PLAN.md, section 7).

    python -m src.eval.retrain_cm --series multi1 --analysis results/series_analysis/multi1_main \
        --run-id multi1_retrained

Only after the main result is stored, and never a change of its verdicts. Speakers are split in
halves (seed). On the development half the variant and its threshold are chosen by leaving out one
speaker at a time; the test half is scored once, for the chosen variant only. `test_only_devices`
(tablet) takes no part in training, in the choice or in the threshold. The deployed detector and
its files are not touched. A second run is refused as soon as a test half has been opened.
"""

from __future__ import annotations

import argparse
import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.threads import (
    apply_num_threads,
    limit_threads,
    num_threads_from_config,
    peek_num_threads,
)

if __name__ == "__main__":
    from src.config import DEFAULT_CONFIG_PATH as _CONFIG

    apply_num_threads(peek_num_threads(_CONFIG))

import numpy as np
import pandas as pd

from src.antispoof.replay import ReplayDetector, make_detector
from src.config import DEFAULT_CONFIG_PATH
from src.data.audio import load_audio
from src.data.own import MAIN_CONDITION, REPLAY_KIND, _pick_dev
from src.eval.metrics import compute_eer, threshold_at_eer
from src.eval.series_data import load_index
from src.eval.series_stats import PublicationGate, rate_block
from src.repro import make_run_dir, set_seed

KIND = "retrained_cm"
OPENED = "local/test_opened.json"
NOTE = ("Exploratory: does not change any verdict. The same test recordings were used before to "
        "assess the deployed detector.")


def split_speakers(speakers: list[str], dev_fraction: float, seed: int) -> set[str]:
    """Development speakers; the same draw as own.speaker_disjoint_split."""
    return _pick_dev(speakers, dev_fraction, np.random.default_rng([seed, 2]), "speakers")


def corpus(cfg: dict[str, Any], index: pd.DataFrame, dev: set[str]) -> pd.DataFrame:
    """Digit clips and replays of the test session, main condition, with label and fold.

    Replays from a test-only device are dropped on the development side.
    """
    s = cfg["own_corpus"]["active_series"]
    d = index[(index["session"] == int(s["replay_session"]))
              & (index["condition"] == MAIN_CONDITION)
              & index["kind"].isin(["digits", REPLAY_KIND])].copy()
    replay = d["kind"] == REPLAY_KIND
    d["label"] = (~replay).astype(int)
    d["unit"] = np.where(replay, d["source_clip"], d["path"])
    d["device"] = np.where(replay, d["device"], "")
    d["fold"] = np.where(d["speaker_id"].isin(dev), "dev", "test")
    hidden = replay & (d["fold"] == "dev") & d["device"].isin(cfg["retrain_cm"]["test_only_devices"])
    return d[~hidden].reset_index(drop=True)


def candidate_config(cfg: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    """Config of one variant; everything else as in the first series."""
    c = copy.deepcopy(cfg)
    c["antispoof"]["replay"]["highpass_hz"] = cand["highpass_hz"]
    c["antispoof"]["replay"]["align_crop"] = "none"
    c["features"]["lfcc"]["drop_c0"] = bool(cand["drop_c0"])
    return c


def leave_one_speaker_out(make: Callable[[], ReplayDetector], feats: list[np.ndarray],
                          y: np.ndarray, speakers: np.ndarray) -> np.ndarray:
    """Score of every clip by a model trained without its speaker."""
    out = np.full(y.size, np.nan)
    for spk in np.unique(speakers):
        te = speakers == spk
        det = make().fit([f for f, x in zip(feats, te) if not x], y[~te])
        out[te] = [det.score_features(f) for f, x in zip(feats, te) if x]
    return out


def choose(eers: list[float]) -> int:
    """Lowest development EER; equal values go to the earlier candidate."""
    return int(np.argmin(np.asarray(eers)))


def train(cfg: dict[str, Any], c: pd.DataFrame, features: Callable[[dict[str, Any], str, str],
                                                                  np.ndarray]
          ) -> tuple[dict[str, Any], ReplayDetector]:
    """Choice of variant and threshold on the development half, then the model on all of it."""
    d = c[c["fold"] == "dev"]
    y, spk = d["label"].to_numpy(), d["speaker_id"].to_numpy()
    rows, kept = [], []
    for cand in cfg["retrain_cm"]["candidates"]:
        cc = candidate_config(cfg, cand)
        feats = [features(cc, cand["detector"], p) for p in d["path"]]
        if any(len(f) == 0 for f in feats):
            raise ValueError("a development clip has no speech; remove nothing by hand, report it")
        s = leave_one_speaker_out(lambda k=cand, q=cc: make_detector(k["detector"], q), feats, y, spk)
        rows.append({**cand, "dev_eer": compute_eer(y, s), "threshold": threshold_at_eer(y, s)})
        kept.append((cc, feats))
    i = choose([r["dev_eer"] for r in rows])
    cc, feats = kept[i]
    return ({"candidates": rows, "chosen": rows[i]["name"], "threshold": rows[i]["threshold"],
             "rule": "lowest leave-one-speaker-out EER; ties: first in the list"},
            make_detector(rows[i]["detector"], cc).fit(feats, y))


def evaluate(cfg: dict[str, Any], c: pd.DataFrame, det: ReplayDetector, threshold: float,
             features: Callable[[dict[str, Any], str, str], np.ndarray]
             ) -> tuple[dict[str, Any], pd.DataFrame]:
    """Rates on the test half: new people, and the author apart (section 10 of the plan)."""
    t = c[c["fold"] == "test"].reset_index(drop=True)
    feats = [features(det.cfg, det.name, p) for p in t["path"]]
    t = t.assign(scored=[len(f) > 0 for f in feats],
                 score=[det.score_features(f) if len(f) else np.nan for f in feats])
    ok = t[t["scored"]].rename(columns={"speaker_id": "speaker"})
    ok = ok.assign(claimed=ok["speaker"], error=np.where(
        ok["label"] == 1, ok["score"] < threshold, ok["score"] >= threshold).astype(int))
    mine = ok["speaker"] == cfg["series_analysis"]["author"]
    return {"new_people": _rates(ok[~mine], cfg, True),
            "author": _rates(ok[mine], cfg, False) if mine.any() else None,
            "n_clips_without_voice": int((~t["scored"]).sum())}, t


def _rates(ok: pd.DataFrame, cfg: dict[str, Any], bounds: bool) -> dict[str, Any]:
    """BPCER, and APCER per playback device and per distance."""
    plan = cfg["own_corpus"]["active_series"]["replay_plan"][MAIN_CONDITION]
    rp = ok[ok["label"] == 0]
    out: dict[str, Any] = {"bpcer": rate_block(ok[ok["label"] == 1], cfg, bounds=bounds),
                           "apcer": {}}
    for dev in plan["devices"]:
        x = rp[rp["device"] == dev]
        out["apcer"][dev] = {
            "seen_in_training": dev not in cfg["retrain_cm"]["test_only_devices"],
            "all_distances": rate_block(x, cfg, bounds=bounds),
            "by_distance_cm": {str(cm): rate_block(x[x["distance"] == str(cm)], cfg, bounds=bounds)
                               for cm in plan["distances_cm"]}}
    return out


def audio_features(cfg: dict[str, Any], detector: str, path: str) -> np.ndarray:
    """Features of one clip, preprocessed as in the API."""
    return make_detector(detector, cfg).features(
        load_audio(path, cfg, vad=bool(cfg["ecapa"]["vad"])))


def check_allowed(cfg: dict[str, Any], analysis: Path) -> None:
    """ValueError unless the main result exists and no earlier run opened its test half."""
    from src.eval.series_analysis import KIND as ANALYSIS

    s = cfg["own_corpus"]["active_series"]["id"]
    f = analysis / "metrics.json"
    m = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
    if m.get("kind") != ANALYSIS or m.get("series") != s or "criteria" not in m:
        raise ValueError(f"no stored main result of {s} in {analysis}: run series_analysis first")
    base = Path(cfg["paths"]["results_dir"]) / cfg["retrain_cm"]["results_experiment"]
    for d in base.glob(f"{s}_*"):
        done = d / "metrics.json"
        if (d / OPENED).is_file() or (done.is_file() and json.loads(
                done.read_text(encoding="utf-8")).get("kind") == KIND):
            raise ValueError(f"the test half was already used by {d}; it is scored only once")


def run(cfg: dict[str, Any], run_id: str, config_path: str | Path, analysis: Path,
        features: Callable[[dict[str, Any], str, str], np.ndarray] = audio_features) -> Path:
    """Train, choose, test once; returns the run directory."""
    from src.eval.series_analysis import finish, public_config, to_json

    check_allowed(cfg, analysis)
    set_seed(int(cfg["seed"]))
    index, _ = load_index(cfg)
    r, author = cfg["retrain_cm"], cfg["series_analysis"]["author"]
    if index.empty:
        raise ValueError("the series index has no recordings")
    speakers = sorted(index["speaker_id"].unique())
    dev = split_speakers(speakers, float(r["dev_fraction"]), int(cfg["seed"]))
    if len(dev) < 2:
        raise ValueError("leaving out one speaker at a time needs at least 2 development speakers")
    c = corpus(cfg, index, dev)
    test = set(speakers) - dev
    selection, det = train(cfg, c, features)
    run_dir = make_run_dir({**public_config(cfg, config_path), "retrain_cm": r},
                           r["results_experiment"], run_id)
    local = run_dir / "local"
    local.mkdir()
    det.save(local / "model.npz")
    (run_dir / OPENED).write_text(to_json({"chosen": selection["chosen"]}), encoding="utf-8")
    result, scores = evaluate(cfg, c, det, selection["threshold"], features)
    scores[["path", "speaker_id", "device", "distance", "label", "score"]].to_csv(
        local / "scores.csv", index=False)
    (local / "details.json").write_text(to_json(
        {"dev_speakers": sorted(dev), "test_speakers": sorted(test), "selection": selection,
         "test": result}), encoding="utf-8")
    # the author is published separately elsewhere, so only the new people of each half count
    gate = PublicationGate(int(cfg["series_analysis"]["min_public_group"]))
    ok = gate.allow("halves", {"development": dev - {author}, "test": test - {author}})
    withheld = {"published": False}
    metrics = {"kind": KIND, "series": cfg["own_corpus"]["active_series"]["id"], "note": NOTE,
               "n_dev_speakers": len(dev), "n_test_speakers": len(test),
               "author_side": ("dev" if author in dev else "test") if author in speakers else None,
               "test_only_devices": r["test_only_devices"],
               "selection": selection if ok else withheld,
               "test": result if ok else withheld}

    def write() -> None:
        (run_dir / "metrics.json").write_text(to_json(metrics), encoding="utf-8")

    finish(run_dir, cfg, write)
    return run_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--series", required=True)
    ap.add_argument("--run-id", required=True, help="starts with '<series>_'")
    ap.add_argument("--analysis", type=Path, required=True, help="run directory of the main result")
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="e.g. a rehearsal config")
    args = ap.parse_args(argv)
    from src.eval.series_analysis import load_series

    try:
        cfg = load_series(args.config, args.series, args.run_id)
        n = num_threads_from_config(cfg)
        apply_num_threads(n)
        limit_threads(n)
        out = run(cfg, args.run_id, args.config, args.analysis)
    except (ValueError, FileExistsError, FileNotFoundError) as e:
        print(f"retrain_cm: {e}")
        return 2
    print((out / "metrics.json").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
