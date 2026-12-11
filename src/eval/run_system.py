"""Stage 5: system-level acceptance (replay CM + Whisper digits + ECAPA) on the own corpus.

Acceptance rates are reported separately for genuine users, zero-effort impostors and replay
attacks, with the replay CM disabled and enabled. Only clips in the eval fold of the chosen
split of a run_replay run are scored, so the CM never saw them in training or thresholding.

- genuine: eval bona fide digit clips, claimed as their own speaker (enrollment on
  challenge_eval.own_enroll_kind clips from other sessions).
- impostor: eval bona fide digit clips claimed as every other own speaker; with fewer than
  2 enrolled own speakers, Common Voice synthetic strings are used instead.
- replay: eval replay clips of digit recordings, claimed as the source speaker, challenge =
  digits of the source clip (attacker replays a recording with the correct digits: worst case
  for the digit check).

Usage:
    python -m src.eval.run_system --replay-run results/replay/<run_id> [--split unseen_device]
        [--detector selected]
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
from src.antispoof.replay import ReplayDetector, load_from_run
from src.challenge.pipeline import decide
from src.config import load_config
from src.data.audio import load_audio
from src.data.own import load_own_manifest, replay_corpus, split_info
from src.eval.metrics import rate_with_ci
from src.repro import make_run_dir, set_seed
from src.verification.scoring import cosine_score

SCENARIOS = ("genuine", "impostor", "replay")


def _digits(prompt: Any) -> str:
    return "".join(c for c in str(prompt) if c.isdigit())


def eval_clips(replay_run: Path, split: str) -> set[str]:
    """Clip ids (relative to own_root) in the eval fold of `split` of a run_replay run."""
    scores = pd.read_csv(replay_run / "scores.csv", dtype={"clip": str})
    sel = scores[(scores["split"] == split) & (scores["fold"] == "eval")]
    return set(sel["clip"])


def select_clips(corpus: pd.DataFrame, cfg: dict[str, Any], eval_ids: set[str]
                 ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(enrollment clips, eval bona fide test clips, eval replay clips); raises ValueError."""
    e = cfg["challenge_eval"]
    root = cfg["paths"]["own_root"]
    corpus = corpus.assign(clip=corpus["path"].map(lambda p: os.path.relpath(p, root)))
    in_eval = corpus["clip"].isin(eval_ids)
    bf, rp = corpus["label"] == 1, corpus["label"] == 0
    test = corpus[bf & in_eval & (corpus["kind"] == e["own_test_kind"])]
    replays = corpus[rp & in_eval & (corpus["src_kind"] == e["own_test_kind"])]
    enroll_parts, test_parts = [], []
    for spk, g in corpus[bf].groupby("speaker_id"):
        eval_sess = set(test.loc[test["speaker_id"] == spk, "session"])
        cand = g[g["kind"] == e["own_enroll_kind"]]
        other = cand[~cand["session"].isin(eval_sess)]
        enr = other if not other.empty else cand[cand["session"] == cand["session"].min()]
        if enr.empty:
            continue
        enroll_parts.append(enr)
        t = test[(test["speaker_id"] == spk) & ~test["session"].isin(set(enr["session"]))]
        test_parts.append(t)
    if not enroll_parts:
        raise ValueError(f"no '{e['own_enroll_kind']}' enrollment recordings")
    enroll = pd.concat(enroll_parts)
    test = pd.concat(test_parts) if test_parts else test.iloc[:0]
    replays = replays[replays["speaker_id"].isin(set(enroll["speaker_id"]))]
    if test.empty or replays.empty:
        raise ValueError(f"eval fold has {len(test)} genuine '{e['own_test_kind']}' clips outside "
                         f"enrollment sessions and {len(replays)} replays of such clips; need both")
    return enroll, test, replays


def cm_score(cm: ReplayDetector, audio: np.ndarray, cfg: dict[str, Any],
             source: np.ndarray | None = None) -> float:
    """CM score as in run_replay. A model trained on source-aligned crops (offline control)
    scores bona fide clips on their VAD span and replays on their source clip's span."""
    mode = cm.fcfg.get("align_crop", "none")
    if mode == "none":
        return float(cm.score(audio))
    crop = (bonafide_crop(audio, cfg, mode) if source is None
            else aligned_crop(audio, source, cfg, mode)[0])
    feats = cm.features(crop)
    if feats.shape[0] == 0:
        raise ValueError("replay CM: no frames left after cropping")
    return float(cm.score_features(feats))


def process_clips(clips: pd.DataFrame, cfg: dict[str, Any], embedder: Any, asr: Any,
                  cm: ReplayDetector, scenario_kind: str) -> tuple[pd.DataFrame, np.ndarray]:
    """ECAPA embedding, ASR digits and CM score per clip (same preprocessing as the API)."""
    vad = bool(cfg["ecapa"]["vad"])
    rows, embs = [], []
    for r in tqdm(list(clips.itertuples(index=False)), desc=scenario_kind):
        audio = load_audio(r.path, cfg, vad=vad)
        source = load_audio(r.source_clip, cfg, vad=vad) if r.label == 0 else None
        _, recognized, _ = asr.recognize_digits(audio)
        embs.append(embedder.embed(audio))
        rows.append({"source": scenario_kind, "speaker": r.speaker_id, "clip": r.clip,
                     "device": r.device, "distance": r.distance,
                     "challenge": _digits(r.src_prompt), "recognized": recognized,
                     "cm_score": cm_score(cm, audio, cfg, source)})
    return pd.DataFrame(rows), np.stack(embs)


def build_trials(utts: pd.DataFrame, embs: np.ndarray, templates: dict[str, np.ndarray],
                 own_impostors: bool) -> pd.DataFrame:
    """Trials (scenario, claimed, utterance index, speaker score)."""
    rows: list[dict[str, Any]] = []
    for i, u in enumerate(utts.itertuples(index=False)):
        if u.source == "replay":
            claims = [(u.speaker, "replay")] if u.speaker in templates else []
        elif u.source == "own":
            claims = [(u.speaker, "genuine")] if u.speaker in templates else []
            if own_impostors:
                claims += [(c, "impostor") for c in templates if c != u.speaker]
        else:  # Common Voice impostor
            claims = [(c, "impostor") for c in templates]
        for claim, scn in claims:
            rows.append({**u._asdict(), "scenario": scn, "claimed": claim,
                         "score": cosine_score(templates[claim], embs[i])})
    return pd.DataFrame(rows)


def add_decisions(trials: pd.DataFrame, thr: float, cm_thr: float) -> pd.DataFrame:
    """Decisions with the CM disabled and enabled, via the shared pipeline.decide."""
    off = [decide(t.challenge, t.recognized, t.score, thr) for t in trials.itertuples()]
    on = [decide(t.challenge, t.recognized, t.score, thr, t.cm_score, cm_thr)
          for t in trials.itertuples()]
    return trials.assign(
        speaker_ok=[d.score_ok for d in off], digits_ok=[d.digits_ok for d in off],
        cm_ok=[d.cm_ok for d in on], accept_cm_off=[d.accepted for d in off],
        accept_cm_on=[d.accepted for d in on])


def system_rates(trials: pd.DataFrame, level: float) -> dict[str, Any]:
    """Per scenario: acceptance counts, rates and exact CIs (each check alone, combined CM
    off/on); replays also by playback device and distance (combined, CM off/on)."""
    checks = ("speaker_ok", "digits_ok", "cm_ok", "accept_cm_off", "accept_cm_on")
    names = ("accept_speaker_only", "accept_digits_only", "accept_cm_only", "accept_cm_off",
             "accept_cm_on")
    out: dict[str, Any] = {}
    for scn in SCENARIOS:
        t = trials[trials["scenario"] == scn]
        if t.empty:
            out[scn] = {"n": 0}
            continue
        out[scn] = {"n": len(t), "n_claimed_speakers": int(t["claimed"].nunique()),
                    **{n: rate_with_ci(int(t[c].sum()), len(t), level)
                       for n, c in zip(names, checks)}}
        if scn == "replay":
            out[scn]["by"] = {col: {str(k): {n: rate_with_ci(int(g[c].sum()), len(g), level)
                                             for n, c in zip(names[3:], checks[3:])}
                                    for k, g in t.groupby(t[col].astype(str))}
                              for col in ("device", "distance")}
    return out


def run(cfg: dict[str, Any], replay_run: str | None, split: str, detector: str,
        run_id: str | None, max_impostor: int | None) -> Path:
    from src.api.service import load_threshold

    n_threads = num_threads_from_config(cfg)
    apply_num_threads(n_threads)
    limit_threads(n_threads)
    seed = int(cfg["seed"])
    set_seed(seed)

    # Validate inputs before loading models or creating the run directory.
    if not replay_run:
        raise SystemExit("run_system: no replay run; pass --replay-run results/replay/<run_id> "
                         "or set api.replay.model_path")
    run_path = Path(replay_run)
    run_path = run_path if run_path.is_dir() else run_path.parent
    df, _ = load_own_manifest(cfg)
    if df.empty:
        raise SystemExit(f"run_system: own corpus is empty (no index at "
                         f"{cfg['paths']['own_root']}); record bona fide and replay clips first")
    try:
        if detector == "selected":  # dev-only choice recorded by run_replay
            with open(run_path / "metrics.json", encoding="utf-8") as f:
                sel = json.load(f).get("selected_detector")
            if not sel:
                raise ValueError(f"{run_path}: no selected_detector in metrics.json")
            detector = sel["detector"]
        cm, cm_thr, cm_block = load_from_run(run_path, split, detector, cfg)
        corpus = replay_corpus(df, cfg["antispoof"]["replay"]["bonafide_kinds"])
        enroll, test, replays = select_clips(corpus, cfg, eval_clips(run_path, split))
    except (FileNotFoundError, KeyError, ValueError) as e:
        raise SystemExit(f"run_system: {e}") from None
    thr, thr_source = load_threshold(cfg)
    info = split_info(corpus, cfg)

    from src.challenge.asr import WhisperASR
    from src.models.ecapa import EcapaEmbedder

    run_dir = make_run_dir(cfg, cfg["system_eval"]["results_experiment"], run_id)
    embedder, asr = EcapaEmbedder(cfg), WhisperASR(cfg)
    asr.warmup()
    vad = bool(cfg["ecapa"]["vad"])
    templates = {spk: np.mean([embedder.embed(load_audio(p, cfg, vad=vad)) for p in g["path"]],
                              axis=0) for spk, g in enroll.groupby("speaker_id")}
    own_u, own_e = process_clips(test, cfg, embedder, asr, cm, "own")
    rp_u, rp_e = process_clips(replays, cfg, embedder, asr, cm, "replay")
    utts, embs = [own_u, rp_u], [own_e, rp_e]
    own_impostors = len(templates) >= 2
    n_cv = 0
    if not own_impostors:
        from src.data import common_voice as cv
        from src.eval.run_challenge import process_cv_speakers

        clips = cv.load_digit_clips(cfg)
        plan = cv.build_plan(clips, cfg)
        n_imp = max_impostor if max_impostor is not None else int(
            cfg["common_voice"]["impostor_speakers_for_own"])
        pick = np.random.default_rng(seed).permutation(len(plan))[:n_imp]
        speakers = [plan["speaker"].iloc[i] for i in sorted(pick)]
        cv_u, cv_e, _ = process_cv_speakers(cfg, embedder, asr, speakers, clips, plan,
                                            extra=lambda a: {"cm_score": cm_score(cm, a, cfg)})
        cv_u = cv_u.assign(source="common_voice", clip="", device="", distance="")
        utts.append(cv_u[list(own_u.columns)])
        embs.append(cv_e)
        n_cv = len(speakers)
    all_u = pd.concat(utts, ignore_index=True)
    trials = add_decisions(build_trials(all_u, np.vstack(embs), templates, own_impostors),
                           thr, cm_thr)
    metrics: dict[str, Any] = {
        "corpus": "own", **info, "seed": seed, "num_threads": n_threads,
        "replay_run": str(run_path), "cm_split": split, "cm_detector": detector,
        "cm_threshold": cm_thr, "cm_model_path": cm_block["model_path"],
        "cm_feature_config": {k: cm.fcfg.get(k) for k in ("vad", "highpass_hz", "align_crop")},
        "speaker_threshold": thr, "speaker_threshold_source": thr_source,
        "impostor_source": "own_corpus" if own_impostors else "common_voice",
        "n_impostor_speakers_common_voice": n_cv,
        "n_enrolled_speakers": len(templates),
        "enroll_sessions": {s: sorted(int(x) for x in g["session"].unique())
                            for s, g in enroll.groupby("speaker_id")},
        "replay_challenge": "digits of the source clip (worst case for the digit check)",
        "scenarios": system_rates(trials, float(cfg["eval"]["rate_ci"]["level"])),
        "rate_ci": "exact Clopper-Pearson",
        "note": ("Only eval-fold clips of the CM split are scored. Common Voice impostors (if "
                 "used) come from another recording domain, which also affects the CM score."),
    }
    trials.drop(columns=["source"]).to_csv(run_dir / "scores.csv", index=False,
                                           float_format="%.10g")
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return run_dir


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--replay-run", default=None, help="default: api.replay.model_path")
    ap.add_argument("--split", default=None, help="default: api.replay.split")
    ap.add_argument("--detector", default=None,
                    help="gmm | svm | selected (run_replay's dev-only choice); "
                         "default: api.replay.detector")
    ap.add_argument("--max-impostor", type=int, default=None,
                    help="Common Voice impostor speakers (single-speaker corpus)")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    if args.seed is not None:
        cfg["seed"] = args.seed
    r = cfg["api"]["replay"]
    run(cfg, args.replay_run or r["model_path"], args.split or r["split"],
        args.detector or r["detector"], args.run_id, args.max_impostor)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
