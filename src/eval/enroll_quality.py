"""Measure the enrollment quality thresholds (api.enroll_quality) on existing recordings.

1. Voice consistency on LibriSpeech train-clean-100: recordings of one reader and recordings joined
   from two readers, speaker-disjoint dev/eval. The thresholds are quantiles of the one-reader
   recordings of dev, fixed by `enroll_quality_eval.false_reject_{error,warning}`; the detection and
   false rejection rates are reported on eval. LibriSpeech is used for this threshold only.
2. Level, clipping and noise on the live free-speech recordings of the first corpus (2 recordings of
   one speaker): as recorded and after made-up faults, with the cosine to the other session's
   recording. This shows where a fault starts to matter; it is no basis for a claim about people.

    python -m src.eval.enroll_quality --run-id <id>
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf

from src.config import load_config
from src.data.audio import process_audio
from src.data.own import index_path
from src.eval.metrics import rate_with_ci
from src.repro import make_run_dir, set_seed
from src.verification.enroll_quality import (
    signal_metrics,
    speech_parts,
    voice_consistency,
)
from src.verification.scoring import cosine_score

_CFG: dict[str, Any] = {}
_EMBED: Any = None


def _init(cfg: dict[str, Any]) -> None:
    """Load the embedder once per worker process."""
    global _CFG, _EMBED
    from src.models.ecapa import EcapaEmbedder

    _CFG, _EMBED = cfg, EcapaEmbedder(cfg).embed
    _EMBED(np.zeros(int(cfg["audio"]["sample_rate"]), dtype=np.float32))


def read_sex(speakers_txt: Path) -> dict[str, str]:
    """Reader id -> F / M from SPEAKERS.TXT (empty if the file is missing)."""
    if not speakers_txt.is_file():
        return {}
    rows = [ln.split("|") for ln in speakers_txt.read_text(encoding="utf-8").splitlines()
            if ln and not ln.startswith(";")]
    return {r[0].strip(): r[1].strip() for r in rows}


def plan_recordings(speakers: list[str], ev: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """Seeded recordings to build: one reader, or the last `fraction` read by another reader."""
    rng = np.random.default_rng(seed)
    order = [speakers[i] for i in rng.permutation(len(speakers))]
    n_dev = round(len(order) * float(ev["dev_fraction"]))
    out = []
    for fold, spk in (("dev", order[:n_dev]), ("eval", order[n_dev:])):
        for i, a in enumerate(spk):
            for sec in ev["durations_s"]:
                base = {"fold": fold, "a": a, "seconds": float(sec)}
                out += [{**base, "b": None, "fraction": 0.0, "seed": int(rng.integers(2**31))}
                        for _ in range(int(ev["single_repeats"]))]
                for f in ev["second_voice_fractions"]:
                    b = spk[(i + int(rng.integers(1, len(spk)))) % len(spk)]
                    out.append({**base, "b": b, "fraction": float(f),
                                "seed": int(rng.integers(2**31))})
    return out


def _read(root: Path, speaker: str, seconds: float, rng: np.random.Generator, sr: int) -> np.ndarray:
    """`seconds` of consecutive utterances from one random chapter of the reader."""
    chapters = sorted(p for p in (root / speaker).iterdir() if p.is_dir())
    files = sorted(chapters[int(rng.integers(len(chapters)))].glob("*.flac"))
    start = int(rng.integers(len(files)))
    need, got = int(seconds * sr), []
    for i in range(len(files)):
        x, r = sf.read(files[(start + i) % len(files)], dtype="float32")
        if r != sr:
            raise ValueError(f"unexpected sample rate {r}")
        got.append(x)
        if sum(map(len, got)) >= need:
            break
    return np.concatenate(got)[:need]


def score_recording(p: dict[str, Any]) -> dict[str, Any]:
    """Consistency of one planned recording (worker)."""
    sr = int(_CFG["audio"]["sample_rate"])
    root = Path(_CFG["gmm"]["librispeech_root"])
    rng = np.random.default_rng(p["seed"])
    x = _read(root, p["a"], p["seconds"] * (1.0 - p["fraction"]), rng, sr)
    if p["b"] is not None:
        x = np.concatenate([x, _read(root, p["b"], p["seconds"] * p["fraction"], rng, sr)])
    parts = speech_parts(process_audio(x, sr, _CFG, vad=False), _CFG)
    return {**p, "consistency": voice_consistency(parts, _EMBED)}


def consistency_report(rows: list[dict[str, Any]], sex: dict[str, str], ev: dict[str, Any],
                       level: float) -> dict[str, Any]:
    """Dev thresholds and eval rates; recordings with fewer than 2 parts are counted, not scored."""
    ok = [r for r in rows if r["consistency"] is not None]
    dev = np.array([r["consistency"] for r in ok if r["fold"] == "dev" and r["b"] is None])
    thr = {k: float(np.quantile(dev, float(ev[f"false_reject_{k}"]))) for k in ("error", "warning")}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in ok:
        if r["fold"] != "eval":
            continue
        kind = "one_voice" if r["b"] is None else f"two_voices_{r['fraction']:g}"
        groups[kind].append(r)
        groups[f"{kind}/{r['seconds']:g}s"].append(r)
        if r["b"] is not None:
            groups["two_voices"].append(r)
            same = sex.get(r["a"]) == sex.get(r["b"])
            groups[f"two_voices/{'same_sex' if same else 'other_sex'}"].append(r)
    out = {}
    for g, rs in sorted(groups.items()):
        c = np.array([r["consistency"] for r in rs])
        out[g] = {"n": len(rs), "n_speakers": len({r["a"] for r in rs}),
                  "consistency_quantiles": dict(zip(("min", "p05", "p50", "p95", "max"),
                                                    np.quantile(c, (0, .05, .5, .95, 1)).tolist(),
                                                    strict=True)),
                  **{f"below_{k}": rate_with_ci(int((c < t).sum()), len(rs), level)
                     for k, t in thr.items()}}
    return {"thresholds_from_dev": thr, "n_dev_one_voice": len(dev),
            "n_unscored": len(rows) - len(ok), "eval": out,
            "note": "rate CIs assume independent recordings; each reader appears several times"}


def _fault(x: np.ndarray, kind: str, value: float, rng: np.random.Generator) -> np.ndarray:
    if kind == "gain_db":            # quieter, stored as 16-bit like the recordings
        return np.round(x * 10 ** (value / 20) * 32767) / 32767
    if kind == "clip_gain_db":       # louder than full scale
        return np.clip(x * 10 ** (value / 20), -1.0, 1.0)
    if kind == "noise_db":           # white noise this far below the recording's mean power
        rms = np.sqrt(np.mean(x**2)) * 10 ** (value / 20)
        return x + rng.standard_normal(x.size) * rms
    raise ValueError(kind)


def fault_report(cfg: dict[str, Any], seed: int) -> dict[str, Any]:
    """Metrics of the own free-speech recordings, as recorded and with made-up faults."""
    df = pd.read_csv(index_path(cfg), dtype=str).fillna("")
    paths = list(df[df["kind"] == "free"]["path"])
    raw = [sf.read(Path(cfg["paths"]["own_root"]) / p, dtype="float32")[0] for p in paths]
    sr = int(cfg["audio"]["sample_rate"])

    def audio(x: np.ndarray) -> np.ndarray:
        return process_audio(x.astype(np.float32), sr, cfg, vad=False)

    ref = [_EMBED(audio(x)) for x in raw]
    out = []
    faults = [("none", 0.0)] + [(k, float(v)) for k, vs in
                                cfg["enroll_quality_eval"]["faults"].items() for v in vs]
    for i, x in enumerate(raw):
        rng = np.random.default_rng(seed)
        for kind, value in faults:
            y = x if kind == "none" else _fault(x, kind, value, rng)
            a = audio(y)
            out.append({"recording": i + 1, "fault": kind, "value": value,
                        **signal_metrics(y, a, cfg),
                        "consistency": voice_consistency(speech_parts(a, cfg), _EMBED),
                        "cosine_to_other_session": cosine_score(ref[1 - i], _EMBED(a))})
    return {"n_recordings": len(raw), "n_speakers": 1, "rows": out}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args(argv)
    cfg = load_config()
    ev = cfg["enroll_quality_eval"]
    seed = int(cfg["seed"])
    set_seed(seed)
    root = Path(cfg["gmm"]["librispeech_root"])
    plan = plan_recordings(sorted(p.name for p in root.iterdir() if p.is_dir()), ev, seed)
    with ProcessPoolExecutor(int(ev["workers"]), initializer=_init, initargs=(cfg,)) as ex:
        rows = list(ex.map(score_recording, plan, chunksize=8))
    _init(cfg)
    metrics = {
        "consistency": consistency_report(rows, read_sex(root.parent / "SPEAKERS.TXT"), ev,
                                          float(cfg["eval"]["rate_ci"]["level"])),
        "signal": fault_report(cfg, seed)}
    run_dir = make_run_dir(cfg, ev["results_experiment"], args.run_id)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(run_dir / "scores.csv", index=False)
    print(json.dumps(metrics["consistency"], indent=1))
    print(pd.DataFrame(metrics["signal"]["rows"]).round(4).to_string())
    print(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
