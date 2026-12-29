"""Snapshot of the API scores and decisions on existing recordings, to compare two code versions.

Every first-corpus clip goes through the code the API runs: `VoiceAccessService.enroll` / `verify`
on webm/opus bytes (the browser format, so ffmpeg decodes them) with the template written to and
read back from a temporary SQLite database (encrypted with a temporary key). Whisper runs on the live digit clips and on a seeded
sample of the replayed ones (part `asr`); the other clips get speaker and CM scores only (part
`scores`, no Whisper model in memory). The parts are separate processes.

    python -m src.eval.score_snapshot run --run-id before --part asr
    python -m src.eval.score_snapshot run --run-id before --part scores
    python -m src.eval.score_snapshot report --run-id before
    python -m src.eval.score_snapshot report --run-id after --compare before

Per-clip rows stay in `score_snapshot.local_dir` (gitignored). results/<experiment>/<run_id>/ gets
aggregate counts and checksums over the exact float values. No threshold or model is chosen here.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import tempfile
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from src.api.db import open_database
from src.api.service import (
    VoiceAccessService,
    build_service,
    load_replay_detector,
    load_threshold,
)
from src.api.template_crypto import create_key, key_path
from src.challenge.asr import WhisperASR
from src.config import DEFAULT_CONFIG_PATH, load_config
from src.data.own import REPLAY_KIND, index_path
from src.models.ecapa import EcapaEmbedder
from src.repro import make_run_dir, set_seed

PARTS = ("asr", "scores")
# checksum name -> row fields it covers
CHECKSUMS = {
    "inputs": ("path", "input_sha256"),
    "speaker_scores": ("path", "score"),
    "cm_scores": ("path", "cm_score"),
    "digits": ("path", "asr_text", "recognized"),
    "decisions": ("path", "digits_ok", "score_ok", "cm_ok", "accepted", "reject_reason"),
}


def load_clips(cfg: dict[str, Any]) -> pd.DataFrame:
    """First-corpus index with a `part` column (see module docstring), in index order."""
    df = pd.read_csv(index_path(cfg), dtype=str).fillna("")
    s = cfg["score_snapshot"]
    src_kind = df.set_index("path")["kind"]
    replayed_digits = (df["kind"] == REPLAY_KIND) & (df["source_clip"].map(src_kind) == "digits")
    sample = df[replayed_digits].groupby(["session", "device", "distance"]).sample(
        n=int(s["asr_replays_per_set"]), random_state=int(cfg["seed"]))
    use_asr = (df["kind"] == "digits") | df.index.isin(sample.index)
    return df.assign(part=use_asr.map({True: "asr", False: "scores"}))


def encode_upload(path: Path, cfg: dict[str, Any]) -> bytes:
    """Recording as deterministic mono webm/opus bytes, the format a browser uploads."""
    a, s = cfg["api"], cfg["score_snapshot"]
    cmd = [a["ffmpeg_bin"], "-nostdin", "-loglevel", "error", "-i", str(path), "-c:a", "libopus",
           "-b:a", str(int(a["audio_bits_per_second"])), "-ac", "1",
           "-ar", str(int(s["upload_sample_rate"])), "-fflags", "+bitexact", "-flags:a",
           "+bitexact", "-map_metadata", "-1", "-f", "webm", "pipe:1"]
    return subprocess.run(cmd, capture_output=True, check=True,
                          timeout=float(a["ffmpeg_timeout_seconds"])).stdout


def open_service(cfg: dict[str, Any], part: str) -> VoiceAccessService:
    """The API service; part `scores` replaces Whisper by an empty transcript."""
    if part == "asr":
        return build_service(cfg)
    threshold, source = load_threshold(cfg)
    replay, replay_thr = load_replay_detector(cfg)
    return VoiceAccessService(cfg, open_database(cfg), EcapaEmbedder(cfg),
                              WhisperASR(cfg, transcriber=lambda _: ""), threshold, source,
                              replay, replay_thr)


def _hex(x: float | None) -> str | None:
    return None if x is None else float(x).hex()


def score_clips(svc: VoiceAccessService, clips: pd.DataFrame, root: Path,
                enroll_clip: str) -> list[dict[str, Any]]:
    """Enroll once, then verify every clip against a challenge equal to its prompt."""
    cfg = svc.cfg
    uid = int(svc.enroll("snapshot", encode_upload(root / enroll_clip, cfg))["user_id"])
    template = svc.db.get_embeddings(uid, svc.model_name)[0]
    rows: list[dict[str, Any]] = [{"template_sha256": hashlib.sha256(template.tobytes()).hexdigest()}]
    for i, c in enumerate(clips.itertuples()):
        data = encode_upload(root / c.path, cfg)
        now = time.time()
        svc.db.create_challenge(uid, f"snapshot-{i}", c.prompt, now, now + 3600.0)
        r = svc.verify(uid, f"snapshot-{i}", data)
        rows.append({
            "path": c.path, "kind": c.kind, "input_sha256": hashlib.sha256(data).hexdigest(),
            "score": _hex(r["speaker"]["score"]), "cm_score": _hex(r["replay"]["score"]),
            "asr_text": r["asr"]["text"], "recognized": r["asr"]["recognized"],
            "digits_ok": r["asr"]["digits_ok"], "score_ok": r["speaker"]["score_ok"],
            "cm_ok": r["replay"]["cm_ok"], "accepted": r["accepted"],
            "reject_reason": r["reject_reason"]})
    return rows


def checksum(rows: Iterable[dict[str, Any]], fields: Sequence[str]) -> str:
    """SHA-256 over the given fields of all rows, ordered by path."""
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda r: r["path"]):
        h.update(json.dumps([r[f] for f in fields], ensure_ascii=False).encode() + b"\n")
    return h.hexdigest()


def summarize(parts: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Aggregate counts and checksums of one snapshot (no per-clip values)."""
    head = {p: rows[0]["template_sha256"] for p, rows in parts.items()}
    clips = {p: rows[1:] for p, rows in parts.items()}
    every = [r for rs in clips.values() for r in rs]
    counts = {}
    for p, rs in clips.items():
        for kind in sorted({r["kind"] for r in rs}):
            sel = [r for r in rs if r["kind"] == kind]
            counts[f"{p}/{kind}"] = {"n": len(sel), **{
                k: sum(bool(r[k]) for r in sel) for k in ("score_ok", "cm_ok")
                + (("digits_ok", "accepted") if p == "asr" else ())}}
    return {"n_clips": len(every), "n_asr_clips": len(clips["asr"]),
            "template_sha256": head, "counts": counts,
            "sha256": {k: checksum(every, f) for k, f in CHECKSUMS.items()}}


def compare(a: dict[str, list[dict[str, Any]]], b: dict[str, list[dict[str, Any]]]
            ) -> dict[str, Any]:
    """Number of clips whose fields differ, and the largest absolute score differences."""
    def by_path(parts: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
        return {r["path"]: r for rs in parts.values() for r in rs[1:]}

    x, y = by_path(a), by_path(b)
    common = sorted(set(x) & set(y))
    n_diff = {k: sum(any(x[p][f] != y[p][f] for f in fields) for p in common)
              for k, fields in CHECKSUMS.items()}

    def max_abs(field: str) -> float:
        d = [abs(float.fromhex(x[p][field]) - float.fromhex(y[p][field])) for p in common
             if x[p][field] is not None and y[p][field] is not None]
        return max(d, default=0.0)

    same_template = [a[p][0] for p in PARTS] == [b[p][0] for p in PARTS]
    return {"n_common": len(common), "n_only_in_one": len(set(x) ^ set(y)),
            "same_template": same_template, "n_clips_different": n_diff,
            "max_abs_diff": {"speaker_score": max_abs("score"), "cm_score": max_abs("cm_score")},
            "identical": same_template and set(x) == set(y) and not any(n_diff.values())}


def _local(cfg: dict[str, Any], run_id: str, part: str) -> Path:
    return Path(cfg["score_snapshot"]["local_dir"]) / run_id / f"{part}.json"


def _read(cfg: dict[str, Any], run_id: str) -> dict[str, list[dict[str, Any]]]:
    return {p: json.loads(_local(cfg, run_id, p).read_text(encoding="utf-8")) for p in PARTS}


def run_part(cfg: dict[str, Any], run_id: str, part: str, limit: int | None = None) -> Path:
    """Score one part on a temporary database and store the per-clip rows locally."""
    out = _local(cfg, run_id, part)
    if out.exists():
        raise SystemExit(f"{out} exists")
    set_seed(int(cfg["seed"]))
    clips = load_clips(cfg)
    clips = clips[clips["part"] == part].head(limit)
    with tempfile.TemporaryDirectory(prefix="score-snapshot-") as tmp:
        c = copy.deepcopy(cfg)
        c["api"]["db_path"] = str(Path(tmp) / "snapshot.db")
        c["api"]["template_encryption"]["key_file"] = str(Path(tmp) / "snapshot.key")
        create_key(key_path(c))
        svc = open_service(c, part)
        try:
            rows = score_clips(svc, clips, Path(cfg["paths"]["own_root"]),
                               cfg["score_snapshot"]["enroll_clip"])
        finally:
            svc.db.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return out


def report(cfg: dict[str, Any], run_id: str, compare_to: str | None) -> dict[str, Any]:
    """Write metrics.json from the stored parts, with the comparison to another run if given."""
    parts = _read(cfg, run_id)
    metrics = summarize(parts)
    if compare_to is not None:
        metrics["comparison"] = {"with": compare_to, **compare(_read(cfg, compare_to), parts)}
    run_dir = make_run_dir(cfg, cfg["score_snapshot"]["results_experiment"], run_id)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"{run_dir / 'metrics.json'}")
    return metrics


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="score one part")
    r.add_argument("--part", choices=PARTS, required=True)
    r.add_argument("--limit", type=int, default=None, help="first n clips only (smoke test)")
    p = sub.add_parser("report", help="aggregate both parts into results/")
    p.add_argument("--compare", default=None, help="run id of the reference snapshot")
    for x in (r, p):
        x.add_argument("--run-id", required=True)
        x.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.command == "run":
        t0 = time.perf_counter()
        out = run_part(cfg, args.run_id, args.part, args.limit)
        print(f"{out} ({time.perf_counter() - t0:.0f} s)")
    else:
        m = report(cfg, args.run_id, args.compare)
        print(json.dumps(m.get("comparison", m["counts"]), indent=2))


if __name__ == "__main__":
    main()
