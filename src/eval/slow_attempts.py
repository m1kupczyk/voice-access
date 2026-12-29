"""What makes a live attempt slow: start-up, repeated ASR text, or a pause before the attempt.

Every attempt goes through the API service (webm/opus upload, temporary encrypted database):
1. the first attempts after the models are loaded, without and with the warm-up,
2. `repeats` back-to-back attempts with an ordinary clip and with a clip on which Whisper repeats
   one phrase,
3. for every pause in --gaps: wait, one attempt (`after`), and at once a second one (`again`).
macOS moves the memory of an idle process to its compressor and then to swap on disk. The resident
size before an attempt shows how much was moved; the MB read back during it come from system-wide
counters, so other programs add to them.

    python -m src.eval.slow_attempts --run-id <id> --gaps 15 47
"""

from __future__ import annotations

import argparse
import copy
import json
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

from src.api.service import VoiceAccessService, build_service
from src.api.template_crypto import create_key, key_path
from src.config import load_config
from src.eval.live_stats import SERVER_TIMES
from src.eval.resource_usage import MB, memory_counters
from src.eval.score_snapshot import encode_upload
from src.repro import make_run_dir, set_seed

COUNTERS = ("decompressed_mb", "swapped_in_mb")
STAGES = tuple(k for k in SERVER_TIMES if k != "receive_s")


class Runner:
    """Attempts of one enrolled account with the memory counters around each of them."""

    def __init__(self, svc: VoiceAccessService, enroll: bytes) -> None:
        self.svc, self.n = svc, 0
        self.uid = int(svc.enroll("bench", enroll)["user_id"])
        self.proc = psutil.Process()

    def attempt(self, data: bytes, **labels: Any) -> dict[str, Any]:
        now, nonce = time.time(), f"bench-{self.n}"
        self.n += 1
        self.svc.db.create_challenge(self.uid, nonce, "000000", now, now + 3600.0)
        before, count0 = self.proc.memory_info(), memory_counters()
        out = self.svc.verify(self.uid, nonce, data)
        count1, swap = memory_counters(), psutil.swap_memory()
        r = self.svc.db.get_attempt(int(out["attempt_id"]))
        return {**labels, **{k: r[k] for k in STAGES}, "text_length": len(r["asr_text"]),
                "score": r["score"], "cm_score": r["cm_score"], "recognized": r["recognized"],
                **{k: count1[k] - count0[k] for k in count1},
                "rss_before_mb": before.rss / MB, "swap_used_mb": swap.used / MB,
                "available_mb": psutil.virtual_memory().available / MB}


def summarize(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Median and maximum of the times per condition; identical = equal scores and digits."""
    df = pd.DataFrame(rows)
    out = []
    for key, g in df.groupby(["phase", "clip", "gap_s", "which"], sort=False, dropna=False):
        out.append({**dict(zip(("phase", "clip", "gap_s", "which"), key, strict=True)), "n": len(g),
                    **{f"{k}_median": float(g[k].median()) for k in STAGES},
                    "latency_s_max": float(g["latency_s"].max()),
                    "text_length_median": float(g["text_length"].median()),
                    **{f"{k}_max": float(g[k].max()) for k in COUNTERS if k in g},
                    "rss_before_mb_min": float(g["rss_before_mb"].min()),
                    "swap_used_mb_max": float(g["swap_used_mb"].max())})
    return out


def identical_results(rows: Sequence[dict[str, Any]]) -> bool:
    """Every clip got exactly one speaker score, CM score and digit string over the whole run."""
    df = pd.DataFrame(rows)
    return bool((df.groupby("clip")[["score", "cm_score", "recognized"]].nunique() == 1).all().all())


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--gaps", type=float, nargs="*", default=[], help="pauses in seconds, in order")
    args = ap.parse_args(argv)
    cfg = load_config()
    s = cfg["slow_attempts"]
    set_seed(int(cfg["seed"]))
    root = Path(cfg["paths"]["own_root"])
    clips = {"ordinary": encode_upload(root / s["clip"], cfg),
             "asr_loop": encode_upload(root / s["loop_clip"], cfg)}
    enroll = encode_upload(root / cfg["score_snapshot"]["enroll_clip"], cfg)
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="slow-attempts-") as tmp:
        for warm in (False, True):   # the second service also runs the later phases
            c = copy.deepcopy(cfg)
            c["api"].update(warmup_at_start=warm, db_path=str(Path(tmp) / f"{warm}.db"))
            c["api"]["template_encryption"]["key_file"] = str(Path(tmp) / f"{warm}.key")
            create_key(key_path(c))
            t0 = time.perf_counter()
            svc = build_service(c)
            load_s = time.perf_counter() - t0
            run = Runner(svc, enroll)
            for which in ("first", "second"):
                rows.append(run.attempt(clips["ordinary"], phase=f"start_warmup_{warm}",
                                        clip="ordinary", gap_s=0.0, which=which, load_s=load_s))
            if not warm:
                svc.db.close()
                del svc, run
        for i in range(int(s["repeats"])):
            for clip, data in clips.items():
                rows.append(run.attempt(data, phase="back_to_back", clip=clip, gap_s=0.0,
                                        which="any", repeat=i))
        for i, gap in enumerate(args.gaps):
            time.sleep(gap)
            for which in ("after", "again"):
                rows.append(run.attempt(clips["ordinary"], phase="pause", clip="ordinary",
                                        gap_s=gap, which=which, repeat=i))
            print(f"pause {gap:g} s: {rows[-2]['latency_s']:.2f} s, then "
                  f"{rows[-1]['latency_s']:.2f} s; resident before {rows[-2]['rss_before_mb']:.0f} MB",
                  flush=True)
        svc.db.close()
    b = pd.DataFrame(rows).query("phase == 'back_to_back'").groupby("clip")
    metrics = {"identical_results": identical_results(rows), "conditions": summarize(rows),
               "asr_loop_extra_s": float(np.subtract(*b["latency_s"].median()[["asr_loop", "ordinary"]])),
               "memory_total_mb": psutil.virtual_memory().total / MB}
    run_dir = make_run_dir(cfg, s["results_experiment"], args.run_id)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(run_dir / "attempts.csv", index=False)
    cols = ["phase", "clip", "gap_s", "which", "n", "latency_s_median", "latency_s_max",
            "decode_s_median", "cm_s_median", "asr_s_median", "speaker_s_median",
            "text_length_median", "rss_before_mb_min", "swap_used_mb_max",
            *(f"{k}_max" for k in COUNTERS if f"{k}_max" in metrics["conditions"][0])]
    print(pd.DataFrame(metrics["conditions"])[cols].round(2).to_string(index=False))
    print(f"identical results: {metrics['identical_results']}\n{run_dir}")


if __name__ == "__main__":
    main()
