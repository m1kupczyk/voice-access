"""Acceptance criteria of the new series: confidence bounds for clustered trials and verdicts.

Trials of one speaker are not independent, so the exact one-sided Clopper-Pearson bound is computed
on an effective number of trials n / (1 + (m - 1) * icc), m = trials per speaker. `icc` is the mean
correlation of errors over all pairs of trials of a speaker, pairs from the same source clip
included. The bound also exists with zero errors, where a bootstrap gives [0, 0].

    python -m src.eval.criteria --run-id multi1_design

writes, before any recording, what the planned numbers of trials can demonstrate
(results/<criteria.results_experiment>/<run_id>/: metrics.json, table.md).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.config import load_config
from src.repro import make_run_dir

VERDICTS = ("met", "not_demonstrated", "not_met")


def effective_n(n: float, per_cluster: float, icc: float) -> float:
    """Number of independent trials worth `n` trials in clusters of (mean) size `per_cluster`."""
    if n <= 0 or per_cluster <= 0 or not 0.0 <= icc <= 1.0:
        raise ValueError(f"invalid n={n}, per_cluster={per_cluster}, icc={icc}")
    return n / (1.0 + max(per_cluster - 1.0, 0.0) * icc)


def upper_bound(k: float, n: int, per_cluster: float, icc: float, confidence: float) -> float:
    """One-sided upper confidence bound of the error rate k/n on the effective sample size."""
    from scipy.stats import beta

    if not 0 <= k <= n:
        raise ValueError(f"invalid counts k={k}, n={n}")
    if k == n:
        return 1.0
    ne = effective_n(n, per_cluster, icc)
    ke = k * ne / n
    return float(beta.ppf(confidence, ke + 1.0, ne - ke))


def estimate_icc(errors: np.ndarray, clusters: np.ndarray) -> float | None:
    """ANOVA estimate of the intra-class correlation, clipped to [0, 1].

    None if it cannot be estimated: fewer than 2 clusters, no repeated trials, or no variation
    (e.g. zero errors).
    """
    y = np.asarray(errors, dtype=np.float64)
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    m = np.bincount(inv).astype(np.float64)
    k, n = len(m), len(y)
    if k < 2 or n == k or np.ptp(y) == 0:
        return None
    means = np.bincount(inv, weights=y) / m
    msb = float((m * (means - y.mean()) ** 2).sum() / (k - 1))
    msw = float(((y - means[inv]) ** 2).sum() / (n - k))
    m0 = (n - (m**2).sum() / n) / (k - 1)
    return float(np.clip((msb - msw) / (msb + (m0 - 1.0) * msw), 0.0, 1.0))


def verdict(k: int, n: int, upper: float, limit: float) -> str:
    """met: upper bound within the limit; not_demonstrated: only the rate is; not_met: neither."""
    if k / n > limit:
        return VERDICTS[2]
    return VERDICTS[0] if upper <= limit else VERDICTS[1]


def max_errors(n: int, per_cluster: float, icc: float, confidence: float, limit: float) -> int:
    """Largest error count that still meets the limit; -1 if not even zero errors do."""
    k = -1
    while k + 1 <= n and upper_bound(k + 1, n, per_cluster, icc, confidence) <= limit:
        k += 1
    return k


def design_table(c: dict[str, Any]) -> list[dict[str, Any]]:
    """Per criterion and number of new speakers: trials, zero-error bounds, allowed errors."""
    conf, icc = float(c["confidence"]), float(c["icc"])
    rows = []
    for cid, q in c["limits"].items():
        for s in c["new_speakers"]:
            m = int(q["n_per_speaker"]) * (int(s) if q.get("per_other_account") else 1)
            n, limit = m * int(s), float(q["limit"])
            rows.append({
                "id": cid, "metric": q["metric"], "limit": limit, "new_speakers": int(s), "n": n,
                "per_speaker": m, "n_effective": effective_n(n, m, icc),
                "upper_zero_errors": {str(r): upper_bound(0, n, m, float(r), conf)
                                      for r in c["icc_sensitivity"]},
                "max_errors": {str(r): max_errors(n, m, float(r), conf, limit)
                               for r in c["icc_sensitivity"]}})
    return rows


def table_md(rows: list[dict[str, Any]], c: dict[str, Any]) -> str:
    """Markdown version of the design table (percent; errors at the primary icc)."""
    iccs = [str(r) for r in c["icc_sensitivity"]]
    head = (f"One-sided {float(c['confidence']):.0%} upper bound with zero errors, by assumed icc; "
            f"last column: largest error count that still meets the limit at icc {c['icc']} "
            "(- = not even zero errors do).")
    out = [head, "",
           "| ID | Metric | Limit | New speakers | n | "
           + " | ".join(f"icc {r}" for r in iccs) + " | Max errors |",
           "|" + "---|" * (6 + len(iccs))]
    for r in rows:
        k = r["max_errors"][str(c["icc"])]
        out.append(f"| {r['id']} | {r['metric']} | {r['limit']:.0%} | {r['new_speakers']} | "
                   f"{r['n']} | " + " | ".join(f"{r['upper_zero_errors'][i]:.1%}" for i in iccs)
                   + f" | {k if k >= 0 else '-'} |")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args(argv)
    cfg = load_config()
    c = cfg["criteria"]
    rows = design_table(c)
    run_dir: Path = make_run_dir(cfg, c["results_experiment"], args.run_id)
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"kind": "sample_size_design", "confidence": c["confidence"], "icc": c["icc"],
                   "note": "computed from planned trial counts, no recordings involved",
                   "rows": rows}, f, indent=2)
    (run_dir / "table.md").write_text(table_md(rows, c), encoding="utf-8")
    print(table_md(rows, c))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
