"""Rates, bounds, verdicts and the publication rule of a recording series (docs/ANALYSIS_PLAN.md).

A trial table has one row per trial: `speaker` (who spoke, or whose clip was played), `claimed`
(attacked or own account), `unit` (source clip; the attempt itself in live tests) and `error` (0/1).
Everything returned here is an aggregate without identifiers.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.eval.criteria import VERDICTS, estimate_icc, upper_bound, verdict
from src.eval.metrics import rate_with_ci

NOT_ASSESSED = "not_assessed"
TRIAL_COLUMNS = ("speaker", "claimed", "unit", "error")
# Worst first; a planned device without data cannot be outweighed by the others.
SEVERITY = (VERDICTS[2], NOT_ASSESSED, VERDICTS[1], VERDICTS[0])


def cluster_size(clusters: np.ndarray) -> float:
    """Sum m^2 / n: trials per cluster in the design effect; equals m for equal clusters."""
    _, m = np.unique(clusters, return_counts=True)
    return float((m.astype(float) ** 2).sum() / m.sum())


def bootstrap_upper(error: np.ndarray, speaker: np.ndarray, unit: np.ndarray,
                    account: np.ndarray | None, n_resamples: int, confidence: float,
                    seed: int) -> float:
    """One-sided percentile bound of the two-level bootstrap: speakers, then their source clips.

    A speaker drawn c times contributes c independent resamples of their clips. With `account`
    (FAR) the attacked accounts are resampled as well. Resamples without any trial are left out.
    """
    rng = np.random.default_rng(seed)
    _, spk = np.unique(speaker, return_inverse=True)
    n_spk = int(spk.max()) + 1
    drawn = rng.multinomial(n_spk, np.full(n_spk, 1.0 / n_spk), size=n_resamples)
    weights = np.empty((n_resamples, error.size), dtype=np.float64)
    for s in range(n_spk):
        idx = np.flatnonzero(spk == s)
        _, u = np.unique(unit[idx], return_inverse=True)
        k = int(u.max()) + 1
        weights[:, idx] = rng.multinomial(drawn[:, s] * k, np.full(k, 1.0 / k))[:, u]
    if account is not None:
        _, acc = np.unique(account, return_inverse=True)
        k = int(acc.max()) + 1
        weights *= rng.multinomial(k, np.full(k, 1.0 / k), size=n_resamples)[:, acc]
    total = weights.sum(axis=1)
    ok = total > 0
    return float(np.quantile((weights @ error)[ok] / total[ok], confidence))


def summed_bound(k: int, n: int, clusters: Iterable[Mapping[str, Any]], assumed: float,
                 confidence: float) -> float:
    """Exact bound with the design effects of all clusterings added: n / (1 + sum (m - 1) * icc).

    The larger estimated correlation counts as at least `assumed`, the other one as estimated.
    Never below the bound of any single clustering.
    """
    ranked = sorted(clusters, reverse=True,
                    key=lambda b: (b["icc_estimated"] or 0.0, b["trials_per_cluster"]))
    design = 1.0
    for i, b in enumerate(ranked):
        est = b["icc_estimated"] or 0.0
        design += (b["trials_per_cluster"] - 1.0) * (max(assumed, est) if i == 0 else est)
    return max(upper_bound(k, n, design, 1.0, confidence), *(b["upper"] for b in ranked))


def primary_bound(t: pd.DataFrame, c: Mapping[str, Any], by_account: bool = False
                  ) -> dict[str, Any]:
    """Exact bound on the effective sample size; for FAR the worse of speakers and accounts."""
    err, k, n = t["error"].to_numpy(), int(t["error"].sum()), len(t)
    conf, assumed = float(c["confidence"]), float(c["icc"])
    names = ("speaker", "claimed") if by_account else ("speaker",)
    out: dict[str, Any] = {"clusters": {}, "sensitivity": {}}
    for name in names:
        cl = t[name].to_numpy()
        m, est = cluster_size(cl), estimate_icc(err, cl)
        used = max(assumed, est or 0.0)
        out["clusters"]["account" if name == "claimed" else name] = {
            "n": len(np.unique(cl)), "trials_per_cluster": m, "icc_estimated": est,
            "icc_used": used, "upper": upper_bound(k, n, m, used, conf)}
    out["upper_single"] = max(b["upper"] for b in out["clusters"].values())
    out["upper_summed"] = summed_bound(k, n, out["clusters"].values(), assumed, conf) \
        if by_account else out["upper_single"]
    out["upper"] = out["upper_single"]
    for r in c["icc_sensitivity"]:
        out["sensitivity"][str(r)] = max(
            upper_bound(k, n, b["trials_per_cluster"], float(r), conf)
            for b in out["clusters"].values())
    return out


def rate_block(t: pd.DataFrame, cfg: Mapping[str, Any], by_account: bool = False,
               bounds: bool = True) -> dict[str, Any]:
    """Error rate with the bounds of section 5 of the plan; `bounds=False` for one person."""
    n, k = len(t), int(t["error"].sum())
    out: dict[str, Any] = {"k": k, "n": n, "rate": k / n if n else None,
                           "n_speakers": int(t["speaker"].nunique())}
    if n == 0:
        return out
    out["ci_if_independent"] = rate_with_ci(k, n, float(cfg["eval"]["rate_ci"]["level"]))["ci"]
    if not bounds or out["n_speakers"] < 2:
        return out
    out["n_speakers_with_error"] = int(t.loc[t["error"] == 1, "speaker"].nunique())
    p = primary_bound(t, cfg["criteria"], by_account)
    b = None
    if k:
        b = bootstrap_upper(t["error"].to_numpy(), t["speaker"].to_numpy(), t["unit"].to_numpy(),
                            t["claimed"].to_numpy() if by_account else None,
                            int(cfg["eval"]["bootstrap"]["n_resamples"]),
                            float(cfg["criteria"]["confidence"]), int(cfg["seed"]))
    return {**out, "upper": p["upper"] if b is None else max(p["upper"], b),
            "upper_primary": p["upper"], "upper_bootstrap": b,
            "upper_by_assumed_icc": p["sensitivity"], "clusters": p["clusters"]}


def assess(block: Mapping[str, Any], limit: float, min_speakers: int = 2) -> str:
    """Verdict of one rate block, `not_assessed` without enough people."""
    if not block["n"] or block["n_speakers"] < min_speakers:
        return NOT_ASSESSED
    return verdict(block["k"], block["n"], block["upper"], limit)


def worst(verdicts: Iterable[str]) -> str:
    """Worst verdict: not_met, then not_assessed, not_demonstrated, met."""
    return min(verdicts, key=SEVERITY.index, default=NOT_ASSESSED)


# publication rule

def reveals_small_group(sets: Iterable[frozenset[str]], minimum: int) -> bool:
    """True if sums and differences of totals over `sets` can give a total of < `minimum` people.

    A combination of the totals is a vector in the span of the indicator vectors. One that is zero
    for everybody outside a set T exists exactly if leaving out the columns of T lowers the rank.
    """
    from itertools import combinations

    rows = [s for s in sets if s]
    people = sorted(set().union(*rows)) if rows else []
    if not people:
        return False
    a = np.array([[p in s for p in people] for s in rows], dtype=np.float64)
    rank = np.linalg.matrix_rank(a)
    size = min(minimum - 1, len(people))
    return any(np.linalg.matrix_rank(np.delete(a, t, axis=1)) < rank if size < len(people) else True
               for t in combinations(range(len(people)), size))


@dataclass
class PublicationGate:
    """Decides which group results may be published, all of them together.

    `measure` names a kind of trial; only results of the same measure can be subtracted from each
    other. Results are asked for in order of priority, the main result first.
    """

    minimum: int
    published: dict[str, set[frozenset[str]]] = field(default_factory=dict)
    refused: list[str] = field(default_factory=list)

    def allow(self, name: str, parts: Mapping[str, Iterable[str]]) -> bool:
        """Accept a comparison made of {measure: people with trials}, all parts or none."""
        sets = {m: frozenset(p) for m, p in parts.items()}
        ok = bool(sets) and all(
            not s or not reveals_small_group([*self.published.get(m, ()), s], self.minimum)
            for m, s in sets.items())
        if not ok:
            self.refused.append(name)
            return False
        for m, s in sets.items():
            self.published.setdefault(m, set()).add(s)
        return True
