"""Simulation of the bounds in section 5 of docs/ANALYSIS_PLAN.md on made-up correlated trials.

NOT A RESEARCH RESULT: no recording is involved. The table gives how often the bound falls below the
true error rate, for the planned numbers of trials; at most 1 - confidence is wanted. The true rate
is the limit of a requirement, where a bound that is too low means a wrong "met", and a multiple of
it, because with few people the bound can never get below the limit itself. The bound comes from the function used in the analysis (src.eval.series_stats.rate_block), with the
correlation estimated from each simulated data set.

    python -m src.eval.criteria_simulation --run-id multi1_coverage_simulation

Error probabilities: per speaker from a beta distribution whose intra-class correlation is `icc`;
for FAR also a crossed case, where speakers and attacked accounts both have correlation `icc`
(normal effects on the probit scale).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config
from src.eval.series_stats import primary_bound, rate_block
from src.repro import make_run_dir

NOTE = "SIMULATION on made-up trials, not a research result; no recordings involved"


def design(cid: str, q: dict[str, Any], n_new: int, impostor_accounts: int
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """(speaker, account, source clip, is FAR) of every planned trial; speaker 0 is not simulated."""
    if q.get("per_other_account"):                       # every clip against all other accounts
        s, c, a = np.array([(s, s * 1000 + c, a) for s in range(1, n_new + 1)
                            for a in range(n_new + 1) if a != s
                            for c in range(int(q["n_per_speaker"]))]).T
        return s, a, c, True
    m = int(q["n_per_speaker"])
    s = np.repeat(np.arange(1, n_new + 1), m)
    unit = np.arange(s.size)
    if cid == "WN-02":                                   # next accounts of the group, cyclically
        k = m // impostor_accounts
        step = np.tile(np.repeat(np.arange(1, impostor_accounts + 1), k), n_new)
        return s, (s + step) % (n_new + 1), unit, True
    if cid == "WN-05":                                   # each clip played from two distances
        unit = unit // 2
    return s, s, unit, False


def latent_correlation(p: float, icc: float) -> float:
    """Correlation of two normal variables whose exceedances with rate p correlate by `icc`."""
    from scipy.optimize import brentq
    from scipy.stats import multivariate_normal, norm

    if icc == 0:
        return 0.0
    t = norm.ppf(p)

    def gap(r: float) -> float:
        both = multivariate_normal.cdf([t, t], cov=[[1.0, r], [r, 1.0]])
        return (both - p * p) / (p * (1 - p)) - icc

    return float(brentq(gap, 0.0, 0.999))


def nested(p: float, icc: float) -> Callable[..., np.ndarray]:
    """Error probability per trial: one beta draw per speaker."""
    def draw(rng: np.random.Generator, s: np.ndarray, a: np.ndarray) -> np.ndarray:
        n = int(s.max()) + 1
        v = np.full(n, p) if icc == 0 else rng.beta(p * (1 / icc - 1), (1 - p) * (1 / icc - 1), n)
        return v[s]
    return draw


def crossed(p: float, icc: float) -> Callable[..., np.ndarray] | None:
    """Speaker and account effects of equal size; None if their variances would exceed the total."""
    from scipy.stats import norm

    v = latent_correlation(p, icc)
    if 2 * v >= 1:
        return None

    def draw(rng: np.random.Generator, s: np.ndarray, a: np.ndarray) -> np.ndarray:
        n = int(max(s.max(), a.max())) + 1
        z = np.sqrt(v) * (rng.standard_normal(n)[s] + rng.standard_normal(n)[a])
        return norm.cdf((norm.ppf(p) + z) / np.sqrt(1 - 2 * v))
    return draw


def miss_rate(cfg: dict[str, Any], structure: tuple[np.ndarray, np.ndarray, np.ndarray, bool],
              draw: Callable[..., np.ndarray], true_rate: float, repeats: int, seed: int) -> float:
    """Share of simulated series whose bound is below the true rate."""
    s, a, unit, is_far = structure
    rng = np.random.default_rng(seed)
    missed = 0
    for _ in range(repeats):
        t = pd.DataFrame({"speaker": s, "claimed": a, "unit": unit,
                          "error": (rng.random(s.size) < draw(rng, s, a)).astype(int)})
        # the final bound is the larger of two: the bootstrap matters only if the first one misses
        if primary_bound(t, cfg["criteria"], is_far)["upper"] < true_rate:
            missed += rate_block(t, cfg, is_far)["upper"] < true_rate
    return missed / repeats


MAKERS = {"speaker": nested, "speaker_and_account": crossed}


def cell(cfg: dict[str, Any], cid: str, kind: str, rate: float, n_new: int, icc: float,
         repeats: int) -> float | None:
    """One number of the table; every cell starts from the seed, so the order does not matter."""
    draw = MAKERS[kind](rate, icc)
    if draw is None:
        return None
    live = next(iter(cfg["own_corpus"]["series"].values()))["live"]
    structure = design(cid, cfg["criteria"]["limits"][cid], n_new, int(live["impostor_accounts"]))
    return miss_rate(cfg, structure, draw, rate, repeats, int(cfg["seed"]))


def simulate(cfg: dict[str, Any], repeats: int) -> list[dict[str, Any]]:
    """Rows per requirement and generator, with the miss rate per people and true correlation."""
    c = cfg["coverage_simulation"]
    live = next(iter(cfg["own_corpus"]["series"].values()))["live"]
    rows = []
    with ProcessPoolExecutor(int(c["workers"])) as pool:
        for cid, q in cfg["criteria"]["limits"].items():
            kinds = MAKERS if cid in ("WN-01", "WN-02") else ("speaker",)
            for kind, f, n in product(kinds, c["rate_factors"], c["new_speakers"]):
                rate = float(f) * float(q["limit"])
                size = design(cid, q, int(n), int(live["impostor_accounts"]))[0].size
                rows.append({"id": cid, "limit": float(q["limit"]), "true_rate": rate,
                             "correlated_by": kind, "new_speakers": int(n), "n": int(size),
                             "bound_too_low": {str(r): pool.submit(
                                 cell, cfg, cid, kind, rate, int(n), float(r), repeats)
                                 for r in c["icc"]}})
        for row in rows:
            row["bound_too_low"] = {r: x.result() for r, x in row["bound_too_low"].items()}
            print(row, flush=True)
    return rows


def table_md(rows: list[dict[str, Any]], repeats: int, confidence: float) -> str:
    iccs = list(rows[0]["bound_too_low"])
    out = ["# SYMULACJA, nie wynik badań", "",
           ("Wymyślone próby, bez żadnych nagrań. Tabela podaje, jak często górna granica wypada poniżej "
            "prawdziwego odsetka błędów, w zależności od prawdziwej korelacji błędów r. Korelację szacuje się "
            "z danych tak samo jak w analizie. "
            f"Pożądane: najwyżej {1 - confidence:.0%}. Powtórzeń: {repeats}."), "",
           ("Gdy prawdziwy odsetek jest równy progowi, za niska granica oznacza błędną ocenę „spełnione”. Przy "
            "małej liczbie osób granica nie może zejść poniżej progu nawet przy zerze błędów i wtedy jest tam 0%; "
            "dlatego są też wiersze z odsetkiem dwa razy większym."), "",
           "| Wymaganie | Próg | Prawdziwy odsetek | Korelacja | Nowe osoby | Próby | "
           + " | ".join(f"r = {i.replace('.', ',')}" for i in iccs) + " |",
           "|---|---:|---:|---|---:|---:|" + "---:|" * len(iccs)]
    kind = {"speaker": "osoby", "speaker_and_account": "osoby i konta"}
    for r in rows:
        cells = [("–" if v is None else f"{v:.1%}".replace(".", ",")) for v in r["bound_too_low"].values()]
        out.append(f"| {r['id']} | {r['limit']:.0%} | {r['true_rate']:.0%} | {kind[r['correlated_by']]} | "
                   f"{r['new_speakers']} | {r['n']} | " + " | ".join(cells) + " |")
    out += ["", "– : takiej korelacji osób i kont naraz nie da się uzyskać w tym modelu."]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--repeats", type=int, default=None, help="default: coverage_simulation.repeats")
    args = ap.parse_args(argv)
    cfg = load_config()
    c = cfg["coverage_simulation"]
    repeats = args.repeats or int(c["repeats"])
    small = {k: cfg[k] for k in ("seed", "runtime", "criteria", "coverage_simulation")} | {
        "paths": {"results_dir": cfg["paths"]["results_dir"]},
        "eval": {"bootstrap": cfg["eval"]["bootstrap"]}}
    run_dir = make_run_dir(small, c["results_experiment"], args.run_id)
    rows = simulate(cfg, repeats)
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"kind": "simulation", "is_research_result": False, "note": NOTE,
                   "repeats": repeats, "confidence": cfg["criteria"]["confidence"],
                   "bootstrap_resamples": cfg["eval"]["bootstrap"]["n_resamples"],
                   "rows": rows}, f, indent=2)
    (run_dir / "table.md").write_text(
        table_md(rows, repeats, float(cfg["criteria"]["confidence"])), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
