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
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config
from src.eval.criteria import upper_bound, verdict
from src.eval.series_stats import bootstrap_upper, primary_bound, rate_block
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
FAR_RULES = ("single", "summed")     # rule of the analysis; both design effects added (not adopted)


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


def compare_cell(cfg: dict[str, Any], cid: str, kind: str, rate: float, n_new: int, icc: float,
                 repeats: int) -> dict[str, Any] | None:
    """Per FAR rule, on the same simulated data: share of bounds below the true rate and of "met".

    `too_low_without_errors`: share where the present bound is too low although no error occurred.
    """
    draw = MAKERS[kind](rate, icc)
    if draw is None:
        return None
    live = next(iter(cfg["own_corpus"]["series"].values()))["live"]
    q = cfg["criteria"]["limits"][cid]
    limit = float(q["limit"])
    s, a, unit, _ = design(cid, q, n_new, int(live["impostor_accounts"]))
    rng = np.random.default_rng(int(cfg["seed"]))
    low, met = dict.fromkeys(FAR_RULES, 0), dict.fromkeys(FAR_RULES, 0)
    c, silent = cfg["criteria"], 0
    for _ in range(repeats):
        e = (rng.random(s.size) < draw(rng, s, a)).astype(int)
        p = primary_bound(pd.DataFrame({"speaker": s, "claimed": a, "unit": unit, "error": e}),
                          c, True)
        upper = {"single": p["upper"], "summed": summed_bound(
            int(e.sum()), e.size, p["clusters"].values(), float(c["icc"]), float(c["confidence"]))}
        if p["upper"] <= max(limit, rate) and e.any():    # else the bootstrap cannot matter
            b = bootstrap_upper(e, s, unit, a, int(cfg["eval"]["bootstrap"]["n_resamples"]),
                                float(c["confidence"]), int(cfg["seed"]))
            upper = {r: max(u, b) for r, u in upper.items()}
        silent += not e.any() and upper["single"] < rate
        for r, u in upper.items():
            low[r] += u < rate
            met[r] += verdict(int(e.sum()), e.size, u, limit) == "met"
    return {**{r: {"bound_too_low": low[r] / repeats, "met": met[r] / repeats} for r in FAR_RULES},
            "too_low_without_errors": silent / repeats}


def compare_far_rules(cfg: dict[str, Any], repeats: int) -> list[dict[str, Any]]:
    """Both FAR rules for WN-01 and WN-02, one row per true rate, generator, people and icc."""
    c = cfg["coverage_simulation"]["far_rules"]
    rows = []
    with ProcessPoolExecutor(int(cfg["coverage_simulation"]["workers"])) as pool:
        for cid, kind, n, f, r in product(("WN-01", "WN-02"), MAKERS, c["new_speakers"],
                                          c["rate_factors"], c["icc"]):
            limit = float(cfg["criteria"]["limits"][cid]["limit"])
            rows.append({"id": cid, "limit": limit, "true_rate": float(f) * limit,
                         "correlated_by": kind, "new_speakers": int(n), "icc": float(r),
                         "rules": pool.submit(compare_cell, cfg, cid, kind, float(f) * limit,
                                              int(n), float(r), repeats)})
        for row in rows:
            row["rules"] = row["rules"].result()
    return rows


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


def far_rules_md(rows: list[dict[str, Any]], repeats: int, confidence: float) -> str:
    """Two tables, each cell "worse of the two / summed"."""
    iccs = sorted({r["icc"] for r in rows})
    kind = {"speaker": "osoby", "speaker_and_account": "osoby i konta"}
    out = ["# SYMULACJA, nie wynik badań", "",
           ("Wymyślone próby, bez żadnych nagrań. Porównanie dwóch reguł górnej granicy FAR na tych samych "
            "danych. Każda komórka: **gorsza z dwóch / suma**. „Gorsza z dwóch”: większa z granic "
            "liczonych osobno po osobach i po kontach. „Suma”: n / (1 + (m_o - 1) r_o + (m_k - 1) r_k), "
            "nigdy poniżej pierwszej reguły. W obu jest też bootstrap. "
            f"Powtórzeń: {repeats}.")]

    def text(rules: dict[str, Any], value: str) -> str:
        v = [rules[value]] if value in rules else [rules[x][value] for x in FAR_RULES]
        return " / ".join(f"{x:.1%}".replace(".", ",") for x in v)

    def table(title: str, value: str, keep: list[dict[str, Any]]) -> None:
        cells: dict[tuple[Any, ...], dict[float, str]] = {}
        for r in keep:
            key = (r["id"], r["limit"], r["true_rate"], kind[r["correlated_by"]], r["new_speakers"])
            cells.setdefault(key, {})[r["icc"]] = (
                "–" if r["rules"] is None else text(r["rules"], value))
        out.extend(["", f"## {title}", "",
                    "| Wymaganie | Próg | Prawdziwy FAR | Korelacja | Nowe osoby | "
                    + " | ".join(f"r = {i:g}".replace(".", ",") for i in iccs) + " |",
                    "|---|---:|---:|---|---:|" + "---:|" * len(iccs)])
        for (cid, limit, rate, k, n), by in cells.items():
            out.append(f"| {cid} | {limit:.0%} | {rate:.1%} | {k} | {n} | ".replace(".", ",")
                       + " | ".join(by[i] for i in iccs) + " |")

    table(f"Granica poniżej prawdziwego FAR (pożądane najwyżej {1 - confidence:.0%})",
          "bound_too_low", [r for r in rows if r["true_rate"] >= r["limit"]])
    table("Z tego przy zerze błędów w próbie (obie reguły tak samo)", "too_low_without_errors",
          [r for r in rows if r["true_rate"] == r["limit"]])
    table("Ocena „spełnione” przy naprawdę niskim FAR (im częściej, tym lepiej)", "met",
          [r for r in rows if r["true_rate"] < r["limit"]])
    out += ["", ("Przy FAR równym progowi za niska granica to błędna ocena „spełnione”. "
                 "– : takiej korelacji osób i kont naraz nie da się uzyskać w tym modelu.")]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--far-rules", action="store_true",
                    help="compare the two FAR rules instead (coverage_simulation.far_rules)")
    ap.add_argument("--repeats", type=int, default=None, help="default: coverage_simulation.repeats")
    args = ap.parse_args(argv)
    cfg = load_config()
    c = cfg["coverage_simulation"]
    repeats = args.repeats or int(c["repeats"])
    small = {k: cfg[k] for k in ("seed", "runtime", "criteria", "coverage_simulation")} | {
        "paths": {"results_dir": cfg["paths"]["results_dir"]},
        "eval": {"bootstrap": cfg["eval"]["bootstrap"]}}
    run_dir = make_run_dir(small, c["results_experiment"], args.run_id)
    run_rows, run_md = (compare_far_rules, far_rules_md) if args.far_rules else (simulate, table_md)
    rows = run_rows(cfg, repeats)
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"kind": "simulation", "is_research_result": False, "note": NOTE,
                   "repeats": repeats, "confidence": cfg["criteria"]["confidence"],
                   "bootstrap_resamples": cfg["eval"]["bootstrap"]["n_resamples"],
                   "rows": rows}, f, indent=2)
    (run_dir / "table.md").write_text(
        run_md(rows, repeats, float(cfg["criteria"]["confidence"])), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
