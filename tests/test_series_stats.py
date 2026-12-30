"""Bounds, verdicts, publication rule and their simulation against known answers."""

import copy

import numpy as np
import pandas as pd
import pytest
from scipy.stats import beta, binom

from src.config import load_config
from src.eval import criteria_simulation as cs
from src.eval.criteria import upper_bound
from src.eval.series_stats import (
    NOT_ASSESSED,
    PublicationGate,
    assess,
    bootstrap_upper,
    cluster_size,
    primary_bound,
    rate_block,
    reveals_small_group,
    worst,
)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def trials(errors_per_speaker, m):
    """`m` trials of own clips per speaker, the first ones wrong."""
    return pd.DataFrame([{"speaker": f"s{i}", "claimed": f"s{i}", "unit": f"{i}/{j}",
                          "error": int(j < k)}
                         for i, k in enumerate(errors_per_speaker) for j in range(m)])


def test_zero_errors_bound_is_the_closed_form(cfg):
    n, m, r = 210, 30, 0.1
    b = rate_block(trials([0] * 7, m), cfg)
    n_eff = n / (1 + (m - 1) * r)
    assert b["upper"] == pytest.approx(1 - 0.05 ** (1 / n_eff), abs=1e-9)
    assert b["upper_bootstrap"] is None and b["rate"] == 0


def test_estimated_correlation_above_the_assumed_one_is_used(cfg):
    """All errors with one of 7 speakers: the estimate is 1, so only 7 independent trials count."""
    b = rate_block(trials([30, 0, 0, 0, 0, 0, 0], 30), cfg)
    assert b["clusters"]["speaker"]["icc_used"] == pytest.approx(1.0)
    assert b["upper_primary"] == pytest.approx(beta.ppf(0.95, 2, 6), abs=1e-6)
    assert b["upper"] == max(b["upper_primary"], b["upper_bootstrap"])


def test_far_uses_the_worse_of_speakers_and_accounts(cfg):
    t = pd.DataFrame([{"speaker": f"s{i}", "claimed": f"a{a}", "unit": f"{i}/{j}",
                       "error": int(a == 0)} for i in range(5) for a in range(5) for j in range(10)])
    b = rate_block(t, cfg, by_account=True)
    c = b["clusters"]
    assert c["account"]["upper"] > c["speaker"]["upper"]
    assert b["upper_primary"] == c["account"]["upper"]


def cluster(m, est):
    return {"trials_per_cluster": m, "icc_estimated": est,
            "upper": upper_bound(5, 100, m, max(0.1, est or 0.0), 0.95)}


@pytest.mark.parametrize(("speaker", "account", "design"), [
    ((21, 0.2), (11, 0.05), 1 + 20 * 0.2 + 10 * 0.05),       # both as estimated
    ((21, 0.03), (11, 0.05), 1 + 20 * 0.03 + 10 * 0.1),      # only the larger one is raised to 0.1
    ((21, None), (11, None), 1 + 20 * 0.1),                  # no estimate: the present rule
])
def test_summed_bound_adds_both_design_effects(speaker, account, design):
    b = [cluster(*speaker), cluster(*account)]
    want = max(upper_bound(5, 100, design, 1.0, 0.95), *(x["upper"] for x in b))
    assert cs.summed_bound(5, 100, b, 0.1, 0.95) == pytest.approx(want)


def test_summed_bound_is_never_below_the_worse_clustering(cfg):
    rng = np.random.default_rng(5)
    s, a, unit, _ = cs.design("WN-01", cfg["criteria"]["limits"]["WN-01"], 5, 3)
    for rate in (0.0, 0.01, 0.05, 0.2):
        for icc in (0.0, 0.1):
            for _ in range(10):
                e = rng.random(s.size) < cs.nested(max(rate, 1e-6), icc)(rng, s, a)
                t = pd.DataFrame({"speaker": s, "claimed": a, "unit": unit, "error": e.astype(int)})
                p = primary_bound(t, cfg["criteria"], True)
                assert cs.summed_bound(int(e.sum()), e.size, p["clusters"].values(), 0.1,
                                       0.95) >= p["upper"]


def test_far_rules_are_compared_on_the_same_data(cfg):
    c = copy.deepcopy(cfg)
    c["eval"]["bootstrap"]["n_resamples"] = 100
    r = cs.compare_cell(c, "WN-02", "speaker_and_account", 0.1, 7, 0.2, 150)
    assert r["summed"]["bound_too_low"] <= r["single"]["bound_too_low"]
    assert r["summed"]["met"] <= r["single"]["met"]
    assert r["too_low_without_errors"] <= r["single"]["bound_too_low"]
    assert cs.compare_cell(c, "WN-02", "speaker_and_account", 0.01, 7, 0.2, 1) is None


def test_unequal_clusters_weigh_the_large_one():
    assert cluster_size(np.array([0] * 30 + [1] * 30)) == 30
    assert cluster_size(np.array([0] * 50 + [1] * 10)) == pytest.approx(2600 / 60)


def test_bootstrap_matches_the_binomial_quantile_for_one_clip_per_speaker():
    n, k = 40, 10
    e = np.r_[np.ones(k), np.zeros(n - k)]
    ids = np.arange(n)
    got = bootstrap_upper(e, ids, ids, None, 20000, 0.95, 1)
    assert got == pytest.approx(binom.ppf(0.95, n, k / n) / n, abs=1 / n)


def test_bootstrap_keeps_replays_of_one_source_clip_together():
    """Copies of a clip add no information: doubling every trial must not narrow the bound."""
    e = np.r_[np.ones(6), np.zeros(54)]
    spk, unit = np.repeat(np.arange(6), 10), np.arange(60)
    one = bootstrap_upper(e, spk, unit, None, 4000, 0.95, 3)
    two = bootstrap_upper(np.tile(e, 2), np.tile(spk, 2), np.tile(unit, 2), None, 4000, 0.95, 3)
    assert one == pytest.approx(two)


def test_verdicts(cfg):
    ok = rate_block(trials([0] * 7, 30), cfg)
    assert assess(ok, 0.10) == "met"
    assert assess(ok, 0.05) == "not_demonstrated"
    assert assess(rate_block(trials([5] * 7, 30), cfg), 0.10) == "not_met"
    assert assess(rate_block(trials([0], 30), cfg), 0.10) == NOT_ASSESSED
    assert assess(rate_block(trials([], 30).reindex(columns=["speaker", "claimed", "unit", "error"]),
                             cfg), 0.10) == NOT_ASSESSED
    assert worst(["met", NOT_ASSESSED]) == NOT_ASSESSED
    assert worst(["met", NOT_ASSESSED, "not_met"]) == "not_met"


# publication rule

P = [f"p{i}" for i in range(7)]


def group(*i):
    return frozenset(P[k] for k in i)


@pytest.mark.parametrize(("sets", "revealed"), [
    ([group(*range(7))], False),
    ([group(0, 1)], True),                                       # small group itself
    ([group(*range(7)), group(0, 1, 2)], False),                 # 3 and 4
    ([group(*range(7)), group(0, 1, 2, 3, 4)], True),            # complement of 2
    ([group(0, 1, 2), group(2, 3, 4), group(0, 1, 3, 4)], True), # a + b - c = 2 * person 2
    ([group(0, 1, 2), group(3, 4, 5)], False),
])
def test_combinations_of_totals(sets, revealed):
    assert reveals_small_group(sets, 3) is revealed


def test_gate_remembers_what_is_already_published():
    g = PublicationGate(3)
    assert g.allow("main", {"frr": P})
    assert g.allow("day", {"frr": group(0, 1, 2)})
    assert not g.allow("other", {"frr": group(0, 1, 2, 3)})      # minus "day" = person 3
    assert g.allow("another measure", {"far": group(0, 1, 2, 3)})
    assert not g.allow("pair", {"new": group(0, 1, 2), "frr": group(3)})
    assert g.allow("untouched by the refusal", {"new": group(0, 1, 2, 3)})
    assert g.refused == ["other", "pair"]


# simulation

def test_simulated_design_has_the_planned_numbers(cfg):
    planned = {"WN-01": 1470, "WN-02": 63, "WN-03": 210, "WN-04": 140, "WN-05": 140, "WN-06": 70,
               "WN-07": 70, "WN-08": 210, "WN-09": 343}
    for cid, n in planned.items():
        s, a, _, far = cs.design(cid, cfg["criteria"]["limits"][cid], 7, 3)
        assert s.size == n and set(s) == set(range(1, 8))
        assert not far or (a != s).all()


@pytest.mark.parametrize("make", [cs.nested, cs.crossed])
def test_simulated_errors_have_the_wanted_rate_and_correlation(make):
    p, icc = 0.1, 0.2
    s, a = np.array([1, 1]), np.array([2, 3])                    # same speaker, other accounts
    draw, rng = make(p, icc), np.random.default_rng(0)
    x = np.array([rng.random(2) < draw(rng, s, a) for _ in range(40000)], dtype=float)
    assert x.mean() == pytest.approx(p, abs=0.006)
    assert np.corrcoef(x.T)[0, 1] == pytest.approx(icc, abs=0.03)


def test_coverage_of_independent_trials_and_of_a_bound_that_ignores_correlation(cfg):
    """The rule keeps its level; without the correction the simulation must notice the failure."""
    q = cfg["criteria"]["limits"]["WN-03"]
    s = cs.design("WN-03", q, 7, 3)
    c = copy.deepcopy(cfg)
    c["eval"]["bootstrap"]["n_resamples"] = 200
    assert cs.miss_rate(c, s, cs.nested(0.1, 0.0), 0.1, 200, 1) <= 0.05
    assert cs.miss_rate(c, s, cs.nested(0.1, 0.05), 0.1, 200, 1) <= 0.05
    rng, draw, missed = np.random.default_rng(1), cs.nested(0.1, 0.3), 0
    for _ in range(300):
        k = int((rng.random(210) < draw(rng, s[0], s[1])).sum())
        missed += upper_bound(k, 210, 30, 0.0, 0.95) < 0.1
    assert missed / 300 > 0.2


def test_simulation_is_marked_as_one(cfg):
    rows = [{"id": "WN-03", "limit": 0.1, "true_rate": 0.1, "correlated_by": "speaker",
             "new_speakers": 7, "n": 210, "bound_too_low": {"0.1": 0.015, "0.3": None}}]
    md = cs.table_md(rows, 10, 0.95)
    assert md.startswith("# SYMULACJA, nie wynik badań") and "1,5%" in md
    assert "not a research result" in cs.NOTE
