"""Analysis of a recording series exactly as fixed in docs/ANALYSIS_PLAN.md, in one command.

    python -m src.eval.series_analysis --series multi1 --run-id multi1_main

Scores the test session offline with the frozen system, joins the live log with the database
(read-only) and writes to results/<series_analysis.results_experiment>/<run_id>/:

- public aggregates: metrics.json, report.md, tables.docx, threshold_sweep.*, criteria.*, a config
  extract and run_info.json. No identifiers except the author's, no single attempts; a group result
  that would reveal fewer than min_public_group people is withheld (src.eval.series_stats);
- local/ (gitignored): offline scores, joined attempts and every result, withheld ones included.

It never trains, never picks a threshold and refuses to run if the system changed since the freeze.
--reuse-scores RUN takes the offline scores of an earlier run instead of running the models.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable, Iterable, Mapping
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

from src.config import DEFAULT_CONFIG_PATH, load_api_config, load_config
from src.data.own import MAIN_CONDITION, series_config, session_gaps
from src.eval.live_stats import CLIENT_TIMES, SERVER_TIMES, timing_stats
from src.eval.metrics import compute_eer, rate_with_ci
from src.eval.series_data import (
    KEPT,
    FrozenScorer,
    Live,
    Scorer,
    enrollment_rows,
    exclusion_counts,
    failed_enrollments,
    live_errors,
    load_index,
    load_live,
    missing_clips,
    offline_errors,
    offline_trials,
    read_scores,
    replay_day_counts,
    replay_days,
    replay_errors,
    score_offline,
)
from src.eval.series_stats import (
    NOT_ASSESSED,
    SEVERITY,
    PublicationGate,
    assess,
    rate_block,
    worst,
)
from src.repro import make_run_dir, set_seed

KIND = "series_analysis"
WITHHELD: dict[str, Any] = {"published": False}
FAR_MEASURES = ("far_offline", "far_offline_with_cm", "far_offline_speaker_only", "far_live")
CRITERIA = {"WN-01": "far_offline", "WN-02": "far_live", "WN-03": "frr_offline",
            "WN-04": "frr_live", "WN-05": "apcer_offline", "WN-06": "apcer_replay_challenge",
            "WN-07": "accepted_replay_challenge", "WN-08": "bpcer_offline",
            "WN-09": "slow_attempts"}
Tables = dict[str, pd.DataFrame]


class Results:
    """Two parallel result trees: everything (local) and what the gate lets through (public)."""

    def __init__(self, minimum: int) -> None:
        self.gate = PublicationGate(minimum)
        self.local: dict[str, Any] = {}
        self.public: dict[str, Any] = {}

    def put(self, path: tuple[str, ...], value: Any, allowed: bool = True) -> None:
        for tree, v in ((self.local, value), (self.public, value if allowed else WITHHELD)):
            node = tree
            for p in path[:-1]:
                node = node.setdefault(p, {})
            node[path[-1]] = v

    def group(self, path: tuple[str, ...], parts: Mapping[str, Iterable[str]], value: Any) -> None:
        """Store a group result; public only if the gate accepts it."""
        self.put(path, value, self.gate.allow("/".join(path), parts))


def people(t: pd.DataFrame) -> frozenset[str]:
    return frozenset(t["speaker"])


def only(tables: Tables, who: Iterable[str]) -> Tables:
    """Trials of the given speakers."""
    w = set(who)
    return {k: t[t["speaker"].isin(w)].reset_index(drop=True) for k, t in tables.items()}


def blocks(tables: Tables, cfg: dict[str, Any], bounds: bool) -> dict[str, dict[str, Any]]:
    return {k: rate_block(t, cfg, k in FAR_MEASURES, bounds) for k, t in tables.items()}


# criteria

def worst_device(result: Mapping[str, Any], verdicts: Mapping[str, str]) -> str | None:
    """Device that decides WN-05: worst verdict, then the highest APCER, then the larger bound."""
    found = [d for d in verdicts if result[f"apcer_offline/{d}"]["n"]]
    return min(found, default=None, key=lambda d: (
        SEVERITY.index(verdicts[d]), -(b := result[f"apcer_offline/{d}"])["rate"],
        -b.get("upper", 0.0)))


def criteria_results(result: Mapping[str, Any], cfg: dict[str, Any], n_people: int
                     ) -> dict[str, Any]:
    """Verdict per WN requirement from one set of rate blocks (some may be withheld)."""
    devices = cfg["own_corpus"]["active_series"]["replay_plan"][MAIN_CONDITION]["devices"]
    out = {}
    for cid, q in cfg["criteria"]["limits"].items():
        limit, name = float(q["limit"]), CRITERIA[cid]
        used = [f"{name}/{d}" for d in devices] if cid == "WN-05" else [name]
        row: dict[str, Any] = {"measure": name, "limit": limit}
        if any(result[u] is WITHHELD for u in used):
            out[cid] = {**row, **WITHHELD}
            continue
        each = {u: assess(result[u], limit) for u in used}
        if cid == "WN-02" and n_people < int(cfg["series_analysis"]["min_people_far_live"]):
            each = {name: NOT_ASSESSED}
        v = worst(each.values())
        if cid == "WN-05":
            by_device = {d: each[f"{name}/{d}"] for d in devices}
            w = worst_device(result, by_device)
            row |= {"worst_device": w, "verdict_by_device": by_device}
            used = [f"{name}/{w}"] if w else used
        b = result[used[0]]
        out[cid] = {**row, "verdict": v, **{k: b.get(k) for k in (
            "k", "n", "rate", "n_speakers", "n_speakers_with_error", "upper", "upper_primary",
            "upper_bootstrap", "upper_by_assumed_icc", "ci_if_independent")}}
    return out


# threshold sweep

def sweep_thresholds(cfg: dict[str, Any], frozen: float) -> list[float]:
    """Configured grid plus the frozen threshold, ascending."""
    g = cfg["series_analysis"]["sweep"]
    n = round((float(g["stop"]) - float(g["start"])) / float(g["step"]))
    grid = [round(float(g["start"]) + i * float(g["step"]), 10) for i in range(n + 1)]
    return sorted({*grid, frozen})


def threshold_sweep(trials: pd.DataFrame, cfg: dict[str, Any], frozen: float, cm_thr: float
                    ) -> dict[str, Any]:
    """FAR and FRR by speaker threshold: as defined for the criteria, and of the speaker score."""
    names = ("far_offline", "frr_offline", "far_offline_speaker_only", "frr_offline_speaker_only")
    rows = []
    for thr in sweep_thresholds(cfg, frozen):
        e = offline_errors(trials, thr, cm_thr)
        rows.append({"threshold": thr, "frozen": thr == frozen,
                     **{n: float(e[n]["error"].mean()) if len(e[n]) else None for n in names}})
    own = (trials["speaker"] == trials["claimed"]).to_numpy()
    both = own.any() and (~own).any()
    return {"note": "description only; no threshold is chosen from it",
            "n_impostor": int((~own).sum()), "n_genuine": int(own.sum()),
            "eer_speaker_score": compute_eer(own, trials["score"].to_numpy()) if both else None,
            "rows": rows}


# times

def time_summary(att: pd.DataFrame, limit: float) -> dict[str, Any]:
    """Server and browser times of analysed attempts, without the first after a server start."""
    a = att[att["latency_s"].notna()].astype(object)
    a = a.where(a.notna(), None)
    rest, first = a[a["first_after_start"] == 0], a[a["first_after_start"] == 1]

    def stats(df: pd.DataFrame) -> dict[str, Any]:
        rows = df.to_dict("records")
        timed = [{"attempt_id": r["id"], **{k: r[k] for k in CLIENT_TIMES}} for r in rows
                 if r["request_s"] is not None]
        return {**timing_stats([{k: r[k] for k in ("id", *SERVER_TIMES)} for r in rows], timed),
                "n_without_browser_times": len(rows) - len(timed)}

    lat = first["latency_s"].astype(float)
    return {"all": stats(rest), "genuine": stats(rest[rest["block"] == "genuine"]),
            "replay": stats(rest[rest["block"].str.startswith("replay")]),
            "n_slower_than_limit": int((rest["latency_s"].astype(float) > limit).sum()),
            "first_after_start": {"n": len(first), "median_s": float(lat.median()) if len(lat)
                                  else None, "max_s": float(lat.max()) if len(lat) else None}}


# whole analysis

def analyse(cfg: dict[str, Any], index: pd.DataFrame, utts: pd.DataFrame, live: Live,
            enroll: list[dict[str, Any]], thr: float, cm_thr: float
            ) -> tuple[dict[str, Any], dict[str, Any]]:
    """(public metrics, all results for local use)."""
    a, s = cfg["series_analysis"], cfg["own_corpus"]["active_series"]
    limit_s = float(cfg["criteria"]["latency_limit_seconds"])
    plan = s["replay_plan"][MAIN_CONDITION]
    author = a["author"]
    everyone = set(index["speaker_id"]) | set(live.attempts["speaker"])
    new = everyone - {author}
    pub = Results(int(a["min_public_group"]))

    trials = offline_trials(utts)
    offline = {**offline_errors(trials, thr, cm_thr),
               **replay_errors(utts, cm_thr, plan["devices"], plan["distances_cm"])}
    kept = live.attempts[live.attempts["exclusion"] == KEPT]
    live_kept, live_all = live_errors(kept, limit_s), live_errors(live.attempts, limit_s)

    # 1. main result: new speakers
    main = only({**offline, **live_kept}, new)
    for k, b in blocks(main, cfg, True).items():
        pub.group(("main", k), {k: people(main[k])}, b)
    # the frozen row of the sweep is the main result, so the same people are published
    own = trials["speaker"].isin(new)
    pub.group(("threshold_sweep",),
              {k: people(main[k]) for k in ("far_offline", "frr_offline",
                                            "far_offline_speaker_only",
                                            "frr_offline_speaker_only")},
              threshold_sweep(trials[own], cfg, thr, cm_thr))
    without = only(live_all, new)
    for k, b in blocks(without, cfg, True).items():
        pub.group(("without_exclusions", k), {k: people(without[k])}, b)

    tried, failed, counts = failed_enrollments(enroll, new, int(a["max_enroll_recordings"]))
    if tried:
        counts["failure_rate"] = rate_with_ci(counts["n_failed"], len(tried),
                                              float(cfg["eval"]["rate_ci"]["level"]))
    pub.group(("enrollment",), {"enrollment": tried}, counts)
    if failed & set(index["speaker_id"]):
        rest = {k: t[~t["speaker"].isin(failed) & ~t["claimed"].isin(failed)]
                for k, t in only(offline, new).items()}
        for k, b in blocks(rest, cfg, True).items():
            pub.group(("without_failed_enrollments", k), {k: people(rest[k])}, b)

    times = kept[kept["speaker"].isin(new)]
    timed = times[times["latency_s"].notna()]
    pub.group(("times",), {"times": timed["speaker"]}, time_summary(times, limit_s))

    # 2. the author, separately: no bounds (one person), no verdicts
    mine = only({**offline, **live_kept}, {author})
    mine_all = only(live_all, {author})
    for section, tables in (("author", mine), ("author_without_exclusions", mine_all)):
        for k, b in blocks(tables, cfg, False).items():
            accounts = tables[k]["claimed"].nunique()
            hidden = k in FAR_MEASURES and 0 < accounts < int(a["min_public_group"])
            pub.put((section, k), b, not hidden)
    if author in everyone:
        _, _, own_counts = failed_enrollments(enroll, {author}, int(a["max_enroll_recordings"]))
        pub.put(("author_enrollment",), own_counts)
        pub.put(("author_times",), time_summary(kept[kept["speaker"] == author], limit_s))

    # 4. day type, 5. additional condition: description, no bounds
    gaps = session_gaps(index)
    for day in ("same_day", "different_day"):
        who = set(gaps.loc[gaps["day_type"] == day, "speaker_id"]) & new
        part = only(main, who)
        for k, b in blocks(part, cfg, False).items():
            pub.group(("day_type", day, k), {k: people(part[k])}, b)
    _extra_condition(pub, cfg, utts, main, new, thr, cm_thr)

    lost = missing_clips(cfg, index, a["extra_condition"])
    targets = {b: int(n) for b, n in a["live_targets"].items()}
    done = kept.groupby(["speaker", "block"]).size()

    def gaps_of(who: set[str]) -> dict[str, Any]:
        m = lost[lost["speaker"].isin(who)]
        label = m[["kind", "condition", "device", "distance"]].apply(
            lambda r: "/".join(x for x in r if x), axis=1) if len(m) else pd.Series(dtype=str)
        # speakers are only counted; which person lacks a clip stays local
        return {"clips": {k: int(v) for k, v in m["missing"].groupby(label).sum().items()}
                if len(m) else {},
                "digit_clips_without_voice": int((~utts.loc[utts["speaker"].isin(who),
                                                            "scored"].astype(bool)).sum()),
                "live_attempts": {b: v for b, n in targets.items() if (v := sum(
                    max(n - int(done.get((p, b), 0)), 0) for p in who))}}

    pub.group(("exclusions",), {"exclusions": new}, exclusion_counts(live, new))
    pub.group(("missing",), {"missing": new}, gaps_of(new))
    # totals only: neither the dates nor the people of these replays are public
    days = replay_days(index)
    pub.group(("replay_days",), {"replay_days": set(days["speaker"]) & new},
              replay_day_counts(days, new))
    shared = {
        "people": {"n": len(everyone), "n_new": len(new), "author_included": author in everyone,
                   "n_new_with_offline_template": len(new & set(trials["claimed"]))},
        "author_exclusions": exclusion_counts(live, {author}),
        "author_missing": gaps_of({author} & everyone),
        "author_replay_days": replay_day_counts(days, {author}), "checks": live.checks}
    n_all = len(everyone)
    out = {**pub.public, **shared, "criteria": criteria_results(pub.public["main"], cfg, n_all),
           "withheld": sorted(pub.gate.refused)}
    slow = kept[kept["latency_s"].astype(float) > limit_s].assign(
        asr_characters=lambda x: x["asr_text"].fillna("").str.len())
    details = {**pub.local, **shared, "criteria": criteria_results(pub.local["main"], cfg, n_all),
               "failed_enrollments": sorted(failed),
               "day_types": gaps.to_dict("records"),
               "missing_clips": lost.to_dict("records"),
               "replays_on_another_day": days[days["source_day"] != days["replay_day"]]
               .to_dict("records"),
               "per_person": {p: blocks(only({**offline, **live_kept}, {p}), cfg, False)
                              for p in sorted(everyone)},
               "slow_attempts": slow.drop(columns="asr_text").to_dict("records"),
               "first_after_start": kept[kept["first_after_start"] == 1]
               .drop(columns="asr_text").to_dict("records")}
    return out, details


def _extra_condition(pub: Results, cfg: dict[str, Any], utts: pd.DataFrame, main: Tables,
                     new: set[str], thr: float, cm_thr: float) -> None:
    """FRR, BPCER and APCER of the additional condition next to `main`, for the same people."""
    name = cfg["series_analysis"]["extra_condition"]
    plan = cfg["own_corpus"]["active_series"]["replay_plan"][name]
    dev, cm = plan["devices"][0], plan["distances_cm"][0]
    other = only({**offline_errors(offline_trials(utts, name), thr, cm_thr),
                  **replay_errors(utts, cm_thr, plan["devices"], plan["distances_cm"], name)}, new)
    for k in ("frr_offline", "bpcer_offline", f"apcer_offline/{dev}/{cm}"):
        both = people(other[k]) & people(main[k])
        x, m = only({k: other[k]}, both), only({k: main[k]}, both)
        pub.group(("extra_condition", k), {f"{name}:{k}": people(x[k]), k: people(m[k])},
                  {name: blocks(x, cfg, False)[k], MAIN_CONDITION: blocks(m, cfg, False)[k]})


# output

def public_config(cfg: dict[str, Any], config_path: str | Path) -> dict[str, Any]:
    """The settings that shape the results, without the list of people, and a hash of the rest."""
    s = cfg["own_corpus"]["active_series"]
    return {**{k: cfg[k] for k in ("seed", "device", "runtime", "criteria", "series_analysis")},
            "eval": {k: cfg["eval"][k] for k in ("bootstrap", "rate_ci")},
            "paths": {"results_dir": cfg["paths"]["results_dir"]},
            "series": {"id": s["id"], "frozen": s["frozen"], "replay_plan": s["replay_plan"],
                       "digit_strings": s["digit_strings"],
                       "group_sizes": [len(g) for g in s["live"]["groups"]]},
            "full_config_sha256": hashlib.sha256(Path(config_path).read_bytes()).hexdigest()}


def finish(run_dir: Path, cfg: dict[str, Any], write: Callable[[], None]) -> None:
    """Write public files, then check them; a file that names a person or attempt is removed."""
    from src.eval.series_report import privacy_errors

    a = cfg["series_analysis"]
    write()
    unknown = [p.name for p in run_dir.iterdir() if p.is_file() and p.name not in a["public_files"]]
    bad = [f"unexpected file {n}" for n in unknown] + privacy_errors(run_dir, a["author"])
    if bad:
        for p in run_dir.iterdir():
            if p.is_file():
                p.unlink()
        raise RuntimeError(f"public files removed, privacy check failed: {bad}")


def to_json(value: Any) -> str:
    def default(x: Any) -> Any:
        return x.item() if isinstance(x, np.generic) else str(x)

    return json.dumps(value, indent=2, ensure_ascii=False, default=default)


def check_run_id(cfg: dict[str, Any], run_id: str) -> None:
    """The prefix makes .gitignore and delete_person cover the directory."""
    series = cfg["own_corpus"]["active_series"]["id"]
    if not run_id.startswith(f"{series}_"):
        raise ValueError(f"--run-id must start with '{series}_'")


def load_series(config: str | Path, series: str, run_id: str) -> dict[str, Any]:
    """Series config; a rehearsal config must not write to the real results."""
    cfg = series_config(load_api_config(config), series)
    if Path(config).resolve() != DEFAULT_CONFIG_PATH.resolve() \
            and Path(cfg["paths"]["results_dir"]).resolve() == Path(
                load_config()["paths"]["results_dir"]).resolve():
        raise ValueError("a rehearsal config needs its own paths.results_dir")
    check_run_id(cfg, run_id)
    return cfg


def run(cfg: dict[str, Any], run_id: str, config_path: str | Path, reuse: Path | None = None,
        make_scorer: Callable[[dict[str, Any]], Scorer] = FrozenScorer) -> Path:
    """Whole analysis; returns the run directory."""
    from src.eval.series_report import write_public

    frozen = cfg["own_corpus"]["active_series"]["frozen"]
    thr, cm_thr = float(frozen["speaker_threshold"]), float(frozen["cm_threshold"])
    set_seed(int(cfg["seed"]))
    index, missing_on_disk = load_index(cfg)
    if index.empty:
        raise ValueError("the series index has no recordings")
    live = load_live(cfg, thr, cm_thr)          # cheap checks before the models are loaded
    enroll = enrollment_rows(cfg)
    if reuse is not None:
        utts = read_scores(reuse / "local" / "utterances.csv", index, cfg)
    else:
        utts = score_offline(cfg, index, make_scorer(cfg))
    public, details = analyse(cfg, index, utts, live, enroll, thr, cm_thr)
    metrics = {"kind": KIND, "series": cfg["own_corpus"]["active_series"]["id"],
               "plan": "docs/ANALYSIS_PLAN.md", "speaker_threshold": thr, "cm_threshold": cm_thr,
               "confidence": cfg["criteria"]["confidence"],
               "n_indexed_files_missing_on_disk": len(missing_on_disk), **public}

    pcfg = public_config(cfg, config_path)
    run_dir = make_run_dir(pcfg, cfg["series_analysis"]["results_experiment"], run_id)
    local = run_dir / "local"
    local.mkdir()
    utts.to_csv(local / "utterances.csv", index=False)
    live.attempts.to_csv(local / "attempts.csv", index=False)
    (local / "details.json").write_text(to_json(
        {**details, "indexed_files_missing_on_disk": missing_on_disk}), encoding="utf-8")
    finish(run_dir, cfg, lambda: write_public(run_dir, metrics, cfg))
    return run_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--series", required=True)
    ap.add_argument("--run-id", required=True, help="starts with '<series>_', e.g. multi1_main")
    ap.add_argument("--reuse-scores", type=Path, default=None, metavar="RUN_DIR",
                    help="take local/utterances.csv of an earlier run instead of running models")
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="e.g. a rehearsal config")
    args = ap.parse_args(argv)
    from src.data.freeze import check_freeze

    try:
        cfg = load_series(args.config, args.series, args.run_id)
        check_freeze(cfg)
        n = num_threads_from_config(cfg)
        apply_num_threads(n)
        limit_threads(n)
        out = run(cfg, args.run_id, args.config, args.reuse_scores)
    except (ValueError, FileExistsError, FileNotFoundError) as e:
        print(f"series_analysis: {e}")
        return 2
    print((out / "report.md").read_text(encoding="utf-8"))
    print(f"Public files: {out}; local details: {out / 'local'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
