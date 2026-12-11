"""Thesis tables generated from stored results, so no number is typed by hand.

Reads only existing results (metrics.json, stats.json and the stage 3 report CSVs) at the paths
listed in config.yaml (thesis_tables.*). No new computation except formatting and mean/sd across
seeds. Writes tables.md and tables.tex (booktabs), a config snapshot and run_info.json.
Every table carries a caption, the exact results/ paths it read and its CI method.
A missing file or key raises an error naming the file and the dotted key.

Usage:
    python -m src.eval.thesis_tables --out results/thesis/<run_id>/
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

DASH = "—"
ARROW = "→"


class MissingResultError(KeyError):
    """An expected results file or key is absent."""

    def __str__(self) -> str:  # KeyError would repr() the message
        return str(self.args[0])


@dataclass
class Table:
    """One thesis table: header, rows of already formatted cells, provenance and CI method."""

    key: str
    caption: str
    header: list[str]
    rows: list[list[str]]
    align: str
    sources: list[str] = field(default_factory=list)
    ci_method: str = ""
    notes: list[str] = field(default_factory=list)


class Fmt:
    """Number formatting from config (thesis_tables.*)."""

    def __init__(self, tcfg: Mapping[str, Any]) -> None:
        self.pct_dec = int(tcfg["pct_decimals"])
        self.dcf_dec = int(tcfg["dcf_decimals"])
        self.score_dec = int(tcfg["score_decimals"])
        self.lat_dec = int(tcfg["latency_decimals"])
        self.sep = str(tcfg["decimal_separator"])

    def num(self, x: float, dec: int) -> str:
        return f"{float(x):.{dec}f}".replace(".", self.sep)

    def pct(self, x: float) -> str:
        return self.num(100.0 * float(x), self.pct_dec)

    def ci(self, ci: Sequence[float]) -> str:
        lo, hi = ci
        return f"[{self.pct(lo)}, {self.pct(hi)}]"

    def score(self, x: float) -> str:
        return self.num(x, self.score_dec)

    def dcf(self, x: float) -> str:
        return self.num(x, self.dcf_dec)

    def sec(self, x: float) -> str:
        return self.num(x, self.lat_dec)

    def rate(self, r: Mapping[str, Any], src: str, where: str) -> str:
        """'k/n, rate [lo, hi]' (percent) from a {k, n, rate, ci} dict."""
        k, n = get(r, "k", src, where), get(r, "n", src, where)
        rate, ci = get(r, "rate", src, where), get(r, "ci", src, where)
        return f"{k}/{n}, {self.pct(rate)} {self.ci(ci)}"

    def mean_sd(self, xs: Sequence[float], ddof: int, conv: Any) -> str:
        if len(xs) == 1:
            return conv(xs[0])
        return f"{conv(float(np.mean(xs)))} ± {conv(float(np.std(xs, ddof=ddof)))}"


def get(d: Any, dotted: str, src: str, where: str = "") -> Any:
    """Value at a dotted key; raises MissingResultError naming the file and full key."""
    node = d
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            full = f"{where}.{dotted}" if where else dotted
            raise MissingResultError(f"{src}: missing key '{full}'")
        node = node[part]
    return node


class Reader:
    """Loads result files relative to the repository root and records every path read."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def json(self, rel: str, used: list[str]) -> dict[str, Any]:
        path = self.root / rel
        if not path.is_file():
            raise MissingResultError(f"{rel}: file not found")
        used.append(rel)
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def yaml(self, rel: str, used: list[str]) -> dict[str, Any]:
        path = self.root / rel
        if not path.is_file():
            raise MissingResultError(f"{rel}: file not found")
        used.append(rel)
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f)

    def csv(self, rel: str, used: list[str]) -> list[dict[str, str]]:
        path = self.root / rel
        if not path.is_file():
            raise MissingResultError(f"{rel}: file not found")
        used.append(rel)
        with open(path, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))


def _check_close(a: float, b: float, tol: float, what: str) -> None:
    if abs(a - b) > tol:
        raise ValueError(f"inconsistent stored values for {what}: {a} vs {b}")


def _csv_row(rows: list[dict[str, str]], col: str, value: str, src: str) -> dict[str, str]:
    hits = [r for r in rows if r.get(col) == value]
    if len(hits) != 1:
        raise MissingResultError(f"{src}: expected one row with {col}={value}, found {len(hits)}")
    return hits[0]


def _csv_float(row: Mapping[str, str], col: str, src: str) -> float:
    if col not in row or row[col] in ("", None):
        raise MissingResultError(f"{src}: missing column/value '{col}'")
    return float(row[col])


# --- T1 --------------------------------------------------------------------------------------

def table_sv(cfg: Mapping[str, Any], rd: Reader, f: Fmt) -> Table:
    """T1: GMM-UBM (mean ± sd over seeds) vs ECAPA on VoxCeleb1-O."""
    t = cfg["thesis_tables"]
    sv, ddof, tol = t["sv"], int(t["sd_ddof"]), float(t["consistency_tol"])
    used: list[str] = []
    rep_dir = sv["report_dir"]
    runs_csv = rd.csv(f"{rep_dir}/sv_runs.csv", used)
    summary_csv = rd.csv(f"{rep_dir}/sv_summary.csv", used)
    report = rd.json(f"{rep_dir}/report.json", used)
    rep_src = f"{rep_dir}/report.json"

    systems = [("GMM-UBM", list(sv["gmm_runs"])), ("ECAPA-TDNN", [sv["ecapa_run"]])]
    rows: list[list[str]] = []
    for name, runs in systems:
        eers, dcfs, n_trials = [], [], set()
        for run in runs:
            src = f"{run}/metrics.json"
            m = rd.json(src, used)
            eer = float(get(m, "eer", src))
            n_trials.add(int(get(m, "n_trials", src)))
            row = _csv_row(runs_csv, "run", run, f"{rep_dir}/sv_runs.csv")
            _check_close(eer, _csv_float(row, "eer", rep_dir), tol, f"EER of {run}")
            eers.append(eer)
            dcfs.append(_csv_float(row, "min_dcf", f"{rep_dir}/sv_runs.csv"))
        srow = _csv_row(summary_csv, "system", name, f"{rep_dir}/sv_summary.csv")
        _check_close(float(np.mean(eers)), _csv_float(srow, "eer_mean", rep_dir), tol,
                     f"mean EER of {name}")
        ci = (_csv_float(srow, "eer_ci_lo", rep_dir), _csv_float(srow, "eer_ci_hi", rep_dir))
        if len(n_trials) != 1:
            raise ValueError(f"{name}: runs differ in n_trials {sorted(n_trials)}")
        rows.append([name, str(len(runs)), f.mean_sd(eers, ddof, f.pct), f.ci(ci),
                     f.mean_sd(dcfs, ddof, f.dcf), str(n_trials.pop())])

    boot = get(report, "bootstrap", rep_src)
    dcf = get(report, "min_dcf", rep_src)
    level = float(get(boot, "ci_level", rep_src, "bootstrap"))
    return Table(
        key="T1",
        caption=("Speaker verification on VoxCeleb1-O (cleaned): GMM-UBM (mean ± sd over seeds) "
                 "vs ECAPA-TDNN (single run). EER in %, normalized minDCF "
                 f"(p_target={get(dcf, 'p_target', rep_src, 'min_dcf')}, "
                 f"c_miss={get(dcf, 'c_miss', rep_src, 'min_dcf')}, "
                 f"c_fa={get(dcf, 'c_fa', rep_src, 'min_dcf')})."),
        header=["System", "Runs", "EER (%)", f"{_lvl(level)} CI of EER (%)", "minDCF", "Trials"],
        rows=rows, align="lrrrrr", sources=used,
        ci_method=(f"speaker-level percentile bootstrap, {get(boot, 'n_resamples', rep_src, 'bootstrap')}"
                   f" resamples of enrollment speakers, seed {get(report, 'seed', rep_src)}; "
                   "for GMM-UBM the CI of the run-mean EER under shared resamples. "
                   f"sd: sample std (ddof={ddof}) over seeds."),
    )


def _lvl(level: float) -> str:
    return f"{round(100 * level)}%"


def _run_ci_levels(rd: Reader, runs: Sequence[str], used: list[str]) -> str:
    """Rate CI level from the config snapshot of each run (eval.rate_ci.level); must agree."""
    levels = set()
    for run in runs:
        src = f"{run}/config.yaml"
        levels.add(float(get(rd.yaml(src, used), "eval.rate_ci.level", src)))
    if len(levels) != 1:
        raise ValueError(f"runs differ in eval.rate_ci.level: {sorted(levels)}")
    return _lvl(levels.pop())


# --- T2 --------------------------------------------------------------------------------------

def tables_cv(cfg: Mapping[str, Any], rd: Reader, f: Fmt) -> list[Table]:
    """T2a-c: Common Voice SW digit challenge (ASR, threshold transfer, attack scenarios)."""
    run = cfg["thesis_tables"]["challenge_cv_run"]
    src = f"{run}/metrics.json"
    used: list[str] = []
    m = rd.json(src, used)
    asr, so = get(m, "asr", src), get(m, "speaker_overall", src)
    tt = get(m, "threshold_transfer", src)
    lvl = _lvl(float(get(so, "ci_level", src, "speaker_overall")))
    common = (f"split_mode={get(m, 'split_mode', src)}, {get(m, 'n_speakers', src)} speakers "
              f"({get(m, 'n_speakers_excluded_too_few_digits', src)} excluded, too few digits), "
              f"Whisper {get(m, 'asr_model', src)} ({get(m, 'asr_language', src)}), "
              f"digit strings of length {get(m, 'digit_string_length', src)}")

    def a(k: str) -> Any:
        return get(asr, k, src, "asr")

    t2a = Table(
        key="T2a",
        caption=f"Common Voice SW digit challenge: ASR and short-utterance ECAPA EER ({common}).",
        header=["Metric", "Value"],
        rows=[
            ["ASR utterances", str(a("n_utterances"))],
            ["Digit-string accuracy (%)", f.pct(a("digit_string_accuracy"))],
            ["Digit error rate (%)", f.pct(a("digit_error_rate"))],
            ["ASR latency mean / median / p95 (s)",
             (f"{f.sec(a('asr_latency_mean_s'))} / {f.sec(a('asr_latency_median_s'))} / "
             f"{f.sec(a('asr_latency_p95_s'))}")],
            ["ECAPA latency mean (s)", f.sec(a("ecapa_latency_mean_s"))],
            ["Mean test audio (s)", f.sec(a("audio_mean_s"))],
            ["ECAPA EER, all speakers (%)",
             (f"{f.pct(get(so, 'eer', src, 'speaker_overall'))} "
             f"{f.ci(get(so, 'eer_ci', src, 'speaker_overall'))}")],
            ["Target / non-target trials",
             (f"{get(so, 'n_target', src, 'speaker_overall')} / "
             f"{get(so, 'n_nontarget', src, 'speaker_overall')}")],
        ],
        align="lr", sources=list(used),
        ci_method=f"EER: {lvl} speaker-level bootstrap (enrollment speakers as clusters).",
    )

    def tt_get(k: str) -> Any:
        return get(tt, k, src, "threshold_transfer")

    t2b = Table(
        key="T2b",
        caption=(f"Common Voice SW: speaker threshold selected on dev (method "
                 f"{tt_get('method')}, threshold {f.score(tt_get('threshold'))}) and applied "
                 "on the speaker-disjoint eval split."),
        header=["Split", "Trials", "FAR (%)", "FRR (%)", "EER (%)"],
        rows=[[s, str(tt_get(f"n_{s}")), f.pct(tt_get(f"{s}_far")), f.pct(tt_get(f"{s}_frr")),
               f.pct(tt_get(f"{s}_eer"))] for s in ("dev", "eval")],
        align="lrrrr", sources=list(used),
        ci_method="none stored: this run predates the exact binomial CIs (see PLAN.md).",
    )

    rows = []
    for split in ("dev", "eval"):
        scen = get(m, f"scenarios_{split}", src)
        for name in ("genuine", "impostor", "wrong_digits", "replay"):
            w = f"scenarios_{split}.{name}"
            sc = get(scen, name, src, f"scenarios_{split}")
            rows.append([name, split, str(get(sc, "n", src, w))]
                        + [f.pct(get(sc, k, src, w)) for k in
                           ("accept_speaker_only", "accept_digits_only", "accept_combined")])
    t2c = Table(
        key="T2c",
        caption=("Common Voice SW attack scenarios: acceptance rate (%) by speaker check only, "
                 "digit check only and the combined decision, at the dev-selected threshold."),
        header=["Scenario", "Split", "n", "Speaker only (%)", "Digits only (%)", "Combined (%)"],
        rows=rows, align="llrrrr", sources=list(used),
        ci_method="none stored: this run predates accept counts and exact CIs (see PLAN.md).",
    )
    return [t2a, t2b, t2c]


# --- T3 --------------------------------------------------------------------------------------

def tables_own(cfg: Mapping[str, Any], rd: Reader, f: Fmt) -> list[Table]:
    """T3a-b: own corpus spk01 digit challenge at the transferred threshold."""
    run = cfg["thesis_tables"]["challenge_own_run"]
    src = f"{run}/metrics.json"
    used: list[str] = []
    m = rd.json(src, used)
    sc = get(m, "scenarios", src)
    ff = get(m, "far_frr", src)
    asr = get(m, "asr", src)
    so = get(m, "speaker_overall", src)
    head = (f"split_mode={get(m, 'split_mode', src)}, n_speakers={get(m, 'n_speakers', src)}, "
            f"{get(m, 'n_impostor_speakers_common_voice', src)} Common Voice impostor speakers, "
            f"speaker threshold {f.score(get(m, 'threshold', src))} transferred from "
            f"{get(m, 'threshold_source', src)}")
    ci_m = (f"{get(sc, 'ci_method', src, 'scenarios')}, "
            f"{_lvl(float(get(sc, 'ci_level', src, 'scenarios')))}.")

    rows = []
    for name in ("genuine", "impostor", "wrong_digits", "replay"):
        s = get(sc, name, src, "scenarios")
        w = f"scenarios.{name}"
        n = get(s, "n", src, w)
        cells = [name, str(n)]
        for k in ("accept_speaker_only", "accept_digits_only", "accept_combined"):
            cells.append(f.rate({"k": get(s, f"{k}_k", src, w), "n": n, "rate": get(s, k, src, w),
                                 "ci": get(s, f"{k}_ci", src, w)}, src, w))
        rows.append(cells)
    t3a = Table(
        key="T3a",
        caption=(f"Own corpus (spk01), digit challenge, scenarios: accepted k/n, rate (%) and CI "
                 f"(%) ({head}). ASR digit-string accuracy "
                 f"{f.pct(get(asr, 'digit_string_accuracy', src, 'asr'))}%, ECAPA EER "
                 f"{f.pct(get(so, 'eer', src, 'speaker_overall'))}% "
                 f"({get(so, 'n_target', src, 'speaker_overall')} target / "
                 f"{get(so, 'n_nontarget', src, 'speaker_overall')} non-target)."),
        header=["Scenario", "n", "Speaker only", "Digits only", "Combined"],
        rows=rows, align="lrlll", sources=list(used), ci_method=ci_m,
        notes=[("One speaker: no population-level claim; the speaker-bootstrap EER CI is "
               "degenerate (single cluster) and not shown.")],
    )
    rows = []
    for dec in ("speaker_only", "combined"):
        w = f"far_frr.{dec}"
        rows.append([dec, f.rate(get(ff, f"{dec}.far", src, "far_frr"), src, f"{w}.far"),
                     f.rate(get(ff, f"{dec}.frr", src, "far_frr"), src, f"{w}.frr")])
    t3b = Table(
        key="T3b",
        caption=(f"Own corpus (spk01): FAR and FRR at the transferred threshold "
                 f"{f.score(get(ff, 'threshold', src, 'far_frr'))} "
                 f"({get(ff, 'definition', src, 'far_frr')}); k/n, rate (%) and CI (%)."),
        header=["Decision", "FAR", "FRR"], rows=rows, align="lll", sources=list(used),
        ci_method=(f"{get(ff, 'ci_method', src, 'far_frr')}, "
                   f"{_lvl(float(get(ff, 'ci_level', src, 'far_frr')))}."),
    )
    return [t3a, t3b]


def _cm_runs(cfg: Mapping[str, Any]) -> tuple[str, str]:
    """(deployable CM run = api.replay.model_path, CM run quoted in PLAN.md)."""
    deployable = str(cfg["api"]["replay"]["model_path"]).rstrip("/")
    if deployable.endswith("metrics.json"):
        deployable = str(Path(deployable).parent)
    return deployable, str(cfg["thesis_tables"]["replay"]["quoted_run"]).rstrip("/")


# --- T4 --------------------------------------------------------------------------------------

def table_replay(cfg: Mapping[str, Any], rd: Reader, f: Fmt) -> Table:
    """T4: replay CM per variant and detector on the configured split, plus rotation."""
    rc = cfg["thesis_tables"]["replay"]
    split = rc["split"]
    deployable, quoted = _cm_runs(cfg)
    used: list[str] = []
    rows: list[list[str]] = []
    terms = ""
    for entry in rc["runs"]:
        run = str(entry["run"]).rstrip("/")
        src = f"{run}/metrics.json"
        m = rd.json(src, used)
        terms = str(get(m, "terms", src))
        dets = get(m, f"splits.{split}.detectors", src)
        rot = get(m, "rotation.per_detector", src)
        sel = m.get("selected_detector")
        selected = get(sel, "detector", src, "selected_detector") if sel is not None else None
        flags = []
        if run == deployable:
            flags.append("deployable (API)")
        if run == quoted:
            flags.append("quoted in PLAN")
        for det in entry["detectors"]:
            w = f"splits.{split}.detectors.{det}"
            d = get(dets, det, src, f"splits.{split}.detectors")
            ev = get(d, "eval_at_dev_threshold", src, w)
            r = get(rot, det, src, "rotation.per_detector")
            wr = f"rotation.per_detector.{det}"
            row_flags = list(flags) + (["selected on dev"] if det == selected else [])
            rows.append([
                entry["label"], det, f.pct(get(d, "eval_eer", src, w)),
                f.rate(get(ev, "apcer", src, f"{w}.eval_at_dev_threshold"), src, f"{w}.apcer"),
                f.rate(get(ev, "bpcer", src, f"{w}.eval_at_dev_threshold"), src, f"{w}.bpcer"),
                (f"{f.pct(get(r, 'eval_eer_mean', src, wr))} [{f.pct(get(r, 'eval_eer_min', src, wr))}"
                f", {f.pct(get(r, 'eval_eer_max', src, wr))}] (n={get(r, 'n_assignments', src, wr)})"),
                ", ".join(row_flags) or DASH,
            ])
    level = _run_ci_levels(rd, [str(e["run"]).rstrip("/") for e in rc["runs"]], used)
    return Table(
        key="T4",
        caption=(f"Replay countermeasure on the own corpus (spk01), {split} split: eval EER (%), "
                 "APCER and BPCER at the dev EER threshold (k/n, rate % and CI %), and eval EER "
                 "over the rotation of (dev session, dev device set) assignments: mean [min, max] "
                 "(%)."),
        header=["Variant", "Detector", "Eval EER (%)", "APCER", "BPCER", "Rotation EER (%)",
                "Flags"],
        rows=rows, align="llrllll", sources=used,
        ci_method=(f"APCER/BPCER: exact {level} Clopper-Pearson; eval EER and rotation: no CI "
                   "stored."),
        notes=[terms, "Variants with an aligned crop need the source clip and are offline only."],
    )


# --- T5 --------------------------------------------------------------------------------------

def table_system(cfg: Mapping[str, Any], rd: Reader, f: Fmt) -> Table:
    """T5: system-level acceptance with the CM off and on, per CM variant."""
    sc_cfg = cfg["thesis_tables"]["system"]
    by = sc_cfg["replay_by"]
    used: list[str] = []
    rows: list[list[str]] = []
    method = ""
    for entry in sc_cfg["runs"]:
        src = f"{entry['run']}/metrics.json"
        m = rd.json(src, used)
        method = str(get(m, "rate_ci", src))
        sc = get(m, "scenarios", src)
        deployable, quoted = _cm_runs(cfg)
        replay_run = str(get(m, "replay_run", src)).rstrip("/")
        tags = [str(get(m, "cm_detector", src))]
        tags += ["deployable"] if replay_run == deployable else []
        tags += ["quoted"] if replay_run == quoted else []
        cm = f"{entry['label']} ({', '.join(tags)})"
        for name in ("genuine", "impostor", "replay"):
            s = get(sc, name, src, "scenarios")
            w = f"scenarios.{name}"
            rows.append([cm, name, str(get(s, "n", src, w)),
                         f.rate(get(s, "accept_cm_off", src, w), src, f"{w}.accept_cm_off"),
                         f.rate(get(s, "accept_cm_on", src, w), src, f"{w}.accept_cm_on"),
                         f.rate(get(s, "accept_cm_only", src, w), src, f"{w}.accept_cm_only")])
        groups = get(sc, f"replay.by.{by}", src, "scenarios")
        for val in sorted(groups, key=lambda v: (len(v), v)):
            g = groups[val]
            w = f"scenarios.replay.by.{by}.{val}"
            off = get(g, "accept_cm_off", src, w)
            rows.append([cm, f"replay, {by} {val}", str(get(off, "n", src, f"{w}.accept_cm_off")),
                         f.rate(off, src, f"{w}.accept_cm_off"),
                         f.rate(get(g, "accept_cm_on", src, w), src, f"{w}.accept_cm_on"), DASH])
    level = _run_ci_levels(rd, [e["run"] for e in sc_cfg["runs"]], used)
    return Table(
        key="T5",
        caption=("System-level acceptance on the own corpus (spk01, eval fold): genuine, "
                 "Common Voice zero-effort impostor and replay (challenge = source digits), "
                 f"CM off {ARROW} on, and accepted by the CM alone; replay also by {by}. "
                 "k/n, rate (%) and CI (%)."),
        header=["CM", "Scenario", "n", "CM off", "CM on", "CM only"],
        rows=rows, align="llrlll", sources=used,
        ci_method=f"{method}, {level}.",
        notes=["'CM only' on impostor rows = Common Voice bona fide strings accepted by the CM.",
               ("deployable = CM served by the API (api.replay.model_path); quoted = CM variant "
               "quoted in PLAN.md.")],
    )


# --- T6 --------------------------------------------------------------------------------------

def table_live(cfg: Mapping[str, Any], rd: Reader, f: Fmt) -> Table:
    """T6: live acceptance tests per scenario (test 1) or per operator-logged block."""
    used: list[str] = []
    rows: list[list[str]] = []
    levels: set[float] = set()
    for entry in cfg["thesis_tables"]["live"]:
        src = entry["stats"]
        s = rd.json(src, used)
        if entry["blocks"] is None:
            cm_on = "replay_cm" in s and bool(get(s, "replay_cm.enabled", src))
            if cm_on:
                raise ValueError(f"{src}: CM enabled but no blocks configured")
            for sc in get(s, "scenarios", src):
                n = sc.get("n_attempts")
                if n is None or "n_accepted" not in sc or "scenario" not in sc:
                    raise MissingResultError(f"{src}: scenario entry missing keys: {sc}")
                if n == 0:
                    continue
                rows.append([entry["label"], sc["scenario"], DASH, str(n),
                             f"{sc['n_accepted']}/{n}", "CM off", f"{sc['n_accepted']}/{n}"])
            continue
        levels.add(float(get(s, "rate_ci_level", src)))
        blocks = {b.get("block"): b for b in get(s, "blocks", src)}
        for name in entry["blocks"]:
            if name not in blocks:
                raise MissingResultError(f"{src}: missing block '{name}'")
            b = blocks[name]
            w = f"blocks[{name}]"
            ids = f"{get(b, 'first_id', src, w)}-{get(b, 'last_id', src, w)}"
            bex = get(b, "excluded_ids", src, w)
            if bex:
                ids += " excl. " + ",".join(str(i) for i in bex)
            rows.append([entry["label"], name, ids, str(get(b, "n_attempts", src, w)),
                         f.rate(get(b, "accepted", src, w), src, f"{w}.accepted"),
                         f.rate(get(b, "cm_accepted", src, w), src, f"{w}.cm_accepted"),
                         f.rate(get(b, "would_pass_without_cm", src, w), src,
                                f"{w}.would_pass_without_cm")])
    if len(levels) != 1:
        raise ValueError(f"live stats differ in rate_ci_level: {sorted(levels)}")
    return Table(
        key="T6",
        caption=("Live acceptance tests of the API prototype (spk01, operator-labelled): accepted, "
                 "accepted by the CM and would pass without the CM (digits and speaker OK). "
                 "Test 1 ran with the CM disabled (per-scenario counts only); test 2 per "
                 "operator-logged attempt-id block, the excl variants leave out one invalid "
                 "replay B attempt."),
        header=["Test", "Scenario / block", "Attempt ids", "n", "Accepted", "CM accepted",
                "Would pass w/o CM"],
        rows=rows, align="lllrlll", sources=used,
        ci_method=(f"test 2: exact {_lvl(levels.pop())} Clopper-Pearson (stats.json "
                   "rate_ci_level); test 1: counts only, no CI stored."),
        notes=["Acceptance test, not a replacement for the offline evaluation."],
    )


# --- rendering -------------------------------------------------------------------------------

def render_md(tables: Sequence[Table]) -> str:
    out = ["# Thesis tables", "",
           ("Generated by `python -m src.eval.thesis_tables`; every value is read from the listed "
           "results files."), ""]
    for t in tables:
        out += [f"## {t.key}. {t.caption}", ""]
        out.append("| " + " | ".join(t.header) + " |")
        out.append("|" + "|".join("---:" if a == "r" else "---" for a in t.align) + "|")
        out += ["| " + " | ".join(r) + " |" for r in t.rows]
        out.append("")
        out.append("Source: " + ", ".join(f"`{s}`" for s in dict.fromkeys(t.sources)))
        out.append("")
        out.append(f"CI: {t.ci_method}")
        for n in t.notes:
            out += ["", f"Note: {n}"]
        out.append("")
    return "\n".join(out)


_TEX = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
        "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\^{}",
        "±": r"$\pm$", ARROW: r"$\rightarrow$", DASH: "---"}


def tex_escape(s: str) -> str:
    return "".join(_TEX.get(c, c) for c in s)


def render_tex(tables: Sequence[Table]) -> str:
    out = ["% Generated by python -m src.eval.thesis_tables; do not edit by hand.",
           "% Requires \\usepackage{booktabs}.", ""]
    for t in tables:
        src = ", ".join(r"\texttt{" + tex_escape(s) + "}" for s in dict.fromkeys(t.sources))
        out += [r"\begin{table}[htbp]", r"\centering", r"\small",
                r"\caption{" + tex_escape(t.caption) + "}",
                r"\label{tab:thesis-" + t.key.lower() + "}",
                r"\begin{tabular}{" + t.align + "}", r"\toprule",
                " & ".join(tex_escape(h) for h in t.header) + r" \\", r"\midrule"]
        out += [" & ".join(tex_escape(c) for c in r) + r" \\" for r in t.rows]
        out += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
                r"{\footnotesize Source: " + src + r". \\ CI: " + tex_escape(t.ci_method)]
        for n in t.notes:
            out.append(r"\\ " + tex_escape(n))
        out += ["}", r"\end{table}", ""]
    return "\n".join(out)


def build_tables(cfg: Mapping[str, Any], root: Path) -> list[Table]:
    """All thesis tables, in order; raises on any missing file or key."""
    f = Fmt(cfg["thesis_tables"])
    rd = Reader(root)
    return [table_sv(cfg, rd, f), *tables_cv(cfg, rd, f), *tables_own(cfg, rd, f),
            table_replay(cfg, rd, f), table_system(cfg, rd, f), table_live(cfg, rd, f)]


def write_tables(cfg: dict[str, Any], root: Path, out: Path) -> list[Table]:
    """Build the tables (fails before creating `out`) and write md, tex, config and run info."""
    from src.repro import git_commit_hash, git_dirty_files

    tables = build_tables(cfg, root)
    out.mkdir(parents=True, exist_ok=False)
    (out / "tables.md").write_text(render_md(tables), encoding="utf-8")
    (out / "tables.tex").write_text(render_tex(tables), encoding="utf-8")
    with open(out / "config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    dirty = git_dirty_files(root)
    info = {"experiment": "thesis_tables", "git_commit": git_commit_hash(root),
            "git_dirty": bool(dirty), "git_dirty_files": dirty,
            "sources": sorted({s for t in tables for s in t.sources})}
    with open(out / "run_info.json", "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2)
    return tables


def main(argv: Sequence[str] | None = None) -> int:
    from src.config import DEFAULT_CONFIG_PATH, load_config

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", required=True, type=Path, help="e.g. results/thesis/<run_id>/")
    p.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    root = Path(args.config).resolve().parent
    tables = write_tables(cfg, root, args.out)
    print(f"{len(tables)} tables -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
