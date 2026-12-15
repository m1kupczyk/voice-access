"""Thesis tables generated from stored results, so no number is typed by hand.

Reads only existing results (metrics.json, stats.json and the stage 3 report CSVs) at the paths
listed in config.yaml (thesis_tables.*). No new computation except formatting and mean/sd across
seeds. Writes tables.md and tables.tex (booktabs, English, `decimal_separator`), tables.docx
(Word, text and decimal separator from `language`), tables.json (the same cells in English and
in `language`, for the read-only admin page), a config snapshot and run_info.json.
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
from dataclasses import asdict, dataclass, field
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
    """Number formatting and text language from config (thesis_tables.*).

    Without `lang`: English text and `decimal_separator` (md, tex). With `lang`: text in that
    language and the separator from `decimal_separator_by_language` (docx). With a decimal
    comma, list items (CI bounds, 'k/n; rate') are separated by '; '.
    """

    def __init__(self, tcfg: Mapping[str, Any], lang: str | None = None) -> None:
        self.pct_dec = int(tcfg["pct_decimals"])
        self.dcf_dec = int(tcfg["dcf_decimals"])
        self.score_dec = int(tcfg["score_decimals"])
        self.lat_dec = int(tcfg["latency_decimals"])
        if lang is None:
            self.lang, self.sep = "en", str(tcfg["decimal_separator"])
        else:
            seps = tcfg["decimal_separator_by_language"]
            if lang not in seps:
                raise ValueError(f"thesis_tables.decimal_separator_by_language has no '{lang}'")
            self.lang, self.sep = lang, str(seps[lang])
        self.lsep = "; " if self.sep == "," else ", "

    def t(self, en: str, pl: str) -> str:
        """Text in the output language."""
        if self.lang == "en":
            return en
        if self.lang == "pl":
            return pl
        raise ValueError(f"unsupported thesis_tables language '{self.lang}' (en, pl)")

    def num(self, x: float, dec: int) -> str:
        return f"{float(x):.{dec}f}".replace(".", self.sep)

    def raw(self, x: Any) -> str:
        """A stored value as written, with the output decimal separator."""
        return str(x).replace(".", self.sep)

    def pct(self, x: float) -> str:
        return self.num(100.0 * float(x), self.pct_dec)

    def ci(self, ci: Sequence[float]) -> str:
        lo, hi = ci
        return f"[{self.pct(lo)}{self.lsep}{self.pct(hi)}]"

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
        return f"{k}/{n}{self.lsep}{self.pct(rate)} {self.ci(ci)}"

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
    dcf_par = (f"p_target={f.raw(get(dcf, 'p_target', rep_src, 'min_dcf'))}{f.lsep}"
               f"c_miss={f.raw(get(dcf, 'c_miss', rep_src, 'min_dcf'))}{f.lsep}"
               f"c_fa={f.raw(get(dcf, 'c_fa', rep_src, 'min_dcf'))}")
    n_res = get(boot, "n_resamples", rep_src, "bootstrap")
    b_seed = get(report, "seed", rep_src)
    return Table(
        key="T1",
        caption=f.t(
            ("Speaker verification on VoxCeleb1-O (cleaned): GMM-UBM (mean ± sd over seeds) "
             f"vs ECAPA-TDNN (single run). EER in %, normalized minDCF ({dcf_par})."),
            ("Weryfikacja mówcy na VoxCeleb1-O (wersja oczyszczona): GMM-UBM (średnia ± odchylenie "
             "standardowe po ziarnach losowania) i ECAPA-TDNN (pojedynczy przebieg). EER w %, "
             f"znormalizowany minDCF ({dcf_par}).")),
        header=[f.t("System", "System"), f.t("Runs", "Przebiegi"), "EER (%)",
                f.t(f"{_lvl(level)} CI of EER (%)", f"PU {_lvl(level)} dla EER (%)"), "minDCF",
                f.t("Trials", "Próby")],
        rows=rows, align="lrrrrr", sources=used,
        ci_method=f.t(
            (f"speaker-level percentile bootstrap, {n_res} resamples of enrollment speakers, "
             f"seed {b_seed}; for GMM-UBM the CI of the run-mean EER under shared resamples. "
             f"sd: sample std (ddof={ddof}) over seeds."),
            (f"percentylowy bootstrap na poziomie mówców, {n_res} losowań mówców rejestracji, "
             f"ziarno {b_seed}; dla GMM-UBM PU średniego EER z przebiegów przy wspólnych "
             f"losowaniach. Odchylenie: próbkowe (ddof={ddof}) po ziarnach.")),
    )


def _lvl(level: float) -> str:
    return f"{round(100 * level)}%"


def _check_rate(r: Mapping[str, Any], stored: float, tol: float, what: str) -> None:
    """A {k, n, rate} dict must agree with a rate stored elsewhere in the same run."""
    _check_close(float(r["rate"]), float(stored), tol, what)
    _check_close(float(r["k"]) / float(r["n"]), float(stored), tol, f"{what} (k/n)")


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
    tcfg = cfg["thesis_tables"]
    run, tol = tcfg["challenge_cv_run"], float(tcfg["consistency_tol"])
    src = f"{run}/metrics.json"
    used: list[str] = []
    m = rd.json(src, used)
    asr, so = get(m, "asr", src), get(m, "speaker_overall", src)
    tt = get(m, "threshold_transfer", src)
    lvl = _lvl(float(get(so, "ci_level", src, "speaker_overall")))
    n_spk, n_exc = get(m, "n_speakers", src), get(m, "n_speakers_excluded_too_few_digits", src)
    whisper = f"Whisper {get(m, 'asr_model', src)} ({get(m, 'asr_language', src)})"
    length = get(m, "digit_string_length", src)
    common = f.t(
        (f"split_mode={get(m, 'split_mode', src)}, {n_spk} speakers ({n_exc} excluded, too few "
         f"digits), {whisper}, digit strings of length {length}"),
        (f"split_mode={get(m, 'split_mode', src)}, {n_spk} mówców ({n_exc} wykluczonych, za mało "
         f"cyfr), {whisper}, ciągi {length} cyfr"))

    def a(k: str) -> Any:
        return get(asr, k, src, "asr")

    t2a = Table(
        key="T2a",
        caption=f.t(
            f"Common Voice SW digit challenge: ASR and short-utterance ECAPA EER ({common}).",
            (f"Wyzwanie cyfrowe na Common Voice SW: ASR i EER ECAPA dla krótkich wypowiedzi "
             f"({common}).")),
        header=[f.t("Metric", "Miara"), f.t("Value", "Wartość")],
        rows=[
            [f.t("ASR utterances", "Wypowiedzi (ASR)"), str(a("n_utterances"))],
            [f.t("Digit-string accuracy (%)", "Poprawność ciągu cyfr (%)"),
             f.pct(a("digit_string_accuracy"))],
            [f.t("Digit error rate (%)", "Stopa błędów cyfr (%)"), f.pct(a("digit_error_rate"))],
            [f.t("ASR latency mean / median / p95 (s)",
                 "Opóźnienie ASR: średnia / mediana / p95 (s)"),
             (f"{f.sec(a('asr_latency_mean_s'))} / {f.sec(a('asr_latency_median_s'))} / "
              f"{f.sec(a('asr_latency_p95_s'))}")],
            [f.t("ECAPA latency mean (s)", "Opóźnienie ECAPA: średnia (s)"),
             f.sec(a("ecapa_latency_mean_s"))],
            [f.t("Mean test audio (s)", "Średnia długość nagrania testowego (s)"),
             f.sec(a("audio_mean_s"))],
            [f.t("ECAPA EER, all speakers (%)", "EER ECAPA, wszyscy mówcy (%)"),
             (f"{f.pct(get(so, 'eer', src, 'speaker_overall'))} "
              f"{f.ci(get(so, 'eer_ci', src, 'speaker_overall'))}")],
            [f.t("Target / non-target trials", "Próby docelowe / niedocelowe"),
             (f"{get(so, 'n_target', src, 'speaker_overall')} / "
              f"{get(so, 'n_nontarget', src, 'speaker_overall')}")],
        ],
        align="lr", sources=list(used),
        ci_method=f.t(f"EER: {lvl} speaker-level bootstrap (enrollment speakers as clusters).",
                      f"EER: bootstrap {lvl} na poziomie mówców (mówcy rejestracji jako klastry)."),
    )

    def tt_get(k: str) -> Any:
        return get(tt, k, src, "threshold_transfer")

    rows, ff_levels, ff_methods = [], set(), set()
    for s in ("dev", "eval"):
        ff = get(m, f"far_frr_{s}", src)
        ff_levels.add(float(get(ff, "ci_level", src, f"far_frr_{s}")))
        ff_methods.add(str(get(ff, "ci_method", src, f"far_frr_{s}")))
        _check_close(float(get(ff, "threshold", src, f"far_frr_{s}")), float(tt_get("threshold")),
                     tol, f"far_frr_{s}.threshold")
        cells = [s, str(tt_get(f"n_{s}"))]
        for k in ("far", "frr"):
            w = f"far_frr_{s}.speaker_only.{k}"
            r = get(ff, f"speaker_only.{k}", src, f"far_frr_{s}")
            _check_rate(r, tt_get(f"{s}_{k}"), tol, f"{w} vs threshold_transfer.{s}_{k}")
            cells.append(f.rate(r, src, w))
        rows.append(cells + [f.pct(tt_get(f"{s}_eer"))])
    if len(ff_levels) != 1 or len(ff_methods) != 1:
        raise ValueError(f"{src}: far_frr_dev/eval differ in CI level or method")
    ff_ci = f"{ff_methods.pop()}, {_lvl(ff_levels.pop())}"
    thr = f.score(tt_get("threshold"))
    t2b = Table(
        key="T2b",
        caption=f.t(
            (f"Common Voice SW: speaker threshold selected on dev (method {tt_get('method')}, "
             f"threshold {thr}) and applied on the speaker-disjoint eval split; speaker check "
             "only, FAR and FRR as k/n, rate (%) and CI (%)."),
            (f"Common Voice SW: próg weryfikacji mówcy wybrany na zbiorze dev (metoda "
             f"{tt_get('method')}, próg {thr}) i zastosowany na rozłącznym względem mówców "
             "zbiorze eval; tylko weryfikacja mówcy, FAR i FRR jako k/n, odsetek (%) i PU (%).")),
        header=[f.t("Split", "Zbiór"), f.t("Trials", "Próby"), "FAR", "FRR", "EER (%)"],
        rows=rows, align="lrllr", sources=list(used),
        ci_method=f.t(f"FAR/FRR: {ff_ci} (far_frr_<split>.speaker_only); EER: no CI per split.",
                      (f"FAR/FRR: {ff_ci} (far_frr_<split>.speaker_only); EER: bez PU dla "
                       "pojedynczego zbioru.")),
    )

    rows, sc_levels, sc_methods = [], set(), set()
    for split in ("dev", "eval"):
        scen = get(m, f"scenarios_{split}", src)
        sc_levels.add(float(get(scen, "ci_level", src, f"scenarios_{split}")))
        sc_methods.add(str(get(scen, "ci_method", src, f"scenarios_{split}")))
        for name in ("genuine", "impostor", "wrong_digits", "replay"):
            w = f"scenarios_{split}.{name}"
            sc = get(scen, name, src, f"scenarios_{split}")
            n = get(sc, "n", src, w)
            cells = [name, split, str(n)]
            for k in ("accept_speaker_only", "accept_digits_only", "accept_combined"):
                cells.append(f.rate({"k": get(sc, f"{k}_k", src, w), "n": n,
                                     "rate": get(sc, k, src, w), "ci": get(sc, f"{k}_ci", src, w)},
                                    src, w))
            rows.append(cells)
    if len(sc_levels) != 1 or len(sc_methods) != 1:
        raise ValueError(f"{src}: scenarios_dev/eval differ in CI level or method")
    t2c = Table(
        key="T2c",
        caption=f.t(
            ("Common Voice SW attack scenarios: acceptance by speaker check only, digit check "
             "only and the combined decision, at the dev-selected threshold; k/n, rate (%) and "
             "CI (%)."),
            ("Common Voice SW, scenariusze ataku: akceptacja przez samą weryfikację mówcy, samą "
             "kontrolę cyfr i decyzję łączną, przy progu wybranym na zbiorze dev; k/n, odsetek "
             "(%) i PU (%).")),
        header=[f.t("Scenario", "Scenariusz"), f.t("Split", "Zbiór"), "n",
                f.t("Speaker only", "Tylko mówca"), f.t("Digits only", "Tylko cyfry"),
                f.t("Combined", "Łącznie")],
        rows=rows, align="llrlll", sources=list(used),
        ci_method=f"{sc_methods.pop()}, {_lvl(sc_levels.pop())}.",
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
    n_imp, thr = get(m, "n_impostor_speakers_common_voice", src), f.score(get(m, "threshold", src))
    head = f.t(
        (f"split_mode={get(m, 'split_mode', src)}, n_speakers={get(m, 'n_speakers', src)}, "
         f"{n_imp} Common Voice impostor speakers, speaker threshold {thr} transferred from "
         f"{get(m, 'threshold_source', src)}"),
        (f"split_mode={get(m, 'split_mode', src)}, n_speakers={get(m, 'n_speakers', src)}, "
         f"{n_imp} mówców-oszustów z Common Voice, próg weryfikacji mówcy {thr} przeniesiony z "
         f"{get(m, 'threshold_source', src)}"))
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
    acc = f.pct(get(asr, "digit_string_accuracy", src, "asr"))
    eer = f.pct(get(so, "eer", src, "speaker_overall"))
    n_t = get(so, "n_target", src, "speaker_overall")
    n_nt = get(so, "n_nontarget", src, "speaker_overall")
    t3a = Table(
        key="T3a",
        caption=f.t(
            (f"Own corpus (spk01), digit challenge, scenarios: accepted k/n, rate (%) and CI "
             f"(%) ({head}). ASR digit-string accuracy {acc}%, ECAPA EER {eer}% "
             f"({n_t} target / {n_nt} non-target)."),
            (f"Korpus własny (spk01), wyzwanie cyfrowe, scenariusze: zaakceptowane k/n, odsetek "
             f"(%) i PU (%) ({head}). Poprawność ciągu cyfr (ASR) {acc}%, EER ECAPA {eer}% "
             f"({n_t} prób docelowych / {n_nt} niedocelowych).")),
        header=[f.t("Scenario", "Scenariusz"), "n", f.t("Speaker only", "Tylko mówca"),
                f.t("Digits only", "Tylko cyfry"), f.t("Combined", "Łącznie")],
        rows=rows, align="lrlll", sources=list(used), ci_method=ci_m,
        notes=[f.t(("One speaker: no population-level claim; the speaker-bootstrap EER CI is "
                    "degenerate (single cluster) and not shown."),
                   ("Jeden mówca: brak wniosków na poziomie populacji; PU EER z bootstrapu po "
                    "mówcach jest zdegenerowany (jeden klaster) i nie jest podany."))],
    )
    rows = []
    for dec in ("speaker_only", "combined"):
        w = f"far_frr.{dec}"
        rows.append([dec, f.rate(get(ff, f"{dec}.far", src, "far_frr"), src, f"{w}.far"),
                     f.rate(get(ff, f"{dec}.frr", src, "far_frr"), src, f"{w}.frr")])
    t3b = Table(
        key="T3b",
        caption=f.t(
            (f"Own corpus (spk01): FAR and FRR at the transferred threshold "
             f"{f.score(get(ff, 'threshold', src, 'far_frr'))} "
             f"({get(ff, 'definition', src, 'far_frr')}); k/n, rate (%) and CI (%)."),
            (f"Korpus własny (spk01): FAR i FRR przy przeniesionym progu "
             f"{f.score(get(ff, 'threshold', src, 'far_frr'))} (FAR: zaakceptowane próby "
             "scenariusza impostor; FRR: odrzucone próby genuine); k/n, odsetek (%) i PU (%).")),
        header=[f.t("Decision", "Decyzja"), "FAR", "FRR"], rows=rows, align="lll", sources=list(used),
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
            flags.append(f.t("deployable (API)", "wdrożony (API)"))
        if run == quoted:
            flags.append(f.t("quoted in PLAN", "cytowany w PLAN"))
        for det in entry["detectors"]:
            w = f"splits.{split}.detectors.{det}"
            d = get(dets, det, src, f"splits.{split}.detectors")
            ev = get(d, "eval_at_dev_threshold", src, w)
            r = get(rot, det, src, "rotation.per_detector")
            wr = f"rotation.per_detector.{det}"
            row_flags = list(flags) + ([f.t("selected on dev", "wybrany na dev")] if det == selected else [])
            rows.append([
                entry["label"], det, f.pct(get(d, "eval_eer", src, w)),
                f.rate(get(ev, "apcer", src, f"{w}.eval_at_dev_threshold"), src, f"{w}.apcer"),
                f.rate(get(ev, "bpcer", src, f"{w}.eval_at_dev_threshold"), src, f"{w}.bpcer"),
                (f"{f.pct(get(r, 'eval_eer_mean', src, wr))} "
                 f"{f.ci((get(r, 'eval_eer_min', src, wr), get(r, 'eval_eer_max', src, wr)))} "
                 f"(n={get(r, 'n_assignments', src, wr)})"),
                ", ".join(row_flags) or DASH,
            ])
    level = _run_ci_levels(rd, [str(e["run"]).rstrip("/") for e in rc["runs"]], used)
    return Table(
        key="T4",
        caption=f.t(
            (f"Replay countermeasure on the own corpus (spk01), {split} split: eval EER (%), "
             "APCER and BPCER at the dev EER threshold (k/n, rate % and CI %), and eval EER "
             "over the rotation of (dev session, dev device set) assignments: mean [min, max] "
             "(%)."),
            (f"Detektor odtwarzania (replay) na korpusie własnym (spk01), podział {split}: EER "
             "na eval (%), APCER i BPCER przy progu EER z dev (k/n, odsetek % i PU %) oraz EER "
             "na eval w rotacji przypisań (sesja dev, zestaw urządzeń dev): średnia [min; max] "
             "(%).")),
        header=[f.t("Variant", "Wariant"), f.t("Detector", "Detektor"),
                f.t("Eval EER (%)", "EER eval (%)"), "APCER", "BPCER",
                f.t("Rotation EER (%)", "EER w rotacji (%)"), f.t("Flags", "Oznaczenia")],
        rows=rows, align="llrllll", sources=used,
        ci_method=f.t(
            f"APCER/BPCER: exact {level} Clopper-Pearson; eval EER and rotation: no CI stored.",
            (f"APCER/BPCER: dokładny przedział Cloppera-Pearsona {level}; EER eval i rotacja: "
             "bez PU.")),
        notes=[terms, f.t("Variants with an aligned crop need the source clip and are offline only.",
                          ("Warianty z wyrównanym wycinkiem wymagają nagrania źródłowego i działają "
                           "tylko offline."))],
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
        tags += [f.t("deployable", "wdrożony")] if replay_run == deployable else []
        tags += [f.t("quoted", "cytowany")] if replay_run == quoted else []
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
        caption=f.t(
            ("System-level acceptance on the own corpus (spk01, eval fold): genuine, "
             "Common Voice zero-effort impostor and replay (challenge = source digits), "
             f"CM off {ARROW} on, and accepted by the CM alone; replay also by {by}. "
             "k/n, rate (%) and CI (%)."),
            ("Akceptacja na poziomie systemu, korpus własny (spk01, część eval): genuine, "
             "oszust bez wysiłku z Common Voice (impostor) i odtworzenie (replay; wyzwanie = "
             f"cyfry nagrania źródłowego), CM wył. {ARROW} wł. oraz akceptacja przez sam CM; "
             f"replay także wg {by}. k/n, odsetek (%) i PU (%).")),
        header=["CM", f.t("Scenario", "Scenariusz"), "n", f.t("CM off", "CM wył."),
                f.t("CM on", "CM wł."), f.t("CM only", "Tylko CM")],
        rows=rows, align="llrlll", sources=used,
        ci_method=f"{method}, {level}.",
        notes=[f.t("'CM only' on impostor rows = Common Voice bona fide strings accepted by the CM.",
                   ("'Tylko CM' w wierszach impostor = autentyczne nagrania Common Voice "
                    "zaakceptowane przez CM.")),
               f.t(("deployable = CM served by the API (api.replay.model_path); quoted = CM variant "
                    "quoted in PLAN.md."),
                   ("wdrożony = CM używany przez API (api.replay.model_path); cytowany = wariant CM "
                    "cytowany w PLAN.md."))],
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
                             f"{sc['n_accepted']}/{n}", f.t("CM off", "CM wył."),
                             f"{sc['n_accepted']}/{n}"])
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
                ids += f.t(" excl. ", " bez ") + ",".join(str(i) for i in bex)
            rows.append([entry["label"], name, ids, str(get(b, "n_attempts", src, w)),
                         f.rate(get(b, "accepted", src, w), src, f"{w}.accepted"),
                         f.rate(get(b, "cm_accepted", src, w), src, f"{w}.cm_accepted"),
                         f.rate(get(b, "would_pass_without_cm", src, w), src,
                                f"{w}.would_pass_without_cm")])
    if len(levels) != 1:
        raise ValueError(f"live stats differ in rate_ci_level: {sorted(levels)}")
    lvl = _lvl(levels.pop())
    return Table(
        key="T6",
        caption=f.t(
            ("Live acceptance tests of the API prototype (spk01, operator-labelled): accepted, "
             "accepted by the CM and would pass without the CM (digits and speaker OK). "
             "Test 1 ran with the CM disabled (per-scenario counts only); test 2 per "
             "operator-logged attempt-id block, the excl variants leave out one invalid "
             "replay B attempt."),
            ("Testy akceptacyjne prototypu API na żywo (spk01, etykiety operatora): "
             "zaakceptowane, zaakceptowane przez CM oraz przechodzące bez CM (cyfry i mówca "
             "poprawne). Test 1 z wyłączonym CM (tylko liczności na scenariusz); test 2 wg "
             "bloków identyfikatorów prób z dziennika operatora, warianty excl pomijają jedną "
             "nieważną próbę replay B.")),
        header=[f.t("Test", "Test"), f.t("Scenario / block", "Scenariusz / blok"),
                f.t("Attempt ids", "Id prób"), "n", f.t("Accepted", "Zaakceptowane"),
                f.t("CM accepted", "Zaakceptowane przez CM"),
                f.t("Would pass w/o CM", "Przeszłyby bez CM")],
        rows=rows, align="lllrlll", sources=used,
        ci_method=f.t(
            (f"test 2: exact {lvl} Clopper-Pearson (stats.json rate_ci_level); test 1: counts "
             "only, no CI stored."),
            (f"test 2: dokładny przedział Cloppera-Pearsona {lvl} (stats.json rate_ci_level); "
             "test 1: tylko liczności, bez PU.")),
        notes=[f.t("Acceptance test, not a replacement for the offline evaluation.",
                   "Test akceptacyjny, nie zastępuje ewaluacji offline.")],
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


def _seq_caption(doc: Any, label: str, number: int, text: str, pt: float) -> None:
    """Caption paragraph '<label> N. text' with a Word SEQ field, so Word can renumber it."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt

    style = "Caption" if "Caption" in [s.name for s in doc.styles] else None
    p = doc.add_paragraph(style=style)
    p.paragraph_format.keep_with_next = True

    def run(txt: str = "") -> Any:
        r = p.add_run(txt)
        r.font.size = Pt(pt)
        return r

    def fld(kind: str) -> None:
        el = OxmlElement("w:fldChar")
        el.set(qn("w:fldCharType"), kind)
        run()._r.append(el)

    run(f"{label} ")
    fld("begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" SEQ {label} \\* ARABIC "
    run()._r.append(instr)
    fld("separate")
    run(str(number))
    fld("end")
    run(f". {text}")


def render_docx(tables: Sequence[Table], path: Path, f: Fmt, tcfg: Mapping[str, Any]) -> None:
    """Word file: per table a caption above, a grid table, and source / CI / notes below."""
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.shared import Pt

    dcfg = tcfg["docx"]
    pt, note_pt = float(dcfg["font_pt"]), float(dcfg["note_font_pt"])
    label = f.t("Table", "Tabela")
    doc = Document()
    for i, t in enumerate(tables, start=1):
        _seq_caption(doc, label, i, t.caption, pt)
        table = doc.add_table(rows=1 + len(t.rows), cols=len(t.header))
        table.style = dcfg["table_style"]
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        for r, cells in enumerate([t.header, *t.rows]):
            row = table.rows[r]
            for c, text in enumerate(cells):
                para = row.cells[c].paragraphs[0]
                if r > 0 and t.align[c] == "r":
                    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                run = para.add_run(text)
                run.font.size = Pt(pt)
                run.bold = r == 0
        hdr = table.rows[0]._tr.get_or_add_trPr()
        hdr.append(OxmlElement("w:tblHeader"))  # repeat header row on page breaks
        lines = [f"{f.t('Source', 'Źródło')} ({t.key}): " + ", ".join(dict.fromkeys(t.sources)),
                 f"{f.t('CI', 'PU')}: {t.ci_method}"]
        lines += [f"{f.t('Note', 'Uwaga')}: {n}" for n in t.notes]
        for line in lines:
            run = doc.add_paragraph().add_run(line)
            run.font.size = Pt(note_pt)
    doc.save(str(path))


def render_json(tables_en: Sequence[Table], tables_lang: Sequence[Table], lang: str,
                info: Mapping[str, Any]) -> str:
    """Already formatted cells, captions, sources, CI methods and notes; no number recomputed."""
    doc = {**info, "default_language": lang,
           "tables": {"en": [asdict(t) for t in tables_en],
                      lang: [asdict(t) for t in tables_lang]}}
    return json.dumps(doc, ensure_ascii=False, indent=2)


def build_tables(cfg: Mapping[str, Any], root: Path, lang: str | None = None) -> list[Table]:
    """All thesis tables, in order; raises on any missing file or key.

    `lang=None`: English text and `decimal_separator` (md, tex); else text and separator of
    that language (docx).
    """
    f = Fmt(cfg["thesis_tables"], lang)
    rd = Reader(root)
    return [table_sv(cfg, rd, f), *tables_cv(cfg, rd, f), *tables_own(cfg, rd, f),
            table_replay(cfg, rd, f), table_system(cfg, rd, f), table_live(cfg, rd, f)]


def write_tables(cfg: dict[str, Any], root: Path, out: Path) -> list[Table]:
    """Build the tables (fails before creating `out`); write md, tex, docx, json, config, info."""
    from src.repro import git_commit_hash, git_dirty_files

    tcfg = cfg["thesis_tables"]
    tables = build_tables(cfg, root)
    lang = str(tcfg["language"])
    doc_tables = build_tables(cfg, root, lang)
    out.mkdir(parents=True, exist_ok=False)
    (out / "tables.md").write_text(render_md(tables), encoding="utf-8")
    (out / "tables.tex").write_text(render_tex(tables), encoding="utf-8")
    render_docx(doc_tables, out / "tables.docx", Fmt(tcfg, lang), tcfg)
    with open(out / "config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    dirty = git_dirty_files(root)
    info = {"experiment": "thesis_tables", "git_commit": git_commit_hash(root),
            "git_dirty": bool(dirty), "git_dirty_files": dirty,
            "sources": sorted({s for t in tables for s in t.sources})}
    with open(out / "run_info.json", "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2)
    (out / "tables.json").write_text(
        render_json(tables, doc_tables, lang,
                    {k: info[k] for k in ("experiment", "git_commit", "git_dirty")}),
        encoding="utf-8")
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
