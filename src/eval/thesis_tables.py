"""Thesis tables generated from stored results, so no number is typed by hand.

Reads only existing results (metrics.json, stats.json and the stage 3 report CSVs) at the paths
listed in config.yaml (thesis_tables.*). No new computation except formatting and mean/sd across
seeds. Writes tables.md and tables.tex (booktabs, English, `decimal_separator`), tables.docx
(Word, text and decimal separator from `language`), tables.json (the same cells in English and
in `language`, for the read-only admin page), a config snapshot and run_info.json.
tables.json also carries, per cell, the formatted parts and the raw stored values (k, n, rate,
ci_lo, ci_hi in display units), a direction (higher_better / lower_better / neutral), the
source file and key; per table the section, row groups and chart specs (cell references); and
the page sections, glossary and highlights (thesis_tables.highlights: cell references only).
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
JSON_SCHEMA_VERSION = 2   # tables.json: 2 = cells, columns, row_meta, sections, highlights


class MissingResultError(KeyError):
    """An expected results file or key is absent."""

    def __str__(self) -> str:  # KeyError would repr() the message
        return str(self.args[0])


HB, LB, NE = "higher_better", "lower_better", "neutral"
DIRECTIONS = (HB, LB, NE)
VALUE_KINDS = ("rate", "number", "kn")  # cells that carry a measure; text and count are neutral


@dataclass
class Cell:
    """One table cell: the formatted text (md/tex/docx) plus its formatted parts and raw values.

    `main`, `sub` and `interval` are pieces of `text` for the admin page (no re-formatting there).
    `raw` holds the stored values in display units: rates and CIs in percent (stored fraction
    x 100), e.g. {k, n, rate, ci_lo, ci_hi, unit}; numbers as {value, unit, ...}.
    `direction` and `measure` are set from the row/column metadata (see `_finish`).
    """

    text: str
    kind: str = "text"            # text | count | number | rate | kn
    main: str = ""
    unit: str = ""
    sub: str | None = None
    interval: str | None = None
    interval_kind: str | None = None   # ci | range
    raw: dict[str, Any] | None = None
    direction: str = NE
    measure: str | None = None
    source: str | None = None     # results file the value was read from
    key: str | None = None        # key (dotted path or CSV row) in that file


@dataclass
class Table:
    """One thesis table: header, rows of already formatted cells, provenance and CI method.

    `columns`, `row_meta` and `cells` add machine-readable ids, directions, groups and raw values
    for the admin page; `charts` reference cells by (row id, column id), never copy numbers.
    """

    key: str
    caption: str
    header: list[str]
    rows: list[list[str]]
    align: str
    sources: list[str] = field(default_factory=list)
    ci_method: str = ""
    notes: list[str] = field(default_factory=list)
    section: str = ""
    columns: list[dict[str, Any]] = field(default_factory=list)
    row_meta: list[dict[str, Any]] = field(default_factory=list)
    cells: list[list[Cell]] = field(default_factory=list)
    direction_overrides: list[dict[str, str]] = field(default_factory=list)
    charts: list[dict[str, Any]] = field(default_factory=list)


def col(cid: str, label: str, direction: str | None = None, measure: str | None = None,
        merged_into: str | None = None) -> dict[str, Any]:
    """Column metadata; `merged_into`: the page shows this column inside that column's cell."""
    return {"id": cid, "label": label, "direction": direction, "measure": measure,
            "merged_into": merged_into}


def rowm(rid: str, direction: str | None = None, measure: str | None = None,
         group: str | None = None) -> dict[str, Any]:
    """Row metadata: stable id, default direction and measure, and group (T4: primary/control)."""
    return {"id": rid, "direction": direction, "measure": measure, "group": group}


def _finish(t: Table, cells: list[list[Cell]], columns: list[dict[str, Any]],
            row_meta: list[dict[str, Any]],
            overrides: Mapping[tuple[str, str], str] | None = None) -> Table:
    """Attach cells and metadata; resolve each cell's direction and measure.

    direction: override (row id, column id) > row > column > neutral; text and count cells are
    always neutral. `rows` and `header` are taken from the cells and columns.
    """
    if len(cells) != len(row_meta) or any(len(r) != len(columns) for r in cells):
        raise ValueError(f"{t.key}: cells do not match {len(row_meta)} rows x {len(columns)} columns")
    ov = dict(overrides or {})
    for d in ov.values():
        if d not in DIRECTIONS:
            raise ValueError(f"{t.key}: bad direction {d}")
    for meta, row in zip(row_meta, cells):
        for c, cell in zip(columns, row):
            if cell.kind in VALUE_KINDS:
                d = ov.get((meta["id"], c["id"])) or meta["direction"] or c["direction"] or NE
                cell.direction = d
                cell.measure = meta["measure"] or c["measure"]
            else:
                cell.direction = NE
    t.cells, t.columns, t.row_meta = cells, columns, row_meta
    t.rows = [[c.text for c in r] for r in cells]
    t.header = [c["label"] for c in columns]
    t.direction_overrides = [{"row": r, "col": c, "direction": d} for (r, c), d in ov.items()]
    return t


def chart(cid: str, title: str, series: Sequence[tuple[str, str]],
          categories: Sequence[tuple[str, Mapping[str, tuple[str, str]]]]) -> dict[str, Any]:
    """Bar chart spec: per category, series id -> (row id, column id) of a rate/number cell."""
    return {"id": cid, "title": title, "unit": "%",
            "series": [{"id": s, "label": lab} for s, lab in series],
            "categories": [{"label": lab, "cells": {s: {"row": r, "col": c}
                                                    for s, (r, c) in refs.items()}}
                           for lab, refs in categories]}


# Polish labels of stored identifiers (scenario, decision, split, CI method); English = id.
_SCENARIO_PL = {"genuine": "Prawowity użytkownik", "impostor": "Podszywanie się",
                "wrong_digits": "Błędne cyfry", "replay": "Odtworzenie nagrania"}
_DECISION_PL = {"speaker_only": "Tylko mówca", "combined": "Łącznie (mówca i cyfry)"}
_SPLIT_MODE_PL = {"speaker_disjoint": "podział rozłączny względem mówców",
                  "single_speaker": "jeden mówca (podział wg sesji)"}
_REPLAY_SPLIT_PL = {"unseen_device": "niewidziane urządzenie odtwarzające"}
_CI_METHOD_PL = {"clopper_pearson_exact": "dokładny przedział Cloppera-Pearsona",
                 "exact Clopper-Pearson": "dokładny przedział Cloppera-Pearsona"}
_THR_METHOD_PL = {"eer": "punkt EER"}
_REPLAY_BY_PL = {"distance": ("odległość", " cm"), "device": ("urządzenie", "")}
_DETECTOR_PL = {"gmm": "GMM", "svm": "SVM", "shortcut": "trywialny (czas i energia)"}


def _pl(table: Mapping[str, str], value: Any, what: str) -> str:
    """Polish label of a stored identifier; fails loudly instead of leaking English."""
    if str(value) not in table:
        raise ValueError(f"no Polish label for {what} '{value}'")
    return table[str(value)]


def _entry_label(entry: Mapping[str, Any], f: Fmt) -> str:
    """Config entry label in the output language (`label`, `label_pl`)."""
    if f.lang == "en":
        return str(entry["label"])
    if "label_pl" not in entry:
        raise ValueError(f"thesis_tables entry '{entry['label']}' has no label_pl")
    return str(entry["label_pl"])


def _scenario_dir(name: str) -> str:
    """Acceptance direction by scenario: genuine higher is better, every attack lower."""
    return HB if name == "genuine" else LB


# Checks not meant to stop a scenario (speaker check vs replay of the genuine speaker, etc.):
# acceptance there has no better/worse direction.
_SCENARIO_NEUTRAL = (("impostor", "accept_digits_only"), ("wrong_digits", "accept_speaker_only"),
                     ("replay", "accept_speaker_only"))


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
        return self.rate_cell(r, src, where).text

    def rate_cell(self, r: Mapping[str, Any], src: str, where: str) -> Cell:
        """Rate cell from a {k, n, rate, ci} dict; raw rate and CI in percent."""
        k, n = get(r, "k", src, where), get(r, "n", src, where)
        rate, ci = get(r, "rate", src, where), get(r, "ci", src, where)
        lo, hi = ci
        return Cell(text=f"{k}/{n}{self.lsep}{self.pct(rate)} {self.ci(ci)}", kind="rate",
                    main=self.pct(rate), unit="%", sub=f"{k}/{n}", interval=self.ci(ci),
                    interval_kind="ci",
                    raw={"k": k, "n": n, "rate": 100.0 * float(rate), "ci_lo": 100.0 * float(lo),
                         "ci_hi": 100.0 * float(hi), "unit": "%"},
                    source=src, key=where)

    def pct_cell(self, x: float, src: str, key: str, ci: Sequence[float] | None = None) -> Cell:
        """Percent value, optionally with its CI ('v [lo, hi]')."""
        raw: dict[str, Any] = {"value": 100.0 * float(x), "unit": "%"}
        text, interval = self.pct(x), None
        if ci is not None:
            interval = self.ci(ci)
            text = f"{text} {interval}"
            raw.update(ci_lo=100.0 * float(ci[0]), ci_hi=100.0 * float(ci[1]))
        return Cell(text=text, kind="number", main=self.pct(x), unit="%", interval=interval,
                    interval_kind="ci" if ci is not None else None, raw=raw, source=src, key=key)

    def count_cell(self, n: Any, src: str | None = None, key: str | None = None) -> Cell:
        return Cell(text=str(n), kind="count", main=str(n), raw={"value": n, "unit": ""},
                    source=src, key=key)

    def text_cell(self, s: str) -> Cell:
        return Cell(text=s, main=s)

    def ci_name(self, method: Any) -> str:
        """Stored CI method name, in Polish for the pl output."""
        return str(method) if self.lang == "en" else _pl(_CI_METHOD_PL, method, "CI method")

    def mean_sd(self, xs: Sequence[float], ddof: int, conv: Any) -> str:
        if len(xs) == 1:
            return conv(xs[0])
        return f"{conv(float(np.mean(xs)))} ± {conv(float(np.std(xs, ddof=ddof)))}"

    def mean_sd_cell(self, xs: Sequence[float], ddof: int, conv: Any, scale: float, unit: str,
                     src: str, key: str) -> Cell:
        """'mean ± sd' over seeds (single value if one run); raw value and sd times `scale`."""
        mean = float(np.mean(xs))
        raw: dict[str, Any] = {"value": scale * mean, "unit": unit, "n_values": len(xs)}
        sub = None
        if len(xs) > 1:
            sd = float(np.std(xs, ddof=ddof))
            raw["sd"] = scale * sd
            sub = f"± {conv(sd)}"
        return Cell(text=self.mean_sd(xs, ddof, conv), kind="number",
                    main=conv(mean if len(xs) > 1 else xs[0]), unit=unit, sub=sub, raw=raw,
                    source=src, key=key)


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
    cells: list[list[Cell]] = []
    row_meta = []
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
        sum_src, runs_src = f"{rep_dir}/sv_summary.csv", f"{rep_dir}/sv_runs.csv"
        eer = f.mean_sd_cell(eers, ddof, f.pct, 100.0, "%", sum_src,
                             f"system={name}: eer_mean, eer_ci_lo, eer_ci_hi")
        eer.raw = {**(eer.raw or {}), "ci_lo": 100.0 * ci[0], "ci_hi": 100.0 * ci[1]}
        eer.interval, eer.interval_kind = f.ci(ci), "ci"
        ci_cell = Cell(text=f.ci(ci), kind="text", main=f.ci(ci), source=sum_src,
                       key=f"system={name}: eer_ci_lo, eer_ci_hi")
        row_meta.append(rowm(name.lower()))
        cells.append([f.text_cell(name), f.count_cell(len(runs)), eer, ci_cell,
                      f.mean_sd_cell(dcfs, ddof, f.dcf, 1.0, "", runs_src,
                                     f"run in {sorted(runs)}: min_dcf"),
                      f.count_cell(n_trials.pop(), runs[0] + "/metrics.json", "n_trials")])

    boot = get(report, "bootstrap", rep_src)
    dcf = get(report, "min_dcf", rep_src)
    level = float(get(boot, "ci_level", rep_src, "bootstrap"))
    dcf_par = (f"p_target={f.raw(get(dcf, 'p_target', rep_src, 'min_dcf'))}{f.lsep}"
               f"c_miss={f.raw(get(dcf, 'c_miss', rep_src, 'min_dcf'))}{f.lsep}"
               f"c_fa={f.raw(get(dcf, 'c_fa', rep_src, 'min_dcf'))}")
    n_res = get(boot, "n_resamples", rep_src, "bootstrap")
    b_seed = get(report, "seed", rep_src)
    columns = [col("system", f.t("System", "System")), col("runs", f.t("Runs", "Przebiegi")),
               col("eer", "EER (%)", LB, "eer"),
               col("eer_ci", f.t(f"{_lvl(level)} CI of EER (%)", f"PU {_lvl(level)} dla EER (%)"),
                   merged_into="eer"),
               col("min_dcf", "minDCF", LB, "min_dcf"), col("trials", f.t("Trials", "Próby"))]
    t = Table(
        key="T1", section="sv",
        charts=[chart("eer", f.t("EER by system (%), with CI", "EER wg systemu (%), z PU"),
                      [("eer", "EER")],
                      [(name, {"eer": (name.lower(), "eer")}) for name, _ in systems])],
        caption=f.t(
            ("Speaker verification on VoxCeleb1-O (cleaned): GMM-UBM (mean ± sd over seeds) "
             f"vs ECAPA-TDNN (single run). EER in %, normalized minDCF ({dcf_par})."),
            ("Weryfikacja mówcy na VoxCeleb1-O (wersja oczyszczona): GMM-UBM (średnia ± odchylenie "
             "standardowe po ziarnach losowania) i ECAPA-TDNN (pojedynczy przebieg). EER w %, "
             f"znormalizowany minDCF ({dcf_par}).")),
        header=[], rows=[], align="lrrrrr", sources=used,
        ci_method=f.t(
            (f"speaker-level percentile bootstrap, {n_res} resamples of enrollment speakers, "
             f"seed {b_seed}; for GMM-UBM the CI of the run-mean EER under shared resamples. "
             f"sd: sample std (ddof={ddof}) over seeds."),
            (f"percentylowy bootstrap na poziomie mówców, {n_res} losowań mówców rejestracji, "
             f"ziarno {b_seed}; dla GMM-UBM PU średniego EER z przebiegów przy wspólnych "
             f"losowaniach. Odchylenie: próbkowe (ddof={ddof}) po ziarnach.")),
    )
    return _finish(t, cells, columns, row_meta)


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
    split_mode = get(m, "split_mode", src)
    common = f.t(
        (f"split_mode={split_mode}, {n_spk} speakers ({n_exc} excluded, too few "
         f"digits), {whisper}, digit strings of length {length}"),
        (f"{_pl(_SPLIT_MODE_PL, split_mode, 'split_mode') if f.lang == 'pl' else ''}, "
         f"{n_spk} mówców ({n_exc} wykluczonych, za mało cyfr), {whisper}, ciągi {length} cyfr"))

    def a(k: str) -> Any:
        return get(asr, k, src, "asr")

    def num(k: str, conv: Any, unit: str) -> Cell:
        return Cell(text=conv(a(k)), kind="number", main=conv(a(k)), unit=unit,
                    raw={"value": float(a(k)), "unit": unit}, source=src, key=f"asr.{k}")

    lat = ("asr_latency_mean_s", "asr_latency_median_s", "asr_latency_p95_s")
    lat_text = " / ".join(f.sec(a(k)) for k in lat)
    so_eer, so_ci = get(so, "eer", src, "speaker_overall"), get(so, "eer_ci", src, "speaker_overall")
    n_t, n_nt = get(so, "n_target", src, "speaker_overall"), get(so, "n_nontarget", src,
                                                                   "speaker_overall")
    acc = f.pct_cell(a("digit_string_accuracy"), src, "asr.digit_string_accuracy")
    der = f.pct_cell(a("digit_error_rate"), src, "asr.digit_error_rate")
    t2a_rows: list[tuple[Any, str, Cell]] = [
        (rowm("n_utterances"), f.t("ASR utterances", "Wypowiedzi (ASR)"),
         f.count_cell(a("n_utterances"), src, "asr.n_utterances")),
        (rowm("digit_string_accuracy", HB, "digit_accuracy"),
         f.t("Digit-string accuracy (%)", "Poprawność ciągu cyfr (%)"), acc),
        (rowm("digit_error_rate", LB, "digit_error_rate"),
         f.t("Digit error rate (%)", "Stopa błędów cyfr (%)"), der),
        (rowm("asr_latency", LB, "latency"),
         f.t("ASR latency mean / median / p95 (s)", "Opóźnienie ASR: średnia / mediana / p95 (s)"),
         Cell(text=lat_text, kind="number", main=lat_text, unit="",
              raw={"mean": float(a(lat[0])), "median": float(a(lat[1])), "p95": float(a(lat[2])),
                   "unit": "s"}, source=src, key="asr." + ", asr.".join(lat))),
        (rowm("ecapa_latency", LB, "latency"),
         f.t("ECAPA latency mean (s)", "Opóźnienie ECAPA: średnia (s)"),
         num("ecapa_latency_mean_s", f.sec, "")),
        (rowm("audio_mean"), f.t("Mean test audio (s)", "Średnia długość nagrania testowego (s)"),
         num("audio_mean_s", f.sec, "")),
        (rowm("eer", LB, "eer"), f.t("ECAPA EER, all speakers (%)", "EER ECAPA, wszyscy mówcy (%)"),
         f.pct_cell(so_eer, src, "speaker_overall.eer, speaker_overall.eer_ci", so_ci)),
        (rowm("trials"), f.t("Target / non-target trials", "Próby docelowe / niedocelowe"),
         Cell(text=f"{n_t} / {n_nt}", kind="count", main=f"{n_t} / {n_nt}",
              raw={"n_target": n_t, "n_nontarget": n_nt, "unit": ""}, source=src,
              key="speaker_overall.n_target, speaker_overall.n_nontarget")),
    ]
    t2a = _finish(Table(
        key="T2a", section="challenge",
        caption=f.t(
            f"Common Voice SW digit challenge: ASR and short-utterance ECAPA EER ({common}).",
            (f"Wyzwanie cyfrowe na Common Voice SW: ASR i EER ECAPA dla krótkich wypowiedzi "
             f"({common}).")),
        header=[], rows=[], align="lr", sources=list(used),
        ci_method=f.t(f"EER: {lvl} speaker-level bootstrap (enrollment speakers as clusters).",
                      f"EER: bootstrap {lvl} na poziomie mówców (mówcy rejestracji jako klastry)."),
    ), [[f.text_cell(lab), c] for _, lab, c in t2a_rows],
        [col("metric", f.t("Metric", "Miara")), col("value", f.t("Value", "Wartość"))],
        [r for r, _, _ in t2a_rows])

    def tt_get(k: str) -> Any:
        return get(tt, k, src, "threshold_transfer")

    cells, ff_levels, ff_methods = [], set(), set()
    for s in ("dev", "eval"):
        ff = get(m, f"far_frr_{s}", src)
        ff_levels.add(float(get(ff, "ci_level", src, f"far_frr_{s}")))
        ff_methods.add(str(get(ff, "ci_method", src, f"far_frr_{s}")))
        _check_close(float(get(ff, "threshold", src, f"far_frr_{s}")), float(tt_get("threshold")),
                     tol, f"far_frr_{s}.threshold")
        row = [f.text_cell(s), f.count_cell(tt_get(f"n_{s}"), src, f"threshold_transfer.n_{s}")]
        for k in ("far", "frr"):
            w = f"far_frr_{s}.speaker_only.{k}"
            r = get(ff, f"speaker_only.{k}", src, f"far_frr_{s}")
            _check_rate(r, tt_get(f"{s}_{k}"), tol, f"{w} vs threshold_transfer.{s}_{k}")
            row.append(f.rate_cell(r, src, w))
        row.append(f.pct_cell(tt_get(f"{s}_eer"), src, f"threshold_transfer.{s}_eer"))
        cells.append(row)
    if len(ff_levels) != 1 or len(ff_methods) != 1:
        raise ValueError(f"{src}: far_frr_dev/eval differ in CI level or method")
    ff_method = ff_methods.pop()
    ff_ci = f"{f.ci_name(ff_method)}, {_lvl(ff_levels.pop())}"
    thr = f.score(tt_get("threshold"))
    thr_method = tt_get("method")
    t2b = _finish(Table(
        key="T2b", section="challenge",
        caption=f.t(
            (f"Common Voice SW: speaker threshold selected on dev (method {thr_method}, "
             f"threshold {thr}) and applied on the speaker-disjoint eval split; speaker check "
             "only, FAR and FRR as k/n, rate (%) and CI (%)."),
            (f"Common Voice SW: próg weryfikacji mówcy wybrany na zbiorze dev (metoda: "
             f"{_pl(_THR_METHOD_PL, thr_method, 'threshold method') if f.lang == 'pl' else ''}, "
             f"próg {thr}) i zastosowany na rozłącznym względem mówców "
             "zbiorze eval; tylko weryfikacja mówcy, FAR i FRR jako k/n, odsetek (%) i PU (%).")),
        header=[], rows=[], align="lrllr", sources=list(used),
        ci_method=f.t(f"FAR/FRR: {ff_ci} (far_frr_<split>.speaker_only); EER: no CI per split.",
                      (f"FAR/FRR: {ff_ci} (tylko weryfikacja mówcy); EER: bez PU dla "
                       "pojedynczego zbioru.")),
    ), cells,
        [col("split", f.t("Split", "Zbiór")), col("trials", f.t("Trials", "Próby")),
         col("far", "FAR", LB, "far"), col("frr", "FRR", LB, "frr"),
         col("eer", "EER (%)", LB, "eer")],
        [rowm(s) for s in ("dev", "eval")])

    cells, row_meta, sc_levels, sc_methods = [], [], set(), set()
    checks = ("accept_speaker_only", "accept_digits_only", "accept_combined")
    scen_names = ("genuine", "impostor", "wrong_digits", "replay")
    for split in ("dev", "eval"):
        scen = get(m, f"scenarios_{split}", src)
        sc_levels.add(float(get(scen, "ci_level", src, f"scenarios_{split}")))
        sc_methods.add(str(get(scen, "ci_method", src, f"scenarios_{split}")))
        for name in scen_names:
            w = f"scenarios_{split}.{name}"
            sc = get(scen, name, src, f"scenarios_{split}")
            n = get(sc, "n", src, w)
            row = [f.text_cell(f.t(name, _SCENARIO_PL[name])), f.text_cell(split),
                   f.count_cell(n, src, f"{w}.n")]
            for k in checks:
                row.append(f.rate_cell({"k": get(sc, f"{k}_k", src, w), "n": n,
                                        "rate": get(sc, k, src, w), "ci": get(sc, f"{k}_ci", src, w)},
                                       src, f"{w}.{k}"))
            cells.append(row)
            row_meta.append(rowm(f"{split}/{name}", _scenario_dir(name), "accept"))
    if len(sc_levels) != 1 or len(sc_methods) != 1:
        raise ValueError(f"{src}: scenarios_dev/eval differ in CI level or method")
    check_labels = [(k, lab) for k, lab in zip(checks, (
        f.t("Speaker only", "Tylko mówca"), f.t("Digits only", "Tylko cyfry"),
        f.t("Combined", "Łącznie")))]
    t2c = _finish(Table(
        key="T2c", section="challenge",
        caption=f.t(
            ("Common Voice SW attack scenarios: acceptance by speaker check only, digit check "
             "only and the combined decision, at the dev-selected threshold; k/n, rate (%) and "
             "CI (%)."),
            ("Common Voice SW, scenariusze ataku: akceptacja przez samą weryfikację mówcy, samą "
             "kontrolę cyfr i decyzję łączną, przy progu wybranym na zbiorze dev; k/n, odsetek "
             "(%) i PU (%).")),
        header=[], rows=[], align="llrlll", sources=list(used),
        ci_method=f"{f.ci_name(sc_methods.pop())}, {_lvl(sc_levels.pop())}.",
        charts=[chart(f"accept_{split}",
                      f.t(f"Acceptance by scenario, {split} split (%), with CI",
                          f"Akceptacja wg scenariusza, zbiór {split} (%), z PU"),
                      check_labels,
                      [(f.t(n, _SCENARIO_PL[n]), {k: (f"{split}/{n}", k) for k in checks})
                       for n in scen_names])
                for split in ("dev", "eval")],
    ), cells,
        [col("scenario", f.t("Scenario", "Scenariusz")), col("split", f.t("Split", "Zbiór")),
         col("n", "n")] + [col(k, lab, measure="accept") for k, lab in check_labels],
        row_meta,
        {(f"{s}/{n}", k): NE for s in ("dev", "eval") for n, k in _SCENARIO_NEUTRAL})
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
    split_mode, n_speakers = get(m, "split_mode", src), get(m, "n_speakers", src)
    head = f.t(
        (f"split_mode={split_mode}, n_speakers={n_speakers}, "
         f"{n_imp} Common Voice impostor speakers, speaker threshold {thr} transferred from "
         f"{get(m, 'threshold_source', src)}"),
        (f"{_pl(_SPLIT_MODE_PL, split_mode, 'split_mode') if f.lang == 'pl' else ''}, "
         f"liczba mówców: {n_speakers}, {n_imp} mówców podszywających się z Common Voice, próg "
         f"weryfikacji mówcy {thr} przeniesiony z {get(m, 'threshold_source', src)}"))
    ci_m = (f"{f.ci_name(get(sc, 'ci_method', src, 'scenarios'))}, "
            f"{_lvl(float(get(sc, 'ci_level', src, 'scenarios')))}.")

    checks = ("accept_speaker_only", "accept_digits_only", "accept_combined")
    scen_names = ("genuine", "impostor", "wrong_digits", "replay")
    check_labels = list(zip(checks, (f.t("Speaker only", "Tylko mówca"),
                                     f.t("Digits only", "Tylko cyfry"), f.t("Combined", "Łącznie"))))
    cells = []
    for name in scen_names:
        s = get(sc, name, src, "scenarios")
        w = f"scenarios.{name}"
        n = get(s, "n", src, w)
        row = [f.text_cell(f.t(name, _SCENARIO_PL[name])), f.count_cell(n, src, f"{w}.n")]
        for k in checks:
            row.append(f.rate_cell({"k": get(s, f"{k}_k", src, w), "n": n,
                                    "rate": get(s, k, src, w), "ci": get(s, f"{k}_ci", src, w)},
                                   src, f"{w}.{k}"))
        cells.append(row)
    acc = f.pct(get(asr, "digit_string_accuracy", src, "asr"))
    eer = f.pct(get(so, "eer", src, "speaker_overall"))
    n_t = get(so, "n_target", src, "speaker_overall")
    n_nt = get(so, "n_nontarget", src, "speaker_overall")
    t3a = _finish(Table(
        key="T3a", section="challenge",
        caption=f.t(
            (f"Own corpus (spk01), digit challenge, scenarios: accepted k/n, rate (%) and CI "
             f"(%) ({head}). ASR digit-string accuracy {acc}%, ECAPA EER {eer}% "
             f"({n_t} target / {n_nt} non-target)."),
            (f"Korpus własny (spk01), wyzwanie cyfrowe, scenariusze: zaakceptowane k/n, odsetek "
             f"(%) i PU (%) ({head}). Poprawność ciągu cyfr (ASR) {acc}%, EER ECAPA {eer}% "
             f"({n_t} prób docelowych / {n_nt} niedocelowych).")),
        header=[], rows=[], align="lrlll", sources=list(used), ci_method=ci_m,
        notes=[f.t(("One speaker: no population-level claim; the speaker-bootstrap EER CI is "
                    "degenerate (single cluster) and not shown."),
                   ("Jeden mówca: brak wniosków na poziomie populacji; PU EER z bootstrapu po "
                    "mówcach jest zdegenerowany (jeden klaster) i nie jest podany."))],
        charts=[chart("accept", f.t("Acceptance by scenario (%), with CI",
                                    "Akceptacja wg scenariusza (%), z PU"),
                      check_labels,
                      [(f.t(n, _SCENARIO_PL[n]), {k: (n, k) for k in checks})
                       for n in scen_names])],
    ), cells,
        [col("scenario", f.t("Scenario", "Scenariusz")), col("n", "n")]
        + [col(k, lab, measure="accept") for k, lab in check_labels],
        [rowm(n, _scenario_dir(n), "accept") for n in scen_names],
        {pair: NE for pair in _SCENARIO_NEUTRAL})
    cells = []
    for dec in ("speaker_only", "combined"):
        w = f"far_frr.{dec}"
        cells.append([f.text_cell(f.t(dec, _DECISION_PL[dec])),
                      f.rate_cell(get(ff, f"{dec}.far", src, "far_frr"), src, f"{w}.far"),
                      f.rate_cell(get(ff, f"{dec}.frr", src, "far_frr"), src, f"{w}.frr")])
    t3b = _finish(Table(
        key="T3b", section="challenge",
        caption=f.t(
            (f"Own corpus (spk01): FAR and FRR at the transferred threshold "
             f"{f.score(get(ff, 'threshold', src, 'far_frr'))} "
             f"({get(ff, 'definition', src, 'far_frr')}); k/n, rate (%) and CI (%)."),
            (f"Korpus własny (spk01): FAR i FRR przy przeniesionym progu "
             f"{f.score(get(ff, 'threshold', src, 'far_frr'))} (FAR: zaakceptowane próby "
             "podszywania się; FRR: odrzucone próby prawowitego użytkownika); k/n, odsetek (%) "
             "i PU (%).")),
        header=[], rows=[], align="lll", sources=list(used),
        ci_method=(f"{f.ci_name(get(ff, 'ci_method', src, 'far_frr'))}, "
                   f"{_lvl(float(get(ff, 'ci_level', src, 'far_frr')))}."),
    ), cells,
        [col("decision", f.t("Decision", "Decyzja")), col("far", "FAR", LB, "far"),
         col("frr", "FRR", LB, "frr")],
        [rowm(d) for d in ("speaker_only", "combined")])
    return [t3a, t3b]


def _cm_runs(cfg: Mapping[str, Any]) -> tuple[str, str]:
    """(deployable CM run = api.replay.model_path, CM run quoted in PLAN.md)."""
    deployable = str(cfg["api"]["replay"]["model_path"]).rstrip("/")
    if deployable.endswith("metrics.json"):
        deployable = str(Path(deployable).parent)
    return deployable, str(cfg["thesis_tables"]["replay"]["quoted_run"]).rstrip("/")


# --- T4 --------------------------------------------------------------------------------------

def table_replay(cfg: Mapping[str, Any], rd: Reader, f: Fmt) -> Table:
    """T4: replay CM per variant and detector on the configured split, plus rotation.

    Rows of the deployable and the quoted run form group 'primary', all others 'control'.
    """
    rc = cfg["thesis_tables"]["replay"]
    split = rc["split"]
    deployable, quoted = _cm_runs(cfg)
    used: list[str] = []
    cells: list[list[Cell]] = []
    row_meta = []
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
        group = "primary" if run in (deployable, quoted) else "control"
        for det in entry["detectors"]:
            w = f"splits.{split}.detectors.{det}"
            d = get(dets, det, src, f"splits.{split}.detectors")
            ev = get(d, "eval_at_dev_threshold", src, w)
            r = get(rot, det, src, "rotation.per_detector")
            wr = f"rotation.per_detector.{det}"
            row_flags = list(flags) + ([f.t("selected on dev", "wybrany na dev")] if det == selected else [])
            r_mean, r_min, r_max = (get(r, k, src, wr) for k in
                                    ("eval_eer_mean", "eval_eer_min", "eval_eer_max"))
            n_as = get(r, "n_assignments", src, wr)
            rng = f.ci((r_min, r_max))
            rot_cell = Cell(
                text=f"{f.pct(r_mean)} {rng} (n={n_as})", kind="number", main=f.pct(r_mean),
                unit="%", sub=f"n={n_as}", interval=rng, interval_kind="range",
                raw={"value": 100.0 * float(r_mean), "min": 100.0 * float(r_min),
                     "max": 100.0 * float(r_max), "n_assignments": n_as, "unit": "%"},
                source=src, key=f"{wr}.eval_eer_mean, eval_eer_min, eval_eer_max")
            row_meta.append(rowm(f"{entry['label']}/{det}", group=group))
            cells.append([
                f.text_cell(_entry_label(entry, f)),
                f.text_cell(f.t(det, _DETECTOR_PL.get(det, det))),
                f.pct_cell(get(d, "eval_eer", src, w), src, f"{w}.eval_eer"),
                f.rate_cell(get(ev, "apcer", src, f"{w}.eval_at_dev_threshold"), src,
                            f"{w}.eval_at_dev_threshold.apcer"),
                f.rate_cell(get(ev, "bpcer", src, f"{w}.eval_at_dev_threshold"), src,
                            f"{w}.eval_at_dev_threshold.bpcer"),
                rot_cell,
                f.text_cell(", ".join(row_flags) or DASH),
            ])
    level = _run_ci_levels(rd, [str(e["run"]).rstrip("/") for e in rc["runs"]], used)
    split_txt = split if f.lang == "en" else _pl(_REPLAY_SPLIT_PL, split, "replay split")
    t = Table(
        key="T4", section="replay",
        caption=f.t(
            (f"Replay countermeasure on the own corpus (spk01), {split} split: eval EER (%), "
             "APCER and BPCER at the dev EER threshold (k/n, rate % and CI %), and eval EER "
             "over the rotation of (dev session, dev device set) assignments: mean [min, max] "
             "(%)."),
            (f"Detektor odtworzeń (CM) na korpusie własnym (spk01), podział: {split_txt}; EER "
             "na eval (%), APCER i BPCER przy progu EER z dev (k/n, odsetek % i PU %) oraz EER "
             "na eval w rotacji przypisań (sesja dev, zestaw urządzeń dev): średnia [min; max] "
             "(%).")),
        header=[], rows=[], align="llrllll", sources=used,
        ci_method=f.t(
            f"APCER/BPCER: exact {level} Clopper-Pearson; eval EER and rotation: no CI stored.",
            (f"APCER/BPCER: dokładny przedział Cloppera-Pearsona {level}; EER eval i rotacja: "
             "bez PU.")),
        notes=[f.t(terms, ("ISO/IEC 30107-3: APCER = odsetek odtworzeń (prezentacji ataku) "
                           "przyjętych jako autentyczne, BPCER = odsetek autentycznych "
                           "prezentacji odrzuconych; PU: dokładne Cloppera-Pearsona.")),
               f.t("Variants with an aligned crop need the source clip and are offline only.",
                   ("Warianty z wyrównanym wycinkiem wymagają nagrania źródłowego i działają "
                    "tylko offline."))],
    )
    return _finish(t, cells, [
        col("variant", f.t("Variant", "Wariant")), col("detector", f.t("Detector", "Detektor")),
        col("eval_eer", f.t("Eval EER (%)", "EER eval (%)"), LB, "eer"),
        col("apcer", "APCER", LB, "apcer"), col("bpcer", "BPCER", LB, "bpcer"),
        col("rotation_eer", f.t("Rotation EER (%)", "EER w rotacji (%)"), LB, "eer"),
        col("flags", f.t("Flags", "Oznaczenia"))], row_meta)


# --- T5 --------------------------------------------------------------------------------------

def table_system(cfg: Mapping[str, Any], rd: Reader, f: Fmt) -> Table:
    """T5: system-level acceptance with the CM off and on, per CM variant."""
    sc_cfg = cfg["thesis_tables"]["system"]
    by = sc_cfg["replay_by"]
    used: list[str] = []
    cells: list[list[Cell]] = []
    row_meta = []
    overrides: dict[tuple[str, str], str] = {}
    method = ""
    scen_names = ("genuine", "impostor", "replay")
    variants: list[tuple[str, str]] = []   # (label id, label shown)
    for entry in sc_cfg["runs"]:
        src = f"{entry['run']}/metrics.json"
        m = rd.json(src, used)
        method = str(get(m, "rate_ci", src))
        sc = get(m, "scenarios", src)
        deployable, quoted = _cm_runs(cfg)
        replay_run = str(get(m, "replay_run", src)).rstrip("/")
        det = str(get(m, "cm_detector", src))
        tags = [f.t(det, _DETECTOR_PL.get(det, det))]
        tags += [f.t("deployable", "wdrożony")] if replay_run == deployable else []
        tags += [f.t("quoted", "cytowany")] if replay_run == quoted else []
        cm = f"{_entry_label(entry, f)} ({', '.join(tags)})"
        lab = str(entry["label"])
        variants.append((lab, cm))
        for name in scen_names:
            s = get(sc, name, src, "scenarios")
            w = f"scenarios.{name}"
            rid = f"{lab}/{name}"
            row_meta.append(rowm(rid, _scenario_dir(name), "accept"))
            cells.append([f.text_cell(cm), f.text_cell(f.t(name, _SCENARIO_PL[name])),
                          f.count_cell(get(s, "n", src, w), src, f"{w}.n"),
                          f.rate_cell(get(s, "accept_cm_off", src, w), src, f"{w}.accept_cm_off"),
                          f.rate_cell(get(s, "accept_cm_on", src, w), src, f"{w}.accept_cm_on"),
                          f.rate_cell(get(s, "accept_cm_only", src, w), src,
                                      f"{w}.accept_cm_only")])
            if name == "impostor":  # Common Voice bona fide speech: the CM should accept it
                overrides[(rid, "cm_only")] = HB
        groups = get(sc, f"replay.by.{by}", src, "scenarios")
        by_pl, unit_pl = _REPLAY_BY_PL.get(by, (by, ""))
        for val in sorted(groups, key=lambda v: (len(v), v)):
            g = groups[val]
            w = f"scenarios.replay.by.{by}.{val}"
            off = get(g, "accept_cm_off", src, w)
            row_meta.append(rowm(f"{lab}/replay/{by}={val}", LB, "accept"))
            cells.append([f.text_cell(cm),
                          f.text_cell(f.t(f"replay, {by} {val}",
                                          f"{_SCENARIO_PL['replay']}, {by_pl} {val}{unit_pl}")),
                          f.count_cell(get(off, "n", src, f"{w}.accept_cm_off"), src,
                                       f"{w}.accept_cm_off.n"),
                          f.rate_cell(off, src, f"{w}.accept_cm_off"),
                          f.rate_cell(get(g, "accept_cm_on", src, w), src, f"{w}.accept_cm_on"),
                          f.text_cell(DASH)])
    level = _run_ci_levels(rd, [e["run"] for e in sc_cfg["runs"]], used)
    columns = [col("cm", "CM"), col("scenario", f.t("Scenario", "Scenariusz")), col("n", "n"),
               col("cm_off", f.t("CM off", "CM wył."), measure="accept"),
               col("cm_on", f.t("CM on", "CM wł."), measure="accept"),
               col("cm_only", f.t("CM only", "Tylko CM"), measure="accept")]
    t = _finish(Table(
        key="T5", section="replay",
        caption=f.t(
            ("System-level acceptance on the own corpus (spk01, eval fold): genuine, "
             "Common Voice zero-effort impostor and replay (challenge = source digits), "
             f"CM off {ARROW} on, and accepted by the CM alone; replay also by {by}. "
             "k/n, rate (%) and CI (%)."),
            ("Akceptacja na poziomie systemu, korpus własny (spk01, część eval): prawowity "
             "użytkownik, podszywanie się bez wysiłku (mówcy z Common Voice) i odtworzenie "
             "nagrania (wyzwanie = cyfry nagrania źródłowego), CM wył. "
             f"{ARROW} wł. oraz akceptacja przez sam CM; odtworzenia także wg kryterium: "
             f"{_REPLAY_BY_PL.get(by, (by, ''))[0]}. k/n, odsetek (%) i PU (%).")),
        header=[], rows=[], align="llrlll", sources=used,
        ci_method=f"{f.ci_name(method)}, {level}.",
        notes=[f.t("'CM only' on impostor rows = Common Voice bona fide strings accepted by the CM.",
                   ("'Tylko CM' w wierszach podszywania się = autentyczne nagrania Common Voice "
                    "zaakceptowane przez CM.")),
               f.t(("deployable = CM served by the API (api.replay.model_path); quoted = CM variant "
                    "quoted in PLAN.md."),
                   ("wdrożony = CM używany przez API (api.replay.model_path); cytowany = wariant CM "
                    "cytowany w PLAN.md."))],
    ), cells, columns, row_meta, overrides)
    t.charts = [_system_chart(t, f, variants, scen_names)]
    return t


def _system_chart(t: Table, f: Fmt, variants: Sequence[tuple[str, str]],
                  scen_names: Sequence[str]) -> dict[str, Any]:
    """T5 chart: CM off (one series if identical in every variant run) and CM on per variant."""
    by_id = {meta["id"]: row for meta, row in zip(t.row_meta, t.cells)}
    ci = [c["id"] for c in t.columns]
    i_off = ci.index("cm_off")

    def kn(rid: str) -> tuple[Any, Any]:
        raw = by_id[rid][i_off].raw or {}
        return raw.get("k"), raw.get("n")

    same_off = all(len({kn(f"{lab}/{n}") for lab, _ in variants}) == 1 for n in scen_names)
    series: list[tuple[str, str]] = []
    if same_off:
        series.append(("cm_off", f.t("CM off", "CM wył.")))
    else:
        series += [(f"{lab}:cm_off", f"{f.t('CM off', 'CM wył.')}: {cm}") for lab, cm in variants]
    series += [(f"{lab}:cm_on", f"{f.t('CM on', 'CM wł.')}: {cm}") for lab, cm in variants]
    cats = []
    for n in scen_names:
        refs: dict[str, tuple[str, str]] = {}
        if same_off:
            refs["cm_off"] = (f"{variants[0][0]}/{n}", "cm_off")
        else:
            refs.update({f"{lab}:cm_off": (f"{lab}/{n}", "cm_off") for lab, _ in variants})
        refs.update({f"{lab}:cm_on": (f"{lab}/{n}", "cm_on") for lab, _ in variants})
        cats.append((f.t(n, _SCENARIO_PL[n]), refs))
    return chart("cm_off_on", f.t("Acceptance with the CM off and on (%), with CI",
                                  "Akceptacja z CM wyłączonym i włączonym (%), z PU"),
                 series, cats)


# --- T6 --------------------------------------------------------------------------------------

def _block_pl(name: str) -> str:
    """Polish label of a live-test block or scenario ('replay_B' -> 'Odtworzenie B')."""
    if name in _SCENARIO_PL:
        return _SCENARIO_PL[name]
    head, _, suffix = name.rpartition("_")
    if head in _SCENARIO_PL and suffix:
        return f"{_SCENARIO_PL[head]} {suffix}"
    raise ValueError(f"no Polish label for live block '{name}'")


def _block_scenario(name: str) -> str:
    return name if name in _SCENARIO_PL else name.rpartition("_")[0]


def table_live(cfg: Mapping[str, Any], rd: Reader, f: Fmt) -> Table:
    """T6: live acceptance tests per scenario (test 1) or per operator-logged block."""
    used: list[str] = []
    cells: list[list[Cell]] = []
    row_meta = []
    overrides: dict[tuple[str, str], str] = {}
    levels: set[float] = set()
    chart_rows: list[tuple[str, str]] = []   # (row id, category label) of rows with rates
    for entry in cfg["thesis_tables"]["live"]:
        src = entry["stats"]
        s = rd.json(src, used)
        label = _entry_label(entry, f)
        if entry["blocks"] is None:
            cm_on = "replay_cm" in s and bool(get(s, "replay_cm.enabled", src))
            if cm_on:
                raise ValueError(f"{src}: CM enabled but no blocks configured")
            for i, sc in enumerate(get(s, "scenarios", src)):
                n = sc.get("n_attempts")
                if n is None or "n_accepted" not in sc or "scenario" not in sc:
                    raise MissingResultError(f"{src}: scenario entry missing keys: {sc}")
                if n == 0:
                    continue
                name = sc["scenario"]
                kn = f"{sc['n_accepted']}/{n}"
                kn_cells = [Cell(text=kn, kind="kn", main=kn, raw={"k": sc["n_accepted"], "n": n},
                                 source=src, key=f"scenarios[{i}].n_accepted, n_attempts")
                            for _ in range(2)]
                row_meta.append(rowm(f"{entry['label']}/{name}", _scenario_dir(name), "accept"))
                cells.append([f.text_cell(label), f.text_cell(f.t(name, _block_pl(name))),
                              f.text_cell(DASH), f.count_cell(n, src, f"scenarios[{i}].n_attempts"),
                              kn_cells[0], f.text_cell(f.t("CM off", "CM wył.")), kn_cells[1]])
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
            scen = _block_scenario(name)
            rid = f"{entry['label']}/{name}"
            row_meta.append(rowm(rid, _scenario_dir(scen), "accept"))
            if scen == "wrong_digits":  # live bona fide speech: the CM should accept it
                overrides[(rid, "cm_accepted")] = HB
            block_label = f.t(name, _block_pl(name))
            chart_rows.append((rid, f"{block_label} ({label})"))
            cells.append([f.text_cell(label), f.text_cell(block_label), f.text_cell(ids),
                          f.count_cell(get(b, "n_attempts", src, w), src, f"{w}.n_attempts"),
                          f.rate_cell(get(b, "accepted", src, w), src, f"{w}.accepted"),
                          f.rate_cell(get(b, "cm_accepted", src, w), src, f"{w}.cm_accepted"),
                          f.rate_cell(get(b, "would_pass_without_cm", src, w), src,
                                      f"{w}.would_pass_without_cm")])
    if len(levels) != 1:
        raise ValueError(f"live stats differ in rate_ci_level: {sorted(levels)}")
    lvl = _lvl(levels.pop())
    series = [("accepted", f.t("Accepted", "Zaakceptowane")),
              ("cm_accepted", f.t("CM accepted", "Zaakceptowane przez CM")),
              ("would_pass_without_cm", f.t("Would pass w/o CM", "Przeszłyby bez CM"))]
    t = Table(
        key="T6", section="live",
        caption=f.t(
            ("Live acceptance tests of the API prototype (spk01, operator-labelled): accepted, "
             "accepted by the CM and would pass without the CM (digits and speaker OK). "
             "Test 1 ran with the CM disabled (per-scenario counts only); test 2 per "
             "operator-logged attempt-id block, the excl variants leave out one invalid "
             "replay B attempt."),
            ("Testy akceptacyjne prototypu API na żywo (spk01, etykiety operatora): "
             "zaakceptowane, zaakceptowane przez CM oraz przechodzące bez CM (cyfry i mówca "
             "poprawne). Test 1 z wyłączonym CM (tylko liczności na scenariusz); test 2 wg "
             "bloków identyfikatorów prób z dziennika operatora, warianty „bez” pomijają jedną "
             "nieważną próbę odtworzenia B.")),
        header=[], rows=[], align="lllrlll", sources=used,
        ci_method=f.t(
            (f"test 2: exact {lvl} Clopper-Pearson (stats.json rate_ci_level); test 1: counts "
             "only, no CI stored."),
            (f"test 2: dokładny przedział Cloppera-Pearsona {lvl} (poziom zapisany w stats.json); "
             "test 1: tylko liczności, bez PU.")),
        notes=[f.t("Acceptance test, not a replacement for the offline evaluation.",
                   "Test akceptacyjny, nie zastępuje ewaluacji offline.")],
        charts=[chart("accept_by_block", f.t("Acceptance by block (%), with CI",
                                             "Akceptacja wg bloku (%), z PU"),
                      series, [(lab, {s: (rid, s) for s, _ in series}) for rid, lab in chart_rows])],
    )
    columns = [col("test", f.t("Test", "Test")),
               col("block", f.t("Scenario / block", "Scenariusz / blok")),
               col("ids", f.t("Attempt ids", "Id prób")), col("n", "n")] + [
        col(s, lab, measure="accept") for s, lab in series]
    return _finish(t, cells, columns, row_meta, overrides)


# --- admin page metadata: sections, glossary, highlights -------------------------------------

def build_glossary(f: Fmt) -> list[dict[str, str]]:
    """Measure definitions (no numbers, no findings) for the page's glossary and highlights."""
    g = [
        ("eer", "EER", "EER",
         "Equal error rate: the error rate at the threshold where FAR equals FRR. Lower is better.",
         "Równy poziom błędów: odsetek błędów przy progu, przy którym FAR = FRR. Niżej = lepiej."),
        ("far", "FAR", "FAR",
         ("False acceptance rate: share of attempts by unauthorised speakers that the system "
          "accepted. Lower is better."),
         ("Odsetek fałszywych akceptacji: część prób osób nieuprawnionych, które system przyjął. "
          "Niżej = lepiej.")),
        ("frr", "FRR", "FRR",
         ("False rejection rate: share of genuine-user attempts that the system rejected. "
          "Lower is better."),
         ("Odsetek fałszywych odrzuceń: część prób prawowitego użytkownika, które system "
          "odrzucił. Niżej = lepiej.")),
        ("apcer", "APCER", "APCER",
         ("Attack presentation classification error rate (ISO/IEC 30107-3): share of replayed "
          "recordings classified as live speech. Lower is better."),
         ("Odsetek prezentacji ataku (odtworzeń) uznanych za mowę na żywo (ISO/IEC 30107-3). "
          "Niżej = lepiej.")),
        ("bpcer", "BPCER", "BPCER",
         ("Bona fide presentation classification error rate (ISO/IEC 30107-3): share of live "
          "recordings classified as attacks. Lower is better."),
         ("Odsetek autentycznych nagrań na żywo uznanych za atak (ISO/IEC 30107-3). "
          "Niżej = lepiej.")),
        ("min_dcf", "minDCF", "minDCF",
         ("Minimum normalised detection cost: weighted cost of misses and false alarms at the "
          "best threshold, for the stated target prior and costs; 0 means no errors. "
          "Lower is better."),
         ("Minimalny znormalizowany koszt detekcji: ważony koszt pominięć i fałszywych alarmów "
          "przy najlepszym progu, dla podanego prawdopodobieństwa a priori i kosztów; 0 oznacza "
          "brak błędów. Niżej = lepiej.")),
        ("ci", "CI", "PU",
         ("Confidence interval (level given under each table): the range of true values "
          "compatible with the observed k/n; fewer trials give a wider interval."),
         ("Przedział ufności (poziom podany pod każdą tabelą): zakres prawdziwych wartości "
          "zgodnych z zaobserwowanym k/n; mniej prób daje szerszy przedział.")),
        ("accept", "Acceptance", "Akceptacja",
         ("Share of attempts that the system accepted (k of n). Higher is better for the genuine "
          "user, lower for attacks."),
         ("Odsetek prób przyjętych przez system (k z n). Dla prawowitego użytkownika wyżej = "
          "lepiej, dla ataków niżej = lepiej.")),
        ("cm", "CM", "CM",
         ("Countermeasure: the replay detector that classifies a recording as live speech or "
          "a replay."),
         "Detektor odtworzeń: klasyfikuje nagranie jako mowę na żywo albo odtworzenie."),
    ]
    return [{"id": i, "term": f.t(te, tp), "definition": f.t(de, dp)} for i, te, tp, de, dp in g]


def build_sections(f: Fmt, tables: Sequence[Table]) -> list[dict[str, Any]]:
    """Page sections: a question, a one-line scope, how to read (definitions), its tables."""
    defs = {g["id"]: f"{g['term']}: {g['definition']}" for g in build_glossary(f)}
    secs = [
        ("sv", f.t("Does the system recognise the speaker?", "Czy system rozpoznaje mówcę?"),
         f.t("Speaker verification on the public VoxCeleb1-O set: GMM-UBM baseline and "
             "ECAPA-TDNN.",
             "Weryfikacja mówcy na publicznym zbiorze VoxCeleb1-O: model bazowy GMM-UBM i sieć "
             "ECAPA-TDNN."),
         ["eer", "min_dcf", "ci"], []),
        ("challenge", f.t("Does the digit challenge work?", "Czy wyzwanie cyfrowe działa?"),
         f.t("A random digit string recognised by ASR (Whisper), combined with speaker "
             "verification: Common Voice (T2) and the own corpus (T3).",
             "Losowy ciąg cyfr rozpoznawany przez ASR (Whisper) łączony z weryfikacją mówcy: "
             "Common Voice (T2) i korpus własny (T3)."),
         ["accept", "far", "frr", "eer", "ci"],
         [f.t("A cell without colour: that check is not meant to stop this scenario (e.g. the "
              "speaker check against a replay of the genuine user's voice).",
              "Pole bez koloru: ta kontrola nie służy do zatrzymania danego scenariusza (np. "
              "weryfikacja mówcy wobec odtworzenia głosu prawowitego użytkownika).")]),
        ("replay", f.t("Does it detect replays?", "Czy wykrywa odtworzenia?"),
         f.t("The replay detector (CM) on the own corpus (T4) and the whole system's decision "
             "with and without the CM (T5).",
             "Detektor odtworzeń (CM) na korpusie własnym (T4) i decyzja całego systemu z CM "
             "i bez niego (T5)."),
         ["cm", "apcer", "bpcer", "eer", "accept", "ci"],
         [f.t("T4 main rows: the variant deployed in the API and the variant quoted in PLAN.md; "
              "control rows test confounds (filter, speech crop, c0).",
              "Wiersze główne T4: wariant wdrożony w API i wariant cytowany w PLAN.md; wiersze "
              "kontrolne sprawdzają czynniki zakłócające (filtr, wycinek mowy, c0).")]),
        ("live", f.t("How did it work live?", "Jak działał na żywo?"),
         f.t("Live attempts with the API prototype, scenario labels set by the operator.",
             "Próby na żywo z prototypem API, etykiety scenariuszy nadane przez operatora."),
         ["accept", "cm", "ci"],
         [f.t("Test 1 ran without the CM: counts k/n only, no CI.",
              "Test 1 bez CM: tylko liczności k/n, bez PU.")]),
    ]
    by_section: dict[str, list[str]] = {}
    for t in tables:
        by_section.setdefault(t.section, []).append(t.key)
    ids = [s[0] for s in secs]
    if set(by_section) != set(ids):
        raise ValueError(f"table sections {sorted(by_section)} do not match {ids}")
    return [{"id": sid, "title": title, "intro": intro, "tables": by_section[sid],
             "measures": measures, "how_to_read": [defs[m] for m in measures] + extra}
            for sid, title, intro, measures, extra in secs]


def build_highlights(cfg: Mapping[str, Any], tables: Sequence[Table], lang: str
                     ) -> list[dict[str, Any]]:
    """Highlight cards from thesis_tables.highlights (table/row/column refs, never numbers).

    Each card carries the referenced cell (value, raw values, direction), its label in `lang`,
    the measure and the exact source file and key. An unknown reference fails loudly.
    """
    by_key = {t.key: t for t in tables}
    out = []
    for h in cfg["thesis_tables"]["highlights"]:
        t = by_key.get(h["table"])
        if t is None:
            raise ValueError(f"highlight: no table {h['table']}")
        rows, cols = [m["id"] for m in t.row_meta], [c["id"] for c in t.columns]
        if h["row"] not in rows or h["col"] not in cols:
            raise ValueError(f"highlight: {h['table']} has no cell ({h['row']}, {h['col']})")
        cell = t.cells[rows.index(h["row"])][cols.index(h["col"])]
        if cell.kind not in VALUE_KINDS:
            raise ValueError(f"highlight: {h['table']} ({h['row']}, {h['col']}) is not a value")
        if lang not in h["label"]:
            raise ValueError(f"highlight {h['table']}/{h['row']}/{h['col']}: no '{lang}' label")
        out.append({"id": f"{t.key}/{h['row']}/{h['col']}", "label": h["label"][lang],
                    "table": t.key, "row": h["row"], "col": h["col"], "measure": cell.measure,
                    "cell": asdict(cell), "source": cell.source, "key": cell.key})
    return out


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
                info: Mapping[str, Any], cfg: Mapping[str, Any]) -> str:
    """Formatted and raw cells, captions, sources, CI methods, notes, page sections, glossary
    and highlights, in English and in `lang`; no number recomputed."""
    tcfg = cfg["thesis_tables"]
    f_en, f_lang = Fmt(tcfg), Fmt(tcfg, lang)
    doc = {**info, "schema_version": JSON_SCHEMA_VERSION, "default_language": lang,
           "tables": {"en": [asdict(t) for t in tables_en],
                      lang: [asdict(t) for t in tables_lang]},
           "sections": {"en": build_sections(f_en, tables_en),
                        lang: build_sections(f_lang, tables_lang)},
           "glossary": {"en": build_glossary(f_en), lang: build_glossary(f_lang)},
           "highlights": {"en": build_highlights(cfg, tables_en, "en"),
                          lang: build_highlights(cfg, tables_lang, lang)}}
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
                    {k: info[k] for k in ("experiment", "git_commit", "git_dirty")}, cfg),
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
