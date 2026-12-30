"""Verification table of the requirements in docs/REQUIREMENTS.md: method, result, verdict, source.

    python -m src.eval.requirements_table --series multi1 --run-id multi1_requirements \
        --analysis results/series_analysis/multi1_main

WF rows run the tests named in the document. WN rows take the stored result of the series analysis;
without --analysis, or with a withheld result, they stay "not assessed" / "withheld". No limit or
verdict is computed here. Writes requirements.md, requirements.docx and metrics.json.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from src.config import DEFAULT_CONFIG_PATH
from src.eval.series_report import (
    VERDICT_PL,
    WITHHELD_PL,
    Table,
    pct,
    render_docx,
    render_md,
)
from src.repro import REPO_ROOT, git_commit_hash, make_run_dir

DOCUMENT = REPO_ROOT / "docs" / "REQUIREMENTS.md"
ROW = re.compile(r"^\| (W[FN]-\d+) \| ([^|]+) \| ([^|]+) \|$")   # exactly three columns
TEST = re.compile(r"`(test_\w+)`")


def read_requirements(text: str) -> list[dict[str, str]]:
    """Rows of the two requirement tables: id, text, third column (tests, or the limit)."""
    rows = [{"key": m[1], "text": m[2], "check": m[3]}
            for line in text.splitlines() if (m := ROW.match(line))]
    keys = [r["key"] for r in rows]
    if not rows or len(set(keys)) != len(keys):
        raise ValueError("requirement tables not found or an id is repeated")
    return rows


def run_tests(names: Iterable[str]) -> dict[str, str]:
    """Outcome of each named test: passed, failed, skipped or missing (parametrized: the worst)."""
    names = sorted(set(names))
    with tempfile.TemporaryDirectory() as tmp:
        xml = Path(tmp) / "junit.xml"
        subprocess.run([sys.executable, "-m", "pytest", "-q", "-k", " or ".join(names),
                        f"--junitxml={xml}"], cwd=REPO_ROOT, capture_output=True, check=False)
        cases = ET.parse(xml).getroot().iter("testcase") if xml.is_file() else ()
        found: dict[str, list[str]] = {n: [] for n in names}
        for c in cases:
            base = c.get("name", "").split("[")[0]
            if base in found:
                bad = c.find("failure") is not None or c.find("error") is not None
                found[base].append("failed" if bad else
                                   "skipped" if c.find("skipped") is not None else "passed")
    order = ("failed", "skipped", "passed")
    return {n: min(v, key=order.index) if v else "missing" for n, v in found.items()}


def functional_row(r: Mapping[str, str], outcomes: Mapping[str, str],
                   analysis: Mapping[str, Any] | None, source: str) -> list[str]:
    """Met only if every named test ran and passed; a live block is quoted, not judged."""
    tests = TEST.findall(r["check"])
    res = [outcomes[t] for t in tests]
    n_ok = res.count("passed")
    verdict = "met" if tests and n_ok == len(tests) else (
        "not_met" if "failed" in res else "not_assessed")
    result, src = f"testy: {n_ok}/{len(tests)}", "tests/"
    if "wrong_digits" in r["check"]:
        b = (analysis or {}).get("main", {}).get("wrong_digits_accepted", {})
        if b.get("n"):
            result += f"; na żywo przyjęte {b['k']}/{b['n']}"
            src += f", {source}"
        else:
            result += "; na żywo: brak wyniku"
    return [r["key"], r["text"], "testy automatyczne: " + ", ".join(tests), result,
            VERDICT_PL[verdict], src]


def quantitative_row(r: Mapping[str, str], limits: Mapping[str, Any],
                     analysis: Mapping[str, Any] | None, source: str) -> list[str]:
    """Verdict and numbers exactly as stored by the analysis."""
    c = (analysis or {}).get("criteria", {}).get(r["key"])
    if r["key"] not in limits:
        raise ValueError(f"{r['key']} has no limit in config.yaml")
    how = f"seria nagrań, kryterium {r['check'].replace('<=', '≤')}"
    if c is None:
        return [r["key"], r["text"], how, "brak wyniku", VERDICT_PL["not_assessed"], "–"]
    if c.get("published") is False:
        return [r["key"], r["text"], how, WITHHELD_PL, "–", source]
    text = "brak prób" if not c["n"] else f"{c['k']}/{c['n']} = {pct(c['rate'])}" + (
        f", górna granica {pct(c['upper'])}" if c["upper"] is not None else "")
    if c["measure"] == "slow_attempts" and c["n"]:               # p95 is judged by this share
        text = f"próby dłuższe niż limit: {text}"
    return [r["key"], r["text"], how, text, VERDICT_PL[c["verdict"]], source]


def build(cfg: Mapping[str, Any], text: str, outcomes: Mapping[str, str],
          analysis: Mapping[str, Any] | None, source: str) -> list[Table]:
    header = ["ID", "Wymaganie", "Sposób sprawdzenia", "Wynik", "Ocena", "Źródło"]
    rows = read_requirements(text)
    wf = [functional_row(r, outcomes, analysis, source) for r in rows if r["key"].startswith("WF")]
    wn = [quantitative_row(r, cfg["criteria"]["limits"], analysis, source) for r in rows
          if r["key"].startswith("WN")]
    every = tuple(range(len(header)))
    longest = max((len(t) + 1 for r in rows for t in TEST.findall(r["check"])), default=0)
    return [Table("Weryfikacja wymagań funkcjonalnych", header, wf,
                  ["Spełnione: wszystkie wskazane testy przeszły."], every,
                  {0: 7, 2: longest, 5: 12}),   # ids, names of tests and files are not broken
            Table("Weryfikacja wymagań niefunkcjonalnych", header, wn,
                  ["Nowi mówcy, z wykluczeniami. Zasady oceny: `docs/ANALYSIS_PLAN.md`, punkty 5 i 6."],
                  every)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--series", required=True)
    ap.add_argument("--run-id", required=True, help="starts with '<series>_'")
    ap.add_argument("--analysis", type=Path, default=None, help="run directory of the analysis")
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="e.g. a rehearsal config")
    args = ap.parse_args(argv)
    from src.eval.series_analysis import (
        KIND,
        finish,
        load_series,
        public_config,
        to_json,
    )

    try:
        cfg = load_series(args.config, args.series, args.run_id)
        analysis = None
        if args.analysis is not None:
            analysis = json.loads((args.analysis / "metrics.json").read_text(encoding="utf-8"))
            if analysis.get("kind") != KIND or analysis.get("series") != args.series:
                raise ValueError(f"{args.analysis} is not an analysis of {args.series}")
        source = f"{args.analysis.name}/metrics.json" if args.analysis else ""
        text = DOCUMENT.read_text(encoding="utf-8")
        named = [t for r in read_requirements(text) for t in TEST.findall(r["check"])]
        outcomes = run_tests(named)
        tables = build(cfg, text, outcomes, analysis, source)
        pcfg = public_config(cfg, args.config)
        out = make_run_dir(pcfg, cfg["series_analysis"]["results_experiment"], args.run_id)
    except (ValueError, FileExistsError, FileNotFoundError) as e:
        print(f"requirements_table: {e}")
        return 2

    def write() -> None:
        md = render_md("Weryfikacja wymagań", [f"Testy na wersji {git_commit_hash()[:12]}."], tables)
        (out / "requirements.md").write_text(md, encoding="utf-8")
        render_docx(tables, out / "requirements.docx", cfg["series_analysis"]["docx"])
        (out / "metrics.json").write_text(to_json({
            "kind": "requirements_verification", "series": args.series, "analysis": source or None,
            "tests": outcomes,
            "rows": [dict(zip(("requirement", "text", "method", "result", "verdict", "source"), r))
                     for t in tables for r in t.rows]}), encoding="utf-8")

    finish(out, cfg, write)
    print((out / "requirements.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
