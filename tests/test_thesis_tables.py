"""Thesis table generator on a tiny synthetic results tree: formatting and missing-key failure."""

from __future__ import annotations

import copy
import csv
import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from src.eval.thesis_tables import (
    Fmt,
    MissingResultError,
    build_tables,
    render_md,
    render_tex,
    tex_escape,
    write_tables,
)

TT = {
    "pct_decimals": 2, "dcf_decimals": 4, "score_decimals": 3, "latency_decimals": 2,
    "decimal_separator": ".", "sd_ddof": 1, "consistency_tol": 1e-9, "language": "pl",
    "decimal_separator_by_language": {"en": ".", "pl": ","},
    "docx": {"font_pt": 9, "note_font_pt": 7.5, "table_style": "Table Grid"},
    "sv": {"gmm_runs": ["results/gmm/s1", "results/gmm/s2"], "ecapa_run": "results/ecapa/e",
           "report_dir": "results/eval/rep"},
    "challenge_cv_run": "results/challenge/cv",
    "challenge_own_run": "results/challenge/own",
    "replay": {"split": "unseen_device", "quoted_run": "results/replay/q",
               "runs": [{"label": "primary", "label_pl": "podstawowy", "run": "results/replay/p",
                         "detectors": ["gmm"]},
                        {"label": "quoted", "label_pl": "cytowany", "run": "results/replay/q",
                         "detectors": ["gmm"]},
                        {"label": "ctrl", "label_pl": "kontrolny", "run": "results/replay/c",
                         "detectors": ["gmm"]}]},
    "system": {"replay_by": "distance",
               "runs": [{"label": "dep", "label_pl": "wdrożony", "run": "results/system/s"}]},
    "live": [{"label": "t1", "label_pl": "test 1", "stats": "results/live/t1/stats.json",
              "blocks": None},
             {"label": "t2", "label_pl": "test 2", "stats": "results/live/t2/stats.json",
              "blocks": ["wrong_digits", "replay_B"]}],
    "highlights": [
        {"table": "T1", "row": "ecapa-tdnn", "col": "eer", "label": {"en": "EER", "pl": "EER"}},
        {"table": "T3a", "row": "genuine", "col": "accept_combined",
         "label": {"en": "Genuine accepted", "pl": "Akceptacja prawowitego użytkownika"}},
        {"table": "T6", "row": "t2/replay_B", "col": "accepted",
         "label": {"en": "Live replay B accepted", "pl": "Akceptacja odtworzeń B na żywo"}}],
}


def _rate(k: int, n: int) -> dict[str, Any]:
    return {"k": k, "n": n, "rate": k / n, "ci": [0.0, 0.5]}


def _write(root: Path, rel: str, obj: Any) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if rel.endswith(".json"):
        path.write_text(json.dumps(obj), encoding="utf-8")
    elif rel.endswith(".yaml"):
        path.write_text(yaml.safe_dump(obj), encoding="utf-8")
    else:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(obj[0]))
            w.writeheader()
            w.writerows(obj)


def _scen_flat(n: int, k: int) -> dict[str, Any]:
    d: dict[str, Any] = {"n": n}
    for name in ("accept_speaker_only", "accept_digits_only", "accept_combined"):
        d.update({name: k / n, f"{name}_k": k, f"{name}_ci": [0.0, 0.5]})
    return d


def _replay_metrics() -> dict[str, Any]:
    det = {"eval_eer": 0.0125, "eval_at_dev_threshold": {"apcer": _rate(1, 8), "bpcer": _rate(0, 4)}}
    rot = {"n_assignments": 2, "eval_eer_mean": 0.01, "eval_eer_min": 0.0, "eval_eer_max": 0.02}
    return {"terms": "ISO terms", "selected_detector": {"detector": "gmm"},
            "splits": {"unseen_device": {"detectors": {"gmm": det}}},
            "rotation": {"per_detector": {"gmm": rot}}}


@pytest.fixture
def tree(tmp_path: Path) -> tuple[dict[str, Any], Path]:
    root = tmp_path
    for run, eer in (("results/gmm/s1", 0.10), ("results/gmm/s2", 0.12), ("results/ecapa/e", 0.01)):
        _write(root, f"{run}/metrics.json", {"eer": eer, "n_trials": 100})
    rep = "results/eval/rep"
    _write(root, f"{rep}/sv_runs.csv", [
        {"system": "GMM-UBM", "run": "results/gmm/s1", "eer": 0.10, "min_dcf": 0.9},
        {"system": "GMM-UBM", "run": "results/gmm/s2", "eer": 0.12, "min_dcf": 0.8},
        {"system": "ECAPA-TDNN", "run": "results/ecapa/e", "eer": 0.01, "min_dcf": 0.1}])
    _write(root, f"{rep}/sv_summary.csv", [
        {"system": "GMM-UBM", "eer_mean": 0.11, "eer_ci_lo": 0.09, "eer_ci_hi": 0.13},
        {"system": "ECAPA-TDNN", "eer_mean": 0.01, "eer_ci_lo": 0.005, "eer_ci_hi": 0.015}])
    _write(root, f"{rep}/report.json", {"seed": 7, "bootstrap": {"n_resamples": 10, "ci_level": 0.95},
                                        "min_dcf": {"p_target": 0.01, "c_miss": 1.0, "c_fa": 1.0}})
    _write(root, "results/challenge/cv/metrics.json", {
        "split_mode": "speaker_disjoint", "n_speakers": 4, "n_speakers_excluded_too_few_digits": 1,
        "asr_model": "small", "asr_language": "pl", "digit_string_length": 4,
        "asr": {"n_utterances": 10, "digit_string_accuracy": 0.9, "digit_error_rate": 0.0256,
                "asr_latency_mean_s": 1.234, "asr_latency_median_s": 1.2, "asr_latency_p95_s": 1.5,
                "ecapa_latency_mean_s": 0.05, "audio_mean_s": 4.0},
        "speaker_overall": {"n_target": 10, "n_nontarget": 30, "eer": 0.1, "eer_ci": [0.05, 0.2],
                            "ci_level": 0.95},
        "threshold_transfer": {"method": "eer", "threshold": 0.46716, "n_dev": 40, "n_eval": 40,
                               "dev_far": 0.1, "dev_frr": 0.1, "dev_eer": 0.1, "eval_far": 0.1,
                               "eval_frr": 0.1, "eval_eer": 0.15},
        **{f"far_frr_{s}": {"threshold": 0.46716, "ci_level": 0.95,
                            "ci_method": "clopper_pearson_exact",
                            "speaker_only": {"far": _rate(1, 10), "frr": _rate(1, 10)}}
           for s in ("dev", "eval")},
        **{f"scenarios_{s}": {"ci_level": 0.95, "ci_method": "clopper_pearson_exact",
                              **{n: _scen_flat(10, 3) for n in ("genuine", "impostor",
                                                                "wrong_digits", "replay")}}
           for s in ("dev", "eval")}})
    ff = {"far": _rate(0, 10), "frr": _rate(1, 10)}
    _write(root, "results/challenge/own/metrics.json", {
        "split_mode": "single_speaker", "n_speakers": 1, "n_impostor_speakers_common_voice": 2,
        "threshold": 0.46716, "threshold_source": "results/challenge/cv/metrics.json",
        "asr": {"digit_string_accuracy": 0.9}, "speaker_overall": {"eer": 0.0, "n_target": 10,
                                                                    "n_nontarget": 10},
        "scenarios": {"ci_level": 0.95, "ci_method": "clopper_pearson_exact",
                      **{n: _scen_flat(10, 3) for n in ("genuine", "impostor", "wrong_digits",
                                                        "replay")}},
        "far_frr": {"threshold": 0.46716, "ci_level": 0.95, "ci_method": "clopper_pearson_exact",
                    "definition": "def", "speaker_only": ff, "combined": ff}})
    run_cfg = {"eval": {"rate_ci": {"level": 0.95}}}
    for run in ("results/replay/p", "results/replay/q", "results/replay/c", "results/system/s"):
        _write(root, f"{run}/config.yaml", run_cfg)
    for run in ("results/replay/p", "results/replay/q", "results/replay/c"):
        _write(root, f"{run}/metrics.json", _replay_metrics())
    sc = {k: _rate(1, 4) for k in ("accept_cm_off", "accept_cm_on", "accept_cm_only")}
    _write(root, "results/system/s/metrics.json", {
        "rate_ci": "exact Clopper-Pearson", "cm_detector": "gmm", "replay_run": "results/replay/p",
        "scenarios": {"genuine": {"n": 4, **sc}, "impostor": {"n": 4, **sc},
                      "replay": {"n": 4, **sc, "by": {"distance": {
                          "20": {"accept_cm_off": _rate(1, 2), "accept_cm_on": _rate(0, 2)}}}}}})
    _write(root, "results/live/t1/stats.json", {"scenarios": [
        {"scenario": "genuine", "n_attempts": 3, "n_accepted": 3},
        {"scenario": "impostor", "n_attempts": 0, "n_accepted": 0}]})
    _write(root, "results/live/t2/stats.json", {"rate_ci_level": 0.95, "blocks": [
        {"block": "wrong_digits", "first_id": 6, "last_id": 7, "excluded_ids": [], "n_attempts": 2,
         "accepted": _rate(0, 2), "cm_accepted": _rate(2, 2), "would_pass_without_cm": _rate(0, 2)},
        {"block": "replay_B", "first_id": 1, "last_id": 5, "excluded_ids": [3], "n_attempts": 4,
         "accepted": _rate(1, 4), "cm_accepted": _rate(2, 4), "would_pass_without_cm": _rate(3, 4)}]})
    cfg = {"thesis_tables": copy.deepcopy(TT), "api": {"replay": {"model_path": "results/replay/p"}}}
    return cfg, root


def test_fmt_percent_ci_and_separator() -> None:
    f = Fmt({**TT, "decimal_separator": ","})
    assert f.pct(0.008986) == "0,90"
    assert f.rate(_rate(1, 4), "x", "y") == "1/4; 25,00 [0,00; 50,00]"
    assert f.mean_sd([0.10, 0.12], 1, f.pct) == "11,00 ± 1,41"
    assert f.mean_sd([0.5], 1, f.pct) == "50,00"


def test_tables_values_and_provenance(tree: tuple[dict[str, Any], Path]) -> None:
    cfg, root = tree
    tables = {t.key: t for t in build_tables(cfg, root)}
    assert list(tables) == ["T1", "T2a", "T2b", "T2c", "T3a", "T3b", "T4", "T5", "T6"]
    assert tables["T1"].rows[0] == ["GMM-UBM", "2", "11.00 ± 1.41", "[9.00, 13.00]",
                                    "0.8500 ± 0.0707", "100"]
    assert tables["T1"].rows[1][2:4] == ["1.00", "[0.50, 1.50]"]
    assert "results/gmm/s2/metrics.json" in tables["T1"].sources
    assert "threshold 0.467" in tables["T2b"].caption
    assert ["Digit error rate (%)", "2.56"] in tables["T2a"].rows
    assert tables["T2b"].rows[1] == ["eval", "40", "1/10, 10.00 [0.00, 50.00]",
                                     "1/10, 10.00 [0.00, 50.00]", "15.00"]
    assert tables["T2c"].rows[0][3] == "3/10, 30.00 [0.00, 50.00]"
    assert tables["T3a"].rows[0][2] == "3/10, 30.00 [0.00, 50.00]"
    t4 = tables["T4"].rows
    assert t4[0][-1] == "deployable (API), selected on dev"
    assert t4[1][-1] == "quoted in PLAN, selected on dev"
    assert t4[0][2:4] == ["1.25", "1/8, 12.50 [0.00, 50.00]"]
    assert t4[0][5] == "1.00 [0.00, 2.00] (n=2)"
    assert tables["T5"].rows[0][0] == "dep (gmm, deployable)"
    assert tables["T5"].rows[-1][1:3] == ["replay, distance 20", "2"]
    t6 = tables["T6"].rows
    assert len(t6) == 3 and t6[0][4] == "3/3"
    assert t6[2][2] == "1-5 excl. 3"
    md, tex = render_md(tables.values()), render_tex(tables.values())
    assert md.count("Source: ") == 9 and md.count("CI: ") == 9
    assert tex.count(r"\toprule") == 9 and r"\caption{" in tex
    assert r"11.00 $\pm$ 1.41" in tex


def test_missing_key_fails_loudly(tree: tuple[dict[str, Any], Path], tmp_path: Path) -> None:
    cfg, root = tree
    path = root / "results/replay/q/metrics.json"
    m = json.loads(path.read_text())
    del m["splits"]["unseen_device"]["detectors"]["gmm"]["eval_at_dev_threshold"]["bpcer"]
    path.write_text(json.dumps(m))
    out = tmp_path / "out"
    with pytest.raises(MissingResultError, match=r"results/replay/q/metrics.json: missing key "
                                                  r"'splits.unseen_device.detectors.gmm"):
        write_tables(cfg, root, out)
    assert not out.exists()


def test_missing_file_and_block_fail(tree: tuple[dict[str, Any], Path]) -> None:
    cfg, root = tree
    (root / "results/ecapa/e/metrics.json").unlink()
    with pytest.raises(MissingResultError, match="results/ecapa/e/metrics.json: file not found"):
        build_tables(cfg, root)
    cfg2, root2 = tree
    cfg2 = copy.deepcopy(cfg2)
    _write(root2, "results/ecapa/e/metrics.json", {"eer": 0.01, "n_trials": 100})
    cfg2["thesis_tables"]["live"][1]["blocks"] = ["nope"]
    with pytest.raises(MissingResultError, match="missing block 'nope'"):
        build_tables(cfg2, root2)


def test_inconsistent_sources_fail(tree: tuple[dict[str, Any], Path]) -> None:
    cfg, root = tree
    _write(root, "results/gmm/s1/metrics.json", {"eer": 0.2, "n_trials": 100})
    with pytest.raises(ValueError, match="inconsistent stored values"):
        build_tables(cfg, root)


def test_tex_escape() -> None:
    assert tex_escape("a_b 5% → x") == r"a\_b 5\% $\rightarrow$ x"


def test_cv_rate_mismatch_fails(tree: tuple[dict[str, Any], Path]) -> None:
    cfg, root = tree
    path = root / "results/challenge/cv/metrics.json"
    m = json.loads(path.read_text())
    m["far_frr_eval"]["speaker_only"]["far"] = _rate(2, 10)
    path.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="far_frr_eval.speaker_only.far"):
        build_tables(cfg, root)


def test_docx_polish(tree: tuple[dict[str, Any], Path], tmp_path: Path) -> None:
    from docx import Document

    cfg, root = tree
    out = tmp_path / "out"
    write_tables(cfg, root, out)
    doc = Document(str(out / "tables.docx"))
    assert len(doc.tables) == 9
    t2a = doc.tables[1]
    assert [c.text for c in t2a.rows[0].cells] == ["Miara", "Wartość"]
    assert [c.text for c in t2a.rows[3].cells] == ["Stopa błędów cyfr (%)", "2,56"]
    assert doc.tables[2].rows[2].cells[2].text == "1/10; 10,00 [0,00; 50,00]"
    captions = [p.text for p in doc.paragraphs if p.text.startswith("Tabela ")]
    assert len(captions) == 9 and captions[1].startswith("Tabela 2. Wyzwanie cyfrowe")
    assert any(p.text.startswith("Źródło (T2a): results/challenge/cv/metrics.json")
               for p in doc.paragraphs)
    assert "2.56" in (out / "tables.md").read_text()  # md stays English with a decimal point


def test_json_matches_md_and_docx(tree: tuple[dict[str, Any], Path], tmp_path: Path) -> None:
    cfg, root = tree
    out = tmp_path / "out"
    tables = write_tables(cfg, root, out)
    doc = json.loads((out / "tables.json").read_text(encoding="utf-8"))
    info = json.loads((out / "run_info.json").read_text())
    assert doc["experiment"] == "thesis_tables" and doc["git_commit"] == info["git_commit"]
    assert doc["default_language"] == "pl" and set(doc["tables"]) == {"en", "pl"}
    en, pl = doc["tables"]["en"], doc["tables"]["pl"]
    assert [t["key"] for t in en] == [t["key"] for t in pl] == [t.key for t in tables]
    assert en[1]["rows"] == tables[1].rows and en[1]["sources"] == tables[1].sources
    assert pl[1]["header"] == ["Miara", "Wartość"] and pl[1]["rows"][2] == ["Stopa błędów cyfr (%)", "2,56"]
    assert all(t["sources"] and t["ci_method"] for t in pl)


# --- tables.json v2: raw values, directions, highlights, Polish labels -----------------------

def _json(tree: tuple[dict[str, Any], Path], tmp_path: Path) -> dict[str, Any]:
    cfg, root = tree
    out = tmp_path / "out"
    write_tables(cfg, root, out)
    return json.loads((out / "tables.json").read_text(encoding="utf-8"))


def _fmt2(x: float, sep: str) -> str:
    return f"{x:.2f}".replace(".", sep)


def test_json_raw_values_match_cells(tree: tuple[dict[str, Any], Path], tmp_path: Path) -> None:
    doc = _json(tree, tmp_path)
    assert doc["schema_version"] == 2
    n_rate = 0
    for lang, sep, lsep in (("en", ".", ", "), ("pl", ",", "; ")):
        for t in doc["tables"][lang]:
            assert [[c["text"] for c in r] for r in t["cells"]] == t["rows"]
            assert [c["label"] for c in t["columns"]] == t["header"]
            assert len(t["row_meta"]) == len(t["rows"])
            for row in t["cells"]:
                for c in row:
                    raw = c["raw"]
                    if c["kind"] == "rate":
                        n_rate += 1
                        assert raw["unit"] == "%" and c["unit"] == "%"
                        assert raw["rate"] == pytest.approx(100 * raw["k"] / raw["n"])
                        assert c["main"] == _fmt2(raw["rate"], sep)
                        assert c["sub"] == f"{raw['k']}/{raw['n']}"
                        assert c["interval"] == (f"[{_fmt2(raw['ci_lo'], sep)}{lsep}"
                                                 f"{_fmt2(raw['ci_hi'], sep)}]")
                        assert c["text"] == f"{c['sub']}{lsep}{c['main']} {c['interval']}"
                    elif c["kind"] == "number" and raw.get("unit") == "%" and "value" in raw:
                        assert c["main"] == _fmt2(raw["value"], sep)
                        assert c["text"].startswith(c["main"])
                    elif c["kind"] == "kn":
                        assert c["main"] == f"{raw['k']}/{raw['n']}"
                    if c["kind"] in ("rate", "number", "kn") or c["source"]:
                        assert c["source"] in t["sources"] and c["key"]
    assert n_rate > 50


def test_json_directions(tree: tuple[dict[str, Any], Path], tmp_path: Path) -> None:
    doc = _json(tree, tmp_path)
    for lang in ("en", "pl"):
        tables = {t["key"]: t for t in doc["tables"][lang]}
        for t in tables.values():
            cols = {c["id"]: c for c in t["columns"]}
            ov = {(o["row"], o["col"]): o["direction"] for o in t["direction_overrides"]}
            for meta, row in zip(t["row_meta"], t["cells"]):
                for cid, c in zip(cols, row):
                    assert c["direction"] in ("higher_better", "lower_better", "neutral")
                    if c["kind"] in ("text", "count"):
                        assert c["direction"] == "neutral"
                    else:
                        assert c["direction"] == (ov.get((meta["id"], cid)) or meta["direction"]
                                                  or cols[cid]["direction"] or "neutral")

        def cell(key: str, row: str, col: str, tables: dict[str, Any] = tables) -> dict[str, Any]:
            t = tables[key]
            r = [m["id"] for m in t["row_meta"]].index(row)
            return t["cells"][r][[c["id"] for c in t["columns"]].index(col)]

        assert cell("T1", "ecapa-tdnn", "eer")["direction"] == "lower_better"
        assert cell("T1", "gmm-ubm", "min_dcf")["direction"] == "lower_better"
        assert cell("T2b", "eval", "far")["direction"] == "lower_better"
        assert cell("T2c", "eval/genuine", "accept_combined")["direction"] == "higher_better"
        assert cell("T3a", "genuine", "accept_combined")["direction"] == "higher_better"
        assert cell("T3a", "impostor", "accept_combined")["direction"] == "lower_better"
        assert cell("T3a", "wrong_digits", "accept_digits_only")["direction"] == "lower_better"
        assert cell("T3a", "replay", "accept_speaker_only")["direction"] == "neutral"
        assert cell("T3b", "combined", "frr")["direction"] == "lower_better"
        assert cell("T4", "primary/gmm", "apcer")["direction"] == "lower_better"
        assert cell("T4", "primary/gmm", "bpcer")["direction"] == "lower_better"
        assert cell("T5", "dep/genuine", "cm_on")["direction"] == "higher_better"
        assert cell("T5", "dep/replay", "cm_on")["direction"] == "lower_better"
        assert cell("T5", "dep/impostor", "cm_only")["direction"] == "higher_better"
        assert cell("T6", "t2/wrong_digits", "accepted")["direction"] == "lower_better"
        assert cell("T6", "t2/wrong_digits", "cm_accepted")["direction"] == "higher_better"
        assert cell("T6", "t1/genuine", "accepted")["direction"] == "higher_better"


def test_json_groups_sections_charts(tree: tuple[dict[str, Any], Path], tmp_path: Path) -> None:
    doc = _json(tree, tmp_path)
    for lang in ("en", "pl"):
        tables = {t["key"]: t for t in doc["tables"][lang]}
        # T4: deployable (api.replay.model_path) and quoted runs are primary, the rest control
        assert [m["group"] for m in tables["T4"]["row_meta"]] == ["primary", "primary", "control"]
        secs = doc["sections"][lang]
        assert [s["id"] for s in secs] == ["sv", "challenge", "replay", "live"]
        assert [k for s in secs for k in s["tables"]] == list(tables)
        assert all(s["how_to_read"] and s["title"].endswith("?") for s in secs)
        assert {g["id"] for g in doc["glossary"][lang]} >= {
            "eer", "far", "frr", "apcer", "bpcer", "min_dcf", "ci"}
        for t in tables.values():
            rows = {m["id"]: i for i, m in enumerate(t["row_meta"])}
            cols = {c["id"]: j for j, c in enumerate(t["columns"])}
            for ch in t["charts"]:
                ids = {s["id"] for s in ch["series"]}
                for cat in ch["categories"]:
                    assert set(cat["cells"]) <= ids and cat["cells"]
                    for ref in cat["cells"].values():
                        c = t["cells"][rows[ref["row"]]][cols[ref["col"]]]
                        assert c["kind"] in ("rate", "number") and c["raw"]["unit"] == "%"
        assert {t["key"] for t in tables.values() if t["charts"]} == {"T1", "T2c", "T3a", "T5",
                                                                      "T6"}
        t5 = tables["T5"]["charts"][0]
        assert [s["id"] for s in t5["series"]] == ["cm_off", "dep:cm_on"]


def test_json_highlights_reference_cells(tree: tuple[dict[str, Any], Path],
                                         tmp_path: Path) -> None:
    doc = _json(tree, tmp_path)
    cfg, _ = tree
    for lang in ("en", "pl"):
        tables = {t["key"]: t for t in doc["tables"][lang]}
        gloss = {g["id"] for g in doc["glossary"][lang]}
        hs = doc["highlights"][lang]
        assert len(hs) == len(cfg["thesis_tables"]["highlights"])
        for h, ref in zip(hs, cfg["thesis_tables"]["highlights"]):
            t = tables[ref["table"]]
            r = [m["id"] for m in t["row_meta"]].index(ref["row"])
            c = [c["id"] for c in t["columns"]].index(ref["col"])
            assert h["cell"] == t["cells"][r][c]
            assert h["label"] == ref["label"][lang] and h["measure"] in gloss
            assert h["source"] in t["sources"] and h["key"]


def test_highlight_bad_reference_fails(tree: tuple[dict[str, Any], Path], tmp_path: Path) -> None:
    cfg, root = tree
    cfg["thesis_tables"]["highlights"].append(
        {"table": "T3a", "row": "nobody", "col": "accept_combined", "label": {"en": "x", "pl": "x"}})
    with pytest.raises(ValueError, match="T3a has no cell"):
        write_tables(cfg, root, tmp_path / "out")
    cfg["thesis_tables"]["highlights"][-1] = {"table": "T3a", "row": "genuine", "col": "scenario",
                                              "label": {"en": "x", "pl": "x"}}
    with pytest.raises(ValueError, match="is not a value"):
        write_tables(cfg, root, tmp_path / "out2")


def test_missing_label_pl_fails(tree: tuple[dict[str, Any], Path]) -> None:
    cfg, root = tree
    del cfg["thesis_tables"]["live"][0]["label_pl"]
    build_tables(cfg, root)  # English output does not need it
    with pytest.raises(ValueError, match="has no label_pl"):
        build_tables(cfg, root, "pl")


# English words / stored identifiers that must not leak into the Polish texts.
_EN_WORDS = re.compile(
    r"\b(genuine|impostor|replay|wrong_digits|speaker_only|combined|excl|deployable|quoted|"
    r"selected|accepted|bona fide|split_mode|n_speakers|unseen_device|speaker_disjoint|"
    r"single_speaker|clopper_pearson_exact|exact|distance|primary|control|highpass|"
    r"speech_aligned|nonspeech|shortcut|Note|Source|Scenario|Decision|Variant|Detector|"
    r"Flags|test\d|rate_ci_level|far_frr|countermeasure)\b", re.IGNORECASE)
_PATH_OR_KEY = re.compile(r"\S*/\S*|\b[a-z_]+(?:\.[a-z_0-9]+)+\b")
_SNAKE = re.compile(r"\b[a-z]+_[a-z0-9_]+\b")
_SNAKE_OK = {"p_target", "c_miss", "c_fa"}


def _pl_texts(doc: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for t in doc["tables"]["pl"]:
        out += [t["caption"], t["ci_method"], *t["header"], *t["notes"]]
        out += [c for r in t["rows"] for c in r]
        for ch in t["charts"]:
            out += [ch["title"], *(s["label"] for s in ch["series"]),
                    *(c["label"] for c in ch["categories"])]
    for s in doc["sections"]["pl"]:
        out += [s["title"], s["intro"], *s["how_to_read"]]
    out += [f"{g['term']} {g['definition']}" for g in doc["glossary"]["pl"]]
    out += [h["label"] for h in doc["highlights"]["pl"]]
    return out


def test_json_polish_has_no_english(tree: tuple[dict[str, Any], Path], tmp_path: Path) -> None:
    doc = _json(tree, tmp_path)
    for text in _pl_texts(doc):
        plain = _PATH_OR_KEY.sub(" ", text)
        assert not _EN_WORDS.search(plain), text
        assert set(_SNAKE.findall(plain)) <= _SNAKE_OK, text
    assert "Odtworzenie nagrania B" in [c for t in doc["tables"]["pl"] for r in t["rows"] for c in r]
