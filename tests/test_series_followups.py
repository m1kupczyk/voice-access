"""Requirements table and the optional new training of the detector (made-up data only)."""

import json

import numpy as np
import pytest

from src.config import DEFAULT_CONFIG_PATH, load_config
from src.eval import requirements_table as rt
from src.eval import retrain_cm as rc
from src.eval.series_data import load_index
from src.eval.series_report import column_chars, file_text, render_docx
from tests.synthetic_series import Series, config

DOC = rt.DOCUMENT.read_text(encoding="utf-8")


# requirements

def test_every_requirement_is_listed_with_its_limit():
    rows = {r["key"]: r for r in rt.read_requirements(DOC)}
    limits = load_config()["criteria"]["limits"]
    assert [k for k in rows if k.startswith("WN")] == list(limits)
    assert [k for k in rows if k.startswith("WF")] == [f"WF-{i:02d}" for i in range(1, 9)]
    for k, q in limits.items():
        if k != "WN-09":                                         # stated in seconds
            assert rows[k]["check"] == f"<= {q['limit']:.0%}"


def test_named_tests_exist():
    named = {t for r in rt.read_requirements(DOC) for t in rt.TEST.findall(r["check"])}
    source = "".join(p.read_text(encoding="utf-8") for p in (rt.REPO_ROOT / "tests").glob("*.py"))
    assert named and not [t for t in named if f"def {t}(" not in source]


def test_functional_verdicts():
    r = {"key": "WF-02", "text": "x", "check": "`test_a`, `test_b`"}
    assert rt.functional_row(r, {"test_a": "passed", "test_b": "passed"}, None, "")[4] == "spełnione"
    assert rt.functional_row(r, {"test_a": "passed", "test_b": "failed"}, None, "")[4] == "niespełnione"
    assert rt.functional_row(r, {"test_a": "passed", "test_b": "missing"}, None, "")[4] == "nie oceniano"


def test_quantitative_rows_repeat_the_stored_verdict():
    cfg = load_config()
    c = {k: {"measure": "x", "k": 1, "n": 200, "rate": 0.005, "upper": 0.0631, "verdict": "met"}
         for k in cfg["criteria"]["limits"]}
    c["WN-02"] = {"published": False}
    del c["WN-09"]
    outcomes = dict.fromkeys(rt.TEST.findall(DOC), "passed")
    wf, wn = rt.build(cfg, DOC, outcomes, {"criteria": c, "main": {
        "wrong_digits_accepted": {"k": 0, "n": 35}}}, "multi1_main/metrics.json")
    row = {r[0]: r for r in wn.rows}
    assert row["WN-01"][3:] == ["1/200 = 0,50%, górna granica 6,31%", "spełnione",
                                "multi1_main/metrics.json"]
    assert row["WN-02"][3].startswith("niepublikowane") and row["WN-02"][4] == "–"
    assert row["WN-09"][4] == "nie oceniano"
    assert "na żywo przyjęte 0/35" in next(r for r in wf.rows if r[0] == "WF-03")[3]


def test_word_table_keeps_names_whole_and_has_no_markdown(tmp_path):
    cfg = load_config()
    tables = rt.build(cfg, DOC, dict.fromkeys(rt.TEST.findall(DOC), "passed"), None, "")
    assert tables[1].rows[0][2].endswith("kryterium ≤ 5%")
    c = cfg["series_analysis"]["docx"]
    longest = max(map(len, rt.TEST.findall(DOC)))
    wf = tables[0]
    assert column_chars([wf.header, *wf.rows], c, wf.min_chars)[2] > longest
    render_docx(tables, tmp_path / "t.docx", c)
    text = file_text(tmp_path / "t.docx")
    assert "`" not in text and "docs/ANALYSIS_PLAN.md" in text


# new training

def series(tmp_path, n):
    s = Series(config(tmp_path), [f"spk{i:02d}" for i in range(1, n + 1)])
    for p in s.people:
        s.record(p, other_mic=False)
    s.write()
    s.cfg["antispoof"]["replay"]["gmm"] |= {"n_components": 2}
    s.cfg["retrain_cm"]["candidates"] = [
        {"name": "first", "detector": "gmm", "highpass_hz": 120, "drop_c0": True},
        {"name": "second", "detector": "gmm", "highpass_hz": None, "drop_c0": False}]
    return s


def main_result(s, tmp_path):
    d = tmp_path / "main"
    d.mkdir()
    (d / "metrics.json").write_text(json.dumps(
        {"kind": "series_analysis", "series": "multi1", "criteria": {}}))
    return d


def fake_features(seen):
    """Replays and live clips are far apart; the tablet looks more live than live clips."""
    def features(cfg, detector, path):
        seen.append(path)
        shift = 0.0 if "replay" not in path else -4.0 if "tablet" in path else 6.0
        return np.random.default_rng(len(path)).normal(shift, 1.0, (20, 3))
    return features


def test_new_training_on_separate_speakers(tmp_path):
    s, seen = series(tmp_path, 8), []
    a = main_result(s, tmp_path)
    out = rc.run(s.cfg, "multi1_new", DEFAULT_CONFIG_PATH, a, fake_features(seen))
    m = json.loads((out / "metrics.json").read_text())
    d = json.loads((out / "local" / "details.json").read_text())
    assert d["dev_speakers"] == ["spk03", "spk04", "spk05", "spk06"]
    assert m["author_side"] == "test" and (m["n_dev_speakers"], m["n_test_speakers"]) == (4, 4)
    assert m["selection"]["chosen"] == "first"                   # both variants separate perfectly
    assert [c["dev_eer"] for c in m["selection"]["candidates"]] == [0, 0]
    assert m["test"]["new_people"]["bpcer"]["n"] == 90           # spk01 is not mixed with the others
    assert m["test"]["author"]["bpcer"]["n"] == 30 and "upper" not in m["test"]["author"]["bpcer"]
    ap = m["test"]["new_people"]["apcer"]
    assert ap["phone"]["all_distances"]["rate"] == 0 and ap["tablet"]["all_distances"]["rate"] == 1
    assert ap["tablet"]["seen_in_training"] is False and ap["phone"]["seen_in_training"] is True
    assert not [p for p in seen if "tablet" in p and any(f"{x}/" in p for x in d["dev_speakers"])]
    assert "/s1/" not in "".join(seen)
    assert {p.name for p in out.iterdir()} == {"metrics.json", "config.yaml", "run_info.json",
                                               "local"}
    with pytest.raises(ValueError, match="only once"):
        rc.run(s.cfg, "multi1_second", DEFAULT_CONFIG_PATH, a, fake_features([]))


def test_an_interrupted_test_still_counts_as_used(tmp_path):
    s = series(tmp_path, 8)
    a = main_result(s, tmp_path)
    ok = fake_features([])

    def broken(cfg, detector, path):
        if "spk07" in path:
            raise KeyboardInterrupt
        return ok(cfg, detector, path)

    with pytest.raises(KeyboardInterrupt):
        rc.run(s.cfg, "multi1_new", DEFAULT_CONFIG_PATH, a, broken)
    with pytest.raises(ValueError, match="only once"):
        rc.run(s.cfg, "multi1_new2", DEFAULT_CONFIG_PATH, a, ok)


def test_small_halves_are_not_published(tmp_path):
    s = series(tmp_path, 5)
    out = rc.run(s.cfg, "multi1_new", DEFAULT_CONFIG_PATH, main_result(s, tmp_path),
                 fake_features([]))
    m = json.loads((out / "metrics.json").read_text())
    assert m["test"] == m["selection"] == {"published": False}
    assert json.loads((out / "local" / "details.json").read_text())["test"][
        "new_people"]["bpcer"]["n"] > 0


def test_training_needs_the_main_result_first(tmp_path):
    s = series(tmp_path, 4)
    with pytest.raises(ValueError, match="run series_analysis first"):
        rc.run(s.cfg, "multi1_new", DEFAULT_CONFIG_PATH, tmp_path, fake_features([]))
    assert not (tmp_path / "results").exists()


def test_each_speaker_is_scored_without_their_own_clips():
    fitted = []

    class Spy:
        def fit(self, feats, y):
            fitted.append({f[0] for f in feats})
            return self

        def score_features(self, f):
            assert f[0] not in fitted[-1]
            return float(f[0])

    spk = np.repeat(["a", "b", "c"], 2)
    out = rc.leave_one_speaker_out(Spy, [(i // 2,) for i in range(6)], np.tile([0, 1], 3), spk)
    assert out.tolist() == [0, 0, 1, 1, 2, 2] and len(fitted) == 3


def test_equal_errors_go_to_the_earlier_variant():
    assert rc.choose([0.2, 0.1, 0.1]) == 1


def test_split_uses_the_index(tmp_path):
    s = series(tmp_path, 8)
    index, missing = load_index(s.cfg)
    c = rc.corpus(s.cfg, index, {"spk03"})
    assert not missing and not len(c[(c["fold"] == "dev") & (c["device"] == "tablet")])
    assert len(c[(c["fold"] == "test") & (c["device"] == "tablet")]) == 7 * 20
