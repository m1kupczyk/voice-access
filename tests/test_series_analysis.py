"""Series analysis on made-up data with known results (tests/synthetic_series.py)."""

import csv
import json
import re
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
import yaml
from docx import Document
from PIL import Image

from src.config import DEFAULT_CONFIG_PATH, load_config
from src.eval import series_analysis as sa
from src.eval.series_data import KEPT, _exclusion
from src.eval.series_report import file_text, plot_sweep, privacy_errors
from src.repro import REPO_ROOT
from tests.synthetic_series import FIRST_ID, Series, config, full_series, shorten

TEXT = {".json", ".yaml", ".md", ".csv", ".docx"}


def analyse(s: Series, run_id="multi1_test", **kw):
    s.write()
    out = sa.run(s.cfg, run_id, DEFAULT_CONFIG_PATH, make_scorer=s.scorer, **kw)
    return (out, json.loads((out / "metrics.json").read_text()),
            json.loads((out / "local" / "details.json").read_text()))


def kn(b):
    return b["k"], b["n"]


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    """8 people with planted errors and every kind of excluded attempt."""
    s = full_series(tmp_path_factory.mktemp("series"))
    e = s.errors
    for i in (1, 2, 3):
        e[f"spk03/s2/digits_{i:02d}.wav"] = "as:spk04"           # false acceptance
    e["spk05/s2/digits_04.wav"] = "digits"
    e["spk06/s2/digits_05.wav"] = "speaker"
    e["spk06/s2/digits_06.wav"] = "cm"
    e["spk07/s2/digits_07.wav"] = "silent"
    e["spk05/s2/digits_other_mic_01.wav"] = "cm"
    for i in range(1, 5):
        e[f"spk02/s2/replay_tablet_100_{i:02d}.wav"] = "accepted"
    e["spk01/s2/replay_phone_20_01.wav"] = "accepted"
    s.attempt("spk04", "genuine", False, scored=False, reason="expired", late=1)    # left out
    s.attempt("spk04", "genuine", False, reason="interruption", late=1)             # stays
    s.attempt("spk05", "genuine", False, reason="technical")                        # left out
    s.attempt("spk05", "genuine", True, "spk06", reason="wrong_account", late=1)    # left out
    s.attempt("spk06", "replay_challenge", True, latency=7.2)
    s.attempt("spk06", "genuine", True, latency=9.0, first=1)
    s.log.append({**dict.fromkeys(s.log[0], ""), "speaker": "spk02", "claimed": "spk02",
                  "block": "genuine", "valid": 0, "late": 0, "reason": "no_recording",
                  "first_after_start": 0})
    return s, *analyse(s)


def test_planted_errors_are_counted(done):
    m = done[2]["main"]
    assert kn(m["far_offline"]) == (3, 7 * 7 * 30 - 7)           # one silent clip
    assert kn(m["frr_offline"]) == (3, 209)
    assert kn(m["frr_offline_speaker_only"]) == (1, 209)
    assert kn(m["bpcer_offline"]) == (1, 209)
    assert kn(m["apcer_offline/tablet"]) == (4, 140)
    assert kn(m["apcer_offline/tablet/100"]) == (4, 70)
    assert kn(m["apcer_offline/phone"]) == (0, 140)
    assert kn(m["frr_live"]) == (1, 142) and kn(m["far_live"]) == (0, 63)
    assert kn(m["apcer_replay_challenge"]) == (1, 71)
    assert kn(m["accepted_replay_challenge"]) == (1, 71)
    assert kn(m["slow_attempts"]) == (1, 345)                    # the first after a start is not in
    assert kn(m["wrong_digits_accepted"]) == (0, 35)


def test_criteria_and_worst_device(done):
    c = done[2]["criteria"]
    assert list(c) == list(load_config()["criteria"]["limits"])
    assert c["WN-05"]["worst_device"] == "tablet"
    assert c["WN-05"]["verdict_by_device"] == {"bt_speaker": "met", "phone": "met",
                                               "tablet": "not_demonstrated"}
    assert c["WN-05"]["verdict"] == "not_demonstrated"
    assert c["WN-08"]["verdict"] == "met"


def test_with_and_without_exclusions(done):
    m = done[2]
    assert kn(m["without_exclusions"]["frr_live"]) == (3, 145)
    x = m["exclusions"]
    assert x["by_operator_in_time"] == {"technical": 1}
    assert x["by_database_facts"] == {"expired": 1, "other_account": 1}
    assert x["late_and_kept"] == {"interruption": 1}
    assert x["log_entries_without_attempt"] == {"no_recording": 1}
    assert m["missing"]["digit_clips_without_voice"] == 1


def test_author_is_separate_and_without_bounds(done):
    a = done[2]["author"]
    assert kn(a["apcer_offline/phone"]) == (1, 20) and kn(a["frr_offline"]) == (0, 30)
    assert all("upper" not in b for b in a.values())
    assert done[2]["people"] == {"n": 8, "n_new": 7, "author_included": True,
                                 "n_new_with_offline_template": 7}


def test_day_type_and_other_microphone(done):
    m = done[2]
    assert kn(m["day_type"]["same_day"]["frr_offline"]) == (3, 120)
    assert kn(m["day_type"]["different_day"]["apcer_offline/tablet"]) == (4, 60)
    x = m["extra_condition"]["bpcer_offline"]
    assert kn(x["other_mic"]) == (1, 70) and kn(x["main"]) == (1, 209)


def test_sweep_contains_the_frozen_threshold_and_the_main_result(done):
    m = done[2]
    rows = m["threshold_sweep"]["rows"]
    assert len(rows) == 62 and (rows[0]["threshold"], rows[-1]["threshold"]) == (0.2, 0.8)
    f, = (r for r in rows if r["frozen"])
    assert f["threshold"] == m["speaker_threshold"]
    for k in ("far_offline", "frr_offline"):
        assert f[k] == pytest.approx(m["main"][k]["rate"])
    assert rows[-1]["far_offline"] == 0                          # the planted cosine is 0.707


def test_sweep_figure_marks_the_threshold_of_the_config(done, tmp_path, monkeypatch):
    s, _, m = done[:3]
    assert m["speaker_threshold"] == s.s["frozen"]["speaker_threshold"]
    seen = []
    monkeypatch.setattr("src.eval.plots.save_figure", lambda fig, *a: seen.append(fig))
    cfg = s.cfg["series_analysis"]["figure"]
    assert plot_sweep({**m, "speaker_threshold": 0.612}, tmp_path / "x", cfg)
    ax = seen[0].axes[0]
    assert "próg zamrożony 0,612" in [t.get_text() for t in ax.texts]
    assert [0.612, 0.612] in [list(line.get_xdata()) for line in ax.lines]
    assert {line.get_color() for line in ax.lines} == {"black"}           # told apart in print
    assert len({line.get_linestyle() for line in ax.lines}) == 3
    empty = [{**r, "far_offline": None, "frr_offline": None} for r in m["threshold_sweep"]["rows"]]
    assert not plot_sweep({**m, "threshold_sweep": {"rows": empty}}, tmp_path / "x", cfg)
    assert len(seen) == 1


def test_public_files_name_nobody_and_no_attempt(done):
    s, out, *_ = done
    public = [p for p in out.iterdir() if p.is_file()]
    assert {p.name for p in public} == set(s.cfg["series_analysis"]["public_files"]) - {
        "requirements.md", "requirements.docx"}
    # whole numbers only: the same digits can occur inside a decimal fraction
    ids = re.compile(rf"(?<![\d.])(?:{'|'.join(map(str, range(FIRST_ID, s.next_id)))})(?!\d)")
    assert ids.search(f'"id": {FIRST_ID},')
    for p in public:
        if p.suffix in TEXT:
            text = file_text(p)
            assert set(re.findall(r"spk\d+", text)) <= {"spk01"}, p.name
            assert not ids.search(text), p.name
            assert "digits_0" not in text and "s2/" not in text, p.name
    assert str(FIRST_ID) in (out / "local" / "attempts.csv").read_text()


@pytest.mark.parametrize("text", ["wynik spk02", "SPK07", "próba nr 12", "attempt #41",
                                  "s2/digits_01.wav"])
def test_a_leak_is_refused_and_the_files_removed(tmp_path, text):
    cfg = config(tmp_path)
    (tmp_path / "local").mkdir()
    (tmp_path / "local" / "details.json").write_text("{}")

    def write():
        (tmp_path / "report.md").write_text(text)
        (tmp_path / "metrics.json").write_text("{}")

    with pytest.raises(RuntimeError, match="privacy"):
        sa.finish(tmp_path, cfg, write)
    assert [p.name for p in tmp_path.iterdir()] == ["local"]


def test_an_identifier_column_is_refused(tmp_path):
    (tmp_path / "metrics.json").write_text(json.dumps({"rows": [{"attempt_id": 5}]}))
    assert privacy_errors(tmp_path, "spk01") == ["metrics.json: an identifier column"]


@pytest.mark.parametrize("fonttype", [3, 42])
def test_privacy_check_reads_figures_not_their_compressed_bytes(tmp_path, fonttype, monkeypatch):
    monkeypatch.setitem(plt.rcParams, "pdf.fonttype", fonttype)
    fig, ax = plt.subplots()
    ax.set_title("FAR, spk02")
    fig.savefig(tmp_path / "a.pdf", metadata={"Title": "x"})
    fig.savefig(tmp_path / "b.png", metadata={"Title": "spk03"})
    ax.set_title("FAR, spk01")
    fig.savefig(tmp_path / "c.pdf")
    plt.close(fig)
    # pixel values that spell a name in the file, as compressed data can by chance
    im = Image.frombytes("P", (5, 1), b"spk07")
    im.putpalette([0, 0, 0] * 256)
    im.save(tmp_path / "d.png", compress_level=0)
    assert b"spk07" in (tmp_path / "d.png").read_bytes()
    assert privacy_errors(tmp_path, "spk01") == ["a.pdf: another person", "b.png: another person"]


def test_word_tables_use_a_decimal_comma(done):
    d = Document(done[1] / "tables.docx")
    cells = [c.text for t in d.tables for r in t.rows for c in r.cells]
    assert "0,21%" in cells and "nie wykazano" in cells
    assert not [c for c in cells if re.search(r"\d\.\d", c)]


def test_stored_scores_give_the_same_result(done, tmp_path):
    s, out, m, _ = done
    again = sa.run(s.cfg, "multi1_again", DEFAULT_CONFIG_PATH, reuse=out,
                   make_scorer=lambda cfg: pytest.fail("models must not run"))
    assert json.loads((again / "metrics.json").read_text()) == m


# gaps

def test_no_errors_at_all(tmp_path):
    _, m, _ = analyse(full_series(tmp_path))
    assert {c["k"] for c in m["criteria"].values()} == {0}
    assert m["main"]["frr_offline"]["upper_bootstrap"] is None
    assert m["criteria"]["WN-03"]["verdict"] == "met"
    assert m["withheld"] == []


def test_two_new_people_are_assessed_only_locally(tmp_path):
    _, m, d = analyse(full_series(tmp_path, 3))
    assert all(c["published"] is False and "verdict" not in c for c in m["criteria"].values())
    assert m["threshold_sweep"] == m["enrollment"] == m["exclusions"] == {"published": False}
    assert d["criteria"]["WN-03"]["n"] == 60
    assert d["criteria"]["WN-02"]["verdict"] == "not_assessed"
    assert kn(m["author"]["frr_offline"]) == (0, 30)
    assert m["author"]["far_offline"] == {"published": False}    # only two attacked accounts


def test_five_people_hide_the_day_types(tmp_path):
    _, m, d = analyse(full_series(tmp_path, 5))
    assert kn(m["main"]["frr_offline"]) == (0, 120)
    assert m["day_type"]["same_day"]["frr_offline"] == {"published": False}
    assert m["day_type"]["different_day"]["frr_offline"] == {"published": False}
    assert kn(d["day_type"]["different_day"]["frr_offline"]) == (0, 30)


def test_only_the_author(tmp_path):
    out, m, _ = analyse(full_series(tmp_path, 1))
    assert m["people"]["n_new"] == 0
    assert {c["verdict"] for c in m["criteria"].values()} == {"not_assessed"}
    assert (out / "report.md").is_file()


@pytest.mark.parametrize("n", [1, 8])
def test_shortened_rehearsal_numbers(tmp_path, n):
    s = full_series(tmp_path, n, shorten(config(tmp_path)))
    s.errors["spk01/s2/digits_01.wav"] = "cm"
    _, m, d = analyse(s)
    assert m["author_missing"]["clips"] == {} and d["missing_clips"] == []
    a = m["author"]
    assert kn(a["frr_offline"]) == (1, 5) and kn(a["bpcer_offline"]) == (1, 5)
    assert kn(a["apcer_offline/phone/20"]) == (0, 5) and kn(a["apcer_offline/phone"]) == (0, 10)
    if n == 8:
        assert kn(m["main"]["far_offline"]) == (0, 7 * 7 * 5)
        assert kn(m["extra_condition"]["apcer_offline/phone/20"]["other_mic"]) == (0, 7 * 2)


def _other_day(s, *starts):
    for r in s.rows:
        if r["path"].startswith(starts):
            r["recorded_at"], r["date"] = "2027-01-20T09:00:00+01:00", "2027-01-20"


def test_replays_recorded_on_another_day(tmp_path):
    s = full_series(tmp_path)
    _other_day(s, "spk03/s2/replay_phone_20_", "spk01/s2/replay_other_mic_")
    before = full_series(tmp_path / "same")
    out, m, d = analyse(s)
    assert m["replay_days"] == {"n_replays": 7 * 70, "n_other_day": 10}
    assert m["author_replay_days"] == {"n_replays": 70, "n_other_day": 10}
    report = (out / "report.md").read_text()
    assert report.count("innego dnia niż źródło") == 2 and "10 z 490" in report
    assert {(r["speaker"], r["source_day"], r["replay_day"]) for r in d["replays_on_another_day"]} == {
        ("spk03", "2027-01-11", "2027-01-20"), ("spk01", "2027-01-12", "2027-01-20")}
    for f in out.iterdir():                       # who and when stays local
        if f.is_file():
            assert "2027-01-20" not in file_text(f) and "spk03" not in file_text(f)
    _, same, _ = analyse(before)                  # described only: no measure or verdict changes
    assert same["replay_days"]["n_other_day"] == 0
    assert (same["main"], same["criteria"]) == (m["main"], m["criteria"])


def test_replay_days_of_two_people_stay_local(tmp_path):
    s = full_series(tmp_path, 3)
    _other_day(s, "spk03/s2/replay_phone_20_")
    out, m, d = analyse(s)
    assert m["replay_days"] == {"published": False} and d["replay_days"]["n_other_day"] == 10
    assert m["author_replay_days"]["n_other_day"] == 0
    assert "10 z" not in (out / "report.md").read_text()


def test_missing_clips_and_a_missing_device(tmp_path):
    s = full_series(tmp_path)
    s.rows = [r for r in s.rows if r["device"] != "tablet"
              and r["path"] not in ("spk04/s2/digits_30.wav", "spk05/s1/free_01.wav")]
    _, m, d = analyse(s)
    assert m["missing"]["clips"] == {"digits/main": 1, "free/main": 1, "replay/main/tablet/20": 70,
                                     "replay/main/tablet/100": 70}
    assert m["criteria"]["WN-05"]["verdict"] == "not_assessed"
    assert kn(m["main"]["frr_offline"]) == (0, 179)              # nobody can claim spk05 offline
    assert kn(m["main"]["bpcer_offline"]) == (0, 209)
    assert m["people"]["n_new_with_offline_template"] == 6
    assert {r["speaker"] for r in d["missing_clips"] if r["kind"] == "free"} == {"spk05"}


def test_person_without_an_account(tmp_path):
    names = [f"spk{i:02d}" for i in range(1, 9)]
    s = Series(config(tmp_path), names)
    for p in names:
        s.record(p)
        s.enroll(p, *(("too_short", "no_speech", "too_short", "low_snr", "-")
                      if p == "spk05" else ()))
    for p in names:
        s.live(p)
    _, m, d = analyse(s)
    e = m["enrollment"]
    assert (e["n_people"], e["n_failed"], e["n_rejected"], e["n_without_voice"]) == (7, 1, 3, 1)
    assert e["reasons"] == {"low_snr": 1, "too_short": 2}
    assert d["failed_enrollments"] == ["spk05"]
    assert kn(m["main"]["frr_live"]) == (0, 120)
    # "without spk05" next to the full result would give this person's own numbers
    assert m["without_failed_enrollments"]["frr_offline"] == {"published": False}
    assert kn(d["without_failed_enrollments"]["frr_offline"]) == (0, 180)


# exclusions and input checks

def test_exclusion_never_depends_on_the_outcome():
    live = load_config()["own_corpus"]["series"]["multi1"]["live"]
    log = {"valid": "0", "late": "1", "reason": "technical", "block": "genuine", "speaker": "spk02"}
    a = {"score": 0.7, "reject_reason": None, "claimed": "spk02"}
    for accepted in (0, 1):
        for cm_ok in (0, 1):
            x = {**a, "accepted": accepted, "cm_ok": cm_ok}
            assert _exclusion(x, log, live) == KEPT
            assert _exclusion(x, {**log, "late": "0"}, live) == "technical"
            assert _exclusion({**x, "claimed": "spk03"}, log, live) == "objective:other_account"


def test_live_log_from_another_database_is_refused(tmp_path):
    s = full_series(tmp_path, 4)
    s.log[3]["claimed"] = "spk04"
    with pytest.raises(ValueError, match="disagree"):
        analyse(s)


def test_attempts_with_another_threshold_are_refused(tmp_path):
    s = full_series(tmp_path, 4)
    s.s["frozen"]["speaker_threshold"] += 0.01
    s.write()
    with pytest.raises(ValueError, match="thresholds"):
        sa.run(s.cfg, "multi1_x", DEFAULT_CONFIG_PATH, make_scorer=s.scorer)


def test_a_rehearsal_cannot_write_to_the_real_results(tmp_path):
    c = load_config()
    c["api"]["db_path"] = str(tmp_path / "a.db")
    c["api"]["template_encryption"]["key_file"] = str(tmp_path / "a.key")
    c["own_corpus"]["series"]["multi1"]["root"] = str(tmp_path / "multi")
    p = tmp_path / "rehearsal.yaml"
    p.write_text(yaml.safe_dump(c))
    with pytest.raises(ValueError, match="results_dir"):
        sa.load_series(p, "multi1", "multi1_x")
    with pytest.raises(ValueError, match="start with"):
        sa.load_series(DEFAULT_CONFIG_PATH, "multi1", "test")


# repository

def ignored(path: str) -> bool:
    return subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=REPO_ROOT,
                          check=False).returncode == 0


def test_only_the_listed_files_can_be_committed():
    cfg = load_config()
    names = cfg["series_analysis"]["public_files"]
    assert not [n for n in names if ignored(f"results/series_analysis/multi1_x/{n}")]
    for n in ("scores.csv", "attempts.csv", "local/details.json", "local/metrics.json", "model.npz"):
        assert ignored(f"results/series_analysis/multi1_x/{n}"), n
    assert set(names) <= set(cfg["delete_person"]["public_result_files"])


def test_committed_results_of_the_series_name_nobody():
    """The design run (made before) lists the planned groups in its config copy, not results."""
    files = subprocess.run(["git", "ls-files", "results/*/multi1_*", "results/series/*"],
                           cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.split()
    assert files
    planned = {"results/series_design/multi1_design/config.yaml", "results/series/multi1/config.yaml"}
    for f in files:
        if f not in planned and Path(f).suffix in TEXT:
            assert set(re.findall(r"spk\d+", file_text(REPO_ROOT / f))) <= {"spk01"}, f


def test_sweep_file_has_no_identifiers(done):
    with open(done[1] / "threshold_sweep.csv", encoding="utf-8") as f:
        header = next(csv.reader(f))
    assert "threshold" in header and not {"speaker", "clip", "id"} & set(header)
