"""Times of the stages and browser times: logged once, range-checked, never part of a decision."""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Any

import pytest

from src.eval.live_stats import CLIENT_TIMES, SERVER_TIMES, timing_stats
from tests.test_api import Env, cfg, env, wav_bytes  # noqa: F401 - fixtures

GOOD = {"recording_s": 4.0, "request_s": 50.0, "stop_to_decision_s": 51.0,
        "click_to_decision_s": 56.0}


def attempt(env: Env, hz: float = 220.0) -> tuple[str, int]:  # noqa: F811
    if not env.service.db.count("users"):
        env.enroll("spk01")
    ch = env.client.post("/auth/voice/start", json={"login": "spk01"}).json()
    env.say(ch["digits"])
    env.client.post(f"/auth/voice/verify?nonce={ch['nonce']}", content=wav_bytes(hz))
    return ch["nonce"], int(env.service.db.list_attempts()[-1]["id"])


def report(env: Env, nonce: str, **kw: Any) -> int:  # noqa: F811
    return env.client.post("/attempt-timing", json={"nonce": nonce, **GOOD, **kw}).status_code


def test_stage_times_are_logged_and_add_up(env: Env) -> None:  # noqa: F811
    _, aid = attempt(env)
    r = env.service.db.get_attempt(aid)
    parts = [r[k] for k in ("decode_s", "wait_s", "cm_s", "asr_s", "speaker_s")]
    assert all(p is not None and p >= 0 for p in (*parts, r["receive_s"]))
    assert r["duration_s"] == pytest.approx(2.0, abs=0.05)
    assert r["decode_s"] + r["wait_s"] + r["cm_s"] + r["speaker_s"] <= r["latency_s"]


def test_browser_times_are_accepted_once(env: Env) -> None:  # noqa: F811
    nonce, aid = attempt(env)
    assert report(env, nonce) == 204
    assert report(env, nonce, recording_s=1.0) == 204   # ignored
    rows = env.service.db.list_client_timings()
    assert [(r["attempt_id"], r["recording_s"]) for r in rows] == [(aid, 4.0)]


@pytest.mark.parametrize("bad", [
    {"recording_s": -1.0}, {"click_to_decision_s": 1e6}, {"request_s": 52.0},
    {"recording_s": 6.0}, {"recording_s": "x"}, {"extra": 1.0}])
def test_implausible_browser_times_are_refused(env: Env, bad: dict[str, Any]) -> None:  # noqa: F811
    nonce, _ = attempt(env)
    assert report(env, nonce, **bad) == 422
    assert env.service.db.list_client_timings() == []


def test_unknown_late_or_impossible_reports_look_the_same(env: Env) -> None:  # noqa: F811
    nonce, aid = attempt(env)
    db = env.service.db
    assert report(env, "unknown") == 204
    db.execute("UPDATE attempts SET latency_s = 51.5 WHERE id = ?", (aid,))
    assert report(env, nonce) == 204   # the server alone took longer than the whole request
    db.execute("UPDATE attempts SET latency_s = 1.0, created_at = created_at - 1000 WHERE id = ?",
               (aid,))
    assert report(env, nonce) == 204
    assert db.list_client_timings() == []


def test_unscored_attempt_gets_no_times(env: Env) -> None:  # noqa: F811
    env.enroll("spk01")
    ch = env.client.post("/auth/voice/start", json={"login": "spk01"}).json()
    assert report(env, ch["nonce"]) == 204
    assert env.service.db.list_client_timings() == []


def test_csrf_header_is_required(env: Env) -> None:  # noqa: F811
    nonce, _ = attempt(env)
    env.client.headers.pop(env.service.cfg["auth"]["csrf_header"])
    assert report(env, nonce) == 403


def test_browser_times_change_no_decision_or_state(env: Env) -> None:  # noqa: F811
    nonce, aid = attempt(env, hz=440.0)   # rejected: another 'speaker'
    db = env.service.db
    before = tuple(db.get_attempt(aid)), tuple(db.get_user_by_name("spk01"))
    assert before[0] is not None and not db.get_attempt(aid)["accepted"]
    assert report(env, nonce) == 204
    assert (tuple(db.get_attempt(aid)), tuple(db.get_user_by_name("spk01"))) == before
    # nothing on the decision path reads them
    for name in ("src/api/auth.py", "src/challenge/pipeline.py", "src/verification/verifier.py"):
        assert not re.search("client_timing|_to_decision_s", Path(name).read_text())


def test_statistics_and_csv(env: Env) -> None:  # noqa: F811
    nonce, _ = attempt(env)
    report(env, nonce)
    attempt(env)
    db = env.service.db
    s = timing_stats(db.list_attempts(), db.list_client_timings())
    assert s["n_scored"] == 2 and set(s["server"]) == set(SERVER_TIMES)
    assert s["server"]["asr_s"]["n"] == 2 and s["browser"]["recording_s"] == {
        "n": 1, "mean": 4.0, "median": 4.0, "p95": 4.0, "max": 4.0}
    assert s["browser"]["transfer_s"]["n"] == 1
    rows = list(csv.DictReader(io.StringIO(env.client.get("/stats.csv").text)))
    assert [r["recording_s"] for r in rows] == ["4.0", ""] and set(CLIENT_TIMES) <= set(rows[0])


def test_old_attempts_without_times() -> None:
    s = timing_stats([{"id": 1, "latency_s": 2.0}, {"id": 2, "latency_s": None}], [])
    assert s["n_scored"] == 1 and s["server"]["latency_s"]["mean"] == 2.0
    assert s["server"]["asr_s"] == {"n": 0, "mean": None, "median": None, "p95": None, "max": None}
