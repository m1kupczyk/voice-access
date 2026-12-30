"""Auth / admin layer tests: voice login, PIN fallback, lockout, sessions, CSRF, admin API.

ECAPA and Whisper are mocked as in tests/test_api.py; the fake clock drives expiry and locks.
"""

from __future__ import annotations

import base64
import getpass
import logging
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from src.api import admin as admin_cli
from src.api.db import Database
from src.api.security import pin_problem
from src.config import load_config
from tests import test_api
from tests.test_api import ADMIN_PASSWORD, SPEAKER_A_HZ, SPEAKER_B_HZ, Env, wav_bytes

cfg = test_api.cfg   # fixtures shared with tests/test_api.py
env = test_api.env

PIN = "582947"
NEW_PIN = "730418"


def _csrf(env: Env) -> dict[str, str]:
    return {env.service.cfg["auth"]["csrf_header"]: "1"}


def _cookies(env: Env) -> tuple[str, str]:
    s = env.service.cfg["auth"]["session"]
    return s["user_cookie"], s["admin_cookie"]


def create_user(env: Env, name: str = "spk01", pin: str = PIN, hz: float = SPEAKER_A_HZ) -> int:
    r = env.client.post("/admin/users", json={
        "name": name, "pin": pin, "audio_base64": base64.b64encode(wav_bytes(hz)).decode()})
    assert r.status_code == 200, r.text
    return int(r.json()["user_id"])


def voice_login(env: Env, login: str, ok: bool, hz: float = SPEAKER_A_HZ) -> Any:
    r = env.client.post("/auth/voice/start", json={"login": login})
    assert r.status_code == 200, r.text
    ch = r.json()
    env.say(ch["digits"] if ok else ch["digits"][::-1])
    return env.client.post(f"/auth/voice/verify?nonce={ch['nonce']}", content=wav_bytes(hz))


def user_row(env: Env, uid: int) -> sqlite3.Row:
    return env.service.db.get_user(uid)


def drop_user_session(env: Env) -> None:
    env.client.cookies.delete(_cookies(env)[0])


def test_voice_login_success_creates_session(env: Env) -> None:
    uid = create_user(env)
    r = voice_login(env, "spk01", ok=True)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["authenticated"] and body["method"] == "voice" and body["user_id"] == uid
    assert "score" not in r.text  # biometric scores stay in the admin view
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie and "secure" not in cookie
    me = env.client.get("/auth/me")
    assert me.status_code == 200 and me.json()["name"] == "spk01"
    row = env.service.db.list_attempts(uid)[-1]
    assert row["source"] == "login" and row["git_commit"] == "test"
    assert row["cm_threshold"] is None  # CM disabled in this fixture


def test_login_decision_equals_operator_verify(env: Env) -> None:
    """Same audio and digits: the login flow logs the same decision and score as /verify."""
    uid = create_user(env)
    for hz in (SPEAKER_A_HZ, SPEAKER_B_HZ):
        for ok in (True, False):
            voice_login(env, "spk01", ok=ok, hz=hz)
            drop_user_session(env)
            ch = env.challenge(uid)
            env.say(ch["digits"] if ok else ch["digits"][::-1])
            env.verify(uid, ch["nonce"], hz=hz)
            env.client.post(f"/admin/users/{uid}/unlock")
    rows = env.service.db.list_attempts(uid)
    pairs = list(zip(rows[::2], rows[1::2], strict=True))
    for login_row, op_row in pairs:
        assert (login_row["source"], op_row["source"]) == ("login", "operator")
        keys = ("accepted", "digits_ok", "score_ok", "score", "threshold", "reject_reason")
        assert [login_row[k] for k in keys] == [op_row[k] for k in keys]


def test_full_flow_voice_fails_then_pin(env: Env) -> None:
    uid = create_user(env)
    steps = [voice_login(env, "spk01", ok=False) for _ in range(3)]
    assert [r.status_code for r in steps] == [401, 401, 401]
    assert [r.json()["next_step"] for r in steps] == ["voice", "voice", "pin_required"]
    assert [r.json()["attempts_remaining"] for r in steps] == [2, 1, 3]
    assert {r.json()["detail"] for r in steps} == {"authentication failed"}
    assert all("score" not in r.text and "threshold" not in r.text for r in steps)
    assert user_row(env, uid)["auth_state"] == "pin_required"
    assert env.client.post("/auth/voice/start", json={"login": "spk01"}).status_code == 403
    r = env.client.post("/auth/pin", json={"login": "spk01", "pin": PIN})
    assert r.status_code == 200 and r.json()["method"] == "pin"
    row = user_row(env, uid)
    assert (row["auth_state"], row["voice_failures"], row["pin_failures"]) == ("active", 0, 0)
    assert env.client.get("/auth/me").json()["method"] == "pin"


def test_pin_fails_lock_then_admin_unlock(env: Env) -> None:
    uid = create_user(env)
    for _ in range(3):
        voice_login(env, "spk01", ok=False)
    env.clock.t += 1
    bodies = [env.client.post("/auth/pin", json={"login": "spk01", "pin": "000111"})
              for _ in range(3)]
    assert {r.status_code for r in bodies} == {401}
    assert [r.json() for r in bodies[:2]] == [
        {"detail": "authentication failed", "next_step": "pin_required", "attempts_remaining": n}
        for n in (2, 1)]
    lock_minutes = env.client.get("/admin/settings").json()["values"]["lock_minutes"]
    assert bodies[2].json() == {"detail": "authentication failed", "next_step": "locked",
                                "attempts_remaining": 0,
                                "locked_until": pytest.approx(env.clock.t + 60 * lock_minutes)}
    row = user_row(env, uid)
    assert row["auth_state"] == "locked" and row["pin_failures"] == 3
    after = env.client.post("/auth/pin", json={"login": "spk01", "pin": PIN})
    assert (after.status_code, after.json()) == (401, {"detail": "authentication failed"})
    assert env.client.post("/auth/voice/start", json={"login": "spk01"}).status_code == 403
    users = env.client.get("/admin/users").json()
    assert users[0]["auth_state"] == "locked" and users[0]["last_attempt_kind"] == "pin"
    r = env.client.post(f"/admin/users/{uid}/unlock")
    assert r.status_code == 200 and r.json()["auth_state"] == "active"
    assert voice_login(env, "spk01", ok=True).status_code == 200
    audit = env.client.get("/admin/audit?action=unlock_user").json()["items"][0]
    assert audit["old_value"]["auth_state"] == "locked" and audit["new_value"]["pin_failures"] == 0


def _lock(env: Env) -> None:
    for _ in range(3):
        voice_login(env, "spk01", ok=False)
    for _ in range(3):
        env.client.post("/auth/pin", json={"login": "spk01", "pin": "000111"})


def test_lockout_timing_fake_clock(env: Env) -> None:
    uid = create_user(env)
    assert env.client.put("/admin/settings", json={"lock_minutes": 5}).status_code == 200
    _lock(env)
    assert user_row(env, uid)["locked_until"] == pytest.approx(env.clock.t + 300)
    env.clock.t += 299
    assert env.client.post("/auth/voice/start", json={"login": "spk01"}).status_code == 403
    env.clock.t += 2
    assert voice_login(env, "spk01", ok=True).status_code == 200
    events = [r["event"] for r in env.service.db.execute(
        "SELECT event FROM auth_events WHERE user_id = ? ORDER BY id", (uid,))]
    assert "lock_expired" in events and events.count("locked") == 1


def test_lock_minutes_zero_until_admin(env: Env) -> None:
    uid = create_user(env)
    assert env.client.put("/admin/settings", json={"lock_minutes": 0}).status_code == 200
    _lock(env)
    assert user_row(env, uid)["locked_until"] is None
    env.clock.t += 10 * 365 * 86400
    assert env.client.post("/auth/voice/start", json={"login": "spk01"}).status_code == 403
    assert env.client.post(f"/admin/users/{uid}/unlock").status_code == 401  # admin TTL over
    r = env.client.post("/admin/login", json={"login": "admin", "password": ADMIN_PASSWORD})
    assert r.status_code == 200
    assert env.client.post(f"/admin/users/{uid}/unlock").status_code == 200
    assert voice_login(env, "spk01", ok=True).status_code == 200


def test_lock_revokes_session(env: Env) -> None:
    create_user(env)
    assert voice_login(env, "spk01", ok=True).status_code == 200
    assert env.client.get("/auth/me").status_code == 200
    for _ in range(3):  # wrong current PIN on change counts as PIN failure
        r = env.client.post("/auth/pin/change", json={"current_pin": "000111", "new_pin": NEW_PIN})
        assert r.status_code == 401
    assert env.client.get("/auth/me").status_code == 401


def test_expired_challenge_not_counted(env: Env) -> None:
    uid = create_user(env)
    ttl = float(env.service.cfg["api"]["challenge_ttl_seconds"])
    for _ in range(5):
        ch = env.client.post("/auth/voice/start", json={"login": "spk01"}).json()
        env.say(ch["digits"])
        env.clock.t += ttl + 1
        r = env.client.post(f"/auth/voice/verify?nonce={ch['nonce']}", content=wav_bytes(220.0))
        assert r.status_code == 410 and r.json()["next_step"] == "voice"
    row = user_row(env, uid)
    assert (row["auth_state"], row["voice_failures"]) == ("active", 0)


def test_silent_login_not_counted(env: Env) -> None:
    uid = create_user(env)
    for _ in range(5):   # more than voice_max_attempts
        ch = env.client.post("/auth/voice/start", json={"login": "spk01"}).json()
        r = env.client.post(f"/auth/voice/verify?nonce={ch['nonce']}", content=wav_bytes(0.0))
        assert (r.status_code, r.json()) == (400, {"detail": "no speech in the recording"})
    row = user_row(env, uid)
    assert (row["auth_state"], row["voice_failures"]) == ("active", 0)
    assert env.service.db.count("attempts") == 0
    assert voice_login(env, "spk01", ok=True).status_code == 200


def test_operator_challenge_rejected_by_login_verify(env: Env) -> None:
    uid = create_user(env)
    ch = env.challenge(uid)  # /challenge: not a login challenge
    env.say(ch["digits"])
    r = env.client.post(f"/auth/voice/verify?nonce={ch['nonce']}", content=wav_bytes(220.0))
    assert r.status_code == 401 and user_row(env, uid)["voice_failures"] == 0


def test_generic_errors_hide_accounts(env: Env) -> None:
    create_user(env)
    for _ in range(3):
        voice_login(env, "spk01", ok=False)
    unknown = env.client.post("/auth/voice/start", json={"login": "nobody"})
    pinreq = env.client.post("/auth/voice/start", json={"login": "spk01"})
    assert (unknown.status_code, unknown.json()) == (pinreq.status_code, pinreq.json())
    create_user(env, "spk02", hz=SPEAKER_B_HZ)  # active: PIN not allowed, not counted
    a = env.client.post("/auth/pin", json={"login": "nobody", "pin": PIN})
    b = env.client.post("/auth/pin", json={"login": "spk02", "pin": PIN})
    assert (a.status_code, a.json()) == (b.status_code, b.json()) == (401, {
        "detail": "authentication failed"})
    assert env.service.db.get_user_by_name("spk02")["pin_failures"] == 0


def test_session_expiry_and_logout(env: Env) -> None:
    create_user(env)
    voice_login(env, "spk01", ok=True)
    ttl = env.client.get("/admin/settings").json()["values"]["session_ttl_minutes"]
    env.clock.t += ttl * 60 - 1
    assert env.client.get("/auth/me").status_code == 200
    env.clock.t += 2
    assert env.client.get("/auth/me").status_code == 401
    voice_login(env, "spk01", ok=True)
    assert env.client.post("/auth/logout").json() == {"logged_out": True}
    assert env.client.get("/auth/me").status_code == 401
    stored = [r[0] for r in env.service.db.execute("SELECT token_hash FROM sessions")]
    assert all(len(h) == 64 for h in stored)  # SHA-256 hex, never the token


def disable_pin_rules(env: Env) -> None:
    """Turn the rules off, e.g. to set up a weak PIN; read live by AuthService."""
    env.service.cfg["auth"]["pin"].update(reject_repeated=False, reject_sequential=False, rejected=[])


def test_pin_change(env: Env) -> None:
    uid = create_user(env)
    voice_login(env, "spk01", ok=True)
    weak = env.client.post("/auth/pin/change", json={"current_pin": PIN, "new_pin": "123456"})
    assert weak.status_code == 422 and "123456" not in weak.text
    r = env.client.post("/auth/pin/change", json={"current_pin": PIN, "new_pin": NEW_PIN})
    assert r.status_code == 200
    for _ in range(3):
        voice_login(env, "spk01", ok=False)
    assert env.client.post("/auth/pin", json={"login": "spk01", "pin": PIN}).status_code == 401
    assert env.client.post("/auth/pin", json={"login": "spk01", "pin": NEW_PIN}).status_code == 200
    assert user_row(env, uid)["pin_failures"] == 0


@pytest.mark.parametrize("pin", ["58294", "123456789", "12a456", "0000", "111111", "123456",
                                 "987654", "112233", "１２３４５６"])
def test_pin_rules(env: Env, pin: str) -> None:
    r = env.client.post("/admin/users", json={
        "name": "spk09", "pin": pin, "audio_base64": base64.b64encode(wav_bytes(220.0)).decode()})
    assert r.status_code == 422 and pin not in r.text
    assert env.service.db.get_user_by_name("spk09") is None


@pytest.mark.parametrize("pin", ["111111", "123456", "112233"])
def test_pin_rules_strict_reject_weak(env: Env, pin: str) -> None:
    assert env.client.get("/health").json()["pin_policy"] == {
        "min_length": 6, "max_length": 8, "reject_repeated": True, "reject_sequential": True,
        "reject_common": True}
    r = env.client.post("/admin/users", json={
        "name": "spk09", "pin": pin, "audio_base64": base64.b64encode(wav_bytes(220.0)).decode()})
    assert r.status_code == 422 and pin not in r.text
    uid = create_user(env)
    voice_login(env, "spk01", ok=True)
    r = env.client.post("/auth/pin/change", json={"current_pin": PIN, "new_pin": pin})
    assert r.status_code == 422
    r = env.client.post(f"/admin/users/{uid}/reset-pin", json={"new_pin": pin})
    assert r.status_code == 422


@pytest.mark.parametrize("pin", ["111111", "123456", "112233"])
def test_pin_rules_disabled_accept_any_pin(env: Env, pin: str) -> None:
    disable_pin_rules(env)
    policy = env.client.get("/health").json()["pin_policy"]
    assert not (policy["reject_repeated"] or policy["reject_sequential"] or policy["reject_common"])
    assert "rejected" not in policy
    uid = create_user(env, name="spk09", pin=pin)
    for _ in range(3):
        voice_login(env, "spk09", ok=False)
    assert env.client.post("/auth/pin", json={"login": "spk09", "pin": pin}).status_code == 200
    voice_login(env, "spk09", ok=True)   # a PIN session cannot change the PIN
    for cur, new in ((pin, NEW_PIN), (NEW_PIN, pin)):   # weak PIN also accepted on change
        r = env.client.post("/auth/pin/change", json={"current_pin": cur, "new_pin": new})
        assert r.status_code == 200, r.text
    r = env.client.post(f"/admin/users/{uid}/reset-pin", json={"new_pin": pin})
    assert r.status_code == 200, r.text
    # Length is still enforced with the rules off.
    r = env.client.post(f"/admin/users/{uid}/reset-pin", json={"new_pin": "123"})
    assert r.status_code == 422


@pytest.mark.parametrize(("pin", "detail"), [
    ("222222", "PIN must not be one repeated digit"), ("87654321", "PIN must not be a run of digits"),
    ("121212", "PIN is too common"), ("10203040", "PIN is too common")])
def test_weak_pin_says_why_and_an_existing_one_keeps_working(env: Env, pin: str, detail: str) -> None:
    rules = dict(env.service.cfg["auth"]["pin"])
    disable_pin_rules(env)
    uid = create_user(env, pin=pin)   # set before the rules
    env.service.cfg["auth"]["pin"].update(rules)
    r = env.client.post(f"/admin/users/{uid}/reset-pin", json={"new_pin": pin})
    assert r.status_code == 422 and r.json()["detail"] == detail and pin not in r.text
    for _ in range(3):
        voice_login(env, "spk01", ok=False)
    assert env.client.post("/auth/pin", json={"login": "spk01", "pin": pin}).status_code == 200


def test_configured_common_pins_are_valid_and_not_redundant() -> None:
    rules = load_config()["auth"]["pin"]
    for pin in rules["rejected"]:
        assert isinstance(pin, str) and 6 <= len(pin) <= 8
        assert pin_problem(pin, 6, 8, {**rules, "rejected": []}) is None   # listed for a reason
    assert len(set(rules["rejected"])) == len(rules["rejected"])


def test_shorter_existing_pin_keeps_working(env: Env) -> None:
    """The default minimum of 6 digits applies to new PINs, not to one set before it."""
    assert env.client.get("/admin/settings").json()["defaults"]["pin_length_min"] == 6
    uid = create_user(env)
    old = "5829"
    db = env.service.db
    db.execute("UPDATE users SET pin_hash = ? WHERE id = ?",
               (env.client.app.state.auth.hasher.hash(old), uid))
    for _ in range(3):
        voice_login(env, "spk01", ok=False)
    assert env.client.post("/auth/pin", json={"login": "spk01", "pin": old}).status_code == 200
    voice_login(env, "spk01", ok=True)   # a PIN session cannot change the PIN
    r = env.client.post("/auth/pin/change", json={"current_pin": old, "new_pin": "7304"})
    assert r.status_code == 422 and r.json()["detail"] == "PIN must be 6-8 digits"
    r = env.client.post("/auth/pin/change", json={"current_pin": old, "new_pin": NEW_PIN})
    assert r.status_code == 200


def test_settings_validation(env: Env) -> None:
    g = env.client.get("/admin/settings").json()
    assert g["biometric"]["speaker_threshold"] == env.service.threshold
    lo, hi = g["ranges"]["voice_max_attempts"]["min"], g["ranges"]["voice_max_attempts"]["max"]
    for bad in ({"voice_max_attempts": hi + 1}, {"voice_max_attempts": lo - 1},
                {"voice_max_attempts": True}, {"voice_max_attempts": "3"},
                {"speaker_threshold": 0.1}, {"cm_threshold": 0.0}, {"no_such_key": 1},
                {"pin_length_min": 8, "pin_length_max": 6}, {}):
        r = env.client.put("/admin/settings", json=bad)
        assert r.status_code == 422, (bad, r.text)
    assert env.client.get("/admin/settings").json()["values"] == g["values"]
    r = env.client.put("/admin/settings", json={"voice_max_attempts": 2, "pin_length_min": 5})
    assert r.status_code == 200 and sorted(r.json()["changed"]) == ["pin_length_min",
                                                                     "voice_max_attempts"]
    assert r.json()["biometric"] == g["biometric"]
    items = env.client.get("/admin/audit?action=settings_change").json()["items"]
    got = {(i["target"], i["old_value"], i["new_value"]) for i in items}
    assert got == {("voice_max_attempts", g["values"]["voice_max_attempts"], 2),
                   ("pin_length_min", g["values"]["pin_length_min"], 5)}


def test_lowered_limit_applies(env: Env) -> None:
    uid = create_user(env)
    voice_login(env, "spk01", ok=False)
    voice_login(env, "spk01", ok=False)
    env.client.put("/admin/settings", json={"voice_max_attempts": 2})
    assert env.client.post("/auth/voice/start", json={"login": "spk01"}).status_code == 403
    assert user_row(env, uid)["auth_state"] == "pin_required"


def test_admin_only_access(env: Env) -> None:
    uid = create_user(env)
    admin_paths = [("get", "/admin/users"), ("get", "/admin/stats"), ("get", "/admin/settings"),
                   ("get", "/admin/attempts"), ("get", "/admin/audit"), ("get", "/stats"),
                   ("get", "/stats.csv"), ("post", "/enroll?name=x"),
                   ("delete", f"/users/{uid}"), ("post", f"/admin/users/{uid}/unlock"),
                   ("delete", f"/admin/users/{uid}"), ("put", "/admin/settings"),
                   ("post", f"/admin/users/{uid}/samples"),
                   ("post", f"/admin/users/{uid}/reenroll"),
                   ("get", f"/challenge?user_id={uid}"),
                   ("post", f"/verify?user_id={uid}&nonce=x")]
    env.client.cookies.delete(_cookies(env)[1])
    for method, path in admin_paths:
        r = getattr(env.client, method)(path)
        assert r.status_code == 401, (path, r.status_code)
    assert voice_login(env, "spk01", ok=True).status_code == 200  # user session only
    for method, path in admin_paths:
        r = getattr(env.client, method)(path)
        assert r.status_code == 403, (path, r.status_code)
    assert env.client.get("/health").status_code == 200
    assert env.service.db.get_user(uid) is not None


def test_csrf_header_required(env: Env) -> None:
    uid = create_user(env)
    header = env.service.cfg["auth"]["csrf_header"]
    del env.client.headers[header]
    for method, path, kw in [("post", "/auth/voice/start", {"json": {"login": "spk01"}}),
                             ("post", "/auth/pin", {"json": {"login": "spk01", "pin": PIN}}),
                             ("post", "/admin/login", {"json": {"login": "a", "password": "b"}}),
                             ("put", "/admin/settings", {"json": {"lock_minutes": 1}}),
                             ("post", f"/admin/users/{uid}/unlock", {}),
                             ("delete", f"/admin/users/{uid}", {}),
                             ("post", f"/admin/users/{uid}/samples", {"json": {}}),
                             ("post", f"/admin/users/{uid}/reenroll", {"json": {}}),
                             ("post", "/enroll?name=x", {"content": wav_bytes(220.0)}),
                             ("get", f"/challenge?user_id={uid}", {}),
                             ("post", f"/verify?user_id={uid}&nonce=x",
                              {"content": wav_bytes(220.0)}),
                             ("post", "/auth/logout", {})]:
        r = getattr(env.client, method)(path, **kw)
        assert r.status_code == 403 and r.json()["detail"] == "missing CSRF header", path
    assert env.client.get("/admin/users").status_code == 200  # reads need no header
    assert env.client.put("/admin/settings", json={"lock_minutes": 1},
                          headers={header: "1"}).status_code == 200
    assert env.service.db.get_user(uid) is not None


def test_operator_endpoints_closed_to_public(env: Env) -> None:
    """/challenge + /verify (scores) only for an admin; no oracle outside the lockout."""
    uid = create_user(env)
    ch = env.challenge(uid)
    env.client.cookies.delete(_cookies(env)[1])
    env.say(ch["digits"])
    r = env.verify(uid, ch["nonce"])
    assert r.status_code == 401 and "score" not in r.text
    assert env.client.get(f"/challenge?user_id={uid}").status_code == 401
    assert env.service.db.count("attempts") == 0
    r = env.client.post("/admin/login", json={"login": "admin", "password": ADMIN_PASSWORD})
    assert r.status_code == 200
    body = env.verify(uid, ch["nonce"], scenario="genuine").json()
    assert body["accepted"] and body["speaker"]["score"] is not None
    assert env.service.db.list_attempts(uid)[-1]["source"] == "operator"


def test_login_responses_have_no_scores(env: Env) -> None:
    create_user(env)
    for ok in (False, True):
        r = voice_login(env, "spk01", ok=ok)
        assert not {"score", "threshold", "cm", "asr", "speaker", "replay", "reject_reason"} \
            & set(r.json()), r.text
    env.client.post("/auth/logout")
    for _ in range(3):
        voice_login(env, "spk01", ok=False)
    r = env.client.post("/auth/pin", json={"login": "spk01", "pin": PIN})
    assert r.status_code == 200 and "score" not in r.text


def test_my_attempts(env: Env) -> None:
    uid = create_user(env)
    create_user(env, "spk02", hz=SPEAKER_B_HZ)
    assert env.client.get("/auth/me/attempts").status_code == 401
    voice_login(env, "spk02", ok=False)            # other user's history stays hidden
    for _ in range(3):
        voice_login(env, "spk01", ok=False)
        env.clock.t += 1
    env.client.post("/auth/pin", json={"login": "spk01", "pin": "000111"})
    env.clock.t += 1
    assert env.client.post("/auth/pin", json={"login": "spk01", "pin": PIN}).status_code == 200
    env.client.cookies.delete(_cookies(env)[1])    # user session only
    r = env.client.get("/auth/me/attempts")
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 5
    got = [(i["method"], i["granted"]) for i in body["items"]]
    assert got == [("pin", True), ("pin", False)] + [("voice", False)] * 3
    assert all(set(i) == {"id", "created_at", "method", "granted"} for i in body["items"])
    page = env.client.get("/auth/me/attempts?limit=2&offset=1").json()
    assert [i["id"] for i in page["items"]] == [i["id"] for i in body["items"][1:3]]
    assert env.client.get("/auth/me/attempts?limit=0").status_code == 422
    ids = [i["id"] for i in body["items"]]
    owners = {env.service.db.execute("SELECT user_id FROM auth_events WHERE id = ?",
                                     (i,)).fetchone()[0] for i in ids}
    assert owners == {uid}


def test_pin_change_failure_reports_attempts(env: Env) -> None:
    create_user(env)
    voice_login(env, "spk01", ok=True)
    bodies = [env.client.post("/auth/pin/change",
                              json={"current_pin": "000111", "new_pin": NEW_PIN}).json()
              for _ in range(3)]
    assert [b.get("attempts_remaining") for b in bodies] == [2, 1, 0]
    assert bodies[2]["next_step"] == "locked"


def test_admin_delete_warns_cascade(env: Env) -> None:
    uid = create_user(env)
    voice_login(env, "spk01", ok=False)
    r = env.client.delete(f"/admin/users/{uid}")
    assert r.status_code == 200
    body = r.json()
    assert "cascade" in body["warning"]
    assert body["deleted"]["attempts"] == 1 and body["deleted"]["auth_events"] >= 1
    assert env.service.db.count("attempts") == 0 and env.service.db.get_user(uid) is None


def test_admin_attempts_and_stats(env: Env) -> None:
    uid = create_user(env)
    for _ in range(3):
        voice_login(env, "spk01", ok=False)
    env.client.post("/auth/pin", json={"login": "spk01", "pin": "000111"})
    env.client.post("/auth/pin", json={"login": "spk01", "pin": PIN})
    voice_login(env, "spk01", ok=True)
    a = env.client.get("/admin/attempts").json()
    assert a["total"] == 6 and {i["kind"] for i in a["items"]} == {"voice", "pin"}
    assert env.client.get("/admin/attempts?kind=pin").json()["total"] == 2
    assert env.client.get("/admin/attempts?kind=voice&accepted=true").json()["total"] == 1
    page = env.client.get("/admin/attempts?limit=2&offset=2").json()
    assert len(page["items"]) == 2 and page["total"] == 6
    assert env.client.get(f"/admin/attempts?user_id={uid + 99}").json()["total"] == 0
    assert env.client.get("/admin/attempts?limit=0").status_code == 422
    s = env.client.get("/admin/stats").json()
    assert s["logins"] == {"voice": 1, "pin": 1, "pin_fallback_rate": s["logins"]["pin_fallback_rate"]}
    assert s["logins"]["pin_fallback_rate"]["rate"] == 0.5
    assert s["voice_login"]["k"] == 1 and s["voice_login"]["n"] == 4
    assert s["pin_attempts"] == {"ok": 1, "failed": 1} and s["lockouts"] == 0
    hist = s["histograms"]["speaker_score"]
    assert len(hist["edges"]) == env.service.cfg["auth"]["stats_histogram_bins"] + 1
    assert sum(sum(c) for c in hist["counts"].values()) == 4
    days = env.service.cfg["auth"]["stats_days_default"]
    assert len(s["daily"]) == days
    assert s["daily"][-1] | {"date": None} == {"date": None, "voice_accepted": 1,
                                               "voice_rejected": 3, "pin_accepted": 1,
                                               "pin_rejected": 1}
    env.clock.t += 86400   # next day; the admin session expired meanwhile
    env.client.post("/admin/login", json={"login": "admin", "password": ADMIN_PASSWORD})
    d = env.client.get("/admin/stats?days=2&tz_offset_minutes=-60").json()["daily"]
    assert [sum(v for k, v in x.items() if k != "date") for x in d] == [6, 0]
    assert d[0]["date"] < d[1]["date"]
    for bad in ("days=0", f"days={env.service.cfg['auth']['stats_days_max'] + 1}",
                "tz_offset_minutes=900"):
        assert env.client.get(f"/admin/stats?{bad}").status_code == 422, bad


def test_admin_login_lockout(env: Env) -> None:
    env.client.cookies.delete(_cookies(env)[1])
    n = int(env.service.cfg["auth"]["admin"]["max_attempts"])
    for _ in range(n):
        r = env.client.post("/admin/login", json={"login": "admin", "password": "wrong-password"})
        assert r.status_code == 401
    ok = {"login": "admin", "password": ADMIN_PASSWORD}
    assert env.client.post("/admin/login", json=ok).status_code == 401
    env.clock.t += 60 * float(env.service.cfg["auth"]["admin"]["lock_minutes"]) + 1
    assert env.client.post("/admin/login", json=ok).status_code == 200


def test_no_secrets_in_db_or_logs(env: Env, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    uid = create_user(env)
    voice_login(env, "spk01", ok=True)
    env.client.post("/auth/pin/change", json={"current_pin": PIN, "new_pin": NEW_PIN})
    env.client.post(f"/admin/users/{uid}/reset-pin", json={"new_pin": PIN})
    for _ in range(3):
        voice_login(env, "spk01", ok=False)
    env.client.post("/auth/pin", json={"login": "spk01", "pin": PIN})
    bad = env.client.post("/auth/pin", json={"login": "spk01", "pin": int(NEW_PIN)})
    assert bad.status_code == 422 and NEW_PIN not in bad.text   # no input echo
    db = env.service.db
    dump = "\n".join(db._conn.iterdump())
    raw = Path(db.path).read_bytes()
    for secret in (PIN, NEW_PIN, ADMIN_PASSWORD):
        assert secret not in dump and secret.encode() not in raw
        assert all(secret not in r.getMessage() for r in caplog.records)
    hashes = [r[0] for r in db.execute("SELECT pin_hash FROM users")] + \
        [r[0] for r in db.execute("SELECT password_hash FROM admins")]
    assert hashes and all(h.startswith("$argon2id$") for h in hashes)


# migration

OLD_SCHEMA = """
CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE,
                    created_at REAL NOT NULL);
CREATE TABLE embeddings (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL
    REFERENCES users(id) ON DELETE CASCADE, model_name TEXT NOT NULL, dim INTEGER NOT NULL,
    vector BLOB NOT NULL, created_at REAL NOT NULL);
CREATE TABLE challenges (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL
    REFERENCES users(id) ON DELETE CASCADE, nonce TEXT NOT NULL UNIQUE, digits TEXT NOT NULL,
    created_at REAL NOT NULL, expires_at REAL NOT NULL, used_at REAL);
CREATE TABLE attempts (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL
    REFERENCES users(id) ON DELETE CASCADE, challenge_id INTEGER REFERENCES challenges(id)
    ON DELETE CASCADE, created_at REAL NOT NULL, expected TEXT, asr_text TEXT, recognized TEXT,
    digits_ok INTEGER, score REAL, threshold REAL, score_ok INTEGER, cm_score REAL,
    cm_ok INTEGER, accepted INTEGER NOT NULL, reason TEXT, latency_s REAL, scenario TEXT,
    reject_reason TEXT);
CREATE TABLE relabels (id INTEGER PRIMARY KEY AUTOINCREMENT, attempt_id INTEGER NOT NULL
    REFERENCES attempts(id) ON DELETE CASCADE, old_scenario TEXT, new_scenario TEXT NOT NULL,
    note TEXT, created_at REAL NOT NULL);
INSERT INTO users VALUES (1, 'spk01', 100.0);
INSERT INTO challenges VALUES (1, 1, 'n1', '1234', 100.0, 160.0, 101.0);
INSERT INTO attempts (id, user_id, challenge_id, created_at, expected, recognized, digits_ok,
    score, threshold, score_ok, cm_score, cm_ok, accepted, scenario, reject_reason)
    VALUES (1, 1, 1, 101.0, '1234', '1234', 1, 0.8, 0.467, 1, 3.1, 1, 1, 'genuine', NULL);
"""


def _columns(path: Path, table: str) -> list[str]:
    with sqlite3.connect(path) as c:
        return [r[1] for r in c.execute(f"PRAGMA table_info({table})")]


def test_migration_additive(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as c:
        c.executescript(OLD_SCHEMA)
    before = {t: _columns(path, t) for t in ("users", "challenges", "attempts")}
    with sqlite3.connect(path) as c:
        old_row = c.execute("SELECT * FROM attempts").fetchone()

    for _ in range(2):  # idempotent
        Database(path).close()

    for t, cols in before.items():
        assert _columns(path, t)[:len(cols)] == cols  # existing columns unchanged, in order
    assert {"cm_threshold", "git_commit", "source"} <= set(_columns(path, "attempts"))
    assert {"pin_hash", "auth_state", "voice_failures", "pin_failures", "locked_until"} \
        <= set(_columns(path, "users"))
    with sqlite3.connect(path) as c:
        c.row_factory = sqlite3.Row
        tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"admins", "sessions", "auth_events", "settings", "audit_log",
                "enroll_requests"} <= tables
        row = c.execute("SELECT * FROM attempts").fetchone()
        assert tuple(row)[:len(old_row)] == old_row
        assert (row["cm_threshold"], row["git_commit"], row["source"]) == (None, None, None)
        u = c.execute("SELECT * FROM users").fetchone()
        assert (u["auth_state"], u["voice_failures"], u["pin_hash"]) == ("active", 0, None)


def test_live_stats_on_migrated_db(tmp_path: Path) -> None:
    from src.eval.live_stats import main as live_main

    path = tmp_path / "old.db"
    with sqlite3.connect(path) as c:
        c.executescript(OLD_SCHEMA)
    Database(path).close()
    out = tmp_path / "live"
    live_main(["--out", str(out), "--db", str(path)])
    csv = (out / "attempts.csv").read_text().splitlines()
    assert csv[0].startswith("id,user_id,") and "cm_threshold" not in csv[0] and len(csv) == 2


# bootstrap CLI

def test_create_admin_cli(cfg: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                          capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(admin_cli, "load_api_config", lambda _: cfg)
    answers = iter([ADMIN_PASSWORD, ADMIN_PASSWORD])
    monkeypatch.setattr(getpass, "getpass", lambda prompt="": next(answers))
    db_path = tmp_path / "cli.db"
    admin_cli.main(["create-admin", "--name", "root", "--db", str(db_path)])
    out = capsys.readouterr()
    assert "root" in out.out and ADMIN_PASSWORD not in out.out + out.err
    db = Database(db_path)
    row = db.execute("SELECT * FROM admins").fetchone()
    assert row["login"] == "root" and row["password_hash"].startswith("$argon2id$")
    assert db.execute("SELECT action FROM audit_log").fetchone()["action"] == "create_admin"
    db.close()
    short = iter(["short", "short"])
    monkeypatch.setattr(getpass, "getpass", lambda prompt="": next(short))
    with pytest.raises(SystemExit):
        admin_cli.main(["create-admin", "--name", "other", "--db", str(db_path)])


# panel additions: pre-migration source, daily source switch, min n, test series, login summary,
# evaluation tables

def test_pre_migration_source_and_daily_switch(env: Env) -> None:
    uid = create_user(env)
    voice_login(env, "spk01", ok=False)
    voice_login(env, "spk01", ok=True)
    ch = env.challenge(uid)
    env.say(ch["digits"])
    env.verify(uid, ch["nonce"])
    env.service.db.log_attempt(user_id=uid, created_at=env.clock(), accepted=1)  # source NULL
    a = env.client.get("/admin/attempts?source=pre_migration").json()
    assert a["total"] == 1 and a["items"][0]["source"] is None
    assert env.client.get("/admin/attempts?source=operator").json()["total"] == 1
    assert env.service.db.execute("SELECT COUNT(*) FROM attempts WHERE source IS NULL"
                                  ).fetchone()[0] == 1          # listed, never backfilled

    def today(src: str | None) -> dict[str, Any]:
        q = "" if src is None else f"?daily_source={src}"
        s = env.client.get(f"/admin/stats{q}").json()
        return {**s["daily"][-1], "src": s["daily_source"]}

    assert today("all") | {"date": None} == {"date": None, "src": "all", "voice_accepted": 3,
                                             "voice_rejected": 1, "pin_accepted": 0,
                                             "pin_rejected": 0}
    assert (today("login")["voice_accepted"], today("login")["voice_rejected"]) == (1, 1)
    assert (today("operator")["voice_accepted"], today("operator")["voice_rejected"]) == (1, 0)
    assert env.client.get("/admin/stats?daily_source=pin").status_code == 422
    assert env.client.get("/admin/stats").json()["rate_min_n"] == \
        env.service.cfg["auth"]["rate_min_n"]


def test_daily_source_default_is_first_configured(env: Env) -> None:
    sources = env.service.cfg["auth"]["daily_sources"]
    assert sources[0] == "login"                      # panel default comes from here, not from code
    s = env.client.get("/admin/stats").json()
    assert s["daily_source"] == sources[0]
    assert s["daily"] == env.client.get(f"/admin/stats?daily_source={sources[0]}").json()["daily"]


def test_test_series_counts(env: Env) -> None:
    uid = create_user(env)
    t0 = env.clock()
    for scen, ok in (("genuine", True), ("genuine", False), ("replay", True)):
        ch = env.challenge(uid)
        env.say(ch["digits"] if ok else ch["digits"][::-1])
        env.verify(uid, ch["nonce"], scenario=scen)
        env.clock.t += 1
    ch = env.challenge(uid)                     # expired: no score, not counted
    env.clock.t += env.service.cfg["api"]["challenge_ttl_seconds"] + 1
    assert env.verify(uid, ch["nonce"], scenario="genuine").status_code == 410
    voice_login(env, "spk01", ok=True)          # login source: not counted
    s = env.client.get(f"/admin/test-series?user_id={uid}").json()
    assert s["counts"] == {"genuine": 2, "wrong_digits": 0, "impostor": 0, "replay": 1}
    assert s["targets"] == env.service.cfg["auth"]["test_series"]["targets"]
    later = env.client.get(f"/admin/test-series?user_id={uid}&since={t0 + 1.5}").json()
    assert later["counts"]["genuine"] == 0 and later["counts"]["replay"] == 1
    assert env.client.get(f"/admin/test-series?user_id={uid + 9}").status_code == 404


def test_login_summary_counts_failures_between_logins(env: Env) -> None:
    create_user(env)
    for _ in range(2):
        voice_login(env, "spk01", ok=False)
        env.clock.t += 1
    assert voice_login(env, "spk01", ok=True).status_code == 200
    first_ok = env.clock()
    me = env.client.get("/auth/me").json()
    assert (me["failed_since_last_login"], me["previous_login_at"]) == (2, None)
    env.clock.t += 10
    drop_user_session(env)
    voice_login(env, "spk01", ok=False)
    env.clock.t += 1
    assert voice_login(env, "spk01", ok=True).status_code == 200
    me = env.client.get("/auth/me").json()
    assert me["failed_since_last_login"] == 1
    assert me["previous_login_at"] == pytest.approx(first_ok)
    assert "score" not in str(me)
    assert env.client.get("/admin/me").json()["failed_since_last_login"] is None


def test_eval_tables_read_only(env: Env, tmp_path: Path) -> None:
    import json

    path = tmp_path / "tables.json"
    env.service.cfg["api"]["eval_tables_json"] = str(path)
    r = env.client.get("/admin/eval-tables")
    assert r.status_code == 404 and str(path) in r.json()["detail"]
    doc = {"default_language": "pl", "tables": {"pl": [{"key": "T1", "rows": [["a", "1,00"]]}]}}
    path.write_text(json.dumps(doc), encoding="utf-8")
    r = env.client.get("/admin/eval-tables")
    assert r.status_code == 200 and r.json() == {"path": str(path), "content": doc}
    env.client.cookies.delete(_cookies(env)[1])
    assert env.client.get("/admin/eval-tables").status_code == 401


@pytest.mark.parametrize("body", [{"name": "spk09"}, {"name": "spk09", "pin": ""}])
def test_new_user_requires_pin(env: Env, body: dict[str, str]) -> None:
    r = env.client.post("/admin/users", json={
        **body, "audio_base64": base64.b64encode(wav_bytes(220.0)).decode()})
    assert r.status_code == 422
    assert env.service.db.get_user_by_name("spk09") is None


# Enrollment quality: api.min_enroll_speech_seconds (VAD speech, not file length)

def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def _padded_tone(hz: float, tone_s: float, total_s: float, sr: int = 16000) -> bytes:
    """Tone of `tone_s` seconds inside `total_s` seconds of digital silence."""
    import io

    import numpy as np
    import soundfile as sf

    x = np.zeros(int(total_s * sr))
    t = np.arange(int(tone_s * sr)) / sr
    x[sr:sr + t.size] = 0.5 * np.sin(2 * np.pi * hz * t)
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _n_emb(env: Env, uid: int) -> int:
    return len(env.service.db.get_embeddings(uid, env.service.model_name))


def _audit(env: Env, action: str) -> list[dict[str, Any]]:
    return [a for a in env.client.get("/admin/audit").json()["items"] if a["action"] == action]


@pytest.mark.parametrize("audio", [_padded_tone(220.0, 1.0, 6.0)], ids=["short_speech_long_file"])
def test_enroll_speech_too_short_422(env: Env, audio: bytes) -> None:
    uid = create_user(env)
    r = env.client.post("/enroll?name=spk09", content=audio)
    assert r.status_code == 422 and r.json()["detail"].startswith("enrollment speech too short")
    r = env.client.post("/admin/users", json={"name": "spk09", "pin": PIN, "audio_base64": _b64(audio)})
    assert r.status_code == 422 and env.service.db.get_user_by_name("spk09") is None
    for action in ("samples", "reenroll"):
        r = env.client.post(f"/admin/users/{uid}/{action}", json={"audio_base64": _b64(audio)})
        assert r.status_code == 422, action
    assert _n_emb(env, uid) == 1
    assert env.client.get("/health").json()["min_enroll_speech_seconds"] == 1.5


def test_add_sample_and_reenroll(env: Env) -> None:
    uid = create_user(env)
    r = env.client.post(f"/admin/users/{uid}/samples", json={"audio_base64": _b64(wav_bytes(SPEAKER_A_HZ))})
    assert r.status_code == 200, r.text
    assert r.json()["n_embeddings"] == 2 == _n_emb(env, uid)
    assert r.json()["speech_seconds"] >= 1.5
    users = {u["id"]: u for u in env.client.get("/admin/users").json()}
    assert users[uid]["n_embeddings"] == 2
    a = _audit(env, "add_sample")[0]
    assert a["target"] == f"user:{uid}" and a["admin_login"] == "admin"

    env.service.db.add_embedding(uid, "other-model", [1.0, 0.0, 0.0], env.clock())
    r = env.client.post(f"/admin/users/{uid}/reenroll", json={"audio_base64": _b64(wav_bytes(SPEAKER_B_HZ))})
    assert r.status_code == 200, r.text
    assert r.json()["n_embeddings"] == 1 == _n_emb(env, uid) and r.json()["removed"] == 2
    assert len(env.service.db.get_embeddings(uid, "other-model")) == 1   # other models kept
    assert _audit(env, "reenroll")[0]["target"] == f"user:{uid}"
    # The new template is speaker B: B is accepted, A is rejected.
    assert voice_login(env, "spk01", ok=True, hz=SPEAKER_B_HZ).status_code == 200
    drop_user_session(env)
    assert voice_login(env, "spk01", ok=True, hz=SPEAKER_A_HZ).status_code == 401


def test_add_sample_unknown_user_and_bad_body(env: Env) -> None:
    r = env.client.post("/admin/users/999/samples", json={"audio_base64": _b64(wav_bytes(SPEAKER_A_HZ))})
    assert r.status_code == 404
    uid = create_user(env)
    assert env.client.post(f"/admin/users/{uid}/reenroll", json={"audio": "x"}).status_code == 422
    assert env.client.post(f"/admin/users/{uid}/reenroll",
                           json={"audio_base64": "%%%"}).status_code == 422
    assert _n_emb(env, uid) == 1 and not _audit(env, "reenroll")


# User enrollment requests (/auth/me/enroll-requests, /admin/enroll-requests)

REQ = "/auth/me/enroll-requests"


def _pin_session(env: Env, login: str = "spk01") -> None:
    for _ in range(3):
        voice_login(env, login, ok=False)
    r = env.client.post("/auth/pin", json={"login": login, "pin": PIN})
    assert r.status_code == 200 and r.json()["method"] == "pin"


def _sample(env: Env, hz: float = SPEAKER_A_HZ, audio: bytes | None = None) -> Any:
    return env.client.post(f"{REQ}/sample",
                           json={"audio_base64": _b64(wav_bytes(hz) if audio is None else audio)})


def _req_row(env: Env, rid: int) -> sqlite3.Row:
    return env.service.db.execute("SELECT * FROM enroll_requests WHERE id = ?", (rid,)).fetchone()


def _admin_list(env: Env, **query: Any) -> dict[str, Any]:
    r = env.client.get("/admin/enroll-requests", params=query)
    assert r.status_code == 200, r.text
    return r.json()


def test_pin_session_is_limited(env: Env) -> None:
    uid = create_user(env)
    _pin_session(env)
    assert env.client.get(REQ).json()["can_request"] is False
    before = env.service.db.get_user(uid)
    for r in (_sample(env), env.client.post(f"{REQ}/reenroll"),
              env.client.post("/auth/pin/change", json={"current_pin": PIN, "new_pin": NEW_PIN}),
              env.client.post("/auth/pin/change", json={"current_pin": "000111", "new_pin": NEW_PIN})):
        assert (r.status_code, r.json()["detail"]) == (403, "voice session required")
    assert _admin_list(env)["total"] == 0 and _n_emb(env, uid) == 1
    after = env.service.db.get_user(uid)   # PIN unchanged, the wrong one not counted
    assert (after["pin_hash"], after["pin_failures"]) == (before["pin_hash"], 0)
    assert env.client.get("/auth/me").status_code == 200   # own account and history stay readable
    assert env.client.get("/auth/me/attempts").status_code == 200
    env.client.post("/auth/logout")
    voice_login(env, "spk01", ok=True)   # the same user by voice has full rights
    assert env.client.post(f"{REQ}/reenroll").json()["status"] == "pending"
    assert env.client.post("/auth/pin/change", json={"current_pin": PIN, "new_pin": NEW_PIN}).status_code == 200


def test_pin_session_is_short(env: Env) -> None:
    create_user(env)
    _pin_session(env)
    minutes = float(env.service.cfg["auth"]["session"]["pin_ttl_minutes"])
    assert minutes == 5 and env.client.get("/auth/me").json()["expires_at"] == env.clock.t + 60 * minutes
    env.clock.t += 60 * minutes - 1
    assert env.client.get("/auth/me").status_code == 200
    env.clock.t += 2
    assert env.client.get("/auth/me").status_code == 401
    env.client.put("/admin/settings", json={"session_ttl_minutes": 2})   # never longer than a voice session
    _pin_session(env)
    assert env.client.get("/auth/me").json()["expires_at"] == env.clock.t + 120


def test_request_sample_below_threshold_rejected(env: Env) -> None:
    uid = create_user(env)
    assert voice_login(env, "spk01", ok=True).status_code == 200
    assert env.client.get(REQ).json()["can_request"] is True
    r = _sample(env, SPEAKER_B_HZ)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "rejected" and body["decided_at"] is not None
    assert "score" not in r.text and "threshold" not in r.text   # no scores for users
    row = _req_row(env, body["id"])
    assert row["embedding"] is None and row["score"] < row["threshold"]
    assert _n_emb(env, uid) == 1
    item = _admin_list(env)["items"][0]
    assert item["score"] == pytest.approx(row["score"]) and item["session_method"] == "voice"
    assert env.client.get(REQ).json()["pending"] is None
    assert _sample(env).json()["status"] == "pending"   # a rejected request does not block


def test_request_sample_speech_too_short_422(env: Env) -> None:
    create_user(env)
    voice_login(env, "spk01", ok=True)
    r = _sample(env, audio=_padded_tone(220.0, 1.0, 6.0))
    assert r.status_code == 422 and r.json()["detail"].startswith("enrollment speech too short")
    assert _admin_list(env)["total"] == 0


def test_second_pending_request_409(env: Env) -> None:
    create_user(env)
    voice_login(env, "spk01", ok=True)
    first = _sample(env)
    assert first.json()["status"] == "pending"
    for r in (_sample(env), env.client.post(f"{REQ}/reenroll")):
        assert (r.status_code, r.json()["detail"]) == (409, "a request is already pending")
    assert _admin_list(env)["total"] == 1 and _admin_list(env)["pending"] == 1
    assert env.client.get(REQ).json()["pending"]["id"] == first.json()["id"]


def test_approve_sample_adds_embedding(env: Env) -> None:
    uid = create_user(env)
    voice_login(env, "spk01", ok=True)
    rid = _sample(env).json()["id"]
    r = env.client.post(f"/admin/enroll-requests/{rid}/approve", json={"note": "ok"})
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "approved" and r.json()["n_embeddings"] == 2 == _n_emb(env, uid)
    assert {u["id"]: u for u in env.client.get("/admin/users").json()}[uid]["n_embeddings"] == 2
    row = _req_row(env, rid)
    assert row["embedding"] is None and row["decided_by"] is not None and row["note"] == "ok"
    assert env.client.post(f"/admin/enroll-requests/{rid}/approve").status_code == 409
    assert _n_emb(env, uid) == 2
    a = _audit(env, "enroll_request_approve")[0]
    assert a["target"] == f"user:{uid}" and a["admin_login"] == "admin"
    assert (a["old_value"]["n_embeddings"], a["new_value"]["n_embeddings"]) == (1, 2)
    c = _audit(env, "enroll_request_create")[0]
    assert c["new_value"]["kind"] == "add_sample" and c["new_value"]["session_method"] == "voice"
    assert env.client.get(REQ).json()["items"][0]["status"] == "approved"


def test_reject_request_keeps_template(env: Env) -> None:
    uid = create_user(env)
    voice_login(env, "spk01", ok=True)
    before = env.service.db.get_embeddings(uid, env.service.model_name)
    rid = _sample(env).json()["id"]
    r = env.client.post(f"/admin/enroll-requests/{rid}/reject", json={"note": "zły mikrofon"})
    assert r.status_code == 200 and r.json()["status"] == "rejected"
    after = env.service.db.get_embeddings(uid, env.service.model_name)
    assert len(after) == len(before) and all((a == b).all() for a, b in zip(after, before))
    assert _req_row(env, rid)["embedding"] is None
    assert env.client.get(REQ).json()["items"][0]["note"] == "zły mikrofon"
    assert env.client.post(f"/admin/enroll-requests/{rid}/reject").status_code == 409
    long_note = "x" * (int(env.service.cfg["auth"]["enroll_requests"]["note_max_length"]) + 1)
    rid2 = env.client.post(f"{REQ}/reenroll").json()["id"]
    assert env.client.post(f"/admin/enroll-requests/{rid2}/reject",
                           json={"note": long_note}).status_code == 422
    assert _audit(env, "enroll_request_reject")[0]["new_value"]["note"] == "zły mikrofon"


def test_request_expires(env: Env) -> None:
    uid = create_user(env)
    voice_login(env, "spk01", ok=True)
    rid = _sample(env).json()["id"]
    hours = float(env.service.cfg["auth"]["enroll_requests"]["expire_hours"])
    env.clock.t += hours * 3600 - 1   # sessions have expired: log in again
    assert env.client.post("/admin/login", json={"login": test_api.ADMIN_LOGIN,
                                                 "password": ADMIN_PASSWORD}).status_code == 200
    assert _admin_list(env, status="pending")["items"][0]["id"] == rid
    env.clock.t += 1
    assert voice_login(env, "spk01", ok=True).status_code == 200
    me = env.client.get(REQ).json()
    assert me["pending"] is None and me["items"][0]["status"] == "expired"
    row = _req_row(env, rid)
    assert row["embedding"] is None and row["decided_at"] == pytest.approx(row["expires_at"])
    assert env.client.post(f"/admin/enroll-requests/{rid}/approve").status_code == 409
    assert _n_emb(env, uid) == 1
    assert _audit(env, "enroll_request_expire")[0]["target"] == f"user:{uid}"
    assert env.client.post(f"{REQ}/reenroll").status_code == 200   # a new request is allowed


def test_reenroll_request_closed_by_station_reenroll(env: Env) -> None:
    uid = create_user(env)
    voice_login(env, "spk01", ok=True)
    rid = env.client.post(f"{REQ}/reenroll").json()["id"]
    r = env.client.post(f"/admin/enroll-requests/{rid}/approve")
    assert r.status_code == 409 and _req_row(env, rid)["status"] == "pending"
    r = env.client.post(f"/admin/users/{uid}/reenroll", json={"audio_base64": _b64(wav_bytes(SPEAKER_A_HZ))})
    assert r.status_code == 200, r.text
    row = _req_row(env, rid)
    assert row["status"] == "approved" and row["decided_by"] is not None
    assert _audit(env, "enroll_request_approve")[0]["new_value"]["via"] == "reenroll"
    # A pending sample request was checked against the replaced template: rejected.
    sid = _sample(env).json()["id"]
    env.client.post(f"/admin/users/{uid}/reenroll", json={"audio_base64": _b64(wav_bytes(SPEAKER_A_HZ))})
    assert _req_row(env, sid)["status"] == "rejected" and _n_emb(env, uid) == 1


def test_enroll_requests_access_control(env: Env) -> None:
    create_user(env)
    assert env.client.get(REQ).status_code == 401
    assert env.client.post(f"{REQ}/reenroll").status_code == 401
    voice_login(env, "spk01", ok=True)
    rid = env.client.post(f"{REQ}/reenroll").json()["id"]
    admin_paths = [("get", "/admin/enroll-requests"),
                   ("post", f"/admin/enroll-requests/{rid}/approve"),
                   ("post", f"/admin/enroll-requests/{rid}/reject")]
    admin_cookie = env.client.cookies.get(_cookies(env)[1])
    env.client.cookies.delete(_cookies(env)[1])
    for method, path in admin_paths:   # user session only
        assert getattr(env.client, method)(path).status_code == 403, path
    drop_user_session(env)
    for method, path in admin_paths:
        assert getattr(env.client, method)(path).status_code == 401, path
    env.client.cookies.set(_cookies(env)[1], admin_cookie)
    voice_login(env, "spk01", ok=True)
    header = env.service.cfg["auth"]["csrf_header"]
    del env.client.headers[header]
    for path in (f"{REQ}/sample", f"{REQ}/reenroll", f"/admin/enroll-requests/{rid}/approve",
                 f"/admin/enroll-requests/{rid}/reject"):
        r = env.client.post(path, json={})
        assert r.status_code == 403 and r.json()["detail"] == "missing CSRF header", path
    assert _req_row(env, rid)["status"] == "pending"


def test_enroll_requests_deleted_with_user(env: Env) -> None:
    uid = create_user(env)
    voice_login(env, "spk01", ok=True)
    env.client.post(f"{REQ}/reenroll")
    r = env.client.delete(f"/admin/users/{uid}")
    assert r.status_code == 200 and r.json()["deleted"]["enroll_requests"] == 1
    assert env.service.db.execute("SELECT COUNT(*) FROM enroll_requests").fetchone()[0] == 0


class _FixedCM:
    """Replay CM stub with a fixed score (the service calls score(audio) as in verify)."""

    def __init__(self, score: float) -> None:
        self.value = score

    def score(self, audio: Any) -> float:
        return self.value


def _enable_cm(env: Env, score: float, threshold: float = 0.5) -> None:
    env.service.replay, env.service.replay_threshold = _FixedCM(score), threshold


def _hides_reason(text: str) -> bool:
    return not any(w in text for w in ("score", "threshold", "cm", "replay", "speaker", "reason"))


def test_request_sample_rejected_by_cm(env: Env) -> None:
    uid = create_user(env)
    voice_login(env, "spk01", ok=True)
    _enable_cm(env, score=0.1)
    r = _sample(env)   # speaker A passes ECAPA, the CM rejects
    assert r.status_code == 200 and r.json()["status"] == "rejected"
    assert _hides_reason(r.text) and r.json()["note"] == "automatic: sample not accepted"
    row = _req_row(env, r.json()["id"])
    assert row["score"] >= row["threshold"] and row["cm_score"] == pytest.approx(0.1)
    assert (row["cm_threshold"], row["reject_reason"], row["embedding"]) == (0.5, "replay_cm", None)
    item = _admin_list(env)["items"][0]
    assert item["reject_reason"] == "replay_cm" and item["cm_score"] == pytest.approx(0.1)
    assert _hides_reason(env.client.get(REQ).text.replace("can_request", ""))
    _enable_cm(env, score=0.9)
    r = _sample(env)
    assert r.json()["status"] == "pending" and _req_row(env, r.json()["id"])["reject_reason"] is None
    assert _n_emb(env, uid) == 1


def test_rejected_samples_count_as_voice_failures(env: Env) -> None:
    uid = create_user(env)
    voice_login(env, "spk01", ok=True)
    bodies = [_sample(env, SPEAKER_B_HZ).json() for _ in range(2)]
    assert [b["attempts_remaining"] for b in bodies] == [2, 1]
    assert {b["next_step"] for b in bodies} == {"voice"}
    assert user_row(env, uid)["voice_failures"] == 2
    env.service.cfg["auth"]["enroll_requests"]["max_per_day"] = 10
    last = _sample(env, SPEAKER_B_HZ)
    assert last.status_code == 200
    assert (last.json()["next_step"], last.json()["attempts_remaining"]) == ("pin_required", 3)
    row = user_row(env, uid)
    assert (row["auth_state"], row["voice_failures"]) == ("pin_required", 3)
    assert env.client.get("/auth/me").status_code == 401    # session revoked, as after login fails
    assert env.client.post("/auth/voice/start", json={"login": "spk01"}).status_code == 403
    events = [r["event"] for r in env.service.db.execute(
        "SELECT event FROM auth_events WHERE user_id = ? ORDER BY id", (uid,)).fetchall()]
    assert events.count("sample_fail") == 3 and events[-1] == "pin_required"
    assert "voice_fail" not in events   # login statistics are not changed by sample requests
    assert _audit(env, "enroll_request_create")[0]["new_value"]["voice_failures"] == 3


def test_login_failures_and_sample_share_counter(env: Env) -> None:
    uid = create_user(env)
    voice_login(env, "spk01", ok=True)
    env.service.db.execute("UPDATE users SET voice_failures = 2 WHERE id = ?", (uid,))
    r = _sample(env, SPEAKER_B_HZ)
    assert r.json()["next_step"] == "pin_required"
    assert user_row(env, uid)["auth_state"] == "pin_required"


def test_request_daily_limit_429(env: Env) -> None:
    uid = create_user(env)
    voice_login(env, "spk01", ok=True)
    env.service.cfg["auth"]["enroll_requests"]["max_per_day"] = 2
    assert [_sample(env, SPEAKER_B_HZ).json()["status"] for _ in range(2)] == ["rejected"] * 2
    r = _sample(env, SPEAKER_B_HZ)
    assert (r.status_code, r.json()["detail"]) == (429, "too many requests today")
    assert env.client.post(f"{REQ}/reenroll").status_code == 429
    assert user_row(env, uid)["voice_failures"] == 2   # the refused request is not counted
    assert _admin_list(env)["total"] == 2
    env.clock.t += 86400.0
    assert voice_login(env, "spk01", ok=True).status_code == 200
    assert _sample(env).json()["status"] == "pending"
    assert env.client.get(REQ).json()["max_per_day"] == 2
