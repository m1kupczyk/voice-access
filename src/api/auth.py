"""Login policy on top of VoiceAccessService.verify: voice login, PIN fallback, lockout, sessions.

The per-attempt decision (CM, digits, ECAPA threshold) is VoiceAccessService.verify, unchanged.
This layer only counts its outcomes and keeps a server-side account state machine:

    active        --voice_max_attempts rejected voice attempts-->  pin_required
    pin_required  --pin_max_attempts wrong PINs-->                  locked
    locked        --lock_minutes elapsed (0: never) or admin unlock-->  active
    voice or PIN success: session created, counters reset, state active

Expired challenges, undecodable or silent uploads and reused nonces are not counted as failures.
Errors are generic and never reveal whether a login exists. A counted failure (or a voice
refusal to the client holding a login challenge) carries only the next step, the attempts left
and, when locked, locked_until; never a score.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from src.api.db import Database
from src.api.security import SecretHasher, new_token, pin_problem, token_digest
from src.api.service import ApiError, VoiceAccessService
from src.api.settings import SettingsStore

ACTIVE, PIN_REQUIRED, LOCKED = "active", "pin_required", "locked"
LOGIN = "login"                    # challenges.purpose and attempts.source of the login flow
FAILED = "authentication failed"
VOICE_UNAVAILABLE = "voice login not available"
VOICE_METHOD, PIN_METHOD = "voice", "pin"
VOICE_SESSION_REQUIRED = "voice session required"
PIN_EVENTS = ("pin_ok", "pin_fail", "pin_change_ok", "pin_change_fail")
# auth_events of login attempts -> (method, granted) for GET /auth/me/attempts
LOGIN_EVENTS = {"voice_ok": ("voice", True), "voice_fail": ("voice", False),
                "pin_ok": ("pin", True), "pin_fail": ("pin", False)}
STEP_VOICE, STEP_PIN, STEP_LOCKED = "voice", "pin_required", "locked"


class AuthError(ApiError):
    """Refusal of the login policy; extra fields (e.g. next_step) tell the client what to do."""


@dataclass(frozen=True)
class Principal:
    kind: str           # "user" | "admin"
    id: int
    name: str
    session_id: int
    method: str         # voice | pin | password
    expires_at: float


def _json(v: Any) -> str | None:
    return None if v is None else json.dumps(v, ensure_ascii=False, sort_keys=True)


def write_audit(db: Database, now: float, admin_id: int | None, admin_login: str | None,
                action: str, target: str | None = None, old: Any = None, new: Any = None) -> None:
    """Append one audit row; values must never contain a PIN or password."""
    db.execute("INSERT INTO audit_log (created_at, admin_id, admin_login, action, target, "
               "old_value, new_value) VALUES (?, ?, ?, ?, ?, ?, ?)",
               (now, admin_id, admin_login, action, target, _json(old), _json(new)))


def create_admin(db: Database, cfg: dict[str, Any], login: str, password: str,
                 now: float) -> int:
    """Insert an admin with an argon2id password hash (bootstrap CLI)."""
    a = cfg["auth"]
    login = login.strip()
    if not login or len(login) > int(cfg["api"]["max_name_length"]):
        raise ValueError("admin login must be 1..api.max_name_length characters")
    if len(password) < int(a["admin"]["password_min_length"]):
        raise ValueError(f"password must have at least {a['admin']['password_min_length']} "
                         "characters")
    if db.execute("SELECT 1 FROM admins WHERE login = ?", (login,)).fetchone() is not None:
        raise ValueError(f"admin {login!r} already exists")
    h = SecretHasher(a["password_hash"]).hash(password)
    cur = db.execute("INSERT INTO admins (login, password_hash, created_at) VALUES (?, ?, ?)",
                     (login, h, now))
    admin_id = int(cur.lastrowid)
    write_audit(db, now, admin_id, login, "create_admin", f"admin:{admin_id}",
                new={"login": login, "via": "cli"})
    return admin_id


class AuthService:
    """Account state, PIN fallback, lockout and sessions over the shared Database."""

    def __init__(self, cfg: dict[str, Any], service: VoiceAccessService,
                 clock: Callable[[], float] | None = None) -> None:
        a = cfg["auth"]
        self.cfg, self.svc, self.db = cfg, service, service.db
        self.clock = clock if clock is not None else service.clock
        self.hasher = SecretHasher(a["password_hash"])
        self.settings = SettingsStore(self.db, a["settings"], self.clock)
        self._locks: dict[int, threading.Lock] = {}
        self._locks_guard = threading.Lock()
        self._admin_lock = threading.Lock()

    def user_lock(self, user_id: int) -> threading.Lock:
        """Serializes state transitions of one account (check, verify, count)."""
        with self._locks_guard:
            return self._locks.setdefault(user_id, threading.Lock())

    # events and audit

    def event(self, user_id: int, event: str, attempt_id: int | None = None) -> None:
        self.db.execute("INSERT INTO auth_events (user_id, created_at, event, attempt_id) "
                        "VALUES (?, ?, ?, ?)", (user_id, self.clock(), event, attempt_id))

    def audit(self, admin: Principal | None, action: str, target: str | None = None,
              old: Any = None, new: Any = None) -> None:
        write_audit(self.db, self.clock(), None if admin is None else admin.id,
                    None if admin is None else admin.name, action, target, old, new)

    # account state

    def pin_problem(self, pin: str) -> str | None:
        s = self.settings.get_all()
        return pin_problem(pin, s["pin_length_min"], s["pin_length_max"], self.cfg["auth"]["pin"])

    def pin_policy(self) -> dict[str, Any]:
        """Active PIN rules for the client preview; the rejected list itself is not exposed."""
        s, rules = self.settings.get_all(), self.cfg["auth"]["pin"]
        return {"min_length": int(s["pin_length_min"]), "max_length": int(s["pin_length_max"]),
                "reject_repeated": bool(rules["reject_repeated"]),
                "reject_sequential": bool(rules["reject_sequential"]),
                "reject_common": len(rules["rejected"]) > 0}

    def set_state(self, user_id: int, state: str, voice_failures: int, pin_failures: int,
                  locked_until: float | None) -> None:
        self.db.execute("UPDATE users SET auth_state = ?, voice_failures = ?, pin_failures = ?, "
                        "locked_until = ? WHERE id = ?",
                        (state, voice_failures, pin_failures, locked_until, user_id))

    def _lock_account(self, row: sqlite3.Row, pin_failures: int) -> None:
        minutes = self.settings.get("lock_minutes")
        until = self.clock() + 60.0 * minutes if minutes > 0 else None
        uid = int(row["id"])
        self.set_state(uid, LOCKED, int(row["voice_failures"]), pin_failures, until)
        self.event(uid, "locked")
        self.revoke_user_sessions(uid)

    def normalize(self, user_id: int) -> sqlite3.Row | None:
        """Fresh user row after lock expiry and limits lowered by an admin are applied.

        Call with user_lock(user_id) held.
        """
        row = self.db.get_user(user_id)
        if row is None:
            return None
        s = self.settings.get_all()
        state = row["auth_state"]
        if state == LOCKED and row["locked_until"] is not None \
                and self.clock() >= float(row["locked_until"]):
            self.set_state(user_id, ACTIVE, 0, 0, None)
            self.event(user_id, "lock_expired")
        elif state == ACTIVE and int(row["voice_failures"]) >= s["voice_max_attempts"]:
            self.set_state(user_id, PIN_REQUIRED, int(row["voice_failures"]), 0, None)
            self.event(user_id, "pin_required")
        elif state == PIN_REQUIRED and int(row["pin_failures"]) >= s["pin_max_attempts"]:
            self._lock_account(row, int(row["pin_failures"]))
        else:
            return row
        return self.db.get_user(user_id)

    def next_step(self, row: sqlite3.Row) -> dict[str, Any]:
        """Client-facing state after a refusal: next step, attempts left, lock end (no scores).

        pin_required without a stored PIN cannot be completed by the user: reported as locked
        until an admin acts (locked_until None).
        """
        s = self.settings.get_all()
        if row["auth_state"] == ACTIVE:
            return {"next_step": STEP_VOICE,
                    "attempts_remaining": max(0, s["voice_max_attempts"]
                                              - int(row["voice_failures"]))}
        if row["auth_state"] == PIN_REQUIRED and row["pin_hash"]:
            return {"next_step": STEP_PIN,
                    "attempts_remaining": max(0, s["pin_max_attempts"]
                                              - int(row["pin_failures"]))}
        until = row["locked_until"] if row["auth_state"] == LOCKED else None
        return {"next_step": STEP_LOCKED, "attempts_remaining": 0,
                "locked_until": None if until is None else float(until)}

    def _pin_failure(self, row: sqlite3.Row, event: str) -> None:
        n = int(row["pin_failures"]) + 1
        uid = int(row["id"])
        self.db.execute("UPDATE users SET pin_failures = ? WHERE id = ?", (n, uid))
        self.event(uid, event)
        if n >= self.settings.get("pin_max_attempts"):
            self._lock_account(self.db.get_user(uid), n)

    # sessions

    def _create_session(self, method: str, user_id: int | None = None,
                        admin_id: int | None = None) -> tuple[str, float]:
        token = new_token(int(self.cfg["auth"]["session"]["token_bytes"]))
        now = self.clock()
        minutes = float(self.settings.get("session_ttl_minutes"))
        if method == PIN_METHOD:   # the PIN bypasses the voice check: short, limited session
            minutes = min(minutes, float(self.cfg["auth"]["session"]["pin_ttl_minutes"]))
        expires = now + 60.0 * minutes
        self.db.execute("INSERT INTO sessions (token_hash, user_id, admin_id, method, created_at, "
                        "expires_at) VALUES (?, ?, ?, ?, ?, ?)",
                        (token_digest(token), user_id, admin_id, method, now, expires))
        return token, expires

    @staticmethod
    def require_voice_session(user: Principal) -> None:
        """403 for a session opened with a PIN (PIN change, enrollment requests)."""
        if user.method != VOICE_METHOD:
            raise ApiError(403, VOICE_SESSION_REQUIRED)

    def session(self, token: str | None, kind: str) -> Principal | None:
        """Valid (not expired, not revoked) session of `kind` for this token, else None."""
        if not token:
            return None
        col, table, name = ("user_id", "users", "name") if kind == "user" \
            else ("admin_id", "admins", "login")
        r = self.db.execute(
            f"SELECT s.id AS sid, s.method, s.expires_at, t.id AS pid, t.{name} AS pname "
            f"FROM sessions s JOIN {table} t ON t.id = s.{col} "
            "WHERE s.token_hash = ? AND s.revoked_at IS NULL AND s.expires_at > ?",
            (token_digest(token), self.clock())).fetchone()
        if r is None:
            return None
        if kind == "user":  # a locked account keeps no session
            st = self.db.get_user(int(r["pid"]))
            if st is None or st["auth_state"] == LOCKED:
                return None
        return Principal(kind, int(r["pid"]), str(r["pname"]), int(r["sid"]), str(r["method"]),
                         float(r["expires_at"]))

    def logout(self, token: str | None) -> bool:
        if not token:
            return False
        cur = self.db.execute("UPDATE sessions SET revoked_at = ? WHERE token_hash = ? "
                              "AND revoked_at IS NULL", (self.clock(), token_digest(token)))
        return cur.rowcount == 1

    def revoke_user_sessions(self, user_id: int) -> None:
        self.db.execute("UPDATE sessions SET revoked_at = ? WHERE user_id = ? "
                        "AND revoked_at IS NULL", (self.clock(), user_id))

    # voice login

    def voice_start(self, login: str) -> dict[str, Any]:
        """Login challenge if the account is active and has an enrollment; else a generic 403."""
        user = self.db.get_user_by_name(login.strip())
        if user is None:
            raise AuthError(403, VOICE_UNAVAILABLE)
        uid = int(user["id"])
        with self.user_lock(uid):
            row = self.normalize(uid)
            if row is None or row["auth_state"] != ACTIVE \
                    or not self.db.count_embeddings(uid, self.svc.model_name):
                raise AuthError(403, VOICE_UNAVAILABLE)
            ch = self.svc.challenge(uid, purpose=LOGIN)
        return {k: ch[k] for k in ("nonce", "digits", "expires_at", "ttl_seconds")}

    def voice_verify(self, nonce: str, data: bytes,
                     scenario: str | None = None,
                     receive_s: float | None = None) -> tuple[str, dict[str, Any]]:
        """Existing verify on a login challenge; returns (session token, body) on acceptance."""
        ch = self.db.get_challenge(nonce)
        if ch is None or ch.purpose != LOGIN:
            raise AuthError(401, FAILED)
        uid = ch.user_id
        with self.user_lock(uid):
            row = self.normalize(uid)
            if row is None:
                raise AuthError(401, FAILED)
            if row["auth_state"] != ACTIVE:
                raise AuthError(401, FAILED, **self.next_step(row))
            try:
                res = self.svc.verify(uid, nonce, data, scenario, source=LOGIN, receive_s=receive_s)
            except ApiError as e:
                if e.status_code == 410:  # expired: not a failed attempt
                    self.event(uid, "voice_expired")
                    raise AuthError(410, "challenge expired", **self.next_step(row)) from None
                if e.status_code in (400, 413, 422):  # bad upload or label: not an attempt
                    raise
                raise AuthError(401, FAILED, **self.next_step(row)) from None
            attempt_id = int(res["attempt_id"])
            if res["accepted"]:
                self.set_state(uid, ACTIVE, 0, 0, None)
                self.event(uid, "voice_ok", attempt_id)
                token, expires = self._create_session(VOICE_METHOD, user_id=uid)
                return token, {"authenticated": True, "user_id": uid, "name": row["name"],
                               "method": "voice", "expires_at": expires}
            n = int(row["voice_failures"]) + 1
            self.db.execute("UPDATE users SET voice_failures = ? WHERE id = ?", (n, uid))
            self.event(uid, "voice_fail", attempt_id)
            if n >= self.settings.get("voice_max_attempts"):
                self.set_state(uid, PIN_REQUIRED, n, 0, None)
                self.event(uid, "pin_required")
            raise AuthError(401, FAILED, **self.next_step(self.db.get_user(uid)))

    # PIN

    def pin_login(self, login: str, pin: str) -> tuple[str, dict[str, Any]]:
        """PIN fallback, only in pin_required; every refusal is the same generic 401."""
        user = self.db.get_user_by_name(login.strip())
        if user is None:
            self.hasher.verify(None, pin)
            raise AuthError(401, FAILED)
        uid = int(user["id"])
        with self.user_lock(uid):
            row = self.normalize(uid)
            if row is None or row["auth_state"] != PIN_REQUIRED or not row["pin_hash"]:
                self.hasher.verify(None, pin)  # not counted: the PIN is not checked here
                raise AuthError(401, FAILED)
            if not self.hasher.verify(row["pin_hash"], pin):
                self._pin_failure(row, "pin_fail")
                # counted failure only: the caller already reached pin_required for this login
                raise AuthError(401, FAILED, **self.next_step(self.db.get_user(uid)))
            if self.hasher.needs_rehash(row["pin_hash"]):
                self.db.execute("UPDATE users SET pin_hash = ? WHERE id = ?",
                                (self.hasher.hash(pin), uid))
            self.set_state(uid, ACTIVE, 0, 0, None)
            self.event(uid, "pin_ok")
            token, expires = self._create_session(PIN_METHOD, user_id=uid)
        return token, {"authenticated": True, "user_id": uid, "name": row["name"],
                       "method": "pin", "expires_at": expires}

    def change_pin(self, user: Principal, current_pin: str, new_pin: str) -> None:
        """User logged in by voice changes the PIN; a wrong current PIN counts as a PIN failure."""
        self.require_voice_session(user)   # before the PIN is checked, so nothing is counted
        with self.user_lock(user.id):
            row = self.normalize(user.id)
            if row is None or row["auth_state"] == LOCKED:
                raise AuthError(401, FAILED)
            if not row["pin_hash"]:
                raise ApiError(409, "no PIN set; ask the administrator")
            problem = self.pin_problem(new_pin)
            if problem:
                raise ApiError(422, problem)
            if not self.hasher.verify(row["pin_hash"], current_pin):
                self._pin_failure(row, "pin_change_fail")
                after = self.db.get_user(user.id)
                if after["auth_state"] == LOCKED:
                    raise AuthError(401, FAILED, **self.next_step(after))
                left = self.settings.get("pin_max_attempts") - int(after["pin_failures"])
                raise AuthError(401, FAILED, attempts_remaining=max(0, left))
            self.db.execute("UPDATE users SET pin_hash = ?, pin_failures = 0 WHERE id = ?",
                            (self.hasher.hash(new_pin), user.id))
            self.event(user.id, "pin_change_ok")

    def login_summary(self, user: Principal) -> dict[str, Any]:
        """Failed login attempts (voice or PIN) between the previous and the current login.

        Current login = the last voice_ok/pin_ok event not later than this session's start;
        previous login = the success event before it (none: counted from the first event).
        Counts only, never scores or reasons.
        """
        ok = tuple(e for e, (_, granted) in LOGIN_EVENTS.items() if granted)
        fail = tuple(e for e, (_, granted) in LOGIN_EVENTS.items() if not granted)
        ok_in = ", ".join("?" for _ in ok)
        fail_in = ", ".join("?" for _ in fail)
        cur = self.db.execute(
            f"SELECT e.id FROM auth_events e JOIN sessions s ON s.id = ? "
            f"WHERE e.user_id = ? AND e.event IN ({ok_in}) AND e.created_at <= s.created_at "
            "ORDER BY e.id DESC LIMIT 1", (user.session_id, user.id, *ok)).fetchone()
        if cur is None:
            return {"failed_since_last_login": 0, "previous_login_at": None}
        prev = self.db.execute(
            f"SELECT id, created_at FROM auth_events WHERE user_id = ? AND event IN ({ok_in}) "
            "AND id < ? ORDER BY id DESC LIMIT 1", (user.id, *ok, int(cur["id"]))).fetchone()
        lo = 0 if prev is None else int(prev["id"])
        n = int(self.db.execute(
            f"SELECT COUNT(*) FROM auth_events WHERE user_id = ? AND event IN ({fail_in}) "
            "AND id > ? AND id < ?", (user.id, *fail, lo, int(cur["id"]))).fetchone()[0])
        return {"failed_since_last_login": n,
                "previous_login_at": None if prev is None else float(prev["created_at"])}

    def my_attempts(self, user: Principal, limit: int | None = None,
                    offset: int = 0) -> dict[str, Any]:
        """Own login history (time, method, granted); no scores, newest first."""
        a = self.cfg["auth"]
        limit = int(a["attempts_page_default"]) if limit is None else limit
        if not 1 <= limit <= int(a["attempts_page_max"]) or offset < 0:
            raise ApiError(422, f"limit must be in [1, {a['attempts_page_max']}], offset >= 0")
        marks = ", ".join("?" for _ in LOGIN_EVENTS)
        cond = f"WHERE user_id = ? AND event IN ({marks})"
        params = (user.id, *LOGIN_EVENTS)
        total = int(self.db.execute(f"SELECT COUNT(*) FROM auth_events {cond}",
                                    params).fetchone()[0])
        rows = self.db.execute(f"SELECT id, created_at, event FROM auth_events {cond} "
                               "ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                               (*params, limit, offset)).fetchall()
        items = [{"id": int(r["id"]), "created_at": float(r["created_at"]),
                  "method": LOGIN_EVENTS[r["event"]][0], "granted": LOGIN_EVENTS[r["event"]][1]}
                 for r in rows]
        return {"total": total, "limit": limit, "offset": offset, "items": items}

    # admin login

    def admin_login(self, login: str, password: str) -> tuple[str, dict[str, Any]]:
        a = self.cfg["auth"]["admin"]
        with self._admin_lock:
            row = self.db.execute("SELECT * FROM admins WHERE login = ?",
                                  (login.strip(),)).fetchone()
            now = self.clock()
            if row is None or (row["locked_until"] is not None and now < row["locked_until"]):
                self.hasher.verify(None, password)
                raise AuthError(401, FAILED)
            aid, name = int(row["id"]), str(row["login"])
            if not self.hasher.verify(row["password_hash"], password):
                n = int(row["failures"]) + 1
                locked = n >= int(a["max_attempts"])
                until = now + 60.0 * float(a["lock_minutes"]) if locked else row["locked_until"]
                self.db.execute("UPDATE admins SET failures = ?, locked_until = ? WHERE id = ?",
                                (0 if locked else n, until, aid))
                write_audit(self.db, now, aid, name, "admin_login_failed", f"admin:{aid}",
                            new={"failures": n, "locked": locked})
                raise AuthError(401, FAILED)
            if self.hasher.needs_rehash(row["password_hash"]):
                self.db.execute("UPDATE admins SET password_hash = ? WHERE id = ?",
                                (self.hasher.hash(password), aid))
            self.db.execute("UPDATE admins SET failures = 0, locked_until = NULL, "
                            "last_login_at = ? WHERE id = ?", (now, aid))
            token, expires = self._create_session("password", admin_id=aid)
            write_audit(self.db, now, aid, name, "admin_login", f"admin:{aid}")
        return token, {"authenticated": True, "admin_id": aid, "login": name,
                       "expires_at": expires}
