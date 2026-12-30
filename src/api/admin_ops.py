"""Admin operations: user management, attempt log, live statistics, settings and audit."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from src.api.auth import ACTIVE, LOGIN, PIN_EVENTS, AuthService, Principal
from src.api.enroll_requests import EnrollRequests
from src.api.service import OPERATOR_SOURCE, ApiError
from src.api.settings import SettingsError
from src.config import DEFAULT_CONFIG_PATH
from src.eval.live_stats import UNLABELED, aggregate, enrollment_stats
from src.eval.metrics import rate_with_ci

PROJECT_ROOT = DEFAULT_CONFIG_PATH.parent
# GET /admin/attempts?source= value for voice attempts logged before attempts.source existed
# (stored as NULL and never backfilled).
LEGACY_SOURCE = "pre_migration"
ALL_SOURCES = "all"

DELETE_WARNING = ("All voice attempts, PIN/auth events, sessions, challenges and embeddings of "
                  "this user were deleted by cascade; /stats, /stats.csv and live_stats no longer "
                  "include them. Export /stats.csv first to keep them.")

_PIN_IN = ", ".join(f"'{e}'" for e in PIN_EVENTS)
# Voice attempts and PIN attempts in one row shape for GET /admin/attempts.
_ATTEMPTS_UNION = f"""
SELECT 'voice' AS kind, a.id, a.user_id, u.name AS user_name, a.created_at, a.accepted,
       a.scenario, a.source, a.reject_reason, a.expected, a.recognized, a.digits_ok, a.score,
       a.threshold, a.score_ok, a.cm_score, a.cm_threshold, a.cm_ok, a.latency_s, a.git_commit,
       NULL AS event
FROM attempts a JOIN users u ON u.id = a.user_id
UNION ALL
SELECT 'pin', e.id, e.user_id, u.name, e.created_at,
       CASE WHEN e.event LIKE '%\\_ok' ESCAPE '\\' THEN 1 ELSE 0 END,
       NULL, CASE WHEN e.event LIKE 'pin\\_change%' ESCAPE '\\' THEN 'pin_change' ELSE '{LOGIN}' END,
       NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, e.event
FROM auth_events e JOIN users u ON u.id = e.user_id WHERE e.event IN ({_PIN_IN})
"""


class AdminOps:
    def __init__(self, auth: AuthService) -> None:
        self.auth, self.svc, self.db, self.cfg = auth, auth.svc, auth.db, auth.cfg
        self.requests = EnrollRequests(auth)

    def _user(self, user_id: int) -> Any:
        row = self.db.get_user(user_id)
        if row is None:
            raise ApiError(404, f"unknown user {user_id}")
        return row

    @staticmethod
    def _state(row: Any) -> dict[str, Any]:
        return {"auth_state": row["auth_state"], "voice_failures": int(row["voice_failures"]),
                "pin_failures": int(row["pin_failures"]), "locked_until": row["locked_until"]}

    # users

    def list_users(self) -> list[dict[str, Any]]:
        for r in self.db.execute("SELECT id FROM users").fetchall():
            with self.auth.user_lock(int(r["id"])):
                self.auth.normalize(int(r["id"]))
        rows = self.db.execute(f"""
            SELECT u.*, (SELECT COUNT(*) FROM embeddings e WHERE e.user_id = u.id
                         AND e.model_name = ?) AS n_emb,
                   (SELECT MAX(created_at) FROM attempts a WHERE a.user_id = u.id) AS last_voice,
                   (SELECT MAX(created_at) FROM auth_events e WHERE e.user_id = u.id
                    AND e.event IN ({_PIN_IN})) AS last_pin
            FROM users u ORDER BY u.id""", (self.svc.model_name,)).fetchall()
        out = []
        for r in rows:
            last = max(((r["last_voice"], "voice"), (r["last_pin"], "pin")),
                       key=lambda t: -1.0 if t[0] is None else t[0])
            out.append({"id": int(r["id"]), "name": r["name"], "created_at": r["created_at"],
                        **self._state(r), "has_pin": r["pin_hash"] is not None,
                        "n_embeddings": int(r["n_emb"]), "last_attempt_at": last[0],
                        "last_attempt_kind": None if last[0] is None else last[1]})
        return out

    def create_user(self, admin: Principal, name: str, pin: str, audio: bytes) -> dict[str, Any]:
        """Enrollment station: new user, free-speech enrollment (existing logic), PIN."""
        name = name.strip()
        if self.db.get_user_by_name(name) is not None:
            raise ApiError(409, "user already exists")
        problem = self.auth.pin_problem(pin)
        if problem:
            raise ApiError(422, problem)
        res = self.svc.enroll(name, audio)
        uid = int(res["user_id"])
        self.db.execute("UPDATE users SET pin_hash = ? WHERE id = ?",
                        (self.auth.hasher.hash(pin), uid))
        self.auth.audit(admin, "create_user", f"user:{uid}",
                        new={"name": name, "n_embeddings": res["n_embeddings"], "pin_set": True})
        return {**res, "pin_set": True}

    def add_sample(self, admin: Principal, user_id: int, audio: bytes) -> dict[str, Any]:
        """One more enrollment embedding (served model); the template stays their mean."""
        self._user(user_id)
        before = self.db.count_embeddings(user_id, self.svc.model_name)
        res = self.svc.add_sample(user_id, audio)
        self.auth.audit(admin, "add_sample", f"user:{user_id}", {"n_embeddings": before},
                        {"n_embeddings": res["n_embeddings"], "model_name": res["model_name"],
                         "speech_seconds": round(res["speech_seconds"], 1)})
        return res

    def reenroll(self, admin: Principal, user_id: int, audio: bytes) -> dict[str, Any]:
        """Replace the served model's embeddings of the user with one new embedding.

        Also closes the user's pending enrollment request (see EnrollRequests.on_reenroll).
        """
        self._user(user_id)
        res = self.svc.reenroll(user_id, audio)
        self.requests.on_reenroll(admin, user_id)
        self.auth.audit(admin, "reenroll", f"user:{user_id}", {"n_embeddings": res["removed"]},
                        {"n_embeddings": res["n_embeddings"], "model_name": res["model_name"],
                         "speech_seconds": round(res["speech_seconds"], 1)})
        return res

    def unlock(self, admin: Principal, user_id: int) -> dict[str, Any]:
        with self.auth.user_lock(user_id):
            row = self._user(user_id)
            self.auth.set_state(user_id, ACTIVE, 0, 0, None)
            self.auth.event(user_id, "unlocked")
            new = self._state(self.db.get_user(user_id))
        self.auth.audit(admin, "unlock_user", f"user:{user_id}", self._state(row), new)
        return {"user_id": user_id, **new}

    def reset_pin(self, admin: Principal, user_id: int, new_pin: str) -> dict[str, Any]:
        """New PIN chosen by the user at the station; PIN counter reset, sessions revoked."""
        with self.auth.user_lock(user_id):
            row = self._user(user_id)
            problem = self.auth.pin_problem(new_pin)
            if problem:
                raise ApiError(422, problem)
            self.db.execute("UPDATE users SET pin_hash = ?, pin_failures = 0 WHERE id = ?",
                            (self.auth.hasher.hash(new_pin), user_id))
            self.auth.revoke_user_sessions(user_id)
            self.auth.event(user_id, "pin_reset")
        self.auth.audit(admin, "reset_pin", f"user:{user_id}",
                        {"pin_set": row["pin_hash"] is not None}, {"pin_set": True})
        return {"user_id": user_id, "pin_set": True}

    def delete_user(self, admin: Principal, user_id: int) -> dict[str, Any]:
        row = self._user(user_id)
        extra = {t: int(self.db.execute(f"SELECT COUNT(*) FROM {t} WHERE user_id = ?",
                                        (user_id,)).fetchone()[0])
                 for t in ("auth_events", "sessions", "enroll_requests")}
        res = self.svc.delete_user(user_id)
        deleted = {**res["deleted"], **extra}
        self.auth.audit(admin, "delete_user", f"user:{user_id}",
                        {"name": row["name"], "deleted": deleted})
        return {"user_id": user_id, "deleted": deleted, "warning": DELETE_WARNING}

    # attempts

    def list_attempts(self, kind: str | None = None, user_id: int | None = None,
                      accepted: bool | None = None, scenario: str | None = None,
                      source: str | None = None, since: float | None = None,
                      until: float | None = None, limit: int | None = None,
                      offset: int = 0) -> dict[str, Any]:
        a = self.cfg["auth"]
        limit = int(a["attempts_page_default"]) if limit is None else limit
        if not 1 <= limit <= int(a["attempts_page_max"]) or offset < 0:
            raise ApiError(422, f"limit must be in [1, {a['attempts_page_max']}], offset >= 0")
        if kind not in (None, "voice", "pin"):
            raise ApiError(422, "kind must be voice or pin")
        where: list[str] = []
        params: list[Any] = []
        if source == LEGACY_SOURCE:
            where.append("source IS NULL")
            source = None
        for col, val in (("kind", kind), ("user_id", user_id), ("scenario", scenario),
                         ("source", source)):
            if val is not None:
                where.append(f"{col} = ?")
                params.append(val)
        if accepted is not None:
            where.append("accepted = ?")
            params.append(int(accepted))
        if since is not None:
            where.append("created_at >= ?")
            params.append(since)
        if until is not None:
            where.append("created_at < ?")
            params.append(until)
        cond = f"WHERE {' AND '.join(where)}" if where else ""
        total = int(self.db.execute(f"SELECT COUNT(*) FROM ({_ATTEMPTS_UNION}) {cond}",
                                    tuple(params)).fetchone()[0])
        rows = self.db.execute(
            f"SELECT * FROM ({_ATTEMPTS_UNION}) {cond} ORDER BY created_at DESC, kind, id DESC "
            "LIMIT ? OFFSET ?", (*params, limit, offset)).fetchall()
        return {"total": total, "limit": limit, "offset": offset,
                "items": [dict(r) for r in rows]}

    # statistics

    def _histograms(self, rows: list[Any], key: str) -> dict[str, Any]:
        groups: dict[str, list[float]] = {}
        for r in rows:
            if r[key] is not None:
                groups.setdefault(r["scenario"] or UNLABELED, []).append(float(r[key]))
        values = [v for vs in groups.values() for v in vs]
        if not values:
            return {"edges": [], "counts": {}}
        edges = np.histogram_bin_edges(values, bins=int(self.cfg["auth"]["stats_histogram_bins"]))
        return {"edges": edges.tolist(),
                "counts": {s: np.histogram(vs, edges)[0].tolist() for s, vs in groups.items()}}

    def daily(self, days: int, tz_offset_minutes: int,
              source: str = ALL_SOURCES) -> list[dict[str, Any]]:
        """Attempts per local day, oldest first.

        source: all = voice attempts of every source (pre-migration included) plus PIN logins;
        login = voice and PIN logins; operator = voice attempts of the operator console.
        tz_offset_minutes is the browser's Date.getTimezoneOffset() (UTC minus local).
        """
        shift = timedelta(minutes=-tz_offset_minutes)
        today = (datetime.fromtimestamp(self.auth.clock(), UTC) + shift).date()
        first = today - timedelta(days=days - 1)
        start = datetime(first.year, first.month, first.day, tzinfo=UTC) - shift
        out = {(first + timedelta(days=i)).isoformat(): {
            "voice_accepted": 0, "voice_rejected": 0, "pin_accepted": 0, "pin_rejected": 0}
            for i in range(days)}
        cond = {ALL_SOURCES: ("(kind = 'voice' OR source = ?)", (LOGIN,)),
                LOGIN: ("source = ?", (LOGIN,)),
                OPERATOR_SOURCE: ("kind = 'voice' AND source = ?", (OPERATOR_SOURCE,))}[source]
        rows = self.db.execute(
            f"SELECT kind, created_at, accepted FROM ({_ATTEMPTS_UNION}) "
            f"WHERE created_at >= ? AND {cond[0]}", (start.timestamp(), *cond[1])).fetchall()
        for r in rows:
            day = (datetime.fromtimestamp(float(r["created_at"]), UTC) + shift).date().isoformat()
            if day in out:
                out[day][f"{r['kind']}_{'accepted' if r['accepted'] else 'rejected'}"] += 1
        return [{"date": d, **c} for d, c in out.items()]

    def stats(self, days: int | None = None, tz_offset_minutes: int = 0,
              daily_source: str | None = None) -> dict[str, Any]:
        """Live acceptance per scenario plus login-policy counts (operator data, not a trial list)."""
        a = self.cfg["auth"]
        days = int(a["stats_days_default"]) if days is None else days
        sources = [str(s) for s in a["daily_sources"]]
        daily_source = sources[0] if daily_source is None else daily_source
        if not 1 <= days <= int(a["stats_days_max"]) or not -840 <= tz_offset_minutes <= 840:
            raise ApiError(422, f"days must be in [1, {a['stats_days_max']}], "
                                "tz_offset_minutes in [-840, 840]")
        if daily_source not in sources:
            raise ApiError(422, f"daily_source must be one of {sources}")
        level = float(self.cfg["eval"]["rate_ci"]["level"])

        def rate(k: int, n: int) -> dict[str, Any]:
            return rate_with_ci(k, n, level) if n else {"k": k, "n": 0, "rate": None, "ci": None}

        rows = self.db.list_attempts()
        ev = {r["event"]: int(r["n"]) for r in self.db.execute(
            "SELECT event, COUNT(*) AS n FROM auth_events GROUP BY event").fetchall()}
        login = [r for r in rows if r["source"] == LOGIN and r["score"] is not None]
        voice_ok, pin_ok = ev.get("voice_ok", 0), ev.get("pin_ok", 0)
        scored_cm = [r for r in rows if r["cm_score"] is not None]
        return {
            "note": "operator/live data; FAR/FRR/EER come only from the offline runs",
            "rate_ci_level": level,
            "rate_min_n": int(a["rate_min_n"]),
            **aggregate(rows, self.cfg["api"]["scenarios"]),
            "voice_login": rate(sum(int(r["accepted"]) for r in login), len(login)),
            "logins": {"voice": voice_ok, "pin": pin_ok,
                       "pin_fallback_rate": rate(pin_ok, voice_ok + pin_ok)},
            "pin_attempts": {"ok": pin_ok, "failed": ev.get("pin_fail", 0)},
            "pin_required": ev.get("pin_required", 0), "lockouts": ev.get("locked", 0),
            "cm_rejections": rate(sum(r["reject_reason"] == "replay_cm" for r in scored_cm),
                                  len(scored_cm)),
            "events": ev,
            "thresholds": {"speaker": self.svc.threshold, "cm": self.svc.replay_threshold},
            "histograms": {"speaker_score": self._histograms(rows, "score"),
                           "cm_score": self._histograms(rows, "cm_score")},
            "enrollment": enrollment_stats(self.db.list_enrollments()),
            "daily_source": daily_source,
            "daily": self.daily(days, tz_offset_minutes, daily_source),
        }

    def test_series(self, user_id: int, since: float | None = None) -> dict[str, Any]:
        """Operator attempts with a score per scenario for one user since `since` (test mode).

        Expired or refused challenges (no score) are not counted, as in RECORDING_PROTOCOL.md.
        """
        self._user(user_id)
        cond, params = "user_id = ? AND source = ? AND score IS NOT NULL", [user_id, OPERATOR_SOURCE]
        if since is not None:
            cond += " AND created_at >= ?"
            params.append(since)
        counts = {str(r["scenario"]): int(r["n"]) for r in self.db.execute(
            f"SELECT scenario, COUNT(*) AS n FROM attempts WHERE {cond} GROUP BY scenario",
            tuple(params)).fetchall()}
        targets = {str(k): int(v) for k, v in self.cfg["auth"]["test_series"]["targets"].items()}
        scenarios = [str(s) for s in self.cfg["api"]["scenarios"]]
        return {"user_id": user_id, "since": since, "targets": targets,
                "counts": {s: counts.get(s, 0) for s in scenarios}}

    # evaluation tables

    def eval_tables(self) -> dict[str, Any]:
        """Stored thesis tables (api.eval_tables_json), returned as written; nothing computed."""
        rel = str(self.cfg["api"]["eval_tables_json"])
        path = Path(rel) if Path(rel).is_absolute() else PROJECT_ROOT / rel
        if not path.is_file():
            raise ApiError(404, f"eval tables not found: {rel}")
        with open(path, encoding="utf-8") as fh:
            return {"path": rel, "content": json.load(fh)}

    # settings

    def biometric(self) -> dict[str, Any]:
        """Read-only: shown to the admin, never editable via the API."""
        s = self.svc
        return {"speaker_model": s.model_name, "speaker_threshold": s.threshold,
                "threshold_source": s.threshold_source, "asr_model": self.cfg["asr"]["model"],
                "replay_enabled": s.replay is not None, "cm_threshold": s.replay_threshold,
                "cm_model_path": self.cfg["api"]["replay"].get("model_path")
                if s.replay is not None else None,
                "challenge_ttl_seconds": float(self.cfg["api"]["challenge_ttl_seconds"]),
                "digit_string_length": int(self.cfg["challenge"]["digit_string_length"])}

    def get_settings(self) -> dict[str, Any]:
        st = self.auth.settings
        return {"values": st.get_all(), "defaults": st.defaults(), "ranges": st.ranges(),
                "biometric": self.biometric()}

    def put_settings(self, admin: Principal, changes: dict[str, Any]) -> dict[str, Any]:
        try:
            changed = self.auth.settings.update(changes, admin.id)
        except SettingsError as e:
            raise ApiError(422, str(e)) from None
        for key, old, new in changed:
            self.auth.audit(admin, "settings_change", key, old, new)
        return {**self.get_settings(), "changed": [k for k, _, _ in changed]}

    # audit

    def list_audit(self, limit: int | None = None, offset: int = 0,
                   action: str | None = None) -> dict[str, Any]:
        a = self.cfg["auth"]
        limit = int(a["audit_page_default"]) if limit is None else limit
        if not 1 <= limit <= int(a["audit_page_max"]) or offset < 0:
            raise ApiError(422, f"limit must be in [1, {a['audit_page_max']}], offset >= 0")
        cond, params = ("WHERE action = ?", (action,)) if action else ("", ())
        total = int(self.db.execute(f"SELECT COUNT(*) FROM audit_log {cond}",
                                    params).fetchone()[0])
        rows = self.db.execute(f"SELECT * FROM audit_log {cond} ORDER BY id DESC LIMIT ? OFFSET ?",
                               (*params, limit, offset)).fetchall()
        items = [{**dict(r), **{k: None if r[k] is None else json.loads(r[k])
                                for k in ("old_value", "new_value")}} for r in rows]
        return {"total": total, "limit": limit, "offset": offset, "items": items}
