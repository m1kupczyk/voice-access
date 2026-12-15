"""User enrollment requests: one more voice sample or an in-person re-enrollment.

Policy (PLAN.md section 8): a sample request needs a session opened by voice and a recording
that passes the speaker check against the current template; it stores the embedding only,
never audio, and an admin approves it. A re-enrollment request carries no recording: the admin
re-enrolls the user at the station (POST /admin/users/{id}/reenroll), which approves it.
The per-attempt verification decision is unchanged.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from src.api.auth import AuthService, Principal
from src.api.db import blob_to_vector, vector_to_blob
from src.api.service import ApiError

ADD_SAMPLE, REENROLL = "add_sample", "reenroll"
PENDING, APPROVED, REJECTED, EXPIRED = "pending", "approved", "rejected", "expired"
STATUSES = (PENDING, APPROVED, REJECTED, EXPIRED)
VOICE_METHOD = "voice"

VOICE_SESSION_REQUIRED = "voice session required"
ALREADY_PENDING = "a request is already pending"
NOT_PENDING = "request is not pending"
REENROLL_AT_STATION = "re-enrollment requests are approved by re-enrolling the user at the station"
# Notes written by the server (the panel and the account page translate them).
AUTO_REJECT_NOTE = "automatic: sample did not pass verification"
SUPERSEDED_NOTE = "automatic: superseded by re-enrollment"

_PUBLIC = ("id", "kind", "status", "created_at", "expires_at", "decided_at", "note")


class EnrollRequests:
    def __init__(self, auth: AuthService) -> None:
        self.auth, self.svc, self.db = auth, auth.svc, auth.db
        self.cfg = auth.cfg["auth"]["enroll_requests"]

    # helpers

    def _now(self) -> float:
        return self.auth.clock()

    def _ttl(self) -> float:
        return 3600.0 * float(self.cfg["expire_hours"])

    def _note(self, note: str | None) -> str | None:
        note = (note or "").strip() or None
        if note is not None and len(note) > int(self.cfg["note_max_length"]):
            raise ApiError(422, f"note longer than {self.cfg['note_max_length']} characters")
        return note

    def _row(self, request_id: int) -> sqlite3.Row:
        r = self.db.execute("SELECT * FROM enroll_requests WHERE id = ?", (request_id,)).fetchone()
        if r is None:
            raise ApiError(404, f"unknown request {request_id}")
        return r

    def _insert(self, user: Principal, kind: str, status: str, **fields: Any) -> int:
        now = self._now()
        row = {"user_id": user.id, "kind": kind, "status": status, "session_method": user.method,
               "created_at": now, "expires_at": now + self._ttl(), **fields}
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        try:
            cur = self.db.execute(f"INSERT INTO enroll_requests ({cols}) VALUES ({marks})",
                                  tuple(row.values()))
        except sqlite3.IntegrityError:   # partial unique index: one pending request per user
            raise ApiError(409, ALREADY_PENDING) from None
        return int(cur.lastrowid)

    def _pending_of(self, user_id: int) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM enroll_requests WHERE user_id = ? AND status = ?",
                               (user_id, PENDING)).fetchone()

    def _close(self, request_id: int, status: str, admin_id: int | None, note: str | None,
               decided_at: float) -> bool:
        """pending -> status (embedding dropped); False if the request was no longer pending."""
        cur = self.db.execute(
            "UPDATE enroll_requests SET status = ?, decided_at = ?, decided_by = ?, note = ?, "
            "embedding = NULL WHERE id = ? AND status = ?",
            (status, decided_at, admin_id, note, request_id, PENDING))
        return cur.rowcount == 1

    def expire_due(self) -> int:
        """Mark pending requests past expires_at as expired (audited); return how many."""
        rows = self.db.execute(
            "SELECT id, user_id, kind, expires_at FROM enroll_requests "
            "WHERE status = ? AND expires_at <= ?", (PENDING, self._now())).fetchall()
        n = 0
        for r in rows:
            if self._close(int(r["id"]), EXPIRED, None, None, float(r["expires_at"])):
                self.auth.audit(None, "enroll_request_expire", f"user:{r['user_id']}",
                                {"request_id": int(r["id"]), "kind": r["kind"],
                                 "status": PENDING}, {"status": EXPIRED})
                n += 1
        return n

    @staticmethod
    def _public(r: sqlite3.Row) -> dict[str, Any]:
        """User view: no score, threshold or embedding."""
        return {k: r[k] for k in _PUBLIC}

    # user (/konto)

    def user_status(self, user: Principal) -> dict[str, Any]:
        self.expire_due()
        rows = self.db.execute(
            "SELECT * FROM enroll_requests WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (user.id, int(self.cfg["user_history"]))).fetchall()
        pending = next((r for r in rows if r["status"] == PENDING), None)
        return {"can_add_sample": user.method == VOICE_METHOD,
                "expire_hours": float(self.cfg["expire_hours"]),
                "pending": None if pending is None else self._public(pending),
                "items": [self._public(r) for r in rows]}

    def request_sample(self, user: Principal, audio: bytes) -> dict[str, Any]:
        """Voice session only; the sample must meet the enrollment speech minimum (422) and
        score >= the API threshold against the current template, else it is rejected at once."""
        if user.method != VOICE_METHOD:
            raise ApiError(403, VOICE_SESSION_REQUIRED)
        self.expire_due()
        if self._pending_of(user.id) is not None:
            raise ApiError(409, ALREADY_PENDING)
        emb, info = self.svc.sample_embedding(audio)
        score = self.svc.template_score(user.id, emb)
        threshold = self.svc.threshold
        ok = score >= threshold
        fields: dict[str, Any] = {"model_name": self.svc.model_name, "score": score,
                                  "threshold": threshold,
                                  "speech_seconds": info["speech_seconds"]}
        if ok:
            fields.update(dim=int(emb.size), embedding=vector_to_blob(emb))
        else:
            fields.update(decided_at=self._now(), note=AUTO_REJECT_NOTE)
        rid = self._insert(user, ADD_SAMPLE, PENDING if ok else REJECTED, **fields)
        self.auth.audit(None, "enroll_request_create", f"user:{user.id}", None,
                        {"request_id": rid, "kind": ADD_SAMPLE, "by": f"user:{user.name}",
                         "session_method": user.method, "status": PENDING if ok else REJECTED,
                         "score": round(score, 4), "threshold": threshold,
                         "speech_seconds": round(info["speech_seconds"], 1)})
        return self._public(self._row(rid))

    def request_reenroll(self, user: Principal) -> dict[str, Any]:
        """No recording: the admin re-enrolls the user in person at the station."""
        self.expire_due()
        rid = self._insert(user, REENROLL, PENDING)
        self.auth.audit(None, "enroll_request_create", f"user:{user.id}", None,
                        {"request_id": rid, "kind": REENROLL, "by": f"user:{user.name}",
                         "session_method": user.method, "status": PENDING})
        return self._public(self._row(rid))

    # admin

    def list_requests(self, status: str | None = None, limit: int | None = None,
             offset: int = 0) -> dict[str, Any]:
        self.expire_due()
        limit = int(self.cfg["page_default"]) if limit is None else limit
        if not 1 <= limit <= int(self.cfg["page_max"]) or offset < 0:
            raise ApiError(422, f"limit must be in [1, {self.cfg['page_max']}], offset >= 0")
        if status is not None and status not in STATUSES:
            raise ApiError(422, f"status must be one of {list(STATUSES)}")
        cond, params = ("WHERE r.status = ?", (status,)) if status else ("", ())
        total = int(self.db.execute(f"SELECT COUNT(*) FROM enroll_requests r {cond}",
                                    params).fetchone()[0])
        rows = self.db.execute(
            "SELECT r.id, r.user_id, u.name AS user_name, r.kind, r.status, r.model_name, r.score, "
            "r.threshold, r.speech_seconds, r.session_method, r.created_at, r.expires_at, "
            "r.decided_at, r.decided_by, a.login AS decided_by_login, r.note "
            "FROM enroll_requests r JOIN users u ON u.id = r.user_id "
            f"LEFT JOIN admins a ON a.id = r.decided_by {cond} "
            "ORDER BY (r.status = 'pending') DESC, r.created_at DESC, r.id DESC LIMIT ? OFFSET ?",
            (*params, limit, offset)).fetchall()
        pending = int(self.db.execute("SELECT COUNT(*) FROM enroll_requests WHERE status = ?",
                                      (PENDING,)).fetchone()[0])
        return {"total": total, "limit": limit, "offset": offset, "pending": pending,
                "items": [dict(r) for r in rows]}

    def approve(self, admin: Principal, request_id: int, note: str | None = None) -> dict[str, Any]:
        """add_sample: append the stored embedding with the admin add-sample code path."""
        note = self._note(note)
        self.expire_due()
        r = self._row(request_id)
        if r["kind"] == REENROLL:
            raise ApiError(409, REENROLL_AT_STATION)
        if r["status"] != PENDING:
            raise ApiError(409, NOT_PENDING)
        if r["model_name"] != self.svc.model_name:
            raise ApiError(409, f"request embedding is for {r['model_name']}, "
                                f"served model is {self.svc.model_name}")
        uid = int(r["user_id"])
        emb = blob_to_vector(r["embedding"], int(r["dim"]))
        before = len(self.db.get_embeddings(uid, self.svc.model_name))
        with self.db.transaction():
            if not self._close(request_id, APPROVED, admin.id, note, self._now()):
                raise ApiError(409, NOT_PENDING)
            res = self.svc.store_sample(uid, emb, {"speech_seconds": float(r["speech_seconds"])})
        self.auth.audit(admin, "enroll_request_approve", f"user:{uid}",
                        {"request_id": request_id, "status": PENDING, "n_embeddings": before},
                        {"status": APPROVED, "n_embeddings": res["n_embeddings"],
                         "model_name": res["model_name"], "note": note})
        return {**self._public(self._row(request_id)), "user_id": uid,
                "n_embeddings": res["n_embeddings"]}

    def reject(self, admin: Principal, request_id: int, note: str | None = None) -> dict[str, Any]:
        """Either kind; the template is unchanged and a stored embedding is dropped."""
        note = self._note(note)
        self.expire_due()
        r = self._row(request_id)
        if not self._close(request_id, REJECTED, admin.id, note, self._now()):
            raise ApiError(409, NOT_PENDING)
        self.auth.audit(admin, "enroll_request_reject", f"user:{r['user_id']}",
                        {"request_id": request_id, "kind": r["kind"], "status": PENDING},
                        {"status": REJECTED, "note": note})
        return {**self._public(self._row(request_id)), "user_id": int(r["user_id"])}

    def on_reenroll(self, admin: Principal, user_id: int) -> None:
        """After POST /admin/users/{id}/reenroll: approve a pending re-enrollment request and
        reject a pending sample request (it was checked against the replaced template)."""
        self.expire_due()
        r = self._pending_of(user_id)
        if r is None:
            return
        status, note = (APPROVED, None) if r["kind"] == REENROLL else (REJECTED, SUPERSEDED_NOTE)
        if self._close(int(r["id"]), status, admin.id, note, self._now()):
            self.auth.audit(admin, f"enroll_request_{'approve' if status == APPROVED else 'reject'}",
                            f"user:{user_id}",
                            {"request_id": int(r["id"]), "kind": r["kind"], "status": PENDING},
                            {"status": status, "note": note, "via": "reenroll"})
