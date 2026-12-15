"""Demo "voice opens a resource": per-user files under api.protected_files.dir/<user_name>/.

A file is chosen by an opaque id from the user's own listing (SHA-256 of its name), never by a
path from the request; the resolved path must stay inside the user's directory (symlinks out
of it are neither listed nor served). With require_voice_session a session opened by PIN gets
403. Every download and every refused download is written to auth_events and audit_log.
Files are stored as they are (no encryption at rest, PLAN.md section 8). The per-attempt
verification decision is unchanged.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from src.api.auth import AuthService, Principal
from src.api.enroll_requests import VOICE_METHOD, VOICE_SESSION_REQUIRED
from src.api.service import ApiError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FILE_DOWNLOAD, FILE_DENIED = "file_download", "file_denied"   # auth_events and audit_log actions
FILE_NOT_FOUND = "file not found"


def file_id(name: str) -> str:
    """Opaque, stable id of a file name (hex SHA-256)."""
    return hashlib.sha256(name.encode("utf-8")).hexdigest()


class ProtectedFiles:
    def __init__(self, auth: AuthService) -> None:
        self.auth = auth
        c = auth.cfg["api"]["protected_files"]
        base = Path(c["dir"])
        self.base = (base if base.is_absolute() else PROJECT_ROOT / base).resolve()
        self.require_voice = bool(c["require_voice_session"])
        self.max_id = int(auth.cfg["api"]["max_name_length"])   # bound on a logged unknown id

    def _user_dir(self, user: Principal) -> Path | None:
        d = (self.base / user.name).resolve()
        return d if d.is_relative_to(self.base) and d != self.base and d.is_dir() else None

    def _files(self, user: Principal) -> dict[str, tuple[str, Path]]:
        """id -> (name, resolved path) of every regular file directly in the user's directory."""
        d = self._user_dir(user)
        if d is None:
            return {}
        out = {}
        for p in sorted(d.iterdir()):
            r = p.resolve()
            if r.is_relative_to(d) and r.is_file():
                out[file_id(p.name)] = (p.name, r)
        return out

    def _log(self, user: Principal, action: str, details: dict[str, Any]) -> None:
        self.auth.event(user.id, action)
        self.auth.audit(None, action, f"user:{user.id}", None,
                        {"session_method": user.method, **details})

    def _check_session(self, user: Principal, requested: str | None) -> None:
        if self.require_voice and user.method != VOICE_METHOD:
            if requested is not None:
                self._log(user, FILE_DENIED, {"file_id": requested[:self.max_id],
                                              "reason": VOICE_SESSION_REQUIRED})
            raise ApiError(403, VOICE_SESSION_REQUIRED)

    def list_files(self, user: Principal) -> dict[str, Any]:
        """403 in a PIN session (names are protected too; not logged: nothing was requested)."""
        self._check_session(user, None)
        items = []
        for fid, (name, p) in self._files(user).items():
            items.append({"id": fid, "name": name, "size": p.stat().st_size})
        return {"items": items, "require_voice_session": self.require_voice}

    def open_file(self, user: Principal, requested: str) -> tuple[str, Path]:
        """(name, path) of the user's file with this id; 403 (PIN session) or 404, both logged."""
        self._check_session(user, requested)
        hit = self._files(user).get(requested)
        d = self._user_dir(user)
        if hit is None or d is None or not hit[1].resolve().is_relative_to(d):
            self._log(user, FILE_DENIED, {"file_id": requested[:self.max_id],
                                          "reason": FILE_NOT_FOUND})
            raise ApiError(404, FILE_NOT_FOUND)
        name, path = hit
        self._log(user, FILE_DOWNLOAD, {"file": name, "size": path.stat().st_size})
        return name, path
