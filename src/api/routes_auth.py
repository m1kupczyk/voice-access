"""Routes of the auth / admin layer: /auth/* (users) and /admin/* (admin session required).

Sessions: random token in an HttpOnly, SameSite=Strict cookie (Secure from config); only its
SHA-256 is stored. CSRF: SameSite plus a required custom header (auth.csrf_header) on every
state-changing request, which a cross-site form or a no-CORS fetch cannot set.
"""

from __future__ import annotations

import base64
import binascii
from collections.abc import Awaitable, Callable
from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import ValidationError

from src.api.admin_ops import AdminOps
from src.api.auth import AuthService, Principal
from src.api.enroll_requests import VOICE_METHOD, VOICE_SESSION_REQUIRED
from src.api.protected_files import ProtectedFiles
from src.api.schemas import (
    AdminCreateUserRequest,
    AdminLoginRequest,
    AdminLoginResponse,
    EnrollRequestNote,
    EnrollSampleRequest,
    LoginResponse,
    LoginStartRequest,
    LoginStartResponse,
    MeResponse,
    PinChangeRequest,
    PinLoginRequest,
    ResetPinRequest,
)
from src.api.service import ApiError

ReadBody = Callable[[Request, int], Awaitable[bytes]]


def _auth(request: Request) -> AuthService:
    return request.app.state.auth


def _ops(request: Request) -> AdminOps:
    return request.app.state.admin_ops


def _files(request: Request) -> ProtectedFiles:
    return request.app.state.files


def _cookie_names(request: Request) -> tuple[str, str]:
    s = _auth(request).cfg["auth"]["session"]
    return str(s["user_cookie"]), str(s["admin_cookie"])


def csrf_guard(request: Request) -> None:
    """403 unless the custom anti-CSRF header is present and non-empty."""
    if not request.headers.get(str(_auth(request).cfg["auth"]["csrf_header"]), "").strip():
        raise ApiError(403, "missing CSRF header")


def require_admin(request: Request) -> Principal:
    """401 without a valid admin session; 403 for a logged-in user who is not an admin."""
    auth = _auth(request)
    user_cookie, admin_cookie = _cookie_names(request)
    p = auth.session(request.cookies.get(admin_cookie), "admin")
    if p is not None:
        return p
    if auth.session(request.cookies.get(user_cookie), "user") is not None:
        raise ApiError(403, "admin session required")
    raise ApiError(401, "not authenticated")


def require_user(request: Request) -> Principal:
    p = _auth(request).session(request.cookies.get(_cookie_names(request)[0]), "user")
    if p is None:
        raise ApiError(401, "not authenticated")
    return p


AdminDep = Annotated[Principal, Depends(require_admin)]
UserDep = Annotated[Principal, Depends(require_user)]


def _set_session_cookie(request: Request, response: Response, name: str, token: str,
                        expires_at: float) -> None:
    auth = _auth(request)
    s = auth.cfg["auth"]["session"]
    response.set_cookie(name, token, max_age=max(0, int(expires_at - auth.clock())),
                        path=str(s["cookie_path"]), secure=bool(s["cookie_secure"]),
                        httponly=True, samesite="strict")


def _clear_cookie(request: Request, response: Response, name: str) -> None:
    s = _auth(request).cfg["auth"]["session"]
    response.delete_cookie(name, path=str(s["cookie_path"]), secure=bool(s["cookie_secure"]),
                           httponly=True, samesite="strict")


def _me(p: Principal) -> dict[str, Any]:
    return {"kind": p.kind, "id": p.id, "name": p.name, "method": p.method,
            "expires_at": p.expires_at}


def build_router(cfg: dict[str, Any], read_body: ReadBody) -> APIRouter:
    max_audio = int(cfg["api"]["max_upload_bytes"])
    max_create = int(cfg["auth"]["admin_create_max_body_bytes"])

    def _b64_audio(text: str) -> bytes:
        try:
            audio = base64.b64decode(text, validate=True)
        except (binascii.Error, ValueError):
            raise ApiError(422, "audio_base64 is not valid base64") from None
        if len(audio) > max_audio:
            raise ApiError(413, f"upload larger than {max_audio} bytes")
        return audio

    async def _sample_body(request: Request) -> bytes:
        raw = await read_body(request, max_create)
        try:
            body = EnrollSampleRequest.model_validate_json(raw)
        except ValidationError:
            raise ApiError(422, "body must be JSON {audio_base64}") from None
        return _b64_audio(body.audio_base64)

    csrf = [Depends(csrf_guard)]
    r = APIRouter()

    # users

    @r.post("/auth/voice/start", response_model=LoginStartResponse, dependencies=csrf)
    async def voice_start(request: Request, body: LoginStartRequest) -> dict[str, Any]:
        return await run_in_threadpool(_auth(request).voice_start, body.login)

    @r.post("/auth/voice/verify", response_model=LoginResponse, dependencies=csrf)
    async def voice_verify(request: Request, response: Response, nonce: str = Query(...),
                           scenario: str | None = Query(None)) -> dict[str, Any]:
        data = await read_body(request, max_audio)
        token, out = await run_in_threadpool(_auth(request).voice_verify, nonce, data, scenario)
        _set_session_cookie(request, response, _cookie_names(request)[0], token, out["expires_at"])
        return out

    @r.post("/auth/pin", response_model=LoginResponse, dependencies=csrf)
    async def pin_login(request: Request, response: Response,
                        body: PinLoginRequest) -> dict[str, Any]:
        token, out = await run_in_threadpool(_auth(request).pin_login, body.login,
                                             body.pin.get_secret_value())
        _set_session_cookie(request, response, _cookie_names(request)[0], token, out["expires_at"])
        return out

    @r.post("/auth/logout", dependencies=csrf)
    async def logout(request: Request, response: Response) -> dict[str, Any]:
        name = _cookie_names(request)[0]
        done = await run_in_threadpool(_auth(request).logout, request.cookies.get(name))
        _clear_cookie(request, response, name)
        return {"logged_out": done}

    @r.get("/auth/me", response_model=MeResponse)
    async def me(request: Request, user: UserDep) -> dict[str, Any]:
        summary = await run_in_threadpool(_auth(request).login_summary, user)
        return {**_me(user), **summary}

    @r.get("/auth/me/attempts")
    async def my_attempts(request: Request, user: UserDep, limit: int | None = Query(None),
                          offset: int = Query(0)) -> dict[str, Any]:
        return await run_in_threadpool(_auth(request).my_attempts, user, limit, offset)

    @r.post("/auth/pin/change", dependencies=csrf)
    async def pin_change(request: Request, body: PinChangeRequest,
                         user: UserDep) -> dict[str, Any]:
        await run_in_threadpool(_auth(request).change_pin, user,
                                body.current_pin.get_secret_value(),
                                body.new_pin.get_secret_value())
        return {"changed": True}

    @r.get("/auth/me/enroll-requests")
    async def my_enroll_requests(request: Request, user: UserDep) -> dict[str, Any]:
        return await run_in_threadpool(_ops(request).requests.user_status, user)

    @r.post("/auth/me/enroll-requests/sample", dependencies=csrf)
    async def my_sample_request(request: Request, user: UserDep) -> dict[str, Any]:
        if user.method != VOICE_METHOD:   # before reading the upload
            raise ApiError(403, VOICE_SESSION_REQUIRED)
        audio = await _sample_body(request)
        return await run_in_threadpool(_ops(request).requests.request_sample, user, audio)

    @r.post("/auth/me/enroll-requests/reenroll", dependencies=csrf)
    async def my_reenroll_request(request: Request, user: UserDep) -> dict[str, Any]:
        return await run_in_threadpool(_ops(request).requests.request_reenroll, user)

    # protected files (demo "voice opens a resource"; no CSRF header: read-only GETs)

    @r.get("/files")
    async def my_files(request: Request, user: UserDep) -> dict[str, Any]:
        return await run_in_threadpool(_files(request).list_files, user)

    @r.get("/files/{file_id}")
    async def my_file(request: Request, file_id: str, user: UserDep) -> FileResponse:
        name, path = await run_in_threadpool(_files(request).open_file, user, file_id)
        return FileResponse(path, filename=name, headers={"Cache-Control": "no-store"})

    # admin

    @r.post("/admin/login", response_model=AdminLoginResponse, dependencies=csrf)
    async def admin_login(request: Request, response: Response,
                          body: AdminLoginRequest) -> dict[str, Any]:
        token, out = await run_in_threadpool(_auth(request).admin_login, body.login,
                                             body.password.get_secret_value())
        _set_session_cookie(request, response, _cookie_names(request)[1], token, out["expires_at"])
        return out

    @r.post("/admin/logout", dependencies=csrf)
    async def admin_logout(request: Request, response: Response,
                           admin: AdminDep) -> dict[str, Any]:
        name = _cookie_names(request)[1]
        auth = _auth(request)
        done = await run_in_threadpool(auth.logout, request.cookies.get(name))
        auth.audit(admin, "admin_logout", f"admin:{admin.id}")
        _clear_cookie(request, response, name)
        return {"logged_out": done}

    @r.get("/admin/me", response_model=MeResponse)
    async def admin_me(admin: AdminDep) -> dict[str, Any]:
        return _me(admin)

    @r.get("/admin/users")
    async def admin_users(request: Request,
                          _: AdminDep) -> list[dict[str, Any]]:
        return await run_in_threadpool(_ops(request).list_users)

    @r.post("/admin/users", dependencies=csrf)
    async def admin_create_user(request: Request,
                                admin: AdminDep) -> dict[str, Any]:
        raw = await read_body(request, max_create)
        try:
            body = AdminCreateUserRequest.model_validate_json(raw)
        except ValidationError:
            raise ApiError(422, "body must be JSON {name, pin, audio_base64}") from None
        return await run_in_threadpool(_ops(request).create_user, admin, body.name,
                                       body.pin.get_secret_value(), _b64_audio(body.audio_base64))

    @r.post("/admin/users/{user_id}/samples", dependencies=csrf)
    async def admin_add_sample(request: Request, user_id: int,
                               admin: AdminDep) -> dict[str, Any]:
        audio = await _sample_body(request)
        return await run_in_threadpool(_ops(request).add_sample, admin, user_id, audio)

    @r.post("/admin/users/{user_id}/reenroll", dependencies=csrf)
    async def admin_reenroll(request: Request, user_id: int,
                             admin: AdminDep) -> dict[str, Any]:
        audio = await _sample_body(request)
        return await run_in_threadpool(_ops(request).reenroll, admin, user_id, audio)

    @r.post("/admin/users/{user_id}/unlock", dependencies=csrf)
    async def admin_unlock(request: Request, user_id: int,
                           admin: AdminDep) -> dict[str, Any]:
        return await run_in_threadpool(_ops(request).unlock, admin, user_id)

    @r.post("/admin/users/{user_id}/reset-pin", dependencies=csrf)
    async def admin_reset_pin(request: Request, user_id: int, body: ResetPinRequest,
                              admin: AdminDep) -> dict[str, Any]:
        return await run_in_threadpool(_ops(request).reset_pin, admin, user_id,
                                       body.new_pin.get_secret_value())

    @r.delete("/admin/users/{user_id}", dependencies=csrf)
    async def admin_delete_user(request: Request, user_id: int,
                                admin: AdminDep) -> dict[str, Any]:
        return await run_in_threadpool(_ops(request).delete_user, admin, user_id)

    @r.get("/admin/enroll-requests")
    async def admin_enroll_requests(request: Request, _: AdminDep,
                                    status: str | None = Query(None),
                                    limit: int | None = Query(None),
                                    offset: int = Query(0)) -> dict[str, Any]:
        return await run_in_threadpool(_ops(request).requests.list_requests, status, limit, offset)

    @r.post("/admin/enroll-requests/{request_id}/approve", dependencies=csrf)
    async def admin_approve_request(request: Request, request_id: int, admin: AdminDep,
                                    body: EnrollRequestNote | None = None) -> dict[str, Any]:
        note = None if body is None else body.note
        return await run_in_threadpool(_ops(request).requests.approve, admin, request_id, note)

    @r.post("/admin/enroll-requests/{request_id}/reject", dependencies=csrf)
    async def admin_reject_request(request: Request, request_id: int, admin: AdminDep,
                                   body: EnrollRequestNote | None = None) -> dict[str, Any]:
        note = None if body is None else body.note
        return await run_in_threadpool(_ops(request).requests.reject, admin, request_id, note)

    @r.get("/admin/attempts")
    async def admin_attempts(
        request: Request, _: AdminDep, kind: str | None = Query(None), user_id: int | None = Query(None),
        accepted: bool | None = Query(None), scenario: str | None = Query(None),
        source: str | None = Query(None), since: float | None = Query(None),
        until: float | None = Query(None), limit: int | None = Query(None),
        offset: int = Query(0),
    ) -> dict[str, Any]:
        return await run_in_threadpool(_ops(request).list_attempts, kind, user_id, accepted,
                                       scenario, source, since, until, limit, offset)

    @r.get("/admin/stats")
    async def admin_stats(request: Request, _: AdminDep, days: int | None = Query(None),
                          tz_offset_minutes: int = Query(0),
                          daily_source: str | None = Query(None)) -> dict[str, Any]:
        return await run_in_threadpool(_ops(request).stats, days, tz_offset_minutes,
                                       daily_source)

    @r.get("/admin/test-series")
    async def admin_test_series(request: Request, _: AdminDep, user_id: int = Query(...),
                                since: float | None = Query(None)) -> dict[str, Any]:
        return await run_in_threadpool(_ops(request).test_series, user_id, since)

    @r.get("/admin/eval-tables")
    async def admin_eval_tables(request: Request, _: AdminDep) -> dict[str, Any]:
        return await run_in_threadpool(_ops(request).eval_tables)

    @r.get("/admin/settings")
    async def admin_get_settings(request: Request,
                                 _: AdminDep) -> dict[str, Any]:
        return await run_in_threadpool(_ops(request).get_settings)

    @r.put("/admin/settings", dependencies=csrf)
    async def admin_put_settings(request: Request, changes: Annotated[dict[str, Any], Body()],
                                 admin: AdminDep) -> dict[str, Any]:
        return await run_in_threadpool(_ops(request).put_settings, admin, changes)

    @r.get("/admin/audit")
    async def admin_audit(request: Request, _: AdminDep, limit: int | None = Query(None),
                          offset: int = Query(0),
                          action: str | None = Query(None)) -> dict[str, Any]:
        return await run_in_threadpool(_ops(request).list_audit, limit, offset, action)

    return r
