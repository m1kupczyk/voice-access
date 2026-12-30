"""FastAPI app and routes.

Audio is sent as the raw request body (any format ffmpeg or libsndfile can decode) and is read
into memory only; multipart uploads are not used because Starlette spools large parts to disk.

Run: python -m src.api.main [--config data/rehearsal.yaml]
"""

from __future__ import annotations

import argparse
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response

from src.api.admin_ops import AdminOps
from src.api.auth import AuthService
from src.api.db import open_database
from src.api.routes_auth import AdminDep, build_router, csrf_guard
from src.api.schemas import (
    ChallengeResponse,
    DeleteResponse,
    EnrollResponse,
    HealthResponse,
    StatsResponse,
    TimingRequest,
    VerifyResponse,
)
from src.api.service import ApiError, VoiceAccessService, build_service
from src.config import DEFAULT_CONFIG_PATH, load_api_config, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# First path segments owned by the API: never answered with the SPA's index.html.
API_SEGMENTS = frozenset({"auth", "admin", "health", "challenge", "verify", "stats", "stats.csv",
                          "users", "enroll", "attempt-timing", "docs", "redoc", "openapi.json"})
NOT_BUILT_HTML = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>voice-access: frontend not built</title></head><body style="font-family:system-ui;
max-width:40rem;margin:3rem auto;padding:0 1rem"><h1>Frontend not built</h1>
<p>The API is running, but <code>{dist}</code> does not exist. Build the frontend once:</p>
<pre>cd frontend
npm ci
npm run build</pre><p>then reload this page. Dev mode: <code>npm run dev</code> in
<code>frontend/</code> (Vite proxies the API to this server).</p></body></html>"""


def frontend_dist(cfg: dict[str, Any]) -> Path:
    """api.frontend_dist, relative to the project root unless absolute."""
    p = Path(cfg["api"]["frontend_dist"])
    return p if p.is_absolute() else PROJECT_ROOT / p


async def timed_audio_body(request: Request, max_bytes: int) -> tuple[bytes, float]:
    """Body and the seconds spent reading it (upload time as the server sees it)."""
    t0 = time.perf_counter()
    data = await read_audio_body(request, max_bytes)
    return data, time.perf_counter() - t0


async def read_audio_body(request: Request, max_bytes: int) -> bytes:
    """Read the request body into memory, aborting once it exceeds `max_bytes`."""
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > max_bytes:
        raise ApiError(413, f"upload larger than {max_bytes} bytes")
    buf = bytearray()
    async for chunk in request.stream():
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise ApiError(413, f"upload larger than {max_bytes} bytes")
    return bytes(buf)


def create_app(
    cfg: dict[str, Any] | None = None, service: VoiceAccessService | None = None
) -> FastAPI:
    """Build the app; models are loaded once in the lifespan unless a service is injected."""
    cfg = cfg if cfg is not None else load_config()
    max_bytes = int(cfg["api"]["max_upload_bytes"])

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = service if service is not None else build_service(cfg)
        app.state.auth = AuthService(cfg, app.state.service)
        app.state.admin_ops = AdminOps(app.state.auth)
        try:
            yield
        finally:
            app.state.service.db.close()

    docs = {} if cfg["api"]["docs_enabled"] else {"docs_url": None, "redoc_url": None,
                                                  "openapi_url": None}
    app = FastAPI(title="voice-access", lifespan=lifespan, **docs)

    def svc(request: Request) -> VoiceAccessService:
        return request.app.state.service

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail, **exc.extra})

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Without the default 'input' echo: a malformed body may contain a PIN or password.
        errs = [{"loc": list(e.get("loc", ())), "msg": e.get("msg"), "type": e.get("type")}
                for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errs})

    app.include_router(build_router(cfg, read_audio_body, timed_audio_body))
    admin_write = [Depends(csrf_guard)]
    dist = frontend_dist(cfg).resolve()

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> dict[str, Any]:
        return {**svc(request).health(), "pin_policy": request.app.state.auth.pin_policy()}

    @app.post("/enroll", response_model=EnrollResponse, dependencies=admin_write)
    async def enroll(request: Request, admin: AdminDep,
                     name: str = Query(...)) -> dict[str, Any]:
        data = await read_audio_body(request, max_bytes)
        out = await run_in_threadpool(svc(request).enroll, name, data)
        request.app.state.auth.audit(admin, "enroll", f"user:{out['user_id']}",
                                     new={"name": out["name"], "n_embeddings": out["n_embeddings"]})
        return out

    # Operator console ("Tryb testowy") only: /verify returns scores, so both need an admin
    # session and the CSRF header; users log in via /auth/* (lockout, no scores).
    @app.get("/challenge", response_model=ChallengeResponse, dependencies=admin_write)
    async def challenge(request: Request, _: AdminDep,
                        user_id: int = Query(...)) -> dict[str, Any]:
        return await run_in_threadpool(svc(request).challenge, user_id)

    @app.post("/verify", response_model=VerifyResponse, dependencies=admin_write)
    async def verify(
        request: Request, _: AdminDep, user_id: int = Query(...), nonce: str = Query(...),
        scenario: str | None = Query(None),
    ) -> dict[str, Any]:
        data, receive_s = await timed_audio_body(request, max_bytes)
        return await run_in_threadpool(svc(request).verify, user_id, nonce, data, scenario,
                                       receive_s=receive_s)

    # Sent by the page after the result is shown. The one-time nonce identifies the attempt, so a
    # rejected user needs no session; the answer is the same whether or not anything was stored.
    @app.post("/attempt-timing", status_code=204, dependencies=admin_write)
    async def attempt_timing(request: Request, body: TimingRequest) -> Response:
        await run_in_threadpool(svc(request).report_timing, body.nonce,
                                body.model_dump(exclude={"nonce"}))
        return Response(status_code=204)

    @app.get("/stats", response_model=StatsResponse)
    async def stats(request: Request, _: AdminDep,
                    user_id: int | None = Query(None)) -> dict[str, Any]:
        return await run_in_threadpool(svc(request).stats, user_id)

    @app.get("/stats.csv")
    async def stats_csv(request: Request, admin: AdminDep,
                        user_id: int | None = Query(None)) -> Response:
        body = await run_in_threadpool(svc(request).stats_csv, user_id)
        request.app.state.auth.audit(admin, "export_attempts_csv",
                                     None if user_id is None else f"user:{user_id}")
        return Response(body, media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": 'attachment; filename="attempts.csv"'})

    @app.delete("/users/{user_id}", response_model=DeleteResponse, dependencies=admin_write)
    async def delete_user(request: Request, user_id: int,
                          admin: AdminDep) -> dict[str, Any]:
        out = await run_in_threadpool(svc(request).delete_user, user_id)
        request.app.state.auth.audit(admin, "delete_user", f"user:{user_id}",
                                     {"deleted": out["deleted"]})
        return out

    # Built SPA (frontend/dist): static files, index.html for client-side routes. Registered
    # last, so every API route above wins; unknown API paths stay JSON 404s.
    @app.get("/{path:path}", include_in_schema=False)
    async def spa(path: str) -> Response:
        if path.split("/", 1)[0] in API_SEGMENTS:
            return JSONResponse(status_code=404, content={"detail": "Not Found"})
        index_html = dist / "index.html"
        if not index_html.is_file():
            return HTMLResponse(NOT_BUILT_HTML.format(dist=dist), status_code=503)
        if path:
            target = (dist / path).resolve()
            if target.is_relative_to(dist) and target.is_file():
                return FileResponse(target)
            if "." in path.rsplit("/", 1)[-1]:  # missing asset: no HTML fallback
                return JSONResponse(status_code=404, content={"detail": "Not Found"})
        return FileResponse(index_html, headers={"Cache-Control": "no-cache"})

    return app


def main(argv: Sequence[str] | None = None) -> None:
    import uvicorn

    p = argparse.ArgumentParser(description="Voice access API")
    p.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="e.g. a rehearsal config")
    args = p.parse_args(argv)
    try:
        cfg = load_api_config(args.config)
        open_database(cfg).close()   # wrong key or unmigrated database: plain message, no models
    except ValueError as e:
        raise SystemExit(str(e)) from None
    print(f"config: {args.config}\ndatabase: {cfg['api']['db_path']}")
    uvicorn.run(create_app(cfg), host=cfg["api"]["host"], port=int(cfg["api"]["port"]))


if __name__ == "__main__":
    main()
