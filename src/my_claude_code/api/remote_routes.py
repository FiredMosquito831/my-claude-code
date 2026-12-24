"""HTTP and WebSocket routes for Remote Control (/rc) and Admin RC controls (/admin/api/rc)."""

import asyncio
import contextlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from my_claude_code.application.catalogue_snapshot import current_catalogue_records
from my_claude_code.application.remote_ports import (
    PtySubscriberOverflow,
    RemoteConflictError,
    RemoteControlError,
    RemoteDisabledError,
    RemoteForbiddenError,
    RemoteLimitError,
    RemoteNotFoundError,
    RemoteSessionPort,
)
from my_claude_code.config.constants import RC_REASONING_EFFORT_VALUES
from my_claude_code.config.model_overrides import current_model_overrides
from my_claude_code.config.model_refs import (
    configured_chat_model_refs,
    parse_provider_type,
)
from my_claude_code.config.settings import get_settings
from my_claude_code.core.tier_refs import (
    GLOBAL_TIER_SETTINGS,
    TIER_LABELS,
    TIER_ORDER,
    tier_ref,
)

from .admin_routes import commit_preferred_surface, require_loopback_admin
from .model_admin import (
    INHERIT_SENTINEL,
    MODEL_SCOPE,
    PROVIDER_SCOPE,
    speakable_surfaces,
)
from .remote_auth import RemoteAuthError, RemoteAuthManager

REMOTE_STATIC_DIR = Path(__file__).parent / "remote_static"

_ALLOWED_STATIC_FILES: dict[str, tuple[str, str]] = {
    "remote.css": ("remote.css", "text/css; charset=utf-8"),
    "remote.js": ("remote.js", "application/javascript; charset=utf-8"),
}
_ALLOWED_VENDOR_FILES: dict[str, tuple[str, str]] = {
    "xterm.js": ("vendor/xterm.js", "application/javascript; charset=utf-8"),
    "xterm.css": ("vendor/xterm.css", "text/css; charset=utf-8"),
    "addon-fit.js": ("vendor/addon-fit.js", "application/javascript; charset=utf-8"),
}

_DISABLED_HTML = (
    "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
    "<meta name='viewport' content='width=device-width,initial-scale=1'>"
    "<title>MCC Remote Control Disabled</title>"
    "<style>body{font-family:system-ui,sans-serif;background:#0b1120;color:#e2e8f0;"
    "display:grid;place-items:center;min-height:100vh;margin:0;padding:24px}"
    ".box{max-width:440px;background:#111827;border:1px solid #1e293b;"
    "border-radius:14px;padding:24px}h1{font-size:18px;margin:0 0 10px}"
    "p{color:#94a3b8;line-height:1.5;margin:0}</style></head>"
    "<body><div class='box'><h1>Remote Control is disabled</h1>"
    "<p>Enable <code>RC_ENABLED</code> in the local Admin Dashboard "
    "(&rarr; Remote Control) to use <code>/rc</code>.</p></div></body></html>"
)

remote_router = APIRouter(tags=["remote-control"])
admin_rc_router = APIRouter(
    prefix="/admin/api/rc",
    tags=["admin-remote-control"],
    dependencies=[Depends(require_loopback_admin)],
)


def _auth_manager(request_or_ws: Request | WebSocket) -> RemoteAuthManager:
    app = request_or_ws.app
    manager = getattr(app.state, "rc_auth", None)
    if manager is None:
        manager = RemoteAuthManager()
        app.state.rc_auth = manager
    return manager


def _remote_port(request_or_ws: Request | WebSocket) -> RemoteSessionPort:
    services = getattr(request_or_ws.app.state, "services", None)
    remote: RemoteSessionPort | None = (
        getattr(services, "remote", None) if services else None
    )
    if remote is None:
        raise HTTPException(
            status_code=503,
            detail="Remote Control runtime is not initialized.",
        )
    return remote


def _require_enabled_remote(request: Request) -> RemoteSessionPort:
    remote = _remote_port(request)
    if not remote.is_enabled():
        raise HTTPException(
            status_code=503,
            detail="Remote Control is disabled. Enable RC_ENABLED in Admin -> Remote Control.",
        )
    return remote


def _translate_remote_error(exc: RemoteControlError) -> HTTPException:
    if isinstance(exc, RemoteDisabledError):
        return HTTPException(status_code=503, detail=str(exc))
    if isinstance(exc, RemoteForbiddenError):
        return HTTPException(status_code=403, detail=str(exc))
    if isinstance(exc, RemoteNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, RemoteLimitError):
        return HTTPException(status_code=429, detail=str(exc))
    if isinstance(exc, RemoteConflictError):
        return HTTPException(status_code=409, detail=str(exc))
    return HTTPException(status_code=400, detail=str(exc))


# ----------------------------------------------------------- Pydantic models --


class PairTokenRequest(BaseModel):
    label: str = Field(default="Mobile Device", max_length=80)


class PairExchangeRequest(BaseModel):
    token: str = Field(min_length=1, max_length=256)
    label: str = Field(default="", max_length=80)


class TunnelStartRequest(BaseModel):
    mode: str | None = Field(default=None, max_length=32)


class CreateSessionRequest(BaseModel):
    harness: str = Field(min_length=1, max_length=64)
    cwd: str = Field(min_length=1, max_length=1024)
    title: str = Field(default="", max_length=160)
    prompt: str = Field(default="", max_length=100_000)
    permission_mode: str | None = Field(default=None, max_length=32)
    model: str | None = Field(default=None, max_length=160)
    create_worktree: bool = False
    driver_mode: str = Field(default="auto", max_length=32)
    external_session_id: str | None = Field(default=None, max_length=256)
    fork_session: bool = False
    server_url: str | None = Field(default=None, max_length=512)
    cols: int = Field(default=120, ge=20, le=500)
    rows: int = Field(default=36, ge=5, le=200)
    detached: bool = True


class RegisterSidecarRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    harness: str = Field(min_length=1, max_length=64)
    cwd: str = Field(min_length=1, max_length=1024)
    host: str = Field(default="127.0.0.1", min_length=1, max_length=64)
    port: int = Field(ge=1, le=65535)
    secret: str = Field(min_length=16, max_length=512)
    pid: int | None = None
    sidecar_pid: int | None = None
    title: str = Field(default="", max_length=160)
    permission_mode: str | None = Field(default=None, max_length=32)
    model: str | None = Field(default=None, max_length=160)
    origin: str = Field(default="cli_rc", max_length=32)


class ImportSessionRequest(BaseModel):
    external_session_id: str = Field(min_length=1, max_length=256)
    harness: str = Field(min_length=1, max_length=64)
    cwd: str = Field(default="", max_length=1024)
    title: str = Field(default="", max_length=160)
    permission_mode: str | None = Field(default=None, max_length=32)
    model: str | None = Field(default=None, max_length=160)
    fork_session: bool = False
    create_worktree: bool = False
    driver_mode: str = Field(default="auto", max_length=32)
    server_url: str | None = Field(default=None, max_length=512)


class TerminalAttachRequest(BaseModel):
    cols: int = Field(default=120, ge=20, le=500)
    rows: int = Field(default=36, ge=5, le=200)


class MessageRequest(BaseModel):
    text: str = Field(min_length=1, max_length=100_000)


class ModeUpdateRequest(BaseModel):
    mode: str = Field(min_length=1, max_length=32)


class ModelUpdateRequest(BaseModel):
    model: str = Field(min_length=1, max_length=160)


class ApprovalRequest(BaseModel):
    approval_id: str = Field(min_length=1, max_length=128)
    decision: str = Field(min_length=1, max_length=32)
    updated_input: Mapping[str, Any] | None = None
    answers: Mapping[str, Any] | None = None
    message: str = Field(default="", max_length=1000)


class ForkSessionRequest(BaseModel):
    title: str = Field(default="", max_length=160)


class ProxyControlsRequest(BaseModel):
    model: str | None = Field(default=None, max_length=160)
    reasoning_effort: str | None = Field(default=None, max_length=32)
    preferred_surface: str | None = Field(default=None, max_length=32)
    preferred_surface_scope: str = Field(default=PROVIDER_SCOPE, max_length=16)
    preferred_surface_key: str | None = Field(default=None, max_length=200)


class PushSubscriptionKeys(BaseModel):
    p256dh: str = Field(min_length=1, max_length=512)
    auth: str = Field(min_length=1, max_length=256)


class PushSubscribeRequest(BaseModel):
    endpoint: str = Field(min_length=1, max_length=2048)
    keys: PushSubscriptionKeys


class PushUnsubscribeRequest(BaseModel):
    endpoint: str = Field(min_length=1, max_length=2048)


# ------------------------------------------------------- Admin RC endpoints --


@admin_rc_router.get("/status")
async def admin_rc_status(request: Request) -> dict[str, Any]:
    remote = _remote_port(request)
    snapshot = await remote.status_snapshot()
    snapshot["tunnels"] = await remote.inspect_tunnels()
    return snapshot


@admin_rc_router.post("/pair-token")
async def admin_rc_pair_token(
    request: Request, body: PairTokenRequest | None = None
) -> dict[str, Any]:
    remote = _remote_port(request)
    auth = _auth_manager(request)
    label = body.label if body is not None else "Mobile Device"
    record = auth.issue_pairing_token(label=label)
    tunnels = await remote.inspect_tunnels()
    base_url = str(tunnels.get("recommended_url") or tunnels.get("local_url") or "/rc")
    sep = "&" if "?" in base_url else "?"
    encoded = quote(record.token, safe="")
    pair_url = f"{base_url}{sep}pair={encoded}"
    local_base = str(tunnels.get("local_url") or "/rc")
    local_pair_url = f"{local_base}{sep}pair={encoded}"
    qr_svg = remote.generate_qr_svg(pair_url)
    return {
        "token": record.token,
        "label": record.label,
        "pair_url": pair_url,
        "local_pair_url": local_pair_url,
        "expires_in_seconds": 60,
        "expires_at": record.expires_at_epoch,
        "qr_svg": qr_svg,
    }


@admin_rc_router.get("/devices")
def admin_rc_devices(request: Request) -> dict[str, Any]:
    remote = _remote_port(request)
    return {"devices": remote.list_devices()}


@admin_rc_router.post("/devices/revoke-all")
def admin_rc_revoke_all(request: Request) -> dict[str, Any]:
    remote = _remote_port(request)
    revoked = remote.revoke_all_devices()
    return {"revoked": revoked}


@admin_rc_router.post("/devices/{device_id}/revoke")
def admin_rc_revoke_device(request: Request, device_id: str) -> dict[str, Any]:
    remote = _remote_port(request)
    revoked = remote.revoke_device(device_id)
    if not revoked:
        raise HTTPException(
            status_code=404, detail="Device not found or already revoked"
        )
    return {"revoked": True, "device_id": device_id}


@admin_rc_router.post("/tunnel/start")
async def admin_rc_tunnel_start(
    request: Request, body: TunnelStartRequest | None = None
) -> dict[str, Any]:
    remote = _remote_port(request)
    mode = body.mode if body is not None else None
    try:
        return await remote.start_tunnel(mode)
    except RemoteControlError as exc:
        raise _translate_remote_error(exc) from exc


@admin_rc_router.post("/tunnel/stop")
async def admin_rc_tunnel_stop(request: Request) -> dict[str, Any]:
    remote = _remote_port(request)
    return await remote.stop_tunnel()


@admin_rc_router.get("/sessions")
def admin_rc_sessions(request: Request) -> dict[str, Any]:
    remote = _remote_port(request)
    return {"sessions": remote.list_sessions()}


@admin_rc_router.post("/sessions/{session_id}/stop")
async def admin_rc_stop_session(request: Request, session_id: str) -> dict[str, Any]:
    remote = _remote_port(request)
    try:
        return await remote.stop_session(session_id)
    except RemoteControlError as exc:
        raise _translate_remote_error(exc) from exc


@admin_rc_router.get("/sidecars")
def admin_rc_list_sidecars(request: Request) -> dict[str, Any]:
    remote = _remote_port(request)
    sidecars = remote.list_sidecars()
    return {"count": len(sidecars), "sidecars": sidecars}


@admin_rc_router.post("/sidecars/register")
async def admin_rc_register_sidecar(
    request: Request, body: RegisterSidecarRequest
) -> dict[str, Any]:
    remote = _remote_port(request)
    try:
        session = await remote.register_external_sidecar(
            session_id=body.session_id,
            harness=body.harness,
            cwd=body.cwd,
            host=body.host,
            port=body.port,
            secret=body.secret,
            pid=body.pid,
            sidecar_pid=body.sidecar_pid,
            title=body.title,
            permission_mode=body.permission_mode,
            model=body.model,
            origin=body.origin,
        )
    except RemoteControlError as exc:
        raise _translate_remote_error(exc) from exc
    tunnels = await remote.inspect_tunnels()
    base_url = str(tunnels.get("recommended_url") or tunnels.get("local_url") or "/rc")
    local_base = str(tunnels.get("local_url") or "/rc")
    encoded_sid = quote(str(session["id"]), safe="")
    sep_rec = "&" if "?" in base_url else "?"
    sep_loc = "&" if "?" in local_base else "?"
    return {
        "session": session,
        "rc_url": f"{base_url}{sep_rec}session={encoded_sid}",
        "local_rc_url": f"{local_base}{sep_loc}session={encoded_sid}",
    }


# ----------------------------------------------------------- /rc PWA static --


@remote_router.get("/rc")
def rc_index(request: Request) -> Response:
    remote = _remote_port(request)
    if not remote.is_enabled():
        return HTMLResponse(content=_DISABLED_HTML, status_code=503)
    path = REMOTE_STATIC_DIR / "index.html"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Remote Control UI missing")
    return FileResponse(
        path,
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "no-store"},
    )


@remote_router.get("/rc/manifest.webmanifest")
def rc_manifest() -> Response:
    path = REMOTE_STATIC_DIR / "manifest.webmanifest"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Manifest missing")
    return FileResponse(
        path,
        media_type="application/manifest+json; charset=utf-8",
        headers={"Cache-Control": "no-store"},
    )


@remote_router.get("/rc/sw.js")
def rc_service_worker() -> Response:
    path = REMOTE_STATIC_DIR / "sw.js"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Service worker missing")
    return FileResponse(
        path,
        media_type="application/javascript; charset=utf-8",
        headers={"Cache-Control": "no-store", "Service-Worker-Allowed": "/rc"},
    )


@remote_router.get("/rc/assets/vendor/{filename}")
def rc_vendor_asset(filename: str) -> Response:
    spec = _ALLOWED_VENDOR_FILES.get(filename)
    if spec is None:
        raise HTTPException(status_code=404, detail="Asset not found")
    rel_path, media_type = spec
    path = REMOTE_STATIC_DIR / rel_path
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Asset not found")
    return FileResponse(path, media_type=media_type)


@remote_router.get("/rc/assets/{filename}")
def rc_asset(filename: str) -> Response:
    spec = _ALLOWED_STATIC_FILES.get(filename)
    if spec is None:
        raise HTTPException(status_code=404, detail="Asset not found")
    rel_path, media_type = spec
    path = REMOTE_STATIC_DIR / rel_path
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Asset not found")
    return FileResponse(
        path,
        media_type=media_type,
        headers={"Cache-Control": "no-store"},
    )


# -------------------------------------------------------------- /rc Auth API --


@remote_router.post("/rc/api/pair")
def rc_pair(request: Request, body: PairExchangeRequest) -> Response:
    remote = _require_enabled_remote(request)
    auth = _auth_manager(request)
    try:
        device, session_cookie, csrf_token = auth.redeem_pairing_token(
            token=body.token,
            label=body.label,
            request=request,
            remote=remote,
        )
    except RemoteAuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    response = JSONResponse(
        content={
            "authenticated": True,
            "device": device,
            "csrf_token": csrf_token,
        },
        headers={"Cache-Control": "no-store"},
    )
    auth.set_auth_cookies(
        response,
        request=request,
        session_cookie=session_cookie,
        csrf_token=csrf_token,
    )
    return response


@remote_router.post("/rc/api/logout")
def rc_logout(request: Request) -> Response:
    remote = _require_enabled_remote(request)
    auth = _auth_manager(request)
    device_id = auth.authenticate_request(request, remote)
    auth.require_csrf(request)
    remote.revoke_device(device_id)
    response = JSONResponse(
        content={"authenticated": False, "revoked": True},
        headers={"Cache-Control": "no-store"},
    )
    auth.clear_auth_cookies(response, request=request)
    return response


@remote_router.get("/rc/api/me")
def rc_me(request: Request) -> dict[str, Any]:
    remote = _require_enabled_remote(request)
    auth = _auth_manager(request)
    try:
        device_id = auth.authenticate_request(request, remote)
    except HTTPException:
        return {"authenticated": False, "enabled": True}
    return {
        "authenticated": True,
        "enabled": True,
        "device_id": device_id,
    }


# ---------------------------------------------------------- /rc Session API --


def _require_rc_read(request: Request) -> tuple[RemoteSessionPort, str]:
    remote = _require_enabled_remote(request)
    auth = _auth_manager(request)
    device_id = auth.authenticate_request(request, remote)
    return remote, device_id


def _require_rc_write(request: Request) -> tuple[RemoteSessionPort, str]:
    remote = _require_enabled_remote(request)
    auth = _auth_manager(request)
    device_id = auth.authenticate_request(request, remote)
    auth.require_csrf(request)
    return remote, device_id


@remote_router.get("/rc/api/harnesses")
def rc_harnesses(request: Request) -> dict[str, Any]:
    remote, _device_id = _require_rc_read(request)
    return {"harnesses": remote.list_harnesses()}


@remote_router.get("/rc/api/discovered-sessions")
def rc_discovered_sessions(
    request: Request, harness: str | None = Query(default=None)
) -> dict[str, Any]:
    remote, _device_id = _require_rc_read(request)
    try:
        return {"sessions": remote.list_discovered_sessions(harness=harness)}
    except RemoteControlError as exc:
        raise _translate_remote_error(exc) from exc


@remote_router.post("/rc/api/sessions/import")
async def rc_import_session(
    request: Request, body: ImportSessionRequest
) -> dict[str, Any]:
    remote, _device_id = _require_rc_write(request)
    try:
        session = await remote.import_session(
            external_session_id=body.external_session_id,
            harness=body.harness,
            cwd=body.cwd,
            title=body.title,
            permission_mode=body.permission_mode,
            model=body.model,
            fork_session=body.fork_session,
            create_worktree=body.create_worktree,
            driver_mode=body.driver_mode,
            server_url=body.server_url,
        )
        return {"session": session}
    except RemoteControlError as exc:
        raise _translate_remote_error(exc) from exc


@remote_router.get("/rc/api/fs/dirs")
def rc_fs_dirs(
    request: Request, path: str | None = Query(default=None)
) -> dict[str, Any]:
    remote, _device_id = _require_rc_read(request)
    try:
        return remote.list_allowed_dirs(path=path)
    except RemoteControlError as exc:
        raise _translate_remote_error(exc) from exc


@remote_router.get("/rc/api/sessions")
def rc_list_sessions(request: Request) -> dict[str, Any]:
    remote, _device_id = _require_rc_read(request)
    return {"sessions": remote.list_sessions()}


@remote_router.post("/rc/api/sessions")
async def rc_create_session(
    request: Request, body: CreateSessionRequest
) -> dict[str, Any]:
    remote, _device_id = _require_rc_write(request)
    try:
        session = await remote.create_session(
            harness=body.harness,
            cwd=body.cwd,
            title=body.title,
            prompt=body.prompt,
            permission_mode=body.permission_mode,
            model=body.model,
            create_worktree=body.create_worktree,
            driver_mode=body.driver_mode,
            external_session_id=body.external_session_id,
            fork_session=body.fork_session,
            server_url=body.server_url,
            cols=body.cols,
            rows=body.rows,
            detached=body.detached,
        )
        return {"session": session}
    except RemoteControlError as exc:
        raise _translate_remote_error(exc) from exc


@remote_router.post("/rc/api/sessions/{session_id}/terminal")
async def rc_ensure_terminal(
    request: Request,
    session_id: str,
    body: TerminalAttachRequest | None = None,
) -> dict[str, Any]:
    remote, _device_id = _require_rc_write(request)
    cols = body.cols if body is not None else 120
    rows = body.rows if body is not None else 36
    try:
        session = await remote.ensure_pty(session_id, cols=cols, rows=rows)
        return {"session": session}
    except RemoteControlError as exc:
        raise _translate_remote_error(exc) from exc


@remote_router.post("/rc/api/sessions/{session_id}/switch-pty")
async def rc_switch_to_pty(
    request: Request,
    session_id: str,
    body: TerminalAttachRequest | None = None,
) -> dict[str, Any]:
    remote, _device_id = _require_rc_write(request)
    cols = body.cols if body is not None else 120
    rows = body.rows if body is not None else 36
    try:
        session = await remote.switch_to_pty(session_id, cols=cols, rows=rows)
        return {"session": session}
    except RemoteControlError as exc:
        raise _translate_remote_error(exc) from exc


@remote_router.get("/rc/api/sessions/{session_id}")
def rc_get_session(
    request: Request,
    session_id: str,
    since_seq: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    remote, _device_id = _require_rc_read(request)
    try:
        session = remote.get_session(session_id)
        events = remote.get_events(session_id, since_seq=since_seq)
        return {"session": session, "events": events}
    except RemoteControlError as exc:
        raise _translate_remote_error(exc) from exc


@remote_router.post("/rc/api/sessions/{session_id}/message")
async def rc_send_message(
    request: Request, session_id: str, body: MessageRequest
) -> dict[str, Any]:
    remote, _device_id = _require_rc_write(request)
    try:
        return {"session": await remote.send_message(session_id, body.text)}
    except RemoteControlError as exc:
        raise _translate_remote_error(exc) from exc


@remote_router.post("/rc/api/sessions/{session_id}/interrupt")
async def rc_interrupt_session(request: Request, session_id: str) -> dict[str, Any]:
    remote, _device_id = _require_rc_write(request)
    try:
        return {"session": await remote.interrupt_session(session_id)}
    except RemoteControlError as exc:
        raise _translate_remote_error(exc) from exc


@remote_router.post("/rc/api/sessions/{session_id}/mode")
async def rc_set_mode(
    request: Request, session_id: str, body: ModeUpdateRequest
) -> dict[str, Any]:
    remote, _device_id = _require_rc_write(request)
    try:
        return {"session": await remote.set_permission_mode(session_id, body.mode)}
    except RemoteControlError as exc:
        raise _translate_remote_error(exc) from exc


@remote_router.post("/rc/api/sessions/{session_id}/model")
async def rc_set_model(
    request: Request, session_id: str, body: ModelUpdateRequest
) -> dict[str, Any]:
    remote, _device_id = _require_rc_write(request)
    try:
        return {"session": await remote.set_model(session_id, body.model)}
    except RemoteControlError as exc:
        raise _translate_remote_error(exc) from exc


@remote_router.post("/rc/api/sessions/{session_id}/approve")
async def rc_approve(
    request: Request, session_id: str, body: ApprovalRequest
) -> dict[str, Any]:
    remote, _device_id = _require_rc_write(request)
    try:
        approval = await remote.resolve_approval(
            session_id,
            body.approval_id,
            decision=body.decision,
            updated_input=body.updated_input,
            answers=body.answers,
            message=body.message,
        )
        return {"approval": approval}
    except RemoteControlError as exc:
        raise _translate_remote_error(exc) from exc


@remote_router.post("/rc/api/sessions/{session_id}/fork")
async def rc_fork_session(
    request: Request, session_id: str, body: ForkSessionRequest | None = None
) -> dict[str, Any]:
    remote, _device_id = _require_rc_write(request)
    try:
        session = await remote.fork_session(
            session_id, title=body.title if body is not None else ""
        )
        return {"session": session}
    except RemoteControlError as exc:
        raise _translate_remote_error(exc) from exc


@remote_router.get("/rc/api/sessions/{session_id}/diff")
async def rc_session_diff(request: Request, session_id: str) -> dict[str, Any]:
    remote, _device_id = _require_rc_read(request)
    try:
        return await remote.get_diff(session_id)
    except RemoteControlError as exc:
        raise _translate_remote_error(exc) from exc


@remote_router.get("/rc/api/sessions/{session_id}/telemetry")
async def rc_session_telemetry(request: Request, session_id: str) -> dict[str, Any]:
    remote, _device_id = _require_rc_read(request)
    try:
        return await remote.get_session_telemetry(session_id, emit_event=True)
    except RemoteControlError as exc:
        raise _translate_remote_error(exc) from exc


@remote_router.get("/rc/api/catalog")
async def rc_catalog(request: Request) -> dict[str, Any]:
    _remote, _device_id = _require_rc_read(request)
    services = getattr(request.app.state, "services", None)
    req_port = getattr(services, "requests", None) if services else None
    settings = (
        req_port.current_settings()
        if req_port is not None and hasattr(req_port, "current_settings")
        else get_settings()
    )
    overrides = current_model_overrides()
    records = (
        await current_catalogue_records(settings, req_port)
        if req_port is not None
        else {}
    )

    tiers: list[dict[str, Any]] = []
    for tier in TIER_ORDER:
        tref = tier_ref(tier)
        gs = GLOBAL_TIER_SETTINGS[tier]
        target = str(getattr(settings, gs.model_attr, "") or "").strip()
        tiers.append(
            {
                "id": tref,
                "label": f"{TIER_LABELS[tier]} ({tref})",
                "target": target or settings.model,
            }
        )

    models_out: list[dict[str, Any]] = []
    seen_refs: set[str] = set()
    multi_door_map: dict[str, dict[str, Any]] = {}

    def _register_provider_doors(provider_id: str) -> list[str]:
        if not provider_id:
            return []
        offered = [item.value for item in speakable_surfaces(provider_id)]
        if len(offered) >= 2 and provider_id not in multi_door_map:
            effective, scope, _mval, _pval = overrides.preferred_surface_detail(
                provider_id, provider_id
            )
            multi_door_map[provider_id] = {
                "provider_id": provider_id,
                "offered_surfaces": offered,
                "preferred_surface": effective or "",
                "preferred_surface_scope": scope,
            }
        return offered

    for record in records.values():
        if record.force_no_thinking:
            continue
        ref = record.provider_model_ref
        if ref in seen_refs:
            continue
        seen_refs.add(ref)
        pid = record.provider_id
        offered = _register_provider_doors(pid)
        effective_surface, surface_scope, _mv, _pv = (
            overrides.preferred_surface_detail(pid, ref)
            if len(offered) >= 2
            else (None, "", None, None)
        )
        models_out.append(
            {
                "id": ref,
                "gateway_id": record.gateway_id,
                "provider_id": pid,
                "display_name": record.display_name,
                "is_primary_route": record.is_primary_route,
                "offered_surfaces": offered if len(offered) >= 2 else [],
                "preferred_surface": effective_surface or "",
                "preferred_surface_scope": surface_scope,
            }
        )

    for cfg_ref in configured_chat_model_refs(settings):
        if cfg_ref.model_ref in seen_refs:
            continue
        seen_refs.add(cfg_ref.model_ref)
        pid = cfg_ref.provider_id
        offered = _register_provider_doors(pid)
        effective_surface, surface_scope, _mv, _pv = (
            overrides.preferred_surface_detail(pid, cfg_ref.model_ref)
            if len(offered) >= 2
            else (None, "", None, None)
        )
        models_out.append(
            {
                "id": cfg_ref.model_ref,
                "gateway_id": cfg_ref.model_ref,
                "provider_id": pid,
                "display_name": cfg_ref.model_ref,
                "is_primary_route": cfg_ref.model_ref == settings.model,
                "offered_surfaces": offered if len(offered) >= 2 else [],
                "preferred_surface": effective_surface or "",
                "preferred_surface_scope": surface_scope,
            }
        )

    return {
        "tiers": tiers,
        "models": models_out,
        "multi_door_providers": sorted(
            multi_door_map.values(), key=lambda item: str(item["provider_id"])
        ),
        "reasoning_efforts": list(RC_REASONING_EFFORT_VALUES),
        "default_model": settings.model,
    }


@remote_router.post("/rc/api/sessions/{session_id}/proxy-controls")
async def rc_proxy_controls(
    request: Request, session_id: str, body: ProxyControlsRequest
) -> dict[str, Any]:
    remote, _device_id = _require_rc_write(request)
    pref_info: dict[str, Any] | None = None
    if body.preferred_surface is not None:
        scope = body.preferred_surface_scope.strip().lower()
        raw_key = (body.preferred_surface_key or "").strip()
        if not raw_key:
            try:
                sess = remote.get_session(session_id)
            except RemoteControlError as exc:
                raise _translate_remote_error(exc) from exc
            candidate_model = (body.model or sess.get("model") or "").strip()
            raw_key = (
                candidate_model
                if scope == MODEL_SCOPE and "/" in candidate_model
                else (
                    str(sess.get("provider_id") or "").strip()
                    or parse_provider_type(candidate_model)
                )
            )
        if not raw_key:
            raise HTTPException(
                status_code=400,
                detail="preferred_surface_key is required when updating preferred wire endpoint",
            )
        clean_scope, clean_key, clean_surface = await asyncio.to_thread(
            commit_preferred_surface,
            scope=scope,
            key=raw_key,
            surface=body.preferred_surface,
        )
        pref_info = {
            "scope": clean_scope,
            "key": clean_key,
            "surface": clean_surface or INHERIT_SENTINEL,
            "global": True,
        }
    try:
        session = await remote.set_proxy_controls(
            session_id,
            model=body.model,
            reasoning_effort=body.reasoning_effort,
            preferred_surface_info=pref_info,
        )
        return {"session": session, "preferred_surface": pref_info}
    except RemoteControlError as exc:
        raise _translate_remote_error(exc) from exc


@remote_router.get("/rc/api/push/vapid-public-key")
def rc_push_vapid_public_key(request: Request) -> dict[str, Any]:
    remote, _device_id = _require_rc_read(request)
    try:
        return remote.vapid_public_key()
    except RemoteControlError as exc:
        raise _translate_remote_error(exc) from exc


@remote_router.post("/rc/api/push/subscribe")
def rc_push_subscribe(request: Request, body: PushSubscribeRequest) -> dict[str, Any]:
    remote, device_id = _require_rc_write(request)
    try:
        sub = remote.subscribe_push(
            endpoint=body.endpoint,
            p256dh=body.keys.p256dh,
            auth=body.keys.auth,
            device_id=device_id,
        )
        return {"subscribed": True, "subscription": sub}
    except RemoteControlError as exc:
        raise _translate_remote_error(exc) from exc


@remote_router.delete("/rc/api/push/subscribe")
async def rc_push_unsubscribe(
    request: Request,
    endpoint: str | None = Query(default=None),
) -> dict[str, Any]:
    remote, _device_id = _require_rc_write(request)
    target = (endpoint or "").strip()
    if not target:
        with contextlib.suppress(Exception):
            raw = await request.json()
            if isinstance(raw, Mapping) and isinstance(raw.get("endpoint"), str):
                target = raw["endpoint"].strip()
    if not target:
        raise HTTPException(status_code=400, detail="endpoint is required")
    try:
        removed = remote.unsubscribe_push(target)
        return {"unsubscribed": removed}
    except RemoteControlError as exc:
        raise _translate_remote_error(exc) from exc


@remote_router.post("/rc/api/push/test")
async def rc_push_test(request: Request) -> dict[str, Any]:
    remote, device_id = _require_rc_write(request)
    try:
        return await remote.send_test_push(device_id)
    except RemoteControlError as exc:
        raise _translate_remote_error(exc) from exc


@remote_router.post("/rc/api/sessions/{session_id}/stop")
async def rc_stop_session(request: Request, session_id: str) -> dict[str, Any]:
    remote, _device_id = _require_rc_write(request)
    try:
        return {"session": await remote.stop_session(session_id)}
    except RemoteControlError as exc:
        raise _translate_remote_error(exc) from exc


@remote_router.delete("/rc/api/sessions/{session_id}")
async def rc_delete_session(request: Request, session_id: str) -> dict[str, Any]:
    remote, _device_id = _require_rc_write(request)
    try:
        deleted = await remote.delete_session(session_id)
        return {"deleted": deleted}
    except RemoteControlError as exc:
        raise _translate_remote_error(exc) from exc


# ------------------------------------------------------------ /rc WebSockets --


@remote_router.websocket("/rc/ws/sessions/{session_id}")
async def rc_ws_session_events(
    websocket: WebSocket,
    session_id: str,
    since_seq: int = Query(default=0, ge=0),
) -> None:
    services = getattr(websocket.app.state, "services", None)
    remote: RemoteSessionPort | None = (
        getattr(services, "remote", None) if services else None
    )
    if remote is None or not remote.is_enabled():
        await websocket.close(code=1008)
        return
    auth = _auth_manager(websocket)
    device_id = auth.authenticate_websocket(websocket, remote)
    if not device_id:
        await websocket.close(code=1008)
        return
    try:
        remote.get_session(session_id)
    except RemoteControlError:
        await websocket.close(code=1008)
        return

    await websocket.accept()
    unregister = remote.register_ws_closer(
        device_id, lambda: websocket.close(code=1008)
    )

    async def _pump_events() -> None:
        async for event in remote.subscribe_events(session_id, since_seq=since_seq):
            await websocket.send_text(json.dumps(event, ensure_ascii=False))

    async def _pump_commands() -> None:
        while True:
            raw = await websocket.receive_text()
            try:
                cmd = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(cmd, dict):
                continue
            ctype = str(cmd.get("type") or "")
            if ctype == "ping":
                await websocket.send_text('{"kind":"pong"}')
            elif ctype == "message" and isinstance(cmd.get("text"), str):
                await remote.send_message(session_id, cmd["text"])
            elif ctype == "interrupt":
                await remote.interrupt_session(session_id)
            elif ctype == "approve" and isinstance(cmd.get("approval_id"), str):
                await remote.resolve_approval(
                    session_id,
                    cmd["approval_id"],
                    decision=str(cmd.get("decision") or "deny"),
                    updated_input=cmd.get("updated_input"),
                    answers=cmd.get("answers"),
                    message=str(cmd.get("message") or ""),
                )

    ev_task = asyncio.create_task(_pump_events())
    cmd_task = asyncio.create_task(_pump_commands())
    try:
        done, pending = await asyncio.wait(
            {ev_task, cmd_task}, return_when=asyncio.FIRST_COMPLETED
        )
        for task in pending:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        for task in done:
            with contextlib.suppress(
                WebSocketDisconnect, asyncio.CancelledError, Exception
            ):
                task.result()
    finally:
        unregister()


@remote_router.websocket("/rc/ws/sessions/{session_id}/pty")
async def rc_ws_session_pty(websocket: WebSocket, session_id: str) -> None:
    services = getattr(websocket.app.state, "services", None)
    remote: RemoteSessionPort | None = (
        getattr(services, "remote", None) if services else None
    )
    if remote is None or not remote.is_enabled():
        await websocket.close(code=1008)
        return
    auth = _auth_manager(websocket)
    device_id = auth.authenticate_websocket(websocket, remote)
    if not device_id:
        await websocket.close(code=1008)
        return
    try:
        remote.get_session(session_id)
    except RemoteControlError:
        await websocket.close(code=1008)
        return

    await websocket.accept()
    unregister = remote.register_ws_closer(
        device_id, lambda: websocket.close(code=1008)
    )

    async def _pump_pty_out() -> None:
        async for chunk in remote.subscribe_pty(session_id):
            await websocket.send_bytes(chunk)

    async def _pump_pty_in() -> None:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            raw_bytes = msg.get("bytes")
            if isinstance(raw_bytes, (bytes, bytearray)) and raw_bytes:
                await remote.pty_input(session_id, bytes(raw_bytes))
                continue
            raw_text = msg.get("text")
            if isinstance(raw_text, str) and raw_text:
                if raw_text.startswith("{"):
                    try:
                        frame = json.loads(raw_text)
                    except json.JSONDecodeError:
                        frame = None
                    if isinstance(frame, dict):
                        ftype = str(frame.get("type") or "")
                        if ftype == "resize":
                            await remote.pty_resize(
                                session_id,
                                int(frame.get("cols") or 120),
                                int(frame.get("rows") or 36),
                            )
                            continue
                        if ftype == "input" and isinstance(frame.get("data"), str):
                            await remote.pty_input(
                                session_id, frame["data"].encode("utf-8")
                            )
                            continue
                await remote.pty_input(session_id, raw_text.encode("utf-8"))

    out_task = asyncio.create_task(_pump_pty_out())
    in_task = asyncio.create_task(_pump_pty_in())
    try:
        done, pending = await asyncio.wait(
            {out_task, in_task}, return_when=asyncio.FIRST_COMPLETED
        )
        for task in pending:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        overflowed_stream = False
        for task in done:
            try:
                task.result()
            except PtySubscriberOverflow:
                # F-MEM-4: the viewer fell behind the bounded PTY queue; the
                # terminal output it missed is reported, not silently dropped.
                # The client reconnects on a non-1008 close and replays the
                # scrollback.
                overflowed_stream = True
            except WebSocketDisconnect, asyncio.CancelledError, Exception:
                pass
        if overflowed_stream:
            with contextlib.suppress(Exception):
                await websocket.close(code=1013)
    finally:
        unregister()
