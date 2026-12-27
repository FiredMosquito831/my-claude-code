"""Pure FastAPI application factory."""

from collections.abc import Mapping
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exception_handlers import (
    http_exception_handler as starlette_http_exception_handler,
)
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from loguru import logger
from starlette.exceptions import HTTPException as StarletteHTTPException

from my_claude_code.application.errors import ApplicationError
from my_claude_code.config.admin.env_io import SettingsFileBusyError
from my_claude_code.config.admin.persistence import UnmarkedClearError
from my_claude_code.config.proxy_chains import ProxyChainsUnreadableError
from my_claude_code.core.anthropic import anthropic_error_payload
from my_claude_code.core.diagnostics import (
    redacted_exception_traceback,
    safe_exception_message,
)
from my_claude_code.core.gemini_api import gemini_error_payload
from my_claude_code.core.openai_common import openai_error_payload
from my_claude_code.core.trace import (
    extract_claude_session_id_from_headers,
    trace_event,
)
from my_claude_code.core.version import package_version

from .admin_affinity_routes import router as admin_affinity_router
from .admin_agent_install_routes import router as admin_agent_install_router
from .admin_cache import AdminNoStoreMiddleware, attach_admin_no_store
from .admin_claude_config_routes import router as admin_claude_config_router
from .admin_custom_routes import router as admin_custom_router
from .admin_desktop_app_routes import router as admin_desktop_app_router
from .admin_export_routes import router as admin_export_router
from .admin_harness_routes import router as admin_harness_router
from .admin_marketplace_routes import router as admin_marketplace_router
from .admin_mcp_media_routes import router as admin_mcp_media_router
from .admin_media_routes import router as admin_media_router
from .admin_proxy_routes import router as admin_proxy_router
from .admin_proxy_source_routes import router as admin_proxy_source_router
from .admin_raw_routes import router as admin_raw_router
from .admin_routes import router as admin_router
from .admin_server_routes import router as admin_server_router
from .admin_skill_routes import router as admin_skill_router
from .admin_usage_routes import router as admin_usage_router
from .admin_websearch_routes import router as admin_websearch_router
from .gemini_media_routes import router as gemini_media_router
from .gemini_routes import gemini_router
from .media_catalog_routes import router as media_catalog_router
from .media_mcp_http_routes import media_mcp_http_router
from .media_routes import router as media_router
from .media_video_routes import router as media_video_router
from .model_door_errors import (
    MODEL_DOOR_VALIDATION_STATUS,
    describe_validation_errors,
    model_door_validation_payload,
)
from .ports import ApiServices
from .rejected_request_log import describe_rejected_request, rejected_request_tracker
from .remote_routes import admin_rc_router, remote_router
from .request_errors import ordinary_application_error_response
from .request_ids import (
    RequestCorrelationMiddleware,
    attach_request_id_headers,
    get_request_id,
)
from .routes import router
from .validation_log import summarize_request_validation_body
from .websearch_mcp_routes import websearch_mcp_router
from .websearch_routes import websearch_router
from .wire_surfaces import (
    is_gemini_shaped,
    is_media_path,
    is_model_door,
    is_openai_shaped,
    is_websearch_rest_path,
    wire_api_for_path,
)

#: An HTTP refusal on a media route, as the OpenAI error ``type`` its client
#: reads; any other status is ``invalid_request_error``.
_OPENAI_HTTP_ERROR_TYPES: dict[int, str] = {
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
}


async def _model_door_validation_response(
    request: Request, exc: RequestValidationError, body: Any
) -> JSONResponse:
    """A model door's short 400 for a body it cannot accept, and its log line.

    RESUMED-SESSION-422 PR 2 (:mod:`.model_door_errors`): the door's own
    envelope naming each failing field and pydantic's reason, never the input,
    and one ``REJECTED REQUEST`` WARNING per client per window
    (:mod:`.rejected_request_log`). Total: it is already on a failure path.
    """
    reasons = describe_validation_errors(exc.errors())
    try:
        body_bytes = len(await request.body())
    except Exception:
        body_bytes = 0
    rejected_request_tracker().note_rejection(
        describe_rejected_request(
            request,
            status=MODEL_DOOR_VALIDATION_STATUS,
            reasons=reasons,
            body=body,
            body_bytes=body_bytes,
        )
    )
    return JSONResponse(
        status_code=MODEL_DOOR_VALIDATION_STATUS,
        content=model_door_validation_payload(
            request.url.path, reasons, request_id=get_request_id(request)
        ),
    )


def _websearch_rest_validation_response(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Convert Pydantic/JSON validation failures on REST websearch routes into HTTP 400."""

    reasons = describe_validation_errors(exc.errors())
    formatted = [
        f"{item.path}: {item.reason}" if item.path else item.reason for item in reasons
    ]
    message = "; ".join(formatted) if formatted else "Invalid request body"
    first_param = reasons[0].path or None if reasons else None
    payload = openai_error_payload(
        message=message,
        error_type="invalid_request_error",
        param=first_param,
    )
    payload["error"]["code"] = "invalid_request"
    response = JSONResponse(
        status_code=MODEL_DOOR_VALIDATION_STATUS,
        content=payload,
    )
    attach_request_id_headers(
        response,
        request_id=get_request_id(request),
        path=request.url.path,
    )
    return response


def create_app(services: ApiServices) -> FastAPI:
    """Create the HTTP adapter around explicitly supplied runtime services."""
    app = FastAPI(title="Claude Code Proxy", version=package_version())
    app.state.services = services
    # 8.8.0: the client's own inbound body rides on the correlation middleware,
    # because that is the one place an ASGI body can be observed without
    # consuming it. No flag is passed: the middleware asks the live setting on
    # every request (``config.logging_config.inbound_capture_enabled``, which
    # ``configure_raw_diagnostics`` keeps current), so a Save reaches a running
    # server without a restart and a test can pin the value on the class.
    app.add_middleware(RequestCorrelationMiddleware)
    app.add_middleware(AdminNoStoreMiddleware)

    # 7.121.0: before ``admin_router``, whose ``/admin/api/requests/{request_id}``
    # would otherwise answer ``/admin/api/requests/raw`` as a request id.
    app.include_router(admin_raw_router)
    app.include_router(admin_router)
    app.include_router(admin_custom_router)
    app.include_router(admin_affinity_router)
    app.include_router(admin_claude_config_router)
    app.include_router(admin_harness_router)
    app.include_router(admin_proxy_router)
    app.include_router(admin_proxy_source_router)
    # 7.110.0: the marketplace (InferHub) page.
    app.include_router(admin_marketplace_router)
    app.include_router(admin_desktop_app_router)
    app.include_router(admin_agent_install_router)
    app.include_router(admin_skill_router)
    app.include_router(admin_server_router)
    # 8.4.0: read-only, plus 8.5.0's one on-demand read. After ``admin_router``
    # on purpose, so its own paths are never shadowed by an earlier
    # ``/admin/api/{something}`` wildcard, and before the web-search routes,
    # which share no prefix.
    app.include_router(admin_usage_router)
    app.include_router(admin_websearch_router)
    app.include_router(admin_export_router)
    app.include_router(admin_media_router)
    app.include_router(admin_mcp_media_router)
    app.include_router(admin_rc_router)
    app.include_router(remote_router)
    app.include_router(gemini_router)
    app.include_router(gemini_media_router)
    app.include_router(media_router)
    app.include_router(media_video_router)
    app.include_router(media_catalog_router)
    app.include_router(media_mcp_http_router)
    app.include_router(websearch_router)
    app.include_router(websearch_mcp_router)
    app.include_router(router)

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException):
        """Report an HTTP-level refusal in the envelope of the surface it hit.

        Every other surface keeps FastAPI's ``{"detail": ...}`` body, which is
        what their clients have always received and what their tests pin. The
        Gemini surface cannot: ``@google/genai`` parses a non-2xx body as
        ``{"error": {code, message, status}}`` and reports "unknown error" for
        anything else, so a rejected proxy token would tell a Gemini CLI user
        nothing at all. Only that surface is reshaped.

        7.95.0: so are the OpenAI-door media routes (images, audio, videos),
        whose clients are OpenAI SDKs reading ``{"error": {message, type}}``
        -- a bad token there used to read ``{"detail": ...}``. The chat doors
        (``/v1/chat/completions``, ``/v1/responses``, ``/v1/messages``) keep
        the ``{"detail": ...}`` body unchanged.
        """

        path = request.url.path
        detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        raw_headers = getattr(exc, "headers", None)
        headers: dict[str, str] | None = (
            dict(raw_headers) if isinstance(raw_headers, Mapping) else None
        )
        if is_gemini_shaped(wire_api_for_path(path)):
            content = gemini_error_payload(message=detail, code=exc.status_code)
        elif is_media_path(path) or is_websearch_rest_path(path):
            content = openai_error_payload(
                message=detail,
                error_type=_OPENAI_HTTP_ERROR_TYPES.get(
                    exc.status_code, "invalid_request_error"
                ),
            )
            if is_websearch_rest_path(path) and exc.status_code == 401:
                headers = dict(headers or {})
                headers.setdefault("WWW-Authenticate", "Bearer")
        else:
            return await starlette_http_exception_handler(request, exc)
        response = JSONResponse(
            status_code=exc.status_code,
            content=content,
            headers=headers,
        )
        attach_request_id_headers(
            response,
            request_id=get_request_id(request),
            path=request.url.path,
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        """Log request shape for 422 debugging without content values."""
        body: Any
        try:
            body = await request.json()
        except Exception as error:
            body = {"_json_error": type(error).__name__}

        message_summary, tool_names = summarize_request_validation_body(body)
        trace_event(
            stage="ingress",
            event="server.request.validation_failed",
            source="api",
            path=request.url.path,
            query=dict(request.query_params),
            error_locs=[list(error.get("loc", ())) for error in exc.errors()],
            error_types=[str(error.get("type", "")) for error in exc.errors()],
            message_summary=message_summary,
            tool_names=tool_names,
        )
        path = request.url.path
        if is_websearch_rest_path(path):
            return _websearch_rest_validation_response(request, exc)
        if not is_model_door(path):
            # Admin and every other route keep FastAPI's answer byte for byte.
            return await request_validation_exception_handler(request, exc)
        return await _model_door_validation_response(request, exc, body)

    @app.exception_handler(SettingsFileBusyError)
    async def settings_file_busy_handler(request: Request, exc: SettingsFileBusyError):
        """A settings save refused before anything was written (7.69.7).

        Every route that saves settings reaches this one answer: 503 with the
        plain sentence as ``detail`` -- the admin routes' own envelope for a
        transient failure, and what the dashboard's ``api()`` shows -- rather
        than an internal error. Registered once here, so no saving route can
        forget it.
        """

        return await starlette_http_exception_handler(
            request, StarletteHTTPException(status_code=503, detail=str(exc))
        )

    @app.exception_handler(UnmarkedClearError)
    async def unmarked_clear_handler(request: Request, exc: UnmarkedClearError):
        """A save refused because it would blank settings nobody cleared (7.121.3).

        **409 Conflict**, not 503: the request is well formed and the file is
        fine -- it contradicts the state it was built from, and retrying it
        unchanged will fail the same way. The sentence names every setting it
        would have removed a line for and says to reload the dashboard, because
        the client that sends an unmarked blank is a page opened before 7.121.3,
        and only a reload makes it stop.
        """

        return await starlette_http_exception_handler(
            request, StarletteHTTPException(status_code=409, detail=str(exc))
        )

    @app.exception_handler(ProxyChainsUnreadableError)
    async def proxy_chains_unreadable_handler(
        request: Request, exc: ProxyChainsUnreadableError
    ):
        """A proxy-chain save refused before anything was written (7.78.8).

        The chain file is there and cannot be read, so a document derived from
        that read would replace every chain in it. Every route that saves the
        store -- a chain edit, a check's verdicts, an offer, an undo -- reaches
        this one answer: 503 with the sentence naming the file and what to do,
        exactly as a busy settings file does. Registered once here, so no
        saving route can forget it.
        """

        return await starlette_http_exception_handler(
            request, StarletteHTTPException(status_code=503, detail=str(exc))
        )

    @app.exception_handler(ApplicationError)
    async def application_error_handler(request: Request, exc: ApplicationError):
        """Serialize defensive application failures in the selected wire protocol."""
        return ordinary_application_error_response(
            exc,
            wire_api=wire_api_for_path(request.url.path),
            request_id=get_request_id(request),
        )

    @app.exception_handler(Exception)
    async def general_error_handler(request: Request, exc: Exception):
        """Handle general errors and return Anthropic format."""
        request_id = get_request_id(request)
        claude_sid = extract_claude_session_id_from_headers(request.headers)
        settings = services.requests.current_settings()
        with logger.contextualize(
            http_method=request.method,
            http_path=request.url.path,
            claude_session_id=claude_sid,
            request_id=request_id,
        ):
            if settings.log_api_error_tracebacks:
                logger.error("General Error: {}", safe_exception_message(exc))
                logger.error(redacted_exception_traceback(exc))
            else:
                logger.error(
                    "General Error: path={} method={} exc_type={}",
                    request.url.path,
                    request.method,
                    type(exc).__name__,
                )
            message = safe_exception_message(exc)
            wire_api = wire_api_for_path(request.url.path)
            if is_gemini_shaped(wire_api):
                content = gemini_error_payload(message=message, code=500)
            elif is_openai_shaped(wire_api):
                content = openai_error_payload(message=message, error_type="api_error")
            else:
                content = anthropic_error_payload(
                    error_type="api_error",
                    message=message,
                    request_id=request_id,
                )
            response = JSONResponse(status_code=500, content=content)
        attach_admin_no_store(response, path=request.url.path)
        attach_request_id_headers(
            response,
            request_id=request_id,
            path=request.url.path,
        )
        return response

    return app
