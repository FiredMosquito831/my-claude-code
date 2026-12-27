"""Pure-FastAPI dual-era JSON-RPC 2.0 Streamable HTTP MCP protocol helper.

Zero ``mcp`` SDK imports (enforced by AST contract tests). Shared by both
``POST /v1/mcp/websearch`` and ``POST /v1/mcp/media`` so they speak every MCP
era consistently:

- ``2024-11-05`` and ``2025-03-26`` (``initialize`` handshake, text ``content``)
- ``2025-06-18`` and ``2025-11-25`` (``outputSchema`` + ``structuredContent``)
- ``2026-07-28`` (stateless ``server/discover`` + ``params._meta``)
"""

import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from fastapi import Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

MCP_PROTOCOL_VERSION_2024_11_05 = "2024-11-05"
MCP_PROTOCOL_VERSION_2025_03_26 = "2025-03-26"
MCP_PROTOCOL_VERSION_2025_06_18 = "2025-06-18"
MCP_PROTOCOL_VERSION_2025_11_25 = "2025-11-25"
MCP_PROTOCOL_VERSION_2026_07_28 = "2026-07-28"

MCP_DEFAULT_PROTOCOL_VERSION = MCP_PROTOCOL_VERSION_2025_03_26
MCP_SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = (
    MCP_PROTOCOL_VERSION_2026_07_28,
    MCP_PROTOCOL_VERSION_2025_11_25,
    MCP_PROTOCOL_VERSION_2025_06_18,
    MCP_PROTOCOL_VERSION_2025_03_26,
    MCP_PROTOCOL_VERSION_2024_11_05,
)
MCP_LEGACY_PROTOCOL_VERSIONS: frozenset[str] = frozenset(
    {
        MCP_PROTOCOL_VERSION_2024_11_05,
        MCP_PROTOCOL_VERSION_2025_03_26,
    }
)
MCP_STRUCTURED_OUTPUT_VERSIONS: frozenset[str] = frozenset(
    {
        MCP_PROTOCOL_VERSION_2025_06_18,
        MCP_PROTOCOL_VERSION_2025_11_25,
        MCP_PROTOCOL_VERSION_2026_07_28,
    }
)

MCP_META_PROTOCOL_VERSION_KEY = "io.modelcontextprotocol/protocolVersion"
MCP_META_CLIENT_CAPABILITIES_KEY = "io.modelcontextprotocol/clientCapabilities"
MCP_PROTOCOL_VERSION_HEADER = "mcp-protocol-version"

MCP_ERROR_PARSE = -32700
MCP_ERROR_INVALID_REQUEST = -32600
MCP_ERROR_METHOD_NOT_FOUND = -32601
MCP_ERROR_INVALID_PARAMS = -32602
MCP_ERROR_INTERNAL = -32603
MCP_ERROR_DISABLED = -32000


@dataclass(frozen=True, slots=True)
class ParsedJsonRpcRequest:
    """Validated JSON-RPC 2.0 request or notification."""

    method: str
    params: Any
    req_id: Any
    has_id: bool
    meta: Mapping[str, Any]
    explicit_protocol_version: str | None
    progress_token: str | int | None

    @property
    def is_notification(self) -> bool:
        return not self.has_id


def jsonrpc_error_payload(
    req_id: Any,
    *,
    code: int,
    message: str,
    data: Any | None = None,
) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": error}


def jsonrpc_result_payload(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def jsonrpc_notification_payload(method: str, params: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "method": method, "params": params}


def wants_sse_stream(request: Request) -> bool:
    """Whether the caller asked exclusively for ``text/event-stream``."""
    accept = (request.headers.get("accept") or "").lower()
    return "text/event-stream" in accept and "application/json" not in accept


def format_sse_message(payload: Mapping[str, Any], *, event: str = "message") -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


def format_sse_progress(
    progress_token: str | int,
    *,
    progress: float | int,
    total: float | int | None = None,
    message: str | None = None,
) -> str:
    params: dict[str, Any] = {
        "progressToken": progress_token,
        "progress": progress,
    }
    if total is not None:
        params["total"] = total
    if message is not None:
        params["message"] = message
    return format_sse_message(
        jsonrpc_notification_payload("notifications/progress", params)
    )


def render_mcp_response(
    request: Request,
    payload: dict[str, Any],
    *,
    status_code: int = 200,
    protocol_version: str | None = None,
) -> Response:
    headers: dict[str, str] = {}
    if protocol_version and protocol_version in MCP_SUPPORTED_PROTOCOL_VERSIONS:
        headers["MCP-Protocol-Version"] = protocol_version
    if status_code == 200 and wants_sse_stream(request):
        frame = format_sse_message(payload)
        sse_headers = {"Cache-Control": "no-cache", **headers}
        return StreamingResponse(
            iter([frame]),
            status_code=200,
            media_type="text/event-stream",
            headers=sse_headers,
        )
    return JSONResponse(status_code=status_code, content=payload, headers=headers)


def extract_protocol_version(
    request: Request,
    params: Any,
    *,
    method: str | None = None,
) -> str | None:
    """Extract an explicitly advertised MCP protocol version from a request.

    Priority:
    1. ``params._meta["io.modelcontextprotocol/protocolVersion"]`` (``2026-07-28``)
    2. ``params["protocolVersion"]`` (``initialize``)
    3. ``MCP-Protocol-Version`` HTTP header
    4. ``server/discover`` defaults to ``2026-07-28``
    """
    if isinstance(params, Mapping):
        raw_meta = params.get("_meta")
        if isinstance(raw_meta, Mapping):
            meta_ver = raw_meta.get(MCP_META_PROTOCOL_VERSION_KEY)
            if isinstance(meta_ver, str) and meta_ver.strip():
                return meta_ver.strip()
        init_ver = params.get("protocolVersion")
        if isinstance(init_ver, str) and init_ver.strip():
            return init_ver.strip()
    header_ver = request.headers.get(MCP_PROTOCOL_VERSION_HEADER, "").strip()
    if header_ver:
        return header_ver
    if method == "server/discover":
        return MCP_PROTOCOL_VERSION_2026_07_28
    return None


def negotiate_protocol_version(
    client_version: str | None,
    *,
    default: str = MCP_DEFAULT_PROTOCOL_VERSION,
) -> str:
    if client_version in MCP_SUPPORTED_PROTOCOL_VERSIONS:
        return client_version
    return default


def extract_progress_token(params: Any) -> str | int | None:
    if not isinstance(params, Mapping):
        return None
    raw_meta = params.get("_meta")
    if not isinstance(raw_meta, Mapping):
        return None
    token = raw_meta.get("progressToken")
    if isinstance(token, bool):
        return None
    if isinstance(token, str | int):
        return token
    return None


def parse_jsonrpc_request(
    request: Request, raw_body: bytes
) -> tuple[ParsedJsonRpcRequest | None, dict[str, Any] | None]:
    """Parse and structurally validate one JSON-RPC 2.0 HTTP payload."""
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except Exception:
        return None, jsonrpc_error_payload(
            None,
            code=MCP_ERROR_PARSE,
            message="Parse error: invalid JSON payload.",
        )

    if (
        not isinstance(payload, dict)
        or payload.get("jsonrpc") != "2.0"
        or not isinstance(payload.get("method"), str)
        or not payload["method"].strip()
    ):
        req_id = payload.get("id") if isinstance(payload, dict) else None
        return None, jsonrpc_error_payload(
            req_id,
            code=MCP_ERROR_INVALID_REQUEST,
            message=(
                "Invalid Request: expected JSON-RPC 2.0 object with "
                "non-empty string 'method'."
            ),
        )

    method = payload["method"].strip()
    params = payload.get("params")
    has_id = "id" in payload and payload["id"] is not None
    req_id = payload.get("id")
    raw_meta = params.get("_meta") if isinstance(params, Mapping) else None
    meta: Mapping[str, Any] = (
        {str(k): v for k, v in raw_meta.items()}
        if isinstance(raw_meta, Mapping)
        else {}
    )
    explicit_ver = extract_protocol_version(request, params, method=method)
    progress_token = extract_progress_token(params)
    return (
        ParsedJsonRpcRequest(
            method=method,
            params=params,
            req_id=req_id,
            has_id=has_id,
            meta=meta,
            explicit_protocol_version=explicit_ver,
            progress_token=progress_token,
        ),
        None,
    )


def tool_definitions_for_protocol(
    tools: Sequence[Mapping[str, Any]],
    *,
    explicit_protocol_version: str | None,
) -> list[dict[str, Any]]:
    """Project tool definitions for the negotiated MCP protocol era.

    ``2025-06-18`` / ``2025-11-25`` / ``2026-07-28`` (and callers that omit a
    legacy version header) receive ``outputSchema`` verbatim. Clients that
    explicitly request ``2024-11-05`` or ``2025-03-26`` get definitions without
    ``outputSchema``.
    """
    strip_output_schema = explicit_protocol_version in MCP_LEGACY_PROTOCOL_VERSIONS
    rendered: list[dict[str, Any]] = []
    for tool in tools:
        entry = dict(tool)
        if strip_output_schema:
            entry.pop("outputSchema", None)
        rendered.append(entry)
    return rendered


def build_initialize_result(
    *,
    server_name: str,
    server_version: str,
    client_version: str | None,
    capabilities: Mapping[str, Any] | None = None,
    default_version: str = MCP_DEFAULT_PROTOCOL_VERSION,
) -> dict[str, Any]:
    negotiated = negotiate_protocol_version(client_version, default=default_version)
    return {
        "protocolVersion": negotiated,
        "capabilities": dict(capabilities)
        if capabilities is not None
        else {"tools": {}},
        "serverInfo": {
            "name": server_name,
            "version": server_version,
        },
    }


def build_discover_result(
    *,
    server_name: str,
    server_version: str,
    tools: Sequence[Mapping[str, Any]],
    capabilities: Mapping[str, Any] | None = None,
    protocol_version: str = MCP_PROTOCOL_VERSION_2026_07_28,
) -> dict[str, Any]:
    """Build a stateless ``2026-07-28`` ``server/discover`` response payload."""
    negotiated = negotiate_protocol_version(
        protocol_version, default=MCP_PROTOCOL_VERSION_2026_07_28
    )
    return {
        "protocolVersion": negotiated,
        "supportedProtocolVersions": list(MCP_SUPPORTED_PROTOCOL_VERSIONS),
        "capabilities": dict(capabilities)
        if capabilities is not None
        else {"tools": {}},
        "serverInfo": {
            "name": server_name,
            "version": server_version,
        },
        "tools": tool_definitions_for_protocol(
            tools, explicit_protocol_version=negotiated
        ),
    }


def ensure_tool_result_envelope(result: Mapping[str, Any]) -> dict[str, Any]:
    """Guarantee a ``content`` text fallback alongside ``structuredContent``."""
    out = dict(result)
    content = out.get("content")
    if not isinstance(content, list) or not content:
        structured = out.get("structuredContent")
        fallback_text = (
            json.dumps(structured, ensure_ascii=False) if structured is not None else ""
        )
        out["content"] = [{"type": "text", "text": fallback_text}]
    return out


async def dispatch_mcp_jsonrpc(
    request: Request,
    *,
    server_name: str,
    server_version: str,
    list_tools: Callable[[], Sequence[Mapping[str, Any]]],
    call_tool: Callable[[ParsedJsonRpcRequest], Awaitable[Response]],
    capabilities: Mapping[str, Any] | None = None,
    default_version: str = MCP_DEFAULT_PROTOCOL_VERSION,
) -> Response:
    """Shared Streamable HTTP JSON-RPC 2.0 dispatcher for MCC MCP endpoints."""
    raw_body = await request.body()
    parsed, err = parse_jsonrpc_request(request, raw_body)
    if err is not None or parsed is None:
        assert err is not None
        return render_mcp_response(request, err, status_code=400)

    if parsed.is_notification:
        return Response(status_code=202)

    negotiated = (
        negotiate_protocol_version(
            parsed.explicit_protocol_version, default=default_version
        )
        if parsed.explicit_protocol_version is not None
        else None
    )

    if parsed.method == "initialize":
        result = build_initialize_result(
            server_name=server_name,
            server_version=server_version,
            client_version=parsed.explicit_protocol_version,
            capabilities=capabilities,
            default_version=default_version,
        )
        return render_mcp_response(
            request,
            jsonrpc_result_payload(parsed.req_id, result),
            protocol_version=str(result["protocolVersion"]),
        )

    if parsed.method == "ping":
        return render_mcp_response(
            request,
            jsonrpc_result_payload(parsed.req_id, {}),
            protocol_version=negotiated,
        )

    if parsed.method == "server/discover":
        tools = list_tools()
        discover_ver = negotiate_protocol_version(
            parsed.explicit_protocol_version,
            default=MCP_PROTOCOL_VERSION_2026_07_28,
        )
        result = build_discover_result(
            server_name=server_name,
            server_version=server_version,
            tools=tools,
            capabilities=capabilities,
            protocol_version=discover_ver,
        )
        return render_mcp_response(
            request,
            jsonrpc_result_payload(parsed.req_id, result),
            protocol_version=str(result["protocolVersion"]),
        )

    if parsed.method == "tools/list":
        tools = list_tools()
        projected = tool_definitions_for_protocol(
            tools, explicit_protocol_version=parsed.explicit_protocol_version
        )
        return render_mcp_response(
            request,
            jsonrpc_result_payload(parsed.req_id, {"tools": projected}),
            protocol_version=negotiated,
        )

    if parsed.method == "tools/call":
        return await call_tool(parsed)

    return render_mcp_response(
        request,
        jsonrpc_error_payload(
            parsed.req_id,
            code=MCP_ERROR_METHOD_NOT_FOUND,
            message=f"Method not found: {parsed.method!r}",
        ),
        protocol_version=negotiated,
    )
