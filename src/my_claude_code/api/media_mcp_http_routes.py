"""Opt-in pure-FastAPI Streamable HTTP MCP endpoint: ``POST /v1/mcp/media``.

Zero ``mcp`` SDK imports (enforced by AST contract tests). Shares the dual-era
JSON-RPC 2.0 helper in :mod:`.mcp_http_protocol` and reuses the exact pure tool
definitions and plain Draft 2020-12 ``outputSchema`` from
:mod:`my_claude_code.mcp_media.tools`.

Security boundaries:
- Off by default (``MEDIA_MCP_HTTP_ENABLED=false`` -> HTTP ``503``).
- Protected by ``require_proxy_auth``.
- ``MEDIA_MCP_HTTP_ALLOW_LOCAL_FILES=false`` by default: rejects arbitrary host
  filesystem paths on input file arguments and ``save_to``, accepting only
  SSRF-guarded ``http(s)://`` URLs and ``data:`` URIs and returning outputs
  inline.
- Even when ``MEDIA_MCP_HTTP_ALLOW_LOCAL_FILES=true``, enforces the same
  symlink-safe secret/config denylist, Windows reserved device-name checks, and
  ``MCC_MCP_ALLOWED_INPUT_DIRS`` / ``MCC_MCP_ALLOWED_OUTPUT_DIRS`` guards.
"""

import asyncio
import base64
import fnmatch
import hashlib
import importlib.metadata
import io
import json
import mimetypes
import os
import re
import tempfile
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import JSONResponse

from my_claude_code.application.media.planner import build_media_plan
from my_claude_code.application.media.rails import (
    MediaRouter,
    chat_probe_candidates,
)
from my_claude_code.application.media.request import (
    OPERATION_RAILS,
    MediaRail,
    MediaRequest,
    MediaResponse,
    MediaUpload,
    validate_idempotency_key,
)
from my_claude_code.application.ports import RequestRuntimeLease
from my_claude_code.config.mcp_media import (
    MCP_MEDIA_SERVER_NAME,
    TOOL_CREATE_IMAGE_VARIATION,
    TOOL_CREATE_VIDEO,
    TOOL_DELETE_VIDEO,
    TOOL_DESCRIBE_MEDIA_MODEL,
    TOOL_EDIT_IMAGE,
    TOOL_EDIT_VIDEO,
    TOOL_GENERATE_IMAGE,
    TOOL_GENERATE_MUSIC,
    TOOL_GENERATE_SOUND_EFFECT,
    TOOL_GET_VIDEO,
    TOOL_LIST_MEDIA_MODELS,
    TOOL_LIST_VIDEOS,
    TOOL_LIST_VOICES,
    TOOL_MEDIA_STATUS,
    TOOL_OCR_DOCUMENT,
    TOOL_PLAN_MEDIA_REQUEST,
    TOOL_SPEAK,
    TOOL_TRANSCRIBE,
    TOOL_TRANSLATE_AUDIO,
    X_MCC_ADAPTATION_HEADER,
    X_MCC_COST_SOURCE_HEADER,
    X_MCC_COST_USD_HEADER,
    X_MCC_ENDPOINT_USED_HEADER,
    X_MCC_MODEL_USED_HEADER,
    X_MCC_PROVIDER_USED_HEADER,
    X_MCC_SURFACE_SOURCE_HEADER,
    parse_mcp_allowed_dirs,
)
from my_claude_code.config.media_overrides import current_media_overrides
from my_claude_code.config.media_surfaces import (
    MEDIA_OPERATION_IMAGE_EDIT,
    MEDIA_OPERATION_IMAGE_GENERATE,
    MEDIA_OPERATION_IMAGE_VARIATION,
    MEDIA_OPERATION_OCR,
    MEDIA_OPERATION_VIDEO_DELETE,
)
from my_claude_code.config.paths import (
    LEGACY_CONFIG_DIRNAME,
    MCC_CONFIG_DIRNAME,
    config_dir_path,
    mcp_media_output_dir,
)
from my_claude_code.config.provider_registry import get_provider_registry
from my_claude_code.config.settings import Settings
from my_claude_code.core.openai_videos import (
    STATUS_COMPLETED,
    STATUS_FAILED,
    video_object,
)
from my_claude_code.core.request_log import store_from_settings_off_loop
from my_claude_code.mcp_media.tools import (
    AFTER_ARGUMENT,
    CAPABILITY_ARGUMENT,
    CATALOG_ONLY_ARGUMENT,
    LIMIT_ARGUMENT,
    MODEL_ARGUMENT,
    OPERATION_ARGUMENT,
    ORDER_ARGUMENT,
    PARAMS_ARGUMENT,
    POLL_INTERVAL_SECONDS_ARGUMENT,
    PROVIDER_ARGUMENT,
    RAIL_ARGUMENT,
    SAVE_TO_ARGUMENT,
    SOURCE_ARGUMENT,
    VIDEO_ID_ARGUMENT,
    WAIT_SECONDS_ARGUMENT,
    MediaTool,
    derive_tools,
    tool_definitions,
)

from .admin_media_routes import media_request_catalogue, request_schema_inputs
from .dependencies import get_services, get_settings, require_proxy_auth
from .mcp_http_protocol import (
    MCP_ERROR_DISABLED,
    MCP_ERROR_INVALID_PARAMS,
    ParsedJsonRpcRequest,
    dispatch_mcp_jsonrpc,
    ensure_tool_result_envelope,
    format_sse_message,
    format_sse_progress,
    jsonrpc_error_payload,
    jsonrpc_result_payload,
    negotiate_protocol_version,
    parse_jsonrpc_request,
    render_mcp_response,
    wants_sse_stream,
)
from .media_capture import MediaCapture, MediaOutputs, media_pricing
from .media_catalog_routes import (
    OPERATION_ENDPOINTS,
    _make_plan_pricer,
    _make_policy_pricer,
)
from .media_routes import (
    _BYTES_PER_MB,
    _check_upload_sizes,
    _collect_audio_voices,
    _commit_error_frames,
    _executor,
    _inlining_complete,
    _parser_for,
)
from .media_video_routes import (
    _client_for,
    _declared,
    _job_dialect,
    _load,
    _poll,
    _video_complete,
)
from .model_admin import models_dev_entry_lookup
from .ports import ApiServices
from .request_ids import get_request_id, new_request_id
from .response_streams import ManagedStreamingResponse, bind_response_lifetime
from .web_tools.constants import _REQUEST_TIMEOUT_S
from .web_tools.egress import (
    WebFetchEgressPolicy,
    WebFetchEgressViolation,
    enforce_web_fetch_egress,
)
from .wire_surfaces import (
    MEDIA_MCP_HTTP_ENDPOINT,
    OCR_ENDPOINT,
    VIDEOS_ENDPOINT,
)

try:
    _SERVER_VERSION = importlib.metadata.version("my-claude-code")
except importlib.metadata.PackageNotFoundError:
    _SERVER_VERSION = "8.105.0"

media_mcp_http_router = APIRouter()

_MAX_INPUT_REDIRECTS = 2
_DEFAULT_MCP_INPUT_MAX_BYTES = 128 * _BYTES_PER_MB
_REDIRECT_STATUSES: frozenset[int] = frozenset({301, 302, 303, 307, 308})
_PUBLIC_EGRESS_POLICY = WebFetchEgressPolicy(
    allow_private_network_targets=False,
    allowed_schemes=frozenset({"http", "https"}),
)
_WINDOWS_RESERVED_STEMS: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_SENSITIVE_MCC_FILE_PATTERNS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "custom_providers.json",
    "*oauth*.json",
    "requests*.db",
    "requests*.db-*",
    "requests*.db.*",
    "websearch.db",
    "websearch.db-*",
    "websearch.db.*",
    "credential_names.json",
    "proxy*.json",
)
_SENSITIVE_HOME_RELPATHS: tuple[tuple[str, ...], ...] = (
    (".ssh",),
    (".aws",),
    (".gnupg",),
    (".netrc",),
    (".kube",),
    (".config", "gcloud"),
)
_TERMINAL_VIDEO_STATUSES: frozenset[str] = frozenset(
    {STATUS_COMPLETED, STATUS_FAILED, "cancelled", "expired"}
)


class _HttpToolError(Exception):
    """Tool-level refusal serialized as ``CallToolResult(isError=True)``."""

    def __init__(self, message: str, *, code: str = "invalid_request_error") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


@dataclass(frozen=True, slots=True)
class _DirectMediaAnswer:
    status_code: int
    body: bytes
    content_type: str
    diagnostics: dict[str, str]
    request_id: str


def _norm_path(path: Path) -> Path:
    return Path(os.path.normcase(str(path.resolve())))


def _is_under(candidate: Path, root: Path) -> bool:
    norm_cand = _norm_path(candidate)
    norm_root = _norm_path(root)
    return norm_cand == norm_root or norm_cand.is_relative_to(norm_root)


def _is_windows_reserved_name(filename: str) -> bool:
    stem = filename.split(".", 1)[0].rstrip(" .").upper()
    return stem in _WINDOWS_RESERVED_STEMS


def _sensitive_input_reason(resolved: Path) -> str | None:
    home = Path.home().resolve()
    for parts in _SENSITIVE_HOME_RELPATHS:
        if _is_under(resolved, home.joinpath(*parts)):
            return f"~/{'/'.join(parts)}"
    config_roots: list[Path] = [config_dir_path().resolve()]
    for name in (MCC_CONFIG_DIRNAME, LEGACY_CONFIG_DIRNAME):
        candidate = home / name
        if not any(_norm_path(candidate) == _norm_path(r) for r in config_roots):
            config_roots.append(candidate)
    lower_name = resolved.name.lower()
    for root in config_roots:
        if _is_under(resolved, root):
            for pattern in _SENSITIVE_MCC_FILE_PATTERNS:
                if fnmatch.fnmatch(lower_name, pattern):
                    return f"MCC config secret ({pattern})"
    return None


def _allowed_dirs_from_setting(raw: str | None) -> tuple[Path, ...]:
    return tuple(
        Path(os.path.expanduser(entry)).resolve()
        for entry in parse_mcp_allowed_dirs(raw)
    )


def _check_http_save_to(settings: Settings, raw_save_to: Any) -> Path | None:
    """Validate optional ``save_to`` under HTTP MCP file-boundary policy."""
    if raw_save_to is None:
        return None
    if not isinstance(raw_save_to, str) or not raw_save_to.strip():
        return None
    if not settings.media_mcp_http_allow_local_files:
        raise _HttpToolError(
            "save_to is disabled on HTTP /v1/mcp/media "
            "(MEDIA_MCP_HTTP_ALLOW_LOCAL_FILES=false). Outputs are returned inline."
        )
    text = raw_save_to.strip()
    target = Path(os.path.expanduser(text))
    if not target.is_absolute():
        target = mcp_media_output_dir() / target
    resolved = target.resolve()
    if _INVALID_FILENAME_CHARS.search(target.name) and not target.is_dir():
        raise _HttpToolError(f"Refusing to save to invalid filename '{target.name}'.")
    if _is_windows_reserved_name(target.name):
        raise _HttpToolError(
            f"Refusing to save to reserved Windows device name '{target.name}'."
        )
    allowed_roots = (
        mcp_media_output_dir().resolve(),
        Path(tempfile.gettempdir()).resolve(),
        *_allowed_dirs_from_setting(settings.mcc_mcp_allowed_output_dirs),
    )
    if not any(_is_under(resolved, root) for root in allowed_roots):
        raise _HttpToolError(
            "Refusing to save outside allowed output directories "
            "(out_dir, OS temp dir, or MCC_MCP_ALLOWED_OUTPUT_DIRS)."
        )
    return resolved


def _is_data_uri(value: str) -> bool:
    return value.lower().startswith("data:")


def _is_http_url(value: str) -> bool:
    lower = value.lower()
    return lower.startswith("http://") or lower.startswith("https://")


def _safe_b64decode(raw: str, label: str) -> bytes:
    compact = "".join(raw.split())
    if not compact:
        raise _HttpToolError(f"Invalid base64 data for {label}: empty payload.")
    try:
        return base64.b64decode(compact, validate=True)
    except ValueError as exc:
        raise _HttpToolError(f"Invalid base64 data for {label}: {exc}") from exc


def _mcp_input_max_bytes(settings: Settings | None) -> int:
    """Effective byte cap for MCP HTTP ``data:`` and URL inputs.

    Reuses ``MEDIA_UPLOAD_MAX_MB`` when configured (> 0); otherwise falls back
    to ``128 MiB`` (matching ``providers/media/download.py``'s buffered cap) so
    untrusted inline payloads cannot exhaust RAM before ``_check_upload_sizes``.
    """
    if settings is not None:
        limit_mb = int(getattr(settings, "media_upload_max_mb", 0) or 0)
        if limit_mb > 0:
            return limit_mb * _BYTES_PER_MB
    return _DEFAULT_MCP_INPUT_MAX_BYTES


def _check_b64_payload_bound(body: str, *, field: str, max_bytes: int) -> None:
    max_b64_chars = ((max_bytes + 2) // 3) * 4
    if len(body) > max_b64_chars * 2:
        raise _HttpToolError(
            f"data: URI for '{field}' exceeds maximum allowed size ({max_bytes} bytes)."
        )
    if len(body) <= max_b64_chars:
        return
    non_ws = 0
    for start in range(0, len(body), 65_536):
        chunk = body[start : start + 65_536]
        non_ws += sum(len(part) for part in chunk.split())
        if non_ws > max_b64_chars:
            raise _HttpToolError(
                f"data: URI for '{field}' exceeds maximum allowed size ({max_bytes} bytes)."
            )


def _decode_data_uri(
    value: str,
    *,
    field: str,
    index: int,
    settings: Settings | None = None,
) -> MediaUpload:
    if "," not in value:
        raise _HttpToolError(f"Invalid data: URI for '{field}'.")
    header, body = value.split(",", 1)
    if ";base64" not in header.lower():
        raise _HttpToolError(
            f"Unsupported data: URI for '{field}': only base64-encoded URIs are accepted."
        )
    max_bytes = _mcp_input_max_bytes(settings)
    _check_b64_payload_bound(body, field=field, max_bytes=max_bytes)
    mime_part = header[5:].split(";", 1)[0].strip().lower()
    mime = mime_part or "application/octet-stream"
    raw = _safe_b64decode(body, field)
    if len(raw) > max_bytes:
        raise _HttpToolError(
            f"data: URI for '{field}' exceeds maximum allowed size ({max_bytes} bytes)."
        )
    ext = mimetypes.guess_extension(mime) or ".bin"
    filename = f"{field}-{index}{ext}"
    return _bytes_to_upload(field, filename, mime, raw)


def _bytes_to_upload(
    field: str, filename: str, content_type: str, data: bytes
) -> MediaUpload:
    digest = hashlib.sha256(data).hexdigest()
    return MediaUpload(
        field=field,
        filename=filename,
        content_type=content_type or "application/octet-stream",
        size=len(data),
        sha256=digest,
        file=io.BytesIO(data),
        audio_seconds=None,
    )


async def _fetch_public_url(
    url: str,
    *,
    field: str,
    index: int,
    settings: Settings | None = None,
) -> MediaUpload:
    max_bytes = _mcp_input_max_bytes(settings)
    timeout = httpx.Timeout(_REQUEST_TIMEOUT_S)
    current = url
    for hop in range(_MAX_INPUT_REDIRECTS + 1):
        parsed = urlsplit(current)
        if parsed.username is not None or parsed.password is not None:
            raise _HttpToolError(
                f"Refusing URL for '{field}': embedded userinfo is not allowed."
            )
        try:
            await asyncio.to_thread(
                enforce_web_fetch_egress, current, _PUBLIC_EGRESS_POLICY
            )
        except WebFetchEgressViolation as exc:
            raise _HttpToolError(
                f"Refusing URL for '{field}' (SSRF guard): {exc}"
            ) from exc
        try:
            async with (
                httpx.AsyncClient(follow_redirects=False, timeout=timeout) as client,
                client.stream("GET", current) as response,
            ):
                if response.status_code in _REDIRECT_STATUSES:
                    if hop >= _MAX_INPUT_REDIRECTS:
                        raise _HttpToolError(
                            f"Refusing URL for '{field}': too many redirects."
                        )
                    location = response.headers.get("location", "").strip()
                    if not location:
                        raise _HttpToolError(
                            f"Refusing URL for '{field}': redirect missing Location."
                        )
                    current = str(httpx.URL(current).join(location))
                    continue
                if response.status_code < 200 or response.status_code >= 300:
                    raise _HttpToolError(
                        f"Fetching URL for '{field}' returned HTTP {response.status_code}."
                    )
                raw_cl = response.headers.get("content-length")
                if raw_cl is not None:
                    try:
                        cl_val = int(raw_cl.strip())
                    except ValueError:
                        cl_val = -1
                    if cl_val > max_bytes:
                        raise _HttpToolError(
                            f"URL for '{field}' exceeds maximum allowed size ({max_bytes} bytes)."
                        )
                buf = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(buf) + len(chunk) > max_bytes:
                        raise _HttpToolError(
                            f"URL for '{field}' exceeds maximum allowed size ({max_bytes} bytes)."
                        )
                    buf.extend(chunk)
                content_type = (
                    response.headers.get("content-type", "")
                    .split(";", 1)[0]
                    .strip()
                    .lower()
                    or "application/octet-stream"
                )
        except httpx.HTTPError as exc:
            raise _HttpToolError(
                f"Failed to fetch URL for '{field}': {type(exc).__name__}"
            ) from exc
        name = Path(urlsplit(current).path).name or f"{field}-{index}"
        if "." not in name:
            ext = mimetypes.guess_extension(content_type) or ".bin"
            name = f"{name}{ext}"
        return _bytes_to_upload(field, name, content_type, bytes(buf))
    raise _HttpToolError(f"Refusing URL for '{field}': redirect limit exceeded.")


async def _resolve_input_upload(
    raw: Any,
    *,
    argument: str,
    door_field: str,
    index: int,
    settings: Settings,
) -> MediaUpload:
    if not isinstance(raw, str) or not raw.strip():
        raise _HttpToolError(f"'{argument}' must be an http(s):// URL or data: URI.")
    value = raw.strip()
    if _is_data_uri(value):
        return _decode_data_uri(value, field=door_field, index=index, settings=settings)
    if _is_http_url(value):
        return await _fetch_public_url(
            value, field=door_field, index=index, settings=settings
        )
    if not settings.media_mcp_http_allow_local_files:
        raise _HttpToolError(
            f"Local file access is disabled on HTTP /v1/mcp/media for '{argument}' "
            "(MEDIA_MCP_HTTP_ALLOW_LOCAL_FILES=false). Pass an http(s):// URL or "
            "data: URI instead."
        )
    path = Path(os.path.expanduser(value))
    resolved = path.resolve()
    reason = _sensitive_input_reason(resolved)
    if reason is not None:
        raise _HttpToolError(
            f"Refusing to read '{argument}': path is in a protected secret/config "
            f"location ({reason})."
        )
    allowed_dirs = _allowed_dirs_from_setting(settings.mcc_mcp_allowed_input_dirs)
    if allowed_dirs and not any(_is_under(resolved, root) for root in allowed_dirs):
        raise _HttpToolError(
            f"Refusing to read '{argument}': path is outside MCC_MCP_ALLOWED_INPUT_DIRS."
        )
    if not resolved.is_file():
        raise _HttpToolError(f"File not found for '{argument}'.")
    raw_bytes = await asyncio.to_thread(resolved.read_bytes)
    mime = mimetypes.guess_type(resolved.name)[0] or "application/octet-stream"
    return _bytes_to_upload(door_field, resolved.name, mime, raw_bytes)


def _envelope(
    operation: str,
    *,
    ok: bool = True,
    outputs: Sequence[Mapping[str, Any]] = (),
    diagnostics: Mapping[str, str] | None = None,
    usage: Mapping[str, Any] | None = None,
    job: Mapping[str, Any] | None = None,
    warnings: Sequence[str] = (),
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    diag = diagnostics or {}
    adaptation: dict[str, Any] | None = None
    raw_adapt = diag.get(X_MCC_ADAPTATION_HEADER)
    if raw_adapt:
        try:
            parsed_adapt = json.loads(raw_adapt)
            if isinstance(parsed_adapt, dict):
                adaptation = parsed_adapt
        except ValueError:
            adaptation = None
    cost_usd: float | None = None
    raw_cost = diag.get(X_MCC_COST_USD_HEADER)
    if raw_cost is not None and raw_cost != "":
        try:
            cost_usd = float(raw_cost)
        except ValueError:
            cost_usd = None
    result: dict[str, Any] = {
        "ok": ok,
        "operation": operation,
        "outputs": [dict(o) for o in outputs],
        "routing": {
            "model_used": diag.get(X_MCC_MODEL_USED_HEADER) or None,
            "provider_used": diag.get(X_MCC_PROVIDER_USED_HEADER) or None,
            "endpoint_used": diag.get(X_MCC_ENDPOINT_USED_HEADER) or None,
            "surface_source": diag.get(X_MCC_SURFACE_SOURCE_HEADER) or None,
        },
        "adaptation_report": adaptation,
        "usage": dict(usage) if isinstance(usage, Mapping) else None,
        "cost": {
            "usd": cost_usd,
            "source": diag.get(X_MCC_COST_SOURCE_HEADER) or "unpriced",
        },
        "job": dict(job) if isinstance(job, Mapping) else None,
        "warnings": [str(w) for w in warnings],
    }
    if extra:
        result.update(extra)
    return result


def _tool_ok(text: str, structured: dict[str, Any]) -> dict[str, Any]:
    return ensure_tool_result_envelope(
        {
            "content": [{"type": "text", "text": text}],
            "structuredContent": structured,
            "isError": False,
        }
    )


def _tool_error(
    message: str,
    *,
    operation: str = "",
    schema: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    structured = _envelope(
        operation or "error",
        ok=False,
        warnings=[message],
        extra={"error": message},
    )
    if schema is not None:
        structured["inputSchema"] = dict(schema)
    return ensure_tool_result_envelope(
        {
            "content": [{"type": "text", "text": message}],
            "structuredContent": structured,
            "isError": True,
        }
    )


def _build_catalogue(
    services: ApiServices,
    settings: Settings,
    learned: Any,
) -> dict[str, Any]:
    live = services.requests.openrouter_live_catalogue()
    litellm = services.requests.litellm_model_catalogue()
    models_dev = models_dev_entry_lookup()
    return media_request_catalogue(
        settings,
        request_schema_inputs(
            services,
            learned,
            live=live,
            litellm=litellm,
            models_dev_lookup=models_dev,
        ),
        OPERATION_ENDPOINTS,
    )


def _entry_compact_model(entry: Mapping[str, Any]) -> dict[str, Any]:
    ops_raw = entry.get("operations")
    operations = ops_raw if isinstance(ops_raw, Mapping) else {}
    rails_raw = entry.get("rails")
    rails = [
        {
            "rail": r.get("rail"),
            "position": r.get("position"),
            "paused": bool(r.get("paused", False)),
        }
        for r in (rails_raw if isinstance(rails_raw, list) else ())
        if isinstance(r, Mapping)
    ]
    voice_count = 0
    cap_keys: set[str] = set()
    sources: set[str] = set()
    for op_info in operations.values():
        if not isinstance(op_info, Mapping):
            continue
        caps = op_info.get("capabilities")
        if isinstance(caps, Mapping):
            for k, v in caps.items():
                if v not in (None, False, [], {}):
                    cap_keys.add(str(k))
            voices = caps.get("accepted_voices")
            if isinstance(voices, list):
                voice_count = max(voice_count, len(voices))
        prov = op_info.get("provenance")
        if isinstance(prov, str) and prov:
            sources.add(prov)
        elif isinstance(prov, Mapping):
            sources.update(str(v) for v in prov.values() if isinstance(v, str) and v)
    provider_state = str(entry.get("provider_state") or "unknown")
    catalog_only = bool(entry.get("catalog_only", provider_state != "known"))
    record: dict[str, Any] = {
        "id": str(entry.get("id") or ""),
        "provider": str(entry.get("provider") or ""),
        "provider_state": provider_state,
        "rails": rails,
        "operations": sorted(str(op) for op in operations),
        "capabilities": sorted(cap_keys),
        "catalog_only": catalog_only,
    }
    if sources:
        record["sources"] = sorted(sources)
    if voice_count > 0:
        record["voice_count"] = voice_count
    return record


def _describe_model_from_catalogue(
    catalogue: Mapping[str, Any], model_query: str, op_filter: str
) -> dict[str, Any]:
    target: Mapping[str, Any] | None = None
    for entry in catalogue.get("data") or ():
        if not isinstance(entry, Mapping):
            continue
        ref = str(entry.get("id") or "")
        if ref == model_query or ref.endswith(f"/{model_query}"):
            target = entry
            break
    if target is None:
        for entry in catalogue.get("data") or ():
            if not isinstance(entry, Mapping):
                continue
            ref = str(entry.get("id") or "")
            if model_query.lower() in ref.lower():
                target = entry
                break
    if target is None:
        raise _HttpToolError(
            f"Model {model_query!r} was not found in the media catalogue."
        )
    ref = str(target.get("id") or "")
    operations = target.get("operations")
    ops_map = operations if isinstance(operations, Mapping) else {}
    described_ops: dict[str, Any] = {}
    learned_refusals: list[str] = []
    voice_count = 0
    voices_sample: list[str] = []
    input_modes: list[str] = []
    for op_name, op_info in ops_map.items():
        if op_filter and str(op_name) != op_filter:
            continue
        if not isinstance(op_info, Mapping):
            continue
        raw_caps = op_info.get("capabilities")
        caps: dict[str, Any] = {}
        if isinstance(raw_caps, Mapping):
            for k, v in raw_caps.items():
                if k == "accepted_voices" and isinstance(v, list):
                    voice_count = max(voice_count, len(v))
                    voices_sample = [str(item) for item in v[:10]]
                    caps["voice_count"] = len(v)
                    caps["voices_sample"] = voices_sample
                elif k == "field_envelope" and isinstance(v, Mapping):
                    bounded_env: dict[str, Any] = {}
                    for fname, fmeta in v.items():
                        if (
                            fname == "accepted_voices"
                            and isinstance(fmeta, Mapping)
                            and isinstance(fmeta.get("value"), list)
                        ):
                            entry_copy = dict(fmeta)
                            entry_copy["value"] = [
                                str(item) for item in fmeta["value"][:10]
                            ]
                            entry_copy["voice_count"] = len(fmeta["value"])
                            bounded_env[str(fname)] = entry_copy
                        else:
                            bounded_env[str(fname)] = fmeta
                    caps["field_envelope"] = bounded_env
                else:
                    caps[str(k)] = v
            refused = raw_caps.get("refused_params")
            if isinstance(refused, list):
                learned_refusals.extend(str(p) for p in refused)
            modes = raw_caps.get("input_modes")
            if isinstance(modes, list):
                input_modes.extend(str(m) for m in modes if str(m) not in input_modes)
        params_summary: dict[str, Any] = {}
        schema = op_info.get("request_schema")
        if isinstance(schema, Mapping) and isinstance(
            schema.get("properties"), Mapping
        ):
            required_fields = {
                str(r) for r in (schema.get("required") or ()) if isinstance(r, str)
            }
            for fname, fprop in schema["properties"].items():
                if fname == "model" or not isinstance(fprop, Mapping):
                    continue
                entry_meta: dict[str, Any] = {"required": str(fname) in required_fields}
                for key in ("type", "enum", "minimum", "maximum", "default", "x-mcc"):
                    if key in fprop:
                        entry_meta[key] = fprop[key]
                params_summary[str(fname)] = entry_meta
        described_ops[str(op_name)] = {
            "endpoint": op_info.get("endpoint"),
            "capabilities": caps,
            "parameters": params_summary,
            "provenance": op_info.get("provenance"),
            "confidence": op_info.get("confidence"),
            "pricing": op_info.get("pricing"),
        }
    return {
        "id": ref,
        "provider": target.get("provider"),
        "provider_state": target.get("provider_state"),
        "rails": target.get("rails") or [],
        "operations": described_ops,
        "learned_refusals": sorted(set(learned_refusals)),
        "pricing": target.get("pricing"),
        "input_modes": input_modes,
        "voice_count": voice_count,
        "voices_sample": voices_sample,
    }


def _require_audio_body(body: bytes, content_type: str, tool_name: str) -> None:
    if not body:
        raise _HttpToolError(f"{tool_name} returned an empty audio body.")
    base_type = content_type.split(";", 1)[0].strip().lower()
    head = body[:64].lstrip().lower()
    is_non_audio = (
        base_type.startswith("text/")
        or base_type in {"application/json", "application/xml", "application/xhtml+xml"}
        or base_type.endswith("+json")
        or base_type.endswith("+xml")
    )
    looks_html_or_json = base_type in ("", "application/octet-stream") and (
        head.startswith(b"<!doctype html")
        or head.startswith(b"<html")
        or head.startswith(b"{")
    )
    if is_non_audio or looks_html_or_json:
        snippet = " ".join(body.decode("utf-8", errors="replace").split())[:200]
        raise _HttpToolError(
            f"{tool_name} returned non-audio content ({base_type or 'unknown'}): {snippet}"
        )


def _extract_idempotency_key(request: Request) -> str | None:
    if "idempotency-key" not in request.headers:
        return None
    try:
        return validate_idempotency_key(request.headers.get("idempotency-key"))
    except ValueError as exc:
        raise _HttpToolError(str(exc)) from exc


async def _close_stream(stream: AsyncIterator[Any] | None) -> None:
    if stream is None:
        return
    aclose = getattr(stream, "aclose", None)
    if aclose is not None:
        await aclose()


async def _execute_media_direct(
    request: Request,
    services: ApiServices,
    settings: Settings,
    media_request: MediaRequest,
    *,
    endpoint: str,
    inline_images: bool = False,
    lease: RequestRuntimeLease | None = None,
    mark_lease_released: Callable[[], None] | None = None,
) -> _DirectMediaAnswer:
    """Execute a media request in-process with ``request_id`` and diagnostics."""
    media = services.media
    if media is None:
        raise _HttpToolError("Media routing is not available in this server.")
    request_id = get_request_id(request) or new_request_id()
    active_lease: RequestRuntimeLease | None = lease
    lease_released = False
    capture: MediaCapture | None = None
    stream: AsyncIterator[Any] | None = None
    stream_handed_off = False

    async def _release_once() -> None:
        nonlocal lease_released
        if active_lease is not None and not lease_released:
            lease_released = True
            if mark_lease_released is not None:
                mark_lease_released()
            await active_lease.release()

    try:
        if active_lease is None:
            active_lease = await services.requests.acquire()
        live_settings = active_lease.settings
        await store_from_settings_off_loop(live_settings)
        capture = MediaCapture(
            live_settings,
            request_id=request_id,
            endpoint=endpoint,
            request=media_request,
            headers=request.headers,
            protocol="mcp_http",
            client_gone=request.is_disconnected,
        )
        _check_upload_sizes(live_settings, media_request.uploads)
        plan = MediaRouter(
            live_settings,
            probe_candidates=lambda: chat_probe_candidates(live_settings),
        ).plan(media_request)
        capture.set_plan(plan)
        stream = _executor(active_lease, media.resolver(live_settings)).execute(
            plan,
            request_id=request_id,
            on_attempt=capture.on_attempt,
            on_attempt_result=capture.record_attempt_result,
            commit_error_frames=_commit_error_frames,
        )
        first = await anext(stream)
    except StopAsyncIteration as exc:
        await _close_stream(stream)
        await _release_once()
        if capture is not None:
            await capture.finish("error", error=exc)
        raise _HttpToolError("The provider returned an empty answer.") from exc
    except Exception as exc:
        await _close_stream(stream)
        await _release_once()
        if capture is not None:
            await capture.finish("error", error=exc)
        raise _HttpToolError(str(exc)) from exc
    except BaseException:
        await _close_stream(stream)
        await _release_once()
        if capture is not None:
            await capture.finish("cancelled")
        raise

    assert active_lease is not None and capture is not None and stream is not None
    if inline_images and media_request.operation in (
        MEDIA_OPERATION_IMAGE_GENERATE,
        MEDIA_OPERATION_IMAGE_EDIT,
        MEDIA_OPERATION_IMAGE_VARIATION,
    ):
        complete_fn = _inlining_complete(media)
        stream_handed_off = True
        lease_released = True
        if mark_lease_released is not None:
            mark_lease_released()
        resp = await complete_fn(
            first, stream, active_lease, capture, _parser_for(media_request)
        )
        raw_bytes = resp.body if isinstance(resp.body, bytes) else bytes(resp.body)
        content_type = resp.headers.get("content-type", "application/json")
        diag = await asyncio.to_thread(capture.diagnostic_headers, price=True)
        return _DirectMediaAnswer(
            status_code=resp.status_code,
            body=raw_bytes,
            content_type=content_type,
            diagnostics=diag,
            request_id=request_id,
        )

    try:
        async for _extra in stream:
            pass
    except BaseException:
        if not stream_handed_off:
            await _close_stream(stream)
        raise
    finally:
        await _release_once()
    if not isinstance(first, MediaResponse):
        await capture.finish("error", error=RuntimeError("unexpected stream frame"))
        raise _HttpToolError("The provider streamed an unexpected response.")
    outputs: MediaOutputs = await asyncio.to_thread(_parser_for(media_request), first)
    await capture.finish_answered(outputs)
    diag = await asyncio.to_thread(
        capture.diagnostic_headers, outputs=outputs, price=True
    )
    return _DirectMediaAnswer(
        status_code=first.status_code,
        body=first.body,
        content_type=first.content_type or "application/json",
        diagnostics=diag,
        request_id=request_id,
    )


async def _submit_video_direct(
    request: Request,
    services: ApiServices,
    media_request: MediaRequest,
    *,
    endpoint: str,
    lease: RequestRuntimeLease | None = None,
    mark_lease_released: Callable[[], None] | None = None,
) -> tuple[dict[str, Any], dict[str, str], str]:
    media = services.media
    if media is None:
        raise _HttpToolError("Media routing is not available in this server.")
    request_id = get_request_id(request) or new_request_id()
    active_lease: RequestRuntimeLease | None = lease
    lease_released = False
    capture: MediaCapture | None = None
    stream: AsyncIterator[Any] | None = None

    async def _release_once() -> None:
        nonlocal lease_released
        if active_lease is not None and not lease_released:
            lease_released = True
            if mark_lease_released is not None:
                mark_lease_released()
            await active_lease.release()

    try:
        if active_lease is None:
            active_lease = await services.requests.acquire()
        settings = active_lease.settings
        store = await store_from_settings_off_loop(settings)
        if store is None:
            raise _HttpToolError("The request log is disabled; video jobs require it.")
        capture = MediaCapture(
            settings,
            request_id=request_id,
            endpoint=endpoint,
            request=media_request,
            headers=request.headers,
            protocol="mcp_http",
            client_gone=request.is_disconnected,
        )
        _check_upload_sizes(settings, media_request.uploads)
        plan = MediaRouter(
            settings,
            probe_candidates=lambda: chat_probe_candidates(settings),
        ).plan(media_request)
        capture.set_plan(plan)
        stream = _executor(active_lease, media.resolver(settings)).execute(
            plan,
            request_id=request_id,
            on_attempt=capture.on_attempt,
            on_attempt_result=capture.record_attempt_result,
            commit_error_frames=_commit_error_frames,
        )
        first = await anext(stream)
    except Exception as exc:
        await _close_stream(stream)
        await _release_once()
        if capture is not None:
            await capture.finish("error", error=exc)
        if isinstance(exc, _HttpToolError):
            raise
        raise _HttpToolError(str(exc)) from exc
    except BaseException:
        await _close_stream(stream)
        await _release_once()
        if capture is not None:
            await capture.finish("cancelled")
        raise

    assert active_lease is not None and capture is not None and stream is not None
    complete = _video_complete(media, media_request)
    lease_released = True
    if mark_lease_released is not None:
        mark_lease_released()
    response = await complete(
        first, stream, active_lease, capture, _parser_for(media_request)
    )
    diag = await asyncio.to_thread(capture.diagnostic_headers, price=True)
    resp_body = bytes(response.body)
    if response.status_code >= 400:
        raise _HttpToolError(resp_body.decode("utf-8", errors="replace")[:400])
    payload = json.loads(resp_body.decode("utf-8"))
    if not isinstance(payload, dict):
        raise _HttpToolError("Video submit returned non-object response.")
    return payload, diag, request_id


async def _poll_video_once(
    services: ApiServices,
    settings: Settings,
    video_id: str,
    request_id: str,
) -> dict[str, Any]:
    media = services.media
    if media is None:
        raise _HttpToolError("Media routing is not available in this server.")
    loaded = await _load(settings, video_id)
    if isinstance(loaded, JSONResponse):
        raise _HttpToolError(f"Video job {video_id!r} not found or store unavailable.")
    store, job = loaded
    client = _client_for(settings, media, job)
    if isinstance(client, JSONResponse):
        raise _HttpToolError(
            f"The API key that created video {video_id!r} is no longer configured."
        )
    try:
        updated, upstream = await _poll(
            store, client, job, request_id, pricing=media_pricing(settings)
        )
    except Exception as exc:
        raise _HttpToolError(str(exc)) from exc
    finally:
        await client.release()
    return video_object(updated, upstream)


def _parse_wait_seconds(arguments: Mapping[str, Any]) -> int:
    raw = arguments.get(WAIT_SECONDS_ARGUMENT)
    if raw is None:
        return 0
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise _HttpToolError("wait_seconds must be an integer between 0 and 45.")
    return max(0, min(45, raw))


def _parse_poll_interval(arguments: Mapping[str, Any]) -> int:
    raw = arguments.get(POLL_INTERVAL_SECONDS_ARGUMENT)
    if raw is None:
        return 5
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise _HttpToolError(
            "poll_interval_seconds must be an integer between 1 and 15."
        )
    return max(1, min(15, raw))


def _video_tool_result(
    operation: str,
    job: Mapping[str, Any],
    *,
    diagnostics: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    status = str(job.get("status") or "unknown")
    progress = job.get("progress")
    job_id = str(job.get("id") or "")
    done = status in _TERMINAL_VIDEO_STATUSES
    structured = _envelope(
        operation,
        ok=status != STATUS_FAILED,
        diagnostics=diagnostics,
        job=job,
        extra={
            "job_id": job_id or None,
            "status": status,
            "paths": [],
            "saved_count": 0,
            "progress": progress if isinstance(progress, int | float) else None,
            "poll_after_seconds": None if done else 5,
            "next_tool": None if done else TOOL_GET_VIDEO,
        },
    )
    text = f"Video job {job_id}: status={status}"
    if isinstance(progress, int | float):
        text += f", progress={progress}%"
    return _tool_ok(text, structured)


async def _sleep_poll(seconds: float) -> None:
    await asyncio.sleep(seconds)


async def _run_video_wait_sse(
    *,
    services: ApiServices,
    settings: Settings,
    req_id: Any,
    progress_token: str | int,
    protocol_version: str | None,
    operation: str,
    job: dict[str, Any],
    diagnostics: dict[str, str],
    request_id: str,
    wait_seconds: int,
    poll_interval: int,
) -> AsyncIterator[str]:
    deadline = time.monotonic() + wait_seconds
    current = job
    job_id = str(current.get("id") or "")
    yield format_sse_progress(
        progress_token,
        progress=current.get("progress") or 0,
        total=100,
        message=f"Video job {job_id} status={current.get('status')}",
    )
    while (
        job_id
        and str(current.get("status") or "") not in _TERMINAL_VIDEO_STATUSES
        and time.monotonic() < deadline
    ):
        remaining = deadline - time.monotonic()
        wait_for = min(float(poll_interval), max(0.0, remaining))
        if wait_for > 0:
            await _sleep_poll(wait_for)
        try:
            current = await _poll_video_once(services, settings, job_id, request_id)
        except _HttpToolError as exc:
            err_result = _tool_error(exc.message, operation=operation)
            yield format_sse_message(jsonrpc_result_payload(req_id, err_result))
            return
        pct = current.get("progress")
        yield format_sse_progress(
            progress_token,
            progress=pct if isinstance(pct, int | float) else 0,
            total=100,
            message=f"Video job {job_id} status={current.get('status')}",
        )
    final = _video_tool_result(operation, current, diagnostics=diagnostics)
    yield format_sse_message(jsonrpc_result_payload(req_id, final))


async def _prepare_body_and_uploads(
    tool: MediaTool,
    arguments: Mapping[str, Any],
    settings: Settings,
) -> tuple[dict[str, Any], tuple[MediaUpload, ...]]:
    uploads: list[MediaUpload] = []
    body: dict[str, Any] = {}
    file_args = tool.file_arguments
    skip_keys = {
        MODEL_ARGUMENT,
        SAVE_TO_ARGUMENT,
        WAIT_SECONDS_ARGUMENT,
        POLL_INTERVAL_SECONDS_ARGUMENT,
        "save_images",
    }
    for key, value in arguments.items():
        if key in skip_keys or value is None:
            continue
        file_spec = file_args.get(key)
        if file_spec is not None:
            if file_spec.many:
                items = value if isinstance(value, list) else [value]
                for idx, entry in enumerate(items):
                    uploads.append(
                        await _resolve_input_upload(
                            entry,
                            argument=key,
                            door_field=file_spec.door_field,
                            index=idx,
                            settings=settings,
                        )
                    )
            else:
                uploads.append(
                    await _resolve_input_upload(
                        value,
                        argument=key,
                        door_field=file_spec.door_field,
                        index=0,
                        settings=settings,
                    )
                )
            continue
        if (
            tool.operation == MEDIA_OPERATION_OCR
            and key in ("document_url", "image_url")
            and isinstance(value, str)
            and _is_http_url(value.strip())
        ):
            try:
                await asyncio.to_thread(
                    enforce_web_fetch_egress,
                    value.strip(),
                    _PUBLIC_EGRESS_POLICY,
                )
            except WebFetchEgressViolation as exc:
                raise _HttpToolError(
                    f"Refusing URL for '{key}' (SSRF guard): {exc}"
                ) from exc
        body[key] = value
    return body, tuple(uploads)


def _write_output_file(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        stem, suffix = path.stem, path.suffix
        for idx in range(1, 1000):
            candidate = path.parent / f"{stem}-{idx}{suffix}"
            if not candidate.exists():
                path = candidate
                break
    with path.open("xb") as handle:
        handle.write(data)
    return path


async def _handle_image_tool(
    request: Request,
    services: ApiServices,
    settings: Settings,
    tool: MediaTool,
    arguments: Mapping[str, Any],
    *,
    lease: RequestRuntimeLease | None = None,
    mark_lease_released: Callable[[], None] | None = None,
) -> dict[str, Any]:
    save_target = _check_http_save_to(settings, arguments.get(SAVE_TO_ARGUMENT))
    body, uploads = await _prepare_body_and_uploads(tool, arguments, settings)
    model = str(arguments.get(MODEL_ARGUMENT) or "")
    idem_key = _extract_idempotency_key(request)
    media_request = MediaRequest(
        operation=tool.operation,
        rail=MediaRail.IMAGE,
        model=model,
        body=body,
        stream=False,
        uploads=uploads,
        multipart=bool(uploads),
        idempotency_key=idem_key,
    )
    answer = await _execute_media_direct(
        request,
        services,
        settings,
        media_request,
        endpoint=tool.endpoint,
        inline_images=True,
        lease=lease,
        mark_lease_released=mark_lease_released,
    )
    if answer.status_code >= 400:
        raise _HttpToolError(answer.body.decode("utf-8", errors="replace")[:400])
    try:
        payload = json.loads(answer.body.decode("utf-8"))
    except ValueError as exc:
        raise _HttpToolError("Image response was not valid JSON.") from exc
    data_items = payload.get("data") if isinstance(payload, dict) else None
    usage = payload.get("usage") if isinstance(payload, dict) else None
    outputs: list[dict[str, Any]] = []
    saved_paths: list[str] = []
    for idx, item in enumerate(data_items if isinstance(data_items, list) else ()):
        if not isinstance(item, Mapping):
            continue
        b64 = item.get("b64_json")
        if isinstance(b64, str) and b64.strip():
            raw = _safe_b64decode(b64, f"data[{idx}].b64_json")
            mime = str(item.get("mime_type") or "image/png")
            sha = hashlib.sha256(raw).hexdigest()
            out_entry: dict[str, Any] = {
                "kind": "image",
                "mime_type": mime,
                "bytes": len(raw),
                "sha256": sha,
                "data_uri": f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}",
            }
            if save_target is not None:
                dest = (
                    save_target / f"mcc-image-{idx}.png"
                    if save_target.is_dir() or save_target.suffix == ""
                    else save_target
                )
                written = await asyncio.to_thread(_write_output_file, dest, raw)
                out_entry["path"] = str(written)
                saved_paths.append(str(written))
            outputs.append(out_entry)
        elif isinstance(item.get("url"), str) and item["url"].strip():
            outputs.append({"kind": "image", "url": item["url"].strip()})
    structured = _envelope(
        tool.operation,
        outputs=outputs,
        diagnostics=answer.diagnostics,
        usage=usage if isinstance(usage, Mapping) else None,
        extra={
            "paths": saved_paths,
            "saved_count": len(saved_paths),
            "model": answer.diagnostics.get(X_MCC_MODEL_USED_HEADER) or model or None,
        },
    )
    return _tool_ok(f"Generated {len(outputs)} image(s) via {tool.name}.", structured)


async def _handle_audio_bytes_tool(
    request: Request,
    services: ApiServices,
    settings: Settings,
    tool: MediaTool,
    arguments: Mapping[str, Any],
    *,
    lease: RequestRuntimeLease | None = None,
    mark_lease_released: Callable[[], None] | None = None,
) -> dict[str, Any]:
    save_target = _check_http_save_to(settings, arguments.get(SAVE_TO_ARGUMENT))
    body, uploads = await _prepare_body_and_uploads(tool, arguments, settings)
    model = str(arguments.get(MODEL_ARGUMENT) or "")
    rail = OPERATION_RAILS.get(tool.operation, MediaRail.TTS)
    idem_key = _extract_idempotency_key(request)
    media_request = MediaRequest(
        operation=tool.operation,
        rail=rail,
        model=model,
        body=body,
        stream=False,
        uploads=uploads,
        multipart=bool(uploads),
        idempotency_key=idem_key,
    )
    answer = await _execute_media_direct(
        request,
        services,
        settings,
        media_request,
        endpoint=tool.endpoint,
        lease=lease,
        mark_lease_released=mark_lease_released,
    )
    if answer.status_code >= 400:
        raise _HttpToolError(answer.body.decode("utf-8", errors="replace")[:400])
    mime = answer.content_type.split(";", 1)[0].strip().lower() or "audio/mpeg"
    _require_audio_body(answer.body, mime, tool.name)
    sha = hashlib.sha256(answer.body).hexdigest()
    out_entry: dict[str, Any] = {
        "kind": "audio",
        "mime_type": mime,
        "bytes": len(answer.body),
        "sha256": sha,
        "data_uri": f"data:{mime};base64,{base64.b64encode(answer.body).decode('ascii')}",
    }
    saved_paths: list[str] = []
    if save_target is not None:
        ext = mimetypes.guess_extension(mime) or ".mp3"
        dest = (
            save_target / f"mcc-audio{ext}"
            if save_target.is_dir() or save_target.suffix == ""
            else save_target
        )
        written = await asyncio.to_thread(_write_output_file, dest, answer.body)
        out_entry["path"] = str(written)
        saved_paths.append(str(written))
    structured = _envelope(
        tool.operation,
        outputs=[out_entry],
        diagnostics=answer.diagnostics,
        extra={
            "paths": saved_paths,
            "saved_count": len(saved_paths),
            "model": answer.diagnostics.get(X_MCC_MODEL_USED_HEADER) or model or None,
        },
    )
    return _tool_ok(
        f"Generated {len(answer.body)} bytes of audio ({mime}) via {tool.name}.",
        structured,
    )


async def _handle_transcript_tool(
    request: Request,
    services: ApiServices,
    settings: Settings,
    tool: MediaTool,
    arguments: Mapping[str, Any],
    *,
    lease: RequestRuntimeLease | None = None,
    mark_lease_released: Callable[[], None] | None = None,
) -> dict[str, Any]:
    body, uploads = await _prepare_body_and_uploads(tool, arguments, settings)
    model = str(arguments.get(MODEL_ARGUMENT) or "")
    idem_key = _extract_idempotency_key(request)
    media_request = MediaRequest(
        operation=tool.operation,
        rail=MediaRail.ASR,
        model=model,
        body=body,
        stream=False,
        uploads=uploads,
        multipart=bool(uploads),
        idempotency_key=idem_key,
    )
    answer = await _execute_media_direct(
        request,
        services,
        settings,
        media_request,
        endpoint=tool.endpoint,
        lease=lease,
        mark_lease_released=mark_lease_released,
    )
    if answer.status_code >= 400:
        raise _HttpToolError(answer.body.decode("utf-8", errors="replace")[:400])
    raw_text = answer.body.decode("utf-8", errors="replace")
    usage: Mapping[str, Any] | None = None
    transcript_text = raw_text
    try:
        parsed = json.loads(raw_text)
        if isinstance(parsed, dict):
            if isinstance(parsed.get("text"), str):
                transcript_text = parsed["text"]
            if isinstance(parsed.get("usage"), Mapping):
                usage = parsed["usage"]
    except ValueError:
        pass
    structured = _envelope(
        tool.operation,
        outputs=[{"kind": "text", "text": transcript_text}],
        diagnostics=answer.diagnostics,
        usage=usage,
        extra={
            "text": transcript_text,
            "model": answer.diagnostics.get(X_MCC_MODEL_USED_HEADER) or model or None,
        },
    )
    return _tool_ok(transcript_text, structured)


async def _handle_ocr_tool(
    request: Request,
    services: ApiServices,
    settings: Settings,
    tool: MediaTool,
    arguments: Mapping[str, Any],
    *,
    lease: RequestRuntimeLease | None = None,
    mark_lease_released: Callable[[], None] | None = None,
) -> dict[str, Any]:
    _check_http_save_to(settings, arguments.get(SAVE_TO_ARGUMENT))
    body, uploads = await _prepare_body_and_uploads(tool, arguments, settings)
    model = str(arguments.get(MODEL_ARGUMENT) or "")
    idem_key = _extract_idempotency_key(request)
    media_request = MediaRequest(
        operation=MEDIA_OPERATION_OCR,
        rail=MediaRail.OCR,
        model=model,
        body=body,
        stream=False,
        uploads=uploads,
        multipart=bool(uploads),
        idempotency_key=idem_key,
    )
    answer = await _execute_media_direct(
        request,
        services,
        settings,
        media_request,
        endpoint=OCR_ENDPOINT,
        lease=lease,
        mark_lease_released=mark_lease_released,
    )
    if answer.status_code >= 400:
        raise _HttpToolError(answer.body.decode("utf-8", errors="replace")[:400])
    raw_text = answer.body.decode("utf-8", errors="replace")
    extracted = raw_text
    usage: Mapping[str, Any] | None = None
    try:
        parsed = json.loads(raw_text)
        if isinstance(parsed, dict):
            pages = parsed.get("pages")
            if isinstance(pages, list):
                extracted = "\n\n".join(
                    str(p.get("markdown") or p.get("text") or "")
                    for p in pages
                    if isinstance(p, Mapping)
                )
            elif isinstance(parsed.get("text"), str):
                extracted = parsed["text"]
            if isinstance(parsed.get("usage"), Mapping):
                usage = parsed["usage"]
    except ValueError:
        pass
    structured = _envelope(
        MEDIA_OPERATION_OCR,
        outputs=[{"kind": "text", "text": extracted}],
        diagnostics=answer.diagnostics,
        usage=usage,
        extra={
            "text": extracted,
            "paths": [],
            "saved_count": 0,
            "model": answer.diagnostics.get(X_MCC_MODEL_USED_HEADER) or model or None,
        },
    )
    return _tool_ok(extracted or "OCR completed.", structured)


async def _handle_free_tool(
    services: ApiServices,
    settings: Settings,
    catalogue: Mapping[str, Any],
    tool: MediaTool,
    arguments: Mapping[str, Any],
) -> dict[str, Any]:
    if tool.name == TOOL_MEDIA_STATUS:
        rails = [
            {
                "rail": r.get("rail"),
                "label": r.get("label"),
                "models": list(r.get("models") or ()),
            }
            for r in (catalogue.get("rails") or ())
            if isinstance(r, Mapping)
        ]
        matched_models: list[dict[str, Any]] = []
        raw_model = arguments.get(MODEL_ARGUMENT)
        if isinstance(raw_model, str) and raw_model.strip():
            matched_models.append(
                _describe_model_from_catalogue(
                    catalogue,
                    raw_model.strip(),
                    str(arguments.get(OPERATION_ARGUMENT) or "").strip(),
                )
            )
        structured = _envelope(
            TOOL_MEDIA_STATUS,
            extra={
                "rails": rails,
                "matched_models": matched_models,
                "matched_operations": [],
                "allow_local_files": bool(settings.media_mcp_http_allow_local_files),
            },
        )
        return _tool_ok(
            f"MCC HTTP MCP media server ready ({len(rails)} rail(s)).",
            structured,
        )

    if tool.name == TOOL_LIST_MEDIA_MODELS:
        rail_filter = str(arguments.get(RAIL_ARGUMENT) or "").strip().lower()
        op_filter = str(arguments.get(OPERATION_ARGUMENT) or "").strip().lower()
        provider_filter = str(arguments.get(PROVIDER_ARGUMENT) or "").strip().lower()
        cap_filter = str(arguments.get(CAPABILITY_ARGUMENT) or "").strip().lower()
        source_filter = str(arguments.get(SOURCE_ARGUMENT) or "").strip().lower()
        raw_cat_only = arguments.get(CATALOG_ONLY_ARGUMENT)
        cat_only_filter = raw_cat_only if isinstance(raw_cat_only, bool) else None
        matched: list[dict[str, Any]] = []
        for entry in catalogue.get("data") or ():
            if not isinstance(entry, Mapping):
                continue
            compact = _entry_compact_model(entry)
            if rail_filter and not any(
                str(r.get("rail") or "").lower() == rail_filter
                for r in compact["rails"]
            ):
                continue
            if op_filter and op_filter not in {
                op.lower() for op in compact["operations"]
            }:
                continue
            if provider_filter and compact["provider"].lower() != provider_filter:
                continue
            if cap_filter and cap_filter not in {
                c.lower() for c in compact["capabilities"]
            }:
                continue
            if source_filter:
                hay = {s.lower() for s in compact.get("sources") or ()} | {
                    compact["provider_state"].lower()
                }
                if source_filter not in hay:
                    continue
            if (
                cat_only_filter is not None
                and compact["catalog_only"] is not cat_only_filter
            ):
                continue
            matched.append(compact)
        structured = _envelope(
            TOOL_LIST_MEDIA_MODELS,
            extra={"models": matched, "count": len(matched)},
        )
        return _tool_ok(f"Media models ({len(matched)}).", structured)

    if tool.name == TOOL_DESCRIBE_MEDIA_MODEL:
        raw_model = arguments.get(MODEL_ARGUMENT)
        model_query = raw_model.strip() if isinstance(raw_model, str) else ""
        if not model_query:
            raise _HttpToolError("describe_media_model requires 'model'.")
        op_filter = str(arguments.get(OPERATION_ARGUMENT) or "").strip()
        detail = _describe_model_from_catalogue(catalogue, model_query, op_filter)
        structured = _envelope(TOOL_DESCRIBE_MEDIA_MODEL, extra={"model": detail})
        return _tool_ok(f"Model: {detail['id']}", structured)

    if tool.name == TOOL_PLAN_MEDIA_REQUEST:
        raw_op = arguments.get(OPERATION_ARGUMENT)
        operation = raw_op.strip() if isinstance(raw_op, str) else ""
        if not operation:
            raise _HttpToolError("plan_media_request requires 'operation'.")
        model = str(arguments.get(MODEL_ARGUMENT) or "").strip()
        rail = str(arguments.get(RAIL_ARGUMENT) or "").strip() or None
        raw_params = arguments.get(PARAMS_ARGUMENT)
        params = dict(raw_params) if isinstance(raw_params, Mapping) else {}
        learned = services.admin.learned_facts_by_model()
        cached_infos = {
            info.model_id: info
            for info in services.requests.cached_prefixed_model_infos()
        }
        descriptors = get_provider_registry().all_descriptors()
        overrides = current_media_overrides()
        pricer = _make_plan_pricer(settings)
        policy_pricer = _make_policy_pricer(settings)
        try:
            plan = await asyncio.to_thread(
                build_media_plan,
                settings,
                operation=operation,
                model=model,
                params=params,
                rail_override=rail,
                learned_by_model=learned,
                descriptors=descriptors,
                cached_infos=cached_infos,
                overrides_doc=overrides,
                price_fn=pricer,
                policy_price_fn=policy_pricer,
            )
        except ValueError as exc:
            raise _HttpToolError(str(exc)) from exc
        est = plan.get("estimated_cost")
        est_usd = est.get("usd") if isinstance(est, Mapping) else None
        est_source = est.get("source") if isinstance(est, Mapping) else "unpriced"
        policy = plan.get("policy_check")
        allowed = policy.get("allowed", True) if isinstance(policy, Mapping) else True
        warnings = [str(w) for w in (plan.get("warnings") or ()) if isinstance(w, str)]
        structured = _envelope(
            operation,
            ok=bool(allowed),
            warnings=warnings,
            extra={"plan": dict(plan)},
        )
        structured["routing"] = {
            "model_used": plan.get("model_selected"),
            "provider_used": plan.get("provider"),
            "endpoint_used": plan.get("surface"),
            "surface_source": plan.get("surface_source"),
        }
        structured["adaptation_report"] = plan.get("adaptation_report")
        structured["cost"] = {"usd": est_usd, "source": est_source}
        return _tool_ok(
            f"Plan for {operation}: model={plan.get('model_selected') or 'none'}, "
            f"surface={plan.get('surface') or 'none'}.",
            structured,
        )

    if tool.name == TOOL_LIST_VOICES:
        learned = services.admin.learned_facts_by_model()
        cached_infos = {
            info.model_id: info
            for info in services.requests.cached_prefixed_model_infos()
        }
        live = services.requests.openrouter_live_catalogue()
        litellm = services.requests.litellm_model_catalogue()
        models_dev = models_dev_entry_lookup()
        voices_payload = await asyncio.to_thread(
            _collect_audio_voices,
            settings,
            cached_infos,
            learned,
            provider_filter=str(arguments.get(PROVIDER_ARGUMENT) or "") or None,
            model_filter=str(arguments.get(MODEL_ARGUMENT) or "") or None,
            live=live,
            litellm=litellm,
            models_dev_lookup=models_dev,
        )
        voices = voices_payload.get("voices") or []
        by_model = voices_payload.get("by_model") or {}
        structured = _envelope(
            TOOL_LIST_VOICES,
            extra={"voices": voices, "by_model": by_model},
        )
        return _tool_ok(f"Voices ({len(voices)}).", structured)

    if tool.name == TOOL_LIST_VIDEOS:
        store = await store_from_settings_off_loop(settings)
        if store is None:
            raise _HttpToolError("The request log is disabled; video jobs require it.")
        raw_order = str(arguments.get(ORDER_ARGUMENT) or "desc").strip().lower()
        order = "asc" if raw_order == "asc" else "desc"
        raw_limit = arguments.get(LIMIT_ARGUMENT)
        limit = (
            raw_limit
            if isinstance(raw_limit, int)
            and not isinstance(raw_limit, bool)
            and raw_limit > 0
            else None
        )
        after = str(arguments.get(AFTER_ARGUMENT) or "").strip() or None
        rows = await asyncio.to_thread(
            store.list_media_jobs, after=after, limit=limit, order=order
        )
        data = [video_object(row) for row in rows]
        structured = _envelope(TOOL_LIST_VIDEOS, extra={"data": data})
        return _tool_ok(f"Video jobs ({len(data)}).", structured)

    if tool.name == TOOL_DELETE_VIDEO:
        video_id = str(arguments.get(VIDEO_ID_ARGUMENT) or "").strip()
        if not video_id:
            raise _HttpToolError("delete_video requires 'video_id'.")
        media = services.media
        if media is None:
            raise _HttpToolError("Media routing is not available in this server.")
        loaded = await _load(settings, video_id)
        if isinstance(loaded, JSONResponse):
            raise _HttpToolError(f"Video job {video_id!r} not found.")
        store, job = loaded
        dialect = _job_dialect(job)
        if (
            _declared(
                str(job["provider"]),
                MEDIA_OPERATION_VIDEO_DELETE,
                job_dialect=dialect,
            )
            is not None
        ):
            client = _client_for(settings, media, job)
            if isinstance(client, JSONResponse):
                raise _HttpToolError(
                    f"The API key for video {video_id!r} is no longer configured."
                )
            try:
                await client.call(
                    MEDIA_OPERATION_VIDEO_DELETE,
                    str(job["upstream_id"]),
                    model=str(job["model"]),
                    request_id=new_request_id(),
                    job_dialect=dialect,
                )
            except Exception as exc:
                raise _HttpToolError(str(exc)) from exc
            finally:
                await client.release()
        await asyncio.to_thread(store.delete_media_job, video_id)
        structured = _envelope(
            TOOL_DELETE_VIDEO, extra={"id": video_id, "deleted": True}
        )
        return _tool_ok(f"Deleted video job {video_id}.", structured)

    raise _HttpToolError(f"Unsupported tool: {tool.name}")


def _disabled_response(request: Request, req_id: Any) -> Response:
    return render_mcp_response(
        request,
        jsonrpc_error_payload(
            req_id,
            code=MCP_ERROR_DISABLED,
            message=(
                "HTTP MCP media endpoint is disabled (MEDIA_MCP_HTTP_ENABLED=false)."
            ),
        ),
        status_code=503,
    )


@media_mcp_http_router.head(
    MEDIA_MCP_HTTP_ENDPOINT, dependencies=[Depends(require_proxy_auth)]
)
@media_mcp_http_router.options(
    MEDIA_MCP_HTTP_ENDPOINT, dependencies=[Depends(require_proxy_auth)]
)
async def probe_media_mcp(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> Response:
    """Report supported HTTP methods on the Streamable HTTP media MCP endpoint."""
    if not settings.media_mcp_http_enabled:
        return _disabled_response(request, None)
    return Response(status_code=204, headers={"Allow": "POST, HEAD, OPTIONS"})


@media_mcp_http_router.post(
    MEDIA_MCP_HTTP_ENDPOINT, dependencies=[Depends(require_proxy_auth)]
)
async def handle_media_mcp(
    request: Request,
    services: ApiServices = Depends(get_services),
) -> Response:
    """Handle one Streamable HTTP JSON-RPC 2.0 request for ``POST /v1/mcp/media``."""
    lease = await services.requests.acquire()
    lease_transferred = False

    def _mark_lease_released() -> None:
        nonlocal lease_transferred
        lease_transferred = True

    try:
        settings = lease.settings
        if not settings.media_mcp_http_enabled:
            return _disabled_response(request, None)

        raw_body = await request.body()
        peeked, _peek_err = parse_jsonrpc_request(request, raw_body)
        if peeked is not None and (
            peeked.is_notification or peeked.method in ("ping", "initialize")
        ):

            async def _unused_call_tool(_parsed: ParsedJsonRpcRequest) -> Response:
                raise RuntimeError("unreachable for ping/notification/initialize")

            return await dispatch_mcp_jsonrpc(
                request,
                server_name=MCP_MEDIA_SERVER_NAME,
                server_version=_SERVER_VERSION,
                list_tools=lambda: (),
                call_tool=_unused_call_tool,
            )

        learned = services.admin.learned_facts_by_model()
        catalogue = await asyncio.to_thread(
            _build_catalogue, services, settings, learned
        )
        tools = derive_tools(catalogue)
        tools_by_name = {tool.name: tool for tool in tools}
        defs = tool_definitions(tools)

        async def _call_tool(parsed: ParsedJsonRpcRequest) -> Response:
            nonlocal lease_transferred
            params = parsed.params
            req_id = parsed.req_id
            negotiated = (
                negotiate_protocol_version(parsed.explicit_protocol_version)
                if parsed.explicit_protocol_version is not None
                else None
            )
            if not isinstance(params, dict):
                return render_mcp_response(
                    request,
                    jsonrpc_error_payload(
                        req_id,
                        code=MCP_ERROR_INVALID_PARAMS,
                        message=(
                            "Invalid params: 'params' must be an object with 'name' "
                            f"and 'arguments'. Available tools: {', '.join(tools_by_name)}."
                        ),
                        data={
                            "available_tools": {
                                t.name: t.definition["inputSchema"] for t in tools
                            }
                        },
                    ),
                    protocol_version=negotiated,
                )
            tool_name = params.get("name")
            if not isinstance(tool_name, str) or tool_name not in tools_by_name:
                return render_mcp_response(
                    request,
                    jsonrpc_error_payload(
                        req_id,
                        code=MCP_ERROR_INVALID_PARAMS,
                        message=(
                            f"Invalid params: unknown tool {tool_name!r}. "
                            f"Available tools: {', '.join(tools_by_name)}."
                        ),
                        data={
                            "available_tools": {
                                t.name: t.definition["inputSchema"] for t in tools
                            }
                        },
                    ),
                    protocol_version=negotiated,
                )
            tool = tools_by_name[tool_name]
            raw_args = params.get("arguments", {})
            if not isinstance(raw_args, dict):
                return render_mcp_response(
                    request,
                    jsonrpc_result_payload(
                        req_id,
                        _tool_error(
                            f"Invalid arguments for {tool_name}: expected a JSON object.",
                            operation=tool.operation or tool_name,
                            schema=tool.definition["inputSchema"],
                        ),
                    ),
                    protocol_version=negotiated,
                )

            try:
                if tool_name in (
                    TOOL_GENERATE_IMAGE,
                    TOOL_EDIT_IMAGE,
                    TOOL_CREATE_IMAGE_VARIATION,
                ):
                    result = await _handle_image_tool(
                        request,
                        services,
                        settings,
                        tool,
                        raw_args,
                        lease=lease,
                        mark_lease_released=_mark_lease_released,
                    )
                elif tool_name in (
                    TOOL_SPEAK,
                    TOOL_GENERATE_MUSIC,
                    TOOL_GENERATE_SOUND_EFFECT,
                ):
                    result = await _handle_audio_bytes_tool(
                        request,
                        services,
                        settings,
                        tool,
                        raw_args,
                        lease=lease,
                        mark_lease_released=_mark_lease_released,
                    )
                elif tool_name in (TOOL_TRANSCRIBE, TOOL_TRANSLATE_AUDIO):
                    result = await _handle_transcript_tool(
                        request,
                        services,
                        settings,
                        tool,
                        raw_args,
                        lease=lease,
                        mark_lease_released=_mark_lease_released,
                    )
                elif tool_name == TOOL_OCR_DOCUMENT:
                    result = await _handle_ocr_tool(
                        request,
                        services,
                        settings,
                        tool,
                        raw_args,
                        lease=lease,
                        mark_lease_released=_mark_lease_released,
                    )
                elif tool_name in (TOOL_CREATE_VIDEO, TOOL_EDIT_VIDEO):
                    wait_seconds = _parse_wait_seconds(raw_args)
                    poll_interval = _parse_poll_interval(raw_args)
                    body, uploads = await _prepare_body_and_uploads(
                        tool, raw_args, settings
                    )
                    model = str(raw_args.get(MODEL_ARGUMENT) or "")
                    idem_key = _extract_idempotency_key(request)
                    media_request = MediaRequest(
                        operation=tool.operation,
                        rail=MediaRail.VIDEO,
                        model=model,
                        body=body,
                        stream=False,
                        uploads=uploads,
                        multipart=bool(uploads),
                        idempotency_key=idem_key,
                    )
                    job, diag, rid = await _submit_video_direct(
                        request,
                        services,
                        media_request,
                        endpoint=tool.endpoint or VIDEOS_ENDPOINT,
                        lease=lease,
                        mark_lease_released=_mark_lease_released,
                    )
                    if wait_seconds > 0 and wants_sse_stream(request):
                        sse_lease = await services.requests.acquire()
                        try:
                            token = (
                                parsed.progress_token
                                if parsed.progress_token is not None
                                else f"video-poll-{req_id}"
                            )
                            headers = {"Cache-Control": "no-cache"}
                            if negotiated:
                                headers["MCP-Protocol-Version"] = negotiated
                            stream_resp = ManagedStreamingResponse(
                                _run_video_wait_sse(
                                    services=services,
                                    settings=sse_lease.settings,
                                    req_id=req_id,
                                    progress_token=token,
                                    protocol_version=negotiated,
                                    operation=tool.operation,
                                    job=job,
                                    diagnostics=diag,
                                    request_id=rid,
                                    wait_seconds=wait_seconds,
                                    poll_interval=poll_interval,
                                ),
                                status_code=200,
                                media_type="text/event-stream",
                                headers=headers,
                            )
                            bound = await bind_response_lifetime(
                                stream_resp, sse_lease.release
                            )
                        except BaseException:
                            await sse_lease.release()
                            raise
                        lease_transferred = True
                        assert isinstance(bound, Response)
                        return bound
                    if wait_seconds > 0:
                        job_id = str(job.get("id") or "")
                        deadline = time.monotonic() + wait_seconds
                        while (
                            job_id
                            and str(job.get("status") or "")
                            not in _TERMINAL_VIDEO_STATUSES
                            and time.monotonic() < deadline
                        ):
                            remaining = deadline - time.monotonic()
                            await _sleep_poll(
                                min(float(poll_interval), max(0.0, remaining))
                            )
                            job = await _poll_video_once(
                                services, settings, job_id, rid
                            )
                    result = _video_tool_result(tool.operation, job, diagnostics=diag)
                elif tool_name == TOOL_GET_VIDEO:
                    _check_http_save_to(settings, raw_args.get(SAVE_TO_ARGUMENT))
                    video_id = str(raw_args.get(VIDEO_ID_ARGUMENT) or "").strip()
                    if not video_id:
                        raise _HttpToolError("get_video requires 'video_id'.")
                    wait_seconds = _parse_wait_seconds(raw_args)
                    poll_interval = _parse_poll_interval(raw_args)
                    rid = get_request_id(request) or new_request_id()
                    job = await _poll_video_once(services, settings, video_id, rid)
                    if wait_seconds > 0 and wants_sse_stream(request):
                        token = (
                            parsed.progress_token
                            if parsed.progress_token is not None
                            else f"video-poll-{req_id}"
                        )
                        headers = {"Cache-Control": "no-cache"}
                        if negotiated:
                            headers["MCP-Protocol-Version"] = negotiated
                        stream_resp = ManagedStreamingResponse(
                            _run_video_wait_sse(
                                services=services,
                                settings=settings,
                                req_id=req_id,
                                progress_token=token,
                                protocol_version=negotiated,
                                operation=TOOL_GET_VIDEO,
                                job=job,
                                diagnostics={},
                                request_id=rid,
                                wait_seconds=wait_seconds,
                                poll_interval=poll_interval,
                            ),
                            status_code=200,
                            media_type="text/event-stream",
                            headers=headers,
                        )
                        bound = await bind_response_lifetime(stream_resp, lease.release)
                        lease_transferred = True
                        assert isinstance(bound, Response)
                        return bound
                    if wait_seconds > 0:
                        deadline = time.monotonic() + wait_seconds
                        while (
                            str(job.get("status") or "") not in _TERMINAL_VIDEO_STATUSES
                            and time.monotonic() < deadline
                        ):
                            remaining = deadline - time.monotonic()
                            await _sleep_poll(
                                min(float(poll_interval), max(0.0, remaining))
                            )
                            job = await _poll_video_once(
                                services, settings, video_id, rid
                            )
                    result = _video_tool_result(TOOL_GET_VIDEO, job)
                else:
                    result = await _handle_free_tool(
                        services, settings, catalogue, tool, raw_args
                    )
            except _HttpToolError as exc:
                result = _tool_error(
                    exc.message,
                    operation=tool.operation or tool_name,
                    schema=tool.definition["inputSchema"],
                )

            return render_mcp_response(
                request,
                jsonrpc_result_payload(req_id, result),
                protocol_version=negotiated,
            )

        return await dispatch_mcp_jsonrpc(
            request,
            server_name=MCP_MEDIA_SERVER_NAME,
            server_version=_SERVER_VERSION,
            list_tools=lambda: defs,
            call_tool=_call_tool,
        )
    finally:
        if not lease_transferred:
            await lease.release()
