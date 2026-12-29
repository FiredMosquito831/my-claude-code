"""Validation-first dialect, encoding, and surface probing for media hosts (8.80.0).

Extends MCC's bounded probing philosophy (``reasoning_probe.py`` and
``capability_probes.py``) to media endpoints without ever running on the
request hot path or triggering billed generations:

1. **Encoding dialect (``json`` vs ``multipart``):** probes candidate wire
   encodings with :func:`is_media_encoding_refusal` to learn
   ``FACT_MEDIA_ENCODING_REFUSED``.
2. **Endpoint / surface dialect:** probes candidate surfaces on a
   ``ResolvedMediaEndpointLadder``: ``404``/``405``/surface-shaped failures
   learn ``FACT_MEDIA_ENDPOINT_REFUSED`` while protocol validation
   (``400``/``422``) confirms ``FACT_MEDIA_ENDPOINT_SURFACE``.
3. **Parameter & enum vocabulary:** probes validation-only payloads and
   sentinel parameter values via :func:`parse_media_param_refusal` to learn
   ``FACT_MEDIA_PARAM_REFUSED``, ``FACT_MEDIA_PARAM_REQUIRED``, and
   ``FACT_MEDIA_PARAM_ENUM``.

Strictly ``IV.6``-compliant: zero model-name branching or vendor literals.
"""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

import httpx
from loguru import logger

from my_claude_code.config.media_drivers import MediaDriverSpec, driver_spec_for_shape
from my_claude_code.config.media_surfaces import (
    MEDIA_ENCODING_JSON,
    MEDIA_ENCODING_MULTIPART,
    MEDIA_OPERATION_IMAGE_EDIT,
    MEDIA_OPERATION_IMAGE_GENERATE,
    MEDIA_OPERATION_IMAGE_VARIATION,
    MEDIA_OPERATION_MUSIC_GENERATE,
    MEDIA_OPERATION_OCR,
    MEDIA_OPERATION_SFX_GENERATE,
    MEDIA_OPERATION_SPEECH,
    MEDIA_OPERATION_TRANSCRIBE,
    MEDIA_OPERATION_TRANSLATE,
    MEDIA_OPERATION_VIDEO_CREATE,
    MEDIA_OPERATION_VIDEO_EDIT,
    MEDIA_SHAPE_CHATGPT_OAUTH_RESPONSES_IMAGE,
    MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE,
    MEDIA_SHAPE_GEMINI_NATIVE_OCR,
    MEDIA_SHAPE_GEMINI_PREDICT_IMAGE,
    MEDIA_SHAPE_GEMINI_TRANSCRIBE,
    MEDIA_SHAPE_GEMINI_TRANSLATE,
    MEDIA_SHAPE_GEMINI_TTS,
    MEDIA_SHAPE_GEMINI_VEO_LRO,
    MEDIA_SHAPE_MISTRAL_IMAGE_TOOL,
    MEDIA_SHAPE_MISTRAL_OCR,
    MEDIA_SHAPE_NIM_RIVA_GRPC,
    MEDIA_SHAPE_OPENROUTER_CHAT_IMAGE,
    MEDIA_SHAPE_VISION_OCR_CHAT,
    MediaSurface,
    media_url,
    model_path,
    surface_key,
)
from my_claude_code.providers.recovery import (
    FACT_MEDIA_ENCODING_REFUSED,
    FACT_MEDIA_ENDPOINT_REFUSED,
    FACT_MEDIA_ENDPOINT_SURFACE,
    FACT_MEDIA_PARAM_ENUM,
    FACT_MEDIA_PARAM_REFUSED,
    FACT_MEDIA_PARAM_REQUIRED,
    FACT_MEDIA_VOICE_CATALOG,
)
from my_claude_code.providers.socks_deadline import bound_socks_handshake

from .auth_signers import auth_headers_for_driver
from .download import MediaDownloadBlockedError, ResolveHost, send_media_get
from .multipart import MultipartBody
from .param_refusal import (
    PASSTHROUGH_SHAPES,
    REFUSED,
    REQUIRED,
    is_media_encoding_refusal,
    is_media_surface_shaped_failure,
    is_model_not_found_error,
    parse_media_param_refusal,
)

ProbeStatus = Literal[
    "learned", "confirmed", "ignored", "unprobeable", "not_sent", "unknown"
]
VoiceProbeStatus = Literal["learned", "empty", "unavailable", "failed", "not_sent"]

PROBE_TIMEOUT_SECONDS = 30.0
PROBE_SENTINEL_PARAM = "__mcc_probe_invalid_param"
PROBE_SENTINEL_ENUM_VALUE = "__mcc_invalid_enum__"
MAX_VOICE_CATALOG_STORED = 500
_MAX_VOICE_CATALOG_BYTES = 1024 * 1024

UNPROBEABLE_STATUSES: frozenset[int] = frozenset({401, 402, 403})
_VALIDATION_STATUSES: frozenset[int] = frozenset({400, 415, 422})
_MAX_PROBE_BODY_BYTES = 64 * 1024
_MAX_EVIDENCE_CHARS = 220

#: Non-passthrough chat-wrapped probes send an empty chat body, which only
#: proves chat endpoint reachability -- never per-model image/OCR generation.
_CHAT_REACHABILITY_ONLY_SHAPES: frozenset[str] = frozenset(
    {
        MEDIA_SHAPE_MISTRAL_IMAGE_TOOL,
        MEDIA_SHAPE_OPENROUTER_CHAT_IMAGE,
        MEDIA_SHAPE_VISION_OCR_CHAT,
    }
)

#: Operations where OpenAI SDKs default to multipart/form-data.
_MULTIPART_CAPABLE_OPERATIONS: frozenset[str] = frozenset(
    {
        MEDIA_OPERATION_IMAGE_EDIT,
        MEDIA_OPERATION_IMAGE_VARIATION,
        MEDIA_OPERATION_TRANSCRIBE,
        MEDIA_OPERATION_TRANSLATE,
        MEDIA_OPERATION_VIDEO_CREATE,
        MEDIA_OPERATION_VIDEO_EDIT,
    }
)

#: Candidate optional parameters probed with sentinel invalid values (never
#: carrying core inputs like ``prompt``, ``input``, ``file``, or ``document``).
_OPERATION_PROBE_FIELDS: dict[str, tuple[str, ...]] = {
    MEDIA_OPERATION_IMAGE_GENERATE: ("size", "aspect_ratio", "response_format"),
    MEDIA_OPERATION_IMAGE_EDIT: ("size", "aspect_ratio", "response_format"),
    MEDIA_OPERATION_IMAGE_VARIATION: ("size", "response_format"),
    MEDIA_OPERATION_SPEECH: ("voice", "response_format"),
    MEDIA_OPERATION_TRANSCRIBE: ("response_format",),
    MEDIA_OPERATION_TRANSLATE: ("response_format",),
    MEDIA_OPERATION_VIDEO_CREATE: ("size", "aspect_ratio", "seconds"),
    MEDIA_OPERATION_VIDEO_EDIT: ("size", "aspect_ratio"),
    MEDIA_OPERATION_OCR: ("output_format",),
    MEDIA_OPERATION_MUSIC_GENERATE: ("duration_seconds", "output_format"),
    MEDIA_OPERATION_SFX_GENERATE: ("duration_seconds", "output_format"),
}

_SENSITIVE_TOKEN_RE = re.compile(
    r"(?:Bearer\s+\S+|sk-[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{16,})",
    re.I,
)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _sanitize_evidence(raw: bytes | str, fallback: str = "") -> str:
    """Extract a short, credential-free error summary from a validation body."""

    text = raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else raw
    cleaned = ""
    if text:
        try:
            doc = json.loads(text)
        except ValueError:
            doc = None
        if isinstance(doc, dict):
            err = doc.get("error")
            if isinstance(err, dict) and isinstance(err.get("message"), str):
                cleaned = err["message"]
            elif isinstance(err, str):
                cleaned = err
            elif isinstance(doc.get("message"), str):
                cleaned = doc["message"]
            elif isinstance(doc.get("detail"), str):
                cleaned = doc["detail"]
        if not cleaned:
            cleaned = text
    cleaned = " ".join(cleaned.split())
    cleaned = _SENSITIVE_TOKEN_RE.sub("[redacted]", cleaned)
    if not cleaned:
        cleaned = fallback
    return cleaned[:_MAX_EVIDENCE_CHARS]


@dataclass(frozen=True, slots=True)
class MediaProbeFact:
    """One learned or confirmed deployment fact ready for ``learned_facts.json``."""

    fact_kind: str
    value: Any
    detail: str
    evidence: str = ""

    def as_payload(self) -> dict[str, Any]:
        return {
            "fact_kind": self.fact_kind,
            "value": self.value,
            "detail": self.detail,
            "evidence": self.evidence,
        }


@dataclass(frozen=True, slots=True)
class MediaProbeOutcome:
    """Result of probing one ``(model, operation)`` across candidate surfaces."""

    operation: str
    status: ProbeStatus
    surface_key: str = ""
    detail: str = ""
    probed_at: str = ""
    refused_encodings: tuple[str, ...] = ()
    refused_surfaces: tuple[str, ...] = ()
    confirmed_surfaces: tuple[str, ...] = ()
    required_params: tuple[str, ...] = ()
    refused_params: tuple[str, ...] = ()
    param_enums: tuple[tuple[str, tuple[str, ...]], ...] = ()
    facts: tuple[MediaProbeFact, ...] = ()

    def as_payload(self) -> dict[str, Any]:
        """Serialize for API responses without raw response blobs or secrets."""

        return {
            "operation": self.operation,
            "status": self.status,
            "surface_key": self.surface_key,
            "detail": self.detail,
            "probed_at": self.probed_at,
            "refused_encodings": list(self.refused_encodings),
            "refused_surfaces": list(self.refused_surfaces),
            "confirmed_surfaces": list(self.confirmed_surfaces),
            "required_params": list(self.required_params),
            "refused_params": list(self.refused_params),
            "param_enums": {field: list(values) for field, values in self.param_enums},
            "facts": [fact.as_payload() for fact in self.facts],
        }


def _auth_headers(
    api_key: str,
    auth_header: str | None,
    *,
    driver_spec: MediaDriverSpec | None = None,
) -> dict[str, str]:
    return auth_headers_for_driver(
        driver_spec,
        api_key,
        auth_header_override=auth_header,
    )


def _non_passthrough_probe_body(surface: MediaSurface, model_id: str) -> dict[str, Any]:
    """Return a tiny deliberately invalid JSON body for translated shapes."""

    shape = surface.shape
    if shape in {MEDIA_SHAPE_GEMINI_VEO_LRO, MEDIA_SHAPE_GEMINI_PREDICT_IMAGE}:
        return {"instances": []}
    if shape in {
        MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE,
        MEDIA_SHAPE_GEMINI_TTS,
        MEDIA_SHAPE_GEMINI_TRANSCRIBE,
        MEDIA_SHAPE_GEMINI_TRANSLATE,
        MEDIA_SHAPE_GEMINI_NATIVE_OCR,
    }:
        return {"contents": []}
    if shape in {
        MEDIA_SHAPE_MISTRAL_IMAGE_TOOL,
        MEDIA_SHAPE_OPENROUTER_CHAT_IMAGE,
        MEDIA_SHAPE_VISION_OCR_CHAT,
    }:
        return {"model": model_id, "messages": [], "max_tokens": 1}
    if shape == MEDIA_SHAPE_CHATGPT_OAUTH_RESPONSES_IMAGE:
        return {"model": model_id, "input": []}
    if shape == MEDIA_SHAPE_MISTRAL_OCR:
        return {"model": model_id}
    return {"model": model_id}


async def _send_probe(
    http: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    *,
    json_body: dict[str, Any] | None = None,
    multipart_body: MultipartBody | None = None,
) -> tuple[int, bytes]:
    """Send one bounded validation probe; close 2xx answers without streaming."""

    req_headers = dict(headers)
    if multipart_body is not None:
        req_headers["Content-Type"] = multipart_body.content_type
        req_headers["Content-Length"] = str(multipart_body.content_length)
        request = http.build_request(
            "POST", url, headers=req_headers, content=multipart_body.stream()
        )
    else:
        req_headers["Content-Type"] = "application/json"
        request = http.build_request(
            "POST",
            url,
            headers=req_headers,
            content=json.dumps(json_body or {}).encode("utf-8"),
        )
    response = await http.send(request, stream=True)
    try:
        if response.status_code < 300:
            return response.status_code, b""
        chunks: list[bytes] = []
        total = 0
        async for chunk in response.aiter_bytes():
            chunks.append(chunk)
            total += len(chunk)
            if total >= _MAX_PROBE_BODY_BYTES:
                break
        return response.status_code, b"".join(chunks)[:_MAX_PROBE_BODY_BYTES]
    finally:
        await response.aclose()


def _encoding_order_for_probe(operation: str, surface: MediaSurface) -> tuple[str, ...]:
    if operation in _MULTIPART_CAPABLE_OPERATIONS:
        if surface.encoding == MEDIA_ENCODING_JSON:
            return (MEDIA_ENCODING_MULTIPART, MEDIA_ENCODING_JSON)
        return (MEDIA_ENCODING_MULTIPART, MEDIA_ENCODING_JSON)
    if surface.encoding == MEDIA_ENCODING_MULTIPART:
        return (MEDIA_ENCODING_MULTIPART, MEDIA_ENCODING_JSON)
    return (MEDIA_ENCODING_JSON,)


def _extract_param_feedback(
    *,
    status_code: int,
    content: bytes,
    operation: str,
    sent_fields: set[str],
    renames_back: dict[str, str],
    facts_by_key: dict[tuple[str, str], MediaProbeFact],
    required_params: list[str],
    refused_params: list[str],
    param_enums: dict[str, tuple[str, ...]],
) -> None:
    refusals, enums = parse_media_param_refusal(
        status_code,
        content,
        sent=sent_fields,
        renames=renames_back,
        require_sent=False,
    )
    for refusal in refusals:
        if refusal.field == PROBE_SENTINEL_PARAM:
            continue
        detail = f"{operation}:{refusal.field}"
        evidence = _sanitize_evidence(refusal.message, f"{status_code} {refusal.field}")
        if refusal.direction == REQUIRED:
            if refusal.field not in required_params:
                required_params.append(refusal.field)
            facts_by_key[(FACT_MEDIA_PARAM_REQUIRED, detail)] = MediaProbeFact(
                fact_kind=FACT_MEDIA_PARAM_REQUIRED,
                value=True,
                detail=detail,
                evidence=evidence,
            )
        elif refusal.direction == REFUSED:
            if refusal.field not in refused_params:
                refused_params.append(refusal.field)
            facts_by_key[(FACT_MEDIA_PARAM_REFUSED, detail)] = MediaProbeFact(
                fact_kind=FACT_MEDIA_PARAM_REFUSED,
                value=True,
                detail=detail,
                evidence=evidence,
            )
    for enum_refusal in enums:
        if enum_refusal.field == PROBE_SENTINEL_PARAM:
            continue
        detail = f"{operation}:{enum_refusal.field}"
        allowed = tuple(enum_refusal.allowed)
        param_enums[enum_refusal.field] = allowed
        facts_by_key[(FACT_MEDIA_PARAM_ENUM, detail)] = MediaProbeFact(
            fact_kind=FACT_MEDIA_PARAM_ENUM,
            value=list(allowed),
            detail=detail,
            evidence=_sanitize_evidence(
                enum_refusal.message, f"{status_code} {enum_refusal.field}"
            ),
        )


def _record_fact(
    facts_by_key: dict[tuple[str, str], MediaProbeFact],
    fact: MediaProbeFact,
) -> None:
    facts_by_key[(fact.fact_kind, fact.detail)] = fact


def _sentinel_probe_payloads(
    operation: str,
    model_id: str,
    renames: tuple[tuple[str, str], ...],
) -> tuple[tuple[dict[str, Any], set[str]], ...]:
    """Return bounded per-field validation-only sentinel payloads.

    Sending one invalid optional field per request prevents fail-fast
    validators from hiding later refused/enum fields behind field #1.
    Never includes core inputs (``prompt``, ``input``, ``file``, ``document``).
    """
    rename_map = dict(renames)
    candidate_fields = _OPERATION_PROBE_FIELDS.get(operation, ())
    if not candidate_fields:
        return (
            (
                {"model": model_id, PROBE_SENTINEL_PARAM: PROBE_SENTINEL_ENUM_VALUE},
                {"model", PROBE_SENTINEL_PARAM},
            ),
        )
    payloads: list[tuple[dict[str, Any], set[str]]] = []
    for field_name in candidate_fields:
        wire_name = rename_map.get(field_name, field_name)
        payloads.append(
            (
                {"model": model_id, wire_name: PROBE_SENTINEL_ENUM_VALUE},
                {"model", field_name},
            )
        )
    return tuple(payloads)


async def probe_media_operation_dialect(
    base_url: str,
    api_key: str,
    model_id: str,
    operation: str,
    surfaces: Sequence[MediaSurface],
    *,
    proxy: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> MediaProbeOutcome:
    """Probe surface, encoding, and parameter dialects for one ``(model, op)``."""

    if not (base_url and api_key and model_id and surfaces):
        return MediaProbeOutcome(
            operation=operation,
            status="unknown",
            detail="not configured",
            probed_at=_now(),
        )

    owned = client is None
    http = client or bound_socks_handshake(
        httpx.AsyncClient(proxy=proxy or None, timeout=PROBE_TIMEOUT_SECONDS)
    )
    facts_by_key: dict[tuple[str, str], MediaProbeFact] = {}
    refused_encodings: list[str] = []
    refused_surfaces: list[str] = []
    confirmed_surfaces: list[str] = []
    reachability_notes: list[str] = []
    required_params: list[str] = []
    refused_params: list[str] = []
    param_enums: dict[str, tuple[str, ...]] = {}
    surface_statuses: list[str] = []
    unprobeable_code: int | None = None
    model_missing = False
    last_error = ""

    try:
        for surface in surfaces:
            if surface.shape == MEDIA_SHAPE_NIM_RIVA_GRPC:
                surface_statuses.append("ignored")
                continue
            skey = surface_key(surface)
            url = media_url(base_url, model_path(surface.path, model_id))
            headers = _auth_headers(
                api_key,
                surface.auth_header,
                driver_spec=driver_spec_for_shape(surface.shape),
            )
            renames_back = {wire: client_k for client_k, wire in surface.renames}

            if surface.shape in PASSTHROUGH_SHAPES:
                encodings_to_try = list(_encoding_order_for_probe(operation, surface))
                valid_encoding: str | None = None
                surface_rejected = False
                idx = 0
                while idx < len(encodings_to_try):
                    enc = encodings_to_try[idx]
                    idx += 1
                    try:
                        if enc == MEDIA_ENCODING_MULTIPART:
                            mp = MultipartBody.build([("model", model_id)], ())
                            status_code, content = await _send_probe(
                                http, url, headers, multipart_body=mp
                            )
                        else:
                            status_code, content = await _send_probe(
                                http, url, headers, json_body={"model": model_id}
                            )
                    except Exception as exc:
                        logger.debug(
                            "Media dialect probe failed for {} ({}): {}",
                            operation,
                            skey,
                            type(exc).__name__,
                        )
                        last_error = type(exc).__name__
                        continue

                    if status_code in UNPROBEABLE_STATUSES:
                        unprobeable_code = status_code
                        break

                    if status_code < 300:
                        surface_statuses.append("ignored")
                        valid_encoding = valid_encoding or enc
                        continue

                    if is_model_not_found_error(status_code, content):
                        last_error = _sanitize_evidence(content, f"HTTP {status_code}")
                        model_missing = True
                        break

                    if is_media_surface_shaped_failure(status_code, content):
                        if skey not in refused_surfaces:
                            refused_surfaces.append(skey)
                        _record_fact(
                            facts_by_key,
                            MediaProbeFact(
                                fact_kind=FACT_MEDIA_ENDPOINT_REFUSED,
                                value=True,
                                detail=f"{operation}:{skey}",
                                evidence=_sanitize_evidence(
                                    content, f"{status_code} on {surface.path}"
                                ),
                            ),
                        )
                        surface_rejected = True
                        break

                    if status_code in _VALIDATION_STATUSES:
                        refused_enc = is_media_encoding_refusal(
                            status_code, content, sent_encoding=enc
                        )
                        if refused_enc is not None:
                            if refused_enc not in refused_encodings:
                                refused_encodings.append(refused_enc)
                            _record_fact(
                                facts_by_key,
                                MediaProbeFact(
                                    fact_kind=FACT_MEDIA_ENCODING_REFUSED,
                                    value=True,
                                    detail=f"{operation}:{refused_enc}",
                                    evidence=_sanitize_evidence(
                                        content, f"{status_code} ({refused_enc})"
                                    ),
                                ),
                            )
                            alt = (
                                MEDIA_ENCODING_JSON
                                if refused_enc == MEDIA_ENCODING_MULTIPART
                                else MEDIA_ENCODING_MULTIPART
                            )
                            if alt not in encodings_to_try:
                                encodings_to_try.append(alt)
                            continue

                        if skey not in confirmed_surfaces:
                            confirmed_surfaces.append(skey)
                        _record_fact(
                            facts_by_key,
                            MediaProbeFact(
                                fact_kind=FACT_MEDIA_ENDPOINT_SURFACE,
                                value=[skey],
                                detail=operation,
                                evidence=_sanitize_evidence(
                                    content, f"{status_code} on {skey}"
                                ),
                            ),
                        )
                        valid_encoding = enc
                        _extract_param_feedback(
                            status_code=status_code,
                            content=content,
                            operation=operation,
                            sent_fields={"model"},
                            renames_back=renames_back,
                            facts_by_key=facts_by_key,
                            required_params=required_params,
                            refused_params=refused_params,
                            param_enums=param_enums,
                        )
                        continue

                    last_error = f"HTTP {status_code}"

                if unprobeable_code is not None or model_missing:
                    break
                if surface_rejected or valid_encoding is None:
                    continue

                # Per-field sentinel parameter/enum validation probes (never carry
                # core inputs like prompt/input/file/document).
                for sentinel_body, sentinel_sent in _sentinel_probe_payloads(
                    operation, model_id, surface.renames
                ):
                    try:
                        if valid_encoding == MEDIA_ENCODING_MULTIPART:
                            mp_fields = [(k, str(v)) for k, v in sentinel_body.items()]
                            status_code, content = await _send_probe(
                                http,
                                url,
                                headers,
                                multipart_body=MultipartBody.build(mp_fields, ()),
                            )
                        else:
                            status_code, content = await _send_probe(
                                http, url, headers, json_body=sentinel_body
                            )
                    except Exception as exc:
                        logger.debug(
                            "Media sentinel param probe failed for {} ({}): {}",
                            operation,
                            skey,
                            type(exc).__name__,
                        )
                        continue

                    if status_code in UNPROBEABLE_STATUSES:
                        unprobeable_code = status_code
                        break
                    if is_model_not_found_error(status_code, content):
                        last_error = _sanitize_evidence(content, f"HTTP {status_code}")
                        model_missing = True
                        break
                    if status_code < 300:
                        surface_statuses.append("ignored")
                    elif (
                        status_code in _VALIDATION_STATUSES
                        and not is_media_surface_shaped_failure(status_code, content)
                        and is_media_encoding_refusal(
                            status_code, content, sent_encoding=valid_encoding
                        )
                        is None
                    ):
                        _extract_param_feedback(
                            status_code=status_code,
                            content=content,
                            operation=operation,
                            sent_fields=sentinel_sent,
                            renames_back=renames_back,
                            facts_by_key=facts_by_key,
                            required_params=required_params,
                            refused_params=refused_params,
                            param_enums=param_enums,
                        )
                if unprobeable_code is not None or model_missing:
                    break
            else:
                probe_body = _non_passthrough_probe_body(surface, model_id)
                try:
                    status_code, content = await _send_probe(
                        http, url, headers, json_body=probe_body
                    )
                except Exception as exc:
                    logger.debug(
                        "Media surface probe failed for {} ({}): {}",
                        operation,
                        skey,
                        type(exc).__name__,
                    )
                    last_error = type(exc).__name__
                    continue

                if status_code in UNPROBEABLE_STATUSES:
                    unprobeable_code = status_code
                    break
                if status_code < 300:
                    surface_statuses.append("ignored")
                    continue
                if is_model_not_found_error(status_code, content):
                    last_error = _sanitize_evidence(content, f"HTTP {status_code}")
                    model_missing = True
                    break
                if is_media_surface_shaped_failure(status_code, content):
                    if skey not in refused_surfaces:
                        refused_surfaces.append(skey)
                    _record_fact(
                        facts_by_key,
                        MediaProbeFact(
                            fact_kind=FACT_MEDIA_ENDPOINT_REFUSED,
                            value=True,
                            detail=f"{operation}:{skey}",
                            evidence=_sanitize_evidence(
                                content, f"{status_code} on {surface.path}"
                            ),
                        ),
                    )
                    continue
                if status_code in _VALIDATION_STATUSES:
                    if surface.shape in _CHAT_REACHABILITY_ONLY_SHAPES:
                        # An empty chat body only proves endpoint reachability;
                        # never claim per-model image/OCR generation support.
                        reachability_notes.append(
                            f"{skey} endpoint reachable (chat-wrapped; "
                            "per-model generation not verified)"
                        )
                        continue
                    if skey not in confirmed_surfaces:
                        confirmed_surfaces.append(skey)
                    _record_fact(
                        facts_by_key,
                        MediaProbeFact(
                            fact_kind=FACT_MEDIA_ENDPOINT_SURFACE,
                            value=[skey],
                            detail=operation,
                            evidence=_sanitize_evidence(
                                content, f"{status_code} on {skey}"
                            ),
                        ),
                    )
                    _extract_param_feedback(
                        status_code=status_code,
                        content=content,
                        operation=operation,
                        sent_fields=set(probe_body),
                        renames_back=renames_back,
                        facts_by_key=facts_by_key,
                        required_params=required_params,
                        refused_params=refused_params,
                        param_enums=param_enums,
                    )
                else:
                    last_error = f"HTTP {status_code}"
    finally:
        if owned:
            await http.aclose()

    facts = tuple(facts_by_key.values())
    learned_kinds = {
        FACT_MEDIA_ENCODING_REFUSED,
        FACT_MEDIA_ENDPOINT_REFUSED,
        FACT_MEDIA_PARAM_REFUSED,
        FACT_MEDIA_PARAM_REQUIRED,
        FACT_MEDIA_PARAM_ENUM,
    }
    has_learned_fact = any(f.fact_kind in learned_kinds for f in facts)
    chosen_surface = (
        confirmed_surfaces[0]
        if confirmed_surfaces
        else (refused_surfaces[0] if refused_surfaces else "")
    )

    if unprobeable_code is not None and not facts:
        status: ProbeStatus = "unprobeable"
        detail = f"unprobeable ({unprobeable_code})"
    elif has_learned_fact:
        status = "learned"
        detail = _format_outcome_detail(
            operation=operation,
            refused_encodings=refused_encodings,
            refused_surfaces=refused_surfaces,
            confirmed_surfaces=confirmed_surfaces,
            required_params=required_params,
            refused_params=refused_params,
            param_enums=param_enums,
        )
    elif confirmed_surfaces:
        status = "confirmed"
        detail = f"{confirmed_surfaces[0]} confirmed"
    elif "ignored" in surface_statuses:
        status = "ignored"
        detail = "200 (validation ignored)"
    elif reachability_notes:
        status = "unknown"
        detail = "; ".join(reachability_notes)
    else:
        status = "unknown"
        detail = last_error or "no response"

    return MediaProbeOutcome(
        operation=operation,
        status=status,
        surface_key=chosen_surface,
        detail=detail,
        probed_at=_now(),
        refused_encodings=tuple(refused_encodings),
        refused_surfaces=tuple(refused_surfaces),
        confirmed_surfaces=tuple(confirmed_surfaces),
        required_params=tuple(required_params),
        refused_params=tuple(refused_params),
        param_enums=tuple(param_enums.items()),
        facts=facts,
    )


def _format_outcome_detail(
    *,
    operation: str,
    refused_encodings: Sequence[str],
    refused_surfaces: Sequence[str],
    confirmed_surfaces: Sequence[str],
    required_params: Sequence[str],
    refused_params: Sequence[str],
    param_enums: dict[str, tuple[str, ...]],
) -> str:
    parts: list[str] = []
    if (
        MEDIA_ENCODING_MULTIPART in refused_encodings
        and MEDIA_ENCODING_JSON not in refused_encodings
    ):
        parts.append("json-only")
    elif (
        MEDIA_ENCODING_JSON in refused_encodings
        and MEDIA_ENCODING_MULTIPART not in refused_encodings
    ):
        parts.append("multipart-only")
    elif refused_encodings:
        parts.append("refused encoding " + "/".join(refused_encodings))
    if confirmed_surfaces:
        parts.append("surface " + "/".join(confirmed_surfaces))
    if refused_surfaces:
        parts.append("404 " + "/".join(refused_surfaces))
    if required_params:
        parts.append("required " + ", ".join(required_params))
    if refused_params:
        parts.append("refused " + ", ".join(refused_params))
    if param_enums:
        enum_str = ", ".join(f"{k}({'|'.join(v[:4])})" for k, v in param_enums.items())
        parts.append("enum " + enum_str)
    return "; ".join(parts) if parts else f"{operation} learned"


def summarize_media_outcomes(outcomes: Sequence[MediaProbeOutcome]) -> str:
    """Format a compact multi-operation summary for ``CustomProviderEntry``."""

    if not outcomes:
        return ""
    parts = [
        f"{outcome.operation}: {outcome.detail or outcome.status}"
        for outcome in outcomes
    ]
    return " | ".join(parts)[:240]


@dataclass(frozen=True, slots=True)
class VoiceCatalogProbeOutcome:
    """Result of an operator-triggered ``GET <base>/voices`` catalog probe."""

    status: VoiceProbeStatus
    voices: tuple[str, ...] = ()
    voice_count: int = 0
    truncated: bool = False
    http_status: int | None = None
    detail: str = ""
    probed_at: str = ""
    fact: MediaProbeFact | None = None

    def as_payload(self) -> dict[str, Any]:
        """Serialize for API responses without secrets or unbounded dumps."""

        return {
            "status": self.status,
            "voice_count": self.voice_count,
            "voices_sample": list(self.voices[:25]),
            "truncated": self.truncated,
            "http_status": self.http_status,
            "detail": self.detail,
            "probed_at": self.probed_at,
            "fact": None if self.fact is None else self.fact.as_payload(),
        }


def _extract_voice_id(item: Any) -> str:
    if isinstance(item, str):
        return item.strip()
    if isinstance(item, dict):
        for key in ("voice_id", "id", "voice", "name"):
            raw = item.get(key)
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
    return ""


def parse_voice_catalog_payload(
    payload: Any, *, max_voices: int = MAX_VOICE_CATALOG_STORED
) -> tuple[list[str], int] | None:
    """Parse common ``GET /voices`` response shapes into deduplicated voice IDs.

    Supported shapes:
    - ``{"voices": [{"voice_id": "...", "name": "..."}, ...]}`` (or ``"data"``)
    - ``[{"id": "..."}, ...]`` / ``[{"voice_id": "..."}, ...]`` / ``["alloy", ...]``

    Returns ``(stored_voices, total_unique_count)``, or ``None`` if ``payload``
    is not a recognized voice list container.
    """

    raw_items: Any = None
    if isinstance(payload, dict):
        if isinstance(payload.get("voices"), list):
            raw_items = payload["voices"]
        elif isinstance(payload.get("data"), list):
            raw_items = payload["data"]
    elif isinstance(payload, list):
        raw_items = payload
    if raw_items is None:
        return None
    seen: dict[str, None] = {}
    for entry in raw_items:
        vid = _extract_voice_id(entry)
        if vid:
            seen[vid] = None
    unique = list(seen)
    cap = max(1, max_voices)
    return unique[:cap], len(unique)


async def probe_voice_catalog(
    base_url: str,
    api_key: str,
    *,
    auth_header: str | None = None,
    driver_spec: MediaDriverSpec | None = None,
    proxy: str | None = None,
    client: httpx.AsyncClient | None = None,
    resolve_host: ResolveHost | None = None,
    max_voices: int = MAX_VOICE_CATALOG_STORED,
) -> VoiceCatalogProbeOutcome:
    """Safely probe ``GET <base>/voices`` (operator-triggered, read-only, SSRF-safe).

    Never benches credentials and never raises on ``404``/``401``/``403``,
    redirects blocked by SSRF checks, invalid JSON, or transport failures.
    """

    probed_at = _now()
    if not (base_url and api_key):
        return VoiceCatalogProbeOutcome(
            status="unavailable",
            detail="not configured",
            probed_at=probed_at,
        )

    url = media_url(base_url, "/voices")
    headers = _auth_headers(api_key, auth_header, driver_spec=driver_spec)
    extra_auth = (auth_header,) if auth_header else ()
    owned = client is None
    http = client or bound_socks_handshake(
        httpx.AsyncClient(proxy=proxy or None, timeout=PROBE_TIMEOUT_SECONDS)
    )
    response: httpx.Response | None = None
    try:
        try:
            _req, response = await send_media_get(
                http,
                url,
                headers=headers,
                stream=True,
                trusted_origin=base_url,
                extra_auth_headers=extra_auth,
                resolve_host=resolve_host,
            )
            chunks: list[bytes] = []
            total = 0
            async for chunk in response.aiter_bytes():
                chunks.append(chunk)
                total += len(chunk)
                if total >= _MAX_VOICE_CATALOG_BYTES:
                    break
            body = b"".join(chunks)[:_MAX_VOICE_CATALOG_BYTES]
            status_code = response.status_code
        except MediaDownloadBlockedError as exc:
            return VoiceCatalogProbeOutcome(
                status="failed",
                detail=str(exc),
                probed_at=probed_at,
            )
        except Exception as exc:
            logger.debug("Voice catalog probe failed: {}", type(exc).__name__)
            return VoiceCatalogProbeOutcome(
                status="failed",
                detail=type(exc).__name__,
                probed_at=probed_at,
            )
    finally:
        if response is not None:
            await response.aclose()
        if owned:
            await http.aclose()

    if status_code in UNPROBEABLE_STATUSES:
        return VoiceCatalogProbeOutcome(
            status="unavailable",
            http_status=status_code,
            detail=f"unprobeable ({status_code})",
            probed_at=probed_at,
        )
    if status_code in {404, 405, 501}:
        return VoiceCatalogProbeOutcome(
            status="unavailable",
            http_status=status_code,
            detail=f"endpoint unavailable (HTTP {status_code})",
            probed_at=probed_at,
        )
    if status_code >= 400:
        return VoiceCatalogProbeOutcome(
            status="failed",
            http_status=status_code,
            detail=_sanitize_evidence(body, f"HTTP {status_code}"),
            probed_at=probed_at,
        )

    try:
        parsed_json = json.loads(body.decode("utf-8", errors="ignore"))
    except ValueError:
        return VoiceCatalogProbeOutcome(
            status="failed",
            http_status=status_code,
            detail="invalid json",
            probed_at=probed_at,
        )

    parsed_voices = parse_voice_catalog_payload(parsed_json, max_voices=max_voices)
    if parsed_voices is None:
        return VoiceCatalogProbeOutcome(
            status="failed",
            http_status=status_code,
            detail="unexpected payload shape",
            probed_at=probed_at,
        )
    stored, total_count = parsed_voices
    if total_count == 0:
        return VoiceCatalogProbeOutcome(
            status="empty",
            voice_count=0,
            http_status=status_code,
            detail="no voices returned",
            probed_at=probed_at,
        )
    truncated = total_count > len(stored)
    evidence = f"{total_count} voice(s) from GET /voices" + (
        " (truncated)" if truncated else ""
    )
    fact = MediaProbeFact(
        fact_kind=FACT_MEDIA_VOICE_CATALOG,
        value=stored,
        detail="speech:voices",
        evidence=evidence,
    )
    return VoiceCatalogProbeOutcome(
        status="learned",
        voices=tuple(stored),
        voice_count=total_count,
        truncated=truncated,
        http_status=status_code,
        detail=f"{total_count} voice(s) discovered",
        probed_at=probed_at,
        fact=fact,
    )
