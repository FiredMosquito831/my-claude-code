"""Opaque restart-stable session digest and declarative cache affinity policy."""

import hashlib
import re
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from loguru import logger

from my_claude_code.core.anthropic.models import MessagesRequest
from my_claude_code.core.client_fingerprint import (
    MAX_CHATGPT_SESSION_CHARS,
    current_affinity_session_id,
    current_commandcode_session_id,
)

#: HTTP header carrying worker cache affinity for Mistral & opted-in custom hosts.
CACHE_AFFINITY_HEADER_NAME = "x-affinity"

#: Opaque prefix for MCC's deterministic prompt cache affinity digest.
CACHE_AFFINITY_DIGEST_PREFIX = "mcc-aff-"

#: Bounded length of the emitted digest (8-char prefix + 32 hex chars = 40 <= 64).
CACHE_AFFINITY_DIGEST_MAX_CHARS = 64

#: Cap on concatenated ``system + first_user`` fallback seed text before hashing.
MAX_AFFINITY_SEED_TEXT_CHARS = 4_096

#: Command Code's session-identity header (8.88.0). The Provider API documents
#: ``/v1/chat/completions``, ``/v1/responses`` and ``/v1/messages`` as
#: requiring a stable per-conversation id in this header from 2026-12-23
#: 00:00 UTC; a request without one is answered ``400 session_id_required``
#: (not charged). Header names are case-insensitive and this one is read first.
COMMANDCODE_SESSION_HEADER_NAME = "CommandCode-Session-Id"

#: The vendor accepts 1 to 256 printable ASCII characters (0x20..0x7E).
SESSION_IDENTITY_MAX_CHARS = 256

_PRINTABLE_ASCII_LOW = 0x20
_PRINTABLE_ASCII_HIGH = 0x7E

#: ``user_<hash>_account_<uuid>_session_<uuid>``: matches ``core/request_origin.py``.
_METADATA_SESSION_TAIL = re.compile(r"(?:^|_)session_(?P<value>[0-9A-Za-z-]{8,128})$")


@dataclass(frozen=True, slots=True)
class CacheAffinitySpec:
    """Declarative worker cache-affinity policy for an OpenAI-chat host.

    Separate from :class:`~my_claude_code.providers.openai_chat.ClientIdentity`:
    adding cache affinity never alters ``client_identity`` or ``default_headers``.
    """

    header_name: str | None = CACHE_AFFINITY_HEADER_NAME
    send_body_key: bool = True
    enabled: Callable[[], bool] | None = None

    def is_active(self) -> bool:
        """Whether cache affinity is enabled for the current request."""
        return True if self.enabled is None else bool(self.enabled())


@dataclass(frozen=True, slots=True)
class SessionIdentitySpec:
    """Declarative provider session-identity header policy (8.88.0).

    Separate from :class:`CacheAffinitySpec`: a session-identity header is a
    value the host requires to identify a conversation, not a prompt-cache
    hint, and it never writes a body field. ``enabled`` is read per request,
    so a dashboard save reaches the next request without a restart.
    """

    header_name: str = COMMANDCODE_SESSION_HEADER_NAME
    enabled: Callable[[], bool] | None = None

    def is_active(self) -> bool:
        """Whether the session-identity header is sent on this request."""
        return True if self.enabled is None else bool(self.enabled())


def cache_affinity_spec_for_mode(mode: str) -> CacheAffinitySpec | None:
    """Build a :class:`CacheAffinitySpec` for one custom-provider mode."""
    normalized = str(mode or "").strip().lower()
    if normalized == "body":
        return CacheAffinitySpec(header_name=None, send_body_key=True)
    if normalized == "header":
        return CacheAffinitySpec(
            header_name=CACHE_AFFINITY_HEADER_NAME, send_body_key=False
        )
    if normalized == "both":
        return CacheAffinitySpec(
            header_name=CACHE_AFFINITY_HEADER_NAME, send_body_key=True
        )
    return None


def _extract_system_text(system: object) -> str:
    if isinstance(system, str):
        return system.strip()
    if isinstance(system, Sequence) and not isinstance(system, bytes):
        parts: list[str] = []
        for item in system:
            if isinstance(item, str):
                text = item.strip()
            elif isinstance(item, Mapping):
                raw = item.get("text")
                text = raw.strip() if isinstance(raw, str) else ""
            else:
                raw = getattr(item, "text", None)
                text = raw.strip() if isinstance(raw, str) else ""
            if text:
                parts.append(text)
        return "\n".join(parts)
    return ""


def _extract_content_text(content: object) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, Sequence) and not isinstance(content, bytes):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                text = block.strip()
            elif isinstance(block, Mapping):
                raw = block.get("text")
                text = raw.strip() if isinstance(raw, str) else ""
            else:
                raw = getattr(block, "text", None)
                text = raw.strip() if isinstance(raw, str) else ""
            if text:
                parts.append(text)
        return "\n".join(parts)
    return ""


def _first_user_text(messages: Sequence[Any]) -> str:
    for message in messages:
        role = (
            message.get("role")
            if isinstance(message, Mapping)
            else getattr(message, "role", None)
        )
        if role != "user":
            continue
        content = (
            message.get("content")
            if isinstance(message, Mapping)
            else getattr(message, "content", None)
        )
        text = _extract_content_text(content)
        if text:
            return text
    return ""


def _opening_turns_from_mapping(body: Mapping[str, Any]) -> tuple[str, str]:
    messages = body.get("messages")
    if isinstance(messages, Sequence) and not isinstance(messages, str | bytes):
        system_parts: list[str] = []
        first_user_text = ""
        for message in messages:
            if not isinstance(message, Mapping):
                continue
            role = message.get("role")
            if role in ("system", "developer") and not system_parts:
                text = _extract_content_text(message.get("content"))
                if text:
                    system_parts.append(text)
            elif role == "user" and not first_user_text:
                first_user_text = _extract_content_text(message.get("content"))
            if system_parts and first_user_text:
                break
        return ("\n".join(system_parts), first_user_text)

    instructions = body.get("instructions")
    system_text = instructions.strip() if isinstance(instructions, str) else ""
    items = body.get("input")
    first_user_text = ""
    if isinstance(items, Sequence) and not isinstance(items, str | bytes):
        first_user_text = _first_user_text(items)
    elif isinstance(items, str) and items.strip():
        first_user_text = items.strip()
    return (system_text, first_user_text)


def resolve_affinity_seed(
    request_or_body: MessagesRequest | Mapping[str, Any] | None,
    *,
    header_session_id: str | None = None,
    fallback_session_id: str | None = None,
) -> str | None:
    """Resolve the highest-precedence root-session seed, or ``None`` if empty."""
    candidate = (
        current_affinity_session_id()
        if header_session_id is None
        else header_session_id
    )
    if isinstance(candidate, str):
        cleaned = candidate.strip()
        if cleaned:
            return f"header:{cleaned[:MAX_CHATGPT_SESSION_CHARS]}"

    metadata = (
        request_or_body.metadata
        if isinstance(request_or_body, MessagesRequest)
        else (
            request_or_body.get("metadata")
            if isinstance(request_or_body, Mapping)
            else None
        )
    )
    if isinstance(metadata, Mapping):
        user_id = metadata.get("user_id")
        if isinstance(user_id, str) and user_id.strip():
            match = _METADATA_SESSION_TAIL.search(user_id.strip())
            if match:
                return f"metadata:{match.group('value')}"
        meta_session_id = metadata.get("session_id")
        if isinstance(meta_session_id, str) and meta_session_id.strip():
            return f"metadata:{meta_session_id.strip()[:MAX_CHATGPT_SESSION_CHARS]}"

    system_text = ""
    first_user_text = ""
    if isinstance(request_or_body, MessagesRequest):
        system_text = _extract_system_text(request_or_body.system)
        first_user_text = _first_user_text(request_or_body.messages)
    elif isinstance(request_or_body, Mapping):
        system_text, first_user_text = _opening_turns_from_mapping(request_or_body)

    if system_text or first_user_text:
        combined = f"{system_text}\x00{first_user_text}"[:MAX_AFFINITY_SEED_TEXT_CHARS]
        return f"messages:{combined}"

    if isinstance(fallback_session_id, str) and fallback_session_id.strip():
        return f"fallback:{fallback_session_id.strip()[:MAX_CHATGPT_SESSION_CHARS]}"
    return None


def resolve_affinity_digest(
    request_or_body: MessagesRequest | Mapping[str, Any] | None,
    *,
    header_session_id: str | None = None,
    fallback_session_id: str | None = None,
) -> str | None:
    """Return an opaque, restart-stable 40-char ``mcc-aff-...`` digest or ``None``."""
    seed = resolve_affinity_seed(
        request_or_body,
        header_session_id=header_session_id,
        fallback_session_id=fallback_session_id,
    )
    if seed is None:
        return None
    digest = hashlib.sha256(
        b"mcc:cache-affinity:v1:" + seed.encode("utf-8")
    ).hexdigest()[:32]
    return f"{CACHE_AFFINITY_DIGEST_PREFIX}{digest}"


def apply_cache_affinity_body(
    body: dict[str, Any],
    request: MessagesRequest,
    spec: CacheAffinitySpec | None,
    *,
    unsupported_body_keys: Iterable[str] = (),
) -> str | None:
    """Set ``body['prompt_cache_key']`` when ``spec`` sends it and seed is non-empty."""
    if spec is None or not spec.is_active():
        return None
    digest = resolve_affinity_digest(request)
    if digest is None:
        return None
    if spec.send_body_key and "prompt_cache_key" not in unsupported_body_keys:
        body.setdefault("prompt_cache_key", digest)
    return digest


def cache_affinity_headers(
    spec: CacheAffinitySpec | None,
    body_or_request: MessagesRequest | Mapping[str, Any] | None,
    *,
    digest: str | None = None,
) -> dict[str, str]:
    """Return per-call cache affinity HTTP headers when active on ``spec``."""
    if spec is None or not spec.is_active() or not spec.header_name:
        return {}
    resolved = digest
    if resolved is None and isinstance(body_or_request, Mapping):
        existing = body_or_request.get("prompt_cache_key")
        if isinstance(existing, str) and existing.strip():
            resolved = existing.strip()
    if resolved is None:
        resolved = resolve_affinity_digest(body_or_request)
    if not resolved:
        return {}
    return {spec.header_name: resolved}


def valid_session_identity_value(value: object) -> str | None:
    """``value`` trimmed when it is 1-256 printable ASCII, else ``None``.

    The Command Code Provider API accepts any printable ASCII text up to 256
    characters as a session id; surrounding whitespace is never part of an
    HTTP field value, so it is trimmed before the length and range checks.
    """
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned or len(cleaned) > SESSION_IDENTITY_MAX_CHARS:
        return None
    if any(
        not (_PRINTABLE_ASCII_LOW <= ord(char) <= _PRINTABLE_ASCII_HIGH)
        for char in cleaned
    ):
        return None
    return cleaned


def resolve_session_identity_value(
    spec: SessionIdentitySpec | None,
    request_or_body: MessagesRequest | Mapping[str, Any] | None,
) -> str | None:
    """The session-identity header value for one outbound request, or ``None``.

    ``None`` only when ``spec`` is absent or inactive -- the caller then sends
    exactly what it sent before the policy existed. Otherwise, in order: a
    valid inbound ``CommandCode-Session-Id`` header the client already sent
    (preserved verbatim); the existing restart-stable ``mcc-aff-...``
    conversation digest; and -- only when the request carries no seed at all
    -- a per-request uuid4, the documented last resort that keeps the header
    present at the cost of conversation continuity (logged at DEBUG).

    Call once per outbound request and reuse the value across retries so one
    request never changes session id midway.
    """
    if spec is None or not spec.is_active():
        return None
    inbound = valid_session_identity_value(current_commandcode_session_id())
    if inbound is not None:
        return inbound
    digest = resolve_affinity_digest(request_or_body)
    if digest is not None:
        return digest
    fallback = str(uuid.uuid4())
    logger.debug(
        "Session identity: no conversation seed for {}; using a per-request "
        "uuid4 ({}) as the last resort -- conversation continuity is lost",
        spec.header_name,
        fallback,
    )
    return fallback


def apply_session_identity_header(
    headers: Mapping[str, str],
    spec: SessionIdentitySpec | None,
    value: str | None,
) -> dict[str, str] | None:
    """Return ``headers`` with ``spec.header_name`` applied, or ``None`` unchanged.

    ``None`` when the policy is absent, no ``value`` was resolved (the policy
    was inactive), or ``headers`` already carries a valid value under the
    header's name in any case -- an existing valid value is never overwritten.
    An invalid existing value is replaced: its entry is removed and the
    canonical header name is set to ``value``.
    """
    if spec is None or value is None:
        return None
    wanted = spec.header_name.lower()
    existing_key: str | None = None
    for raw_name in headers:
        if str(raw_name).strip().lower() == wanted:
            existing_key = str(raw_name)
            break
    if existing_key is not None and (
        valid_session_identity_value(headers[existing_key]) is not None
    ):
        return None
    updated = dict(headers)
    if existing_key is not None:
        del updated[existing_key]
    updated[spec.header_name] = value
    return updated


def session_identity_headers(
    spec: SessionIdentitySpec | None,
    request_or_body: MessagesRequest | Mapping[str, Any] | None,
    *,
    existing_headers: Mapping[str, str] | None = None,
) -> dict[str, str] | None:
    """Resolve and merge the session-identity header in one call.

    The combined form for a single door call site: ``None`` means ``headers``
    is unchanged (inactive policy, or a valid value already present);
    otherwise the mapping above is returned with the header applied.
    """
    if spec is None or not spec.is_active():
        return None
    headers: Mapping[str, str] = (
        existing_headers if existing_headers is not None else {}
    )
    wanted = spec.header_name.lower()
    for raw_name, existing in headers.items():
        if str(raw_name).strip().lower() == wanted and (
            valid_session_identity_value(existing) is not None
        ):
            return None
    value = resolve_session_identity_value(spec, request_or_body)
    if value is None:
        return None
    return apply_session_identity_header(headers, spec, value)
