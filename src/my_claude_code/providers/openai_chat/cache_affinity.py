"""Opaque restart-stable session digest and declarative cache affinity policy."""

import hashlib
import re
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from loguru import logger

from my_claude_code.config.affinity_policy import (
    AFFINITY_DEFAULT_BODY_KEY,
    AFFINITY_FIELD_BODY,
    AFFINITY_FIELD_HEADER,
    AFFINITY_FIELD_SESSION,
    AFFINITY_VALUE_MAX_CHARS,
    AffinityPolicy,
    effective_affinity_policy,
    is_protected_affinity_provider,
    surface_affinity_fields,
    valid_affinity_value,
)
from my_claude_code.core.anthropic.models import MessagesRequest
from my_claude_code.core.client_fingerprint import (
    MAX_CHATGPT_SESSION_CHARS,
    current_affinity_session_id,
    current_commandcode_session_id,
)

#: HTTP header carrying worker cache affinity for Mistral & opted-in custom hosts.
CACHE_AFFINITY_HEADER_NAME = "x-affinity"

#: The body field carrying worker cache affinity (Mistral, custom cards, and
#: the generic per-provider policy; 8.89.0 made it configurable per provider).
CACHE_AFFINITY_BODY_KEY = AFFINITY_DEFAULT_BODY_KEY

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

#: The vendor accepts 1 to 256 printable ASCII characters (0x20..0x7E). One
#: bound with the shared policy validator (8.89.0).
SESSION_IDENTITY_MAX_CHARS = AFFINITY_VALUE_MAX_CHARS

#: ``user_<hash>_account_<uuid>_session_<uuid>``: matches ``core/request_origin.py``.
_METADATA_SESSION_TAIL = re.compile(r"(?:^|_)session_(?P<value>[0-9A-Za-z-]{8,128})$")


@dataclass(frozen=True, slots=True)
class CacheAffinitySpec:
    """Declarative worker cache-affinity policy for an OpenAI-chat host.

    Separate from :class:`~my_claude_code.providers.openai_chat.ClientIdentity`:
    adding cache affinity never alters ``client_identity`` or ``default_headers``.
    ``body_key`` (8.89.0) is the configured body field name; the default is the
    literal every release before it wrote.
    """

    header_name: str | None = CACHE_AFFINITY_HEADER_NAME
    send_body_key: bool = True
    enabled: Callable[[], bool] | None = None
    body_key: str = AFFINITY_DEFAULT_BODY_KEY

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

    ``preserve_inbound`` and ``last_resort_uuid`` (8.89.0) describe the value
    source. Command Code's own header (defaults ``True``) keeps the 8.88.0
    behaviour: a valid inbound ``CommandCode-Session-Id`` is preserved, and a
    request with no seed at all falls back to a per-request uuid4. The generic
    per-provider session header declares both ``False``: its value is MCC's
    restart-stable digest, never a client header and never an invented id.
    """

    header_name: str = COMMANDCODE_SESSION_HEADER_NAME
    enabled: Callable[[], bool] | None = None
    preserve_inbound: bool = True
    last_resort_uuid: bool = True

    def is_active(self) -> bool:
        """Whether the session-identity header is sent on this request."""
        return True if self.enabled is None else bool(self.enabled())


@dataclass(frozen=True, slots=True)
class ResolvedAffinity:
    """The affinity / session declarations one logical request carries."""

    cache_affinity: CacheAffinitySpec | None = None
    session_identity: SessionIdentitySpec | None = None


@dataclass(frozen=True, slots=True)
class RequestAffinityPolicy:
    """The generic per-provider policy resolved once for one logical request.

    The wrapper exists so an already-resolved "nothing" (``policy is None``)
    is distinguishable from "resolve it now": a config save between two
    surfaces or retries of one in-flight request cannot change the answer.
    """

    policy: AffinityPolicy | None = None


def request_affinity_policy(provider_id: str) -> RequestAffinityPolicy:
    """Read the stored generic policy for one provider, once, for one request."""
    return RequestAffinityPolicy(effective_affinity_policy(provider_id))


def resolve_affinity_for_surface(
    provider_id: str,
    surface: str,
    *,
    policy: AffinityPolicy | None,
    dedicated_affinity: CacheAffinitySpec | None = None,
    dedicated_session: SessionIdentitySpec | None = None,
) -> ResolvedAffinity:
    """Resolve one logical request's specs for one surface, or nothing.

    The dedicated per-profile declarations win: a §4.2 protected provider never
    receives a generic field (the guard is here in code, not only in the UI),
    and a profile that already owns a session header keeps it (Command Code's
    ``COMMANDCODE_SESSION_IDENTITY``). For every other provider the generic
    policy contributes only what the surface declares it accepts
    (``SURFACE_AFFINITY_FIELDS``): a body field accepted on Chat Completions is
    never injected into an Anthropic Messages request.
    """
    affinity = dedicated_affinity
    session = dedicated_session
    generic = None if is_protected_affinity_provider(provider_id) else policy
    if generic is not None and not generic.is_idle:
        fields = surface_affinity_fields(surface)
        if affinity is None:
            header_name = (
                generic.header_name
                if generic.affinity_header_active and AFFINITY_FIELD_HEADER in fields
                else None
            )
            send_body_key = (
                generic.affinity_body_active and AFFINITY_FIELD_BODY in fields
            )
            if header_name is not None or send_body_key:
                affinity = CacheAffinitySpec(
                    header_name=header_name,
                    send_body_key=send_body_key,
                    body_key=generic.body_key,
                )
        if (
            session is None
            and generic.session_header
            and AFFINITY_FIELD_SESSION in fields
        ):
            session = SessionIdentitySpec(
                header_name=generic.session_header,
                preserve_inbound=False,
                last_resort_uuid=False,
            )
    return ResolvedAffinity(cache_affinity=affinity, session_identity=session)


def cache_affinity_spec_for_mode(
    mode: str,
    *,
    header_name: str | None = None,
    body_key: str | None = None,
) -> CacheAffinitySpec | None:
    """Build a :class:`CacheAffinitySpec` for one custom-provider mode.

    ``header_name`` and ``body_key`` (8.89.0) are the configurable names; the
    defaults are today's ``x-affinity`` and ``prompt_cache_key``.
    """
    normalized = str(mode or "").strip().lower()
    resolved_header = header_name or CACHE_AFFINITY_HEADER_NAME
    resolved_body = body_key or AFFINITY_DEFAULT_BODY_KEY
    if normalized == "body":
        return CacheAffinitySpec(
            header_name=None, send_body_key=True, body_key=resolved_body
        )
    if normalized == "header":
        return CacheAffinitySpec(
            header_name=resolved_header, send_body_key=False, body_key=resolved_body
        )
    if normalized == "both":
        return CacheAffinitySpec(
            header_name=resolved_header, send_body_key=True, body_key=resolved_body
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
    """Set ``body[spec.body_key]`` when ``spec`` sends it and the seed is non-empty."""
    if spec is None or not spec.is_active():
        return None
    digest = resolve_affinity_digest(request)
    if digest is None:
        return None
    if spec.send_body_key and spec.body_key not in unsupported_body_keys:
        body.setdefault(spec.body_key, digest)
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
        existing = body_or_request.get(spec.body_key)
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
    One implementation with the shared policy validator (8.89.0).
    """
    return valid_affinity_value(value)


def resolve_session_identity_value(
    spec: SessionIdentitySpec | None,
    request_or_body: MessagesRequest | Mapping[str, Any] | None,
) -> str | None:
    """The session-identity header value for one outbound request, or ``None``.

    ``None`` only when ``spec`` is absent or inactive -- the caller then sends
    exactly what it sent before the policy existed. Otherwise:

    * ``spec.preserve_inbound`` (Command Code's own header): a valid inbound
      ``CommandCode-Session-Id`` header the client already sent is preserved
      verbatim.
    * The existing restart-stable ``mcc-aff-...`` conversation digest.
    * ``spec.last_resort_uuid`` (Command Code only): a per-request uuid4, the
      documented last resort that keeps the header present at the cost of
      conversation continuity (logged at DEBUG). The generic per-provider
      session header declares it off and sends nothing when no seed exists.

    Call once per outbound request and reuse the value across retries so one
    request never changes session id midway.
    """
    if spec is None or not spec.is_active():
        return None
    if spec.preserve_inbound:
        inbound = valid_session_identity_value(current_commandcode_session_id())
        if inbound is not None:
            return inbound
    digest = resolve_affinity_digest(request_or_body)
    if digest is not None:
        return valid_session_identity_value(digest)
    if not spec.last_resort_uuid:
        return None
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


def merged_affinity_headers(
    provider_id: str,
    surface: str,
    request: MessagesRequest,
    existing_headers: Mapping[str, str],
    *,
    dedicated_affinity: CacheAffinitySpec | None = None,
    dedicated_session: SessionIdentitySpec | None = None,
) -> Mapping[str, str]:
    """Merge the shared policy's per-call header(s) for one outbound request.

    The one call site the Messages surfaces share (the OpenAI-chat family's
    ``MessagesTransport`` and Command Code's native ``/v1/messages``
    delegate): the policy is resolved for ``surface``, the configured
    affinity header and the session-identity header are merged over
    ``existing_headers`` (a declared identity always wins on a clash), and
    ``existing_headers`` is returned unchanged when nothing applies.

    Never writes a body field -- the ``messages`` surface declares none. A
    surface probe has no conversation request and does not call this; the
    dedicated session-identity declaration alone covers a probe.
    """
    resolved = resolve_affinity_for_surface(
        provider_id,
        surface,
        policy=effective_affinity_policy(provider_id),
        dedicated_affinity=dedicated_affinity,
        dedicated_session=dedicated_session,
    )
    updated: Mapping[str, str] = existing_headers
    affinity_headers = cache_affinity_headers(resolved.cache_affinity, request)
    if affinity_headers:
        updated = {**affinity_headers, **updated}
    session_headers = session_identity_headers(
        resolved.session_identity, request, existing_headers=updated
    )
    if session_headers is not None:
        updated = session_headers
    return updated
