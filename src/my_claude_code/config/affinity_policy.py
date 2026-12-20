"""Shared per-provider cache-affinity / session policy (8.89.0, PR-1).

One declarative policy per provider -- built-in and custom alike -- stored in
``~/.mcc/cache_affinity.json``::

    {"providers": {"groq": {"mode": "both", "header_name": "x-affinity",
                            "body_key": "prompt_cache_key"}}}

and validated here, so the admin API, the dashboard and the request path all
read one schema and one set of refusal rules. The defaults are exactly the
names the 8.29.0 custom-provider control already wrote -- ``x-affinity`` and
``prompt_cache_key`` -- and absence (or ``mode: "off"`` with the default names)
leaves every provider's outbound bytes exactly as they were: everything new is
opt-in (IV.7).

Three independent outputs make up the policy (they are separate knobs on one
declaration, never one setting):

* the **cache-affinity header** (``mode`` ``header``/``both``, ``header_name``);
* the **cache-affinity body field** (``mode`` ``body``/``both``, ``body_key``);
* the optional **provider session-identity header** (``session_header``), sent
  with the same restart-stable ``mcc-aff-...`` conversation digest.

``incoming`` (incoming client session preservation, 8.91.0 / PR-3) is an
explicit per-provider opt-in, OFF by default: when on, the value written into
the configured affinity header / body field / session header is the validated
inbound client session id instead of the MCC digest, falling back to the digest
when the client sent no usable id. It is refused for every §4.2 protected
provider exactly as the other generic fields are, and never reaches a new wire
record or log field (the forwarded value is redacted there).

What a provider may receive is declared as data, never branched on a model
name (IV.6):

* :data:`PROTECTED_AFFINITY_PROVIDERS` -- the providers of spec §4.2 that own a
  dedicated header/identity configuration. The generic mechanism is refused on
  them in code (not only in the UI); their dedicated settings keep governing.
* :data:`SURFACE_AFFINITY_FIELDS` -- what each wire surface accepts. A body
  field accepted on Chat Completions is never injected into an Anthropic
  Messages request: ``messages`` declares header and session only.
* :data:`RESERVED_HEADER_NAMES`, :data:`PROVIDER_OWNED_HEADER_NAMES` /
  :data:`PROVIDER_OWNED_HEADER_PREFIXES`, :data:`RESERVED_BODY_KEYS` -- the
  case-insensitive refusal lists for configurable names.

This module is config-local (a leaf): it imports no first-party package outside
``config``, and never ``config.settings``.
"""

import json
import re
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger

from my_claude_code.config.atomic_json import write_json_document_atomically
from my_claude_code.config.paths import affinity_policy_path
from my_claude_code.config.provider_registry import (
    CUSTOM_PROVIDER_ID_PREFIX,
    get_provider_registry,
)

#: Top-level key holding ``provider_id -> policy`` rows.
AFFINITY_POLICY_PROVIDERS_KEY = "providers"

#: The four mode words the custom-provider control has used since 8.29.0.
AFFINITY_POLICY_MODES: tuple[str, ...] = ("off", "header", "body", "both")
DEFAULT_AFFINITY_POLICY_MODE = "off"

#: Today's names -- the defaults and the values an operator sees first.
AFFINITY_DEFAULT_HEADER_NAME = "x-affinity"
AFFINITY_DEFAULT_BODY_KEY = "prompt_cache_key"

#: Bounds. Header/body names are tokens; an emitted identifier value is
#: 1-256 printable ASCII (0x20..0x7E), the Command Code Provider API limit.
AFFINITY_HEADER_NAME_MAX_CHARS = 64
AFFINITY_BODY_KEY_MAX_CHARS = 64
AFFINITY_VALUE_MAX_CHARS = 256

#: The three independent outputs one policy may switch on.
AFFINITY_FIELD_HEADER = "header"
AFFINITY_FIELD_BODY = "body"
AFFINITY_FIELD_SESSION = "session"
AFFINITY_FIELDS: tuple[str, ...] = (
    AFFINITY_FIELD_HEADER,
    AFFINITY_FIELD_BODY,
    AFFINITY_FIELD_SESSION,
)

#: The four capability states a provider card distinguishes (IV.16).
AFFINITY_STATUS_SUPPORTED = "supported"
AFFINITY_STATUS_UNKNOWN = "unknown_unverified"
AFFINITY_STATUS_UNSUPPORTED = "unsupported"
AFFINITY_STATUS_PROTECTED = "protected"

AFFINITY_STATUS_LABELS: dict[str, str] = {
    AFFINITY_STATUS_SUPPORTED: "Supported",
    AFFINITY_STATUS_UNKNOWN: "Support unverified",
    AFFINITY_STATUS_UNSUPPORTED: "Not supported",
    AFFINITY_STATUS_PROTECTED: "Protected — uses its own setting",
}

_HEADER_NAME_TOKEN = re.compile(r"^[A-Za-z0-9!#$%&'*+.^_`|~-]+\Z")
_BODY_KEY_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}\Z")

_PRINTABLE_ASCII_LOW = 0x20
_PRINTABLE_ASCII_HIGH = 0x7E

#: Credential, protocol and transport headers no configurable name may take
#: (case-insensitive). The owner's list first, then the rest of the standard
#: hop-by-hop / authentication / forwarding headers.
RESERVED_HEADER_NAMES: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "set-cookie",
        "host",
        "content-length",
        "content-type",
        "transfer-encoding",
        "connection",
        "user-agent",
        "x-api-key",
        "api-key",
        "anthropic-version",
        "anthropic-beta",
        "accept",
        "accept-charset",
        "accept-encoding",
        "accept-language",
        "cache-control",
        "content-encoding",
        "content-language",
        "content-location",
        "content-md5",
        "content-range",
        "date",
        "expect",
        "forwarded",
        "from",
        "if-match",
        "if-modified-since",
        "if-none-match",
        "if-range",
        "if-unmodified-since",
        "keep-alive",
        "last-event-id",
        "max-forwards",
        "origin",
        "pragma",
        "priority",
        "proxy-authenticate",
        "proxy-connection",
        "range",
        "referer",
        "te",
        "trailer",
        "upgrade",
        "via",
        "warning",
        "www-authenticate",
        "x-forwarded-for",
        "x-forwarded-host",
        "x-forwarded-port",
        "x-forwarded-proto",
        "x-real-ip",
        "cf-connecting-ip",
        "true-client-ip",
    }
)

#: Header names and namespaces a provider's own identity claim owns: a
#: protected provider's pinned headers (§4.2) and the SDK / client claim
#: namespaces no generic name may imitate.
PROVIDER_OWNED_HEADER_NAMES: frozenset[str] = frozenset(
    {
        "originator",
        "openai-beta",
        "openai-organization",
        "openai-project",
        "x-client-request-id",
        "thread-id",
        "chatgpt-account-id",
        "x-parent-session-id",
        "commandcode-session-id",
        "session-id",
    }
)
PROVIDER_OWNED_HEADER_PREFIXES: tuple[str, ...] = (
    "x-opencode-",
    "x-codex-",
    "x-goog-",
    "chatgpt-",
    "x-claude-code-",
    "x-stainless-",
)

#: Session-identity headers documented by a vendor (Command Code's Provider
#: API fallback list). These are the allowed session-header names even where a
#: provider's identity also uses the name; they are refused as an *affinity*
#: header name, which is a different output.
DOCUMENTED_SESSION_HEADER_NAMES: frozenset[str] = frozenset(
    {
        "commandcode-session-id",
        "x-claude-code-session-id",
        "session-id",
        "session_id",
        "x-session-affinity",
        "x-deepseek-harness-session-id",
        "agent-session-id",
        "x-session-id",
    }
)

#: Request body fields the generic body key may never take: protocol fields a
#: "sensible" custom key would silently collide with.
RESERVED_BODY_KEYS: frozenset[str] = frozenset(
    {
        "model",
        "messages",
        "input",
        "instructions",
        "system",
        "tools",
        "tool_choice",
        "stream",
        "store",
        "metadata",
        "reasoning",
        "thinking",
        "text",
        "prompt",
        "max_tokens",
        "max_output_tokens",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "top_k",
        "n",
        "stop",
        "user",
        "previous_response_id",
        "conversation",
        "include",
        "service_tier",
        "response_format",
        "seed",
        "presence_penalty",
        "frequency_penalty",
        "logit_bias",
        "logprobs",
        "parallel_tool_calls",
        "truncation",
        "extra_body",
    }
)

#: What each wire surface accepts (decision 8, 2026-12-19). A field accepted on
#: Chat Completions is never injected into an Anthropic Messages request: that
#: protocol has no affinity body field, so ``messages`` declares the header and
#: the session header only, and ``body`` is not in its set.
SURFACE_AFFINITY_FIELDS: Mapping[str, frozenset[str]] = {
    "chat_completions": frozenset(
        {AFFINITY_FIELD_HEADER, AFFINITY_FIELD_BODY, AFFINITY_FIELD_SESSION}
    ),
    "responses": frozenset(
        {AFFINITY_FIELD_HEADER, AFFINITY_FIELD_BODY, AFFINITY_FIELD_SESSION}
    ),
    "messages": frozenset({AFFINITY_FIELD_HEADER, AFFINITY_FIELD_SESSION}),
}

#: Providers that own a dedicated session-identity header; the generic
#: session header may not be set on them (§4.2, CommandCode).
SESSION_HEADER_OWNED_PROVIDERS: Mapping[str, str] = {
    "commandcode": "COMMANDCODE_SESSION_IDENTITY",
}


@dataclass(frozen=True, slots=True)
class ProtectedAffinityProvider:
    """One §4.2 provider, and the dedicated mechanism that owns its headers."""

    provider_id: str
    dedicated_setting: str | None
    dedicated_label: str
    summary: str


_CHATGPT_SUMMARY = (
    "Uses its own ChatGPT OAuth cache affinity: session-id, thread-id, "
    "x-client-request-id, x-codex-turn-state and prompt_cache_key, controlled "
    "by CHATGPT_OAUTH_SESSION_AFFINITY. The generic cache-affinity fields are "
    "never applied."
)
_OPENCODE_SUMMARY = (
    "Uses its own OpenCode client identity (x-opencode-session, "
    "x-opencode-request, User-Agent, ...) and the Responses prompt_cache_key, "
    "controlled by OPENCODE_CLIENT_IDENTITY. The generic cache-affinity fields "
    "are never applied."
)
_MISTRAL_VIBE_SUMMARY = (
    "Uses its own Mistral cache affinity (MISTRAL_PROMPT_CACHE_AFFINITY: "
    "x-affinity + prompt_cache_key) and optional Vibe client identity "
    "(MISTRAL_VIBE_CLIENT_IDENTITY). The generic cache-affinity fields are "
    "never applied."
)
_MISTRAL_STUDIO_SUMMARY = (
    "Uses its own Mistral cache affinity (MISTRAL_PROMPT_CACHE_AFFINITY: "
    "x-affinity + prompt_cache_key). The generic cache-affinity fields are "
    "never applied."
)

#: Spec §4.2: the providers whose dedicated header/identity configuration the
#: generic mechanism must never override, replace or rename.
PROTECTED_AFFINITY_PROVIDERS: Mapping[str, ProtectedAffinityProvider] = {
    "chatgpt_oauth": ProtectedAffinityProvider(
        provider_id="chatgpt_oauth",
        dedicated_setting="CHATGPT_OAUTH_SESSION_AFFINITY",
        dedicated_label="Per-Conversation Cache Affinity (ChatGPT OAuth)",
        summary=_CHATGPT_SUMMARY,
    ),
    "openai": ProtectedAffinityProvider(
        provider_id="openai",
        dedicated_setting="CHATGPT_OAUTH_SESSION_AFFINITY",
        dedicated_label="Per-Conversation Cache Affinity (ChatGPT OAuth)",
        summary=_CHATGPT_SUMMARY,
    ),
    "anthropic_oauth": ProtectedAffinityProvider(
        provider_id="anthropic_oauth",
        dedicated_setting=None,
        dedicated_label="",
        summary=(
            "Uses its own Claude Code header identity for the Anthropic "
            "Messages protocol. The generic cache-affinity fields are never "
            "applied."
        ),
    ),
    "antigravity_oauth": ProtectedAffinityProvider(
        provider_id="antigravity_oauth",
        dedicated_setting=None,
        dedicated_label="",
        summary=(
            "Uses its own Google Antigravity identity headers. The generic "
            "cache-affinity fields are never applied."
        ),
    ),
    "opencode": ProtectedAffinityProvider(
        provider_id="opencode",
        dedicated_setting="OPENCODE_CLIENT_IDENTITY",
        dedicated_label="OpenCode Client Identity",
        summary=_OPENCODE_SUMMARY,
    ),
    "opencode_go": ProtectedAffinityProvider(
        provider_id="opencode_go",
        dedicated_setting="OPENCODE_CLIENT_IDENTITY",
        dedicated_label="OpenCode Client Identity",
        summary=_OPENCODE_SUMMARY,
    ),
    "mistral_vibe": ProtectedAffinityProvider(
        provider_id="mistral_vibe",
        dedicated_setting="MISTRAL_PROMPT_CACHE_AFFINITY",
        dedicated_label="Prompt Cache Affinity (Mistral Studio & Vibe)",
        summary=_MISTRAL_VIBE_SUMMARY,
    ),
    "mistral": ProtectedAffinityProvider(
        provider_id="mistral",
        dedicated_setting="MISTRAL_PROMPT_CACHE_AFFINITY",
        dedicated_label="Prompt Cache Affinity (Mistral Studio & Vibe)",
        summary=_MISTRAL_STUDIO_SUMMARY,
    ),
    "anthropic": ProtectedAffinityProvider(
        provider_id="anthropic",
        dedicated_setting=None,
        dedicated_label="",
        summary=(
            "Uses the native Anthropic Messages protocol (cache_control "
            "markers). The generic cache-affinity fields are never applied."
        ),
    ),
}


@dataclass(frozen=True, slots=True)
class AffinityPolicy:
    """One provider's declared cache-affinity / session policy."""

    mode: str = DEFAULT_AFFINITY_POLICY_MODE
    header_name: str = AFFINITY_DEFAULT_HEADER_NAME
    body_key: str = AFFINITY_DEFAULT_BODY_KEY
    session_header: str | None = None
    #: 8.91.0: send the validated inbound client session id instead of the MCC
    #: digest in the fields above (opt-in, off by default; digest fallback).
    incoming: bool = False

    @property
    def affinity_header_active(self) -> bool:
        """Whether ``mode`` switches the affinity header on."""
        return self.mode in ("header", "both")

    @property
    def affinity_body_active(self) -> bool:
        """Whether ``mode`` switches the affinity body field on."""
        return self.mode in ("body", "both")

    @property
    def is_default(self) -> bool:
        """Whether every field is the shipped default (nothing to store)."""
        return (
            self.mode == DEFAULT_AFFINITY_POLICY_MODE
            and self.header_name == AFFINITY_DEFAULT_HEADER_NAME
            and self.body_key == AFFINITY_DEFAULT_BODY_KEY
            and not self.session_header
            and not self.incoming
        )

    @property
    def is_idle(self) -> bool:
        """Whether this policy would send nothing on any surface."""
        return (
            not self.affinity_header_active
            and not self.affinity_body_active
            and not self.session_header
        )

    def as_document(self) -> dict[str, object]:
        """Render the non-default fields for ``cache_affinity.json``."""
        document: dict[str, object] = {}
        if self.mode != DEFAULT_AFFINITY_POLICY_MODE:
            document["mode"] = self.mode
        if self.header_name != AFFINITY_DEFAULT_HEADER_NAME:
            document["header_name"] = self.header_name
        if self.body_key != AFFINITY_DEFAULT_BODY_KEY:
            document["body_key"] = self.body_key
        if self.session_header:
            document["session_header"] = self.session_header
        if self.incoming:
            document["incoming"] = True
        return document


def is_protected_affinity_provider(provider_id: str) -> bool:
    """Whether ``provider_id`` is a spec §4.2 protected provider."""
    return (provider_id or "").strip().lower() in PROTECTED_AFFINITY_PROVIDERS


def affinity_names_policy(policy: AffinityPolicy) -> AffinityPolicy:
    """The names-only row stored for a custom provider.

    A custom card's mode stays the registry entry's ``cache_affinity``
    (the authority); the shared document carries only the configurable names,
    the optional session header and the incoming-preservation opt-in for it,
    never a second mode.
    """
    return AffinityPolicy(
        mode=DEFAULT_AFFINITY_POLICY_MODE,
        header_name=policy.header_name,
        body_key=policy.body_key,
        session_header=policy.session_header,
        incoming=policy.incoming,
    )


def affinity_mode_label(mode: str, *, header_name: str, body_key: str) -> str:
    """The card's label for one mode word under the configured names."""
    if mode == "body":
        return f"Body only ({body_key})"
    if mode == "header":
        return f"Header only ({header_name})"
    if mode == "both":
        return f"Both ({body_key} + {header_name})"
    return "Off (default)"


def surface_affinity_fields(surface: str) -> frozenset[str]:
    """The output fields one wire surface accepts (empty for unknown names)."""
    return SURFACE_AFFINITY_FIELDS.get((surface or "").strip().lower(), frozenset())


def valid_affinity_value(value: object) -> str | None:
    """``value`` trimmed when it is 1-256 printable ASCII, else ``None``.

    The single validator for any identifier value an affinity or session
    header/field would carry (0x20..0x7E; surrounding whitespace never belongs
    to an HTTP field value, so it is trimmed first).
    """
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned or len(cleaned) > AFFINITY_VALUE_MAX_CHARS:
        return None
    if any(
        not (_PRINTABLE_ASCII_LOW <= ord(char) <= _PRINTABLE_ASCII_HIGH)
        for char in cleaned
    ):
        return None
    return cleaned


def header_name_problem(
    value: object, *, field: str = AFFINITY_FIELD_HEADER
) -> str | None:
    """Why ``value`` cannot be a configured header name, or ``None`` if it can."""
    if not isinstance(value, str):
        return "must be a string"
    if not value:
        return "must not be empty"
    if len(value) > AFFINITY_HEADER_NAME_MAX_CHARS:
        return (
            f"must be at most {AFFINITY_HEADER_NAME_MAX_CHARS} characters "
            f"(got {len(value)})"
        )
    if _HEADER_NAME_TOKEN.match(value) is None:
        return "must be an HTTP header token: letters, digits and !#$%&'*+.^_`|~- only"
    lowered = value.lower()
    if lowered in RESERVED_HEADER_NAMES:
        return (
            f"{value!r} is a credential, protocol or transport header and "
            "cannot be configured"
        )
    if field == AFFINITY_FIELD_SESSION:
        if lowered in DOCUMENTED_SESSION_HEADER_NAMES:
            return None
        if lowered in PROVIDER_OWNED_HEADER_NAMES:
            return f"{value!r} is owned by a provider's own identity headers"
        if lowered.startswith(PROVIDER_OWNED_HEADER_PREFIXES):
            return f"{value!r} is in a provider-owned header namespace"
        return None
    if lowered in PROVIDER_OWNED_HEADER_NAMES or lowered.startswith(
        PROVIDER_OWNED_HEADER_PREFIXES
    ):
        return f"{value!r} is a provider-owned identity header and cannot be used"
    if lowered in RESERVED_HEADER_NAMES:
        return (
            f"{value!r} is a credential, protocol or transport header and "
            "cannot be configured"
        )
    return None


def body_key_problem(value: object) -> str | None:
    """Why ``value`` cannot be a configured body field name, or ``None``."""
    if not isinstance(value, str):
        return "must be a string"
    if not value:
        return "must not be empty"
    if len(value) > AFFINITY_BODY_KEY_MAX_CHARS:
        return (
            f"must be at most {AFFINITY_BODY_KEY_MAX_CHARS} characters "
            f"(got {len(value)})"
        )
    if _BODY_KEY_PATTERN.match(value) is None:
        return (
            "must be a JSON key: a letter or _ followed by letters, digits or "
            f"_ (at most {AFFINITY_BODY_KEY_MAX_CHARS} characters)"
        )
    if value.lower() in RESERVED_BODY_KEYS:
        return f"{value!r} is a reserved request body field"
    return None


def normalize_affinity_mode(value: object) -> str:
    """Normalise a submitted mode word; ``None``/empty is the default ``off``."""
    if value is None:
        return DEFAULT_AFFINITY_POLICY_MODE
    if not isinstance(value, str):
        raise ValueError(
            f"Affinity mode must be a string; valid: {list(AFFINITY_POLICY_MODES)}"
        )
    normalized = value.strip().lower()
    if not normalized:
        return DEFAULT_AFFINITY_POLICY_MODE
    if normalized not in AFFINITY_POLICY_MODES:
        raise ValueError(
            f"Unknown affinity mode: {value!r}. Valid: {list(AFFINITY_POLICY_MODES)}"
        )
    return normalized


def _submitted_name(value: object, default: str, field_name: str) -> str:
    if value is None:
        return default
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    cleaned = value.strip()
    if not cleaned:
        return default
    return cleaned


def _submitted_session_header(provider_id: str, value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("session_header must be a string")
    cleaned = value.strip()
    if not cleaned:
        return None
    owner_setting = SESSION_HEADER_OWNED_PROVIDERS.get(provider_id)
    if owner_setting is not None:
        raise ValueError(
            f"{provider_id} owns its session-identity header through "
            f"{owner_setting}; the generic session header cannot be set on it"
        )
    return cleaned


def normalize_affinity_policy(
    provider_id: str,
    *,
    mode: object = None,
    header_name: object = None,
    body_key: object = None,
    session_header: object = None,
    incoming: object = None,
) -> AffinityPolicy:
    """Validate one operator-submitted policy; raises ``ValueError`` on any problem.

    This is the strict path (admin API / registry writes): a bad name or an
    attempt to set a policy on a protected provider is refused with a message,
    never repaired silently. ``incoming`` (8.91.0) is a boolean opt-in, off by
    default, accepted only where the other generic fields are.
    """
    pid = (provider_id or "").strip().lower()
    protected = PROTECTED_AFFINITY_PROVIDERS.get(pid)
    if protected is not None:
        raise ValueError(f"{pid} is protected: {protected.summary}")
    resolved_mode = normalize_affinity_mode(mode)
    resolved_header = _submitted_name(
        header_name, AFFINITY_DEFAULT_HEADER_NAME, "header_name"
    )
    header_problem = header_name_problem(resolved_header, field=AFFINITY_FIELD_HEADER)
    if header_problem is not None:
        raise ValueError(f"header_name {header_problem}")
    resolved_body = _submitted_name(body_key, AFFINITY_DEFAULT_BODY_KEY, "body_key")
    body_problem = body_key_problem(resolved_body)
    if body_problem is not None:
        raise ValueError(f"body_key {body_problem}")
    resolved_session = _submitted_session_header(pid, session_header)
    if resolved_session is not None:
        session_problem = header_name_problem(
            resolved_session, field=AFFINITY_FIELD_SESSION
        )
        if session_problem is not None:
            raise ValueError(f"session_header {session_problem}")
    if incoming is not None and not isinstance(incoming, bool):
        raise ValueError("incoming must be a boolean")
    return AffinityPolicy(
        mode=resolved_mode,
        header_name=resolved_header,
        body_key=resolved_body,
        session_header=resolved_session,
        incoming=bool(incoming),
    )


def _lenient_policy_from_row(
    provider_id: str, row: Mapping[str, Any]
) -> AffinityPolicy:
    """Read one stored row, falling back to the default for any bad field."""
    raw_mode = row.get("mode")
    mode = DEFAULT_AFFINITY_POLICY_MODE
    if isinstance(raw_mode, str) and raw_mode.strip().lower() in AFFINITY_POLICY_MODES:
        mode = raw_mode.strip().lower()
    elif raw_mode is not None:
        logger.warning(
            "CACHE AFFINITY: providers.{}.mode is not a valid mode; using off",
            provider_id,
        )
    header_name = AFFINITY_DEFAULT_HEADER_NAME
    raw_header = row.get("header_name")
    if isinstance(raw_header, str) and raw_header.strip():
        candidate = raw_header.strip()
        if header_name_problem(candidate, field=AFFINITY_FIELD_HEADER) is None:
            header_name = candidate
        else:
            logger.warning(
                "CACHE AFFINITY: providers.{}.header_name is refused; using the default",
                provider_id,
            )
    body_key = AFFINITY_DEFAULT_BODY_KEY
    raw_body = row.get("body_key")
    if isinstance(raw_body, str) and raw_body.strip():
        candidate = raw_body.strip()
        if body_key_problem(candidate) is None:
            body_key = candidate
        else:
            logger.warning(
                "CACHE AFFINITY: providers.{}.body_key is refused; using the default",
                provider_id,
            )
    session_header: str | None = None
    raw_session = row.get("session_header")
    if isinstance(raw_session, str) and raw_session.strip():
        candidate = raw_session.strip()
        if provider_id in SESSION_HEADER_OWNED_PROVIDERS:
            logger.warning(
                "CACHE AFFINITY: providers.{}.session_header is owned by the provider; ignoring it",
                provider_id,
            )
        elif header_name_problem(candidate, field=AFFINITY_FIELD_SESSION) is None:
            session_header = candidate
        else:
            logger.warning(
                "CACHE AFFINITY: providers.{}.session_header is refused; ignoring it",
                provider_id,
            )
    incoming = False
    raw_incoming = row.get("incoming")
    if raw_incoming is not None:
        if isinstance(raw_incoming, bool):
            incoming = raw_incoming
        else:
            logger.warning(
                "CACHE AFFINITY: providers.{}.incoming is not a boolean; using false",
                provider_id,
            )
    return AffinityPolicy(
        mode=mode,
        header_name=header_name,
        body_key=body_key,
        session_header=session_header,
        incoming=incoming,
    )


def load_affinity_policies(path: Path | None = None) -> dict[str, AffinityPolicy]:
    """Read ``cache_affinity.json``; every failure is treated as "no policies"."""
    resolved_path = path if path is not None else affinity_policy_path()
    try:
        raw = resolved_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except OSError as exc:
        logger.warning("CACHE AFFINITY: cannot read {}: {}", resolved_path, exc)
        return {}
    if not raw.strip():
        return {}
    try:
        document = json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.warning("CACHE AFFINITY: cannot parse {}: {}", resolved_path, exc)
        return {}
    if not isinstance(document, Mapping):
        logger.warning("CACHE AFFINITY: top-level JSON value is not an object")
        return {}
    section = document.get(AFFINITY_POLICY_PROVIDERS_KEY)
    if section is None:
        return {}
    if not isinstance(section, Mapping):
        logger.warning(
            "CACHE AFFINITY: '{}' is not an object; ignoring it",
            AFFINITY_POLICY_PROVIDERS_KEY,
        )
        return {}
    parsed: dict[str, AffinityPolicy] = {}
    for raw_id, raw_row in section.items():
        provider_id = str(raw_id).strip().lower()
        if not provider_id:
            continue
        if provider_id in PROTECTED_AFFINITY_PROVIDERS:
            logger.warning(
                "CACHE AFFINITY: '{}' is protected and uses its own mechanism; ignoring its policy row",
                provider_id,
            )
            continue
        if not isinstance(raw_row, Mapping):
            logger.warning(
                "CACHE AFFINITY: providers.{} is not an object; ignoring it",
                provider_id,
            )
            continue
        policy = _lenient_policy_from_row(provider_id, raw_row)
        if not policy.is_default:
            parsed[provider_id] = policy
    return parsed


def save_affinity_policies(
    policies: Mapping[str, AffinityPolicy], path: Path | None = None
) -> None:
    """Write the policy document atomically and drop the cache."""
    resolved_path = path if path is not None else affinity_policy_path()
    document = {
        AFFINITY_POLICY_PROVIDERS_KEY: {
            provider_id: policy.as_document()
            for provider_id, policy in sorted(policies.items())
            if not policy.is_default
        }
    }
    write_json_document_atomically(resolved_path, document)
    reset_affinity_policy_cache()


def with_affinity_policy_row(
    policies: Mapping[str, AffinityPolicy],
    provider_id: str,
    policy: AffinityPolicy | None,
) -> dict[str, AffinityPolicy]:
    """Return a copy of ``policies`` with one provider's row set or cleared."""
    folded = (provider_id or "").strip().lower()
    table = dict(policies)
    if policy is None or policy.is_default:
        table.pop(folded, None)
    else:
        table[folded] = policy
    return table


_STORE_WRITE_LOCK = threading.Lock()


def write_affinity_policy_row(provider_id: str, policy: AffinityPolicy | None) -> None:
    """Atomically read-modify-write one provider's row in the shared document."""
    folded = (provider_id or "").strip().lower()
    with _STORE_WRITE_LOCK:
        table = load_affinity_policies()
        save_affinity_policies(with_affinity_policy_row(table, folded, policy))


# (path, mtime_ns, size) -> parsed table. The policy is read on the request
# path, so the file is re-parsed only when its own stat changes (the same
# scheme as model_overrides.json).
_CACHE_SIGNATURE: tuple[str, int, int] | None = None
_CACHED_POLICIES: dict[str, AffinityPolicy] = {}


def reset_affinity_policy_cache() -> None:
    """Forget the cached table, so the next read goes back to disk."""
    global _CACHE_SIGNATURE, _CACHED_POLICIES
    _CACHE_SIGNATURE = None
    _CACHED_POLICIES = {}


def current_affinity_policies(
    path: Path | None = None,
) -> Mapping[str, AffinityPolicy]:
    """Return the stored policies, re-reading only when the file has changed."""
    global _CACHE_SIGNATURE, _CACHED_POLICIES
    resolved_path = path if path is not None else affinity_policy_path()
    try:
        stat = resolved_path.stat()
    except OSError:
        if _CACHE_SIGNATURE is not None:
            reset_affinity_policy_cache()
        return {}
    signature = (str(resolved_path), stat.st_mtime_ns, stat.st_size)
    if signature != _CACHE_SIGNATURE:
        _CACHED_POLICIES = load_affinity_policies(resolved_path)
        _CACHE_SIGNATURE = signature
    return _CACHED_POLICIES


def effective_affinity_policy(
    provider_id: str,
    *,
    policies: Mapping[str, AffinityPolicy] | None = None,
) -> AffinityPolicy | None:
    """The generic policy the request path applies for ``provider_id``, or ``None``.

    ``None`` means "send nothing new": every §4.2 protected provider, every
    provider with no stored row, and every row whose outputs are all off. For a
    custom provider (``custom_*``) the registry entry's ``cache_affinity``
    stays the mode authority; the stored row contributes the configurable names
    and the optional session header.
    """
    pid = (provider_id or "").strip().lower()
    if not pid or pid in PROTECTED_AFFINITY_PROVIDERS:
        return None
    table = policies if policies is not None else current_affinity_policies()
    stored = table.get(pid)
    if pid.startswith(CUSTOM_PROVIDER_ID_PREFIX):
        entry = get_provider_registry().get(pid)
        if entry is None:
            return None
        policy = AffinityPolicy(
            mode=entry.cache_affinity,
            header_name=(
                stored.header_name if stored else AFFINITY_DEFAULT_HEADER_NAME
            ),
            body_key=stored.body_key if stored else AFFINITY_DEFAULT_BODY_KEY,
            session_header=stored.session_header if stored else None,
            incoming=stored.incoming if stored else False,
        )
        return None if policy.is_idle else policy
    if stored is None or stored.is_idle:
        return None
    return stored


def affinity_field_status(
    provider_id: str, field: str, *, custom: bool, surfaces: Sequence[str]
) -> str:
    """The capability state of one output field for one provider.

    A protected provider is ``protected``; a field its served surfaces accept
    is ``supported`` for a built-in OpenAI-chat provider and
    ``unknown_unverified`` for a hand-configured custom host (whether that
    gateway uses or rejects it is not verified); a field no served surface
    accepts is ``unsupported``.
    """
    pid = (provider_id or "").strip().lower()
    if pid in PROTECTED_AFFINITY_PROVIDERS:
        return AFFINITY_STATUS_PROTECTED
    if field == AFFINITY_FIELD_SESSION and pid in SESSION_HEADER_OWNED_PROVIDERS:
        # Command Code owns its session-identity header through its own
        # setting; the generic session header is refused there (§4.2).
        return AFFINITY_STATUS_PROTECTED
    accepted = any(field in surface_affinity_fields(surface) for surface in surfaces)
    if not accepted:
        return AFFINITY_STATUS_UNSUPPORTED
    if custom:
        return AFFINITY_STATUS_UNKNOWN
    return AFFINITY_STATUS_SUPPORTED


def provider_affinity_status(
    provider_id: str, *, custom: bool, surfaces: Sequence[str]
) -> str:
    """The one capability state a provider card shows."""
    pid = (provider_id or "").strip().lower()
    if pid in PROTECTED_AFFINITY_PROVIDERS:
        return AFFINITY_STATUS_PROTECTED
    states = {
        affinity_field_status(pid, field, custom=custom, surfaces=surfaces)
        for field in AFFINITY_FIELDS
    }
    if AFFINITY_STATUS_SUPPORTED in states:
        return AFFINITY_STATUS_SUPPORTED
    if AFFINITY_STATUS_UNKNOWN in states:
        return AFFINITY_STATUS_UNKNOWN
    return AFFINITY_STATUS_UNSUPPORTED


def affinity_validation_payload() -> dict[str, Any]:
    """The refusal rules the dashboard's own (frontend) validation mirrors.

    Sent once per payload instead of duplicated per provider card, so the page
    and the server read one list.
    """
    return {
        "modes": list(AFFINITY_POLICY_MODES),
        "defaults": {
            "header_name": AFFINITY_DEFAULT_HEADER_NAME,
            "body_key": AFFINITY_DEFAULT_BODY_KEY,
            "session_header": "",
        },
        "header_name_pattern": _HEADER_NAME_TOKEN.pattern,
        "body_key_pattern": _BODY_KEY_PATTERN.pattern,
        "max_header_name_chars": AFFINITY_HEADER_NAME_MAX_CHARS,
        "max_body_key_chars": AFFINITY_BODY_KEY_MAX_CHARS,
        "max_value_chars": AFFINITY_VALUE_MAX_CHARS,
        "reserved_header_names": sorted(RESERVED_HEADER_NAMES),
        "header_name_refused_names": sorted(
            PROVIDER_OWNED_HEADER_NAMES | DOCUMENTED_SESSION_HEADER_NAMES
        ),
        "header_name_refused_prefixes": list(PROVIDER_OWNED_HEADER_PREFIXES),
        "session_header_refused_names": sorted(
            PROVIDER_OWNED_HEADER_NAMES - DOCUMENTED_SESSION_HEADER_NAMES
        ),
        "session_header_refused_prefixes": list(PROVIDER_OWNED_HEADER_PREFIXES),
        "reserved_body_keys": sorted(RESERVED_BODY_KEYS),
        "status_labels": dict(AFFINITY_STATUS_LABELS),
        "documented_session_headers": sorted(DOCUMENTED_SESSION_HEADER_NAMES),
    }
