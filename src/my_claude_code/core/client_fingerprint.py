"""What the inbound client said about itself, available to a provider.

One provider -- the Claude subscription OAuth provider -- has to reproduce the
inbound request's own identity headers upstream rather than invent its own,
because the credential it presents is only allowed to serve requests that
genuinely came from Anthropic's own client. Mirroring is the honest shape:
MCC forwards a claim the client already made, and never manufactures one.

The API boundary installs one immutable record for the life of a request and
providers read it. Unlike :mod:`my_claude_code.core.credential_attribution`,
nothing writes back, so an immutable value in a ``ContextVar`` is enough: a
child task inherits a copy of the context and reads the same record.

Only header values that are already allow-listed for the request log reach
this record. It is a description of the client, never of its credential.

The same module answers the *other* question a self-description can answer:
**which coding agent sent this?** That classifier lives here rather than in a
module of its own because it reads exactly the headers this one already owns,
and a second parser of the same user-agent string would drift from the first
the day Claude Code changes its shape.
"""

import re
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass

# Claude Code's user-agent shape, offset 183634762 of the 2.1.258 binary:
# ``claude-cli/<version> (external, <entrypoint>[, agent-sdk/x][, ...])``.
_USER_AGENT_RE = re.compile(
    r"^claude-cli/(?P<version>[0-9A-Za-z.\-]+)\s+\(external,\s*(?P<entrypoint>[A-Za-z0-9_-]+)"
)

# Bound on any single mirrored value. A real Claude Code user-agent plus a full
# anthropic-beta list is well under this; anything longer is a client MCC has
# no reason to reproduce byte-for-byte.
MAX_MIRRORED_CHARS = 1_024

# Exactly the four headers this proxy reproduces upstream. The
# ``x-claude-code-*`` correlation ids a real client also sends are deliberately
# NOT here, and that has not changed: MCC is not the session they identify, so
# it has no business re-sending them to a provider.
#
# What did change (7.42.0) is *storage*. This comment used to add that keeping
# them would put a client-side id into a durable store "for no diagnostic
# gain". There is a gain -- "which conversation, which subagent, which folder
# sent this" is unanswerable without them when twenty agents run at once -- so
# ``core/request_origin.py`` now writes ``x-claude-code-session-id`` and
# ``x-claude-code-agent-id`` to the LOCAL request log, behind their own
# setting (``REQUEST_LOG_CAPTURE_SESSION``, on by default). Only the local log
# changed. Nothing new leaves the machine, and this tuple is the proof.
_MIRRORED = (
    "user-agent",
    "x-app",
    "anthropic-version",
    "anthropic-beta",
)

# The spellings a client uses to say which conversation a request belongs
# to. Six, because four different programs answer the same question in four
# different words: OpenCode's own client sends the first two (MCC publishes
# itself to it under the provider id ``mcc``, which does not start with
# ``opencode``, so it takes the branch that sends these), and Claude Code
# and the Agent SDK send one of the four that follow -- the same four
# ``core/trace.py`` already reads for the log context.
#
# Here the value is read and immediately reduced to an opaque derived id for
# a provider that needs a conversation identity; it is not mirrored verbatim.
# The one exception (7.92.3, user decision 2026-10-16 Q5): OpenCode calling
# OpenCode's own gateways through MCC, with an id in exactly the shape its own
# client mints -- see ``ClientFingerprint.opencode_session_ids``.
# It is also NOT added to ``core/request_headers.ALLOWED_HEADERS`` -- that
# allow-list governs the ``headers`` column and is unchanged. The request log's
# own ``session_id`` column is filled by ``core/request_origin.py`` from its
# declared table, which is where a reader should look for what is stored.
_SESSION_HEADERS = (
    "x-session-affinity",
    "x-session-id",
    "anthropic-session-id",
    "x-anthropic-session-id",
    "claude-session-id",
    "x-claude-session-id",
)

#: OpenCode's own conversation header, sent when its configured provider id
#: starts ``opencode``. Kept apart from :data:`_SESSION_HEADERS` so that no
#: existing derivation changes: it only feeds
#: :attr:`ClientFingerprint.opencode_session_ids`.
_OPENCODE_SESSION_HEADER = "x-opencode-session"

#: Bound on inbound session identifiers used for ChatGPT OAuth cache affinity
#: derivation so huge garbage headers never bloat memory before hashing.
MAX_CHATGPT_SESSION_CHARS = 256

#: Ordered inbound session headers checked (case-insensitively) for ChatGPT
#: OAuth per-conversation cache affinity (8.28.0). Kept completely separate
#: from :data:`_SESSION_HEADERS` and :class:`ClientFingerprint` so OpenCode,
#: Anthropic OAuth, ``ResponsesTransport``, and ``TestNothingNewLeavesTheMachine``
#: remain 100% untouched.
_CHATGPT_SESSION_HEADERS: tuple[str, ...] = (
    "x-claude-code-session-id",
    "x-session-affinity",
    "x-session-id",
    "session-id",
    "session_id",
    "thread-id",
    "anthropic-session-id",
    "x-anthropic-session-id",
    "claude-session-id",
    "x-claude-session-id",
    "x-opencode-session",
)

#: The harness ids whose user-agent marks the caller as OpenCode itself.
_OPENCODE_HARNESSES = frozenset({"opencode", "opencode2"})

#: The bucket for a request whose client said nothing recognisable.
UNKNOWN_HARNESS = "unknown"


@dataclass(frozen=True, slots=True)
class ClientFingerprint:
    """The inbound client's self-description, as it arrived."""

    user_agent: str | None = None
    x_app: str | None = None
    anthropic_version: str | None = None
    anthropic_beta: str | None = None
    #: What the client called this conversation, when it named one. A provider
    #: that needs a conversation identity derives an opaque one from it; the
    #: one exception is :attr:`opencode_session_ids`. This record is not
    #: stored; the request log's own origin columns come from
    #: ``core/request_origin.py``.
    session_id: str | None = None
    #: The inbound ``x-opencode-session`` header, which OpenCode's client sends
    #: when the provider it is configured with has an id starting
    #: ``opencode``. Read only through :attr:`opencode_session_ids`.
    opencode_session: str | None = None
    #: The attributed harness id (``x-mcc-harness`` else ``user-agent``), or
    #: :data:`UNKNOWN_HARNESS`. Used strictly in-process (e.g. per-harness
    #: wire-surface preference); never mirrored to upstream providers.
    harness: str = UNKNOWN_HARNESS

    @property
    def opencode_session_ids(self) -> tuple[str, ...]:
        """The session ids an OpenCode client sent for itself, best first.

        Empty unless the user-agent says the caller is OpenCode (``opencode``
        or ``opencode2``). Then ``x-opencode-session`` first, and the generic
        session header OpenCode sends under any other provider id
        (``x-session-affinity`` / ``X-Session-Id``) second. These are only
        *candidates*: the outbound identity sends one on verbatim (7.92.3) only
        when it has exactly the shape OpenCode's own client mints, and derives
        an id as before otherwise.
        """
        if classify_user_agent(self.user_agent).harness not in _OPENCODE_HARNESSES:
            return ()
        return tuple(
            value for value in (self.opencode_session, self.session_id) if value
        )

    @property
    def ua_entrypoint(self) -> str | None:
        """The entrypoint the user-agent reports, or ``None``.

        A corroborant, never an authenticator: it is a header, so anything can
        send it. The request body's ``cc_entrypoint`` marker is what admits a
        request; this is what makes a disagreement between the two visible.
        """
        if not self.user_agent:
            return None
        match = _USER_AGENT_RE.match(self.user_agent)
        return match.group("entrypoint") if match else None

    @property
    def ua_version(self) -> str | None:
        """The Claude Code version the user-agent reports, or ``None``."""
        if not self.user_agent:
            return None
        match = _USER_AGENT_RE.match(self.user_agent)
        return match.group("version") if match else None

    @property
    def is_empty(self) -> bool:
        return (
            not any(
                (
                    self.user_agent,
                    self.x_app,
                    self.anthropic_version,
                    self.anthropic_beta,
                    self.session_id,
                    self.opencode_session,
                )
            )
            and self.harness == UNKNOWN_HARNESS
        )


EMPTY_FINGERPRINT = ClientFingerprint()

_CURRENT: ContextVar[ClientFingerprint] = ContextVar(
    "fcc_client_fingerprint", default=EMPTY_FINGERPRINT
)
_CHATGPT_SESSION: ContextVar[str | None] = ContextVar(
    "fcc_chatgpt_session_id", default=None
)

#: The one header a Command Code client already sets for itself (``8.88.0``).
#: Command Code's Provider API reads ``CommandCode-Session-Id`` first, so a
#: valid value an inbound client sent is preserved on the outbound request
#: rather than replaced. Kept apart from :data:`_CHATGPT_SESSION_HEADERS` and
#: :class:`ClientFingerprint` for the reason that tuple is: no existing
#: derivation moves, and the fingerprint stays blind to it.
_COMMANDCODE_SESSION_HEADER = "commandcode-session-id"

_COMMANDCODE_SESSION: ContextVar[str | None] = ContextVar(
    "fcc_commandcode_session_id", default=None
)

#: Bound on the raw inbound session header value kept for the opt-in incoming
#: session preservation (8.91.0). Deliberately larger than
#: :data:`MAX_CHATGPT_SESSION_CHARS`: the affinity capture cuts a header at
#: 256 characters, so an over-long client id would otherwise look valid; kept
#: uncut up to this bound, an over-long value stays over the 256-character
#: emit limit and the incoming validator refuses it.
MAX_INCOMING_SESSION_CAPTURE_CHARS = 4_096

#: The first non-empty inbound session header (the same declared list and
#: order ChatGPT OAuth affinity reads), uncut for the incoming-preservation
#: validator. Read only by the opt-in ``incoming`` policy (8.91.0); no
#: existing derivation reads it, so nothing changes while every policy is off.
_INCOMING_SESSION: ContextVar[str | None] = ContextVar(
    "fcc_incoming_session_id", default=None
)


def chatgpt_session_id_from_headers(
    headers: Mapping[str, str] | None,
) -> str | None:
    """Extract the highest-precedence session id for ChatGPT OAuth affinity."""
    if not headers:
        return None
    candidates: dict[str, str] = {}
    for raw_name, raw_value in headers.items():
        name = str(raw_name).strip().lower()
        if name not in _CHATGPT_SESSION_HEADERS or name in candidates:
            continue
        if not isinstance(raw_value, str):
            continue
        stripped = raw_value.strip()
        if not stripped:
            continue
        candidates[name] = stripped[:MAX_CHATGPT_SESSION_CHARS]
    for header_name in _CHATGPT_SESSION_HEADERS:
        if header_name in candidates:
            return candidates[header_name]
    return None


def incoming_session_id_from_headers(
    headers: Mapping[str, str] | None,
) -> str | None:
    """First non-empty inbound session header in affinity order, kept uncut.

    The same header list and order as :func:`chatgpt_session_id_from_headers`
    (:data:`_CHATGPT_SESSION_HEADERS`), but the value is kept up to
    :data:`MAX_INCOMING_SESSION_CAPTURE_CHARS` instead of being cut at the
    256-character affinity bound. The incoming-session-preservation validator
    must be able to refuse an over-long header (1-256 printable ASCII), never
    forward a cut id, so that it needs the original length.
    """
    if not headers:
        return None
    candidates: dict[str, str] = {}
    for raw_name, raw_value in headers.items():
        name = str(raw_name).strip().lower()
        if name not in _CHATGPT_SESSION_HEADERS or name in candidates:
            continue
        if not isinstance(raw_value, str):
            continue
        stripped = raw_value.strip()
        if not stripped:
            continue
        candidates[name] = stripped[:MAX_INCOMING_SESSION_CAPTURE_CHARS]
    for header_name in _CHATGPT_SESSION_HEADERS:
        if header_name in candidates:
            return candidates[header_name]
    return None


def commandcode_session_id_from_headers(
    headers: Mapping[str, str] | None,
) -> str | None:
    """Extract the inbound ``CommandCode-Session-Id`` header value, if any.

    A client that is itself Command Code sends its own session id under this
    name; MCC keeps a valid one on the outbound request (8.88.0). The value
    is bounded like the ChatGPT affinity capture and deliberately not trimmed
    to the provider's 256-character limit here: a longer value must stay
    visibly invalid so the caller replaces it instead of forwarding a cut id.
    """
    if not headers:
        return None
    for raw_name, raw_value in headers.items():
        if str(raw_name).strip().lower() != _COMMANDCODE_SESSION_HEADER:
            continue
        if not isinstance(raw_value, str):
            continue
        stripped = raw_value.strip()
        if stripped:
            return stripped[:MAX_MIRRORED_CHARS]
    return None


def fingerprint_from_headers(
    headers: Mapping[str, str] | None,
) -> ClientFingerprint:
    """Build the record from one request's raw inbound headers."""
    if not headers:
        return EMPTY_FINGERPRINT
    seen: dict[str, str] = {}
    session: str | None = None
    opencode_session: str | None = None
    for raw_name, raw_value in headers.items():
        name = str(raw_name).strip().lower()
        if not isinstance(raw_value, str) or not raw_value.strip():
            continue
        if name in _MIRRORED:
            seen[name] = raw_value.strip()[:MAX_MIRRORED_CHARS]
        elif session is None and name in _SESSION_HEADERS:
            session = raw_value.strip()[:MAX_MIRRORED_CHARS]
        elif opencode_session is None and name == _OPENCODE_SESSION_HEADER:
            opencode_session = raw_value.strip()[:MAX_MIRRORED_CHARS]
    harness = harness_from_headers(headers).harness
    if (
        not seen
        and session is None
        and opencode_session is None
        and harness == UNKNOWN_HARNESS
    ):
        return EMPTY_FINGERPRINT
    return ClientFingerprint(
        user_agent=seen.get("user-agent"),
        x_app=seen.get("x-app"),
        anthropic_version=seen.get("anthropic-version"),
        anthropic_beta=seen.get("anthropic-beta"),
        session_id=session,
        opencode_session=opencode_session,
        harness=harness,
    )


def install_fingerprint(headers: Mapping[str, str] | None) -> ClientFingerprint:
    """Record the inbound client's headers for the current request."""
    fingerprint = fingerprint_from_headers(headers)
    _CURRENT.set(fingerprint)
    _CHATGPT_SESSION.set(chatgpt_session_id_from_headers(headers))
    _COMMANDCODE_SESSION.set(commandcode_session_id_from_headers(headers))
    _INCOMING_SESSION.set(incoming_session_id_from_headers(headers))
    return fingerprint


def current_fingerprint() -> ClientFingerprint:
    """The inbound client in flight right now; empty outside a request."""
    return _CURRENT.get()


def current_chatgpt_session_id() -> str | None:
    """The inbound session id for ChatGPT OAuth cache affinity, or ``None``."""
    return _CHATGPT_SESSION.get()


def current_affinity_session_id() -> str | None:
    """The inbound root session id for per-conversation cache affinity, or ``None``."""
    return _CHATGPT_SESSION.get()


def current_commandcode_session_id() -> str | None:
    """The inbound ``CommandCode-Session-Id`` header value, or ``None``."""
    return _COMMANDCODE_SESSION.get()


def current_incoming_session_id() -> str | None:
    """The inbound session header value the incoming opt-in (8.91.0) validates.

    The first non-empty header in :data:`_CHATGPT_SESSION_HEADERS` order, kept
    up to :data:`MAX_INCOMING_SESSION_CAPTURE_CHARS` so an over-long id is
    refused instead of cut. ``None`` when the client sent none.
    """
    return _INCOMING_SESSION.get()


# ----------------------------------------------------------- harness id --
#
# Two signals, explicit wins.
#
# (a) ``x-mcc-harness``: a header MCC's own launchers put in the provider
#     document (or environment) they generate for a CLI that supports custom
#     request headers. It is the only signal that is not a guess.
# (b) The user-agent, matched against the table below.
#
# Neither is an authenticator -- both are headers, and anything can send them.
# ``harness`` is a diagnostic label on a request row, never an authorisation
# input, which is why an unverifiable claim is acceptable here and would not be
# in ``ua_entrypoint``.

#: The header our launchers set. Lowercase: header names are compared lowered.
HARNESS_HEADER = "x-mcc-harness"

#: Optional companion carrying the harness's own version string. MCC does not
#: emit it today -- it never probes a harness binary for its version, and a
#: version we do not have is worse than none -- but a launcher that learns one
#: can send it and the detail pane will show it.
HARNESS_VERSION_HEADER = "x-mcc-harness-version"

#: Values of :attr:`HarnessAttribution.source`.
HARNESS_SOURCE_HEADER = "header"
HARNESS_SOURCE_USER_AGENT = "user-agent"
HARNESS_SOURCE_NONE = "none"

#: Bound on a harness id or version taken from a header. Registry ids are far
#: shorter; anything longer is a client with no reason to be believed verbatim.
MAX_HARNESS_CHARS = 64

# Ids this module can emit that are NOT harness registry ids. They exist
# because the registry is "coding agents MCC can launch" and this column is
# "who sent this request" -- a curl one-liner is a real answer to the second
# question and can never be an entry in the first.
#
# ``claude_agent_sdk`` is the largest of them on a real log: the Claude Agent
# SDK identifies itself as ``claude-cli/<v> (external, sdk-py, agent-sdk/<v>)``
# and is a different program from the Claude Code CLI, so folding it into
# ``claude`` would hide the single busiest client on the box.
#
# Mirrored into ``config.constants`` because neither ``core`` nor ``config``
# may import the other; ``tests/contracts/test_import_boundaries.py`` pins both
# sets and label dicts equal in both directions.
NON_REGISTRY_HARNESS_IDS: frozenset[str] = frozenset(
    {
        "claude_agent_sdk",
        "anthropic_sdk",
        "openai_sdk",
        "google_sdk",
        "ai_sdk",
        "script",
        UNKNOWN_HARNESS,
    }
)

#: Display names for the ids above. Registry ids take their label from
#: ``config/harnesses.py`` instead; this is only the fallback set.
NON_REGISTRY_HARNESS_LABELS: dict[str, str] = {
    "claude_agent_sdk": "Claude Agent SDK",
    "anthropic_sdk": "Anthropic SDK",
    "openai_sdk": "OpenAI SDK",
    "google_sdk": "Google GenAI SDK",
    "ai_sdk": "Vercel AI SDK",
    "script": "Script or curl",
    UNKNOWN_HARNESS: "Unknown",
}

# User-agent table, in match order. Each entry is (pattern, harness id); the
# optional ``version`` group is what the detail pane shows beside the name.
#
# Every pattern below except the generic SDK and script ones was taken from a
# real row of the live request log or from the installed CLI's own bundle --
# guessing a user-agent produces a rule that matches nothing and is never
# noticed, because "no rows" and "wrong rule" look identical in a breakdown.
_HARNESS_UA_TABLE: tuple[tuple[re.Pattern[str], str], ...] = (
    # ``opencode2/<v>`` must precede ``opencode/<v>``: the OpenCode 2 binary's
    # own string starts with the OpenCode 1 prefix.
    (re.compile(r"^opencode2/(?P<version>\S+)"), "opencode2"),
    (re.compile(r"^opencode/(?P<version>\S+)"), "opencode"),
    (re.compile(r"^Charm-Crush/v?(?P<version>[^\s)]+)"), "crush"),
    (re.compile(r"^factory-cli/(?P<version>\S+)"), "droid"),
    (re.compile(r"^codex[_-](?:exec|cli|cli_rs|mcp)/(?P<version>\S+)"), "codex"),
    (re.compile(r"^codex/(?P<version>\S+)"), "codex"),
    (re.compile(r"^GeminiCLI(?:-[a-z]+)?/(?P<version>[0-9][^/\s]*)"), "gemini_cli"),
    (re.compile(r"^QwenCode/(?P<version>\S+)"), "qwen_code"),
    (re.compile(r"^[Kk]ilo[-_ ]?[Cc]ode/(?P<version>\S+)"), "kilo"),
    (re.compile(r"^[Cc]line/(?P<version>\S+)"), "cline_cli"),
    (re.compile(r"^commandcode/(?P<version>\S+)"), "commandcode_cli"),
    (re.compile(r"^[Kk]imi[-_]?[Cc]ode/(?P<version>\S+)"), "kimi_code"),
    (re.compile(r"^goose/(?P<version>\S+)"), "goose"),
    (re.compile(r"^[Aa]ider(?:-chat)?/(?P<version>\S+)"), "aider"),
    (re.compile(r"^[Aa]ntigravity/(?P<version>\S+)"), "antigravity"),
    (re.compile(r"^pi(?:-coding-agent)?/(?P<version>[0-9]\S*)"), "pi"),
    # Bare Vercel AI SDK: OpenCode's OpenAI-compatible path and several other
    # TypeScript agents share it, so it identifies a library, not an agent.
    (re.compile(r"^ai-sdk/"), "ai_sdk"),
    (
        re.compile(r"^(?:Async)?Anthropic[/ ](?:Python|JS|TypeScript|Node)"),
        "anthropic_sdk",
    ),
    (re.compile(r"^anthropic-sdk-"), "anthropic_sdk"),
    (re.compile(r"^OpenAI/(?:Python|NodeJS|JS)"), "openai_sdk"),
    (re.compile(r"^openai-python/"), "openai_sdk"),
    (re.compile(r"^(?:google-genai|google-api-|google-generativeai)"), "google_sdk"),
    (
        re.compile(
            r"^(?:curl|Wget|Python-urllib|python-requests|httpx|HTTPie"
            r"|PostmanRuntime|node-fetch|axios|undici|Go-http-client|okhttp)"
            r"[/ ]?(?P<version>[0-9]\S*)?"
        ),
        "script",
    ),
)

# The Claude Code family, checked before the table because two other agents
# borrow its user-agent verbatim (see ``CLAUDE_CLI_COLLISION`` below).
_CLAUDE_CLI_RE = re.compile(
    r"^claude-cli/(?P<version>[0-9A-Za-z.\-]+)(?:\s+\((?P<detail>[^)]*)\))?"
)
_AGENT_SDK_RE = re.compile(r"agent-sdk/(?P<version>[0-9A-Za-z.\-]+)")

#: Agents observed sending Claude Code's user-agent rather than their own.
#:
#: Qwen Code emits ``claude-cli/<its own version> (external, cli)`` on its
#: Anthropic path (``@qwen-code/qwen-code`` 0.15.11, ``cli.js``) and Pi does the
#: same (``@earendil-works/pi-ai``, ``anthropic-messages.js``). There is no
#: reliable way to tell them apart from the user-agent alone -- a version-range
#: rule would misfile the day Claude Code ships a 0.x or Qwen Code a 2.x -- so
#: fingerprinting answers ``claude`` for all three and the explicit
#: ``x-mcc-harness`` header is what separates them going forward.
CLAUDE_CLI_COLLISION: tuple[str, ...] = ("qwen_code", "pi")


@dataclass(frozen=True, slots=True)
class HarnessAttribution:
    """Which coding agent sent a request, and how confidently we know."""

    #: Registry harness id, or one of :data:`NON_REGISTRY_HARNESS_IDS`.
    harness: str = UNKNOWN_HARNESS
    #: The agent's own version, when it published one.
    version: str | None = None
    #: ``header`` (explicit and exact), ``user-agent`` (inferred), or ``none``.
    source: str = HARNESS_SOURCE_NONE

    @property
    def is_explicit(self) -> bool:
        """Whether a launcher stated this, rather than us inferring it."""
        return self.source == HARNESS_SOURCE_HEADER


UNKNOWN_ATTRIBUTION = HarnessAttribution()


def _clean_harness_value(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()[:MAX_HARNESS_CHARS]
    return text or None


def _harness_id_from_header(value: object) -> str | None:
    """Sanitise a claimed harness id to the shape an id may take."""
    text = _clean_harness_value(value)
    if text is None:
        return None
    slug = "".join(
        char if (char.isalnum() or char in "._-") else "_" for char in text.lower()
    )
    return slug or None


def classify_user_agent(user_agent: str | None) -> HarnessAttribution:
    """Classify one user-agent string into a harness id and version."""
    text = _clean_harness_value(user_agent)
    if text is None:
        return UNKNOWN_ATTRIBUTION
    claude = _CLAUDE_CLI_RE.match(text)
    if claude is not None:
        agent_sdk = _AGENT_SDK_RE.search(claude.group("detail") or "")
        if agent_sdk is not None:
            return HarnessAttribution(
                harness="claude_agent_sdk",
                version=agent_sdk.group("version"),
                source=HARNESS_SOURCE_USER_AGENT,
            )
        return HarnessAttribution(
            harness="claude",
            version=claude.group("version"),
            source=HARNESS_SOURCE_USER_AGENT,
        )
    for pattern, harness in _HARNESS_UA_TABLE:
        match = pattern.match(text)
        if match is None:
            continue
        return HarnessAttribution(
            harness=harness,
            version=match.groupdict().get("version"),
            source=HARNESS_SOURCE_USER_AGENT,
        )
    return UNKNOWN_ATTRIBUTION


def harness_from_headers(headers: Mapping[str, str] | None) -> HarnessAttribution:
    """Attribute one request to a harness. Explicit header beats user-agent.

    Accepts either a live request's raw headers or the allow-listed ``headers``
    dict already stored on a request row, which is what makes the historical
    backfill and the live path share one classifier instead of two.
    """
    if not headers:
        return UNKNOWN_ATTRIBUTION
    lowered = {
        str(name).strip().lower(): value
        for name, value in headers.items()
        if isinstance(name, str)
    }
    claimed = _harness_id_from_header(lowered.get(HARNESS_HEADER))
    if claimed is not None:
        return HarnessAttribution(
            harness=claimed,
            version=_clean_harness_value(lowered.get(HARNESS_VERSION_HEADER)),
            source=HARNESS_SOURCE_HEADER,
        )
    return classify_user_agent(lowered.get("user-agent"))


__all__ = [
    "CLAUDE_CLI_COLLISION",
    "EMPTY_FINGERPRINT",
    "HARNESS_HEADER",
    "HARNESS_SOURCE_HEADER",
    "HARNESS_SOURCE_NONE",
    "HARNESS_SOURCE_USER_AGENT",
    "HARNESS_VERSION_HEADER",
    "MAX_CHATGPT_SESSION_CHARS",
    "MAX_HARNESS_CHARS",
    "MAX_INCOMING_SESSION_CAPTURE_CHARS",
    "MAX_MIRRORED_CHARS",
    "NON_REGISTRY_HARNESS_IDS",
    "NON_REGISTRY_HARNESS_LABELS",
    "UNKNOWN_ATTRIBUTION",
    "UNKNOWN_HARNESS",
    "ClientFingerprint",
    "HarnessAttribution",
    "chatgpt_session_id_from_headers",
    "classify_user_agent",
    "commandcode_session_id_from_headers",
    "current_affinity_session_id",
    "current_chatgpt_session_id",
    "current_commandcode_session_id",
    "current_fingerprint",
    "fingerprint_from_headers",
    "harness_from_headers",
    "incoming_session_id_from_headers",
    "install_fingerprint",
]
