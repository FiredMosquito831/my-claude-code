"""What MCC tells Mistral's Vibe gateway about the client calling it.

The Vibe CLI (``mistralai/mistral-vibe``, Apache-2.0) is Mistral's own coding
agent. Every model call it makes carries three identifying things, read off its
source and a capture at ``v0634fdb8`` (tag ``v3.2.1``) during the 2026-12-03
investigation:

* ``User-Agent: mistral-client-python/Mistral-Vibe/<version>`` -- the SDK's
  ``mistral-client-python/`` prefix is what the client itself sends, and its
  SDK leaves any user-agent alone only when it already starts with it
  (``_hooks/custom_user_agent.py``);
* ``x-affinity: <uuid>`` -- the root session's id, sent on every completion and
  stable for the conversation;
* a body ``metadata`` block whose ``call_source`` is the literal
  ``"vibe_code"`` (``vibe/core/telemetry/types.py:121-125``) and whose
  ``host_kind`` is ``"local"``.

**What this module does not claim, and why that is deliberate.** The user's own
field test is the only evidence that Mistral's gateway routes on
``metadata.call_source``; the gateway is closed source and no live probe was
run before this shipped (the 2026-12-04 decisions block, decision 10). So the
module's help text and the docs say "assumed", and nothing here is described as
verified routing.

**Opt-in, and off by default.** ``off`` is the shipped default, so an install
that never touches the card sends every byte 8.84.1 sent, to both Mistral
credentials (decision 1). A declared identity that is switched off is not a
second code path: :attr:`client_identity` is handed to the same seam the
OpenCode profiles use, and its own ``enabled`` hook makes it produce nothing.

**The version is a real release, never an invented one** (decision 3). It is
the latest published ``mistral-vibe`` release from the package index, refreshed
at most once per 24 hours, cached in the config directory, read by one
background thread at a time, and never on a request's path: a request uses the
last answer (or the pinned fallback) and a stale answer is refreshed behind it.
An operator's ``MISTRAL_VIBE_CLIENT_VERSION`` always wins and costs no fetch.

**Two modes** (decision 2). ``vibe`` claims the client. ``mcc`` keeps the
request's functional shape -- the same ``x-affinity``, the same metadata
structure -- and says ``my-claude-code/<this version>`` and ``call_source:
"mcc"`` instead, so it makes no false statement about which program is
running. That is the OpenCode ``mcc`` mode's rule, applied to this host.
"""

import json
import platform
import re
import threading
import time
import uuid
from collections.abc import Mapping
from typing import Any

import httpx
from loguru import logger

from my_claude_code.config.atomic_json import write_json_document_atomically
from my_claude_code.config.constants import (
    MISTRAL_VIBE_CLIENT_IDENTITY_MODES,
    MISTRAL_VIBE_CLIENT_VERSION_FALLBACK,
    MISTRAL_VIBE_METADATA_POLICIES,
    MISTRAL_VIBE_METADATA_POLICY_DEFAULT,
)
from my_claude_code.config.paths import mistral_vibe_version_cache_path
from my_claude_code.config.settings import (
    configured_mistral_vibe_client_identity,
    configured_mistral_vibe_client_version,
    configured_mistral_vibe_metadata_policy,
)
from my_claude_code.core.client_fingerprint import (
    current_affinity_session_id,
    current_fingerprint,
)
from my_claude_code.core.version import package_version

from .client_identity import ClientIdentity, identity_headers_for_body

#: The package index's machine-readable record for the client this claims to be.
MISTRAL_VIBE_PYPI_URL = "https://pypi.org/pypi/mistral-vibe/json"

#: How long one answer from the index is trusted. A day, because the claim is a
#: release number that moves when its maintainer publishes, not on our clock.
MISTRAL_VIBE_VERSION_CACHE_TTL_SECONDS = 24 * 60 * 60.0

#: Bound on the index read. It runs on a background thread and never on a
#: request, so a slow index costs a thread and nothing a caller waits for.
MISTRAL_VIBE_VERSION_FETCH_TIMEOUT_SECONDS = 5.0

#: Where the version came from: the operator's pin, the package index, or the
#: release this build was written against.
VERSION_SOURCE_OPERATOR = "operator"
VERSION_SOURCE_INDEX = "index"
VERSION_SOURCE_PINNED = "pinned"

#: Which client the operator asked for.
MODE_OFF = "off"
MODE_VIBE = "vibe"
MODE_MCC = "mcc"

#: The three answers ``MISTRAL_VIBE_METADATA_POLICY`` accepts.
POLICY_MERGE = "merge"
POLICY_BLOCK = "block"
POLICY_REPLACE = "replace"

#: Mode values as they go on the wire in ``metadata.call_source``.
CALL_SOURCE_VIBE = "vibe_code"
CALL_SOURCE_MCC = "mcc"

#: The user-agent prefix the client's own SDK insists on, and the program name
#: it appends. Both are constants of the identified program, not choices.
MISTRAL_VIBE_CLIENT_UA_PREFIX = "mistral-client-python/Mistral-Vibe"

#: ``metadata.client_name`` the Rust CLI reports (``cli-rust/src/startup/mod.rs``).
VIBE_CLIENT_NAME = "vibe_rs"

#: The entrypoint the CLI handshake reports. MCC is a local proxy the CLI calls
#: through, so ``cli`` is the claim that belongs to the claimed client; the
#: truthful mode says ``programmatic``, which is what MCC actually is.
VIBE_AGENT_ENTRYPOINT = "cli"
MCC_AGENT_ENTRYPOINT = "programmatic"

#: ``call_type`` for a turn's first model call, which is every call MCC makes
#: on a client's behalf (``_completion_attribution.py:36-53``).
VIBE_CALL_TYPE = "main_call"

#: ``host_kind`` the client reports for a process it runs itself.
VIBE_HOST_KIND = "local"

AFFINITY_HEADER = "x-affinity"
USER_AGENT_HEADER = "User-Agent"

#: The shape ``metadata.version`` may carry. A release number, nothing else:
#: a value from the index is about to be written into a header, and a payload
#: that is not a version cannot be allowed to become one.
_VERSION_SHAPE = re.compile(r"[0-9][0-9A-Za-z.+-]{0,31}")

#: Namespace for the deterministic conversation ids this mints. A UUIDv5 of the
#: conversation is stable across retries, across processes and across restarts,
#: which is the whole property ``x-affinity`` is for; a random UUID per process
#: would change the host's cache pod every time MCC restarted.
_SESSION_NAMESPACE = uuid.UUID("6f1d3a2e-9c4b-5e8a-b7d1-0c2f4a6b8d10")

#: One process's answer from the index: ``(monotonic_when_read, version, source)``.
_VERSION_CACHE: tuple[float, str, str] | None = None
_VERSION_LOCK = threading.Lock()
#: Bumped by :func:`reset_vibe_identity_state`, so a fetch that lands after a
#: test (or a config reset) threw its state away cannot restore it.
_VERSION_GENERATION = 0
_REFRESH_THREAD: threading.Thread | None = None


def vibe_identity_mode() -> str:
    """Which identity the operator asked for, normalised.

    An unrecognised value answers ``off`` rather than raising: this is read on
    a request's path, and a typo in an environment file must never be able to
    turn a request into an error. The card offers the three values.
    """
    mode = configured_mistral_vibe_client_identity().strip().lower()
    return mode if mode in MISTRAL_VIBE_CLIENT_IDENTITY_MODES else MODE_OFF


def vibe_identity_enabled() -> bool:
    """Whether the operator wants ``mistral_vibe`` to present a client identity."""
    return vibe_identity_mode() != MODE_OFF


def vibe_metadata_policy() -> str:
    """What happens to a client's own body ``metadata``, normalised."""
    policy = configured_mistral_vibe_metadata_policy().strip().lower()
    return (
        policy
        if policy in MISTRAL_VIBE_METADATA_POLICIES
        else (MISTRAL_VIBE_METADATA_POLICY_DEFAULT)
    )


def vibe_session_id(conversation_key: str) -> str:
    """The conversation-stable, Vibe-shaped ``x-affinity`` value.

    A UUID, because that is what the client sends: its ``x-affinity`` is
    ``root_session_id or session_id``, and its session ids are UUIDs
    (``app_server/session.py:604-606``). Derived with UUIDv5 from the
    conversation key rather than minted randomly, so the same conversation
    sends the same id on every turn, on every retry, and after a restart.

    The key prefers the inbound client's *root* session id -- the same one
    ``MISTRAL_PROMPT_CACHE_AFFINITY`` derives its digest from, which Claude Code
    sends as ``x-claude-code-session-id`` -- so a subagent's turns share the
    parent conversation's id exactly as the client's own forks do. Without one
    the key is whatever the shared seam derived from the opening turns.
    """
    root = current_affinity_session_id()
    seed = root or conversation_key or "mcc:no-conversation"
    return str(uuid.uuid5(_SESSION_NAMESPACE, seed))


def _validated_version(value: object) -> str:
    """``value`` as a release number, or ``""`` when it is not one."""
    if not isinstance(value, str):
        return ""
    candidate = value.strip()
    if not candidate or _VERSION_SHAPE.fullmatch(candidate) is None:
        return ""
    return candidate


def _read_cached_version() -> tuple[str, float] | None:
    """The last answer written to the config directory, and when it was written."""
    path = mistral_vibe_version_cache_path()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    if not isinstance(payload, Mapping):
        return None
    version = _validated_version(payload.get("version"))
    fetched_at = payload.get("fetched_at")
    if not version or not isinstance(fetched_at, int | float):
        return None
    return version, float(fetched_at)


def _write_cached_version(version: str, *, now: float | None = None) -> None:
    """Persist one index answer. Silent on failure: a cache is not a contract."""
    fetched_at = time.time() if now is None else now
    try:
        write_json_document_atomically(
            mistral_vibe_version_cache_path(),
            {"version": version, "fetched_at": fetched_at},
        )
    except OSError as exc:
        logger.debug("MISTRAL_VIBE: version cache write failed silently: {}", exc)


def _fetch_latest_version() -> str:
    """Read the latest published release off the package index, or ``""``.

    The one function that touches the network. It runs on the background
    thread :func:`_schedule_version_refresh` starts, never on a request, and
    every failure -- offline, a refused connection, a 5xx, a body that is not
    the document we asked for -- answers ``""`` so the caller keeps the value
    it already had.
    """
    try:
        response = httpx.get(
            MISTRAL_VIBE_PYPI_URL,
            timeout=MISTRAL_VIBE_VERSION_FETCH_TIMEOUT_SECONDS,
            follow_redirects=True,
        )
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:
        logger.debug("MISTRAL_VIBE: package index read failed: {}", exc)
        return ""
    info = payload.get("info") if isinstance(payload, Mapping) else None
    version = _validated_version(
        info.get("version") if isinstance(info, Mapping) else None
    )
    return version


def _refresh_version_worker(generation: int) -> None:
    """One background read of the index, then one write, unless it is stale."""
    global _VERSION_CACHE
    version = _fetch_latest_version()
    if not version:
        return
    with _VERSION_LOCK:
        if generation != _VERSION_GENERATION:
            # State was reset while this read was in flight; its answer is no
            # longer wanted by anything.
            return
        _VERSION_CACHE = (time.monotonic(), version, VERSION_SOURCE_INDEX)
    _write_cached_version(version)
    logger.debug("MISTRAL_VIBE: claiming release {}", version)


def _schedule_version_refresh() -> None:
    """Start one index read in the background, or join the one in flight.

    The start happens inside the lock on purpose: released before it, two
    callers arriving in the same instant could both see no live thread and
    start one each, which is exactly the coalescing this exists to provide.
    Handing a thread its first slice is not something the worker's own lock
    waits on, so holding it here cannot block a request.
    """
    global _REFRESH_THREAD
    with _VERSION_LOCK:
        running = _REFRESH_THREAD
        if running is not None and running.is_alive():
            return
        thread = threading.Thread(
            target=_refresh_version_worker,
            args=(_VERSION_GENERATION,),
            name="mcc-mistral-vibe-version",
            daemon=True,
        )
        _REFRESH_THREAD = thread
        thread.start()


def vibe_client_version(*, now: float | None = None) -> tuple[str, str]:
    """The Vibe release to name, and where it came from.

    Returned as a pair so a log line can say *which* source answered: a pinned
    release is the operator's statement, an index answer is a real published
    one, and the fallback is the release this build was written against.

    Never blocks. A fresh answer (memory, then the config directory) is
    returned as it stands; a stale one is returned too and refreshed behind the
    request; with no answer at all the pinned fallback is returned and the
    refresh is started for the next turn. The operator's pin short-circuits
    every one of those.

    While the claim is not ``vibe`` this answers the pinned fallback and
    touches nothing -- no disk, no thread, no socket: the version is a fact
    about the client being claimed, and ``off`` claims nothing while ``mcc``
    claims this build. "No check runs unless the claim needs one" is therefore
    a property of this function rather than of every caller remembering it.
    """
    global _VERSION_CACHE
    if vibe_identity_mode() != MODE_VIBE:
        return MISTRAL_VIBE_CLIENT_VERSION_FALLBACK, VERSION_SOURCE_PINNED
    pinned = _validated_version(configured_mistral_vibe_client_version())
    if pinned:
        return pinned, VERSION_SOURCE_OPERATOR
    moment = time.monotonic() if now is None else now
    cached = _VERSION_CACHE
    if cached is not None and moment - cached[0] < (
        MISTRAL_VIBE_VERSION_CACHE_TTL_SECONDS
    ):
        return cached[1], cached[2]
    stored = _read_cached_version()
    if stored is not None:
        version, fetched_at = stored
        fresh = time.time() - fetched_at < MISTRAL_VIBE_VERSION_CACHE_TTL_SECONDS
        _VERSION_CACHE = (moment, version, VERSION_SOURCE_INDEX)
        if not fresh:
            _schedule_version_refresh()
        return version, VERSION_SOURCE_INDEX
    _VERSION_CACHE = (
        moment,
        MISTRAL_VIBE_CLIENT_VERSION_FALLBACK,
        VERSION_SOURCE_PINNED,
    )
    _schedule_version_refresh()
    return MISTRAL_VIBE_CLIENT_VERSION_FALLBACK, VERSION_SOURCE_PINNED


def reset_vibe_identity_state() -> None:
    """Forget the cached release and orphan any read in flight. Tests only.

    The generation bump is what stops a background read that was started by an
    earlier test from writing that test's answer into this one.
    """
    global _VERSION_CACHE, _REFRESH_THREAD, _VERSION_GENERATION
    with _VERSION_LOCK:
        _VERSION_GENERATION += 1
        _VERSION_CACHE = None
        _REFRESH_THREAD = None


def vibe_metadata_block(body: Mapping[str, Any]) -> dict[str, str]:
    """The attribution block the claimed client puts on every chat body.

    Built from the *same* declaration the headers come from, so
    ``metadata.session_id`` is provably the value ``x-affinity`` carries on the
    same request rather than a second id minted beside it.

    Every value is a string and an unknown is left out rather than sent as
    ``None``: the client's own holder drops ``None`` keys
    (``_completion_attribution.py:95-97``), and a key with no truthful value is
    a key this proxy does not send. ``os``/``arch``/``os_version`` are read off
    the machine MCC really runs on -- they are true statements either way.

    Two keys the client sometimes sends are deliberately absent.
    ``parent_session_id`` exists only for a forked session and MCC never forks
    one, so sending it would manufacture a relationship that does not exist
    (the objection ``core/client_fingerprint.py`` already records).
    ``terminal_emulator`` names the terminal the client was started in; this
    proxy is a server that no terminal owns, and a name invented for it would
    be the one host fact on this block nobody could check.
    """
    mode = vibe_identity_mode()
    claimed = mode == MODE_VIBE
    client_version = vibe_client_version()[0] if claimed else package_version()
    fingerprint = current_fingerprint()
    headers = identity_headers_for_body(
        MISTRAL_VIBE_CLIENT_IDENTITY,
        body,
        fingerprint.session_id,
        inbound_sessions=fingerprint.opencode_session_ids,
    )
    block: dict[str, str] = {
        "call_source": CALL_SOURCE_VIBE if claimed else CALL_SOURCE_MCC,
        "host_kind": VIBE_HOST_KIND,
        "version": client_version,
        "agent_entrypoint": (
            VIBE_AGENT_ENTRYPOINT if claimed else MCC_AGENT_ENTRYPOINT
        ),
        "agent_version": client_version,
        "client_name": VIBE_CLIENT_NAME if claimed else "mcc",
        "client_version": client_version,
        "session_id": headers.get(AFFINITY_HEADER, ""),
        "call_type": VIBE_CALL_TYPE,
        "message_id": str(uuid.uuid4()),
        "os": platform.system().strip().lower(),
        "arch": platform.machine().strip().lower(),
        "os_version": platform.version().strip(),
    }
    return {key: value for key, value in block.items() if value}


def client_metadata_block(extra_body: Mapping[str, Any] | None) -> dict[str, Any]:
    """A client's own ``extra_body.metadata``, when it sent a mapping."""
    if not isinstance(extra_body, Mapping):
        return {}
    metadata = extra_body.get("metadata")
    if not isinstance(metadata, Mapping):
        return {}
    return {str(key): value for key, value in metadata.items()}


def apply_vibe_client_metadata(body: dict[str, Any]) -> None:
    """Attach the claimed attribution block to a Chat Completions body.

    The block travels inside ``extra_body`` because that is the only place the
    OpenAI SDK lets an unmodelled field through: it merges ``extra_body`` into
    the top level of the JSON it sends, so the host receives ``metadata`` where
    the claimed client puts it. Nothing else in ``extra_body`` is touched.

    ``MISTRAL_VIBE_METADATA_POLICY`` decides what happens to a client's own
    ``metadata`` (decision 7):

    * ``merge`` -- the default -- keeps the client's keys and lets the claim win
      on a conflict, so a client cannot erase ``call_source`` and drop the
      request back onto the raw API allowance mid-conversation;
    * ``block`` -- the client's block is dropped and only the claim is sent;
    * ``replace`` -- the client's block, when it sent one, is sent alone.

    Off, this function returns before reading anything, so the body is the body
    every release before 8.85.0 built, byte for byte.
    """
    if not vibe_identity_enabled():
        return
    existing = body.get("extra_body")
    extra: dict[str, Any] = dict(existing) if isinstance(existing, Mapping) else {}
    client = client_metadata_block(extra)
    claimed = vibe_metadata_block(body)
    policy = vibe_metadata_policy()
    if policy == POLICY_BLOCK:
        merged: dict[str, Any] = dict(claimed)
    elif policy == POLICY_REPLACE and client:
        merged = dict(client)
    else:
        merged = {**client, **claimed}
    extra["metadata"] = merged
    body["extra_body"] = extra


def vibe_constant_headers() -> dict[str, str]:
    """The half of the set that does not change between requests.

    ``vibe`` names the client and the release it is currently on; ``mcc``
    names this proxy and this build. Empty while the identity is off -- the
    seam asks :func:`vibe_identity_enabled` first, and this repeats it so the
    function is safe to call from anywhere.
    """
    if not vibe_identity_enabled():
        return {}
    if vibe_identity_mode() == MODE_MCC:
        return {USER_AGENT_HEADER: f"my-claude-code/{package_version()}"}
    version, _source = vibe_client_version()
    return {USER_AGENT_HEADER: f"{MISTRAL_VIBE_CLIENT_UA_PREFIX}/{version}"}


#: The declaration ``mistral_vibe``'s profile carries. One instance, so the
#: chat door cannot build two disagreeing halves of it.
#:
#: ``x-affinity`` is the only per-conversation header the client sends on this
#: host, and it is sent in both modes whenever the identity is on -- exactly
#: what the client does -- independently of ``MISTRAL_PROMPT_CACHE_AFFINITY``,
#: which goes on owning ``prompt_cache_key`` alone (decisions 4 and 5).
MISTRAL_VIBE_CLIENT_IDENTITY = ClientIdentity(
    order=(USER_AGENT_HEADER, AFFINITY_HEADER),
    constant=vibe_constant_headers,
    session_header=AFFINITY_HEADER,
    session_factory=vibe_session_id,
    body_claim=apply_vibe_client_metadata,
    enabled=vibe_identity_enabled,
)


__all__ = [
    "AFFINITY_HEADER",
    "CALL_SOURCE_MCC",
    "CALL_SOURCE_VIBE",
    "MCC_AGENT_ENTRYPOINT",
    "MISTRAL_VIBE_CLIENT_IDENTITY",
    "MISTRAL_VIBE_CLIENT_UA_PREFIX",
    "MISTRAL_VIBE_PYPI_URL",
    "MISTRAL_VIBE_VERSION_CACHE_TTL_SECONDS",
    "MISTRAL_VIBE_VERSION_FETCH_TIMEOUT_SECONDS",
    "MODE_MCC",
    "MODE_OFF",
    "MODE_VIBE",
    "POLICY_BLOCK",
    "POLICY_MERGE",
    "POLICY_REPLACE",
    "USER_AGENT_HEADER",
    "VERSION_SOURCE_INDEX",
    "VERSION_SOURCE_OPERATOR",
    "VERSION_SOURCE_PINNED",
    "VIBE_AGENT_ENTRYPOINT",
    "VIBE_CALL_TYPE",
    "VIBE_CLIENT_NAME",
    "VIBE_HOST_KIND",
    "apply_vibe_client_metadata",
    "client_metadata_block",
    "reset_vibe_identity_state",
    "vibe_client_version",
    "vibe_constant_headers",
    "vibe_identity_enabled",
    "vibe_identity_mode",
    "vibe_metadata_block",
    "vibe_metadata_policy",
    "vibe_session_id",
]
