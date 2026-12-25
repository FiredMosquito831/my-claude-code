"""Direct ChatGPT/Codex OAuth provider using the Responses API."""

import asyncio
import json
import platform
import sys
import uuid
from collections.abc import AsyncIterator, Callable, Iterable, Mapping
from compression import zstd
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from loguru import logger

from my_claude_code.application.errors import ApplicationUnavailableError
from my_claude_code.application.model_metadata import (
    ModelListingEvidence,
    ModelListingProvenance,
    ModelReasoningCapability,
    ProviderModelDeclaration,
    ProviderModelInfo,
    ResolvedResponseSurface,
    ResponseSurface,
    ResponseSurfaceSource,
)
from my_claude_code.config.constants import HTTP_CONNECT_TIMEOUT_DEFAULT
from my_claude_code.config.settings import (
    configured_chatgpt_oauth_session_affinity,
    configured_responses_carrier_replay,
    configured_responses_plaintext_replay,
)
from my_claude_code.core.anthropic.conversion import empty_system_messages_marker
from my_claude_code.core.anthropic.models import MessagesRequest
from my_claude_code.core.anthropic.streaming import AnthropicStreamLedger
from my_claude_code.core.anthropic.structured_output import (
    apply_responses_structured_output_fallback,
    effective_structured_output_spec,
)
from my_claude_code.core.credential_refresh_scope import (
    claimed_scope,
    refresh_exit,
    stream_purpose,
)
from my_claude_code.core.diagnostics import (
    exception_cause_types,
    redacted_exception_traceback,
)
from my_claude_code.core.failures import ExecutionFailure
from my_claude_code.core.generation_rate import GenerationClock
from my_claude_code.core.openai_responses import (
    CARRIER_PROTOCOL_RESPONSES,
    ReplayOrigin,
    connection_id,
    normalise_endpoint,
)
from my_claude_code.core.reasoning import (
    DEFAULT_REASONING_POLICY,
    EFFORT_BY_VALUE,
    ReasoningAdaptationKind,
    ReasoningControl,
    ReasoningDialect,
    ReasoningEffort,
    ReasoningPolicy,
    effort_intersection,
    narrow_dialect_by_rejections,
    nearest_effort,
    top_stated_effort,
)
from my_claude_code.core.request_log import observed_served_models
from my_claude_code.core.trace import close_stream_input, trace_event
from my_claude_code.core.upstream_ladder import note_recovery_rung, note_response_head
from my_claude_code.core.version import package_version
from my_claude_code.core.wire_capture import (
    record_reasoning_adaptation,
    record_response_shape,
    record_wire_request,
    start_response_shape,
)
from my_claude_code.providers.base import BaseProvider, ProviderConfig
from my_claude_code.providers.failure_policy import classify_provider_failure
from my_claude_code.providers.http import error_response_headers, read_error_body
from my_claude_code.providers.model_listing import published_row_text
from my_claude_code.providers.oauth_names import account_name
from my_claude_code.providers.openai_responses import (
    ToolSchemaDialect,
    alias_responses_body_tool_names,
    history_carrier_marker,
    history_plaintext_marker,
    history_thinking_marker,
    note_carrier_shape,
    note_responses_generation_delta,
    responses_tool_name_codec,
)
from my_claude_code.providers.proxy_keepalive import leg_pool_kwargs
from my_claude_code.providers.rate_limit import ProviderRateLimiter
from my_claude_code.providers.raw_upstream import (
    DOOR_CHATGPT_OAUTH,
    DOOR_REFUSAL,
    capture_enabled,
    emit,
    refusal_line,
)
from my_claude_code.providers.recovery import (
    RUNG_STRUCTURED_OUTPUT,
    RUNG_TOOL_NAME_LENGTH,
    RUNG_TOOL_SCHEMA,
    RUNG_TOOLS_COUNT,
    ProviderRecovery,
    ReasoningStripRecovery,
    RecoveryLadder,
    RecoveryRung,
    SchemaKeywordRefusal,
    ToolSchemaRefusalRecovery,
    ToolsCountRefusalRecovery,
    apply_learned_tool_schema_refusals,
    apply_tools_max_count,
    classify_structured_output_refusal,
    complaint_evidence_snippet,
    complaint_refuses_a_replayed_reasoning_item,
    effective_tools_max_count,
    input_carries_reasoning_items,
    is_bad_request,
    learned_fact_store,
    merge_tool_schema_markers,
    merge_tools_trimmed_markers,
    refusal_from_detail,
    refuses_tool_name_length_unstated,
    stated_tool_name_max_length,
    tool_schema_recovery,
    tools_count_recovery,
    upstream_complaint,
)
from my_claude_code.providers.runtime.models_dev import (
    model_reasoning_capability_from_models_dev,
)
from my_claude_code.providers.runtime.served_models import resolve_served_models
from my_claude_code.providers.socks_deadline import bound_socks_handshake

from .affinity import (
    derive_conversation_affinity,
    get_chatgpt_turn_state_cache,
    new_client_request_id,
    turn_state_cache_key,
)
from .codex_catalogue import (
    CodexCatalogue,
    CodexCatalogueEntry,
    catalogue_evidence,
    codex_live_account_key,
    get_cached_live_codex_snapshot,
    invalidate_live_codex_snapshot,
    is_live_snapshot_fresh,
    listing_vetoes,
    load_codex_catalogue,
    load_codex_models_cache,
    parse_codex_catalogue,
    resolve_codex_client_version,
    store_live_codex_snapshot,
    touch_live_codex_snapshot,
    validate_codex_models_document,
)
from .conversion import (
    CHATGPT_OAUTH_TOOL_SCHEMA_DIALECT,
    build_chatgpt_oauth_request_body,
)
from .credentials import (
    CODEX_OAUTH_ORIGINATOR,
    ChatGPTOAuthCredentials,
    ChatGPTOAuthError,
    chatgpt_s1_discovery_accounts,
    force_refresh_managed_chatgpt_oauth_credentials,
    load_chatgpt_oauth_credentials,
    stored_chatgpt_plan_type,
)
from .response_headers import OBSERVER as RESPONSE_HEADER_OBSERVER
from .streaming import (
    ChatGPTOAuthStreamConverter,
    iter_chatgpt_oauth_sse_events,
    note_responses_event_shape,
)

CHATGPT_OAUTH_DEFAULT_BASE = "https://chatgpt.com/backend-api"
#: Both ids this same provider is registered under. ``provider_catalog.py``
#: gives ``openai`` the *same* credential env and the same factory entry
#: (``runtime/factory.py`` maps both to ``_create_chatgpt_oauth``), so one
#: subscription can be routed as either and the request log records whichever
#: id the route named. The observed rung has to look under both or it would
#: lose half its evidence depending on how the operator spelled the route.
#: The catalogue id the durable learned-facts store keys on. The alias below
#: is the second id the same backend is reachable under; both share one
#: backend opinion, so both share one set of facts.
CHATGPT_OAUTH_PROVIDER_ID = "chatgpt_oauth"
CHATGPT_OAUTH_PROVIDER_IDS: tuple[str, ...] = (CHATGPT_OAUTH_PROVIDER_ID, "openai")

#: Conditional ``Content-Encoding: zstd`` request compression (8.42.0, Q1=Option A).
#: Normal bodies under 768 KiB remain uncompressed UTF-8 JSON with identical headers;
#: payloads >= 768 KiB (or rejected with HTTP 413) compress with stdlib zstd level 3.
CHATGPT_OAUTH_ZSTD_THRESHOLD_BYTES = 786_432
CHATGPT_OAUTH_ZSTD_LEVEL = 3


def _encode_request_payload(
    body: Mapping[str, Any],
    headers: Mapping[str, str],
    *,
    force_zstd: bool = False,
) -> tuple[bytes, dict[str, str], bool]:
    """Serialize ``body`` to compact UTF-8 JSON, compressing with zstd only when needed."""
    raw_bytes = json.dumps(
        body, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    compress = force_zstd or len(raw_bytes) >= CHATGPT_OAUTH_ZSTD_THRESHOLD_BYTES
    if compress:
        payload = zstd.compress(raw_bytes, level=CHATGPT_OAUTH_ZSTD_LEVEL)
        wire_headers = dict(headers)
        wire_headers["Content-Encoding"] = "zstd"
        return payload, wire_headers, True
    return raw_bytes, dict(headers), False


def _explicit_ultra_requested(
    request: MessagesRequest, reasoning: ReasoningPolicy
) -> bool:
    """Return True when the caller explicitly requested ``effort == 'ultra'``."""
    if reasoning.control is ReasoningControl.OFF or reasoning.effort is not None:
        return False
    candidates: list[object] = []
    if isinstance(request.responses_envelope, Mapping):
        env_reasoning = request.responses_envelope.get("reasoning")
        if isinstance(env_reasoning, Mapping):
            candidates.append(env_reasoning.get("effort"))
    if isinstance(request.output_config, Mapping):
        candidates.append(request.output_config.get("effort"))
    return any(
        isinstance(raw, str) and raw.strip().lower() == "ultra" for raw in candidates
    )


@dataclass(frozen=True, slots=True)
class ToolNameLengthRecovery:
    """The tool-name rung on this backend's own ladder (7.59.0).

    This backend declares no tool-name ceiling -- it accepted 76-character
    names (300 of 300, 7.18.1) -- and it *states* one when it refuses: 42
    logged 400s on 2026-08-23 read "Invalid 'input[62].name': string too long.
    Expected a string with maximum length 128, but got a string with length
    252". So the number comes from the host's own words
    (:func:`stated_tool_name_max_length`), never from a default: a refusal
    that states no number is raised exactly as it was, and says so in the
    log. The rewrite is the 7.23.0 one -- the Responses codec under the stated
    ceiling, over the request's names, applied to the tools, a forced
    ``tool_choice`` and every replayed ``function_call`` -- imported, not
    copied.

    Built per request because the codec is the request's. ``applied_limit``
    is the ceiling this body was already aliased under (a learned one): the
    rung then stands aside, because re-aliasing an alias would leave the
    stream decoding the wrong name.
    """

    request: MessagesRequest
    applied_limit: int | None
    log_tag: str
    kind: str = RUNG_TOOL_NAME_LENGTH

    def rung(self) -> RecoveryRung:
        return RecoveryRung(kind=self.kind, apply=self)

    def __call__(
        self, error: Exception, body: dict[str, Any]
    ) -> tuple[dict[str, Any], str | None] | None:
        stated = stated_tool_name_max_length(error)
        if stated is None:
            if refuses_tool_name_length_unstated(error):
                logger.warning(
                    "{}: the host refused a tool name as too long without stating "
                    "a limit -- no limit is guessed; the refusal stands ({})",
                    self.log_tag,
                    complaint_evidence_snippet(upstream_complaint(error)),
                )
            return None
        if self.applied_limit is not None:
            logger.warning(
                "{}: the host states tool names must be at most {} characters, "
                "but this body is already aliased under the learned {} -- not "
                "retried; Forget that fact on the Models page to re-learn it",
                self.log_tag,
                stated,
                self.applied_limit,
            )
            return None
        codec = responses_tool_name_codec(self.request, stated)
        retry = (
            alias_responses_body_tool_names(body, codec) if codec is not None else None
        )
        if retry is None:
            return None
        logger.warning(
            "{}: host states tool names must be at most {} characters -- "
            "retrying once ({})",
            self.log_tag,
            stated,
            complaint_evidence_snippet(upstream_complaint(error)),
        )
        return retry, None


#: Last resort, and nothing else: the 10 models Codex 0.172.0 publishes with
#: ``visibility: "list"``. It exists only so a brand-new offline install with
#: no live Codex API access, no ``models_cache.json``, no Codex CLI/Desktop, and
#: no request log still draws a picker, and it is labelled ``seed`` on the
#: Models page precisely because nobody stands behind it.
CHATGPT_OAUTH_SEED_MODELS: tuple[str, ...] = (
    "gpt-6.2-sol",
    "gpt-6.2-astra",
    "gpt-6.1-terra",
    "gpt-6.1-sol",
    "gpt-6-astra",
    "gpt-6-sol",
    "gpt-6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-5.6-luna",
)

#: In-flight S1 ``GET /codex/models`` fetches keyed by
#: ``(id(loop), base_url, account_key, client_version)`` so concurrent
#: ``chatgpt_oauth`` and ``openai`` discovery tasks coalesce onto one HTTP call.
_INFLIGHT_LIVE_FETCHES: dict[
    tuple[int, str, str, str], asyncio.Task[CodexCatalogue | None]
] = {}

#: What the backend says when it does not have a model, in its own words.
#: Matched case-insensitively against the error body beside a 404.
MODEL_DENIAL_MARKERS: tuple[str, ...] = (
    "model_not_found",
    "unsupported_model",
    "does not exist",
)


class WithheldModelIds:
    """Model ids this process has watched the backend refuse, by name.

    Still the weakest possible form of a negative:

    * **withheld from listings only**. It never benches a credential, never
      marks a model unsupported, and never removes a ref the operator
      configured: exactly the hide-only contract this project's visibility
      globs already have. A route that names a withheld id still resolves and
      still serves.
    * **expires in hours, not days.** Before 6.52.0 it was per process, and a
      restart was what made a 404-that-was-really-an-outage recoverable. It is
      persisted now, so the restart is replaced by a 72-hour TTL
      (``recovery.facts.WITHHELD_FACT_TTL_SECONDS``): long enough that a
      restart storm does not re-pay one wasted request per model, short enough
      that a model OpenAI launches is never a permanent hole in the catalogue.

    It replaces a hand-written blocklist whose two entries happened to be
    right for a reason the code never recorded.
    """

    __slots__ = ("_ids", "sink")

    def __init__(self) -> None:
        self._ids: set[str] = set()
        #: Called with one model id the first time it is withheld, so the
        #: durable store learns it. ``None`` keeps the old per-process shape.
        self.sink: Callable[[str], None] | None = None

    def load(self, model_ids: Iterable[str]) -> None:
        """Adopt the ids the store loaded, without writing them back."""
        self._ids.update(
            model_id for model_id in model_ids if model_id and model_id.strip()
        )

    def remember(self, model_id: str) -> bool:
        """Record one refusal; ``True`` the first time this id is seen."""
        if not model_id.strip() or model_id in self._ids:
            return False
        self._ids.add(model_id)
        if self.sink is not None:
            self.sink(model_id)
        return True

    def __contains__(self, model_id: object) -> bool:
        return model_id in self._ids

    def snapshot(self) -> frozenset[str]:
        return frozenset(self._ids)

    def clear(self) -> None:
        self._ids.clear()


#: Process-wide, because a provider instance is rebuilt on every config apply
#: while the backend's opinion of a model id is not.
WITHHELD_MODEL_IDS = WithheldModelIds()


def is_model_denial(status_code: int, error_text: str) -> bool:
    """Whether one upstream refusal was about the *model*, not the request.

    A 404 on this endpoint can only be about the model: the path is fixed and
    every other 4xx names a field. The three markers cover the wording seen in
    OpenAI's Responses errors elsewhere; a 400 that merely mentions one is
    accepted too, because the status a gateway chooses for an unknown model is
    not consistent and the body is the part that actually says so.
    """
    haystack = error_text.lower()
    if status_code == 404:
        return True
    return status_code == 400 and any(
        marker in haystack for marker in MODEL_DENIAL_MARKERS
    )


def _user_agent() -> str:
    """Return the Codex OAuth client identity used by the upstream provider."""
    return (
        f"{CODEX_OAUTH_ORIGINATOR}/{package_version()} "
        f"({platform.system()} {platform.release()}; {platform.machine()})"
    )


def _active_offline_codex_catalogue() -> CodexCatalogue | None:
    """Return S2a ``models_cache.json`` if present, else S2b CLI/Desktop."""
    return load_codex_models_cache() or load_codex_catalogue()


def _provider_model_info_from_codex_entry(
    model_id: str,
    evidence: ModelListingEvidence,
    entry: CodexCatalogueEntry | None,
) -> ProviderModelInfo:
    """Build Option A ``ProviderModelInfo`` from a Codex entry, or bare listing."""
    if entry is None or entry.raw is None:
        return ProviderModelInfo(model_id=model_id, listing=evidence)

    raw = entry.raw
    context_length: int | None = None
    for key in ("max_context_window", "context_window"):
        candidate = raw.get(key)
        if (
            isinstance(candidate, int)
            and not isinstance(candidate, bool)
            and candidate > 0
        ):
            context_length = candidate
            break

    supports_vision: bool | None = None
    modalities = raw.get("input_modalities")
    if isinstance(modalities, list):
        normalized = [
            item.strip().lower()
            for item in modalities
            if isinstance(item, str) and item.strip()
        ]
        if normalized:
            supports_vision = any(
                modality == "image" or modality.startswith("image/")
                for modality in normalized
            )

    reasoning_capability: ModelReasoningCapability | None = None
    supports_thinking: bool | None = None
    levels = raw.get("supported_reasoning_levels")
    if isinstance(levels, list):
        efforts: set[ReasoningEffort] = set()
        for level in levels:
            if not isinstance(level, Mapping):
                continue
            raw_effort = level.get("effort")
            if not isinstance(raw_effort, str):
                continue
            word = raw_effort.strip().lower()
            if word == "ultra":
                word = ReasoningEffort.MAX.value
            mapped = EFFORT_BY_VALUE.get(word)
            if mapped is not None:
                efforts.add(mapped)
        if efforts:
            reasoning_capability = ModelReasoningCapability(
                can_reason=True,
                supports_effort_control=True,
                supports_toggle_control=False,
                supports_budget_control=False,
                supported_efforts=frozenset(efforts),
            )
            supports_thinking = True

    raw_description = raw.get("description")
    description = (
        raw_description.strip()
        if isinstance(raw_description, str) and raw_description.strip()
        else None
    )
    declared = ProviderModelDeclaration(
        context_length=context_length,
        reasoning=supports_thinking,
        vision=supports_vision,
        description=description,
    )
    return ProviderModelInfo(
        model_id=model_id,
        supports_thinking=supports_thinking,
        supports_vision=supports_vision,
        context_length=context_length,
        reasoning_capability=reasoning_capability,
        declared=declared,
        listing=evidence,
        published_row=published_row_text(raw),
    )


def vendor_client_evidence(
    *, catalogue: CodexCatalogue | None = None
) -> dict[str, ModelListingEvidence]:
    """Rung S2 -- ``$CODEX_HOME/models_cache.json`` (S2a) or bundled Codex CLI/Desktop (S2b).

    The plan is decoded from the stored ID token locally; no network call and
    no token refresh happen here or anywhere below. An unknown plan applies no
    plan filter at all, because unknown is not excluded.
    """
    active = catalogue if catalogue is not None else _active_offline_codex_catalogue()
    if active is None:
        return {}
    detail_prefix = (
        f"Codex cache {active.version}".strip()
        if Path(active.source_path).name == "models_cache.json"
        else None
    )
    return catalogue_evidence(
        active,
        plan_type=stored_chatgpt_plan_type(),
        detail_prefix=detail_prefix,
    )


def observed_evidence(
    *, catalogue: CodexCatalogue | None = None
) -> dict[str, ModelListingEvidence]:
    """Rung S3 -- ids this credential has already been served successfully.

    The one rung that is proof rather than a document, and the reason S1/S2 and
    S3 union instead of one shadowing the other: a catalogue can be stale
    about a model the user is using right now.

    **It is proof with a date on it, though, and the date decides.** A logged
    success outranks the vendor own ``retirement_at`` only when it was logged
    *after* it -- otherwise the observation is the older of two contradicting
    facts and loses. ``gpt-5.4`` is the case that forced this: 145 successes,
    every one of them dated 2026-08-04, against a retirement dated
    2026-08-31. "I used this last month" is not evidence that it works today.

    ``visibility: hide`` is not overturnable at all: no local evidence turns a
    model the vendor declines to offer into one it offers. Both of those are
    :func:`listing_vetoes`, and both are *listing* decisions -- an id dropped
    here stays routable and keeps serving when a route names it.
    """
    successes: dict[str, int] = {}
    last_seen: dict[str, str] = {}
    for provider_id in CHATGPT_OAUTH_PROVIDER_IDS:
        for observation in observed_served_models(provider_id):
            successes[observation.model_id] = (
                successes.get(observation.model_id, 0) + observation.successes
            )
            if observation.last_ts_iso > last_seen.get(observation.model_id, ""):
                last_seen[observation.model_id] = observation.last_ts_iso
    active = catalogue if catalogue is not None else _active_offline_codex_catalogue()
    vetoes = {} if active is None else listing_vetoes(active)
    evidence: dict[str, ModelListingEvidence] = {}
    for model_id, count in sorted(successes.items()):
        seen_at = last_seen.get(model_id, "")
        veto = vetoes.get(model_id)
        if veto is not None and not veto.overturned_by(seen_at):
            logger.info(
                "CHATGPT_OAUTH: not listing {} -- the vendor catalogue marks it"
                " {}{}, and the newest success is {}. It stays routable.",
                model_id,
                veto.reason,
                f" at {veto.retirement_at}" if veto.retirement_at else "",
                seen_at or "undated",
            )
            continue
        detail = f"served {count}x, last {seen_at}" if seen_at else f"served {count}x"
        if veto is not None:
            # Worth saying on the page: this row is the safety property doing
            # its job, not the vendor rung being ignored.
            detail = (
                f"{detail} -- newer than the vendor retirement {veto.retirement_at}"
            )
        evidence[model_id] = ModelListingEvidence(
            provenance=ModelListingProvenance.OBSERVED, detail=detail
        )
    return evidence


def seed_evidence() -> dict[str, ModelListingEvidence]:
    """Rung S5 -- the literal list, reached only when nothing else answered."""
    return {
        model_id: ModelListingEvidence(
            provenance=ModelListingProvenance.SEED,
            detail="offline seed list; no source on this machine confirmed it",
        )
        for model_id in CHATGPT_OAUTH_SEED_MODELS
    }


def chatgpt_oauth_served_models(
    *,
    gateway_evidence: Mapping[str, ModelListingEvidence] | None = None,
    active_catalogue: CodexCatalogue | None = None,
) -> dict[str, ModelListingEvidence]:
    """Resolve this provider's model ids across S1 live -> S2a/S2b -> S3 -> S5.

    When S1 live ``/codex/models`` answered (``gateway_evidence`` non-empty),
    S2a/S2b is strictly suppressed so a stale local binary cannot ghost retired
    models (e.g. ``gpt-5.5``) back into the listing, and S3's vetoes read the
    active S1 catalogue instead of disk.

    **No models.dev existence rung:** ``chatgpt_oauth -> openai`` still fills
    pricing and output-limit gaps, never membership.
    """
    if gateway_evidence:
        gateway_copy = dict(gateway_evidence)
        resolved = resolve_served_models(
            gateway=lambda: gateway_copy,
            vendor_client=dict,
            observed=lambda: observed_evidence(catalogue=active_catalogue),
            seed=seed_evidence,
            log_tag="CHATGPT_OAUTH",
        )
    else:
        resolved = resolve_served_models(
            vendor_client=vendor_client_evidence,
            observed=observed_evidence,
            seed=seed_evidence,
            log_tag="CHATGPT_OAUTH",
        )
    return {
        model_id: evidence
        for model_id, evidence in resolved.items()
        if model_id not in WITHHELD_MODEL_IDS
    }


def _build_headers(
    credentials: Any,
    session_id: str,
    *,
    thread_id: str | None = None,
    client_request_id: str | None = None,
    turn_state: str | None = None,
) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {credentials.access_token}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "OpenAI-Beta": "responses=experimental",
        "originator": CODEX_OAUTH_ORIGINATOR,
        "User-Agent": _user_agent(),
        "session-id": session_id,
    }
    if thread_id is not None:
        headers["thread-id"] = thread_id
    if client_request_id is not None:
        headers["x-client-request-id"] = client_request_id
    if turn_state is not None:
        headers["x-codex-turn-state"] = turn_state
    if credentials.account_id:
        headers["ChatGPT-Account-ID"] = credentials.account_id
    return headers


CHATGPT_OAUTH_REASONING_DIALECT = ReasoningDialect(
    effort_values=frozenset(ReasoningEffort),
    toggle=True,
    off=False,
    effort_field="reasoning.effort",
    toggle_field="reasoning.effort",
)
"""The Responses endpoint takes ``reasoning.effort`` and nothing else.

``off=False`` on purpose: an explicit OFF omits the whole ``reasoning``
block rather than spelling a disable, so the endpoint has no OFF at
all. It also has no bare ON -- a policy naming no effort falls back to
the endpoint's long-standing ``medium`` -- so the toggle channel is
real and its on-value is a default rung.

``effort_values=frozenset(ReasoningEffort)`` is the whole ladder, and
since 6.68.1 the encoder honours it: OpenAI's own client spells
``none|minimal|low|medium|high|xhigh|max|ultra|persistent``, so every
rung MCC has is host vocabulary here. Re-read 2026-09-14 out of the
installed ``@openai/codex`` **0.154.0** binary's strings -- the same
nine words the 0.153.4 note claimed, now confirmed against what is on
this machine rather than against a version number.

The two words above ``max`` are not MCC rungs and never become them
(decision Q7): ``max`` is what a client asks for, and which word that
is on the wire is answered per model in
``providers/openai_chat/learned_dialect``. Narrowing is the *model's*
job -- ``supported_efforts`` from the ladder, clamped and recorded by
``adapt_reasoning_policy`` -- never the encoder's.
"""


#: The one surface this provider speaks, in the vocabulary the rest of the
#: stack uses (``core/export.py:1115-1118`` renders it as "Wire surface").
#:
#: There is no per-model resolution here, and there is nothing to resolve: the
#: Codex backend serves exactly one endpoint, ``POST <base>/codex/responses``,
#: for every model. So the *source* is ``DEFAULT`` -- "nothing said anything,
#: so the family's long-standing surface stands" -- and not ``REGISTRY``,
#: which would claim a published fact that was never consulted.
#:
#: Built through :class:`ResolvedResponseSurface` rather than hand-written as
#: a string so that it cannot drift out of the vocabulary ``openai_chat``
#: records on the same field.
WIRE_SURFACE = ResolvedResponseSurface(
    ResponseSurface.RESPONSES,
    ResponseSurfaceSource.DEFAULT,
    "the Codex backend serves one endpoint",
).label


@dataclass(frozen=True, slots=True)
class _StreamPrologue:
    """What the worker-built prologue hands back to ``stream_response`` (F-ST-6)."""

    credentials: ChatGPTOAuthCredentials
    body: dict[str, Any]
    declared_marker: dict[str, str]
    name_limit: int | None
    origin: ReplayOrigin | None
    affinity_enabled: bool
    session_id: str
    thread_id: str | None


class ChatGPTOAuthProvider(BaseProvider):
    """ChatGPT/Codex OAuth provider using the Responses API."""

    def reasoning_dialect(self, model_id: str) -> ReasoningDialect:
        """See :data:`CHATGPT_OAUTH_REASONING_DIALECT`, minus what was refused.

        The endpoint has retired reasoning-shaped fields before. A model that
        answers a ``reasoning`` block with a 400 has said so itself, and that
        outranks the declaration above for that model.
        """
        rejections = self._recovery_memory.rejections_for(model_id) or {}
        value_rejections = self._recovery_memory.rejected_values_for(model_id)
        if not rejections and not value_rejections:
            return CHATGPT_OAUTH_REASONING_DIALECT
        return narrow_dialect_by_rejections(
            CHATGPT_OAUTH_REASONING_DIALECT, rejections, value_rejections
        )

    def _top_effort_for(self, model_id: str) -> str | None:
        """Return the highest supported effort rung for ``model_id``, or ``None``.

        Combines this provider's learned dialect (``RecoveryMemory`` field and
        value rejections) with any published ``models.dev`` capability so an
        ``ADAPTIVE`` or level-less ``ON`` request targets the model's top
        rung instead of silently falling back to ``"medium"``.
        """
        dialect_efforts = self.reasoning_dialect(model_id).effort_values
        if not dialect_efforts:
            return None
        capability = model_reasoning_capability_from_models_dev(
            CHATGPT_OAUTH_PROVIDER_ID, model_id
        )
        if capability is not None and (
            capability.can_reason is False
            or capability.supports_effort_control is False
        ):
            return None
        model_efforts = capability.supported_efforts if capability is not None else None
        top = top_stated_effort(effort_intersection(model_efforts, dialect_efforts))
        return top.value if top is not None else None

    def _unspecified_effort(
        self, model_id: str, reasoning: ReasoningPolicy
    ) -> str | None:
        """Effort rung for ``ADAPTIVE`` or level-less ``ON`` on this model."""
        if reasoning.control is ReasoningControl.ADAPTIVE or (
            reasoning.control is ReasoningControl.ON and reasoning.effort is None
        ):
            return self._top_effort_for(model_id)
        return None

    def _effective_reasoning_for_request(
        self,
        request: MessagesRequest,
        reasoning: ReasoningPolicy,
        *,
        record_ultra: bool = False,
    ) -> tuple[ReasoningPolicy, str | None]:
        """Resolve ``reasoning`` and ``unspecified_effort``, mapping ``ultra -> max``."""
        if _explicit_ultra_requested(request, reasoning):
            top_effort_value = self._top_effort_for(request.model)
            top_effort = (
                EFFORT_BY_VALUE.get(top_effort_value)
                if top_effort_value is not None
                else None
            )
            if top_effort is not None:
                if record_ultra:
                    record_reasoning_adaptation(
                        ReasoningAdaptationKind.CLAMPED,
                        f"CHATGPT_OAUTH mapped 'ultra' reasoning effort to "
                        f"{top_effort.value!r} for {request.model}",
                    )
                mapped_control = (
                    ReasoningControl.ON
                    if reasoning.control is ReasoningControl.DEFAULT
                    else reasoning.control
                )
                return (
                    ReasoningPolicy(control=mapped_control, effort=top_effort),
                    top_effort.value,
                )
        return reasoning, self._unspecified_effort(request.model, reasoning)

    def _apply_learned_reasoning_guard(
        self, model_id: str, body: dict[str, Any]
    ) -> None:
        """Enforce ``RecoveryMemory`` reasoning field/value/summary refusals."""
        dialect = self.reasoning_dialect(model_id)
        rejections = self._recovery_memory.rejections_for(model_id) or {}
        reasoning_block = body.get("reasoning")
        if isinstance(reasoning_block, dict):
            if dialect.effort_values is None:
                body.pop("reasoning", None)
            else:
                effort_word = reasoning_block.get("effort")
                if isinstance(effort_word, str):
                    requested_effort = EFFORT_BY_VALUE.get(effort_word)
                    if (
                        requested_effort is not None
                        and requested_effort not in dialect.effort_values
                    ):
                        reasoning_block["effort"] = nearest_effort(
                            requested_effort, dialect.effort_values
                        ).value
            if "reasoning.summary" in rejections:
                reasoning_block.pop("summary", None)
            if not reasoning_block:
                body.pop("reasoning", None)

    def _replay_origin(self, credentials: Any, model: str) -> ReplayOrigin | None:
        """This backend as the five strings a carrier is bound to (8.16.0).

        ``None`` when the operator has not turned ``RESPONSES_CARRIER_REPLAY``
        on, which is what keeps every body byte-identical to 8.15.1: the origin
        *is* the switch, and the builder runs no carrier pass without one.

        ``None`` too while this model's host is known to refuse a replayed
        ``reasoning`` item. That is the learned net, and it is read here rather
        than inside the builder so the answer reaches both the body and the
        converter from one place: a host that refused once is never offered a
        carrier again until the fact expires or the operator forgets it.

        ``connection`` is the **account**, never the credential. The access
        token refreshes roughly hourly; hashing it would refuse every carrier
        minted before a refresh and break continuity every hour, silently. The
        order is the resolved credential's own ``account_id``, then the pinned
        account this leaf serves, then the header override, then ``""`` -- which
        hashes to a stable constant rather than to nothing.
        """

        if not configured_responses_carrier_replay():
            return None
        if self._recovery_memory.responses_reasoning_item_refused_for(model):
            return None
        account = ""
        for candidate in (
            getattr(credentials, "account_id", ""),
            self._pinned_account_id,
            self._account_id,
        ):
            if isinstance(candidate, str) and candidate:
                account = candidate
                break
        return ReplayOrigin(
            provider=CHATGPT_OAUTH_PROVIDER_ID,
            protocol=CARRIER_PROTOCOL_RESPONSES,
            endpoint=normalise_endpoint(self._base_url),
            connection=connection_id(account),
            model=model,
        )

    def _plaintext_replay(self, model: str) -> bool:
        """Whether this request may replay readable reasoning as a summary (8.17.0).

        The operator's ``RESPONSES_PLAINTEXT_REPLAY``, minus what this model's
        host has been proven to refuse.

        ``False`` when the setting is off, which is what keeps every body
        byte-identical to 8.16.3: the builder runs no plaintext pass without
        it.

        ``False`` too while this model's host is known to refuse a replayed
        ``reasoning`` item -- the **same** fact the carrier pass reads, and
        deliberately not a second one. A host that refuses a ``reasoning``
        input item is refusing the *item type*, not the payload, and both
        paths send that item type; sending a carrier to a host that has just
        refused a summary item would be a second refusal for the same reason.
        The cost is stated where the fact is declared: a host that refuses only
        summary items also loses carriers for the fact's TTL, and this setting
        is the operator's escape hatch.

        Read here rather than inside the builder so the answer reaches the body
        from one place, exactly as :meth:`_replay_origin` does.
        """

        if not configured_responses_plaintext_replay():
            return False
        return not self._recovery_memory.responses_reasoning_item_refused_for(model)

    def _remember_refused_reasoning_item(
        self, error: Exception, body: Mapping[str, Any]
    ) -> None:
        """Learn, from the host's own 400, that it will not take an item back.

        The net under the carrier replay (8.16.0). Called on every failed try,
        before the recovery ladder is consulted, so it can neither add a retry
        nor change one: what it writes changes the *next* request's ``input``,
        never this one's.

        Three conditions, all of them evidence and none of them a guess:

        * the host answered a request-validation rejection (400/422);
        * its words are located in the ``input`` array (``input[3]``) and name
          a reasoning item -- which rules out the opposite complaint, a
          top-level ``reasoning`` field refusal the strip ladder already
          answers;
        * the body MCC actually sent carried a ``reasoning`` input item, so
          "this deployment refused an item MCC replayed" is what the row means
          rather than "this deployment said the word".

        Without this, the first host that refuses costs a failed request every
        turn: the carrier is rebuilt from the client's transcript each time, so
        there is nothing a single request's retry could fix.
        """

        if not is_bad_request(error):
            return
        if not input_carries_reasoning_items(body.get("input")):
            return
        complaint = upstream_complaint(error)
        if not complaint_refuses_a_replayed_reasoning_item(complaint):
            return
        model = body.get("model")
        if not isinstance(model, str) or not model:
            return
        learned = self._recovery_memory.remember_responses_reasoning_item_refusal(
            model, evidence=complaint_evidence_snippet(complaint)
        )
        if learned:
            logger.warning(
                "CHATGPT_OAUTH_STREAM: {} refused a replayed reasoning item; "
                "later requests to it leave the client's carriers out, as "
                "every release before 8.16.0 did: {}",
                model,
                complaint_evidence_snippet(complaint),
            )

    def _remember_reasoning_rejection(
        self,
        body: dict[str, Any],
        field: str,
        evidence: str = "",
        values: frozenset[str] = frozenset(),
    ) -> None:
        """Record what this model refused, once the retry has proven it.

        Reached only after the stripped body was actually accepted, so the
        strip is what fixed it.

        Two learnings share this one site because they share one proof. When
        the 400 said something about a *value* -- and that is the common case
        for an effort word -- the value is what is remembered and the channel
        survives; only when the rejection proved nothing finer than the field
        does the coarse fact get written, exactly as before 7.12.0. Writing
        both would be writing a contradiction: the coarse fact drops the whole
        channel, so it would swallow the fine one for the rest of the TTL.
        """
        model = body.get("model")
        if not isinstance(model, str):
            return
        if values:
            if not self._recovery_memory.remember_rejected_values(
                model, field, set(values), evidence=evidence
            ):
                return
            spelled = ", ".join(sorted(values))
            record_reasoning_adaptation(
                ReasoningAdaptationKind.DROPPED,
                f"CHATGPT_OAUTH refused effort {spelled} on {field!r} for {model}; "
                f"later requests pick from the efforts that remain instead of "
                f"losing {field!r} altogether.",
            )
            logger.warning(
                "{}_STREAM: effort {} learned as rejected for {} on {!r} -- "
                "the channel stays",
                "CHATGPT_OAUTH",
                spelled,
                model,
                field,
            )
            return
        if not self._recovery_memory.remember_rejection(
            model, field, evidence=evidence
        ):
            return
        record_reasoning_adaptation(
            ReasoningAdaptationKind.SUPPRESSED,
            f"CHATGPT_OAUTH rejected {field!r} for {model}; the request was "
            f"retried without it and this model will not be sent it again.",
        )
        logger.warning(
            "CHATGPT_OAUTH_STREAM: {!r} learned as rejected for {} -- "
            "later requests omit it",
            field,
            model,
        )

    @property
    def credential_label(self) -> str | None:
        """This account's name, else the masked reference string.

        ``mask_key_label`` of ``fcc-managed-oauth`` is the same four
        characters for every account, which says nothing at all once there is
        more than one. The name says which subscription served the request --
        and it is the operator's own word for it, not an identity claim.
        """
        if self._credential_label_override:
            return self._credential_label_override
        return super().credential_label

    def __init__(
        self,
        config: ProviderConfig,
        *,
        rate_limiter: ProviderRateLimiter,
        account_id: str = "",
        pinned_account_id: str = "",
    ):
        super().__init__(config)
        self._rate_limiter = rate_limiter
        self._base_url = (config.base_url or CHATGPT_OAUTH_DEFAULT_BASE).rstrip("/")
        # Two different things that were one before 7.30.0. ``account_id`` is
        # the ``ChatGPT-Account-ID`` **header** override and always was.
        # ``pinned_account_id`` names **which stored account** this leaf
        # serves, and without it a per-account leaf would resolve the primary
        # account's credential and every slot in the pool would be the same
        # credential wearing different labels.
        self._account_id = account_id
        self._pinned_account_id = pinned_account_id
        self._credential_label_override = (
            account_name(CHATGPT_OAUTH_PROVIDER_ID, pinned_account_id)
            if pinned_account_id
            else ""
        )
        self._api_key = config.api_key
        self._proxy = config.proxy
        self._session_id = str(uuid.uuid4())
        # What this endpoint has taught this process about itself. Only the
        # reasoning half is wired: the Responses encoder emits no output-token
        # field at all, so there is no budget for a host to cap and an
        # output-cap rung here would be a rung that can never fire.
        self._recovery_memory = learned_fact_store().memory_for(
            CHATGPT_OAUTH_PROVIDER_ID
        )
        # The recovery ladder is built per request (:meth:`_recovery_ladder_for`)
        # since 7.59.0: its tool-name rung aliases the names of *that* request.
        # What this backend's validator refuses in a tool schema, swept at
        # conversion before the first send so the constructs already known
        # never cost a 400 at all. Held per instance rather than read off the
        # module so the declaration is one value this provider carries, the
        # way a profile carries it for every other Responses host.
        self._tool_schema_dialect: ToolSchemaDialect = CHATGPT_OAUTH_TOOL_SCHEMA_DIALECT
        self._client = bound_socks_handshake(
            httpx.AsyncClient(
                proxy=config.proxy if config.proxy else None,
                timeout=httpx.Timeout(
                    config.http_read_timeout,
                    connect=config.http_connect_timeout or HTTP_CONNECT_TIMEOUT_DEFAULT,
                    read=config.http_read_timeout,
                    write=config.http_write_timeout,
                ),
                # A proxied chain leg's keep-alive (7.94.0); nothing otherwise.
                **leg_pool_kwargs(config.http_keepalive_expiry),
            )
        )

    def throttle_remaining(self, model: str | None = None) -> float:
        """Seconds this credential is rate-limited for; 0 when free to serve."""
        return self._rate_limiter.remaining_wait()

    async def cleanup(self) -> None:
        await self._client.aclose()

    async def list_model_ids(self) -> frozenset[str]:
        """Return the ChatGPT/Codex OAuth model ids this credential may use.

        What this replaced: a four-id allowlist copied from OpenCode plus a
        ``float(version) > 5.4`` heuristic. Of the seven ids it admitted,
        ``gpt-5.3-codex-spark`` appears in no vendor artefact on this machine,
        and ``gpt-5.4`` / ``gpt-5.4-mini`` were retired by OpenAI on
        2026-08-31; meanwhile ``gpt-5.2`` -- currently listed by OpenAI's own
        client -- was excluded because ``5.2`` is not greater than ``5.4``.
        The heuristic also could not survive ``gpt-5.10``, which parses as
        ``5.1``.

        See :func:`chatgpt_oauth_served_models` for what answers instead.
        """
        return frozenset(await self.list_model_evidence())

    async def _do_fetch_live_codex_catalogue(
        self,
        *,
        key: tuple[str, str, str],
        access_token: str,
        account_id: str,
        client_version: str,
    ) -> CodexCatalogue | None:
        stale_snapshot = get_cached_live_codex_snapshot(key)
        if stale_snapshot is not None and is_live_snapshot_fresh(stale_snapshot):
            return stale_snapshot.catalogue
        headers: dict[str, str] = {
            "Authorization": f"Bearer {access_token}",
            "originator": CODEX_OAUTH_ORIGINATOR,
            "User-Agent": _user_agent(),
            "Accept": "application/json",
        }
        if account_id:
            headers["ChatGPT-Account-ID"] = account_id
        if stale_snapshot is not None and stale_snapshot.etag:
            headers["If-None-Match"] = stale_snapshot.etag
        try:
            response = await self._client.get(
                f"{self._base_url}/codex/models",
                params={"client_version": client_version},
                headers=headers,
            )
        except Exception as error:
            logger.debug("ChatGPT live /codex/models fetch failed: {}", error)
            return None
        if response.status_code == 304 and stale_snapshot is not None:
            refreshed = touch_live_codex_snapshot(
                key, etag=response.headers.get("etag")
            )
            return (
                refreshed.catalogue
                if refreshed is not None
                else stale_snapshot.catalogue
            )
        if response.status_code in (401, 403):
            invalidate_live_codex_snapshot(key)
            logger.debug(
                "ChatGPT live /codex/models rejected credentials (HTTP {})",
                response.status_code,
            )
            return None
        if response.status_code != 200:
            logger.debug(
                "ChatGPT live /codex/models returned HTTP {}", response.status_code
            )
            return None
        try:
            payload = response.json()
        except ValueError:
            logger.debug("ChatGPT live /codex/models returned non-JSON body")
            return None
        doc = validate_codex_models_document(payload)
        if doc is None:
            logger.debug("ChatGPT live /codex/models returned invalid catalogue shape")
            return None
        catalogue = parse_codex_catalogue(
            doc,
            version=client_version,
            source_path=f"{self._base_url}/codex/models",
        )
        if catalogue is None:
            return None
        store_live_codex_snapshot(
            key,
            etag=response.headers.get("etag"),
            document=doc,
            catalogue=catalogue,
        )
        return catalogue

    async def _fetch_live_codex_catalogue_for_account(
        self,
        access_token: str,
        account_id: str,
        client_version: str,
    ) -> CodexCatalogue | None:
        account_key = codex_live_account_key(account_id, access_token)
        key = (self._base_url, account_key, client_version)
        cached = get_cached_live_codex_snapshot(key)
        if cached is not None and is_live_snapshot_fresh(cached):
            return cached.catalogue
        loop = asyncio.get_running_loop()
        inflight_key = (id(loop), *key)
        existing = _INFLIGHT_LIVE_FETCHES.get(inflight_key)
        if existing is not None:
            return await asyncio.shield(existing)
        task = asyncio.create_task(
            self._do_fetch_live_codex_catalogue(
                key=key,
                access_token=access_token,
                account_id=account_id,
                client_version=client_version,
            )
        )
        _INFLIGHT_LIVE_FETCHES[inflight_key] = task
        try:
            return await task
        finally:
            if _INFLIGHT_LIVE_FETCHES.get(inflight_key) is task:
                _INFLIGHT_LIVE_FETCHES.pop(inflight_key, None)

    async def _gateway_catalogue_bundle(
        self,
    ) -> tuple[
        dict[str, ModelListingEvidence],
        dict[str, CodexCatalogueEntry],
        CodexCatalogue | None,
    ]:
        with refresh_exit(self._config.proxy):
            accounts = await asyncio.to_thread(
                chatgpt_s1_discovery_accounts,
                explicit_api_key=self._api_key,
                explicit_account_id=self._account_id,
            )
        if not accounts:
            return {}, {}, None
        client_version = await asyncio.to_thread(resolve_codex_client_version)
        catalogues = await asyncio.gather(
            *(
                self._fetch_live_codex_catalogue_for_account(
                    token, acct_id, client_version
                )
                for token, acct_id, _plan_type in accounts
            )
        )
        merged_evidence: dict[str, ModelListingEvidence] = {}
        merged_entries: dict[str, CodexCatalogueEntry] = {}
        veto_candidates: dict[str, CodexCatalogueEntry] = {}
        active_account_slugs: set[str] = set()
        returned_catalogues = 0
        for (_token, _acct_id, plan_type), cat in zip(
            accounts, catalogues, strict=True
        ):
            if cat is None:
                continue
            returned_catalogues += 1
            acct_evidence = catalogue_evidence(
                cat,
                plan_type=plan_type,
                provenance=ModelListingProvenance.GATEWAY,
                detail_prefix=f"Live Codex API {cat.version}".strip(),
            )
            for slug, ev in acct_evidence.items():
                merged_evidence.setdefault(slug, ev)
            for entry in cat.entries:
                if entry.slug in acct_evidence:
                    if entry.slug not in active_account_slugs:
                        merged_entries[entry.slug] = entry
                        veto_candidates[entry.slug] = entry
                        active_account_slugs.add(entry.slug)
                elif entry.slug not in veto_candidates:
                    merged_entries.setdefault(entry.slug, entry)
                    veto_candidates[entry.slug] = entry
        if not returned_catalogues:
            return {}, {}, None
        combined_catalogue = CodexCatalogue(
            version=client_version,
            source_path=f"{self._base_url}/codex/models",
            entries=tuple(veto_candidates.values()),
        )
        return merged_evidence, merged_entries, combined_catalogue

    async def _resolve_listing_and_entries(
        self,
    ) -> tuple[dict[str, ModelListingEvidence], dict[str, CodexCatalogueEntry]]:
        (
            gateway_evidence,
            gateway_entries,
            active_catalogue,
        ) = await self._gateway_catalogue_bundle()

        def _resolve_offline() -> tuple[
            dict[str, ModelListingEvidence], dict[str, CodexCatalogueEntry]
        ]:
            served = chatgpt_oauth_served_models(
                gateway_evidence=gateway_evidence or None,
                active_catalogue=active_catalogue,
            )
            if gateway_entries:
                return served, dict(gateway_entries)
            offline = _active_offline_codex_catalogue()
            entries = (
                {entry.slug: entry for entry in offline.entries}
                if offline is not None
                else {}
            )
            return served, entries

        return await asyncio.to_thread(_resolve_offline)

    async def list_model_evidence(self) -> dict[str, ModelListingEvidence]:
        """The served ids plus why each one is listed (S1 live -> S2a/S2b -> S3 -> S5)."""
        served, _entries = await self._resolve_listing_and_entries()
        return served

    async def list_model_infos(self) -> frozenset[ProviderModelInfo]:
        """Option A model infos carrying Codex capabilities and ``published_row``.

        Capabilities (``context_length``, ``supports_vision``,
        ``supports_thinking``, ``reasoning_capability``, ``declared``) and
        ``published_row`` (PR 4 ``service_tiers`` wiring) are populated from the
        active S1/S2a/S2b Codex entry while ``input_price``, ``output_price``,
        and ``max_output_tokens`` remain ``None`` for ``models.dev`` enrichment.
        """
        evidence_map, entry_by_slug = await self._resolve_listing_and_entries()
        return frozenset(
            _provider_model_info_from_codex_entry(
                model_id, evidence, entry_by_slug.get(model_id)
            )
            for model_id, evidence in evidence_map.items()
        )

    def preflight_stream(
        self,
        request: MessagesRequest,
        *,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    ) -> None:
        """Validate the upstream request before streaming."""
        effective_reasoning, unspecified_effort = self._effective_reasoning_for_request(
            request, reasoning
        )
        build_chatgpt_oauth_request_body(
            request,
            reasoning=effective_reasoning,
            **(
                {"unspecified_effort": unspecified_effort}
                if unspecified_effort is not None
                else {}
            ),
        )

    async def _send_stream_request(
        self,
        url: str,
        headers: dict[str, str],
        body: dict[str, Any],
        *,
        turn_state_key: tuple[str, str, str] | None = None,
    ) -> httpx.Response:
        """Build and send a streaming POST, preserving 401 for one refresh.

        ``httpx.AsyncClient.stream`` returns an async context manager, which is
        not awaitable and therefore cannot be passed directly to the retry
        helper. We instead build the request and call ``send(..., stream=True)``,
        which returns an awaitable ``Response`` while still keeping the body
        stream open until we explicitly close it.
        """
        send_headers = headers
        if turn_state_key is not None:
            send_headers = dict(headers)
            live_turn_state = get_chatgpt_turn_state_cache().get(turn_state_key)
            if live_turn_state is None:
                send_headers.pop("x-codex-turn-state", None)
            else:
                send_headers["x-codex-turn-state"] = live_turn_state
        content, wire_headers, compressed = _encode_request_payload(body, send_headers)
        request = (
            self._client.build_request(
                "POST", url, headers=wire_headers, content=content
            )
            if compressed
            else self._client.build_request(
                "POST", url, headers=wire_headers, json=body
            )
        )
        try:
            response = await self._client.send(request, stream=True)
            if response.status_code == 413 and not compressed:
                await response.aclose()
                content, wire_headers, _ = _encode_request_payload(
                    body, send_headers, force_zstd=True
                )
                request = self._client.build_request(
                    "POST", url, headers=wire_headers, content=content
                )
                response = await self._client.send(request, stream=True)
        except Exception:
            if turn_state_key is not None:
                get_chatgpt_turn_state_cache().delete(turn_state_key)
            raise
        # Every response, success or refusal: the quota windows and the credits
        # balance ride on both, and until now this provider threw all of them
        # away. Allow-listed, stored verbatim, never computed.
        RESPONSE_HEADER_OBSERVER.observe(
            response.headers,
            status_code=response.status_code,
            account_id=self._pinned_account_id,
        )
        if turn_state_key is not None:
            turn_state_cache = get_chatgpt_turn_state_cache()
            if 200 <= response.status_code < 300:
                turn_state_cache.set(
                    turn_state_key, response.headers.get("x-codex-turn-state")
                )
            elif response.status_code >= 400:
                turn_state_cache.delete(turn_state_key)
        if response.status_code >= 400 and response.status_code != 401:
            # Read raw and decoded afterwards, so a body whose
            # ``Content-Encoding`` lies cannot take the status with it. See
            # ``providers/http.read_error_body``.
            error = await read_error_body(response)
            await response.aclose()
            error_text = error.content.decode("utf-8", errors="replace")
            note_response_head(error.head)
            # 8.8.0: the refusal's own bytes, whole, in the raw log only.
            if capture_enabled():
                for line in refusal_line(DOOR_REFUSAL, response.status_code, error.raw):
                    emit(line)
            self._remember_model_denial(body, response.status_code, error_text)
            raise httpx.HTTPStatusError(
                f"ChatGPT OAuth API error {response.status_code}: {error_text[:1000]}",
                request=request,
                response=httpx.Response(
                    response.status_code,
                    headers=error_response_headers(response.headers),
                    content=error.content,
                    request=request,
                ),
            )
        return response

    def _remember_model_denial(
        self, body: Mapping[str, Any], status_code: int, error_text: str
    ) -> None:
        """Withhold a model the backend has just said it does not have.

        A read signal, not an invented threshold: the id leaves future
        listings because the backend refused it by name, and it comes back on
        the next restart. Nothing else changes -- the credential is untouched
        and a route that names this id still resolves and still serves.
        """
        model = body.get("model")
        if not isinstance(model, str) or not is_model_denial(status_code, error_text):
            return
        if not WITHHELD_MODEL_IDS.remember(model):
            return
        logger.warning(
            "CHATGPT_OAUTH: {} was refused by the backend (HTTP {}) and will be "
            "withheld from model listings for the rest of this process. "
            "Routes naming it still resolve.",
            model,
            status_code,
        )

    def _build_request_prologue(
        self,
        request: MessagesRequest,
        reasoning: ReasoningPolicy,
        *,
        access_token: str | None,
        account_id: str | None,
        pinned_account_id: str | None,
    ) -> _StreamPrologue:
        """The blocking half of ``stream_response``: credential load + body build.

        F-ST-6. ``stream_response`` runs this on a worker thread with
        ``asyncio.to_thread``, which copies the caller's context: the
        ``claimed_scope`` and ``refresh_exit`` contexts it sets around the
        await still reach ``load_chatgpt_oauth_credentials`` here, so the
        purpose (a shared credential is only refreshed for a real request), the
        proxy the refresh leaves through, the per-account threading lock, the
        native file lock, token persistence/CAS and every failure path are the
        same as when this ran on the loop. The body build is pure CPU against
        the same inputs and produces byte-identical output; the reasoning
        adaptation it records writes to the request's shared trace slot.

        A ``ChatGPTOAuthError`` from the load propagates unchanged; the caller
        logs it and wraps it as ``ApplicationUnavailableError`` exactly as
        before.
        """

        credentials = load_chatgpt_oauth_credentials(
            access_token=access_token,
            account_id=account_id,
            pinned_account_id=pinned_account_id,
        )

        # What the declared dialect took out at conversion, recorded on every
        # row this request writes -- the swept body is what every attempt
        # sends, so every attempt says so.
        declared_marker: dict[str, str] = {}
        # A tool-name ceiling this backend has stated before, or ``None`` --
        # nothing declared, nothing learned -- which builds every byte the
        # body had before 7.59.0. Read per request so a *Forget* on the Models
        # page reaches the very next one.
        name_limit = self._tool_name_max_length()
        # The host this body is about to be sent to, as five strings, or
        # ``None`` when the operator has not turned carrier replay on (8.16.0).
        # Built here rather than inside the builder because the account is what
        # this layer knows and the protocol layer must not.
        origin = self._replay_origin(credentials, request.model)
        affinity_enabled = configured_chatgpt_oauth_session_affinity()
        if affinity_enabled:
            affinity = derive_conversation_affinity(
                request, fallback_session_id=self._session_id
            )
            prompt_cache_key: str | None = affinity.prompt_cache_key
            session_id = affinity.session_id
            thread_id: str | None = affinity.thread_id
        else:
            prompt_cache_key = None
            session_id = self._session_id
            thread_id = None

        effective_reasoning, unspecified_effort = self._effective_reasoning_for_request(
            request, reasoning, record_ultra=True
        )
        drop_reasoning_items = (
            self._recovery_memory.responses_reasoning_item_refused_for(request.model)
        )
        body = build_chatgpt_oauth_request_body(
            request,
            reasoning=effective_reasoning,
            tool_schema_dialect=self._tool_schema_dialect,
            wire_notes=declared_marker,
            tool_name_max_length=name_limit,
            origin=origin,
            # 8.17.0: the operator's plaintext switch, minus what this model's
            # host has been proven to refuse. Its own setting, not the
            # carrier's: an operator whose host rejects a summary item can turn
            # this off and keep carriers.
            plaintext_replay=self._plaintext_replay(request.model),
            **({"drop_reasoning_items": True} if drop_reasoning_items else {}),
            **(
                {"prompt_cache_key": prompt_cache_key}
                if prompt_cache_key is not None
                else {}
            ),
            **(
                {"unspecified_effort": unspecified_effort}
                if unspecified_effort is not None
                else {}
            ),
        )
        self._apply_learned_reasoning_guard(request.model, body)
        return _StreamPrologue(
            credentials=credentials,
            body=body,
            declared_marker=declared_marker,
            name_limit=name_limit,
            origin=origin,
            affinity_enabled=affinity_enabled,
            session_id=session_id,
            thread_id=thread_id,
        )

    async def stream_response(
        self,
        request: MessagesRequest,
        input_tokens: int = 0,
        *,
        request_id: str | None = None,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    ) -> AsyncIterator[str]:
        tag = "CHATGPT_OAUTH"
        req_tag = f" request_id={request_id}" if request_id else ""
        logger.debug("{}_STREAM: starting{}", tag, req_tag)

        # 7.69.1 (rule 7): a client request may refresh a credential shared
        # with Codex; the describe side call's background scope may not.
        purpose = stream_purpose()
        try:
            # 7.79.2 (C-4): a refresh this needs leaves through this leg's
            # own exit -- the proxy its request goes out through, or this
            # computer's address on a Direct leg or with no proxy at all.
            # F-ST-6: the credential load and the body build run on a worker
            # thread (the context managers reach it through to_thread's context
            # copy); the event loop is free while they wait.
            with claimed_scope(purpose), refresh_exit(self._config.proxy):
                prologue = await asyncio.to_thread(
                    self._build_request_prologue,
                    request,
                    reasoning,
                    access_token=self._api_key or None,
                    account_id=self._account_id or None,
                    pinned_account_id=self._pinned_account_id or None,
                )
        except ChatGPTOAuthError as exc:
            logger.error("{}_ERROR:{} {}", tag, req_tag, exc)
            raise ApplicationUnavailableError(str(exc)) from exc

        credentials = prologue.credentials
        body = prologue.body
        declared_marker = prologue.declared_marker
        name_limit = prologue.name_limit
        origin = prologue.origin
        affinity_enabled = prologue.affinity_enabled
        session_id = prologue.session_id
        thread_id = prologue.thread_id
        url = f"{self._base_url}/codex/responses"

        def _build_attempt_headers(
            creds: Any,
        ) -> tuple[dict[str, str], tuple[str, str, str] | None]:
            if not affinity_enabled:
                return _build_headers(creds, session_id), None
            cache_key = turn_state_cache_key(self._base_url, creds, session_id)
            turn_state = get_chatgpt_turn_state_cache().get(cache_key)
            built = _build_headers(
                creds,
                session_id,
                thread_id=thread_id,
                client_request_id=new_client_request_id(),
                turn_state=turn_state,
            )
            return built, cache_key

        headers, initial_turn_state_key = _build_attempt_headers(credentials)

        trace_event(
            stage="provider",
            event="provider.request.sent",
            source="provider",
            provider=tag,
            request_id=request_id,
            gateway_model=request.model,
            downstream_model=body.get("model"),
            message_count=len(body.get("input", [])),
            tool_count=len(body.get("tools", [])),
            body={
                "model": body.get("model"),
                "input_count": len(body.get("input", [])),
                "tool_count": len(body.get("tools", [])),
            },
        )

        async def _stream() -> AsyncIterator[str]:
            message_id = f"msg_{uuid.uuid4()}"
            ledger = AnthropicStreamLedger(
                message_id,
                request.model,
                input_tokens,
                log_raw_events=self._config.log_raw_sse_events,
            )
            ladder = self._recovery_ladder_for(request, name_limit)

            async with self._rate_limiter.concurrency_slot():
                try:
                    active_credentials = credentials
                    active_headers = headers
                    active_turn_state_key = initial_turn_state_key
                    refreshed_after_unauthorized = False
                    # Per attempt chain: a rung fires at most once, and the
                    # refusal is only written down once the retry is accepted.
                    used_retry_kinds: set[str] = set()
                    # The tool-name ceiling the accepted body was aliased
                    # under, and one this backend stated in this chain --
                    # written down only once the aliased body was accepted.
                    accepted_name_limit = name_limit
                    pending_name_limit: int | None = None
                    name_evidence = ""
                    stripped_reasoning: str | None = None
                    stripped_evidence = ""
                    # The effort words that same 400 proved refused, if any.
                    stripped_values: frozenset[str] = frozenset()
                    # A local of this generator, not the enclosing function's
                    # body: a recovery rewrites what goes on the wire for this
                    # attempt only.
                    # What this host has already been proven to refuse in a
                    # tool schema, swept out before the first send rather than
                    # after it: the 400 is paid once per provider instead of
                    # once per request, and the catalogue is byte-stable
                    # across turns and restarts, so the vendor's implicit
                    # tools prefix stays cached. Content-identical to ``body``
                    # -- same ``tools`` list, same schema dicts -- when there
                    # is nothing to apply.
                    attempt_body, learned_marker = apply_learned_tool_schema_refusals(
                        body, self._learned_schema_refusals()
                    )
                    # Declared first, learned second: the order the two sweeps
                    # ran in, so the row reads in the order the body was made.
                    base_marker = merge_tool_schema_markers(
                        declared_marker, learned_marker
                    )
                    schema_marker = base_marker
                    # A tools-count ceiling already known -- declared, or
                    # stated by this backend before -- cut to before the first
                    # send; the same list object when there is none.
                    cap, cap_source = self._tools_max_count()
                    attempt_body, count_base = apply_tools_max_count(
                        attempt_body, cap, cap_source
                    )
                    count_marker = count_base
                    # What the sweep took out, written down only once the
                    # swept catalogue has actually been accepted.
                    pending_schema: SchemaKeywordRefusal | None = None
                    schema_evidence = ""
                    # The count this backend stated, likewise written down
                    # only once the cut catalogue was accepted.
                    pending_count: int | None = None
                    count_evidence = ""
                    pending_structured_output_evidence: str | None = None
                    if self._recovery_memory.structured_output_refused(request.model):
                        fallback = apply_responses_structured_output_fallback(
                            attempt_body
                        )
                        if fallback is not None:
                            attempt_body = fallback
                    while True:
                        # Commit boundary: the body is final once it is handed
                        # to the sender, and the surface it was sent on is
                        # recorded beside it. Headers are not recorded -- they
                        # carry the bearer token.
                        record_wire_request(
                            attempt_body,
                            surface=WIRE_SURFACE,
                            **schema_marker,
                            **count_marker,
                            **history_thinking_marker(declared_marker),
                            **empty_system_messages_marker(declared_marker),
                            **history_carrier_marker(declared_marker),
                            **history_plaintext_marker(declared_marker),
                        )
                        try:
                            send_kwargs: dict[str, Any] = {
                                "url": url,
                                "headers": active_headers,
                                "body": attempt_body,
                            }
                            if active_turn_state_key is not None:
                                send_kwargs["turn_state_key"] = active_turn_state_key
                            response = await self._rate_limiter.execute_with_retry(
                                self._send_stream_request,
                                provider_failure_override=(
                                    self._provider_failure_override
                                ),
                                **send_kwargs,
                            )
                            if (
                                response.status_code == 401
                                and active_credentials.source_name == "fcc-managed"
                            ):
                                if active_turn_state_key is not None:
                                    get_chatgpt_turn_state_cache().delete(
                                        active_turn_state_key
                                    )
                                await response.aclose()
                                try:
                                    # Per slot: the 401 refreshes the account
                                    # that served *this* request and spends no
                                    # other account's refresh token.
                                    # ``to_thread`` copies this context, so
                                    # the claimed purpose reaches the refresh.
                                    with (
                                        claimed_scope(purpose),
                                        refresh_exit(self._config.proxy),
                                    ):
                                        active_credentials = await asyncio.to_thread(
                                            force_refresh_managed_chatgpt_oauth_credentials,
                                            self._pinned_account_id
                                            or active_credentials.account_id
                                            or None,
                                        )
                                except ChatGPTOAuthError as exc:
                                    raise ApplicationUnavailableError(str(exc)) from exc
                                active_headers, active_turn_state_key = (
                                    _build_attempt_headers(active_credentials)
                                )
                                refreshed_after_unauthorized = True
                                retry_kwargs: dict[str, Any] = {
                                    "url": url,
                                    "headers": active_headers,
                                    "body": attempt_body,
                                }
                                if active_turn_state_key is not None:
                                    retry_kwargs["turn_state_key"] = (
                                        active_turn_state_key
                                    )
                                response = await self._rate_limiter.execute_with_retry(
                                    self._send_stream_request,
                                    provider_failure_override=(
                                        self._provider_failure_override
                                    ),
                                    **retry_kwargs,
                                )
                        except ApplicationUnavailableError:
                            if active_turn_state_key is not None:
                                get_chatgpt_turn_state_cache().delete(
                                    active_turn_state_key
                                )
                            raise
                        except Exception as error:
                            if active_turn_state_key is not None:
                                get_chatgpt_turn_state_cache().delete(
                                    active_turn_state_key
                                )
                            # 8.16.0: before the ladder, so it can neither add
                            # a retry nor change one -- what it writes changes
                            # the NEXT request's input, which is the only place
                            # a carrier can be left out.
                            self._remember_refused_reasoning_item(error, attempt_body)
                            recovered = ladder.next_body(
                                error, attempt_body, used_retry_kinds
                            )
                            if recovered.body is None:
                                raise
                            if recovered.kind == RUNG_TOOL_SCHEMA:
                                # Recomputed from the same error and the same
                                # body rather than threaded back through
                                # ``RecoveryDecision``: the read is pure, and
                                # widening that decision would change the
                                # arity every rung in the fleet returns to
                                # carry a value one rung can produce -- the
                                # reason ``rejected_effort_values`` is read at
                                # the ladder too.
                                schema = tool_schema_recovery(error, attempt_body)
                                if schema is not None:
                                    pending_schema = schema.refusal
                                    schema_evidence = schema.evidence
                                    schema_marker = merge_tool_schema_markers(
                                        base_marker, schema.marker
                                    )
                            if recovered.kind == RUNG_TOOLS_COUNT:
                                # Recomputed for the same reason as above.
                                count = tools_count_recovery(error, attempt_body)
                                if count is not None:
                                    pending_count = count.max_count
                                    count_evidence = count.evidence
                                    count_marker = merge_tools_trimmed_markers(
                                        count_base, count.marker
                                    )
                            if recovered.kind == RUNG_TOOL_NAME_LENGTH:
                                # Recomputed for the same reason as above: the
                                # number the rung aliased under is the one the
                                # stream must decode with.
                                stated = stated_tool_name_max_length(error)
                                if stated is not None:
                                    pending_name_limit = stated
                                    name_evidence = recovered.evidence
                                    accepted_name_limit = stated
                            if recovered.kind == RUNG_STRUCTURED_OUTPUT:
                                pending_structured_output_evidence = recovered.evidence
                            # Carried on the *retry* row, so the ladder in the
                            # modal reads "400 ... / 200 (responses_tool_schema)"
                            # and the operator can see which rewrite the second
                            # body is.
                            note_recovery_rung(recovered.kind)
                            if recovered.stripped_reasoning_field is not None:
                                stripped_reasoning = recovered.stripped_reasoning_field
                                stripped_evidence = recovered.evidence
                                stripped_values = recovered.rejected_effort_values
                            attempt_body = recovered.body
                            active_headers, active_turn_state_key = (
                                _build_attempt_headers(active_credentials)
                            )
                            continue
                        break
                    if pending_schema is not None:
                        self._remember_tool_schema_refusal(
                            pending_schema, schema_evidence
                        )
                    if pending_count is not None:
                        self._remember_tools_max_count(pending_count, count_evidence)
                    if pending_name_limit is not None:
                        self._remember_tool_name_limit(
                            pending_name_limit, name_evidence
                        )
                    if stripped_reasoning is not None:
                        self._remember_reasoning_rejection(
                            attempt_body,
                            stripped_reasoning,
                            stripped_evidence,
                            stripped_values,
                        )
                    if pending_structured_output_evidence is not None:
                        self._remember_structured_output_refusal(
                            request.model,
                            evidence=pending_structured_output_evidence,
                        )
                    try:
                        if response.status_code >= 400:
                            if active_turn_state_key is not None:
                                get_chatgpt_turn_state_cache().delete(
                                    active_turn_state_key
                                )
                            self._log_error(tag, req_tag, None, request_id)
                            if (
                                response.status_code == 401
                                and refreshed_after_unauthorized
                            ):
                                raise ApplicationUnavailableError(
                                    "ChatGPT OAuth authorization was rejected after "
                                    "one refresh. Reconnect in Admin."
                                )
                            if response.status_code == 401:
                                raise ApplicationUnavailableError(
                                    "ChatGPT OAuth access token was rejected. "
                                    "Sign in again in Admin."
                                )
                            raise ApplicationUnavailableError(
                                f"ChatGPT OAuth API error {response.status_code}"
                            )

                        # Built once the body is accepted, from the ceiling
                        # that body was aliased under: decoding has to undo
                        # exactly the encoding that went out. ``None`` (no
                        # ceiling) decodes nothing, as before 7.59.0.
                        converter = ChatGPTOAuthStreamConverter(
                            ledger,
                            log_raw_events=self._config.log_raw_sse_events,
                            output_reasoning=reasoning.output_enabled,
                            tool_names=responses_tool_name_codec(
                                request, accepted_name_limit
                            ),
                            # 8.16.0: the same origin the body was built with,
                            # so a carrier minted here can only ever be replayed
                            # to this host, this account and this model. Both
                            # ``None`` when the setting is off, which mints
                            # nothing and leaves the stream byte-identical.
                            origin=origin,
                            carrier_replay=origin is not None,
                        )
                        shape = start_response_shape()
                        # Where the model generated, from the protocol's own
                        # ``*.delta`` events -- before the converter buffers
                        # answer text and before a reasoning delta the client
                        # hides is dropped. Kept here rather than on the
                        # converter because the token total it will be
                        # divided into includes reasoning.
                        generation = GenerationClock()
                        try:
                            # ``message_start`` is held until the first frame
                            # this stream will actually send. It used to be
                            # written before the first upstream event was
                            # read, which committed every attempt to the
                            # client the instant it started -- so a turn the
                            # host ended with nothing at all could never fall
                            # through to the next model, and reached the
                            # reader as an empty success. The bytes and their
                            # order are unchanged; only an attempt that
                            # produces nothing now sends nothing, exactly as
                            # the Chat door's own holdback already does.
                            async for event in iter_chatgpt_oauth_sse_events(
                                response.aiter_raw(),
                                door=DOOR_CHATGPT_OAUTH,
                                log_raw_bytes=capture_enabled(),
                            ):
                                note_responses_event_shape(shape, event)
                                note_responses_generation_delta(generation, event)
                                for sse_event in converter.feed(event):
                                    if not ledger.message_started:
                                        yield ledger.message_start()
                                    yield sse_event
                            finish_events = list(converter.finish())
                            if not ledger.message_started:
                                yield ledger.message_start()
                            for sse_event in finish_events:
                                yield sse_event
                        finally:
                            # Recorded whatever ended the stream, including
                            # the failure this version raises for a turn the
                            # host refused: the shape is the evidence that
                            # names such a turn afterwards.
                            if shape is not None:
                                shape.note_generation(
                                    generation.first_at, generation.last_at
                                )
                                note_carrier_shape(shape, converter)
                            record_response_shape(shape)
                    finally:
                        await response.aclose()

                except ApplicationUnavailableError:
                    if active_turn_state_key is not None:
                        get_chatgpt_turn_state_cache().delete(active_turn_state_key)
                    raise
                except Exception as error:
                    if active_turn_state_key is not None:
                        get_chatgpt_turn_state_cache().delete(active_turn_state_key)
                    self._log_error(tag, req_tag, error, request_id)
                    failure = classify_provider_failure(
                        error,
                        provider_name=tag,
                        read_timeout_s=self._config.http_read_timeout,
                        request_id=request_id,
                        mark_rate_limited=self._rate_limiter.extend_reactive_block,
                        cooldown=self._config.rate_limit_cooldown(),
                        provider_failure_override=self._provider_failure_override,
                        mark_rate_limited_enabled=(
                            not self._config.routes_around_model
                        ),
                    )
                    trace_event(
                        stage="provider",
                        event="provider.response.error",
                        source="provider",
                        provider=tag,
                        request_id=request_id,
                        exc_type=type(error).__name__,
                        failure_kind=failure.kind.value,
                        status_code=failure.status_code,
                        provider_retryable=failure.retryable,
                    )
                    raise failure from error

        inner = _stream()
        try:
            async for chunk in inner:
                yield chunk
        finally:
            # R06 (F-ST-6 follow-up): forward the close to the inner generator
            # here, in this task and before aclose() returns. ``async for`` does
            # not close what it iterates: closing the outer generator at a
            # yield used to leave the inner one to asyncio's asyncgen finalizer,
            # so ``response.aclose()`` and the rate-limiter slot release ran
            # about two loop turns AFTER the caller's close had returned (a
            # fallback could start while the previous upstream response was
            # still open, and a failing close became an unretrieved task
            # exception instead of a traced close error). ``close_stream_input``
            # reports an ordinary close failure as ``stream.input.close_failed``
            # and leaves cancellation as control flow; the prologue above stays
            # on its worker thread.
            await close_stream_input(
                inner,
                owner="chatgpt_oauth",
                source="provider",
                preserved_error=sys.exception(),
            )

    def _learned_schema_refusals(self) -> tuple[SchemaKeywordRefusal, ...]:
        """Every schema-keyword class this host has been proven to refuse.

        Read off the memory on every request rather than captured once, so a
        *Forget* on the Models page reaches the very next request: the store
        rebuilds this memory in place, and a provider holding its own copy
        would keep sweeping a keyword nobody believes in any more.
        """

        return tuple(
            refusal
            for detail in self._recovery_memory.responses_tool_schema_details()
            if (refusal := refusal_from_detail(detail)) is not None
        )

    def _tools_max_count(self) -> tuple[int | None, str]:
        """The most tools one body may carry here, and where that came from.

        The smaller of the declared dialect's number and the one this backend
        stated; ``(None, "")`` -- today -- means no cap. Read off the memory
        per request so a *Forget* reaches the very next one.
        """

        cap, source = effective_tools_max_count(
            self._tool_schema_dialect.tools_max_count,
            self._recovery_memory.responses_tools_max_count,
        )
        if source == "declared":
            return cap, f"declared {self._tool_schema_dialect.name} dialect"
        if source == "learned":
            return cap, "learned from this host"
        return cap, ""

    def _recovery_ladder_for(
        self, request: MessagesRequest, applied_name_limit: int | None
    ) -> RecoveryLadder:
        """This request's recovery ladder: four rungs, schema first.

        This backend does not go through ``ResponsesTransport._send_with_recovery``
        -- it has its own client and this ladder -- so each recovery is
        registered here as well as there. The order is the ladder's own rule:
        the schema refusal carries a machine-readable ``code`` and rewrites
        nothing the model can see, while a reasoning strip removes an
        instruction the request meant. The tools-count cut comes next (its
        ``code`` is as machine-readable and its number is stated, but it takes
        tools off the table), then the tool-name ceiling (a number the host
        stated; it renames, never removes), and the reasoning strip last.
        """

        rungs: list[Any] = [
            ToolSchemaRefusalRecovery(log_tag="CHATGPT_OAUTH_STREAM").rung(),
            ToolsCountRefusalRecovery(log_tag="CHATGPT_OAUTH_STREAM").rung(),
            ToolNameLengthRecovery(
                request,
                applied_limit=applied_name_limit,
                log_tag="CHATGPT_OAUTH_STREAM",
            ).rung(),
        ]
        if effective_structured_output_spec(request) is not None:
            rungs.append(
                ProviderRecovery(
                    kind=RUNG_STRUCTURED_OUTPUT,
                    rewrite=self._rewrite_without_structured_output,
                ).rung()
            )
        rungs.append(ReasoningStripRecovery(log_tag="CHATGPT_OAUTH_STREAM").rung())
        return RecoveryLadder(tuple(rungs))

    def _rewrite_without_structured_output(
        self, error: Exception, body: dict[str, Any]
    ) -> dict[str, Any] | None:
        evidence = classify_structured_output_refusal(error, wire_field="text.format")
        if evidence is None:
            return None
        retry = apply_responses_structured_output_fallback(body)
        if retry is None:
            return None
        logger.warning(
            "CHATGPT_OAUTH_STREAM: retrying without text.format (prompt fallback) -- "
            "upstream refused it: {}",
            evidence,
        )
        return retry

    def _remember_structured_output_refusal(self, model: str, *, evidence: str) -> None:
        if self._recovery_memory.remember_structured_output_refusal(
            model, evidence=evidence
        ):
            logger.warning(
                "CHATGPT_OAUTH_STREAM: {} refuses text.format -- later requests "
                "use prompt instruction fallback",
                model,
            )

    def _tool_name_max_length(self) -> int | None:
        """The longest tool name this backend accepts, or ``None`` for no limit.

        Declared: none. Learned: the number this backend stated in a refusal
        MCC recovered from (``responses_tool_name_max_length``, provider-wide,
        30 days). ``None`` -- until the host says otherwise -- sends every
        name as the client wrote it. Read off the memory per request so a
        *Forget* reaches the very next one.
        """

        return self._recovery_memory.responses_tool_name_max_length

    def _remember_tool_name_limit(self, limit: int, evidence: str) -> None:
        """Write down a tool-name ceiling the aliased body has just proven."""

        learned = self._recovery_memory.learn_responses_tool_name_limit(
            limit, evidence=evidence
        )
        logger.warning(
            "CHATGPT_OAUTH_STREAM: this host caps tool names at {} -- later "
            "requests alias from the first try",
            learned,
        )

    def _remember_tools_max_count(self, limit: int, evidence: str) -> None:
        """Write down a tools-count ceiling the cut catalogue has just proven."""

        learned = self._recovery_memory.learn_responses_tools_max_count(
            limit, evidence=evidence
        )
        logger.warning(
            "CHATGPT_OAUTH_STREAM: this host accepts at most {} tools -- later "
            "requests are cut before the first send",
            learned,
        )

    def _remember_tool_schema_refusal(
        self, refusal: SchemaKeywordRefusal, evidence: str
    ) -> None:
        """Write down a schema refusal the swept catalogue has just proven."""

        if self._recovery_memory.remember_responses_tool_schema_refusal(
            refusal.detail, evidence=evidence
        ):
            logger.warning(
                "CHATGPT_OAUTH_STREAM: this host refuses {} in tool schemas -- "
                "later requests are swept before the first send",
                refusal.words,
            )

    def _provider_failure_override(self, error: Exception) -> ExecutionFailure | None:
        return None

    def _log_error(
        self,
        tag: str,
        req_tag: str,
        error: Exception | None,
        request_id: str | None,
    ) -> None:
        if error is None:
            logger.error("{}_ERROR:{} transport error", tag, req_tag)
            return
        if self._config.log_api_error_tracebacks:
            logger.error(
                "{}_ERROR:{} exc_type={}\n{}",
                tag,
                req_tag,
                type(error).__name__,
                redacted_exception_traceback(error),
            )
        else:
            logger.error(
                "{}_ERROR:{} exc_type={} cause_types={}",
                tag,
                req_tag,
                type(error).__name__,
                ",".join(exception_cause_types(error)),
            )
