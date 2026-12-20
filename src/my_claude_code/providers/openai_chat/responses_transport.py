"""The Responses surface, for a provider whose other surface is the OpenAI SDK.

The OpenAI SDK client this family is built on knows one endpoint --
``chat.completions.create`` -- and a profile's ``base_url`` is a prefix, not a
path, so there has never been a way to send this family's request anywhere
else. This module is the second door: a small raw-``httpx`` sender that posts
to ``{base_url}/responses`` and hands the SSE stream to
:mod:`my_claude_code.providers.openai_responses`, the protocol translation
``chatgpt_oauth`` has been using since 4.x.

Three things it must get exactly right, all of them measured against a capture
of the real ``opencode-ai@1.18.30`` CLI taken on 2026-09-11
(``tests/contracts/opencode_reference_responses_request.json``):

* **the same identity.** The five ``x-opencode-*``/``User-Agent`` headers ride
  on this request exactly as they ride on the Chat Completions one; the
  capture shows the CLI sending them on ``/responses`` too, and the free-tier
  gate that refuses a request without them sits in front of both endpoints.
* **the session id is also the cache key.** The CLI sets
  ``prompt_cache_key`` to the value of its session header, which is where that
  header earns its keep -- it is what makes turn two of a conversation hit the
  vendor's prompt cache. Read off the declared identity, never off a literal
  header name.
* **failures look like the SDK's.** An ``httpx.HTTPStatusError`` carrying the
  real response is what every matcher in ``providers/recovery`` already knows
  how to read, so classification, the recovery ladder and the surface rung all
  work unchanged.
"""

import re
import uuid
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import httpx
from loguru import logger

from my_claude_code.config.affinity_policy import effective_affinity_policy
from my_claude_code.config.marketplaces import MarketplaceDialect
from my_claude_code.config.settings import (
    configured_responses_carrier_replay,
    configured_responses_parallel_tool_calls,
    configured_responses_plaintext_replay,
)
from my_claude_code.core.anthropic.conversion import empty_system_messages_marker
from my_claude_code.core.anthropic.models import MessagesRequest
from my_claude_code.core.anthropic.openai_tool_names import EMPTY_TOOL_CATALOGUE
from my_claude_code.core.anthropic.streaming import AnthropicStreamLedger
from my_claude_code.core.anthropic.structured_output import (
    apply_responses_structured_output_fallback,
    disables_parallel_tool_use,
)
from my_claude_code.core.client_fingerprint import current_fingerprint
from my_claude_code.core.generation_rate import GenerationClock
from my_claude_code.core.openai_responses import (
    CARRIER_PROTOCOL_RESPONSES,
    ReplayOrigin,
    connection_id,
    normalise_endpoint,
)
from my_claude_code.core.reasoning import (
    EFFORT_BY_VALUE,
    ReasoningAdaptationKind,
    ReasoningDialect,
    ReasoningEffort,
    ReasoningPolicy,
    narrow_dialect_by_rejections,
    nearest_effort,
)
from my_claude_code.core.upstream_ladder import note_recovery_rung, note_response_head
from my_claude_code.core.wire_capture import (
    record_reasoning_adaptation,
    record_response_shape,
    record_wire_request,
    start_response_shape,
)
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.failure_policy import classify_provider_failure
from my_claude_code.providers.http import error_response_headers, read_error_body
from my_claude_code.providers.openai_responses import (
    RESPONSES_TOOL_SCHEMA_DIALECT,
    ResponsesStreamConverter,
    ToolSchemaDialect,
    alias_responses_body_tool_names,
    build_responses_passthrough_body,
    build_responses_request_body,
    history_carrier_marker,
    history_plaintext_marker,
    history_thinking_marker,
    iter_responses_sse_events,
    note_carrier_shape,
    note_responses_event_shape,
    note_responses_generation_delta,
    responses_tool_name_codec,
)
from my_claude_code.providers.proxy_keepalive import leg_pool_kwargs
from my_claude_code.providers.rate_limit import ProviderRateLimiter
from my_claude_code.providers.raw_upstream import (
    DOOR_REFUSAL,
    DOOR_RESPONSES_TRANSPORT,
    capture_enabled,
    emit,
    refusal_line,
)
from my_claude_code.providers.recovery import (
    RUNG_STRUCTURED_OUTPUT,
    RUNG_TOOL_NAME_LENGTH,
    RUNG_TOOL_SCHEMA,
    RUNG_TOOLS_COUNT,
    RecoveryMemory,
    SchemaKeywordRefusal,
    ToolSchemaRecovery,
    ToolsCountRecovery,
    apply_learned_tool_schema_refusals,
    apply_tools_max_count,
    classify_structured_output_refusal,
    clone_body_without_reasoning_field,
    clone_body_without_tool_choice,
    complaint_evidence_snippet,
    complaint_is_about_the_body,
    complaint_refuses_a_replayed_reasoning_item,
    effective_tools_max_count,
    input_carries_reasoning_items,
    is_bad_request,
    is_tool_choice_auto_only,
    merge_tool_schema_markers,
    merge_tools_trimmed_markers,
    refusal_from_detail,
    rejected_effort_values,
    rejected_reasoning_field,
    rejected_tool_name_max_length,
    tool_schema_recovery,
    tools_count_recovery,
    upstream_complaint,
)
from my_claude_code.providers.socks_deadline import bound_socks_handshake

from .cache_affinity import (
    CacheAffinitySpec,
    ResolvedAffinity,
    SessionIdentitySpec,
    resolve_affinity_for_surface,
    resolve_affinity_value,
    session_identity_headers,
)
from .client_identity import ClientIdentity, identity_headers_for_body
from .marketplace import (
    current_marketplace_attempt,
    no_offer_failure,
    record_marketplace_error_headers,
    record_marketplace_headers,
)
from .opencode_catalogue import STAND_IN_INPUT_SCHEMA
from .opencode_identity import identity_wire_record
from .request_policy import model_accepts_pdf_for_provider

#: What a surface probe asks for. Small enough that a host which answers it has
#: cost the user a rounding error, and large enough that a model with a
#: minimum-output rule still accepts it.
PROBE_MAX_OUTPUT_TOKENS = 16

#: The probe's prompt. One word, no system prompt, no tools: the question is
#: "does this endpoint serve this model at all", and anything more would be
#: asking a second question at the same time.
PROBE_PROMPT = "hi"

#: The three rungs this surface adds, named once so the ladder row, the log
#: line and the learning all agree on the word the operator reads.
#: The reasoning dialect spoken by OpenAI Responses endpoints.
RESPONSES_REASONING_DIALECT = ReasoningDialect(
    effort_values=frozenset(ReasoningEffort),
    toggle=True,
    off=False,
    adaptive=False,
    effort_field="reasoning.effort",
    toggle_field="reasoning.effort",
)

_RESPONSES_SURFACE = "responses"
_RUNG_REASONING_SUMMARY = "responses_reasoning_summary"
_RUNG_REASONING_FIELD = "reasoning_field"
_RUNG_TOOL_NAME_LENGTH = RUNG_TOOL_NAME_LENGTH
_RUNG_TOOL_CHOICE = "responses_tool_choice"
#: Shared with ``chatgpt_oauth``, which registers the same recovery on its own
#: ladder: one word for one event, whichever of the two senders paid for it.
_RUNG_TOOL_SCHEMA = RUNG_TOOL_SCHEMA
_RUNG_TOOLS_COUNT = RUNG_TOOLS_COUNT
_RUNG_STRUCTURED_OUTPUT = RUNG_STRUCTURED_OUTPUT


@dataclass(frozen=True, slots=True)
class _ResponsesLearning:
    """One fired rung: what to send now, and what to remember if it works."""

    kind: str
    body: dict[str, Any]
    value: Any
    evidence: str
    log_line: str


def _is_openai_responses_destination(provider_id: str, base_url: str) -> bool:
    """Whether a ResponsesTransport target is OpenAI/Azure/Codex-native."""
    pid = provider_id.strip().lower()
    if pid in {"openai", "azure_openai", "chatgpt_oauth"}:
        return True
    host = (urlsplit(base_url).hostname or "").strip().lower()
    return (
        host == "api.openai.com"
        or host == "chatgpt.com"
        or host.endswith(".openai.com")
        or host.endswith(".openai.azure.com")
        or host.endswith(".cognitiveservices.azure.com")
    )


def _forces_a_tool(tool_choice: Any) -> bool:
    """Whether a client's ``tool_choice`` asks for anything but ``auto``.

    Read off the *Anthropic* request rather than the built body, because that
    is what decides whether a body is built with the field at all. ``None`` and
    an explicit ``auto`` are the same instruction as omission.
    """

    if tool_choice is None:
        return False
    if isinstance(tool_choice, dict):
        return tool_choice.get("type") not in {None, "auto"}
    return tool_choice != "auto"


def _next_responses_recovery(
    request: MessagesRequest,
    error: Exception,
    body: Mapping[str, Any],
    used: set[str],
    tool_catalogue: Mapping[str, str] = EMPTY_TOOL_CATALOGUE,
) -> _ResponsesLearning | None:
    """The next rewrite this refusal calls for, or ``None`` to raise it.

    A free function because it holds no state: the rungs read the host's own
    words and the body in hand, and ``used`` -- owned by the caller, one set
    per request -- is what makes each rung fire at most once. Concurrent
    requests through one transport therefore never share a rung budget.
    """

    if _RUNG_TOOL_SCHEMA not in used:
        # First, and not merely by convention. This is the one refusal of the
        # three that carries a machine-readable verdict (``code:
        # invalid_json_schema``), and it is the one that can be *mistaken* for
        # another: a schema path ending ``$.properties.name.maxLength`` names
        # the ``name`` parameter and talks about length, which is exactly what
        # ``rejected_tool_name_max_length`` reads -- and that matcher falls
        # back to 64 when it finds no number, so it would answer a schema
        # refusal by aliasing every tool name and fixing nothing. Neither of
        # the other two matchers can produce this code, so the order is total.
        schema = tool_schema_recovery(error, body)
        if schema is not None:
            used.add(_RUNG_TOOL_SCHEMA)
            return _ResponsesLearning(
                kind=_RUNG_TOOL_SCHEMA,
                body=schema.body,
                value=schema,
                evidence=schema.evidence,
                log_line=schema.log_line,
            )
    if _RUNG_TOOLS_COUNT not in used:
        # Second: a count the host *stated*, with its own machine-readable
        # code (``array_above_max_length``), and one neither neighbour can
        # read -- the schema matcher refuses it outright and the name-length
        # matcher needs the word ``name``. Before the name-length rung all the
        # same, so a cut catalogue is what any later aliasing sees.
        count = tools_count_recovery(error, body)
        if count is not None:
            used.add(_RUNG_TOOLS_COUNT)
            return _ResponsesLearning(
                kind=_RUNG_TOOLS_COUNT,
                body=count.body,
                value=count,
                evidence=count.evidence,
                log_line=count.log_line,
            )
    if _RUNG_TOOL_NAME_LENGTH not in used:
        stated = rejected_tool_name_max_length(error)
        if stated is not None:
            codec = responses_tool_name_codec(request, stated, tool_catalogue)
            retry = (
                alias_responses_body_tool_names(dict(body), codec)
                if codec is not None
                else None
            )
            if retry is not None:
                used.add(_RUNG_TOOL_NAME_LENGTH)
                return _ResponsesLearning(
                    kind=_RUNG_TOOL_NAME_LENGTH,
                    body=retry,
                    value=stated,
                    evidence=complaint_evidence_snippet(upstream_complaint(error)),
                    log_line=(
                        f"host states tool names must be at most {stated} characters"
                    ),
                )
    if _RUNG_TOOL_CHOICE not in used and is_tool_choice_auto_only(error):
        retry = clone_body_without_tool_choice(dict(body))
        if retry is not None:
            used.add(_RUNG_TOOL_CHOICE)
            return _ResponsesLearning(
                kind=_RUNG_TOOL_CHOICE,
                body=retry,
                value=True,
                evidence=complaint_evidence_snippet(upstream_complaint(error)),
                log_line="host states only tool_choice=auto is supported",
            )
    if _RUNG_STRUCTURED_OUTPUT not in used:
        evidence = classify_structured_output_refusal(error, wire_field="text.format")
        if evidence is not None:
            retry = apply_responses_structured_output_fallback(dict(body))
            if retry is not None:
                used.add(_RUNG_STRUCTURED_OUTPUT)
                return _ResponsesLearning(
                    kind=_RUNG_STRUCTURED_OUTPUT,
                    body=retry,
                    value=True,
                    evidence=evidence,
                    log_line="host rejects text.format (prompt fallback)",
                )
    if _RUNG_REASONING_SUMMARY not in used and is_bad_request(error):
        reasoning_block = body.get("reasoning")
        if isinstance(reasoning_block, Mapping) and "summary" in reasoning_block:
            complaint = upstream_complaint(error)
            lowered = complaint.lower()
            names_summary = bool(
                re.search(r"\breasoning\.summary\b", lowered)
                or (
                    re.search(r"\bsummary\b", lowered)
                    and not re.search(r"\beffort\b", lowered)
                )
            )
            if names_summary:
                retry = dict(body)
                updated_reasoning = dict(reasoning_block)
                updated_reasoning.pop("summary", None)
                if updated_reasoning:
                    retry["reasoning"] = updated_reasoning
                else:
                    retry.pop("reasoning", None)
                used.add(_RUNG_REASONING_SUMMARY)
                return _ResponsesLearning(
                    kind=_RUNG_REASONING_SUMMARY,
                    body=retry,
                    value=("reasoning.summary", frozenset(), True),
                    evidence=complaint_evidence_snippet(complaint),
                    log_line="host rejects reasoning.summary",
                )
    if _RUNG_REASONING_FIELD not in used:
        stripped = rejected_reasoning_field(error, body)
        if stripped is not None:
            retry = clone_body_without_reasoning_field(dict(body), stripped)
            if retry is not None:
                used.add(_RUNG_REASONING_FIELD)
                complaint = upstream_complaint(error)
                if complaint_is_about_the_body(complaint, stripped):
                    values: frozenset[str] = frozenset()
                    record = False
                else:
                    values = frozenset(rejected_effort_values(error, body, stripped))
                    record = True
                return _ResponsesLearning(
                    kind=_RUNG_REASONING_FIELD,
                    body=retry,
                    value=(stripped, values, record),
                    evidence=complaint_evidence_snippet(complaint),
                    log_line=f"host rejected {stripped!r}",
                )
    return None


class ResponsesTransport:
    """One provider's client for the Responses surface.

    Built lazily and only by a profile that declares the surface, so a provider
    that will never use it never constructs an HTTP client for it.
    """

    def __init__(
        self,
        config: ProviderConfig,
        *,
        base_url: str,
        provider_name: str,
        identity: ClientIdentity | None,
        api_key: str | None,
        rate_limiter: ProviderRateLimiter,
        api_key_provider: Any | None = None,
        tool_name_max_length: int | None = None,
        tool_catalogue_for_request: (
            Callable[[MessagesRequest], Mapping[str, str]] | None
        ) = None,
        memory: RecoveryMemory | None = None,
        tool_schema_dialect: ToolSchemaDialect = RESPONSES_TOOL_SCHEMA_DIALECT,
        marketplace: MarketplaceDialect | None = None,
        provider_id: str = "",
        cache_affinity: CacheAffinitySpec | None = None,
        session_identity: SessionIdentitySpec | None = None,
    ) -> None:
        self._config = config
        # The price marketplace this host is (7.109.0), or ``None`` -- every
        # host but InferHub -- for which every header set, every send and
        # every failure below is exactly 7.108.0's.
        self._marketplace = marketplace
        self._declared_tool_name_max_length = tool_name_max_length
        # What this host's validator refuses in a tool schema. The Responses
        # default unless the profile declared another vocabulary -- never
        # absent, because the seam it feeds is not optional: a Responses host
        # that could be built without it is how the lookaround 400 comes back.
        self._tool_schema_dialect = tool_schema_dialect
        # Which tool spellings this host wants for one model, or ``None`` for
        # a host with no catalogue of its own -- which is every host but
        # OpenCode's free tier, and is why a transport built without it sends
        # exactly the bytes it sent before 7.28.0. A callable rather than a
        # mapping because the answer is per *request*: the profile that
        # declares it fronts paid models too, and those are entitled to their
        # own tool names; and since 7.49.1 which client's spellings apply is
        # read off the request's own tool names.
        self._tool_catalogue_for_request = tool_catalogue_for_request
        # The third door's copy of the response-header seam (8.4.0). Same
        # contract as the Anthropic-Messages family's and as this family's Chat
        # Completions side: it sees the response headers of every upstream call
        # made here, and it is ``None`` until somebody installs one -- which is
        # every provider on a stock install, so nothing about a Responses send
        # changes.
        self._response_observer: Callable[[Mapping[str, str], int], None] | None = None
        # What this host has taught MCC about its own Responses validator.
        # A bare transport (a unit test, an embedded use) gets an unpersisted
        # memory and behaves exactly as one built before 7.23.0 did: nothing
        # has been learned, so nothing is applied.
        self._memory = memory if memory is not None else RecoveryMemory()
        self._rate_limiter = rate_limiter
        self._base_url = base_url.rstrip("/")
        self._provider_name = provider_name
        # The catalogue id (``opencode``, ``opencode_go``), which is what a
        # carrier's ``origin.provider`` records (8.16.0). ``_provider_name`` is
        # the profile's log label (``OPENCODE``) and is a display word, not an
        # identity: two profiles share one label. Empty -- a bare transport
        # built by a test -- falls back to the label, which is stable for that
        # instance and therefore still a usable match key.
        self._provider_id = provider_id or provider_name
        self._identity = identity
        self._cache_affinity = cache_affinity
        # The provider session-identity header (8.88.0). ``None`` -- every
        # profile but Command Code's -- adds nothing to any send below.
        self._session_identity = session_identity
        self._api_key = api_key
        self._api_key_provider = api_key_provider
        self._client = bound_socks_handshake(
            httpx.AsyncClient(
                proxy=config.proxy or None,
                timeout=httpx.Timeout(
                    config.http_read_timeout,
                    connect=config.http_connect_timeout,
                    read=config.http_read_timeout,
                    write=config.http_write_timeout,
                ),
                # A proxied chain leg's keep-alive (7.94.0); nothing otherwise.
                **leg_pool_kwargs(config.http_keepalive_expiry),
            )
        )

    @property
    def tool_name_max_length(self) -> int | None:
        """The longest tool name this host accepts, or ``None`` for no limit.

        **The one resolver.** Declared first -- the profile's
        ``responses_tool_name_max_length``, which ``opencode`` and
        ``opencode_go`` set to 64 -- and otherwise whatever this host *stated*
        in a rejection and MCC wrote down. Never inferred from a model id or a
        provider name.

        It decides whether the body carries aliases and, with the same value,
        whether the stream decodes them. The two must agree or the model's
        call comes back under a name the client never sent, which is why both
        read this one property and why a learned limit is indistinguishable
        from a declared one everywhere below it.
        """

        if self._declared_tool_name_max_length is not None:
            return self._declared_tool_name_max_length
        return self._memory.responses_tool_name_max_length

    def tools_max_count(self) -> tuple[int | None, str]:
        """The most tools one body may carry here, and where that came from.

        The smaller of the declared dialect's number and the one this host
        stated in a 400 and MCC wrote down; ``(None, "")`` -- every host
        until one says otherwise -- means no cap. Read off the memory on every
        send, so a *Forget* on the Models page reaches the very next request.
        """

        cap, source = effective_tools_max_count(
            self._tool_schema_dialect.tools_max_count,
            self._memory.responses_tools_max_count,
        )
        if source == "declared":
            return cap, f"declared {self._tool_schema_dialect.name} dialect"
        if source == "learned":
            return cap, "learned from this host"
        return cap, ""

    def tool_catalogue(self, request: MessagesRequest) -> Mapping[str, str]:
        """This host's own tool spellings for one request.

        Resolved in one place for the same reason
        :attr:`tool_name_max_length` is: the body encoder and the stream
        decoder must be handed the same answer or the model's call comes back
        under a name the client never sent.
        """

        if self._tool_catalogue_for_request is None:
            return EMPTY_TOOL_CATALOGUE
        return self._tool_catalogue_for_request(request)

    @property
    def url(self) -> str:
        """The one endpoint this transport posts to."""

        return f"{self._base_url}/responses"

    async def aclose(self) -> None:
        """Release the HTTP client."""

        await self._client.aclose()

    async def _credential(self) -> str:
        """The bearer this request carries, honouring a rotating provider."""

        if self._api_key_provider is not None:
            return await self._api_key_provider()
        return self._api_key or ""

    def _headers(self, body: Mapping[str, Any]) -> dict[str, str]:
        """Authorization, content type, and the declared identity -- in order."""

        headers = {
            "Content-Type": "application/json",
        }
        headers.update(self.identity_headers(body))
        if self._marketplace is not None:
            # 7.109.0: the attempt's ceiling, after the identity.
            attempt = current_marketplace_attempt()
            if attempt is not None:
                headers.update(attempt.headers)
        return headers

    def identity_headers(self, body: Mapping[str, Any]) -> dict[str, str]:
        """The complete declared identity for one outbound Responses body.

        The constant half and the per-request half, in the order the identified
        client emits them. ``input`` stands in for ``messages`` so the same
        conversation-key derivation serves both surfaces; a conversation the
        inbound client named already supplies the key and never reaches it.
        """

        if self._identity is None:
            return {}
        constant = self._identity.default_headers()
        inbound = current_fingerprint()
        varying = identity_headers_for_body(
            self._identity,
            {"messages": body.get("input")},
            inbound.session_id,
            inbound_sessions=inbound.opencode_session_ids,
        )
        merged = {**constant, **varying}
        return {name: merged[name] for name in self._identity.order if name in merged}

    def _prompt_cache_key(self, headers: Mapping[str, str]) -> str | None:
        """The session id, read off the declared identity rather than a literal."""

        if self._identity is None or self._identity.session_header is None:
            return None
        return headers.get(self._identity.session_header)

    def replay_origin(self, model: str) -> ReplayOrigin | None:
        """This host as the five strings a carrier is bound to (8.16.0).

        ``None`` when the operator has not turned ``RESPONSES_CARRIER_REPLAY``
        on, which is what keeps every body byte-identical to 8.15.1: the origin
        *is* the switch, and the builder runs no carrier pass without one.

        ``None`` too while this model's host is known to refuse a replayed
        ``reasoning`` item. That is the learned net, and it is read here rather
        than inside the builder so the answer reaches both the body and the
        converter from one place: a host that refused once is never offered a
        carrier again until the fact expires or the operator forgets it.

        ``connection`` is the **account**, never the credential. The transport
        holds the provider's configured API key, which is the account identity
        for an API-key host; a rotating credential provider is deliberately not
        consulted, because the value it would return changes per call and a
        connection that moves cannot match anything. ``""`` -- a stable
        constant -- is the answer when no configured key exists, exactly as
        :func:`~my_claude_code.core.openai_responses.carrier.connection_id`
        documents.
        """

        if not configured_responses_carrier_replay():
            return None
        if self._memory.responses_reasoning_item_refused_for(model):
            return None
        return ReplayOrigin(
            provider=self._provider_id,
            protocol=CARRIER_PROTOCOL_RESPONSES,
            endpoint=normalise_endpoint(self._base_url),
            connection=connection_id(self._api_key or ""),
            model=model,
        )

    def plaintext_replay(self, model: str) -> bool:
        """Whether this request may replay readable reasoning as a summary (8.17.0).

        The operator's ``RESPONSES_PLAINTEXT_REPLAY``, minus what this model's
        host has been proven to refuse.

        ``False`` when the setting is off, which is what keeps every body
        byte-identical to 8.16.3: the builder runs no plaintext pass without
        it.

        ``False`` too while this model's host is known to refuse a replayed
        ``reasoning`` item -- the **same** fact :meth:`replay_origin` reads, and
        deliberately not a second one. A host that refuses a ``reasoning`` input
        item is refusing the *item type*, not the payload, and both paths send
        that item type. The cost is stated where the fact is declared: a host
        that refuses only summary items also loses carriers for the fact's TTL,
        and this setting is the operator's escape hatch.

        Read here rather than inside the builder so the answer reaches the body
        from one place, exactly as :meth:`replay_origin` does.
        """

        if not configured_responses_plaintext_replay():
            return False
        return not self._memory.responses_reasoning_item_refused_for(model)

    def _remember_refused_reasoning_item(
        self, error: Exception, body: Mapping[str, Any]
    ) -> None:
        """Learn, from the host's own 400, that it will not take an item back.

        Called on every failed try, before the recovery ladder is consulted, so
        it can neither add a retry nor change one: what it writes changes the
        *next* request's ``input``, never this one's.

        Three conditions, all of them evidence and none of them a guess:

        * the host answered a request-validation rejection (400/422);
        * its words are located in the ``input`` array (``input[3]``) and name
          a reasoning item -- which rules out the opposite complaint, a top-level
          ``reasoning`` field refusal the strip ladder already answers;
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
        learned = self._memory.remember_responses_reasoning_item_refusal(
            model, evidence=complaint_evidence_snippet(complaint)
        )
        if learned:
            logger.warning(
                "{}_RESPONSES: {} refused a replayed reasoning item; later "
                "requests to it leave the client's carriers out, as every "
                "release before 8.16.0 did: {}",
                self._provider_name,
                model,
                complaint_evidence_snippet(complaint),
            )

    def reasoning_dialect(self, model_id: str) -> ReasoningDialect:
        """Return the Responses dialect narrowed by surface-scoped rejections."""
        rejections = (
            self._memory.rejections_for(model_id, surface=_RESPONSES_SURFACE) or {}
        )
        value_rejections = self._memory.rejected_values_for(
            model_id, surface=_RESPONSES_SURFACE
        )
        if not rejections and not value_rejections:
            return RESPONSES_REASONING_DIALECT
        return narrow_dialect_by_rejections(
            RESPONSES_REASONING_DIALECT, rejections, value_rejections
        )

    def build_body(
        self,
        request: MessagesRequest,
        *,
        reasoning: ReasoningPolicy,
        max_output_tokens: int | None,
        extra_body: Mapping[str, Any] | None = None,
        wire_notes: dict[str, str] | None = None,
        affinity: ResolvedAffinity | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Build one Responses body and the headers that will carry it.

        Returned together because they are not independent: the cache key in
        the body is the session id in the headers, and computing them apart is
        how they would drift.

        ``wire_notes`` receives what this host's declared schema dialect took
        out of the tools; hand the same mapping to :meth:`stream` so it is
        recorded beside the body it describes.

        ``affinity`` (8.89.0) is the affinity/session declaration resolved once
        for this logical request on the Responses surface; ``None`` resolves it
        from the shared per-provider policy now.

        Both learned refusals are applied here rather than paid for again: a
        stated tool-name ceiling aliases from the first try, and a model proven
        to take only ``auto`` never has a forced ``tool_choice`` built into its
        body at all. A host that has refused nothing gets the body it has
        always got.
        """

        effective_affinity = (
            affinity
            if affinity is not None
            else resolve_affinity_for_surface(
                self._provider_id,
                "responses",
                policy=effective_affinity_policy(self._provider_id),
                dedicated_affinity=self._cache_affinity,
                dedicated_session=self._session_identity,
            )
        )
        envelope = request.responses_envelope
        has_envelope = isinstance(envelope, Mapping)
        effective_parallel_tool_calls = configured_responses_parallel_tool_calls()
        if has_envelope and isinstance(envelope.get("parallel_tool_calls"), bool):
            effective_parallel_tool_calls = envelope["parallel_tool_calls"]
        if disables_parallel_tool_use(request.tool_choice):
            effective_parallel_tool_calls = False
        openai_destination = _is_openai_responses_destination(
            self._provider_id, self._base_url
        )

        if openai_destination and has_envelope and "input" in envelope:
            body = build_responses_passthrough_body(
                request,
                reasoning=reasoning,
                store=False,
                stream=True,
                parallel_tool_calls=effective_parallel_tool_calls,
                max_output_tokens=max_output_tokens,
                tool_name_max_length=self.tool_name_max_length,
                tool_catalogue=self.tool_catalogue(request),
                include_tool_choice=not self._tool_choice_refused(request),
                tool_schema_dialect=self._tool_schema_dialect,
                wire_notes=wire_notes,
                origin=self.replay_origin(request.model),
                plaintext_replay=self.plaintext_replay(request.model),
                accepts_documents=model_accepts_pdf_for_provider(
                    self._provider_id, request.model
                ),
                allow_truncation=True,
                extra_body=extra_body,
            )
        else:
            body = build_responses_request_body(
                request,
                reasoning=reasoning,
                store=False,
                stream=True,
                # 8.15.0: the adapter-level switch, read here so a dashboard save
                # reaches the next request. Before it, this line hard-coded
                # ``False``. The same setting serves the ChatGPT subscription
                # (``providers/chatgpt_oauth/conversion.py``): it is a property of
                # the Responses protocol, not of one host.
                parallel_tool_calls=effective_parallel_tool_calls,
                max_output_tokens=max_output_tokens,
                extra_body=extra_body,
                tool_name_max_length=self.tool_name_max_length,
                tool_catalogue=self.tool_catalogue(request),
                include_tool_choice=not self._tool_choice_refused(request),
                tool_schema_dialect=self._tool_schema_dialect,
                wire_notes=wire_notes,
                # 8.16.0: the host this body is about to be sent to, or ``None``
                # when the operator has not turned carrier replay on. Both this and
                # ``stream``'s converter read the same value, so a carrier minted
                # here can only ever be replayed to this host, account and model.
                origin=self.replay_origin(request.model),
                # 8.17.0: the operator's plaintext switch, minus what this model's
                # host has been proven to refuse. Its own setting, not the
                # carrier's: an operator whose host rejects a summary item can turn
                # this off and keep carriers.
                plaintext_replay=self.plaintext_replay(request.model),
                apply_responses_sidecars=has_envelope,
                allow_openai_responses_sidecars=openai_destination,
                accepts_documents=model_accepts_pdf_for_provider(
                    self._provider_id, request.model
                ),
            )
        dialect = self.reasoning_dialect(request.model)
        surface_rejections = (
            self._memory.rejections_for(request.model, surface=_RESPONSES_SURFACE) or {}
        )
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
                if "reasoning.summary" in surface_rejections:
                    reasoning_block.pop("summary", None)
                if not reasoning_block:
                    body.pop("reasoning", None)
        headers = self._headers(body)
        cache_key = self._prompt_cache_key(headers)
        if cache_key:
            body["prompt_cache_key"] = cache_key
        elif (
            openai_destination
            and has_envelope
            and isinstance(envelope.get("prompt_cache_key"), str)
            and envelope["prompt_cache_key"]
        ):
            body["prompt_cache_key"] = envelope["prompt_cache_key"]
        affinity_spec = effective_affinity.cache_affinity
        if (
            self._identity is None
            and affinity_spec is not None
            and affinity_spec.is_active()
        ):
            # 8.91.0: the opt-in incoming session value (validated, digest
            # fallback) or the digest; one value for the body field and the
            # configured header, so the two cannot disagree.
            aff_digest = resolve_affinity_value(affinity_spec, request)
            if aff_digest:
                if affinity_spec.send_body_key:
                    body.setdefault(affinity_spec.body_key, aff_digest)
                if affinity_spec.header_name:
                    headers[affinity_spec.header_name] = aff_digest
        # The declared provider session-identity header (8.88.0), or the
        # generic per-provider one from the shared policy (8.89.0): one header
        # name, derived from this same request object the body was built from.
        # ``None`` when neither declares one, and a valid header already in the
        # mapping is never overwritten.
        session_headers = session_identity_headers(
            effective_affinity.session_identity, request, existing_headers=headers
        )
        if session_headers is not None:
            headers = session_headers
        return body, headers

    def _learned_schema_refusals(self) -> tuple[SchemaKeywordRefusal, ...]:
        """Every schema-keyword class this host has been proven to refuse.

        Read off the memory on every send rather than captured once, so a
        *Forget* on the Models page reaches the very next request -- the store
        rebuilds the memory in place, and a transport holding its own copy
        would keep sweeping a keyword nobody believes in any more.
        """

        return tuple(
            refusal
            for detail in self._memory.responses_tool_schema_details()
            if (refusal := refusal_from_detail(detail)) is not None
        )

    def _tool_choice_refused(self, request: MessagesRequest) -> bool:
        """Whether this model has been proven to accept only ``auto``.

        A client that forced a tool still gets a correct answer: the Responses
        default *is* ``auto``, so the model is free to call the tool and
        normally does. If it calls a different one or none at all, that is the
        model's behaviour rather than MCC's -- and the marker
        :meth:`_note_dropped_tool_choice` writes is what makes the difference
        visible in the request log instead of mysterious.
        """

        if not self._memory.responses_tool_choice_refused(request.model):
            return False
        return _forces_a_tool(request.tool_choice)

    def _note_dropped_tool_choice(self, model: str) -> dict[str, str]:
        """The wire marker for a ``tool_choice`` this host would have refused.

        Returned as a mapping to merge into ``record_wire_request`` rather
        than written here, so it lands in the same ``params.wire`` record as
        the body it describes and can never be recorded for a request that was
        not actually sent.
        """

        learned = self._memory.responses_tool_choice_learned_on(model)
        return {
            "tool_choice_dropped": (
                "this model accepts only auto"
                + (f" (learned {learned})" if learned else "")
            )
        }

    def set_response_observer(
        self, observer: Callable[[Mapping[str, str], int], None] | None
    ) -> None:
        """Watch every upstream response's headers. See ``__init__``."""

        self._response_observer = observer

    def _observe_response(
        self, headers: Mapping[str, str] | None, status_code: int
    ) -> None:
        """Hand one response's headers to the observer, if one is installed.

        Guarded for the same reason its Chat Completions twin is: this runs in
        the read path of a live request, and a callback that raises must cost
        the observation and nothing else.
        """

        observer = self._response_observer
        if observer is None:
            return
        if headers is None:
            return
        try:
            observer(headers, status_code)
        except Exception:
            return

    async def send(
        self, body: Mapping[str, Any], headers: Mapping[str, str]
    ) -> httpx.Response:
        """POST one body, raising the SDK-shaped error every matcher reads.

        A streaming response is returned with its body still open; the caller
        owns closing it. A refusal is read whole, closed here, and re-raised as
        an :class:`httpx.HTTPStatusError` carrying the real response -- which is
        what lets ``upstream_error_payload`` parse the host's own words rather
        than MCC's wording of them.
        """

        sent = dict(headers)
        sent["Authorization"] = f"Bearer {await self._credential()}"
        streaming = bool(body.get("stream"))
        request = self._client.build_request(
            "POST", self.url, headers=sent, json=dict(body)
        )
        response = await self._client.send(request, stream=streaming)
        # 8.4.0: the same point as ``AnthropicMessagesProvider._open_stream``'s
        # seam -- the response has landed and nothing has read it yet -- and
        # only when somebody installed an observer, so a host with none sends
        # and reads exactly what it always did. A refusal is handed over too:
        # a 429's headers carry a rate-limit reading like any other's.
        if self._response_observer is not None:
            self._observe_response(response.headers, response.status_code)
        if response.status_code >= 400:
            # Raw first, decoded second, and the status raised whatever the
            # decode did. See ``providers/http.read_error_body``: an edge that
            # labels a refusal ``gzip`` when it is not used to raise
            # ``DecodingError`` here, one frame before the status existed, and
            # 293 refusals by the host were filed as faults of the model.
            error = await read_error_body(response)
            await response.aclose()
            note_response_head(error.head)
            # 8.8.0: the refusal's own bytes, whole, in the raw log only.
            if capture_enabled():
                for line in refusal_line(DOOR_REFUSAL, response.status_code, error.raw):
                    emit(line)
            raise httpx.HTTPStatusError(
                f"{self._provider_name} Responses API error {response.status_code}",
                request=request,
                response=httpx.Response(
                    response.status_code,
                    headers=error_response_headers(response.headers),
                    content=error.content,
                    request=request,
                ),
            )
        if not streaming:
            await response.aread()
        return response

    async def probe(
        self,
        model_id: str,
        *,
        free_tier_tools: Sequence[tuple[str, str]] = (),
    ) -> None:
        """Ask this endpoint whether it serves one model, as cheaply as possible.

        Returns on success and raises whatever the host answered otherwise, so
        the caller can tell "the other surface works" from "both are broken"
        without this function having an opinion about either.

        ``free_tier_tools`` is non-empty only for a free-tier model behind a
        gate that refuses a non-streaming, tool-less body (7.92.3). The probe
        then streams and carries those tools -- the shape the gate admits --
        and reads the stream to its end, discarding it. Empty, the body is
        byte-for-byte the one every earlier release sent.
        """

        body: dict[str, Any] = {
            "model": model_id,
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": PROBE_PROMPT}],
                }
            ],
            "store": False,
            "stream": bool(free_tier_tools),
            "max_output_tokens": PROBE_MAX_OUTPUT_TOKENS,
        }
        if free_tier_tools:
            body["tools"] = [
                {
                    "type": "function",
                    "name": name,
                    "description": text,
                    "parameters": dict(STAND_IN_INPUT_SCHEMA),
                }
                for name, text in free_tier_tools
            ]
        probe_headers = self._headers(body)
        probe_session_headers = session_identity_headers(
            self._session_identity, body, existing_headers=probe_headers
        )
        if probe_session_headers is not None:
            probe_headers = probe_session_headers
        response = await self.send(body, probe_headers)
        try:
            if free_tier_tools:
                async for _chunk in response.aiter_bytes():
                    pass
        finally:
            await response.aclose()

    async def _send_with_recovery(
        self,
        request: MessagesRequest,
        *,
        body: Mapping[str, Any],
        headers: Mapping[str, str],
        surface_label: str,
        request_id: str | None,
        wire_notes: Mapping[str, str] | None = None,
        affinity: ResolvedAffinity | None = None,
    ) -> httpx.Response:
        """Send one body, answering the two refusals this surface can recover.

        The same contract every rung in ``providers/recovery/ladder.py`` has:
        one rewrite per rung per request, the host's own words as the only
        trigger, and a rejection nothing recognises raised exactly as it was.
        A host that keeps refusing after its own stated fix fails visibly on
        the second try -- ``used`` is never cleared, so there is no loop.

        Placement inside the transport rather than beside the Chat
        Completions ladder is not a second ladder: both rungs are statements
        about a *Responses body* -- a ``tools`` catalogue and a
        ``tool_choice`` in the Responses spelling -- and neither can be
        applied to a Chat Completions body at all. The refusal has also never
        been demonstrated on Chat Completions (the 1,040 logged 400s and the
        2026-09-17 probe are all ``/zen/v1/responses``), and the scope rule
        for this project is to fix the path where it is broken.

        Ordering, and why the two rungs are in this order: tool-name length is
        a number the host *stated*, exactly the evidence class the output-cap
        rung sits first for, while ``tool_choice`` is the more destructive
        rewrite -- it removes an instruction the client gave. Narrowest and
        most certain first is the ladder's own rule, and a 400 that names
        ``tool_choice`` can never be read as a name-length complaint anyway
        (:func:`rejected_tool_name_max_length` refuses it outright), so the
        order is total rather than merely conventional.
        """

        used: set[str] = set()
        # What the rungs that have fired will teach the memory, written only
        # once a send has actually been accepted. The rule the reasoning strip
        # states and this one keeps: a rewrite that did not fix anything is not
        # evidence about the host.
        pending: list[_ResponsesLearning] = []
        # What this host has already been proven to refuse, applied before the
        # first send rather than after it: the 400 is then paid once per
        # provider instead of once per request, and the catalogue is the same
        # on every turn and after every restart -- which is what keeps the
        # vendor's implicit tools prefix cached from request two onward.
        # Identity when there is nothing to apply, so a host that has never
        # refused a schema sends exactly the bytes it always did.
        swept, learned_marker = apply_learned_tool_schema_refusals(
            body, self._learned_schema_refusals()
        )
        # Declared first, learned second: the order the two sweeps ran in.
        base_marker = merge_tool_schema_markers(wire_notes or {}, learned_marker)
        schema_marker = base_marker
        # A tools-count ceiling already known -- declared, or stated by this
        # host before -- is honoured before the first send, for the reason the
        # learned schema sweep is: the 400 is paid once per provider, and the
        # cut is deterministic, so the implicit tools prefix stays cached.
        # A shallow clone sharing the very same ``tools`` list when there is
        # no cap or the catalogue fits.
        cap, cap_source = self.tools_max_count()
        swept, count_base = apply_tools_max_count(swept, cap, cap_source)
        count_marker = count_base
        current = dict(swept)
        if self._memory.structured_output_refused(request.model):
            fallback = apply_responses_structured_output_fallback(current)
            if fallback is not None:
                current = fallback
        while True:
            identity = self.identity_headers(current)
            marker = (
                self._note_dropped_tool_choice(request.model)
                if self._tool_choice_refused(request)
                else {}
            )
            recorded_affinity = (
                affinity.cache_affinity
                if affinity is not None
                else self._cache_affinity
            )
            affinity_record = (
                {
                    "cache_affinity": {
                        recorded_affinity.header_name: headers[
                            recorded_affinity.header_name
                        ]
                    }
                }
                if (
                    self._identity is None
                    and recorded_affinity is not None
                    and recorded_affinity.header_name
                    and recorded_affinity.header_name in headers
                )
                else {}
            )
            # The commit boundary, the same one the Chat Completions path has:
            # the body is final once it is handed to the sender, and the
            # surface it was sent on is recorded beside it.
            record_wire_request(
                current,
                surface=surface_label,
                **(
                    {"client_identity": identity_wire_record(identity)}
                    if identity
                    else {}
                ),
                **affinity_record,
                **marker,
                **schema_marker,
                **count_marker,
                **history_thinking_marker(wire_notes),
                **empty_system_messages_marker(wire_notes),
                **history_carrier_marker(wire_notes),
                **history_plaintext_marker(wire_notes),
            )
            try:
                response = await self._rate_limiter.execute_with_retry(
                    self.send, body=current, headers=headers
                )
            except Exception as error:
                # 8.16.0: before the ladder, so it can neither add a retry nor
                # change one -- what it writes changes the NEXT request's input.
                self._remember_refused_reasoning_item(error, current)
                if self._marketplace is not None:
                    # 7.109.0: what the refusal said, and the one 402 that is
                    # not out of credits as the door's short 400.
                    record_marketplace_error_headers(self._marketplace, error)
                    attempt = current_marketplace_attempt()
                    refusal = no_offer_failure(
                        self._marketplace,
                        error,
                        model_id=request.model,
                        choice=None if attempt is None else attempt.choice,
                    )
                    if refusal is not None:
                        raise refusal from error
                learning = _next_responses_recovery(
                    request, error, current, used, self.tool_catalogue(request)
                )
                if learning is None:
                    # Classified here rather than left raw so a Responses
                    # refusal reaches routing as the same ``ExecutionFailure``
                    # a Chat Completions refusal does -- the fallback chain,
                    # the bench and the request log all read that one type.
                    raise classify_provider_failure(
                        error,
                        provider_name=self._provider_name,
                        request_id=request_id,
                        read_timeout_s=self._config.http_read_timeout,
                        mark_rate_limited=self._rate_limiter.extend_reactive_block,
                        cooldown=self._config.rate_limit_cooldown(),
                        mark_rate_limited_enabled=(
                            not self._config.routes_around_model
                        ),
                    ) from error
                logger.warning(
                    "{}_RESPONSES: {} -- retrying once ({})",
                    self._provider_name,
                    learning.log_line,
                    learning.evidence,
                )
                current = learning.body
                if isinstance(learning.value, ToolSchemaRecovery):
                    # Carried onto the retry row, so the modal names what the
                    # second body lost rather than leaving the operator to
                    # infer it from a rung name.
                    schema_marker = merge_tool_schema_markers(
                        base_marker, learning.value.marker
                    )
                if isinstance(learning.value, ToolsCountRecovery):
                    # Every name the retry no longer offers, on the retry row.
                    count_marker = merge_tools_trimmed_markers(
                        count_base, learning.value.marker
                    )
                pending.append(learning)
                # Carried on the *retry* row, so the ladder in the modal reads
                # "400 ... / 200 (responses_tool_choice)" and the operator can
                # see which rewrite the second body is.
                note_recovery_rung(learning.kind)
                continue
            for learned in pending:
                self._remember(request, learned)
            if self._marketplace is not None:
                record_marketplace_headers(self._marketplace, response.headers)
            return response

    def _remember(self, request: MessagesRequest, learning: _ResponsesLearning) -> None:
        """Write one rung's learning down, now that a send has proven it."""

        if isinstance(learning.value, ToolSchemaRecovery):
            recovery = learning.value
            self._memory.remember_responses_tool_schema_refusal(
                recovery.refusal.detail, evidence=learning.evidence
            )
            logger.warning(
                "{}_RESPONSES: this host refuses {} in tool schemas -- later "
                "requests are swept before the first send",
                self._provider_name,
                recovery.refusal.words,
            )
            return
        if isinstance(learning.value, ToolsCountRecovery):
            limit = self._memory.learn_responses_tools_max_count(
                learning.value.max_count, evidence=learning.evidence
            )
            logger.warning(
                "{}_RESPONSES: this host accepts at most {} tools -- later "
                "requests are cut before the first send",
                self._provider_name,
                limit,
            )
            return
        if learning.kind == _RUNG_TOOL_NAME_LENGTH:
            self._memory.learn_responses_tool_name_limit(
                int(learning.value), evidence=learning.evidence
            )
            logger.warning(
                "{}_RESPONSES: this host caps tool names at {} -- later "
                "requests alias from the first try",
                self._provider_name,
                learning.value,
            )
            return
        if learning.kind == _RUNG_STRUCTURED_OUTPUT:
            if self._memory.remember_structured_output_refusal(
                request.model, evidence=learning.evidence
            ):
                logger.warning(
                    "{}_RESPONSES: {} refuses text.format -- later requests "
                    "use prompt instruction fallback",
                    self._provider_name,
                    request.model,
                )
            return
        if learning.kind in {_RUNG_REASONING_SUMMARY, _RUNG_REASONING_FIELD}:
            field_name, values, should_record = learning.value
            if not should_record:
                return
            learned_field = (
                "reasoning.effort" if field_name == "reasoning" else field_name
            )
            if values:
                if self._memory.remember_rejected_values(
                    request.model,
                    learned_field,
                    set(values),
                    evidence=learning.evidence,
                    surface=_RESPONSES_SURFACE,
                ):
                    spelled = ", ".join(sorted(values))
                    record_reasoning_adaptation(
                        ReasoningAdaptationKind.DROPPED,
                        f"{self._provider_name} refused effort {spelled} on "
                        f"{learned_field!r} for {request.model}; later requests pick "
                        f"from the efforts that remain instead of losing "
                        f"{learned_field!r} altogether.",
                    )
                    logger.warning(
                        "{}_RESPONSES: effort {} learned as rejected for {} on {!r} -- "
                        "the channel stays",
                        self._provider_name,
                        spelled,
                        request.model,
                        learned_field,
                    )
                return
            if self._memory.remember_rejection(
                request.model,
                learned_field,
                evidence=learning.evidence,
                surface=_RESPONSES_SURFACE,
            ):
                if learned_field != "reasoning.summary":
                    record_reasoning_adaptation(
                        ReasoningAdaptationKind.SUPPRESSED,
                        f"{self._provider_name} rejected {learned_field!r} for "
                        f"{request.model}; the request was retried without it "
                        f"and this model will not be sent it again.",
                    )
                logger.warning(
                    "{}_RESPONSES: {!r} learned as rejected for {} -- later requests omit it",
                    self._provider_name,
                    learned_field,
                    request.model,
                )
            return
        if self._memory.remember_responses_tool_choice_refusal(
            request.model, evidence=learning.evidence
        ):
            logger.warning(
                "{}_RESPONSES: {} accepts only tool_choice=auto -- later "
                "requests omit the field without paying the rejection",
                self._provider_name,
                request.model,
            )

    def stream(
        self,
        request: MessagesRequest,
        *,
        input_tokens: int,
        reasoning: ReasoningPolicy,
        body: Mapping[str, Any],
        headers: Mapping[str, str],
        surface_label: str,
        request_id: str | None = None,
        wire_notes: Mapping[str, str] | None = None,
        affinity: ResolvedAffinity | None = None,
    ) -> AsyncIterator[str]:
        """Run one Responses request and yield Anthropic SSE.

        The body and headers are built by the caller (:meth:`build_body`) so
        that the surface rung can hand the *same* request to a second endpoint
        after the first refused it, rather than rebuilding one and hoping the
        two match. ``wire_notes`` is what that build recorded about the body.
        ``affinity`` (8.89.0) is the declaration :meth:`build_body` used, so
        the wire record names the same configured header.
        """

        effective_affinity = (
            affinity
            if affinity is not None
            else resolve_affinity_for_surface(
                self._provider_id,
                "responses",
                policy=effective_affinity_policy(self._provider_id),
                dedicated_affinity=self._cache_affinity,
                dedicated_session=self._session_identity,
            )
        )

        async def _run() -> AsyncIterator[str]:
            ledger = AnthropicStreamLedger(
                f"msg_{uuid.uuid4()}",
                request.model,
                input_tokens,
                log_raw_events=self._config.log_raw_sse_events,
            )
            async with self._rate_limiter.concurrency_slot():
                response = await self._send_with_recovery(
                    request,
                    body=body,
                    headers=headers,
                    surface_label=surface_label,
                    request_id=request_id,
                    wire_notes=wire_notes,
                    affinity=effective_affinity,
                )
                # Built from the ceiling the accepted body was aliased under,
                # not from the one the first try used: decoding has to undo
                # exactly the encoding that went out, and a learned limit is
                # resolved between those two moments.
                converter = ResponsesStreamConverter(
                    ledger,
                    log_raw_events=self._config.log_raw_sse_events,
                    output_reasoning=reasoning.output_enabled,
                    tool_names=responses_tool_name_codec(
                        request,
                        self.tool_name_max_length,
                        self.tool_catalogue(request),
                    ),
                    # 8.16.0: the same origin the body was built with. Both
                    # ``None`` when the setting is off, which mints nothing and
                    # leaves the stream byte-identical.
                    origin=self.replay_origin(request.model),
                    carrier_replay=configured_responses_carrier_replay(),
                )
                try:
                    shape = start_response_shape()
                    # The protocol's own ``*.delta`` events, not the converter's
                    # assembled output: answer text is buffered while think
                    # tags are parsed, so a delta released at the end was
                    # generated much earlier (7.122.2).
                    generation = GenerationClock()
                    try:
                        async for event in iter_responses_sse_events(
                            response.aiter_raw(),
                            door=DOOR_RESPONSES_TRANSPORT,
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
                    except Exception as error:
                        raise classify_provider_failure(
                            error,
                            provider_name=self._provider_name,
                            request_id=request_id,
                            read_timeout_s=self._config.http_read_timeout,
                            mark_rate_limited=self._rate_limiter.extend_reactive_block,
                            cooldown=self._config.rate_limit_cooldown(),
                            mark_rate_limited_enabled=(
                                not self._config.routes_around_model
                            ),
                        ) from error
                    finally:
                        # Recorded whatever ended the stream, including the
                        # failure the converter raises for an incomplete turn
                        # that produced nothing and for a response.failed
                        # (8.0.1). The shape is the evidence that names the
                        # attempt afterwards.
                        if shape is not None:
                            shape.note_generation(
                                generation.first_at, generation.last_at
                            )
                            note_carrier_shape(shape, converter)
                        record_response_shape(shape)
                finally:
                    await response.aclose()

        logger.debug(
            "{}_STREAM: {} on the Responses surface", self._provider_name, request.model
        )
        return _run()
