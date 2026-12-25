"""Concrete OpenAI-compatible provider and per-request stream execution."""

import asyncio
import json
import sys
import time
import uuid
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar

import httpx
from loguru import logger

from my_claude_code.application.errors import (
    ApplicationUnavailableError,
    InvalidRequestError,
)
from my_claude_code.application.marketplace import (
    MarketplaceChoice,
    check_request_cost,
    marketplace_choice,
)
from my_claude_code.application.model_metadata import (
    DeclaredModalities,
    ProviderModelDeclaration,
    ProviderModelInfo,
    ResolvedResponseSurface,
    ResponseSurface,
    ResponseSurfaceSource,
)
from my_claude_code.config.affinity_policy import (
    AffinityPolicy,
    effective_affinity_policy,
)
from my_claude_code.config.settings import configured_chat_structured_reasoning
from my_claude_code.core.anthropic import (
    CHAT_STOP_SEQUENCES_CLAMPED,
    ContentChunk,
    ContentType,
    HeuristicToolParser,
    ReasoningReplayMode,
    ThinkTagParser,
    apply_chat_structured_output_fallback,
    empty_system_messages_note,
    stop_sequences_clamped_note,
)
from my_claude_code.core.anthropic.models import MessagesRequest, Tool
from my_claude_code.core.anthropic.openai_tool_names import (
    EMPTY_TOOL_CATALOGUE,
    OpenAIToolNameCodec,
    request_tool_names,
)
from my_claude_code.core.anthropic.stream_contracts import REASONING_HEARTBEAT
from my_claude_code.core.anthropic.streaming import (
    AnthropicStreamLedger,
    accept_tool_json_repair,
    continuation_suffix,
    make_text_recovery_body,
    make_tool_repair_body,
    map_stop_reason,
    parse_complete_tool_input,
    tool_schemas_by_name,
)
from my_claude_code.core.client_fingerprint import current_fingerprint
from my_claude_code.core.failures import ExecutionFailure
from my_claude_code.core.reasoning import (
    DEFAULT_REASONING_POLICY,
    ReasoningAdaptationKind,
    ReasoningDialect,
    ReasoningPolicy,
    narrow_dialect_by_rejections,
)
from my_claude_code.core.reported_cost import (
    record_reported_usage,
    reported_usage_cost,
)
from my_claude_code.core.request_log import (
    RECOVERY_EARLY_RETRIES,
    RECOVERY_MIDSTREAM_RECOVERIES,
    RECOVERY_SALVAGES,
    record_recovery_event,
)
from my_claude_code.core.trace import (
    close_stream_input,
    provider_chat_body_snapshot,
    trace_enabled,
    trace_event,
)
from my_claude_code.core.upstream_ladder import paused_ladder
from my_claude_code.core.wire_capture import (
    ResponseShape,
    paused_wire_trace,
    record_marketplace_readback,
    record_reasoning_adaptation,
    record_response_shape,
    record_wire_request,
    start_response_shape,
)
from my_claude_code.providers.anthropic_messages import (
    ANTHROPIC_GATEWAY_REASONING_DIALECT,
)
from my_claude_code.providers.base import BaseProvider, ProviderConfig
from my_claude_code.providers.failure_policy import classify_provider_failure
from my_claude_code.providers.http import (
    close_provider_stream,
    maybe_await_aclose,
)
from my_claude_code.providers.model_listing import (
    ModelListResponseError,
    extract_openai_model_ids,
    merge_model_list_pages,
    parse_openai_model_list,
    record_with_declared,
    validate_model_list_page,
)
from my_claude_code.providers.openai_sdk import ensure_openai_sdk_sync
from my_claude_code.providers.proxy_keepalive import leg_pool_kwargs
from my_claude_code.providers.rate_limit import ProviderRateLimiter
from my_claude_code.providers.raw_upstream import (
    DOOR_REFUSAL,
    capture_enabled,
    emit,
    record_refusal_bytes,
    refusal_line,
)
from my_claude_code.providers.recovery import (
    RUNG_STRUCTURED_OUTPUT,
    OutputCapRecovery,
    ProviderRecovery,
    ReasoningStripRecovery,
    RecoveryLadder,
    RecoveryMemory,
    classify_structured_output_refusal,
    learned_fact_store,
    region_refusal_on_cause_chain,
    surface_shaped_failure,
    upstream_status_code,
)
from my_claude_code.providers.socks_deadline import bound_socks_handshake
from my_claude_code.providers.stream_recovery import (
    MIDSTREAM_RECOVERY_ATTEMPTS,
    RecoveryController,
    RecoveryFailureAction,
    TruncatedProviderStreamError,
    is_retryable_stream_error,
)

from .cache_affinity import (
    RequestAffinityPolicy,
    ResolvedAffinity,
    apply_cache_affinity_body,
    apply_session_identity_header,
    cache_affinity_headers,
    remember_preflight_affinity_policy,
    request_affinity_policy,
    resolve_affinity_for_surface,
    resolve_affinity_value,
    resolve_session_identity_value,
    session_identity_headers,
    take_request_affinity_policy,
)
from .chunks import adopt_chat_stream
from .client_identity import ClientIdentity, identity_headers_for_body
from .identity_enforcement import observe_identity_enforcement
from .marketplace import (
    MarketplaceAttempt,
    current_marketplace_attempt,
    marketplace_attempt,
    no_offer_failure,
    record_marketplace_error_headers,
    record_marketplace_headers,
    refusal_failure,
    summarise_listing_payload,
)
from .messages_transport import MessagesTransport
from .opencode_catalogue import STAND_IN_INPUT_SCHEMA, model_is_zero_cost
from .opencode_identity import identity_wire_record
from .profiles import OpenAIChatProfile, OpenAIModelListing, ReasoningWireField
from .prompt_cache import (
    apply_chat_prompt_cache_lifetime,
    chat_prompt_cache_choice,
    note_chat_prompt_cache_refusal,
)
from .reasoning_details import (
    carrier_foreign_note_for_history,
    iter_reasoning_detail_events,
)
from .request_policy import (
    OpenAIChatRequestPolicy,
    build_openai_chat_request_body,
    chat_stop_sequence_limit,
    chat_tool_schema_note,
    model_accepts_pdf_for_provider,
)
from .response_surface import (
    ResolvedSurfaceLadder,
    alternative_surfaces,
    clear_preferred_surface_refusal,
    preferred_surface_of,
    preferred_surface_refusal_fact,
    remember_preferred_surface_refusal,
    remember_response_surfaces,
    resolve_surface_ladder,
)
from .responses_transport import (
    PROBE_MAX_OUTPUT_TOKENS,
    PROBE_PROMPT,
    RESPONSES_REASONING_DIALECT,
    ResponsesTransport,
)
from .tool_calls import (
    OpenAIToolCallAssembler,
    all_emitted_tools_complete,
    has_committed_sse_output,
    iter_heuristic_tool_use_sse,
    started_tool_states,
    tool_call_extra_content,
)
from .usage import (
    clone_without_stream_usage,
    is_stream_usage_rejection,
    prompt_tokens_details,
    request_stream_usage,
    usage_int,
)

OpenAIAsyncCredentialProvider = Callable[[], Awaitable[str]]


if TYPE_CHECKING:
    from openai import AsyncOpenAI


def __getattr__(name: str) -> object:
    """Import the OpenAI SDK the first time ``AsyncOpenAI`` is asked for.

    The SDK costs ~2 s to import in a cold interpreter -- it pulls its whole
    Assistants type tree -- and only a configured OpenAI-compatible provider
    needs it, so nothing between process launch and the first ``/health``
    answer should pay for it. The name stays a real module attribute rather
    than a function-local import so that reaching for
    ``openai_chat.provider.AsyncOpenAI`` -- which every provider test does,
    through ``unittest.mock.patch`` -- still finds the class, and still
    replaces what the constructor builds.
    """
    if name != "AsyncOpenAI":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from openai import AsyncOpenAI as client_class

    globals()[name] = client_class
    return client_class


def _async_openai_client_class() -> type[AsyncOpenAI]:
    """The client class the constructor builds, honouring a patched module attribute."""
    global AsyncOpenAI
    try:
        return AsyncOpenAI
    except NameError:
        # The single owner imports the SDK closure (``openai`` and the resources
        # tree ``client.models``/``client.chat`` lazy-import) before any client
        # is built, so no thread ever races a package mid-import (F-START-1a).
        ensure_openai_sdk_sync()
        from openai import AsyncOpenAI

        return AsyncOpenAI


def _proxied_http_client(
    proxy: str,
    base_url: str,
    timeout: httpx.Timeout,
    keepalive_expiry: float | None = None,
) -> httpx.AsyncClient:
    """The client a proxied provider runs on: the SDK's own, through a proxy.

    An un-proxied provider passes ``http_client=None`` and the OpenAI SDK
    builds the client itself, with a pool sized for a gateway and redirects
    followed. A proxied provider has to supply one -- there is no other way to
    name a proxy -- and until 7.35.1 it supplied a bare ``httpx.AsyncClient``,
    which quietly swapped both of those for ``httpx``'s much smaller library
    defaults. The same provider, on the same host, therefore behaved
    differently depending on whether a chain happened to be configured for it.

    Building it from the SDK's own default class is what makes the two paths
    one: the pool size and the redirect policy are not restated here, they are
    the SDK's, whatever the SDK currently says they are.

    Nothing is said about trust, deliberately -- that is what makes this client
    verify exactly as the un-proxied one does.

    Since 7.36.1 the finished client also has its SOCKS5 handshake bounded by
    its own connect timeout; see :mod:`my_claude_code.providers.socks_deadline`.
    Nothing about the client's configuration changes, and for an ``http`` rung
    the call is a no-op.

    Since 7.94.0 a proxied chain leg with ``PROXY_KEEPALIVE_SECONDS`` set
    passes ``keepalive_expiry``: the SDK's own pool sizes are kept and only how
    long an idle connection lives changes. ``None`` adds no argument at all.
    """

    ensure_openai_sdk_sync()
    from openai import DEFAULT_CONNECTION_LIMITS, DefaultAsyncHttpxClient

    return bound_socks_handshake(
        DefaultAsyncHttpxClient(
            base_url=base_url,
            timeout=timeout,
            proxy=proxy,
            **leg_pool_kwargs(keepalive_expiry, base=DEFAULT_CONNECTION_LIMITS),
        )
    )


def _tool_definitions(request: MessagesRequest) -> tuple[tuple[str, str | None], ...]:
    """Each tool one request offers, as ``(name, description)``."""

    return tuple((tool.name, tool.description) for tool in request.tools or ())


def _stand_in_tools(declared: Iterable[tuple[str, str]]) -> list[Tool]:
    """Anthropic tools for MCC's own ``(name, description)`` declarations.

    Every one takes :data:`STAND_IN_INPUT_SCHEMA`: a tool the client does not
    have accepts no arguments it could act on.
    """

    return [
        Tool(name=name, description=text, input_schema=dict(STAND_IN_INPUT_SCHEMA))
        for name, text in declared
    ]


def _chat_probe_tools(declared: Iterable[tuple[str, str]]) -> list[Any]:
    """The same declarations as Chat Completions ``tools`` entries."""

    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": text,
                "parameters": dict(STAND_IN_INPUT_SCHEMA),
            },
        }
        for name, text in declared
    ]


_OBSERVED_REPLAY_MODES: Mapping[str, ReasoningReplayMode] = {
    "reasoning_content": ReasoningReplayMode.REASONING_CONTENT,
    "reasoning": ReasoningReplayMode.REASONING,
    "think_tags": ReasoningReplayMode.THINK_TAGS,
}


class OpenAIChatProvider(BaseProvider):
    """OpenAI-compatible ``/chat/completions`` provider configured by a profile."""

    _supports_observed_reasoning_replay: ClassVar[bool] = True

    def __init__(
        self,
        config: ProviderConfig,
        *,
        profile: OpenAIChatProfile,
        rate_limiter: ProviderRateLimiter,
        default_headers: Mapping[str, str] | None = None,
        api_key_provider: OpenAIAsyncCredentialProvider | None = None,
        provider_id: str = "",
    ):
        super().__init__(config)
        self._profile = profile
        # The catalogue id (``nvidia_nim``), which is what the user's override
        # file keys on. ``_provider_name`` is the profile's log label (``NIM``)
        # and is deliberately not reused for it: several profiles share a label
        # and none of them are catalogue ids.
        self._provider_id = provider_id
        self._provider_name = profile.provider_name
        if config.api_key is None and api_key_provider is None:
            raise ValueError(
                f"{profile.provider_name} requires an API key or credential provider"
            )
        self._api_key = config.api_key
        self._api_key_provider = api_key_provider
        self._base_url = profile.base_url(config.base_url).rstrip("/")
        # The constant half of the declared identity, as the SDK client was
        # handed it. The Responses surface sends the same set, so it is kept
        # rather than rebuilt: two copies of an identity is how they drift.
        self._default_headers = dict(default_headers or {})
        # Built on first use and only by a profile that declares the surface,
        # so nothing that will never speak Responses opens a client for it.
        self._responses_transport: ResponsesTransport | None = None
        self._messages_transport: MessagesTransport | None = None
        # What this host has taught MCC about itself: per-model output caps it
        # stated, reasoning fields it refused, and whether it takes streamed
        # usage. Keyed by the bare model id, so a gateway that takes
        # ``reasoning_effort`` on one model and rejects it on another -- which
        # the OpenCode probe showed is real -- learns per model.
        #
        # Since 6.52.0 the memory comes from the durable store, keyed on the
        # catalogue id: a config apply rebuilds this object, and what a host
        # said about itself does not stop being true because an HTTP client
        # was reconstructed. A provider with no catalogue id (a bare test
        # construction) gets an unpersisted memory, exactly as before.
        self._recovery_memory = (
            learned_fact_store().memory_for(provider_id)
            if provider_id
            else RecoveryMemory()
        )
        log_tag = f"{profile.provider_name}_STREAM"
        self._output_cap_recovery = OutputCapRecovery(
            self._recovery_memory, log_tag=log_tag
        )
        # Narrowest-and-most-certain first, generic reasoning strip last. See
        # ``providers/recovery/ladder.py`` for why that order is the whole
        # point of having a ladder rather than a chain of ``if``s.
        self._recovery_ladder = RecoveryLadder(
            (
                self._output_cap_recovery.rung(),
                ProviderRecovery(
                    kind="stream_usage", rewrite=self._rewrite_without_stream_usage
                ).rung(),
                ProviderRecovery(
                    kind=RUNG_STRUCTURED_OUTPUT,
                    rewrite=self._rewrite_without_structured_output,
                ).rung(),
                ProviderRecovery(
                    kind="provider_specific",
                    rewrite=self._get_retry_request_body,
                    stripped_field=self._stripped_provider_reasoning_field,
                ).rung(),
                ReasoningStripRecovery(log_tag=log_tag).rung(),
            )
        )
        self._rate_limiter = rate_limiter
        # The mirror of ``AnthropicMessagesProvider._response_observer``, at the
        # same point in a request and with the same contract: it sees the
        # *response* headers of every upstream call this provider makes, on
        # every surface it can speak, and it is ``None`` until somebody
        # installs one. ``None`` is what every provider in this family is on a
        # stock install, which is why nothing about their requests or their
        # behaviour changes: a seam nobody installs is not on the path at all.
        #
        # The reason it exists: quota headers (Nous Portal's
        # ``x-nous-credits-*``, the ``x-ratelimit-*`` family) arrive on
        # inference traffic MCC already sends, and this family -- which reaches
        # DeepSeek, OpenRouter, Nous, Z.ai, Kimi, MiniMax and OpenCode, i.e.
        # every host the Anthropic-Messages seam does not -- had no way to see
        # one. See ``specs/INVESTIGATION-USAGE-AND-CREDITS.md`` §2.3.
        self._response_observer: Callable[[Mapping[str, str], int], None] | None = None
        request_timeout = httpx.Timeout(
            config.http_read_timeout,
            connect=config.http_connect_timeout,
            read=config.http_read_timeout,
            write=config.http_write_timeout,
        )
        # ``None`` is what an un-proxied provider has always passed, and it is
        # the whole reason the proxied one needs a helper: the SDK builds its
        # own client from ``None`` with a connection pool and a redirect policy
        # of its choosing, and a hand-rolled ``httpx.AsyncClient`` silently got
        # neither. See :func:`_proxied_http_client`.
        http_client = (
            _proxied_http_client(
                config.proxy,
                self._base_url,
                request_timeout,
                config.http_keepalive_expiry,
            )
            if config.proxy
            else None
        )
        self._client = _async_openai_client_class()(
            api_key=api_key_provider or self._api_key,
            base_url=self._base_url,
            max_retries=0,
            default_headers=default_headers,
            timeout=request_timeout,
            http_client=http_client,
        )

    @property
    def _model_output_caps(self) -> dict[str, int]:
        """The learned output caps, under the name this family has always used."""
        return self._recovery_memory.output_caps

    @property
    def _rejected_reasoning_fields(self) -> dict[str, dict[str, str]]:
        """The learned reasoning refusals, under this family's long-standing name."""
        return self._recovery_memory.rejected_reasoning_fields

    def _declared_reasoning_dialect(self) -> ReasoningDialect:
        """The host's unnarrowed reasoning dialect before learned rejections."""
        return self._profile.reasoning.dialect

    def reasoning_dialect(self, model_id: str) -> ReasoningDialect:
        """What this profile's encoder can put on the wire, for this model.

        Provider-wide by construction, minus anything this host has been
        measured refusing for this model. A learned rejection outranks the
        declaration: the profile is a claim about the gateway, a 400 is the
        gateway itself, and where they disagree the gateway is right.

        For multi-surface profiles, the active surface determines which
        protocol dialect and surface-scoped rejection bucket apply so
        rejections on one door never poison another.
        """
        if not self._profile.response_surfaces:
            dialect = self._declared_reasoning_dialect()
            rejections = self._recovery_memory.rejections_for(model_id) or {}
            value_rejections = self._recovery_memory.rejected_values_for(model_id)
            if not rejections and not value_rejections:
                return dialect
            return narrow_dialect_by_rejections(dialect, rejections, value_rejections)

        surface = self.resolved_surface(model_id).surface
        preferred = preferred_surface_of(self._provider_id, model_id)
        if (
            preferred is not None
            and preferred in self._profile.response_surfaces
            and preferred_surface_refusal_fact(self._provider_id, model_id, preferred)
            is None
        ):
            surface = preferred
        if surface is ResponseSurface.MESSAGES:
            dialect = ANTHROPIC_GATEWAY_REASONING_DIALECT
            mem_surface: str | None = ResponseSurface.MESSAGES.value
        elif surface is ResponseSurface.RESPONSES:
            dialect = RESPONSES_REASONING_DIALECT
            mem_surface = ResponseSurface.RESPONSES.value
        else:
            dialect = self._declared_reasoning_dialect()
            mem_surface = None
        rejections = (
            self._recovery_memory.rejections_for(model_id, surface=mem_surface) or {}
        )
        value_rejections = self._recovery_memory.rejected_values_for(
            model_id, surface=mem_surface
        )
        if not rejections and not value_rejections:
            return dialect
        return narrow_dialect_by_rejections(dialect, rejections, value_rejections)

    def throttle_remaining(self, model: str | None = None) -> float:
        """Seconds this credential is rate-limited for; 0 when free to serve."""
        return self._rate_limiter.remaining_wait()

    async def cleanup(self) -> None:
        """Release HTTP client resources."""
        client = getattr(self, "_client", None)
        if client is not None:
            await client.close()
        transport = getattr(self, "_responses_transport", None)
        if transport is not None:
            await transport.aclose()
        messages = getattr(self, "_messages_transport", None)
        if messages is not None:
            await messages.aclose()

    def _identity_for_surface(self, surface: ResponseSurface) -> ClientIdentity | None:
        """The declared identity a given door carries, or ``None``.

        ``client_identity_surfaces`` is the declaration saying which doors this
        profile's claim belongs to; ``None`` -- every profile but Mistral
        Vibe's -- means every door, which is exactly what the two OpenCode
        profiles have always sent. A door the declaration does not name gets no
        identity at all, so a claim is never stretched onto a surface it was
        not measured on. The Chat Completions seam reads
        ``self._profile.client_identity`` directly and is Chat Completions by
        construction; this is for the senders it does not go through.
        """
        identity = self._profile.client_identity
        declared = self._profile.client_identity_surfaces
        if identity is None or declared is None or surface in declared:
            return identity
        return None

    @property
    def _responses(self) -> ResponsesTransport:
        """This provider's Responses sender, built on first use."""
        transport = self._responses_transport
        if transport is None:
            transport = ResponsesTransport(
                self._config,
                base_url=self._base_url,
                provider_name=self._provider_name,
                identity=self._identity_for_surface(ResponseSurface.RESPONSES),
                api_key=self._api_key,
                rate_limiter=self._rate_limiter,
                api_key_provider=self._api_key_provider,
                tool_name_max_length=self._profile.responses_tool_name_max_length,
                tool_catalogue_for_request=self.tool_catalogue_for_request,
                # The same memory the Chat Completions ladder writes to, so a
                # Responses refusal survives a config apply exactly as an
                # output cap does and shows up on the same Models page row.
                memory=self._recovery_memory,
                tool_schema_dialect=self._profile.tool_schema_dialect,
                # ``None`` for every profile but a marketplace's (7.109.0).
                marketplace=self._profile.marketplace,
                # The catalogue id, which is what a carrier's
                # ``origin.provider`` records (8.16.0). ``_provider_name`` is a
                # log label several profiles share.
                provider_id=self._provider_id,
                cache_affinity=self._profile.cache_affinity,
                session_identity=self._profile.session_identity,
            )
            self._responses_transport = transport
        return transport

    @property
    def _messages(self) -> MessagesTransport:
        """This provider's Messages sender, built on first use."""
        transport = self._messages_transport
        if transport is None:
            transport = MessagesTransport(
                self._config,
                base_url=self._base_url,
                provider_name=self._provider_name,
                provider_id=self._provider_id,
                identity=self._identity_for_surface(ResponseSurface.MESSAGES),
                api_key=self._api_key,
                rate_limiter=self._rate_limiter,
                api_key_provider=self._api_key_provider,
                tool_catalogue_for_request=self.tool_catalogue_for_request,
                # The same memory the other two doors write to, so a ceiling
                # this host stated on one surface is applied on all three and
                # shows up once on the Models page.
                memory=self._recovery_memory,
                # ``None`` for every profile but a marketplace's (7.109.0).
                marketplace=self._profile.marketplace,
                # Whether this host's ``/messages`` door signs its thinking
                # (8.12.2). Declared on the profile, so nothing here names a
                # provider.
                signs_thinking=self._profile.messages_signs_thinking,
                extract_think_tags=self._profile.messages_extract_think_tags,
                # Command Code's two /messages normalisations (8.85.2).
                # Declared on the profile, so nothing here names a provider.
                split_mixed_tool_turns=self._profile.messages_split_mixed_tool_turns,
                convert_tool_references=self._profile.messages_convert_tool_references,
                # The declared provider session-identity header (8.88.0).
                # ``None`` -- every profile but Command Code's -- adds nothing.
                session_identity=self._profile.session_identity,
                # 8.89.0: a custom profile's registry-mode affinity spec (its
                # header half reaches this door; the Messages surface declares
                # no body field). ``None`` for every built-in.
                cache_affinity=self._profile.cache_affinity,
            )
            self._messages_transport = transport
        return transport

    def set_response_observer(
        self, observer: Callable[[Mapping[str, str], int], None] | None
    ) -> None:
        """Watch every upstream response's headers. See ``__init__``.

        The mirror of the Anthropic-Messages family's setter, added in 8.4.0 so
        one installer can cover a host on either protocol. Installed on a
        transport that is already built, the observer is put there too, so the
        order of "construct the provider" and "install the observer" cannot
        decide whether it works.
        """

        self._response_observer = observer
        transports = (self._responses_transport, self._messages_transport)
        for transport in transports:
            if transport is not None:
                transport.set_response_observer(observer)

    def _observe_response(
        self, headers: Mapping[str, str] | None, status_code: int
    ) -> None:
        """Hand one response's headers to the observer, if one is installed.

        A no-op -- and therefore not on the path in any measurable sense --
        when nothing is installed, which is every provider on a stock install.

        The observer is called inside its own guard on purpose (8.4.0). It runs
        in the read path of a live request, and a usage figure is never a
        reason to fail one: a callback that raises costs this observation and
        nothing else.
        """

        observer = self._response_observer
        if observer is None:
            return
        if headers is None:
            # A stream without a response carries no headers to read. Recording
            # "absence" would be recording a fact about the double, not the
            # host, so this says nothing at all.
            return
        try:
            observer(headers, status_code)
        except Exception:
            # Deliberately swallowed. Broad because ``BaseException`` would
            # swallow a cancellation, and narrow because a TypeError from a
            # misspelled observer is exactly the case this exists for.
            return

    async def list_models_payload(self) -> Any:
        """Return the raw OpenAI-compatible model-list payload."""
        return await self._client.models.list()

    async def list_model_ids(self) -> frozenset[str]:
        """Return model ids from the provider's OpenAI-compatible models endpoint."""
        payload = await self.list_models_payload()
        return extract_openai_model_ids(payload, provider_name=self._provider_name)

    async def list_model_infos(self) -> frozenset[ProviderModelInfo]:
        """Return model metadata from the OpenAI-compatible models endpoint."""
        payload = await self._list_models_payload()
        if not self._profile.model_ids_are_routable:
            return frozenset()
        marketplace = self._profile.marketplace
        if marketplace is not None:
            # 7.109.0: a marketplace row's per-seller asks are regrouped into
            # price levels before the row is read, so the row kept beside the
            # catalogue is the row's own numbers, not tens of thousands of them.
            payload = summarise_listing_payload(
                payload, marketplace, provider_name=self._provider_name
            )
        listing = self._profile.model_listing
        # 8.18.0: a row this list cannot read is skipped and recorded, never
        # raised -- one bad row used to discard the other four hundred, which
        # on a fresh install left the provider with no models at all. The
        # parser logs the count and the ids; the records it did read are what
        # the sweep caches, so the sweep takes the record half.
        primary_infos = self._parse_listing_payload(payload, listing)
        if not listing.supplementary_listings:
            return primary_infos

        merged_by_id: dict[str, ProviderModelInfo] = {
            info.model_id: info for info in primary_infos
        }
        for supplementary in listing.supplementary_listings:
            try:
                supp_payload = await self._fetch_listing_payload(supplementary)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug(
                    "Supplementary model list skipped: provider={} path={} error={}",
                    self._provider_name,
                    supplementary.path,
                    type(exc).__name__,
                )
                continue
            try:
                supp_infos = self._parse_listing_payload(supp_payload, supplementary)
            except ModelListResponseError as exc:
                logger.debug(
                    "Supplementary model list empty or unreadable: provider={} path={} reason={}",
                    self._provider_name,
                    supplementary.path,
                    exc.message,
                )
                continue
            for raw_info in supp_infos:
                tagged = _apply_listing_defaults(raw_info, supplementary)
                existing = merged_by_id.get(tagged.model_id)
                if existing is None:
                    merged_by_id[tagged.model_id] = tagged
                else:
                    merged_by_id[tagged.model_id] = _merge_supplementary_info(
                        existing, tagged
                    )
        return frozenset(merged_by_id.values())

    def _parse_listing_payload(
        self, payload: Any, listing: OpenAIModelListing
    ) -> frozenset[ProviderModelInfo]:
        return parse_openai_model_list(
            payload,
            provider_name=self._provider_name,
            collection_field=listing.collection_field,
            id_field=listing.id_field,
            aliases_field=listing.aliases_field,
            required_path_values=listing.required_path_values,
            required_null_field=listing.required_null_field,
            required_sequence_items=listing.required_sequence_items,
            exclude_missing_sequence_fields=listing.exclude_missing_sequence_fields,
            tags_field=listing.tags_field,
            thinking_tag=listing.thinking_tag,
            non_thinking_tag=listing.non_thinking_tag,
            thinking_boolean_path=listing.thinking_boolean_path,
        ).infos

    async def _list_models_payload(self) -> Any:
        """Fetch one OpenAI-compatible model-list payload through the fetcher."""
        return await self._fetch_models_payload()

    async def _fetch_models_payload(self) -> Any:
        """Fetch the profile-selected model-list endpoint once."""
        return await self._fetch_listing_payload(self._profile.model_listing)

    async def _fetch_listing_payload(self, listing: OpenAIModelListing) -> Any:
        """Fetch one declarative model-list endpoint."""
        path = listing.path
        if path is None:
            return await self.list_models_payload()
        if listing.pagination is not None:
            return await self._fetch_paginated_models_payload(path, listing)
        if listing.query_params:
            return await self._client.get(
                path,
                cast_to=object,
                options={"params": dict(listing.query_params)},
            )
        return await self._client.get(path, cast_to=object)

    async def _fetch_paginated_models_payload(
        self, path: str, listing: OpenAIModelListing | None = None
    ) -> Any:
        """Fetch one complete bounded model catalog."""
        if listing is None:
            listing = self._profile.model_listing
        pagination = listing.pagination
        if pagination is None:
            raise RuntimeError("paginated model fetch requires a pagination policy")

        payloads: list[Any] = []
        total_pages: int | None = None
        page = pagination.first_page
        while total_pages is None or page < pagination.first_page + total_pages:
            params = dict(listing.query_params)
            params[pagination.page_param] = str(page)
            payload = await self._client.get(
                path,
                cast_to=object,
                options={"params": params},
            )
            total_pages = validate_model_list_page(
                payload,
                provider_name=self._provider_name,
                expected_page=page,
                current_page_path=pagination.current_page_path,
                total_pages_path=pagination.total_pages_path,
                max_pages=pagination.max_pages,
                expected_total_pages=total_pages,
            )
            payloads.append(payload)
            page += 1

        return merge_model_list_pages(
            payloads,
            provider_name=self._provider_name,
            collection_field=listing.collection_field,
        )

    def tool_catalogue_for(self, model_id: str) -> Mapping[str, str]:
        """The tool spellings this host wants for one of its models.

        Empty for every profile that declares no catalogue, and empty for a
        model of a declaring profile that is outside the declared scope -- a
        paid Zen model is not on the free tier and its body must not move.
        The published price is resolved here and nowhere lower down, because
        the provider is the only layer that knows which catalogue id this
        model's prices are filed under.
        """

        catalogue = self._profile.free_tier_tool_catalogue
        if catalogue is None:
            return EMPTY_TOOL_CATALOGUE
        return catalogue.catalogue_for(
            model_id,
            zero_cost=model_is_zero_cost(self._provider_id, model_id),
        )

    def tool_catalogue_for_request(self, request: MessagesRequest) -> Mapping[str, str]:
        """The tool spellings this host wants for one request.

        :meth:`tool_catalogue_for`'s scope, with the client's own spellings
        chosen from the tool names the request carries: Claude Code's request
        gets exactly what :meth:`tool_catalogue_for` gives it, and a client
        that already speaks OpenCode's spellings keeps them. Every encode and
        decode site on all three surfaces asks this one method with the same
        request, so the two halves of a round trip cannot choose differently.
        """

        catalogue = self._profile.free_tier_tool_catalogue
        if catalogue is None:
            return EMPTY_TOOL_CATALOGUE
        return catalogue.catalogue_for_request(
            request.model,
            catalogue.selection_names(
                _tool_definitions(request), request_tool_names(request)
            ),
            zero_cost=model_is_zero_cost(self._provider_id, request.model),
        )

    def with_stand_ins(self, request: MessagesRequest) -> MessagesRequest:
        """This request with the stand-ins its client's family declares, if any.

        The one place a stand-in is added, before the request is shaped for any
        of the three surfaces, so Chat Completions, Responses and Messages all
        carry the same tools and every encode and decode site sees them. The
        fences are :meth:`FreeTierToolCatalogue.stand_ins_for_request`'s; a
        request none of them lets through -- every request of a profile with
        no catalogue, every Claude Code request -- is returned as the same
        object.

        A request that offers no tools at all is the one other case (7.92.3):
        on a free-tier model it carries OpenCode's five names
        (:meth:`FreeTierToolCatalogue.roster_for_tool_less_request`), because
        the free tier refuses a tool-less body; on any other model, and under
        ``OPENCODE_CLIENT_IDENTITY=mcc``, it is returned as the same object.
        """

        catalogue = self._profile.free_tier_tool_catalogue
        if catalogue is None:
            return request
        if not request.tools:
            roster = catalogue.roster_for_tool_less_request(
                request.model,
                zero_cost=model_is_zero_cost(self._provider_id, request.model),
            )
            if not roster:
                return request
            return request.model_copy(
                update={"tools": _stand_in_tools(roster)},
            )
        stand_ins = catalogue.stand_ins_for_request(
            request.model,
            _tool_definitions(request),
            request_tool_names(request),
            zero_cost=model_is_zero_cost(self._provider_id, request.model),
        )
        if not stand_ins:
            return request
        added = _stand_in_tools(stand_ins)
        return request.model_copy(update={"tools": [*request.tools, *added]})

    def tool_name_codec(self, request: MessagesRequest) -> OpenAIToolNameCodec | None:
        """The codec one Chat Completions request was encoded with, or None.

        Built from exactly what ``build_openai_chat_request_body`` encodes
        with -- the same request and the same catalogue -- so the two halves
        of one translation cannot disagree. That body aliases every name a
        Chat host could not accept (past 64 characters, or a character outside
        ``[A-Za-z0-9_-]``) on *every* Chat host, not only on a host with a
        catalogue of its own; until 7.47.1 only the catalogue hosts decoded,
        and every other one handed Claude Code a ``tool_use`` naming a tool it
        never declared.

        ``None`` when the request needs no translation at all, which is the
        answer that keeps such a stream on exactly the path it always took.
        """

        codec = OpenAIToolNameCodec.from_request(
            request, catalogue=self.tool_catalogue_for_request(request)
        )
        return codec if codec.has_aliases else None

    def effective_request_policy_for(
        self, model_id: str, policy: OpenAIChatRequestPolicy
    ) -> OpenAIChatRequestPolicy:
        """Align ``policy.reasoning_replay`` to the wire channel observed for ``model_id``."""
        if (
            not self._supports_observed_reasoning_replay
            or policy.reasoning_replay is ReasoningReplayMode.DISABLED
        ):
            return policy
        observed = self._recovery_memory.reasoning_channel_for(
            model_id, surface=ResponseSurface.CHAT_COMPLETIONS.value
        )
        if observed is None:
            observed = self._recovery_memory.reasoning_channel_for(model_id)
        if observed is None:
            return policy
        mode = _OBSERVED_REPLAY_MODES.get(observed)
        if mode is None or mode is policy.reasoning_replay:
            return policy
        return replace(policy, reasoning_replay=mode)

    def _remember_observed_reasoning_channel(
        self, model_id: str, channel: str, *, evidence: str = ""
    ) -> None:
        if not self._supports_observed_reasoning_replay:
            return
        self._recovery_memory.remember_reasoning_channel(
            model_id,
            channel,
            surface=ResponseSurface.CHAT_COMPLETIONS.value,
            evidence=evidence,
        )

    def _affinity_for_surface(
        self, surface: ResponseSurface, policy: AffinityPolicy | None
    ) -> ResolvedAffinity:
        """Resolve the affinity/session specs for one surface under ``policy``.

        ``policy`` is the generic per-provider policy resolved once for the
        logical request (``None`` when nothing is stored, the mode is off, or
        the provider is §4.2-protected). Dedicated profile declarations win
        and a protected provider's policy is dropped in code by
        :func:`resolve_affinity_for_surface`.
        """
        return resolve_affinity_for_surface(
            self._provider_id,
            surface.value,
            policy=policy,
            dedicated_affinity=self._profile.cache_affinity,
            dedicated_session=self._profile.session_identity,
        )

    def _resolved_chat_affinity(
        self, affinity: ResolvedAffinity | None
    ) -> ResolvedAffinity:
        """``affinity`` when a caller resolved it, else the Chat door's now.

        Every Chat Completions body builder (this class and the subclasses that
        override :meth:`_build_request_body`) calls this, so a direct caller
        and a logical request resolve the shared policy the same way.
        """
        if affinity is not None:
            return affinity
        return self._affinity_for_surface(
            ResponseSurface.CHAT_COMPLETIONS,
            effective_affinity_policy(self._provider_id),
        )

    def _build_request_body(
        self,
        request: MessagesRequest,
        *,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
        wire_notes: dict[str, Any] | None = None,
        affinity: ResolvedAffinity | None = None,
    ) -> dict[str, Any]:
        """Build a provider request from the immutable profile.

        ``wire_notes`` is a caller's mapping to receive what the build
        recorded about the body it made -- today only the Google doors'
        ``gemini_thought_signature_skipped`` (8.19.0). ``None`` -- every
        caller that does not record, and every host with no such note --
        builds exactly the body it always did.

        ``affinity`` (8.89.0) is the affinity/session declaration resolved once
        for this logical request on the Chat Completions surface. ``None``
        resolves it from the shared per-provider policy now, which is what
        preflight and direct callers get.
        """
        effective_policy = self.effective_request_policy_for(
            request.model, self._profile.request_policy
        )
        effective_affinity = self._resolved_chat_affinity(affinity)
        body = build_openai_chat_request_body(
            request,
            reasoning=reasoning,
            policy=effective_policy,
            postprocessors=self._profile.request_postprocessors,
            provider_id=self._provider_id,
            tool_catalogue=self.tool_catalogue_for_request(request),
            tool_schema_dialect=self._profile.chat_tool_schema_dialect,
            accepts_documents=model_accepts_pdf_for_provider(
                self._provider_id, request.model
            ),
            suppress_structured_output=self._recovery_memory.structured_output_refused(
                request.model
            ),
        )
        apply_cache_affinity_body(
            body,
            request,
            effective_affinity.cache_affinity,
            unsupported_body_keys=effective_policy.unsupported_body_keys,
        )
        return body

    def tool_schema_wire_note(self, request: MessagesRequest) -> dict[str, str]:
        """What :meth:`_build_request_body` sweeps out of this request's tools.

        ``{}`` for every profile that declares no Chat schema dialect, which
        is every profile but Command Code's.
        """
        return chat_tool_schema_note(request, self._profile.chat_tool_schema_dialect)

    def preflight_stream(
        self,
        request: MessagesRequest,
        *,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    ) -> None:
        """Validate OpenAI-chat request conversion before streaming."""
        # R7b: resolve the shared policy here once and hold it for this
        # request's stream_response (same request object), so a logical
        # request stats the policy store once rather than in preflight and
        # again when the stream starts. A test double built with ``__new__``
        # and no provider id keeps the plain builder call.
        provider_id = getattr(self, "_provider_id", None)
        if isinstance(provider_id, str) and provider_id:
            affinity_policy = remember_preflight_affinity_policy(request, provider_id)
            self._build_request_body(
                request,
                reasoning=reasoning,
                affinity=self._affinity_for_surface(
                    ResponseSurface.CHAT_COMPLETIONS, affinity_policy.policy
                ),
            )
        else:
            self._build_request_body(request, reasoning=reasoning)
        if self._profile.marketplace is not None:
            # 7.109.0: a ceiling that cannot be computed, or that the market
            # snapshot already shows nothing under, refuses here -- before any
            # upstream call, as the short 400 that ends the route.
            self.marketplace_choice_for(request.model)

    def marketplace_choice_for(self, model_id: str) -> MarketplaceChoice | None:
        """The ceiling one attempt on ``model_id`` sends, ``None``, or a 400."""

        return marketplace_choice(
            self._profile.marketplace, self._provider_id, model_id
        )

    def _handle_extra_reasoning(
        self,
        delta: Any,
        ledger: AnthropicStreamLedger,
        *,
        output_reasoning: bool,
        native_reasoning: str | None = None,
    ) -> Iterator[str]:
        """Hook for provider-specific reasoning.

        The declared case (8.20.0). A profile that sets
        ``structured_reasoning_details`` says its host returns structured
        ``reasoning_details`` on the reply and that they must be surfaced; this
        is the one implementation that does it, for every such profile. A
        profile that declares nothing -- which is every other Chat host --
        returns exactly the empty iterator it has always returned, so its bytes
        are untouched.

        ``native_reasoning`` is the caller's own ``reasoning_delta(delta)``, not
        a re-read of ``reasoning_content``: a profile may declare ``reasoning``
        as its delta field, and re-reading the wrong one would emit the same
        sentence twice on those hosts.

        ``CHAT_STRUCTURED_REASONING`` selects the rule set, not whether this
        runs: off is v8.19.0's narrow rules byte for byte (which is what the
        OpenRouter-dialect gateways run today), on adds the three wider ones.
        """

        if not output_reasoning or not self._profile.structured_reasoning_details:
            return iter(())
        return iter_reasoning_detail_events(
            delta,
            ledger,
            native_reasoning=native_reasoning,
            structured=configured_chat_structured_reasoning(),
        )

    def _get_retry_request_body(self, error: Exception, body: dict) -> dict | None:
        """Return a modified request body for one retry, or None."""
        return None

    def _stripped_provider_reasoning_field(
        self, error: Exception, body: dict[str, Any]
    ) -> str | None:
        """Return the reasoning field a provider-specific retry stripped, if any."""
        del error, body
        return None

    def _remember_provider_recovery(
        self, body: dict[str, Any], prior_body: dict[str, Any], evidence: str
    ) -> None:
        """Hook for subclasses to persist non-field recoveries after 2xx acceptance."""
        del body, prior_body, evidence

    def _provider_failure_override(self, error: Exception) -> ExecutionFailure | None:
        """Return provider-specific failure semantics, or defer to shared policy."""
        return None

    def _prepare_create_body(self, body: dict[str, Any]) -> dict[str, Any]:
        """Return the body passed to the upstream OpenAI-compatible client."""
        return body

    def _record_tool_call_extra_content(
        self, tool_call_id: str, extra_content: dict[str, Any]
    ) -> None:
        """Hook for providers that must replay OpenAI tool-call metadata later."""

    def _tool_argument_aliases(self, body: dict[str, Any]) -> dict[str, dict[str, str]]:
        """Return provider-specific per-tool argument aliases for this request."""
        return {}

    def _anthropic_usage_fields(self, usage_info: Any) -> dict[str, int]:
        """Return provider-specific Anthropic usage fields for final SSE usage.

        The OpenAI schema reports cache hits under
        ``usage.prompt_tokens_details.cached_tokens``, and every
        OpenAI-compatible upstream that supports prompt caching uses it --
        NVIDIA NIM included. Reading it here means the whole family reports
        cache usage instead of each provider re-implementing the same lookup.

        Note ``prompt_tokens`` already *includes* the cached tokens, so this is
        a breakdown of the existing input count, not an addition to it. The
        streaming path subtracts the read count back out before emitting
        Anthropic's ``input_tokens``, which excludes it by definition.
        """
        # The one place every OpenAI-shaped host's final usage block passes
        # through, which is why the reported-cost read lives here and not in a
        # provider of its own. Nothing below names a host: a gateway that
        # reports ``usage.cost`` is read exactly like one that does not, and
        # one that does not costs a dictionary lookup.
        marketplace = self._profile.marketplace
        if marketplace is None:
            record_reported_usage(usage_info)
        else:
            # 7.109.0: a marketplace declares whether its ``usage.cost`` is the
            # whole bill, and its charge is kept on the attempt whatever the
            # cost-tracking setting says (NULL = not reported, never 0).
            record_reported_usage(
                usage_info, whole_bill=marketplace.reported_cost_is_whole_bill
            )
            charged = reported_usage_cost(usage_info)
            if charged is not None:
                record_marketplace_readback(charged_usd=charged)
        details = prompt_tokens_details(usage_info)
        fields: dict[str, int] = {}
        cached = usage_int(details, "cached_tokens")
        if cached is not None:
            fields["cache_read_input_tokens"] = cached
        # OpenRouter reports the write side here too, under the name Anthropic
        # calls cache creation. Providers that never write leave it absent.
        written = usage_int(details, "cache_write_tokens")
        if written is not None:
            fields["cache_creation_input_tokens"] = written
        return fields

    async def _create_stream(
        self,
        body: dict,
        *,
        surface_label: str = "",
        wire_notes: Mapping[str, Any] | None = None,
        marketplace: MarketplaceChoice | None = None,
        affinity_digest: str | None = None,
        session_identity_value: str | None = None,
        affinity: ResolvedAffinity | None = None,
    ) -> tuple[Any, dict]:
        """Create a streaming chat completion with bounded request fallbacks.

        ``marketplace`` (7.109.0) is the price ceiling this attempt carries,
        sent as request headers after the declared identity on every try of
        the loop below, create-level retries included. ``None`` -- every
        request on every host but a marketplace with a profile set -- makes
        the very call this loop has always made.

        ``surface_label`` is recorded beside the body so the request log can
        say which of a multi-surface gateway's endpoints served the attempt and
        where that decision came from. Empty for every provider that has one
        surface, which leaves their recorded params byte-identical.

        ``session_identity_value`` is the provider session-identity header
        value resolved once per outbound request (8.88.0). ``None`` -- every
        profile that declares no session identity, and every caller with no
        resolved value -- adds no header at all.

        ``affinity`` (8.89.0) is the affinity/session declaration resolved once
        for this logical request on this surface. ``None`` resolves it from the
        shared per-provider policy now, which is what direct callers get.

        ``wire_notes`` is what building ``body`` left out of the client's
        request (``empty_system_messages_dropped``, counts only), recorded
        beside it. ``None`` or empty -- every request with nothing left out --
        records exactly the params it always did.
        """
        resolved_affinity = (
            affinity if affinity is not None else self._resolved_chat_affinity(None)
        )
        body = self._output_cap_recovery.apply_learned(body)
        body = self._apply_learned_stream_usage(body)
        body = self._apply_learned_structured_output(body)
        used_retry_kinds: set[str] = set()
        # Per attempt-chain, deliberately a local rather than instance state:
        # concurrent requests share this provider, and unlike the monotonic
        # output-cap table this value is consumed once the retry is accepted.
        stripped_reasoning: str | None = None
        stripped_evidence = ""
        # The rung that produced the current body, and the host's own words
        # that provoked it. Both are only acted on once the retry is accepted:
        # a rewrite that did not fix anything is not evidence about the host.
        rewrite_evidence: dict[str, str] = {}
        # The effort words that same 400 proved refused, if it proved any.
        stripped_values: frozenset[str] = frozenset()
        provider_recovery_prior: tuple[dict[str, Any], str] | None = None

        while True:
            try:
                create_body = self._prepare_create_body(body)
                # The commit boundary. Everything upstream of this line can
                # still change the body -- base conversion, common policy,
                # provider postprocessors, the override postprocessor, tool
                # name encoding, the learned output cap and the create-level
                # retry rewrites all run before it -- and nothing downstream
                # can. ``stream`` is passed as a keyword, so it is recorded
                # alongside rather than read back out of the dict.
                # Who this proxy says it is, for hosts that read it. Empty
                # for every profile that declares no identity, and an empty
                # mapping adds no kwarg at all, so their call is the call
                # they have always made.
                inbound = current_fingerprint()
                identity = identity_headers_for_body(
                    self._profile.client_identity,
                    body,
                    inbound.session_id,
                    inbound_sessions=inbound.opencode_session_ids,
                )
                affinity_headers = cache_affinity_headers(
                    resolved_affinity.cache_affinity,
                    body,
                    digest=affinity_digest,
                )
                sent_headers = identity
                if affinity_headers:
                    sent_headers = {**affinity_headers, **sent_headers}
                if marketplace is not None and marketplace.headers:
                    sent_headers = {**sent_headers, **marketplace.headers}
                # The declared provider session-identity header (8.88.0): one
                # header name, set only when the profile declares one (or the
                # shared per-provider policy declares a generic one, 8.89.0)
                # and the per-request value was resolved. A valid header the
                # dict already carries is never overwritten.
                session_headers = apply_session_identity_header(
                    sent_headers,
                    resolved_affinity.session_identity,
                    session_identity_value,
                )
                if session_headers is not None:
                    sent_headers = session_headers
                extra = {"extra_headers": sent_headers} if sent_headers else {}
                record_wire_request(
                    create_body,
                    stream=True,
                    **({"surface": surface_label} if surface_label else {}),
                    **(
                        {"client_identity": identity_wire_record(identity)}
                        if identity
                        else {}
                    ),
                    **(
                        {"cache_affinity": dict(affinity_headers)}
                        if affinity_headers
                        else {}
                    ),
                    **(wire_notes or {}),
                )
                stream = adopt_chat_stream(
                    await self._rate_limiter.execute_with_retry(
                        self._client.chat.completions.create,
                        provider_failure_override=self._provider_failure_override,
                        # 8.89.0: a configured affinity body key the SDK's
                        # closed parameter list does not name goes through
                        # ``extra_body``; every other body is unchanged.
                        **_chat_create_kwargs(
                            create_body,
                            wired_keys=(
                                resolved_affinity.cache_affinity.body_key
                                if resolved_affinity.cache_affinity is not None
                                else "",
                            ),
                        ),
                        stream=True,
                        **extra,
                    )
                )
                if self._profile.marketplace is not None:
                    response = getattr(stream, "response", None)
                    record_marketplace_headers(
                        self._profile.marketplace, getattr(response, "headers", None)
                    )
                # 8.4.0: the mirror of the Anthropic-Messages seam. Read off the
                # stream's own response -- the SDK exposes it as
                # ``AsyncStream.response`` and ``adopt_chat_stream`` hands back a
                # stream that keeps it -- and handed on only when somebody
                # installed an observer. A host that installed none reaches this
                # line and does nothing, exactly as before this existed.
                if self._response_observer is not None:
                    response = getattr(stream, "response", None)
                    status = getattr(response, "status_code", 0)
                    self._observe_response(
                        getattr(response, "headers", None),
                        0 if status is None else status,
                    )
                if stripped_reasoning is not None:
                    self._remember_reasoning_rejection(
                        body,
                        stripped_reasoning,
                        stripped_evidence,
                        stripped_values,
                    )
                if provider_recovery_prior is not None:
                    prior_body, recovery_evidence = provider_recovery_prior
                    self._remember_provider_recovery(
                        body, prior_body, recovery_evidence
                    )
                if "stream_usage" in used_retry_kinds:
                    self._remember_stream_usage_refusal(
                        body, rewrite_evidence.get("stream_usage", "")
                    )
                if RUNG_STRUCTURED_OUTPUT in used_retry_kinds:
                    self._remember_structured_output_refusal(
                        body, rewrite_evidence.get(RUNG_STRUCTURED_OUTPUT, "")
                    )
                return stream, body
            except Exception as error:
                # A refusal is the only evidence this proxy will ever get
                # about whether the host is checking who is calling, so it
                # is read here, before the ladder decides what to do about
                # it. Observation only: nothing about the classification,
                # the ladder or the credential's health changes.
                observe_identity_enforcement(
                    self._provider_id, self._profile.client_identity, error
                )
                # 8.8.0: a refusal's own bytes, whole, in the raw log only. The
                # SDK has already read and parsed the body by the time it
                # raises, so this is the closest surviving copy of the octets
                # on this door -- and the request database never sees it.
                if capture_enabled():
                    record_refusal_bytes(error, DOOR_REFUSAL, emit, refusal_line)
                if self._profile.marketplace is not None:
                    # 7.109.0: what the refusal said, and the one 402 that is
                    # not out of credits as the door's short 400 -- before the
                    # ladder, which must never rewrite a body over a price.
                    record_marketplace_error_headers(self._profile.marketplace, error)
                    refusal = no_offer_failure(
                        self._profile.marketplace,
                        error,
                        model_id=str(body.get("model") or ""),
                        choice=marketplace,
                    )
                    if refusal is not None:
                        raise refusal from error
                decision = self._recovery_ladder.next_body(
                    error, body, used_retry_kinds
                )
                if decision.body is None:
                    raise
                if decision.kind:
                    rewrite_evidence[decision.kind] = decision.evidence
                if decision.stripped_reasoning_field is not None:
                    stripped_reasoning = decision.stripped_reasoning_field
                    stripped_evidence = decision.evidence
                    stripped_values = decision.rejected_effort_values
                elif decision.kind == "provider_specific":
                    provider_recovery_prior = (body, decision.evidence)
                body = decision.body

    def _rewrite_without_stream_usage(
        self, error: Exception, body: dict
    ) -> dict | None:
        """Drop ``stream_options.include_usage`` when the SDK names that shape.

        A rung of this provider's ladder rather than a matcher of its own: the
        judgement is the OpenAI SDK's, not a reading of the host's words.
        """
        if not is_stream_usage_rejection(error):
            return None
        retry_body = clone_without_stream_usage(body)
        if retry_body is None:
            return None
        logger.warning(
            "{}_STREAM: retrying without stream_options.include_usage "
            "after upstream rejection",
            self._provider_name,
        )
        return retry_body

    def _apply_learned_stream_usage(self, body: dict) -> dict:
        """Drop streamed usage up front on a host already proven to refuse it.

        Before 6.52.0 nothing recorded that refusal at all, so a host that
        rejects ``stream_options.include_usage`` paid a failed try and a retry
        on *every single request* -- not once per process, once per request.
        This is the same proactive move ``apply_learned`` makes for a cap, and
        the same rule applies: it only ever removes.
        """
        model = body.get("model")
        if not isinstance(model, str):
            return body
        if not self._recovery_memory.stream_usage_refused(model):
            return body
        stripped = clone_without_stream_usage(body)
        return stripped if stripped is not None else body

    def _remember_stream_usage_refusal(self, body: dict, evidence: str) -> None:
        """Record a proven streamed-usage refusal, once the rewrite worked."""
        model = body.get("model")
        if not isinstance(model, str):
            return
        if not self._recovery_memory.remember_stream_usage_refusal(
            model, evidence=evidence
        ):
            return
        logger.warning(
            "{}_STREAM: {} refuses stream_options.include_usage -- later "
            "requests omit it without paying the rejection",
            self._provider_name,
            model,
        )

    def _rewrite_without_structured_output(
        self, error: Exception, body: dict
    ) -> dict | None:
        """Replace ``response_format`` with prompt instructions on 400 refusal."""
        if "response_format" not in body:
            return None
        evidence = classify_structured_output_refusal(
            error, wire_field="response_format"
        )
        if evidence is None:
            return None
        retry_body = apply_chat_structured_output_fallback(body)
        if retry_body is None:
            return None
        logger.warning(
            "{}_STREAM: retrying without response_format (prompt fallback) -- "
            "upstream refused it: {}",
            self._provider_name,
            evidence,
        )
        return retry_body

    def _apply_learned_structured_output(self, body: dict) -> dict:
        """Apply prompt fallback up front when ``response_format`` is known unsupported."""
        if "response_format" not in body:
            return body
        model = body.get("model")
        if not isinstance(model, str):
            return body
        if not self._recovery_memory.structured_output_refused(model):
            return body
        fallback = apply_chat_structured_output_fallback(body)
        return fallback if fallback is not None else body

    def _remember_structured_output_refusal(self, body: dict, evidence: str) -> None:
        """Record a proven structured-output refusal once the retry succeeded."""
        model = body.get("model")
        if not isinstance(model, str):
            return
        if not self._recovery_memory.remember_structured_output_refusal(
            model, evidence=evidence
        ):
            return
        logger.warning(
            "{}_STREAM: {} refuses native response_format -- later requests "
            "use prompt instruction fallback",
            self._provider_name,
            model,
        )

    def _remember_reasoning_rejection(
        self,
        body: dict,
        field: str,
        evidence: str = "",
        values: frozenset[str] = frozenset(),
    ) -> None:
        """Record what this model refused, once the retry has proven it.

        Reached only after the stripped body was accepted, so the strip is what
        fixed it. Later requests skip the field without paying the 400: the
        dialect this provider reports no longer claims it (see
        :meth:`reasoning_dialect`), so gating never asks the encoder for it.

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
                f"{self._provider_name} refused effort {spelled} on "
                f"{field!r} for {model}; "
                f"later requests pick from the efforts that remain instead of "
                f"losing {field!r} altogether.",
            )
            logger.warning(
                "{}_STREAM: effort {} learned as rejected for {} on {!r} -- "
                "the channel stays",
                self._provider_name,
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
            f"{self._provider_name} rejected {field!r} for {model}; the request "
            f"was retried without it and this model will not be sent it again.",
        )
        logger.warning(
            "{}_STREAM: {!r} learned as rejected for {} -- later requests omit it",
            self._provider_name,
            field,
            model,
        )

    def stream_response(
        self,
        request: MessagesRequest,
        input_tokens: int = 0,
        *,
        request_id: str | None = None,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    ) -> AsyncIterator[str]:
        """Stream response in Anthropic SSE format."""
        # The shared per-provider affinity/session policy is read ONCE per
        # logical request (8.89.0) before any surface is chosen: a config
        # save while this request is in flight reaches the next one, never a
        # retry, recovery continuation or fallback surface of this one. R7b:
        # when ProviderExecutor preflighted this same request object, reuse
        # the policy preflight resolved instead of stat-ing the store again.
        affinity_policy = take_request_affinity_policy(request, self._provider_id)
        if not self._profile.response_surfaces:
            # Every profile but the two OpenCode ones. One surface, no
            # resolution, no label -- the call this family has always made.
            runner = _OpenAIChatStreamRunner(
                self,
                request=request,
                input_tokens=input_tokens,
                request_id=request_id,
                reasoning=reasoning,
                affinity_policy=affinity_policy,
            )
            return runner.run()
        if self._profile.marketplace is not None:
            return self._stream_with_ceiling(
                request,
                input_tokens=input_tokens,
                request_id=request_id,
                reasoning=reasoning,
                affinity_policy=affinity_policy,
            )
        return self._stream_across_surfaces(
            request,
            input_tokens=input_tokens,
            request_id=request_id,
            reasoning=reasoning,
            affinity_policy=affinity_policy,
        )

    async def _stream_with_ceiling(
        self,
        request: MessagesRequest,
        *,
        input_tokens: int,
        request_id: str | None,
        reasoning: ReasoningPolicy,
        affinity_policy: RequestAffinityPolicy | None = None,
    ) -> AsyncIterator[str]:
        """A marketplace attempt: its ceiling decided once, then any door.

        7.109.0, and only for a profile that declares a marketplace. The
        ceiling is chosen for this attempt's model before anything is sent --
        a refusal here is the short 400, with no upstream call -- and the
        worst case is checked against the profile's per-request limit. The
        Chat door carries it as a keyword of its own create loop; the Messages
        and Responses doors (and a surface probe) read it from the attempt in
        flight. Everything else is :meth:`_stream_across_surfaces` unchanged.
        """

        try:
            choice = self.marketplace_choice_for(request.model)
            check_request_cost(
                choice,
                model_id=request.model,
                input_tokens=input_tokens,
                max_tokens=request.max_tokens,
            )
        except InvalidRequestError as refused:
            # Inside the stream now: the classified failure, so the door
            # answers its short 400 rather than a 500.
            raise refusal_failure(refused.message) from refused
        if choice is not None:
            # The ceiling this attempt carries, on the attempt's own record,
            # whichever door ends up sending it.
            record_marketplace_readback(ceiling=choice.wire_note()["marketplace"])
        with marketplace_attempt(MarketplaceAttempt(request.model, choice)):
            surfaces_stream = self._stream_across_surfaces(
                request,
                input_tokens=input_tokens,
                request_id=request_id,
                reasoning=reasoning,
                affinity_policy=self._resolved_affinity_policy(affinity_policy),
            )
            try:
                async for event in surfaces_stream:
                    yield event
            finally:
                # R06 pre-existing shape: ``async for`` does not close what it
                # iterates. Closing this generator at a yield (client
                # disconnect, cancellation) has to close the inner surface
                # stream in the same task before ``aclose()`` returns, not
                # leave it to asyncio's asyncgen finalizer; a close failure is
                # traced through ``close_stream_input``.
                await close_stream_input(
                    surfaces_stream,
                    owner="openai_chat_surface",
                    source="provider",
                    preserved_error=sys.exception(),
                )

    def _resolved_affinity_policy(
        self, resolved: RequestAffinityPolicy | None
    ) -> RequestAffinityPolicy:
        """``resolved`` when a caller already read it, else the stored policy now."""
        if resolved is not None:
            return resolved
        return request_affinity_policy(self._provider_id)

    def resolved_surface(self, model_id: str) -> ResolvedResponseSurface:
        """Which endpoint this provider will use for one model, and why."""

        return self.resolved_surface_ladder(model_id).primary

    def resolved_surface_ladder(self, model_id: str) -> ResolvedSurfaceLadder:
        """Every door MCC knows serves one model, in the order to try them.

        The client family is read from the request in flight
        (``core.client_family``), so a Claude Code request and an OpenAI-format
        one against the same model can start on different doors. Outside a
        request -- the Models page, an admin call, a probe -- the family is
        ``UNKNOWN`` and the order is the discovery order, exactly as it was.
        """

        return resolve_surface_ladder(
            self._provider_id,
            model_id,
            registry_provider=self._profile.surface_registry_provider,
            declared=self._profile.response_surfaces,
            no_information=self._profile.no_information_surface,
            by_upstream=self._profile.surface_by_upstream,
            measured=self._profile.measured_surfaces,
            optimistic=self._profile.optimistic_first_try,
        )

    async def _stream_across_surfaces(
        self,
        request: MessagesRequest,
        *,
        input_tokens: int,
        request_id: str | None,
        reasoning: ReasoningPolicy,
        affinity_policy: RequestAffinityPolicy | None = None,
    ) -> AsyncIterator[str]:
        """Serve one request on the endpoint that actually serves this model.

        The rung the recovery ladder could not hold. Every rung in
        ``providers/recovery/ladder.py`` answers a refusal by rewriting the
        *body*; this one answers it by changing the *endpoint*, which is a
        different kind of retry and needs the whole request rebuilt rather than
        edited -- a Chat Completions body and a Responses body are two
        protocols, not two option sets. It fires only for a profile that
        declares more than one surface, only on a refusal
        ``providers/recovery/surface.py`` recognises as being about the
        endpoint, only before a single byte has been committed to the client,
        and at most once per surface. Since 7.96.1 a country refusal on a door
        MCC *knows* (override, learned, registry) does not fire it: the other
        doors are behind the same refused address. On a guessed door it still
        does, because there a country 403 can be the vendor's wrong-door answer.

        A probe that succeeds is written down (``source="probe"``) so the next
        request goes straight to the right door; a failure on every surface is
        the ordinary upstream failure, raised as it always was, and the model
        keeps its place in the catalogue.

        7.114.0 makes the door a *ladder*. A model can be known to answer on
        more than one endpoint -- a dated measurement, or a learned set -- and
        the candidates are tried in the order the inbound client family
        prefers, **inside this one attempt**, so a wrong door costs a failed
        call and not the request: the door that answered wrong is pruned from
        the learned set for seven days and the next candidate carries the
        client's request. A door MCC is only *guessing* at is asked one
        ~16-token probe first, never the client's request: since 7.114.0 that
        is a model the vendor places on an API this build cannot speak, and
        since 7.115.0 also a model the vendor says nothing about at all on a
        host that opted into optimistic discovery -- the guessed door is the
        one its client family prefers, the floor is its fallback, and a probe
        that answers is remembered so the next request goes straight there.
        Nothing here changes which model is tried, the retry ladder, the
        credential pool or ``route_health``.
        """

        request = self.with_stand_ins(request)
        resolved_affinity_policy = self._resolved_affinity_policy(affinity_policy)
        ladder = self.resolved_surface_ladder(request.model)
        if ladder.primary.surface is ResponseSurface.UNSERVABLE:
            # Every profile whose ``optimistic_first_try`` is off -- 41 of the
            # 43 -- keeps this refusal byte for byte. An opted-in host never
            # reaches it: its ladder is the guess plus the floor (7.114.0).
            raise ApplicationUnavailableError(
                f"{self._provider_name} cannot serve {request.model}: "
                f"{ladder.primary.detail or 'no surface this provider speaks'}."
            )

        # The known doors at resolution time, in try order. A fact another
        # request learns meanwhile cannot change what this one walks.
        preferred = preferred_surface_of(self._provider_id, request.model)
        known = [candidate.surface for candidate in ladder.candidates]
        attempted: list[ResponseSurface] = []
        index = 0
        candidate = ladder.candidates[0]
        surface = candidate.surface
        label = candidate.label
        # Whether the door being knocked on is one MCC *knows* serves this
        # model -- the operator named it, a probe proved it, a measurement
        # watched it answer, or the vendor's registry published it -- rather
        # than the profile's guess. Read from the source the door was chosen
        # by, not re-resolved later.
        door_known = candidate.source in _KNOWN_SURFACE_SOURCES
        while True:
            if candidate.guessed:
                # The guessed door: either the vendor named an API this build
                # cannot speak (7.114.0) or the vendor named nothing at all
                # and this host opted into optimistic discovery (7.115.0), or
                # the operator set ``preferred_surface`` to a declared but
                # unproved door (8.32.0, Q4). It is asked one tiny question
                # first -- the client's tools and context never reach a wrong
                # path -- and the answer is remembered either way.
                failure = await self._probe_guessed_surface(request.model, surface)
                if failure is None:
                    remember_response_surfaces(
                        self._provider_id,
                        request.model,
                        known,
                        evidence="a probe of a guessed door answered",
                    )
                    if preferred is surface:
                        clear_preferred_surface_refusal(
                            self._provider_id, request.model, surface
                        )
                else:
                    evidence = _surface_failure_evidence(failure, guessed=True)
                    if evidence is None:
                        # 429, timeout, credit 401: an ordinary failure, and
                        # the ordinary handling. Nothing is learned from it.
                        raise failure
                    attempted.append(surface)
                    logger.warning(
                        "{}_STREAM: {} does not serve {} on {} either ({}); "
                        "falling back to {}",
                        self._provider_name,
                        surface.value,
                        request.model,
                        label,
                        evidence,
                        ladder.candidates[index + 1].surface.value
                        if index + 1 < len(ladder.candidates)
                        else "nothing",
                    )
                    if preferred is surface:
                        remember_preferred_surface_refusal(
                            self._provider_id,
                            request.model,
                            surface,
                            evidence=evidence,
                        )
                    if index + 1 >= len(ladder.candidates):
                        raise failure
                    remember_response_surfaces(
                        self._provider_id,
                        request.model,
                        known[index + 1 :],
                        evidence=evidence,
                    )
                    index += 1
                    candidate = ladder.candidates[index]
                    surface = candidate.surface
                    label = candidate.label
                    door_known = candidate.source in _KNOWN_SURFACE_SOURCES
                    continue
            attempted.append(surface)
            committed = False
            try:
                stream = self._stream_on_surface(
                    surface,
                    label,
                    request,
                    input_tokens=input_tokens,
                    request_id=request_id,
                    reasoning=reasoning,
                    affinity_policy=resolved_affinity_policy,
                )
                try:
                    async for event in stream:
                        committed = True
                        yield event
                finally:
                    # R06 pre-existing shape: ``async for`` does not close what
                    # it iterates: the door's stream is closed here, before
                    # this generator's aclose() returns (the same per-step
                    # ownership as ``application.execution``'s wrappers).
                    await close_stream_input(
                        stream,
                        owner="openai_chat_door",
                        source="provider",
                        preserved_error=sys.exception(),
                    )
                return
            except Exception as error:
                # On a guessed door a 404 is wrong-door evidence too: nothing
                # vouched for the path, so "not here" is a statement about it.
                evidence = _surface_failure_evidence(error, guessed=not door_known)
                if committed or evidence is None:
                    raise
                if door_known and region_refusal_on_cause_chain(error):
                    # 7.96.1. A country refusal on a door MCC knows is right is
                    # about the address the request came from, and every other
                    # door is behind the same address: probing them only
                    # spends dials the host refuses for the same reason before
                    # the proxy pool can move to another exit. On a *guessed*
                    # door the probe still runs, because there the vendor's
                    # wrong-door answer is sometimes this same country 403
                    # (anomalyco/opencode#47969) and the probe is what serves
                    # the request.
                    logger.info(
                        "{}_STREAM: {} refused {} for the caller's country on "
                        "a known surface; not probing the other surfaces "
                        "through the same address",
                        self._provider_name,
                        request.model,
                        surface.value,
                    )
                    raise
                if index + 1 < len(ladder.candidates):
                    # 7.114.0. Another *known* door remains, so the client's
                    # request moves to it inside this attempt -- no probe, and
                    # the door that answered wrong is remembered as gone for
                    # seven days. The last candidate keeps today's probe rung.
                    logger.warning(
                        "{}_STREAM: {} refused {} on {} in a way that names the "
                        "endpoint ({}); serving it from {}",
                        self._provider_name,
                        request.model,
                        surface.value,
                        label,
                        evidence,
                        ladder.candidates[index + 1].label,
                    )
                    remember_response_surfaces(
                        self._provider_id,
                        request.model,
                        known[index + 1 :],
                        evidence=evidence,
                    )
                    if preferred is surface:
                        remember_preferred_surface_refusal(
                            self._provider_id,
                            request.model,
                            surface,
                            evidence=evidence,
                        )
                    index += 1
                    candidate = ladder.candidates[index]
                    surface = candidate.surface
                    label = candidate.label
                    door_known = candidate.source in _KNOWN_SURFACE_SOURCES
                    continue
                learned = await self._probe_for_another_surface(
                    request.model, surface, attempted, evidence, known=known
                )
                if learned is None:
                    raise
                if preferred is surface:
                    remember_preferred_surface_refusal(
                        self._provider_id,
                        request.model,
                        surface,
                        evidence=evidence,
                    )
                if preferred is learned:
                    clear_preferred_surface_refusal(
                        self._provider_id, request.model, learned
                    )
                surface = learned
                label = ResolvedResponseSurface(
                    learned, ResponseSurfaceSource.LEARNED, "proved by a probe"
                ).label
                door_known = True

    async def _probe_guessed_surface(
        self, model_id: str, surface: ResponseSurface
    ) -> Exception | None:
        """Ask a door MCC is guessing at one tiny question.

        ``None`` means it answered and the client's request may follow it.
        Any exception is returned rather than raised so the caller can decide
        whether the host's answer was about the endpoint -- the same evidence
        test every other door goes through -- before it falls back. The probe
        is MCC's own question, so it carries neither the client's tools nor
        its context, and it is not counted as a rung of the client's ladder.
        """

        logger.warning(
            "{}_STREAM: {} has no known door; asking {} first",
            self._provider_name,
            model_id,
            surface.value,
        )
        with paused_wire_trace(), paused_ladder():
            try:
                await self._probe_surface(surface, model_id)
            except Exception as error:
                return error
        return None

    def _stream_on_surface(
        self,
        surface: ResponseSurface,
        label: str,
        request: MessagesRequest,
        *,
        input_tokens: int,
        request_id: str | None,
        reasoning: ReasoningPolicy,
        affinity_policy: RequestAffinityPolicy | None = None,
    ) -> AsyncIterator[str]:
        """Run this request on one named endpoint."""

        resolved_affinity_policy = self._resolved_affinity_policy(affinity_policy)
        if surface is ResponseSurface.MESSAGES:
            return self._messages.stream(
                request,
                input_tokens=input_tokens,
                reasoning=reasoning,
                surface_label=label,
                request_id=request_id,
                # R7b: the Messages surface header hook runs under this same
                # resolved policy instead of stat-ing the store per attempt.
                affinity_policy=resolved_affinity_policy,
            )
        if surface is ResponseSurface.RESPONSES:
            wire_notes: dict[str, str] = {}
            # The affinity/session declaration for the Responses surface under
            # the logical request's resolved policy (8.89.0), handed to both
            # the body build and the send so the header, the body key and the
            # wire record come from one answer.
            affinity = self._affinity_for_surface(
                ResponseSurface.RESPONSES, resolved_affinity_policy.policy
            )
            body, headers = self._responses.build_body(
                request,
                reasoning=reasoning,
                max_output_tokens=request.max_tokens,
                extra_body=self._responses_extra_body(request),
                wire_notes=wire_notes,
                affinity=affinity,
            )
            return self._responses.stream(
                request,
                input_tokens=input_tokens,
                reasoning=reasoning,
                body=body,
                headers=headers,
                surface_label=label,
                request_id=request_id,
                wire_notes=wire_notes,
                affinity=affinity,
            )
        runner = _OpenAIChatStreamRunner(
            self,
            request=request,
            input_tokens=input_tokens,
            request_id=request_id,
            reasoning=reasoning,
            surface_label=label,
            affinity_policy=resolved_affinity_policy,
        )
        return runner.run()

    async def _probe_for_another_surface(
        self,
        model_id: str,
        failed: ResponseSurface,
        attempted: list[ResponseSurface],
        evidence: str,
        *,
        known: Iterable[ResponseSurface] = (),
    ) -> ResponseSurface | None:
        """Ask the other endpoint one tiny question, and remember the answer.

        ``None`` means nothing else is worth trying, and the caller re-raises
        the host's own failure -- which is the point: a surface MCC could not
        prove never becomes a reason to stop offering a model.

        The fact written is ``(known - attempted) + [proved]``: since 7.114.0
        a learned row is a set, and every door the ladder knew but never got to
        is still worth trying on the next request. For a model with one known
        door -- every model but one -- that is exactly the proved surface and
        nothing else, which is what 7.113 wrote.
        """

        candidates = [
            candidate
            for candidate in alternative_surfaces(
                failed, self._profile.response_surfaces
            )
            if candidate not in attempted
        ]
        if not candidates:
            return None
        logger.warning(
            "{}_STREAM: {} refused {} in a way that names the endpoint ({}); "
            "probing {}",
            self._provider_name,
            model_id,
            failed.value,
            evidence,
            ", ".join(candidate.value for candidate in candidates),
        )
        for candidate in candidates:
            # The probe is MCC's own question, not the client's attempt: its
            # body must not land in the attempt's wire slot and its refusal
            # must not be counted as a rung of the client's ladder.
            with paused_wire_trace(), paused_ladder():
                try:
                    await self._probe_surface(candidate, model_id)
                except Exception as error:
                    logger.warning(
                        "{}_STREAM: {} does not serve {} either ({})",
                        self._provider_name,
                        candidate.value,
                        model_id,
                        type(error).__name__,
                    )
                    continue
            remember_response_surfaces(
                self._provider_id,
                model_id,
                [door for door in known if door not in attempted] + [candidate],
                evidence=evidence,
            )
            return candidate
        return None

    def _responses_extra_body(
        self, request: MessagesRequest
    ) -> Mapping[str, Any] | None:
        """The caller's ``extra_body`` for the Responses surface, or nothing.

        The same three rules the Chat Completions builder applies, read off the
        same policy: a profile that refuses one says so, a profile that does
        not carry one drops it, and a profile that does validates it first.
        Merged into the Responses body itself rather than handed to an SDK,
        because this surface has no SDK to hand it to.
        """

        extra = request.extra_body
        if not isinstance(extra, dict) or not extra:
            return None
        policy = self._profile.request_policy
        if policy.reject_extra_body_message:
            raise InvalidRequestError(policy.reject_extra_body_message)
        if not policy.include_extra_body:
            return None
        validated = deepcopy(extra)
        if policy.extra_body_validator is not None:
            try:
                policy.extra_body_validator(validated)
            except ValueError as exc:
                raise InvalidRequestError(str(exc)) from exc
        return validated

    async def _probe_surface(self, surface: ResponseSurface, model_id: str) -> None:
        """One ~16-token question to one endpoint. Raises what the host said."""

        if surface is ResponseSurface.MESSAGES:
            await self._messages.probe(model_id)
            return
        free_tier_tools = self._free_tier_probe_tools(model_id)
        if surface is ResponseSurface.RESPONSES:
            if free_tier_tools:
                await self._responses.probe(model_id, free_tier_tools=free_tier_tools)
            else:
                await self._responses.probe(model_id)
            return
        probe_body: dict[str, Any] = {
            "messages": [{"role": "user", "content": PROBE_PROMPT}]
        }
        inbound = current_fingerprint()
        extra_headers: dict[str, str] = (
            identity_headers_for_body(
                self._profile.client_identity,
                probe_body,
                inbound.session_id,
                inbound_sessions=inbound.opencode_session_ids,
            )
            if self._profile.client_identity is not None
            else {}
        )
        if self._profile.marketplace is not None:
            # 7.109.0: a probe on a marketplace is billed too, so it carries
            # the attempt's ceiling like every other call.
            attempt = current_marketplace_attempt()
            if attempt is not None and attempt.headers:
                extra_headers.update(attempt.headers)
        # The session-identity header (8.88.0), when the profile declares one:
        # a probe is an outbound request to the same door, and the host
        # refuses a request without the header the same way for a probe as for
        # a turn. ``None`` for every profile that declares no session identity.
        probe_session_headers = session_identity_headers(
            self._profile.session_identity,
            probe_body,
            existing_headers=extra_headers,
        )
        if probe_session_headers is not None:
            extra_headers = probe_session_headers
        identity: dict[str, Any] = (
            {"extra_headers": extra_headers} if extra_headers else {}
        )
        if not free_tier_tools:
            await self._client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": PROBE_PROMPT}],
                max_tokens=PROBE_MAX_OUTPUT_TOKENS,
                stream=False,
                **identity,
            )
            return
        # A free-tier model is behind a gate that refuses a non-streaming,
        # tool-less body whatever the model can do, so a probe in that shape
        # could only ever measure the gate. It asks in the shape the gate
        # admits -- streaming, carrying OpenCode's five names -- and reads
        # the stream to its end, discarding it.
        stream = await self._client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": PROBE_PROMPT}],
            max_tokens=PROBE_MAX_OUTPUT_TOKENS,
            stream=True,
            tools=_chat_probe_tools(free_tier_tools),
            **identity,
        )
        try:
            async for _chunk in stream:
                pass
        finally:
            await stream.close()

    def _free_tier_probe_tools(self, model_id: str) -> tuple[tuple[str, str], ...]:
        """The tools a surface probe of this model must carry, or ``()``.

        Non-empty only for a model of a profile that declares a free-tier
        catalogue, inside that scope, with the operator not opted out: the
        same answer a tool-less client request to it gets (7.92.3).
        """

        catalogue = self._profile.free_tier_tool_catalogue
        if catalogue is None:
            return ()
        return catalogue.roster_for_tool_less_request(
            model_id, zero_cost=model_is_zero_cost(self._provider_id, model_id)
        )


#: The surface sources that mean MCC *knows* a model's door (7.96.1): the
#: operator's override, a probe this deployment passed, a dated measurement
#: (7.114.0), the vendor's registry. ``PROFILE`` and ``DEFAULT`` are the door
#: nobody vouched for, where a country 403 may be the vendor's wrong-door
#: answer and the surface probe still runs.
_KNOWN_SURFACE_SOURCES = frozenset(
    {
        ResponseSurfaceSource.OVERRIDE,
        ResponseSurfaceSource.LEARNED,
        ResponseSurfaceSource.MEASURED,
        ResponseSurfaceSource.REGISTRY,
    }
)


#: How far up a ``__cause__`` chain the surface matcher looks. The stream
#: runner classifies an upstream refusal into an ``ExecutionFailure`` and
#: raises it ``from`` the original, so the host's own words are one link away;
#: a small bound keeps a pathological chain from being walked.
_SURFACE_CAUSE_DEPTH = 4


def _surface_failure_evidence(
    error: BaseException, *, guessed: bool = False
) -> str | None:
    """Read the endpoint complaint out of a failure, however it was wrapped.

    ``guessed`` widens the reading by exactly one status (7.114.0). A ``404``
    from a door MCC *guessed* at is the wrong-door answer: nothing was
    vouched for, so "no such path" is a statement about the path. A ``404``
    from a door MCC knows -- override, learned, measured, registry -- stays
    what ``providers/recovery/surface.py`` has always made it, a statement
    about the model name, and teaches nothing.
    """

    current: BaseException | None = error
    for _ in range(_SURFACE_CAUSE_DEPTH):
        if current is None:
            return None
        if isinstance(current, Exception):
            evidence = surface_shaped_failure(current)
            if evidence is not None:
                return evidence
            if guessed and upstream_status_code(current) == 404:
                return "HTTP 404 on a door MCC guessed"
        current = current.__cause__
    return None


def _legacy_function_call_chars(call: object) -> int:
    """Characters the deprecated ``delta.function_call`` delta carried (7.115.1).

    The pre-``tool_calls`` single-call shape -- ``{"name": ..., "arguments":
    ...}``, one frame at a time -- is decoded by ``chunks.py`` and read by no
    provider code: a host that used it would send a call MCC never saw, and
    the reply would look exactly like a model that stopped on its own. The
    2026-10-29 investigation could not rule that out from the log, because
    nothing counted the field. This counts it and nothing else reads it.

    A length rather than a structure, like every other shape field: the tally
    keeps no text. A frame carrying the field at all is one delta even if its
    parts are empty, so a bare ``function_call`` still counts as a sighting.
    """

    if isinstance(call, Mapping):
        name = call.get("name")
        arguments = call.get("arguments")
    else:
        name = getattr(call, "name", None)
        arguments = getattr(call, "arguments", None)
    return len(name if isinstance(name, str) else "") + len(
        arguments if isinstance(arguments, str) else ""
    )


def _delta_reasoning_details(delta: Any) -> Sequence[Any] | None:
    """Return non-empty ``delta.reasoning_details`` sequence, or ``None``."""
    details = getattr(delta, "reasoning_details", None)
    if details is None:
        extra = getattr(delta, "model_extra", None)
        if isinstance(extra, Mapping):
            details = extra.get("reasoning_details")
    if (
        isinstance(details, Sequence)
        and not isinstance(details, (str, bytes))
        and details
    ):
        return details
    return None


def _reasoning_details_chars(details: Sequence[Any]) -> int:
    """Return bounded character count for a ``reasoning_details`` delta payload."""
    try:
        return len(
            json.dumps(details, ensure_ascii=False, separators=(",", ":"), default=str)
        )
    except TypeError, ValueError, RecursionError:
        return len(str(details))


def _iter_chat_content_parts(
    content: Any,
    think_parser: ThinkTagParser,
) -> Iterator[tuple[ContentChunk, bool]]:
    """Yield ``(chunk, from_think_tag)`` pairs from Chat Completions content."""
    if isinstance(content, str):
        for chunk in think_parser.feed(content):
            yield chunk, True
        return
    if not isinstance(content, list):
        return

    for item in content:
        if isinstance(item, str):
            for chunk in think_parser.feed(item):
                yield chunk, True
            continue
        if not isinstance(item, Mapping):
            continue

        item_type = item.get("type")
        if item_type == "text":
            text = item.get("text")
            if isinstance(text, str):
                for chunk in think_parser.feed(text):
                    yield chunk, True
        elif item_type == "thinking":
            thinking = item.get("thinking")
            if isinstance(thinking, str):
                yield ContentChunk(ContentType.THINKING, thinking), False
            elif isinstance(thinking, list):
                for part in thinking:
                    if isinstance(part, str):
                        yield ContentChunk(ContentType.THINKING, part), False
                    elif (
                        isinstance(part, Mapping)
                        and part.get("type") == "text"
                        and isinstance(part.get("text"), str)
                    ):
                        yield ContentChunk(ContentType.THINKING, part["text"]), False


def _iter_chat_content(
    content: Any,
    think_parser: ThinkTagParser,
) -> Iterator[ContentChunk]:
    """Yield text and native thinking text from Chat Completions content.

    Most OpenAI-compatible hosts stream ``delta.content`` as a string. Mistral
    can stream it as typed chunks while reasoning is enabled: ``thinking``
    chunks contain nested text chunks, and answer text can arrive beside them
    in the transition frame.
    """
    for chunk, _from_think_tag in _iter_chat_content_parts(content, think_parser):
        yield chunk


#: The keyword names ``AsyncCompletions.create`` accepts, plus its transport
#: keywords (``extra_headers``/``extra_query``/``extra_body``/``timeout``).
#: The SDK's ``create`` takes a closed list with no ``**kwargs``; pinned
#: against the installed SDK by ``tests/providers/test_affinity_policy_wire.py``
#: so an SDK upgrade that drops a name fails a test rather than a request.
CHAT_COMPLETIONS_SDK_KWARGS: frozenset[str] = frozenset(
    {
        "audio",
        "extra_body",
        "extra_headers",
        "extra_query",
        "frequency_penalty",
        "function_call",
        "functions",
        "logit_bias",
        "logprobs",
        "max_completion_tokens",
        "max_tokens",
        "messages",
        "metadata",
        "modalities",
        "model",
        "moderation",
        "n",
        "parallel_tool_calls",
        "prediction",
        "presence_penalty",
        "prompt_cache_key",
        "prompt_cache_options",
        "prompt_cache_retention",
        "reasoning_effort",
        "response_format",
        "safety_identifier",
        "seed",
        "service_tier",
        "stop",
        "store",
        "stream",
        "stream_options",
        "temperature",
        "timeout",
        "tool_choice",
        "tools",
        "top_logprobs",
        "top_p",
        "user",
        "verbosity",
        "web_search_options",
    }
)


def _chat_create_kwargs(
    body: Mapping[str, Any], *, wired_keys: Iterable[str] = ()
) -> dict[str, Any]:
    """The keyword arguments for ``chat.completions.create``.

    A configured affinity body field whose name the SDK's closed parameter
    list does not accept (8.89.0) is passed through ``extra_body`` instead:
    the SDK merges ``extra_body`` into the JSON body at the root, so the
    configured field reaches the wire exactly as a built-in one does. Every
    other key is handed to the SDK exactly as before -- with a default
    ``prompt_cache_key`` or no policy at all this is the mapping it always got.
    """
    moved = [
        key
        for key in wired_keys
        if key and key in body and key not in CHAT_COMPLETIONS_SDK_KWARGS
    ]
    if not moved:
        return dict(body)
    sdk = {key: value for key, value in body.items() if key not in moved}
    existing = sdk.get("extra_body")
    merged: dict[str, Any] = dict(existing) if isinstance(existing, Mapping) else {}
    for key in moved:
        # A key the caller's own extra_body already carries keeps its value.
        merged.setdefault(key, body[key])
    sdk["extra_body"] = merged
    return sdk


class _OpenAIChatStreamRunner:
    """Own one OpenAI-chat request's stream, parsing, and recovery state."""

    def __init__(
        self,
        provider: OpenAIChatProvider,
        *,
        request: MessagesRequest,
        input_tokens: int,
        request_id: str | None,
        reasoning: ReasoningPolicy,
        surface_label: str = "",
        affinity_policy: RequestAffinityPolicy | None = None,
    ) -> None:
        self._provider = provider
        self._surface_label = surface_label
        self._request = request
        # What the body build leaves out of this request, recorded on every
        # send of it -- the first, each create-level retry and each recovery
        # continuation -- because none of them puts it back. Empty, and so
        # recording nothing, for every request with nothing left out. The
        # schema note (7.105.1) is ``{}`` on every host without a declared
        # Chat schema dialect.
        self._wire_notes: dict[str, Any] = {
            **empty_system_messages_note(request.messages),
            # 8.16.1: the carriers this door will not send. A pure function of
            # the request, counted with the very predicate
            # ``_redacted_reasoning_details`` leaves them out by, so the line
            # and the body cannot disagree -- ``{}`` for every history that
            # carries none, which is every history until a carrier exists.
            **carrier_foreign_note_for_history(request.messages),
            **provider.tool_schema_wire_note(request),
        }
        # The prompt-cache lifetime this attempt sends (7.106.0), or ``None``
        # -- every request while nothing is set, and every host but
        # OpenRouter's Claude upstreams and Azure OpenAI -- which leaves the
        # body exactly as built and records nothing.
        self._prompt_cache = chat_prompt_cache_choice(
            request, provider_id=provider._provider_id
        )
        # The affinity/session declaration for this logical request on the Chat
        # Completions surface (8.89.0), resolved once before any send so every
        # attempt -- create-level retries and mid-stream recovery continuations
        # included -- carries the same header names, body key and value. A
        # shared-policy save during the request reaches the next request.
        resolved_policy = (
            affinity_policy
            if affinity_policy is not None
            else request_affinity_policy(provider._provider_id)
        )
        self._affinity = provider._affinity_for_surface(
            ResponseSurface.CHAT_COMPLETIONS, resolved_policy.policy
        )
        # The provider session-identity header value for this request (8.88.0),
        # resolved once before any send so every attempt -- create-level retries
        # and mid-stream recovery continuations included -- carries the same
        # value. ``None`` for every profile that declares no session identity
        # and every request whose policy declares none, which leaves the
        # requests it sends byte-identical.
        self._session_identity_value = resolve_session_identity_value(
            self._affinity.session_identity, request
        )
        # The price ceiling this attempt sends (7.109.0), or ``None`` -- every
        # request on every host but a marketplace with a profile set -- which
        # adds no keyword to any create call and records nothing.
        self._marketplace: MarketplaceChoice | None = None
        if provider._profile.marketplace is not None:
            attempt = current_marketplace_attempt()
            if attempt is not None and attempt.model_id == request.model:
                self._marketplace = attempt.choice
            else:
                try:
                    self._marketplace = provider.marketplace_choice_for(request.model)
                except InvalidRequestError as refused:
                    raise refusal_failure(refused.message) from refused
            if self._marketplace is not None:
                self._wire_notes.update(self._marketplace.wire_note())
        self._input_tokens = input_tokens
        self._request_id = request_id
        self._reasoning = reasoning
        self._message_id = f"msg_{uuid.uuid4()}"
        self._tool_calls = OpenAIToolCallAssembler(
            record_extra_content=provider._record_tool_call_extra_content,
            # Built from the same request the body was built from, so the two
            # halves of one translation cannot disagree.
            tool_names=provider.tool_name_codec(request),
        )

    def _marketplace_kwargs(self) -> dict[str, Any]:
        """``{}`` -- the call as it always was -- unless a ceiling applies."""

        if self._marketplace is None:
            return {}
        return {"marketplace": self._marketplace}

    def _record_stop_sequence_clamp(self, body: dict[str, Any]) -> None:
        """Record the Chat ``stop`` clamp this body actually carries, if any.

        A client list longer than the limit is cut to its first ``limit``
        entries by the body build, and
        :func:`build_openai_chat_request_body` never records that itself --
        the attempt's ``params.wire`` is this mapping. Records nothing for a
        request at or below the cap, for a policy without a limit (every host
        but Command Code's, unless an operator opted one in), or for a body
        whose ``stop`` an override replaced.

        Derived from the **built** body rather than from the request alone,
        because :func:`apply_model_parameter_overrides` runs after the clamp
        and wins: a ``stop`` list the operator forced is never shortened
        (Q3, decision of 2026-12-04), so recording a clamp there would be
        false. The predicate is therefore "the client asked for more than the
        limit *and* the body carries exactly the clamped prefix", which is
        true only when the clamp is what reached the wire.
        """

        requested = self._request.stop_sequences
        if not requested:
            return
        limit = chat_stop_sequence_limit(
            self._provider.effective_request_policy_for(
                self._request.model, self._provider._profile.request_policy
            ),
            provider_id=self._provider._provider_id,
            model=str(body.get("model") or ""),
        )
        if limit is None or len(requested) <= limit:
            return
        if body.get("stop") != list(requested[:limit]):
            return
        self._wire_notes[CHAT_STOP_SEQUENCES_CLAMPED] = stop_sequences_clamped_note(
            limit, len(requested)
        )

    async def run(self) -> AsyncIterator[str]:
        """Convert the upstream OpenAI-chat stream into Anthropic SSE."""
        tag = self._provider._provider_name
        req_tag = f" request_id={self._request_id}" if self._request_id else ""
        ledger = self._new_ledger()
        config = self._provider._config
        recovery = RecoveryController(
            provider_name=tag,
            request_id=self._request_id,
            holdback_seconds=config.commit_holdback_seconds,
            holdback_chars=config.commit_holdback_chars,
            reasoning_commits=not config.fallback_on_reasoning_only,
            early_retry_attempts=config.early_retry_attempts,
            midstream_recovery_attempts=config.midstream_recovery_attempts,
        )

        def hold_event(event: str) -> Iterator[str]:
            yield from recovery.push(event)

        def hold_events(events: Iterator[str]) -> Iterator[str]:
            for event in events:
                yield from hold_event(event)

        body = self._provider._build_request_body(
            self._request,
            reasoning=self._reasoning,
            # The same mapping every send of this body records beside it
            # (8.19.0). A build that has nothing to say -- every host but the
            # two Google doors, and every Google request whose signatures were
            # all captured -- leaves it exactly as it was.
            wire_notes=self._wire_notes,
            # The affinity/session declaration resolved once at runner start
            # (8.89.0): the body key and the header value come from one answer.
            affinity=self._affinity,
        )
        # Read off the body just built, after every postprocessor and the
        # operator's own override, so the line and the body cannot disagree.
        # ``{}`` for every request at or below the cap -- every request on
        # this machine's log -- and for every host but Command Code's.
        self._record_stop_sequence_clamp(body)
        # The same body back -- not a copy -- when no lifetime was chosen.
        body = apply_chat_prompt_cache_lifetime(
            body, self._prompt_cache, self._wire_notes
        )
        request_stream_usage(body)
        affinity_spec = self._affinity.cache_affinity
        # 8.91.0: ``resolve_affinity_value`` -- the opt-in incoming client
        # session id (validated, digest fallback) when the policy sets
        # ``incoming``, else the digest; resolved once for this request so
        # every attempt and recovery continuation carries the same value.
        affinity_digest = (
            resolve_affinity_value(affinity_spec, self._request)
            if affinity_spec is not None and affinity_spec.is_active()
            else None
        )
        output_reasoning = self._reasoning.output_enabled
        # F-HP-1a: the body snapshot and the trace row are only ever read at
        # DEBUG; at INFO the record is discarded, so neither is built.
        if trace_enabled():
            trace_event(
                stage="provider",
                event="provider.request.sent",
                source="provider",
                provider=tag,
                request_id=self._request_id,
                gateway_model=self._request.model,
                downstream_model=body.get("model"),
                message_count=len(body.get("messages", [])),
                tool_count=len(body.get("tools", [])),
                body=provider_chat_body_snapshot(body),
            )

        think_parser = ThinkTagParser()
        heuristic_parser = HeuristicToolParser()
        finish_reason = None
        usage_info = None
        tool_argument_aliases: dict[str, dict[str, str]] = {}
        tool_argument_alias_buffers: dict[int, str] = {}
        observed_native_field: ReasoningWireField | None = None
        observed_think_tags = False

        async with self._provider._rate_limiter.concurrency_slot():
            while True:
                if not ledger.message_started:
                    for event in hold_event(ledger.message_start()):
                        yield event
                stream: Any | None = None
                stream_opened = False
                shape: ResponseShape | None = None
                try:
                    stream, body = await self._provider._create_stream(
                        body,
                        surface_label=self._surface_label,
                        wire_notes=self._wire_notes,
                        **self._marketplace_kwargs(),
                        **(
                            {"affinity_digest": affinity_digest}
                            if affinity_digest is not None
                            else {}
                        ),
                        session_identity_value=self._session_identity_value,
                        affinity=self._affinity,
                    )
                    stream_opened = True
                    # Opposite the wire body recorded at the commit boundary:
                    # what came back, by shape only. Started here because a
                    # create that never opened has no reply to describe.
                    shape = start_response_shape()
                    # Only now can upstream bytes arrive, so only now does the
                    # holdback window mean anything.
                    recovery.upstream_opened()
                    tool_argument_aliases = self._provider._tool_argument_aliases(body)
                    async for chunk in stream:
                        if shape is not None:
                            shape.note_chunk(time.monotonic())
                        chunk_usage = getattr(chunk, "usage", None)
                        if chunk_usage is not None:
                            usage_info = chunk_usage
                            if shape is not None:
                                shape.note_usage(chunk_usage)

                        if not chunk.choices:
                            continue

                        choice = chunk.choices[0]
                        delta = choice.delta
                        if delta is None:
                            continue

                        if choice.finish_reason:
                            finish_reason = choice.finish_reason
                            if shape is not None:
                                shape.note_finish(finish_reason)
                            logger.debug("{} finish_reason: {}", tag, finish_reason)

                        reasoning_field, reasoning = (
                            self._provider._profile.reasoning_delta_with_field(delta)
                        )
                        details = _delta_reasoning_details(delta)
                        legacy_call = getattr(delta, "function_call", None)
                        # Where this model actually generated. Stamped on the
                        # raw chunk, not on the SSE MCC forwards, because the
                        # forwarded events are assembled: tool arguments are
                        # held until their JSON parses, and a reasoning delta
                        # the client's policy hides is never forwarded at all
                        # while its tokens are still in the count the rate
                        # divides. One basis, end to end.
                        if (
                            reasoning
                            or delta.content
                            or delta.tool_calls
                            or legacy_call
                        ):
                            recovery.generation.stamp()
                        if reasoning and reasoning_field is not None:
                            if observed_native_field is None:
                                observed_native_field = reasoning_field
                            if shape is not None:
                                shape.note_field(reasoning_field, len(reasoning))
                        if shape is not None and details is not None:
                            shape.note_field(
                                "reasoning_details",
                                _reasoning_details_chars(details),
                            )
                        if shape is not None and delta.content:
                            shape.note_field("content", len(delta.content))
                        if shape is not None and delta.tool_calls:
                            shape.note_field("tool_calls", len(delta.tool_calls))
                        if shape is not None and legacy_call is not None:
                            # Read through ``getattr`` like ``chunk.usage``
                            # above: MCC's own chunk declares this field, but a
                            # chunk object that does not carry it is not an
                            # error, and an AttributeError on the reply path
                            # would turn a real answer into an internal 500.
                            # Recording only (7.115.1): the deprecated
                            # single-call shape this door parses and has
                            # never read. Counting it says whether a host
                            # used it -- the one blind spot the 2026-10-29
                            # investigation left open -- without changing
                            # one byte of what the client receives.
                            shape.note_field(
                                "function_call",
                                _legacy_function_call_chars(legacy_call),
                            )
                        if output_reasoning and reasoning is not None:
                            for event in hold_events(ledger.ensure_thinking_block()):
                                yield event
                            if reasoning:
                                for event in hold_event(
                                    ledger.emit_thinking_delta(reasoning)
                                ):
                                    yield event

                        for event in self._provider._handle_extra_reasoning(
                            delta,
                            ledger,
                            output_reasoning=output_reasoning,
                            # The caller's own answer to "did this delta carry
                            # native reasoning text", so the hook de-duplicates
                            # against the text that was just emitted above --
                            # whichever field this profile declares.
                            native_reasoning=reasoning,
                        ):
                            for out_event in hold_event(event):
                                yield out_event

                        if delta.content:
                            for part, from_think_tag in _iter_chat_content_parts(
                                delta.content,
                                think_parser,
                            ):
                                if part.type == ContentType.THINKING:
                                    if from_think_tag and part.content:
                                        observed_think_tags = True
                                        if shape is not None:
                                            shape.count_reasoning("think_tag_deltas", 1)
                                            shape.count_reasoning(
                                                "think_tag_chars", len(part.content)
                                            )
                                    if not output_reasoning:
                                        continue
                                    for event in hold_events(
                                        ledger.ensure_thinking_block()
                                    ):
                                        yield event
                                    for event in hold_event(
                                        ledger.emit_thinking_delta(part.content)
                                    ):
                                        yield event
                                else:
                                    (
                                        filtered_text,
                                        detected_tools,
                                    ) = heuristic_parser.feed(part.content)

                                    if filtered_text:
                                        for event in hold_events(
                                            ledger.ensure_text_block()
                                        ):
                                            yield event
                                        for event in hold_event(
                                            ledger.emit_text_delta(filtered_text)
                                        ):
                                            yield event

                                    for tool_use in detected_tools:
                                        for event in iter_heuristic_tool_use_sse(
                                            ledger,
                                            tool_use,
                                            tool_names=self._tool_calls.tool_names,
                                        ):
                                            for out_event in hold_event(event):
                                                yield out_event

                        if delta.tool_calls:
                            for event in hold_events(ledger.close_content_blocks()):
                                yield event
                            for tool_call in delta.tool_calls:
                                extra_content = tool_call_extra_content(tool_call)
                                tool_call_info = {
                                    "index": tool_call.index,
                                    "id": tool_call.id,
                                    "function": {
                                        "name": tool_call.function.name,
                                        "arguments": tool_call.function.arguments,
                                    },
                                }
                                if extra_content:
                                    tool_call_info["extra_content"] = extra_content
                                for event in self._tool_calls.process_tool_call(
                                    tool_call_info,
                                    ledger,
                                    tool_argument_aliases=tool_argument_aliases,
                                    tool_argument_alias_buffers=tool_argument_alias_buffers,
                                ):
                                    if event == REASONING_HEARTBEAT:
                                        # Not SSE and not output: it says the
                                        # stream is alive while arguments
                                        # buffer. Pushing it into the holdback
                                        # would commit the route on nothing.
                                        yield event
                                        continue
                                    for out_event in hold_event(event):
                                        yield out_event

                    if finish_reason is None:
                        raise TruncatedProviderStreamError(
                            "Provider stream ended without finish_reason."
                        )
                    if shape is not None:
                        # The Chat door substitutes a ``cl100k`` estimate when
                        # the host reports no ``completion_tokens``. An
                        # estimate cannot back a rate -- not even over a
                        # measured clock -- so the count is marked and the
                        # window is deliberately not stored: a group rate reads
                        # these columns only, and it must not be able to
                        # include a number nobody measured.
                        if usage_int(usage_info, "completion_tokens") is None:
                            shape.note_estimated_tokens()
                        else:
                            shape.note_generation(
                                recovery.generation.first_at,
                                recovery.generation.last_at,
                            )
                        # 8.20.1: every tool call this reply carried, reduced
                        # to four facts. The ledger already assembles each
                        # call's argument string for the client, so this reads
                        # what was sent rather than a second parse of the
                        # stream -- and keeps none of it.
                        for block in ledger.tool_blocks():
                            shape.note_tool_call(block.name, block.content)
                    record_response_shape(shape)
                    break

                except asyncio.CancelledError, GeneratorExit:
                    raise
                except Exception as error:
                    if self._prompt_cache is not None and not stream_opened:
                        # Recording only: the error below is handled exactly
                        # as it would be with no lifetime chosen.
                        note_chat_prompt_cache_refusal(
                            error,
                            provider_id=self._provider._provider_id,
                            model_id=self._request.model,
                            choice=self._prompt_cache,
                        )
                    generated_output = has_committed_sse_output(ledger)
                    complete_tool_salvageable = (
                        generated_output
                        and ledger.has_emitted_tool_block()
                        and all_emitted_tools_complete(ledger, self._request)
                    )
                    decision = recovery.advance_failure(
                        error,
                        stream_opened=stream_opened,
                        generated_output=generated_output,
                        complete_tool_salvageable=complete_tool_salvageable,
                    )
                    if decision.action == RecoveryFailureAction.EARLY_RETRY:
                        record_recovery_event(RECOVERY_EARLY_RETRIES)
                        ledger = self._new_ledger()
                        think_parser = ThinkTagParser()
                        heuristic_parser = HeuristicToolParser()
                        finish_reason = None
                        usage_info = None
                        tool_argument_aliases = {}
                        tool_argument_alias_buffers = {}
                        observed_native_field = None
                        observed_think_tags = False
                        continue

                    if decision.action == RecoveryFailureAction.MIDSTREAM_RECOVERY:
                        try:
                            recovery_events = await self._recovery_events(
                                body=body,
                                ledger=ledger,
                                error=error,
                                tool_argument_alias_buffers=tool_argument_alias_buffers,
                                output_reasoning=output_reasoning,
                            )
                        except Exception as recovery_error:
                            trace_event(
                                stage="provider",
                                event="provider.recovery.failed",
                                source="provider",
                                provider=tag,
                                request_id=self._request_id,
                                exc_type=type(recovery_error).__name__,
                            )
                            recovery_events = None
                        if recovery_events is not None:
                            record_recovery_event(RECOVERY_MIDSTREAM_RECOVERIES)
                            for event in recovery.flush_uncommitted(decision):
                                yield event
                            for event in recovery_events:
                                yield event
                            return

                    self._provider._log_stream_transport_error(
                        tag, req_tag, error, request_id=self._request_id
                    )
                    failure = classify_provider_failure(
                        error,
                        provider_name=tag,
                        read_timeout_s=self._provider._config.http_read_timeout,
                        request_id=self._request_id,
                        mark_rate_limited=(
                            self._provider._rate_limiter.extend_reactive_block
                        ),
                        provider_failure_override=(
                            self._provider._provider_failure_override
                        ),
                        cooldown=config.rate_limit_cooldown(),
                        mark_rate_limited_enabled=not config.routes_around_model,
                    )
                    error_trace: dict[str, Any] = {
                        "stage": "provider",
                        "event": "provider.response.error",
                        "source": "provider",
                        "provider": tag,
                        "request_id": self._request_id,
                        "exc_type": type(error).__name__,
                        "failure_kind": failure.kind.value,
                        "status_code": failure.status_code,
                        "provider_retryable": failure.retryable,
                    }
                    if self._provider._config.log_api_error_tracebacks:
                        error_trace["error_message"] = failure.message
                    trace_event(**error_trace)
                    if (
                        not decision.committed
                        and decision.has_buffered
                        and complete_tool_salvageable
                    ):
                        for event in recovery.flush():
                            yield event
                    elif not decision.committed:
                        recovery.discard()
                        raise failure from error
                    for event in ledger.close_unclosed_blocks():
                        yield event
                    raise failure from error
                finally:
                    if stream is not None:
                        await close_provider_stream(
                            stream,
                            active_error=sys.exception(),
                            provider_name=tag,
                            request_id=self._request_id,
                        )

        remaining = think_parser.flush()
        if remaining:
            if remaining.type == ContentType.THINKING:
                if remaining.content:
                    observed_think_tags = True
                    if shape is not None:
                        shape.count_reasoning("think_tag_deltas", 1)
                        shape.count_reasoning("think_tag_chars", len(remaining.content))
                        record_response_shape(shape)
                if not output_reasoning:
                    remaining = None
                else:
                    for event in hold_events(ledger.ensure_thinking_block()):
                        yield event
                    for event in hold_event(
                        ledger.emit_thinking_delta(remaining.content)
                    ):
                        yield event
            if remaining and remaining.type == ContentType.TEXT:
                for event in hold_events(ledger.ensure_text_block()):
                    yield event
                for event in hold_event(ledger.emit_text_delta(remaining.content)):
                    yield event

        for tool_use in heuristic_parser.flush():
            for event in iter_heuristic_tool_use_sse(
                ledger, tool_use, tool_names=self._tool_calls.tool_names
            ):
                for out_event in hold_event(event):
                    yield out_event

        has_emitted_tool = ledger.has_emitted_tool_block()
        has_content_blocks = (
            ledger.blocks.text_index != -1
            or ledger.blocks.thinking_index != -1
            or has_emitted_tool
        )
        if not has_content_blocks or (
            not has_emitted_tool
            and not ledger.accumulated_text.strip()
            and ledger.accumulated_reasoning.strip()
        ):
            for event in hold_events(ledger.ensure_text_block()):
                yield event
            for event in hold_event(ledger.emit_text_delta(" ")):
                yield event

        for event in self._tool_calls.flush_tool_argument_alias_buffers(
            ledger, tool_argument_aliases, tool_argument_alias_buffers
        ):
            for out_event in hold_event(event):
                yield out_event

        for event in self._tool_calls.flush_task_arg_buffers(ledger):
            for out_event in hold_event(event):
                yield out_event

        for event in hold_events(ledger.close_all_blocks()):
            yield event

        completion = usage_int(usage_info, "completion_tokens")
        if isinstance(completion, int):
            output_tokens = completion
        else:
            output_tokens = ledger.estimate_output_tokens()
        provider_input = usage_int(usage_info, "prompt_tokens")
        if provider_input is not None:
            logger.debug(
                "TOKEN_ESTIMATE: our={} provider={} diff={:+d}",
                self._input_tokens,
                provider_input,
                provider_input - self._input_tokens,
            )
        usage_fields = self._provider._anthropic_usage_fields(usage_info)
        input_tokens = (
            provider_input if provider_input is not None else self._input_tokens
        )
        cache_read = usage_fields.get("cache_read_input_tokens")
        if provider_input is not None and isinstance(cache_read, int):
            # The two protocols count this differently: an OpenAI-family
            # ``prompt_tokens`` *includes* the tokens served from cache, while
            # Anthropic's ``input_tokens`` excludes them and expects the caller
            # to add ``cache_read_input_tokens`` back for the total. Emitting
            # the OpenAI number under the Anthropic name double-counts every
            # cache hit, which on a warm 268k-token prompt is nearly 2x.
            input_tokens = max(0, provider_input - cache_read)
        observed_channel: str | None = (
            observed_native_field
            if observed_native_field is not None
            else ("think_tags" if observed_think_tags else None)
        )
        if observed_channel is not None:
            self._provider._remember_observed_reasoning_channel(
                self._request.model,
                observed_channel,
                evidence=f"stream {observed_channel}",
            )
        trace_event(
            stage="provider",
            event="provider.response.completed",
            source="provider",
            provider=tag,
            request_id=self._request_id,
            finish_reason=(None if finish_reason is None else str(finish_reason)),
            output_tokens=output_tokens,
            prompt_tokens=input_tokens,
            prompt_tokens_estimate=self._input_tokens,
        )
        for event in hold_event(
            ledger.message_delta(
                ledger.final_stop_reason(map_stop_reason(finish_reason)),
                output_tokens,
                input_tokens=input_tokens,
                usage_fields=self._provider._anthropic_usage_fields(usage_info),
            )
        ):
            yield event
        for event in hold_event(ledger.message_stop()):
            yield event
        for event in recovery.flush():
            yield event

    async def _collect_recovery_text(
        self, body: dict[str, Any], *, include_reasoning: bool
    ) -> tuple[str, str]:
        """Collect a complete text/reasoning continuation stream."""
        last_error: Exception | None = None
        for attempt in range(MIDSTREAM_RECOVERY_ATTEMPTS):
            stream: Any | None = None
            try:
                stream, _ = await self._provider._create_stream(
                    body,
                    surface_label=self._surface_label,
                    wire_notes=self._wire_notes,
                    **self._marketplace_kwargs(),
                    session_identity_value=self._session_identity_value,
                    affinity=self._affinity,
                )
                text_parts: list[str] = []
                thinking_parts: list[str] = []
                terminal_seen = False
                async for chunk in stream:
                    if not getattr(chunk, "choices", None):
                        continue
                    choice = chunk.choices[0]
                    if choice.finish_reason is not None:
                        terminal_seen = True
                    delta = choice.delta
                    if delta is None:
                        continue
                    if include_reasoning:
                        reasoning = self._provider._profile.reasoning_delta(delta)
                        if reasoning:
                            thinking_parts.append(reasoning)
                    content = getattr(delta, "content", None)
                    if isinstance(content, str) and content:
                        text_parts.append(content)
                if not terminal_seen:
                    raise TruncatedProviderStreamError(
                        "Recovery stream ended without finish_reason."
                    )
                return "".join(text_parts), "".join(thinking_parts)
            except Exception as error:
                last_error = error
                if not is_retryable_stream_error(error):
                    raise
                trace_event(
                    stage="provider",
                    event="provider.recovery.retry",
                    source="provider",
                    provider=self._provider._provider_name,
                    recovery_kind="openai_text",
                    attempt=attempt + 1,
                    max_attempts=MIDSTREAM_RECOVERY_ATTEMPTS,
                    exc_type=type(error).__name__,
                )
            finally:
                if stream is not None:
                    await maybe_await_aclose(stream)
        if last_error is not None:
            raise last_error
        return "", ""

    async def _recovery_events(
        self,
        *,
        body: dict[str, Any],
        ledger: AnthropicStreamLedger,
        error: Exception,
        tool_argument_alias_buffers: dict[int, str],
        output_reasoning: bool,
    ) -> list[str] | None:
        """Build terminal recovery events when the interrupted stream permits it."""
        if not is_retryable_stream_error(error):
            return None

        if ledger.has_emitted_tool_block():
            if not all_emitted_tools_complete(ledger, self._request):
                repair_events = await self._repair_tool_args(
                    body=body,
                    ledger=ledger,
                    tool_argument_alias_buffers=tool_argument_alias_buffers,
                )
                if repair_events is None:
                    return None
            else:
                repair_events = []
            events = list(repair_events)
            events.extend(ledger.close_all_blocks())
            events.append(
                ledger.message_delta(
                    ledger.final_stop_reason("end_turn"),
                    ledger.estimate_output_tokens(),
                )
            )
            events.append(ledger.message_stop())
            trace_event(
                stage="provider",
                event="provider.recovery.tool_salvaged",
                source="provider",
                provider=self._provider._provider_name,
                request_id=self._request_id,
            )
            record_recovery_event(RECOVERY_SALVAGES)
            return events

        partial_text = ledger.accumulated_text
        partial_thinking = ledger.accumulated_reasoning
        if not partial_text and not partial_thinking:
            return None

        recovery_body = make_text_recovery_body(body, partial_text, partial_thinking)
        text, thinking = await self._collect_recovery_text(
            recovery_body, include_reasoning=output_reasoning
        )
        text_suffix = continuation_suffix(partial_text, text)
        thinking_suffix = continuation_suffix(partial_thinking, thinking)
        events: list[str] = []
        if thinking_suffix:
            events.extend(ledger.ensure_thinking_block())
            events.append(ledger.emit_thinking_delta(thinking_suffix))
        if text_suffix:
            events.extend(ledger.ensure_text_block())
            events.append(ledger.emit_text_delta(text_suffix))
        if not events:
            return None
        events.extend(ledger.close_all_blocks())
        events.append(
            ledger.message_delta(
                ledger.final_stop_reason("end_turn"), ledger.estimate_output_tokens()
            )
        )
        events.append(ledger.message_stop())
        trace_event(
            stage="provider",
            event="provider.recovery.continued",
            source="provider",
            provider=self._provider._provider_name,
            request_id=self._request_id,
        )
        record_recovery_event(RECOVERY_SALVAGES)
        return events

    async def _repair_tool_args(
        self,
        *,
        body: dict[str, Any],
        ledger: AnthropicStreamLedger,
        tool_argument_alias_buffers: dict[int, str],
    ) -> list[str] | None:
        schemas = tool_schemas_by_name(self._request)
        events: list[str] = []
        for tool_index, state in started_tool_states(ledger):
            block = ledger.tool_block_for_tool_index(tool_index)
            emitted_prefix = block.content if block is not None else ""
            repair_prefix = emitted_prefix
            if not repair_prefix and state.name == "Task" and state.task_arg_buffer:
                repair_prefix = state.task_arg_buffer
            if not repair_prefix and tool_index in tool_argument_alias_buffers:
                repair_prefix = tool_argument_alias_buffers[tool_index]
            if (
                parse_complete_tool_input(repair_prefix, state.name, schemas)
                is not None
            ):
                if not emitted_prefix and repair_prefix:
                    events.append(ledger.emit_tool_delta(tool_index, repair_prefix))
                continue

            schema = schemas.get(state.name)
            recovery_body = make_tool_repair_body(
                body,
                tool_name=state.name,
                prefix=repair_prefix,
                input_schema=schema.input_schema if schema is not None else None,
            )
            accepted_suffix: str | None = None
            for attempt in range(MIDSTREAM_RECOVERY_ATTEMPTS):
                text, _ = await self._collect_recovery_text(
                    recovery_body, include_reasoning=False
                )
                repair = accept_tool_json_repair(
                    repair_prefix,
                    text,
                    tool_name=state.name,
                    schemas=schemas,
                )
                if repair is not None:
                    accepted_suffix = repair.suffix
                    trace_event(
                        stage="provider",
                        event="provider.recovery.tool_repaired",
                        source="provider",
                        provider=self._provider._provider_name,
                        tool_name=state.name,
                        attempt=attempt + 1,
                    )
                    break
            if accepted_suffix is None:
                return None
            to_emit = (
                accepted_suffix if emitted_prefix else repair_prefix + accepted_suffix
            )
            if to_emit:
                events.append(ledger.emit_tool_delta(tool_index, to_emit))
        if not all_emitted_tools_complete(ledger, self._request):
            return None
        return events

    def _new_ledger(self) -> AnthropicStreamLedger:
        return AnthropicStreamLedger(
            self._message_id,
            self._request.model,
            self._input_tokens,
            log_raw_events=self._provider._config.log_raw_sse_events,
        )


def _apply_listing_defaults(
    info: ProviderModelInfo, listing: OpenAIModelListing
) -> ProviderModelInfo:
    """Tag a supplementary listing's row with default modalities/type when unset."""
    default_modalities = (
        DeclaredModalities(
            inputs=listing.default_declared_modalities[0],
            outputs=listing.default_declared_modalities[1],
        )
        if listing.default_declared_modalities is not None
        else None
    )
    default_type = (
        listing.default_model_type.strip().lower()
        if isinstance(listing.default_model_type, str)
        and listing.default_model_type.strip()
        else None
    )
    if default_modalities is None and default_type is None:
        return info
    declared = info.declared or ProviderModelDeclaration()
    modalities = (
        declared.modalities if declared.modalities is not None else default_modalities
    )
    model_type = (
        declared.model_type if declared.model_type is not None else default_type
    )
    if modalities == declared.modalities and model_type == declared.model_type:
        return info
    updated = replace(declared, modalities=modalities, model_type=model_type)
    return record_with_declared(replace(info, declared=updated))


def _merge_declarations(
    primary: ProviderModelDeclaration | None,
    supplementary: ProviderModelDeclaration | None,
) -> ProviderModelDeclaration | None:
    """Fill missing declaration fields from a supplementary listing without overwriting primary."""
    if supplementary is None:
        return primary
    if primary is None:
        return supplementary
    endpoints: tuple[str, ...] | None = primary.endpoints
    if supplementary.endpoints:
        combined = sorted(set(primary.endpoints or ()) | set(supplementary.endpoints))
        endpoints = tuple(combined)
    return ProviderModelDeclaration(
        modalities=primary.modalities
        if primary.modalities is not None
        else supplementary.modalities,
        model_type=primary.model_type
        if primary.model_type is not None
        else supplementary.model_type,
        endpoints=endpoints,
        context_length=primary.context_length
        if primary.context_length is not None
        else supplementary.context_length,
        max_output_tokens=primary.max_output_tokens
        if primary.max_output_tokens is not None
        else supplementary.max_output_tokens,
        input_price=primary.input_price
        if primary.input_price is not None
        else supplementary.input_price,
        output_price=primary.output_price
        if primary.output_price is not None
        else supplementary.output_price,
        reasoning=primary.reasoning
        if primary.reasoning is not None
        else supplementary.reasoning,
        tool_calls=primary.tool_calls
        if primary.tool_calls is not None
        else supplementary.tool_calls,
        vision=primary.vision if primary.vision is not None else supplementary.vision,
        published_at=primary.published_at
        if primary.published_at is not None
        else supplementary.published_at,
        retires_at=primary.retires_at
        if primary.retires_at is not None
        else supplementary.retires_at,
        knowledge_cutoff=primary.knowledge_cutoff
        if primary.knowledge_cutoff is not None
        else supplementary.knowledge_cutoff,
        description=primary.description
        if primary.description is not None
        else supplementary.description,
    )


def _merge_supplementary_info(
    primary: ProviderModelInfo, supplementary: ProviderModelInfo
) -> ProviderModelInfo:
    """Merge supplementary media info into an existing primary record non-destructively."""
    merged_declared = _merge_declarations(primary.declared, supplementary.declared)
    merged_published_row = (
        primary.published_row
        if primary.published_row is not None
        else supplementary.published_row
    )
    merged = replace(
        primary,
        declared=merged_declared,
        published_row=merged_published_row,
        context_length=(
            primary.context_length
            if primary.context_length is not None
            else supplementary.context_length
        ),
        max_output_tokens=(
            primary.max_output_tokens
            if primary.max_output_tokens is not None
            else supplementary.max_output_tokens
        ),
    )
    return record_with_declared(merged)
