"""Native Anthropic Messages upstream provider family."""

import asyncio
import re
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from typing import Any

import httpx
from loguru import logger

from my_claude_code.application.model_metadata import ProviderModelInfo
from my_claude_code.application.prompt_cache import (
    PromptCacheLifetimeChoice,
    choose_prompt_cache_lifetime,
    prompt_cache_ask_for_attempt,
)
from my_claude_code.config.model_overrides import (
    current_model_overrides,
    model_ref_for,
)
from my_claude_code.config.prompt_cache_lifetimes import PromptCacheLifetimeFamily
from my_claude_code.core.anthropic.models import MessagesRequest
from my_claude_code.core.anthropic.openai_tool_names import (
    OpenAIToolNameCodec,
    decode_anthropic_sse_event,
    encode_anthropic_body_tool_names,
)
from my_claude_code.core.anthropic.structured_output import (
    apply_anthropic_structured_output_fallback,
    effective_structured_output_spec,
)
from my_claude_code.core.reasoning import (
    DEFAULT_REASONING_POLICY,
    ReasoningAdaptationKind,
    ReasoningDialect,
    ReasoningEffort,
    ReasoningPolicy,
    narrow_dialect_by_rejections,
)
from my_claude_code.core.trace import trace_event
from my_claude_code.core.upstream_ladder import note_response_head
from my_claude_code.core.wire_capture import (
    record_reasoning_adaptation,
    record_response_shape,
    record_wire_request,
    start_response_shape,
)
from my_claude_code.providers.base import BaseProvider, ProviderConfig
from my_claude_code.providers.failure_policy import (
    ProviderFailureOverride,
    classify_provider_failure,
)
from my_claude_code.providers.http import (
    ErrorBody,
    close_provider_stream,
    error_response_headers,
    read_error_body,
)
from my_claude_code.providers.model_listing import model_infos_from_ids
from my_claude_code.providers.proxy_keepalive import leg_pool_kwargs
from my_claude_code.providers.rate_limit import ProviderRateLimiter
from my_claude_code.providers.raw_upstream import (
    DOOR_ANTHROPIC_MESSAGES,
    DOOR_REFUSAL,
    capture_chunks,
    capture_enabled,
    emit,
    refusal_line,
)
from my_claude_code.providers.recovery import (
    ANTHROPIC_OUTPUT_FIELDS,
    RUNG_STRUCTURED_OUTPUT,
    OutputCapRecovery,
    ProviderRecovery,
    ReasoningStripRecovery,
    RecoveryLadder,
    RecoveryMemory,
    RecoveryRung,
    classify_structured_output_refusal,
    complaint_evidence_snippet,
    complaint_is_about_the_body,
    complaint_refuses_a_history_thinking_block,
    history_carries_unsigned_thinking,
    is_bad_request,
    learned_fact_store,
    sampling_parameter_evidence,
    upstream_complaint,
)
from my_claude_code.providers.socks_deadline import bound_socks_handshake
from my_claude_code.providers.stream_recovery import (
    RecoveryController,
    RecoveryFailureAction,
)

from .auth import AnthropicMessagesAuth, BearerTokenAuth
from .probe import (
    MESSAGES_PROBE_MAX_OUTPUT_TOKENS,
    MESSAGES_PROBE_PROMPT,
)
from .prompt_cache import note_prompt_cache_refusal, refused_prompt_cache_lifetimes
from .request import (
    PROMPT_CACHE_TTL_NOTE,
    apply_manual_thinking_fallback,
    build_anthropic_messages_body,
    clone_body_without_output_config_effort,
    clone_body_without_tool_strict,
)
from .streaming import iter_anthropic_sse_frames

ANTHROPIC_REASONING_DIALECT = ReasoningDialect(
    budget=True,
    toggle=True,
    off=True,
    adaptive=True,
    toggle_field="thinking.type",
    budget_field="thinking.budget_tokens",
)
"""Anthropic's ``thinking`` object: a budget, an on/off, and adaptive.

The one host in the fleet with a genuine adaptive channel, which is why
``ReasoningControl.ADAPTIVE`` encodes to something here and to nothing
everywhere else. No effort field: the wire takes a number.
"""

ANTHROPIC_GATEWAY_REASONING_DIALECT = ReasoningDialect(
    effort_values=frozenset(
        {
            ReasoningEffort.LOW,
            ReasoningEffort.MEDIUM,
            ReasoningEffort.HIGH,
            ReasoningEffort.XHIGH,
            ReasoningEffort.MAX,
        }
    ),
    budget=True,
    toggle=True,
    off=True,
    adaptive=True,
    effort_field="output_config.effort",
    toggle_field="thinking.type",
    budget_field="thinking.budget_tokens",
)
"""Anthropic-protocol gateways that also honor ``output_config.effort``.

Used by third-party ``/messages`` gateways (``MessagesTransport`` and Command
Code's Anthropic delegate) while native ``anthropic`` / ``anthropic_oauth``
keep :data:`ANTHROPIC_REASONING_DIALECT`.
"""


def _output_config_effort_recovery(log_tag: str) -> RecoveryRung:
    """Strip ``output_config.effort`` (keeping ``format``) on 400 effort refusals."""

    def _rewrite(error: Exception, body: dict[str, Any]) -> dict[str, Any] | None:
        if not is_bad_request(error):
            return None
        output_config = body.get("output_config")
        if not isinstance(output_config, Mapping) or "effort" not in output_config:
            return None
        complaint = upstream_complaint(error)
        if complaint_is_about_the_body(complaint, "output_config"):
            return None
        if sampling_parameter_evidence(complaint) is not None:
            return None
        lowered = complaint.lower()
        names_output_config = re.search(r"\boutput_config\b", lowered) is not None
        names_effort_without_thinking = (
            re.search(r"\beffort\b", lowered) is not None
            and re.search(r"\bthinking\b", lowered) is None
        )
        if not (names_output_config or names_effort_without_thinking):
            return None
        cloned = clone_body_without_output_config_effort(body)
        if cloned is None:
            return None
        logger.warning(
            "{}: retrying without 'output_config.effort' -- upstream named it: {}",
            log_tag,
            complaint_evidence_snippet(complaint),
        )
        return cloned

    return ProviderRecovery(
        kind="output_config_effort",
        rewrite=_rewrite,
        stripped_field=lambda _error, _body: "output_config",
    ).rung()


def _rewrite_without_anthropic_structured_output(
    error: Exception,
    body: dict[str, Any],
    *,
    log_tag: str,
) -> dict[str, Any] | None:
    if (
        evidence := classify_structured_output_refusal(
            error, wire_field="output_config.format"
        )
    ) is None:
        return None
    cloned = apply_anthropic_structured_output_fallback(body)
    if cloned is None:
        return None
    logger.warning(
        "{}: retrying without 'output_config.format' (prompt fallback) -- "
        "upstream refused it: {}",
        log_tag,
        evidence,
    )
    return cloned


def _rewrite_without_tool_strict(
    error: Exception,
    body: dict[str, Any],
    *,
    log_tag: str,
) -> dict[str, Any] | None:
    if not is_bad_request(error):
        return None
    complaint = upstream_complaint(error)
    if "strict" not in complaint or not (
        "tool" in complaint
        or "extra inputs are not permitted" in complaint
        or "unrecognized" in complaint
        or "unknown" in complaint
    ):
        return None
    cloned = clone_body_without_tool_strict(body)
    if cloned is None:
        return None
    logger.warning(
        "{}: retrying without 'tools[].strict' -- upstream refused it: {}",
        log_tag,
        complaint_evidence_snippet(complaint),
    )
    return cloned


def _is_adaptive_type_rejection(error: Exception, body: Mapping[str, Any]) -> bool:
    """Return whether a 400 specifically refuses ``thinking.type == 'adaptive'``."""

    thinking = body.get("thinking")
    if not isinstance(thinking, Mapping) or thinking.get("type") != "adaptive":
        return False
    if not is_bad_request(error):
        return False
    complaint = upstream_complaint(error)
    if complaint_is_about_the_body(complaint, "thinking"):
        return False
    lowered = complaint.lower()
    return (
        re.search(r"\badaptive\b", lowered) is not None
        and re.search(r"\bthinking\b", lowered) is not None
    )


class AnthropicMessagesProvider(BaseProvider):
    """Provider for upstream APIs implementing native Anthropic Messages SSE."""

    def reasoning_dialect(self, model_id: str) -> ReasoningDialect:
        """See :data:`ANTHROPIC_REASONING_DIALECT`, minus what this host refused.

        An Anthropic-protocol gateway is not always Anthropic. Command Code,
        Bedrock-style relays and self-hosted bridges all answer ``/messages``
        and none of them is obliged to parse ``thinking``; where one says so in
        its own 400 the declaration above is simply wrong for that model, and a
        rejection the host itself sent outranks it.
        """
        rejections = (
            self._recovery_memory.rejections_for(
                model_id, surface=self._recovery_surface
            )
            or {}
        )
        value_rejections = self._recovery_memory.rejected_values_for(
            model_id, surface=self._recovery_surface
        )
        base = self._declared_reasoning_dialect
        if not rejections and not value_rejections:
            return base
        return narrow_dialect_by_rejections(base, rejections, value_rejections)

    def __init__(
        self,
        config: ProviderConfig,
        *,
        provider_name: str,
        rate_limiter: ProviderRateLimiter,
        auth: AnthropicMessagesAuth | None = None,
        extra_headers: dict[str, str] | None = None,
        header_provider: Callable[[Mapping[str, Any]], Mapping[str, str]] | None = None,
        request_header_provider: (
            Callable[
                [MessagesRequest | None, Mapping[str, Any], Mapping[str, str]],
                Mapping[str, str],
            ]
            | None
        ) = None,
        body_transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        provider_id: str = "",
        forward_thinking_display: bool = False,
        prompt_cache_family: PromptCacheLifetimeFamily | None = None,
        signs_thinking: bool = True,
        split_mixed_tool_turns: bool = False,
        convert_tool_references: bool = False,
        memory: RecoveryMemory | None = None,
        recovery_surface: str | None = None,
        declared_reasoning_dialect: ReasoningDialect | None = None,
        extract_think_tags: bool = False,
    ) -> None:
        super().__init__(config)
        self._provider_name = provider_name
        self._declared_reasoning_dialect = (
            declared_reasoning_dialect
            if declared_reasoning_dialect is not None
            else ANTHROPIC_REASONING_DIALECT
        )
        self._extract_think_tags = extract_think_tags
        # Whether this host mints and checks signatures on the thinking blocks
        # it returns (8.12.2). ``True`` -- ``api.anthropic.com``, the Claude
        # subscription, Command Code and every other Messages caller -- is what
        # every release before it assumed, and builds exactly the body it
        # always built. A host that answers this protocol and signs nothing
        # (OpenCode Go's ``/messages`` door: 28 signatures beside 3,439
        # thinking responses) declares ``False`` at the transport that fronts
        # it, and both the history drop and the tool-follow-up suppression
        # stop treating its own thinking as another model's.
        self._signs_thinking = signs_thinking
        # Command Code's two /messages normalisations (8.85.2), declared on its
        # profile -- the transport that fronts the door passes them here -- and
        # on its native delegate explicitly. ``False`` -- every other host and
        # every other door -- builds exactly the body every release before
        # 8.85.2 built, byte for byte. An operator opts a host in with the
        # non-body ``split_mixed_tool_turns`` / ``convert_tool_references``
        # keys in ``model_overrides.json``; both are read per model beside
        # ``_signs_thinking_for`` so an edit reaches the next request.
        self._split_mixed_tool_turns = split_mixed_tool_turns
        self._convert_tool_references = convert_tool_references
        # The catalogue id, which is what the learned-facts store keys on.
        # ``provider_name`` is the log label and several providers share one.
        self._provider_id = provider_id
        # Whether the client's ``thinking.display`` goes upstream. Off for
        # every host in this family but the one that opts in (the Claude
        # subscription), so every other body is built exactly as before.
        self._forward_thinking_display = forward_thinking_display
        # The prompt-cache lifetimes this host is declared to accept
        # (``config/prompt_cache_lifetimes.py``, 7.104.0). ``None`` -- the
        # default, for any caller that declares nothing -- means an operator's
        # lifetime never reaches this body at all. Since 7.105.0 Command Code
        # and the OpenCode and custom Messages doors pass the gateway family:
        # a lifetime only from an override row, never from Model Config.
        self._prompt_cache_family = prompt_cache_family
        self._base_url = config.base_url.rstrip("/")
        # Default preserves the bearer-token shape every existing caller uses;
        # upstreams with a different credential contract inject their own.
        self._auth = auth if auth is not None else BearerTokenAuth(config.api_key)
        self._extra_headers = dict(extra_headers or {})
        # The per-request half of an upstream's identity, for a gateway whose
        # headers are derived from the body it is about to send. ``extra_headers``
        # is the constant half and cannot express that; the OpenCode gateway's
        # free-tier gate reads a per-conversation session header, so a Messages
        # request that carried only the constant half would be refused where the
        # Chat Completions request beside it is not.
        self._header_provider = header_provider
        # The request-aware half of a per-request header policy, added for the
        # provider session-identity header (8.88.0). ``header_provider`` sees
        # only the body; an identity derived from the same ``MessagesRequest``
        # the body was built from (so every door of one request agrees) needs
        # the request too. Called once per outbound request, before the retry
        # loop, with the request (``None`` for a surface probe), the first body
        # and the headers that body carries; its mapping is every attempt's
        # header set before auth. ``None`` -- every other host -- adds nothing.
        self._request_header_provider = request_header_provider
        # Applied to the serialized body just before it goes upstream, for
        # upstreams whose wire format differs from the canonical one.
        self._body_transform = body_transform
        # Optional, installed by a subclass after construction. Both default to
        # off, so every provider in this family behaves exactly as before
        # unless it opts in.
        #
        # ``_response_observer`` sees the *response* headers of every upstream
        # call. Anthropic reports a subscription's 5-hour and weekly windows
        # only there, and MCC read them nowhere.
        #
        # ``_auth_retry`` is asked, once, whether a 4xx was a stale credential
        # worth refreshing. Returning True re-sends the same body with freshly
        # built headers, once. It sits inside one upstream attempt on purpose:
        # a rejected token must cost one retry, not a new rung on the ladder.
        self._response_observer: Callable[[Mapping[str, str], int], None] | None = None
        self._auth_retry: Callable[[int], Awaitable[bool]] | None = None
        # ``_failure_override`` lets the owning provider classify an error it
        # understands better than the shared policy does -- the Claude
        # subscription provider uses it for token-endpoint failures, which
        # surface from the same ``try`` as an inference error and would
        # otherwise be reported as a generic upstream 502.
        self._failure_override: ProviderFailureOverride | None = None
        # What this host has taught MCC about itself. Same tables, same
        # durable store and the same matchers as the OpenAI-chat family's --
        # only the body keys differ, because this dialect spells the output
        # budget ``max_tokens`` and its reasoning instruction ``thinking``.
        self._recovery_surface = recovery_surface
        self._recovery_memory = (
            memory
            if memory is not None
            else (
                learned_fact_store().memory_for(provider_id)
                if provider_id
                else RecoveryMemory()
            )
        )
        log_tag = f"{provider_name}_STREAM"
        self._output_cap_recovery = OutputCapRecovery(
            self._recovery_memory,
            log_tag=log_tag,
            fields=ANTHROPIC_OUTPUT_FIELDS,
        )
        self._recovery_ladder = RecoveryLadder(
            (
                self._output_cap_recovery.rung(),
                _output_config_effort_recovery(log_tag=log_tag),
                ProviderRecovery(
                    kind=RUNG_STRUCTURED_OUTPUT,
                    rewrite=lambda error, body: (
                        _rewrite_without_anthropic_structured_output(
                            error, body, log_tag=log_tag
                        )
                    ),
                ).rung(),
                ProviderRecovery(
                    kind="tool_strict",
                    rewrite=lambda error, body: _rewrite_without_tool_strict(
                        error, body, log_tag=log_tag
                    ),
                ).rung(),
                ReasoningStripRecovery(log_tag=log_tag).rung(),
            )
        )
        self._rate_limiter = rate_limiter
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

    def set_response_observer(
        self, observer: Callable[[Mapping[str, str], int], None] | None
    ) -> None:
        """Watch every upstream response's headers. See ``__init__``."""
        self._response_observer = observer

    def set_auth_retry(self, retry: Callable[[int], Awaitable[bool]] | None) -> None:
        """Let a credential refresh itself once on an auth rejection."""
        self._auth_retry = retry

    def set_failure_override(self, override: ProviderFailureOverride | None) -> None:
        """Classify provider-specific errors ahead of the shared policy.

        The override is threaded into *both* the retry ladder and the final
        classification, because they have to agree about what an error means:
        wiring only one produces a failure that is retried but reported wrong,
        or reported right and never retried.
        """
        self._failure_override = override

    def throttle_remaining(self, model: str | None = None) -> float:
        return self._rate_limiter.remaining_wait()

    async def cleanup(self) -> None:
        await self._client.aclose()

    async def list_model_ids(self) -> frozenset[str]:
        return frozenset()

    async def list_model_infos(self) -> frozenset[ProviderModelInfo]:
        return model_infos_from_ids(await self.list_model_ids())

    def _prompt_cache_choice(
        self, request: MessagesRequest
    ) -> PromptCacheLifetimeChoice | None:
        """The lifetime this attempt sends, or ``None`` to leave the body alone.

        Cheapest test first: a host with no lifetime family is ``None`` before
        anything is looked up. Otherwise this attempt's own override rows
        (7.105.0: the model's, then its provider's) are put over what the door
        stamped from Model Config -- which a gateway family never reads -- and
        an ask that survives is adapted to the family's lifetimes, less the
        ones this host refused (learned, still fresh).
        """

        family = self._prompt_cache_family
        if family is None:
            return None
        ask = prompt_cache_ask_for_attempt(
            request.prompt_cache_ask,
            family,
            provider_id=self._provider_id,
            model_id=request.model,
        )
        if ask is None:
            return None
        return choose_prompt_cache_lifetime(
            ask,
            family,
            refused=refused_prompt_cache_lifetimes(
                self._provider_id,
                request.model,
                host_wide=family.refusal_per_host,
            ),
        )

    def _signs_thinking_for(self, model: str) -> bool:
        """Whether the history trim must treat this model's host as signing.

        The declaration alone, unless the host has refused a replayed block
        (8.12.3). ``self._signs_thinking`` is read first and short-circuits, so
        every host that signs -- ``api.anthropic.com``, the Claude
        subscription, Command Code, every custom Messages door -- never touches
        the learned table and builds exactly the body 8.12.2 built.

        The other half is the net 8.12.2 assumed was already there. A host
        declared as signing nothing keeps its own unsigned thinking, and if it
        then refuses one of those blocks in the history, the strip ladder
        cannot help: it removes a top-level body key and the block is in
        ``messages[].content[]``. So one real 400 is remembered for this
        model, and from the next request on the host is treated as signing --
        its unsigned blocks are left out again, which is the body every release
        before 8.12.2 sent it.
        """

        if self._signs_thinking:
            return True
        return self._recovery_memory.history_thinking_refused_for(model)

    def _split_mixed_tool_turns_for(self, model: str) -> bool:
        """Whether this request's mixed tool-result turns are split (8.85.2).

        The declaration alone, unless this host is not declared and an
        operator opted it in. ``self._split_mixed_tool_turns`` is read first
        and short-circuits, so Command Code -- the only declared host -- never
        touches the override table, and an operator's statement can only add
        the behaviour to a host that does not have it. Read per request, like
        every ``model_overrides.json`` value, so an edit reaches the next body
        without a restart.
        """

        if self._split_mixed_tool_turns:
            return True
        return self._stated_flag(
            model, current_model_overrides().split_mixed_tool_turns
        )

    def _convert_tool_references_for(self, model: str) -> bool:
        """Whether this request's ``tool_reference`` blocks become text (8.85.2).

        The same rule as :meth:`_split_mixed_tool_turns_for`: the profile
        declaration answers for Command Code, and the non-body
        ``convert_tool_references`` key opts any other host in.
        """

        if self._convert_tool_references:
            return True
        return self._stated_flag(
            model, current_model_overrides().convert_tool_references
        )

    def _stated_flag(
        self, model: str, reader: Callable[[str, str], bool | None]
    ) -> bool:
        """Apply one operator-stated bool-like override for this model."""

        if not self._provider_id:
            return False
        return (
            reader(self._provider_id, model_ref_for(self._provider_id, model)) is True
        )

    def _remember_refused_history_thinking(
        self, error: Exception, body: dict[str, Any]
    ) -> None:
        """Learn, from the host's own 400, that it will not take a block back.

        Called on every failed try, before the recovery ladder is consulted, so
        it can neither add a retry nor change one: what it writes changes the
        *next* request's history, never this one's.

        Four conditions, all of them evidence and none of them a guess:

        * the host answered a request-validation rejection (400/422);
        * its words are located in the conversation history (``messages.N.``);
        * those words name a thinking block;
        * the history MCC actually sent carried an unsigned one -- which rules
          out the opposite complaint (``Expected `thinking` but found
          `text```), where dropping blocks is not the fix;
        * and this host declares that it signs nothing, which is the only case
          where keeping the block was MCC's decision to make in the first
          place. A host that signs already drops them, so a row for it could
          not change a byte.
        """

        if self._signs_thinking:
            return
        if not is_bad_request(error):
            return
        complaint = upstream_complaint(error)
        if not complaint_refuses_a_history_thinking_block(complaint):
            return
        if not history_carries_unsigned_thinking(body.get("messages")):
            return
        model = body.get("model")
        if not isinstance(model, str) or not model:
            return
        learned = self._recovery_memory.remember_history_thinking_refusal(
            model, evidence=complaint_evidence_snippet(complaint)
        )
        if learned:
            logger.warning(
                "{}_STREAM: {} refused a replayed thinking block in the history; "
                "later requests to it leave their unsigned thinking blocks out, "
                "as every release before 8.12.2 did: {}",
                self._provider_name,
                model,
                complaint_evidence_snippet(complaint),
            )

    def preflight_stream(
        self,
        request: MessagesRequest,
        *,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    ) -> None:
        dialect = self.reasoning_dialect(request.model)
        build_anthropic_messages_body(
            request,
            reasoning=reasoning,
            forward_thinking_display=self._forward_thinking_display,
            signs_thinking=self._signs_thinking_for(request.model),
            adaptive_capable=dialect.adaptive,
            effort_capable=dialect.effort_values is not None,
            suppress_structured_output=self._recovery_memory.structured_output_refused(
                request.model
            ),
            split_mixed_tool_turns=self._split_mixed_tool_turns_for(request.model),
            convert_tool_references=self._convert_tool_references_for(request.model),
        )

    async def probe(self, model_id: str) -> None:
        """Ask this endpoint whether it serves one model, as cheaply as possible.

        Returns on success and raises whatever the host answered otherwise, so
        a caller choosing between two surfaces can tell "the other door works"
        from "both are shut" without this method having an opinion about
        either. The counterpart to
        :meth:`~my_claude_code.providers.openai_chat.responses_transport.ResponsesTransport.probe`,
        and deliberately the same question: one word, no system prompt, no
        tools.
        """

        body: dict[str, Any] = {
            "model": model_id,
            "max_tokens": MESSAGES_PROBE_MAX_OUTPUT_TOKENS,
            "messages": [{"role": "user", "content": MESSAGES_PROBE_PROMPT}],
        }
        headers = {"Content-Type": "application/json"}
        headers.update(self._extra_headers)
        if self._header_provider is not None:
            headers.update(self._header_provider(body))
        if self._request_header_provider is not None:
            # ``None`` request: a probe is not a conversation. The hook still
            # runs so a host that refuses a request without its session
            # header answers the probe about the endpoint, not the header.
            headers = dict(self._request_header_provider(None, body, headers))
        headers.update(await self._auth.headers())
        response = await self._client.post(
            f"{self._base_url}/messages", headers=headers, json=body
        )
        if response.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"{self._provider_name} Messages API error {response.status_code}",
                request=response.request,
                response=response,
            )

    def _base_headers(self, body: Mapping[str, Any]) -> dict[str, str]:
        """Content type, the constant headers, and the body-based identity."""

        headers = {"Content-Type": "application/json"}
        headers.update(self._extra_headers)
        if self._header_provider is not None:
            headers.update(self._header_provider(body))
        return headers

    async def _send_stream_request(
        self,
        body: dict[str, Any],
        *,
        request_headers: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        # ``request_headers`` is passed on only when the hook installed one
        # (8.88.0): every host without it calls ``_open_stream(body)`` with the
        # exact shape it always has, test doubles included.
        if request_headers is None:
            response, request = await self._open_stream(body)
        else:
            response, request = await self._open_stream(
                body, request_headers=request_headers
            )
        # The body of a refusal is read RAW and decoded afterwards, so an edge
        # that labels it ``gzip`` when it is not cannot raise before the status
        # exists. See ``providers/http.read_error_body``. It is carried across
        # the auth retry the way the response object used to carry it: the
        # first branch reads it, and the second raises with it.
        error: ErrorBody | None = None
        if response.status_code >= 400 and self._auth_retry is not None:
            status = response.status_code
            error = await read_error_body(response)
            await response.aclose()
            if await self._auth_retry(status):
                if request_headers is None:
                    response, request = await self._open_stream(body)
                else:
                    response, request = await self._open_stream(
                        body, request_headers=request_headers
                    )
                error = None
        if response.status_code >= 400:
            if error is None and not response.is_closed:
                error = await read_error_body(response)
                await response.aclose()
            if error is None:
                # Already closed and never read by this frame: the pre-7.20
                # path, raised with the response object itself exactly as it
                # always was.
                raise httpx.HTTPStatusError(
                    f"{self._provider_name} Messages API error {response.status_code}",
                    request=request,
                    response=response,
                )
            note_response_head(error.head)
            # 8.8.0: a provider's refusal is raw output too (user decision 3 of
            # 2026-11-01). Recorded WHOLE here, in the raw log, and never in
            # the request database -- the retry ladder keeps its own bounded,
            # redacted 800-character excerpt and is untouched. ``error.content``
            # is httpx's decode of the bytes; ``error.raw`` is what actually
            # arrived, which is what "as received" means.
            if capture_enabled():
                for line in refusal_line(DOOR_REFUSAL, response.status_code, error.raw):
                    emit(line)
            # Re-wrapped rather than re-raised as itself: the body was taken
            # off the wire raw, so the decoded bytes have to be carried on a
            # response that says what they are, and the two headers that
            # described the *encoded* bytes are dropped with them.
            raise httpx.HTTPStatusError(
                f"{self._provider_name} Messages API error {response.status_code}",
                request=request,
                response=httpx.Response(
                    response.status_code,
                    headers=error_response_headers(response.headers),
                    content=error.content,
                    request=request,
                ),
            )
        return response

    async def _open_stream(
        self,
        body: dict[str, Any],
        *,
        request_headers: Mapping[str, str] | None = None,
    ) -> tuple[httpx.Response, httpx.Request]:
        # ``request_headers`` (8.88.0) is the per-request hook's mapping,
        # resolved once per outbound request before the retry loop; ``None``
        # -- every host that installs no hook -- builds the same headers as
        # always from the body about to go out.
        headers = (
            self._base_headers(body)
            if request_headers is None
            else dict(request_headers)
        )
        # Resolved per request: a short-lived credential may refresh between
        # attempts, so the header cannot be captured once at construction.
        headers.update(await self._auth.headers())
        request = self._client.build_request(
            "POST",
            f"{self._base_url}/messages",
            headers=headers,
            json=body,
        )
        response = await self._client.send(request, stream=True)
        if self._response_observer is not None:
            self._response_observer(response.headers, response.status_code)
        return response, request

    def _remember_reasoning_rejection(
        self,
        body: dict[str, Any],
        field: str,
        evidence: str = "",
        values: frozenset[str] = frozenset(),
    ) -> None:
        """Record what this model refused, once the retry has proven it.

        Reached only after the stripped body was actually accepted, so the
        strip is what fixed it. Later requests skip the field without paying
        the 400: the dialect this provider reports no longer claims it (see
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
                model,
                field,
                set(values),
                evidence=evidence,
                surface=self._recovery_surface,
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
            model, field, evidence=evidence, surface=self._recovery_surface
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
        wire_surface: str = "",
        tool_names: OpenAIToolNameCodec | None = None,
    ) -> AsyncIterator[str]:
        """Stream one request, optionally saying which door it went through.

        ``wire_surface`` is recorded beside the body in the wire capture, so an
        operator reading a request can see *which* of a multi-surface gateway's
        endpoints served it. A per-call argument rather than provider state:
        two concurrent requests through one provider may reach two different
        doors, and an instance attribute would let one of them relabel the
        other. Empty -- and therefore absent from the record -- for every
        provider with only one endpoint, which is every caller but the
        re-pointed gateway.

        ``tool_names`` is the codec a gateway in front of this endpoint wants
        the body's tool names encoded with, and the stream's decoded back
        with. A per-call argument for the reason ``wire_surface`` is one: two
        concurrent requests through one provider may be on two different
        models, and only one of them may be inside a host's catalogue scope.
        ``None`` -- every caller but the re-pointed OpenCode gateway -- sends
        and yields exactly the names the client wrote.
        """

        del input_tokens
        return self._stream_response(
            request,
            request_id=request_id,
            reasoning=reasoning,
            wire_surface=wire_surface,
            tool_names=tool_names,
        )

    async def _stream_response(
        self,
        request: MessagesRequest,
        *,
        request_id: str | None,
        reasoning: ReasoningPolicy,
        wire_surface: str = "",
        tool_names: OpenAIToolNameCodec | None = None,
    ) -> AsyncIterator[str]:
        tag = self._provider_name
        req_tag = f" request_id={request_id}" if request_id else ""
        # Adopted once, like every other setting this stream reads: the flag
        # says whether a raw frame is worth serializing at all on this request.
        log_raw_frames = self._config.log_raw_sse_events
        # 8.8.0: and the flag that makes the provider's OWN bytes reach the raw
        # log, before ``_validated_frame`` rebuilds (and so loses) them. The
        # process switch is read per chunk inside ``capture_chunks``, so a Save
        # reaches a stream that is already open.
        log_raw_bytes = capture_enabled()
        # What the build took out of the client's history, recorded beside
        # every try's body: a retry never changes what the history left out.
        wire_notes: dict[str, Any] = {}
        prompt_cache = self._prompt_cache_choice(request)
        dialect = self.reasoning_dialect(request.model)
        effort_capable = dialect.effort_values is not None
        structured_spec = effective_structured_output_spec(request)
        body = build_anthropic_messages_body(
            request,
            reasoning=reasoning,
            wire_notes=wire_notes,
            forward_thinking_display=self._forward_thinking_display,
            prompt_cache=prompt_cache,
            signs_thinking=self._signs_thinking_for(request.model),
            adaptive_capable=dialect.adaptive,
            effort_capable=effort_capable,
            suppress_structured_output=self._recovery_memory.structured_output_refused(
                request.model
            ),
            split_mixed_tool_turns=self._split_mixed_tool_turns_for(request.model),
            convert_tool_references=self._convert_tool_references_for(request.model),
        )
        if tool_names is not None:
            # Before the wire capture and before every recovery rung, so what
            # is recorded and what is retried are both what actually went out.
            body = encode_anthropic_body_tool_names(body, tool_names)
        if self._body_transform is not None:
            body = self._body_transform(body)
        body = self._output_cap_recovery.apply_learned(body)
        # The request-aware header hook (the provider session-identity header,
        # 8.88.0) is asked once per outbound request, before the retry loop
        # and the recovery rungs: every attempt of this request carries the
        # same value. ``None`` -- every host that installs no hook -- leaves
        # every attempt's headers exactly as built from its body.
        request_headers: Mapping[str, str] | None = None
        if self._request_header_provider is not None:
            request_headers = self._request_header_provider(
                request, body, self._base_headers(body)
            )
        trace_event(
            stage="provider",
            event="provider.request.sent",
            source="provider",
            provider=tag,
            request_id=request_id,
            gateway_model=request.model,
            downstream_model=body.get("model"),
            message_count=len(body.get("messages", [])),
            tool_count=len(body.get("tools", [])),
            body={
                "model": body.get("model"),
                "message_count": len(body.get("messages", [])),
                "tool_count": len(body.get("tools", [])),
                "stream": True,
            },
        )
        recovery = RecoveryController(
            provider_name=tag,
            request_id=request_id,
            holdback_seconds=self._config.commit_holdback_seconds,
            holdback_chars=self._config.commit_holdback_chars,
            reasoning_commits=not self._config.fallback_on_reasoning_only,
            early_retry_attempts=self._config.early_retry_attempts,
            midstream_recovery_attempts=0,
        )

        # Per attempt chain, deliberately locals: concurrent requests share
        # this provider, and both values are consumed once a retry is accepted.
        used_retry_kinds: set[str] = set()
        stripped_reasoning: str | None = None
        # The host's own words that provoked the strip, kept for the durable
        # fact the acceptance below eventually writes.
        stripped_evidence = ""
        # The effort words that same 400 proved refused, if it proved any.
        stripped_values: frozenset[str] = frozenset()
        # Whether that 400 faulted the body rather than the model: a block of
        # the history, or a key nested inside the field. The retry is the same
        # either way; only the durable "this model refuses it" is withheld.
        stripped_about_the_body = False
        pending_structured_output_evidence: str | None = None

        async with self._rate_limiter.concurrency_slot():
            while True:
                response: httpx.Response | None = None
                stream_opened = False
                try:
                    # Commit boundary: the body is final once it is handed
                    # to the sender.
                    record_wire_request(
                        body,
                        **({"surface": wire_surface} if wire_surface else {}),
                        **wire_notes,
                    )
                    response = await self._rate_limiter.execute_with_retry(
                        self._send_stream_request,
                        body,
                        **(
                            {"request_headers": request_headers}
                            if request_headers is not None
                            else {}
                        ),
                        provider_failure_override=self._failure_override,
                    )
                    stream_opened = True
                    if pending_structured_output_evidence is not None:
                        model_name = body.get("model")
                        self._recovery_memory.remember_structured_output_refusal(
                            model_name
                            if isinstance(model_name, str) and model_name
                            else request.model,
                            evidence=pending_structured_output_evidence,
                        )
                        pending_structured_output_evidence = None
                    if stripped_reasoning is not None and stripped_about_the_body:
                        logger.info(
                            "{}_STREAM: retried without {!r} and it was accepted; "
                            "not remembered as a refusal, because the 400 faulted "
                            "the request body rather than the model: {}",
                            tag,
                            stripped_reasoning,
                            stripped_evidence,
                        )
                    elif stripped_reasoning is not None:
                        self._remember_reasoning_rejection(
                            body,
                            stripped_reasoning,
                            stripped_evidence,
                            stripped_values,
                        )
                    recovery.upstream_opened()
                    shape = start_response_shape()
                    async for event in iter_anthropic_sse_frames(
                        capture_chunks(
                            response.aiter_bytes(),
                            DOOR_ANTHROPIC_MESSAGES,
                            enabled=log_raw_bytes,
                        ),
                        shape,
                        extract_think_tags=self._extract_think_tags,
                        output_reasoning=reasoning.output_enabled,
                    ):
                        if log_raw_frames:
                            # 7.113.4: the Messages door was the one streaming
                            # door with no raw wiring at all -- it re-points a
                            # reader that yields the frame and discards where
                            # it came from. ``SSE_EVENT:`` is the prefix the
                            # raw-diagnostics sink recognises, so the frame
                            # lands in raw-diagnostics.log with the request id
                            # while LOG_RAW_SSE_EVENTS is on, and nothing is
                            # written while it is off.
                            logger.debug("SSE_EVENT: {} {}", tag, event.strip())
                        # Where this model actually generated: the first and
                        # last frame carrying any part of its output, reasoned
                        # or written, taken before the holdback can delay
                        # either. The rate divides this host's own token count
                        # -- reasoning included -- by exactly this window.
                        recovery.generation.observe(event)
                        for held_event in recovery.push(event):
                            yield (
                                held_event
                                if tool_names is None
                                else decode_anthropic_sse_event(held_event, tool_names)
                            )
                    for held_event in recovery.flush():
                        yield (
                            held_event
                            if tool_names is None
                            else decode_anthropic_sse_event(held_event, tool_names)
                        )
                    if shape is not None:
                        shape.note_generation(
                            recovery.generation.first_at,
                            recovery.generation.last_at,
                        )
                    record_response_shape(shape)
                    return
                except asyncio.CancelledError, GeneratorExit:
                    raise
                except Exception as error:
                    if prompt_cache is not None and not stream_opened:
                        # Recording only: the error below is handled exactly
                        # as it would be with no lifetime chosen.
                        note_prompt_cache_refusal(
                            error,
                            provider_id=self._provider_id,
                            model_id=request.model,
                            body=body,
                            choice=prompt_cache,
                            note=wire_notes.get(PROMPT_CACHE_TTL_NOTE),
                        )
                    if not stream_opened:
                        # 8.12.3: what the host said about the HISTORY, read
                        # before the ladder is consulted so it can neither add
                        # a retry nor change one. The ladder below does exactly
                        # what it did before; this only decides what the next
                        # request leaves out.
                        self._remember_refused_history_thinking(error, body)
                        if "adaptive_fallback" not in used_retry_kinds and (
                            _is_adaptive_type_rejection(error, body)
                        ):
                            used_retry_kinds.add("adaptive_fallback")
                            fallback_budget = (
                                reasoning.numeric_budget_tokens
                                or ReasoningEffort.HIGH.budget_tokens
                            )
                            retry_body = apply_manual_thinking_fallback(
                                body,
                                fallback_budget,
                                preserve_effort=effort_capable,
                            )
                            if retry_body is not None:
                                stripped_reasoning = "thinking.type"
                                stripped_evidence = complaint_evidence_snippet(
                                    upstream_complaint(error)
                                )
                                stripped_values = frozenset({"adaptive"})
                                stripped_about_the_body = False
                                logger.warning(
                                    "{}_STREAM: adaptive thinking rejected for {}; "
                                    "falling back to manual budget ({})",
                                    tag,
                                    body.get("model"),
                                    stripped_evidence,
                                )
                                body = retry_body
                                continue
                        recovered = self._recovery_ladder.next_body(
                            error, body, used_retry_kinds
                        )
                        if recovered.body is not None:
                            if recovered.kind == RUNG_STRUCTURED_OUTPUT:
                                pending_structured_output_evidence = recovered.evidence
                                if structured_spec is not None and structured_spec.get(
                                    "name"
                                ):
                                    rebuilt = (
                                        apply_anthropic_structured_output_fallback(
                                            body, spec=structured_spec
                                        )
                                    )
                                    if rebuilt is not None:
                                        recovered_body = rebuilt
                                    else:
                                        recovered_body = recovered.body
                                else:
                                    recovered_body = recovered.body
                                body = recovered_body
                                continue
                            if recovered.stripped_reasoning_field is not None:
                                stripped_reasoning = recovered.stripped_reasoning_field
                                stripped_evidence = recovered.evidence
                                stripped_values = recovered.rejected_effort_values
                                stripped_about_the_body = complaint_is_about_the_body(
                                    upstream_complaint(error), stripped_reasoning
                                )
                            body = recovered.body
                            continue
                    decision = recovery.advance_failure(
                        error,
                        stream_opened=stream_opened,
                        generated_output=recovery.has_buffered or recovery.committed,
                        complete_tool_salvageable=False,
                    )
                    if decision.action is RecoveryFailureAction.EARLY_RETRY:
                        continue
                    self._log_stream_transport_error(
                        tag,
                        req_tag,
                        error,
                        request_id=request_id,
                    )
                    failure = classify_provider_failure(
                        error,
                        provider_name=tag,
                        read_timeout_s=self._config.http_read_timeout,
                        request_id=request_id,
                        mark_rate_limited=self._rate_limiter.extend_reactive_block,
                        cooldown=self._config.rate_limit_cooldown(),
                        mark_rate_limited_enabled=(
                            not self._config.routes_around_model
                        ),
                        provider_failure_override=self._failure_override,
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
                    if not decision.committed:
                        recovery.discard()
                    raise failure from error
                finally:
                    if response is not None:
                        await close_provider_stream(
                            response,
                            active_error=sys.exception(),
                            provider_name=tag,
                            request_id=request_id,
                        )
