"""Command Code dual-protocol Provider API implementation."""

import asyncio
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import replace
from typing import Any

from my_claude_code.application.model_metadata import ProviderModelInfo
from my_claude_code.config.prompt_cache_lifetimes import prompt_cache_gateway_family
from my_claude_code.core.anthropic.models import MessagesRequest
from my_claude_code.core.async_iterators import try_close_async_iterator
from my_claude_code.core.reasoning import (
    DEFAULT_REASONING_POLICY,
    ReasoningDialect,
    ReasoningPolicy,
)
from my_claude_code.providers.anthropic_messages import (
    ANTHROPIC_GATEWAY_REASONING_DIALECT,
    AnthropicMessagesProvider,
)
from my_claude_code.providers.base import BaseProvider, ProviderConfig
from my_claude_code.providers.openai_chat import (
    COMMANDCODE_CHAT_PROFILE,
    OpenAIChatProvider,
    RequestAffinityPolicy,
    affinity_policy_scope,
    merged_affinity_headers,
    request_affinity_policy,
    session_identity_headers,
)
from my_claude_code.providers.openai_responses import (
    ToolSchemaDialect,
    regex_construct,
)
from my_claude_code.providers.rate_limit import ProviderRateLimiter
from my_claude_code.providers.recovery import SchemaKeywordRefusal

from .models import (
    commandcode_uses_anthropic_messages,
    extract_commandcode_model_infos,
)

#: What Command Code's Chat validator refuses in a tool schema: a ``pattern``
#: carrying the ``\0`` regex escape, and nothing else that has been measured.
#: Claude Code's newer built-in ``Artifact`` tool constrains ``file_paths``
#: items with ``^[^\0]*$``, and the DeepSeek back end refused every request
#: carrying it -- 445 of 445 refusals on ``deepseek/deepseek-v4.1-flash``,
#: 2026-10-20/21, against 0 of 3,677 successes. 20 of them said why:
#: ``Invalid schema for function 'Artifact': "^[^\\0]*$" is not a "regex"``;
#: the other 425 said only ``invalid request error trace_id: ...``. The user's
#: probe of 2026-10-21 (``INVESTIGATION-COMMANDCODE-DEEPSEEK-RESUMED-400.md``
#: §16) settled it on the real 33-tool catalogue: unmodified, HTTP 400 in
#: 5,668 ms; the same body without only that one pattern, HTTP 200 in 1,220 ms.
#: The six other patterns that catalogue carries -- the ``Artifact`` contract
#: version (in 3,536 accepted requests), the Workflow run id (731), ``after``,
#: ``asset_ids`` and SendMessage's two -- were accepted beside it and stay.
#:
#: Data on this profile, never a model branch: the sweep is the Responses
#: route's own, the tools come back as the same objects when nothing offends,
#: and every other Chat host declares nothing, so Agnes, LongCat and native
#: DeepSeek -- which accept the pattern -- keep it.
COMMANDCODE_CHAT_TOOL_SCHEMA_DIALECT = ToolSchemaDialect(
    name="commandcode-chat",
    refused=(
        SchemaKeywordRefusal(
            keyword="pattern", construct=regex_construct("nul_escape")
        ),
    ),
)

_PROFILE = replace(
    COMMANDCODE_CHAT_PROFILE,
    chat_tool_schema_dialect=COMMANDCODE_CHAT_TOOL_SCHEMA_DIALECT,
)


def _commandcode_session_headers(
    request: MessagesRequest | None,
    body: Mapping[str, Any],
    headers: Mapping[str, str],
) -> Mapping[str, str]:
    """Per-request headers for the native Messages delegate.

    8.88.0: the same ``_PROFILE.session_identity`` declaration the OpenAI-chat
    doors read, applied from the ``MessagesRequest`` the body was built from
    so all three doors send one value for one conversation. ``None`` request
    is a surface probe, which has no conversation request: the probe body is
    the seed then.

    8.89.0: the shared per-provider policy's declared ``messages``-surface
    headers (the configured affinity header; the session header stays this
    provider's own ``CommandCode-Session-Id``) are merged here too, so the
    native ``claude-*`` delegate follows the same policy as the gateway's own
    ``/messages`` door. Never a body field.
    """
    if request is None:
        updated_probe = session_identity_headers(
            _PROFILE.session_identity,
            body,
            existing_headers=headers,
        )
        return headers if updated_probe is None else updated_probe
    return merged_affinity_headers(
        COMMANDCODE_PROVIDER_ID,
        "messages",
        request,
        headers,
        dedicated_session=_PROFILE.session_identity,
    )


async def _scoped_messages_stream(
    policy: RequestAffinityPolicy, stream: AsyncIterator[str]
) -> AsyncIterator[str]:
    """Run the native Messages delegate under the request's resolved policy (R7b).

    The scope is per step (R01), not held across the whole stream. With
    keepalives off the first frame is prefetched in the handler's task and the
    rest of the stream is consumed in the streaming response's own task; a
    ``ContextVar`` token may only be reset in the context that set it, so a
    scope held across a ``yield`` raised ``ValueError: ... was created in a
    different Context`` after a normal ``message_stop`` as much as on a client
    disconnect. Opening and closing the scope around each ``anext`` keeps set
    and reset in one task and one context, whichever task asks for the next
    frame; ``yield`` sits outside it, so suspending the generator never leaves
    the slot set in a context that will not reset it (the same per-step shape
    as ``application.execution._client_family_scoped``, 8.96.2 F-ST-4).
    """
    iterator = aiter(stream)
    try:
        while True:
            with affinity_policy_scope(COMMANDCODE_PROVIDER_ID, policy):
                try:
                    event = await anext(iterator)
                except StopAsyncIteration:
                    break
            yield event
    finally:
        # ``async for`` does not close what it iterates: the delegate stream
        # has to be closed here, in the task that resumed this generator.
        await try_close_async_iterator(stream)


COMMANDCODE_PROVIDER_ID = "commandcode"


class CommandCodeProvider(BaseProvider):
    """Route one Command Code catalog through its documented protocol family."""

    def __init__(
        self,
        config: ProviderConfig,
        *,
        rate_limiter: ProviderRateLimiter,
    ) -> None:
        super().__init__(config)
        self._rate_limiter = rate_limiter
        self._openai = OpenAIChatProvider(
            config,
            profile=_PROFILE,
            rate_limiter=rate_limiter,
            provider_id=COMMANDCODE_PROVIDER_ID,
        )
        self._anthropic = AnthropicMessagesProvider(
            config,
            provider_name="COMMANDCODE",
            rate_limiter=rate_limiter,
            provider_id=COMMANDCODE_PROVIDER_ID,
            # The session-identity header the vendor requires on /v1/messages
            # too (8.88.0): the same declaration the OpenAI-chat delegate
            # carries, derived from the same request.
            request_header_provider=_commandcode_session_headers,
            # Anthropic's protocol on a host that publishes no cache lifetime
            # (7.105.0): a lifetime only where an override row sets one, and
            # only on the models this delegate serves.
            prompt_cache_family=prompt_cache_gateway_family(),
            declared_reasoning_dialect=ANTHROPIC_GATEWAY_REASONING_DIALECT,
            # The same host, the same documented door (8.85.2): this delegate
            # is what serves ``claude-*`` and every model whose ``/models``
            # row declares ``/messages`` alone, so it does not inherit the
            # profile the OpenAIChatProvider beside it reads. Leaving it out
            # would normalise ``deepseek/*`` on the registry route and silently
            # not the Claude models on this one.
            split_mixed_tool_turns=True,
            convert_tool_references=True,
        )

    def reasoning_dialect(self, model_id: str) -> ReasoningDialect | None:
        """Ask whichever protocol family actually serves this model.

        One Command Code catalogue is split across delegates with different
        wire shapes, so the dialect is per model even though nothing about the
        model itself is being read here -- only which delegate will encode it.
        """
        return self._delegate(model_id).reasoning_dialect(model_id)

    def throttle_remaining(self, model: str | None = None) -> float:
        return self._openai.throttle_remaining(model)

    def set_response_observer(
        self, observer: Callable[[Mapping[str, str], int], None] | None
    ) -> None:
        """Install one response-header observer on *both* protocol delegates.

        Command Code is the one provider in the catalogue whose single
        catalogue is served by two classes: the Claude-shaped models go out on
        Anthropic Messages and everything else on Chat Completions (see
        :meth:`_delegate`). A response header is a property of the host, not of
        the protocol the request happened to use, so an observer installed on
        one delegate would report half the user's traffic and -- worse -- would
        look like a host that had simply been quiet.

        Added in 8.4.0 for the generic usage observer. When nothing installs
        one -- which is the default, and was the only state before this release
        -- neither delegate holds an observer and both behave exactly as they
        did, because the seam is nullable on each of them.
        """

        self._anthropic.set_response_observer(observer)
        self._openai.set_response_observer(observer)

    async def cleanup(self) -> None:
        results = await asyncio.gather(
            self._openai.cleanup(),
            self._anthropic.cleanup(),
            return_exceptions=True,
        )
        error = next(
            (item for item in results if isinstance(item, BaseException)), None
        )
        if error is not None:
            raise error

    async def list_model_ids(self) -> frozenset[str]:
        return frozenset(info.model_id for info in await self.list_model_infos())

    async def list_model_infos(self) -> frozenset[ProviderModelInfo]:
        payload = await self._openai.list_models_payload()
        return extract_commandcode_model_infos(
            payload,
            provider_name="COMMANDCODE",
        )

    def preflight_stream(
        self,
        request: MessagesRequest,
        *,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    ) -> None:
        self._delegate(request.model).preflight_stream(request, reasoning=reasoning)

    def stream_response(
        self,
        request: MessagesRequest,
        input_tokens: int = 0,
        *,
        request_id: str | None = None,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    ) -> AsyncIterator[str]:
        delegate = self._delegate(request.model)
        stream = delegate.stream_response(
            request,
            input_tokens=input_tokens,
            request_id=request_id,
            reasoning=reasoning,
        )
        if isinstance(delegate, AnthropicMessagesProvider):
            # R7b: the native Messages delegate has no OpenAIChatProvider
            # stream_response around it; resolve the shared policy once here
            # and scope the header hook to that answer for every attempt.
            return _scoped_messages_stream(
                request_affinity_policy(COMMANDCODE_PROVIDER_ID), stream
            )
        return stream

    def _delegate(self, model_id: str) -> BaseProvider:
        if commandcode_uses_anthropic_messages(model_id):
            return self._anthropic
        return self._openai
