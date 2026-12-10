"""Token counting runs on its own bounded pool and answers the same integer.

Measured before this change (``INVESTIGATION-HOTPATH-PERFORMANCE`` §3, §5):
one 1 MB prompt cost the event loop 220 ms of tiktoken before its first byte,
eight concurrent ones held it 2,803 ms, and a 16 MiB ``count_tokens`` body cost
it 1,812 ms. The count now runs on a dedicated four-worker pool
(``core/anthropic/tokens.py``) behind an awaited facade.

These tests pin the two properties that make that safe: the arithmetic really
happens on a pool thread rather than the loop's, and the integer is bit-for-bit
the one the synchronous call returns, on every corpus shape the investigation
measured -- including the 605 k-token class of the user's own traffic.
"""

import asyncio
import threading
import time
from collections.abc import AsyncIterator

import pytest
from fastapi.testclient import TestClient

from my_claude_code.application.execution import ProviderExecutor
from my_claude_code.application.routing import (
    ResolvedModel,
    RoutedMessagesPlan,
    RoutedMessagesRequest,
)
from my_claude_code.config.reasoning import ReasoningPreference
from my_claude_code.config.settings import Settings
from my_claude_code.core.anthropic import tokens as token_module
from my_claude_code.core.anthropic.models import (
    ContentBlock,
    ContentBlockImage,
    Message,
    MessagesRequest,
    Tool,
)
from my_claude_code.core.anthropic.tokens import (
    close_token_pool,
    count_tokens_async,
    get_token_count,
)
from my_claude_code.core.reasoning import (
    ReasoningAdaptation,
    ReasoningAdaptationKind,
    ReasoningPolicy,
)
from tests.api.support import create_test_app


def _text(chars: int) -> str:
    word = "prompt "
    return (word * (chars // len(word) + 1))[:chars]


def _corpus() -> dict[str, tuple[list[Message], str | None, list[Tool] | None]]:
    """The shapes the investigation measured, in miniature where it can be.

    ``images_8`` and ``tokens_605k`` are the two extremes that matter: eight
    base64 blocks at ~190 KB each, and the ~2.5 MB prompt class of the user's
    own traffic (605 k input tokens) whose single count measured ≈0.92 s.
    """
    image_data = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4" + (
        "A" * 190_000
    )
    images: list[ContentBlock] = [
        ContentBlockImage(
            type="image",
            source={
                "type": "base64",
                "media_type": "image/png",
                "data": image_data,
            },
        )
        for _ in range(8)
    ]
    tools = [
        Tool(
            name=f"tool_{index}",
            description=f"Does the {index}th thing. " * 20,
            input_schema={
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
            },
        )
        for index in range(128)
    ]
    history = [
        Message(
            role="user" if index % 2 == 0 else "assistant",
            content=f"turn {index}: {_text(900)}",
        )
        for index in range(121)
    ]
    return {
        "small_31kb": ([Message(role="user", content=_text(31_000))], None, None),
        "large_1mb": ([Message(role="user", content=_text(1_048_576))], None, None),
        "images_8": ([Message(role="user", content=images)], None, None),
        "tools_128": (
            [Message(role="user", content="use a tool")],
            "You are a careful assistant.",
            tools,
        ),
        "messages_121": (history, None, None),
        "tokens_605k": (
            [Message(role="user", content="token " * 520_000)],
            None,
            None,
        ),
    }


@pytest.mark.parametrize("name", sorted(_corpus()))
@pytest.mark.asyncio
async def test_the_awaited_count_is_bit_for_bit_the_synchronous_one(name: str) -> None:
    """Same encoder, same normalization, same integer -- every corpus shape."""

    messages, system, tools = _corpus()[name]

    synchronous = get_token_count(messages, system, tools)
    awaited = await count_tokens_async(get_token_count, messages, system, tools)

    assert isinstance(awaited, int)
    assert awaited == synchronous


@pytest.mark.asyncio
async def test_the_605k_class_stays_in_its_measured_class() -> None:
    """The fixture is the user's own prompt size, not a stand-in for it."""

    messages, system, tools = _corpus()["tokens_605k"]

    assert get_token_count(messages, system, tools) >= 500_000


@pytest.mark.asyncio
async def test_the_count_runs_on_the_token_pool_thread_not_the_loop() -> None:
    loop_thread = threading.get_ident()
    seen: list[tuple[int, str]] = []

    def counter(messages: list[Message], system: object, tools: object) -> int:
        seen.append((threading.get_ident(), threading.current_thread().name))
        return 7

    assert await count_tokens_async(counter, [], None, None) == 7

    assert len(seen) == 1
    thread_id, name = seen[0]
    assert thread_id != loop_thread
    assert name.startswith("mcc-tokens")
    assert threading.current_thread().ident == loop_thread


class _RecordingProvider:
    """The minimal provider port; it only has to answer the executor."""

    def __init__(self) -> None:
        self.stream_calls: list[dict[str, object]] = []

    @property
    def credential_label(self) -> str | None:
        return None

    def throttle_remaining(self, model: str | None = None) -> float:
        return 0.0

    def preflight_stream(
        self, request: MessagesRequest, *, reasoning: ReasoningPolicy
    ) -> None:
        del request, reasoning

    async def stream_response(
        self,
        request: MessagesRequest,
        input_tokens: int = 0,
        *,
        request_id: str | None = None,
        reasoning: ReasoningPolicy,
    ) -> AsyncIterator[str]:
        del request, request_id, reasoning
        self.stream_calls.append({"input_tokens": input_tokens})
        yield "event: message_stop\ndata: {}\n\n"


def _plan() -> RoutedMessagesPlan:
    request = MessagesRequest(
        model="provider-model",
        messages=[Message(role="user", content="hello")],
        stream=True,
    )
    routed = RoutedMessagesRequest(
        request=request,
        resolved=ResolvedModel(
            original_model="gateway-model",
            provider_id="provider",
            provider_model="provider-model",
            provider_model_ref="provider/provider-model",
            reasoning_preference=ReasoningPreference.CLIENT,
        ),
        reasoning=ReasoningPolicy.on(),
        requested_reasoning=ReasoningPolicy.on(),
        reasoning_adaptation=ReasoningAdaptation(
            ReasoningAdaptationKind.UNCHANGED, None
        ),
    )
    return RoutedMessagesPlan((routed,))


@pytest.mark.asyncio
async def test_the_execution_ingress_counts_off_the_loop_and_uses_that_value() -> None:
    """The hot site itself: ``input_tokens`` comes back from a worker thread."""

    loop_thread = threading.get_ident()
    seen: list[int] = []

    def counter(messages: list[Message], system: object, tools: object) -> int:
        seen.append(threading.get_ident())
        return 17

    provider = _RecordingProvider()
    executor = ProviderExecutor(lambda _provider_id: provider, token_counter=counter)

    stream = await executor.stream(
        _plan(),
        wire_api="messages",
        raw_log_label="FULL_PAYLOAD",
        raw_log_payload={},
        request_id="req_token_pool_ingress",
    )

    assert [chunk async for chunk in stream] == ["event: message_stop\ndata: {}\n\n"]
    assert seen and seen[0] != loop_thread
    assert provider.stream_calls == [{"input_tokens": 17}]


@pytest.mark.local_serial
@pytest.mark.asyncio
async def test_a_burst_of_counts_does_not_hold_the_loop() -> None:
    """Eight concurrent 200 ms counts: the loop keeps ticking throughout."""

    def slow_counter(messages: list[Message], system: object, tools: object) -> int:
        time.sleep(0.2)
        return len(messages)

    gaps: list[float] = []
    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        last = time.perf_counter()
        while not stop.is_set():
            await asyncio.sleep(0.005)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now
            ticks += 1

    stop = asyncio.Event()
    task = asyncio.create_task(ticker())
    try:
        results = await asyncio.gather(
            *(
                count_tokens_async(slow_counter, [Message(role="user", content="x")])
                for _ in range(8)
            )
        )
    finally:
        stop.set()
        await task

    assert results == [1] * 8
    # The loop ran while the counts were in flight; a count that ran inline
    # would have been one 1.6 s gap and no ticks at all.
    assert ticks >= 5
    assert max(gaps) < 0.15


def test_the_count_tokens_response_bytes_are_identical() -> None:
    """The exact bytes the synchronous path answered with at v8.86.3."""

    app = create_test_app(Settings())
    with TestClient(app) as client:
        response = client.post(
            "/v1/messages/count_tokens",
            json={
                "model": "claude-3-haiku-20240307",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    # Captured from the base commit (3449976d, v8.86.3) with this same body:
    # {"input_tokens":5}. Key order, separator and value are all pinned.
    assert response.content == b'{"input_tokens":5}'


@pytest.mark.asyncio
async def test_closing_the_pool_retires_it_and_the_next_count_rebuilds() -> None:
    """The shutdown hook works, is idempotent, and never errors a later count."""

    assert await count_tokens_async(
        get_token_count, [Message(role="user", content="hi")]
    )
    first = token_module._pool
    assert first is not None

    await close_token_pool()
    assert token_module._pool is None

    # A count that still arrives during teardown gets a fresh pool, not an
    # error (the same rule the finalize pool follows across a reload).
    second_value = await count_tokens_async(
        get_token_count, [Message(role="user", content="hi")]
    )
    assert second_value > 0
    second = token_module._pool
    assert second is not None
    assert second is not first

    await close_token_pool()
    await close_token_pool()
    assert token_module._pool is None
