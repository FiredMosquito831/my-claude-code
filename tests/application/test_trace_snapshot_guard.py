"""P2: the ingress trace snapshot is only built when DEBUG is on.

INVESTIGATION-HOTPATH-PERFORMANCE §4.3/P2 and USER DECISIONS (2026-12-09):
``ProviderExecutor.stream`` passed ``anthropic_request_snapshot(request)`` as
an argument to ``trace_event``, which loguru then discarded at the shipped
INFO level -- 2-10 ms per request, 126 ms at 2,000 tools. The guard skips the
call entirely when no sink could accept a DEBUG row; when DEBUG is on the row
must be identical to what the unguarded call produced.
"""

import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from loguru import logger

from my_claude_code.application import execution
from my_claude_code.application.execution import ProviderExecutor
from my_claude_code.application.routing import (
    ResolvedModel,
    RoutedMessagesPlan,
    RoutedMessagesRequest,
)
from my_claude_code.config.logging_config import configure_logging
from my_claude_code.config.reasoning import ReasoningPreference
from my_claude_code.core.anthropic.models import Message, MessagesRequest
from my_claude_code.core.reasoning import (
    ReasoningAdaptation,
    ReasoningAdaptationKind,
    ReasoningPolicy,
)
from my_claude_code.core.trace import trace_enabled


class _FakeProvider:
    """A provider that answers one terminal frame and records what it was sent."""

    def __init__(self) -> None:
        self.stream_calls: list[dict[str, object]] = []

    def throttle_remaining(self, model: str | None = None) -> float:
        return 0.0

    @property
    def credential_label(self) -> str | None:
        return None

    def preflight_stream(
        self,
        request: MessagesRequest,
        *,
        reasoning: ReasoningPolicy,
    ) -> None:
        return None

    async def stream_response(
        self,
        request: MessagesRequest,
        input_tokens: int = 0,
        *,
        request_id: str | None = None,
        reasoning: ReasoningPolicy,
    ) -> AsyncIterator[str]:
        self.stream_calls.append(
            {
                "request": request,
                "input_tokens": input_tokens,
                "request_id": request_id,
            }
        )
        yield "event: message_stop\ndata: {}\n\n"


def _routed_request() -> RoutedMessagesRequest:
    request = MessagesRequest(
        model="provider-model",
        messages=[Message(role="user", content="hello")],
        stream=True,
    )
    return RoutedMessagesRequest(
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


async def _stream(
    routed: RoutedMessagesRequest, provider: _FakeProvider
) -> AsyncIterator[str]:
    """Call the executor; the ingress trace row is emitted inside this call."""

    executor = ProviderExecutor(
        lambda _provider_id: provider,
        token_counter=lambda _messages, _system, _tools: 17,
    )
    return await executor.stream(
        RoutedMessagesPlan((routed,)),
        wire_api="messages",
        raw_log_label="FULL_PAYLOAD",
        raw_log_payload={},
        request_id="req_snapshot_guard",
    )


def _rows(log_file: Path) -> list[dict]:
    logger.complete()
    text = log_file.read_text(encoding="utf-8").strip()
    return [json.loads(line) for line in text.splitlines()] if text else []


@pytest.mark.asyncio
async def test_the_snapshot_is_not_built_when_debug_is_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At INFO the payload was always discarded, so it must not be built."""

    configure_logging(str(tmp_path / "info.log"), force=True, level="INFO")
    assert trace_enabled() is False

    def refuse(_request: MessagesRequest) -> dict[str, object]:
        raise AssertionError("anthropic_request_snapshot ran while DEBUG was off")

    monkeypatch.setattr(execution, "anthropic_request_snapshot", refuse)

    routed = _routed_request()
    provider = _FakeProvider()
    stream = await _stream(routed, provider)

    assert [chunk async for chunk in stream] == ["event: message_stop\ndata: {}\n\n"]
    assert provider.stream_calls
    assert provider.stream_calls[0]["request"] is routed.request


@pytest.mark.asyncio
async def test_the_snapshot_is_built_and_identical_when_debug_is_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At DEBUG the row is exactly the one the unguarded call produced."""

    configure_logging(str(tmp_path / "debug.log"), force=True, level="DEBUG")
    assert trace_enabled() is True

    built: list[dict[str, object]] = []
    real_snapshot = execution.anthropic_request_snapshot

    def record(request: MessagesRequest) -> dict[str, object]:
        snapshot = real_snapshot(request)
        built.append(snapshot)
        return snapshot

    monkeypatch.setattr(execution, "anthropic_request_snapshot", record)

    routed = _routed_request()
    provider = _FakeProvider()
    stream = await _stream(routed, provider)

    assert [chunk async for chunk in stream] == ["event: message_stop\ndata: {}\n\n"]
    assert provider.stream_calls

    rows = _rows(tmp_path / "debug.log")
    ingress = [
        row
        for row in rows
        if row.get("trace") is True
        and row.get("event") == "my_claude_code.api.request.received"
    ]
    assert len(ingress) == 1
    assert built == [real_snapshot(routed.request)]
    assert ingress[0]["snapshot"] == built[0]
    assert ingress[0]["snapshot"]["model"] == "provider-model"
    assert ingress[0]["message_count"] == 1
    assert ingress[0]["request_id"] == "req_snapshot_guard"


def test_the_level_predicate_tracks_loguru_at_runtime(tmp_path: Path) -> None:
    """The private loguru fast path is pinned: flip the level, the answer flips."""

    log_file = str(tmp_path / "levels.log")
    configure_logging(log_file, force=True)
    assert trace_enabled() is False

    configure_logging(log_file, force=True, level="DEBUG")
    assert trace_enabled() is True

    configure_logging(log_file, force=True)
    assert trace_enabled() is False
