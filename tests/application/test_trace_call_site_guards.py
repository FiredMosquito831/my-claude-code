"""F-HP-1a: the two expensive trace snapshots are only built when DEBUG is on.

``providers/openai_chat/provider.py`` passed ``provider_chat_body_snapshot(body)``
and ``api/handlers/token_count.py`` passed ``anthropic_request_snapshot(...)``
straight into ``trace_event``, which loguru discards at the shipped INFO level.
At 128 tools each request paid 11-12 ms to build a row nobody could read
(INVESTIGATION-FULL-PERFORMANCE-RESOURCES-PASS F-HP-1). Both call sites now ask
``trace_enabled()`` first; at DEBUG the row is exactly the unguarded one.
"""

import json
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from loguru import logger

from my_claude_code.api.handlers import token_count as token_count_module
from my_claude_code.api.handlers.token_count import TokenCountHandler
from my_claude_code.config.logging_config import configure_logging
from my_claude_code.config.settings import Settings
from my_claude_code.core.anthropic import (
    ReasoningReplayMode,
    TokenCountRequest,
)
from my_claude_code.core.anthropic.models import Message, MessagesRequest
from my_claude_code.core.reasoning import (
    DEFAULT_REASONING_POLICY,
    ReasoningPolicy,
)
from my_claude_code.core.trace import trace_enabled
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.openai_chat import (
    OpenAIChatProfile,
    OpenAIChatProvider,
    OpenAIChatRequestPolicy,
    ResolvedAffinity,
)
from my_claude_code.providers.openai_chat import provider as provider_module
from my_claude_code.providers.openai_chat.reasoning import NO_REASONING
from tests.providers.support import passthrough_rate_limiter


class _TraceTestProvider(OpenAIChatProvider):
    """A real Chat provider whose request body is a fixture we can compare."""

    def __init__(self, body: dict[str, Any]) -> None:
        self.trace_test_body = body
        super().__init__(
            ProviderConfig(
                api_key="test_key",
                base_url="https://provider.example/v1",
                rate_limit=100,
                rate_window=60,
            ),
            profile=OpenAIChatProfile(
                OpenAIChatRequestPolicy(
                    provider_name="TRACE_TEST",
                    reasoning_replay=ReasoningReplayMode.DISABLED,
                ),
                NO_REASONING,
            ),
            rate_limiter=passthrough_rate_limiter(),
        )

    def _build_request_body(
        self,
        request: MessagesRequest,
        *,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
        wire_notes: dict[str, Any] | None = None,
        affinity: ResolvedAffinity | None = None,
    ) -> dict:
        del request, reasoning, wire_notes, affinity
        return dict(self.trace_test_body)


async def _stream(chunks: list[Any]) -> AsyncIterator[Any]:
    for chunk in chunks:
        yield chunk


def _chunk(
    *,
    content: str | None = None,
    finish_reason: str | None = None,
    usage: Any = None,
) -> SimpleNamespace:
    if content is None and finish_reason is None:
        return SimpleNamespace(choices=[], usage=usage)
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(
                    content=content,
                    reasoning_content=None,
                    reasoning=None,
                    reasoning_details=None,
                    tool_calls=None,
                ),
                finish_reason=finish_reason,
            )
        ],
        usage=usage,
    )


def _request(stream: bool = True) -> MessagesRequest:
    return MessagesRequest(
        model="provider-model",
        max_tokens=128,
        messages=[Message(role="user", content="hello")],
        stream=stream,
    )


def _rows(log_file: Path) -> list[dict]:
    logger.complete()
    text = log_file.read_text(encoding="utf-8").strip()
    return [json.loads(line) for line in text.splitlines()] if text else []


async def _run_chat(provider: _TraceTestProvider) -> list[str]:
    create = AsyncMock(
        return_value=_stream(
            [
                _chunk(content="hello"),
                _chunk(finish_reason="stop"),
                _chunk(usage=SimpleNamespace(prompt_tokens=3, completion_tokens=1)),
            ]
        )
    )
    with patch.object(provider._client.chat.completions, "create", create):
        return [
            event
            async for event in provider.stream_response(_request(), input_tokens=1)
        ]


@pytest.mark.asyncio
async def test_the_chat_snapshot_is_not_built_when_debug_is_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_logging(str(tmp_path / "info.log"), force=True, level="INFO")
    assert trace_enabled() is False

    def refuse(_body: object) -> dict[str, object]:
        raise AssertionError("provider_chat_body_snapshot ran while DEBUG was off")

    monkeypatch.setattr(provider_module, "provider_chat_body_snapshot", refuse)
    body = {"model": "provider-model", "messages": [{"role": "user", "content": "x"}]}
    provider = _TraceTestProvider(body)

    events = await _run_chat(provider)

    assert events
    rows = _rows(tmp_path / "info.log")
    assert not [row for row in rows if row.get("event") == "provider.request.sent"]


@pytest.mark.asyncio
async def test_the_chat_snapshot_is_built_and_identical_when_debug_is_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_logging(str(tmp_path / "debug.log"), force=True, level="DEBUG")
    assert trace_enabled() is True

    real_snapshot = provider_module.provider_chat_body_snapshot
    built: list[dict[str, object]] = []

    def recording(body_arg: Any) -> dict[str, object]:
        snapshot = real_snapshot(body_arg)
        built.append(snapshot)
        return snapshot

    monkeypatch.setattr(provider_module, "provider_chat_body_snapshot", recording)
    body = {
        "model": "provider-model",
        "messages": [{"role": "user", "content": "hello"}],
        "tools": [{"type": "function", "function": {"name": "t0"}}],
    }
    provider = _TraceTestProvider(body)

    events = await _run_chat(provider)

    assert events
    assert built == [real_snapshot(body)]
    rows = _rows(tmp_path / "debug.log")
    sent = [row for row in rows if row.get("event") == "provider.request.sent"]
    assert len(sent) == 1
    row = sent[0]
    assert row["trace"] is True
    assert row["stage"] == "provider"
    assert row["source"] == "provider"
    assert row["provider"] == "TRACE_TEST"
    assert row["gateway_model"] == "provider-model"
    assert row["downstream_model"] == "provider-model"
    assert row["message_count"] == 1
    assert row["tool_count"] == 1
    assert row["body"] == built[0]


@pytest.mark.asyncio
async def test_the_token_count_snapshot_is_not_built_when_debug_is_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_logging(str(tmp_path / "count_info.log"), force=True, level="INFO")
    assert trace_enabled() is False

    def refuse(_request: object) -> dict[str, object]:
        raise AssertionError("anthropic_request_snapshot ran while DEBUG was off")

    monkeypatch.setattr(token_count_module, "anthropic_request_snapshot", refuse)
    handler = TokenCountHandler(
        Settings(),
        token_counter=lambda messages, system, tools: len(messages) + 41,
    )

    response = await handler.count(
        TokenCountRequest(
            model="nvidia_nim/test-model",
            messages=[Message(role="user", content="hi")],
        ),
        request_id="req_count_site",
    )

    assert response.input_tokens == 42
    rows = _rows(tmp_path / "count_info.log")
    assert not [
        row
        for row in rows
        if row.get("event") == "my_claude_code.api.count_tokens.completed"
    ]


@pytest.mark.asyncio
async def test_the_token_count_snapshot_is_built_and_identical_when_debug_is_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_logging(str(tmp_path / "count_debug.log"), force=True, level="DEBUG")
    assert trace_enabled() is True

    real_snapshot = token_count_module.anthropic_request_snapshot
    built: list[dict[str, object]] = []

    def recording(request_arg: MessagesRequest) -> dict[str, object]:
        snapshot = real_snapshot(request_arg)
        built.append(snapshot)
        return snapshot

    monkeypatch.setattr(token_count_module, "anthropic_request_snapshot", recording)
    handler = TokenCountHandler(
        Settings(),
        token_counter=lambda messages, system, tools: len(messages) + 41,
    )

    response = await handler.count(
        TokenCountRequest(
            model="nvidia_nim/test-model",
            messages=[Message(role="user", content="hi")],
        ),
        request_id="req_count_debug",
    )

    assert response.input_tokens == 42
    rows = _rows(tmp_path / "count_debug.log")
    completed = [
        row
        for row in rows
        if row.get("event") == "my_claude_code.api.count_tokens.completed"
    ]
    assert len(completed) == 1
    row = completed[0]
    assert row["trace"] is True
    assert row["stage"] == "ingress"
    assert row["source"] == "api"
    assert row["request_id"] == "req_count_debug"
    assert row["message_count"] == 1
    assert row["input_tokens"] == 42
    assert len(built) == 1
    assert row["snapshot"] == built[0]
    assert row["snapshot"]["model"] == "test-model"
