"""A repeated ``tool_use`` id in one assistant turn is a clean 400, never a 500.

INVESTIGATION-HOTPATH-PERFORMANCE §10.2. The OpenAI-format converter keeps
``tool_result`` blocks in a dict keyed by id, so one assistant turn with two
``tool_use`` blocks under one id has exactly one result for two uses: draining
the turn popped that result once and raised ``KeyError`` on the second.
``failure_kind(KeyError)`` is ``None``, so the failure looked model-shaped to
the chain, every fallback re-ran the conversion, and the client got a 500
``api_error``. A provider that repeats a ``tool_call.id`` poisons the session
for good.

The conversion now refuses the history with its own conversion error, which
every provider that reaches it raises as ``InvalidRequestError``
(``FailureKind.INVALID_REQUEST``): a 400 in the door's own envelope, naming the
duplicated id; the chain stops (``FALLBACK_SKIP_KINDS`` defaults to
``invalid_request``); and the request log records the attempt as
``invalid_request``. The same history is driven through all four inbound doors,
because each is a separate translation into the Anthropic history the converter
reads. The Gemini door reaches it only when the client sends explicit
``functionCall`` ids -- without one the adapter synthesizes a unique
``gemini_call_N`` per call -- and that case is covered by the fourth
parametrisation.
"""

import json
import sqlite3
from collections.abc import AsyncIterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from my_claude_code.application.errors import InvalidRequestError
from my_claude_code.config.settings import Settings
from my_claude_code.core import request_log
from my_claude_code.core.anthropic import MessagesRequest
from my_claude_code.core.reasoning import (
    DEFAULT_REASONING_POLICY,
    ReasoningPolicy,
)
from my_claude_code.providers.base import BaseProvider, ProviderConfig
from my_claude_code.providers.openai_chat import (
    OpenAIChatProvider,
    create_openai_chat_provider,
)
from my_claude_code.providers.openai_responses import build_responses_request_body
from tests.api.support import attempts_as_read, create_test_app, requests_as_read
from tests.providers.support import passthrough_rate_limiter, reasoning_for

HEADERS = {"content-type": "application/json"}
DUPLICATE_ID = "call_dup"
_REASON = "duplicate tool_use ids"

#: The tiers are cleared so the request's Claude model name routes through the
#: root MODEL + MODEL_FALLBACKS, exactly as ``tests/application`` does.
_TIER_FIELDS = (
    "model_fable",
    "model_opus",
    "model_sonnet",
    "model_haiku",
    "model_fable_fallbacks",
    "model_opus_fallbacks",
    "model_sonnet_fallbacks",
    "model_haiku_fallbacks",
)


def _settings() -> Settings:
    configured = Settings()
    configured.model = "groq/test-model"
    configured.model_fallbacks = None
    for attr in _TIER_FIELDS:
        setattr(configured, attr, None)
    return configured


def _chat_provider() -> OpenAIChatProvider:
    return create_openai_chat_provider(
        "groq",
        ProviderConfig(api_key="sk-test", base_url="https://chat.invalid/v1"),
        passthrough_rate_limiter(),
    )


def _assistant_turn(ids: tuple[str, str]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": [
            {"type": "tool_use", "id": ids[0], "name": "Read", "input": {"f": "a"}},
            {"type": "tool_use", "id": ids[1], "name": "Read", "input": {"f": "b"}},
        ],
    }


def _tool_result(tool_use_id: str) -> dict[str, Any]:
    return {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": tool_use_id, "content": "ok"}
        ],
    }


def _anthropic_history() -> list[Any]:
    """The §10.2 shape: two uses under one id, and that id's one result."""

    return [
        {"role": "user", "content": "hello"},
        _assistant_turn((DUPLICATE_ID, DUPLICATE_ID)),
        _tool_result(DUPLICATE_ID),
    ]


def _unique_history() -> list[Any]:
    """The same turn with two distinct ids and both results."""

    return [
        {"role": "user", "content": "hello"},
        _assistant_turn(("call_a", "call_b")),
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "call_a", "content": "A"},
                {"type": "tool_result", "tool_use_id": "call_b", "content": "B"},
            ],
        },
    ]


def _messages_payload() -> dict[str, Any]:
    return {
        "model": "groq/test-model",
        "max_tokens": 16,
        "messages": _anthropic_history(),
    }


def _chat_payload() -> dict[str, Any]:
    return {
        "model": "groq/test-model",
        "max_tokens": 16,
        "messages": [
            {"role": "user", "content": "hello"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": DUPLICATE_ID,
                        "type": "function",
                        "function": {"name": "Read", "arguments": '{"f": "a"}'},
                    },
                    {
                        "id": DUPLICATE_ID,
                        "type": "function",
                        "function": {"name": "Read", "arguments": '{"f": "b"}'},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": DUPLICATE_ID, "content": "ok"},
        ],
    }


def _responses_payload() -> dict[str, Any]:
    return {
        "model": "groq/test-model",
        "max_output_tokens": 16,
        "input": [
            {"role": "user", "content": "hello"},
            {
                "type": "function_call",
                "call_id": DUPLICATE_ID,
                "name": "Read",
                "arguments": '{"f": "a"}',
            },
            {
                "type": "function_call",
                "call_id": DUPLICATE_ID,
                "name": "Read",
                "arguments": '{"f": "b"}',
            },
            {
                "type": "function_call_output",
                "call_id": DUPLICATE_ID,
                "output": "ok",
            },
        ],
    }


def _gemini_payload() -> dict[str, Any]:
    """The Gemini shape: two ``functionCall`` parts carrying one explicit id."""

    return {
        "contents": [
            {"role": "user", "parts": [{"text": "hello"}]},
            {
                "role": "model",
                "parts": [
                    {
                        "functionCall": {
                            "id": DUPLICATE_ID,
                            "name": "Read",
                            "args": {"f": "a"},
                        }
                    },
                    {
                        "functionCall": {
                            "id": DUPLICATE_ID,
                            "name": "Read",
                            "args": {"f": "b"},
                        }
                    },
                ],
            },
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "id": DUPLICATE_ID,
                            "name": "Read",
                            "response": {"ok": True},
                        }
                    }
                ],
            },
        ],
        "generationConfig": {"maxOutputTokens": 16},
    }


_DOOR_PAYLOADS = (
    pytest.param("/v1/messages", _messages_payload, id="messages-door"),
    pytest.param("/v1/chat/completions", _chat_payload, id="chat-door"),
    pytest.param("/v1/responses", _responses_payload, id="responses-door"),
    pytest.param(
        "/v1beta/models/groq/test-model:generateContent",
        _gemini_payload,
        id="gemini-door",
    ),
)

_OPENAI_SHAPED_DOORS = frozenset({"/v1/chat/completions", "/v1/responses"})
_GEMINI_DOOR_PREFIX = "/v1beta/models/"


def _assert_refusal(response: Any, path: str) -> None:
    """One 400 in the door's envelope, naming the duplicated id."""

    assert response.status_code == 400
    body = response.json()
    if path.startswith(_GEMINI_DOOR_PREFIX):
        error = body["error"]
        assert error["code"] == 400
        assert error["status"] == "INVALID_ARGUMENT"
    elif path in _OPENAI_SHAPED_DOORS:
        error = body["error"]
        assert error["type"] == "invalid_request_error"
    else:
        assert body["type"] == "error"
        error = body["error"]
        assert error["type"] == "invalid_request_error"
        assert body["request_id"] == response.headers["request-id"]
    assert _REASON in error["message"]
    assert repr(DUPLICATE_ID) in error["message"]


class _RecordingProvider(BaseProvider):
    """A fallback that records any attempt to use it, and fails loudly if asked."""

    def __init__(self) -> None:
        super().__init__(
            ProviderConfig(api_key="sk-test", base_url="https://cerebras.invalid/v1")
        )
        self.preflight_calls = 0
        self.stream_calls = 0

    def preflight_stream(
        self,
        request: MessagesRequest,
        *,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    ) -> None:
        del request, reasoning
        self.preflight_calls += 1

    async def cleanup(self) -> None:
        return None

    async def list_model_ids(self) -> frozenset[str]:
        return frozenset()

    async def stream_response(
        self,
        request: MessagesRequest,
        input_tokens: int = 0,
        *,
        request_id: str | None = None,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    ) -> AsyncIterator[str]:
        del request, input_tokens, request_id, reasoning
        self.stream_calls += 1
        raise AssertionError("the fallback was reached")
        yield ""  # pragma: no cover - unreachable


@pytest.mark.parametrize(("path", "payload_of"), _DOOR_PAYLOADS)
def test_a_repeated_tool_use_id_is_a_400_on_every_inbound_door(
    path: str, payload_of: Any
) -> None:
    app = create_test_app(_settings(), providers={"groq": _chat_provider()})

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(path, json=payload_of(), headers=HEADERS)

    _assert_refusal(response, path)


def test_the_route_ends_at_the_duplicate_refusal_and_the_fallback_is_never_tried(
    tmp_path: Any,
) -> None:
    """No chain re-run: one attempt, one row, ``invalid_request``."""

    configured = _settings()
    configured.model = "groq/test-model"
    configured.model_fallbacks = "cerebras/test-model"
    fallback = _RecordingProvider()
    app = create_test_app(
        configured, providers={"groq": _chat_provider(), "cerebras": fallback}
    )

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(
            "/v1/messages", json=_messages_payload(), headers=HEADERS
        )
    _assert_refusal(response, "/v1/messages")

    assert fallback.preflight_calls == 0
    assert fallback.stream_calls == 0

    request_log.reset_request_log_stores()
    conn = sqlite3.connect(tmp_path / "requests.db")
    conn.row_factory = sqlite3.Row
    try:
        (row,) = requests_as_read(
            conn, conn.execute("SELECT * FROM requests").fetchall()
        )
        attempts = attempts_as_read(conn, row["id"])
    finally:
        conn.close()

    assert row["error_kind"] == "invalid_request"
    assert row["status"] == "error"
    assert len(attempts) == 1
    assert attempts[0]["outcome"] == "failed"
    assert attempts[0]["error_kind"] == "invalid_request"
    assert attempts[0]["model_ref"] == "groq/test-model"


def test_the_responses_builder_refuses_the_same_history() -> None:
    """The second provider route to the converter: the Responses body builder."""

    request = MessagesRequest.model_validate(
        {
            "model": "groq/test-model",
            "max_tokens": 16,
            "messages": _anthropic_history(),
        }
    )

    with pytest.raises(InvalidRequestError) as raised:
        build_responses_request_body(request, reasoning=reasoning_for(request))

    assert _REASON in str(raised.value)
    assert repr(DUPLICATE_ID) in str(raised.value)


def test_a_unique_id_history_still_builds_on_both_provider_routes() -> None:
    """Equality: the guard is on repeated ids, and only on those."""

    request = MessagesRequest.model_validate(
        {
            "model": "groq/test-model",
            "max_tokens": 16,
            "messages": _unique_history(),
        }
    )

    chat_body = _chat_provider()._build_request_body(
        request, reasoning=reasoning_for(request)
    )
    responses_body = build_responses_request_body(
        request, reasoning=reasoning_for(request)
    )

    for body in (chat_body, responses_body):
        rendered = json.dumps(body)
        assert "call_a" in rendered
        assert "call_b" in rendered
