"""R01: the streaming affinity scope is per step, never held across a yield.

R7b (``ba713734``) wrapped the streaming Messages doors in
``affinity_policy_scope`` across the whole ``async for ... yield`` loop. A
``ContextVar`` token may only be reset in the context that set it. With
keepalives off (``STREAM_KEEPALIVE_IDLE_SECONDS=0``) the first frame is
prefetched in the handler's own task (``api/response_streams.py:678``) and the
rest of the stream is consumed by Starlette's streaming task -- a copy of that
context -- so the reset raised ``ValueError: <Token ...> was created in a
different Context``: on ``/v1/messages`` that became an extra ``event: error``
frame after ``message_stop`` and a row logged ``status=error,
error_kind=ValueError``; a mid-stream disconnect was misclassified; on an
OpenAI-shaped door the response aborted. With keepalives on an early close
still raised inside the cleanup task (a ``stream.input.close_failed`` trace).

Pinned here through the real ``_scoped_messages_stream`` (CommandCode's native
Messages delegate) and the real ``MessagesTransport._stream_with_recovery``
(OpenAI-chat Messages surface), over the real ``traced_async_stream`` /
``RequestCapture`` / ``anthropic_sse_streaming_response`` /
``ManagedStreamingResponse`` and a fake uvicorn-like ASGI transport
(``spec_version`` 2.3, so the streaming response runs in its own task), with an
in-memory row recorder at the store's ``enqueue`` seam:

* keepalive off + success -> ``status=success``, exact frames, no error event
  after ``message_stop``, no ``ValueError`` (affinity on and off);
* the scope is visible to the header hook during every step and the slot is
  restored to ``None`` after every ``anext`` (both wrappers);
* keepalive off + mid-stream client disconnect -> ``status=cancelled``;
* keepalive off + a genuine mid-stream provider failure -> the real kind and
  message, never the ``ValueError``;
* keepalive on + early disconnect -> no ``stream.input.close_failed`` trace;
* an OpenAI-shaped door served from the same body does not abort;
* a recognized refusal still retries with the resolved policy scoped on every
  attempt.
"""

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any, ClassVar, cast

import pytest
from fastapi.responses import JSONResponse, Response
from starlette.types import Message as AsgiMessage
from starlette.types import Scope

import my_claude_code.core.trace as trace_module
from my_claude_code.api.request_capture import RequestCapture
from my_claude_code.api.response_streams import (
    ANTHROPIC_KEEPALIVE_FRAME,
    ManagedStreamingResponse,
    StreamKeepalive,
    anthropic_sse_streaming_response,
    openai_sse_streaming_response,
    terminal_execution_error_response,
)
from my_claude_code.application.execution import _client_family_scoped
from my_claude_code.config.affinity_policy import AffinityPolicy, save_affinity_policies
from my_claude_code.core.anthropic import anthropic_failure_payload
from my_claude_code.core.anthropic.models import Message, MessagesRequest
from my_claude_code.core.failures import ExecutionFailure, FailureKind
from my_claude_code.core.reasoning import DEFAULT_REASONING_POLICY
from my_claude_code.core.request_log import RequestLogStore, RequestRecord
from my_claude_code.core.trace import traced_async_stream
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.commandcode.client import _scoped_messages_stream
from my_claude_code.providers.openai_chat.cache_affinity import (
    _ACTIVE_AFFINITY,
    RequestAffinityPolicy,
    current_request_affinity_policy,
    request_affinity_policy,
)
from my_claude_code.providers.openai_chat.messages_transport import MessagesTransport
from tests.providers.support import passthrough_rate_limiter

#: The shipped policy shape: long enough that a fast scripted stream never sees
#: a ping, so the counts below are the model's own.
DEFAULT_KEEPALIVE = StreamKeepalive(
    idle_seconds=30.0, interval_seconds=20.0, max_seconds=300.0
)


def _bare(frame: str) -> str:
    return frame[:-2] if frame.endswith("\n\n") else frame


def _event(name: str, data: dict[str, Any]) -> str:
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


ANSWER: list[str] = [
    _event(
        "message_start",
        {"type": "message_start", "message": {"usage": {"input_tokens": 4}}},
    ),
    _event(
        "content_block_start",
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
    ),
    _event(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Hello "},
        },
    ),
    _event(
        "content_block_delta",
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "world"},
        },
    ),
    _event("content_block_stop", {"type": "content_block_stop", "index": 0}),
    _event(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {
                "input_tokens": 222,
                "output_tokens": 333,
                "cache_read_input_tokens": 55,
                "cache_creation_input_tokens": 7,
            },
        },
    ),
    _event("message_stop", {"type": "message_stop"}),
]


def _failure() -> ExecutionFailure:
    return ExecutionFailure(
        FailureKind.UNAVAILABLE,
        status_code=503,
        message="every model on the route failed",
        retryable=False,
    )


async def _scripted(frames: list[str]) -> AsyncGenerator[str]:
    for frame in frames:
        yield frame


def _store_policy(provider_id: str, enabled: bool) -> RequestAffinityPolicy:
    """Store (or clear) one provider's policy and resolve it once."""
    if enabled:
        save_affinity_policies(
            {
                provider_id: AffinityPolicy(
                    mode="both",
                    header_name="X-R01-Aff",
                    body_key="r01_aff_key",
                )
            }
        )
    else:
        save_affinity_policies({})
    return request_affinity_policy(provider_id)


def _pre_start_error(exc: BaseException) -> JSONResponse:
    if isinstance(exc, ExecutionFailure):
        return terminal_execution_error_response(
            status_code=exc.status_code,
            content=anthropic_failure_payload(exc),
        )
    return JSONResponse(
        status_code=500,
        content={"type": "error", "error": {"type": "api_error", "message": "x"}},
    )


def _http_scope() -> Scope:
    return cast(
        Scope,
        {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/messages",
            "raw_path": b"/v1/messages",
            "query_string": b"",
            "headers": [],
            "client": None,
            "server": None,
        },
    )


class _Transport:
    """ASGI transport with uvicorn's 2.3 semantics for a streaming client."""

    def __init__(self, *, disconnect_after: int | None = None) -> None:
        self._disconnect = asyncio.Event()
        self._disconnect_after = disconnect_after
        self._body_messages = 0
        self._body = bytearray()

    async def receive(self) -> AsgiMessage:
        await self._disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(self, message: AsgiMessage) -> None:
        if message.get("type") != "http.response.body":
            return
        body = message.get("body", b"")
        if isinstance(body, bytes | bytearray | memoryview):
            self._body.extend(body)
        if message.get("more_body") and self._disconnect_after is not None:
            self._body_messages += 1
            if self._body_messages >= self._disconnect_after:
                self._disconnect.set()

    def frames(self) -> list[str]:
        text = bytes(self._body).decode("utf-8", errors="replace")
        return [frame for frame in text.split("\n\n") if frame]

    def events(self) -> list[str]:
        return [
            frame.split("\n", 1)[0].removeprefix("event: ")
            for frame in self.frames()
            if frame.startswith("event: ")
        ]


class _RowStore:
    """In-memory stand-in for ``RequestLogStore``: records the one row."""

    def __init__(self) -> None:
        self.records: list[RequestRecord] = []
        self._written = asyncio.Event()

    def enqueue(self, record: RequestRecord) -> None:
        self.records.append(record)
        self._written.set()

    async def row(self) -> RequestRecord:
        await asyncio.wait_for(self._written.wait(), timeout=30.0)
        assert len(self.records) == 1
        return self.records[0]


def _capture(store: _RowStore) -> RequestCapture:
    return RequestCapture(
        cast(RequestLogStore, store),
        request_id="req_r01",
        endpoint="/v1/messages",
        protocol="anthropic",
        stream=True,
        requested_model="claude-sonnet-4-5",
        input_text="hello",
        params={"max_tokens": 100},
        cost_enabled=False,
    )


async def _chain(
    store: _RowStore,
    body: AsyncIterator[str],
    keepalive: StreamKeepalive | None,
) -> tuple[RequestCapture, Response]:
    """The handler's stream stack: capture over trace over family scope."""
    capture = _capture(store)
    inner = traced_async_stream(
        _client_family_scoped(body, "messages"),
        stage="egress",
        source="api",
        complete_event="my_claude_code.api.response.stream_completed",
        interrupted_event="my_claude_code.api.response.stream_interrupted",
        extra={"request_id": "req_r01"},
    )
    response = await anthropic_sse_streaming_response(
        capture.wrap(inner),
        pre_start_error_response=_pre_start_error,
        request_id="req_r01",
        keepalive=keepalive,
        response_model="claude-sonnet-4-5",
    )
    return capture, response


async def _serve(response: Response, transport: _Transport) -> None:
    await response(_http_scope(), transport.receive, transport.send)


def _commandcode_body(
    policy: RequestAffinityPolicy, frames: list[str] | None = None
) -> AsyncIterator[str]:
    return _scoped_messages_stream(policy, _scripted(frames or ANSWER))


def _messages_request() -> MessagesRequest:
    return MessagesRequest(
        model="claude-sonnet-4-5",
        max_tokens=100,
        system="Be brief.",
        messages=[Message(role="user", content="ping")],
        stream=True,
    )


def _fake_stream_response(frames: list[str] | None = None):
    """A stand-in for ``AnthropicMessagesProvider.stream_response``."""

    def stream_response(
        request: MessagesRequest,
        input_tokens: int = 0,
        *,
        request_id: str | None = None,
        reasoning: Any = None,
        wire_surface: str = "",
        tool_names: Any = None,
    ) -> AsyncIterator[str]:
        del request, input_tokens, request_id, reasoning, wire_surface, tool_names
        return _scripted(frames or ANSWER)

    return stream_response


def _transport(monkeypatch: pytest.MonkeyPatch) -> MessagesTransport:
    transport = MessagesTransport(
        ProviderConfig(api_key="sk-test", base_url="https://opencode.invalid/zen/v1"),
        base_url="https://opencode.invalid/zen/v1",
        provider_name="OPENCODE",
        provider_id="opencode",
        identity=None,
        api_key="sk-test",
        rate_limiter=passthrough_rate_limiter(),
    )
    monkeypatch.setattr(transport._provider, "stream_response", _fake_stream_response())
    return transport


def _messages_transport_body(
    monkeypatch: pytest.MonkeyPatch,
    policy: RequestAffinityPolicy,
    frames: list[str] | None = None,
) -> AsyncIterator[str]:
    transport = _transport(monkeypatch)
    if frames is not None:
        monkeypatch.setattr(
            transport._provider, "stream_response", _fake_stream_response(frames)
        )
    return transport.stream(
        _messages_request(),
        input_tokens=0,
        reasoning=DEFAULT_REASONING_POLICY,
        affinity_policy=policy,
    )


# --------------------------------------------------------------------------
# Keepalive off: normal completion, no error frame, no ValueError
# --------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("affinity_enabled", [True, False], ids=["on", "off"])
async def test_keepalive_off_commandcode_anthropic_messages_completes_without_error_frame_or_valueerror(
    affinity_enabled: bool,
) -> None:
    store = _RowStore()
    transport = _Transport()
    policy = _store_policy("commandcode", affinity_enabled)
    capture, response = await _chain(store, _commandcode_body(policy), None)
    await _serve(response, transport)
    row = await store.row()

    events = transport.events()
    assert transport.frames() == [_bare(frame) for frame in ANSWER]
    assert events == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert "error" not in events[events.index("message_stop") + 1 :]
    assert capture._saw_terminal_event is True
    assert row.status == "success"
    assert row.error_kind is None
    assert row.error_message is None
    assert row.tokens_in == 222
    assert row.tokens_out == 333


@pytest.mark.asyncio
@pytest.mark.parametrize("affinity_enabled", [True, False], ids=["on", "off"])
async def test_keepalive_off_messages_transport_completes_without_valueerror(
    monkeypatch: pytest.MonkeyPatch, affinity_enabled: bool
) -> None:
    store = _RowStore()
    transport = _Transport()
    policy = _store_policy("opencode", affinity_enabled)
    capture, response = await _chain(
        store, _messages_transport_body(monkeypatch, policy), None
    )
    await _serve(response, transport)
    row = await store.row()

    events = transport.events()
    assert transport.frames() == [_bare(frame) for frame in ANSWER]
    assert events[-1] == "message_stop"
    assert "error" not in events
    assert capture._saw_terminal_event is True
    assert row.status == "success"
    assert row.error_kind is None
    assert row.tokens_in == 222
    assert row.tokens_out == 333


# --------------------------------------------------------------------------
# Per-step scope: visible during the awaited step, restored after it
# --------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("affinity_enabled", [True, False], ids=["on", "off"])
async def test_keepalive_off_affinity_scope_restored_after_every_step_commandcode(
    affinity_enabled: bool,
) -> None:
    policy = _store_policy("commandcode", affinity_enabled)
    seen: list[tuple[str, RequestAffinityPolicy] | None] = []

    async def inner() -> AsyncGenerator[str]:
        for frame in ANSWER:
            seen.append(_ACTIVE_AFFINITY.get())
            yield frame

    stream = _scoped_messages_stream(policy, inner())
    chunks: list[str] = []
    while True:
        try:
            chunk = await anext(stream)
        except StopAsyncIteration:
            break
        # The token was set and reset inside this one step: after ``anext``
        # returns -- including in a different task than the first step -- the
        # slot is back to empty.
        assert _ACTIVE_AFFINITY.get() is None
        chunks.append(chunk)
    assert chunks == ANSWER
    assert _ACTIVE_AFFINITY.get() is None
    # During the awaited step the hook saw the logical request's resolved
    # policy object itself (affinity on or off: the scope is the same).
    assert all(
        entry is not None and entry[0] == "commandcode" and entry[1] is policy
        for entry in seen
    )
    assert len(seen) == len(ANSWER)


@pytest.mark.asyncio
@pytest.mark.parametrize("affinity_enabled", [True, False], ids=["on", "off"])
async def test_keepalive_off_affinity_scope_restored_after_every_step_messages_transport(
    monkeypatch: pytest.MonkeyPatch, affinity_enabled: bool
) -> None:
    policy = _store_policy("opencode", affinity_enabled)
    seen: list[tuple[str, RequestAffinityPolicy] | None] = []
    hook_answers: list[RequestAffinityPolicy] = []

    def stream_response(*args: Any, **kwargs: Any) -> AsyncIterator[str]:
        del args, kwargs

        async def inner() -> AsyncGenerator[str]:
            for frame in ANSWER:
                seen.append(_ACTIVE_AFFINITY.get())
                hook_answers.append(current_request_affinity_policy("opencode"))
                yield frame

        return inner()

    transport = _transport(monkeypatch)
    monkeypatch.setattr(transport._provider, "stream_response", stream_response)
    stream = transport.stream(
        _messages_request(),
        input_tokens=0,
        reasoning=DEFAULT_REASONING_POLICY,
        affinity_policy=policy,
    )
    chunks: list[str] = []
    while True:
        try:
            chunk = await anext(stream)
        except StopAsyncIteration:
            break
        assert _ACTIVE_AFFINITY.get() is None
        chunks.append(chunk)
    assert chunks == ANSWER
    assert _ACTIVE_AFFINITY.get() is None
    assert all(
        entry is not None and entry[0] == "opencode" and entry[1] is policy
        for entry in seen
    )
    assert all(answer is policy for answer in hook_answers)
    assert len(seen) == len(ANSWER)


# --------------------------------------------------------------------------
# Keepalive off: mid-stream disconnect and genuine failure
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_keepalive_off_mid_stream_disconnect_logs_cancelled_not_valueerror() -> (
    None
):
    store = _RowStore()
    closed = asyncio.Event()
    endings: list[str] = []

    async def stalling() -> AsyncGenerator[str]:
        try:
            for frame in ANSWER[:3]:
                yield frame
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            endings.append("cancelled")
            raise
        finally:
            closed.set()

    policy = _store_policy("commandcode", True)
    transport = _Transport(disconnect_after=3)
    _, response = await _chain(store, _scoped_messages_stream(policy, stalling()), None)
    await _serve(response, transport)
    row = await store.row()

    assert transport.events() == [
        "message_start",
        "content_block_start",
        "content_block_delta",
    ]
    assert endings == ["cancelled"]
    assert closed.is_set()
    assert row.status == "cancelled"
    assert row.error_kind is None
    assert row.error_message is None


@pytest.mark.asyncio
@pytest.mark.parametrize("affinity_enabled", [True, False], ids=["on", "off"])
async def test_keepalive_off_mid_stream_provider_failure_reports_the_real_kind(
    affinity_enabled: bool,
) -> None:
    async def fails_mid_stream() -> AsyncGenerator[str]:
        yield ANSWER[0]
        yield ANSWER[1]
        raise _failure()

    store = _RowStore()
    policy = _store_policy("commandcode", affinity_enabled)
    transport = _Transport()
    _, response = await _chain(
        store, _scoped_messages_stream(policy, fails_mid_stream()), None
    )
    await _serve(response, transport)
    row = await store.row()

    assert transport.events() == ["message_start", "content_block_start", "error"]
    error_frame = transport.frames()[-1]
    assert error_frame.startswith("event: error\n")
    assert "every model on the route failed" in error_frame
    assert row.status == "error"
    assert row.error_kind == FailureKind.UNAVAILABLE.value
    assert row.error_message == "every model on the route failed"


# --------------------------------------------------------------------------
# Keepalive on: early disconnect must not raise the cross-task reset
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_keepalive_on_early_disconnect_closes_without_valueerror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import my_claude_code.core.trace as trace_module

    events: list[dict[str, Any]] = []
    monkeypatch.setattr(
        trace_module,
        "trace_event",
        lambda **fields: events.append(fields),
    )
    store = _RowStore()
    policy = _store_policy("commandcode", True)
    transport = _Transport(disconnect_after=1)
    _, response = await _chain(store, _commandcode_body(policy), DEFAULT_KEEPALIVE)
    assert isinstance(response, ManagedStreamingResponse)
    await _serve(response, transport)
    row = await store.row()

    close_failed = [
        entry for entry in events if entry.get("event") == "stream.input.close_failed"
    ]
    assert close_failed == []
    assert not [
        entry
        for entry in events
        if entry.get("close_exc_type") == "ValueError"
        or entry.get("preserved_exc_type") == "ValueError"
    ]
    assert PING not in transport.frames()
    assert row.status == "cancelled"
    assert row.error_kind is None


PING = ANTHROPIC_KEEPALIVE_FRAME


# --------------------------------------------------------------------------
# OpenAI-shaped door fed by the same Messages-surface body
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_keepalive_off_openai_shaped_door_does_not_abort_the_response() -> None:
    store = _RowStore()
    transport = _Transport()
    policy = _store_policy("commandcode", True)
    capture = _capture(store)
    inner = traced_async_stream(
        _commandcode_body(policy),
        stage="egress",
        source="api",
        complete_event="my_claude_code.api.response.stream_completed",
        interrupted_event="my_claude_code.api.response.stream_interrupted",
        extra={"request_id": "req_r01"},
    )
    response = await openai_sse_streaming_response(
        capture.wrap(inner),
        headers={"content-type": "text/event-stream"},
        pre_start_error_response=_pre_start_error,
        keepalive=None,
    )
    # On v8.96.14 the cross-task reset raised out of the streaming task here
    # (``terminal_frame is None`` -> the exception is re-raised), aborting the
    # response after the last upstream frame.
    await _serve(response, transport)
    row = await store.row()

    assert transport.frames() == [_bare(frame) for frame in ANSWER]
    assert row.status == "success"
    assert row.error_kind is None


# --------------------------------------------------------------------------
# A recognized refusal still retries, with the policy scoped on every attempt
# --------------------------------------------------------------------------


class _ToolChoiceRefusal(Exception):
    status_code = 400
    body: ClassVar[dict[str, object]] = {
        "error": {"message": "only `auto` is supported for tool_choice"}
    }


@pytest.mark.asyncio
async def test_keepalive_off_messages_transport_retry_still_scopes_every_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy = _store_policy("opencode", True)
    seen: list[tuple[str, RequestAffinityPolicy] | None] = []
    attempts: list[dict[str, Any]] = []

    def stream_response(
        request: MessagesRequest,
        input_tokens: int = 0,
        *,
        request_id: str | None = None,
        reasoning: Any = None,
        wire_surface: str = "",
        tool_names: Any = None,
    ) -> AsyncIterator[str]:
        del input_tokens, request_id, reasoning, wire_surface, tool_names
        attempts.append({"tool_choice": dict(request.tool_choice or {})})

        async def inner() -> AsyncGenerator[str]:
            seen.append(_ACTIVE_AFFINITY.get())
            if len(attempts) == 1:
                raise _ToolChoiceRefusal()
            for frame in ANSWER:
                seen.append(_ACTIVE_AFFINITY.get())
                yield frame

        return inner()

    transport = _transport(monkeypatch)
    monkeypatch.setattr(transport._provider, "stream_response", stream_response)
    request = _messages_request().model_copy(
        update={"tool_choice": {"type": "tool", "name": "lookup"}}
    )
    stream = transport.stream(
        request,
        input_tokens=0,
        reasoning=DEFAULT_REASONING_POLICY,
        affinity_policy=policy,
    )
    chunks = [chunk async for chunk in stream]

    assert chunks == ANSWER
    assert len(attempts) == 2
    assert attempts[0]["tool_choice"] == {"type": "tool", "name": "lookup"}
    assert attempts[1]["tool_choice"] == {}
    assert all(
        entry is not None and entry[0] == "opencode" and entry[1] is policy
        for entry in seen
    )
    assert _ACTIVE_AFFINITY.get() is None


class _CloseFailingProviderStream:
    """A provider stream whose own close fails after its first event."""

    def __init__(self, frames: list[str]) -> None:
        self._frames = frames
        self._sent = False
        self.close_calls = 0

    def __aiter__(self) -> _CloseFailingProviderStream:
        return self

    async def __anext__(self) -> str:
        if self._sent:
            raise StopAsyncIteration
        self._sent = True
        return self._frames[0]

    async def aclose(self) -> None:
        self.close_calls += 1
        raise RuntimeError("close failed")


@pytest.mark.asyncio
async def test_a_close_failure_of_the_messages_transport_stream_is_traced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR555-C7: R01's close of the Messages inner stream traces a close failure.

    ``close_stream_input`` reports an ordinary close failure as
    ``stream.input.close_failed`` (as the R06 paths do) and leaves the
    GeneratorExit the generator is closing under untouched.
    """

    traced: list[dict[str, Any]] = []
    monkeypatch.setattr(
        trace_module, "trace_event", lambda **fields: traced.append(fields)
    )
    transport = _transport(monkeypatch)
    source = _CloseFailingProviderStream(ANSWER)
    monkeypatch.setattr(
        transport._provider, "stream_response", lambda *_args, **_kwargs: source
    )
    stream: Any = transport.stream(
        _messages_request(),
        input_tokens=0,
        reasoning=DEFAULT_REASONING_POLICY,
    )
    assert await anext(stream) == ANSWER[0]
    await stream.aclose()

    assert source.close_calls == 1
    assert traced == [
        {
            "stage": "lifecycle",
            "event": "stream.input.close_failed",
            "source": "provider",
            "owner": "openai_chat_messages",
            "close_exc_type": "RuntimeError",
            "preserved_exc_type": "GeneratorExit",
        }
    ]
