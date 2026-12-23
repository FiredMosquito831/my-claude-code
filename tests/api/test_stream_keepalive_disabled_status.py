"""``STREAM_KEEPALIVE_IDLE_SECONDS=0``: the client-family scope and the row it decides.

F-ST-4 (8.96.2). ``_client_family_scoped`` opens ``client_family_scope``
(``core/client_family.py``) around the provider stream so the surface resolver
sees the inbound client's dialect. A ``ContextVar`` token may only be reset in
the context that set it. With keepalives on, the ``_KeepaliveSource`` pump runs
in the caller's own context object for the whole stream, so set and reset share
one context. With keepalives off (``STREAM_KEEPALIVE_IDLE_SECONDS=0``) the
first frame is prefetched in the handler's task and the rest of the stream is
consumed by the response's streaming task -- a copy of that context -- so a
scope held across the ``yield`` raised ``ValueError: ... was created in a
different Context`` when the stream ended or was cancelled. A normal successful
``/v1/messages`` request was logged ``status=error, error_kind=ValueError`` with
an extra ``event: error`` after ``message_stop``, and a mid-stream client
disconnect was logged ``error`` instead of ``cancelled``.

Pinned here, through the real ``_client_family_scoped`` /
``traced_async_stream`` / ``RequestCapture`` / ``anthropic_sse_streaming_response``
/ ``ManagedStreamingResponse`` over a fake uvicorn-like ASGI transport
(``spec_version`` 2.3: the streaming response runs in its own task, and
``receive`` parks until the client hangs up):

* keepalive off + success -> ``status=success``, the exact frame sequence, no
  error event after ``message_stop``;
* keepalive off + mid-stream client disconnect -> ``status=cancelled``;
* keepalive off + a genuine upstream failure -> still ``status=error`` with
  the genuine kind and message, never the ``ValueError`` -- mid-stream and
  before the first frame;
* the client family is visible to every step of the body -- the handler's
  prefetched step and every later step in the streaming task -- and the slot
  is restored after each step;
* keepalive on is unchanged: the same event sequence as off once pings are
  stripped, the same row, and a ping due while the upstream is parked on an
  ``Event`` leaves the legitimate read running until that event is set.
"""

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi.responses import JSONResponse, Response
from starlette.types import Message, Scope

from my_claude_code.api.request_capture import RequestCapture
from my_claude_code.api.response_streams import (
    ANTHROPIC_KEEPALIVE_FRAME,
    ManagedStreamingResponse,
    StreamKeepalive,
    anthropic_sse_streaming_response,
    terminal_execution_error_response,
)
from my_claude_code.application.execution import _client_family_scoped
from my_claude_code.core.anthropic import anthropic_failure_payload
from my_claude_code.core.client_family import ClientFamily, current_client_family
from my_claude_code.core.failures import ExecutionFailure, FailureKind
from my_claude_code.core.request_log import RequestLogStore
from my_claude_code.core.trace import traced_async_stream

#: The shipped policy shape: long enough that a fast scripted stream never sees
#: a ping, so the counts below are the model's own.
DEFAULT_KEEPALIVE = StreamKeepalive(
    idle_seconds=30.0, interval_seconds=20.0, max_seconds=300.0
)
#: Short enough to make a heartbeat due while a scripted upstream is parked.
FAST_KEEPALIVE = StreamKeepalive(
    idle_seconds=0.05, interval_seconds=0.05, max_seconds=0
)

PING = ANTHROPIC_KEEPALIVE_FRAME


def _bare(frame: str) -> str:
    """A frame as ``_Transport.frames`` splits it: without the blank line."""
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


async def _scripted(
    frames: list[str], pauses: dict[int, float] | None = None
) -> AsyncGenerator[str]:
    """Yield ``frames``, sleeping ``pauses[i]`` before frame ``i``."""
    for index, frame in enumerate(frames):
        pause = (pauses or {}).get(index, 0.0)
        if pause:
            await asyncio.sleep(pause)
        yield frame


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
    """ASGI transport with uvicorn's 2.3 semantics for a streaming client.

    ``send`` collects the body bytes. ``receive`` parks until the client hangs
    up; when ``disconnect_after`` body chunks have been sent it reports
    ``http.disconnect`` once, which makes Starlette cancel the streaming task.
    """

    def __init__(self, *, disconnect_after: int | None = None) -> None:
        self._disconnect = asyncio.Event()
        self._disconnect_after = disconnect_after
        self._body_messages = 0
        self._body = bytearray()

    async def receive(self) -> Message:
        await self._disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(self, message: Message) -> None:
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
        """The SSE frames sent to the client, each with its event line."""
        text = bytes(self._body).decode("utf-8", errors="replace")
        return [frame for frame in text.split("\n\n") if frame]

    def events(self) -> list[str]:
        return [
            frame.split("\n", 1)[0].removeprefix("event: ")
            for frame in self.frames()
            if frame.startswith("event: ")
        ]


def _capture(store: RequestLogStore) -> RequestCapture:
    return RequestCapture(
        store,
        request_id="req_keepalive_off",
        endpoint="/v1/messages",
        protocol="anthropic",
        stream=True,
        requested_model="claude-sonnet-4-5",
        input_text="hello",
        params={"max_tokens": 100},
        cost_enabled=False,
    )


async def _chain(
    store: RequestLogStore,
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
        extra={"request_id": "req_keepalive_off"},
    )
    response = await anthropic_sse_streaming_response(
        capture.wrap(inner),
        pre_start_error_response=_pre_start_error,
        request_id="req_keepalive_off",
        keepalive=keepalive,
        response_model="claude-sonnet-4-5",
    )
    return capture, response


async def _serve(response: Response, transport: _Transport) -> None:
    await response(_http_scope(), transport.receive, transport.send)


async def _row(store: RequestLogStore) -> dict[str, Any]:
    """Wait for the single request row (finalize runs off the loop)."""
    for _ in range(200):
        rows, total = store.list_requests()
        if total:
            assert total == 1
            return rows[0]
        await asyncio.sleep(0.02)
    raise AssertionError("the request row was never written")


def _open_store(tmp_path: Path, name: str) -> RequestLogStore:
    return RequestLogStore(tmp_path / name)


# --------------------------------------------------------------------------
# Keepalive off: the three outcomes the old cross-task reset misclassified
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_keepalive_off_success_logs_success_and_no_error_after_message_stop(
    tmp_path: Path,
) -> None:
    store = _open_store(tmp_path, "requests-off.db")
    transport = _Transport()
    try:
        capture, response = await _chain(store, _scripted(ANSWER), None)
        await _serve(response, transport)
        row = await _row(store)
    finally:
        store.close()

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
    assert events.count("message_stop") == 1
    assert "error" not in events[events.index("message_stop") + 1 :]
    assert capture._saw_terminal_event is True
    assert row["status"] == "success"
    assert row["error_kind"] is None
    assert row["error_message"] is None
    assert row["tokens_in"] == 222
    assert row["tokens_out"] == 333
    assert row["output_chars"] == len("Hello world")


@pytest.mark.asyncio
async def test_keepalive_off_mid_stream_disconnect_logs_cancelled(
    tmp_path: Path,
) -> None:
    store = _open_store(tmp_path, "requests-off-disconnect.db")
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

    transport = _Transport(disconnect_after=3)
    try:
        _, response = await _chain(store, stalling(), None)
        await _serve(response, transport)
        row = await _row(store)
    finally:
        store.close()

    assert transport.events() == [
        "message_start",
        "content_block_start",
        "content_block_delta",
    ]
    assert endings == ["cancelled"]
    assert closed.is_set()
    assert row["status"] == "cancelled"
    assert row["error_kind"] is None
    assert row["error_message"] is None
    assert row["tokens_in"] == 4
    assert row["tokens_out"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("keepalive", [None, DEFAULT_KEEPALIVE], ids=["off", "on"])
async def test_a_genuine_mid_stream_failure_is_still_logged_as_error(
    tmp_path, keepalive: StreamKeepalive | None
) -> None:
    """The failure reaches the row and the client; the ValueError never did."""
    store = _open_store(tmp_path, f"requests-error-{keepalive is not None}.db")

    async def fails_mid_stream() -> AsyncGenerator[str]:
        yield ANSWER[0]
        yield ANSWER[1]
        raise _failure()

    transport = _Transport()
    try:
        _, response = await _chain(store, fails_mid_stream(), keepalive)
        await _serve(response, transport)
        row = await _row(store)
    finally:
        store.close()

    assert transport.events() == [
        "message_start",
        "content_block_start",
        "error",
    ]
    error_frame = transport.frames()[-1]
    assert error_frame.startswith("event: error\n")
    assert "every model on the route failed" in error_frame
    assert row["status"] == "error"
    assert row["error_kind"] == FailureKind.UNAVAILABLE.value
    assert row["error_message"] == "every model on the route failed"


@pytest.mark.asyncio
async def test_keepalive_off_failure_before_the_first_frame_is_still_error(
    tmp_path,
) -> None:
    store = _open_store(tmp_path, "requests-pre-start-error.db")

    async def fails_first() -> AsyncGenerator[str]:
        raise _failure()
        yield "unreachable"

    transport = _Transport()
    try:
        _, response = await _chain(store, fails_first(), None)
        assert isinstance(response, JSONResponse)
        await _serve(response, transport)
        row = await _row(store)
    finally:
        store.close()

    assert response.status_code == 503
    assert row["status"] == "error"
    assert row["error_kind"] == FailureKind.UNAVAILABLE.value
    assert row["error_message"] == "every model on the route failed"


# --------------------------------------------------------------------------
# ContextVar semantics: set around every step, restored after
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_keepalive_off_client_family_is_visible_to_every_step_and_restored(
    tmp_path,
) -> None:
    """First step in the handler, the rest in the streaming task: all see it."""
    store = _open_store(tmp_path, "requests-family.db")
    seen: list[ClientFamily] = []

    async def observing() -> AsyncGenerator[str]:
        for frame in ANSWER:
            seen.append(current_client_family())
            yield frame

    transport = _Transport()
    try:
        _, response = await _chain(store, observing(), None)
        assert current_client_family() is ClientFamily.UNKNOWN
        await _serve(response, transport)
        await _row(store)
    finally:
        store.close()

    assert transport.frames() == [_bare(frame) for frame in ANSWER]
    assert seen == [ClientFamily.ANTHROPIC] * len(ANSWER)
    assert current_client_family() is ClientFamily.UNKNOWN


# --------------------------------------------------------------------------
# Keepalive on: unchanged bytes, row, heartbeat and parked upstream reads
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_keepalive_on_and_off_differ_only_by_pings(tmp_path) -> None:
    """Same scripted upstream: same frames and row, only the pings added."""
    pauses = {0: 0.15, 3: 0.15}
    store_off = _open_store(tmp_path, "requests-diff-off.db")
    store_on = _open_store(tmp_path, "requests-diff-on.db")
    try:
        _, response_off = await _chain(store_off, _scripted(ANSWER, pauses), None)
        transport_off = _Transport()
        await _serve(response_off, transport_off)
        row_off = await _row(store_off)

        _, response_on = await _chain(
            store_on, _scripted(ANSWER, pauses), FAST_KEEPALIVE
        )
        transport_on = _Transport()
        await _serve(response_on, transport_on)
        row_on = await _row(store_on)
    finally:
        store_off.close()
        store_on.close()

    frames_off = transport_off.frames()
    frames_on = transport_on.frames()
    ping = _bare(PING)
    pings = [frame for frame in frames_on if frame == ping]
    assert frames_off == [_bare(frame) for frame in ANSWER]
    assert ping not in frames_off
    assert pings, "the parked upstream must have produced keepalive pings"
    assert [frame for frame in frames_on if frame != ping] == frames_off
    assert row_off["status"] == row_on["status"] == "success"
    assert row_off["error_kind"] is None and row_on["error_kind"] is None
    for field in ("tokens_in", "tokens_out", "output_chars", "cache_read_tokens"):
        assert row_off[field] == row_on[field], field


@pytest.mark.asyncio
async def test_keepalive_on_heartbeat_leaves_the_parked_upstream_read_running(
    tmp_path,
) -> None:
    """A ping is due while the model is silent; the read is not cancelled."""
    store = _open_store(tmp_path, "requests-heartbeat.db")
    release = asyncio.Event()
    reads: list[str] = []
    cancelled: list[str] = []
    closed: list[int] = []

    async def slow_upstream() -> AsyncGenerator[str]:
        try:
            yield ANSWER[0]
            reads.append("parked")
            await release.wait()
            reads.append("released")
            for frame in ANSWER[1:]:
                yield frame
        except asyncio.CancelledError:
            cancelled.append("read")
            raise
        finally:
            closed.append(1)

    try:
        _, response = await _chain(store, slow_upstream(), FAST_KEEPALIVE)
        assert isinstance(response, ManagedStreamingResponse)
        iterator = aiter(response.body_iterator)
        assert await anext(iterator) == ANSWER[0]

        ping = await asyncio.wait_for(anext(iterator), timeout=5.0)
        assert ping == PING
        assert not release.is_set()
        assert reads == ["parked"], "the upstream read was cancelled for the ping"
        assert cancelled == []

        release.set()
        rest = [chunk async for chunk in iterator]
        row = await _row(store)
        await response.aclose()
    finally:
        store.close()

    content = [chunk for chunk in rest if chunk != PING]
    assert content == ANSWER[1:]
    assert closed == [1]
    assert cancelled == []
    assert row["status"] == "success"
    assert row["tokens_out"] == 333
    assert row["ttft_ms"] is not None
