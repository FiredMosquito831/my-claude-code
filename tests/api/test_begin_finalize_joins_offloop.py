"""R7f: the finalize joins/hash/tool-argument parse run on the finalize worker.

``_begin_finalize`` used to join ``_output_parts`` (and SHA-256 it when bodies
are not captured), join ``_thinking_parts`` and run ``_collected_tool_calls``
(join + ``json.loads`` of every tool's arguments) on the event loop before the
worker hop. Those now run in ``_apply_stream_output_fields`` inside
``_compute_finalize_fields`` on the finalize pool; the stored row is unchanged.
"""

import asyncio
import hashlib
import json
import threading
import time
from collections.abc import AsyncIterator
from dataclasses import fields
from typing import Any

import pytest

from my_claude_code.api import request_capture as capture_module
from my_claude_code.api.request_capture import RequestCapture
from my_claude_code.core.anthropic.models import MessagesRequest
from my_claude_code.core.request_log import RequestLogStore, RequestRecord

_PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmM"
    "IQAAAABJRU5ErkJggg=="
)


@pytest.fixture
def store(tmp_path) -> Any:
    store = RequestLogStore(tmp_path / "requests.db")
    yield store
    store.close()


def _request() -> MessagesRequest:
    return MessagesRequest.model_validate(
        {
            "model": "claude-sonnet-4-5",
            "max_tokens": 100,
            "messages": [{"role": "user", "content": "what is in this picture"}],
        }
    )


def _capture(store: RequestLogStore, *, capture_bodies: bool = True) -> RequestCapture:
    request = _request()
    capture = RequestCapture(
        store,
        request_id="req_joins",
        endpoint="/v1/messages",
        protocol="anthropic",
        stream=True,
        requested_model="claude-sonnet-4-5",
        input_text="what is in this picture",
        params={"max_tokens": 100},
        capture_bodies=capture_bodies,
        request=request,
    )
    capture._record.provider = "nvidia_nim"
    capture._record.resolved_model = "acme-1"
    # A streamed answer: prose chunks, thinking chunks and one tool call split
    # across argument deltas, plus one call with invalid JSON.
    capture._output_parts = ["hello ", "world ", "x" * 20000]
    capture._output_chars = sum(len(part) for part in capture._output_parts)
    capture._thinking_parts = ["think ", "harder"]
    capture._thinking_chars = sum(len(part) for part in capture._thinking_parts)
    capture._tool_blocks = {
        0: {"name": "lookup", "parts": ["{", '"q": ', '"value"', "}"]},
        1: {"name": "broken", "parts": ["{", '"q":']},
    }
    return capture


def _enqueued(store: RequestLogStore, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    rows: list[Any] = []
    monkeypatch.setattr(store, "enqueue", rows.append)
    return rows


def _comparable(record: RequestRecord) -> dict[str, Any]:
    skip = {"ts_epoch", "duration_ms"}
    return {
        field.name: getattr(record, field.name)
        for field in fields(record)
        if field.name not in skip
    }


def test_begin_finalize_does_not_join_hash_or_parse(
    store: RequestLogStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The on-loop choke point leaves every join/hash/parse to the worker."""

    def refuse_sha(_text: str) -> str:
        raise AssertionError("_sha256 ran on the loop in _begin_finalize")

    def refuse_tools(self: RequestCapture) -> list[dict[str, Any]]:
        raise AssertionError("_collected_tool_calls ran on the loop in _begin_finalize")

    # Built before the refusal is installed: the constructor hashes the
    # inbound input text once when bodies are not captured.
    captures = [_capture(store, capture_bodies=cb) for cb in (True, False)]
    monkeypatch.setattr(capture_module, "_sha256", refuse_sha)
    monkeypatch.setattr(RequestCapture, "_collected_tool_calls", refuse_tools)
    for capture in captures:
        record = capture._begin_finalize("success")
        assert record is not None
        assert record.output_text is None
        assert record.output_sha256 is None
        assert record.thinking_text is None
        assert record.tool_calls is None
        assert record.tool_call_count is None
        assert record.output_chars is None  # not filled until the worker joins


@pytest.mark.asyncio
async def test_the_off_loop_row_is_identical_to_the_sync_row(
    store: RequestLogStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = _enqueued(store, monkeypatch)
    for capture_bodies in (True, False):
        on_loop = _capture(store, capture_bodies=capture_bodies)
        on_loop._finalize("success")
        off_loop = _capture(store, capture_bodies=capture_bodies)
        await off_loop._finalize_off_loop("success")
    # Two pairs: rows 0/1 (bodies on), 2/3 (bodies off).
    assert len(rows) == 4
    assert _comparable(rows[0]) == _comparable(rows[1])
    assert _comparable(rows[2]) == _comparable(rows[3])
    bodies_on = rows[1]
    assert bodies_on.output_text == "".join(["hello ", "world ", "x" * 20000])
    assert bodies_on.output_chars == len(bodies_on.output_text)
    assert bodies_on.output_sha256 is None
    assert bodies_on.thinking_text == "think harder"
    assert bodies_on.tool_call_count == 2
    assert bodies_on.tool_calls == [
        {"name": "lookup", "input": {"q": "value"}},
        {"name": "broken", "input_partial": '{"q":'},
    ]
    bodies_off = rows[3]
    output_text = "".join(["hello ", "world ", "x" * 20000])
    assert bodies_off.output_text is None
    assert bodies_off.output_sha256 == hashlib.sha256(output_text.encode()).hexdigest()
    assert bodies_off.output_chars == len(output_text)
    assert bodies_off.tool_call_count == 2
    assert bodies_off.tool_calls is None
    assert bodies_off.thinking_text is None


def _ticker_during(work_started: threading.Event, work_done: list[bool]) -> Any:
    async def ticker() -> int:
        ticks = 0
        while not work_done[0]:
            await asyncio.sleep(0.01)
            if work_started.is_set() and not work_done[0]:
                ticks += 1
        return ticks

    return ticker()


@pytest.mark.asyncio
async def test_the_sha_and_the_tool_parse_run_on_the_worker(
    store: RequestLogStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    _enqueued(store, monkeypatch)
    # 1) Hash of the output (capture_bodies False) is on the worker.
    sha_started = threading.Event()
    real_sha = capture_module._sha256

    def slow_sha(text: str) -> str:
        sha_started.set()
        time.sleep(0.3)
        return real_sha(text)

    monkeypatch.setattr(capture_module, "_sha256", slow_sha)
    done = [False]
    beat = asyncio.create_task(_ticker_during(sha_started, done))
    try:
        await asyncio.wait_for(
            _capture(store, capture_bodies=False)._finalize_off_loop("success"),
            timeout=30.0,
        )
    finally:
        done[0] = True
    ticks_during_sha = await asyncio.wait_for(beat, timeout=5.0)
    assert ticks_during_sha >= 2

    # 2) The tool-argument join+parse is on the worker.
    tools_started = threading.Event()
    tools_done = [False]
    real_tools = RequestCapture._collected_tool_calls

    def slow_tools(self: RequestCapture) -> list[dict[str, Any]]:
        tools_started.set()
        time.sleep(0.3)
        return real_tools(self)

    monkeypatch.setattr(RequestCapture, "_collected_tool_calls", slow_tools)
    beat2 = asyncio.create_task(_ticker_during(tools_started, tools_done))
    try:
        await asyncio.wait_for(
            _capture(store, capture_bodies=True)._finalize_off_loop("success"),
            timeout=30.0,
        )
    finally:
        tools_done[0] = True
    ticks_during_tools = await asyncio.wait_for(beat2, timeout=5.0)
    assert ticks_during_tools >= 2


@pytest.mark.asyncio
async def test_a_cancelled_stream_still_commits_the_same_joined_row(
    store: RequestLogStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hang-up path commits the record the worker filled (same row)."""

    rows = _enqueued(store, monkeypatch)
    started = threading.Event()
    release = threading.Event()
    real_compute = RequestCapture._compute_finalize_fields

    def gated(self: RequestCapture, record: RequestRecord) -> None:
        started.set()
        release.wait(timeout=5.0)
        real_compute(self, record)

    monkeypatch.setattr(RequestCapture, "_compute_finalize_fields", gated)

    async def body() -> AsyncIterator[str]:
        yield "data: {}\n\n"

    capture = _capture(store, capture_bodies=True)
    task = asyncio.create_task(capture._finalize_off_loop("success"))
    await asyncio.to_thread(started.wait, 5.0)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    for _ in range(200):
        if rows:
            break
        await asyncio.sleep(0.01)
    assert len(rows) == 1
    assert rows[0].output_text == "".join(["hello ", "world ", "x" * 20000])
    assert rows[0].tool_call_count == 2
    assert json.loads(json.dumps(rows[0].tool_calls)) == [
        {"name": "lookup", "input": {"q": "value"}},
        {"name": "broken", "input_partial": '{"q":'},
    ]
