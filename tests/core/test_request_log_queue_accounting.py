"""F-MEM-4: the request-log queue's record bounds and byte accounting.

Before this, ``input_text`` and ``output_text`` were capped at enqueue while
``thinking_text`` (the same documented text cap was only applied at flush
time) and ``tool_calls`` (no persisted cap) sat in the 10,000-record queue at
full size, plus the held ``tools`` tuple, with nothing reporting how large the
queue was. Now thinking_text takes the same documented cap at enqueue -- the
flush already capped it identically, so the persisted row is unchanged --
tool_calls and every other field stay whole (no silent truncation), and the
queue reports its bytes, peak and largest record through writer_health.
"""

import dataclasses
import json
import sqlite3
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest

from my_claude_code.core.request_log import (
    RequestLogStore,
    RequestRecord,
    record_retained_bytes,
    request_log_writer_health,
    reset_request_log_writer_health,
)


def _record(record_id: str, **fields: Any) -> RequestRecord:
    return RequestRecord(
        id=record_id, endpoint="/v1/messages", protocol="anthropic", **fields
    )


def _wait_for(predicate: Callable[[], bool], timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_enqueue_caps_thinking_text_exactly_as_the_flush_does(tmp_path) -> None:
    store = RequestLogStore(
        tmp_path / "requests.db",
        text_max_chars=64,
        compress_bodies=False,
        search_index=False,
    )
    long_thinking = "think-" * 100
    tool_calls = [{"name": "read", "arguments": "a" * 5000}]
    record = _record(
        "req-thinking",
        thinking_text=long_thinking,
        tool_calls=tool_calls,
        tool_call_count=1,
    )
    uncapped = dataclasses.replace(record)
    store.enqueue(record)
    # The queue copy is bounded at enqueue...
    assert record.thinking_text == long_thinking[:64]
    assert uncapped.thinking_text == long_thinking
    # ...and the packed bodies are byte-identical either way: what gets
    # persisted is exactly the documented text cap the flush already applied.
    assert store._pack_record(record) == store._pack_record(uncapped)
    assert store.writer_health()["queue"]["largest_record_bytes"] >= 5000
    assert _wait_for(lambda: store.writer_health()["queue"]["records"] == 0)
    store.close()
    connection = sqlite3.connect(tmp_path / "requests.db")
    connection.row_factory = sqlite3.Row
    try:
        row = connection.execute(
            "SELECT thinking_text, tool_calls FROM requests WHERE id = ?",
            ("req-thinking",),
        ).fetchone()
    finally:
        connection.close()
    assert row is not None
    assert row["thinking_text"] == long_thinking[:64]
    # tool_calls has no persisted cap and is NOT truncated or capped here.
    assert json.loads(row["tool_calls"]) == tool_calls


def test_record_retained_bytes_counts_the_heavy_fields() -> None:
    light = _record("light")
    heavy = _record(
        "heavy",
        input_text="i" * 1000,
        output_text="o" * 1000,
        thinking_text="t" * 2000,
        tool_calls=[{"name": "tool", "arguments": "a" * 5000}],
        tools=({"name": "tool", "input_schema": {"type": "object"}},),
    )
    assert record_retained_bytes(light) < 1000
    assert record_retained_bytes(heavy) >= 9000
    assert record_retained_bytes(heavy) >= 1000 + 1000 + 2000 + 5000


def test_queue_accounting_reports_enqueued_bytes_and_drops_on_dequeue(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    release = threading.Event()

    def stalled_writer(self: RequestLogStore) -> None:
        del self
        release.wait(timeout=10.0)

    monkeypatch.setattr(RequestLogStore, "_writer_loop", stalled_writer)
    reset_request_log_writer_health()
    store = RequestLogStore(
        tmp_path / "requests.db", queue_max_size=2, search_index=False
    )
    try:
        first = _record("first", tool_calls=[{"name": "t", "arguments": "a" * 4000}])
        store.enqueue(first)
        queue = store.writer_health()["queue"]
        first_size = record_retained_bytes(first)
        assert queue["records"] == 1
        assert queue["bytes"] == first_size
        assert queue["peak_bytes"] == first_size
        assert queue["largest_record_bytes"] == first_size
        second = _record("second", tool_calls=[{"name": "t", "arguments": "b" * 40000}])
        store.enqueue(second)
        queue = store.writer_health()["queue"]
        assert queue["records"] == 2
        assert queue["bytes"] == first_size + record_retained_bytes(second)
        assert queue["peak_bytes"] == queue["bytes"]
        assert queue["largest_record_bytes"] == record_retained_bytes(second)
        # The queue is full: the next record is counted as dropped (existing
        # behaviour) and is not added to the accounted bytes.
        store.enqueue(_record("third", output_text="x" * 100))
        assert store.writer_health()["queue"] == queue
        assert request_log_writer_health()["dropped_rows"] == 1
        # The writer's dequeue frees the accounting (what it holds is counted
        # in the batch, not as waiting in the queue).
        store._note_dequeued(first)
        after = store.writer_health()["queue"]
        assert after["records"] == 1
        assert after["bytes"] == record_retained_bytes(second)
        assert after["peak_bytes"] == queue["peak_bytes"]
    finally:
        release.set()
        store.close()
