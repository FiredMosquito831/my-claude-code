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


# ------------------------------- R17: the ledger entry and the enqueue are one step


def _seam_dequeue_inside_put(store: RequestLogStore, *, record_id: str) -> None:
    """Make the queue's put_nowait account a dequeue before it returns.

    The deterministic scheduler order the race needs: the writer has taken the
    record and run ``_note_dequeued`` before the producer's next bytecode. The
    wrapper runs on the producer's own thread, which is why the ledger lock is
    reentrant (R17).
    """

    real_put = store._queue.put_nowait

    def put_and_dequeue(item: Any) -> None:
        real_put(item)
        if getattr(item, "id", None) == record_id:
            store._note_dequeued(item)

    store._queue.__dict__["put_nowait"] = put_and_dequeue


def _stalled_writer(store: RequestLogStore) -> None:  # pragma: no cover - helper
    del store


def _fresh_record_with_id(wanted: int) -> RequestRecord:
    """A fresh record whose ``id()`` is ``wanted`` (the released block reused)."""

    for _ in range(50_000):
        candidate = _record("reused-id")
        if id(candidate) == wanted:
            return candidate
        del candidate
    raise AssertionError("could not reuse the released record's id")


def test_a_writer_that_dequeues_before_the_producer_commits_leaves_no_phantom_entry(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setattr(RequestLogStore, "_writer_loop", lambda self: None)
    reset_request_log_writer_health()
    store = RequestLogStore(tmp_path / "requests.db", search_index=False)
    try:
        record = _record("raced", output_text="x" * 200)
        _seam_dequeue_inside_put(store, record_id="raced")
        store.enqueue(record)
        queue = store.writer_health()["queue"]
        assert queue["records"] == 0
        assert queue["bytes"] == 0
        assert store._queued_sizes == {}
        assert store._queued_records == 0
        assert store._queued_bytes == 0
        assert request_log_writer_health()["dropped_rows"] == 0
        # A second accounting note for the same record finds nothing to undo.
        store._note_dequeued(record)
        assert store.writer_health()["queue"]["records"] == 0
    finally:
        store.close()


def test_a_full_queue_still_counts_the_drop_and_leaves_no_entry(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setattr(RequestLogStore, "_writer_loop", lambda self: None)
    reset_request_log_writer_health()
    store = RequestLogStore(
        tmp_path / "requests.db", queue_max_size=1, search_index=False
    )
    try:
        first = _record("first", tool_calls=[{"name": "t", "arguments": "a" * 4000}])
        store.enqueue(first)
        before = store.writer_health()["queue"]
        dropped = _record(
            "dropped", tool_calls=[{"name": "t", "arguments": "b" * 90000}]
        )
        store.enqueue(dropped)
        after = store.writer_health()["queue"]
        assert after == before
        assert id(dropped) not in store._queued_sizes
        assert len(store._queued_sizes) == 1
        assert request_log_writer_health()["dropped_rows"] == 1
    finally:
        store.close()


def test_a_real_producer_and_writer_keep_the_ledger_in_step(tmp_path) -> None:
    reset_request_log_writer_health()
    total = 3_000
    store = RequestLogStore(
        tmp_path / "requests.db",
        queue_max_size=10_000,
        compress_bodies=False,
        search_index=False,
    )
    try:
        for index in range(total):
            store.enqueue(_record(f"r{index:05d}", tokens_in=1, tokens_out=1))
        assert _wait_for(
            lambda: (
                store.writer_health()["queue"]["records"] == 0
                and store._queued_sizes == {}
            ),
            timeout=60.0,
        )
        queue = store.writer_health()["queue"]
        assert queue["records"] == 0
        assert queue["bytes"] == 0
        assert queue["peak_bytes"] > 0
        assert len(store._queued_sizes) == 0
        assert request_log_writer_health()["dropped_rows"] == 0
    finally:
        store.close()
    connection = sqlite3.connect(tmp_path / "requests.db")
    try:
        rows = connection.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
    finally:
        connection.close()
    assert rows == total


def test_an_id_reused_after_a_dequeue_does_not_corrupt_the_counters(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setattr(RequestLogStore, "_writer_loop", lambda self: None)
    reset_request_log_writer_health()
    store = RequestLogStore(tmp_path / "requests.db", search_index=False)
    try:
        first = _record("first-id", output_text="a" * 120)
        _seam_dequeue_inside_put(store, record_id="first-id")
        store.enqueue(first)
        # The seam's queue still holds the object; release it too, then
        # allocate until the interpreter hands the same id to a new record: a
        # phantom entry left behind would now sit under a live record's id.
        wanted = id(first)
        store._queue.get_nowait()
        del first
        candidate = _fresh_record_with_id(wanted)
        _seam_dequeue_inside_put(store, record_id="reused-id")
        store.enqueue(candidate)
        assert store.writer_health()["queue"]["records"] == 0
        assert store.writer_health()["queue"]["bytes"] == 0
        assert store._queued_sizes == {}
        assert store._queued_records == 0
        assert store._queued_bytes == 0
    finally:
        store.close()


def test_shutdown_drain_and_stop_sentinel_leave_the_ledger_zero(tmp_path) -> None:
    reset_request_log_writer_health()
    total = 40
    store = RequestLogStore(
        tmp_path / "requests.db",
        queue_max_size=1_000,
        compress_bodies=False,
        search_index=False,
    )
    for index in range(total):
        store.enqueue(_record(f"drain-{index:02d}"))
    store.touch_session_soon()
    store.close(timeout=30.0)
    queue = store.writer_health()["queue"]
    assert queue["records"] == 0
    assert queue["bytes"] == 0
    assert store._queued_sizes == {}
    assert store._queued_records == 0
    assert store._queued_bytes == 0
    connection = sqlite3.connect(tmp_path / "requests.db")
    try:
        rows = connection.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
    finally:
        connection.close()
    assert rows == total


def test_retune_queue_bound_does_not_break_accounting(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setattr(RequestLogStore, "_writer_loop", lambda self: None)
    reset_request_log_writer_health()
    store = RequestLogStore(
        tmp_path / "requests.db", queue_max_size=2, search_index=False
    )
    try:
        first = _record("first", output_text="a" * 100)
        second = _record("second", output_text="b" * 200)
        store.enqueue(first)
        store.enqueue(second)
        accounted = store.writer_health()["queue"]
        assert accounted["records"] == 2
        assert accounted["bytes"] == (
            record_retained_bytes(first) + record_retained_bytes(second)
        )
        # Growing the bound keeps what is already queued accounted.
        store.retune(
            max_rows=10_000,
            text_max_chars=64,
            compression_level=3,
            queue_max_size=3,
            compress_bodies=False,
        )
        third = _record("third", output_text="c" * 300)
        store.enqueue(third)
        grown = store.writer_health()["queue"]
        assert grown["records"] == 3
        assert grown["bytes"] == accounted["bytes"] + record_retained_bytes(third)
        # Shrinking it below what is queued leaves the queued items accounted
        # and the next record is a counted drop.
        store.retune(
            max_rows=10_000,
            text_max_chars=64,
            compression_level=3,
            queue_max_size=1,
            compress_bodies=False,
        )
        assert store.writer_health()["queue"] == grown
        store.enqueue(_record("overflow"))
        assert store.writer_health()["queue"] == grown
        assert request_log_writer_health()["dropped_rows"] == 1
        assert len(store._queued_sizes) == 3
    finally:
        store.close()
