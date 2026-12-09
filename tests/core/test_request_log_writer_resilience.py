"""The request-log writer can no longer die silently (PR B0, D4/D5).

Until 8.86.1 ``RequestLogStore._writer_loop`` was one unguarded body: its
connection was opened outside any ``try``, its flush caught only
``sqlite3.Error``, and a single unexpected exception ended the daemon thread
for the life of the process. ``enqueue`` then kept accepting records into a
queue nobody drained, and every request row after that point was lost without
a number anywhere (INVESTIGATION-LOOP-BLOCKERS X-1, RACES R6).

What is pinned here, one test per promise:

* a failure in the session (including its first connect) restarts the writer
  and the next batch is written;
* the restart is bounded -- after ``_WRITER_MAX_RESTARTS`` in the window the
  writer parks and never comes back;
* a parked writer reports ``writer_alive`` false and the last error, which is
  what the dashboard's indicator reads;
* a batch that cannot be written is counted, both as a batch and as its rows;
* a record the full queue refuses moves the row counter only;
* the widened ``_flush`` catch keeps the writer alive on a non-SQLite error.
"""

import queue
import threading
import time
from typing import Any

import pytest

from my_claude_code.core import request_log as request_log_module
from my_claude_code.core.request_log import (
    RequestLogStore,
    RequestRecord,
    reset_request_log_writer_health,
)

#: A hang guard only: a healthy writer commits within a second.
_TIMEOUT_SECONDS = 20.0


@pytest.fixture(autouse=True)
def _fresh_writer_health():
    reset_request_log_writer_health()
    yield
    reset_request_log_writer_health()


@pytest.fixture
def store(tmp_path):
    created = RequestLogStore(tmp_path / "requests.db", max_rows=100)
    yield created
    created.close()


def _record(request_id: str, **overrides: Any) -> RequestRecord:
    defaults: dict[str, Any] = {
        "id": request_id,
        "endpoint": "/v1/messages",
        "protocol": "anthropic",
        "requested_model": "claude-sonnet-4-5",
        "provider": "nvidia_nim",
        "resolved_model": "test-model",
        "stream": True,
        "input_text": "hello",
        "output_text": "world",
        "status": "success",
    }
    defaults.update(overrides)
    return RequestRecord(**defaults)


def _wait_for(predicate, *, timeout: float = _TIMEOUT_SECONDS) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def _fail_writer_thread_connects(monkeypatch, *, failures: int | None) -> list[int]:
    """Make the writer thread's ``_connect`` fail, optionally for ever.

    ``_init_db`` calls ``_connect`` on the constructing thread before the
    writer starts, so the injection is keyed on the writer thread's own name --
    the same distinction the code makes when it moves the connection inside the
    guarded body. Returns the call log, so a test can prove the restarts
    stopped.
    """

    original = RequestLogStore._connect
    calls: list[int] = []

    def flaky_connect(self: RequestLogStore):
        if threading.current_thread().name == "mcc-request-log-writer":
            calls.append(1)
            if failures is None or len(calls) <= failures:
                raise RuntimeError("injected connect failure")
        return original(self)

    monkeypatch.setattr(RequestLogStore, "_connect", flaky_connect)
    return calls


def test_a_crashed_writer_restarts_and_the_next_batch_lands(
    tmp_path, monkeypatch
) -> None:
    _fail_writer_thread_connects(monkeypatch, failures=1)
    store = RequestLogStore(tmp_path / "requests.db", max_rows=100)
    try:
        store.enqueue(_record("r1"))
        assert _wait_for(lambda: store.get_request("r1") is not None), (
            "the row queued behind a crashed writer session was never written"
        )
        health = store.writer_health()
        assert health["writer_alive"] is True
        assert health["dropped_batches"] == 0
        assert "injected connect failure" in str(health["last_error"])
    finally:
        store.close()


def test_a_writer_that_keeps_failing_parks_and_says_so(tmp_path, monkeypatch) -> None:
    calls = _fail_writer_thread_connects(monkeypatch, failures=None)
    store = RequestLogStore(tmp_path / "requests.db", max_rows=100)
    try:
        assert _wait_for(lambda: not store._writer.is_alive()), (
            "the writer never parked after repeated failures"
        )
        health = store.writer_health()
        assert health["writer_alive"] is False
        assert "injected connect failure" in str(health["last_error"])
        # One initial attempt plus exactly the allowed restarts, and it stays
        # that way: a bounded policy, not a hot loop.
        assert len(calls) == request_log_module._WRITER_MAX_RESTARTS + 1
        settled = len(calls)
        time.sleep(0.2)
        assert len(calls) == settled
    finally:
        store.close()


def test_a_discarded_batch_is_counted_with_its_rows(tmp_path, monkeypatch) -> None:
    real_flush = RequestLogStore._flush
    failures = {"left": 1}

    def flaky_flush(self, batch, conn) -> None:
        if failures["left"]:
            failures["left"] -= 1
            raise RuntimeError("injected flush failure")
        real_flush(self, batch, conn)

    monkeypatch.setattr(RequestLogStore, "_flush", flaky_flush)
    store = RequestLogStore(tmp_path / "requests.db", max_rows=100)
    try:
        store.enqueue(_record("r1"))
        assert _wait_for(lambda: store.writer_health()["dropped_batches"] == 1), (
            "the discarded batch was never counted"
        )
        health = store.writer_health()
        assert health["dropped_rows"] == 1
        assert "injected flush failure" in str(health["last_error"])
        assert health["last_drop_at"] is not None
        assert health["writer_alive"] is True
    finally:
        store.close()


def test_a_full_queue_counts_the_row_it_refuses(
    store: RequestLogStore, monkeypatch
) -> None:
    def refuse(_item: object) -> None:
        raise queue.Full

    monkeypatch.setattr(store._queue, "put_nowait", refuse)
    store.enqueue(_record("r1"))
    health = store.writer_health()
    assert health["dropped_rows"] == 1
    assert health["dropped_batches"] == 0
    assert "queue" in str(health["last_error"])


def test_a_non_sqlite_flush_error_keeps_the_writer_alive(
    store: RequestLogStore, monkeypatch
) -> None:
    def explode(_record: RequestRecord) -> tuple[Any, ...]:
        raise TypeError("a malformed record")

    monkeypatch.setattr(store, "_record_to_row", explode)
    conn = store._connect()
    try:
        store._flush([_record("bad")], conn)
    finally:
        conn.close()
    health = store.writer_health()
    assert health["dropped_batches"] == 1
    assert health["dropped_rows"] == 1
    assert str(health["last_error"]).startswith("TypeError")
    assert store._writer.is_alive(), "a bad record must not end the writer thread"
