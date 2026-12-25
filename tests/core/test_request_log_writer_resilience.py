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
* the widened ``_flush`` catch keeps the writer alive on a non-SQLite error;
* a flush refused by SQLite's busy timeout -- another connection holds the
  write lock -- keeps its batch and retries until the lock is released, so a
  long holder loses nothing (F-DB-5);
* only ``SQLITE_BUSY`` / ``SQLITE_LOCKED`` are retried; every other SQLite
  error is still a dropped batch, counted exactly as before;
* at shutdown the retry stops at ``close()``'s drain deadline and counts what
  it could not write, so close stays inside its budget.
"""

import queue
import sqlite3
import threading
import time
from typing import Any

import pytest

from my_claude_code.core import request_log as request_log_module
from my_claude_code.core.request_log import (
    RequestLogStore,
    RequestRecord,
    request_log_writer_health,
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


def _writer_ready(db_path) -> bool:
    """The writer session exists and no clean-shutdown claim is pending."""

    try:
        conn = sqlite3.connect(db_path, timeout=2)
        try:
            claim = conn.execute(
                "SELECT 1 FROM request_log_meta WHERE key = 'clean_shutdown_v1'"
            ).fetchone()
            sessions = conn.execute("SELECT COUNT(*) FROM server_sessions").fetchone()[
                0
            ]
        finally:
            conn.close()
    except sqlite3.Error:
        return False
    return claim is None and int(sessions) > 0


def _shrink_writer_busy_timeout(monkeypatch, *, ms: int = 100) -> None:
    """Make only the writer thread's connection give up on a lock quickly.

    The shipped connection waits 10 s for SQLite's busy handler (``_connect``);
    a test that holds a lock for a second would otherwise pay that 10 s on the
    first attempt. Everything else about ``_connect`` stays the real one.
    """

    original = RequestLogStore._connect

    def connect(self: RequestLogStore):
        conn = original(self)
        if threading.current_thread().name == "mcc-request-log-writer":
            conn.execute(f"PRAGMA busy_timeout={int(ms)}")
        return conn

    monkeypatch.setattr(RequestLogStore, "_connect", connect)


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


def test_a_busy_flush_keeps_its_rows_until_the_write_lock_is_released(
    tmp_path, monkeypatch
) -> None:
    """F-DB-5: the busy timeout is not a failed write.

    Another connection holding SQLite's write lock made ``_flush`` give up at
    its 10 s busy timeout and drop the whole batch (reproduced: 50 rows lost).
    The batch now stays in the writer's hands and commits once the lock is
    released, with nothing counted as dropped.
    """

    _shrink_writer_busy_timeout(monkeypatch)
    monkeypatch.setattr(request_log_module, "_WRITER_BUSY_RETRY_START_SECONDS", 0.05)
    monkeypatch.setattr(request_log_module, "_WRITER_BUSY_RETRY_MAX_SECONDS", 0.1)
    db_path = tmp_path / "requests.db"
    store = RequestLogStore(db_path, max_rows=100)
    holder = None
    try:
        assert _wait_for(lambda: _writer_ready(db_path))
        holder = sqlite3.connect(db_path, timeout=10, isolation_level=None)
        holder.execute("BEGIN IMMEDIATE")
        store.enqueue(_record("r1"))
        assert _wait_for(
            lambda: "locked" in str(store.writer_health()["last_error"]), timeout=10.0
        ), "the writer never met the held write lock"
        health = store.writer_health()
        assert health["dropped_batches"] == 0
        assert health["dropped_rows"] == 0
        assert health["last_drop_at"] is None
        holder.execute("ROLLBACK")
        holder.close()
        holder = None
        assert _wait_for(lambda: store.get_request("r1") is not None), (
            "the busy flush did not write its row after the lock was released"
        )
        health = store.writer_health()
        assert health["dropped_batches"] == 0
        assert health["dropped_rows"] == 0
        assert health["last_drop_at"] is None
        assert health["writer_alive"] is True
    finally:
        if holder is not None:
            holder.execute("ROLLBACK")
            holder.close()
        store.close()


def test_a_busy_flush_past_the_close_deadline_is_counted_not_hung(
    tmp_path, monkeypatch
) -> None:
    """Shutdown stays bounded: a lock held past the drain deadline is counted."""

    _shrink_writer_busy_timeout(monkeypatch, ms=50)
    monkeypatch.setattr(request_log_module, "_WRITER_BUSY_RETRY_START_SECONDS", 0.02)
    monkeypatch.setattr(request_log_module, "_WRITER_BUSY_RETRY_MAX_SECONDS", 0.05)
    db_path = tmp_path / "requests.db"
    store = RequestLogStore(db_path, max_rows=100)
    holder = None
    try:
        assert _wait_for(lambda: _writer_ready(db_path))
        holder = sqlite3.connect(db_path, timeout=10, isolation_level=None)
        holder.execute("BEGIN IMMEDIATE")
        store.enqueue(_record("r1"))
        assert _wait_for(
            lambda: "locked" in str(store.writer_health()["last_error"]), timeout=10.0
        )
        started = time.monotonic()
        store.close(timeout=0.5)
        elapsed = time.monotonic() - started
        assert elapsed < 5.0, f"close() waited {elapsed:.1f}s on the held lock"
        assert _wait_for(
            lambda: store.writer_health()["dropped_batches"] == 1, timeout=5.0
        ), "a batch lost past the shutdown deadline was not counted"
        health = store.writer_health()
        assert health["dropped_rows"] == 1
        assert "locked" in str(health["last_error"])
        # Let the writer finish its shutdown path before the test returns: a
        # thread still running after the per-test home redirect is restored
        # would resolve the developer's real config path on the next test.
        assert _wait_for(lambda: not store._writer.is_alive(), timeout=5.0), (
            "the writer did not stop after counting the batch"
        )
    finally:
        if holder is not None:
            holder.execute("ROLLBACK")
            holder.close()
        store.close()


def test_a_non_busy_sqlite_flush_error_is_still_a_dropped_batch(
    store: RequestLogStore, monkeypatch
) -> None:
    def broken(*_args: Any, **_kwargs: Any) -> set[str]:
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(store, "_existing_ids", broken)
    conn = store._connect()
    try:
        store._flush([_record("r1")], conn)
    finally:
        conn.close()
    health = store.writer_health()
    assert health["dropped_batches"] == 1
    assert health["dropped_rows"] == 1
    assert "disk I/O error" in str(health["last_error"])


def test_only_busy_and_locked_sqlite_errors_are_transient() -> None:
    def check(error: BaseException) -> bool:
        return request_log_module._is_transient_lock_error(error)

    assert check(sqlite3.OperationalError("database is locked"))
    assert check(sqlite3.OperationalError("database table is locked"))
    assert check(sqlite3.OperationalError("database is busy"))
    snapshot = sqlite3.OperationalError("database is locked")
    snapshot.sqlite_errorcode = 517  # SQLITE_BUSY_SNAPSHOT
    assert check(snapshot)
    assert not check(sqlite3.OperationalError("no such table: requests"))
    assert not check(sqlite3.OperationalError("disk I/O error"))
    assert not check(sqlite3.DatabaseError("database is locked"))
    assert not check(RuntimeError("database is locked"))


def test_the_drop_counters_add_up_across_losses_and_a_reopened_store_reports_them(
    tmp_path, monkeypatch
) -> None:
    """R07 disposition: drop counters are accurate, observable and cumulative.

    A queue-full drop moves dropped_rows only; a discarded batch moves
    dropped_batches and its rows; the last error and time name the latest
    loss; writer_health carries the queue block beside them; and the counters
    are process-global, so a second store opened in the same process reports
    the same numbers.
    """

    first_db = tmp_path / "first.db"
    store = RequestLogStore(first_db, max_rows=0, search_index=False)
    try:
        assert _wait_for(lambda: _writer_ready(first_db))
        real_put = store._queue.put_nowait
        refused = {"left": 2}

        def refuse(item: RequestRecord) -> None:
            if refused["left"]:
                refused["left"] -= 1
                raise queue.Full
            real_put(item)

        monkeypatch.setattr(store._queue, "put_nowait", refuse)
        store.enqueue(_record("r1"))
        store.enqueue(_record("r2"))
        store.enqueue(_record("r3"))
        health = store.writer_health()
        assert health["dropped_rows"] == 2
        assert health["dropped_batches"] == 0
        assert "queue was full" in str(health["last_error"])
        assert health["writer_alive"] is True
        monkeypatch.setattr(store._queue, "put_nowait", real_put)

        # A batch _flush cannot write (a malformed record): a batch and its rows.
        original_row = RequestLogStore._record_to_row
        boom = {"left": 1}

        def explode(self: RequestLogStore, record: RequestRecord) -> tuple[Any, ...]:
            if boom["left"]:
                boom["left"] -= 1
                raise TypeError("a malformed record")
            return original_row(self, record)

        monkeypatch.setattr(RequestLogStore, "_record_to_row", explode)
        conn = store._connect()
        try:
            store._flush([_record("bad-1"), _record("bad-2")], conn)
        finally:
            conn.close()
        monkeypatch.setattr(RequestLogStore, "_record_to_row", original_row)
        health = store.writer_health()
        assert health["dropped_rows"] == 4
        assert health["dropped_batches"] == 1
        assert health["last_error"] == "TypeError: a malformed record"
        drop_at = health["last_drop_at"]
        assert isinstance(drop_at, float) and abs(drop_at - time.time()) < 60.0
        assert set(health["queue"]) >= {
            "records",
            "bytes",
            "peak_bytes",
            "largest_record_bytes",
        }
        assert health["writer_alive"] is True
        assert request_log_writer_health() == {
            "dropped_batches": 1,
            "dropped_rows": 4,
            "last_error": "TypeError: a malformed record",
            "last_drop_at": drop_at,
        }
        # The record the queue accepted still lands: a drop is counted, the rest goes.
        assert _wait_for(lambda: store.get_request("r3") is not None)
    finally:
        store.close(timeout=10)
    # Process-global: a store opened later in this process reports the same totals.
    second_db = tmp_path / "second.db"
    second = RequestLogStore(second_db, max_rows=0, search_index=False)
    try:
        assert _wait_for(lambda: _writer_ready(second_db))
        again = second.writer_health()
        for key in ("dropped_batches", "dropped_rows", "last_error", "last_drop_at"):
            assert again[key] == health[key]
    finally:
        second.close(timeout=10)
