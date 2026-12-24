"""F-MEM-4: the websearch analytics writer is supervised and reports health.

Before this, ``_writer_main`` caught an unexpected exception, logged it, and
the daemon thread ended: every later search record was accepted into the queue
and never written, while the store carried no health numbers. Now the same
bounded restart policy as the request-log writer (8.86.1) runs each session,
a crashed session's in-flight batch is counted as dropped rows/batch, the
writer parks after too many restarts in the window, and ``writer_health``
reports liveness, restarts, drops and the last error (also added to the
admin stats payload as ``writer``).
"""

import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from my_claude_code.websearch import analytics as analytics_module
from my_claude_code.websearch.analytics import (
    WebSearchLogStore,
    reset_websearch_writer_health,
    websearch_writer_health,
)
from my_claude_code.websearch.registry import SearchOutcome


def _outcome(query: str = "query") -> SearchOutcome:
    ts_epoch = 1_760_000_000.0
    return SearchOutcome(
        ts_epoch=ts_epoch,
        ts_iso=datetime.fromtimestamp(ts_epoch, tz=UTC).isoformat(),
        provider="exa",
        key_index=0,
        key_label="exak…1234",
        query=query,
        results_count=3,
        duration_ms=12.5,
        status="success",
        error_kind=None,
        error_message=None,
        cost_usd=0.01,
    )


def _wait_for(predicate: Callable[[], bool], timeout: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_writer_restarts_after_a_crash_and_keeps_logging(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    reset_websearch_writer_health()
    real = WebSearchLogStore._writer_main
    calls = {"n": 0}
    first_crashed = threading.Event()

    def flaky(self: WebSearchLogStore) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            first_crashed.set()
            raise RuntimeError("boom in writer")
        return real(self)

    monkeypatch.setattr(WebSearchLogStore, "_writer_main", flaky)
    store = WebSearchLogStore(db_path=tmp_path / "w.db")
    try:
        assert first_crashed.wait(8.0)
        assert _wait_for(lambda: store.writer_health()["restarts"] == 1)
        health = store.writer_health()
        assert health["restarts"] == 1
        assert health["parked"] is False
        assert health["last_error"] == "RuntimeError: boom in writer"
        assert _wait_for(lambda: store.writer_health()["writer_alive"])
        assert store.dropped == 0
        # The restarted session accepts and writes new records.
        store.record(_outcome())
        store.flush(timeout=8.0)
        assert store.stats("weekly")["totals"]["requests"] == 1
        assert store.writer_health()["dropped"] == 0
    finally:
        release = store.close()
        assert release is True
        reset_websearch_writer_health()


def test_a_crashed_batch_is_counted_and_the_next_session_writes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    reset_websearch_writer_health()
    real = WebSearchLogStore._write_batch
    crashed = threading.Event()

    def once(self: WebSearchLogStore, connection: Any, items: Any) -> Any:
        if not crashed.is_set():
            crashed.set()
            raise RuntimeError("disk hiccup")
        return real(self, connection, items)

    monkeypatch.setattr(WebSearchLogStore, "_write_batch", once)
    store = WebSearchLogStore(db_path=tmp_path / "w.db")
    try:
        store.record(_outcome())
        assert crashed.wait(8.0)
        assert _wait_for(lambda: store.writer_health()["dropped_rows"] == 1)
        health = store.writer_health()
        assert health["dropped_batches"] == 1
        assert health["dropped_rows"] == 1
        assert health["restarts"] == 1
        assert "RuntimeError: disk hiccup" in str(health["last_error"])
        assert _wait_for(lambda: store.writer_health()["writer_alive"])
        store.record(_outcome("after-restart"))
        store.flush(timeout=8.0)
        assert store.stats("weekly")["totals"]["requests"] == 1
    finally:
        store.close()
        reset_websearch_writer_health()


def test_writer_parks_after_the_restart_window_and_reports_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    reset_websearch_writer_health()
    monkeypatch.setattr(analytics_module, "_WRITER_MAX_RESTARTS", 2)
    monkeypatch.setattr(analytics_module, "_WRITER_RESTART_WINDOW_SECONDS", 60.0)

    def always_crash(self: WebSearchLogStore) -> None:
        raise RuntimeError("down")

    monkeypatch.setattr(WebSearchLogStore, "_writer_main", always_crash)
    store = WebSearchLogStore(db_path=tmp_path / "w.db")
    try:
        assert _wait_for(lambda: not store._writer.is_alive())
        health = store.writer_health()
        assert health["writer_alive"] is False
        assert health["parked"] is True
        assert health["restarts"] == 2
        assert health["last_error"] == "RuntimeError: down"
        assert websearch_writer_health()["parked"] is True
    finally:
        assert store.close() is True
        reset_websearch_writer_health()
