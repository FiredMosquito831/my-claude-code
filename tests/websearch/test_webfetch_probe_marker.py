"""8.86.25: the web-fetch probe is recorded so later connections skip the scan.

``websearch.db`` re-ran a full ``SCAN search_log`` (1.155 s / 32.5 MB on the
owner's database) on every reader connection, because the negative result of
that probe was never written to ``search_log_meta``: only the positive
``webfetch_rows_v1`` marker was. The fix records the negative result under
``webfetch_probe_v1``. The positive marker still wins -- it is tested first and
is written in the same transaction as a ``web_fetch`` row -- so the aggregates'
SQL, plans and payloads are exactly what they were.
"""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from my_claude_code.websearch import analytics
from my_claude_code.websearch.analytics import (
    _WEBFETCH_PROBE_KEY,
    _WEBFETCH_ROWS_KEY,
    WebSearchLogStore,
    _initialize_schema,
)
from my_claude_code.websearch.registry import SearchOutcome

_TS = datetime(2026, 12, 1, 12, 0, tzinfo=UTC).timestamp()
_PROBE_FRAGMENT = "FROM search_log WHERE provider = 'web_fetch'"


class _RecordingSqlite:
    """Stand-in for the ``sqlite3`` module that traces every statement."""

    def __init__(self) -> None:
        self.statements: list[str] = []

    def __getattr__(self, name: str) -> object:
        return getattr(sqlite3, name)

    def connect(self, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        connection = sqlite3.connect(*args, **kwargs)
        connection.set_trace_callback(self.statements.append)
        return connection

    def probe_count(self) -> int:
        return sum(1 for statement in self.statements if _PROBE_FRAGMENT in statement)

    def search_log_scans(self) -> list[str]:
        return [
            statement
            for statement in self.statements
            # "FROM search_log_meta" is the marker lookup, not a row scan.
            if "FROM search_log " in statement
        ]


def _meta_keys(path: Path) -> dict[str, str]:
    connection = sqlite3.connect(path)
    try:
        return {
            str(row[0]): str(row[1])
            for row in connection.execute("SELECT key, value FROM search_log_meta")
        }
    finally:
        connection.close()


def _outcome(
    *,
    provider: str = "exa",
    query: str = "query",
    tool_kind: str = "web_search",
    ts_epoch: float = _TS,
) -> SearchOutcome:
    return SearchOutcome(
        ts_epoch=ts_epoch,
        ts_iso=datetime.fromtimestamp(ts_epoch, tz=UTC).isoformat(),
        provider=provider,
        key_index=0,
        key_label="exak…1234",
        query=query,
        results_count=3,
        duration_ms=12.5,
        status="success",
        error_kind=None,
        error_message=None,
        cost_usd=None,
        tool_kind=tool_kind,
        http_status=200,
    )


def test_first_open_probes_and_the_second_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = _RecordingSqlite()
    monkeypatch.setattr(analytics, "sqlite3", recorder)
    path = tmp_path / "logs" / "websearch.db"
    path.parent.mkdir(parents=True)

    first = recorder.connect(path)
    try:
        first.row_factory = sqlite3.Row
        _initialize_schema(first)
    finally:
        first.close()

    assert recorder.probe_count() == 1

    recorder.statements.clear()
    second = recorder.connect(path)
    try:
        second.row_factory = sqlite3.Row
        _initialize_schema(second)
    finally:
        second.close()

    assert recorder.probe_count() == 0
    assert recorder.search_log_scans() == []

    markers = _meta_keys(path)
    assert markers[_WEBFETCH_PROBE_KEY] == "1"
    assert _WEBFETCH_ROWS_KEY not in markers


def test_reader_calls_probe_nothing_once_the_marker_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = _RecordingSqlite()
    monkeypatch.setattr(analytics, "sqlite3", recorder)
    store = WebSearchLogStore(tmp_path / "logs" / "websearch.db")
    try:
        # The writer opens the database first, probes once and records the
        # negative result; every later connection starts from that marker.
        store.flush()

        recorder.statements.clear()
        first = store.stats(period="weekly")
        assert recorder.probe_count() == 0

        recorder.statements.clear()
        second = store.stats(period="weekly")
        assert recorder.probe_count() == 0
        assert first == second
        assert _WEBFETCH_PROBE_KEY in _meta_keys(store.db_path)
    finally:
        store.close()


def test_a_web_fetch_row_suppresses_the_probe_without_any_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "logs" / "websearch.db"
    store = WebSearchLogStore(path)
    try:
        store.record(_outcome(provider="web_fetch", tool_kind="web_fetch"))
        store.flush()
    finally:
        store.close()

    # What a database written before this release looks like: the writer set
    # the positive marker at insert time, and no probe marker exists.
    connection = sqlite3.connect(path)
    try:
        connection.execute(
            "DELETE FROM search_log_meta WHERE key = ?", (_WEBFETCH_PROBE_KEY,)
        )
        connection.commit()
    finally:
        connection.close()

    recorder = _RecordingSqlite()
    monkeypatch.setattr(analytics, "sqlite3", recorder)
    reader = recorder.connect(path)
    try:
        reader.row_factory = sqlite3.Row
        _initialize_schema(reader)
    finally:
        reader.close()

    assert recorder.probe_count() == 0
    assert recorder.search_log_scans() == []
    markers = _meta_keys(path)
    assert markers[_WEBFETCH_ROWS_KEY] == "1"
    assert _WEBFETCH_PROBE_KEY not in markers


def test_payload_is_the_same_with_and_without_the_probe_marker(
    tmp_path: Path,
) -> None:
    store = WebSearchLogStore(tmp_path / "logs" / "websearch.db")
    try:
        store.record(_outcome(provider="exa", query="first"))
        store.record(_outcome(provider="tavily", query="second", ts_epoch=_TS + 60))
        store.flush()
        with_marker_stats = store.stats(period="weekly")
        with_marker_requests = store.requests()
        assert _WEBFETCH_PROBE_KEY in _meta_keys(store.db_path)

        # The state a pre-8.86.25 database is in: the probe ran, found nothing
        # and left no marker. The next reader re-probes (and finds nothing).
        connection = sqlite3.connect(store.db_path)
        try:
            connection.execute(
                "DELETE FROM search_log_meta WHERE key = ?", (_WEBFETCH_PROBE_KEY,)
            )
            connection.commit()
        finally:
            connection.close()

        without_marker_stats = store.stats(period="weekly")
        without_marker_requests = store.requests()

        assert without_marker_stats == with_marker_stats
        assert without_marker_requests == with_marker_requests
        assert _WEBFETCH_PROBE_KEY in _meta_keys(store.db_path)
    finally:
        store.close()


def test_a_web_fetch_row_after_the_negative_marker_is_visible_on_the_next_read(
    tmp_path: Path,
) -> None:
    store = WebSearchLogStore(tmp_path / "logs" / "websearch.db")
    try:
        store.record(_outcome())
        store.flush()
        before = store.stats(period="weekly")
        assert before["totals"]["requests"] == 1
        assert before["lifetime"]["web_fetch_count"] == 0
        markers = _meta_keys(store.db_path)
        assert _WEBFETCH_PROBE_KEY in markers
        assert _WEBFETCH_ROWS_KEY not in markers

        store.record(
            _outcome(
                provider="web_fetch",
                query="https://example.invalid/page",
                tool_kind="web_fetch",
                ts_epoch=_TS + 60,
            )
        )
        store.flush()

        after = store.stats(period="weekly")
        # The lifetime figure counts the row whatever the current view is.
        assert after["lifetime"]["web_fetch_count"] == 1
        # The default view still excludes the fetch row, as it does on a
        # database whose positive marker the writer set at insert time.
        assert after["totals"]["requests"] == 1
        assert (
            store.stats(period="weekly", tool_kind="web_fetch")["totals"]["requests"]
            == 1
        )
        assert store.stats(period="weekly", tool_kind="all")["totals"]["requests"] == 2
        assert _WEBFETCH_ROWS_KEY in _meta_keys(store.db_path)
    finally:
        store.close()
