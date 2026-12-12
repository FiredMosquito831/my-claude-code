"""The count/pulse five-second cache, and the postponement of the index.

The dashboard's Requests page counts the whole log on every load and pulses it
on every auto-refresh tick. Since 8.86.20 both answers join the existing
five-second stats cache: the cached value is the exact payload the statement
produced, so only its freshness changes. The cache keys are plain strings, so
they can never collide with the statistics methods' thirteen-element filter
tuples.

The all-time partial index that was designed beside this cache is **postponed
and fully disabled** (owner, 2026-12-11): its code is kept in the module behind
``_LOCAL_TS_INDEX_POSTPONED``, but no store opens a catalog read for it, starts
a thread for it, or emits its ``INDEXED BY`` hint. These tests pin both halves:
the cache works, and the index does nothing.
"""

import inspect
import sqlite3
from pathlib import Path
from typing import Any

from my_claude_code.core import request_log as request_log_module
from my_claude_code.core.request_log import RequestLogStore, RequestRecord

_INDEX = request_log_module._LOCAL_TS_INDEX_NAME


def _record(request_id: str, index: int, **overrides: Any) -> RequestRecord:
    ts = 1_000_000.0 + index * 60.0
    values: dict[str, Any] = {
        "id": request_id,
        "ts_epoch": ts,
        "endpoint": "/v1/messages",
        "protocol": "anthropic",
        "requested_model": "claude-sonnet-4-5",
        "provider": "provider-a",
        "resolved_model": "model-a",
        "harness": "claude",
        "stream": True,
        "input_text": "hello",
        "output_text": "world",
        "tokens_in": 10,
        "tokens_out": 20,
        "duration_ms": 100.0,
        "status": "success",
    }
    values.update(overrides)
    return RequestRecord(**values)


def _seed(store: RequestLogStore, count: int = 12) -> None:
    """A mix of non-local rows and local answers (no provider, a named rule)."""
    for index in range(count):
        local = index % 4 == 0
        store.enqueue(
            _record(
                f"r{index}",
                index,
                provider=None if local else "provider-a",
                resolved_model=None if local else "model-a",
                optimization="cached_answer" if local else None,
            )
        )
    store.close()


def _open(db_path: Path) -> RequestLogStore:
    store = RequestLogStore(db_path, max_rows=100)
    builder = store._params_index_thread
    if builder is not None:
        builder.join(timeout=10.0)
        assert not builder.is_alive(), "the index builder did not finish"
    return store


def _index_row(db_path: Path) -> object | None:
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(
            "SELECT name FROM pragma_index_list('requests') WHERE name = ?",
            (_INDEX,),
        ).fetchone()
    finally:
        conn.close()


def _plan(db_path: Path, sql: str) -> str:
    conn = sqlite3.connect(db_path)
    try:
        return " | ".join(
            str(row[3]) for row in conn.execute("EXPLAIN QUERY PLAN " + sql)
        )
    finally:
        conn.close()


def _traced(store: RequestLogStore, monkeypatch, call) -> list[str]:
    """Every statement ``call`` executes through this store's connections."""
    seen: list[str] = []
    original = store._connect

    def wrapped() -> sqlite3.Connection:
        conn = original()
        conn.set_trace_callback(lambda sql: seen.append(" ".join(sql.split())))
        return conn

    monkeypatch.setattr(store, "_connect", wrapped)
    try:
        call()
    finally:
        monkeypatch.undo()
    return seen


# ------------------------------------------------ the postponed index (inert)


def test_the_index_is_postponed_and_never_built(tmp_path: Path) -> None:
    db_path = tmp_path / "requests.db"
    store = _open(db_path)
    try:
        assert request_log_module._LOCAL_TS_INDEX_POSTPONED is True
        assert store._local_ts_index_thread is None
        assert store._local_ts_index_ready is False
        assert _index_row(db_path) is None
    finally:
        store.close()


def test_no_statement_names_the_postponed_index(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "requests.db"
    store = _open(db_path)
    try:
        _seed(store)
        store._stats_cache.clear()
        count_sql = _traced(
            store, monkeypatch, lambda: store.count_requests(local="hide")
        )
        store._stats_cache.clear()
        pulse_sql = _traced(store, monkeypatch, lambda: store.pulse(local="hide"))
        for statements in (count_sql, pulse_sql):
            assert statements, "the call must have run its statement"
            for sql in statements:
                assert "INDEXED BY" not in sql, sql
                assert _INDEX not in sql, sql
        plan = _plan(db_path, "SELECT COUNT(*) FROM requests WHERE is_local = 0")
        assert _INDEX not in plan, plan
    finally:
        store.close()


def test_the_hint_and_start_helpers_are_inert(tmp_path: Path) -> None:
    db_path = tmp_path / "requests.db"
    store = _open(db_path)
    try:
        assert store._local_ts_hint(True) == ""
        store._start_local_ts_index_build()
        assert store._local_ts_index_thread is None
        assert _index_row(db_path) is None
    finally:
        store.close()


def test_the_postponed_code_is_kept() -> None:
    """The owner asked for the code to stay, disabled -- not for deletion."""
    source = inspect.getsource(request_log_module)
    assert "_LOCAL_TS_INDEX_POSTPONED = True" in source
    assert "CREATE INDEX" in request_log_module._LOCAL_TS_INDEX
    assert _INDEX in request_log_module._LOCAL_TS_INDEX
    assert "_start_local_ts_index_build" in inspect.getsource(RequestLogStore._init_db)


# ------------------------------------------------------------- the 5 s cache


def test_the_count_and_pulse_are_cached_for_five_seconds(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "requests.db"
    store = _open(db_path)
    try:
        _seed(store)
        store._stats_cache.clear()
        first_count = store.count_requests(local="hide")
        first_pulse = store.pulse(local="hide")
        assert first_count == 9
        assert first_pulse["total"] == 9
        # A row written behind the store's back: invisible for five seconds.
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "INSERT INTO requests (id, ts_epoch, ts_iso, endpoint, protocol,"
                " status, stream, is_local) VALUES ('sneaked', 2.0, 'then',"
                " '/v1/messages', 'anthropic', 'success', 0, 0)"
            )
        assert store.count_requests(local="hide") == first_count
        assert store.pulse(local="hide") == first_pulse
        # Both entries live in the stats cache and both keys are strings.
        keys = list(store._stats_cache)
        assert len(keys) == 2
        assert all(isinstance(key, str) for key in keys), keys
        # And a cached call runs the query not at all.
        seen_count = _traced(
            store, monkeypatch, lambda: store.count_requests(local="hide")
        )
        assert not any("FROM requests" in sql for sql in seen_count), seen_count
        seen_pulse = _traced(store, monkeypatch, lambda: store.pulse(local="hide"))
        assert not any("FROM requests" in sql for sql in seen_pulse), seen_pulse
    finally:
        store.close()


def test_the_cache_expires(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "requests.db"
    store = _open(db_path)
    try:
        _seed(store)
        store._stats_cache.clear()
        first = store.count_requests(local="hide")
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "INSERT INTO requests (id, ts_epoch, ts_iso, endpoint, protocol,"
                " status, stream, is_local) VALUES ('later', 2.0, 'then',"
                " '/v1/messages', 'anthropic', 'success', 0, 0)"
            )
        monkeypatch.setattr(request_log_module, "_STATS_CACHE_TTL_SECONDS", -1.0)
        assert store.count_requests(local="hide") == first + 1
    finally:
        store.close()


def test_the_pulse_answer_is_a_copy_of_the_cached_one(tmp_path) -> None:
    """The route adds ``enabled``/``in_flight`` to the dict it gets back."""
    db_path = tmp_path / "requests.db"
    store = _open(db_path)
    try:
        _seed(store)
        store._stats_cache.clear()
        first = store.pulse(local="hide")
        first["total"] = 999
        first["enabled"] = True
        second = store.pulse(local="hide")
        assert second == {"total": 9, "last_ts": second["last_ts"]}
        assert "enabled" not in second
    finally:
        store.close()


def test_a_stats_key_and_a_count_key_cannot_collide(tmp_path) -> None:
    """The stats cache's tuple arity is a contract; these two keys are str."""
    db_path = tmp_path / "requests.db"
    store = _open(db_path)
    try:
        _seed(store)
        store._stats_cache.clear()
        store.stats()
        store.count_requests(local="hide")
        store.pulse(local="hide")
        with store._stats_lock:
            keys = list(store._stats_cache)
        tuples = [key for key in keys if isinstance(key, tuple)]
        strings = [key for key in keys if isinstance(key, str)]
        assert len(tuples) == 1 and len(tuples[0]) == 13, keys
        assert len(strings) == 2, keys
        assert set(strings) == {
            store._count_cache_key("count_requests", " WHERE is_local = 0", []),
            store._count_cache_key("pulse", " WHERE is_local = 0", []),
        }
    finally:
        store.close()


def test_filtered_counts_are_cached_too(tmp_path) -> None:
    """Every non-search shape shares the mechanism, keyed on its predicate."""
    db_path = tmp_path / "requests.db"
    store = _open(db_path)
    try:
        _seed(store)
        store._stats_cache.clear()
        first = store.count_requests(local="hide", provider="provider-a")
        assert first == 9
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "INSERT INTO requests (id, ts_epoch, ts_iso, endpoint, protocol,"
                " provider, status, stream, is_local) VALUES ('p2', 2.0, 'then',"
                " '/v1/messages', 'anthropic', 'provider-a', 'success', 0, 0)"
            )
        assert store.count_requests(local="hide", provider="provider-a") == first
        assert len(store._stats_cache) == 1
        assert all(isinstance(key, str) for key in store._stats_cache)
    finally:
        store.close()


def test_a_search_count_is_not_cached(tmp_path) -> None:
    db_path = tmp_path / "requests.db"
    store = _open(db_path)
    try:
        _seed(store)
        store._stats_cache.clear()
        assert store.count_requests(q="hello") == 12
        assert store.count_requests(q="hello") == 12
        assert not any(isinstance(key, str) for key in store._stats_cache)
    finally:
        store.close()
