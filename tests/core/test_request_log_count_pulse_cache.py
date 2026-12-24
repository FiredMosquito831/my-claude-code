"""The count/pulse cache.

The dashboard's Requests page counts the whole log on every load and pulses it
on every auto-refresh tick (15 s by default). Since 8.86.20 both answers join
the stats cache: the cached value is the exact payload the statement produced,
so only its freshness changes. Since F-DB-6c the count/pulse entries keep their
own TTL, ``_COUNT_PULSE_CACHE_TTL_SECONDS`` (30 s), instead of the statistics
methods' five seconds -- with five seconds the 15 s poll missed the cache on
every tick. The cache keys are plain strings, so they can never collide with
the statistics methods' thirteen-element filter tuples.

The all-time partial index that was designed beside this cache was removed
outright in 8.86.21 (owner, 2026-12-11/12): no index is created, no statement
can name one and no background builder exists. ``test_the_removed_index_code_
never_returns`` pins that.
"""

import sqlite3
from pathlib import Path
from typing import Any

from my_claude_code.core import request_log as request_log_module
from my_claude_code.core.request_log import RequestLogStore, RequestRecord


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


# ------------------------------------------------------- the removed index


# Fragments, so this file itself never spells a name it forbids.
_REMOVED_NAMES = (
    "idx_requests_" + "local_ts_v1",
    "_LOCAL_" + "TS_INDEX",
    "_local_" + "ts_hint",
    "_start_local_" + "ts_index_build",
    "_is_all_time_" + "local_count",
    "_build_local_" + "ts_index",
    "_local" + "_ts_index_" + "thread_body",
    "_local" + "_ts_index_" + "present",
)


def test_the_removed_index_code_never_returns() -> None:
    """8.86.21 deleted the postponed count/pulse index code outright.

    The owner ordered the index removed, not kept disabled: no ``CREATE
    INDEX``, no hint and no background builder may be named anywhere in the
    tree again. Re-adding any of these names -- even as an inert constant --
    fails this test.
    """
    root = Path(__file__).resolve().parents[2]
    offenders: list[str] = []
    for base in (root / "src", root / "tests"):
        for path in base.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            offenders.extend(
                f"{path.relative_to(root)}: {name}"
                for name in _REMOVED_NAMES
                if name in text
            )
    assert not offenders, offenders


# ------------------------------------------------------------- the TTL


def test_the_count_and_pulse_are_cached_for_the_poll_interval(
    tmp_path, monkeypatch
) -> None:
    db_path = tmp_path / "requests.db"
    store = _open(db_path)
    try:
        _seed(store)
        store._stats_cache.clear()
        first_count = store.count_requests(local="hide")
        first_pulse = store.pulse(local="hide")
        assert first_count == 9
        assert first_pulse["total"] == 9
        # A row written behind the store's back: invisible for the TTL.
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


def test_a_fifteen_second_poll_hits_the_cache(tmp_path, monkeypatch) -> None:
    """F-DB-6c: the Requests page's 15 s poll is answered from the cache.

    The entry is aged to 15.1 s -- the poll arriving one tick after the compute
    (measured 0.47-0.76 s of SQLite a tick on the live log with the old 5 s
    TTL, which missed every tick). With the count/pulse TTL it is a hit: no
    statement runs and a row written in between stays invisible until expiry.
    """

    db_path = tmp_path / "requests.db"
    store = _open(db_path)
    try:
        _seed(store)
        store._stats_cache.clear()
        first = store.pulse(local="hide")
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "INSERT INTO requests (id, ts_epoch, ts_iso, endpoint, protocol,"
                " status, stream, is_local) VALUES ('later', 2.0, 'then',"
                " '/v1/messages', 'anthropic', 'success', 0, 0)"
            )
        with store._stats_lock:
            pulse_key = next(iter(store._stats_cache))
            stamp, value = store._stats_cache[pulse_key]
            store._stats_cache[pulse_key] = (stamp - 15.1, value)
        seen = _traced(store, monkeypatch, lambda: store.pulse(local="hide"))
        assert not any("FROM requests" in sql for sql in seen), seen
        assert store.pulse(local="hide") == first
    finally:
        store.close()


def test_the_count_pulse_ttl_is_at_least_the_poll_interval() -> None:
    assert request_log_module._COUNT_PULSE_CACHE_TTL_SECONDS >= 15.0
    # The statistics methods keep their own five seconds.
    assert request_log_module._STATS_CACHE_TTL_SECONDS == 5.0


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
        monkeypatch.setattr(request_log_module, "_COUNT_PULSE_CACHE_TTL_SECONDS", -1.0)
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
