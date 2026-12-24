"""F-MEM-4: byte bounds on the request-log reader caches.

The three reader caches were already bounded by entry count (or cleared
wholesale) but not by bytes: `_value_cache` (4,096 stored-once texts -- a
tool definition can be large), `_skip_set_cache` (8,192 parsed skip sets) and
`_stats_cache` (64 full stats payloads -- all-time breakdown row lists). Now
each has an 8 MiB byte budget beside its count bound: the stats cache evicts
least recently used payloads first (keeping the newest), the two wholesale-
cleared caches clear as before when either bound would be passed, and a load
larger than the whole budget is answered but not cached. A miss recomputes
exactly the same answer.
"""

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from my_claude_code.core import request_log as request_log_module
from my_claude_code.core.request_log import (
    _SKIP_SET_FIELDS,
    RequestLogStore,
    _parse_skip_set,
    _retained_bytes,
)


def test_stats_cache_evicts_oldest_past_the_byte_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = RequestLogStore(tmp_path / "requests.db", search_index=False)
    try:
        first_payload = {"rows": [{"value": "a" * 2000}]}
        second_payload = {"rows": [{"value": "b" * 2000}]}
        third_payload = {"rows": [{"value": "c" * 2000}]}
        with store._stats_lock:
            store._remember_stats("first", (0.0, first_payload))
            store._remember_stats("second", (0.0, second_payload))
            assert list(store._stats_cache) == ["first", "second"]
            assert store._stats_cache_bytes == (
                _retained_bytes(first_payload) + _retained_bytes(second_payload)
            )
        monkeypatch.setattr(request_log_module, "_STATS_CACHE_MAX_BYTES", 10)
        with store._stats_lock:
            store._remember_stats("third", (0.0, third_payload))
            assert list(store._stats_cache) == ["third"]
            assert store._stats_cache_bytes == _retained_bytes(third_payload)
            # Replacing the newest entry keeps the byte count exact.
            replacement = {"rows": [{"value": "c" * 100}]}
            store._remember_stats("third", (1.0, replacement))
            assert store._stats_cache_bytes == _retained_bytes(replacement)
            store._drop_stats_locked("third")
            assert not store._stats_cache
            assert store._stats_cache_bytes == 0
    finally:
        store.close()


def test_value_cache_clears_past_the_byte_budget_and_still_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = RequestLogStore(tmp_path / "requests.db", search_index=False)
    connection = sqlite3.connect(tmp_path / "requests.db")
    connection.row_factory = sqlite3.Row
    ref = "headers_ref"
    try:
        big_first = "v" * 1000
        big_second = "w" * 1000
        connection.execute(
            "INSERT INTO request_values (digest, value) VALUES (?, ?)",
            (b"digest-1", big_first),
        )
        connection.execute(
            "INSERT INTO request_values (digest, value) VALUES (?, ?)",
            (b"digest-2", big_second),
        )
        connection.commit()

        def row_for(value_id: int) -> sqlite3.Row:
            row = connection.execute(
                f"SELECT {value_id} AS {ref}, NULL AS route_chain_ref,"
                " NULL AS params_ref"
            ).fetchone()
            assert row is not None
            return row

        assert store._request_values(connection, [row_for(1)]) == {1: big_first}
        assert store._value_cache == {1: big_first}
        assert store._value_cache_bytes == _retained_bytes(big_first)
        # A budget that fits one text at a time: the second load clears the
        # first and keeps itself; the answer is the same text either way.
        monkeypatch.setattr(
            request_log_module, "_VALUE_CACHE_MAX_BYTES", _retained_bytes(big_first)
        )
        assert store._request_values(connection, [row_for(2)]) == {2: big_second}
        assert store._value_cache == {2: big_second}
        assert store._value_cache_bytes == _retained_bytes(big_second)
        # A text larger than the whole budget is returned but never cached.
        monkeypatch.setattr(request_log_module, "_VALUE_CACHE_MAX_BYTES", 10)
        assert store._request_values(connection, [row_for(1)]) == {1: big_first}
        assert store._value_cache == {}
        assert store._value_cache_bytes == 0
    finally:
        connection.close()
        store.close()


def test_skip_set_cache_clears_past_the_byte_budget_and_still_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = RequestLogStore(tmp_path / "requests.db", search_index=False)
    connection = sqlite3.connect(tmp_path / "requests.db")
    try:

        def set_text(attempt: int) -> str:
            fields: list[Any] = [attempt] + [None] * (len(_SKIP_SET_FIELDS) - 1)
            fields[4] = "m" * 1000
            return json.dumps([fields])

        for set_id, attempt in ((1, 1), (2, 2)):
            connection.execute(
                "INSERT INTO attempt_skip_sets (id, digest, attempts) VALUES (?, ?, ?)",
                (set_id, f"digest-{set_id}".encode(), set_text(attempt)),
            )
        connection.commit()
        first = store._skip_sets(connection, {1})
        assert len(first[1]) == 1
        expected = _parse_skip_set(set_text(1))
        assert expected is not None
        assert set(first[1][0]) == set(expected[0])
        assert 1 in store._skip_set_cache
        cached_size = _retained_bytes(store._skip_set_cache[1])
        assert store._skip_set_cache_bytes == cached_size
        monkeypatch.setattr(
            request_log_module, "_SKIP_SET_CACHE_MAX_BYTES", cached_size
        )
        second = store._skip_sets(connection, {2})
        assert 2 in second
        assert set(store._skip_set_cache) == {2}
        assert store._skip_set_cache_bytes == _retained_bytes(store._skip_set_cache[2])
        # A set bigger than the whole budget is answered from the read only.
        monkeypatch.setattr(request_log_module, "_SKIP_SET_CACHE_MAX_BYTES", 10)
        again = store._skip_sets(connection, {1})
        assert 1 in again and set(again[1]) == set(first[1])
        assert store._skip_set_cache == {}
        assert store._skip_set_cache_bytes == 0
    finally:
        connection.close()
        store.close()
