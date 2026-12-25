"""F-MEM-4: the websearch q= decoded-payload cache is a bounded byte-LRU.

Before this, one reader connection's decoded-payload cache was an unbounded
dict: every row the q= filter touched was decoded and held for the whole call
(rows x up to ~2 MB decoded; the same cache is reused by the top-domains
read). Now the least recently used rows are evicted past a 32 MiB decoded-byte
budget (a single row over it is used for the question but not kept), and the
(row, needle) -> bool memo beside it is capped at 65,536 entries. A miss
re-decodes the immutable row to the identical bytes, so every answer is
unchanged.
"""

import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from my_claude_code.websearch import analytics as analytics_module
from my_claude_code.websearch.analytics import WebSearchLogStore
from my_claude_code.websearch.registry import SearchOutcome

_BASE_TS = 1_760_000_000.0


def _outcome(
    ts_epoch: float, *, output_payload: dict[str, Any] | None
) -> SearchOutcome:
    return SearchOutcome(
        ts_epoch=ts_epoch,
        ts_iso=datetime.fromtimestamp(ts_epoch, tz=UTC).isoformat(),
        provider="exa",
        key_index=0,
        key_label="exak…1234",
        query="query",
        results_count=3,
        duration_ms=12.5,
        status="success",
        error_kind=None,
        error_message=None,
        cost_usd=0.01,
        output_payload=output_payload,
    )


def test_decoded_payload_cache_is_a_byte_lru() -> None:
    cache = analytics_module._DecodedPayloadCache(max_bytes=10)
    cache["a"] = b"xxxx"
    cache["b"] = b"yyyy"
    assert cache.held_bytes == 8
    assert cache["a"] == b"xxxx"  # "a" is now the most recently used
    cache["c"] = b"zzzz"
    assert list(cache) == ["a", "c"]  # "b" (least recently used) was evicted
    assert cache.held_bytes == 8
    cache["huge"] = b"h" * 11  # over the whole budget: decoded, not kept
    assert "huge" not in cache
    assert list(cache) == ["a", "c"]
    assert cache.held_bytes == 8
    cache["bad"] = None  # an undecodable row marker costs no bytes and is kept
    assert "bad" in cache
    assert cache.get("bad", "missing") is None
    assert cache.get("absent", "missing") == "missing"
    del cache["a"]
    assert "a" not in cache
    assert cache.held_bytes == 4
    assert list(cache) == ["c", "bad"]


def test_q_search_answers_are_identical_under_a_tiny_decoded_cache_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "websearch.db"
    store = WebSearchLogStore(path)
    try:
        needle_payload = {
            "results": [{"snippet": "needle " + "x" * 4000} for _ in range(2)]
        }
        hay_payload = {"results": [{"snippet": "hay " + "y" * 4000} for _ in range(2)]}
        store.record(_outcome(_BASE_TS + 1, output_payload=needle_payload))
        store.record(_outcome(_BASE_TS + 2, output_payload=hay_payload))
        store.record(_outcome(_BASE_TS + 3, output_payload=needle_payload))
        store.flush(timeout=10.0)
        # The rows are stored as compressed envelopes, so the q= filter goes
        # through the decoded cache.
        full_stats = store.stats("weekly", q="needle")
        full_requests = store.requests(q="needle")
        assert full_stats["totals"]["requests"] == 2
        assert full_requests["total"] == 2
        # A 1-byte budget keeps no decoded row at all: every query re-decodes
        # the immutable rows, and the answers must be identical.
        monkeypatch.setattr(analytics_module, "_DECODED_PAYLOAD_CACHE_MAX_BYTES", 1)
        tiny_stats = store.stats("weekly", q="needle")
        tiny_requests = store.requests(q="needle")
        assert tiny_stats == full_stats
        assert tiny_requests == full_requests
        cache = analytics_module._DecodedPayloadCache()
        cache["row"] = b"x" * 100
        assert "row" not in cache and cache.held_bytes == 0
    finally:
        store.close()


# ------------------------------------------------- R25.4: the entry-count cap ---
# The byte budget counts decoded bytes only; None (an undecodable row) and
# b"" cost zero bytes. A secondary LRU entry bound (65,536 by default, the
# same order as the match memo) bounds those entries and their metadata
# without lowering the 32 MiB byte budget or changing any answer.


def test_zero_size_entries_are_bounded_by_the_entry_cap() -> None:
    assert analytics_module._DECODED_PAYLOAD_CACHE_MAX_ENTRIES == 65_536
    cache = analytics_module._DecodedPayloadCache(max_bytes=1024, max_entries=8)
    assert cache.max_entries == 8
    for index in range(20):
        cache[index] = None
    assert len(cache) == 8
    assert list(cache) == list(range(12, 20))
    assert cache.held_bytes == 0

    empties = analytics_module._DecodedPayloadCache(max_bytes=1024, max_entries=4)
    for index in range(10):
        empties[index] = b""
    assert len(empties) == 4
    assert list(empties) == [6, 7, 8, 9]
    assert empties.held_bytes == 0


def test_lru_evicts_the_oldest_zero_size_entry_first() -> None:
    cache = analytics_module._DecodedPayloadCache(max_bytes=1024, max_entries=3)
    cache["a"] = None
    cache["b"] = b""
    cache["c"] = None
    assert cache["a"] is None  # "a" becomes the most recently used
    cache["d"] = b""  # over the entry cap: "b" (oldest) goes, not "a"
    assert list(cache) == ["c", "a", "d"]
    assert cache.held_bytes == 0


def test_the_default_entry_cap_bounds_zero_size_and_byte_entries_alike() -> None:
    cache = analytics_module._DecodedPayloadCache()
    total = analytics_module._DECODED_PAYLOAD_CACHE_MAX_ENTRIES + 10
    for index in range(total):
        cache[index] = None
    assert len(cache) == analytics_module._DECODED_PAYLOAD_CACHE_MAX_ENTRIES
    assert cache.held_bytes == 0
    assert next(iter(cache)) == 10  # the ten oldest went
    assert list(cache)[-1] == total - 1


def test_the_byte_budget_still_evicts_beside_a_generous_entry_cap() -> None:
    cache = analytics_module._DecodedPayloadCache(max_bytes=10, max_entries=100)
    cache["a"] = b"xxxx"
    cache["b"] = b"yyyy"
    cache["c"] = b"zzzz"  # bytes 12 > 10: "a" goes; entries are far below the cap
    assert list(cache) == ["b", "c"]
    assert cache.held_bytes == 8
    # Mixed zero-size and byte entries: both count toward the entry cap.
    mixed = analytics_module._DecodedPayloadCache(max_bytes=1024, max_entries=3)
    mixed["bytes"] = b"x" * 10
    mixed["none"] = None
    mixed["empty"] = b""
    mixed["newest"] = b"y" * 5  # over the entry cap: "bytes" (oldest) goes
    assert list(mixed) == ["none", "empty", "newest"]
    assert "none" in mixed
    assert mixed["none"] is None
    assert mixed.held_bytes == 5
    # A value over the whole byte budget is still used-for-the-question only
    # and never kept, nor counted toward the entry cap.
    refused = analytics_module._DecodedPayloadCache(max_bytes=10, max_entries=2)
    refused["a"] = b"z" * 11
    assert "a" not in refused
    assert len(refused) == 0
    assert refused.held_bytes == 0


def test_concurrent_access_keeps_the_cache_consistent() -> None:
    cache = analytics_module._DecodedPayloadCache(max_bytes=4096, max_entries=128)
    errors: list[BaseException] = []

    def worker(worker_id: int) -> None:
        try:
            for index in range(2000):
                key = (worker_id, index % 200)
                if index % 3 == 0:
                    cache[key] = None
                    continue
                if index % 3 == 1:
                    cache[key] = b"v" * (index % 50)
                    continue
                cache.get(key)
                if index % 50 == 0:
                    if key in cache:
                        del cache[key]
                    list(cache)
                    len(cache)
                    assert cache.held_bytes >= 0
        except BaseException as exc:  # collected for the assertion
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30.0)
        assert not thread.is_alive()
    assert errors == []
    assert len(cache) <= 128
    assert cache.held_bytes == sum(
        len(value) for value in cache._entries.values() if value is not None
    )


def test_q_search_answers_are_identical_under_a_tiny_entry_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "websearch.db"
    store = WebSearchLogStore(path)
    try:
        needle_payload = {
            "results": [{"snippet": "needle " + "x" * 4000} for _ in range(2)]
        }
        hay_payload = {"results": [{"snippet": "hay " + "y" * 4000} for _ in range(2)]}
        store.record(_outcome(_BASE_TS + 1, output_payload=needle_payload))
        store.record(_outcome(_BASE_TS + 2, output_payload=hay_payload))
        store.record(_outcome(_BASE_TS + 3, output_payload=needle_payload))
        store.flush(timeout=10.0)
        full_stats = store.stats("weekly", q="needle")
        full_requests = store.requests(q="needle")
        assert full_stats["totals"]["requests"] == 2
        assert full_requests["total"] == 2
        monkeypatch.setattr(analytics_module, "_DECODED_PAYLOAD_CACHE_MAX_ENTRIES", 1)
        tiny_stats = store.stats("weekly", q="needle")
        tiny_requests = store.requests(q="needle")
        assert tiny_stats == full_stats
        assert tiny_requests == full_requests
        cache = analytics_module._DecodedPayloadCache()
        assert cache.max_entries == 1
    finally:
        store.close()
