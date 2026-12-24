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
