"""Bounded in-memory short-TTL deduplication cache for web searches."""

import time
from collections import OrderedDict
from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass
from threading import Lock

from .hygiene import normalize_domains, sanitize_ddg_query

DEFAULT_SEARCH_CACHE_MAX_ENTRIES = 256

type SearchCacheKey = tuple[
    str,
    str,
    str,
    str,
    str,
    tuple[str, ...],
    tuple[str, ...],
    int,
]


def build_search_cache_key(
    provider_or_chain_key: str,
    query: str,
    *,
    region: str = "",
    time_range: str = "",
    safesearch: str = "",
    allowed_domains: Iterable[str] = (),
    blocked_domains: Iterable[str] = (),
    max_results: int = 10,
) -> SearchCacheKey:
    """Build a canonical cache key for deduplicating identical web searches."""

    normalized_query = sanitize_ddg_query(query).lower()
    return (
        provider_or_chain_key.strip().lower(),
        normalized_query,
        region.strip().lower(),
        time_range.strip().lower(),
        safesearch.strip().lower(),
        normalize_domains(allowed_domains),
        normalize_domains(blocked_domains),
        int(max_results),
    )


@dataclass(slots=True)
class _CacheEntry[T]:
    value: T
    expires_at: float


class SearchDedupCache[T]:
    """Thread-safe bounded LRU + TTL cache for successful search answers."""

    def __init__(
        self,
        *,
        max_entries: int = DEFAULT_SEARCH_CACHE_MAX_ENTRIES,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_entries = max(1, max_entries)
        self._clock = clock
        self._lock = Lock()
        self._entries: OrderedDict[SearchCacheKey, _CacheEntry[T]] = OrderedDict()

    def get(self, key: SearchCacheKey, ttl_seconds: float) -> T | None:
        """Return a fresh cached value (deep-copied) or ``None`` on miss/expiry/disabled."""

        if ttl_seconds <= 0:
            return None
        now = self._clock()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            if now >= entry.expires_at:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return deepcopy(entry.value)

    def put(self, key: SearchCacheKey, value: T, ttl_seconds: float) -> None:
        """Store ``value`` for ``ttl_seconds``; no-op when ``ttl_seconds <= 0``."""

        if ttl_seconds <= 0:
            return
        now = self._clock()
        expires_at = now + float(ttl_seconds)
        with self._lock:
            self._entries[key] = _CacheEntry(
                value=deepcopy(value), expires_at=expires_at
            )
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        """Remove all cached entries."""

        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


_SHARED_SEARCH_CACHE: SearchDedupCache[object] = SearchDedupCache()


def get_search_dedup_cache() -> SearchDedupCache[object]:
    """Return the process-wide bounded LRU search deduplication cache."""

    return _SHARED_SEARCH_CACHE


def reset_search_dedup_cache() -> None:
    """Clear the shared search deduplication cache (tests)."""

    _SHARED_SEARCH_CACHE.clear()
