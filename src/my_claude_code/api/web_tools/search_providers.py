"""Process-wide web search provider cache shared by web_tools and the Admin API.

Providers are cached per provider id keyed by their resolved immutable config so
in-memory KeyPool rotation health survives across searches. When the effective
config changes (e.g. an Admin apply), the stale instance is closed and replaced
transparently.
"""

import asyncio
import contextlib
from typing import Any

from my_claude_code.config.settings import Settings
from my_claude_code.websearch.base import (
    BaseWebSearchProvider,
    WebSearchProviderConfig,
)
from my_claude_code.websearch.registry import build_provider

_lock = asyncio.Lock()
_cache: dict[str, tuple[WebSearchProviderConfig, BaseWebSearchProvider]] = {}


def _consume_task_result(task: asyncio.Future[Any]) -> None:
    """Read a background task's outcome so it is never reported unretrieved."""

    if not task.cancelled():
        task.exception()


def _close_unpublished_provider(task: asyncio.Future[BaseWebSearchProvider]) -> None:
    """Close a candidate whose caller was cancelled before it arrived (R24a).

    ``asyncio.to_thread`` cannot stop the worker that is still constructing
    the provider; when the awaiting caller is cancelled the thread finishes
    anyway and nobody would own the new instance. This done callback takes
    that late result and closes it, exactly as the discard path on the loop
    closes a config-equal candidate.
    """

    if task.cancelled() or task.exception() is not None:
        return
    provider = task.result()
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        closing = provider.close()
        closing.close()
        return
    closer = loop.create_task(provider.close())
    closer.add_done_callback(_consume_task_result)


async def _build_provider_off_loop(
    settings: Settings, provider_id: str
) -> BaseWebSearchProvider:
    """Build the candidate on a worker thread; a cancelled caller closes it late.

    ``build_provider`` reads settings and credential files and imports the
    adapter package on first use (ddgs, primp and every adapter); none of it
    is event-loop work, so the build runs in a thread. The build task is
    shielded: cancelling the caller releases the caller at once, and the
    candidate the thread eventually returns is closed by
    :func:`_close_unpublished_provider` instead of leaking unpublished.
    """

    build = asyncio.ensure_future(
        asyncio.to_thread(build_provider, settings, provider_id)
    )
    try:
        return await asyncio.shield(build)
    except BaseException:
        build.add_done_callback(_close_unpublished_provider)
        raise


async def runtime_provider(
    settings: Settings, provider_id: str
) -> BaseWebSearchProvider:
    """Return the cached provider for ``provider_id``, rebuilding on config change.

    The candidate is built on a worker thread (R24a), so the first in-stream
    server web search no longer pays the cold adapter import and the
    per-search provider construction on the event loop. The cache lookup, the
    config-equality comparison, key-pool reuse and publication stay under
    ``_lock`` on the loop. A caller cancelled or failed before publication
    never leaves its candidate half-published: it is not in the cache and is
    closed here.
    """

    candidate = await _build_provider_off_loop(settings, provider_id)
    published = False
    try:
        async with _lock:
            cached = _cache.get(provider_id)
            if cached is not None and cached[0] == candidate.config:
                await candidate.close()
                return cached[1]
            if cached is not None:
                # Drop the stale entry before awaiting its close so a
                # cancellation mid-close cannot leave a closed provider
                # cached; the next call builds a fresh one.
                del _cache[provider_id]
                await cached[1].close()
            _cache[provider_id] = (candidate.config, candidate)
            published = True
            return candidate
    except BaseException:
        if not published:
            with contextlib.suppress(Exception):
                await candidate.close()
        raise


def cached_key_pool_snapshot(provider_id: str) -> dict[str, Any] | None:
    """Live KeyPool health for a cached provider; None when never used."""

    cached = _cache.get(provider_id)
    if cached is None:
        return None
    return cached[1].key_pool.snapshot()


def cached_key_pool_facts(provider_id: str) -> list[dict[str, Any]] | None:
    """Why each key of a cached provider is benched (7.113.0); None when never used."""

    cached = _cache.get(provider_id)
    if cached is None:
        return None
    return cached[1].key_pool.health_facts()


def reset_cached_pool_key(provider_id: str, index: int) -> bool | None:
    """Restore one key of a cached provider's pool; None when never used."""

    cached = _cache.get(provider_id)
    if cached is None:
        return None
    return cached[1].key_pool.reset_key(index)


async def reset_runtime_providers() -> None:
    """Close and drop every cached provider (tests, teardown)."""

    async with _lock:
        providers = [entry[1] for entry in _cache.values()]
        _cache.clear()
    for provider in providers:
        await provider.close()
