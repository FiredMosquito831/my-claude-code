"""R24a: the web search runtime provider is built off the event loop.

``api.web_tools.search_providers.runtime_provider`` used to call
``websearch.registry.build_provider`` synchronously on the event loop. That
build imports the adapter package on first use (all 17 adapters, ddgs and
primp: ~54 modules / ~73 ms cold measured in #551) and reads settings and
credential files, so the first in-stream server web search stalled every
other coroutine. The candidate is now built with ``asyncio.to_thread``; the
cache lookup, config-equality comparison, key-pool reuse and publication
stay under ``_lock`` on the loop. A caller cancelled before publication has
its candidate closed instead of leaked.
"""

import asyncio
import threading
import time

import pytest

from my_claude_code.api.web_tools import search_providers
from my_claude_code.api.web_tools.search_providers import (
    cached_key_pool_snapshot,
    reset_runtime_providers,
    runtime_provider,
)
from my_claude_code.config.settings import Settings
from my_claude_code.websearch.base import WebSearchProviderConfig


@pytest.fixture(autouse=True)
def _forget_cached_providers():
    asyncio.run(reset_runtime_providers())
    yield
    asyncio.run(reset_runtime_providers())


def _config(keys: tuple[str, ...] = ("key-a",)) -> WebSearchProviderConfig:
    return WebSearchProviderConfig(
        api_keys=keys,
        credential_rotation="single",
        base_url=None,
        proxy=None,
        http_timeout=20.0,
    )


class _FakeProvider:
    def __init__(self, config: WebSearchProviderConfig) -> None:
        self.config = config
        self.close_calls = 0

    async def close(self) -> None:
        self.close_calls += 1


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def test_the_candidate_is_built_on_a_worker_thread_not_the_loop(monkeypatch) -> None:
    seen: list[tuple[bool, bool]] = []
    real_build = search_providers.build_provider

    def spy(settings: Settings, provider_id: str):
        seen.append(
            (_on_event_loop(), threading.current_thread() is threading.main_thread())
        )
        return real_build(settings, provider_id)

    monkeypatch.setattr(search_providers, "build_provider", spy)

    async def scenario() -> str:
        provider = await runtime_provider(Settings(), "ddgs")
        provider_id = provider.PROVIDER_ID
        await reset_runtime_providers()
        return provider_id

    assert asyncio.run(scenario()) == "ddgs"
    assert seen == [(False, False)]


async def _beat(gaps: list[float], stop: asyncio.Event, interval: float) -> None:
    last = time.perf_counter()
    while not stop.is_set():
        await asyncio.sleep(interval)
        now = time.perf_counter()
        gaps.append((now - last - interval) * 1000.0)
        last = now


@pytest.mark.asyncio
async def test_a_slow_provider_build_does_not_hold_the_event_loop(
    monkeypatch,
) -> None:
    real_build = search_providers.build_provider
    mark = {"slow": False}

    def maybe_slow_build(settings: Settings, provider_id: str):
        if mark["slow"]:
            time.sleep(0.4)
        return real_build(settings, provider_id)

    monkeypatch.setattr(search_providers, "build_provider", maybe_slow_build)
    settings = Settings()

    async def scenario() -> float:
        # Warm the one-off first build, then make every build slow.
        first = await runtime_provider(settings, "ddgs")
        assert first.PROVIDER_ID == "ddgs"
        mark["slow"] = True
        best_gap = float("inf")
        for _ in range(3):
            gaps: list[float] = []
            stop = asyncio.Event()
            heartbeat = asyncio.create_task(_beat(gaps, stop, 0.01))
            await asyncio.sleep(0.05)
            again = await runtime_provider(settings, "ddgs")
            assert again is first
            await asyncio.sleep(0.03)
            stop.set()
            await heartbeat
            best_gap = min(best_gap, max(gaps))
        await reset_runtime_providers()
        return best_gap

    # Exclude the latency of starting the worker pool on the very first call:
    # the warm build above already did that.
    best_gap = await scenario()
    assert best_gap < 250.0, f"loop stalled {best_gap:.1f} ms building a provider"


@pytest.mark.asyncio
async def test_config_equality_reuses_the_cached_provider_and_key_pool() -> None:
    settings = Settings.model_validate({"EXA_API_KEY": "exa-fake-aaaa1111bbbb"})
    first = await runtime_provider(settings, "exa")
    again = await runtime_provider(settings, "exa")
    assert again is first
    assert cached_key_pool_snapshot("exa") == first.key_pool.snapshot()

    changed = Settings.model_validate({"EXA_API_KEY": "exa-fake-cccc2222dddd"})
    replacement = await runtime_provider(changed, "exa")
    assert replacement is not first
    assert replacement.config == search_providers._cache["exa"][0]
    assert cached_key_pool_snapshot("exa") == replacement.key_pool.snapshot()


@pytest.mark.asyncio
async def test_a_caller_cancelled_during_the_build_leaves_no_candidate(
    monkeypatch,
) -> None:
    started = threading.Event()
    release = threading.Event()
    built: list[_FakeProvider] = []
    config = _config()

    def slow_build(settings: Settings, provider_id: str) -> _FakeProvider:
        started.set()
        assert release.wait(10.0), "test never released the build"
        provider = _FakeProvider(config)
        built.append(provider)
        return provider

    monkeypatch.setattr(search_providers, "build_provider", slow_build)
    task = asyncio.create_task(runtime_provider(Settings(), "ddgs"))
    try:
        assert await asyncio.to_thread(started.wait, 10.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # Cancellation published nothing, and the candidate was not built yet.
        assert search_providers._cache == {}
        assert built == []
        release.set()
        for _ in range(200):
            if built and built[0].close_calls == 1:
                break
            await asyncio.sleep(0.01)
    finally:
        release.set()

    assert len(built) == 1
    assert built[0].close_calls == 1
    assert search_providers._cache == {}


@pytest.mark.asyncio
async def test_cancellation_while_waiting_for_the_lock_closes_the_candidate(
    monkeypatch,
) -> None:
    built: list[_FakeProvider] = []
    config = _config()

    def build(settings: Settings, provider_id: str) -> _FakeProvider:
        provider = _FakeProvider(config)
        built.append(provider)
        return provider

    monkeypatch.setattr(search_providers, "build_provider", build)
    await search_providers._lock.acquire()
    try:
        task = asyncio.create_task(runtime_provider(Settings(), "ddgs"))
        for _ in range(200):
            if built:
                break
            await asyncio.sleep(0.005)
        assert built, "the build never ran"
        # One more turn: the build completed and the task is now waiting on
        # the cache lock this test holds.
        await asyncio.sleep(0.02)
        assert search_providers._cache == {}
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert search_providers._cache == {}
        assert built[0].close_calls == 1
    finally:
        search_providers._lock.release()
