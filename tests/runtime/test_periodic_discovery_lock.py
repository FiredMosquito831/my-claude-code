"""F-ST-7a: the periodic discovery tick must not hold the replacement lock over the network.

``ProviderRuntimeManager.refresh_model_list_cache_periodic`` used to hold
``_replace_lock`` for the whole sweep, so an admin replace (and every other
lock user: refresh_provider_models, connected_provider_changed,
refresh_providers, close) waited behind the hourly sweep for as long as the
slowest provider took to answer. The tick now fetches outside the lock while
holding a lease on the generation it started against, takes the lock only for
the cache/record/publish/store section, and discards its result if that
generation is no longer current -- a stale result is never cached or published.
"""

import asyncio
import time
from typing import cast
from unittest.mock import AsyncMock, MagicMock

import pytest

from my_claude_code.application.model_metadata import ProviderModelInfo
from my_claude_code.application.ports import RequestRuntimePort
from my_claude_code.config.settings import Settings
from my_claude_code.providers.base import BaseProvider
from my_claude_code.providers.runtime import ProviderRuntime
from my_claude_code.runtime.provider_manager import ProviderRuntimeManager


def _settings(model: str, *, key: str = "test-key") -> Settings:
    return Settings().model_copy(
        update={
            "model": model,
            "model_mythos": None,
            "model_fable": None,
            "model_opus": None,
            "model_sonnet": None,
            "model_haiku": None,
            "model_vision": None,
            "model_fallbacks": None,
            "model_mythos_fallbacks": None,
            "model_fable_fallbacks": None,
            "model_opus_fallbacks": None,
            "model_sonnet_fallbacks": None,
            "model_haiku_fallbacks": None,
            "model_vision_fallbacks": None,
            "nvidia_nim_api_key": key,
            "opencode_free_tier_credential": "key",
        }
    )


class GatedListingRuntime(ProviderRuntime):
    """A runtime whose one provider's listing blocks until ``gate`` is set."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.entered = asyncio.Event()
        self.gate = asyncio.Event()
        self.cleanup_calls = 0
        self.provider = MagicMock()
        self.provider.list_model_infos = AsyncMock(side_effect=self._list_model_infos)
        self.provider.cleanup = AsyncMock()

    async def _list_model_infos(self) -> frozenset[ProviderModelInfo]:
        self.entered.set()
        await self.gate.wait()
        return frozenset({ProviderModelInfo("late-model")})

    def is_cached(self, provider_id: str) -> bool:
        return False

    def resolve_provider(self, provider_id: str) -> BaseProvider:
        return cast(BaseProvider, self.provider)

    async def cleanup(self) -> None:
        self.cleanup_calls += 1
        await self.provider.cleanup()


class RuntimeFactory:
    def __init__(self) -> None:
        self.runtimes: list[GatedListingRuntime] = []

    def __call__(self, settings: Settings) -> ProviderRuntime:
        runtime = GatedListingRuntime(settings)
        self.runtimes.append(runtime)
        return runtime


class RecordingPublisher:
    def __init__(self) -> None:
        self.events: list[str] = []

    def ensure_exists(self, runtime: RequestRuntimePort) -> None:
        self.events.append("ensure_exists")

    def publish(self, runtime: RequestRuntimePort) -> None:
        self.events.append("publish")

    async def ensure_exists_async(self, runtime: RequestRuntimePort) -> None:
        self.events.append("ensure_exists")

    async def publish_async(self, runtime: RequestRuntimePort) -> None:
        self.events.append("publish")


@pytest.mark.asyncio
async def test_an_admin_replace_completes_promptly_during_a_periodic_sweep_and_the_stale_result_is_discarded(
    monkeypatch,
) -> None:
    factory = RuntimeFactory()
    publisher = RecordingPublisher()
    manager = ProviderRuntimeManager(
        _settings("nvidia_nim/one"),
        runtime_factory=factory,
        model_catalog_publisher=publisher,
    )
    old = factory.runtimes[0]
    old.gate.clear()

    sweep = asyncio.create_task(manager.refresh_model_list_cache_periodic())
    await asyncio.wait_for(old.entered.wait(), timeout=5.0)
    assert manager.refresh_in_flight is True
    assert not sweep.done()

    # While the sweep is blocked in the slow upstream listing, an admin replace
    # completes at once -- it must not wait behind the network fetch.
    t0 = time.perf_counter()
    generation = await asyncio.wait_for(
        manager.replace(
            _settings("nvidia_nim/two"), commit=lambda: None, background_refresh=False
        ),
        timeout=2.0,
    )
    elapsed = time.perf_counter() - t0
    assert generation == 2
    assert elapsed < 1.0, f"replace waited behind the sweep: {elapsed:.2f} s"
    assert manager.current_settings().model == "nvidia_nim/two"
    # The old generation is still leased by the sweep: not cleaned up yet.
    assert old.cleanup_calls == 0
    events_after_replace = list(publisher.events)

    # The sweep's result raced the replacement: released now, it is stale and
    # is neither cached, recorded nor published.
    old.gate.set()
    result = await asyncio.wait_for(sweep, timeout=5.0)

    assert result.refreshed_provider_ids == ()
    assert result.failed_provider_ids == ()
    assert manager.last_catalogue_refresh_at is None
    assert "nvidia_nim" not in manager.cached_model_ids()
    assert publisher.events == events_after_replace
    # Now that the sweep released its lease the retired generation is closed.
    assert old.cleanup_calls == 1
    await manager.close()


@pytest.mark.asyncio
async def test_the_periodic_tick_still_caches_and_publishes_when_unchanged(
    monkeypatch,
) -> None:
    factory = RuntimeFactory()
    publisher = RecordingPublisher()
    manager = ProviderRuntimeManager(
        _settings("nvidia_nim/one"),
        runtime_factory=factory,
        model_catalog_publisher=publisher,
    )
    old = factory.runtimes[0]
    old.gate.set()
    old.entered.clear()

    result = await asyncio.wait_for(
        manager.refresh_model_list_cache_periodic(), timeout=5.0
    )

    assert result.refreshed_provider_ids == ("nvidia_nim",)
    assert manager.cached_model_ids() == {"nvidia_nim": frozenset({"late-model"})}
    assert manager.last_catalogue_refresh_at is not None
    assert publisher.events == ["publish"]
    await manager.close()


@pytest.mark.asyncio
async def test_a_periodic_tick_skips_while_the_background_sweep_is_running(
    monkeypatch,
) -> None:
    factory = RuntimeFactory()
    manager = ProviderRuntimeManager(
        _settings("nvidia_nim/one"),
        runtime_factory=factory,
    )
    old = factory.runtimes[0]
    old.gate.set()

    async def never_finishes(_provider_id: str) -> frozenset[ProviderModelInfo]:
        return frozenset({ProviderModelInfo("warm-model")})

    # A background refresh already in flight makes the tick a quiet skip.
    old.provider.list_model_infos = AsyncMock(side_effect=never_finishes)
    manager.start_model_list_refresh()
    assert manager.refresh_in_flight is True
    result = await manager.refresh_model_list_cache_periodic()
    assert result.refreshed_provider_ids == ()
    refresh_task = manager._refresh_task
    assert refresh_task is not None
    await refresh_task
    await manager.close()
