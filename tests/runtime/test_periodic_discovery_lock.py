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
from my_claude_code.runtime.discovery_timer import ProviderDiscoveryTimer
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


# --------------------------------------------------------------------------
# R10: per-provider refresh ordering and per-flight in-flight state
# --------------------------------------------------------------------------

STALE = frozenset({ProviderModelInfo("stale-model")})
NEWER = frozenset({ProviderModelInfo("new-model"), ProviderModelInfo("extra-model")})
STALE_IDS = frozenset({"stale-model"})
NEWER_IDS = frozenset({"new-model", "extra-model"})


class SequenceListingRuntime(ProviderRuntime):
    """Lists STALE for the first (gated) call, NEWER for every call after."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.entered = asyncio.Event()
        self.gate = asyncio.Event()
        self.calls = 0
        self.cleanup_calls = 0
        self.provider = MagicMock()
        self.provider.list_model_infos = AsyncMock(side_effect=self._list_model_infos)
        self.provider.cleanup = AsyncMock()

    async def _list_model_infos(self) -> frozenset[ProviderModelInfo]:
        self.calls += 1
        if self.calls == 1:
            self.entered.set()
            await self.gate.wait()
            return STALE
        return NEWER

    def is_cached(self, provider_id: str) -> bool:
        return False

    def resolve_provider(self, provider_id: str) -> BaseProvider:
        return cast(BaseProvider, self.provider)

    async def cleanup(self) -> None:
        self.cleanup_calls += 1
        await self.provider.cleanup()


class SequenceRuntimeFactory:
    def __init__(self) -> None:
        self.runtimes: list[SequenceListingRuntime] = []

    def __call__(self, settings: Settings) -> ProviderRuntime:
        runtime = SequenceListingRuntime(settings)
        self.runtimes.append(runtime)
        return runtime


@pytest.mark.asyncio
async def test_a_manual_refresh_in_the_same_generation_is_not_overwritten_by_a_stale_periodic_result() -> (
    None
):
    factory = SequenceRuntimeFactory()
    publisher = RecordingPublisher()
    manager = ProviderRuntimeManager(
        _settings("nvidia_nim/one"),
        runtime_factory=factory,
        model_catalog_publisher=publisher,
    )
    runtime = factory.runtimes[0]
    sweep = asyncio.create_task(manager.refresh_model_list_cache_periodic())
    await asyncio.wait_for(runtime.entered.wait(), timeout=5.0)

    manual = await asyncio.wait_for(manager.refresh_model_list_cache(), timeout=5.0)
    assert manual.refreshed_provider_ids == ("nvidia_nim",)
    assert manager.cached_model_ids() == {"nvidia_nim": NEWER_IDS}
    events_after_manual = list(publisher.events)
    assert events_after_manual

    runtime.gate.set()
    stale = await asyncio.wait_for(sweep, timeout=5.0)
    assert stale.refreshed_provider_ids == ()
    assert stale.failed_provider_ids == ()
    # The newer same-generation result survives the stale periodic sweep.
    assert manager.cached_model_ids() == {"nvidia_nim": NEWER_IDS}
    assert publisher.events == events_after_manual

    from my_claude_code.runtime.catalogue_store import (
        catalogue_scope_key,
        read_stored_catalogue,
    )

    stored = read_stored_catalogue(
        catalogue_scope_key(manager._model_cache.cached_scope())
    )
    assert stored is not None
    catalogues, _written_at = stored
    assert {info.model_id for info in catalogues["nvidia_nim"]} == set(NEWER_IDS)
    await manager.close()


@pytest.mark.asyncio
async def test_a_targeted_provider_refresh_is_not_overwritten_by_an_inflight_periodic_sweep() -> (
    None
):
    factory = SequenceRuntimeFactory()
    publisher = RecordingPublisher()
    manager = ProviderRuntimeManager(
        _settings("nvidia_nim/one"),
        runtime_factory=factory,
        model_catalog_publisher=publisher,
    )
    runtime = factory.runtimes[0]
    sweep = asyncio.create_task(manager.refresh_model_list_cache_periodic())
    await asyncio.wait_for(runtime.entered.wait(), timeout=5.0)

    targeted = await asyncio.wait_for(
        manager.refresh_provider_models("nvidia_nim"), timeout=5.0
    )
    assert targeted.refreshed_provider_ids == ("nvidia_nim",)
    assert manager.cached_model_ids() == {"nvidia_nim": NEWER_IDS}
    events_after_targeted = list(publisher.events)
    # A targeted refresh_providers call skips while the periodic sweep is in
    # flight (its flight token is still active).
    assert (
        await manager.refresh_providers(("nvidia_nim",))
    ).refreshed_provider_ids == ()

    runtime.gate.set()
    stale = await asyncio.wait_for(sweep, timeout=5.0)
    assert stale.refreshed_provider_ids == ()
    assert manager.cached_model_ids() == {"nvidia_nim": NEWER_IDS}
    assert publisher.events == events_after_targeted
    await manager.close()


@pytest.mark.asyncio
async def test_finishing_one_refresh_does_not_clear_another_refreshs_in_flight_state() -> (
    None
):
    factory = SequenceRuntimeFactory()
    manager = ProviderRuntimeManager(
        _settings("nvidia_nim/one"), runtime_factory=factory
    )
    runtime = factory.runtimes[0]
    sweep = asyncio.create_task(manager.refresh_model_list_cache_periodic())
    await asyncio.wait_for(runtime.entered.wait(), timeout=5.0)
    assert manager.refresh_in_flight is True

    manual = await asyncio.wait_for(manager.refresh_model_list_cache(), timeout=5.0)
    assert manual.refreshed_provider_ids == ("nvidia_nim",)
    # The manual refresh finished; the periodic sweep's own flight token is
    # still present, so the manager still reports a refresh in flight and the
    # tick / targeted entry points still skip.
    assert manager.refresh_in_flight is True
    assert (
        await manager.refresh_model_list_cache_periodic()
    ).refreshed_provider_ids == ()
    assert (
        await manager.refresh_providers(("nvidia_nim",))
    ).refreshed_provider_ids == ()

    runtime.gate.set()
    assert (await asyncio.wait_for(sweep, timeout=5.0)).refreshed_provider_ids == ()
    assert manager.refresh_in_flight is False
    await manager.close()


@pytest.mark.asyncio
async def test_a_periodic_tick_started_during_a_manual_refresh_is_skipped() -> None:
    factory = SequenceRuntimeFactory()
    manager = ProviderRuntimeManager(
        _settings("nvidia_nim/one"), runtime_factory=factory
    )
    runtime = factory.runtimes[0]
    manual_task = asyncio.create_task(manager.refresh_model_list_cache())
    await asyncio.wait_for(runtime.entered.wait(), timeout=5.0)
    assert manager.refresh_in_flight is True

    tick = await asyncio.wait_for(
        manager.refresh_model_list_cache_periodic(), timeout=5.0
    )
    assert tick.refreshed_provider_ids == ()
    assert not manual_task.done()

    runtime.gate.set()
    manual = await asyncio.wait_for(manual_task, timeout=5.0)
    assert manual.refreshed_provider_ids == ("nvidia_nim",)
    assert manager.cached_model_ids() == {"nvidia_nim": STALE_IDS}
    await manager.close()


class PerProviderRuntime(ProviderRuntime):
    """Distinct listing per provider; nvidia_nim's first call is gated."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.entered = asyncio.Event()
        self.gate = asyncio.Event()
        self.calls: dict[str, int] = {}
        self.providers: dict[str, MagicMock] = {}
        self.cleanup_calls = 0

    def _provider_for(self, provider_id: str) -> MagicMock:
        provider = self.providers.get(provider_id)
        if provider is None:
            provider = MagicMock()
            provider.cleanup = AsyncMock()

            async def _listing() -> frozenset[ProviderModelInfo]:
                return await self._list_model_infos(provider_id)

            provider.list_model_infos = AsyncMock(side_effect=_listing)
            self.providers[provider_id] = provider
        return provider

    async def _list_model_infos(self, provider_id: str) -> frozenset[ProviderModelInfo]:
        count = self.calls.get(provider_id, 0) + 1
        self.calls[provider_id] = count
        if provider_id == "nvidia_nim":
            if count == 1:
                self.entered.set()
                await self.gate.wait()
                return frozenset({ProviderModelInfo("stale-nim")})
            return frozenset(
                {ProviderModelInfo("new-nim"), ProviderModelInfo("extra-nim")}
            )
        return frozenset({ProviderModelInfo(f"{provider_id}-listed")})

    def is_cached(self, provider_id: str) -> bool:
        return False

    def resolve_provider(self, provider_id: str) -> BaseProvider:
        return cast(BaseProvider, self._provider_for(provider_id))

    async def cleanup(self) -> None:
        self.cleanup_calls += 1
        for provider in self.providers.values():
            await provider.cleanup()


@pytest.mark.asyncio
async def test_a_disjoint_provider_in_a_stale_periodic_sweep_is_still_published() -> (
    None
):
    runtimes: list[PerProviderRuntime] = []

    def factory(settings: Settings) -> ProviderRuntime:
        runtime = PerProviderRuntime(settings)
        runtimes.append(runtime)
        return runtime

    settings = _settings("nvidia_nim/one").model_copy(
        update={"groq_api_key": "test-key"}
    )
    publisher = RecordingPublisher()
    manager = ProviderRuntimeManager(
        settings, runtime_factory=factory, model_catalog_publisher=publisher
    )
    runtime = runtimes[0]
    sweep = asyncio.create_task(manager.refresh_model_list_cache_periodic())
    await asyncio.wait_for(runtime.entered.wait(), timeout=5.0)

    targeted = await asyncio.wait_for(
        manager.refresh_provider_models("nvidia_nim"), timeout=5.0
    )
    assert targeted.refreshed_provider_ids == ("nvidia_nim",)
    newer = frozenset({"new-nim", "extra-nim"})
    assert manager.cached_model_ids()["nvidia_nim"] == newer

    runtime.gate.set()
    stale = await asyncio.wait_for(sweep, timeout=5.0)
    # Per provider: the stale nvidia_nim outcome is superseded, while the
    # disjoint provider's result from the same sweep is still accepted.
    assert "nvidia_nim" not in stale.refreshed_provider_ids
    assert "groq" in stale.refreshed_provider_ids
    assert manager.cached_model_ids()["nvidia_nim"] == newer
    assert manager.cached_model_ids()["groq"] == frozenset({"groq-listed"})
    assert publisher.events.count("publish") >= 2
    await manager.close()


def _retry_timer(manager: ProviderRuntimeManager) -> ProviderDiscoveryTimer:
    return ProviderDiscoveryTimer(
        sweep=lambda skipped: None,
        interval_seconds=lambda: 3600.0,
        retry_providers=manager.refresh_providers,
    )


@pytest.mark.asyncio
async def test_a_due_transient_retry_runs_while_a_one_provider_refresh_is_in_flight() -> (
    None
):
    """PR555-C1: a one-provider refresh no longer drops a due transient retry."""

    factory = RuntimeFactory()
    manager = ProviderRuntimeManager(
        _settings("nvidia_nim/one"), runtime_factory=factory
    )
    runtime = factory.runtimes[0]
    refresh = asyncio.create_task(manager.refresh_provider_models("nvidia_nim"))
    await asyncio.wait_for(runtime.entered.wait(), timeout=5.0)
    # R10 still reports the flight, but it is not a sweep-level one.
    assert manager.refresh_in_flight is True

    timer = _retry_timer(manager)
    timer._retry_queue["nvidia_nim"] = (1, 0.0)
    retry = asyncio.create_task(timer.run_due_retries(now=time.time() + 1.0))
    for _ in range(20):
        await asyncio.sleep(0)
    # It waits on the replacement lock the one-provider refresh holds; the
    # due provider stays queued instead of being popped with an empty outcome.
    assert not retry.done()
    assert "nvidia_nim" in timer.pending_retries()
    assert manager.sweep_in_flight is False

    runtime.gate.set()
    done = await asyncio.wait_for(refresh, timeout=5.0)
    assert done.refreshed_provider_ids == ("nvidia_nim",)
    due = await asyncio.wait_for(retry, timeout=5.0)
    assert due.refreshed_provider_ids == ("nvidia_nim",)
    assert timer.pending_retries() == {}
    assert manager.refresh_in_flight is False
    assert manager.sweep_in_flight is False
    await manager.close()


@pytest.mark.asyncio
async def test_a_due_transient_retry_runs_while_a_connected_refresh_is_in_flight() -> (
    None
):
    """PR555-C1: a connected-account refresh no longer drops a due transient retry."""

    factory = RuntimeFactory()
    manager = ProviderRuntimeManager(
        _settings("nvidia_nim/one"), runtime_factory=factory
    )
    runtime = factory.runtimes[0]
    connected = asyncio.create_task(
        manager.connected_provider_changed("nvidia_nim", connected=True)
    )
    await asyncio.wait_for(runtime.entered.wait(), timeout=5.0)
    assert manager.refresh_in_flight is True

    timer = _retry_timer(manager)
    timer._retry_queue["nvidia_nim"] = (1, 0.0)
    retry = asyncio.create_task(timer.run_due_retries(now=time.time() + 1.0))
    for _ in range(20):
        await asyncio.sleep(0)
    assert not retry.done()
    assert "nvidia_nim" in timer.pending_retries()
    assert manager.sweep_in_flight is False

    runtime.gate.set()
    await asyncio.wait_for(connected, timeout=5.0)
    due = await asyncio.wait_for(retry, timeout=5.0)
    assert due.refreshed_provider_ids == ("nvidia_nim",)
    assert timer.pending_retries() == {}
    assert manager.refresh_in_flight is False
    await manager.close()


@pytest.mark.asyncio
async def test_a_periodic_sweep_in_flight_still_suppresses_targeted_retries() -> None:
    """PR555-C1: the sweep-level exclusion semantics are kept as they were."""

    factory = RuntimeFactory()
    manager = ProviderRuntimeManager(
        _settings("nvidia_nim/one"), runtime_factory=factory
    )
    runtime = factory.runtimes[0]
    sweep = asyncio.create_task(manager.refresh_model_list_cache_periodic())
    await asyncio.wait_for(runtime.entered.wait(), timeout=5.0)
    assert manager.refresh_in_flight is True

    timer = _retry_timer(manager)
    timer._retry_queue["nvidia_nim"] = (1, 0.0)
    due = await asyncio.wait_for(
        timer.run_due_retries(now=time.time() + 1.0), timeout=5.0
    )
    assert manager.sweep_in_flight is True
    assert due.refreshed_provider_ids == ()
    assert timer.pending_retries() == {}
    assert (
        await manager.refresh_providers(("nvidia_nim",))
    ).refreshed_provider_ids == ()

    runtime.gate.set()
    await asyncio.wait_for(sweep, timeout=5.0)
    assert manager.refresh_in_flight is False
    assert manager.sweep_in_flight is False
    await manager.close()
