"""F-ST-7b: ``_cancel_refresh`` is bounded by the stop deadline, never unleased.

``ProviderRuntimeManager._cancel_refresh`` awaited ``asyncio.gather(task)``
with no timeout: a background refresh task that took long to finish after
cancellation (a slow shielded cleanup) held replace()/close() indefinitely.
The fix bounds the wait by the shared teardown deadline once a stop has been
requested, logs when the task outlives it, and leaves the task's own
generation lease holding its generation out of cleanup -- and
``_refresh_generation`` discards the fetched results if the generation was
retired or the runtime is closing by the time the fetch lands, so a task
abandoned at the deadline never publishes into a retired generation.

Ordinary operation (no stop requested) deliberately keeps the unbounded wait:
there is no deadline to bound against, and waiting is what makes a replace
deterministic.
"""

import asyncio
import time
from typing import cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from my_claude_code.config.settings import Settings
from my_claude_code.core.stop_deadline import stop_deadline
from my_claude_code.providers.base import BaseProvider
from my_claude_code.providers.runtime import ProviderRuntime
from my_claude_code.providers.runtime.discovery import (
    FetchedModelLists,
    ProviderModelDiscovery,
)
from my_claude_code.runtime.provider_manager import ProviderRuntimeManager


def _settings(model: str = "nvidia_nim/one") -> Settings:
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
            "nvidia_nim_api_key": "test-key",
            "opencode_free_tier_credential": "key",
        }
    )


class _Runtime(ProviderRuntime):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.cleanup_calls = 0
        self.provider = MagicMock()
        self.provider.cleanup = AsyncMock()

    def is_cached(self, provider_id: str) -> bool:
        return False

    def resolve_provider(self, provider_id: str) -> BaseProvider:
        return cast(BaseProvider, self.provider)

    async def cleanup(self) -> None:
        self.cleanup_calls += 1
        await self.provider.cleanup()


class _Publisher:
    def __init__(self) -> None:
        self.events: list[str] = []

    def ensure_exists(self, runtime: object) -> None:
        self.events.append("ensure_exists")

    def publish(self, runtime: object) -> None:
        self.events.append("publish")

    async def ensure_exists_async(self, runtime: object) -> None:
        self.events.append("ensure_exists")

    async def publish_async(self, runtime: object) -> None:
        self.events.append("publish")


def _stubborn_fetch(entered: asyncio.Event, release: asyncio.Event):
    """A fetch whose cancellation is followed by a slow shielded cleanup."""

    async def fetch(
        self: ProviderModelDiscovery, provider_ids: object
    ) -> FetchedModelLists:
        entered.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            await release.wait()
        return FetchedModelLists(outcomes=(), previous_ids={})

    return fetch


def _manager(
    publisher: _Publisher | None = None,
) -> tuple[ProviderRuntimeManager, list[_Runtime]]:
    runtimes: list[_Runtime] = []

    def factory(settings: Settings) -> ProviderRuntime:
        runtime = _Runtime(settings)
        runtimes.append(runtime)
        return runtime

    manager = ProviderRuntimeManager(
        _settings(),
        runtime_factory=factory,
        model_catalog_publisher=publisher,
    )
    return manager, runtimes


@pytest.mark.asyncio
async def test_a_replace_without_a_stop_waits_for_the_cancelled_refresh_to_finish(
    monkeypatch,
) -> None:
    manager, _runtimes = _manager()
    entered = asyncio.Event()
    release = asyncio.Event()
    monkeypatch.setattr(
        ProviderModelDiscovery, "fetch_model_lists", _stubborn_fetch(entered, release)
    )
    manager.start_model_list_refresh()
    await asyncio.wait_for(entered.wait(), timeout=5.0)

    replace = asyncio.create_task(
        manager.replace(
            _settings("nvidia_nim/two"), commit=lambda: None, background_refresh=False
        )
    )
    await asyncio.sleep(0.1)
    assert not replace.done()
    release.set()
    assert await asyncio.wait_for(replace, timeout=5.0) == 2
    await manager.close()


@pytest.mark.asyncio
async def test_cancel_refresh_is_bounded_by_the_stop_deadline_and_logs(
    monkeypatch,
) -> None:
    manager, _runtimes = _manager()
    entered = asyncio.Event()
    release = asyncio.Event()
    monkeypatch.setattr(
        ProviderModelDiscovery, "fetch_model_lists", _stubborn_fetch(entered, release)
    )
    manager.start_model_list_refresh()
    refresh_task = manager._refresh_task
    assert refresh_task is not None
    await asyncio.wait_for(entered.wait(), timeout=5.0)

    stop_deadline().request(1.0)
    monkeypatch.setattr(type(stop_deadline()), "teardown_remaining", lambda _self: 0.2)
    with patch("my_claude_code.runtime.provider_manager.logger.warning") as warning:
        t0 = time.perf_counter()
        await asyncio.wait_for(manager._cancel_refresh(), timeout=5.0)
        elapsed = time.perf_counter() - t0

    assert elapsed < 1.0, f"cancel waited {elapsed:.2f} s past the bound"
    assert warning.called
    assert "graceful shutdown budget" in warning.call_args.args[0]
    # The abandoned task still holds its generation lease.
    assert manager._current.active_leases == 1
    release.set()
    await asyncio.wait_for(asyncio.gather(refresh_task, return_exceptions=True), 5.0)
    assert manager._current.active_leases == 0
    await manager.close()


@pytest.mark.asyncio
async def test_an_abandoned_task_cannot_publish_into_its_retired_generation(
    monkeypatch,
) -> None:
    publisher = _Publisher()
    manager, runtimes = _manager(publisher)
    old = runtimes[0]
    entered = asyncio.Event()
    release = asyncio.Event()
    monkeypatch.setattr(
        ProviderModelDiscovery, "fetch_model_lists", _stubborn_fetch(entered, release)
    )
    manager.start_model_list_refresh()
    refresh_task = manager._refresh_task
    assert refresh_task is not None
    await asyncio.wait_for(entered.wait(), timeout=5.0)

    stop_deadline().request(1.0)
    monkeypatch.setattr(type(stop_deadline()), "teardown_remaining", lambda _self: 0.2)
    assert (
        await asyncio.wait_for(
            manager.replace(
                _settings("nvidia_nim/two"),
                commit=lambda: None,
                background_refresh=False,
            ),
            timeout=5.0,
        )
        == 2
    )
    # Retired, but leased by the abandoned sweep: not cleaned up.
    assert old.cleanup_calls == 0
    events_after_replace = list(publisher.events)
    last_refresh_after_replace = manager.last_catalogue_refresh_at

    release.set()
    await asyncio.wait_for(asyncio.gather(refresh_task, return_exceptions=True), 5.0)

    # The rescued fetch landed on a retired generation: discarded, never
    # published; then the lease release closed the retired generation once.
    assert publisher.events == events_after_replace
    assert manager.last_catalogue_refresh_at == last_refresh_after_replace
    assert old.cleanup_calls == 1
    await manager.close()
