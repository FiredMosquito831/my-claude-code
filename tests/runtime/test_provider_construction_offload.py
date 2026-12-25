"""F-START-1b: provider construction runs off the event loop, owned until it lands.

Before this change the discovery sweep and the configured-model validator built
their provider clients synchronously on the event loop: ``resolve_provider`` ->
``create_provider`` -> ``AsyncOpenAI(...)`` plus an ``httpx.AsyncClient`` and
the credential pool -- hundreds of milliseconds per provider and seconds for the
first one while the OpenAI SDK was cold. The measured startup freeze was 4.8 s
(one provider) and every request arriving in that window waited for the loop.

The tests pin the replacement shape:

* construction runs in a worker thread, and a 10 ms loop ticker keeps ticking
  while a slow constructor sleeps (mutation: call the resolver on the loop
  again -> the loop gap exceeds the bound);
* cancelling a sweep mid-construction waits for the worker to land before the
  generation lease is released, so the constructed provider is closed with its
  retired generation instead of leaking into a cleaned runtime (mutation: a
  plain ``to_thread`` await abandons the worker -> cleanup runs first and the
  provider is inserted after);
* the validator constructs off-loop too;
* two concurrent resolves of the same provider build one client (mutation:
  drop the per-runtime construction lock -> two constructions).
"""

import asyncio
import threading
import time
from typing import cast
from unittest.mock import AsyncMock, MagicMock

import pytest

from my_claude_code.application.model_metadata import ProviderModelInfo
from my_claude_code.config.model_refs import configured_chat_model_refs
from my_claude_code.config.settings import Settings
from my_claude_code.providers.base import BaseProvider
from my_claude_code.providers.runtime import ProviderRuntime
from my_claude_code.providers.runtime.offload import resolve_provider_off_loop
from my_claude_code.providers.runtime.validation import ConfiguredModelValidator
from my_claude_code.runtime.provider_manager import (
    ProviderRuntimeFactory,
    ProviderRuntimeManager,
)


def _settings(model: str = "nvidia_nim/one") -> Settings:
    # One provider world: every alias and fallback chain unset (``None`` --
    # ``configured_chat_model_refs`` reads any non-None string as a ref).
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


def _fake_provider() -> MagicMock:
    provider = MagicMock()
    provider.list_model_infos = AsyncMock(
        return_value=frozenset({ProviderModelInfo("one")})
    )
    provider.cleanup = AsyncMock()
    return provider


@pytest.mark.asyncio
async def test_resolve_provider_off_loop_runs_in_a_worker_thread() -> None:
    loop_thread = threading.get_ident()
    seen: list[int] = []

    def resolver(provider_id: str) -> str:
        seen.append(threading.get_ident())
        return f"provider:{provider_id}"

    assert await resolve_provider_off_loop(resolver, "nvidia_nim") == (
        "provider:nvidia_nim"
    )
    assert seen and seen[0] != loop_thread


@pytest.mark.asyncio
async def test_a_construction_error_propagates_unchanged() -> None:
    def resolver(_provider_id: str) -> str:
        raise RuntimeError("missing key")

    with pytest.raises(RuntimeError, match="missing key"):
        await resolve_provider_off_loop(resolver, "nvidia_nim")


class _SlowConstructionRuntime(ProviderRuntime):
    """Constructs one provider slowly in whichever thread resolves it."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.threads: list[int] = []
        self.visited: set[str] = set()
        self.started = threading.Event()
        self.release = threading.Event()
        self.delay = 0.0
        self.cleanup_calls = 0
        self.closed_providers = 0

    def resolve_provider(self, provider_id: str) -> BaseProvider:
        self.threads.append(threading.get_ident())
        if provider_id in self._providers:
            return self._providers[provider_id]
        self.visited.add(provider_id)
        self.started.set()
        assert self.release.wait(timeout=10.0)
        if self.delay:
            time.sleep(self.delay)
        with self._construction_lock:
            if provider_id not in self._providers:
                self._providers[provider_id] = cast(BaseProvider, _fake_provider())
            return self._providers[provider_id]

    async def cleanup(self) -> None:
        self.cleanup_calls += 1
        self.closed_providers = len(self._providers)
        await super().cleanup()


def _runtime_factory() -> tuple[list[_SlowConstructionRuntime], ProviderRuntimeFactory]:
    runtimes: list[_SlowConstructionRuntime] = []

    def factory(settings: Settings) -> ProviderRuntime:
        runtime = _SlowConstructionRuntime(settings)
        runtimes.append(runtime)
        return runtime

    return runtimes, factory


@pytest.mark.asyncio
async def test_the_discovery_sweep_constructs_providers_without_holding_the_loop() -> (
    None
):
    runtimes, factory = _runtime_factory()
    manager = ProviderRuntimeManager(_settings(), runtime_factory=factory)
    runtimes[0].release.set()
    runtimes[0].delay = 0.2
    loop_thread = threading.get_ident()

    gaps: list[float] = []

    async def ticker(stop: asyncio.Event) -> None:
        last = time.perf_counter()
        while not stop.is_set():
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            gaps.append((now - last - 0.01) * 1000.0)
            last = now

    stop = asyncio.Event()
    beat = asyncio.create_task(ticker(stop))
    try:
        # warm_referenced_model_cache acquires a lease and resolves the
        # configured model's provider through the discovery sweep.
        result = await manager.warm_referenced_model_cache()
    finally:
        stop.set()
        await beat
    await manager.close()

    assert result.refreshed_provider_ids == ("nvidia_nim",)
    assert runtimes[0].threads and all(t != loop_thread for t in runtimes[0].threads)
    # The constructor slept 0.2 s on the worker; the loop never held longer
    # than a tick. (A synchronous resolve on the loop would show a ~200 ms gap.)
    assert gaps, "the ticker never ran"
    assert max(gaps) < 100.0, f"loop was held during construction: {max(gaps):.0f} ms"


@pytest.mark.asyncio
async def test_cancelling_a_sweep_waits_for_the_worker_before_releasing_the_lease(
    monkeypatch,
) -> None:
    runtimes, factory = _runtime_factory()
    first = _settings("nvidia_nim/one")
    manager = ProviderRuntimeManager(first, runtime_factory=factory)
    runtime = runtimes[0]
    monkeypatch.setattr(
        "my_claude_code.providers.runtime.discovery.list_model_infos_with_fallback",
        AsyncMock(return_value=frozenset({ProviderModelInfo("one")})),
    )
    monkeypatch.setattr(
        "my_claude_code.providers.runtime.discovery.cache_enriched_model_infos",
        AsyncMock(return_value=()),
    )

    manager.start_model_list_refresh()
    refresh_task = manager._refresh_task
    assert refresh_task is not None
    assert await asyncio.to_thread(runtime.started.wait, 5.0)
    assert not refresh_task.done()

    replaced = asyncio.create_task(
        manager.replace(
            _settings("nvidia_nim/two"), commit=lambda: None, background_refresh=False
        )
    )
    # The cancellation cannot land until the worker lands: the worker is still
    # inside construction, so neither the sweep nor the replace has finished.
    await asyncio.sleep(0.1)
    assert not refresh_task.done()
    assert not replaced.done()
    assert runtime.cleanup_calls == 0
    assert manager.current_settings().model == "nvidia_nim/one"

    runtime.release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(refresh_task, timeout=5.0)
    assert await asyncio.wait_for(replaced, timeout=5.0) == 2
    # The provider the worker built landed in the retired generation *before*
    # it was cleaned up, and cleanup closed it with the rest of that generation.
    assert runtime.closed_providers == 1
    assert runtime.cleanup_calls == 1
    await manager.close()


@pytest.mark.asyncio
async def test_the_configured_model_validator_constructs_off_the_loop() -> None:
    loop_thread = threading.get_ident()
    settings = _settings("nvidia_nim/one")
    assert [ref.provider_id for ref in configured_chat_model_refs(settings)] == [
        "nvidia_nim"
    ]
    threads: list[int] = []

    def resolver(provider_id: str) -> BaseProvider:
        threads.append(threading.get_ident())
        return cast(BaseProvider, _fake_provider())

    validator = ConfiguredModelValidator(settings, resolver, _cache())
    await validator.validate_configured_models()
    assert threads and all(t != loop_thread for t in threads)


def _cache():
    from my_claude_code.providers.runtime.model_cache import ProviderModelCache

    return ProviderModelCache(("nvidia_nim",))


def test_concurrent_resolves_of_one_provider_build_one_client(monkeypatch) -> None:
    import my_claude_code.providers.runtime.runtime as runtime_module

    settings = _settings("nvidia_nim/one")
    built: list[str] = []
    go = threading.Barrier(2, timeout=5.0)

    def slow_create(provider_id: str, _settings: Settings) -> BaseProvider:
        time.sleep(0.1)
        built.append(provider_id)
        return cast(BaseProvider, _fake_provider())

    monkeypatch.setattr(runtime_module, "create_provider", slow_create)
    runtime = ProviderRuntime(settings)
    results: list[BaseProvider] = []

    def resolve() -> None:
        go.wait(timeout=5.0)
        results.append(runtime.resolve_provider("nvidia_nim"))

    threads = [threading.Thread(target=resolve) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)

    assert built == ["nvidia_nim"]
    assert len(results) == 2
    assert results[0] is results[1]


@pytest.mark.asyncio
async def test_a_cancelled_stop_bounds_the_wait_and_logs(monkeypatch) -> None:
    """With a stop requested, the wait is bounded and the abandon is logged.

    R04: this test pins the bound itself (the stop never hangs). The ownership
    that keeps a retired generation out of cleanup when a worker outlives the
    deadline is the caller's generation lease plus the runtime's pending-
    construction flight (``ProviderRuntime.pending_construction_count``),
    exercised through the real manager in the tests below; calling this helper
    directly holds no lease.
    """
    monkeypatch.setattr(
        "my_claude_code.providers.runtime.offload.stop_deadline",
        lambda: _ShortDeadline(),
    )
    release = threading.Event()
    started = threading.Event()

    def resolver(_provider_id: str) -> BaseProvider:
        started.set()
        release.wait(timeout=10.0)
        return cast(BaseProvider, _fake_provider())

    task = asyncio.ensure_future(resolve_provider_off_loop(resolver, "nvidia_nim"))
    await asyncio.to_thread(started.wait, 5.0)
    t0 = time.perf_counter()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5.0)
    elapsed = time.perf_counter() - t0
    release.set()
    assert elapsed < 2.0


class _ShortDeadline:
    requested = True

    def teardown_remaining(self) -> float:
        return 0.2


# --------------------------------------------------------------------------
# R09: per-provider construction flights, never one generation-wide lock
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resolving_an_unrelated_provider_does_not_wait_on_a_worker_constructor(
    monkeypatch,
) -> None:
    import my_claude_code.providers.runtime.runtime as runtime_module

    settings = _settings("nvidia_nim/one")
    started = threading.Event()
    release = threading.Event()
    built: list[str] = []

    def gated_create(provider_id: str, _settings: Settings) -> BaseProvider:
        built.append(provider_id)
        if provider_id == "nvidia_nim":
            started.set()
            assert release.wait(timeout=10.0)
        return cast(BaseProvider, _fake_provider())

    monkeypatch.setattr(runtime_module, "create_provider", gated_create)
    runtime = ProviderRuntime(settings)
    worker = asyncio.ensure_future(
        resolve_provider_off_loop(runtime.resolve_provider, "nvidia_nim")
    )
    assert await asyncio.to_thread(started.wait, 5.0)
    assert built == ["nvidia_nim"]

    # The unrelated provider B is built on its own flight while A's
    # constructor is still blocked in the worker thread. The probe thread is
    # bounded: an implementation with one generation-wide lock would leave it
    # waiting on A's constructor for as long as A is gated (failure), never
    # hang this test.
    result: list[BaseProvider] = []
    probe = threading.Thread(
        target=lambda: result.append(runtime.resolve_provider("groq")), daemon=True
    )
    probe.start()
    probe.join(timeout=5.0)
    assert not probe.is_alive(), "unrelated provider B waited on A's construction"
    assert result and result[0] is not None
    assert built == ["nvidia_nim", "groq"]
    assert not release.is_set()

    release.set()
    assert await asyncio.wait_for(worker, timeout=5.0) is not None
    assert runtime.is_cached("nvidia_nim")
    assert runtime.is_cached("groq")


@pytest.mark.asyncio
async def test_cached_provider_resolution_never_blocks_during_a_worker_constructor(
    monkeypatch,
) -> None:
    import my_claude_code.providers.runtime.runtime as runtime_module

    settings = _settings("nvidia_nim/one")
    started = threading.Event()
    release = threading.Event()

    def gated_create(provider_id: str, _settings: Settings) -> BaseProvider:
        if provider_id == "nvidia_nim":
            started.set()
            assert release.wait(timeout=10.0)
        return cast(BaseProvider, _fake_provider())

    monkeypatch.setattr(runtime_module, "create_provider", gated_create)
    runtime = ProviderRuntime(settings)
    cached = runtime.resolve_provider("groq")  # warm the cache first
    worker = asyncio.ensure_future(
        resolve_provider_off_loop(runtime.resolve_provider, "nvidia_nim")
    )
    assert await asyncio.to_thread(started.wait, 5.0)

    hits: list[BaseProvider] = []
    t0 = time.perf_counter()
    probe = threading.Thread(
        target=lambda: hits.append(runtime.resolve_provider("groq")), daemon=True
    )
    probe.start()
    probe.join(timeout=5.0)
    elapsed = time.perf_counter() - t0
    assert not probe.is_alive(), "a cached hit waited on a worker's constructor"
    assert hits == [cached]
    assert elapsed < 1.0
    assert not release.is_set()

    release.set()
    assert await asyncio.wait_for(worker, timeout=5.0) is not None


# --------------------------------------------------------------------------
# R04: the generation lease and cleanup follow an in-flight construction
# worker; a late landing is closed exactly once and never published
# --------------------------------------------------------------------------


class _SwitchDeadline:
    """A stop deadline a test requests itself and that reports a fixed bound."""

    def __init__(self, teardown_seconds: float = 0.05) -> None:
        self.requested = False
        self.teardown_seconds = teardown_seconds
        self.teardown_calls = 0
        self.on_teardown: object = None

    def request(self) -> None:
        self.requested = True

    def teardown_remaining(self) -> float:
        self.teardown_calls += 1
        if callable(self.on_teardown):
            self.on_teardown(self)
        return self.teardown_seconds


def _install_switch_deadline(
    monkeypatch: pytest.MonkeyPatch, deadline: _SwitchDeadline
) -> None:
    monkeypatch.setattr(
        "my_claude_code.providers.runtime.offload.stop_deadline", lambda: deadline
    )
    monkeypatch.setattr(
        "my_claude_code.runtime.provider_manager.stop_deadline", lambda: deadline
    )


class _RuntimeRecorder:
    """The manager's real ``ProviderRuntime`` factory, keeping each instance."""

    def __init__(self) -> None:
        self.runtimes: list[ProviderRuntime] = []

    def __call__(self, settings: Settings) -> ProviderRuntime:
        runtime = ProviderRuntime(settings)
        self.runtimes.append(runtime)
        return runtime


async def _wait_until(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("the expected condition was not reached in time")
        await asyncio.sleep(0.005)


@pytest.mark.asyncio
async def test_a_stop_deadline_expiry_does_not_close_a_generation_whose_construction_worker_is_still_running(
    monkeypatch,
) -> None:
    import my_claude_code.providers.runtime.runtime as runtime_module

    started = threading.Event()
    release = threading.Event()
    built: list[MagicMock] = []

    def gated_create(provider_id: str, _settings: Settings) -> BaseProvider:
        provider = _fake_provider()
        if provider_id == "nvidia_nim":
            built.append(provider)
            started.set()
            assert release.wait(timeout=10.0)
        return cast(BaseProvider, provider)

    monkeypatch.setattr(runtime_module, "create_provider", gated_create)
    deadline = _SwitchDeadline(0.05)
    _install_switch_deadline(monkeypatch, deadline)
    recorder = _RuntimeRecorder()
    manager = ProviderRuntimeManager(
        _settings("nvidia_nim/one"), runtime_factory=recorder
    )
    runtime = recorder.runtimes[0]

    manager.start_model_list_refresh()
    assert await asyncio.to_thread(started.wait, 5.0)
    generation = manager._current
    assert generation.active_leases == 1
    assert runtime.cached_providers() == {}
    assert built and built[0].cleanup.await_count == 0

    deadline.request()
    # The stop deadline expires while the worker is still inside the
    # constructor: close() must report the shutdown incomplete, never close
    # the generation underneath the worker, and never hang.
    with pytest.raises(RuntimeError, match="failed to close"):
        await asyncio.wait_for(manager.close(), timeout=5.0)
    assert not generation.closed
    assert not runtime._closed
    assert runtime.cached_providers() == {}
    assert runtime.pending_construction_count() == 1
    assert manager._closed is False
    assert built[0].cleanup.await_count == 0

    # The worker lands late: the provider is published into the still-owned
    # generation and closed with it, exactly once, even without a retry.
    release.set()
    await _wait_until(lambda: built[0].cleanup.await_count == 1 and generation.closed)
    assert built[0].cleanup.await_count == 1
    assert runtime.cached_providers() == {}
    assert runtime.has_pending_constructions() is False
    # The close was reported incomplete and stayed retryable.
    assert await asyncio.wait_for(manager.close(), timeout=5.0) is None
    assert manager._closed is True
    assert built[0].cleanup.await_count == 1


@pytest.mark.asyncio
async def test_a_construction_that_finishes_during_the_bounded_stop_wait_closes_once_and_completes(
    monkeypatch,
) -> None:
    import my_claude_code.providers.runtime.runtime as runtime_module

    started = threading.Event()
    release = threading.Event()
    built: list[MagicMock] = []

    def gated_create(provider_id: str, _settings: Settings) -> BaseProvider:
        provider = _fake_provider()
        if provider_id == "nvidia_nim":
            built.append(provider)
            started.set()
            assert release.wait(timeout=10.0)
        return cast(BaseProvider, provider)

    monkeypatch.setattr(runtime_module, "create_provider", gated_create)
    deadline = _SwitchDeadline(5.0)
    _install_switch_deadline(monkeypatch, deadline)
    recorder = _RuntimeRecorder()
    manager = ProviderRuntimeManager(
        _settings("nvidia_nim/one"), runtime_factory=recorder
    )
    runtime = recorder.runtimes[0]

    manager.start_model_list_refresh()
    assert await asyncio.to_thread(started.wait, 5.0)
    generation = manager._current
    deadline.request()
    close_task = asyncio.create_task(manager.close())
    await _wait_until(lambda: deadline.teardown_calls >= 1)
    assert not close_task.done()
    assert built[0].cleanup.await_count == 0

    release.set()
    assert await asyncio.wait_for(close_task, timeout=5.0) is None
    assert manager._closed is True
    assert generation.closed is True
    assert built[0].cleanup.await_count == 1
    assert runtime.cached_providers() == {}
    assert runtime.has_pending_constructions() is False


@pytest.mark.asyncio
async def test_a_worker_that_lands_after_its_generation_closed_is_closed_exactly_once(
    monkeypatch,
) -> None:
    import my_claude_code.providers.runtime.runtime as runtime_module

    settings = _settings("nvidia_nim/one")
    started = threading.Event()
    release = threading.Event()
    built: list[MagicMock] = []

    def gated_create(provider_id: str, _settings: Settings) -> BaseProvider:
        provider = _fake_provider()
        built.append(provider)
        started.set()
        assert release.wait(timeout=10.0)
        return cast(BaseProvider, provider)

    monkeypatch.setattr(runtime_module, "create_provider", gated_create)
    runtime = ProviderRuntime(settings)
    worker = asyncio.ensure_future(
        resolve_provider_off_loop(runtime.resolve_provider, "nvidia_nim")
    )
    assert await asyncio.to_thread(started.wait, 5.0)
    # The generation closes while the worker is still constructing.
    await runtime.cleanup()
    assert runtime.is_cached("nvidia_nim") is False
    assert built[0].cleanup.await_count == 0

    release.set()
    with pytest.raises(RuntimeError, match="closed"):
        await asyncio.wait_for(worker, timeout=5.0)
    await _wait_until(lambda: built[0].cleanup.await_count == 1)
    assert built[0].cleanup.await_count == 1
    assert runtime.cached_providers() == {}
    assert runtime.is_cached("nvidia_nim") is False
    assert runtime.has_pending_constructions() is False
    # A second cleanup closes nothing a second time.
    await runtime.cleanup()
    assert built[0].cleanup.await_count == 1
