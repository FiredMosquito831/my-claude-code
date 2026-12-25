"""F-START-1a: the OpenAI SDK is imported once, by one owner, never on the loop.

The defect (F-START-3, reproduced 2/2 on this env): a thread importing
``openai.resources`` while another touches ``AsyncOpenAI().models`` raises
``KeyError: 'openai.resources'`` or ``_DeadlockError``. The startup warmup
thread, the startup prewarm task and the discovery sweep all imported the SDK
independently; the sweep's import ran on the event loop and held it for seconds
(F-START-1).

``providers.openai_sdk`` is the single owner these tests pin: one importer of
the whole closure, every other caller waits (a thread on the event, the loop on
the shared single flight), cancellation never strands a waiter, and a failed
import settles the same way the old best-effort prewarm did.
"""

import asyncio
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from my_claude_code.providers import openai_sdk


@pytest.fixture
def fresh_sdk_state():
    openai_sdk.reset_openai_sdk_import_for_tests()
    yield
    openai_sdk.reset_openai_sdk_import_for_tests()


def test_other_threads_wait_for_the_one_owner_without_importing(
    monkeypatch, fresh_sdk_state
) -> None:
    started = threading.Event()
    release = threading.Event()
    calls: list[int] = []

    def fake_import() -> None:
        calls.append(threading.get_ident())
        started.set()
        assert release.wait(timeout=10.0)

    monkeypatch.setattr(openai_sdk, "_import_closure", fake_import)
    results: list[bool] = []
    threads = [
        threading.Thread(
            target=lambda: results.append(openai_sdk.ensure_openai_sdk_sync())
        )
        for _ in range(8)
    ]
    for thread in threads:
        thread.start()
    assert started.wait(timeout=5.0)
    # Give the other seven every chance to run their own import if they could.
    time.sleep(0.05)
    assert len(calls) == 1
    assert len(results) == 0
    release.set()
    for thread in threads:
        thread.join(timeout=5.0)
    assert results == [True] * 8
    assert len(calls) == 1
    assert openai_sdk.openai_sdk_ready() is True
    # Settled state is a fast path: no lock contention, no second import.
    assert openai_sdk.ensure_openai_sdk_sync() is True
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_the_loop_awaits_the_single_flight_without_being_held(
    monkeypatch, fresh_sdk_state
) -> None:
    calls: list[int] = []
    started = threading.Event()
    release = threading.Event()

    def fake_import() -> None:
        calls.append(threading.get_ident())
        started.set()
        release.wait(timeout=10.0)

    monkeypatch.setattr(openai_sdk, "_import_closure", fake_import)
    owner = asyncio.create_task(openai_sdk.ensure_openai_sdk())
    loop_thread = threading.get_ident()
    await asyncio.wait_for(asyncio.to_thread(started.wait), timeout=5.0)
    assert len(calls) == 1
    assert calls[0] != loop_thread
    waiter = asyncio.create_task(openai_sdk.ensure_openai_sdk())
    # A 10 ms ticker keeps ticking while the import is blocked: the loop is free.
    ticks = 0
    for _ in range(5):
        await asyncio.sleep(0.01)
        ticks += 1
    assert ticks == 5
    assert not owner.done()
    assert not waiter.done()
    release.set()
    assert await asyncio.wait_for(owner, timeout=5.0) is True
    assert await asyncio.wait_for(waiter, timeout=5.0) is True
    assert len(calls) == 1
    assert await openai_sdk.ensure_openai_sdk() is True
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_a_cancelled_waiter_does_not_strand_the_import_or_other_waiters(
    monkeypatch, fresh_sdk_state
) -> None:
    release = threading.Event()
    calls: list[int] = []

    def fake_import() -> None:
        calls.append(threading.get_ident())
        release.wait(timeout=10.0)

    monkeypatch.setattr(openai_sdk, "_import_closure", fake_import)
    owner = asyncio.create_task(openai_sdk.ensure_openai_sdk())
    await asyncio.sleep(0.05)
    doomed = asyncio.create_task(openai_sdk.ensure_openai_sdk())
    keeper = asyncio.create_task(openai_sdk.ensure_openai_sdk())
    await asyncio.sleep(0.02)
    doomed.cancel()
    with pytest.raises(asyncio.CancelledError):
        await doomed
    release.set()
    assert await asyncio.wait_for(owner, timeout=5.0) is True
    assert await asyncio.wait_for(keeper, timeout=5.0) is True
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_cancelling_the_owner_coroutine_lets_its_worker_settle_waiters(
    monkeypatch, fresh_sdk_state
) -> None:
    release = threading.Event()
    calls: list[int] = []

    def fake_import() -> None:
        calls.append(threading.get_ident())
        release.wait(timeout=10.0)

    monkeypatch.setattr(openai_sdk, "_import_closure", fake_import)
    owner = asyncio.create_task(openai_sdk.ensure_openai_sdk())
    await asyncio.sleep(0.05)
    waiter = asyncio.create_task(openai_sdk.ensure_openai_sdk())
    await asyncio.sleep(0.02)
    owner.cancel()
    with pytest.raises(asyncio.CancelledError):
        await owner
    release.set()
    assert await asyncio.wait_for(waiter, timeout=5.0) is True
    assert await asyncio.wait_for(openai_sdk.ensure_openai_sdk(), timeout=5.0) is True
    assert len(calls) == 1


def test_a_failed_import_is_settled_once_and_remembered(
    monkeypatch, fresh_sdk_state
) -> None:
    calls: list[int] = []

    def boom() -> None:
        calls.append(threading.get_ident())
        raise ImportError("openai is not installed")

    monkeypatch.setattr(openai_sdk, "_import_closure", boom)
    results: list[bool] = []
    threads = [
        threading.Thread(
            target=lambda: results.append(openai_sdk.ensure_openai_sdk_sync())
        )
        for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5.0)
    assert results == [False] * 4
    assert len(calls) == 1
    assert openai_sdk.ensure_openai_sdk_sync() is False
    assert len(calls) == 1


def test_a_failed_import_wakes_loop_waiters(monkeypatch, fresh_sdk_state) -> None:
    gate = threading.Event()

    def boom() -> None:
        gate.wait(timeout=5.0)
        raise ImportError("openai is not installed")

    monkeypatch.setattr(openai_sdk, "_import_closure", boom)

    async def run() -> bool:
        owner = asyncio.create_task(openai_sdk.ensure_openai_sdk())
        await asyncio.sleep(0.02)
        waiter = asyncio.create_task(openai_sdk.ensure_openai_sdk())
        await asyncio.sleep(0.02)
        gate.set()
        results = [
            await asyncio.wait_for(owner, timeout=5.0),
            await asyncio.wait_for(waiter, timeout=5.0),
        ]
        assert results == [False, False]
        return openai_sdk.openai_sdk_ready()

    assert asyncio.run(run()) is False


def test_the_warmup_prewarms_only_the_parent_while_the_constructor_uses_the_owner(
    monkeypatch, fresh_sdk_state
) -> None:
    from my_claude_code.providers.openai_chat import provider as provider_module
    from my_claude_code.runtime import warmup

    calls: list[str] = []
    monkeypatch.setattr(
        openai_sdk,
        "prewarm_openai_parent_sync",
        lambda: calls.append("parent") or True,
    )
    monkeypatch.setattr(
        openai_sdk,
        "ensure_openai_sdk_sync",
        lambda: calls.append("ensure") or True,
    )
    warmup._warm_openai_sdk()
    # The warmup step prewarms only the parent package: the resources closure
    # is not imported until an OpenAI-compatible client is actually built.
    assert calls == ["parent"]

    calls.clear()
    monkeypatch.setattr(
        provider_module, "ensure_openai_sdk_sync", lambda: calls.append("ctor") or True
    )
    # ``delitem`` on the module dict, not ``delattr``: the module's lazy
    # ``__getattr__`` would itself import the SDK while the patch is recording.
    monkeypatch.delitem(provider_module.__dict__, "AsyncOpenAI", raising=False)
    client_class = provider_module._async_openai_client_class()
    assert calls == ["ctor"]
    assert client_class is not None


def test_the_warmup_builds_the_request_indexes_before_the_sdk_import(
    monkeypatch,
) -> None:
    """F-START-1a: the shared SDK closure import must not delay the indexes.

    The warmup thread used to import the (then bare) SDK first; once its step
    became the full single-owner closure (openai + the resources tree), doing
    it first pushed the models.dev index build and Unicode tables past /health
    and the first routed request waited on them -- measured +0.6 to +0.9 s of
    first-request TTFB. The two cheap index builds go first.
    """

    from my_claude_code.runtime import warmup

    order: list[str] = []
    monkeypatch.setattr(
        warmup, "_warm_models_dev_indexes", lambda path: order.append("models_dev")
    )
    monkeypatch.setattr(
        warmup, "_warm_unicode_property_ranges", lambda: order.append("unicode")
    )
    monkeypatch.setattr(warmup, "_warm_openai_sdk", lambda: order.append("sdk"))
    warmup._warm(None)
    assert order == ["models_dev", "unicode", "sdk"]


@pytest.mark.asyncio
async def test_the_sdk_closure_prewarm_skips_a_no_provider_configuration(
    monkeypatch, fresh_sdk_state
) -> None:
    """Lazy where unneeded: a server with no provider to build skips the closure."""
    from my_claude_code.config.settings import Settings
    from my_claude_code.runtime import application as app_mod
    from my_claude_code.runtime.application import ApplicationRuntime
    from my_claude_code.runtime.provider_manager import ProviderRuntimeManager

    calls: list[str] = []

    async def fake_ensure() -> bool:
        calls.append("ensure")
        return True

    monkeypatch.setattr(app_mod, "ensure_openai_sdk", fake_ensure)
    # The suite sets NVIDIA_NIM_API_KEY in the process environment (conftest);
    # a configuration with no provider needs it gone as well as the aliases.
    monkeypatch.delenv("NVIDIA_NIM_API_KEY", raising=False)
    quiet_settings = Settings().model_copy(
        update={
            "opencode_free_tier_credential": "key",
            "nvidia_nim_api_key": None,
            "model": "opencode/muse-spark-1.3-contributor-free",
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
        }
    )
    quiet = ProviderRuntimeManager(quiet_settings)
    assert quiet.has_discoverable_providers() is False
    runtime = ApplicationRuntime(quiet, transcriber=None)
    await runtime._prewarm_sdk_import()
    assert calls == []
    await runtime.close()

    busy_settings = quiet_settings.model_copy(
        update={"nvidia_nim_api_key": "test-key", "model": "nvidia_nim/one"}
    )
    busy = ProviderRuntimeManager(busy_settings)
    assert busy.has_discoverable_providers() is True
    runtime_busy = ApplicationRuntime(busy, transcriber=None)
    await runtime_busy._prewarm_sdk_import()
    assert calls == ["ensure"]
    await runtime_busy.close()


_FRESH_PROBE = "\n".join(
    (
        "import asyncio, sys, threading",
        "from my_claude_code.providers import openai_sdk",
        "results = []",
        "def worker():",
        "    results.append(openai_sdk.ensure_openai_sdk_sync())",
        "threads = [threading.Thread(target=worker) for _ in range(6)]",
        "for t in threads:",
        "    t.start()",
        "async def main():",
        "    ready = await openai_sdk.ensure_openai_sdk()",
        "    from openai import AsyncOpenAI",
        "    client = AsyncOpenAI(api_key='sk-test', base_url='http://127.0.0.1:9/v1')",
        "    models = client.models",
        "    completions = client.chat.completions",
        "    return ready, type(models).__name__, type(completions).__name__",
        "outcome = asyncio.run(main())",
        "for t in threads:",
        "    t.join()",
        "assert outcome[0] is True, outcome",
        "assert all(results), results",
        "assert 'openai.resources.models' in sys.modules",
        "assert 'openai.resources.chat.completions.completions' in sys.modules",
        "print('OK', len(results))",
    )
)


@pytest.mark.local_serial
def test_a_fresh_process_imports_the_closure_once_and_never_races_client_models() -> (
    None
):
    """Reproduces the F-START-3 race in a fresh interpreter, then proves it gone.

    Six threads call the sync entry while the loop awaits the async entry and
    then touches ``client.models`` and ``client.chat.completions`` -- the exact
    concurrent-import pattern that raised ``KeyError: 'openai.resources'`` /
    ``_DeadlockError`` 2/2 before the single owner existed.
    """

    completed = subprocess.run(
        [sys.executable, "-c", _FRESH_PROBE],
        capture_output=True,
        check=False,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
    assert completed.stdout.strip() == "OK 6"


# --------------------------------------------------------------------------
# R03: the owner outlives its waiter, and a start failure is retryable
# --------------------------------------------------------------------------


async def _wait_for_event(event: threading.Event, timeout: float = 5.0) -> None:
    """Wait for a worker-set Event without queueing on the default executor."""
    deadline = time.monotonic() + timeout
    while not event.is_set():
        if time.monotonic() >= deadline:
            raise AssertionError("the worker event was not set in time")
        await asyncio.sleep(0.002)


def _sync_truth_in_thread() -> list[bool]:
    results: list[bool] = []
    thread = threading.Thread(
        target=lambda: results.append(openai_sdk.ensure_openai_sdk_sync()),
        daemon=True,
    )
    thread.start()
    thread.join(timeout=5.0)
    assert not thread.is_alive(), "the sync caller is still blocked"
    return results


@pytest.mark.asyncio
async def test_a_queued_owner_cancelled_before_its_worker_starts_still_settles_later_callers(
    monkeypatch, fresh_sdk_state
) -> None:
    """A saturated executor + a cancellation while queued must not strand."""
    loop = asyncio.get_running_loop()
    pool = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(pool)
    entered = threading.Event()
    release = threading.Event()
    calls: list[int] = []

    def occupy() -> None:
        entered.set()
        assert release.wait(timeout=10.0)

    def fake_import() -> None:
        calls.append(threading.get_ident())

    monkeypatch.setattr(openai_sdk, "_import_closure", fake_import)
    occupied = loop.run_in_executor(None, occupy)
    await _wait_for_event(entered)
    owner = asyncio.create_task(openai_sdk.ensure_openai_sdk())
    for _ in range(500):
        if openai_sdk._OWNER_CLAIMED:
            break
        await asyncio.sleep(0.002)
    assert openai_sdk._OWNER_CLAIMED is True
    # The work item is queued behind the blocker, not started.
    assert calls == []
    owner.cancel()
    with pytest.raises(asyncio.CancelledError):
        await owner
    release.set()
    await occupied
    assert await asyncio.wait_for(openai_sdk.ensure_openai_sdk(), timeout=5.0) is True
    assert _sync_truth_in_thread() == [True]
    assert len(calls) == 1
    pool.shutdown(wait=True)


@pytest.mark.asyncio
async def test_a_cancelled_owner_before_submit_never_strands_sync_callers(
    monkeypatch, fresh_sdk_state
) -> None:
    calls: list[int] = []
    monkeypatch.setattr(
        openai_sdk, "_import_closure", lambda: calls.append(threading.get_ident())
    )
    owner = asyncio.create_task(openai_sdk.ensure_openai_sdk())
    owner.cancel()  # cancelled before its first step: nothing claimed or queued
    with pytest.raises(asyncio.CancelledError):
        await owner
    assert calls == []
    assert openai_sdk._OWNER_CLAIMED is False
    assert _sync_truth_in_thread() == [True]
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_an_import_that_raises_after_the_owner_was_cancelled_still_settles_everyone(
    monkeypatch, fresh_sdk_state
) -> None:
    loop = asyncio.get_running_loop()
    pool = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(pool)
    entered = threading.Event()
    release = threading.Event()
    calls: list[int] = []

    def occupy() -> None:
        entered.set()
        assert release.wait(timeout=10.0)

    def failing_import() -> None:
        calls.append(threading.get_ident())
        raise ImportError("openai is not installed")

    monkeypatch.setattr(openai_sdk, "_import_closure", failing_import)
    occupied = loop.run_in_executor(None, occupy)
    await _wait_for_event(entered)
    owner = asyncio.create_task(openai_sdk.ensure_openai_sdk())
    for _ in range(500):
        if openai_sdk._OWNER_CLAIMED:
            break
        await asyncio.sleep(0.002)
    assert openai_sdk._OWNER_CLAIMED is True
    owner.cancel()
    with pytest.raises(asyncio.CancelledError):
        await owner
    release.set()
    await occupied
    assert _sync_truth_in_thread() == [False]
    assert await asyncio.wait_for(openai_sdk.ensure_openai_sdk(), timeout=5.0) is False
    assert len(calls) == 1
    pool.shutdown(wait=True)


@pytest.mark.asyncio
async def test_a_cancelled_waiter_does_not_remove_the_owners_settlement(
    monkeypatch, fresh_sdk_state
) -> None:
    started = threading.Event()
    release = threading.Event()
    calls: list[int] = []

    def fake_import() -> None:
        calls.append(threading.get_ident())
        started.set()
        assert release.wait(timeout=10.0)

    monkeypatch.setattr(openai_sdk, "_import_closure", fake_import)
    owner = asyncio.create_task(openai_sdk.ensure_openai_sdk())
    await _wait_for_event(started)
    doomed = asyncio.create_task(openai_sdk.ensure_openai_sdk())
    keeper = asyncio.create_task(openai_sdk.ensure_openai_sdk())
    for _ in range(500):
        if len(openai_sdk._WAITERS) >= 3:
            break
        await asyncio.sleep(0.002)
    assert len(openai_sdk._WAITERS) == 3
    doomed.cancel()
    with pytest.raises(asyncio.CancelledError):
        await doomed
    # The cancelled waiter removed only its own entry: the owner's and the
    # keeper's wait are still registered and still receive the settlement.
    assert len(openai_sdk._WAITERS) == 2
    release.set()
    assert await asyncio.wait_for(owner, timeout=5.0) is True
    assert await asyncio.wait_for(keeper, timeout=5.0) is True
    assert len(calls) == 1
    assert openai_sdk._WAITERS == []


@pytest.mark.asyncio
async def test_an_owner_that_cannot_start_releases_the_claim_for_a_later_attempt(
    monkeypatch, fresh_sdk_state
) -> None:
    """Executor shutdown before submit: wake waiters False, release ownership."""
    loop = asyncio.get_running_loop()
    closed_pool = ThreadPoolExecutor(max_workers=1)
    closed_pool.shutdown(wait=True)
    loop.set_default_executor(closed_pool)
    calls: list[int] = []
    monkeypatch.setattr(
        openai_sdk, "_import_closure", lambda: calls.append(threading.get_ident())
    )
    # The owner cannot be submitted: every waiter wakes with False and the
    # claim is released, so a later caller is not stranded by the failed start.
    assert await asyncio.wait_for(openai_sdk.ensure_openai_sdk(), timeout=5.0) is False
    assert openai_sdk._OWNER_CLAIMED is False
    assert openai_sdk._DONE.is_set() is False
    assert calls == []
    worker = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(worker)
    assert await asyncio.wait_for(openai_sdk.ensure_openai_sdk(), timeout=5.0) is True
    assert len(calls) == 1
    worker.shutdown(wait=True)
