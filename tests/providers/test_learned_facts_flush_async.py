"""R02: the learned-facts flush from the event loop must not block the loop.

``LearnedFactStore.flush()`` is synchronous: on the event loop it waited on a
``threading.Event`` (bounded to 2 s by WP8) whenever a debounced write was in
flight or queued behind a saturated executor, freezing every concurrent
request (measured: 2.015 s at the product default). ``flush_async`` is the
loop-facing path: it awaits the write already in flight through the loop,
serialises writers with ``_write_lock``, snapshots only inside that serialised
step and persists on a worker thread; the store owns the write future, so a
cancelled caller cannot drop a persistence that already started. ``close()``
keeps its unbounded await and performs the final write off the loop.

Synthetic ``FAKE_VALUE``/model ids only; deterministic handshakes (events and
call_soon pulses), no sleeps for ordering.
"""

import asyncio
import itertools
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from my_claude_code.providers.media.media_probe import MediaProbeFact, MediaProbeOutcome
from my_claude_code.providers.recovery import store as store_module
from my_claude_code.providers.recovery.facts import (
    FACT_MEDIA_PARAM_REQUIRED,
    FACT_OUTPUT_CAP,
    LearnedFact,
)
from my_claude_code.providers.recovery.store import LearnedFactStore
from my_claude_code.providers.runtime.capability_probes import (
    DEFAULT_PROBES,
    CapabilityProbeOutcome,
)
from my_claude_code.runtime import application as application_module
from my_claude_code.runtime.application import ApplicationRuntime


def _models_on_disk(path: Path) -> list[str]:
    document = json.loads(path.read_text(encoding="utf-8"))
    return sorted(row["model_id"] for row in document["facts"])


async def _wait_for_event(
    event: threading.Event, message: str, seconds: float = 10.0
) -> None:
    deadline = time.monotonic() + seconds
    while not event.is_set():
        assert time.monotonic() < deadline, message
        await asyncio.sleep(0.005)


async def _settled_store(store: LearnedFactStore, seconds: float = 10.0) -> None:
    deadline = time.monotonic() + seconds
    while True:
        task = store._flush_task
        if task is None or task.done():
            return
        assert time.monotonic() < deadline, "the debounce task never finished"
        await asyncio.sleep(0.01)


async def _flush_on_the_loop(store: LearnedFactStore) -> bool:
    """The loop-facing flush.

    On the fix that is ``flush_async``. On v8.96.14, where only the synchronous
    ``flush()`` existed, this helper drives it on the loop -- the defect -- so
    the red proof fails on behaviour (a held loop, a wrong bool) instead of on
    a missing attribute.
    """

    flush_async = getattr(store, "flush_async", None)
    if flush_async is not None:
        return await flush_async()
    return store.flush()


@pytest.mark.asyncio
async def test_a_flush_on_the_loop_does_not_block_the_loop_while_the_worker_is_gated(
    tmp_path, monkeypatch
) -> None:
    """RED on v8.96.14: flush() on the loop waited out the scaled bound."""
    path = tmp_path / "learned_facts.json"
    original_persist = store_module._persist_facts
    lock = threading.Lock()
    calls: list[list[str]] = []
    active = 0
    overlap: list[int] = []
    first_entered = threading.Event()
    first_release = threading.Event()
    second_entered = threading.Event()
    second_release = threading.Event()

    def gated_persist(target: Path, facts: tuple[LearnedFact, ...]) -> bool | None:
        nonlocal active
        models = sorted(fact.model_id for fact in facts)
        with lock:
            calls.append(models)
            active += 1
            overlap.append(active)
            index = len(calls)
        try:
            if index == 1:
                first_entered.set()
                assert first_release.wait(10.0), (
                    "the test never released the first write"
                )
            elif index == 2:
                second_entered.set()
                assert second_release.wait(10.0), (
                    "the test never released the flush's own write"
                )
            return original_persist(target, facts)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(store_module, "_persist_facts", gated_persist)
    store = LearnedFactStore(
        path=path, flush_debounce_seconds=0.01, flush_wait_seconds=0.2
    )
    store.record("custom_x", "m1", FACT_OUTPUT_CAP, 4096)
    await _wait_for_event(first_entered, "the debounced write never started")
    store.record("custom_x", "m2", FACT_OUTPUT_CAP, 2048)

    loop = asyncio.get_running_loop()
    pulse0_seen = threading.Event()
    pulse1_seen = threading.Event()
    blocked_second = threading.Event()
    pulse0_at: list[float] = []
    returned_at: list[float] = []

    def pulse0() -> None:
        pulse0_at.append(time.monotonic())
        pulse0_seen.set()
        first_release.set()

    def pulse1() -> None:
        pulse1_seen.set()
        second_release.set()

    def watch_second_gate() -> None:
        if not second_entered.wait(10.0):
            return
        loop.call_soon_threadsafe(pulse1)
        if not pulse1_seen.wait(1.5):
            blocked_second.set()
            second_release.set()

    watcher = threading.Thread(target=watch_second_gate, daemon=True)
    watcher.start()

    async def timed_flush() -> bool:
        result = await _flush_on_the_loop(store)
        returned_at.append(time.monotonic())
        return result

    flush_task = asyncio.create_task(timed_flush())
    loop.call_soon(pulse0)
    written = await asyncio.wait_for(flush_task, timeout=15.0)
    watcher.join(10.0)

    assert written is True
    assert pulse0_seen.is_set()
    assert pulse0_at[0] <= returned_at[0], (
        "the loop was held while the worker was gated"
    )
    assert pulse1_seen.is_set() and not blocked_second.is_set(), (
        "the flush's own write ran on the event loop"
    )
    assert max(overlap) == 1, f"overlapping writes: {calls}"
    assert calls == [["m1"], ["m1", "m2"]]
    assert _models_on_disk(path) == ["m1", "m2"]
    assert list(tmp_path.glob("*fcc-tmp*")) == []
    await _settled_store(store)


@pytest.mark.asyncio
async def test_a_flush_queued_behind_a_saturated_executor_keeps_the_loop_free(
    tmp_path, monkeypatch
) -> None:
    """RED on v8.96.14: the queued to_thread write could not start; loop held."""
    path = tmp_path / "learned_facts.json"
    loop = asyncio.get_running_loop()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="c1b-flush")
    loop.set_default_executor(executor)
    blocker_entered = threading.Event()
    blocker_release = threading.Event()

    def blocker() -> None:
        blocker_entered.set()
        assert blocker_release.wait(15.0), "the test never released the blocker"

    blocker_future = loop.run_in_executor(None, blocker)
    try:
        await _wait_for_event(
            blocker_entered, "the blocker never occupied the executor"
        )
        store = LearnedFactStore(
            path=path, flush_debounce_seconds=0.01, flush_wait_seconds=0.2
        )
        store.record("custom_x", "m1", FACT_OUTPUT_CAP, 4096)
        deadline = time.monotonic() + 10.0
        while store._write_in_flight is None:
            assert time.monotonic() < deadline, "the debounced write was never started"
            await asyncio.sleep(0.005)
        store.record("custom_x", "m2", FACT_OUTPUT_CAP, 2048)

        pulse_seen = threading.Event()
        pulse_at: list[float] = []
        returned_at: list[float] = []

        def pulse() -> None:
            pulse_at.append(time.monotonic())
            pulse_seen.set()
            blocker_release.set()

        async def timed_flush() -> bool:
            result = await _flush_on_the_loop(store)
            returned_at.append(time.monotonic())
            return result

        flush_task = asyncio.create_task(timed_flush())
        loop.call_soon(pulse)
        written = await asyncio.wait_for(flush_task, timeout=15.0)

        assert written is True
        assert pulse_seen.is_set()
        assert pulse_at[0] <= returned_at[0], (
            "the loop was held while the executor was saturated"
        )
        assert _models_on_disk(path) == ["m1", "m2"]
        assert list(tmp_path.glob("*fcc-tmp*")) == []
        await _settled_store(store)
    finally:
        blocker_release.set()
        await blocker_future
        executor.shutdown(wait=True)


@pytest.mark.asyncio
async def test_two_concurrent_flushes_and_the_debounced_write_never_install_an_older_snapshot(
    tmp_path, monkeypatch
) -> None:
    """The #513 ordering guarantee, now across awaited writers."""
    path = tmp_path / "learned_facts.json"
    original_persist = store_module._persist_facts
    lock = threading.Lock()
    log: list[list[str]] = []
    active = 0
    max_active = 0
    first_entered = threading.Event()
    first_release = threading.Event()
    second_entered = threading.Event()
    second_release = threading.Event()

    def gated_persist(target: Path, facts: tuple[LearnedFact, ...]) -> bool | None:
        nonlocal active, max_active
        models = sorted(fact.model_id for fact in facts)
        with lock:
            log.append(models)
            active += 1
            max_active = max(max_active, active)
            index = len(log)
        try:
            if index == 1:
                first_entered.set()
                assert first_release.wait(10.0), (
                    "the test never released the debounced write"
                )
            elif index == 2:
                second_entered.set()
                assert second_release.wait(10.0), (
                    "the test never released the first flush's write"
                )
            return original_persist(target, facts)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(store_module, "_persist_facts", gated_persist)
    store = LearnedFactStore(
        path=path, flush_debounce_seconds=0.01, flush_wait_seconds=0.2
    )
    store.record("custom_x", "m1", FACT_OUTPUT_CAP, 4096)
    await _wait_for_event(first_entered, "the debounced write never started")
    store.record("custom_x", "m2", FACT_OUTPUT_CAP, 2048)

    first = asyncio.create_task(store.flush_async())
    for _ in range(5):
        await asyncio.sleep(0)
    first_release.set()
    await _wait_for_event(second_entered, "the first flush's write never started")
    store.record("custom_x", "m3", FACT_OUTPUT_CAP, 1024)
    second = asyncio.create_task(store.flush_async())
    for _ in range(5):
        await asyncio.sleep(0)
    second_release.set()

    results = await asyncio.wait_for(asyncio.gather(first, second), timeout=15.0)
    assert results == [True, True]
    assert max_active == 1, f"overlapping writes: {log}"
    assert log == [["m1"], ["m1", "m2"], ["m1", "m2", "m3"]]
    for older, newer in itertools.pairwise(log):
        assert set(older) <= set(newer), (older, newer)
    assert _models_on_disk(path) == ["m1", "m2", "m3"]
    assert list(tmp_path.glob("*fcc-tmp*")) == []
    await _settled_store(store)


@pytest.mark.asyncio
async def test_a_cancelled_flush_caller_does_not_drop_a_committed_fact(
    tmp_path, monkeypatch
) -> None:
    path = tmp_path / "learned_facts.json"
    original_persist = store_module._persist_facts
    entered = threading.Event()
    release = threading.Event()

    def gated_persist(target: Path, facts: tuple[LearnedFact, ...]) -> bool | None:
        entered.set()
        assert release.wait(10.0), "the test never released the worker"
        return original_persist(target, facts)

    monkeypatch.setattr(store_module, "_persist_facts", gated_persist)
    store = LearnedFactStore(
        path=path, flush_debounce_seconds=0.0, flush_wait_seconds=0.2
    )
    store.record("custom_x", "m1", FACT_OUTPUT_CAP, 4096)
    store.record("custom_x", "m2", FACT_OUTPUT_CAP, 2048)

    flush_task = asyncio.create_task(store.flush_async())
    await _wait_for_event(entered, "the flush's write never started")
    flush_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await flush_task

    write = store._write_in_flight
    assert write is not None, "the cancelled caller took the store's write with it"
    release.set()
    await asyncio.wait({write})
    assert _models_on_disk(path) == ["m1", "m2"]
    assert list(tmp_path.glob("*fcc-tmp*")) == []
    # The store kept ownership: the newest facts are durable and the next
    # flush reports so instead of finding them dirty.
    assert await store.flush_async() is True


@pytest.mark.asyncio
async def test_close_persists_the_newest_snapshot_off_the_loop(
    tmp_path, monkeypatch
) -> None:
    path = tmp_path / "learned_facts.json"
    original_persist = store_module._persist_facts
    lock = threading.Lock()
    calls: list[list[str]] = []
    first_entered = threading.Event()
    first_release = threading.Event()
    second_entered = threading.Event()
    second_release = threading.Event()

    def gated_persist(target: Path, facts: tuple[LearnedFact, ...]) -> bool | None:
        models = sorted(fact.model_id for fact in facts)
        with lock:
            calls.append(models)
            index = len(calls)
        if index == 1:
            first_entered.set()
            assert first_release.wait(10.0), (
                "the test never released the debounced write"
            )
        elif index == 2:
            second_entered.set()
            assert second_release.wait(10.0), "the test never released the close write"
        return original_persist(target, facts)

    monkeypatch.setattr(store_module, "_persist_facts", gated_persist)
    store = LearnedFactStore(
        path=path, flush_debounce_seconds=0.01, flush_wait_seconds=0.2
    )
    store.record("custom_x", "m1", FACT_OUTPUT_CAP, 4096)
    await _wait_for_event(first_entered, "the debounced write never started")
    store.record("custom_x", "m2", FACT_OUTPUT_CAP, 2048)

    loop = asyncio.get_running_loop()
    pulse1_seen = threading.Event()
    pulse2_seen = threading.Event()
    blocked_second = threading.Event()

    def pulse1() -> None:
        pulse1_seen.set()
        first_release.set()

    def pulse2() -> None:
        pulse2_seen.set()
        second_release.set()

    def watch_second_gate() -> None:
        if not second_entered.wait(10.0):
            return
        loop.call_soon_threadsafe(pulse2)
        if not pulse2_seen.wait(1.5):
            blocked_second.set()
            second_release.set()

    watcher = threading.Thread(target=watch_second_gate, daemon=True)
    watcher.start()

    # A cancelled async flush must not stop close's final write.
    cancelled = asyncio.create_task(store.flush_async())
    for _ in range(3):
        await asyncio.sleep(0)
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled

    close_task = asyncio.create_task(store.close())
    loop.call_soon(pulse1)
    await asyncio.wait_for(close_task, timeout=15.0)
    watcher.join(10.0)

    assert pulse1_seen.is_set() and pulse2_seen.is_set()
    assert not blocked_second.is_set(), "close wrote on the event loop"
    assert calls == [["m1"], ["m1", "m2"]]
    assert _models_on_disk(path) == ["m1", "m2"]
    assert list(tmp_path.glob("*fcc-tmp*")) == []


@pytest.mark.asyncio
async def test_a_failed_write_on_the_async_path_stays_dirty_and_retryable(
    tmp_path, monkeypatch, caplog
) -> None:
    path = tmp_path / "learned_facts.json"
    store = LearnedFactStore(path=path, flush_debounce_seconds=0.0)
    store.record("custom_x", "m1", FACT_OUTPUT_CAP, 4096)
    calls: list[Path] = []
    original_write = store_module.write_json_document_atomically_if_changed

    def failing_once(target: Path, document: dict[str, Any]) -> bool:
        calls.append(target)
        if len(calls) == 1:
            raise PermissionError(13, "simulated: another process holds the file")
        return original_write(target, document)

    monkeypatch.setattr(
        store_module, "write_json_document_atomically_if_changed", failing_once
    )

    assert await store.flush_async() is False
    assert not path.exists()
    assert store._dirty is True
    assert await store.flush_async() is True
    assert store._dirty is False
    assert _models_on_disk(path) == ["m1"]
    assert list(tmp_path.glob("*fcc-tmp*")) == []
    warnings = [
        record
        for record in caplog.records
        if "LEARNED FACTS: cannot write" in record.getMessage()
    ]
    assert len(warnings) == 1, "one failed write, one log line"


# ------------------------- the two admin probe call sites (Q12) ------------


class _RecordingFactStore:
    def __init__(self) -> None:
        self.recorded: list[tuple[str, str, str, Any]] = []
        self.flush_async_called = 0
        self.sync_flush_called = 0

    def record(
        self,
        provider_id: str,
        model_id: str,
        fact_kind: str,
        value: Any,
        *,
        source: str = "",
        detail: str = "",
        evidence: str = "",
    ) -> LearnedFact | None:
        self.recorded.append((provider_id, model_id, fact_kind, value))
        return None

    async def flush_async(self) -> bool:
        self.flush_async_called += 1
        return True

    def flush(self) -> bool:
        self.sync_flush_called += 1
        raise AssertionError("sync flush() was called on the event loop")

    def all_facts(self) -> tuple[LearnedFact, ...]:
        return ()


def _bare_runtime(store: _RecordingFactStore) -> ApplicationRuntime:
    runtime = object.__new__(ApplicationRuntime)
    runtime.__dict__["_learned_facts"] = store
    runtime.__dict__["provider_manager"] = SimpleNamespace(
        current_settings=lambda: SimpleNamespace(model_probe_new_models=False),
        cached_prefixed_model_infos=lambda: (),
        openrouter_live_catalogue=lambda: None,
        litellm_model_catalogue=lambda: None,
    )
    runtime.__dict__["_probe_target"] = lambda provider_id: (
        "https://fake.invalid",
        "FAKE_KEY_VALUE",
        SimpleNamespace(refused="", proxy=None, label=None),
    )
    return runtime


@pytest.mark.asyncio
async def test_probe_provider_capabilities_awaits_the_async_flush_and_keeps_its_payload(
    monkeypatch,
) -> None:
    outcome = CapabilityProbeOutcome(
        probe="output_cap",
        model="m1",
        status="learned",
        value=2048,
        detail="max_tokens cap 2048",
        probed_at="2026-01-01T00:00:00+00:00",
    )

    async def fake_probe_model_capabilities(
        base_url: str,
        api_key: str,
        model: str,
        *,
        probes: tuple[str, ...],
        proxy: Any = None,
    ) -> tuple[CapabilityProbeOutcome, ...]:
        return (outcome,)

    async def fake_probe_client_identity(*args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(
        application_module, "probe_model_capabilities", fake_probe_model_capabilities
    )
    monkeypatch.setattr(
        application_module, "probe_client_identity", fake_probe_client_identity
    )
    store = _RecordingFactStore()
    runtime = _bare_runtime(store)
    runtime.__dict__["cached_model_ids"] = lambda: {"custom_x": frozenset({"m1"})}

    payload = await runtime.probe_provider_capabilities("custom_x")

    assert store.flush_async_called == 1
    assert store.sync_flush_called == 0
    assert store.recorded == [("custom_x", "m1", "output_cap", 2048)]
    assert payload == {
        "provider_id": "custom_x",
        "status": "probed",
        "detail": "",
        "models": ["m1"],
        "probes": list(DEFAULT_PROBES),
        "results": [outcome.as_payload()],
    }


@pytest.mark.asyncio
async def test_probe_media_model_dialects_awaits_the_async_flush_and_keeps_its_payload(
    monkeypatch,
) -> None:
    outcome = MediaProbeOutcome(
        operation="image_generate",
        status="learned",
        surface_key="fake-surface",
        detail="ok",
        probed_at="2026-01-01T00:00:00+00:00",
        confirmed_surfaces=("fake-surface",),
        facts=(
            MediaProbeFact(
                fact_kind=FACT_MEDIA_PARAM_REQUIRED,
                value=True,
                detail="size",
                evidence="FAKE_EVIDENCE",
            ),
        ),
    )

    async def fake_probe_media_operation_dialect(
        base_url: str,
        api_key: str,
        model_id: str,
        operation: str,
        candidate_surfaces: tuple[Any, ...],
        *,
        proxy: Any = None,
    ) -> MediaProbeOutcome:
        return outcome

    registry = SimpleNamespace(
        all_descriptors=lambda: {
            "custom_x": SimpleNamespace(media_surfaces=("image_generate",))
        }
    )
    monkeypatch.setattr(application_module, "get_provider_registry", lambda: registry)
    monkeypatch.setattr(
        application_module,
        "resolve_media_capability_profile",
        lambda model_ref, inputs: SimpleNamespace(),
    )
    monkeypatch.setattr(
        application_module,
        "resolve_media_endpoint_ladder",
        lambda *args, **kwargs: SimpleNamespace(candidates=()),
    )
    monkeypatch.setattr(
        application_module,
        "effective_surfaces_for",
        lambda surfaces, operation: surfaces,
    )
    monkeypatch.setattr(application_module, "current_media_overrides", lambda: {})
    monkeypatch.setattr(
        application_module,
        "probe_media_operation_dialect",
        fake_probe_media_operation_dialect,
    )
    store = _RecordingFactStore()
    runtime = _bare_runtime(store)

    payload = await runtime.probe_media_model_dialects(
        "custom_x/m1", operations=("image_generate",)
    )

    assert store.flush_async_called == 1
    assert store.sync_flush_called == 0
    assert store.recorded == [("custom_x", "m1", FACT_MEDIA_PARAM_REQUIRED, True)]
    assert payload == {
        "model_ref": "custom_x/m1",
        "provider_id": "custom_x",
        "model_id": "m1",
        "status": "learned",
        "detail": "image_generate: ok",
        "operations": ["image_generate"],
        "results": [outcome.as_payload()],
        "learned_count": 1,
        "probed_at": "2026-01-01T00:00:00+00:00",
    }
