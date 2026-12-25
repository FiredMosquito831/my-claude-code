"""The learned-facts flush and the event loop that records facts (7.72.1).

The debounced flush writes on a worker thread, and the loop that records and
forgets facts keeps running while it does. Before 7.72.1 the worker iterated
the live dictionary, so a fact learned mid-flush raised "dictionary changed
size during iteration" inside a task nobody awaited -- and the flush had
already cleared the dirty flag, so that write was simply never made. A write
that failed on disk cleared it the same way.

Each case drives the interleaving it is about on purpose rather than hoping a
sleep lines it up, except the last one, which is the bounded stress run the
deterministic cases are the explanation for.
"""

import asyncio
import json
import sys
import threading
import time
from pathlib import Path

import pytest
from loguru import logger

from my_claude_code.providers.recovery import store as store_module
from my_claude_code.providers.recovery.facts import FACT_OUTPUT_CAP, LearnedFact
from my_claude_code.providers.recovery.store import LearnedFactStore

STORE_LOGGER = "my_claude_code.providers.recovery.store"


def _models_on_disk(path: Path) -> list[str]:
    document = json.loads(path.read_text(encoding="utf-8"))
    return sorted(row["model_id"] for row in document["facts"])


async def _settled(store: LearnedFactStore, seconds: float = 10.0) -> asyncio.Task:
    """The store's debounce task once it has finished, whichever way it did."""

    deadline = time.monotonic() + seconds
    while True:
        task = store._flush_task
        if task is not None and task.done():
            return task
        assert time.monotonic() < deadline, "the flush never finished"
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_a_fact_learned_mid_flush_breaks_nothing_and_is_written_next(
    tmp_path, monkeypatch
) -> None:
    """The loop records a fact while a worker is half-way through rendering.

    Injected, not timed: the first row rendered off the loop thread hands the
    loop one ``record`` and waits for it to finish before rendering the rest.
    """

    path = tmp_path / "learned_facts.json"
    store = LearnedFactStore(path=path, flush_debounce_seconds=0.01)
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    learned = threading.Event()
    fired: list[int] = []
    original_as_row = LearnedFact.as_row

    def learn_on_the_loop() -> None:
        store.record("custom_x", "m3", FACT_OUTPUT_CAP, 1024)
        learned.set()

    def as_row_while_the_loop_learns(self: LearnedFact) -> dict:
        if not fired and threading.get_ident() != loop_thread:
            fired.append(threading.get_ident())
            loop.call_soon_threadsafe(learn_on_the_loop)
            assert learned.wait(5.0), "the loop never ran the injected record"
        return original_as_row(self)

    written: list[list[str]] = []
    original_write = store_module.write_json_document_atomically_if_changed

    def recording_write(target: Path, document: dict) -> bool:
        written.append(sorted(row["model_id"] for row in document["facts"]))
        return original_write(target, document)

    monkeypatch.setattr(LearnedFact, "as_row", as_row_while_the_loop_learns)
    monkeypatch.setattr(
        store_module, "write_json_document_atomically_if_changed", recording_write
    )

    store.record("custom_x", "m1", FACT_OUTPUT_CAP, 4096)
    store.record("custom_x", "m2", FACT_OUTPUT_CAP, 2048)
    task = await _settled(store)

    assert fired, "the hook never ran off the loop: the flush did not use a worker"
    assert task.exception() is None
    # The first write is exactly the snapshot the loop took -- not a mix of
    # before and after -- and the fact learned during it is the next write.
    assert written == [["m1", "m2"], ["m1", "m2", "m3"]]
    assert _models_on_disk(path) == ["m1", "m2", "m3"]


def test_a_failed_write_keeps_the_fact_for_the_next_flush(
    tmp_path, monkeypatch, caplog
) -> None:
    path = tmp_path / "learned_facts.json"
    store = LearnedFactStore(path=path, flush_debounce_seconds=0.0)
    store.record("custom_x", "m1", FACT_OUTPUT_CAP, 4096)
    calls: list[Path] = []
    original_write = store_module.write_json_document_atomically_if_changed

    def failing_once(target: Path, document: dict) -> bool:
        calls.append(target)
        if len(calls) == 1:
            raise PermissionError(13, "simulated: another process holds the file")
        return original_write(target, document)

    monkeypatch.setattr(
        store_module, "write_json_document_atomically_if_changed", failing_once
    )

    assert store.flush() is False
    assert not path.exists()
    # Still owed: the next flush writes the same fact rather than finding
    # nothing to do.
    assert store.flush() is True
    assert _models_on_disk(path) == ["m1"]
    warnings = [
        record
        for record in caplog.records
        if "LEARNED FACTS: cannot write" in record.getMessage()
    ]
    assert len(warnings) == 1, "one failed write, one log line"


@pytest.mark.asyncio
async def test_a_failed_debounced_write_ends_quietly_and_is_written_at_close(
    tmp_path, monkeypatch
) -> None:
    path = tmp_path / "learned_facts.json"
    store = LearnedFactStore(path=path, flush_debounce_seconds=0.01)
    calls: list[Path] = []
    original_write = store_module.write_json_document_atomically_if_changed

    def failing_once(target: Path, document: dict) -> bool:
        calls.append(target)
        if len(calls) == 1:
            raise PermissionError(13, "simulated: another process holds the file")
        return original_write(target, document)

    monkeypatch.setattr(
        store_module, "write_json_document_atomically_if_changed", failing_once
    )

    store.record("custom_x", "m1", FACT_OUTPUT_CAP, 4096)
    task = await _settled(store)

    assert task.exception() is None
    assert not path.exists()
    await store.close()
    assert _models_on_disk(path) == ["m1"]


@pytest.mark.asyncio
async def test_two_seconds_of_learning_beside_flushing_never_breaks_a_flush(
    tmp_path,
) -> None:
    """The stress run: the loop churns facts while flushes run back to back.

    Bounded at two seconds and stopped at the first broken flush. The switch
    interval is lowered for the run so the worker and the loop trade the
    interpreter often, which is what makes two seconds enough.
    """

    path = tmp_path / "learned_facts.json"
    store = LearnedFactStore(path=path, flush_debounce_seconds=0.001)
    seeds = [f"seed{index:04d}" for index in range(2000)]
    for model in seeds:
        store.record("custom_x", model, FACT_OUTPUT_CAP, 4096)

    broken: list[BaseException] = []
    churned = 0
    previous_interval = sys.getswitchinterval()
    logger.disable(STORE_LOGGER)
    sys.setswitchinterval(1e-5)
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            task = store._flush_task
            if task is not None and task.done() and not task.cancelled():
                exc = task.exception()
                if exc is not None:
                    broken.append(exc)
                    break
            # A fact in and out again: the dictionary changes size twice.
            store.record("custom_x", f"churn{churned}", FACT_OUTPUT_CAP, 1)
            store.forget("custom_x", f"churn{churned}")
            churned += 1
            await asyncio.sleep(0)
    finally:
        sys.setswitchinterval(previous_interval)
        logger.enable(STORE_LOGGER)

    await store.close()
    assert broken == [], f"a flush broke after {churned} churns: {broken[0]!r}"
    assert churned > 0
    assert _models_on_disk(path) == seeds


def _release_after_the_flush_has_had_its_chance(
    flush_called: threading.Event,
    flush_returned: threading.Event,
    release_worker: threading.Event,
) -> None:
    """Free the gated worker, never before an unserialized flush wrote first.

    With the serialization the flush cannot return while the worker holds its
    older snapshot, so this waits out the grace and frees it. Without it the
    flush returns while the worker is still gated; freeing the worker then
    makes the older document land last, which is the failure both cases are
    about.
    """

    assert flush_called.wait(10.0), "the flush was never called"
    flush_returned.wait(1.0)
    release_worker.set()


@pytest.mark.asyncio
async def test_a_flush_during_a_debounced_write_waits_and_installs_the_newest(
    tmp_path, monkeypatch
) -> None:
    """The worker is half-way through its write when the loop flushes.

    The worker is held on its own thread, so an unserialized flush would write
    its newer document immediately and the worker would then install its older
    one over it -- exactly the torn-corpus path the fix closes. R02: the
    loop-facing flush is ``flush_async``; the oracle is unchanged.
    """

    path = tmp_path / "learned_facts.json"
    store = LearnedFactStore(path=path, flush_debounce_seconds=0.01)
    loop_thread = threading.get_ident()
    worker_inside = threading.Event()
    release_worker = threading.Event()
    writes: list[list[str]] = []
    original_write = store_module.write_json_document_atomically_if_changed

    def gated_write(target: Path, document: dict) -> bool:
        models = sorted(row["model_id"] for row in document["facts"])
        writes.append(models)
        if threading.get_ident() != loop_thread:
            worker_inside.set()
            assert release_worker.wait(10.0), "the worker was never released"
        return original_write(target, document)

    monkeypatch.setattr(
        store_module, "write_json_document_atomically_if_changed", gated_write
    )

    store.record("custom_x", "m1", FACT_OUTPUT_CAP, 4096)
    store.record("custom_x", "m2", FACT_OUTPUT_CAP, 2048)
    deadline = time.monotonic() + 10.0
    while not worker_inside.is_set():
        assert time.monotonic() < deadline, "the debounced write never started"
        await asyncio.sleep(0.01)

    store.record("custom_x", "m3", FACT_OUTPUT_CAP, 1024)
    flush_called = threading.Event()
    flush_returned = threading.Event()
    helper = threading.Thread(
        target=_release_after_the_flush_has_had_its_chance,
        args=(flush_called, flush_returned, release_worker),
        daemon=True,
    )
    helper.start()
    flush_called.set()
    try:
        assert await store.flush_async() is True
    finally:
        flush_returned.set()
        release_worker.set()

    await _settled(store)
    helper.join(10.0)

    assert writes == [["m1", "m2"], ["m1", "m2", "m3"]]
    assert _models_on_disk(path) == ["m1", "m2", "m3"]
    assert list(tmp_path.glob("*fcc-tmp*")) == []


@pytest.mark.asyncio
async def test_a_flush_after_the_snapshot_but_before_the_worker_writes_wins(
    tmp_path, monkeypatch
) -> None:
    """The flush is issued before the worker thread has run at all.

    The debounce task has taken its snapshot without ``m3`` and handed it to
    the executor; the flush is made on the loop in that gap. A flush that did
    not wait would write the newest document first and the worker would then
    replace it with the snapshot taken before ``m3`` was learned. R02: the
    loop-facing flush is ``flush_async``; the oracle is unchanged.
    """

    path = tmp_path / "learned_facts.json"
    store = LearnedFactStore(path=path, flush_debounce_seconds=0.01)
    loop_thread = threading.get_ident()
    release_worker = threading.Event()
    writes: list[list[str]] = []
    flush_called = threading.Event()
    flush_returned = threading.Event()
    flush_tasks: list[asyncio.Task[bool]] = []
    injected: list[bool] = []
    original_write = store_module.write_json_document_atomically_if_changed
    original_start = store._start_write

    def gated_write(target: Path, document: dict) -> bool:
        models = sorted(row["model_id"] for row in document["facts"])
        writes.append(models)
        if threading.get_ident() != loop_thread:
            assert release_worker.wait(10.0), "the worker was never released"
        return original_write(target, document)

    def flush_on_the_loop() -> None:
        flush_called.set()
        flush_task = asyncio.ensure_future(store.flush_async())
        flush_tasks.append(flush_task)
        flush_task.add_done_callback(lambda _task: flush_returned.set())

    def start_then_flush(snapshot_path: Path, facts: tuple[LearnedFact, ...]):
        if injected:
            # The flush's own write (flush_async uses the same _start_write).
            return original_start(snapshot_path, facts)
        injected.append(True)
        store.record("custom_x", "m3", FACT_OUTPUT_CAP, 1024)
        write = original_start(snapshot_path, facts)
        # Queued, not called here: the write has been handed to a worker but
        # the executor has not run it yet. The callback runs on the next loop
        # pass, before that worker can finish -- the interleaving the case is
        # about.
        asyncio.get_running_loop().call_soon(flush_on_the_loop)
        return write

    monkeypatch.setattr(
        store_module, "write_json_document_atomically_if_changed", gated_write
    )
    monkeypatch.setattr(store, "_start_write", start_then_flush)
    helper = threading.Thread(
        target=_release_after_the_flush_has_had_its_chance,
        args=(flush_called, flush_returned, release_worker),
        daemon=True,
    )
    helper.start()

    store.record("custom_x", "m1", FACT_OUTPUT_CAP, 4096)
    store.record("custom_x", "m2", FACT_OUTPUT_CAP, 2048)
    task = await _settled(store)
    release_worker.set()
    helper.join(10.0)

    assert task.exception() is None
    assert await asyncio.gather(*flush_tasks) == [True]
    assert writes == [["m1", "m2"], ["m1", "m2", "m3"]]
    assert _models_on_disk(path) == ["m1", "m2", "m3"]
    assert list(tmp_path.glob("*fcc-tmp*")) == []


@pytest.mark.asyncio
async def test_a_flush_wait_is_bounded_without_losing_the_pending_fact(
    tmp_path, monkeypatch
) -> None:
    """F-MEM-4: flush() on the loop waits for an in-flight write only so long.

    The worker is gated half-way through the first snapshot while a second fact
    arrives. flush() must return False within its bound instead of blocking the
    loop; the facts stay pending (dirty), and once the worker is released the
    debounced task writes the newest document with both facts.
    """

    path = tmp_path / "learned_facts.json"
    original_persist = store_module._persist_facts
    entered = threading.Event()
    release = threading.Event()

    def gated_persist(target, facts):
        entered.set()
        assert release.wait(10.0), "the test never released the worker"
        return original_persist(target, facts)

    monkeypatch.setattr(store_module, "_persist_facts", gated_persist)
    store = LearnedFactStore(
        path=path, flush_debounce_seconds=0.01, flush_wait_seconds=0.05
    )
    store.record("custom_x", "m1", FACT_OUTPUT_CAP, 4096)
    deadline = time.monotonic() + 15.0
    while store._write_in_flight is None:
        assert time.monotonic() < deadline, "the debounced write never started"
        await asyncio.sleep(0.005)
    while not entered.is_set():
        assert time.monotonic() < deadline, "the worker never reached the write"
        await asyncio.sleep(0.005)
    store.record("custom_x", "m2", FACT_OUTPUT_CAP, 8192)

    flush_task = asyncio.create_task(asyncio.to_thread(store.flush))
    started = time.monotonic()
    try:
        written = await asyncio.wait_for(asyncio.shield(flush_task), timeout=3.0)
        timed_out = False
    except TimeoutError:
        written = None
        timed_out = True
    elapsed = time.monotonic() - started
    if timed_out:
        release.set()
        await flush_task
        pytest.fail("flush() waited on the in-flight write past its bound")
    assert written is False
    assert elapsed < 2.0
    assert store._dirty is True
    assert {fact.model_id for fact in store.all_facts()} == {"m1", "m2"}

    release.set()
    deadline = time.monotonic() + 10.0
    while not (path.exists() and _models_on_disk(path) == ["m1", "m2"]):
        assert time.monotonic() < deadline, "the pending fact was never written"
        await asyncio.sleep(0.02)
    await store.close()
    assert _models_on_disk(path) == ["m1", "m2"]
