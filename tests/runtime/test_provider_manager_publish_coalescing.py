"""The catalogue publication is coalesced, sliced, and still exact.

PR B1d (8.86.12). ``_publish_model_catalog`` was the most repeated on-loop
cost in the server: a settings apply, a discovery sweep, a models.dev
revalidation and a provider cache write each asked for a full ladder walk,
measured at 810 ms warm and 2 818 ms cold on a 1 200-model catalogue (LOOP
BLOCKERS L-03), and a single settings apply fans out into several of them
back to back.

Two claims are pinned here.

**Coalesced.** The first request walks; everything that arrives while it walks
shares exactly one follow-up run, which sees every input that changed in the
meantime. A burst of eleven triggers costs two walks, never eleven, and never
two at once -- and a caller's own request is answered by the run that includes
it, so no update is lost.

**Sliced.** The walk hands the event loop back every
``CATALOGUE_BUILD_YIELD_EVERY`` models. A loop task running beside a synthetic
500-model catalogue (half a millisecond of work per model) must get turns while
the ladder is still being priced; unyielded, the whole ~250 ms walk would run
before that task was ever scheduled. The assertion is structural -- loop turns
observed mid-walk -- not a wall or CPU-time bound, which measure the runner's
scheduler as much as this code.

The published bytes are the same as serial execution's, which is the whole
point: coalescing may change *when* the ladder runs, never *what* it writes.
"""

import asyncio
import time
from pathlib import Path

import pytest

from my_claude_code.application.model_metadata import ProviderModelInfo
from my_claude_code.application.ports import RequestRuntimePort
from my_claude_code.config.settings import Settings
from my_claude_code.core.loop_health import loop_health
from my_claude_code.providers.base import BaseProvider
from my_claude_code.providers.runtime import ProviderRuntime
from my_claude_code.runtime.harness_catalogues import HarnessCatalogueFanoutPublisher
from my_claude_code.runtime.provider_manager import (
    ModelCatalogPublisher,
    ProviderRuntimeManager,
)

#: The label the cache seam sends, spelled as ``provider_manager`` spells it.
CACHED_REASON = "publishing the model catalogue (a provider's models were cached)"


class _FakeRuntime(ProviderRuntime):
    """Just enough of a generation for the manager's cache and catalogue paths."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def is_cached(self, provider_id: str) -> bool:
        return False

    def resolve_provider(self, provider_id: str) -> BaseProvider:
        raise KeyError(provider_id)

    async def cleanup(self) -> None:
        return None


def _settings(model: str = "nvidia_nim/one") -> Settings:
    # ``opencode_free_tier_credential`` keeps this a one-provider world, as the
    # existing publication tests spell it: Zen is discoverable with no key at
    # all, and a second provider in every walk is a fact about Zen, not about
    # coalescing.
    return Settings().model_copy(
        update={
            "model": model,
            "nvidia_nim_api_key": "test-key",
            "opencode_free_tier_credential": "key",
        }
    )


def _manager(publisher: ModelCatalogPublisher | None) -> ProviderRuntimeManager:
    return ProviderRuntimeManager(
        _settings(),
        runtime_factory=_FakeRuntime,
        model_catalog_publisher=publisher,
    )


class _GatedPublisher:
    """A publication that records the state it was handed, then holds."""

    def __init__(self) -> None:
        self.starts: list[tuple[str, tuple[str, ...]]] = []
        self.starts_at_finish: list[int] = []
        self.gestures: list[str] = []
        self.inline: list[str] = []
        self.finished = 0
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    def ensure_exists(self, runtime: RequestRuntimePort) -> None:
        self._inline("ensure_exists")

    def publish(self, runtime: RequestRuntimePort) -> None:
        self._inline("publish")

    def _inline(self, event: str) -> None:
        # The no-loop path drains inline; it is recorded separately so a test
        # can tell a real sliced walk from an accidental synchronous one.
        self.inline.append(event)
        self.finished += 1

    async def ensure_exists_async(self, runtime: RequestRuntimePort) -> None:
        await self._walk("ensure_exists", runtime)

    async def publish_async(self, runtime: RequestRuntimePort) -> None:
        await self._walk("publish", runtime)

    async def _walk(self, event: str, runtime: RequestRuntimePort) -> None:
        self.starts_at_finish.append(self.finished)
        # The state as the walk found it, before it is allowed to finish: a run
        # that started before a cache write must not be credited with it.
        self.starts.append((event, self._state(runtime)))
        self.gestures.append(loop_health().current_gesture())
        self.started.set()
        await self.release.wait()
        self.finished += 1

    @staticmethod
    def _state(runtime: RequestRuntimePort) -> tuple[str, ...]:
        return tuple(
            sorted(info.model_id for info in runtime.cached_prefixed_model_infos())
        )


async def _wait_until(predicate, *, turns: int = 500) -> None:
    for _ in range(turns):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("the condition never held")


@pytest.mark.asyncio
async def test_a_burst_of_triggers_costs_one_walk_and_one_follow_up() -> None:
    publisher = _GatedPublisher()
    manager = _manager(publisher)
    try:
        manager.cache_model_infos("nvidia_nim", {ProviderModelInfo("model-0")})
        await _wait_until(lambda: len(publisher.starts) == 1)

        # Ten more triggers while walk 1 is in flight -- a settings apply, a
        # sweep, a revalidation and the six that follow them, in miniature.
        models = {ProviderModelInfo("model-0")}
        for index in range(1, 11):
            models.add(ProviderModelInfo(f"model-{index}"))
            manager.cache_model_infos("nvidia_nim", models)
        await asyncio.sleep(0)

        publisher.release.set()
        await manager.await_catalogue_publication()

        assert len(publisher.starts) == 2, "eleven triggers must cost two walks"
        assert publisher.starts_at_finish == [0, 1], "two walks never overlap"
        expected = tuple(sorted(f"nvidia_nim/model-{index}" for index in range(11)))
        assert publisher.starts[0][1] != expected, "the first walk predates the burst"
        assert publisher.starts[1][1] == expected, (
            "the follow-up must see every cache write, or the burst lost updates"
        )
        assert publisher.finished == 2
    finally:
        await manager.close()


@pytest.mark.asyncio
async def test_a_sync_trigger_is_answerable_by_awaiting_the_publication() -> None:
    publisher = _GatedPublisher()
    publisher.release.set()
    manager = _manager(publisher)
    try:
        manager.cache_model_infos("nvidia_nim", {ProviderModelInfo("model-0")})
        await manager.await_catalogue_publication()

        # A caller that must read the catalogue straight after its own cache
        # write -- the admin Test button -- finds the publication already done.
        assert publisher.finished == 1
        assert publisher.starts[0][1] == ("nvidia_nim/model-0",)
    finally:
        await manager.close()


@pytest.mark.asyncio
async def test_the_run_names_itself_for_loop_health() -> None:
    publisher = _GatedPublisher()
    publisher.release.set()
    manager = _manager(publisher)
    try:
        manager.cache_model_infos("nvidia_nim", {ProviderModelInfo("model-0")})
        await manager.await_catalogue_publication()
        assert publisher.gestures == [CACHED_REASON]
    finally:
        await manager.close()


def test_a_no_loop_publication_still_drains_inline() -> None:
    """The synchronous seams (tests, worker threads) keep the old contract."""

    publisher = _GatedPublisher()
    publisher.release.set()
    manager = _manager(publisher)
    manager.cache_model_infos("nvidia_nim", {ProviderModelInfo("model-0")})
    # ``cache_model_infos`` ran outside a loop, so the walk had completed
    # before it returned -- inline, and with no task for ``close`` to wait for.
    assert publisher.inline == ["publish"]
    assert publisher.starts == []
    assert publisher.finished == 1
    asyncio.run(manager.close())


@pytest.mark.asyncio
async def test_the_walk_hands_the_loop_back_between_slices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The loop runs a sibling task while the walk is still pricing models.

    500 models at half a millisecond each is ~250 ms of work. Unyielded, the
    walk would run to completion before a task created beside it got its first
    turn; sliced, that task runs after every 16-model slice, while the ladder
    is still being priced. The ticker takes its first turn mid-walk and counts
    how many models had been priced at that moment.

    Process CPU time (the old 150 ms bound) is not the proof: it counts every
    thread of the process, so a busy executor thread on a loaded runner
    manufactures a "gap" while the loop is answering (398/435/438 ms measured
    on the 8.86.24 push, 203 ms on the 8.86.23 Windows suite). The ticker
    cannot take a turn without a real hand-back: with ``await asyncio.sleep(0)``
    removed from the walk's driver it sees nothing until the walk has returned.
    """

    manager = _manager(None)
    manager._model_cache.cache_model_infos(
        "nvidia_nim",
        frozenset(ProviderModelInfo(f"model-{index}") for index in range(500)),
    )
    original_prices = ProviderRuntimeManager.model_prices_tiered
    priced = 0

    def slow_prices(self: ProviderRuntimeManager, provider_id: str, model_id: str):
        nonlocal priced
        priced += 1
        deadline = time.perf_counter() + 0.0005
        while time.perf_counter() < deadline:
            pass
        return original_prices(self, provider_id, model_id)

    monkeypatch.setattr(ProviderRuntimeManager, "model_prices_tiered", slow_prices)

    publisher = HarnessCatalogueFanoutPublisher(
        catalogue_paths={"opencode": tmp_path / "opencode-config.json"}
    )
    walk_done = False
    ticks_during_walk: list[int] = []
    handed_back = asyncio.Event()

    async def ticker() -> None:
        while not walk_done:
            await asyncio.sleep(0)
            if walk_done:
                return
            ticks_during_walk.append(priced)
            handed_back.set()

    beat = asyncio.create_task(ticker())
    try:
        await asyncio.wait_for(publisher.publish_async(manager), timeout=30.0)
    finally:
        walk_done = True
    await asyncio.wait_for(beat, timeout=5.0)

    assert handed_back.is_set(), (
        "the event loop never ran while the walk was in progress; "
        "the slice yield is gone"
    )
    assert ticks_during_walk[0] < priced, (
        f"the first loop turn came only after all {priced} models were priced; "
        "the per-slice yield is gone"
    )


@pytest.mark.asyncio
async def test_the_coalesced_final_state_equals_serial_execution(
    tmp_path: Path,
) -> None:
    serial_path = tmp_path / "serial" / "opencode-config.json"
    burst_path = tmp_path / "burst" / "opencode-config.json"
    serial_path.parent.mkdir()
    burst_path.parent.mkdir()
    first = frozenset({ProviderModelInfo("model-0")})
    final = frozenset({ProviderModelInfo("model-0"), ProviderModelInfo("model-1")})

    serial_publisher = HarnessCatalogueFanoutPublisher(
        catalogue_paths={"opencode": serial_path}
    )
    serial = _manager(serial_publisher)
    try:
        serial.cache_model_infos("nvidia_nim", first)
        await serial.await_catalogue_publication()
        serial.cache_model_infos("nvidia_nim", final)
        await serial.await_catalogue_publication()
    finally:
        await serial.close()

    burst_publisher = HarnessCatalogueFanoutPublisher(
        catalogue_paths={"opencode": burst_path}
    )
    burst = _manager(burst_publisher)
    try:
        # Both requests land before the loop runs either walk, so the second
        # becomes the follow-up; the files must come out byte-identical to the
        # two serial publications.
        burst.cache_model_infos("nvidia_nim", first)
        burst.cache_model_infos("nvidia_nim", final)
        await burst.await_catalogue_publication()
    finally:
        await burst.close()

    assert burst_path.read_bytes() == serial_path.read_bytes()
    document = burst_path.read_text(encoding="utf-8")
    assert "nvidia_nim/model-0" in document
    assert "nvidia_nim/model-1" in document


@pytest.mark.asyncio
async def test_queue_recovers_after_cancelled_drive() -> None:
    """R20: a cancelled drive leaves no stranded _current/_task.

    The cancelled run's waiters are cancelled; a follow-up queued during the
    walk is promoted to its own drive (not stranded), and with no follow-up a
    later request() starts a brand-new publication and resolves.
    """

    publisher = _GatedPublisher()
    manager = _manager(publisher)
    queue = manager._catalogue_publications
    try:
        first = queue.request("first", publisher.publish_async, manager)
        await _wait_until(lambda: len(publisher.starts) == 1)
        second = queue.request("second", publisher.publish_async, manager)
        assert queue._current is not None and queue._current.reason == "first"
        task = queue._task
        assert task is not None
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert first.cancelled()
        # The queued follow-up is driven on its own rather than left behind.
        await _wait_until(lambda: len(publisher.starts) == 2)
        assert queue._current is not None and queue._current.reason == "second"
        assert not second.done()
        publisher.release.set()
        await asyncio.wait_for(second, 5.0)
        assert second.result() is None
        await _wait_until(lambda: queue._current is None and queue._task is None)
    finally:
        await manager.close()

    publisher_two = _GatedPublisher()
    manager_two = _manager(publisher_two)
    queue_two = manager_two._catalogue_publications
    try:
        first = queue_two.request("first", publisher_two.publish_async, manager_two)
        await _wait_until(lambda: len(publisher_two.starts) == 1)
        task = queue_two._task
        assert task is not None
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert first.cancelled()
        assert queue_two._current is None
        assert queue_two._task is None
        publisher_two.release.set()
        recovered = queue_two.request(
            "recovered", publisher_two.publish_async, manager_two
        )
        await asyncio.wait_for(recovered, 5.0)
        assert recovered.result() is None
        assert len(publisher_two.starts) == 2
    finally:
        await manager_two.close()
