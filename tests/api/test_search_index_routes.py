"""The search index's routes on the Requests page (7.92.0)."""

import asyncio
import sqlite3
import threading
import time
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from my_claude_code.api import admin_routes
from my_claude_code.api.dependencies import get_settings
from my_claude_code.application import derived_payloads
from my_claude_code.config.settings import Settings
from my_claude_code.core import request_log as rl
from my_claude_code.core.request_log import RequestLogStore
from tests.api.support import create_test_app
from tests.support.search_log import (
    build_search_log,
    old_search_index_coverage,
    settle_search_index,
)


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RequestLogStore:
    built, _times = build_search_log(tmp_path / "requests.db", rows=80, seed=3)
    monkeypatch.setattr(
        admin_routes, "_request_log_store_or_none", AsyncMock(return_value=built)
    )
    return built


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_test_app(), client=("127.0.0.1", 50000))


def test_status_says_what_the_index_covers(
    client: TestClient, store: RequestLogStore
) -> None:
    response = client.get("/admin/api/requests/search-index")

    assert response.status_code == 200
    body = response.json()
    assert body["enabled"] is True
    assert body["available"] is True
    assert body["state"] == "idle"
    # Written by this version, so every row is covered from the start.
    assert body["coverage"] == {"rows": 80, "covered": 80}
    assert body["bytes"] > 0


def test_the_status_carries_the_maintenance_counters(
    client: TestClient, store: RequestLogStore
) -> None:
    """Additive (8.86.23): the sweep/prune readout, beside every key the page reads."""

    body = client.get("/admin/api/requests/search-index").json()

    for key in (
        "enabled",
        "available",
        "state",
        "percent",
        "eta_seconds",
        "done",
        "total",
        "indexed",
        "started_at",
        "finished_at",
        "bytes",
        "written",
        "coverage",
    ):
        assert key in body, key
    assert set(body["written"]) == {"blobs", "seconds"}
    sweep = body["sweep"]
    assert set(sweep) == {"passes", "entries", "bytes"}
    assert isinstance(sweep["passes"], int)
    assert sweep["passes"] >= 0
    assert sweep["entries"] >= 0
    assert sweep["bytes"] >= 0
    # Nothing was pruned in this store: no retention cap, no removal.
    assert body["prune_removed"] == 0


class _FakeClock:
    """``admin_routes``' view of ``time``: a clock only the test moves.

    The reuse window is ten times what the count measured, and the count was
    measured with ``perf_counter`` around a real 0.1 s sleep: a loaded runner
    measured more than that, the window outgrew the 1.2 s the test waited, and
    the third ask was answered from the cache (v7.106.0 suite, ``1 == 2``).
    Every reading here is one the test chose.
    """

    def __init__(self) -> None:
        self.now = 1_000.0

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def perf_counter(self) -> float:
        return self.now

    def monotonic(self) -> float:
        return self.now

    def time(self) -> float:
        return 1_800_000_000.0 + self.now

    def __getattr__(self, name: str) -> object:
        return getattr(time, name)


def _counting_coverage(
    store: RequestLogStore,
    monkeypatch: pytest.MonkeyPatch,
    *,
    advance: tuple[_FakeClock, float] | None = None,
) -> list[float]:
    """Count the coverage reads; ``advance`` makes each one take that long."""

    counted: list[float] = []
    original = store.search_index_coverage

    def counting() -> dict[str, int] | None:
        counted.append(time.time())
        if advance is not None:
            clock, seconds = advance
            clock.advance(seconds)
        return original()

    monkeypatch.setattr(store, "search_index_coverage", counting)
    admin_routes._search_coverage.pop(id(store), None)
    return counted


def test_a_count_from_before_a_build_finished_is_not_the_final_answer(
    client: TestClient, store: RequestLogStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The page stops asking once a build is done: that answer counts again."""

    counted = _counting_coverage(store, monkeypatch)
    client.get("/admin/api/requests/search-index")
    client.get("/admin/api/requests/search-index")
    assert len(counted) == 1  # reused within its age
    with store._search_lock:
        store._search_build = {"state": "done", "finished_at": time.time() + 0.01}
    time.sleep(0.05)
    done = client.get("/admin/api/requests/search-index").json()
    assert len(counted) == 2
    assert done["state"] == "done"
    assert done["coverage"] == {"rows": 80, "covered": 80}
    client.get("/admin/api/requests/search-index")
    assert len(counted) == 2  # counted after the finish: reused


def test_a_slow_count_is_reused_for_ten_times_as_long_as_it_took(
    client: TestClient, store: RequestLogStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _FakeClock()
    monkeypatch.setattr(admin_routes, "time", clock)
    monkeypatch.setattr(admin_routes, "SEARCH_COVERAGE_MAX_AGE_SECONDS", 0.05)
    counted = _counting_coverage(store, monkeypatch, advance=(clock, 0.1))
    client.get("/admin/api/requests/search-index")
    clock.advance(0.2)  # older than the floor, younger than 10 x 0.1 s
    client.get("/admin/api/requests/search-index")
    assert len(counted) == 1
    clock.advance(1.0)
    client.get("/admin/api/requests/search-index")
    assert len(counted) == 2


def test_the_status_count_is_reused_for_five_minutes(
    client: TestClient, store: RequestLogStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One count answers every ask for five minutes (8.86.8).

    The line is a status metric; the page asks for it when the Requests view
    opens and every two seconds while a build runs. Since 8.86.7 a count on a
    large log costs about 3 s and 0.43 GB, so the old 30 s floor re-ran the
    whole count on every visit half a minute apart.
    """

    clock = _FakeClock()
    monkeypatch.setattr(admin_routes, "time", clock)
    counted = _counting_coverage(store, monkeypatch)

    first = client.get("/admin/api/requests/search-index")
    clock.advance(299.0)
    second = client.get("/admin/api/requests/search-index")

    assert len(counted) == 1  # one count for the whole five minutes
    assert second.content == first.content  # the same answer, byte for byte

    clock.advance(2.0)  # past the five-minute floor
    client.get("/admin/api/requests/search-index")

    assert len(counted) == 2


def test_the_coverage_window_is_this_endpoints_alone() -> None:
    """The floor is 300 s here and the Analytics windows keep their own (8.86.8).

    ``_search_index_coverage`` is the only reader of the floor, so raising it
    cannot age another endpoint's answer; the Analytics cards keep the minute
    the owner chose on 2026-10-01. A change to either number fails here.
    """

    assert admin_routes.SEARCH_COVERAGE_MAX_AGE_SECONDS == 300.0
    assert admin_routes.SEARCH_COVERAGE_AGE_FACTOR == 10.0
    # PR-IO-1 raised the heavy Analytics max age from 60 s to 900 s (15 min).
    assert derived_payloads.ANALYTICS_MAX_AGE_SECONDS == 900.0


def test_build_starts_only_on_a_post_and_pause_pauses_it(
    client: TestClient, store: RequestLogStore
) -> None:
    assert client.get("/admin/api/requests/search-index").json()["state"] == "idle"

    started = client.post("/admin/api/requests/search-index/build")
    paused = client.post("/admin/api/requests/search-index/pause")
    resumed = client.post("/admin/api/requests/search-index/build")

    assert started.status_code == 200
    assert started.json()["state"] == "running"
    assert paused.json()["state"] == "paused"
    assert resumed.json()["state"] == "running"


def test_pause_and_build_answers_carry_the_last_count_without_counting(
    client: TestClient, store: RequestLogStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The page paints the paused line from the Pause answer and asks nothing more."""

    counted = _counting_coverage(store, monkeypatch)
    client.get("/admin/api/requests/search-index")
    assert len(counted) == 1
    started = client.post("/admin/api/requests/search-index/build").json()
    paused = client.post("/admin/api/requests/search-index/pause").json()
    assert started["coverage"] == {"rows": 80, "covered": 80}
    assert paused["state"] == "paused"
    assert len(counted) == 1  # neither answer counted
    # Build drops the cached count (the build changes it); the next status
    # counts again, and Pause carries that one.
    client.get("/admin/api/requests/search-index")
    assert client.post("/admin/api/requests/search-index/pause").json()["coverage"] == {
        "rows": 80,
        "covered": 80,
    }
    assert len(counted) == 2


def test_the_status_answer_is_the_old_joins_coverage_exactly(
    client: TestClient, store: RequestLogStore
) -> None:
    """The payload the page renders, on a log the index only half covers.

    8.86.7 replaced the count's six-way join with set reads; the endpoint is
    the contract, so what it returns is compared to the join it replaced.
    """

    assert store._search is not None
    settle_search_index(store)
    index = sqlite3.connect(store._search.path)
    with index:
        keys = [int(row[0]) for row in index.execute("SELECT key FROM blobs")]
        index.executemany(
            "DELETE FROM blobs WHERE key = ?", [(key,) for key in keys[::3]]
        )
    index.close()

    body = client.get("/admin/api/requests/search-index").json()

    assert body["coverage"] == old_search_index_coverage(store)
    assert 0 < body["coverage"]["covered"] < body["coverage"]["rows"]


def test_the_routes_are_loopback_only(
    client: TestClient, store: RequestLogStore
) -> None:
    remote = TestClient(client.app, client=("203.0.113.10", 50000))

    assert remote.get("/admin/api/requests/search-index").status_code == 403
    assert remote.post("/admin/api/requests/search-index/build").status_code == 403
    assert remote.post("/admin/api/requests/search-index/pause").status_code == 403


def test_the_routes_say_so_when_the_log_is_off() -> None:
    settings = Settings()
    settings.request_log_enabled = False
    app = create_test_app(settings)
    app.dependency_overrides[get_settings] = lambda: settings
    client = TestClient(app, client=("127.0.0.1", 50000))

    status = client.get("/admin/api/requests/search-index").json()

    assert status["enabled"] is False
    assert status["available"] is False
    assert client.post("/admin/api/requests/search-index/build").status_code == 409
    assert client.post("/admin/api/requests/search-index/pause").status_code == 409


def test_a_python_without_the_index_says_why_and_refuses_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, client: TestClient
) -> None:
    reason = "This Python's SQLite (3.31.1) cannot keep the search index (no such tokenizer: trigram), so searches read every stored request, as before."
    monkeypatch.setattr(rl, "search_index_support", lambda: (False, reason))
    built, _times = build_search_log(tmp_path / "requests.db", rows=20, seed=5)
    monkeypatch.setattr(
        admin_routes, "_request_log_store_or_none", AsyncMock(return_value=built)
    )

    status = client.get("/admin/api/requests/search-index").json()
    refused = client.post("/admin/api/requests/search-index/build")

    assert status["available"] is False
    assert status["reason"] == reason
    assert status["coverage"] is None
    assert refused.status_code == 409
    assert refused.json()["detail"] == reason


# ----------------------------------------------- S1: Clear log drops the count


def test_clear_log_drops_the_cached_coverage_count(
    client: TestClient, store: RequestLogStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Clear log erased the rows the cached coverage count described (S1)."""

    counted = _counting_coverage(store, monkeypatch)
    first = client.get("/admin/api/requests/search-index").json()
    assert first["coverage"] == {"rows": 80, "covered": 80}
    assert len(counted) == 1

    cleared = client.request(
        "DELETE",
        "/admin/api/requests?confirm=delete-all-request-log-rows",
        headers={"Origin": "http://127.0.0.1:8082"},
    )

    assert cleared.status_code == 200
    assert cleared.json() == {"cleared": 80}
    after = client.get("/admin/api/requests/search-index").json()
    assert after["coverage"] == {"rows": 0, "covered": 0}
    assert len(counted) == 2
    # The post-clear count is ordinary again: reused by background reads.
    client.get("/admin/api/requests/search-index")
    assert len(counted) == 2


@pytest.mark.asyncio
async def test_a_count_from_an_invalidated_epoch_is_not_reused(
    store: RequestLogStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An entry from before an invalidation is counted again, never served."""

    counted = _counting_coverage(store, monkeypatch)
    first = await admin_routes._search_index_coverage(store)
    assert first == {"rows": 80, "covered": 80}
    assert len(counted) == 1
    started, started_wall, future, epoch = admin_routes._search_coverage[id(store)]
    # The same still-unexpired entry, stamped with an epoch that predates the
    # current one (as it would be had a clear happened after it was stored).
    admin_routes._search_coverage[id(store)] = (
        started,
        started_wall,
        future,
        epoch - 1,
    )

    again = await admin_routes._search_index_coverage(store)

    assert again == first
    assert len(counted) == 2
    assert admin_routes._search_coverage[id(store)][3] == epoch


@pytest.mark.asyncio
async def test_a_count_started_before_clear_cannot_repopulate_the_cache(
    store: RequestLogStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A count that began before the clear finishes into an empty cache."""

    original = store.search_index_coverage
    reads = threading.Event()
    release = threading.Event()
    calls: list[int] = []

    def gated() -> dict[str, int] | None:
        calls.append(len(calls) + 1)
        if len(calls) == 1:
            snapshot = original()
            reads.set()
            assert release.wait(10.0), "test never released the pre-clear count"
            return snapshot
        return original()

    monkeypatch.setattr(store, "search_index_coverage", gated)
    task = asyncio.create_task(admin_routes._search_index_coverage(store))
    try:
        assert await asyncio.to_thread(reads.wait, 10.0)
        await asyncio.to_thread(store.clear)
        admin_routes._invalidate_search_coverage(store)
        release.set()
        stale = await task
    finally:
        release.set()

    # The caller that asked before the clear receives its own answer...
    assert stale == {"rows": 80, "covered": 80}
    # ...but nothing was stored, so the next read counts the emptied log.
    assert id(store) not in admin_routes._search_coverage
    fresh = await admin_routes._search_index_coverage(store)
    assert fresh == {"rows": 0, "covered": 0}
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_a_late_failure_from_before_clear_cannot_drop_the_new_count(
    store: RequestLogStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An obsolete count that fails late must not pop the new cached entry."""

    original = store.search_index_coverage
    reads = threading.Event()
    release = threading.Event()
    calls: list[int] = []

    def gated() -> dict[str, int] | None:
        calls.append(len(calls) + 1)
        if len(calls) == 1:
            reads.set()
            assert release.wait(10.0), "test never released the pre-clear count"
            raise RuntimeError("pre-clear count failed")
        return original()

    monkeypatch.setattr(store, "search_index_coverage", gated)
    old_task = asyncio.create_task(admin_routes._search_index_coverage(store))
    try:
        assert await asyncio.to_thread(reads.wait, 10.0)
        await asyncio.to_thread(store.clear)
        admin_routes._invalidate_search_coverage(store)
        new = await admin_routes._search_index_coverage(store)
        assert new == {"rows": 0, "covered": 0}
        assert len(calls) == 2
        new_entry = admin_routes._search_coverage[id(store)]
        release.set()
        old = await old_task
    finally:
        release.set()

    assert old is None
    assert admin_routes._search_coverage.get(id(store)) is new_entry
    reused = await admin_routes._search_index_coverage(store)
    assert reused == new
    assert len(calls) == 2
