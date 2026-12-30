"""Serving a derived payload from disk, and what a restart is allowed to cost.

The rule these hold: a payload is valid exactly as long as the data that
produced it has not changed, a stale payload is still served (marked) rather
than making the reader wait, and a cache hit is the same answer a fresh
computation would give.
"""

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from my_claude_code.application import derived_payloads
from my_claude_code.application.derived_payloads import (
    cached_payload,
    cost_breakdown_cache_key,
    cost_breakdown_entry_name,
    derived_cache,
)
from my_claude_code.core.derived_cache import DerivedCache
from my_claude_code.core.request_log import RequestLogStore, RequestRecord


def _record(request_id: str, **overrides: Any) -> RequestRecord:
    defaults: dict[str, Any] = {
        "id": request_id,
        "endpoint": "/v1/messages",
        "protocol": "anthropic",
        "provider": "nvidia_nim",
        "resolved_model": "test-model",
        "status": "success",
        "tokens_in": 1,
    }
    defaults.update(overrides)
    return RequestRecord(**defaults)


def _settle(name: str) -> None:
    """Wait for the background refresh this module may have started.

    Both registries must be empty: R12's lost wake left the job pending with
    no worker, and a helper that only watched ``_refreshing`` could not see it.
    """

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        with derived_payloads._refresh_lock:
            if (
                name not in derived_payloads._refreshing
                and name not in derived_payloads._refresh_workers
            ):
                return
        time.sleep(0.01)
    raise AssertionError(f"refresh of {name} never finished")


def _wait_for_stored_key(
    name: str, key: str, cache: Any, timeout: float = 10.0
) -> None:
    """Wait until the stored document under ``name`` carries ``key``."""

    deadline = time.monotonic() + timeout
    stored_key: str | None = None
    while time.monotonic() < deadline:
        entry = cache.read(name)
        stored_key = entry.key if entry is not None else None
        if stored_key == key:
            return
        time.sleep(0.01)
    raise AssertionError(
        f"the stored document under {name} never reached key {key} (last: {stored_key})"
    )


class _ReleaseGate:
    """A lock stand-in that pauses a worker thread right after it releases.

    Used to hold the exit window open deterministically: ``pause_on`` counts
    the worker's own releases (not the caller's), and the thread waits inside
    the ``with _refresh_lock:`` exit -- after the lock is released, before the
    statement after the ``with`` runs (the ``return`` / the ``finally``).
    """

    def __init__(self, inner: Any, *, worker_name: str, pause_on: int) -> None:
        self._inner = inner
        self._worker_name = worker_name
        self._pause_on = pause_on
        self._releases = 0
        self.paused = threading.Event()
        self.resume = threading.Event()
        self.paused_thread: threading.Thread | None = None

    def __enter__(self) -> _ReleaseGate:
        self._inner.acquire()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._inner.release()
        if threading.current_thread().name != self._worker_name:
            return
        self._releases += 1
        if self._releases == self._pause_on:
            self.paused_thread = threading.current_thread()
            self.paused.set()
            self.resume.wait(10.0)

    def acquire(self, *args: Any, **kwargs: Any) -> bool:
        return self._inner.acquire(*args, **kwargs)

    def release(self) -> None:
        self._inner.release()

    def locked(self) -> bool:
        return self._inner.locked()


# ------------------------------------------------------------- the data mark


def test_the_mark_changes_when_one_request_is_logged(tmp_path: Path) -> None:
    store = RequestLogStore(tmp_path / "requests.db", max_rows=1000)
    try:
        store.enqueue(_record("first"))
        store.close()
        before = store.data_mark()

        again = RequestLogStore(tmp_path / "requests.db", max_rows=1000)
        again.enqueue(_record("second"))
        again.close()

        assert again.data_mark() != before
    finally:
        store.close()


def test_the_mark_does_not_change_when_nothing_does(tmp_path: Path) -> None:
    store = RequestLogStore(tmp_path / "requests.db", max_rows=1000)
    try:
        store.enqueue(_record("first"))
        store.close()

        assert store.data_mark() == store.data_mark()
        # And a second process reading the same file agrees, which is what
        # makes the mark usable across a restart at all.
        other = RequestLogStore(tmp_path / "requests.db", max_rows=1000)
        other.close()
        assert other.data_mark() == store.data_mark()
    finally:
        store.close()


def test_the_mark_notices_a_prune(tmp_path: Path) -> None:
    """``prune`` deletes from the front, so ``MAX(rowid)`` alone would not."""

    store = RequestLogStore(tmp_path / "requests.db", max_rows=1000)
    try:
        for index in range(5):
            store.enqueue(_record(f"r{index}"))
        store.close()
        before = store.data_mark()

        import sqlite3

        with sqlite3.connect(store.db_path) as conn:
            conn.execute("DELETE FROM requests WHERE id = 'r0'")

        assert store.data_mark() != before
    finally:
        store.close()


def test_an_unreadable_log_marks_as_unavailable(tmp_path: Path) -> None:
    store = RequestLogStore(tmp_path / "requests.db", max_rows=10)
    try:
        store.close()
        store.db_path.write_text("not a database", encoding="utf-8")

        assert store.data_mark() == "unavailable"
    finally:
        store.close()


# ------------------------------------------------------------- serving policy


def test_a_matching_key_is_served_without_recomputing(tmp_path: Path) -> None:
    cache = DerivedCache(tmp_path / "derived")
    calls: list[int] = []

    def compute() -> dict[str, Any]:
        calls.append(1)
        return {"total": 42}

    first = cached_payload("thing", key="k1", compute=compute, cache=cache)
    second = cached_payload("thing", key="k1", compute=compute, cache=cache)

    assert calls == [1]
    assert first["total"] == second["total"] == 42
    assert first["stale"] is False and second["stale"] is False
    assert second["computed_at"] == first["computed_at"]


def test_a_cache_hit_equals_a_fresh_computation(tmp_path: Path) -> None:
    """The equality oracle: what is stored is what the computation returned."""

    cache = DerivedCache(tmp_path / "derived")
    payload = {"totals": {"reported_usd": None, "priced": 3}, "by_day": [{"key": "x"}]}

    served = cached_payload("thing", key="k1", compute=lambda: payload, cache=cache)
    again = cached_payload("thing", key="k1", compute=lambda: payload, cache=cache)

    for answer in (served, again):
        assert {
            k: v for k, v in answer.items() if k not in {"stale", "computed_at"}
        } == (payload)


def test_a_changed_key_serves_the_stored_answer_marked_stale(tmp_path: Path) -> None:
    cache = DerivedCache(tmp_path / "derived")
    released = threading.Event()

    cached_payload("thing", key="k1", compute=lambda: {"total": 1}, cache=cache)

    def slow() -> dict[str, Any]:
        released.wait(10.0)
        return {"total": 2}

    answer = cached_payload("thing", key="k2", compute=slow, cache=cache)

    # Answered immediately, with the old numbers, saying so.
    assert answer["total"] == 1
    assert answer["stale"] is True
    released.set()
    _settle("thing")

    # And the refreshed answer is what the next request gets, not stale.
    fresh = cached_payload("thing", key="k2", compute=lambda: {"total": 2}, cache=cache)
    assert fresh["total"] == 2
    assert fresh["stale"] is False


def test_a_cold_cache_computes_and_answers(tmp_path: Path) -> None:
    """A fresh install behaves exactly as every release before this one."""

    cache = DerivedCache(tmp_path / "derived")

    answer = cached_payload(
        "thing", key="k1", compute=lambda: {"total": 7}, cache=cache
    )

    assert answer["total"] == 7
    assert answer["stale"] is False
    stored = cache.read("thing")
    assert stored is not None
    assert stored.payload == {"total": 7}


def test_only_one_refresh_runs_at_a_time(tmp_path: Path) -> None:
    cache = DerivedCache(tmp_path / "derived")
    cached_payload("thing", key="k1", compute=lambda: {"total": 1}, cache=cache)
    released = threading.Event()
    started: list[int] = []

    def slow() -> dict[str, Any]:
        started.append(1)
        released.wait(10.0)
        return {"total": 2}

    for _ in range(5):
        cached_payload("thing", key="k2", compute=slow, cache=cache)
    released.set()
    _settle("thing")

    assert started == [1]


def test_a_failing_refresh_leaves_the_stored_answer_alone(tmp_path: Path) -> None:
    cache = DerivedCache(tmp_path / "derived")
    cached_payload("thing", key="k1", compute=lambda: {"total": 1}, cache=cache)

    def explode() -> dict[str, Any]:
        raise RuntimeError("the log went away")

    answer = cached_payload("thing", key="k2", compute=explode, cache=cache)
    _settle("thing")

    assert answer["total"] == 1
    stored = cache.read("thing")
    assert stored is not None
    assert stored.key == "k1"


# ------------------------------------------------------------ the cost wiring


def test_the_cost_key_carries_the_log_mark_and_the_filters(tmp_path: Path) -> None:
    store = RequestLogStore(tmp_path / "requests.db", max_rows=1000)
    try:
        store.enqueue(_record("first"))
        store.close()

        plain = cost_breakdown_cache_key(store, local=None)
        filtered = cost_breakdown_cache_key(store, local="hide")

        assert plain != filtered
        assert plain.startswith(store.data_mark())
    finally:
        store.close()


def test_only_the_page_s_own_question_is_stored_on_disk() -> None:
    assert cost_breakdown_entry_name(local=None) == "cost-breakdown"
    assert cost_breakdown_entry_name(local="hide") == "cost-breakdown-local-hide"
    assert cost_breakdown_entry_name(local=None, provider=None) == "cost-breakdown"
    # Anything a reader typed is answered live, not filed away.
    assert cost_breakdown_entry_name(local=None, provider="groq") is None
    assert cost_breakdown_entry_name(local=None, q="hello") is None
    assert cost_breakdown_entry_name(local="only") is None


def test_the_cache_root_follows_the_config_directory() -> None:
    """Resolved, never hardcoded -- which is what the hermetic guard checks.

    ``MCC_CONFIG_DIR`` is deliberately not set here: the harness unsets it on
    purpose, because it outranks ``HOME`` and a test that sets it leaves the
    next test resolving somebody else's directory. The suite's redirected home
    is the config directory under test, and the assertion is that the cache
    follows it rather than ``Path.home()``.
    """

    from my_claude_code.config.paths import config_dir_path

    root = derived_cache().root
    assert root == config_dir_path() / "cache" / "derived"
    assert root.parent.parent == config_dir_path()


def test_analytics_max_age_is_fifteen_minutes_and_forget_clears_request_log_entries() -> (
    None
):
    from my_claude_code.application import derived_payloads

    assert derived_payloads.ANALYTICS_MAX_AGE_SECONDS == 900.0
    assert derived_payloads.recent_analytics()._max_age == 900.0
    cache = derived_cache()
    for name in derived_payloads.REQUEST_LOG_DERIVED_ENTRIES:
        cache.write(name, key="k", payload={"ok": True}, computed_at=1.0)
        assert cache.read(name) is not None
    derived_payloads.forget_request_log_derived(cache)
    for name in derived_payloads.REQUEST_LOG_DERIVED_ENTRIES:
        assert cache.read(name) is None


def test_admin_js_requests_totals_max_age_matches_backend() -> None:
    import re
    from pathlib import Path

    from my_claude_code.application import derived_payloads

    admin_js = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "my_claude_code"
        / "api"
        / "admin_static"
        / "admin.js"
    )
    match = re.search(
        r"const\s+REQUESTS_TOTALS_MAX_AGE_MS\s*=\s*(\d+)\s*;",
        admin_js.read_text(encoding="utf-8"),
    )
    assert match is not None
    assert int(match.group(1)) == 900_000
    assert int(match.group(1)) == int(derived_payloads.ANALYTICS_MAX_AGE_SECONDS * 1000)


# ------------------------------------------------- the minute-long limits (7.69.4)


def test_a_young_stale_answer_starts_no_recomputation(tmp_path: Path) -> None:
    """Under the minimum age a changed key is served as it stands, and says so.

    The cost key is the log's data mark, which moves on every insert; without
    this, a busy log recomputed thirteen seconds of scans back to back.
    """

    cache = DerivedCache(tmp_path / "derived")
    cached_payload("thing", key="k1", compute=lambda: {"total": 1}, cache=cache)
    started: list[int] = []

    def counted() -> dict[str, Any]:
        started.append(1)
        return {"total": 2}

    answer = cached_payload(
        "thing", key="k2", compute=counted, cache=cache, min_age_seconds=60.0
    )

    assert answer["total"] == 1
    assert answer["stale"] is True
    assert answer["refreshing"] is False
    assert started == []
    with derived_payloads._refresh_lock:
        assert "thing" not in derived_payloads._refreshing


def test_an_old_stale_answer_is_refreshed_as_before(tmp_path: Path) -> None:
    cache = DerivedCache(tmp_path / "derived")
    cache.write("thing", key="k1", payload={"total": 1}, computed_at=time.time() - 61)

    answer = cached_payload(
        "thing",
        key="k2",
        compute=lambda: {"total": 2},
        cache=cache,
        min_age_seconds=60.0,
    )
    assert answer["total"] == 1
    assert answer["refreshing"] is True
    _settle("thing")

    fresh = cached_payload(
        "thing",
        key="k2",
        compute=lambda: {"total": 3},
        cache=cache,
        min_age_seconds=60.0,
    )
    assert fresh["total"] == 2
    assert fresh["stale"] is False


def test_a_recent_answer_is_served_until_it_is_a_minute_old(monkeypatch) -> None:
    answers = derived_payloads.RecentAnswers(max_age_seconds=60.0)
    owner = object()
    runs: list[int] = []

    def compute() -> dict[str, Any]:
        runs.append(1)
        return {"total": len(runs)}

    first = answers.answer(owner, ("stats", None), compute)
    second = answers.answer(owner, ("stats", None), compute)
    assert first == second
    assert first["total"] == 1
    assert isinstance(first["computed_at"], float)

    real = time.monotonic
    monkeypatch.setattr(derived_payloads.time, "monotonic", lambda: real() + 61.0)
    third = answers.answer(owner, ("stats", None), compute)
    assert third["total"] == 2
    assert runs == [1, 1]


def test_recent_answers_are_kept_per_store_and_per_question() -> None:
    answers = derived_payloads.RecentAnswers(max_age_seconds=60.0)
    one, two = object(), object()

    assert answers.answer(one, ("q", 1), lambda: {"v": "a"})["v"] == "a"
    assert answers.answer(two, ("q", 1), lambda: {"v": "b"})["v"] == "b"
    assert answers.answer(one, ("q", 2), lambda: {"v": "c"})["v"] == "c"
    assert answers.answer(one, ("q", 1), lambda: {"v": "z"})["v"] == "a"

    answers.clear()
    assert answers.answer(one, ("q", 1), lambda: {"v": "d"})["v"] == "d"


def test_one_computation_per_question_at_a_time() -> None:
    answers = derived_payloads.RecentAnswers(max_age_seconds=60.0)
    owner = object()
    release = threading.Event()
    runs: list[int] = []

    def slow() -> dict[str, Any]:
        runs.append(1)
        release.wait(10.0)
        return {"total": 7}

    results: list[dict[str, Any]] = []
    threads = [
        threading.Thread(
            target=lambda: results.append(answers.answer(owner, ("ttft",), slow))
        )
        for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    time.sleep(0.2)
    release.set()
    for thread in threads:
        thread.join(10.0)

    assert runs == [1]
    assert [result["total"] for result in results] == [7, 7, 7, 7]
    assert len({result["computed_at"] for result in results}) == 1


def test_a_second_caller_waits_for_the_first_and_never_computes_beside_it() -> None:
    """7.91.1 + F-DB-6b: the wait is sliced, and never a duplicate compute.

    The leader is held past the bound. The follower is still waiting (its wait
    is a slice of ``wait_seconds``, re-checked), one computation has run, and
    releasing the leader gives both callers its answer.
    """

    answers = derived_payloads.RecentAnswers(max_age_seconds=60.0, wait_seconds=0.2)
    owner = object()
    computing = threading.Event()
    release = threading.Event()
    runs: list[int] = []

    def stuck() -> dict[str, Any]:
        runs.append(1)
        computing.set()
        release.wait(10.0)
        return {"total": 7}

    first: list[dict[str, Any]] = []
    second: list[dict[str, Any]] = []
    holder = threading.Thread(
        target=lambda: first.append(answers.answer(owner, ("stats",), stuck))
    )
    holder.start()
    assert computing.wait(10.0)
    follower = threading.Thread(
        target=lambda: second.append(answers.answer(owner, ("stats",), stuck))
    )
    follower.start()
    # Well past the 0.2 s slice the follower is still waiting, not computing.
    time.sleep(0.2 + 0.5)
    assert follower.is_alive()
    assert runs == [1]
    release.set()
    holder.join(10.0)
    follower.join(10.0)

    assert runs == [1]
    assert first and second
    assert first[0]["total"] == 7 and second[0]["total"] == 7
    assert first[0]["computed_at"] == second[0]["computed_at"]


def test_a_follower_takes_over_when_the_leader_raises() -> None:
    """A leader that raised removes itself; the follower then computes its own."""

    answers = derived_payloads.RecentAnswers(max_age_seconds=60.0, wait_seconds=10.0)
    owner = object()
    computing = threading.Event()
    release = threading.Event()
    calls: list[str] = []
    leader_result: list[str] = []

    def explode() -> dict[str, Any]:
        calls.append("leader")
        computing.set()
        release.wait(10.0)
        raise RuntimeError("the log went away")

    def run_leader() -> None:
        try:
            answers.answer(owner, ("stats",), explode)
        except RuntimeError as exc:
            leader_result.append(str(exc))

    holder = threading.Thread(target=run_leader)
    holder.start()
    assert computing.wait(10.0)
    follower_result: list[dict[str, Any]] = []

    def follower_compute() -> dict[str, Any]:
        calls.append("follower")
        return {"total": 3}

    def run_follower() -> None:
        follower_result.append(answers.answer(owner, ("stats",), follower_compute))

    follower = threading.Thread(target=run_follower)
    follower.start()
    time.sleep(0.2)
    release.set()
    holder.join(10.0)
    follower.join(10.0)

    assert leader_result == ["the log went away"]
    assert calls == ["leader", "follower"]
    assert follower_result and follower_result[0]["total"] == 3


def test_recent_and_keep_never_wait_or_compute() -> None:
    """The event loop's side of the minute-long answers (7.91.1, a search)."""

    answers = derived_payloads.RecentAnswers(max_age_seconds=60.0)
    owner = object()
    assert answers.recent(owner, ("stats", "q")) is None
    kept = answers.keep(owner, ("stats", "q"), {"total": 3})
    again = answers.recent(owner, ("stats", "q"))

    assert again == kept
    assert kept["total"] == 3
    assert isinstance(kept["computed_at"], float)
    # The same entry ``answer`` serves: no computation inside the minute.
    assert answers.answer(owner, ("stats", "q"), lambda: {"total": 99}) == kept


def test_a_failed_computation_is_not_kept() -> None:
    answers = derived_payloads.RecentAnswers(max_age_seconds=60.0)
    owner = object()

    def explode() -> dict[str, Any]:
        raise RuntimeError("the log went away")

    try:
        answers.answer(owner, ("origin",), explode)
    except RuntimeError:
        pass
    else:
        raise AssertionError("the failure was swallowed")
    assert answers.answer(owner, ("origin",), lambda: {"ok": True})["ok"] is True


def test_the_recent_answers_keep_a_bounded_number_of_questions() -> None:
    answers = derived_payloads.RecentAnswers(max_age_seconds=60.0, max_entries=3)
    owner = object()
    for index in range(5):
        answers.answer(owner, ("q", index), lambda index=index: {"v": index})

    assert len(answers._entries) == 3


# --------------------------------------------- F-DB-6b: single flights


def _cold_thread(payloads: list[dict[str, Any]], **kwargs: Any) -> threading.Thread:
    def target() -> None:
        payloads.append(cached_payload(**kwargs))

    return threading.Thread(target=target)


def test_concurrent_cold_callers_compute_the_entry_once(tmp_path: Path) -> None:
    """A cold entry is computed once for its (name, key); the rest wait for it."""

    cache = DerivedCache(tmp_path / "derived")
    started = threading.Event()
    release = threading.Event()
    calls: list[int] = []

    def compute() -> dict[str, Any]:
        calls.append(1)
        started.set()
        release.wait(10.0)
        return {"total": 5}

    results: list[dict[str, Any]] = []
    threads = [
        _cold_thread(results, name="thing", key="k1", compute=compute, cache=cache)
        for _ in range(3)
    ]
    for thread in threads:
        thread.start()
    assert started.wait(10.0)
    time.sleep(0.2)
    release.set()
    for thread in threads:
        thread.join(10.0)

    assert calls == [1]
    assert [answer["total"] for answer in results] == [5, 5, 5]
    assert all(answer["stale"] is False for answer in results)
    assert len({answer["computed_at"] for answer in results}) == 1
    with derived_payloads._refresh_lock:
        assert derived_payloads._cold_flights == {}


def test_two_cold_keys_compute_independently(tmp_path: Path) -> None:
    cache = DerivedCache(tmp_path / "derived")
    calls: list[str] = []

    def run(key: str) -> None:
        cached_payload(
            "thing",
            key=key,
            compute=lambda: calls.append(key) or {"key": key},
            cache=cache,
        )

    threads = [threading.Thread(target=run, args=(key,)) for key in ("k1", "k2")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10.0)
    assert sorted(calls) == ["k1", "k2"]


def test_a_failed_cold_compute_hands_the_entry_to_the_next_caller(
    tmp_path: Path,
) -> None:
    """The leader's error reaches the leader; a waiting caller computes instead."""

    cache = DerivedCache(tmp_path / "derived")
    started = threading.Event()
    release = threading.Event()
    calls: list[str] = []
    leader: list[str] = []
    follower: list[dict[str, Any]] = []

    def explode() -> dict[str, Any]:
        calls.append("leader")
        started.set()
        release.wait(10.0)
        raise RuntimeError("boom")

    def run_leader() -> None:
        try:
            cached_payload("thing", key="k1", compute=explode, cache=cache)
        except RuntimeError as exc:
            leader.append(str(exc))

    holder = threading.Thread(target=run_leader)
    holder.start()
    assert started.wait(10.0)
    second = threading.Thread(
        target=lambda: follower.append(
            cached_payload(
                "thing",
                key="k1",
                compute=lambda: calls.append("follower") or {"total": 9},
                cache=cache,
            )
        )
    )
    second.start()
    time.sleep(0.2)
    release.set()
    holder.join(10.0)
    second.join(10.0)

    assert leader == ["boom"]
    assert calls == ["leader", "follower"]
    assert follower[0]["total"] == 9 and follower[0]["stale"] is False
    stored = cache.read("thing")
    assert stored is not None and stored.payload == {"total": 9}
    with derived_payloads._refresh_lock:
        assert derived_payloads._cold_flights == {}


def test_a_new_key_during_a_refresh_replaces_the_refresh_job(tmp_path: Path) -> None:
    """A newer key is answered by the refresh already running, not the next call."""

    cache = DerivedCache(tmp_path / "derived")
    cached_payload("thing", key="k1", compute=lambda: {"total": 1}, cache=cache)
    first_started = threading.Event()
    release_first = threading.Event()
    started: list[str] = []

    def slow() -> dict[str, Any]:
        started.append("k2")
        first_started.set()
        release_first.wait(10.0)
        return {"total": 2}

    def fast() -> dict[str, Any]:
        started.append("k3")
        return {"total": 3}

    answer_k2 = cached_payload("thing", key="k2", compute=slow, cache=cache)
    assert first_started.wait(10.0)
    assert answer_k2["stale"] is True and answer_k2["refreshing"] is True
    # The data mark moved again while k2 was refreshing: k3 is the new job the
    # one worker takes next, and the caller is told it is being refreshed.
    answer_k3 = cached_payload("thing", key="k3", compute=fast, cache=cache)
    assert answer_k3["stale"] is True and answer_k3["refreshing"] is True
    release_first.set()
    _settle("thing")

    stored = cache.read("thing")
    assert stored is not None and stored.key == "k3"
    assert stored.payload == {"total": 3}
    fresh = cached_payload("thing", key="k3", compute=fast, cache=cache)
    assert fresh["stale"] is False and fresh["total"] == 3
    assert started == ["k2", "k3"]


def test_a_superseded_refresh_is_replaced_by_the_newer_answer(
    tmp_path: Path,
) -> None:
    """The older compute lands after the newer one: its result is dropped."""

    cache = DerivedCache(tmp_path / "derived")
    cached_payload("thing", key="k1", compute=lambda: {"total": 1}, cache=cache)
    first_started = threading.Event()
    release_first = threading.Event()

    def slow() -> dict[str, Any]:
        first_started.set()
        release_first.wait(10.0)
        return {"total": "old"}

    def fast() -> dict[str, Any]:
        return {"total": "new"}

    cached_payload("thing", key="k2", compute=slow, cache=cache)
    assert first_started.wait(10.0)
    cached_payload("thing", key="k3", compute=fast, cache=cache)
    # Fast k3 is computed (or queued) before the old k2 returns.
    release_first.set()
    _settle("thing")
    stored = cache.read("thing")
    assert stored is not None
    assert stored.key == "k3" and stored.payload == {"total": "new"}


# ------------------------------------------- R12: no job is stranded unwatched


def test_a_caller_arriving_as_the_worker_exits_is_not_left_without_an_owner(
    tmp_path: Path, monkeypatch
) -> None:
    """The lost wake: a job accepted after the worker saw an empty queue.

    The worker holds the lock that finds ``_refreshing[name] is None`` and
    unregisters itself in that same acquisition; the gate pauses it right after
    the lock is released. A caller arriving in that window must find no owner
    and start one, so the newer key is written and nothing is left pending.
    """

    cache = DerivedCache(tmp_path / "derived")
    name = "r12-gate-thing"
    cached_payload(name, key="k1", compute=lambda: {"total": 1}, cache=cache)
    gate = _ReleaseGate(
        derived_payloads._refresh_lock,
        worker_name=f"mcc-derived-{name}",
        pause_on=6,
    )
    # Armed before the worker starts. The worker's own releases, in order:
    # 1 the loop top that took k2; 2 the name-lock lookup; 3 the wanted check;
    # 4 the write-order update; 5 the pop after the write; 6 the exit out of
    # the empty-queue acquisition -- the window this test exists for.
    monkeypatch.setattr(derived_payloads, "_refresh_lock", gate)
    first = cached_payload(name, key="k2", compute=lambda: {"total": 2}, cache=cache)
    assert first["stale"] is True and first["refreshing"] is True
    assert gate.paused.wait(10.0)
    k3_started = threading.Event()
    k3_release = threading.Event()
    k3_calls: list[int] = []

    def slow_k3() -> dict[str, Any]:
        k3_calls.append(1)
        k3_started.set()
        k3_release.wait(10.0)
        return {"total": 3}

    try:
        answer = cached_payload(name, key="k3", compute=slow_k3, cache=cache)
        assert answer["refreshing"] is True
        # The newer job has a live owner before the dying worker's exit resumes.
        assert k3_started.wait(10.0)
    finally:
        gate.resume.set()
    # The late worker A must leave the new owner B registered while B computes
    # (a late exit that unregistered "whatever is there" would drop B and let a
    # hand-over start a second worker beside it -- one compute becomes two).
    dying_worker = gate.paused_thread
    assert dying_worker is not None
    dying_worker.join(10.0)
    with derived_payloads._refresh_lock:
        assert name in derived_payloads._refresh_workers
        assert name in derived_payloads._refreshing
    k3_release.set()
    _wait_for_stored_key(name, "k3", cache)
    _settle(name)
    assert k3_calls == [1]
    with derived_payloads._refresh_lock:
        assert name not in derived_payloads._refreshing
        assert name not in derived_payloads._refresh_workers


def test_a_thread_that_cannot_start_does_not_strand_the_name(
    tmp_path: Path, monkeypatch
) -> None:
    """A ``Thread.start`` failure must not leave a dead registration behind."""

    cache = DerivedCache(tmp_path / "derived")
    name = "r12-startfail-thing"
    cached_payload(name, key="k1", compute=lambda: {"total": 1}, cache=cache)
    real_thread = threading.Thread
    attempts: list[str] = []

    class _UnstartableThread(real_thread):
        def start(self) -> None:
            attempts.append("start")
            if len(attempts) == 1:
                raise RuntimeError("can't start new thread")
            real_thread.start(self)

    monkeypatch.setattr(derived_payloads.threading, "Thread", _UnstartableThread)
    with pytest.raises(RuntimeError):
        cached_payload(name, key="k2", compute=lambda: {"total": 2}, cache=cache)
    with derived_payloads._refresh_lock:
        assert name not in derived_payloads._refreshing
        assert name not in derived_payloads._refresh_workers
    # A later ask with a working thread computes and settles.
    again = cached_payload(name, key="k2", compute=lambda: {"total": 2}, cache=cache)
    assert again["stale"] is True and again["refreshing"] is True
    _wait_for_stored_key(name, "k2", cache)
    _settle(name)
    fresh = cached_payload(name, key="k2", compute=lambda: {"total": 99}, cache=cache)
    assert fresh["stale"] is False and fresh["total"] == 2


def test_a_dying_worker_with_a_newer_job_pending_does_not_strand_it(
    tmp_path: Path,
) -> None:
    """A BaseException in the old job hands the newer job to a fresh worker."""

    cache = DerivedCache(tmp_path / "derived")
    name = "r12-dying-thing"
    cached_payload(name, key="k1", compute=lambda: {"total": 1}, cache=cache)
    computing = threading.Event()
    release = threading.Event()
    ran: list[str] = []

    class _Boom(BaseException):
        pass

    def dying() -> dict[str, Any]:
        computing.set()
        release.wait(10.0)
        raise _Boom("the worker dies inside compute")

    answer_k2 = cached_payload(name, key="k2", compute=dying, cache=cache)
    assert answer_k2["refreshing"] is True
    assert computing.wait(10.0)
    # A newer key replaces the job while the dying one is still computing; the
    # worker that raises is the one that would have taken it next.
    answer_k3 = cached_payload(
        name, key="k3", compute=lambda: ran.append("k3") or {"total": 3}, cache=cache
    )
    assert answer_k3["refreshing"] is True
    release.set()
    _wait_for_stored_key(name, "k3", cache)
    _settle(name)
    assert ran == ["k3"]
    with derived_payloads._refresh_lock:
        assert name not in derived_payloads._refreshing
        assert name not in derived_payloads._refresh_workers


def test_same_key_retry_after_lost_wake_triggers_a_refresh(
    tmp_path: Path, monkeypatch
) -> None:
    """A same-key retry after the exit window is answered, never left stale."""

    cache = DerivedCache(tmp_path / "derived")
    name = "r12-samekey-thing"
    cached_payload(name, key="k1", compute=lambda: {"total": 1}, cache=cache)
    gate = _ReleaseGate(
        derived_payloads._refresh_lock,
        worker_name=f"mcc-derived-{name}",
        pause_on=3,
    )
    attempts: list[str] = []

    def flaky() -> dict[str, Any]:
        attempts.append("attempt")
        if len(attempts) == 1:
            raise RuntimeError("the first refresh failed")
        return {"total": 2}

    # Armed before the worker starts: its third release is the empty-queue exit
    # (the first compute failed, so the stored answer is still k1).
    monkeypatch.setattr(derived_payloads, "_refresh_lock", gate)
    first = cached_payload(name, key="k2", compute=flaky, cache=cache)
    assert first["stale"] is True and first["refreshing"] is True
    assert gate.paused.wait(10.0)
    try:
        # The same key is asked again right as the worker that would have taken
        # it leaves: the refreshed document must still be produced.
        retry = cached_payload(name, key="k2", compute=flaky, cache=cache)
        assert retry["stale"] is True and retry["refreshing"] is True
    finally:
        gate.resume.set()
    _wait_for_stored_key(name, "k2", cache)
    _settle(name)
    assert attempts == ["attempt", "attempt"]
    fresh = cached_payload(name, key="k2", compute=lambda: {"total": 99}, cache=cache)
    assert fresh["stale"] is False and fresh["total"] == 2
    with derived_payloads._refresh_lock:
        assert name not in derived_payloads._refreshing
        assert name not in derived_payloads._refresh_workers


# ------------------------- R21: awaited followers, newest-generation commits


class _RecordingCache(DerivedCache):
    """A DerivedCache that records every document it is asked to write."""

    def __init__(self, root: Path | str) -> None:
        super().__init__(root)
        self.writes: list[tuple[str, str]] = []

    def write(
        self,
        name: str,
        *,
        key: str,
        payload: Any,
        computed_at: float,
        compact: bool = False,
    ) -> bool:
        self.writes.append((name, key))
        return super().write(
            name,
            key=key,
            payload=payload,
            computed_at=computed_at,
            compact=compact,
        )


def test_a_recent_answers_follower_does_not_wait_forever_on_a_hung_leader() -> None:
    """Owner Q13: option A after the bound when there is no older answer."""

    async def scenario() -> None:
        answers = derived_payloads.RecentAnswers(max_age_seconds=60.0, wait_seconds=0.2)
        owner = object()
        started = threading.Event()
        release = threading.Event()
        calls: list[str] = []

        def stuck() -> dict[str, Any]:
            calls.append("leader")
            started.set()
            release.wait(10.0)
            return {"total": 7}

        def beside() -> dict[str, Any]:
            calls.append("follower")
            return {"total": 99}

        leader = asyncio.create_task(answers.answer_async(owner, ("stats",), stuck))
        while not started.is_set():
            await asyncio.sleep(0.01)
        began = time.monotonic()
        follower = await asyncio.wait_for(
            answers.answer_async(owner, ("stats",), beside), timeout=5.0
        )
        elapsed = time.monotonic() - began
        assert elapsed < 5.0
        # Honest status, no figures, and no second computation started.
        assert follower["computing"] is True
        assert follower["refreshing"] is True
        assert follower["computed_at"] is None
        assert "total" not in follower
        assert calls == ["leader"]
        release.set()
        assert (await leader)["total"] == 7

    asyncio.run(scenario())


def test_a_recent_answers_follower_past_the_bound_gets_the_older_answer_marked_stale(
    monkeypatch,
) -> None:
    """Owner Q13: option B -- a valid older answer with explicit freshness."""

    async def scenario() -> None:
        answers = derived_payloads.RecentAnswers(max_age_seconds=60.0, wait_seconds=0.2)
        owner = object()
        first = answers.answer(owner, ("stats",), lambda: {"total": 1})
        real_monotonic = time.monotonic
        offset = {"seconds": 0.0}
        monkeypatch.setattr(
            derived_payloads.time,
            "monotonic",
            lambda: real_monotonic() + offset["seconds"],
        )
        offset["seconds"] = 61.0
        started = threading.Event()
        release = threading.Event()

        def slow() -> dict[str, Any]:
            started.set()
            release.wait(10.0)
            return {"total": 2}

        leader = asyncio.create_task(answers.answer_async(owner, ("stats",), slow))
        while not started.is_set():
            await asyncio.sleep(0.01)
        follower = await asyncio.wait_for(
            answers.answer_async(owner, ("stats",), lambda: {"total": 3}), timeout=5.0
        )
        # The answer that question last produced, with its real age and the
        # running refresh both named.
        assert follower["total"] == 1
        assert follower["computed_at"] == first["computed_at"]
        assert follower["stale"] is True
        assert follower["refreshing"] is True
        release.set()
        assert (await leader)["total"] == 2

    asyncio.run(scenario())


def test_many_same_key_followers_do_not_consume_the_default_executor() -> None:
    """R21: followers await on the loop; the shared default pool stays free."""

    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        single = ThreadPoolExecutor(max_workers=1)
        loop.set_default_executor(single)
        answers = derived_payloads.RecentAnswers(max_age_seconds=60.0, wait_seconds=0.2)
        owner = object()
        started = threading.Event()
        release = threading.Event()

        def stuck() -> dict[str, Any]:
            started.set()
            release.wait(10.0)
            return {"total": 7}

        leader = asyncio.create_task(answers.answer_async(owner, ("stats",), stuck))
        while not started.is_set():
            await asyncio.sleep(0.01)
        followers = [
            asyncio.create_task(
                answers.answer_async(owner, ("stats",), lambda: {"total": 99})
            )
            for _ in range(12)
        ]
        for _ in range(50):
            with answers._lock:
                flight = next(iter(answers._computing.values()), None)
                if flight is not None and len(flight.waiters) >= len(followers):
                    break
            await asyncio.sleep(0.01)
        # With one slot in the default executor, twelve blocking followers
        # would have queued this behind them until the leader finished.
        unrelated = await asyncio.wait_for(
            asyncio.to_thread(lambda: "ran"), timeout=2.0
        )
        assert unrelated == "ran"
        results = await asyncio.wait_for(asyncio.gather(*followers), timeout=5.0)
        assert all(result["computing"] is True for result in results)
        release.set()
        assert (await leader)["total"] == 7
        single.shutdown(wait=False)

    asyncio.run(scenario())


def test_leader_cancellation_does_not_leave_followers_waiting() -> None:
    """A cancelled leader handler keeps ownership until its work settles."""

    async def scenario() -> None:
        answers = derived_payloads.RecentAnswers(
            max_age_seconds=60.0, wait_seconds=10.0
        )
        owner = object()
        started = threading.Event()
        release = threading.Event()
        calls: list[str] = []

        def compute() -> dict[str, Any]:
            calls.append("leader")
            started.set()
            release.wait(10.0)
            return {"total": 7}

        def beside() -> dict[str, Any]:
            calls.append("follower")
            return {"total": 99}

        leader = asyncio.create_task(answers.answer_async(owner, ("stats",), compute))
        while not started.is_set():
            await asyncio.sleep(0.01)
        follower = asyncio.create_task(answers.answer_async(owner, ("stats",), beside))
        for _ in range(50):
            with answers._lock:
                flight = next(iter(answers._computing.values()), None)
                if flight is not None and flight.waiters:
                    break
            await asyncio.sleep(0.01)
        leader.cancel()
        with pytest.raises(asyncio.CancelledError):
            await leader
        release.set()
        result = await asyncio.wait_for(follower, timeout=10.0)
        assert result["total"] == 7
        assert calls == ["leader"]

    asyncio.run(scenario())


def test_a_cold_follower_awaits_on_the_loop_and_reports_computing_past_the_bound(
    tmp_path: Path,
) -> None:
    """cached_payload_async: option A for a cold entry, one compute only."""

    async def scenario() -> None:
        cache = DerivedCache(tmp_path / "derived")
        name = "r21-cold-async-thing"
        started = threading.Event()
        release = threading.Event()
        calls: list[str] = []

        def slow() -> dict[str, Any]:
            calls.append("leader")
            started.set()
            release.wait(10.0)
            return {"total": 5}

        leader = asyncio.create_task(
            derived_payloads.cached_payload_async(
                name, key="k1", compute=slow, cache=cache, wait_seconds=0.2
            )
        )
        while not started.is_set():
            await asyncio.sleep(0.01)
        follower = await asyncio.wait_for(
            derived_payloads.cached_payload_async(
                name,
                key="k1",
                compute=lambda: calls.append("follower") or {"total": 9},
                cache=cache,
                wait_seconds=0.2,
            ),
            timeout=5.0,
        )
        assert follower["computing"] is True
        assert follower["refreshing"] is True
        assert follower["computed_at"] is None
        assert "total" not in follower
        assert calls == ["leader"]
        release.set()
        done = await leader
        assert done["total"] == 5 and done["stale"] is False
        fresh = await derived_payloads.cached_payload_async(
            name, key="k1", compute=lambda: {"total": 99}, cache=cache
        )
        assert fresh["total"] == 5 and fresh["stale"] is False

    asyncio.run(scenario())


def test_a_sync_and_an_async_cold_caller_share_one_computation(
    tmp_path: Path,
) -> None:
    """Both paths share the flight registry: one compute, both answers."""

    cache = DerivedCache(tmp_path / "derived")
    name = "r21-shared-flight-thing"
    started = threading.Event()
    release = threading.Event()
    calls: list[str] = []

    def slow() -> dict[str, Any]:
        calls.append("leader")
        started.set()
        release.wait(10.0)
        return {"total": 8}

    sync_result: list[dict[str, Any]] = []
    leader = threading.Thread(
        target=lambda: sync_result.append(
            cached_payload(name, key="k1", compute=slow, cache=cache)
        )
    )
    leader.start()
    assert started.wait(10.0)

    async def follower() -> dict[str, Any]:
        return await derived_payloads.cached_payload_async(
            name, key="k1", compute=lambda: {"total": 99}, cache=cache
        )

    async def scenario() -> dict[str, Any]:
        task = asyncio.create_task(follower())
        await asyncio.sleep(0.1)
        release.set()
        return await asyncio.wait_for(task, timeout=10.0)

    answer = asyncio.run(scenario())
    leader.join(10.0)
    assert calls == ["leader"]
    assert answer["total"] == 8 and answer["stale"] is False
    assert sync_result and sync_result[0]["total"] == 8
    assert answer["computed_at"] == sync_result[0]["computed_at"]


def test_a_superseded_refresh_is_not_written(tmp_path: Path) -> None:
    """R21: the older key's answer is discarded unwritten."""

    cache = _RecordingCache(tmp_path / "derived")
    name = "r21-superseded-thing"
    cached_payload(name, key="k1", compute=lambda: {"total": 1}, cache=cache)
    started = threading.Event()
    release = threading.Event()

    def slow() -> dict[str, Any]:
        started.set()
        release.wait(10.0)
        return {"total": 2}

    first = cached_payload(name, key="k2", compute=slow, cache=cache)
    assert first["stale"] is True and first["refreshing"] is True
    assert started.wait(10.0)
    second = cached_payload(name, key="k3", compute=lambda: {"total": 3}, cache=cache)
    assert second["stale"] is True and second["refreshing"] is True
    release.set()
    _wait_for_stored_key(name, "k3", cache)
    _settle(name)
    assert [key for _name, key in cache.writes] == ["k1", "k3"]
    stored = cache.read(name)
    assert stored is not None and stored.key == "k3"
    assert stored.payload == {"total": 3}


def test_a_failed_newer_refresh_leaves_the_older_document_marked_stale(
    tmp_path: Path,
) -> None:
    """A failed newer key keeps the older document, and it says it is stale."""

    cache = DerivedCache(tmp_path / "derived")
    name = "r21-failed-newer-thing"
    cached_payload(name, key="k1", compute=lambda: {"total": 1}, cache=cache)
    cached_payload(name, key="k2", compute=lambda: {"total": 2}, cache=cache)
    _wait_for_stored_key(name, "k2", cache)
    _settle(name)

    def explode() -> dict[str, Any]:
        raise RuntimeError("the newer refresh failed")

    answer = cached_payload(name, key="k3", compute=explode, cache=cache)
    assert answer["stale"] is True and answer["total"] == 2
    _settle(name)
    stored = cache.read(name)
    assert stored is not None and stored.key == "k2"
    assert stored.payload == {"total": 2}
    again = cached_payload(name, key="k3", compute=lambda: {"total": 3}, cache=cache)
    assert again["stale"] is True and again["total"] == 2
    assert again["refreshing"] is True
    _wait_for_stored_key(name, "k3", cache)
    _settle(name)
    fresh = cached_payload(name, key="k3", compute=lambda: {"total": 99}, cache=cache)
    assert fresh["stale"] is False and fresh["total"] == 3


def test_two_cold_keys_for_one_name_do_not_overwrite_newer_with_older(
    tmp_path: Path,
) -> None:
    """R21: two cold keys of one name race on one file; the newer wins."""

    cache = DerivedCache(tmp_path / "derived")
    name = "r21-two-keys-thing"
    old_started = threading.Event()
    old_release = threading.Event()
    calls: list[str] = []
    old_result: list[dict[str, Any]] = []

    def old_compute() -> dict[str, Any]:
        calls.append("k_old")
        old_started.set()
        old_release.wait(10.0)
        return {"value": "old"}

    old = threading.Thread(
        target=lambda: old_result.append(
            cached_payload(name, key="k_old", compute=old_compute, cache=cache)
        )
    )
    old.start()
    assert old_started.wait(10.0)
    new = cached_payload(
        name,
        key="k_new",
        compute=lambda: calls.append("k_new") or {"value": "new"},
        cache=cache,
    )
    assert new["value"] == "new" and new["stale"] is False
    stored = cache.read(name)
    assert stored is not None and stored.key == "k_new"
    old_release.set()
    old.join(10.0)
    stored = cache.read(name)
    assert stored is not None and stored.key == "k_new"
    assert stored.payload == {"value": "new"}
    fresh = cached_payload(
        name, key="k_new", compute=lambda: {"value": "nope"}, cache=cache
    )
    assert fresh["value"] == "new" and fresh["stale"] is False
    assert calls == ["k_old", "k_new"]
    assert old_result and old_result[0]["value"] == "old"


class _SaturatedPool:
    """A real one-worker executor that queues one submission behind a blocker.

    Models the shared ``_computing_pool`` at saturation: the chosen submission
    (the leader's compute item) waits behind a blocker that holds the only
    worker, so cancelling the awaiting handler cancels that item before it
    starts (PR557-C1).
    """

    def __init__(self, *, block_on: int) -> None:
        self.inner = ThreadPoolExecutor(max_workers=1)
        self._block_on = block_on
        self.submissions = 0
        self.blocked = threading.Event()
        self.release = threading.Event()

    def _occupy(self) -> None:
        self.blocked.set()
        self.release.wait(10.0)

    def submit(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        self.submissions += 1
        if self.submissions == self._block_on:
            self.inner.submit(self._occupy)
        return self.inner.submit(func, *args, **kwargs)


def test_a_queued_cold_leader_cancelled_before_it_starts_cleans_up_its_flight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR557-C1: a cold leader cancelled while its pool item is queued."""

    async def scenario() -> None:
        cache = DerivedCache(tmp_path / "derived")
        name = "r21-cancel-before-start-cold"
        flight_key = (name, "k1")
        pool = _SaturatedPool(block_on=2)
        monkeypatch.setattr(derived_payloads, "_computing_pool", lambda: pool)
        calls: list[str] = []

        def leader_compute() -> dict[str, Any]:
            calls.append("leader")
            return {"total": 5}

        def follower_compute() -> dict[str, Any]:
            calls.append("follower")
            return {"total": 9}

        try:
            leader = asyncio.create_task(
                derived_payloads.cached_payload_async(
                    name,
                    key="k1",
                    compute=leader_compute,
                    cache=cache,
                    wait_seconds=0.2,
                )
            )
            for _ in range(500):
                if pool.blocked.is_set():
                    break
                await asyncio.sleep(0.01)
            assert pool.blocked.is_set()
            with derived_payloads._refresh_lock:
                stuck = derived_payloads._cold_flights.get(flight_key)
            assert stuck is not None and calls == []

            leader.cancel()
            with pytest.raises(asyncio.CancelledError):
                await leader
            # The queued item never started: its flight is gone and settled.
            with derived_payloads._refresh_lock:
                assert stuck not in derived_payloads._cold_flights.values()
            assert stuck.event.is_set()

            # A follower arriving now is not parked behind the dead flight:
            # once the pool frees it computes, and the abandoned leader never
            # ran and nothing is computed twice.
            follower = asyncio.create_task(
                derived_payloads.cached_payload_async(
                    name,
                    key="k1",
                    compute=follower_compute,
                    cache=cache,
                    wait_seconds=0.2,
                )
            )
            await asyncio.sleep(0.05)
            assert not follower.done()
            pool.release.set()
            result = await asyncio.wait_for(follower, timeout=5.0)
            assert result["total"] == 9 and result["stale"] is False
            assert calls == ["follower"]
            with derived_payloads._refresh_lock:
                assert derived_payloads._cold_flights == {}
        finally:
            pool.release.set()
            pool.inner.shutdown(wait=False)

    asyncio.run(scenario())


def test_a_queued_recent_answers_leader_cancelled_before_it_starts_wakes_followers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR557-C1: a queued answer leader cancelled before start hands over."""

    async def scenario() -> None:
        pool = _SaturatedPool(block_on=1)
        monkeypatch.setattr(derived_payloads, "_computing_pool", lambda: pool)
        answers = derived_payloads.RecentAnswers(
            max_age_seconds=60.0, wait_seconds=10.0
        )
        owner = object()
        key = ("stats",)
        full_key = (id(owner), *key)
        calls: list[str] = []

        def leader_compute() -> dict[str, Any]:
            calls.append("leader")
            return {"total": 5}

        def follower_compute() -> dict[str, Any]:
            calls.append("follower")
            return {"total": 9}

        try:
            leader = asyncio.create_task(
                answers.answer_async(owner, key, leader_compute)
            )
            for _ in range(500):
                if pool.blocked.is_set():
                    break
                await asyncio.sleep(0.01)
            assert pool.blocked.is_set()
            with answers._lock:
                stuck = answers._computing.get(full_key)
            assert stuck is not None and calls == []

            follower = asyncio.create_task(
                answers.answer_async(owner, key, follower_compute)
            )
            for _ in range(200):
                with answers._lock:
                    if stuck.waiters:
                        break
                await asyncio.sleep(0.01)
            assert len(stuck.waiters) == 1

            leader.cancel()
            with pytest.raises(asyncio.CancelledError):
                await leader
            # Woken by the cleanup: the follower re-checks, finds no flight
            # and takes the computation over (its item queues on the pool).
            for _ in range(200):
                with answers._lock:
                    if stuck not in answers._computing.values():
                        break
                await asyncio.sleep(0.01)
            assert stuck not in answers._computing.values()
            assert stuck.event.is_set()
            await asyncio.sleep(0.05)
            assert not follower.done()

            pool.release.set()
            result = await asyncio.wait_for(follower, timeout=5.0)
            assert result["total"] == 9
            assert calls == ["follower"]
            with answers._lock:
                assert answers._computing == {}
            # A later question computes normally: nothing is left stranded.
            later = await asyncio.wait_for(
                answers.answer_async(owner, ("ttft",), lambda: {"total": 11}),
                timeout=5.0,
            )
            assert later["total"] == 11
        finally:
            pool.release.set()
            pool.inner.shutdown(wait=False)

    asyncio.run(scenario())


def test_an_older_refresh_does_not_overwrite_a_newer_cold_flight_document(
    tmp_path: Path,
) -> None:
    """PR557-C5: a still-wanted refresh job ordered before a newer cold flight.

    The refresh worker checked only that its job was still wanted. A newer
    cold-flight document committed for the same name while that refresh was
    computing was then overwritten by the older refresh. The worker now
    applies the same per-name order gate _commit_document does.
    """

    cache = _RecordingCache(tmp_path / "derived")
    name = "r21-refresh-vs-newer-cold"
    cached_payload(name, key="k1", compute=lambda: {"total": 1}, cache=cache)
    started = threading.Event()
    release = threading.Event()

    def slow_refresh() -> dict[str, Any]:
        started.set()
        release.wait(10.0)
        return {"total": 2}

    stale_answer = cached_payload(
        name, key="k2", compute=slow_refresh, cache=cache, serve_stale=True
    )
    assert stale_answer["stale"] is True and stale_answer["total"] == 1
    assert started.wait(10.0)
    # A newer computation (a cold flight, serve_stale off) commits its own
    # document for the same name while the older refresh is still computing.
    fresh = cached_payload(
        name,
        key="k3",
        compute=lambda: {"total": 3},
        cache=cache,
        serve_stale=False,
    )
    assert fresh["total"] == 3 and fresh["stale"] is False
    stored = cache.read(name)
    assert stored is not None and stored.key == "k3"
    # The older refresh finishes while its job is still the wanted one, but
    # its order is behind the document that landed: it must not be written.
    release.set()
    _settle(name)
    stored = cache.read(name)
    assert stored is not None and stored.key == "k3"
    assert stored.payload == {"total": 3}
    assert [key for _name, key in cache.writes] == ["k1", "k3"]
