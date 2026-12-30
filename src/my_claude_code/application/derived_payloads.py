"""Derived dashboard payloads that survive a restart.

The dashboard re-derives everything expensive from zero on every start. The
cost breakdown is the clearest case and the one this module is built around:
twelve seconds of six full scans over a multi-gigabyte log, recomputed after
every restart even when not one request has been logged in between.

The policy, in one sentence: **store the answer next to the fingerprint of the
data that produced it, serve the stored answer the instant that fingerprint
still matches, and when it does not, still answer immediately -- with the
stored payload, marked stale -- while a fresh one is computed off the request
path.**

Three properties this is written to have, and the tests hold each:

- A matching key is not a guess. ``RequestLogStore.data_mark`` changes on an
  insert, on a prune and on any migration marker, so an entry that matches is
  the same answer the raw query would give -- proven by the equality test that
  compares a cache hit against a fresh computation.
- Nothing blocks on a recomputation. A stale entry is served as it stands with
  ``stale: true`` and the time it was computed; the refresh runs on a worker
  thread and lands in the next request.
- A cold cache behaves exactly as every release before this one: compute, then
  answer. The first open on a fresh install is unchanged.

Where the layers sit: the key comes from ``core`` (it is a fact about the
database), the store is a ``core`` module that takes a path, and the decision
about *which* directory -- the config dir's ``cache/derived`` -- is made here,
because ``core`` may not import ``config``.
"""

import asyncio
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from loguru import logger

from my_claude_code.config.paths import config_dir_path
from my_claude_code.core.derived_cache import DerivedCache, DerivedEntry
from my_claude_code.core.request_log import RequestLogStore

#: The subdirectory of the config dir these documents live in. Beside
#: ``models-dev.json`` and the LiteLLM price index, which are the other two
#: derived things already kept on disk.
DERIVED_CACHE_DIRNAME = "cache"
DERIVED_CACHE_SUBDIR = "derived"

#: How old the Analytics totals may be, in seconds. Raised from 60 s to 900 s
#: (15 minutes) in PR-IO-1: with `data_mark` moving on every insert, a 60 s cap
#: rebuilt the multi-GB all-time aggregates ~80 times in 14.5 h even on 1-2 new
#: requests. Every card shows ``computed_at``; manual Refresh / Clear-log
#: invalidation are unaffected.
ANALYTICS_MAX_AGE_SECONDS = 900.0

#: PR-IO-2 (6A): max auto-refresh age for Class 1 rollup-backed panels
#: (< 5 MB / < 50 ms per refresh). Raw-scan fallbacks stay at
#: ``ANALYTICS_MAX_AGE_SECONDS`` (900 s).
REQUESTS_ROLLUP_MAX_AGE_SECONDS = 60.0

#: The most filter combinations the in-memory answers keep. The same bound the
#: store's own five-second cache uses, for the same reason: a reader trying
#: filters must not grow a dictionary for the life of the process.
RECENT_ANSWERS_MAX_ENTRIES = 64

#: Longest one wait of a second caller for an Analytics answer someone else is
#: already computing (7.91.1). A follower waits in slices of this and re-checks
#: the flight after each: it never computes the same answer beside the leader
#: (F-DB-6b), and a flight always ends by setting its event, in the leader's
#: ``finally``, so a follower can never wait on a thread that has exited. A
#: leader that raised removes itself, and the follower then takes over the
#: computation and sees the same exception. A free-text search never waits here
#: at all -- it waits on its own pass (``application.search_jobs``).
#:
#: Since R21 (owner Q13) it is also the bound of an awaited follower: the HTTP
#: routes await an answer on the event loop, and after this long without one
#: they fall back honestly instead of waiting for ever --
#:   * an older stored answer for the same question is served with
#:     ``stale: True`` and ``refreshing: True`` (option B);
#:   * with no older answer at all the reply is the "computing" status below
#:     (option A: ``computing: True``, no numbers).
#: Never a duplicate computation (option C): the owner keeps computing and the
#: next request is served from what it wrote. No new setting was introduced.
RECENT_ANSWER_WAIT_SECONDS = 30.0

#: What an awaited follower gets when its bound passed and there is no earlier
#: answer to serve. It carries no figures, so nothing in it can be read as a
#: fresh number; ``computed_at: None`` and ``computing: True`` say why.
_COMPUTING_STATUS: dict[str, Any] = {
    "computing": True,
    "refreshing": True,
    "stale": True,
    "computed_at": None,
    "counting": True,
}


def _computing_payload() -> dict[str, Any]:
    """A fresh copy of the honest "still computing, no answer yet" status."""

    return dict(_COMPUTING_STATUS)


_pool_lock = threading.Lock()
_pool: ThreadPoolExecutor | None = None


def _computing_pool() -> ThreadPoolExecutor:
    """The dedicated executor derived computations run on (R21).

    The async routes used to run the whole ``cached_payload`` / ``answer`` call
    on the event loop's shared default executor -- including a follower's wait
    for the leader, so sixteen waiting tabs held sixteen default workers and
    unrelated ``asyncio.to_thread`` work (provider construction, the OAuth
    prologue, admin reads) queued behind a twelve-second scan. Now the leader's
    computation (and the cache read/write beside it) runs here, and a follower
    awaits an asyncio Future on the loop itself -- no thread at all while it
    waits. Sized like asyncio's own default executor; its threads exist only
    while computations run. Every existing dedicated pool is left alone.
    """

    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(
                max_workers=max(4, min(32, (os.cpu_count() or 1) + 4)),
                thread_name_prefix="mcc-derived-compute",
            )
        return _pool


def _wake_future(future: asyncio.Future[None]) -> None:
    if not future.done():
        future.set_result(None)


def _notify_waiters(
    waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]],
) -> None:
    for loop, future in waiters:
        try:
            loop.call_soon_threadsafe(_wake_future, future)
        except RuntimeError:
            # The waiter's loop is closed: nobody is left to wake.
            continue


class _Flight:
    """One computation some caller or worker is already running."""

    __slots__ = ("error", "event", "order", "waiters")

    def __init__(self, order: int = 0) -> None:
        self.event = threading.Event()
        self.error: BaseException | None = None
        #: Monotonic request order (under ``_refresh_lock``): a document is
        #: never replaced by one requested before the document already written.
        self.order = order
        #: Awaiting followers, registered under ``_refresh_lock`` while the
        #: flight is still in the registry.
        self.waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = []

    def settle(self) -> None:
        """Wake every follower, thread and coroutine alike."""

        self.event.set()
        waiters, self.waiters = self.waiters, []
        _notify_waiters(waiters)


class _RefreshJob:
    """A derived payload's wanted refresh: which key, how, compact or not."""

    __slots__ = ("compact", "compute", "key", "key_of", "order")

    def __init__(
        self,
        key: str,
        compute: Callable[[], dict[str, Any]],
        compact: bool,
        order: int = 0,
        key_of: Callable[[dict[str, Any]], str] | None = None,
    ) -> None:
        self.key = key
        self.compute = compute
        self.compact = compact
        self.order = order
        #: When the computation itself decides the stored key (the latency
        #: document writes the mark its rows were actually read under).
        self.key_of = key_of


_refresh_lock = threading.Lock()
#: The refresh wanted per name (the newest key asked for), and the one worker
#: thread per name running it. A dict, not a set, since F-DB-6b: a newer key
#: asked for while an older refresh runs replaces the job the worker takes next
#: instead of being dropped (the older answer is discarded). Membership tests
#: (``name in _refreshing``) still say whether a refresh is in flight.
#: Both dicts are changed only under ``_refresh_lock``, as one decision (R12).
_refreshing: dict[str, _RefreshJob] = {}
_refresh_workers: dict[str, threading.Thread] = {}
#: Cold misses being computed right now, by ``(name, key)``: the first caller
#: computes, later callers for the same entry wait for that answer instead of
#: each running the same computation (F-DB-6b).
_cold_flights: dict[tuple[str, str], _Flight] = {}
#: Monotonic request order (R21), assigned under ``_refresh_lock``.
_next_order = 0
#: The highest order whose document has been written per name, and one commit
#: lock per name so two computations that finish out of order cannot replace a
#: newer document with an older one (R21). Bounded by the names the callers use.
_write_order: dict[str, int] = {}
_name_locks: dict[str, threading.Lock] = {}


def _name_write_lock(name: str) -> threading.Lock:
    """The commit lock of one name: serialises the atomic replace (R21)."""

    with _refresh_lock:
        lock = _name_locks.get(name)
        if lock is None:
            lock = threading.Lock()
            _name_locks[name] = lock
        return lock


def _commit_document(
    cache: DerivedCache,
    name: str,
    *,
    order: int,
    key: str,
    payload: Any,
    computed_at: float,
    compact: bool,
) -> bool:
    """Write the document under ``name`` unless a newer computation already did.

    R21: two cold leaders (or a cold leader and the refresh worker) for one
    name can finish in either order; the one requested later must win, so the
    commit lock serialises the replacements and the order gate refuses an
    older document once a newer one has landed. Returns whether it was written.
    """

    with _name_write_lock(name):
        with _refresh_lock:
            superseded = order < _write_order.get(name, -1)
        if superseded:
            return False
        written = cache.write(
            name, key=key, payload=payload, computed_at=computed_at, compact=compact
        )
        if written:
            with _refresh_lock:
                if order > _write_order.get(name, -1):
                    _write_order[name] = order
        return written


def _abandon_cold_flight(flight_key: tuple[str, str], flight: _Flight) -> None:
    """Remove one cold flight and wake its followers.

    The worker's ``finally`` and, for a leader cancelled while its item was
    still queued on a saturated pool, the cancelled handler itself (PR557-C1)
    call this. Removing under the lock while checking identity keeps a flight
    another caller already owns untouched.
    """

    with _refresh_lock:
        if _cold_flights.get(flight_key) is flight:
            _cold_flights.pop(flight_key, None)
        waiters = flight.waiters
        flight.waiters = []
    flight.event.set()
    _notify_waiters(waiters)


def _run_cold_leader(
    store: DerivedCache,
    name: str,
    key: str,
    compute: Callable[[], dict[str, Any]],
    flight: _Flight,
    flight_key: tuple[str, str],
    compact: bool,
    key_of: Callable[[dict[str, Any]], str] | None,
) -> tuple[dict[str, Any], float]:
    """Compute a cold entry once, commit it, and settle its flight.

    Runs on whichever thread owns the leader (the caller's, or the dedicated
    pool for the async path). The flight is settled HERE, in this function's
    ``finally`` -- not by an awaiting coroutine -- so a cancelled handler
    leaves the ownership and the followers intact while the work settles.
    """

    try:
        payload = compute()
        computed_at = time.time()
        _commit_document(
            store,
            name,
            order=flight.order,
            key=key_of(payload) if key_of is not None else key,
            payload=payload,
            computed_at=computed_at,
            compact=compact,
        )
        return payload, computed_at
    except BaseException as exc:
        flight.error = exc
        raise
    finally:
        _abandon_cold_flight(flight_key, flight)


def derived_cache() -> DerivedCache:
    """The process's derived-payload store, under the *resolved* config dir.

    Resolved on every call rather than cached in a module global: the config
    directory is itself resolved per process and the hermetic test guard
    redirects it, and a global captured at import time would write into whatever
    home the first import happened to see.
    """

    return DerivedCache(
        config_dir_path() / DERIVED_CACHE_DIRNAME / DERIVED_CACHE_SUBDIR
    )


def _mark_fresh(payload: dict[str, Any], entry: DerivedEntry) -> dict[str, Any]:
    payload["stale"] = False
    payload["computed_at"] = entry.computed_at
    return payload


def _mark_stale(payload: dict[str, Any], entry: DerivedEntry) -> dict[str, Any]:
    payload["stale"] = True
    payload["computed_at"] = entry.computed_at
    return payload


def _start_refresh(
    name: str,
    key: str,
    compute: Callable[[], dict[str, Any]],
    cache: DerivedCache,
    compact: bool,
    key_of: Callable[[dict[str, Any]], str] | None = None,
) -> None:
    """Recompute ``name`` on its one worker thread (its answer is refreshing).

    One worker per name, because the page polls: without it three refreshes of
    a twelve-second payload would be in flight at once after a single reload,
    all computing the same answer. The worker is handed the newest key asked
    for: a caller arriving with the same key the refresh is already computing
    only says so, and a caller arriving with a newer key (the data mark moved
    while an older refresh ran) replaces the job the worker takes next -- the
    older answer is discarded unwritten, and the newer question is answered
    without waiting for a later call (F-DB-6b). A failed refresh leaves the
    stored answer alone and clears the job, so the next call asks again.
    Returns ``None`` as it always has; the caller's answer says
    ``refreshing: True`` whenever it got here (the ask is either the job being
    computed or the one that replaces it).
    """

    global _next_order
    with _refresh_lock:
        current = _refreshing.get(name)
        if (
            current is not None
            and current.key == key
            and _refresh_workers.get(name) is not None
        ):
            return
        if current is None or current.key != key:
            _next_order += 1
            job = _RefreshJob(key, compute, compact, _next_order, key_of)
            _refreshing[name] = job
        else:
            # Same question, but no owner is registered for it (it is not
            # supposed to happen; a stale state is repaired rather than
            # answered with nothing running). Keep the accepted job.
            job = current
        if _refresh_workers.get(name) is None:
            worker = threading.Thread(
                target=_refresh_worker,
                args=(name, cache),
                name=f"mcc-derived-{name}",
                daemon=True,
            )
            _refresh_workers[name] = worker
            try:
                worker.start()
            except BaseException:
                # The thread never ran, so its ``finally`` will never run
                # either: undo the registration here or every later ask for
                # this name would believe a worker exists (R12).
                if _refresh_workers.get(name) is worker:
                    _refresh_workers.pop(name, None)
                if _refreshing.get(name) is job:
                    _refreshing.pop(name, None)
                raise


def _refresh_worker(name: str, cache: DerivedCache) -> None:
    """The one worker of ``name``: compute the wanted job, write, repeat if replaced."""

    thread = threading.current_thread()
    active: _RefreshJob | None = None
    try:
        while True:
            with _refresh_lock:
                job = _refreshing.get(name)
                if job is None:
                    active = None
                    # R12: the worker leaves the registry in the same lock
                    # acquisition that found nothing left to do, so a caller
                    # arriving with a new job (which checks this registry under
                    # the same lock) always sees either a live owner or none
                    # and starts one. Before, the removal sat in ``finally``
                    # with the lock released in between and a job accepted in
                    # that window had no worker for good.
                    if _refresh_workers.get(name) is thread:
                        _refresh_workers.pop(name, None)
                    return
                active = job
            payload: dict[str, Any] | None = None
            failed = False
            try:
                payload = job.compute()
            except Exception as exc:
                failed = True
                logger.warning(
                    "Derived payload {} could not be refreshed: {}", name, exc
                )
            if payload is not None:
                # R21: commit only the newest generation. A newer key asked for
                # while this one computed replaced the job; its answer must not
                # be overwritten by this older one, so the job is checked again
                # under the lock immediately before the write and the write is
                # skipped when superseded (the docstring's "discarded
                # unwritten" is now true). The job stays registered during the
                # write, so a caller asking for the same key coalesces with it
                # instead of queueing a second computation. The per-name commit
                # lock serialises this replace against a cold leader's, and the
                # order gate refuses an older document once a newer landed.
                # PR557-C5: the same order gate as _commit_document -- a still
                # wanted job requested before a newer cold-flight document for
                # this name must not overwrite it.
                with _name_write_lock(name):
                    with _refresh_lock:
                        wanted = _refreshing.get(name) is job and not (
                            job.order < _write_order.get(name, -1)
                        )
                    if wanted:
                        write_key = (
                            job.key_of(payload) if job.key_of is not None else job.key
                        )
                        try:
                            written = cache.write(
                                name,
                                key=write_key,
                                payload=payload,
                                computed_at=time.time(),
                                compact=job.compact,
                            )
                        except Exception as exc:
                            written = False
                            logger.warning(
                                "Derived payload {} could not be stored: {}",
                                name,
                                exc,
                            )
                        if written:
                            with _refresh_lock:
                                if job.order > _write_order.get(name, -1):
                                    _write_order[name] = job.order
                        else:
                            failed = True
            with _refresh_lock:
                # Claim the job only while it is still the one wanted. A newer
                # key asked for while this one computed replaced it; the loop
                # takes the newer job next.
                current = _refreshing.get(name) is job
                if current:
                    _refreshing.pop(name, None)
                    active = None
            if failed or not current:
                # Failed: the job is cleared, so the loop exits unless a newer
                # job was asked for meanwhile. Replaced: loop, take the newer.
                continue
    finally:
        with _refresh_lock:
            # Keep the worker-identity check: a late worker never removes a
            # newer owner's registration.
            if _refresh_workers.get(name) is thread:
                _refresh_workers.pop(name, None)
            pending = _refreshing.get(name)
            if active is not None and pending is active:
                # A worker that died inside a computation or a write (a
                # BaseException) must not leave the job it held claiming a
                # refresh is running.
                _refreshing.pop(name, None)
                pending = None
            if pending is not None and _refresh_workers.get(name) is None:
                # A newer job had already been accepted when this worker died
                # with the exception. Hand it to a fresh owner here: a job left
                # in ``_refreshing`` with no worker would be answered "already
                # refreshing" (same key) or wait (newer key) forever (R12).
                replacement = threading.Thread(
                    target=_refresh_worker,
                    args=(name, cache),
                    name=f"mcc-derived-{name}",
                    daemon=True,
                )
                _refresh_workers[name] = replacement
                try:
                    replacement.start()
                except BaseException:
                    if _refresh_workers.get(name) is replacement:
                        _refresh_workers.pop(name, None)
                    if _refreshing.get(name) is pending:
                        _refreshing.pop(name, None)
                    logger.warning(
                        "Derived payload {} could not be refreshed: no worker "
                        "could be started.",
                        name,
                    )


def cached_payload(
    name: str,
    *,
    key: str,
    compute: Callable[[], dict[str, Any]],
    cache: DerivedCache | None = None,
    compact: bool = False,
    serve_stale: bool = True,
    min_age_seconds: float = 0.0,
    key_of: Callable[[dict[str, Any]], str] | None = None,
) -> dict[str, Any]:
    """Answer from the stored payload where possible, never by waiting.

    Returns a payload carrying two extra fields: ``stale`` and ``computed_at``
    (a stale answer also says whether a recomputation is ``refreshing`` it).
    Everything else is exactly what ``compute`` produced, on this call or on
    an earlier one under the same key.

    ``serve_stale=False`` for a payload that must never lag its inputs. The
    cost breakdown may show figures from a minute ago and say so; a page that
    renders a setting the reader just changed may not, because the stale answer
    would look like the write failed. Such an entry still skips the whole
    computation whenever the key matches -- which is the restart case this
    exists for -- and simply recomputes when it does not.

    ``min_age_seconds`` is how old a stale answer must be before a changed key
    starts a recomputation. Zero is every release before 7.69.4: a key that
    moves on every insert recomputed back to back for as long as requests
    flowed. A younger stale answer is served as it is, saying so.

    ``key_of`` lets the computation name the key its answer is stored under
    (the latency document writes the data mark its rows were read under, from
    one snapshot). Without it the document is stored under ``key``.

    A cold entry -- nothing stored, or nothing usable -- is computed once for
    its ``(name, key)`` while the other callers for that same entry wait for
    that answer instead of each running the computation beside it (F-DB-6b).
    A stored answer being refreshed is still served immediately, as above.
    A document is never replaced by one requested before the document already
    written (R21: newest computation wins across concurrent keys of a name).
    """

    global _next_order
    store = derived_cache() if cache is None else cache
    while True:
        entry = store.read(name)
        if entry is not None and entry.matches(key) and isinstance(entry.payload, dict):
            return _mark_fresh(dict(entry.payload), entry)
        if serve_stale and entry is not None and isinstance(entry.payload, dict):
            # Something changed. The stored answer is still an answer -- it was
            # true at ``computed_at`` -- and the page says so rather than making
            # the reader wait twelve seconds for a number that moved by one
            # request.
            payload = _mark_stale(dict(entry.payload), entry)
            if time.time() - entry.computed_at < min_age_seconds:
                payload["refreshing"] = False
                return payload
            _start_refresh(name, key, compute, store, compact, key_of)
            payload["refreshing"] = True
            return payload
        flight_key = (name, key)
        with _refresh_lock:
            flight = _cold_flights.get(flight_key)
            if flight is None:
                _next_order += 1
                flight = _Flight(_next_order)
                _cold_flights[flight_key] = flight
                leader = True
            else:
                leader = False
        if not leader:
            # Someone else is computing this exact entry: wait for their answer
            # and read it back. If their computation failed the flight is gone,
            # and this caller takes over and sees its own error.
            flight.event.wait()
            continue
        payload, computed_at = _run_cold_leader(
            store, name, key, compute, flight, flight_key, compact, key_of
        )
        result = dict(payload)
        result["stale"] = False
        result["computed_at"] = computed_at
        return result


def _cold_timeout_answer(
    store: DerivedCache,
    name: str,
    key: str,
    *,
    serve_stale: bool,
) -> dict[str, Any]:
    """What an awaited follower is told when its bound passed on a cold entry.

    Re-reads the document once: the leader may have landed its answer just as
    the bound expired. Otherwise -- no answer to serve -- the honest status
    (option A): the computation is still running, nothing is returned that
    could be mistaken for a fresh figure, and nothing starts a duplicate scan.
    """

    entry = store.read(name)
    if entry is not None and entry.matches(key) and isinstance(entry.payload, dict):
        return _mark_fresh(dict(entry.payload), entry)
    if serve_stale and entry is not None and isinstance(entry.payload, dict):
        payload = _mark_stale(dict(entry.payload), entry)
        payload["refreshing"] = True
        return payload
    return _computing_payload()


async def cached_payload_async(
    name: str,
    *,
    key: str,
    compute: Callable[[], dict[str, Any]],
    cache: DerivedCache | None = None,
    compact: bool = False,
    serve_stale: bool = True,
    min_age_seconds: float = 0.0,
    wait_seconds: float | None = None,
    key_of: Callable[[dict[str, Any]], str] | None = None,
) -> dict[str, Any]:
    """``cached_payload`` for the async routes: followers await, never block a thread.

    The same decisions and the same answers as :func:`cached_payload`; the
    difference is where the work runs (R21, owner Q13).

    * The stored document is read, and a leader's ``compute`` and its write
      run, on this module's dedicated executor (:func:`_computing_pool`) -- not
      on the event loop's shared default executor.
    * A follower for a cold entry registers an asyncio Future on the flight and
      awaits it on the loop: it holds no worker thread while it waits. Its own
      task being cancelled (the client went away) cancels only its wait.
    * The leader's flight is settled by the computation itself, in the worker's
      ``finally``: a cancelled handler does not abandon the followers, and the
      flight stays owned until the work truly settles. A leader cancelled while
      its pool item is still queued (a saturated pool) never starts: the
      cancelled handler settles that flight itself, so followers wake, re-check
      and the first takes the computation over (PR557-C1).
    * The follower waits at most ``wait_seconds`` (``RECENT_ANSWER_WAIT_SECONDS``
      by default). Past the bound it serves a valid older stored answer for the
      same question marked ``stale: True`` / ``refreshing: True`` when one
      exists (option B -- for a cold entry there is none), or the honest
      ``computing: True`` status (option A). It never starts a computation of
      its own (option C) and never reports an old answer as fresh.
    """

    global _next_order
    loop = asyncio.get_running_loop()
    store = derived_cache() if cache is None else cache
    bound = RECENT_ANSWER_WAIT_SECONDS if wait_seconds is None else wait_seconds
    pool = _computing_pool()
    while True:
        entry = await loop.run_in_executor(pool, store.read, name)
        if entry is not None and entry.matches(key) and isinstance(entry.payload, dict):
            return _mark_fresh(dict(entry.payload), entry)
        if serve_stale and entry is not None and isinstance(entry.payload, dict):
            payload = _mark_stale(dict(entry.payload), entry)
            if time.time() - entry.computed_at < min_age_seconds:
                payload["refreshing"] = False
                return payload
            _start_refresh(name, key, compute, store, compact, key_of)
            payload["refreshing"] = True
            return payload
        flight_key = (name, key)
        with _refresh_lock:
            flight = _cold_flights.get(flight_key)
            if flight is None:
                _next_order += 1
                flight = _Flight(_next_order)
                _cold_flights[flight_key] = flight
                leader = True
                waiter: (
                    tuple[asyncio.AbstractEventLoop, asyncio.Future[None]] | None
                ) = None
            else:
                leader = False
                waiter = (loop, loop.create_future())
                flight.waiters.append(waiter)
        if leader:
            # The leader's computation runs on the dedicated pool and settles
            # the flight itself, so cancelling this handler leaves the work
            # owned and the followers woken when it lands.
            try:
                future = pool.submit(
                    _run_cold_leader,
                    store,
                    name,
                    key,
                    compute,
                    flight,
                    flight_key,
                    compact,
                    key_of,
                )
            except BaseException:
                # Never submitted (a shut-down pool): no worker will settle it.
                _abandon_cold_flight(flight_key, flight)
                raise
            try:
                payload, computed_at = await asyncio.wrap_future(future, loop=loop)
            except asyncio.CancelledError:
                # PR557-C1: awaiting the executor future cancels its
                # concurrent future when this handler is cancelled, and a
                # queued item (a saturated pool) is cancelled before it ever
                # starts -- the runner's ``finally`` then never runs. When
                # that happened, settle the flight here; the followers wake,
                # re-check and the first takes the computation over. An item
                # already running keeps ownership and settles itself.
                future.cancel()
                if future.cancelled():
                    _abandon_cold_flight(flight_key, flight)
                raise
            result = dict(payload)
            result["stale"] = False
            result["computed_at"] = computed_at
            return result
        assert waiter is not None
        try:
            await asyncio.wait_for(waiter[1], timeout=bound)
        except TimeoutError:
            # Option B when a valid older document exists, else option A. The
            # read runs off the loop like every other document read here.
            return await loop.run_in_executor(
                pool,
                lambda: _cold_timeout_answer(store, name, key, serve_stale=serve_stale),
            )
        # Woken: the leader settled. Re-read the document (it may have landed
        # its answer); if the leader failed and removed the flight this caller
        # takes over the computation, as the sync path does.
        continue


def cost_breakdown_cache_key(store: RequestLogStore, **filters: Any) -> str:
    """The key for one filtered cost breakdown.

    The filters are part of the key for the obvious reason -- a breakdown of
    one provider is not a breakdown of all of them -- and the log's data mark
    is the rest of it.
    """

    parts = [store.data_mark()]
    for name in sorted(filters):
        value = filters[name]
        parts.append(f"{name}={'' if value is None else value}")
    return "|".join(parts)


#: The only ``local`` values the dashboard itself sends. A stored document per
#: value, because the page's own default is ``hide`` and one shared file would
#: have the two answers overwriting each other on every switch.
_CACHED_LOCAL_VALUES = {None: "cost-breakdown", "hide": "cost-breakdown-local-hide"}


def cost_breakdown_entry_name(**filters: Any) -> str | None:
    """The file this cost breakdown is stored under, or ``None`` to not store it.

    Only the breakdown the page *opens* with is kept on disk: no filters except
    the ``local`` selector the dashboard defaults to. One document per filter
    combination would fill the config directory with answers nobody asks for
    twice, and the five-second in-memory cache already covers a reader flipping
    between filters. The one that costs twelve seconds after a restart is this
    one.
    """

    local = filters.get("local")
    if local not in _CACHED_LOCAL_VALUES:
        return None
    for name, value in filters.items():
        if name in {"local", "limit"}:
            continue
        if value is not None:
            return None
    return _CACHED_LOCAL_VALUES[local]


#: The two per-model latency windows kept on disk, by the ``since`` the route
#: resolved: the Models page's measurement window, and the Analytics view's
#: own default of all time. Any other window a reader picks by hand is
#: answered live -- the same rule the cost breakdown follows, and for the same
#: reason: one stored document per window a reader visits once would fill the
#: config directory with answers nobody asks for twice.
LATENCY_DEFAULT_ENTRY = "latency-by-model"
LATENCY_ALL_TIME_ENTRY = "latency-by-model-all"


def latency_by_model_cache_key_from_mark(mark: str, *, since: float | None) -> str:
    """The key for one per-model latency window from an already-read data mark.

    R21: the mark is captured inside the same read snapshot as the rows (see
    ``RequestLogStore.latency_by_model(..., snapshot_mark=...)``), so a
    document's key names the snapshot its rows were computed from, and rows
    read under one mark are never filed under another's key.
    """

    window = "" if since is None else str(int(since))
    # v4-histogram-rollups (PR-IO-2, v8.114.0): ``p50_source`` gained
    # ``"histogram"`` when served from ``request_attempt_ttft_hist``.
    return "|".join([mark, f"since={window}", "shape=v4-histogram-rollups"])


def latency_by_model_cache_key(store: RequestLogStore, *, since: float | None) -> str:
    """The key for one per-model latency window.

    The window is part of the key because it is the question, and the log's
    data mark is the rest of it: a new attempt row changes the answer, and
    ``data_mark`` changes with it.

    The shape token is the third part, and it is what makes a *code* change
    invalidate the stored document. ``data_mark`` cannot: a log that has not
    been written to since the upgrade has the same mark it had before, so an
    installed dashboard would have gone on serving pre-split rows -- with
    client hang-ups still folded into ``failed`` -- until the next request
    arrived. Bump it whenever the shape of a latency row changes.
    """

    return latency_by_model_cache_key_from_mark(store.data_mark(), since=since)


@dataclass(frozen=True)
class _RecentAnswer:
    payload: dict[str, Any]
    computed_at: float
    monotonic_at: float
    # Held so the ``id()`` in the key cannot be reused by a later store while
    # this entry is alive.
    owner: object


class _AnswerFlight:
    """One in-flight computation of a RecentAnswers key.

    Wakes thread callers (``event``) and awaiting coroutine callers (a Future
    per follower on the follower's own loop) alike; both are registered while
    the flight is still in ``_computing``, under the entry lock.
    """

    __slots__ = ("event", "waiters")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = []


class RecentAnswers:
    """Analytics answers kept in memory for up to ``max_age_seconds``.

    For the four Analytics queries that had no cache beyond the store's five
    seconds -- TTFT, no-answer, origin and the stats cards -- which the page
    asked for on every reload: 0.5 to 3.2 s of SQLite each, per reload, per
    tab. A key is the query and its filters; an answer younger than the limit is
    served as it is, with the ``computed_at`` it was computed at, so the page
    can say "as of". Never longer than the limit, and never across a store
    replaced under it (the store is part of the key).

    One computation per key at a time: a second caller for the same key waits
    for the first answer instead of running the same scans beside it. The sync
    :meth:`answer` waits in slices of at most ``wait_seconds`` (7.91.1) and
    never ends in a duplicate computation (F-DB-6b): a follower re-checks the
    flight after each slice -- fresh answer when the leader kept one, and it
    takes the computation over when the leader raised and removed itself. Every
    flight removes itself and wakes its followers in ``finally``, so a follower
    never waits on a thread that has exited. Searches, the unbounded scans the
    bound guarded against in 7.91.1, do not come through here at all.

    :meth:`answer_async` is what the HTTP routes use (R21, owner Q13): the
    leader's computation runs on the dedicated executor, a follower awaits a
    Future on the event loop holding no thread, and a follower that waited
    ``wait_seconds`` receives a valid older answer with explicit freshness and
    refresh status when one exists for the same question (option B), otherwise
    the honest ``computing: True`` status (option A). Never a duplicate scan
    (option C).
    """

    def __init__(
        self,
        max_age_seconds: float = ANALYTICS_MAX_AGE_SECONDS,
        max_entries: int = RECENT_ANSWERS_MAX_ENTRIES,
        wait_seconds: float = RECENT_ANSWER_WAIT_SECONDS,
    ) -> None:
        self._max_age = max_age_seconds
        self._max_entries = max_entries
        self._wait_seconds = wait_seconds
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[Any, ...], _RecentAnswer] = OrderedDict()
        self._computing: dict[tuple[Any, ...], _AnswerFlight] = {}

    def answer(
        self,
        owner: object,
        key: tuple[Any, ...],
        compute: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        """The answer for ``key``: a recent one, or a fresh one computed now."""

        full_key = (id(owner), *key)
        while True:
            with self._lock:
                entry = self._entries.get(full_key)
                if (
                    entry is not None
                    and time.monotonic() - entry.monotonic_at < self._max_age
                ):
                    self._entries.move_to_end(full_key)
                    return {**entry.payload, "computed_at": entry.computed_at}
                flight = self._computing.get(full_key)
                if flight is None:
                    flight = _AnswerFlight()
                    self._computing[full_key] = flight
                    break
            # Someone else is computing this very answer: wait for theirs, in
            # slices of ``wait_seconds``, and re-read when the slice ends. A
            # leader that finished left its answer; a leader that raised
            # removed itself and set the event, so the next pass adopts this
            # caller as the leader. No duplicate computation (F-DB-6b).
            flight.event.wait(self._wait_seconds)
        try:
            return self.keep(owner, key, compute())
        finally:
            with self._lock:
                if self._computing.get(full_key) is flight:
                    self._computing.pop(full_key, None)
                waiters = flight.waiters
                flight.waiters = []
            flight.event.set()
            _notify_waiters(waiters)

    async def answer_async(
        self,
        owner: object,
        key: tuple[Any, ...],
        compute: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        """The answer for ``key``, awaited on the loop (R21, owner Q13).

        A follower holds no worker thread while it waits. Its wait is bounded
        by ``wait_seconds``; a follower that disconnects cancels only its own
        wait (the Future on this loop). The leader's computation runs on the
        dedicated executor and settles the flight itself, so cancelling the
        leader's handler does not strand the followers -- they wake on the
        answer it stores, or one of them takes the computation over if it
        failed. A leader cancelled while its item was still queued never
        starts: its handler settles the flight so a follower can take over
        (PR557-C1).
        """

        loop = asyncio.get_running_loop()
        pool = _computing_pool()
        full_key = (id(owner), *key)
        while True:
            with self._lock:
                entry = self._entries.get(full_key)
                if (
                    entry is not None
                    and time.monotonic() - entry.monotonic_at < self._max_age
                ):
                    self._entries.move_to_end(full_key)
                    return {**entry.payload, "computed_at": entry.computed_at}
                flight = self._computing.get(full_key)
                if flight is None:
                    flight = _AnswerFlight()
                    self._computing[full_key] = flight
                    leader = True
                    waiter: (
                        tuple[asyncio.AbstractEventLoop, asyncio.Future[None]] | None
                    ) = None
                else:
                    leader = False
                    waiter = (loop, loop.create_future())
                    flight.waiters.append(waiter)
            if leader:
                try:
                    future = pool.submit(
                        self._lead_in_flight, owner, key, full_key, compute, flight
                    )
                except BaseException:
                    # Never submitted (a shut-down pool): no worker settles it.
                    self._settle_flight(full_key, flight)
                    raise
                try:
                    return await asyncio.wrap_future(future, loop=loop)
                except asyncio.CancelledError:
                    # PR557-C1: same as cached_payload_async -- a queued leader
                    # item cancelled before it starts never reaches
                    # _lead_in_flight's finally, so settle the flight here.
                    future.cancel()
                    if future.cancelled():
                        self._settle_flight(full_key, flight)
                    raise
            assert waiter is not None
            try:
                await asyncio.wait_for(waiter[1], timeout=self._wait_seconds)
            except TimeoutError:
                return self._timed_out_answer(full_key)
            # Woken: re-check. Fresh answer when the leader kept one; flight
            # gone and still no answer (the leader raised) -> take it over.
            continue

    def _lead_in_flight(
        self,
        owner: object,
        key: tuple[Any, ...],
        full_key: tuple[Any, ...],
        compute: Callable[[], dict[str, Any]],
        flight: _AnswerFlight,
    ) -> dict[str, Any]:
        """Run the leader's computation (on the pool for the async path).

        The answer is kept before the flight is removed, so a woken follower
        finds it; the flight is removed and its followers woken in ``finally``
        whatever happened, by the thread doing the work rather than by an
        awaiting coroutine that may have been cancelled.
        """

        try:
            return self.keep(owner, key, compute())
        finally:
            self._settle_flight(full_key, flight)

    def _settle_flight(
        self,
        full_key: tuple[Any, ...],
        flight: _AnswerFlight,
    ) -> None:
        """Remove ``flight`` if still registered and wake its followers.

        Called by the worker's ``finally``, and by the cancelled handler when
        its leader item never started (PR557-C1).
        """

        with self._lock:
            if self._computing.get(full_key) is flight:
                self._computing.pop(full_key, None)
            waiters = flight.waiters
            flight.waiters = []
        flight.event.set()
        _notify_waiters(waiters)

    def _timed_out_answer(self, full_key: tuple[Any, ...]) -> dict[str, Any]:
        """Option B when a valid older answer exists, otherwise option A.

        The older answer is the entry the same question last produced -- kept
        past its age limit until replaced, and keyed by the same store and
        query -- served with ``stale: True`` and ``refreshing: True`` so its
        age and the running computation are both explicit. With no such entry
        the reply says a computation is ongoing and carries no figures.
        """

        with self._lock:
            entry = self._entries.get(full_key)
            if entry is None:
                return _computing_payload()
            if time.monotonic() - entry.monotonic_at < self._max_age:
                self._entries.move_to_end(full_key)
                return {**entry.payload, "computed_at": entry.computed_at}
            return {
                **entry.payload,
                "computed_at": entry.computed_at,
                "stale": True,
                "refreshing": True,
            }

    def recent(self, owner: object, key: tuple[Any, ...]) -> dict[str, Any] | None:
        """The answer for ``key`` if one younger than the limit is kept, else None.

        Never waits and never computes, so the event loop may ask (7.91.1).
        """

        full_key = (id(owner), *key)
        with self._lock:
            entry = self._entries.get(full_key)
            if entry is None or time.monotonic() - entry.monotonic_at >= self._max_age:
                return None
            self._entries.move_to_end(full_key)
            return {**entry.payload, "computed_at": entry.computed_at}

    def keep(
        self, owner: object, key: tuple[Any, ...], payload: dict[str, Any]
    ) -> dict[str, Any]:
        """Keep ``payload`` as the answer for ``key`` from now; return it as served."""

        full_key = (id(owner), *key)
        computed_at = time.time()
        with self._lock:
            self._entries[full_key] = _RecentAnswer(
                payload=dict(payload),
                computed_at=computed_at,
                monotonic_at=time.monotonic(),
                owner=owner,
            )
            self._entries.move_to_end(full_key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
        return {**payload, "computed_at": computed_at}

    def clear(self) -> None:
        """Forget every answer: the log they were computed from was cleared."""

        with self._lock:
            self._entries.clear()


_recent_answers = RecentAnswers()


def recent_analytics() -> RecentAnswers:
    """The process's in-memory Analytics answers (see ``RecentAnswers``)."""

    return _recent_answers


#: On-disk derived cache entries computed from the request log. Dropped on
#: Clear log so erased rows are never served for up to ANALYTICS_MAX_AGE_SECONDS.
REQUEST_LOG_DERIVED_ENTRIES: tuple[str, ...] = (
    *_CACHED_LOCAL_VALUES.values(),
    LATENCY_DEFAULT_ENTRY,
    LATENCY_ALL_TIME_ENTRY,
)


def forget_request_log_derived(cache: DerivedCache | None = None) -> None:
    """Remove every on-disk derived document sourced from the request log."""

    store = derived_cache() if cache is None else cache
    for name in REQUEST_LOG_DERIVED_ENTRIES:
        store.forget(name)
