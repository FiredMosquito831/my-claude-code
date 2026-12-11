"""Cross-process refresh locks, spoken the way ``proper-lockfile`` speaks them.

A refresh token is single-use: whoever presents it first gets a new one and
everybody else who presents the same value afterwards is refused. An in-process
``asyncio.Lock`` makes one MCC server single-flight, but the user routinely
runs several MCC servers beside the real Claude Code and Codex clients, and
none of those share a Python lock. The only thing they share is the disk.

``proper-lockfile`` -- the library Claude Code uses for all three of its
credential locks -- implements a lock on ``X`` as a **directory** at
``X.lock``: ``mkdir`` is atomic on every filesystem the clients run on, the
directory's mtime is the liveness heartbeat (touched every ``update``
milliseconds while held), and a lock whose mtime is older than ``stale`` is
presumed abandoned and removed. Joining that protocol means speaking exactly
that, nothing more:

* acquire = ``mkdir``; a ``FileExistsError`` is somebody else's lock;
* hold = touch the directory's mtime every heartbeat;
* break = only when the mtime is more than ``stale`` seconds old;
* release = ``rmdir``, always, including when the body raised.

MCC never writes Claude Code's ``.oauth_refresh.lock.owner`` pid record. That
record is how Claude Code decides it may take over a lock whose holder stopped
heartbeating; MCC is not a Claude Code process and must never be mistaken for
one, so it never claims a lock that way and never breaks a live one.

The waiting budget is Claude Code's own (2.1.283, ``Sa``): a handful of
retries one to two seconds apart, then a short liveness window. A lock still
held after that is **busy** -- the caller fails the attempt into the existing
chain rather than waiting on a network round trip it cannot see.

Both an async and a sync acquire are provided. The async one is what the
Anthropic provider uses on the event loop (``asyncio.sleep`` only, never
``time.sleep``). The sync one exists for the ChatGPT provider, whose refresh
has always been a synchronous ``httpx.post``; it waits the same budget.
"""

import asyncio
import contextlib
import os
import random
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

#: ``proper-lockfile``'s default ``lockfilePath`` is ``${file}.lock``.
LOCK_SUFFIX = ".lock"

#: The pid record Claude Code writes beside its refresh lock. Named here only
#: so the tests can prove MCC never creates it.
CLAUDE_OWNER_RECORD_SUFFIX = ".owner"


class LockBusy(Exception):
    """The lock is held by a live owner and the waiting budget ran out.

    Not a failure of the credential: the only correct response is to fail
    *this* attempt as transient and let the existing chain decide what next.
    """


@dataclass(frozen=True, slots=True)
class LockTiming:
    """How long to wait for, and how to keep, one lock."""

    #: A lock whose mtime is older than this is abandoned and may be removed.
    stale_seconds: float
    #: How often a held lock's mtime is touched. ``0`` disables the heartbeat.
    heartbeat_seconds: float
    #: How many times to retry a busy lock before the liveness window.
    retries: int
    #: The delay between retries is drawn from ``[retry_min, retry_max]``
    #: when ``backoff`` is off (Claude Code's refresh loop), or starts at
    #: ``retry_min`` and doubles up to ``retry_max`` when it is on
    #: (``proper-lockfile``'s own ``retries`` option, the ``.storage-write``
    #: lock).
    retry_min_seconds: float
    retry_max_seconds: float
    backoff: bool = False
    #: After the retries, how long to keep watching for a release.
    liveness_seconds: float = 0.0
    liveness_poll_seconds: float = 0.5

    def retry_delay(self, attempt: int) -> float:
        """The wait before retry number ``attempt`` (1-based)."""

        if self.backoff:
            return min(
                self.retry_min_seconds * (2 ** (attempt - 1)), self.retry_max_seconds
            )
        return random.uniform(self.retry_min_seconds, self.retry_max_seconds)


#: Claude Code 2.1.283's refresh lock (``Iun``): ``stale: 60000``,
#: ``update: 5000``; its ELOCKED loop retries 5 times 1-2 s apart and then
#: watches a silent holder for 7.5 s. MCC's own NATIVE store locks reuse the
#: same numbers so there is one rule to learn.
REFRESH_LOCK_TIMING = LockTiming(
    stale_seconds=60.0,
    heartbeat_seconds=5.0,
    retries=5,
    retry_min_seconds=1.0,
    retry_max_seconds=2.0,
    backoff=False,
    liveness_seconds=7.5,
)

#: Claude Code's ``.storage-write`` lock (2.1.278 offset 197903482):
#: ``retries: {retries: 10, minTimeout: 100, maxTimeout: 1000}``,
#: ``stale: 15000``. Held only for the duration of one file write, so no
#: heartbeat is needed inside a 15 s stale window.
STORAGE_WRITE_LOCK_TIMING = LockTiming(
    stale_seconds=15.0,
    heartbeat_seconds=0.0,
    retries=10,
    retry_min_seconds=0.1,
    retry_max_seconds=1.0,
    backoff=True,
    liveness_seconds=0.0,
)

#: The budget for one WRITE of a shared OAuth store, taken on the store's own
#: ``<store>.refresh.lock`` -- the very directory the refresh path holds.
#: **The stale window must be the refresh lock's 60 s** (7.69.1 rule 8): two
#: participants on one directory that disagree about when its owner is dead
#: break live locks, so the store write reuses :data:`REFRESH_LOCK_TIMING`'s
#: number. A write is one file write, so it needs no heartbeat inside that
#: window, and the retry ladder is short on purpose: a write that cannot get
#: the lock is skipped (the next load or refresh retries) rather than queued
#: behind somebody's network round trip.
STORE_WRITE_LOCK_TIMING = LockTiming(
    stale_seconds=60.0,
    heartbeat_seconds=0.0,
    retries=5,
    retry_min_seconds=0.1,
    retry_max_seconds=1.0,
    backoff=True,
    liveness_seconds=0.0,
)


def lock_dir_for(target: Path) -> Path:
    """The directory ``proper-lockfile`` creates to lock ``target``."""

    return target.with_name(target.name + LOCK_SUFFIX)


@dataclass(slots=True)
class HeldLock:
    """A lock this process holds."""

    path: Path
    #: Whether acquiring it meant waiting behind a live owner first. A caller
    #: that waited must re-read what the lock protects before acting: the
    #: owner it waited for may already have done the work.
    waited: bool = False
    #: Set when the heartbeat found the directory gone or touched by somebody
    #: else -- ``proper-lockfile``'s ``onCompromised``. A caller must not write
    #: under a compromised lock.
    compromised: bool = False
    _last_touch: float = field(default=0.0, repr=False)
    #: ``(st_dev, st_ino, st_ctime_ns)`` of the directory this holder created,
    #: captured at acquire and kept current by :meth:`touch`. The directory is
    #: the lock, and a stale one is *replaced* by whoever breaks it, so
    #: removing by path alone would delete that holder's lock. Windows and
    #: every filesystem the clients run on name a directory by its device and
    #: inode; the creation time is the witness against an inode number reused.
    _identity: tuple[int, int, int] | None = field(default=None, repr=False)
    #: Whether the "left a lock that is no longer ours" warning was emitted.
    _mismatch_logged: bool = field(default=False, repr=False)
    #: Whether the "refused a write under a compromised lock" warning was
    #: emitted. One line per hold, not per attempted write.
    _compromise_logged: bool = field(default=False, repr=False)

    def touch(self) -> None:
        """One heartbeat: prove the directory is still ours, then touch it."""

        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            self.compromised = True
            return
        # Somebody else touched or recreated it. Windows stores mtimes at
        # 100 ns but some filesystems round to seconds, so allow slack.
        if self._last_touch and abs(mtime - self._last_touch) > 2.0:
            self.compromised = True
            return
        now = time.time()
        try:
            os.utime(self.path, (now, now))
        except OSError:
            self.compromised = True
            return
        self._last_touch = now
        # Our own ``utime`` moves the directory's ctime on POSIX, so the
        # identity witness is re-read here; a directory recreated under this
        # holder (a different device or inode) marks the lock compromised the
        # moment the heartbeat happens to run.
        current = _stat_identity(self.path)
        if current is None:
            self.compromised = True
            return
        if self._identity is not None and not _same_inode(self._identity, current):
            self.compromised = True
            return
        self._identity = current

    def release(self) -> None:
        """Remove the lock directory while it is still the one we created.

        A holder stalled past the stale window has had its directory removed
        and re-created by whoever broke it. Removing by path would delete that
        holder's lock and let a third process refresh beside it, so the
        directory's identity is compared first; on a mismatch it is left in
        place -- the stale rule retires it if it is ever abandoned. Safe to
        call twice: a directory that is already gone is not an error.
        """

        current = _stat_identity(self.path)
        if current is None:
            return
        if self._identity is None or not _same_directory(self._identity, current):
            if not self._mismatch_logged:
                self._mismatch_logged = True
                logger.warning(
                    "Left the lock at {} in place: it is no longer the directory "
                    "this holder created (another holder broke a stale lock and "
                    "made its own), so removing it would let a third writer in.",
                    self.path,
                )
            return
        with contextlib.suppress(OSError):
            self.path.rmdir()


def _identity_from(stat_result: os.stat_result) -> tuple[int, int, int]:
    """The identity of one lock directory: device, inode, creation time."""

    return (stat_result.st_dev, stat_result.st_ino, stat_result.st_ctime_ns)


def _stat_identity(path: Path) -> tuple[int, int, int] | None:
    """The directory's identity, or ``None`` when it cannot be read."""

    try:
        return _identity_from(path.stat())
    except OSError:
        return None


def _same_inode(captured: tuple[int, int, int], current: tuple[int, int, int]) -> bool:
    """Whether both identities name the same device and inode.

    Used by the heartbeat, where this holder's own ``utime`` has just moved
    the ctime and only the device and inode can still be compared.
    """

    return (captured[0], captured[1]) == (current[0], current[1])


def _same_directory(
    captured: tuple[int, int, int], current: tuple[int, int, int]
) -> bool:
    """Whether ``current`` still describes the directory ``captured`` named."""

    if captured[0] or captured[1]:
        # Inode data is available (NTFS, ext4, APFS): the device and inode
        # name the directory, and the ctime -- kept current by ``touch`` --
        # is the witness against an inode number recycled under a re-created
        # directory.
        return (captured[0], captured[1], captured[2]) == (
            current[0],
            current[1],
            current[2],
        )
    # A filesystem that reports no inode (some SMB and FAT mounts): the
    # ctime is the only witness left. It is still marker-free -- nothing is
    # ever written inside the lock.
    return captured[2] == current[2]


def try_acquire(lock_path: Path, timing: LockTiming) -> HeldLock | None:
    """One non-blocking attempt: the held lock, or ``None`` when it is busy."""

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if _try_mkdir(lock_path, stale_seconds=timing.stale_seconds):
        return _stamp_new(HeldLock(lock_path))
    return None


def _try_mkdir(lock_path: Path, *, stale_seconds: float) -> bool:
    """One acquisition attempt. Breaks the lock only when it is stale."""

    try:
        lock_path.mkdir()
        return True
    except FileExistsError:
        pass
    try:
        age = time.time() - lock_path.stat().st_mtime
    except OSError:
        # Released between our mkdir and our stat: try once more.
        try:
            lock_path.mkdir()
            return True
        except FileExistsError:
            return False
    if age <= stale_seconds:
        return False
    try:
        lock_path.rmdir()
    except OSError:
        # Lost the race to break it, or it is not empty (not a lock we know).
        return False
    logger.info(
        "Removed an abandoned lock at {} ({:.0f}s without a heartbeat).",
        lock_path,
        age,
    )
    try:
        lock_path.mkdir()
        return True
    except FileExistsError:
        return False


def _delays(timing: LockTiming) -> Iterator[float]:
    for attempt in range(1, timing.retries + 1):
        yield timing.retry_delay(attempt)


def _release(held: HeldLock) -> None:
    held.release()


def _stamp_new(held: HeldLock) -> HeldLock:
    """Record the directory this acquire just created: mtime and identity.

    Both come from one ``stat``. If it cannot be read the lock still works --
    the heartbeat recovers the mtime on its first beat -- but without an
    identity :meth:`HeldLock.release` refuses to remove the directory, which
    is the safe side of a directory somebody else may already own.
    """

    try:
        stat_result = held.path.stat()
    except OSError:
        return held
    held._last_touch = stat_result.st_mtime
    held._identity = _identity_from(stat_result)
    return held


def writes_allowed(*held_locks: HeldLock | None, label: str = "") -> bool:
    """Whether a store write may proceed under these held locks.

    ``proper-lockfile``'s ``onCompromised`` contract, which this module only
    recorded and nothing obeyed: once a held lock's directory was taken from
    us, a write made under it may carry a token from before the takeover and
    overwrite the token the new holder just stored. The write is refused
    instead -- the caller keeps serving the record it holds in memory, exactly
    as it does when a store lock is busy -- and the refusal is logged once per
    hold, with the path.
    """

    compromised = [held for held in held_locks if held is not None and held.compromised]
    if not compromised:
        return True
    first = compromised[0]
    if not first._compromise_logged:
        first._compromise_logged = True
        logger.warning(
            "Not writing {}: the lock at {} was compromised (another process "
            "took the directory over, so this holder's token may be stale). "
            "The record is kept in memory and the write is skipped.",
            label or "a shared store",
            first.path,
        )
    return False


def held_lock(lock_path: Path) -> HeldLock | None:
    """The lock this thread already holds at ``lock_path``, if any.

    Only the reentrant holders (``hold_sync_reentrant``, ``hold_reentrant`` and
    ``hold_sync_or_skip``) register what they hold; the plain holders hand
    their :class:`HeldLock` to the caller instead. A nested writer uses this to
    find the hold whose ``compromised`` flag governs its write.
    """

    return _locks_held_here().get(_lock_key(lock_path))


async def acquire(
    lock_path: Path,
    timing: LockTiming,
    *,
    sleep: Callable[[float], object] = asyncio.sleep,
) -> HeldLock:
    """Take ``lock_path`` or raise :class:`LockBusy`. Never ``time.sleep``."""

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if _try_mkdir(lock_path, stale_seconds=timing.stale_seconds):
        return _stamp_new(HeldLock(lock_path))
    for delay in _delays(timing):
        await _await(sleep(delay))
        if _try_mkdir(lock_path, stale_seconds=timing.stale_seconds):
            return _stamp_new(HeldLock(lock_path, waited=True))
    deadline = time.monotonic() + timing.liveness_seconds
    while time.monotonic() < deadline:
        await _await(sleep(timing.liveness_poll_seconds))
        if _try_mkdir(lock_path, stale_seconds=timing.stale_seconds):
            return _stamp_new(HeldLock(lock_path, waited=True))
    raise LockBusy(f"{lock_path} is held by a live owner")


def acquire_sync(
    lock_path: Path,
    timing: LockTiming,
    *,
    sleep: Callable[[float], object] = time.sleep,
) -> HeldLock:
    """The synchronous twin of :func:`acquire`, for the ChatGPT provider."""

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if _try_mkdir(lock_path, stale_seconds=timing.stale_seconds):
        return _stamp_new(HeldLock(lock_path))
    for delay in _delays(timing):
        sleep(delay)
        if _try_mkdir(lock_path, stale_seconds=timing.stale_seconds):
            return _stamp_new(HeldLock(lock_path, waited=True))
    deadline = time.monotonic() + timing.liveness_seconds
    while time.monotonic() < deadline:
        sleep(timing.liveness_poll_seconds)
        if _try_mkdir(lock_path, stale_seconds=timing.stale_seconds):
            return _stamp_new(HeldLock(lock_path, waited=True))
    raise LockBusy(f"{lock_path} is held by a live owner")


async def _await(value: object) -> None:
    if asyncio.iscoroutine(value) or isinstance(value, asyncio.Future):
        await value


async def _heartbeat(held: HeldLock, seconds: float) -> None:
    while True:
        await asyncio.sleep(seconds)
        held.touch()
        if held.compromised:
            logger.warning("Lock {} was compromised while held.", held.path)
            return


@contextlib.asynccontextmanager
async def hold(
    lock_path: Path,
    timing: LockTiming,
    *,
    sleep: Callable[[float], object] = asyncio.sleep,
) -> AsyncIterator[HeldLock]:
    """Hold ``lock_path`` for the body, heartbeating, and always release it."""

    held = await acquire(lock_path, timing, sleep=sleep)
    task: asyncio.Task[None] | None = None
    if timing.heartbeat_seconds > 0:
        task = asyncio.get_running_loop().create_task(
            _heartbeat(held, timing.heartbeat_seconds)
        )
    try:
        yield held
    finally:
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        _release(held)


@contextlib.contextmanager
def hold_sync(
    lock_path: Path,
    timing: LockTiming,
    *,
    sleep: Callable[[float], object] = time.sleep,
) -> Iterator[HeldLock]:
    """Hold ``lock_path`` for the body from synchronous code."""

    held = acquire_sync(lock_path, timing, sleep=sleep)
    stop = threading.Event()
    thread: threading.Thread | None = None
    if timing.heartbeat_seconds > 0:

        def _beat() -> None:
            while not stop.wait(timing.heartbeat_seconds):
                held.touch()
                if held.compromised:
                    return

        thread = threading.Thread(target=_beat, name="oauth-lock-heartbeat")
        thread.daemon = True
        thread.start()
    try:
        yield held
    finally:
        stop.set()
        if thread is not None:
            thread.join(timeout=1.0)
        _release(held)


# ---------------------------------------------------------------------------
# Reentrant holds and the store-write guard
# ---------------------------------------------------------------------------
#
# A directory lock is not reentrant, and since 7.69.1 the refresh path writes
# the very store whose lock it holds: the ChatGPT and Anthropic refresh flows
# take ``<store>.refresh.lock`` before the POST and persist the rotated token
# before releasing it. A store write that tried to take the same directory
# again would wait out its whole ladder and skip the write it was asked to
# make, so the holds below remember -- per thread -- which lock directories it
# already owns, and a nested hold runs the body under the outer lock.

_LOCK_STATE = threading.local()


def _lock_key(lock_path: Path) -> str:
    """One lock directory's identity within a thread (case-correct on Windows)."""

    return os.path.normcase(os.path.abspath(os.fspath(lock_path)))


def _locks_held_here() -> dict[str, HeldLock]:
    """The lock directories this thread currently holds, by :func:`_lock_key`."""

    held: dict[str, HeldLock] | None = getattr(_LOCK_STATE, "held", None)
    if held is None:
        held = {}
        _LOCK_STATE.held = held
    return held


@contextlib.contextmanager
def hold_sync_reentrant(
    lock_path: Path,
    timing: LockTiming,
    *,
    wait: bool = True,
    sleep: Callable[[float], object] = time.sleep,
) -> Iterator[HeldLock]:
    """Hold ``lock_path`` from synchronous code, once per thread.

    A thread already holding the directory runs the body under the held lock
    instead of taking it again. With ``wait=False`` one attempt is made and
    :class:`LockBusy` is raised when a live owner has it -- for a read path
    that must serve what it has rather than queue behind a network round trip.
    """

    key = _lock_key(lock_path)
    held = _locks_held_here()
    already = held.get(key)
    if already is not None:
        yield already
        return
    if not wait:
        acquired = try_acquire(lock_path, timing)
        if acquired is None:
            raise LockBusy(f"{lock_path} is held by a live owner")
        held[key] = acquired
        try:
            yield acquired
        finally:
            held.pop(key, None)
            acquired.release()
        return
    with hold_sync(lock_path, timing, sleep=sleep) as acquired:
        held[key] = acquired
        try:
            yield acquired
        finally:
            held.pop(key, None)


@contextlib.asynccontextmanager
async def hold_reentrant(
    lock_path: Path,
    timing: LockTiming,
    *,
    sleep: Callable[[float], object] = asyncio.sleep,
) -> AsyncIterator[HeldLock]:
    """The asynchronous twin of :func:`hold_sync_reentrant`.

    The synchronous store writers a coroutine calls run on the same thread,
    so a hold taken here is visible to them and they join it rather than
    blocking the loop on a lock this task already owns.
    """

    key = _lock_key(lock_path)
    held = _locks_held_here()
    already = held.get(key)
    if already is not None:
        yield already
        return
    async with hold(lock_path, timing, sleep=sleep) as acquired:
        held[key] = acquired
        try:
            yield acquired
        finally:
            held.pop(key, None)


@contextlib.contextmanager
def hold_sync_or_skip(
    lock_path: Path,
    timing: LockTiming,
    *,
    wait: bool = True,
    label: str = "",
) -> Iterator[bool]:
    """Hold a store's write lock for one short write, or skip the write.

    Yields ``True`` when the body may write, ``False`` when a live owner holds
    the lock or when the hold this write would join was compromised -- and
    **never raises**: a shared store must not turn a busy or stolen lock into a
    failed request. A write path logs the skip; a read path (with
    ``wait=False``, one attempt) serves the bytes it already has. Reentrant per
    thread, like :func:`hold_sync_reentrant`: the refresh path writes its
    store while holding the very lock, so the nested write inherits the outer
    hold's verdict.
    """

    key = _lock_key(lock_path)
    held = _locks_held_here()
    if key in held:
        yield writes_allowed(held[key], label=label)
        return
    if wait:
        context: contextlib.AbstractContextManager[HeldLock] = hold_sync(
            lock_path, timing
        )
        try:
            acquired = context.__enter__()
        except LockBusy:
            logger.warning(
                "Skipped a write to {}: {} is held by another process.",
                label or "a shared store",
                lock_path,
            )
            yield False
            return
        held[key] = acquired
        try:
            yield True
        finally:
            held.pop(key, None)
            context.__exit__(None, None, None)
        return
    acquired = try_acquire(lock_path, timing)
    if acquired is None:
        logger.debug(
            "Serving the stored bytes of {}: its lock {} is busy.",
            label or "a shared store",
            lock_path,
        )
        yield False
        return
    held[key] = acquired
    try:
        yield True
    finally:
        held.pop(key, None)
        acquired.release()
