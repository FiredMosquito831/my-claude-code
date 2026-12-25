"""The one owner of the OpenAI SDK import (F-START-1a).

``openai`` costs seconds on a cold interpreter, and ``openai.resources`` -- the
package the SDK pulls lazily the first time ``client.models`` or ``client.chat``
is touched -- is the larger half (F-START-1). Three callers used to import it
independently at startup: the request-path warmup thread, the startup prewarm
task, and the discovery sweep constructing its first OpenAI-compatible client on
the event loop (the startup freeze).

Python's per-module import locks make independent importers unsafe: a thread
importing ``openai.resources`` while another touches ``client.models`` meets the
package mid-initialisation and raises ``KeyError: 'openai.resources'`` or
``_DeadlockError``, reproduced 2/2 (F-START-3). An import is also not a
suspension point, so one running on the event loop holds it.

This module is the single owner. The first caller claims the import and runs the
whole closure -- :data:`SDK_IMPORT_MODULES` -- on one thread. Every other caller
waits for that one owner instead of importing anything itself: a worker thread
on a :class:`threading.Event`, the event loop by awaiting the same single
flight without occupying a thread. An await cancelled while it waits cancels
only its own wait; the owner's import continues and settles every waiter still
waiting. The asynchronous owner runs on a task this module creates and holds
(R03), so cancelling the claiming coroutine while the work item is still queued
cannot cancel the work itself; if the owner cannot start at all, the claim is
released and every waiter woken so a later caller retries. A failed import is
settled too, and the caller's own import at the point of use still raises the
real error as it always did.
"""

import asyncio
import contextlib
import importlib
import threading
import time

from loguru import logger

#: The closure one OpenAI-compatible provider touches, in import order.
#:
#: ``openai.resources`` is the package whose ``__init__`` pulls the whole
#: resource tree (beta, chat, chat.completions, models, ...), and
#: ``openai.resources.models`` is the module ``AsyncOpenAI.models`` imports
#: lazily on first access. Listing both makes the closure explicit: importing
#: either of the last two costs the same, and the owner finishes all of it
#: before any thread is allowed to touch a client.
SDK_IMPORT_MODULES: tuple[str, ...] = (
    "openai",
    "openai.resources",
    "openai.resources.models",
)

_LOCK = threading.Lock()
#: State changes are published on this condition so a synchronous waiter is
#: woken both when the owner settles and when the owner could not start at
#: all (R03). It shares ``_LOCK``.
_STATE = threading.Condition(_LOCK)
#: Set (under ``_STATE``) when the owner's attempt has finished, either way.
_DONE = threading.Event()
_READY = False
#: How long the one import took, for the warmup log line; ``None`` until done.
_DURATION_SECONDS: float | None = None
#: The one owner has been claimed; nobody else may import.
_OWNER_CLAIMED = False
#: Loop futures waiting for the owner to finish, each with its own loop.
_WAITERS: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[bool]]] = []
#: R03: the task an asynchronous claim runs the owner in. Created by the claim
#: and owned by this module -- not by whichever coroutine happened to claim --
#: so cancelling the claiming waiter (the startup prewarm on an interrupted
#: start, an in-process RELOAD during startup) cancels only that caller's wait
#: and never the submitted work. Cleared when the task finishes.
_OWNER_TASK: asyncio.Task[bool] | None = None


def openai_sdk_ready() -> bool:
    """Whether the single owner has finished importing the SDK closure."""

    return _DONE.is_set() and _READY


def prewarm_openai_parent_sync() -> bool:
    """Import only ``openai`` itself -- the startup prewarm, never the closure.

    The resources tree (``openai.resources`` and its models module) is imported
    on demand by the single owner when the first OpenAI-compatible client is
    built, so a configuration with no such provider never pays for it (lazy
    where unneeded). Importing the parent package concurrently with the owner's
    closure import is safe: the owner imports ``openai`` before any submodule,
    and Python's per-module lock serializes the two.
    """

    try:
        importlib.import_module("openai")
    except Exception as exc:
        logger.debug("The OpenAI SDK could not be pre-imported: {}", exc)
        return False
    return True


def _import_closure() -> None:
    """Import the closure on the owner's thread -- the only importer."""

    for name in SDK_IMPORT_MODULES:
        importlib.import_module(name)


def _settle_waiters(
    waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[bool]]],
    ready: bool,
) -> None:
    for loop, future in waiters:
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(_settle_waiter, future, ready)


def _settle_waiter(future: asyncio.Future[bool], ready: bool) -> None:
    if not future.done():
        future.set_result(ready)


def _run_owned_import() -> bool:
    """The single owner's body: import once, then settle every waiter."""

    global _READY, _DURATION_SECONDS
    started = time.perf_counter()
    error: BaseException | None = None
    try:
        _import_closure()
    except BaseException as exc:  # settle waiters even on a non-Exception exit
        error = exc
    finally:
        ready = error is None
        with _STATE:
            _READY = ready
            _DURATION_SECONDS = time.perf_counter() - started
            waiters = list(_WAITERS)
            _WAITERS.clear()
            # Set under the condition: a waiter registering after this point
            # sees the settled state rather than joining a list nobody reads.
            _DONE.set()
            _STATE.notify_all()
        _settle_waiters(waiters, ready)
        if error is not None:
            logger.debug("The OpenAI SDK could not be pre-imported: {}", error)
        else:
            logger.debug(
                "WARMUP: openai SDK imported in {:.0f}ms",
                (_DURATION_SECONDS or 0.0) * 1000.0,
            )
    return error is None


def _claim() -> bool:
    """Claim ownership of the one import; ``False`` means another thread owns it."""

    global _OWNER_CLAIMED
    with _LOCK:
        if _OWNER_CLAIMED:
            return False
        _OWNER_CLAIMED = True
        return True


def _start_owner(loop: asyncio.AbstractEventLoop) -> None:
    """Run the claimed import on a task this module owns, not the caller's.

    R03: the task is created synchronously right after the claim, so the work
    item is submitted by a lifetime that outlives every waiter. Cancelling the
    coroutine that claimed it removes only that coroutine's wait; the owner
    keeps going and settles ``_DONE`` / every waiter from its own completion.
    """

    global _OWNER_TASK
    task: asyncio.Task[bool] = loop.create_task(
        asyncio.to_thread(_run_owned_import), name="mcc-openai-sdk-import"
    )
    _OWNER_TASK = task
    task.add_done_callback(_owner_settled)


def _owner_settled(task: asyncio.Task[bool]) -> None:
    """The module-owned import task finished: publish its outcome to everyone.

    ``_run_owned_import`` settles itself inside its own ``finally``. This is
    the owner's completion for every other exit: a worker that could not even
    be submitted (the executor is shut down) is a retryable start failure --
    the claim is released and every waiter is woken with ``False`` so a later
    caller can try again -- and a body that never reached the settle still
    leaves nobody waiting. Runs on the event loop.
    """

    global _OWNER_TASK, _OWNER_CLAIMED, _READY
    if _OWNER_TASK is task:
        _OWNER_TASK = None
    if task.cancelled():
        # Only a closing loop cancels this task; a queued worker that does run
        # still settles through _run_owned_import's own finally.
        return
    error = task.exception()
    if error is not None:
        with _STATE:
            _OWNER_CLAIMED = False
            waiters = list(_WAITERS)
            _WAITERS.clear()
            _STATE.notify_all()
        _settle_waiters(waiters, False)
        logger.debug("The OpenAI SDK import could not start: {}", error)
        return
    ready = bool(task.result())
    with _STATE:
        waiters = list(_WAITERS)
        _WAITERS.clear()
        if not _DONE.is_set():
            _READY = ready
            _DONE.set()
        _STATE.notify_all()
    _settle_waiters(waiters, ready)


def ensure_openai_sdk_sync() -> bool:
    """Import the SDK closure now (the first caller) or wait for its one owner.

    Never raises. Returns whether the closure is imported; a caller that needs
    the SDK then imports its own name as it always did, so a failed import is
    reported at the point of use with the real error. R03: a waiter asleep here
    is woken when the owner settles and also when the owner could not start --
    the claim was released then, and the woken caller takes it in turn.
    """

    while True:
        if _DONE.is_set():
            return _READY
        if _claim():
            return _run_owned_import()
        with _STATE:
            while not _DONE.is_set() and _OWNER_CLAIMED:
                _STATE.wait()
        if _DONE.is_set():
            return _READY
        # The owner released its claim without running the import: try again.


async def ensure_openai_sdk() -> bool:
    """Await the single-flight import without holding the event loop.

    The first caller's import runs on a worker thread via a task this module
    owns (``_start_owner``); every caller on the loop awaits the same result.
    Cancelling this coroutine cancels only its own wait -- the owner's worker
    keeps running even if it was still queued, and settles every waiter still
    waiting for it.
    """

    if _DONE.is_set():
        return _READY
    loop = asyncio.get_running_loop()
    future: asyncio.Future[bool] = loop.create_future()
    with _LOCK:
        if _DONE.is_set():
            return _READY
        _WAITERS.append((loop, future))
    if _claim():
        # The owner is created and held here; its completion settles ``future``
        # (in ``_run_owned_import``'s finally or ``_owner_settled``), so a
        # cancellation delivered to this coroutine cannot strand waiters.
        _start_owner(loop)
    try:
        return await asyncio.shield(future)
    finally:
        if not future.done():
            # This waiter was cancelled: drop only its own entry so the list
            # never grows with waits nobody observes, and cancel its future so
            # a later settlement skips it.
            with _LOCK:
                for index, (_loop, waiting) in enumerate(_WAITERS):
                    if waiting is future:
                        del _WAITERS[index]
                        break
            future.cancel()


def reset_openai_sdk_import_for_tests() -> None:
    """Forget the single-flight state. Tests only, never while an import runs."""

    global _READY, _DURATION_SECONDS, _OWNER_CLAIMED, _OWNER_TASK
    with _STATE:
        _READY = False
        _DURATION_SECONDS = None
        _OWNER_CLAIMED = False
        _OWNER_TASK = None
        _WAITERS.clear()
        _DONE.clear()
        _STATE.notify_all()


__all__ = [
    "SDK_IMPORT_MODULES",
    "ensure_openai_sdk",
    "ensure_openai_sdk_sync",
    "openai_sdk_ready",
    "prewarm_openai_parent_sync",
    "reset_openai_sdk_import_for_tests",
]
