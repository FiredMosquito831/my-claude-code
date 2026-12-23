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
waiting. A failed import is settled too, and the caller's own import at the
point of use still raises the real error as it always did.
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
#: Set (under ``_LOCK``) when the owner's attempt has finished, either way.
_DONE = threading.Event()
_READY = False
#: How long the one import took, for the warmup log line; ``None`` until done.
_DURATION_SECONDS: float | None = None
#: The one owner has been claimed; nobody else may import.
_OWNER_CLAIMED = False
#: Loop futures waiting for the owner to finish, each with its own loop.
_WAITERS: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[bool]]] = []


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
        with _LOCK:
            _READY = error is None
            _DURATION_SECONDS = time.perf_counter() - started
            waiters = list(_WAITERS)
            _WAITERS.clear()
            # Set under the lock: a waiter registering after this point sees the
            # settled state rather than joining a list nobody will read again.
            _DONE.set()
        for loop, future in waiters:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(_settle_waiter, future, error is None)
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


def ensure_openai_sdk_sync() -> bool:
    """Import the SDK closure now (the first caller) or wait for its one owner.

    Never raises. Returns whether the closure is imported; a caller that needs
    the SDK then imports its own name as it always did, so a failed import is
    reported at the point of use with the real error.
    """

    if _DONE.is_set():
        return _READY
    if _claim():
        return _run_owned_import()
    _DONE.wait()
    return _READY


async def ensure_openai_sdk() -> bool:
    """Await the single-flight import without holding the event loop.

    The first caller's import runs on a worker thread (``asyncio.to_thread``);
    every caller on the loop awaits the same result. Cancelling this coroutine
    cancels only its own wait -- the import keeps running on its worker and
    settles every waiter still waiting for it.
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
        # The worker settles ``future`` through ``_run_owned_import``'s finally,
        # so a cancellation delivered to this coroutine cannot strand waiters.
        await asyncio.to_thread(_run_owned_import)
    return await asyncio.shield(future)


def reset_openai_sdk_import_for_tests() -> None:
    """Forget the single-flight state. Tests only, never while an import runs."""

    global _READY, _DURATION_SECONDS, _OWNER_CLAIMED
    with _LOCK:
        _READY = False
        _DURATION_SECONDS = None
        _OWNER_CLAIMED = False
        _WAITERS.clear()
        _DONE.clear()


__all__ = [
    "SDK_IMPORT_MODULES",
    "ensure_openai_sdk",
    "ensure_openai_sdk_sync",
    "openai_sdk_ready",
    "prewarm_openai_parent_sync",
    "reset_openai_sdk_import_for_tests",
]
