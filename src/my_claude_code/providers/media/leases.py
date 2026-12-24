"""Active-use counting for media stacks, so a retired stack closes when idle.

F-MEM-3: every rebuild of a provider's media stack (a credential, base URL,
proxy chain, declared surface or ChatGPT-OAuth account list changed) used to
append the replaced ``MediaLeaf``/pool node to ``MediaRegistry._retired`` and
leave it there, open, until ``close()`` at shutdown. Each node owns an
``httpx.AsyncClient`` (its transport, connection pool and keep-alive sockets)
and a rate limiter; six rebuilds left six live stacks behind, and nothing ever
drained them.

A stack is still never closed while it is in use: a request that is streaming
through the old leaf, or an accepted video job whose key lives on it, keeps a
lease. ``retire()`` marks the stack replaced and closes it at once only when
its lease count is zero; otherwise the last ``release()`` closes it. The close
is an ordinary ``cleanup()`` on the event loop (or left for ``drain_retired`` /
``close`` when the retire happened without one, as a synchronous caller may).
"""

import asyncio
import contextlib
import threading
from collections.abc import AsyncIterator, Awaitable, Callable

from loguru import logger

from my_claude_code.application.media.request import MediaChunk
from my_claude_code.providers.http import maybe_await_aclose


class MediaStackClosedError(RuntimeError):
    """A media stack was asked to serve after it had been closed."""


class MediaLeases:
    """In-flight users of one media node, and its retire-then-close bookkeeping."""

    def __init__(
        self, cleanup: Callable[[], Awaitable[None]], *, name: str = ""
    ) -> None:
        self._cleanup = cleanup
        self._name = name
        self._lock = threading.Lock()
        self._active = 0
        self._retired = False
        self._closed = False
        self._closing = False
        self._task: asyncio.Task[None] | None = None

    @property
    def active(self) -> int:
        """How many streams or pinned job clients are using the node now."""
        with self._lock:
            return self._active

    @property
    def retired(self) -> bool:
        """Whether the registry has replaced this node."""
        with self._lock:
            return self._retired

    @property
    def closed(self) -> bool:
        """Whether the node's ``cleanup()`` has run to completion."""
        with self._lock:
            return self._closed

    def acquire(self) -> None:
        """Take one use. Raises when the node is already closed."""
        with self._lock:
            if self._closed or self._closing:
                raise MediaStackClosedError(
                    f"{self._name or 'media stack'} was closed before use"
                )
            self._active += 1

    def release(self) -> None:
        """Give one use back; the last one closes a retired node."""
        with self._lock:
            if self._active > 0:
                self._active -= 1
            claimed = self._claim_close_locked()
        if claimed:
            self._start_close()

    def retire(self) -> bool:
        """Mark the node replaced; True when the close was claimed now."""
        with self._lock:
            self._retired = True
            claimed = self._claim_close_locked()
        if claimed:
            self._start_close()
        return claimed

    async def settle(self) -> bool:
        """Retire and close now when idle (on the event loop).

        Returns whether the node is closed afterwards. A node another caller
        still uses stays open and closes through that caller's ``release``.
        """

        self.retire()
        with self._lock:
            task = self._task
        if task is not None and not task.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait({task})
        return self.closed

    async def close(self) -> None:
        """Close now, whatever is in flight (the registry's shutdown path)."""
        with self._lock:
            self._retired = True
            if self._closed:
                return
            task = self._task
            if task is None:
                self._closing = True
        if task is not None and not task.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait({task})
        with self._lock:
            if self._closed:
                return
            self._closing = True
        await self._run_cleanup()

    # -- internals ------------------------------------------------------

    def _claim_close_locked(self) -> bool:
        if self._closed or self._closing or not self._retired or self._active > 0:
            return False
        self._closing = True
        return True

    def _start_close(self) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is None:
            # A synchronous caller (a test or a worker thread with no loop of
            # its own): leave the close claimed for drain_retired()/close(),
            # which run on a loop and finish it.
            with self._lock:
                self._closing = False
            return
        task = loop.create_task(self._finish_close())
        with self._lock:
            self._task = task
        task.add_done_callback(self._forget_task)

    def _forget_task(self, task: asyncio.Task[None]) -> None:
        with self._lock:
            if self._task is task:
                self._task = None

    async def _finish_close(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self._active > 0 or not self._retired:
                self._closing = False
                return
        await self._run_cleanup()

    async def _run_cleanup(self) -> None:
        try:
            await self._cleanup()
        except Exception as exc:
            logger.debug(
                "Media stack close failed ({}): {}", self._name, type(exc).__name__
            )
        finally:
            with self._lock:
                self._closed = True
                self._closing = False


async def leased_stream(
    leases: MediaLeases, inner: AsyncIterator[MediaChunk]
) -> AsyncIterator[MediaChunk]:
    """Hold a lease for one stream's whole life; release when it ends or closes.

    The wrapper passes every chunk through unchanged and closes the inner
    stream in its own ``finally``, so a consumer that stops early (a client
    hang-up, a committed failure, a cancelled task) still runs the leaf's
    response cleanup before the lease is given back.
    """

    leases.acquire()
    try:
        async for chunk in inner:
            yield chunk
    finally:
        with contextlib.suppress(Exception):
            await maybe_await_aclose(inner)
        leases.release()
