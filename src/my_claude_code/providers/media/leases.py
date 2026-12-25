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

R15: the lease is acquired when the node's stream is opened (``leased_stream``
returns an aclose-safe wrapper that acquires eagerly), released on every close
path even when the inner close is cancelled or raises, and the node is marked
closed only when ``cleanup()`` actually returns normally -- a failed or
cancelled cleanup resets the claim so ``drain_retired()`` / ``settle()`` /
``close()`` retry it.
"""

import asyncio
import contextlib
import threading
from collections.abc import AsyncIterator, Awaitable, Callable

from loguru import logger

from my_claude_code.application.media.ports import MediaStackClosedError
from my_claude_code.application.media.request import MediaChunk
from my_claude_code.providers.http import maybe_await_aclose

__all__ = ["MediaLeases", "MediaStackClosedError", "leased_stream"]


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
        self._last_error = ""
        self._underflows = 0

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

    @property
    def closing(self) -> bool:
        """Whether a close is claimed right now (a cleanup task is running)."""

        with self._lock:
            return self._closing

    @property
    def last_error(self) -> str:
        """The failure type of the most recent incomplete cleanup attempt."""

        with self._lock:
            return self._last_error

    @property
    def release_underflows(self) -> int:
        """How many ``release()`` calls arrived with no active lease (logged)."""

        with self._lock:
            return self._underflows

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
            else:
                self._underflows += 1
                logger.warning(
                    "Media stack lease released with no active lease ({}): "
                    "release underflow #{}",
                    self._name,
                    self._underflows,
                )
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
        still uses stays open and closes through that caller's ``release``; a
        cleanup that failed or was cancelled leaves the node retryable.
        """

        self.retire()
        with self._lock:
            task = self._task
        if task is not None and not task.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait({task})
        return self.closed

    async def close(self) -> None:
        """Close now, whatever is in flight (the registry's shutdown path).

        The cleanup runs in one tracked task shared by every concurrent
        caller (exactly once while it is in flight), so two ``close()`` calls
        never run ``cleanup()`` twice. A cancelled/failed cleanup is not
        marked closed and stays retryable.
        """

        with self._lock:
            self._retired = True
            if self._closed:
                return
            task = self._task
            if task is None or task.done():
                self._closing = True
                task = asyncio.get_running_loop().create_task(self._run_cleanup())
                self._task = task
                task.add_done_callback(self._forget_task)
        if task is not None and not task.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait({task})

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
                if not self._closed:
                    # Cancelled before/inside cleanup, or an unexpected exit:
                    # the node was never closed, so it stays retryable.
                    self._closing = False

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
        except asyncio.CancelledError:
            with self._lock:
                self._closing = False
                self._last_error = "CancelledError"
            raise
        except Exception as exc:
            with self._lock:
                self._closing = False
                self._last_error = type(exc).__name__
            logger.debug(
                "Media stack close failed ({}): {}", self._name, type(exc).__name__
            )
            return
        with self._lock:
            self._closed = True
            self._closing = False
            self._last_error = ""


class _LeasedStream:
    """One stream's lease, held from open until closed (R15).

    Acquired synchronously when the provider's ``execute`` returns the stream
    -- so a rebuild that lands before the first ``anext`` retires the node
    with an active lease and keeps it open instead of closing it under the
    request. Every close path (normal end, inner exception, consumer
    cancellation, a close whose inner ``aclose`` is itself cancelled or
    raises, and an ``aclose`` of a stream that never started) releases the
    lease in a nested ``finally``, exactly once.
    """

    __slots__ = ("_inner", "_leases", "_released")

    def __init__(self, leases: MediaLeases, inner: AsyncIterator[MediaChunk]) -> None:
        leases.acquire()
        self._leases = leases
        self._inner = inner
        self._released = False

    def __aiter__(self) -> _LeasedStream:
        return self

    async def __anext__(self) -> MediaChunk:
        if self._released:
            raise StopAsyncIteration
        try:
            return await self._inner.__anext__()
        except BaseException:
            await self._close_inner()
            raise

    async def aclose(self) -> None:
        await self._close_inner()

    async def _close_inner(self) -> None:
        if self._released:
            return
        try:
            with contextlib.suppress(Exception):
                await maybe_await_aclose(self._inner)
        finally:
            self._released = True
            self._leases.release()


def leased_stream(
    leases: MediaLeases, inner: AsyncIterator[MediaChunk]
) -> AsyncIterator[MediaChunk]:
    """Hold a lease for one stream's whole life; release when it ends or closes.

    The wrapper passes every chunk through unchanged and closes the inner
    stream on close, so a consumer that stops early (a client hang-up, a
    committed failure, a cancelled task) still runs the leaf's response
    cleanup before the lease is given back. The lease is taken here, when the
    stream is opened, and given back in a ``finally`` nested inside the close:
    even a ``CancelledError`` raised by the inner close cannot skip the
    release. The inner close itself is not shielded -- a cancelled consumer
    does not keep closing a stream it no longer owns.
    """

    return _LeasedStream(leases, inner)
