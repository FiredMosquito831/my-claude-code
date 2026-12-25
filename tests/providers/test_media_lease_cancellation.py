"""R15: media leases and cleanup ownership across cancellation and failure.

#549 F-MEM-3 made a replaced media stack close when its last lease is given
back, but ``leased_stream`` awaited the inner close before ``lease.release()``
inside one ``suppress(Exception)`` block: a ``CancelledError`` (a
``BaseException``) raised while closing the inner stream skipped the release
and stranded the retired node (``active=1; retired=True; closed=False``). The
lease book also marked a failed or cancelled ``cleanup()`` closed in its
``finally``, and concurrent ``close()`` calls could both run ``cleanup()``.

Now the lease is acquired when the stream is opened, is released on every
close path in a ``finally`` nested inside the close, cleanup is marked closed
only when it returns normally (a failed/cancelled cleanup stays retryable),
and concurrent closes share one tracked cleanup task.
"""

import asyncio
import contextlib
from typing import Any

import httpx
import pytest

from my_claude_code.application.media.executor import MediaExecutor
from my_claude_code.application.media.rails import MediaRouter
from my_claude_code.application.media.request import (
    MediaRail,
    MediaRequest,
    MediaResponse,
)
from my_claude_code.config.media_surfaces import MEDIA_OPERATION_IMAGE_GENERATE
from my_claude_code.config.settings import Settings
from my_claude_code.providers.media.leases import (
    MediaLeases,
    MediaStackClosedError,
    leased_stream,
)
from my_claude_code.providers.media.registry import MediaRegistry

KEY = "xai-" + "a" * 40
REBUILT_KEY = "xai-" + "b" * 40


def _settings() -> Settings:
    return Settings.model_validate(
        {
            "XAI_API_KEY": KEY,
            "MODEL_IMAGE": "xai/grok-2-image",
            "PROVIDER_RETRY_ATTEMPTS": "1",
        }
    )


def _ok(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"created": 1, "data": [{"b64_json": "aGVsbG8="}]})


def _leases(node: object) -> Any:
    typed: Any = node
    return typed._leases


async def _wait_closed(leases: MediaLeases, timeout: float = 2.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not leases.closed:
        assert loop.time() < deadline, "the retired stack never closed"
        await asyncio.sleep(0)


class _InnerStream:
    """An async iterator whose close can be cancelled, gated or raise."""

    def __init__(
        self,
        chunks: list[bytes],
        *,
        close_error: BaseException | None = None,
        close_gate: asyncio.Event | None = None,
        close_started: asyncio.Event | None = None,
    ) -> None:
        self._chunks = list(chunks)
        self._close_error = close_error
        self._close_gate = close_gate
        self._close_started = close_started
        self.close_calls = 0
        self._waiting = asyncio.Event()

    def __aiter__(self) -> _InnerStream:
        return self

    async def __anext__(self) -> bytes:
        if self._chunks:
            return self._chunks.pop(0)
        await self._waiting.wait()
        raise StopAsyncIteration

    async def aclose(self) -> None:
        self.close_calls += 1
        if self._close_started is not None:
            self._close_started.set()
        if self._close_gate is not None:
            await self._close_gate.wait()
        if self._close_error is not None:
            raise self._close_error


async def _next_of(stream: Any) -> Any:
    return await anext(stream)


def test_leased_stream_releases_lease_when_inner_aclose_raises_cancelled() -> None:
    async def run() -> None:
        calls: list[str] = []

        async def cleanup() -> None:
            calls.append("cleanup")

        leases = MediaLeases(cleanup, name="cancel-close")
        inner = _InnerStream([b"x"], close_error=asyncio.CancelledError())
        stream = leased_stream(leases, inner)
        # Acquired at open, before the first chunk.
        assert leases.active == 1
        assert await anext(stream) == b"x"
        # Retiring while the stream is open keeps the node open.
        assert leases.retire() is False
        with pytest.raises(asyncio.CancelledError):
            await stream.aclose()
        assert leases.active == 0
        assert leases.release_underflows == 0
        await _wait_closed(leases)
        assert calls == ["cleanup"]
        assert leases.closed is True
        assert leases.last_error == ""

    asyncio.run(run())


def test_leased_stream_releases_on_second_cancel_during_close() -> None:
    async def run() -> None:
        calls: list[str] = []

        async def cleanup() -> None:
            calls.append("cleanup")

        leases = MediaLeases(cleanup, name="second-cancel")
        close_started = asyncio.Event()
        close_gate = asyncio.Event()
        inner = _InnerStream(
            [b"chunk"], close_started=close_started, close_gate=close_gate
        )
        stream = leased_stream(leases, inner)
        assert await anext(stream) == b"chunk"
        leases.retire()
        assert leases.active == 1
        pending = asyncio.create_task(_next_of(stream))
        await asyncio.sleep(0)
        # First cancellation lands while the inner stream is being read: its
        # close starts and waits.
        pending.cancel()
        await asyncio.wait_for(close_started.wait(), 2.0)
        # Second cancellation lands inside the close await.
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert leases.active == 0
        assert leases.release_underflows == 0
        # Closing again is a no-op: the lease was released exactly once.
        await stream.aclose()
        assert leases.active == 0
        assert leases.release_underflows == 0
        # The retired node's cleanup is owned by the lease book's own task,
        # not by the cancelled consumer, and completes.
        await _wait_closed(leases)
        assert calls == ["cleanup"]
        assert leases.closed is True

    asyncio.run(run())


def test_leased_stream_consumer_cancel_mid_iteration_releases() -> None:
    async def run() -> None:
        calls: list[str] = []

        async def cleanup() -> None:
            calls.append("cleanup")

        leases = MediaLeases(cleanup, name="mid-iter")
        inner = _InnerStream([b"one"])
        stream = leased_stream(leases, inner)
        assert await anext(stream) == b"one"
        pending = asyncio.create_task(_next_of(stream))
        await asyncio.sleep(0)
        pending.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await pending
        assert leases.active == 0
        assert inner.close_calls == 1
        assert leases.retired is False
        await stream.aclose()
        assert leases.active == 0

    asyncio.run(run())


def test_cleanup_failure_keeps_node_retryable_and_not_closed() -> None:
    async def run() -> None:
        calls: list[str] = []
        outcomes: list[BaseException | None] = [
            RuntimeError("cleanup exploded"),
            None,
        ]

        async def cleanup() -> None:
            calls.append("cleanup")
            outcome = outcomes.pop(0)
            if outcome is not None:
                raise outcome

        leases = MediaLeases(cleanup, name="retry")
        leases.acquire()
        leases.release()
        first = await leases.settle()
        assert first is False
        assert calls == ["cleanup"]
        assert leases.closed is False
        assert leases.closing is False
        assert leases.last_error == "RuntimeError"
        # A second drain retries and closes only after a normal completion.
        second = await leases.settle()
        assert second is True
        assert calls == ["cleanup", "cleanup"]
        assert leases.closed is True
        assert leases.last_error == ""

        # A cancelled cleanup is not marked closed either, and stays retryable.
        started = asyncio.Event()
        gate = asyncio.Event()
        cancelled_calls: list[str] = []

        async def cancel_then_succeed() -> None:
            cancelled_calls.append("cleanup")
            if len(cancelled_calls) == 1:
                started.set()
                await gate.wait()
            return None

        stalled = MediaLeases(cancel_then_succeed, name="cancel-retry")
        stalled.retire()
        await asyncio.wait_for(started.wait(), 2.0)
        task = stalled._task
        assert task is not None
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        assert stalled.closed is False
        assert stalled.closing is False
        assert stalled.last_error == "CancelledError"
        gate.set()
        # A later drain retries the cleanup: the retry succeeds and only now
        # is the node marked closed.
        assert await stalled.settle() is True
        assert cancelled_calls == ["cleanup", "cleanup"]
        assert stalled.closed is True
        assert stalled.last_error == ""

    asyncio.run(run())


def test_concurrent_retire_release_close_exactly_once() -> None:
    async def run() -> None:
        calls: list[str] = []

        async def cleanup() -> None:
            calls.append("cleanup")
            await asyncio.sleep(0)

        leases = MediaLeases(cleanup, name="once")
        leases.acquire()
        leases.acquire()
        assert leases.retire() is False
        leases.release()
        leases.release()
        assert leases.active == 0
        assert leases.release_underflows == 0
        # Interleave concurrent closes with another retire/release cycle.
        await asyncio.gather(leases.close(), leases.close(), leases.close())
        await _wait_closed(leases)
        assert calls == ["cleanup"]
        assert leases.active == 0
        assert leases.closed is True
        await leases.close()
        assert calls == ["cleanup"]
        # An extra release is explicit (counted and logged), never negative.
        leases.release()
        assert leases.active == 0
        assert leases.release_underflows == 1

    asyncio.run(run())


def test_resolve_then_retire_before_first_anext_does_not_fail_the_request() -> None:
    async def run() -> None:
        settings = _settings()
        request = MediaRequest(
            operation=MEDIA_OPERATION_IMAGE_GENERATE,
            rail=MediaRail.IMAGE,
            model="",
            body={"prompt": "a lighthouse"},
        )
        plan = MediaRouter(settings).plan(request)

        baseline_registry = MediaRegistry(transport=httpx.MockTransport(_ok))
        baseline_stream = MediaExecutor(baseline_registry.resolver(settings)).execute(
            plan, request_id="req-baseline"
        )
        baseline_first = await anext(baseline_stream)
        assert isinstance(baseline_first, MediaResponse)
        await baseline_stream.aclose()
        await baseline_registry.close()

        registry = MediaRegistry(transport=httpx.MockTransport(_ok))
        node = registry.resolve("xai", settings)
        leases = _leases(node)
        stream = MediaExecutor(registry.resolver(settings)).execute(
            plan, request_id="req-retire"
        )
        # The lease is taken at resolution, before the first anext.
        assert leases.active == 1
        # A rebuild now replaces and retires that node while the request holds it.
        registry.resolve(
            "xai", settings.model_copy(update={"xai_api_key": REBUILT_KEY})
        )
        assert leases.retired is True
        assert leases.closed is False
        first = await asyncio.wait_for(anext(stream), 5.0)
        assert isinstance(first, MediaResponse)
        assert first.status_code == baseline_first.status_code == 200
        assert first.body == baseline_first.body
        assert dict(first.headers) == dict(baseline_first.headers)
        await stream.aclose()
        await _wait_closed(leases)
        assert leases.active == 0
        assert leases.closed is True
        assert leases.release_underflows == 0
        await registry.close()

    asyncio.run(run())


def test_a_closing_node_is_re_resolved_for_the_same_attempt() -> None:
    """A node closed between resolution and open is replaced for that attempt."""

    async def run() -> None:
        settings = _settings()
        request = MediaRequest(
            operation=MEDIA_OPERATION_IMAGE_GENERATE,
            rail=MediaRail.IMAGE,
            model="",
            body={"prompt": "a lighthouse"},
        )
        plan = MediaRouter(settings).plan(request)
        registry = MediaRegistry(transport=httpx.MockTransport(_ok))

        class ClosingProvider:
            credential_label = "first"
            calls = 0

            def throttle_remaining(self, model: str | None = None) -> float:
                return 0.0

            def supports(self, request: MediaRequest) -> bool:
                return True

            def preflight(self, attempt: Any) -> None:
                return None

            def execute(self, attempt: Any, *, request_id: str | None = None) -> Any:
                ClosingProvider.calls += 1
                raise MediaStackClosedError("closed before use")

        handed_out = [False]

        def resolver(provider_id: str) -> Any:
            if not handed_out[0]:
                # First resolution hands out the closing node; the re-resolve
                # returns the real registry's node for the same provider.
                handed_out[0] = True
                return ClosingProvider()
            return registry.resolve(provider_id, settings)

        stream = MediaExecutor(resolver).execute(plan, request_id="req-re-resolve")
        first = await asyncio.wait_for(anext(stream), 5.0)
        assert isinstance(first, MediaResponse)
        assert first.status_code == 200
        assert ClosingProvider.calls == 1
        await stream.aclose()
        await registry.close()

    asyncio.run(run())
