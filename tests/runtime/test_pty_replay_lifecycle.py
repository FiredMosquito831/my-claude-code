"""R13/R14: PTY subscriber selection at emission and subscriber cleanup on close.

R13 (#549 F-MEM-4 regression): ``PtySession._append_output`` appended to the
scrollback under its lock and then posted one ``offer(chunk)`` that snapshotted
the subscribers later, outside the lock. A viewer that subscribed after the
append but before the callback ran got the chunk in its initial replay AND
again as live output. Recipients are now chosen under the same lock as the
append and the subscriber's replay snapshot + registration.

R14: ``subscribe`` registered its subscriber before yielding the initial
replay; a viewer that closed then never reached the inner stream's ``finally``
and stayed registered for the session's lifetime. The registration is now
wrapped in a ``try/finally`` that closes the inner stream explicitly and
discards the subscriber, synchronously, even when the consumer closes at the
first replay.
"""

import asyncio
import base64
import contextlib
import threading
from typing import Any

import pytest

from my_claude_code.application.remote_ports import PtySubscriberOverflow
from my_claude_code.runtime.remote.pty_bridge import PtySession
from my_claude_code.runtime.remote.sidecar import SidecarPtyClient, SidecarServer


def _session() -> PtySession:
    session = PtySession()
    session._loop = asyncio.get_running_loop()
    return session


async def _expect_no_next_chunk(stream: Any) -> bool:
    """True when the stream produced no further chunk within one loop turn."""

    pending = asyncio.create_task(anext(stream))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    if pending.done():
        pending.result()
        return False
    pending.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await pending
    return True


def test_append_then_subscribe_before_loop_turn_does_not_duplicate() -> None:
    async def run() -> None:
        session = _session()
        # The reader path appended and queued its emission callback while no
        # viewer was registered yet; the viewer subscribes before the loop runs.
        session._append_output(b"one")
        stream = session.subscribe()
        assert await anext(stream) == b"one"
        assert await _expect_no_next_chunk(stream) is True
        await stream.aclose()

    asyncio.run(run())


def test_reader_thread_append_before_offer_callback_is_not_duplicated() -> None:
    async def run() -> None:
        loop = asyncio.get_running_loop()
        session = _session()
        loop_held = threading.Event()
        release_loop = threading.Event()
        errors: list[BaseException] = []
        streams: list[Any] = []
        firsts: list[bytes] = []

        def hold_loop() -> None:
            loop_held.set()
            release_loop.wait(5.0)

        def reader() -> None:
            try:
                assert loop_held.wait(5.0)
                # Production-shaped: a real reader thread appends while the
                # loop is busy in a callback that already queued the viewer's
                # subscription step ahead of this thread's call_soon_threadsafe.
                session._append_output(b"T")
            except BaseException as exc:  # pragma: no cover - failure report
                errors.append(exc)
            finally:
                release_loop.set()

        async def consume() -> None:
            stream = session.subscribe()
            streams.append(stream)
            firsts.append(await anext(stream))

        loop.call_soon(hold_loop)
        consumer = asyncio.create_task(consume())
        reader_thread = threading.Thread(target=reader, daemon=True)
        reader_thread.start()
        await consumer
        reader_thread.join(5.0)

        assert errors == []
        assert firsts == [b"T"]
        stream = streams[0]
        assert await _expect_no_next_chunk(stream) is True
        await stream.aclose()

    asyncio.run(run())


def test_replay_then_live_bytes_equal_exact_stream_two_viewers() -> None:
    async def run() -> None:
        session = _session()
        session._append_output(b"one")
        viewer_a = session.subscribe()
        assert await anext(viewer_a) == b"one"
        await asyncio.sleep(0)
        session._append_output(b"two")
        # Viewer B attaches after "two" is in the scrollback but before its
        # emission callback has run: it gets "two" in the replay only.
        viewer_b = session.subscribe()
        assert await anext(viewer_b) == b"onetwo"
        session._append_output(b"three")
        session._finish_subscribers()
        a_rest = [chunk async for chunk in viewer_a]
        b_rest = [chunk async for chunk in viewer_b]
        assert b"one" + b"".join(a_rest) == b"onetwothree"
        assert b"onetwo" + b"".join(b_rest) == b"onetwothree"
        assert a_rest == [b"two", b"three"]
        assert b_rest == [b"three"]
        assert session._subscribers._snapshot() == []
        await viewer_a.aclose()
        await viewer_b.aclose()

    asyncio.run(run())


def test_sidecar_server_pump_does_not_rebroadcast_replayed_chunk() -> None:
    async def run() -> None:
        class RecordingServer(SidecarServer):
            def __init__(self) -> None:
                super().__init__(
                    session_id="rc_pump",
                    harness="terminal",
                    cwd=".",
                    title="t",
                    permission_mode="ask",
                    argv=["true"],
                    secret="sidecar-test-secret-0123456789",
                    register_runtime=False,
                )
                self.frames: list[dict[str, Any]] = []

            async def _broadcast_output(
                self,
                frame: dict[str, Any],
                *,
                raw_size: int | None = None,
                seq: int | None = None,
            ) -> None:
                self.frames.append(frame)

        server = RecordingServer()
        session = _session()
        server._pty = session
        server._running = True
        # The pump's subscription step is already queued, then the chunk is
        # appended and its emission callback queued behind that step.
        pump = asyncio.create_task(server._pump_pty())
        session._append_output(b"one")
        for _ in range(3):
            await asyncio.sleep(0)
        session._append_output(b"two")
        for _ in range(3):
            await asyncio.sleep(0)
        server._running = False
        pump.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await pump
        assert session._subscribers._snapshot() == []
        decoded = [base64.b64decode(frame["data_b64"]) for frame in server.frames]
        assert decoded == [b"one", b"two"]

    asyncio.run(run())


def test_closing_after_initial_replay_discards_the_subscriber() -> None:
    async def run() -> None:
        session = _session()
        session._append_output(b"initial")
        stream = session.subscribe()
        assert await anext(stream) == b"initial"
        assert len(session._subscribers._snapshot()) == 1
        await stream.aclose()
        assert session._subscribers._snapshot() == []

    asyncio.run(run())


def test_closing_sidecar_client_after_initial_replay_discards_the_subscriber() -> None:
    async def run() -> None:
        client = SidecarPtyClient(
            session_id="rc_lifecycle",
            host="127.0.0.1",
            port=1,
            secret="sidecar-test-secret-0123456789",
            pid=None,
            sidecar_pid=None,
        )
        client._append_scrollback(b"initial")
        stream = client.subscribe()
        assert await anext(stream) == b"initial"
        assert len(client._subscribers._snapshot()) == 1
        await stream.aclose()
        assert client._subscribers._snapshot() == []

    asyncio.run(run())


def test_repeated_attach_close_with_no_live_chunks_leaves_zero_subscribers_and_queues() -> (
    None
):
    async def run() -> None:
        session = _session()
        session._append_output(b"initial")
        for _ in range(50):
            stream = session.subscribe()
            assert await anext(stream) == b"initial"
            registered = session._subscribers._snapshot()
            assert len(registered) == 1
            await stream.aclose()
            assert session._subscribers._snapshot() == []
            assert registered[0].queue.qsize() == 0
        # A single live append now reaches only the one current subscriber.
        viewer = session.subscribe()
        assert await anext(viewer) == b"initial"
        session._append_output(b"live")
        assert await asyncio.wait_for(anext(viewer), 5.0) == b"live"
        assert len(session._subscribers._snapshot()) == 1
        await viewer.aclose()
        assert session._subscribers._snapshot() == []

    asyncio.run(run())


def test_close_before_any_data_and_after_live_chunk() -> None:
    async def run() -> None:
        session = _session()
        never_started = session.subscribe()
        await never_started.aclose()
        assert session._subscribers._snapshot() == []

        stream = session.subscribe()
        pending = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)
        assert len(session._subscribers._snapshot()) == 1
        session._append_output(b"live")
        assert await asyncio.wait_for(pending, 5.0) == b"live"
        await stream.aclose()
        assert session._subscribers._snapshot() == []

    asyncio.run(run())


def test_close_after_live_chunk_closes_the_inner_stream_synchronously() -> None:
    async def run() -> None:
        session = _session()
        inner_closed: list[bool] = []
        original_stream = session._subscribers.stream

        async def tracking(sub: Any) -> Any:
            try:
                async for item in original_stream(sub):
                    yield item
            finally:
                inner_closed.append(True)

        session._subscribers.__dict__["stream"] = tracking
        stream = session.subscribe()
        pending = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)
        session._append_output(b"live")
        assert await asyncio.wait_for(pending, 5.0) == b"live"
        await stream.aclose()
        # The inner stream is closed by the outer finally before aclose
        # returns -- not merely left for the async-generator finaliser.
        assert inner_closed == [True]
        assert session._subscribers._snapshot() == []

    asyncio.run(run())


def test_overflow_after_initial_still_raises_and_discards() -> None:
    async def run() -> None:
        client = SidecarPtyClient(
            session_id="rc_overflow_initial",
            host="127.0.0.1",
            port=1,
            secret="sidecar-test-secret-0123456789",
            pid=None,
            sidecar_pid=None,
        )
        client._append_scrollback(b"initial")
        client._overflowed_bytes = 7
        stream = client.subscribe()
        assert await anext(stream) == b"initial"
        assert len(client._subscribers._snapshot()) == 1
        with pytest.raises(PtySubscriberOverflow) as excinfo:
            await anext(stream)
        assert excinfo.value.dropped_bytes == 7
        await stream.aclose()
        assert client._subscribers._snapshot() == []
        # A later viewer is still told about the same gap, not a clean end.
        with pytest.raises(PtySubscriberOverflow) as again:
            async for _chunk in client.subscribe():
                pass
        assert again.value.dropped_bytes == 7
        assert client._subscribers._snapshot() == []

    asyncio.run(run())
