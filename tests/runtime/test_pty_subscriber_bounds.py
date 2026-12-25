"""F-MEM-4: PTY and sidecar subscriber queues are bounded, with explicit overflow.

Before this, PtySession.subscribe and SidecarPtyClient.subscribe each handed
out an unbounded asyncio.Queue: a viewer that stopped reading let the PTY
reader's output pile up without limit. Now each viewer's queue is bounded
(1,024 chunks, about 4 MiB at the 4 KiB PTY read size). A viewer that falls
behind still receives what was queued, then its stream ends with
PtySubscriberOverflow carrying the undelivered byte count (counted on the hub
and logged), never a silent truncation. In the sidecar, a TCP client's bounded
frame queue now exerts backpressure for up to 30 s and then sends one explicit
{"type": "overflow"} frame and closes; the client marks its viewers overflowed.
The websocket route closes with code 1013 so the browser reconnects and
replays the scrollback.
"""

import asyncio
import base64
import json
import os

import pytest

from my_claude_code.application.remote_ports import PtySubscriberOverflow
from my_claude_code.runtime.remote import sidecar as sidecar_module
from my_claude_code.runtime.remote.pty_bridge import PtySession, PtySubscribers
from my_claude_code.runtime.remote.sidecar import (
    SidecarPtyClient,
    SidecarServer,
    _ClientOut,
)


def test_a_lagging_subscriber_gets_queued_chunks_then_an_explicit_overflow() -> None:
    async def run() -> None:
        hub = PtySubscribers(max_chunks=2)
        sub = hub.register()
        hub.offer(b"a")
        hub.offer(b"bb")
        hub.offer(b"ccc")  # queue full: overflowed, 3 bytes never queued
        hub.offer(b"dddd")  # counted for the same overflow, 4 bytes more
        hub.finish()  # the PTY ends too: the overflow must still be reported
        stream = hub.stream(sub)
        # What fit in the bounded queue is still delivered...
        assert await anext(stream) == b"a"
        assert await anext(stream) == b"bb"
        # ...and the rest is reported, counted and logged, never silently lost.
        with pytest.raises(PtySubscriberOverflow) as excinfo:
            await anext(stream)
        assert excinfo.value.dropped_bytes == 7
        assert hub.overflow_events == 1
        assert hub.overflow_bytes == 7
        await stream.aclose()

    asyncio.run(run())


def test_a_clean_end_is_not_an_overflow() -> None:
    async def run() -> None:
        hub = PtySubscribers(max_chunks=2)
        sub = hub.register()
        hub.offer(b"x")
        hub.finish()
        got = [chunk async for chunk in hub.stream(sub)]
        assert got == [b"x"]
        assert hub.overflow_events == 0

    asyncio.run(run())


def test_a_pty_session_subscriber_queue_is_bounded_and_overflow_is_explicit() -> None:
    async def run() -> None:
        session = PtySession()
        session._loop = asyncio.get_running_loop()
        iterator = session.subscribe()

        async def _next() -> bytes:
            return await anext(iterator)

        pending = asyncio.create_task(_next())
        await asyncio.sleep(0)  # the subscription is registered and waiting
        chunks = [f"line-{index:04d}\n".encode() for index in range(1100)]
        for chunk in chunks:
            session._append_output(chunk)
        await asyncio.sleep(0)  # every offer runs on the loop
        delivered: list[bytes] = [await asyncio.wait_for(pending, 5.0)]
        try:
            while True:
                delivered.append(await asyncio.wait_for(anext(iterator), 5.0))
        except PtySubscriberOverflow as exc:
            dropped = exc.dropped_bytes
        else:  # pragma: no cover - the overflow must be explicit
            pytest.fail("the viewer stream ended cleanly instead of reporting overflow")
        total = sum(len(chunk) for chunk in chunks)
        assert sum(len(chunk) for chunk in delivered) + dropped == total
        assert dropped == (len(chunks) - 1024) * len(chunks[0])
        assert session._subscribers.overflow_events == 1
        assert session._subscribers.overflow_bytes == dropped
        await iterator.aclose()

    asyncio.run(run())


def test_a_sidecar_overflow_frame_ends_the_viewer_stream_with_an_explicit_error() -> (
    None
):
    async def run() -> None:
        async def handle(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            await reader.readline()  # the auth frame
            hello = {
                "type": "hello",
                "session_id": "rc_overflow",
                "pid": os.getpid(),
                "sidecar_pid": os.getpid(),
                "running": True,
                "returncode": None,
                "scrollback_b64": "",
            }
            writer.write((json.dumps(hello) + "\n").encode("utf-8"))
            writer.write(
                (json.dumps({"type": "overflow", "dropped_bytes": 123}) + "\n").encode(
                    "utf-8"
                )
            )
            await writer.drain()
            await asyncio.sleep(0.05)
            writer.close()

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        sockets = server.sockets
        assert sockets
        port = int(sockets[0].getsockname()[1])
        client = await SidecarPtyClient.connect(
            session_id="rc_overflow",
            host="127.0.0.1",
            port=port,
            secret="sidecar-test-secret-0123456789",
            sidecar_pid=os.getpid(),
            on_exit=lambda rc: None,
        )
        try:
            with pytest.raises(PtySubscriberOverflow) as excinfo:
                async for _chunk in client.subscribe():
                    pass
            assert excinfo.value.dropped_bytes == 123
            # A viewer attaching later is told about the same gap, not a clean end.
            with pytest.raises(PtySubscriberOverflow) as again:
                async for _chunk in client.subscribe():
                    pass
            assert again.value.dropped_bytes == 123
        finally:
            await client.detach()
            server.close()
            await server.wait_closed()

    asyncio.run(run())


def test_a_sidecar_client_queue_exerts_backpressure_then_overflows_explicitly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rewritten for R19: the bound is per client, never the shared pump.

    It used to pin the head-of-line wait: the pump blocked until the full
    queue had room or the 30 s bound passed. Now a full client queue holds the
    frame in that client's own pending list and flush task; the broadcast
    returns at once and every healthy client is served in the same loop turn.
    Only the stalled client is marked overflowed after the bound, its queued
    frames stay untouched (delivered before its notice), and its lost bytes
    and chunk range are the exact raw values.
    """

    async def run() -> None:
        server = SidecarServer(
            session_id="rc_q",
            harness="terminal",
            cwd=".",
            title="t",
            permission_mode="ask",
            argv=["true"],
            secret="sidecar-test-secret-0123456789",
            register_runtime=False,
        )
        monkeypatch.setattr(sidecar_module, "_CLIENT_OUT_WAIT_SECONDS", 0.02)
        stalled = _ClientOut()
        healthy = _ClientOut()
        server._clients.add(stalled)
        server._clients.add(healthy)
        # Fill the stalled client's bounded frame queue: the next frame waits
        # only for that client (its own flush task), never in the pump.
        filler = {"type": "output", "data_b64": "eA=="}
        while stalled.queue.qsize() < sidecar_module._CLIENT_OUT_QUEUE_MAX:
            stalled.queue.put_nowait(filler)
        raw = b"y" * 16
        frame = {
            "type": "output",
            "seq": 1,
            "data_b64": base64.b64encode(raw).decode("ascii"),
        }
        await asyncio.wait_for(
            server._broadcast_output(frame, raw_size=len(raw), seq=1), 1.0
        )
        assert healthy.queue.qsize() == 1
        assert healthy.queue.get_nowait() == frame
        assert stalled.overflowed is False
        assert len(stalled.pending) == 1
        # A client that cannot take a frame within its bound is marked
        # overflowed and its undelivered bytes are counted (raw, not base64).
        deadline = asyncio.get_running_loop().time() + 2.0
        while not stalled.overflowed:
            assert asyncio.get_running_loop().time() < deadline
            await asyncio.sleep(0.005)
        assert stalled.dropped_bytes == 16
        assert stalled.dropped_from_seq == 1
        assert stalled.dropped_to_seq == 2
        assert server._client_overflows == 1
        assert server._client_overflow_bytes == 16
        assert stalled.queue.qsize() == sidecar_module._CLIENT_OUT_QUEUE_MAX
        # Every later output frame for that client is counted, not enqueued;
        # the healthy client still receives it.
        frame2 = {
            "type": "output",
            "seq": 2,
            "data_b64": base64.b64encode(raw).decode("ascii"),
        }
        await asyncio.wait_for(
            server._broadcast_output(frame2, raw_size=len(raw), seq=2), 1.0
        )
        assert stalled.dropped_bytes == 32
        assert stalled.dropped_to_seq == 3
        assert server._client_overflow_bytes == 32
        assert stalled.queue.qsize() == sidecar_module._CLIENT_OUT_QUEUE_MAX
        assert healthy.queue.qsize() == 1
        assert healthy.queue.get_nowait() == frame2

    asyncio.run(run())
