"""R19: independent sidecar client delivery, sequenced replay and exact loss ranges.

#549 WP8 bounded the sidecar's per-client queue and the PTY subscriber queue,
but made the shared output pump wait up to 30 s per stalled client (head of
line for every viewer), counted base64/JSON characters as dropped bytes,
exited the drain loop on overflow before delivering the frames already
queued, and re-subscribed the pump to the unsequenced 256 KiB scrollback
(duplicates or a silent gap). The contract is now:

* each client's backpressure and overflow are handled by that client's own
  pending list + flush task -- the pump never waits for a slow client;
* every emitted PTY chunk has a monotonic sequence number that travels in the
  sidecar ``output`` frame (additive ``seq`` key; old clients ignore it and the
  client accepts old frames without it);
* the overflow notice is sent only after the frames already queued, carries
  the exact raw undelivered bytes and the half-open lost chunk range;
* the pump resumes strictly after its cursor: retained chunks are replayed
  without duplicates, and emitted ranges no longer retained are reported as
  an explicit ``gap`` frame;
* a client reconnecting with a cursor resumes from the retained offset, or is
  told explicitly when history it missed is gone.
"""

import asyncio
import base64
import contextlib
import json
from pathlib import Path
from typing import Any, cast

import pytest

from my_claude_code.application.remote_ports import PtySubscriberOverflow
from my_claude_code.runtime.remote import pty_bridge as pty_bridge_module
from my_claude_code.runtime.remote import sidecar as sidecar_module
from my_claude_code.runtime.remote.pty_bridge import PtySession, PtySubscribers
from my_claude_code.runtime.remote.sidecar import (
    SidecarPtyClient,
    SidecarServer,
    _ClientOut,
)

SECRET = "sidecar-test-secret-0123456789"


def _server() -> SidecarServer:
    return SidecarServer(
        session_id="rc_bp",
        harness="terminal",
        cwd=".",
        title="t",
        permission_mode="ask",
        argv=["true"],
        secret=SECRET,
        register_runtime=False,
    )


def _output_frame(seq: int, raw: bytes) -> dict[str, Any]:
    return {
        "type": "output",
        "seq": seq,
        "data_b64": base64.b64encode(raw).decode("ascii"),
    }


async def _wait_until(predicate: Any, *, timeout: float = 2.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        assert loop.time() < deadline, "the condition never held"
        await asyncio.sleep(0.005)


def test_stalled_client_does_not_block_healthy_client_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        monkeypatch.setattr(sidecar_module, "_CLIENT_OUT_QUEUE_MAX", 4)
        monkeypatch.setattr(sidecar_module, "_CLIENT_OUT_WAIT_SECONDS", 0.05)
        server = _server()
        stalled = _ClientOut()
        healthy = _ClientOut()
        server._clients.update({stalled, healthy})
        for _ in range(sidecar_module._CLIENT_OUT_QUEUE_MAX):
            stalled.queue.put_nowait({"type": "output", "data_b64": ""})
        expected = [
            _output_frame(1, b"a"),
            _output_frame(2, b"bb"),
            _output_frame(3, b"ccc"),
        ]
        raw_lengths = [1, 2, 3]
        for frame, length in zip(expected, raw_lengths, strict=True):
            await asyncio.wait_for(
                server._broadcast_output(frame, raw_size=length, seq=frame["seq"]),
                1.0,
            )
            # Healthy received every frame in the same turn, before the stall
            # bound; the stalled client is still inside its own grace window.
            assert healthy.queue.qsize() == frame["seq"]
            assert stalled.overflowed is False
        healthy_frames = [healthy.queue.get_nowait() for _ in range(3)]
        assert healthy_frames == expected
        await _wait_until(lambda: stalled.overflowed, timeout=2.0)
        assert stalled.dropped_bytes == sum(raw_lengths)
        assert (stalled.dropped_from_seq, stalled.dropped_to_seq) == (1, 4)
        assert stalled.queue.qsize() == sidecar_module._CLIENT_OUT_QUEUE_MAX
        assert server._client_overflows == 1
        assert server._client_overflow_bytes == sum(raw_lengths)
        # After the stalled client overflowed, healthy still gets every frame
        # immediately and the overflowed client only counts them.
        later = _output_frame(4, b"dddd")
        await asyncio.wait_for(server._broadcast_output(later, raw_size=4, seq=4), 1.0)
        assert healthy.queue.get_nowait() == later
        assert stalled.dropped_bytes == sum(raw_lengths) + 4
        assert stalled.dropped_to_seq == 5

    asyncio.run(run())


def test_two_stalled_clients_wait_independently_not_sequentially(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        monkeypatch.setattr(sidecar_module, "_CLIENT_OUT_QUEUE_MAX", 4)
        monkeypatch.setattr(sidecar_module, "_CLIENT_OUT_WAIT_SECONDS", 0.1)
        server = _server()
        first = _ClientOut()
        second = _ClientOut()
        healthy = _ClientOut()
        server._clients.update({first, second, healthy})
        for client in (first, second):
            for _ in range(sidecar_module._CLIENT_OUT_QUEUE_MAX):
                client.queue.put_nowait({"type": "output", "data_b64": ""})
        loop = asyncio.get_running_loop()
        await asyncio.wait_for(
            server._broadcast_output(_output_frame(1, b"a" * 5), raw_size=5, seq=1),
            1.0,
        )
        # Both clients are in grace, each with its own flush task, and the
        # healthy client already has the frame.
        assert healthy.queue.qsize() == 1
        assert first.overflowed is False and second.overflowed is False
        assert len(first.pending) == 1 and len(second.pending) == 1
        assert first.flush_task is not None and second.flush_task is not None
        assert first.flush_task is not second.flush_task
        assert not first.flush_task.done() and not second.flush_task.done()
        started = loop.time()
        await asyncio.wait_for(
            server._broadcast_output(_output_frame(2, b"b" * 6), raw_size=6, seq=2),
            1.0,
        )
        assert healthy.queue.qsize() == 2
        await _wait_until(lambda: first.overflowed and second.overflowed, timeout=2.0)
        elapsed = loop.time() - started
        # One 0.1 s grace window covers both clients; awaited sequentially it
        # would be ~2 x 0.1 s.
        assert elapsed < 0.19
        for client in (first, second):
            assert client.dropped_bytes == 11
            assert (client.dropped_from_seq, client.dropped_to_seq) == (1, 3)
        assert server._client_overflows == 2
        assert server._client_overflow_bytes == 22

    asyncio.run(run())


def test_overflow_notice_reports_exact_undelivered_range_and_queued_frames_delivered_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        monkeypatch.setattr(sidecar_module, "_CLIENT_OUT_QUEUE_MAX", 3)
        monkeypatch.setattr(sidecar_module, "_CLIENT_OUT_WAIT_SECONDS", 0.02)
        server = _server()
        out = _ClientOut()
        server._clients.add(out)
        raw_chunks = [b"a", b"bb", b"ccc", b"dddd", b"eeeee"]
        frames = [
            _output_frame(seq, chunk) for seq, chunk in enumerate(raw_chunks, start=1)
        ]
        for frame, chunk in zip(frames, raw_chunks, strict=True):
            await server._broadcast_output(frame, raw_size=len(chunk), seq=frame["seq"])
        await _wait_until(lambda: out.overflowed, timeout=2.0)
        # The three frames that fit the queue are untouched; only the refused
        # frames 4 and 5 are counted -- raw bytes, not base64/JSON length.
        assert out.queue.qsize() == 3
        assert out.dropped_bytes == len(b"dddd") + len(b"eeeee")
        assert (out.dropped_from_seq, out.dropped_to_seq) == (4, 6)

        class FakeWriter:
            def __init__(self) -> None:
                self.data = bytearray()
                self.closed = False

            def write(self, data: bytes) -> None:
                self.data.extend(data)

            async def drain(self) -> None:
                return None

            def close(self) -> None:
                self.closed = True

        writer = FakeWriter()
        await asyncio.wait_for(server._drain_client_out(out, cast(Any, writer)), 2.0)
        lines = [
            json.loads(line)
            for line in writer.data.decode("utf-8").splitlines()
            if line
        ]
        # The frames already queued came first, in order, then the notice.
        assert lines[:3] == frames[:3]
        assert lines[3] == {
            "type": "overflow",
            "dropped_bytes": 9,
            "from_seq": 4,
            "to_seq": 6,
        }
        assert len(lines) == 4
        assert writer.closed is True

    asyncio.run(run())


def test_an_overflow_notice_whose_sentinel_fit_the_queue_closes_the_writer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR558-C2: the room-in-queue overflow path closes the connection too.

    The pending-bound overflow marks a client while its queue has room, so
    the overflow sentinel is enqueued behind the frames still waiting and the
    drain takes the ``frame is None`` exit rather than the loop-top one. That
    exit wrote the notice and returned without ``writer.close()``, leaving
    the connection open until the client detached.
    """

    async def run() -> None:
        monkeypatch.setattr(sidecar_module, "_CLIENT_OUT_QUEUE_MAX", 3)
        monkeypatch.setattr(sidecar_module, "_CLIENT_OUT_PENDING_MAX", 1)
        monkeypatch.setattr(sidecar_module, "_CLIENT_OUT_WAIT_SECONDS", 30.0)
        server = _server()
        out = _ClientOut()
        server._clients.add(out)
        frames = [_output_frame(seq, b"x") for seq in range(1, 6)]
        for frame in frames[:3]:
            await server._broadcast_output(frame, raw_size=1, seq=frame["seq"])
        assert out.queue.qsize() == 3 and out.overflowed is False
        # The fourth frame goes to the pending list and its flush task waits
        # for room in the client's queue.
        await server._broadcast_output(frames[3], raw_size=1, seq=4)
        flush_task = out.flush_task
        assert flush_task is not None and not flush_task.done()
        assert len(out.pending) == 1
        # One queued frame is consumed; before the flush task resumes, the
        # fifth frame hits the pending bound: the client overflows with its
        # queue holding room, so the None sentinel is enqueued behind the two
        # frames left.
        await out.queue.get()
        await server._broadcast_output(frames[4], raw_size=1, seq=5)
        assert out.overflowed is True
        assert out.queue.qsize() == 3
        assert out.dropped_bytes == 2
        assert (out.dropped_from_seq, out.dropped_to_seq) == (4, 6)
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await flush_task

        class FakeWriter:
            def __init__(self) -> None:
                self.data = bytearray()
                self.closed = False

            def write(self, data: bytes) -> None:
                self.data.extend(data)

            async def drain(self) -> None:
                return None

            def close(self) -> None:
                self.closed = True

        writer = FakeWriter()
        await asyncio.wait_for(server._drain_client_out(out, cast(Any, writer)), 2.0)
        lines = [
            json.loads(line)
            for line in writer.data.decode("utf-8").splitlines()
            if line
        ]
        # The two frames still queued came first, in order, then the notice.
        assert lines[:2] == frames[1:3]
        assert lines[2] == {
            "type": "overflow",
            "dropped_bytes": 2,
            "from_seq": 4,
            "to_seq": 6,
        }
        assert len(lines) == 3
        assert writer.closed is True

    asyncio.run(run())


def test_pump_overflow_replay_has_no_duplicate_and_reports_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        monkeypatch.setattr(pty_bridge_module, "_SCROLLBACK_MAX_BYTES", 40)

        class RecordingServer(SidecarServer):
            def __init__(self) -> None:
                super().__init__(
                    session_id="rc_pump_gap",
                    harness="terminal",
                    cwd=".",
                    title="t",
                    permission_mode="ask",
                    argv=["true"],
                    secret=SECRET,
                    register_runtime=False,
                )
                self.events: list[dict[str, Any]] = []

            async def _broadcast_output(
                self,
                frame: dict[str, Any],
                *,
                raw_size: int | None = None,
                seq: int | None = None,
            ) -> None:
                self.events.append(dict(frame))

            def _broadcast_frame(self, frame: dict[str, Any]) -> None:
                self.events.append(dict(frame))

        server = RecordingServer()
        session = PtySession()
        session._loop = asyncio.get_running_loop()
        # Publish the pump's own bounded subscription for a deterministic
        # overflow: 2 queued chunks, the rest refused.
        session._subscribers = PtySubscribers(max_chunks=2)
        server._pty = session
        server._running = True
        pump = asyncio.create_task(server._pump_pty())
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        chunks = [bytes([ord("a") + index]) * 10 for index in range(8)]
        for chunk in chunks:
            session._append_output(chunk)
        for _ in range(12):
            await asyncio.sleep(0)
        server._running = False
        pump.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await pump

        outputs = [event for event in server.events if event.get("type") == "output"]
        gaps = [event for event in server.events if event.get("type") == "gap"]
        delivered_seqs = [event["seq"] for event in outputs]
        # No sequence is ever delivered twice, and delivery is ordered.
        assert delivered_seqs == sorted(delivered_seqs)
        assert len(set(delivered_seqs)) == len(delivered_seqs)
        assert delivered_seqs == [1, 2, 5, 6, 7, 8]
        # The two chunks the pump could not replay (trimmed from the 40-byte
        # scrollback: 3 and 4) are reported as an explicit gap, in order.
        assert gaps == [{"type": "gap", "from_seq": 3, "to_seq": 5}]
        gap_index = server.events.index(gaps[0])
        assert [
            event["seq"]
            for event in server.events[:gap_index]
            if event.get("type") == "output"
        ] == [1, 2]
        # Every delivered frame's payload is the exact raw chunk for its seq.
        for event in outputs:
            seq = event["seq"]
            assert base64.b64decode(event["data_b64"]) == chunks[seq - 1]

    asyncio.run(run())


def test_reconnect_resumes_from_retained_offset_or_reports_explicit_truncation() -> (
    None
):
    async def run() -> None:
        server = _server()
        server._running = True
        for seq in range(1, 6):
            server._append_scrollback(seq, f"c{seq}".encode())
        server._pump_cursor = 5
        tcp = await asyncio.start_server(server._handle_client, "127.0.0.1", 0)
        sockets = tcp.sockets
        assert sockets
        port = int(sockets[0].getsockname()[1])

        async def connect(
            session_id: str, resume: int | None = None
        ) -> SidecarPtyClient:
            return await SidecarPtyClient.connect(
                session_id=session_id,
                host="127.0.0.1",
                port=port,
                secret=SECRET,
                sidecar_pid=None,
                on_exit=lambda _rc: None,
                resume_after_seq=resume,
            )

        clients: list[SidecarPtyClient] = []
        try:
            full = await connect("rc_full")
            clients.append(full)
            assert full.scrollback_bytes() == b"c1c2c3c4c5"
            assert full.last_seq == 5
            assert full.history_from_seq == 1
            assert full.history_truncated is False
            stream = full.subscribe()
            assert await anext(stream) == b"c1c2c3c4c5"
            # No live chunk follows the replay; no overflow is reported.
            pending = asyncio.create_task(anext(stream))
            await asyncio.sleep(0)
            assert not pending.done()
            pending.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await pending
            await stream.aclose()

            # The client dropped after seeing up to seq 5; more output lands;
            # it reconnects naming its cursor and gets only the exact suffix.
            for seq in range(6, 9):
                server._append_scrollback(seq, f"c{seq}".encode())
            server._pump_cursor = 8
            resumed = await connect("rc_resumed", resume=5)
            clients.append(resumed)
            assert resumed.scrollback_bytes() == b"c6c7c8"
            assert resumed.last_seq == 8
            assert resumed.history_from_seq == 6
            assert resumed.history_truncated is False
            stream = resumed.subscribe()
            assert await anext(stream) == b"c6c7c8"
            await stream.aclose()

            # The retained window has moved past the cursor: history 6..8 is
            # gone; reconnecting after 5 reports the exact lost range.
            server._scrollback_buf.clear()
            server._scrollback_size = 0
            for seq in range(9, 13):
                server._append_scrollback(seq, f"c{seq}".encode())
            server._pump_cursor = 12
            truncated = await connect("rc_truncated", resume=5)
            clients.append(truncated)
            assert truncated.scrollback_bytes() == b"c9c10c11c12"
            assert truncated.last_seq == 12
            assert truncated.history_from_seq == 9
            assert truncated.history_truncated is True
            stream = truncated.subscribe()
            assert await anext(stream) == b"c9c10c11c12"
            with pytest.raises(PtySubscriberOverflow) as excinfo:
                await anext(stream)
            assert excinfo.value.from_seq == 6
            assert excinfo.value.to_seq == 9
            await stream.aclose()

            # A fresh connection reports the retained offset accurately and
            # has no gap lying inside what it does retain.
            fresh = await connect("rc_fresh")
            clients.append(fresh)
            assert fresh.history_from_seq == 9
            assert fresh.history_truncated is True
            stream = fresh.subscribe()
            assert await anext(stream) == b"c9c10c11c12"
            await stream.aclose()

            # Disconnected clients are cleaned up promptly.
            for client in clients:
                await client.detach()
            await _wait_until(lambda: not server._clients, timeout=2.0)
        finally:
            for client in clients:
                with contextlib.suppress(Exception):
                    await client.detach()
            tcp.close()
            await tcp.wait_closed()

    asyncio.run(run())


def test_normal_close_and_process_exit_race(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def run() -> None:
        monkeypatch.setattr(
            sidecar_module, "rc_runtime_path", lambda: tmp_path / "rc_runtime.json"
        )
        server = _server()
        session = PtySession()
        session._loop = asyncio.get_running_loop()
        server._pty = session
        server._running = True
        tcp = await asyncio.start_server(server._handle_client, "127.0.0.1", 0)
        sockets = tcp.sockets
        assert sockets
        port = int(sockets[0].getsockname()[1])
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            writer.write(
                (json.dumps({"type": "auth", "secret": SECRET}) + "\n").encode()
            )
            await writer.drain()
            hello = json.loads(
                (await asyncio.wait_for(reader.readline(), 2.0)).decode()
            )
            assert hello["type"] == "hello"
            assert hello["next_seq"] == 1
            # Process exit while a client is connected: the exited frame is
            # delivered and the stop event fires without stalling.
            server._on_pty_exit(0)
            exited = json.loads(
                (await asyncio.wait_for(reader.readline(), 2.0)).decode()
            )
            assert exited == {"type": "exited", "returncode": 0}
            assert server._running is False
            assert server._returncode == 0
            await asyncio.wait_for(server._stop_event.wait(), 2.0)
            # The normal stop path queues exhausted/end markers without waiting.
            server._broadcast_frame({"type": "exited", "returncode": 3})
            server._finish_all_clients()
            second = json.loads(
                (await asyncio.wait_for(reader.readline(), 2.0)).decode()
            )
            assert second == {"type": "exited", "returncode": 3}
        finally:
            writer.close()
            with contextlib.suppress(OSError, Exception):
                await writer.wait_closed()
        await _wait_until(lambda: not server._clients, timeout=2.0)
        tcp.close()
        await tcp.wait_closed()

    asyncio.run(run())


def test_a_pump_gap_does_not_poison_later_subscriptions_on_the_same_client() -> None:
    """PR558-C1: a pump gap is reported once to the viewers attached then.

    A ``gap`` frame (and the live sequence jump after it) used to set the
    client-wide terminal overflow flags, so every later ``subscribe()`` on
    the same SidecarPtyClient replayed and then raised PtySubscriberOverflow
    for ever (ws 1013 -> 1.5 s reconnect loop, no live terminal). The gap now
    reaches the viewers attached at that moment; a later subscription replays
    the retained scrollback and continues with live output, no duplicate.
    """

    async def run() -> None:
        chunks = {
            1: b"c1",
            2: b"c2",
            5: b"c5",
            6: b"c6",
            7: b"c7",
            8: b"c8",
            9: b"c9",
            10: b"c10",
        }
        release_tail = asyncio.Event()
        tail_sent = asyncio.Event()
        release_more = asyncio.Event()
        more_sent = asyncio.Event()
        stop = asyncio.Event()

        async def handler(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            try:
                await reader.readline()  # auth
                hello = {
                    "type": "hello",
                    "session_id": "rc_gap_live",
                    "pid": 1,
                    "sidecar_pid": 1,
                    "scrollback_b64": base64.b64encode(b"c1c2").decode("ascii"),
                    "seq_from": 1,
                    "seq_to": 3,
                    "next_seq": 3,
                    "truncated": False,
                    "gaps": [],
                    "running": True,
                }
                writer.write((json.dumps(hello) + "\n").encode())
                await writer.drain()
                await release_tail.wait()
                for frame in [
                    {"type": "gap", "from_seq": 3, "to_seq": 5},
                    _output_frame(5, chunks[5]),
                    _output_frame(6, chunks[6]),
                    _output_frame(7, chunks[7]),
                    _output_frame(8, chunks[8]),
                ]:
                    writer.write((json.dumps(frame) + "\n").encode())
                await writer.drain()
                tail_sent.set()
                await release_more.wait()
                for seq in (9, 10):
                    writer.write(
                        (json.dumps(_output_frame(seq, chunks[seq])) + "\n").encode()
                    )
                await writer.drain()
                more_sent.set()
                await stop.wait()
            finally:
                writer.close()
                with contextlib.suppress(Exception):
                    await writer.wait_closed()

        tcp = await asyncio.start_server(handler, "127.0.0.1", 0)
        sockets = tcp.sockets
        assert sockets
        port = int(sockets[0].getsockname()[1])
        client = await SidecarPtyClient.connect(
            session_id="rc_gap_live",
            host="127.0.0.1",
            port=port,
            secret=SECRET,
            sidecar_pid=1,
            on_exit=lambda _rc: None,
        )
        try:
            assert client.scrollback_bytes() == b"c1c2"
            # Viewer #1 is attached when the pump gap is reported.
            first = client.subscribe()
            assert await asyncio.wait_for(anext(first), 5.0) == b"c1c2"
            release_tail.set()
            await asyncio.wait_for(tail_sent.wait(), 5.0)
            await _wait_until(lambda: client.last_seq == 8, timeout=5.0)
            with pytest.raises(PtySubscriberOverflow) as excinfo:
                await asyncio.wait_for(anext(first), 5.0)
            # The lost range starts at the gap; its end reaches at least the
            # jump chunk the closing viewer did not get (or the whole live
            # tail it could not receive, when those frames arrived first).
            assert excinfo.value.from_seq == 3
            assert excinfo.value.to_seq is not None
            assert 5 <= excinfo.value.to_seq <= 9
            with contextlib.suppress(Exception):
                await first.aclose()
            # The gap is not this client's terminal overflow.
            assert client._overflowed_bytes == 0
            assert client._overflowed_from_seq is None
            assert client._overflowed_to_seq is None

            # Viewer #2 -- the reconnect on the same client: replay, then live.
            second = client.subscribe()
            assert await asyncio.wait_for(anext(second), 5.0) == b"c1c2c5c6c7c8"
            release_more.set()
            await asyncio.wait_for(more_sent.wait(), 5.0)
            assert await asyncio.wait_for(anext(second), 5.0) == b"c9"
            assert await asyncio.wait_for(anext(second), 5.0) == b"c10"
            with contextlib.suppress(Exception):
                await second.aclose()

            # Viewer #3 replays every chunk exactly once and stays live.
            third = client.subscribe()
            assert await asyncio.wait_for(anext(third), 5.0) == (b"c1c2c5c6c7c8c9c10")
            with contextlib.suppress(Exception):
                await third.aclose()
        finally:
            release_tail.set()
            release_more.set()
            stop.set()
            with contextlib.suppress(Exception):
                await client.detach()
            tcp.close()
            await tcp.wait_closed()

    asyncio.run(run())


def test_a_viewer_attaching_after_the_gap_frame_gets_the_live_tail() -> None:
    """PR558-C1: the jump chunk after a reported gap is live for a new viewer.

    The sequence jump the gap frame already reported is not a second loss
    report, and the chunk after the gap is offered to the viewers attached
    since their replay (which predates it).
    """

    async def run() -> None:
        client = SidecarPtyClient(
            session_id="rc_gap_tail",
            host="127.0.0.1",
            port=1,
            secret=SECRET,
            pid=None,
            sidecar_pid=None,
        )
        client._append_scrollback(b"c1c2")
        client._last_seq = 2
        client._note_gap_range(3, 5)
        viewer = client.subscribe()
        assert await asyncio.wait_for(anext(viewer), 5.0) == b"c1c2"
        client._append_scrollback(b"c5", seq=5)
        assert await asyncio.wait_for(anext(viewer), 5.0) == b"c5"
        client._append_scrollback(b"c6", seq=6)
        assert await asyncio.wait_for(anext(viewer), 5.0) == b"c6"
        await viewer.aclose()
        assert client._subscribers._snapshot() == []
        assert client._overflowed_from_seq is None
        assert client._overflowed_to_seq is None

    asyncio.run(run())


def test_a_live_sequence_jump_is_reported_to_current_viewers_only() -> None:
    """PR558-C1: a live jump without a gap frame marks only attached viewers."""

    async def run() -> None:
        client = SidecarPtyClient(
            session_id="rc_jump",
            host="127.0.0.1",
            port=1,
            secret=SECRET,
            pid=None,
            sidecar_pid=None,
        )
        client._append_scrollback(b"c1c2")
        client._last_seq = 2
        viewer = client.subscribe()
        assert await asyncio.wait_for(anext(viewer), 5.0) == b"c1c2"
        client._append_scrollback(b"c5", seq=5)
        with pytest.raises(PtySubscriberOverflow) as excinfo:
            await asyncio.wait_for(anext(viewer), 5.0)
        assert (excinfo.value.from_seq, excinfo.value.to_seq) == (3, 5)
        with contextlib.suppress(Exception):
            await viewer.aclose()
        assert client._overflowed_from_seq is None
        assert client._overflowed_to_seq is None
        later = client.subscribe()
        assert await asyncio.wait_for(anext(later), 5.0) == b"c1c2c5"
        client._append_scrollback(b"c6", seq=6)
        assert await asyncio.wait_for(anext(later), 5.0) == b"c6"
        await later.aclose()

    asyncio.run(run())


def test_hello_gaps_from_a_fresh_connect_do_not_trip_the_terminal_overflow() -> None:
    """PR558-C1: a fresh connect whose hello reports retained gaps streams."""

    async def run() -> None:
        release_live = asyncio.Event()
        live_sent = asyncio.Event()
        stop = asyncio.Event()

        async def handler(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            try:
                await reader.readline()  # auth
                hello = {
                    "type": "hello",
                    "session_id": "rc_hello_gaps",
                    "pid": 1,
                    "sidecar_pid": 1,
                    "scrollback_b64": base64.b64encode(b"c5c6").decode("ascii"),
                    "seq_from": 5,
                    "seq_to": 7,
                    "next_seq": 7,
                    "truncated": True,
                    "gaps": [{"from_seq": 1, "to_seq": 5}],
                    "running": True,
                }
                writer.write((json.dumps(hello) + "\n").encode())
                await writer.drain()
                await release_live.wait()
                writer.write((json.dumps(_output_frame(7, b"c7")) + "\n").encode())
                await writer.drain()
                live_sent.set()
                await stop.wait()
            finally:
                writer.close()
                with contextlib.suppress(Exception):
                    await writer.wait_closed()

        tcp = await asyncio.start_server(handler, "127.0.0.1", 0)
        sockets = tcp.sockets
        assert sockets
        port = int(sockets[0].getsockname()[1])
        client = await SidecarPtyClient.connect(
            session_id="rc_hello_gaps",
            host="127.0.0.1",
            port=port,
            secret=SECRET,
            sidecar_pid=1,
            on_exit=lambda _rc: None,
        )
        try:
            assert client.history_truncated is True
            assert client.history_from_seq == 5
            assert client._overflowed_from_seq is None
            assert client._overflowed_to_seq is None
            stream = client.subscribe()
            assert await asyncio.wait_for(anext(stream), 5.0) == b"c5c6"
            release_live.set()
            await asyncio.wait_for(live_sent.wait(), 5.0)
            assert await asyncio.wait_for(anext(stream), 5.0) == b"c7"
            with contextlib.suppress(Exception):
                await stream.aclose()
            again = client.subscribe()
            assert await asyncio.wait_for(anext(again), 5.0) == b"c5c6c7"
            with contextlib.suppress(Exception):
                await again.aclose()
        finally:
            release_live.set()
            stop.set()
            with contextlib.suppress(Exception):
                await client.detach()
            tcp.close()
            await tcp.wait_closed()

    asyncio.run(run())
