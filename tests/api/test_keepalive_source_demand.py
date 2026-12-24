"""F-ST-1 keeps the keepalive source demand-driven through its mailbox.

The prototype replaces the per-event ``asyncio.wait`` hop with one inbox and
a ``loop.call_at`` timer, but what the reader and the body may do is the same:

* the body is read once per demand from the reader and never ahead of it
  (backpressure) -- a heartbeat does not read further;
* a heartbeat is due after ``idle_seconds`` of silence and then every
  ``interval_seconds``, and the read parked on a silent upstream is *not*
  cancelled to produce it;
* a reader cancelled while its read is parked leaves the frame the body
  still produces for the next call, as the old pending future did.
"""

import asyncio
from itertools import pairwise

import pytest

from my_claude_code.api.response_streams import (
    ANTHROPIC_KEEPALIVE_FRAME,
    StreamKeepalive,
    _KeepaliveSource,
)

KA = StreamKeepalive(
    idle_seconds=30.0, interval_seconds=20.0, max_seconds=300.0, frames=False
)
FAST = StreamKeepalive(
    idle_seconds=0.03, interval_seconds=0.03, max_seconds=0.0, frames=False
)


@pytest.mark.asyncio
async def test_the_source_reads_the_body_only_on_demand() -> None:
    reads: list[int] = []

    async def body():
        for index in range(4):
            reads.append(index)
            yield f"chunk{index}"

    source = _KeepaliveSource(body(), KA, ANTHROPIC_KEEPALIVE_FRAME)
    assert reads == []
    assert await source.next() == "chunk0"
    assert reads == [0]
    assert await source.next() == "chunk1"
    assert reads == [0, 1]
    await source.aclose()
    assert reads == [0, 1]


@pytest.mark.asyncio
async def test_a_heartbeat_neither_reads_ahead_nor_cancels_the_parked_read() -> None:
    gate = asyncio.Event()
    events: list[str] = []

    async def body():
        try:
            yield "first"
            events.append("parked")
            await gate.wait()
            events.append("released")
            yield "second"
        except asyncio.CancelledError:
            events.append("cancelled")
            raise
        finally:
            events.append("closed")

    loop = asyncio.get_running_loop()
    source = _KeepaliveSource(body(), FAST, ANTHROPIC_KEEPALIVE_FRAME)
    assert await source.next() == "first"
    assert events == []

    times: list[float] = []
    started = loop.time()
    while True:
        next_item = await source.next()
        if next_item is not None:
            assert next_item == "second"
            break
        times.append(loop.time() - started)
        assert events == ["parked"], "a heartbeat cancelled or re-read the body"
        if len(times) >= 3:
            gate.set()

    assert events == ["parked", "released"]
    assert len(times) >= 3
    assert times[0] >= 0.02
    for earlier, later in pairwise(times):
        assert later - earlier >= 0.02, "heartbeat interval collapsed"
    assert "cancelled" not in events
    await source.aclose()
    assert events == ["parked", "released", "closed"]


@pytest.mark.asyncio
async def test_a_cancelled_reader_keeps_the_frame_the_parked_read_produces() -> None:
    gate = asyncio.Event()

    async def body():
        await gate.wait()
        yield "late"

    source = _KeepaliveSource(body(), KA, ANTHROPIC_KEEPALIVE_FRAME)
    reader = asyncio.create_task(source.next())
    await asyncio.sleep(0)
    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reader
    gate.set()
    await asyncio.sleep(0.01)
    assert await source.next() == "late"
    with pytest.raises(StopAsyncIteration):
        await source.next()
    await source.aclose()
