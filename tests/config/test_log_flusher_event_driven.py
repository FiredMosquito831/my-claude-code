"""The buffered log flusher is event-driven, not a 20 Hz idle poll (L-1).

Before this change the flusher thread's only wait was ``Event.wait(0.05)``,
so every idle sink woke the thread twenty times a second to find an empty
buffer. The flusher now sleeps with no timeout while the buffer is empty and
is woken by the enqueue itself; a buffered record keeps the same 50 ms
maximum-latency latch. Byte output and the writer path are unchanged (the
existing byte-equality and rotation pins still cover that).
"""

import time
from pathlib import Path

from my_claude_code.config.logging_config import (
    _LOG_SINK_FLUSH_SECONDS,
    _BufferedLogSink,
)


class _FakeWriter:
    def __init__(self) -> None:
        self.path = Path("fake.log")
        self.written: list[str] = []

    @property
    def active_path(self) -> Path:
        return self.path

    def write(self, message: object) -> None:
        self.written.append(str(message))

    def stop(self) -> None:
        pass


class _CountingSink(_BufferedLogSink):
    def __init__(self, writer: _FakeWriter, *, label: str) -> None:
        self.drains = 0
        super().__init__(writer, label=label)

    def _drain(self, *, closing: bool) -> None:
        if not closing:
            self.drains += 1
        super()._drain(closing=closing)


def test_an_idle_flusher_makes_no_periodic_wakes() -> None:
    writer = _FakeWriter()
    sink = _CountingSink(writer, label="idle-event-test")
    try:
        time.sleep(0.30)
        # A polling flusher woke ~6 times in this window; an event-driven one
        # waits for a record and does not drain at all.
        assert sink.drains == 0
    finally:
        sink.stop()
    assert writer.written == []


def test_an_enqueue_wakes_the_flusher_and_drains_in_order() -> None:
    writer = _FakeWriter()
    sink = _CountingSink(writer, label="enqueue-event-test")
    try:
        sink.write("first\n")
        deadline = time.monotonic() + 1.0
        while not writer.written and time.monotonic() < deadline:
            time.sleep(0.005)
        assert writer.written == ["first\n"]
        assert sink.drains >= 1

        sink.write("second\n")
        sink.write("third\n")
        assert sink.wait_until_drained(time.monotonic() + 2.0)
        assert writer.written == ["first\n", "second\n", "third\n"]
    finally:
        sink.stop()


def test_the_flusher_keeps_the_50ms_max_latency_latch_while_buffered() -> None:
    writer = _FakeWriter()
    sink = _CountingSink(writer, label="latch-test")
    try:
        assert sink._flush_wait_timeout(True) == _LOG_SINK_FLUSH_SECONDS
        assert sink._flush_wait_timeout(False) is None
    finally:
        sink.stop()
