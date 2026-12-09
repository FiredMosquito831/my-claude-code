"""The loop-hold watchdog, and the record count on the freeze line (PR B0).

``LOOP FREEZE`` says how long the loop was held; 802 of the 823 holds in the
2026-12 corpus could name no holder at all. Two instruments close that gap:

* :class:`~runtime.loop_heartbeat.LoopHoldWatchdog` -- a daemon thread that
  dumps every thread's stack with stdlib ``faulthandler`` into
  ``logs/loop-holds.log`` once per hold, so the next episode names its call
  rather than its duration;
* the ``records=`` field on the freeze line -- how many records were written
  to ``server.log`` while the loop was held, which separates a hard block (0)
  from a synchronous Python walk (hundreds) after the fact
  (INVESTIGATION-LOOP-BLOCKERS §6.4).

Every test drives the record's state directly. The beat's own clock is not
slept on: a stale beat is the stored monotonic stamp moved into the past, which
is exactly what a held loop leaves behind.
"""

import asyncio
import json
import threading
import time
from typing import Any

import pytest

from my_claude_code.config.logging_config import (
    _ServerLogSink,
    records_emitted,
    reset_records_emitted,
)
from my_claude_code.core import request_tasks
from my_claude_code.core.loop_health import LoopHealth, loop_health
from my_claude_code.runtime import loop_heartbeat as heartbeat_module
from my_claude_code.runtime.loop_heartbeat import (
    LOOP_HOLDS_LOG_FILENAME,
    LoopHeartbeat,
    LoopHoldWatchdog,
    loop_holds_log_path,
)


@pytest.fixture(autouse=True)
def _fresh_records_and_health():
    record = loop_health()
    record.reset()
    reset_records_emitted()
    yield
    record.reset()
    reset_records_emitted()


@pytest.fixture
def hold_log(tmp_path, monkeypatch):
    """Point the dump beside a scratch ``server.log``; return the dump path."""

    server_log = tmp_path / "logs" / "server.log"
    monkeypatch.setattr(heartbeat_module, "server_log_nominal_path", lambda: server_log)
    return server_log.parent / LOOP_HOLDS_LOG_FILENAME


def _record(interval: float = 0.1) -> LoopHealth:
    record = loop_health()
    record.configure(interval_seconds=interval, busy_lag_seconds=0.5)
    return record


def _headers(path) -> list[dict[str, Any]]:
    return [
        json.loads(line[len("LOOP HOLD ") :])
        for line in path.read_text(encoding="utf-8").splitlines()
        # The footer also begins ``LOOP HOLD``; only the header is JSON.
        if line.startswith("LOOP HOLD {")
    ]


def _hold_a_thread(stop: threading.Event) -> None:
    """A thread frame with a distinctive name for the dump to name."""

    stop.wait(5.0)


def test_the_dump_goes_beside_the_server_log(hold_log) -> None:
    assert loop_holds_log_path() == hold_log


def test_the_sink_counter_counts_records_written(tmp_path) -> None:
    sink = _ServerLogSink(tmp_path / "server.log", retain_files=0)
    try:
        assert records_emitted() == 0
        sink.write("one\n")
        sink.write("two\n")
        assert records_emitted() == 2
    finally:
        sink.stop()


def test_a_stale_beat_writes_one_block_with_the_stack_and_the_gesture(
    hold_log, monkeypatch
) -> None:
    record = _record()
    stop = threading.Event()
    blocker = threading.Thread(
        target=_hold_a_thread, args=(stop,), name="held", daemon=True
    )
    blocker.start()
    request_tasks.register(
        request_id="req-held-1",
        endpoint="/v1/messages",
        protocol="anthropic",
        stream=True,
        harness=None,
        requested_model="claude-sonnet-4-5",
        progress=lambda: request_tasks.RequestProgress(
            phase=request_tasks.PHASE_AWAITING_FIRST_BYTE,
            attempt_mono=time.monotonic(),
        ),
    )
    # The counter at the beat a hold begins from, then the records the hold
    # emitted -- two readings is all the watchdog asks of it.
    readings = iter([7, 10])
    monkeypatch.setattr(heartbeat_module, "records_emitted", lambda: next(readings))
    watchdog = LoopHoldWatchdog(threshold_seconds=0.5, poll_seconds=10.0)
    record.beat(0.0)
    record._last_beat -= 3.0
    try:
        with record.working("publishing the model catalogue (a settings change)"):
            watchdog._sample()  # sighting of the beat that then stops moving
            watchdog._sample()  # the hold
    finally:
        stop.set()
        blocker.join(timeout=2.0)
        request_tasks.reset()

    assert watchdog.dumps_written == 1
    text = hold_log.read_text(encoding="utf-8")
    headers = _headers(hold_log)
    assert len(headers) == 1
    header = headers[0]
    assert header["pid"] > 0
    assert header["time"]
    assert header["hold_s"] >= 2.0
    assert header["gesture"] == "publishing the model catalogue (a settings change)"
    assert header["records"] == 3
    assert header["in_flight_total"] == 1
    assert header["in_flight"] == [{"id": "req-held-1", "phase": "attempt"}]
    assert "in _hold_a_thread" in text, "the dump must carry the blocked thread's stack"
    assert text.rstrip().endswith("LOOP HOLD END")


def test_no_block_is_written_while_the_loop_keeps_beating(hold_log) -> None:
    record = _record()
    watchdog = LoopHoldWatchdog(threshold_seconds=0.5, poll_seconds=10.0)
    record.beat(0.0)
    watchdog._sample()
    record.beat(0.0)
    watchdog._sample()
    assert watchdog.dumps_written == 0
    assert not hold_log.exists()


def test_one_block_per_hold(hold_log) -> None:
    record = _record()
    watchdog = LoopHoldWatchdog(threshold_seconds=0.5, poll_seconds=10.0)
    record.beat(0.0)
    record._last_beat -= 3.0
    watchdog._sample()
    watchdog._sample()
    watchdog._sample()
    watchdog._sample()
    assert watchdog.dumps_written == 1
    assert len(_headers(hold_log)) == 1


def test_the_dump_file_rotates_and_keeps_three_generations(hold_log) -> None:
    record = _record()
    watchdog = LoopHoldWatchdog(
        threshold_seconds=0.5,
        poll_seconds=10.0,
        max_bytes=1,
        retain_files=3,
    )
    record.beat(0.0)
    for _ in range(6):
        record._last_beat -= 3.0
        watchdog._sample()  # first sighting of the rewound stamp
        watchdog._sample()  # the block
        record.beat(0.0)  # the loop recovers; the next stamp is a new hold
    assert watchdog.dumps_written == 6
    rotated = sorted(hold_log.parent.glob("loop-holds.*.log"))
    assert len(rotated) == 3, "the dump keeps three rotated generations"
    assert hold_log.exists(), "the active dump file survives its own rotation"


def test_the_watchdog_survives_a_failing_write(monkeypatch) -> None:
    record = _record(interval=0.01)
    record.beat(0.0)
    attempts: list[int] = []

    def explode(_watchdog: LoopHoldWatchdog, **_fields: object) -> None:
        attempts.append(1)
        raise RuntimeError("injected dump failure")

    monkeypatch.setattr(LoopHoldWatchdog, "_write_block", explode)
    watchdog = LoopHoldWatchdog(threshold_seconds=0.0, poll_seconds=0.01)
    record._last_beat -= 1.0

    def wait_for_attempt(count: int) -> bool:
        deadline = time.monotonic() + 5.0
        while len(attempts) < count and time.monotonic() < deadline:
            time.sleep(0.01)
        return len(attempts) >= count

    watchdog.start()
    try:
        assert wait_for_attempt(1), "the watchdog never sampled"
        # The thread caught the failure and is still there for the next hold.
        assert watchdog.thread is not None and watchdog.thread.is_alive()
        record.beat(0.0)
        record._last_beat -= 1.0
        assert wait_for_attempt(2), "a failed write stopped the sampler"
    finally:
        watchdog.stop()


def test_the_heartbeat_starts_and_stops_the_hold_watchdog() -> None:
    """The watchdog is started wherever the beat is -- and leaves with it.

    The instrument must exist from the moment anything is measuring the loop:
    a watchdog started anywhere else would miss the holds that begin before it.
    """

    async def drive() -> None:
        heartbeat = LoopHeartbeat(interval_seconds=0.01)
        heartbeat.start()
        try:
            watchdog = heartbeat.hold_watchdog
            assert watchdog is not None
            assert watchdog.thread is not None
            assert watchdog.thread.is_alive()
        finally:
            await heartbeat.close()
        assert heartbeat.hold_watchdog is None

    asyncio.run(drive())


def test_the_freeze_line_carries_records_since_the_previous_beat(
    monkeypatch,
) -> None:
    lines: list[tuple[str, tuple[object, ...]]] = []

    class _Capture:
        def info(self, message: str, *args: object) -> None:
            lines.append((message, args))

        def debug(self, message: str, *args: object) -> None:
            pass

    monkeypatch.setattr(heartbeat_module, "logger", _Capture())
    # Every reading of the counter moves it by five, so the delta the freeze
    # line carries is exactly five whatever the hold's real length.
    readings = {"count": 0}

    def advance() -> int:
        readings["count"] += 5
        return readings["count"]

    monkeypatch.setattr(heartbeat_module, "records_emitted", advance)
    # This test is about the line, not the dump: a watchdog sampling the same
    # counter between beats would move the delta under test.
    monkeypatch.setattr(LoopHoldWatchdog, "start", lambda _watchdog: None)
    # A hold short enough for a unit test, with the freeze threshold lowered to
    # match: the line's shape is what is under test, not 2.0 s of wall clock.
    monkeypatch.setattr(
        "my_claude_code.core.loop_health.FREEZE_LOG_THRESHOLD_SECONDS", 0.02
    )

    async def drive() -> None:
        record = loop_health()
        record.reset()
        record.configure(interval_seconds=0.01, busy_lag_seconds=0.01)
        heartbeat = LoopHeartbeat(interval_seconds=0.01)
        heartbeat.start()
        try:
            await asyncio.sleep(0.1)
            time.sleep(0.2)  # the hold: the beat task cannot run
            await asyncio.sleep(0.15)
        finally:
            await heartbeat.close()

    asyncio.run(drive())

    freeze_lines = [args for message, args in lines if "LOOP FREEZE" in message]
    assert freeze_lines, "no freeze line was logged"
    message, args = next(
        (message, args) for message, args in lines if "LOOP FREEZE" in message
    )
    assert message.endswith("; records={}.")
    assert args[-1] == 5, f"records= carried {args[-1]!r}, not the counter delta"
    assert "held for" in message
