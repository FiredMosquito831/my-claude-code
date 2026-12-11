"""The file sinks must never block the thread that emits (PR B1e, 8.86.13).

INVESTIGATION-RACES-AND-LOCKS R1 is the only *unbounded* loop-side wait in the
server: both file sinks were installed with ``enqueue=True``, which gives
loguru a ``multiprocessing.SimpleQueue`` -- an OS pipe of a few kilobytes --
and holds the handler lock across the blocking ``queue.put`` while our writer
``flush()``ed on every record. A sink thread stalled by a virus scan, a held
file or a slow disk filled the pipe after ~4 records (3.6 KB measured), and the
next ``logger.info`` anywhere in the process -- the event loop included --
waited for the disk.

The replacement is one design for both sinks: loguru is installed with
``enqueue=False`` and writes to a :class:`_BufferedLogSink` that appends the
formatted record to a bounded in-memory deque and returns. A dedicated flusher
thread per sink performs the write, the per-record flush, the 50 MB rotation
with the held-file fallback and the prune, through the same
:class:`_ServerLogSink` as before -- so the file's bytes are unchanged.

What these tests hold:

* the R1 probe: with the flusher blocked inside a write, emitting a burst takes
  bounded time per record, the buffer caps, the drops are counted, and the
  flusher writes one summary line after the release;
* byte equality on the normal path: the old sink and the new one, fed the same
  records through the same loguru formatter, produce identical files;
* the same rotation boundary and names;
* the raw sink's bytes through the buffer;
* the counter semantics, the health payload, and that a sink never raises.
"""

import json
import threading
import time
from pathlib import Path

import pytest
from loguru import logger

from my_claude_code.config import logging_config
from my_claude_code.config.logging_config import (
    _BufferedLogSink,
    _RawDiagnosticsSink,
    _serialize_with_context,
    _ServerLogSink,
    configure_logging,
    configure_raw_diagnostics,
    flush_log_sinks,
    log_sink_health,
    records_dropped,
    records_emitted,
    reset_log_sink_health,
    reset_records_emitted,
)


@pytest.fixture(autouse=True)
def _fresh_counters():
    reset_records_emitted()
    reset_log_sink_health()
    yield
    reset_records_emitted()
    reset_log_sink_health()


class _FakeWriter:
    """The smallest physical sink: records what it was asked to write."""

    def __init__(self, *, fail: bool = False) -> None:
        self.path = Path("fake.log")
        self.written: list[str] = []
        self.fail = fail

    @property
    def active_path(self) -> Path:
        return self.path

    def write(self, message: object) -> None:
        if self.fail:
            raise OSError("the disk is on fire")
        self.written.append(str(message))

    def stop(self) -> None:
        pass


def _corpus() -> list[tuple[str, str, tuple[str, ...]]]:
    """A spread of levels, braces and format arguments, in a fixed order."""

    return [
        ("INFO", "the first record", ()),
        ("WARNING", "a warning with braces {in it}", ()),
        ("DEBUG", "a debug line", ()),
        ("ERROR", "an error: {} did not answer", ("upstream",)),
        ("INFO", "the last record", ()),
    ]


# --------------------------------------------------------------- byte equality


def test_a_normal_flusher_writes_the_same_bytes_as_the_direct_sink(
    tmp_path,
) -> None:
    """Old and new sink, same records, same formatter: identical files.

    Old = ``_ServerLogSink.write`` called on the emitting thread, exactly as
    every record was written before this change. New = the buffered sink and
    its flusher. Both are loguru handlers in the same process, so both format
    the *same* record object (same ``time``, same message, same order).
    """

    old_path = tmp_path / "old.log"
    new_path = tmp_path / "new.log"
    old_sink = _ServerLogSink(old_path, retain_files=0, count_records=False)
    new_sink = _BufferedLogSink(
        _ServerLogSink(new_path, retain_files=0, count_records=False),
        label="test-equality",
    )
    old_id = logger.add(
        old_sink, level="DEBUG", format=_serialize_with_context, enqueue=False
    )
    new_id = logger.add(
        new_sink, level="DEBUG", format=_serialize_with_context, enqueue=False
    )
    try:
        for level, message, args in _corpus():
            logger.log(level, message, *args)
        logger.complete()
        # The old sink writes on the emitting thread; the new one is not the
        # process sink, so this barrier is the sink's own.
        assert new_sink.wait_until_drained(time.monotonic() + 5.0)
        old_bytes = old_path.read_bytes()
        new_bytes = new_path.read_bytes()
    finally:
        logger.remove(old_id)
        logger.remove(new_id)

    assert old_bytes == new_bytes
    assert len(old_bytes.splitlines()) == len(_corpus())
    assert records_dropped() == 0
    assert records_emitted() == len(_corpus())
    # Every line is the JSON shape the formatter writes, in order -- pinned,
    # so a change to the format itself (a dropped field, an added suffix, a
    # different newline) fails here even though both sinks would change alike.
    parsed = [json.loads(line) for line in new_bytes.splitlines()]
    for raw_line, record in zip(new_bytes.splitlines(), parsed, strict=True):
        assert list(record) == [
            "time",
            "level",
            "message",
            "module",
            "function",
            "line",
        ]
        assert raw_line == json.dumps(record, default=str).encode("utf-8")
    assert [record["message"] for record in parsed] == [
        "the first record",
        "a warning with braces {in it}",
        "a debug line",
        "an error: upstream did not answer",
        "the last record",
    ]
    assert [record["level"] for record in parsed] == [
        "INFO",
        "WARNING",
        "DEBUG",
        "ERROR",
        "INFO",
    ]


def test_the_rotation_boundary_and_names_are_unchanged(tmp_path, monkeypatch) -> None:
    """Crossing the size cap rotates exactly as before, with the same names."""

    monkeypatch.setattr(logging_config, "_MAX_LOG_BYTES", 200)
    old_path = tmp_path / "old" / "server.log"
    new_path = tmp_path / "new" / "server.log"
    old_path.parent.mkdir()
    new_path.parent.mkdir()
    old_sink = _ServerLogSink(old_path, retain_files=0, count_records=False)
    new_sink = _BufferedLogSink(
        _ServerLogSink(new_path, retain_files=0, count_records=False),
        label="test-rotation",
    )
    old_id = logger.add(old_sink, level="DEBUG", format=_serialize_with_context)
    new_id = logger.add(new_sink, level="DEBUG", format=_serialize_with_context)
    try:
        for index in range(12):
            logger.info("line {} {}", index, "x" * 30)
        logger.complete()
        assert new_sink.wait_until_drained(time.monotonic() + 5.0)
    finally:
        logger.remove(old_id)
        logger.remove(new_id)

    def contents(directory: Path) -> list[bytes]:
        return sorted(path.read_bytes() for path in directory.glob("server.*.log"))

    old_rotated = contents(old_path.parent)
    new_rotated = contents(new_path.parent)
    assert old_rotated, "the corpus must cross the cap"
    assert old_rotated == new_rotated
    assert old_path.read_bytes() == new_path.read_bytes()
    for path in new_path.parent.glob("server.*.log"):
        assert path.name.startswith("server.")
        assert path.name.endswith(".log")


# ------------------------------------------------------- the R1 probe: blocking


def test_a_blocked_flusher_never_holds_the_emitter(tmp_path, monkeypatch) -> None:
    """The measured R1 probe, against the real handler.

    The flusher is blocked inside its first write; a 500-record burst is then
    emitted. With ``enqueue=True`` the producer blocked after ~4 records; here
    no record may wait on the disk, the buffer caps, every eviction is counted,
    and the release leaves the newest lines plus one summary line.
    """

    capacity = 16
    monkeypatch.setattr(logging_config, "_LOG_SINK_BUFFER_RECORDS", capacity)
    configure_logging(tmp_path / "server.log", force=True)
    sink = logging_config._active_sink
    assert isinstance(sink, _BufferedLogSink)

    entered = threading.Event()
    release = threading.Event()
    original_write = sink._writer.write

    def blocked_write(message: object) -> None:
        entered.set()
        release.wait(30.0)
        original_write(message)

    monkeypatch.setattr(sink._writer, "write", blocked_write)

    total = 500
    times: list[float] = []

    def emit() -> None:
        for index in range(total):
            started = time.perf_counter()
            logger.info("probe record {:04d}", index)
            times.append(time.perf_counter() - started)

    emitter = threading.Thread(target=emit, name="b1e-emitter")
    emitter.start()
    # The first record reaches the flusher and blocks there; everything after
    # it is the burst the old design would have stalled on.
    assert entered.wait(10.0)
    emitter.join(timeout=10.0)
    assert not emitter.is_alive(), "the emitter waited for the blocked flusher"

    # Bounded per record, no matter that the disk is blocked: the slowest call
    # is a deque append and a counter, not a write.
    assert max(times) < 0.1, max(times)
    assert records_emitted() == total
    assert records_dropped() > 0

    release.set()
    assert flush_log_sinks(timeout=10.0)

    text = (tmp_path / "server.log").read_text(encoding="utf-8")
    messages = [
        json.loads(line)["message"] for line in text.splitlines() if line.strip()
    ]
    summaries = [line for line in messages if line.endswith("log records dropped")]
    assert len(summaries) == 1, summaries
    dropped = records_dropped()
    assert summaries[0] == f"{dropped} log records dropped"
    # The accounting is exact at rest: what was accepted is what was written
    # plus what was dropped.
    written = [line for line in messages if line.startswith("probe record ")]
    assert records_emitted() == len(written) + dropped
    # The newest survive: the last line emitted is on disk, the first is not.
    assert "probe record 0499" in text
    assert "probe record 0000" not in text


def test_the_emitter_is_not_blocked_by_a_slow_flusher_without_drops(
    tmp_path, monkeypatch
) -> None:
    """A flusher that is merely slow must not slow the emitter either."""

    monkeypatch.setattr(logging_config, "_LOG_SINK_BUFFER_RECORDS", 1024)
    configure_logging(tmp_path / "server.log", force=True)
    sink = logging_config._active_sink
    assert isinstance(sink, _BufferedLogSink)
    original_write = sink._writer.write

    def slow_write(message: object) -> None:
        time.sleep(0.01)
        original_write(message)

    monkeypatch.setattr(sink._writer, "write", slow_write)
    started = time.perf_counter()
    for index in range(200):
        logger.info("slow flusher record {:03d}", index)
    elapsed = time.perf_counter() - started
    # 200 records through a 10 ms-per-record writer would take ~2 s on the
    # emitter if it waited; the buffer makes it a few milliseconds.
    assert elapsed < 0.5, elapsed
    assert flush_log_sinks(timeout=10.0)
    assert records_dropped() == 0
    assert records_emitted() == 200


# ---------------------------------------------------------------- the raw sink


def test_the_raw_sink_writes_the_same_bytes_through_the_buffer(
    tmp_path,
) -> None:
    """The raw-diagnostics file's bytes do not depend on the buffer."""

    logs = tmp_path / "logs"
    configure_logging(logs / "server.log", force=True)
    raw_path = logs / logging_config.RAW_DIAGNOSTICS_LOG_FILENAME
    assert configure_raw_diagnostics(raw_path, sse=True, retain_files=10)

    direct_path = tmp_path / "direct-raw.log"
    direct = _RawDiagnosticsSink(direct_path, retain_files=0)
    direct_id = logger.add(
        direct,
        level="DEBUG",
        format=logging_config._raw_record_format,
        filter=logging_config._is_raw_record,
    )
    try:
        with logger.contextualize(request_id="req-b1e"):
            logger.debug("SSE_EVENT: content_block_delta - {}", 'data: {"x": 1}')
        logger.complete()
        assert flush_log_sinks()
    finally:
        logger.remove(direct_id)

    assert raw_path.read_bytes() == direct_path.read_bytes()
    line = raw_path.read_text(encoding="utf-8")
    assert line.startswith("RAW_SSE req-b1e ")
    assert "\n" not in line.rstrip("\n")


# ----------------------------------------------------------------- the barriers


def test_logger_complete_still_drains_the_file_sink(tmp_path) -> None:
    """``logger.complete()`` remains a durability barrier.

    Six ``cli/commands.py`` call sites (the update hand-off, the hard-exit
    notice, two refusals) log and then replace the process image or exit; with
    ``enqueue=True`` ``complete()`` guaranteed the record had reached the file.
    The barrier is re-attached in ``logging_config`` for the buffered sink.
    """

    log_path = tmp_path / "server.log"
    configure_logging(log_path, force=True)
    logger.info("the line before an exec")
    logger.complete()
    assert "the line before an exec" in log_path.read_text(encoding="utf-8")


def test_stop_drains_what_it_can_then_the_flusher_is_gone(tmp_path) -> None:
    writer = _ServerLogSink(tmp_path / "server.log", count_records=False)
    sink = _BufferedLogSink(writer, label="test-stop")
    try:
        for index in range(3):
            sink.write(f"stop record {index}\n")
    finally:
        sink.stop()

    text = (tmp_path / "server.log").read_text(encoding="utf-8")
    assert text.splitlines() == [f"stop record {index}" for index in range(3)]
    assert not any(
        thread.name == "mcc-log-flusher-test-stop" for thread in threading.enumerate()
    )


# ------------------------------------------------------------- never raises


def test_a_write_that_fails_is_counted_and_never_escapes() -> None:
    sink = _BufferedLogSink(_FakeWriter(fail=True), label="test-failure")
    try:
        sink.write("this will not reach a disk\n")
        time.sleep(0.15)  # let the flusher try it
    finally:
        sink.stop()

    assert records_dropped() >= 1
    health = log_sink_health()
    assert health["records_dropped"] == records_dropped()
    assert isinstance(health["last_drop_at"], float)
    assert "write failed" in str(health["last_drop_reason"])


def test_a_sink_whose_write_raises_does_not_raise() -> None:
    sink = _BufferedLogSink(_FakeWriter(fail=True), label="test-no-raise")
    try:
        for _ in range(5):
            sink.write("boom\n")  # must not raise
    finally:
        sink.stop()


def test_the_buffer_keeps_the_newest_record_even_when_it_alone_is_too_big() -> None:
    writer = _FakeWriter()
    sink = _BufferedLogSink(writer, label="test-big", max_records=2, max_chars=10)
    try:
        sink.write("a" * 100 + "\n")
        sink.write("b\n")
        sink.write("c\n")
    finally:
        sink.stop()
    assert writer.written[:2] == ["b\n", "c\n"]
    # The third write is the drop summary the episode earned.
    assert len(writer.written) == 3
    assert "log records dropped" in writer.written[2]
    assert records_dropped() >= 1


# --------------------------------------------------------------- health payload


def test_the_health_payload_is_empty_until_something_is_dropped() -> None:
    assert log_sink_health() == {
        "records_dropped": 0,
        "last_drop_at": None,
        "last_drop_reason": None,
    }
