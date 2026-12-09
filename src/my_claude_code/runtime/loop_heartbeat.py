"""The beat that keeps ``/health`` honest, and the answer it keeps ready.

Two small things that belong together:

* :class:`LoopHeartbeat` -- one task that sleeps
  ``HEALTH_HEARTBEAT_INTERVAL_MS`` and tells :func:`core.loop_health.loop_health`
  how much later than that it woke. That is the whole loop-lag monitor.
* :func:`cached_health_answer` -- the ``/health`` document, rendered once and
  re-rendered by the same task, so answering a probe is two ``send`` calls and
  no work at all. The document is a constant today; keeping it *cached* rather
  than *built per request* is what makes the answer independent of everything
  the route layer would otherwise do to produce it (dependency resolution, the
  middleware stack, a router match).

Since 8.86.1 the beat starts a third thing, :class:`LoopHoldWatchdog` -- a
daemon thread that witnesses a held loop from outside it. The beat can say
*how long* the loop was held and (when a gesture named itself) *which gesture*;
it cannot say *where the thread was*. 802 of the 823 holds in the 2026-12
corpus were anonymous (INVESTIGATION-LOOP-BLOCKERS §6.2), so the next episode
needs a stack, not another duration. The watchdog takes
``faulthandler.dump_traceback(all_threads=True)`` -- stdlib, signal-safe,
cannot deadlock the loop -- into ``logs/loop-holds.log`` once per hold, and
never through loguru, which is one of the things that might be stuck.

Why this is not a second thread with a second socket: the listening socket has
exactly one owner (``cli/commands.py::_bind_listening_socket``), and a second
event loop accepting from a duplicate of it would take an arbitrary half of
*every* request -- including the ones it cannot serve. The measured answer to
"how does ``/health`` stay fast" is therefore: cost it nothing here, and stop
the long gestures holding the loop in the first place (7.27.0's other half).
"""

import asyncio
import faulthandler
import json
import os
import threading
import time
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger

from my_claude_code.config.logging_config import (
    records_emitted,
    server_log_nominal_path,
)
from my_claude_code.config.paths import LOGS_DIRNAME, config_dir_path
from my_claude_code.core import request_tasks
from my_claude_code.core.loop_health import (
    BUSY_MARKER_HEADER,
    BUSY_MARKER_VALUE,
    FREEZE_LOG_THRESHOLD_SECONDS,
    loop_health,
)
from my_claude_code.core.server_pid import server_pid_header

#: The body every healthy ``/health`` has returned since the route existed, and
#: still returns byte for byte. Nothing is removed from it, ever; a busy answer
#: only adds keys beside these.
HEALTHY_FIELDS: dict[str, object] = {"status": "healthy"}

#: The file a hold's stack dump lands in, beside ``server.log`` in the same
#: directory. Created only by a hold: a server that never froze never has one.
LOOP_HOLDS_LOG_FILENAME = "loop-holds.log"

#: How often the watchdog looks at the beat, in seconds. Four looks a second is
#: enough to write the dump while the hold is still happening (the point is the
#: stack at that instant, not a post-mortem), and costs four lock reads.
LOOP_HOLD_POLL_SECONDS = 0.25

#: The dump file rotates at 4 MiB and keeps three generations, the shape
#: ``logs/stuck-requests.jsonl`` already uses. A block is a header plus every
#: thread's stack -- a few hundred KiB at most -- so a 4 MiB file holds many
#: holds before it rolls.
LOOP_HOLD_LOG_MAX_BYTES = 4 * 1024 * 1024
LOOP_HOLD_LOG_RETAIN_FILES = 3

#: How many in-flight requests a block names before it says how many more there
#: were. The count is always complete; only the list is cut.
LOOP_HOLD_IN_FLIGHT_NAMED = 8

#: The same "more files than this is a wrong directory, not a retention
#: problem" guard ``config/logging_config.py`` and ``runtime/stall_watchdog.py``
#: already apply.
_MAX_ROTATED_FILES = 100_000

#: ``os.open`` needs this on Windows to write the raw bytes ``faulthandler``
#: does; POSIX has no such flag.
_O_BINARY = getattr(os, "O_BINARY", 0)


def _write_all(descriptor: int, data: bytes) -> None:
    """Write every byte to a descriptor; ``os.write`` may write fewer."""

    while data:
        written = os.write(descriptor, data)
        if written <= 0:
            raise OSError("the loop-hold log accepted no bytes")
        data = data[written:]


_JSON_CONTENT_TYPE = b"application/json"

_CACHED: tuple[bytes, list[tuple[bytes, bytes]]] | None = None


def loop_holds_log_path() -> Path:
    """Where a hold's dump goes: the logs directory ``server.log`` lives in.

    Resolved per call, through the same two helpers the logging configuration
    and the stuck-request watchdog use -- ``server_log_nominal_path()`` (the
    path ``configure_logging`` adopted, so a redirected config dir is honoured)
    with ``config/paths.config_dir_path() / logs`` as the pre-configuration
    fallback.
    """

    nominal = server_log_nominal_path()
    if nominal is not None:
        return nominal.parent / LOOP_HOLDS_LOG_FILENAME
    return config_dir_path() / LOGS_DIRNAME / LOOP_HOLDS_LOG_FILENAME


def _render(
    fields: dict[str, object], *, busy: bool
) -> tuple[bytes, list[tuple[bytes, bytes]]]:
    body = json.dumps(fields, separators=(",", ":")).encode("utf-8")
    headers = [
        (b"content-type", _JSON_CONTENT_TYPE),
        (b"content-length", str(len(body)).encode("ascii")),
        # Who answered (7.70.0). Beside the body, never in it: the healthy
        # body stays ``{"status":"healthy"}`` byte for byte.
        server_pid_header(),
    ]
    if busy:
        headers.append(
            (
                BUSY_MARKER_HEADER.encode("ascii"),
                BUSY_MARKER_VALUE.encode("ascii"),
            )
        )
    return body, headers


def refresh_health_answer() -> None:
    """Re-render the ready answer. Called by the beat, cheap enough to be free."""

    global _CACHED
    _CACHED = _render(dict(HEALTHY_FIELDS), busy=False)


def reset_health_answer() -> None:
    """Drop the cache so the next read rebuilds it. Tests, and a restart."""

    global _CACHED
    _CACHED = None


def cached_health_answer() -> tuple[bytes, list[tuple[bytes, bytes]]]:
    """The answer to send when the loop is keeping up.

    Rebuilt on demand if the beat has not run yet, so a probe that arrives in
    the first hundred milliseconds of a process is answered from the same path
    as every later one rather than from a second one nobody tested.
    """

    cached = _CACHED
    if cached is None:
        refresh_health_answer()
        cached = _CACHED
    assert cached is not None
    return cached


def busy_health_answer() -> tuple[bytes, list[tuple[bytes, bytes]]]:
    """The answer to send when the loop is late: the same 200, plus why."""

    snapshot = loop_health().snapshot()
    fields = dict(HEALTHY_FIELDS)
    fields.update(snapshot.as_body_fields())
    return _render(fields, busy=True)


class LoopHoldWatchdog:
    """A daemon thread that writes down where the loop was, while it is held.

    The heartbeat measures a *task*: ``LOOP FREEZE`` means the beat task did not
    run for N seconds. That is all it can say -- two very different things
    produce it (a hard block in a syscall, and a synchronous Python walk that
    logs as it goes), and neither names its holder. This thread is the outside
    witness RC.5 specifies: stdlib ``faulthandler``, all threads, into a file of
    its own, as soon as the beat is more than
    :data:`~core.loop_health.FREEZE_LOG_THRESHOLD_SECONDS` old.

    Three rules it will not break:

    * **It never writes through loguru.** The sink is one of the things that
      can be the hang (a stalled disk blocks every logging thread), so a dump
      that needed the logging pipeline would arrive after the evidence had
      rotted -- or never.
    * **It never raises into the application.** Every sample is guarded; a
      diagnostic that can take the server down is worse than no diagnostic.
    * **It never changes what it observes.** It reads the last-beat age and the
      current gesture through the read-only accessors on ``LoopHealth``; it does
      not call ``snapshot()``, because that would open and close busy windows
      and so change the LOOP FREEZE lines it exists to explain.

    One block per hold, keyed by the beat stamp that stopped moving: the
    watchdog notes the record counter at each new beat, so a block can say how
    many records the hold emitted (0 records is a hard block; hundreds is a
    synchronous walk, INVESTIGATION-LOOP-BLOCKERS §6.4).
    """

    def __init__(
        self,
        *,
        threshold_seconds: float = FREEZE_LOG_THRESHOLD_SECONDS,
        poll_seconds: float = LOOP_HOLD_POLL_SECONDS,
        max_bytes: int = LOOP_HOLD_LOG_MAX_BYTES,
        retain_files: int = LOOP_HOLD_LOG_RETAIN_FILES,
    ) -> None:
        self._threshold = max(0.0, float(threshold_seconds))
        self._poll = max(0.01, float(poll_seconds))
        self._max_bytes = max(0, int(max_bytes))
        self._retain_files = max(0, int(retain_files))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        #: Blocks written by this process. Read by tests and by a future readout.
        self.dumps_written = 0
        #: Why the last block could not be written, if one could not. Never a
        #: reason to log: the log is what might be stuck.
        self.last_error: str | None = None
        self._beat_seen: float | None = None
        self._records_at_beat: int | None = None
        self._dumped_for_beat: float | None = None

    @property
    def thread(self) -> threading.Thread | None:
        return self._thread

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="mcc-loop-hold-watchdog", daemon=True
        )
        self._thread.start()

    def stop(self, *, timeout: float = 1.0) -> None:
        """Ask the thread to leave and wait a bounded moment for it.

        The wait is short on purpose: this is called from ``close`` on the
        event loop, and a dump that is stuck on a saturated disk must not hold
        the shutdown for longer than the sleep it would have woken from.
        """

        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(0.0, timeout))

    def _run(self) -> None:
        while not self._stop.wait(self._poll):
            try:
                self._sample()
            except BaseException:
                # Deliberately BaseException: nothing this thread does may
                # reach the application's exception machinery, and the test
                # guard's own violation exception is a BaseException. The next
                # sample tries again; a dump is evidence, never a control path.
                continue

    def _sample(self) -> None:
        record = loop_health()
        beat = record.last_beat_monotonic()
        if beat is None:
            # Nothing is beating (not armed, or not started): a record nobody
            # is measuring must never be read as a hold.
            return
        if beat != self._beat_seen:
            # The loop woke. This is where the next hold's record count starts
            # from, and a hold that ends here needs no dump even if the new beat
            # was itself late.
            self._beat_seen = beat
            self._records_at_beat = records_emitted()
            self._dumped_for_beat = None
            return
        age = record.last_beat_age_seconds()
        if age is None or age <= self._threshold:
            return
        if self._dumped_for_beat == beat:
            return
        self._dumped_for_beat = beat
        emitted = 0
        if self._records_at_beat is not None:
            emitted = max(0, records_emitted() - self._records_at_beat)
        self._write_block(
            beat_age_seconds=age, records=emitted, gesture=record.current_gesture()
        )

    def _write_block(
        self, *, beat_age_seconds: float, records: int, gesture: str
    ) -> None:
        interval = loop_health().interval_seconds
        payload: dict[str, object] = {
            "time": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "pid": os.getpid(),
            # How old the last beat is, and the same number expressed the way
            # the LOOP FREEZE line expresses a hold (the beat that was due one
            # interval after the last one).
            "beat_age_s": round(beat_age_seconds, 3),
            "hold_s": round(max(0.0, beat_age_seconds - interval), 3),
            "gesture": gesture or None,
            "records": records,
        }
        payload.update(self._in_flight())
        header = (
            "LOOP HOLD " + json.dumps(payload, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        path = loop_holds_log_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._rotate_if_large(path)
            # A file descriptor, not a file object: ``faulthandler`` writes
            # straight to the descriptor and never through Python's buffering,
            # so the header, the raw stacks and the footer land in order with
            # no buffer to desync between them.
            descriptor = os.open(
                path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | _O_BINARY
            )
            try:
                _write_all(descriptor, header)
                faulthandler.dump_traceback(file=descriptor, all_threads=True)
                _write_all(descriptor, b"LOOP HOLD END\n")
            finally:
                os.close(descriptor)
        except (OSError, ValueError, RuntimeError) as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return
        self.last_error = None
        self.dumps_written += 1

    def _in_flight(self) -> dict[str, object]:
        """The in-flight requests, from the registry the capture already fills.

        No new plumbing: ``core/request_tasks`` is the registry the stuck-request
        watchdog and the In-flight view read, its reader takes a thread lock,
        and each entry's phase is a stamp the capture itself took. When the
        operator switched both readers off the registry is empty by design and
        the block says so rather than claiming nothing was in flight.
        """

        if not request_tasks.enabled():
            return {"in_flight_available": False}
        entries = request_tasks.snapshot()
        named: list[dict[str, object]] = []
        for entry in entries[:LOOP_HOLD_IN_FLIGHT_NAMED]:
            progress = entry.read_progress()
            phase, _since = request_tasks.inflight_phase(entry, progress)
            named.append({"id": entry.request_id, "phase": phase})
        return {
            "in_flight_available": True,
            "in_flight_total": len(entries),
            "in_flight": named,
        }

    def _rotate_if_large(self, path: Path) -> None:
        if self._max_bytes <= 0:
            return
        try:
            if not path.is_file() or path.stat().st_size < self._max_bytes:
                return
        except OSError:
            return
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
        target = path.with_name(f"{path.stem}.{stamp}{path.suffix}")
        counter = 1
        while target.exists():
            target = path.with_name(f"{path.stem}.{stamp}-{counter}{path.suffix}")
            counter += 1
        try:
            os.replace(path, target)
        except OSError:
            return
        self._sweep(path)

    def _sweep(self, path: Path) -> None:
        if self._retain_files <= 0:
            return
        try:
            rotated = sorted(
                path.parent.glob(f"{path.stem}.*{path.suffix}"),
                key=lambda candidate: candidate.stat().st_mtime,
            )
        except OSError:
            return
        if len(rotated) >= _MAX_ROTATED_FILES:
            return
        for old in rotated[: max(0, len(rotated) - self._retain_files)]:
            with suppress(OSError):
                old.unlink()


class LoopHeartbeat:
    """One task, one sleep, one subtraction.

    It measures the only thing that matters about an event loop under load: how
    long it took to come back to a task that asked for a hundred milliseconds.
    """

    def __init__(self, *, interval_seconds: float) -> None:
        self._interval = max(0.001, float(interval_seconds))
        self._task: asyncio.Task[None] | None = None
        self._hold_watchdog: LoopHoldWatchdog | None = None

    @property
    def task(self) -> asyncio.Task[None] | None:
        return self._task

    @property
    def hold_watchdog(self) -> LoopHoldWatchdog | None:
        return self._hold_watchdog

    @property
    def interval_seconds(self) -> float:
        return self._interval

    def set_interval(self, interval_seconds: float) -> None:
        """Beat at a new interval from the next beat on.

        The loop reads ``_interval`` afresh for every sleep, so a saved
        ``HEALTH_HEARTBEAT_INTERVAL_MS`` needs no new task: the beat already
        asleep finishes on the old interval and the one after it uses the new
        one. Nothing is cancelled, so the loop-health record is never left
        without a monitor in between.
        """

        self._interval = max(0.001, float(interval_seconds))

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        refresh_health_answer()
        self._task = asyncio.create_task(self._run(), name="mcc-loop-heartbeat")
        # Started with the beat, for the same reason the beat starts before the
        # rest of the server: an instrument that begins late cannot describe
        # what happened before it.
        self._hold_watchdog = LoopHoldWatchdog()
        self._hold_watchdog.start()

    async def close(self) -> None:
        task = self._task
        self._task = None
        watchdog, self._hold_watchdog = self._hold_watchdog, None
        if watchdog is not None:
            watchdog.stop()
        if task is None or task.done():
            return
        task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await task
        # Nothing is measuring any more, so nothing may claim the loop is late.
        loop_health().disarm()

    async def _run(self) -> None:
        record = loop_health()
        previous = time.monotonic()
        previous_records = records_emitted()
        worst = 0.0
        while True:
            try:
                await asyncio.sleep(self._interval)
            except asyncio.CancelledError:
                raise
            now = time.monotonic()
            lag = record.beat(max(0.0, now - previous - self._interval))
            previous = now
            # How many records were written to server.log since the previous
            # beat. While the loop is held nothing here runs, so the delta
            # covers exactly the hold: 0 is the shape of a hard block, hundreds
            # the shape of a synchronous walk (INVESTIGATION-LOOP-BLOCKERS
            # §6.4) -- the one fact that separated the two shapes before was
            # only recoverable by reading the log afterwards.
            records_now = records_emitted()
            records_during = max(0, records_now - previous_records)
            previous_records = records_now
            refresh_health_answer()
            # One line per new record, and never once per beat: this is ten
            # wakes a second for the life of the process, and a log that says
            # "the loop was late" ten times a second is a log nobody reads.
            if lag >= max(1.0, record.busy_lag_seconds * 2.0) and lag > worst * 1.5:
                worst = lag
                logger.debug(
                    "LOOP: the event loop was {:.0f} ms late for a {:.0f} ms "
                    "beat ({}).",
                    lag * 1000.0,
                    self._interval * 1000.0,
                    record.snapshot().busy_reason or "no gesture named itself",
                )
            # Below FREEZE_LOG_THRESHOLD_SECONDS stays DEBUG above; a hold that
            # reached it is worth an INFO line in server.log even when nobody
            # enabled DEBUG (INVESTIGATION-REQUEST-DEADLOCK.md fix F4 /
            # decision 8).
            closed = record.take_closed_freeze()
            if closed is not None:
                worst = 0.0
                logger.info(
                    "LOOP FREEZE: the event loop was held for {:.1f} s, "
                    "starting at {} ({}); records={}.",
                    closed.duration_seconds,
                    closed.started_at,
                    closed.reason,
                    records_during,
                )


__all__ = [
    "HEALTHY_FIELDS",
    "LOOP_HOLDS_LOG_FILENAME",
    "LOOP_HOLD_LOG_MAX_BYTES",
    "LOOP_HOLD_LOG_RETAIN_FILES",
    "LOOP_HOLD_POLL_SECONDS",
    "LoopHeartbeat",
    "LoopHoldWatchdog",
    "busy_health_answer",
    "cached_health_answer",
    "loop_holds_log_path",
    "refresh_health_answer",
    "reset_health_answer",
]
