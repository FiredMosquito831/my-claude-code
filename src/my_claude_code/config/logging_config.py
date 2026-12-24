"""Loguru-based structured logging configuration.

Structured logs are written as JSON lines to a configurable path (default
``logs/server.log``). Stdlib logging is intercepted and funneled to loguru.
Context vars (request_id, node_id, chat_id) from contextualize() are
included at top level for easy grep/filter.

Each start rotates the previous ``server.log`` aside as
``server.<timestamp>.log`` rather than truncating it, and the startup sweep
caps those together with the 50 MB size rotations under
``SERVER_LOG_RETAIN_FILES`` -- which every size rotation applies again while
the server runs. A restart is the commonest thing anyone needs a log to
explain, and until 6.58.1 a restart was what destroyed it.

Since 7.113.4 there is a second, narrow file: ``raw-diagnostics.log`` beside
``server.log``, written only while one of the operator's raw diagnostics
settings is on (``configure_raw_diagnostics`` at the bottom of this module).
It exists because the three things those settings promised to log were written
at DEBUG -- or, for the Responses reader, to stdout -- and so reached no file
at all at the default ``LOG_LEVEL=INFO``.

Since 8.86.13 neither file sink is installed with ``enqueue=True``: a stalled
sink could block every thread that logs -- the event loop included -- after a
few KB of records (INVESTIGATION-RACES-AND-LOCKS R1). Each file sink is a
:class:`_BufferedLogSink`: the emitting thread appends to a bounded buffer and
returns, and a dedicated flusher thread writes, flushes and rotates through the
same :class:`_ServerLogSink` as before. The console/stderr handler is
deliberately unchanged.
"""

import atexit
import contextlib
import json
import logging
import os
import re
import threading
import time
from collections import deque
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger

_configured = False
_current_path: Path | None = None
_current_level = "INFO"
_current_verbose: bool | None = None
_sink_id: int | None = None
_active_sink: _BufferedLogSink | None = None
# Default number of rotated ``server.*.log`` files to keep. ``0`` keeps them
# all. Applied both when the file sink rotates and by the startup sweep below.
_default_retain_files = 10

_THIRD_PARTY_LOGGERS = (
    "httpx",
    "httpcore",
    "httpcore.http11",
    "httpcore.connection",
    "telegram",
    "telegram.ext",
)

# Loguru ``logger.bind()`` key used by structured TRACE payloads; ``core/trace.py``
# uses the identical string constant ``TRACE_PAYLOAD_BINDING``.
_TRACE_PAYLOAD_BINDING = "trace_payload"

# Beyond this many rotated files the sweep is skipped entirely: a directory with
# an enormous number of files is more likely a misconfiguration (wrong glob,
# wrong directory) than a real retention problem, and we refuse to bulk-delete
# on a guess. ``retain_files`` itself is capped well below this by the
# ``server_log_retain_files`` field's own range.
_MAX_ROTATED_FILES = 100_000

#: Records this process has accepted for its server-log sink.
#:
#: A monotonic counter, incremented on whichever thread emitted the record, at
#: the point the sink's bounded buffer accepts it. The loop-hold instrument
#: reads two numbers to say how many records a hold emitted: 686 records inside
#: a 44.2 s hold is a synchronous walk on the loop, while 0 is a hard block
#: (INVESTIGATION-LOOP-BLOCKERS §2, §6.4). Until 8.86.13 the increment happened
#: after the flush on loguru's writer thread; since the sink hands the record to
#: a buffer and returns (INVESTIGATION-RACES-AND-LOCKS R1), it happens where the
#: record is accepted. Same traffic, same number; with no drops it equals the
#: records written. Two sinks (server.log and raw-diagnostics.log) both reach
#: this, so a bare ``+=`` would not be an increment; the lock is held for it.
_records_emitted = 0
_records_lock = threading.Lock()

#: Records this process's file sinks could not keep.
#:
#: A record is dropped when the buffer is full (the oldest goes first -- a
#: freeze's last lines are the interesting ones, so the newest are kept) or
#: when its write fails. ``last_drop_at`` is epoch seconds, the same convention
#: ``core/request_log.py``'s writer counters use, and the admin logging-health
#: payload reports all three.
_records_dropped = 0
_last_drop_at: float | None = None
_last_drop_reason: str | None = None


def records_emitted() -> int:
    """How many records this process has accepted for its server log so far."""

    with _records_lock:
        return _records_emitted


def reset_records_emitted() -> None:
    """Forget the count. Tests, and a second start in one process."""

    global _records_emitted
    with _records_lock:
        _records_emitted = 0


def _note_record_emitted() -> None:
    global _records_emitted
    with _records_lock:
        _records_emitted += 1


def records_dropped() -> int:
    """How many records this process's file sinks had to drop so far."""

    with _records_lock:
        return _records_dropped


def log_sink_health() -> dict[str, object]:
    """The file sinks' drop counters, for the admin logging-health payload.

    Additive read (8.86.13). ``records_dropped`` counts records the bounded
    buffer evicted and records whose write failed; ``last_drop_at`` is epoch
    seconds so the dashboard can stop calling an old, already-recovered drop
    "drops in the last hour", exactly as the request-log chip does.
    """

    with _records_lock:
        return {
            "records_dropped": _records_dropped,
            "last_drop_at": _last_drop_at,
            "last_drop_reason": _last_drop_reason,
        }


def reset_log_sink_health() -> None:
    """Forget the counters. Tests, and a second start in one process."""

    global _records_dropped, _last_drop_at, _last_drop_reason
    with _records_lock:
        _records_dropped = 0
        _last_drop_at = None
        _last_drop_reason = None


def _note_records_dropped(count: int, reason: str) -> None:
    global _records_dropped, _last_drop_at, _last_drop_reason
    if count <= 0:
        return
    with _records_lock:
        _records_dropped += count
        _last_drop_at = time.time()
        _last_drop_reason = reason


# Context keys we promote to top-level JSON for traceability / grep
_CONTEXT_KEYS = (
    "request_id",
    "node_id",
    "chat_id",
    "claude_session_id",
    "http_method",
    "http_path",
)

_TELEGRAM_BOT_RE = re.compile(
    r"(https?://api\.telegram\.org/)bot([0-9]+:[A-Za-z0-9_-]+)(/?)",
    re.IGNORECASE,
)
# Authorization: Bearer <token> (HTTP client / proxy debug lines)
_AUTH_BEARER_RE = re.compile(
    r"(\bAuthorization\s*:\s*Bearer\s+)([^\s'\"]+)",
    re.IGNORECASE,
)


def _redact_sensitive_substrings(message: str) -> str:
    """Remove obvious API tokens and secrets before JSON log line emission."""
    text = _TELEGRAM_BOT_RE.sub(r"\1bot<redacted>\3", message)
    return _AUTH_BEARER_RE.sub(r"\1<redacted>", text)


def _serialize_with_context(record) -> str:
    """Format record as JSON with context vars at top level.
    Returns a format template; we inject _json into record for output.
    """
    extra = record.get("extra", {})
    out = {
        "time": str(record["time"]),
        "level": record["level"].name,
        "message": _redact_sensitive_substrings(str(record["message"])),
        "module": record["name"],
        "function": record["function"],
        "line": record["line"],
    }
    trace_payload = extra.get(_TRACE_PAYLOAD_BINDING)
    for key in _CONTEXT_KEYS:
        if key in extra and extra[key] is not None:
            out[key] = extra[key]
    if isinstance(trace_payload, dict):
        for tk, tv in trace_payload.items():
            if tk in out:
                continue
            out[tk] = tv
        out["trace"] = True
    record["_json"] = json.dumps(out, default=str)
    return "{_json}\n"


class InterceptHandler(logging.Handler):
    """Redirect stdlib logging to loguru."""

    def __init__(self) -> None:
        super().__init__()
        self._local = threading.local()

    def emit(self, record: logging.LogRecord) -> None:
        if getattr(self._local, "active", False):
            # Avoid deadlock when nested stdlib records fire during a loguru emit.
            return
        self._local.active = True
        try:
            try:
                level = logger.level(record.levelname).name
            except ValueError:
                level = record.levelno

            frame, depth = logging.currentframe(), 2
            while frame is not None and frame.f_code.co_filename == logging.__file__:
                frame = frame.f_back
                depth += 1

            logger.opt(depth=depth, exception=record.exc_info).log(
                level, record.getMessage()
            )
        finally:
            self._local.active = False


def _set_third_party_levels(verbose: bool) -> None:
    level = logging.NOTSET if verbose else logging.WARNING
    for name in _THIRD_PARTY_LOGGERS:
        logging.getLogger(name).setLevel(level)


def set_third_party_verbosity(verbose: bool) -> bool:
    """Apply a saved ``LOG_RAW_API_PAYLOADS`` to the third-party loggers.

    The one part of that switch that ``configure_logging`` owns is the level
    of the noisy HTTP and Telegram loggers -- not the file sink -- and
    ``configure_logging`` already changes it alone when only the verbosity
    moved. This is that branch, callable after an admin apply without knowing
    the sink's path or level. Does nothing before logging is configured (the
    first ``configure_logging`` sets it then) and returns whether it applied.
    """

    global _current_verbose
    if not _configured:
        return False
    verbose = bool(verbose)
    if verbose != _current_verbose:
        _set_third_party_levels(verbose)
        _current_verbose = verbose
    return True


#: Loguru's own size-rotation ("50 MB") renames the current file to make room
#: for a new one. When that rename fails because another process holds the
#: file (INVESTIGATION-SELF-INFLICTED-LOAD.md §6), loguru's file sink is left
#: broken: every later record raises the same error, which loguru's default
#: handler prints as a traceback to stderr once *per record*, forever, while
#: the record itself is dropped. ``_ServerLogSink`` below does its own size
#: check and its own rename so it can fall back instead of breaking.
_MAX_LOG_BYTES = 50 * 1024 * 1024

#: Records one file sink may hold in memory before the oldest is dropped.
#:
#: The buffer is the emitter's only contact with a file sink: ``write`` appends
#: here and returns, and a dedicated flusher thread does the disk work
#: (INVESTIGATION-RACES-AND-LOCKS R1). ``enqueue=True`` put a few-KB OS pipe in
#: the same position; a stalled sink filled it after ~4 records, and the next
#: ``logger.info`` blocked the caller -- including the event loop. 4 096
#: records is minutes of headroom at the corpus's normal rate (686 records in
#: 44 s was the busiest measured hold) and a few MB at ~1 KB a line.
_LOG_SINK_BUFFER_RECORDS = 4096

#: The second bound, because a record count alone is not a memory bound: one
#: ``RAW_PAYLOAD`` line can be megabytes (the raw sink measured ≈52 MB per
#: file, 800 KB/s while the operator's raw settings were on). 8 Mi characters
#: caps one sink at 8-32 MB depending on the encoding, and an eviction loop
#: always keeps at least the newest record even when it alone exceeds this.
_LOG_SINK_BUFFER_CHARS = 8 * 1024 * 1024

#: How long a record may sit in the buffer before the flusher writes it.
#:
#: The flusher is event-driven: an enqueue wakes it and it sleeps with no
#: timeout while the buffer is empty (no idle wakeups). While a record is
#: buffered this value remains the maximum wait before the flusher writes it,
#: so the same 50 ms bound holds.
_LOG_SINK_FLUSH_SECONDS = 0.05

#: The most a sink close waits for its final drain, on the closing thread.
#:
#: ``logger.remove()`` runs on the event loop (a settings apply reconfigures
#: the raw sink), so a stalled disk may cost this much, never a freeze.
_LOG_SINK_CLOSE_SECONDS = 2.0

#: The default bound for :func:`flush_log_sinks`, the synchronous barrier.
_LOG_SINK_DRAIN_SECONDS = 5.0


def _open_for_append(path: Path):
    """Open a log file for append. A tiny wrapper so a long-lived handle held
    on ``self`` for the life of the sink is one obviously-intentional call
    site rather than three places that look like a forgotten ``with``."""

    return path.open("a", encoding="utf-8")


def _per_process_log_path(log_path: Path) -> Path:
    """Where THIS process logs when ``log_path`` cannot be rotated aside.

    Named by pid rather than by timestamp so two servers sharing one config
    directory never collide, and so the file is identifiable from a directory
    listing alone without opening it.
    """

    return log_path.with_name(f"{log_path.stem}.{os.getpid()}{log_path.suffix}")


def _manual_log_line(
    level: str, message: str, *, function: str = "_switch_to_fallback"
) -> str:
    """One line in the same JSON shape ``_serialize_with_context`` writes.

    Used only from inside the file sinks, where calling back into ``logger``
    while loguru is in the middle of calling this very sink's ``write`` -- or
    while the flusher thread is writing for it -- is the kind of reentrancy
    that is worth avoiding rather than reasoning carefully about.
    """

    payload = {
        "time": datetime.now().astimezone().isoformat(),
        "level": level,
        "message": message,
        "module": "my_claude_code.config.logging_config",
        "function": function,
        "line": 0,
    }
    return json.dumps(payload, default=str) + "\n"


#: A per-process fallback file, ``server.<pid>.log``: the shape
#: :func:`_per_process_log_path` builds. Its rotated parts are
#: ``server.<pid>.<timestamp>.log`` and ordinary rotations are
#: ``server.<timestamp>.log`` -- neither is all digits between the dots.
_ACTIVE_FALLBACK_NAME = r"{stem}\.\d+{suffix}"


def _prune_rotated_logs(
    log_path: Path, retain_files: int, *, exclude: Path | None = None
) -> None:
    """Keep at most ``retain_files`` rotated logs; for the flusher thread.

    The runtime twin of :func:`_sweep_rotated_logs`, called by
    :class:`_ServerLogSink` after each successful size rotation so a server
    that runs for days stays inside ``SERVER_LOG_RETAIN_FILES`` without
    waiting for its next start (loguru's own ``retention=`` used to do this
    until 7.69.6 replaced loguru's rotation). ``0`` keeps everything, exactly
    as the startup sweep reads it.

    Never deletes an ACTIVE file. ``log_path`` itself never matches the
    ``{stem}.*{suffix}`` glob; ``exclude`` is whatever this process is writing;
    and no ``server.<pid>.log`` is ever a candidate here, whoever's pid it
    carries, because that is the shape of another live server's fallback file
    and telling a live pid from a dead one would mean probing processes. (On
    Windows such a file is held open and could not be deleted anyway; on POSIX
    it could, and its writer would carry on into an invisible inode.) Those
    files are not counted against the cap either; a dead server's one is left
    to the next startup sweep, as before.

    Runs inside the sink's ``write``, so it neither raises nor calls
    ``logger``: a file that cannot be listed, stat'ed or deleted -- held open
    by another process, already gone -- is skipped silently.
    """

    if retain_files <= 0:
        return
    stem = log_path.stem
    suffix = log_path.suffix
    active_shape = re.compile(
        _ACTIVE_FALLBACK_NAME.format(stem=re.escape(stem), suffix=re.escape(suffix))
    )
    try:
        found = list(log_path.parent.glob(f"{stem}.*{suffix}"))
    except OSError:
        return
    if len(found) >= _MAX_ROTATED_FILES:
        return
    dated: list[tuple[float, Path]] = []
    for candidate in found:
        if candidate == exclude:
            continue
        if active_shape.fullmatch(candidate.name):
            continue
        try:
            dated.append((candidate.stat().st_mtime, candidate))
        except OSError:
            continue
    dated.sort(key=lambda item: item[0])
    for _mtime, old in dated[: max(0, len(dated) - retain_files)]:
        with suppress(OSError):
            old.unlink()


class _ServerLogSink:
    """A loguru sink that falls back instead of breaking.

    Behaves like loguru's own file sink with ``rotation="50 MB"`` and
    ``retention=SERVER_LOG_RETAIN_FILES`` -- append, rotate the old file aside
    past the size cap, prune the oldest rotated files -- except that when the
    rotation rename fails because another process holds ``log_path`` (Windows
    ``WinError 32``), this process switches its own writes to
    ``server.<pid>.log`` beside it and keeps going, rather than dropping every
    subsequent record.

    That per-process file rotates at the same cap, to
    ``server.<pid>.<timestamp>.log`` (until 7.69.8 it never rotated, and grew
    for the life of the process). Every successful rotation, either kind,
    prunes through :func:`_prune_rotated_logs`, so the cap holds while the
    server runs and not only at its next start.
    """

    def __init__(
        self,
        initial_path: Path,
        *,
        nominal_path: Path | None = None,
        retain_files: int = _default_retain_files,
        count_records: bool = True,
    ) -> None:
        # The *nominal* path is always ``server.log``, even when
        # ``initial_path`` is already a per-process fallback (a startup
        # rotation that lost the race) -- so a later size rotation that also
        # falls back names the file ``server.<pid>.log`` once, not twice.
        self._nominal_path = nominal_path if nominal_path is not None else initial_path
        self._active_path = initial_path
        self._fallback = initial_path != self._nominal_path
        self._retain_files = max(0, int(retain_files))
        # ``raw-diagnostics.log`` wraps this sink and would otherwise count
        # every raw record a second time: the number means "records written to
        # server.log", the file the freeze corpus is read from.
        self._count_records = count_records
        self._fh = _open_for_append(Path(initial_path))
        self._size = self._fh.tell()

    @property
    def active_path(self) -> Path:
        return self._active_path

    def write(self, message: object) -> None:
        data = str(message)
        encoded_len = len(data.encode("utf-8"))
        if self._size + encoded_len > _MAX_LOG_BYTES:
            self._rotate()
        self._fh.write(data)
        self._fh.flush()
        self._size += encoded_len
        if self._count_records:
            _note_record_emitted()

    def _rotate(self) -> None:
        current_path = self._active_path
        self._fh.close()
        # ``server.<stamp>.log`` for server.log; ``server.<pid>.<stamp>.log``
        # for a fallback file -- its own pid in the name, so it can collide
        # neither with another process's files nor with this process's next
        # ``server.<pid>.log``, and it still matches the sweep's glob.
        target = _rotated_name(current_path)
        try:
            os.replace(current_path, target)
        except OSError as exc:
            if self._fallback:
                self._keep_writing_unrotated(exc)
            else:
                self._switch_to_fallback()
            return
        self._fh = _open_for_append(Path(current_path))
        self._size = 0
        _prune_rotated_logs(
            self._nominal_path, self._retain_files, exclude=current_path
        )

    def _keep_writing_unrotated(self, exc: OSError) -> None:
        """The fallback file itself could not be renamed: keep appending.

        There is nowhere further to fall back to, and dropping records is the
        one thing this sink exists not to do. Counting starts afresh, so the
        next attempt is one cap's worth of bytes later -- not one rename, and
        one notice, per record.
        """

        self._fh = _open_for_append(Path(self._active_path))
        self._size = 0
        self._fh.write(
            _manual_log_line(
                "WARNING",
                f"{self._active_path.name} passed "
                f"{_MAX_LOG_BYTES // (1024 * 1024)} MB and could not be rotated "
                f"aside ({exc}); still logging to it, and trying again after "
                f"another {_MAX_LOG_BYTES // (1024 * 1024)} MB.",
                function="_keep_writing_unrotated",
            )
        )
        self._fh.flush()

    def _switch_to_fallback(self) -> None:
        fallback_path = _per_process_log_path(self._nominal_path)
        self._fh = _open_for_append(fallback_path)
        self._size = self._fh.tell()
        self._active_path = fallback_path
        self._fallback = True
        notice = (
            f"{self._nominal_path.name} passed {_MAX_LOG_BYTES // (1024 * 1024)} MB "
            f"and could not be rotated aside (another process holds it); this "
            f"process is now logging to {fallback_path.name} instead."
        )
        print(f"[mcc] {notice}")
        self._fh.write(_manual_log_line("WARNING", notice))
        self._fh.flush()

    def flush(self) -> None:
        with suppress(OSError):
            self._fh.flush()

    def stop(self) -> None:
        with suppress(OSError):
            self._fh.close()


class _BufferedLogSink:
    """A loguru sink that never touches the disk on the thread that emits.

    Until 8.86.13 both file sinks were installed with ``enqueue=True``, which
    gives loguru a ``multiprocessing.SimpleQueue`` -- an OS pipe of a few
    kilobytes -- and has :meth:`Handler.emit` hold the handler lock across the
    blocking ``queue.put``. Our writer flushed on **every** record, so a sink
    thread stalled by a virus scan, a held file or a slow disk filled that pipe
    after ~4 records (measured: 3.6 KB) and the next ``logger.info`` anywhere
    in the process blocked its caller -- the event loop included. That was the
    only unbounded loop-side wait in the server (INVESTIGATION-RACES-AND-LOCKS
    R1; freeze map L1).

    This class is the replacement, installed with ``enqueue=False`` so loguru
    has no queue at all:

    * :meth:`write` appends the formatted record to a bounded in-memory buffer
      (a ``deque`` under one small lock) and returns. No disk, no flush, no
      rotation, no blocking ``put`` -- the emitter cannot be made to wait for
      the sink by any amount of disk trouble.
    * A dedicated daemon thread (``mcc-log-flusher-<label>``) drains it and
      performs exactly what :class:`_ServerLogSink` did before: write, flush
      per record, the 50 MB size rotation with the ``os.replace`` held-file
      fallback and the prune. The bytes are the same because the writer is the
      same object.
    * When the buffer is full the **oldest** record is dropped and counted: a
      hold's last lines are the interesting ones. After a drop episode the
      flusher writes one summary line, so the loss is never silent and the
      admin chip can name it.
    * Nothing here raises into loguru. An exception escaping a sink is printed
      to stderr by loguru's error interceptor -- another blocking path, and one
      per record -- so every path catches, counts and returns.
    """

    def __init__(
        self,
        writer: Any,
        *,
        label: str,
        count_records: bool = True,
        max_records: int | None = None,
        max_chars: int | None = None,
    ) -> None:
        # ``writer`` is the unchanged physical sink: ``_ServerLogSink`` for
        # ``server.log``, ``_RawDiagnosticsSink`` (which wraps one) for the raw
        # file. ``count_records`` says whether records accepted here count
        # towards ``records_emitted``: true for ``server.log`` only, exactly
        # as ``_ServerLogSink(count_records=...)`` decided it before.
        self._writer = writer
        self._count_records = count_records
        # Read at construction, not bound as default arguments, so a test (or
        # a future tuning) can set the module constants before a sink exists.
        self._max_records = max(
            1,
            int(max_records) if max_records is not None else _LOG_SINK_BUFFER_RECORDS,
        )
        self._max_chars = max(
            1, int(max_chars) if max_chars is not None else _LOG_SINK_BUFFER_CHARS
        )
        self._buffer: deque[tuple[str, int]] = deque()
        self._buffered_chars = 0
        self._drops_since_summary = 0
        # Guards the buffer and its counters. Held for a deque append or pop,
        # never across a write.
        self._lock = threading.Lock()
        # Serialises drains, so the flusher and an explicit barrier can never
        # hand the writer records out of order (pops must advance the head in
        # one order only).
        self._drain_lock = threading.Lock()
        # Set while the buffer is empty and no write is in flight; the barrier
        # waits on it.
        self._idle = threading.Event()
        self._idle.set()
        self._wake = threading.Event()
        self._stopping = False
        self._thread: threading.Thread | None = threading.Thread(
            target=self._run, name=f"mcc-log-flusher-{label}", daemon=True
        )
        self._thread.start()

    @property
    def active_path(self) -> Path:
        return self._writer.active_path

    def write(self, message: object) -> None:
        """Accept one formatted record and return. Never blocks, never raises.

        loguru catches a sink's exception only to print it to stderr -- once
        per record, which is another blocking path -- so the whole path is
        guarded: a failure is counted and the call returns.
        """

        try:
            self._accept(message)
        except Exception:
            with suppress(Exception):
                _note_records_dropped(1, "a record could not be accepted")

    def _accept(self, message: object) -> None:
        try:
            data = str(message)
        except Exception:
            _note_records_dropped(1, "a record could not be formatted")
            return
        length = len(data)
        dropped = 0
        closing = False
        with self._lock:
            if self._stopping:
                closing = True
            else:
                self._buffer.append((data, length))
                self._buffered_chars += length
                # Drop from the head until both bounds hold -- but never the
                # record just appended, so one oversized line (a raw payload)
                # is still the line that gets written.
                while len(self._buffer) > 1 and (
                    len(self._buffer) > self._max_records
                    or self._buffered_chars > self._max_chars
                ):
                    _old, old_length = self._buffer.popleft()
                    self._buffered_chars -= old_length
                    dropped += 1
                if dropped:
                    self._drops_since_summary += dropped
                self._idle.clear()
                # Event-driven flusher: a record wakes it instead of the
                # thread polling for one twenty times a second while idle.
                # Set under the same lock as the append so a wake can never
                # race the flusher's clear in the other direction.
                self._wake.set()
        if closing:
            _note_records_dropped(1, "the sink was closing")
            return
        if dropped:
            _note_records_dropped(dropped, "the log buffer was full")
        if self._count_records:
            _note_record_emitted()

    def flush(self) -> None:
        """Deliberately nothing.

        loguru calls this on the emitting thread immediately after every
        ``write``. The flush this sink owes the file is the flusher's, one per
        record, exactly as :meth:`_ServerLogSink.write` always did -- doing it
        here would put the disk back on the emitter and recreate R1. The
        synchronous barriers are :func:`flush_log_sinks` and :meth:`stop`.
        """

    def stop(self) -> None:
        """Drain what can be drained, bounded, then let the flusher close.

        Called by loguru on ``remove()`` (a reconfigure, the admin raw-sink
        apply, the atexit hook). The wait is bounded: a flusher stuck inside a
        write keeps the handle and closes it when that write returns, and
        anything still buffered at that point is counted as dropped rather
        than lingering in a dead object.
        """

        with self._lock:
            self._stopping = True
            thread = self._thread
        self._wake.set()
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=_LOG_SINK_CLOSE_SECONDS)
        if thread is not None and thread.is_alive():
            leftover = self._discard_buffer()
            if leftover:
                _note_records_dropped(
                    leftover, "the sink closed while the disk was stalled"
                )
            return
        self._thread = None

    def wait_until_drained(self, deadline: float) -> bool:
        """Wait, bounded, until the buffer has reached the file. Tests/barrier."""

        while True:
            with self._lock:
                if not self._buffer and self._idle.is_set():
                    return True
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return False
            self._idle.wait(min(remaining, _LOG_SINK_FLUSH_SECONDS))

    def _flush_wait_timeout(self, pending: bool) -> float | None:
        """How long the flusher waits for its wake: the 50 ms latch or none."""

        return _LOG_SINK_FLUSH_SECONDS if pending else None

    def _run(self) -> None:
        while True:
            with self._lock:
                if self._stopping:
                    break
                pending = bool(self._buffer)
                if not pending:
                    # Event-driven: clear while holding the lock the emitter
                    # sets the wake under, then sleep until a record arrives.
                    # No timeout is needed with nothing buffered, so an idle
                    # sink makes no wakeups at all.
                    self._wake.clear()
            # A buffered record still has a bounded wait (the same 50 ms latch
            # as before): the enqueue has normally set the wake already, and
            # the timeout guarantees a flush within that bound even if a
            # notification were ever missed. With nothing buffered `wait(None)`
            # blocks until the next enqueue or stop.
            self._wake.wait(self._flush_wait_timeout(pending))
            # Nothing in a log path may end this thread: the next pass retries,
            # and a record that cannot be written is counted.
            with suppress(BaseException):
                self._drain(closing=False)
        with suppress(BaseException):
            self._drain(closing=True)
        with suppress(BaseException):
            self._writer.stop()
        self._thread = None

    def _drain(self, *, closing: bool) -> None:
        """Write what is buffered, in order, from this thread only."""

        with self._drain_lock:
            deadline = time.monotonic() + _LOG_SINK_CLOSE_SECONDS
            while True:
                data = self._pop()
                if data is None:
                    break
                self._write_durably(data)
                if closing and time.monotonic() >= deadline:
                    break
            if closing:
                leftover = self._discard_buffer()
                if leftover:
                    with self._lock:
                        self._drops_since_summary += leftover
                    _note_records_dropped(
                        leftover, "the sink closed before the final drain finished"
                    )
            self._write_drop_summary()
            with self._lock:
                idle = not self._buffer
            if idle:
                self._idle.set()

    def _pop(self) -> str | None:
        with self._lock:
            if not self._buffer:
                return None
            data, length = self._buffer.popleft()
            self._buffered_chars -= length
            return data

    def _discard_buffer(self) -> int:
        with self._lock:
            count = len(self._buffer)
            self._buffer.clear()
            self._buffered_chars = 0
            return count

    def _write_durably(self, data: str) -> None:
        try:
            self._writer.write(data)
        except Exception as exc:
            with self._lock:
                self._drops_since_summary += 1
            _note_records_dropped(1, f"the write failed ({type(exc).__name__}: {exc})")

    def _write_drop_summary(self) -> None:
        """One line after a drop episode, so the loss is never silent."""

        with self._lock:
            count = self._drops_since_summary
            if count <= 0:
                return
            self._drops_since_summary = 0
        line = _manual_log_line(
            "WARNING",
            f"{count} log records dropped",
            function="_write_drop_summary",
        )
        try:
            self._writer.write(line)
        except Exception:
            # The disk is still failing; keep the count so the next pass says
            # it. One summary per episode, not one per lost record.
            with self._lock:
                self._drops_since_summary += count


def _buffered_sinks() -> tuple[_BufferedLogSink, ...]:
    """Every buffered file sink this process currently has installed."""

    return tuple(
        candidate
        for candidate in (_active_sink, _raw_sink)
        if isinstance(candidate, _BufferedLogSink)
    )


def flush_log_sinks(*, timeout: float = _LOG_SINK_DRAIN_SECONDS) -> bool:
    """Wait, bounded, until every file sink's buffer has reached its file.

    The synchronous barrier for tests and for an explicit flush before reading
    a log. It never writes on the caller's thread -- the flusher does -- so a
    stalled disk costs the timeout and never the caller's life. Returns whether
    every sink drained inside the budget.
    """

    deadline = time.monotonic() + max(0.0, float(timeout))
    drained = True
    for sink in _buffered_sinks():
        if not sink.wait_until_drained(deadline):
            drained = False
    return drained


def _stop_file_sinks_at_exit() -> None:
    """The last drain: loguru's own atexit removes its handlers, this covers a
    sink whose handler a reconfigure already detached from."""

    for sink in _buffered_sinks():
        with suppress(BaseException):
            sink.stop()


def _install_complete_barrier() -> None:
    """Make ``logger.complete()`` wait for the file sinks, as it always did.

    With ``enqueue=True`` loguru's queue was the barrier: ``complete()`` waited
    until every queued record had reached the sink. ``cli/commands.py`` depends
    on exactly that six times -- around the update hand-off, the hard-exit
    notice and the port-holder refusal -- each followed by ``os.execv``,
    ``SystemExit`` or a killed process, where a record still in a buffer is a
    record lost. ``enqueue=False`` leaves loguru nothing to wait for, so the
    barrier is re-attached here, once, in the module that owns the sinks:
    loguru's own ``complete`` runs first (other handlers keep their behaviour),
    then this process's file buffers are drained, bounded. A process with no
    configured file sink drains nothing and behaves exactly as before.
    """

    global _complete_barrier_installed
    if _complete_barrier_installed:
        return
    _complete_barrier_installed = True
    original_complete = logger.complete

    def complete_and_drain(*args: Any, **kwargs: Any) -> Any:
        result = original_complete(*args, **kwargs)
        flush_log_sinks()
        return result

    # An instance attribute shadows the method for every importer of the
    # ``logger`` singleton; ``Logger`` has a ``__dict__``, so no slots to fight.
    logger.__dict__["complete"] = complete_and_drain


_complete_barrier_installed = False


def _add_file_sink(
    log_file: str | Path,
    level: str,
    retain_files: int,
    *,
    nominal_path: Path | None = None,
) -> tuple[int, _BufferedLogSink]:
    log_path = Path(log_file)
    # The physical writer counts nothing: the buffer counts records where it
    # accepts them, and the raw sink already wraps its writer with
    # ``count_records=False`` -- one place per sink, so no record counts twice.
    writer = _ServerLogSink(
        log_path,
        nominal_path=nominal_path,
        retain_files=retain_files,
        count_records=False,
    )
    sink = _BufferedLogSink(writer, label="server", count_records=True)
    try:
        sink_id = logger.add(
            sink,
            level=level,
            format=_serialize_with_context,
            # 8.86.13: no loguru queue on the emit path. ``enqueue=True``
            # gave the emitter a few-KB OS pipe to block on (R1); the bounded
            # buffer inside ``sink`` is the replacement, and the flusher
            # thread performs the write/flush/rotation.
            enqueue=False,
        )
    except BaseException:
        # Never leave a flusher polling for a sink loguru did not install.
        sink.stop()
        raise
    return sink_id, sink


def append_to_server_log(log_file: str | Path, level: str, message: str) -> bool:
    """Write one line into the server log without reconfiguring logging.

    For the handful of things a server has to say *before* it is a server.
    The 6.30.0 refusal is the one that matters: it ends the process before
    the composition root exists, so until 6.65.0 it was written nowhere at
    all -- a refused start left an empty config directory, and the desktop
    app's error page named a ``server_log`` that did not exist.

    Deliberately NOT ``configure_logging``. That function owns the process's
    logging: it removes every existing sink, replaces ``logging.root``'s
    handlers and rotates the previous log. Calling it from a guard that may
    run inside somebody else's process -- a test, an embedded runner -- takes
    their handlers away from them. This adds one sink, writes one line and
    removes it again, in the same format the real sink uses so the line is
    readable by whatever reads the rest of the file.

    Returns whether the line was written; a log that cannot be opened is
    never a reason to fail differently.
    """

    try:
        log_path = Path(log_file).expanduser()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        sink_id = logger.add(
            log_path,
            level=level,
            format=_serialize_with_context,
            encoding="utf-8",
            mode="a",
            enqueue=False,
        )
    except OSError, ValueError:
        return False
    try:
        logger.log(level, message)
    finally:
        with contextlib.suppress(ValueError):
            logger.remove(sink_id)
    return True


def write_server_log_line(
    log_file: str | Path,
    level: str,
    message: str,
    *,
    module: str,
    function: str = "",
) -> bool:
    """Append one JSON line to the server log from a process that is not the server.

    For ``mcc-desktop``'s notifications (7.70.0): the host is a separate
    process, and what it tells the user has to be in the file the user and the
    desktop app already read. :func:`append_to_server_log` would do it through
    loguru, which also hands the record to every other loguru sink in the
    process -- including loguru's own default stderr sink in a host started from
    a terminal, which would print the sentence a second time beside the one
    console line the host prints deliberately. So this writes the line itself,
    with the same keys the real sink writes (``time``, ``level``, ``message``,
    ``module``, ``function``, ``line``) and the same redaction, opened and
    closed per line so it holds nothing the server's own rotation needs.

    Returns whether the line was written; a log that cannot be opened is never
    a reason for a notification to fail.
    """

    record = {
        "time": str(datetime.now().astimezone()),
        "level": level.upper(),
        "message": _redact_sensitive_substrings(str(message)),
        "module": module,
        "function": function,
        "line": 0,
    }
    try:
        log_path = Path(log_file).expanduser()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str) + "\n")
    except OSError, ValueError:
        return False
    return True


def _rotated_name(log_path: Path) -> Path:
    """A ``{stem}.<timestamp>{suffix}`` name that does not exist yet.

    Matches the ``{stem}.*{suffix}`` glob loguru's own rotation uses, so the
    startup sweep caps these and loguru-style rotations together under one
    ``SERVER_LOG_RETAIN_FILES``.
    """

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    target = log_path.with_name(f"{log_path.stem}.{stamp}{log_path.suffix}")
    # A second start inside the same microsecond is not a thing, but a clock
    # that went backwards is: never overwrite a log that is already there.
    counter = 1
    while target.exists():
        target = log_path.with_name(
            f"{log_path.stem}.{stamp}-{counter}{log_path.suffix}"
        )
        counter += 1
    return target


#: What :func:`_rotate_current_log` found.
ROTATE_EMPTY = "empty"  #: nothing to rotate (no file, or a zero-byte one).
ROTATE_OK = "rotated"  #: the previous log was moved aside successfully.
ROTATE_HELD = "held"  #: another process holds it; the rename failed.


def _rotate_current_log(log_path: Path) -> tuple[str, Path | None]:
    """Move an existing ``server.log`` aside so the new run starts a fresh one.

    Until 6.58.1 the line here was ``log_path.write_text("")``: every server
    start destroyed the previous run's log. That is why a report of "the app
    hung and I restarted it" could only ever be reconstructed from database
    rows and file mtimes -- the one file that would have said what happened had
    been emptied by the very restart being investigated.

    Returns ``(ROTATE_OK, target)`` on success, ``(ROTATE_EMPTY, None)`` when
    there was nothing to rotate, or ``(ROTATE_HELD, None)`` when the rename
    failed because another process holds ``log_path`` (Windows ``WinError
    32``). The ``ROTATE_HELD`` case used to fall back to
    ``log_path.write_text("")`` -- silently emptying the very log a reader
    would go looking for (INVESTIGATION-HEALTH-PING-UNDER-LOAD.md §4). It no
    longer touches ``log_path`` at all; the caller switches this process to a
    per-process file instead.
    """

    try:
        if not log_path.is_file() or log_path.stat().st_size == 0:
            return ROTATE_EMPTY, None
    except OSError:
        return ROTATE_EMPTY, None
    target = _rotated_name(log_path)
    try:
        os.replace(log_path, target)
    except OSError:
        return ROTATE_HELD, None
    return ROTATE_OK, target


def _sweep_rotated_logs(
    log_path: Path, retain_files: int, *, exclude: Path | None = None
) -> None:
    """Delete rotated ``server.*.log`` files beyond ``retain_files``.

    The current log file (``log_path`` itself) is never touched -- it never
    matches the ``{stem}.*{suffix}`` glob below, which requires an extra
    ``.``-separated segment -- and neither does ``exclude``, which is this
    process's own active file when a startup or size rotation fell back to a
    per-process ``server.<pid>.log`` (that per-process name DOES match the
    glob, so without this it would be a candidate for deletion by its own
    writer). ``retain_files`` of the newest remaining files are kept; only
    older ones are removed. Loguru's own ``retention`` only prunes as it
    rotates, so a directory that already holds more files than the cap (an
    earlier install left ~340 rotated files) keeps them until each one is
    rotated past again -- the sweep fixes that on the next startup. Logs each
    deletion so the cap is observable.
    """

    if retain_files <= 0:
        return
    stem = log_path.stem
    suffix = log_path.suffix
    try:
        rotated = sorted(
            (
                candidate
                for candidate in log_path.parent.glob(f"{stem}.*{suffix}")
                if exclude is None or candidate != exclude
            ),
            key=lambda candidate: candidate.stat().st_mtime,
        )
    except OSError as exc:
        logger.warning("Rotated-log sweep could not list {}: {}", log_path.parent, exc)
        return
    # The guard is on what we *found*, not on the cap. Until 6.41.1 this read
    # ``if retain_files >= _MAX_ROTATED_FILES`` -- a comparison between a small
    # user setting and 100,000, so it could never fire and the "refuse to
    # bulk-delete on a guess" protection the comment promised did not exist.
    if len(rotated) >= _MAX_ROTATED_FILES:
        logger.warning(
            "Rotated-log sweep skipped: {} holds {} files matching {}.*{}, "
            "which is more likely a wrong directory than a retention problem. "
            "Nothing was deleted.",
            log_path.parent,
            len(rotated),
            stem,
            suffix,
        )
        return
    excess = len(rotated) - retain_files
    if excess <= 0:
        return
    for old in rotated[:excess]:
        try:
            old.unlink()
        except OSError as exc:
            logger.warning("Rotated-log sweep could not remove {}: {}", old, exc)
            continue
        logger.info("Removed rotated log {} (retain {} files).", old, retain_files)


def configure_logging(
    log_file: str | Path,
    *,
    force: bool = False,
    verbose_third_party: bool = False,
    level: str = "INFO",
    retain_files: int = _default_retain_files,
) -> None:
    """Configure loguru with JSON output to log_file and intercept stdlib logging.

    Idempotent: skips if already configured with the same path, level, and verbosity.
    On path or level change, replaces only the file sink without truncating.
    On verbosity change alone, updates only the third-party logger levels.
    Use force=True to reconfigure from scratch.

    The previous ``server.log`` is rotated aside rather than truncated, so a
    restart no longer destroys the evidence of what happened before it.

    ``retain_files`` caps the number of rotated ``server.*.log`` files kept;
    ``0`` keeps them all. The cap is applied both after every size rotation
    (by the sink, on its flusher thread) and by a startup sweep, so a
    directory that already holds more rotated files than the cap is trimmed on
    the next start rather than only as each one rotates past. The current log
    file is never deleted.

    When ``verbose_third_party`` is false, noisy HTTP and Telegram loggers are
    capped at WARNING unless explicitly configured otherwise.
    """
    global _configured, _current_path, _current_level, _current_verbose, _sink_id
    global _active_sink

    retain_files = max(0, int(retain_files))
    log_path = Path(log_file).expanduser().resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)

    if (
        _configured
        and not force
        and log_path == _current_path
        and level == _current_level
        and verbose_third_party == _current_verbose
    ):
        return

    if not _configured or force:
        _configured = True

        logger.remove()

        # ``logger.remove()`` just took the raw-diagnostics sink down with
        # every other one; forget it rather than leave an id that a later
        # ``logger.remove(id)`` would be surprised by. ``build_asgi_app``
        # calls ``configure_raw_diagnostics`` right after this function.
        _forget_raw_sink()

        outcome, rotated = _rotate_current_log(log_path)

        if outcome == ROTATE_HELD:
            # Do NOT truncate (INVESTIGATION-HEALTH-PING-UNDER-LOAD.md §4):
            # the existing content stays exactly where it is, and THIS
            # process writes its own run to a sibling file instead.
            initial_path = _per_process_log_path(log_path)
            held_notice = (
                f"{log_path.name} is held by another process; this process "
                f"is logging to {initial_path.name} instead."
            )
            print(f"[mcc] {held_notice}")
        else:
            initial_path = log_path

        _sink_id, _active_sink = _add_file_sink(
            initial_path, level, retain_files, nominal_path=log_path
        )

        if outcome == ROTATE_OK:
            # Said in the new log, because the whole point of keeping the old
            # one is that somebody will go looking for it later.
            logger.info("Previous server log rotated to {}.", rotated)
        elif outcome == ROTATE_HELD:
            logger.warning(held_notice)

        intercept = InterceptHandler()
        logging.root.handlers = [intercept]
        logging.root.setLevel(logging.DEBUG)

        _set_third_party_levels(verbose_third_party)
    elif log_path != _current_path or level != _current_level:
        if _sink_id is not None:
            logger.remove(_sink_id)
        _sink_id, _active_sink = _add_file_sink(log_path, level, retain_files)
        if verbose_third_party != _current_verbose:
            _set_third_party_levels(verbose_third_party)
    else:
        _set_third_party_levels(verbose_third_party)

    active_path = _active_sink.active_path if _active_sink is not None else log_path
    _sweep_rotated_logs(log_path, retain_files, exclude=active_path)

    _current_path = log_path
    _current_level = level
    _current_verbose = verbose_third_party


def current_active_log_path() -> Path | None:
    """The file this process is actually writing to right now.

    Usually the same as the nominal ``server.log`` path; differs only while a
    startup or size-based rotation fell back to a per-process
    ``server.<pid>.log`` beside it. ``None`` before ``configure_logging`` has
    run.
    """

    if _active_sink is not None:
        return _active_sink.active_path
    return _current_path


def server_log_nominal_path() -> Path | None:
    """The nominal ``server.log`` path ``configure_logging`` adopted, or ``None``.

    Read-only (7.121.0): the request detail's raw-diagnostics viewer reads a
    request's ERROR lines back out of this file and its rotated siblings. The
    nominal name, not the active one, because the rotated parts and every
    process's ``server.<pid>.log`` fallback are named after it.
    """

    return _current_path


def log_rotation_bytes() -> int:
    """The size at which ``server.log`` and ``raw-diagnostics.log`` rotate.

    Read at call time, so a reader quoting the bound quotes the one in force.
    """

    return _MAX_LOG_BYTES


# ============================================================================
# Raw diagnostics (7.113.4)
# ============================================================================
#
# ``LOG_RAW_SSE_EVENTS``, ``LOG_RAW_API_PAYLOADS`` and the non-JSON half of
# ``LOG_RAW_CLI_DIAGNOSTICS`` were not durable at the default ``LOG_LEVEL``:
#
# * ``core/anthropic/streaming/emitter.py`` wrote ``SSE_EVENT: ...`` at DEBUG;
# * ``providers/openai_responses/streaming.py`` *printed* every Responses
#   frame, which reaches no file at all when the server has no console (the
#   desktop app and the scheduled task both run without one), and that is why
#   a live Codex ``incomplete_details.reason`` could not be captured;
# * ``application/execution.py`` wrote each full payload at DEBUG;
# * ``cli/managed/claude.py`` wrote a managed CLI's non-JSON line at DEBUG.
#
# The two survivors of that list that this module does not own are written
# from call sites this change deliberately does not touch (one is on the
# frozen retry/rotation boundary, one is in the frozen ``cli/`` package), so
# the raw file is installed as a *sink* over the records those call sites
# already emit. A record is raw diagnostics when its message starts with one of
# the markers below -- a prefix the call site states in its own source and a
# reader can grep for in the file. Nothing else about any of those settings
# changes; only where their output lands.
#
# ``raw-diagnostics.log`` is bounded exactly like ``server.log``: the same
# 50 MB size rotation, the same ``SERVER_LOG_RETAIN_FILES`` retention, and the
# same held-file fallback to ``raw-diagnostics.<pid>.log``. Its sink's own
# level is DEBUG, so it does not depend on ``LOG_LEVEL``; nothing else in the
# process may write to it, and no file is created at all unless one of the
# settings is on.

#: The raw-diagnostics log beside ``server.log``.
RAW_DIAGNOSTICS_LOG_FILENAME = "raw-diagnostics.log"

#: Whether ``LOG_RAW_UPSTREAM_BYTES`` is in force for this process (8.8.0).
#:
#: Kept here, in the leaf package everything may import, rather than on each
#: provider's config, because two of the gates are free functions that no
#: provider instance reaches (``providers/http.read_error_body`` is called from
#: four different classes) and because ``LOG_RAW_UPSTREAM_BYTES`` applies on
#: Save without rebuilding the provider generation -- a copied field would keep
#: the old value for the life of the process. ``configure_raw_diagnostics`` is
#: the only writer.
_upstream_capture = False


def set_upstream_capture(enabled: bool) -> None:
    """Turn the provider-bytes capture on or off for this process."""

    global _upstream_capture
    _upstream_capture = bool(enabled)


def upstream_capture_enabled() -> bool:
    """Whether a provider's own bytes are being written right now.

    The one question every gate asks. ``False`` means the emit sites are a
    single comparison and an early return, so with the setting off nothing is
    allocated, nothing is written and no existing line moves.
    """

    return _upstream_capture


#: Marker written in front of every raw line, one per setting that owns it.
RAW_MARKER_SSE = "RAW_SSE"
RAW_MARKER_PAYLOAD = "RAW_PAYLOAD"
RAW_MARKER_CLI = "RAW_CLI"
#: 8.8.0: the provider's own bytes, exactly as the transport received them.
#: A marker of its own rather than a fourth spelling under ``RAW_SSE`` so a
#: reader never has to guess whether a line is the provider's octets or MCC's
#: re-encoding of them -- the two are the whole point of the box.
RAW_MARKER_UPSTREAM = "RAW_UPSTREAM"

#: A raw upstream/server-sent event, as every streaming door logs it. The
#: Anthropic emitter has spelled its line this way since 6.x; the Responses
#: converter's ``print`` became this same line in 7.113.4, and the Messages
#: transport (which had no raw logging at all) gained one.
_RAW_SSE_PREFIX = "SSE_EVENT: "

#: One chunk of a provider's own response bytes, as the transport handed it
#: over: before any framing, decoding or JSON parsing. ``door=`` and
#: ``bytes=`` ride in the same line so a reader can tell which door produced
#: it and how much of the body the chunk carries without re-parsing anything.
_RAW_UPSTREAM_PREFIX = "UPSTREAM: "

#: A full API payload, one prefix per client door. The four labels are the
#: literals ``ProviderExecutor.stream`` is called with, and
#: ``tests/contracts/test_nvidia_nim_cli_matrix.py`` already pins the first of
#: them.
_RAW_PAYLOAD_PREFIXES = (
    "FULL_PAYLOAD [",
    "FULL_RESPONSES_PAYLOAD [",
    "FULL_CHAT_COMPLETIONS_PAYLOAD [",
    "FULL_GEMINI_PAYLOAD [",
    # 8.8.0: the client's own inbound body, the second line of the Payloads
    # box's story. It carries the same ``[<request id>]`` field, so the same
    # reader finds it, and a prefix of its own so the box can say which side
    # of the exchange a line is.
    "INBOUND_PAYLOAD [",
)

#: A managed Claude CLI line that is not JSON. Module-qualified because the
#: words are generic enough that another module could plausibly use them.
_RAW_CLI_PREFIX = "Non-JSON output: "
_RAW_CLI_MODULE = "my_claude_code.cli.managed.claude"

#: What the last ``configure_raw_diagnostics`` call adopted. ``_raw_path`` is
#: kept across an off/on cycle so a later admin save can re-enable the same
#: file without knowing where it is.
_raw_path: Path | None = None
_raw_flags: tuple[bool, bool, bool, bool, int] | None = None


#: Whether ``LOG_RAW_API_PAYLOADS`` also records the CLIENT's own inbound body
#: (8.8.0). One setting, both sides of the exchange, so the switch is derived
#: here and read by the correlation middleware on every model request.
_inbound_capture = False


def set_inbound_capture(enabled: bool) -> None:
    """Turn the inbound-body record on or off for this process."""

    global _inbound_capture
    _inbound_capture = bool(enabled)


def inbound_capture_enabled() -> bool:
    """Whether the client's own body is being written right now."""

    return _inbound_capture


def _raw_marker(record: Any) -> str | None:

    message = record["message"]
    # Before the SSE test: ``UPSTREAM: `` is a prefix of neither, and the two
    # markers must stay distinguishable in one file.
    if message.startswith(_RAW_UPSTREAM_PREFIX):
        return RAW_MARKER_UPSTREAM
    if message.startswith(_RAW_SSE_PREFIX):
        return RAW_MARKER_SSE
    if message.startswith(_RAW_PAYLOAD_PREFIXES):
        return RAW_MARKER_PAYLOAD
    if record["name"] == _RAW_CLI_MODULE and message.startswith(_RAW_CLI_PREFIX):
        return RAW_MARKER_CLI
    return None


class _RawOnlyRecordFilter:
    """The raw sink's filter: everything that is not raw diagnostics stays out.

    The server log stays the file for ordinary records, and this one holds
    only what an operator turned a raw setting on to see.

    ``mcc_raw_only_sink`` marks this DEBUG-level handler for
    ``core.trace.trace_enabled`` (F-HP-1b): with a raw setting on at
    ``LOG_LEVEL=INFO`` loguru's ``min_level`` is DEBUG, but this filter rejects
    every TRACE row, so a caller must not treat it as a sink that would keep
    one. ``core`` cannot import this leaf module, so the attribute name is
    spelled in both places and pinned by
    ``tests/application/test_trace_event_guard.py``.
    """

    mcc_raw_only_sink = True

    def __call__(self, record: Any) -> bool:
        return _raw_marker(record) is not None


_is_raw_record = _RawOnlyRecordFilter()


def _format_field(value: str) -> str:
    """Escape a literal for use inside the template ``_raw_record_format``
    returns -- loguru treats that return value as a ``str.format_map``
    template, so an unescaped brace in a request id would be read as a field.
    """

    return value.replace("{", "{{").replace("}", "}}")


def _raw_record_format(record: Any) -> str:
    """``RAW_<KIND> <request_id> <the record's message>``.

    The marker and the request id are literals in the returned template and
    ``{message}`` is its only field, so the message -- a JSON payload full of
    braces, say -- is substituted as a value and never parsed as a template.
    The request id is the one the request path bound to the logging context
    (``api.request_ids.RequestCorrelationMiddleware``), which is the same id
    the client saw; ``-`` when there is no request behind the record, as there
    is not for a messaging bot or a managed CLI run.
    """

    marker = _raw_marker(record)
    request_id = record["extra"].get("request_id") or "-"
    return f"{marker} {_format_field(str(request_id))} {{message}}\n"


class _RawDiagnosticsSink:
    """One physical line per raw record, into a size-rotated file.

    Wraps :class:`_ServerLogSink`, so the raw file inherits ``server.log``'s
    whole bounding story -- 50 MB rotation, ``SERVER_LOG_RETAIN_FILES``
    retention on every rotation, and the per-process fallback when another
    process holds the file. All this class adds is the line normalization: an
    SSE frame and a prompt that contains a newline both arrive multi-line, and
    the file is meant to be one record per line and greppable by marker.
    """

    def __init__(self, path: Path, *, retain_files: int = _default_retain_files):
        self._file = _ServerLogSink(
            path, retain_files=retain_files, count_records=False
        )

    @property
    def active_path(self) -> Path:
        return self._file.active_path

    def write(self, message: object) -> None:
        text = str(message)
        if text.endswith("\n"):
            text = text[:-1]
        self._file.write(text.replace("\r", "\\r").replace("\n", "\\n") + "\n")

    def flush(self) -> None:
        self._file.flush()

    def stop(self) -> None:
        self._file.stop()


#: The installed sink and its loguru id, or ``None`` when no raw setting is on.
_raw_sink_id: int | None = None
_raw_sink: _BufferedLogSink | None = None


def raw_diagnostics_log_path() -> Path | None:
    """The raw-diagnostics file ``configure_raw_diagnostics`` adopted, or ``None``.

    Read-only (7.121.0), for the request detail's raw-diagnostics viewer and
    the exports that share its reader. Bootstrap always passes the path, even
    with every raw setting off, so a running server knows where the file is
    (or would be) whether or not it exists; ``None`` only before that call.
    """

    return _raw_path


def _forget_raw_sink() -> None:
    """Drop the module's reference without touching loguru.

    Used where ``logger.remove()`` has already stopped the sink, so calling
    ``logger.remove(id)`` again would raise for an id loguru no longer knows.
    """

    global _raw_sink_id, _raw_sink
    _raw_sink_id = None
    _raw_sink = None


def _stop_raw_sink() -> None:
    global _raw_sink_id, _raw_sink
    if _raw_sink_id is not None:
        # A test (or a second ``configure_logging(force=True)``) may have
        # removed the handler already; the id is ours to remove at most once.
        with contextlib.suppress(ValueError):
            logger.remove(_raw_sink_id)
    _raw_sink_id = None
    _raw_sink = None


def configure_raw_diagnostics(
    log_file: str | Path | None = None,
    *,
    sse: bool = False,
    payloads: bool = False,
    cli: bool = False,
    upstream: bool = False,
    retain_files: int = _default_retain_files,
) -> bool:
    """Point the raw-diagnostics file at the operator's settings.

    Called by ``runtime.bootstrap`` after ``configure_logging`` (which removes
    every existing sink, this one included) and again by the admin apply path
    with no path, so a saved change to one of the settings takes effect
    without a restart. ``log_file=None`` reuses the path adopted by the first
    call; before any call with a path this is a no-op and returns ``False``.

    With all of them off nothing exists: no sink, no file, no directory, no
    write on any log path. The file is created by the first call that turns
    one on, because that is exactly when the operator asked for it.

    ``upstream`` is 8.8.0's ``LOG_RAW_UPSTREAM_BYTES``. It only decides whether
    the *file* exists: the call sites that write a ``RAW_UPSTREAM`` line ask
    their own provider config first, so a live settings value reaches them
    without this function being called again.

    Returns whether the settings are now in force (``True``) or there is no
    path to put them in (``False``).
    """

    global _raw_path, _raw_flags, _raw_sink_id, _raw_sink

    path = Path(log_file).expanduser().resolve() if log_file is not None else _raw_path
    if path is None:
        return False
    flags = (
        bool(sse),
        bool(payloads),
        bool(cli),
        bool(upstream),
        max(0, int(retain_files)),
    )
    if path == _raw_path and flags == _raw_flags:
        return True

    _stop_raw_sink()
    _raw_path = path
    _raw_flags = flags
    # 8.8.0: the capture's own gate. The emit sites live in ``providers/``,
    # which this module must not import (``config`` is a leaf) -- so the one
    # switch they read is kept here, in ``config``, where both sides may see
    # it. Set before the early return, so turning the setting OFF also turns
    # the gates off in a process whose file stays open for other reasons.
    set_upstream_capture(flags[3])
    # The inbound body shares ``LOG_RAW_API_PAYLOADS``'s switch: the user's
    # answer of 2026-11-01 was one setting, both sides of the exchange.
    set_inbound_capture(flags[1])
    if not any(flags[:4]):
        return True

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = _RawDiagnosticsSink(path, retain_files=flags[4])
    # ``enqueue=False`` for the same reason ``server.log`` uses it: the raw
    # sink is the one the 800 KB/s measurement ran through, and a stalled
    # write must fill a counted buffer, not a few-KB pipe (R1).
    sink = _BufferedLogSink(writer, label="raw-diagnostics", count_records=False)
    try:
        _raw_sink_id = logger.add(
            sink,
            level="DEBUG",
            format=_raw_record_format,
            filter=_is_raw_record,
            enqueue=False,
        )
    except BaseException:
        sink.stop()
        raise
    _raw_sink = sink
    # A directory left huge by an earlier install is trimmed on the next
    # start, exactly as ``server.log``'s rotations are.
    _sweep_rotated_logs(path, flags[4], exclude=sink.active_path)
    return True


# Installed at import, not at ``configure_logging``: a process that calls
# ``logger.complete()`` before (or without) configuring logging must keep the
# behaviour it always had, and the barrier drains nothing when no file sink
# exists. ``logger.remove`` at interpreter exit is loguru's own atexit; ours
# runs first and stops a sink whose handler a reconfigure already detached.
_install_complete_barrier()
atexit.register(_stop_file_sinks_at_exit)
