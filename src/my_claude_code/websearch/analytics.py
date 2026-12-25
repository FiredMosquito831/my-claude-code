"""Web search usage analytics: SQLite log store with configurable rollups.

Recording is non-blocking: :meth:`WebSearchLogStore.record` enqueues onto a
bounded queue drained by a single background writer thread (WAL,
``synchronous=NORMAL``, batched inserts). Reads (``stats``/``requests``) use
short-lived connections so they never block the writer. Retention prunes both
attempt and logical-route tables to ``max_rows`` newest records; incremental
auto-vacuum returns those pruned pages to the filesystem.

Import direction: this module may import ``config``/``core`` and the sibling
``registry`` (for the outcome contracts); nothing in
``core/websearch`` or ``registry`` imports this module statically — the
registry reaches the recorders through dynamic import seams.
"""

import contextlib
import hashlib
import json
import math
import os
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, MutableMapping
from compression import zstd
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from queue import Empty, Full, Queue
from typing import Any
from urllib.parse import urlsplit

from loguru import logger

from my_claude_code.config.paths import LOGS_DIRNAME, config_dir_path
from my_claude_code.config.settings import Settings

from .registry import SearchOutcome, SearchRouteOutcome

WEBSEARCH_DB_FILENAME = "websearch.db"
QUERY_LOG_CHARS = 256
ERROR_MESSAGE_LOG_CHARS = 500
STATS_PERIODS: tuple[str, ...] = ("hourly", "daily", "weekly", "monthly")

_DEFAULT_MAX_ROWS = 50000
_QUEUE_CAP = 2048
_BATCH_SIZE = 64
_POLL_SECONDS = 0.2
#: F-MEM-4: the writer thread used to exit on its first generic exception --
#: `_writer_main` caught only to log, then the daemon thread ended and every
#: later record queued into nobody. Same bounded restart policy as the
#: request-log writer (8.86.1): this many restarts inside the window, then the
#: writer parks and says so in `writer_health`.
_WRITER_MAX_RESTARTS = 5
_WRITER_RESTART_WINDOW_SECONDS = 60.0
_PRUNE_EVERY_INSERTS = 100
_MAX_LIMIT = 500
_TOP_ERRORS_LIMIT = 10
_TOP_DOMAINS_LIMIT = 20
_TOP_DOMAINS_SCAN_LIMIT = 2000
_TOP_QUERIES_LIMIT = 15
_BUSY_TIMEOUT_MS = 5000
_DEFAULT_MAX_CONTENT_CHARS = 2_000_000
_CONFIG_JSON_MAX_CHARS = 20000
_REDACTED = "[REDACTED]"

# -- F-MEM-4: the writer's own health, process-global like the request-log ---
# writer's counters (8.86.1). Kept here rather than on the store so a store
# reopened in the same process still reports what the earlier one did.
_websearch_writer_health_lock = threading.Lock()
_websearch_writer_restarts = 0
_websearch_writer_parked = False
_websearch_writer_last_error: str | None = None
_websearch_writer_dropped_batches = 0
_websearch_writer_dropped_rows = 0


def _describe_websearch_error(error: BaseException | str) -> str:
    if isinstance(error, str):
        return error
    text = str(error).strip()
    name = type(error).__name__
    return f"{name}: {text}" if text else name


def websearch_writer_health() -> dict[str, object]:
    """Restarts, lost batches/rows and the last error of the analytics writer."""

    with _websearch_writer_health_lock:
        return {
            "restarts": _websearch_writer_restarts,
            "parked": _websearch_writer_parked,
            "dropped_batches": _websearch_writer_dropped_batches,
            "dropped_rows": _websearch_writer_dropped_rows,
            "last_error": _websearch_writer_last_error,
        }


def reset_websearch_writer_health() -> None:
    """Forget the writer's counters. Tests, and a second start in one process."""

    global _websearch_writer_restarts, _websearch_writer_parked
    global _websearch_writer_last_error
    global _websearch_writer_dropped_batches, _websearch_writer_dropped_rows
    with _websearch_writer_health_lock:
        _websearch_writer_restarts = 0
        _websearch_writer_parked = False
        _websearch_writer_last_error = None
        _websearch_writer_dropped_batches = 0
        _websearch_writer_dropped_rows = 0


def _note_websearch_writer_error(
    error: BaseException, *, rows: int = 0, batch: bool = False
) -> str:
    global _websearch_writer_last_error
    global _websearch_writer_dropped_batches, _websearch_writer_dropped_rows
    text = _describe_websearch_error(error)
    with _websearch_writer_health_lock:
        _websearch_writer_last_error = text
        if batch:
            _websearch_writer_dropped_batches += 1
        _websearch_writer_dropped_rows += max(0, int(rows))
    return text


def _note_websearch_writer_restart() -> None:
    global _websearch_writer_restarts
    with _websearch_writer_health_lock:
        _websearch_writer_restarts += 1


def _note_websearch_writer_parked() -> None:
    global _websearch_writer_parked
    with _websearch_writer_health_lock:
        _websearch_writer_parked = True


# Decoded export column name -> actual DB column holding the JSON. The export
# registry projects "input"/"output"/"provider_config" as the row keys; the
# search_log table stores them in the *_json columns.
_EXPORT_JSON_COLUMNS: dict[str, str] = {
    "input": "input_json",
    "output": "output_json",
    "provider_config": "provider_config_json",
}

# Captured search results are stored compressed (7.77.0). On a real
# websearch.db ``output_json`` held 480.0 of its 485.9 MB: 2,467 payloads of up
# to 2.1 MB of page text each. A compressed payload is a BLOB in the same
# column a plain one is TEXT in, so the storage class says which encoding a
# row holds: TEXT is the JSON as written, BLOB is this envelope -- byte 0 the
# envelope version, then one zstd frame of the JSON's UTF-8 bytes. A version
# this code does not know reads as no payload, never as bytes passed through.
# No dictionary: the payloads are large enough that one trained on 256 of them
# made 400 others only 1.4% smaller (level 9), not worth a table and a trainer.
_PAYLOAD_ENVELOPE_V1 = 1
# The smallest result the user asked for, at a cost only the background writer
# pays: on all 2,467 real payloads level 9 wrote 107.9 MB at 21.7 MB/s, 17
# wrote 101.8 MB at 2.2 MB/s and 19 wrote 101.2 MB at 1.0 MB/s -- about 0.2 s
# per result on average. Decoding is the same 1.6-1.8 s for all of them.
_PAYLOAD_COMPRESSION_LEVEL = 19
# The SQL function the content search matches a compressed payload with; see
# ``_payload_matcher``.
_PAYLOAD_SQL_FUNCTION = "mcc_websearch_match"
# ``input_json`` (0.37 MB) and ``provider_config_json`` (0.99 MB) stay plain:
# compressed they measured 0.36 MB smaller together, and an older version would
# show a converted one as empty.

# History conversion (7.77.0); see ``_run_history_conversion``. One JSON
# document in ``search_log_meta``, written in the same transaction as the rows
# each step changes, so a step either happened with its bookkeeping or not at
# all. Versioned name per the marker rule.
_HISTORY_CONVERSION_KEY = "payload_conversion_v1"
# Writer time one step may take before it commits and looks at the queue
# again: the longest a search's row can wait behind the conversion.
_HISTORY_STEP_SECONDS = 0.25
# Rows read per query inside a step. A payload can be 2 MB, so a few at a
# time; the step itself ends on the time budget above, never on a row count.
_HISTORY_FETCH_ROWS = 4
# The longest the conversion keeps the writer's idle branch before it polls
# the queue once more.
_HISTORY_IDLE_SLICE_SECONDS = 5.0
# At most one progress line per this many seconds.
_HISTORY_PROGRESS_LOG_SECONDS = 300.0
# ``PRAGMA incremental_vacuum(N)`` step bounds, the request log's: a step adapts
# N to fit ``_HISTORY_STEP_SECONDS``, at most doubling from one to the next.
_SPACE_STEP_PAGES_MIN = 16
_SPACE_STEP_PAGES_START = 256
_SPACE_STEP_PAGES_MAX = 1_024
# Retried after this long when another process held the write lock.
_HISTORY_RETRY_SECONDS = 60.0


@dataclass(frozen=True, slots=True)
class _PayloadCapture:
    stored_json: str | None
    original_chars: int
    sha256: str | None


_SCHEMA = """
CREATE TABLE IF NOT EXISTS search_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_epoch REAL NOT NULL,
    ts_iso TEXT NOT NULL,
    provider TEXT NOT NULL,
    key_index INTEGER NOT NULL,
    key_label TEXT NOT NULL,
    query TEXT NOT NULL,
    results_count INTEGER NOT NULL,
    duration_ms REAL NOT NULL,
    status TEXT NOT NULL,
    error_kind TEXT,
    error_message TEXT,
    cost_usd REAL,
    route_id TEXT,
    attempt_number INTEGER NOT NULL DEFAULT 1,
    input_json TEXT,
    output_json TEXT,
    provider_config_json TEXT,
    input_chars INTEGER,
    output_chars INTEGER,
    input_sha256 TEXT,
    output_sha256 TEXT,
    content_captured INTEGER NOT NULL DEFAULT 0,
    chain_position INTEGER,
    outcome TEXT,
    failure_kind TEXT,
    tries_json TEXT,
    tool_kind TEXT DEFAULT 'web_search',
    door TEXT,
    http_status INTEGER,
    empty_results INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS search_route_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    route_id TEXT NOT NULL UNIQUE,
    ts_epoch REAL NOT NULL,
    ts_iso TEXT NOT NULL,
    query TEXT NOT NULL,
    primary_provider TEXT NOT NULL,
    terminal_provider TEXT NOT NULL,
    provider_path TEXT NOT NULL,
    attempt_count INTEGER NOT NULL,
    fallback_used INTEGER NOT NULL,
    duration_ms REAL NOT NULL,
    status TEXT NOT NULL,
    results_count INTEGER NOT NULL,
    cost_usd REAL,
    error_kind TEXT,
    error_message TEXT,
    door TEXT,
    skipped_count INTEGER NOT NULL DEFAULT 0,
    key_rotations INTEGER NOT NULL DEFAULT 0,
    empty_fallback_count INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS search_log_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_search_log_ts ON search_log (ts_epoch);
CREATE INDEX IF NOT EXISTS idx_search_log_provider_ts ON search_log (provider, ts_epoch);
CREATE INDEX IF NOT EXISTS idx_search_route_log_ts
    ON search_route_log (ts_epoch);
CREATE INDEX IF NOT EXISTS idx_search_route_log_terminal_ts
    ON search_route_log (terminal_provider, ts_epoch);
"""

_POST_MIGRATION_SCHEMA = """
CREATE INDEX IF NOT EXISTS idx_search_log_route_id ON search_log (route_id);
CREATE INDEX IF NOT EXISTS idx_search_log_ts_outcome ON search_log (ts_epoch, outcome);
"""

#: The search-chain attempt columns (7.112.0). Nullable, ALTER-only, NULL on
#: every row a search without ``WEB_SEARCH_CHAIN`` writes (III.8: NULL is "not
#: measured"). Each is added by :func:`_initialize_schema` behind a
#: ``PRAGMA table_info`` guard, so a database an older version created -- or
#: one a kill left between two ALTERs -- is completed on the next open.
_CHAIN_ATTEMPT_COLUMNS: tuple[tuple[str, str], ...] = (
    ("chain_position", "INTEGER"),
    ("outcome", "TEXT"),
    ("failure_kind", "TEXT"),
    ("tries_json", "TEXT"),
)

#: Additive attempt telemetry columns (8.34.0, III.8).
_ATTEMPT_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("tool_kind", "TEXT DEFAULT 'web_search'"),
    ("door", "TEXT"),
    ("http_status", "INTEGER"),
    ("empty_results", "INTEGER NOT NULL DEFAULT 0"),
)

#: Additive logical-route telemetry columns (8.34.0, III.8).
_ROUTE_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("door", "TEXT"),
    ("skipped_count", "INTEGER NOT NULL DEFAULT 0"),
    ("key_rotations", "INTEGER NOT NULL DEFAULT 0"),
    ("empty_fallback_count", "INTEGER NOT NULL DEFAULT 0"),
)

#: The INSERT column list, in :func:`_row_tuple` order. The statement and its
#: placeholders are generated from this one tuple, so the two cannot drift
#: (III.8: 43 columns once met 42 placeholders).
_INSERT_COLUMNS: tuple[str, ...] = (
    "ts_epoch",
    "ts_iso",
    "provider",
    "key_index",
    "key_label",
    "query",
    "results_count",
    "duration_ms",
    "status",
    "error_kind",
    "error_message",
    "cost_usd",
    "route_id",
    "attempt_number",
    "input_json",
    "output_json",
    "provider_config_json",
    "input_chars",
    "output_chars",
    "input_sha256",
    "output_sha256",
    "content_captured",
    *(name for name, _type in _CHAIN_ATTEMPT_COLUMNS),
    *(name for name, _type in _ATTEMPT_MIGRATION_COLUMNS),
)

_INSERT_SQL = (
    f"INSERT INTO search_log ({', '.join(_INSERT_COLUMNS)})"
    f" VALUES ({', '.join('?' for _ in _INSERT_COLUMNS)})"
)

#: ``status`` of a chain entry that was not attempted (paused, not configured,
#: stepped over while its keys cool down). Kept out of every success/error
#: count, so the stats count exactly what they counted before 7.112.0.
SKIPPED_STATUS = "skipped"
_STATUS_POSITION = _INSERT_COLUMNS.index("status")
_PROVIDER_POSITION = _INSERT_COLUMNS.index("provider")
_TOOL_KIND_POSITION = _INSERT_COLUMNS.index("tool_kind")
#: Set in ``search_log_meta`` by the first skipped row ever written. Until it
#: exists no row can be skipped, so the aggregates run exactly the SQL they
#: ran before 7.112.0 -- no extra predicate, no cost -- and a database no
#: chain ever wrote to is read exactly as before.
_SKIPPED_ROWS_KEY = "chain_skipped_rows_v1"
#: Set in ``search_log_meta`` when any ``web_fetch`` row exists in ``search_log``.
_WEBFETCH_ROWS_KEY = "webfetch_rows_v1"
#: Set in ``search_log_meta`` when a scan of ``search_log`` found no
#: ``web_fetch`` row. The scan costs 1.155 s and 32.5 MB on a populated
#: database, and until 8.86.25 its negative result was not recorded, so every
#: reader connection paid it again (``_initialize_schema``). Recording it is
#: safe because a later ``web_fetch`` row sets ``_WEBFETCH_ROWS_KEY`` in the
#: same transaction as the insert (``_insert_rows``), and that positive marker
#: is tested first -- this one only suppresses a repeat of a probe that already
#: proved nothing was there.
_WEBFETCH_PROBE_KEY = "webfetch_probe_v1"
_MARK_SKIPPED_ROWS_SQL = (
    "INSERT OR IGNORE INTO search_log_meta (key, value) VALUES (?, '1')"
)

_INSERT_ROUTE_SQL = """
INSERT INTO search_route_log (
    route_id, ts_epoch, ts_iso, query, primary_provider, terminal_provider,
    provider_path, attempt_count, fallback_used, duration_ms, status,
    results_count, cost_usd, error_kind, error_message,
    door, skipped_count, key_rotations, empty_fallback_count
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

_PRUNE_SQL = """
DELETE FROM search_log
WHERE id NOT IN (SELECT id FROM search_log ORDER BY id DESC LIMIT ?)
"""

_PRUNE_ROUTES_SQL = """
DELETE FROM search_route_log
WHERE id NOT IN (SELECT id FROM search_route_log ORDER BY id DESC LIMIT ?)
"""

# One logical route writes one row here but >=1 rows into ``search_log`` (an
# extra row per fallback hop), so the attempt table reaches ``max_rows`` first.
# Pruning both to the same row count would leave routes summarizing a window
# whose attempt detail is already gone -- and the admin dashboard renders the
# route and attempt tables side by side as if they covered the same period.
# Trim routes back to the window the surviving attempts still cover.
_PRUNE_ORPHAN_ROUTES_SQL = """
DELETE FROM search_route_log
WHERE (SELECT COUNT(*) FROM search_log) > 0
  AND ts_epoch < (SELECT MIN(ts_epoch) FROM search_log)
"""

_REQUEST_COLUMNS = (
    "id, ts_epoch, ts_iso, provider, key_index, key_label, query, results_count,"
    " duration_ms, status, error_kind, error_message, cost_usd, route_id,"
    " attempt_number, input_chars, output_chars, input_sha256, output_sha256,"
    " content_captured,"
    # 7.113.0: the search chain's four columns (7.112.0), read for the
    # Analytics table and its ladder. NULL on every row a search without a
    # chain wrote, and on every row from before 7.112.0.
    " chain_position, outcome, failure_kind, tries_json,"
    " tool_kind, door, http_status, empty_results"
)

_REQUEST_DETAIL_COLUMNS = (
    f"{_REQUEST_COLUMNS}, input_json, output_json, provider_config_json"
)

_ROUTE_COLUMNS = (
    "id, route_id, ts_epoch, ts_iso, query, primary_provider, terminal_provider,"
    " provider_path, attempt_count, fallback_used, duration_ms, status,"
    " results_count, cost_usd, error_kind, error_message,"
    " door, skipped_count, key_rotations, empty_fallback_count"
)


def default_websearch_db_path() -> Path:
    """Default analytics database path: ``~/.mcc/logs/websearch.db``."""

    return config_dir_path() / LOGS_DIRNAME / WEBSEARCH_DB_FILENAME


class _Control:
    """Writer-thread control message: drain barrier (``clear=False``) or clear."""

    __slots__ = ("clear", "deleted", "done")

    def __init__(self, *, clear: bool) -> None:
        self.clear = clear
        self.done = threading.Event()
        self.deleted = 0


class WebSearchLogStore:
    """Durable per-search usage log with rollup stats.

    ``record`` never blocks the caller (records are dropped with a warning
    when the queue is full). ``close`` drains pending records before the
    writer stops. Instances are safe to share across threads.
    """

    def __init__(
        self,
        db_path: Path | None = None,
        *,
        max_rows: int = _DEFAULT_MAX_ROWS,
        queue_cap: int = _QUEUE_CAP,
        prune_every: int = _PRUNE_EVERY_INSERTS,
        capture_content: bool = True,
        max_content_chars: int = _DEFAULT_MAX_CONTENT_CHARS,
    ) -> None:
        self._db_path = db_path if db_path is not None else default_websearch_db_path()
        self._max_rows = max(0, max_rows)
        self._prune_every = max(1, prune_every)
        self._capture_content = capture_content
        self._max_content_chars = max(512, max_content_chars)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._queue: Queue[SearchOutcome | SearchRouteOutcome | _Control] = Queue(
            maxsize=max(1, queue_cap)
        )
        self._state_lock = threading.Lock()
        self._stopping = threading.Event()
        self._closed = False
        self._dropped = 0
        self._inserts_since_prune = 0
        # History conversion state; writer thread only. See
        # ``_run_history_conversion``.
        self._history_done = False
        self._history_retry_at = 0.0
        self._history_announced = False
        self._history_logged_at = 0.0
        self._history_space_mode: int | None = None
        self._space_step_pages = _SPACE_STEP_PAGES_START
        #: F-MEM-4: records a writer session had dequeued and not yet committed;
        #: read by the supervisor to count a crashed batch before restarting.
        self._in_flight_records = 0
        self._writer = threading.Thread(
            target=self._writer_supervisor,
            name="websearch-log-writer",
            daemon=True,
        )
        self._writer.start()

    def writer_health(self) -> dict[str, Any]:
        """Whether the writer is alive, what it has dropped, and its restarts.

        F-MEM-4: additive read beside the request-log writer's health. The
        counters are process-global, like the request-log writer's, so a store
        reopened in the same process still reports them.
        """

        return {
            "writer_alive": bool(self._writer.is_alive()),
            "dropped": self._dropped,
            **websearch_writer_health(),
        }

    def retune(
        self, *, max_rows: int, capture_content: bool, max_content_chars: int
    ) -> None:
        """Adopt a saved configuration without reopening the database.

        Three plain values the writer reads per row and per prune, so a single
        assignment each is the whole change; the writer, its connection and
        every queued record carry on.
        """

        self._max_rows = max(0, int(max_rows))
        self._capture_content = bool(capture_content)
        self._max_content_chars = max(512, int(max_content_chars))

    def __enter__(self) -> WebSearchLogStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @property
    def db_path(self) -> Path:
        return self._db_path

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def dropped(self) -> int:
        """Records discarded because the queue was full."""

        return self._dropped

    @property
    def log_bodies_enabled(self) -> bool:
        """Whether query strings and captured payloads may be surfaced."""

        return _log_bodies_enabled(self._capture_content)

    def record(self, outcome: SearchOutcome) -> bool:
        """Enqueue one provider-attempt outcome."""

        return self._enqueue(outcome)

    def record_route(self, outcome: SearchRouteOutcome) -> bool:
        """Enqueue one logical route outcome."""

        return self._enqueue(outcome)

    def _enqueue(self, outcome: SearchOutcome | SearchRouteOutcome) -> bool:
        with self._state_lock:
            if self._closed:
                return False
            try:
                self._queue.put_nowait(outcome)
            except Full:
                self._dropped += 1
                if self._dropped == 1 or self._dropped % 100 == 0:
                    logger.warning(
                        "websearch analytics queue full; dropped {} record(s) total",
                        self._dropped,
                    )
                return False
            return True

    def flush(self, timeout: float = 5.0) -> None:
        """Block until every queued record has been written."""

        with self._state_lock:
            if self._closed:
                return
        self._send_control(_Control(clear=False), timeout)

    def clear(self, timeout: float = 10.0) -> int:
        """Delete every recorded request; returns the number of rows removed."""

        control = _Control(clear=True)
        self._send_control(control, timeout)
        return control.deleted

    def close(self, timeout: float = 5.0) -> bool:
        """Stop the writer after draining queued records; True when drained."""

        with self._state_lock:
            if self._closed:
                return True
            self._closed = True
            self._stopping.set()
        self._writer.join(timeout)
        return not self._writer.is_alive()

    def stats(
        self,
        period: str = "weekly",
        *,
        provider: str | None = None,
        status: str | None = None,
        door: str | None = None,
        tool_kind: str | None = None,
        route_id: str | None = None,
        empty_only: bool = False,
        q: str | None = None,
        since_epoch: float | None = None,
        until_epoch: float | None = None,
    ) -> dict[str, Any]:
        """Aggregate a consistently filtered row set using ``period`` buckets."""

        if period not in STATS_PERIODS:
            raise ValueError(f"unknown stats period: {period!r}")
        log_bodies_enabled = self.log_bodies_enabled
        routes_applicable = tool_kind != "web_fetch"
        routes_note = (
            "web_fetch executes direct URL fetches without search-chain routing; "
            "showing attempt metrics."
            if not routes_applicable
            else None
        )
        route_where, route_params = _route_filter_where(
            provider=provider,
            status=status,
            door=door,
            tool_kind=tool_kind,
            route_id=route_id,
            empty_only=empty_only,
            q=q,
            since_epoch=since_epoch,
            until_epoch=until_epoch,
        )
        connection = self._connect_reader()
        try:
            attempt_where, attempt_params = _attempt_filter_where(
                provider=provider,
                status=status,
                door=door,
                tool_kind=tool_kind,
                route_id=route_id,
                empty_only=empty_only,
                q=q,
                since_epoch=since_epoch,
                until_epoch=until_epoch,
                counted_only=_may_hold_skipped_rows(connection),
                has_webfetch=_may_hold_webfetch_rows(connection),
            )
            attempts = _attempt_stats(connection, attempt_where, attempt_params, period)
            attempts["top_queries"] = (
                _top_queries(connection, attempt_where, attempt_params)
                if log_bodies_enabled
                else []
            )
            routes = _route_stats(
                connection,
                route_where,
                route_params,
                period,
                routes_applicable=routes_applicable,
                routes_note=routes_note,
            )
            lifetime = _lifetime_stats(connection)
        finally:
            _close_reader(connection)
        route_window = routes["window"]
        attempt_window = attempts["window"]
        filters_out: dict[str, Any] = {
            "provider": provider,
            "status": status,
            "q": q,
            "since_epoch": since_epoch,
            "until_epoch": until_epoch,
        }
        if door is not None:
            filters_out["door"] = door
        if tool_kind is not None:
            filters_out["tool_kind"] = tool_kind
        if route_id is not None:
            filters_out["route_id"] = route_id
        if empty_only:
            filters_out["empty_only"] = True
        return {
            "period": period,
            "filters": filters_out,
            "window": {
                "since_epoch": (
                    since_epoch
                    if since_epoch is not None
                    else (
                        route_window["since_epoch"]
                        if route_window["since_epoch"] is not None
                        else attempt_window["since_epoch"]
                    )
                ),
                "until_epoch": (
                    until_epoch
                    if until_epoch is not None
                    else (
                        route_window["until_epoch"]
                        if route_window["until_epoch"] is not None
                        else attempt_window["until_epoch"]
                    )
                ),
            },
            "dropped_records": self.dropped,
            "capture_content": self._capture_content,
            "log_bodies_enabled": log_bodies_enabled,
            "max_content_chars": self._max_content_chars,
            "retention_max_rows": self._max_rows,
            "routes_applicable": routes_applicable,
            "routes_note": routes_note,
            # Compatibility aliases: these remain provider-attempt metrics.
            "totals": attempts["totals"],
            "by_provider": attempts["by_provider"],
            "by_key": attempts["by_key"],
            "series": attempts["series"],
            "top_errors": attempts["top_errors"],
            # Rich breakdown dimensions (8.78.0 parity).
            "by_door": attempts["by_door"],
            "by_tool_kind": attempts["by_tool_kind"],
            "by_error_kind": attempts["by_error_kind"],
            "by_http_status": attempts["by_http_status"],
            "top_domains": attempts["top_domains"],
            "top_queries": attempts["top_queries"],
            "lifetime": lifetime,
            # Explicit layers for new clients.
            "attempts": attempts,
            "routes": routes,
            "last_route": routes["last_route"],
        }

    def requests(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        provider: str | None = None,
        status: str | None = None,
        door: str | None = None,
        tool_kind: str | None = None,
        route_id: str | None = None,
        empty_only: bool = False,
        q: str | None = None,
        since_epoch: float | None = None,
        until_epoch: float | None = None,
        include_content: bool = False,
    ) -> dict[str, Any]:
        """Page recorded requests (newest first) with optional filters."""

        limit = min(max(1, limit), _MAX_LIMIT)
        offset = max(0, offset)
        connection = self._connect_reader()
        try:
            where, params = _attempt_filter_where(
                provider=provider,
                status=status,
                door=door,
                tool_kind=tool_kind,
                route_id=route_id,
                empty_only=empty_only,
                q=q,
                since_epoch=since_epoch,
                until_epoch=until_epoch,
                has_webfetch=_may_hold_webfetch_rows(connection),
            )
            total = connection.execute(
                f"SELECT COUNT(*) FROM search_log {where}", params
            ).fetchone()[0]
            columns = _REQUEST_DETAIL_COLUMNS if include_content else _REQUEST_COLUMNS
            redact_bodies = not self.log_bodies_enabled
            items = [
                _attempt_dict(row, redact_bodies=redact_bodies)
                for row in connection.execute(
                    f"SELECT {columns} FROM search_log {where}"
                    " ORDER BY ts_epoch DESC, id DESC LIMIT ? OFFSET ?",
                    (*params, limit, offset),
                ).fetchall()
            ]
        finally:
            _close_reader(connection)
        return {"total": int(total), "limit": limit, "offset": offset, "items": items}

    def routes(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        provider: str | None = None,
        status: str | None = None,
        door: str | None = None,
        tool_kind: str | None = None,
        q: str | None = None,
        since_epoch: float | None = None,
        until_epoch: float | None = None,
        fallback_only: bool = False,
        empty_only: bool = False,
    ) -> dict[str, Any]:
        """Page logical search routes (newest first) with optional filters."""

        limit = min(max(1, limit), _MAX_LIMIT)
        offset = max(0, offset)
        routes_applicable = tool_kind != "web_fetch"
        routes_note = (
            "web_fetch executes direct URL fetches without search-chain routing."
            if not routes_applicable
            else None
        )
        where, params = _route_filter_where(
            provider=provider,
            status=status,
            door=door,
            tool_kind=tool_kind,
            q=q,
            since_epoch=since_epoch,
            until_epoch=until_epoch,
            fallback_only=fallback_only,
            empty_only=empty_only,
        )
        redact_bodies = not self.log_bodies_enabled
        connection = self._connect_reader()
        try:
            total = connection.execute(
                f"SELECT COUNT(*) FROM search_route_log {where}", params
            ).fetchone()[0]
            items = [
                _route_dict(row, redact_bodies=redact_bodies)
                for row in connection.execute(
                    f"SELECT {_ROUTE_COLUMNS} FROM search_route_log {where}"
                    " ORDER BY ts_epoch DESC, id DESC LIMIT ? OFFSET ?",
                    (*params, limit, offset),
                ).fetchall()
            ]
        finally:
            _close_reader(connection)
        return {
            "total": int(total),
            "limit": limit,
            "offset": offset,
            "items": items,
            "routes_applicable": routes_applicable,
            "routes_note": routes_note,
        }

    def iter_export_rows(
        self,
        *,
        columns: list[str],
        include_content: bool,
        provider: str | None = None,
        status: str | None = None,
        door: str | None = None,
        tool_kind: str | None = None,
        route_id: str | None = None,
        empty_only: bool = False,
        q: str | None = None,
        since_epoch: float | None = None,
        until_epoch: float | None = None,
        page_size: int = 1_000,
    ) -> Iterator[dict[str, Any]]:
        """Yield every matching attempt for an export, bypassing the 500-row cap.

        Keyset-paginates over ``(ts_epoch, id)`` so a full export stays O(n),
        and keeps one reader connection open (closed in ``finally`` so a
        generator abandoned mid-stream leaks nothing). Decodes captured
        ``input_json``/``output_json``/``provider_config_json`` when
        ``include_content`` is true.
        """
        # Keyset pagination needs ts_epoch + id; _attempt_dict needs
        # content_captured unconditionally. Force-include all three.
        required = {"ts_epoch", "id", "content_captured"}
        select_columns = list(columns)
        for column in required:
            if column not in select_columns:
                select_columns.append(column)
        # The registry's decoded names ("input"/"output"/"provider_config")
        # are not DB columns; the stored JSON lives in the *_json columns and
        # _attempt_dict renames them back to the decoded names on yield.
        select = ", ".join(
            f"{_EXPORT_JSON_COLUMNS.get(column, column)} AS {column}"
            if column in _EXPORT_JSON_COLUMNS
            else column
            for column in select_columns
        )
        connection = self._connect_reader()
        try:
            where, params = _attempt_filter_where(
                provider=provider,
                status=status,
                door=door,
                tool_kind=tool_kind,
                route_id=route_id,
                empty_only=empty_only,
                q=q,
                since_epoch=since_epoch,
                until_epoch=until_epoch,
                has_webfetch=_may_hold_webfetch_rows(connection),
            )
            redact_bodies = not self.log_bodies_enabled
            cursor: tuple[float, int] | None = None
            while True:
                page_where = where
                page_params: list[Any] = list(params)
                if cursor is not None:
                    last_ts, last_id = cursor
                    page_where = f"{where}{' AND' if where else 'WHERE'}"
                    page_where += " (ts_epoch, id) < (?, ?)"
                    page_params.extend([last_ts, last_id])
                rows = connection.execute(
                    f"SELECT {select} FROM search_log {page_where}"
                    " ORDER BY ts_epoch DESC, id DESC LIMIT ?",
                    (*page_params, page_size),
                ).fetchall()
                if not rows:
                    return
                for row in rows:
                    yield _attempt_dict(row, redact_bodies=redact_bodies)
                cursor = (float(rows[-1]["ts_epoch"]), int(rows[-1]["id"]))
        finally:
            _close_reader(connection)

    def iter_export_aggregates(
        self,
        *,
        select: str,
        names: list[str],
        group_by: list[str],
        provider: str | None = None,
        status: str | None = None,
        door: str | None = None,
        tool_kind: str | None = None,
        route_id: str | None = None,
        empty_only: bool = False,
        q: str | None = None,
        since_epoch: float | None = None,
        until_epoch: float | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield the aggregated (grouped) websearch records for an export."""
        connection = self._connect_reader()
        try:
            where, params = _attempt_filter_where(
                provider=provider,
                status=status,
                door=door,
                tool_kind=tool_kind,
                route_id=route_id,
                empty_only=empty_only,
                q=q,
                since_epoch=since_epoch,
                until_epoch=until_epoch,
                counted_only=_may_hold_skipped_rows(connection),
                has_webfetch=_may_hold_webfetch_rows(connection),
            )
            group_sql = ", ".join(group_by)
            order_sql = ", ".join(group_by)
            sql = (
                f"SELECT {select} FROM search_log {where}"
                f" GROUP BY {group_sql} ORDER BY {order_sql}"
            )
            for row in connection.execute(sql, params).fetchall():
                yield {name: row[name] for name in names}
        finally:
            _close_reader(connection)

    def request(self, request_id: int) -> dict[str, Any] | None:
        """Return one provider-attempt record with captured I/O and configuration."""

        connection = self._connect_reader()
        try:
            row = connection.execute(
                f"SELECT {_REQUEST_DETAIL_COLUMNS} FROM search_log WHERE id = ?",
                (request_id,),
            ).fetchone()
        finally:
            _close_reader(connection)
        return (
            _attempt_dict(row, redact_bodies=not self.log_bodies_enabled)
            if row is not None
            else None
        )

    def _send_control(self, control: _Control, timeout: float) -> None:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("websearch log store is closed")
            try:
                self._queue.put(control, timeout=timeout)
            except Full:
                raise TimeoutError("websearch log writer is busy") from None
        if not control.done.wait(timeout):
            raise TimeoutError("websearch log writer did not acknowledge in time")

    def _writer_supervisor(self) -> None:
        """Keep one writer session running for the life of the store (F-MEM-4).

        Before this `_writer_main` was the thread's whole body: an exception it
        did not expect ended the daemon thread after one log line, and every
        later record was accepted into a queue nobody drained -- the same
        silent, permanent loss the request-log writer's supervisor (8.86.1)
        removed. Each crash is counted (with the batch it lost) and the session
        restarts under the same bounded-restart window; exhausted or during
        shutdown, the writer parks and `writer_health` reports it.
        """

        restarts: list[float] = []
        while True:
            try:
                self._writer_main()
                return
            except BaseException as exc:
                # Deliberately BaseException: a daemon thread that dies on
                # anything it did not expect is the defect this method exists
                # to remove.
                now = time.monotonic()
                restarts = [
                    moment
                    for moment in restarts
                    if now - moment <= _WRITER_RESTART_WINDOW_SECONDS
                ]
                rows = self._in_flight_records
                self._in_flight_records = 0
                text = _note_websearch_writer_error(exc, rows=rows, batch=rows > 0)
                if self._stopping.is_set() or self._closed:
                    logger.debug(
                        "websearch analytics writer stopped during shutdown: {}",
                        text,
                    )
                    return
                if len(restarts) >= _WRITER_MAX_RESTARTS:
                    _note_websearch_writer_parked()
                    logger.error(
                        "websearch analytics writer stopped after {} restarts in "
                        "{:.0f} s: searches are no longer being logged (last "
                        "error: {}).",
                        _WRITER_MAX_RESTARTS,
                        _WRITER_RESTART_WINDOW_SECONDS,
                        text,
                    )
                    return
                restarts.append(now)
                _note_websearch_writer_restart()
                logger.warning(
                    "websearch analytics writer crashed and will restart "
                    "({} of {} restarts in {:.0f} s): {}",
                    len(restarts),
                    _WRITER_MAX_RESTARTS,
                    _WRITER_RESTART_WINDOW_SECONDS,
                    text,
                )

    def _writer_main(self) -> None:
        connection = self._connect_writer()
        try:
            while True:
                batch = self._collect_batch()
                if batch:
                    self._in_flight_records = sum(
                        1 for item in batch if not isinstance(item, _Control)
                    )
                    self._write_batch(connection, batch)
                    self._in_flight_records = 0
                elif self._stopping.is_set():
                    return
                else:
                    # Nothing to write: one bounded step at a time, back to
                    # the queue the moment a record or a close arrives.
                    self._run_history_conversion(connection)
        finally:
            connection.close()

    def _connect_writer(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._db_path)
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=NORMAL")
            connection.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")
            _ensure_auto_vacuum(connection)
            _initialize_schema(connection)
        except BaseException:
            connection.close()
            raise
        return connection

    def _collect_batch(
        self,
    ) -> list[SearchOutcome | SearchRouteOutcome | _Control]:
        try:
            first = self._queue.get(timeout=_POLL_SECONDS)
        except Empty:
            return []
        items: list[SearchOutcome | SearchRouteOutcome | _Control] = [first]
        while len(items) < _BATCH_SIZE:
            try:
                items.append(self._queue.get_nowait())
            except Empty:
                break
        return items

    def _write_batch(
        self,
        connection: sqlite3.Connection,
        items: list[SearchOutcome | SearchRouteOutcome | _Control],
    ) -> None:
        attempt_rows: list[tuple[object, ...]] = []
        route_rows: list[tuple[object, ...]] = []
        for item in items:
            if isinstance(item, _Control):
                self._insert_rows(connection, attempt_rows, route_rows)
                attempt_rows = []
                route_rows = []
                if item.clear:
                    item.deleted = self._clear_rows(connection)
                item.done.set()
            elif isinstance(item, SearchRouteOutcome):
                route_rows.append(
                    _route_row_tuple(item, capture_content=self._capture_content)
                )
            else:
                attempt_rows.append(
                    _row_tuple(
                        item,
                        capture_content=self._capture_content,
                        max_content_chars=self._max_content_chars,
                    )
                )
        self._insert_rows(connection, attempt_rows, route_rows)

    def _insert_rows(
        self,
        connection: sqlite3.Connection,
        attempt_rows: list[tuple[object, ...]],
        route_rows: list[tuple[object, ...]],
    ) -> None:
        if not attempt_rows and not route_rows:
            return
        try:
            if attempt_rows:
                connection.executemany(_INSERT_SQL, attempt_rows)
                if any(row[_STATUS_POSITION] == SKIPPED_STATUS for row in attempt_rows):
                    # In the same transaction as the row: from now on the
                    # aggregates leave skipped rows out (see ``_counts_skipped``).
                    connection.execute(_MARK_SKIPPED_ROWS_SQL, (_SKIPPED_ROWS_KEY,))
                if any(
                    row[_PROVIDER_POSITION] == "web_fetch"
                    or row[_TOOL_KIND_POSITION] == "web_fetch"
                    for row in attempt_rows
                ):
                    connection.execute(_MARK_SKIPPED_ROWS_SQL, (_WEBFETCH_ROWS_KEY,))
            if route_rows:
                connection.executemany(_INSERT_ROUTE_SQL, route_rows)
            connection.commit()
        except Exception:
            connection.rollback()
            logger.exception(
                "websearch analytics insert failed; dropping {} attempt(s) and"
                " {} route(s)",
                len(attempt_rows),
                len(route_rows),
            )
            return
        self._inserts_since_prune += len(attempt_rows) + len(route_rows)
        if self._inserts_since_prune >= self._prune_every:
            self._inserts_since_prune = 0
            self._prune(connection)

    def _clear_rows(self, connection: sqlite3.Connection) -> int:
        cursor = connection.execute("DELETE FROM search_log")
        connection.execute("DELETE FROM search_route_log")
        connection.commit()
        return cursor.rowcount

    def _prune(self, connection: sqlite3.Connection) -> None:
        try:
            connection.execute(_PRUNE_SQL, (self._max_rows,))
            connection.execute(_PRUNE_ROUTES_SQL, (self._max_rows,))
            connection.execute(_PRUNE_ORPHAN_ROUTES_SQL)
            connection.commit()
            # Requires incremental auto-vacuum (see ``_ensure_auto_vacuum``).
            # The pragma yields one row per reclaimed page; an unconsumed
            # cursor leaves the statement suspended after the first step
            # and every prune would reclaim exactly one page while the
            # rest of the freed pages stay on the freelist.
            for _ in connection.execute("PRAGMA incremental_vacuum"):
                pass
            # The pragma's page moves participate in a transaction under
            # Python's implicit-transaction mode; commit them so readers see
            # the reclaimed pages immediately.
            connection.commit()
        except Exception:
            connection.rollback()
            logger.exception("websearch analytics retention prune failed")

    # ------------------------------------------------------ history conversion

    def _run_history_conversion(self, connection: sqlite3.Connection) -> None:
        """Writer thread, idle only: compress the payloads written before 7.77.0.

        Each step is one transaction that carries its bookkeeping
        (``_HISTORY_CONVERSION_KEY``), so a kill between any two statements
        leaves the database consistent and the walk resumes where the last
        committed step ended. A payload is replaced only once its compressed
        form has been read back by the reader's own decoder as exactly the
        bytes it replaces; anything else stays as it was and is counted. The
        pages this frees go back to the filesystem a few at a time, only when
        the database's ``auto_vacuum`` is incremental. A step stops on a time
        budget, and the slice the moment a record, a flush or a close arrives.
        """
        if self._history_done or time.monotonic() < self._history_retry_at:
            return
        try:
            deadline = time.monotonic() + _HISTORY_IDLE_SLICE_SECONDS
            while (
                self._queue.empty()
                and not self._stopping.is_set()
                and time.monotonic() < deadline
            ):
                if not self._history_step(connection):
                    break
        except sqlite3.Error as exc:
            with contextlib.suppress(sqlite3.Error):
                connection.rollback()
            # Another process may hold the write lock for longer than the busy
            # timeout. Nothing is lost by trying again later.
            logger.warning("Websearch log history conversion paused: {}", exc)
            self._history_retry_at = time.monotonic() + _HISTORY_RETRY_SECONDS

    @staticmethod
    def _new_history_state(connection: sqlite3.Connection) -> dict[str, Any]:
        page_size = int(connection.execute("PRAGMA page_size").fetchone()[0])
        page_count = int(connection.execute("PRAGMA page_count").fetchone()[0])
        return {
            "started_at": time.time(),
            "page_size": page_size,
            "bytes_at_start": page_count * page_size,
            # Pages already free before the conversion freed any: never
            # handed back by it (they are not its own to give).
            "freelist_at_start": _freelist_count(connection),
            "payloads": {
                "through": 0,
                "end": None,
                "converted": 0,
                "kept": 0,
                "failed": 0,
                "bytes_before": 0,
                "bytes_after": 0,
                "done_at": None,
            },
            "freed_pages": 0,
            "returned_pages": 0,
            "done_at": None,
            "bytes_at_end": None,
        }

    def _load_history_state(self, connection: sqlite3.Connection) -> dict[str, Any]:
        row = connection.execute(
            "SELECT value FROM search_log_meta WHERE key = ?",
            (_HISTORY_CONVERSION_KEY,),
        ).fetchone()
        if row is not None:
            with contextlib.suppress(ValueError, TypeError):
                state = json.loads(row[0])
                if isinstance(state, dict) and isinstance(state.get("payloads"), dict):
                    return state
        return self._new_history_state(connection)

    @staticmethod
    def _save_history_state(
        connection: sqlite3.Connection, state: dict[str, Any]
    ) -> None:
        connection.execute(
            "INSERT INTO search_log_meta (key, value) VALUES (?, ?)"
            " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (_HISTORY_CONVERSION_KEY, json.dumps(state, sort_keys=True)),
        )

    def _history_step(self, connection: sqlite3.Connection) -> bool:
        """One bounded step; False when there is nothing to do now."""
        state = self._load_history_state(connection)
        if state.get("done_at") is not None:
            self._history_done = True
            return False
        if not self._history_announced:
            self._history_announced = True
            self._history_logged_at = time.monotonic()
            # Silent when there is nothing to convert: a new database, or one
            # every row of which this version wrote.
            if connection.execute(
                "SELECT 1 FROM search_log WHERE id > ?"
                " AND typeof(output_json) = 'text' LIMIT 1",
                (int(state["payloads"]["through"] or 0),),
            ).fetchone():
                logger.info(
                    "Websearch log history conversion {}: older search results"
                    " are compressed in the background, each checked before it"
                    " is replaced ({:.2f} GB on disk)",
                    "resumed" if int(state["payloads"]["through"] or 0) else "started",
                    int(state["bytes_at_start"]) / 1e9,
                )
        progressed = False
        if state["payloads"]["done_at"] is None:
            progressed = self._convert_payload_step(connection)
        if self._queue.empty() and self._return_space_step(connection):
            progressed = True
        state = self._load_history_state(connection)
        if state["payloads"]["done_at"] is not None and not self._space_owed(
            connection, state
        ):
            self._finish_history(connection)
            return False
        self._log_history_progress(state)
        return progressed

    def _convert_payload_step(self, connection: sqlite3.Connection) -> bool:
        """Turn the next plain ``output_json`` values into the envelope; one transaction."""
        budget_end = time.perf_counter() + _HISTORY_STEP_SECONDS
        connection.execute("BEGIN IMMEDIATE")
        try:
            state = self._load_history_state(connection)
            phase = state["payloads"]
            if phase["end"] is None:
                phase["end"] = int(
                    connection.execute(
                        "SELECT COALESCE(MAX(id), 0) FROM search_log"
                    ).fetchone()[0]
                )
            freelist_before = _freelist_count(connection)
            cursor = int(phase["through"])
            updates: list[tuple[bytes, int]] = []
            finished = False
            while True:
                rows = connection.execute(
                    "SELECT id, CASE WHEN typeof(output_json) = 'text'"
                    " THEN CAST(output_json AS BLOB) END FROM search_log"
                    " WHERE id > ? ORDER BY id LIMIT ?",
                    (cursor, _HISTORY_FETCH_ROWS),
                ).fetchall()
                if not rows:
                    finished = True
                    break
                for row in rows:
                    cursor = int(row[0])
                    if row[1] is not None:
                        original = bytes(row[1])
                        envelope = _payload_envelope(original)
                        if envelope is None:
                            phase["kept"] += 1
                        elif not _reads_back(envelope, original):
                            phase["failed"] += 1
                        else:
                            updates.append((envelope, cursor))
                            phase["converted"] += 1
                            phase["bytes_before"] += len(original)
                            phase["bytes_after"] += len(envelope)
                    if time.perf_counter() >= budget_end:
                        break
                # At least one row per step, however slow, so the walk always
                # moves; then the budget decides.
                if time.perf_counter() >= budget_end:
                    break
            if updates:
                connection.executemany(
                    "UPDATE search_log SET output_json = ? WHERE id = ?", updates
                )
            phase["through"] = cursor
            if finished:
                phase["done_at"] = time.time()
            state["freed_pages"] = int(state["freed_pages"]) + max(
                0, _freelist_count(connection) - freelist_before
            )
            self._save_history_state(connection, state)
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        if finished and phase["failed"]:
            logger.warning(
                "Websearch log history conversion left {} search results as they"
                " were: their compressed form did not read back as the same bytes",
                phase["failed"],
            )
        return True

    def _space_owed(self, connection: sqlite3.Connection, state: dict[str, Any]) -> int:
        """Pages the conversion freed that are not handed back yet.

        Never more than the freelist holds above what it held before the
        conversion freed anything, and zero when the database cannot hand
        pages back without a full rewrite (``auto_vacuum`` not incremental).
        """
        if self._history_space_mode is None:
            self._history_space_mode = int(
                connection.execute("PRAGMA auto_vacuum").fetchone()[0]
            )
            if self._history_space_mode != 2:
                logger.info(
                    "Websearch log auto_vacuum is not incremental: the space the"
                    " conversion frees stays inside the file for new rows"
                )
        if self._history_space_mode != 2:
            return 0
        owed = int(state["freed_pages"]) - int(state["returned_pages"])
        above = _freelist_count(connection) - int(state["freelist_at_start"])
        return max(0, min(owed, above))

    def _return_space_step(self, connection: sqlite3.Connection) -> bool:
        """Hand a few freed pages back to the filesystem; one transaction.

        A step is sized to fit ``_HISTORY_STEP_SECONDS``, adapting to how long
        the last one took. In WAL mode the file itself shrinks at the next
        automatic checkpoint; nothing here forces one.
        """
        state = self._load_history_state(connection)
        converting = state["payloads"]["done_at"] is None
        owed = self._space_owed(connection, state)
        if owed <= 0 or (converting and owed < self._space_step_pages):
            return False
        connection.execute("BEGIN IMMEDIATE")
        try:
            # Again under the write lock: what was owed a moment ago may have
            # been handed back by a retention prune since.
            state = self._load_history_state(connection)
            owed = self._space_owed(connection, state)
            if owed <= 0:
                connection.commit()
                return False
            pages = min(self._space_step_pages, owed)
            before = _freelist_count(connection)
            started = time.perf_counter()
            connection.execute(f"PRAGMA incremental_vacuum({int(pages)})").fetchall()
            elapsed = time.perf_counter() - started
            returned = max(0, before - _freelist_count(connection))
            state["returned_pages"] = int(state["returned_pages"]) + returned
            self._save_history_state(connection, state)
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        if elapsed > 0:
            scaled = min(pages * 2, int(pages * _HISTORY_STEP_SECONDS / elapsed))
            self._space_step_pages = max(
                _SPACE_STEP_PAGES_MIN, min(_SPACE_STEP_PAGES_MAX, scaled)
            )
        return returned > 0

    def _finish_history(self, connection: sqlite3.Connection) -> None:
        connection.execute("BEGIN IMMEDIATE")
        try:
            state = self._load_history_state(connection)
            page_count = int(connection.execute("PRAGMA page_count").fetchone()[0])
            state["bytes_at_end"] = page_count * int(state["page_size"])
            state["done_at"] = time.time()
            self._save_history_state(connection, state)
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        self._history_done = True
        phase = state["payloads"]
        if not phase["converted"] and not phase["kept"] and not phase["failed"]:
            return
        logger.info(
            "Websearch log history conversion done in {:.0f} min: {} search results"
            " compressed ({:.2f} GB -> {:.2f} GB), {} left as they were, {} failed"
            " the check; database {:.2f} GB -> {:.2f} GB, {:.2f} GB handed back",
            (state["done_at"] - float(state["started_at"])) / 60,
            phase["converted"],
            int(phase["bytes_before"]) / 1e9,
            int(phase["bytes_after"]) / 1e9,
            phase["kept"],
            phase["failed"],
            int(state["bytes_at_start"]) / 1e9,
            int(state["bytes_at_end"]) / 1e9,
            int(state["returned_pages"]) * int(state["page_size"]) / 1e9,
        )

    def _log_history_progress(self, state: dict[str, Any]) -> None:
        now = time.monotonic()
        if now - self._history_logged_at < _HISTORY_PROGRESS_LOG_SECONDS:
            return
        self._history_logged_at = now
        phase = state["payloads"]
        end = int(phase["end"] or 0)
        percent = min(99, 100 * int(phase["through"]) // end) if end else 0
        logger.info(
            "Websearch log history conversion: {}%, {:.2f} GB handed back so far",
            100 if phase["done_at"] is not None else percent,
            int(state["returned_pages"]) * int(state["page_size"]) / 1e9,
        )

    def _connect_reader(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._db_path)
        decoded_cache = _DecodedPayloadCache()
        _CONNECTION_PAYLOAD_CACHE[id(connection)] = decoded_cache
        try:
            connection.row_factory = sqlite3.Row
            connection.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")
            # Every reader may run the content search, which matches a compressed
            # payload through this function (``_output_matches``); one per
            # connection, so what it remembers lives as long as one call.
            connection.create_function(
                _PAYLOAD_SQL_FUNCTION,
                3,
                _payload_matcher(decoded_cache),
                deterministic=True,
            )
            _initialize_schema(connection)
        except Exception:
            _close_reader(connection)
            raise
        return connection


_shared_lock = threading.Lock()
_shared_store: WebSearchLogStore | None = None
_log_enabled_cache: bool | None = None


def get_shared_store() -> WebSearchLogStore:
    """Lazily created process-wide store (``max_rows`` from settings)."""

    global _shared_store
    with _shared_lock:
        store = _shared_store
        if store is None or store.closed:
            settings = Settings()
            store = WebSearchLogStore(
                max_rows=settings.websearch_log_max_rows,
                capture_content=settings.websearch_log_capture_content,
                max_content_chars=settings.websearch_log_content_max_chars,
            )
            _shared_store = store
        return store


def retune_shared_store(settings: Settings) -> None:
    """Move the process-wide store and switch onto a saved configuration.

    Called by the runtime after an admin apply. Both were read once, at first
    use, and kept: the store's three numbers and ``WEBSEARCH_LOG_ENABLED``. A
    store that is not open yet is left alone -- it is built from the current
    settings on first use -- and nothing is closed.
    """

    global _log_enabled_cache
    with _shared_lock:
        store = _shared_store
        if _log_enabled_cache is not None:
            _log_enabled_cache = bool(settings.websearch_log_enabled)
    if store is None or store.closed:
        return
    store.retune(
        max_rows=settings.websearch_log_max_rows,
        capture_content=settings.websearch_log_capture_content,
        max_content_chars=settings.websearch_log_content_max_chars,
    )


def record_search(outcome: SearchOutcome) -> None:
    """Registry recorder seam: persist one outcome unless logging is disabled.

    Never raises into the search path; failures are logged and dropped.
    """

    try:
        if not _log_enabled():
            return
        get_shared_store().record(outcome)
    except Exception:
        logger.exception("failed to record web search usage")


def record_search_route(outcome: SearchRouteOutcome) -> None:
    """Persist one logical route outcome unless analytics is disabled."""

    try:
        if not _log_enabled():
            return
        get_shared_store().record_route(outcome)
    except Exception:
        logger.exception("failed to record web search route")


def reset_analytics_state() -> None:
    """Close the shared store and drop cached flags (tests/settings reloads)."""

    global _log_enabled_cache, _shared_store
    with _shared_lock:
        store = _shared_store
        _shared_store = None
        _log_enabled_cache = None
    if store is not None:
        store.close()


def _log_enabled() -> bool:
    """``WEBSEARCH_LOG_ENABLED`` (default True), cached at first use."""

    global _log_enabled_cache
    with _shared_lock:
        if _log_enabled_cache is None:
            _log_enabled_cache = Settings().websearch_log_enabled
        return _log_enabled_cache


def _row_tuple(
    outcome: SearchOutcome,
    *,
    capture_content: bool,
    max_content_chars: int,
) -> tuple[object, ...]:
    input_capture = _capture_payload(
        outcome.input_payload,
        capture=capture_content,
        max_chars=max_content_chars,
    )
    output_capture = _capture_payload(
        outcome.output_payload,
        capture=capture_content,
        max_chars=max_content_chars,
    )
    provider_config_json = _bounded_json(
        outcome.provider_config,
        max_chars=_CONFIG_JSON_MAX_CHARS,
    )
    return (
        outcome.ts_epoch,
        outcome.ts_iso,
        outcome.provider,
        outcome.key_index,
        outcome.key_label,
        # The query is search content too. ``WEBSEARCH_LOG_CAPTURE_CONTENT``
        # exists so operators can stop persisting what was searched for, so it
        # has to cover this column as well as the payload JSON -- otherwise the
        # setting silently leaves the most readable part on disk.
        outcome.query[:QUERY_LOG_CHARS] if capture_content else "",
        outcome.results_count,
        outcome.duration_ms,
        outcome.status,
        outcome.error_kind,
        (
            outcome.error_message[:ERROR_MESSAGE_LOG_CHARS]
            if outcome.error_message
            else None
        ),
        outcome.cost_usd,
        outcome.route_id,
        max(1, outcome.attempt_number),
        input_capture.stored_json,
        _stored_output(output_capture.stored_json),
        provider_config_json,
        input_capture.original_chars,
        output_capture.original_chars,
        input_capture.sha256,
        output_capture.sha256,
        int(capture_content),
        # ``_CHAIN_ATTEMPT_COLUMNS``: passed through as given, so a row from a
        # search without a chain stores NULL in each -- never a 0 or "".
        outcome.chain_position,
        outcome.outcome,
        outcome.failure_kind,
        outcome.tries_json,
        outcome.tool_kind or "web_search",
        outcome.door,
        outcome.http_status,
        int(
            bool(outcome.empty_results)
            or (outcome.status == "success" and outcome.results_count == 0)
        ),
    )


def _route_row_tuple(
    outcome: SearchRouteOutcome, *, capture_content: bool
) -> tuple[object, ...]:
    return (
        outcome.route_id,
        outcome.ts_epoch,
        outcome.ts_iso,
        # Withheld with the attempt-row query; see ``_row_tuple``.
        outcome.query[:QUERY_LOG_CHARS] if capture_content else "",
        outcome.primary_provider,
        outcome.terminal_provider,
        _encode_provider_path(outcome.provider_path),
        max(0, outcome.attempt_count),
        int(outcome.fallback_used),
        outcome.duration_ms,
        outcome.status,
        outcome.results_count,
        outcome.cost_usd,
        outcome.error_kind,
        (
            outcome.error_message[:ERROR_MESSAGE_LOG_CHARS]
            if outcome.error_message
            else None
        ),
        outcome.door,
        max(0, outcome.skipped_count),
        max(0, outcome.key_rotations),
        max(0, outcome.empty_fallback_count),
    )


def _row_dict(row: sqlite3.Row) -> dict[str, Any]:
    return dict(zip(row.keys(), row, strict=True))


def _attempt_dict(row: sqlite3.Row, *, redact_bodies: bool = False) -> dict[str, Any]:
    shaped = _row_dict(row)
    shaped["content_captured"] = bool(shaped["content_captured"])
    if "empty_results" in shaped and shaped["empty_results"] is not None:
        shaped["empty_results"] = bool(shaped["empty_results"])
    # The raw columns are *_json; the export path aliases them to the decoded
    # names ("input"/"output"/"provider_config"). Decode whichever shape a
    # query projected.
    for decoded, raw in (
        ("input", "input_json"),
        ("output", "output_json"),
        ("provider_config", "provider_config_json"),
    ):
        if raw in shaped:
            raw_value = shaped.pop(raw)
            shaped[decoded] = (
                None
                if redact_bodies and decoded in {"input", "output"}
                else _decode_json(raw_value)
            )
        elif decoded in shaped:
            shaped[decoded] = (
                None
                if redact_bodies and decoded in {"input", "output"}
                else _decode_json(shaped[decoded])
            )
    if redact_bodies and "query" in shaped:
        shaped["query"] = ""
    return shaped


def _capture_payload(
    payload: Mapping[str, object] | None,
    *,
    capture: bool,
    max_chars: int,
) -> _PayloadCapture:
    if payload is None:
        return _PayloadCapture(None, 0, None)
    serialized = _json_dumps(_sanitize_payload(payload))
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    stored = _bounded_serialized_json(serialized, max_chars) if capture else None
    return _PayloadCapture(stored, len(serialized), digest)


def _bounded_json(
    payload: Mapping[str, object] | None,
    *,
    max_chars: int,
) -> str | None:
    if payload is None:
        return None
    return _bounded_serialized_json(
        _json_dumps(_sanitize_payload(payload)),
        max_chars,
    )


def _bounded_serialized_json(serialized: str, max_chars: int) -> str:
    if len(serialized) <= max_chars:
        return serialized
    if max_chars <= 0:
        return _json_dumps(
            {
                "_truncated": True,
                "original_chars": len(serialized),
                "sha256": hashlib.sha256(serialized.encode("utf-8")).hexdigest(),
                "preview": "",
            }
        )
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    preview_chars = max(0, max_chars - 180)
    envelope = _json_dumps(
        {
            "_truncated": True,
            "original_chars": len(serialized),
            "sha256": digest,
            "preview": serialized[:preview_chars],
        }
    )
    while len(envelope) > max_chars and preview_chars > 0:
        preview_chars = max(0, preview_chars - (len(envelope) - max_chars))
        envelope = _json_dumps(
            {
                "_truncated": True,
                "original_chars": len(serialized),
                "sha256": digest,
                "preview": serialized[:preview_chars],
            }
        )
    return envelope


def _sanitize_payload(value: object, key: str = "") -> object:
    if _is_secret_key(key):
        return _REDACTED
    if isinstance(value, Mapping):
        return {
            str(nested_key): _sanitize_payload(nested_value, str(nested_key))
            for nested_key, nested_value in value.items()
        }
    if isinstance(value, list | tuple):
        return [_sanitize_payload(item) for item in value]
    if value is None or isinstance(value, str | int | float | bool):
        return value
    return str(value)


def _is_secret_key(key: str) -> bool:
    normalized = key.strip().lower().replace("-", "_")
    return normalized in {
        "api_key",
        "apikey",
        "authorization",
        "cookie",
        "key",
        "password",
        "secret",
        "token",
        "access_token",
        "refresh_token",
        "client_secret",
    } or normalized.endswith(("_api_key", "_password", "_secret", "_token"))


def _json_dumps(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _stored_output(text: str | None) -> str | bytes | None:
    """What ``output_json`` stores for ``text``: the envelope, or the text itself.

    The envelope only when it is smaller and reads back, through the reader's
    own decoder, as exactly the bytes of ``text``; anything else -- NULL, a
    payload compression does not shrink, text that is not valid UTF-8 -- is
    stored as it always was.
    """
    if text is None:
        return None
    try:
        raw = text.encode("utf-8")
    except UnicodeEncodeError:
        return text
    envelope = _payload_envelope(raw)
    if envelope is None or not _reads_back(envelope, raw):
        return text
    return envelope


def _payload_envelope(raw: bytes) -> bytes | None:
    """The envelope for ``raw`` when it is smaller than ``raw``, else None."""
    try:
        envelope = bytes((_PAYLOAD_ENVELOPE_V1,)) + zstd.compress(
            raw, level=_PAYLOAD_COMPRESSION_LEVEL
        )
    except zstd.ZstdError, ValueError, MemoryError:
        return None
    return envelope if len(envelope) < len(raw) else None


def _reads_back(envelope: bytes, raw: bytes) -> bool:
    """True when ``envelope`` reads back as exactly ``raw``, and as its text.

    Both through the readers' own paths: the bytes the search matches on and
    the text the detail and the exports decode.
    """
    try:
        return _unwrap_payload(envelope) == raw and _payload_text(
            envelope
        ) == raw.decode("utf-8")
    except zstd.ZstdError, ValueError, MemoryError:
        return False


def _unwrap_payload(data: bytes) -> bytes:
    """The UTF-8 bytes an ``output_json`` envelope holds, or raise.

    The one decoder: the detail, the exports, the search and the history
    conversion's proof all go through it, so what the proof checked is what a
    reader gets.
    """
    if not data or data[0] != _PAYLOAD_ENVELOPE_V1:
        raise ValueError("unknown search result envelope")
    return zstd.decompress(data[1:])


def _payload_text(stored: object) -> str | None:
    """The JSON text a stored ``output_json`` holds, in either encoding.

    TEXT is returned as it is; a BLOB is unwrapped from its envelope. A value
    that cannot be decoded reads as no payload and says so in the log, rather
    than failing the whole page.
    """
    if stored is None or isinstance(stored, str):
        return stored
    if not isinstance(stored, bytes | bytearray | memoryview):
        return None
    try:
        return _unwrap_payload(bytes(stored)).decode("utf-8")
    except (zstd.ZstdError, ValueError, MemoryError) as exc:
        logger.warning("Websearch log search result decode failed: {}", exc)
        return None


#: F-MEM-4: the q= filter's decoded-payload cache is bounded by decoded bytes.
#: One row's decoded payload can be up to ~2 MB (the default content cap), so
#: the old unbounded dict per reader connection could hold every matched row
#: decoded. 32 MiB keeps ~16 worst-case rows or thousands of ordinary ones;
#: the least recently used rows are evicted past it and a single row larger
#: than the whole budget is used for the current question but not kept. A miss
#: re-decodes the row to the identical bytes, so every answer is unchanged.
_DECODED_PAYLOAD_CACHE_MAX_BYTES = 32 * 1024 * 1024
#: F-MEM-4: the per-connection (row, needle) -> bool memo beside it is capped
#: the same way (small entries; 65,536 of them is a dozen needles over a few
#: thousand rows).
_MATCH_SEEN_MAX_ENTRIES = 65_536
#: R25.4: secondary entry-count bound for the decoded-payload cache beside
#: its byte budget. The byte budget counts decoded payload bytes only, so a
#: ``None`` (an undecodable row) or an empty payload costs zero bytes and a
#: run of them could grow the cache without any byte pressure. 65,536 entries
#: -- the same order as the match memo above -- bounds those entries and the
#: per-entry metadata; the least recently used entry goes first, exactly as
#: under the byte budget. Eviction only drops a rebuildable decoded copy; a
#: miss re-decodes the immutable row to the same bytes.
_DECODED_PAYLOAD_CACHE_MAX_ENTRIES = 65_536


class _DecodedPayloadCache(MutableMapping[object, bytes | None]):
    """Byte- and entry-bounded LRU of decoded search payloads for one reader connection.

    Values are the decoded payload bytes (or ``None`` for a row that does not
    decode), keyed by row id. A row's payload never changes once written and
    ids are never reused, so a hit can never be stale; eviction only costs a
    re-decode of the same bytes. Least-recently-used entries are evicted past
    either the decoded-byte budget or the entry-count bound; zero-size
    entries count towards the entry bound, and a single value larger than the
    whole byte budget is used for the current question but not kept.
    """

    def __init__(
        self, max_bytes: int | None = None, max_entries: int | None = None
    ) -> None:
        limit = _DECODED_PAYLOAD_CACHE_MAX_BYTES if max_bytes is None else max_bytes
        entry_limit = (
            _DECODED_PAYLOAD_CACHE_MAX_ENTRIES if max_entries is None else max_entries
        )
        self._max_bytes = max(1, int(limit))
        self._max_entries = max(1, int(entry_limit))
        self._entries: OrderedDict[object, bytes | None] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    @property
    def held_bytes(self) -> int:
        with self._lock:
            return self._bytes

    @property
    def max_entries(self) -> int:
        return self._max_entries

    @staticmethod
    def _size(value: bytes | None) -> int:
        return 0 if value is None else len(value)

    def __getitem__(self, key: object) -> bytes | None:
        with self._lock:
            value = self._entries[key]
            self._entries.move_to_end(key)
            return value

    def __setitem__(self, key: object, value: bytes | None) -> None:
        size = self._size(value)
        with self._lock:
            if key in self._entries:
                self._bytes -= self._size(self._entries.pop(key))
            if size > self._max_bytes:
                # Bigger than the whole budget: decoded for this question only,
                # never kept (storing it would evict everything else and still
                # exceed the budget).
                return
            self._entries[key] = value
            self._bytes += size
            while len(self._entries) > 1 and (
                self._bytes > self._max_bytes or len(self._entries) > self._max_entries
            ):
                _old_key, old_value = self._entries.popitem(last=False)
                self._bytes -= self._size(old_value)

    def __delitem__(self, key: object) -> None:
        with self._lock:
            self._bytes -= self._size(self._entries.pop(key))

    def __iter__(self) -> Iterator[object]:
        with self._lock:
            return iter(tuple(self._entries))

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._entries


#: One decoded-payload cache per open reader connection (removed by
#: ``_close_reader``), so what it remembers lives as long as one call.
_CONNECTION_PAYLOAD_CACHE: dict[int, _DecodedPayloadCache] = {}


def _close_reader(connection: sqlite3.Connection) -> None:
    """Close a reader connection and discard any cached decoded payloads."""
    _CONNECTION_PAYLOAD_CACHE.pop(id(connection), None)
    connection.close()


def _payload_matcher(
    decoded_cache: _DecodedPayloadCache | None = None,
) -> Callable[[object, object, object], int]:
    """A fresh SQL ``mcc_websearch_match(id, output_json, needle)`` for one reader.

    1 when the compressed payload holds ``needle``, the way
    ``instr(lower(text), lower(?)) > 0`` decides on the TEXT it replaced:
    SQLite's ``lower()`` folds ASCII letters only, as ``bytes.lower()`` does,
    and on UTF-8 a character substring is a byte substring. ``needle`` arrives
    already through SQLite's ``lower()``.

    Remembers its answer per row and needle for the life of the connection: a
    statistics call runs a dozen queries with the same filter, and decoding
    every payload for each of them measured 1.6x slower than the plain text
    did. A row's payload never changes once written (the conversion keeps its
    bytes, and ids are never reused), so a remembered answer cannot go stale.
    Total, because an exception in a SQL function fails the whole query:
    anything undecodable holds nothing, as the detail shows no payload.
    """
    seen: OrderedDict[tuple[object, str], int] = OrderedDict()

    def match(row_id: object, value: object, needle: object) -> int:
        if not isinstance(value, bytes) or not isinstance(needle, str):
            return 0
        key = (row_id, needle)
        found = seen.get(key)
        if found is None:
            if decoded_cache is not None and row_id in decoded_cache:
                data = decoded_cache[row_id]
                found = (
                    0
                    if data is None
                    else int(needle.encode("utf-8").lower() in data.lower())
                )
            else:
                try:
                    data = _unwrap_payload(value)
                except zstd.ZstdError, ValueError, MemoryError:
                    if decoded_cache is not None:
                        decoded_cache[row_id] = None
                    found = 0
                else:
                    if decoded_cache is not None:
                        decoded_cache[row_id] = data
                    found = int(needle.encode("utf-8").lower() in data.lower())
            seen[key] = found
            if len(seen) > _MATCH_SEEN_MAX_ENTRIES:
                seen.popitem(last=False)
        else:
            seen.move_to_end(key)
        return found

    return match


def _output_matches(id_column: str, column: str) -> str:
    """SQL: does ``column`` (output_json) hold the search term, in either encoding.

    A TEXT row stays on SQLite's own ``instr(lower(...), lower(?))``, untouched;
    only a BLOB goes through ``_payload_matcher``. Two placeholders, both bound
    to the term.
    """
    return (
        f"CASE WHEN typeof({column}) = 'blob'"
        f" THEN {_PAYLOAD_SQL_FUNCTION}({id_column}, {column}, lower(?))"
        f" ELSE instr(lower(COALESCE({column}, '')), lower(?)) > 0 END"
    )


def _freelist_count(connection: sqlite3.Connection) -> int:
    return int(connection.execute("PRAGMA freelist_count").fetchone()[0])


def _decode_json(value: object) -> object | None:
    if isinstance(value, bytes | bytearray | memoryview):
        value = _payload_text(value)
    if not isinstance(value, str) or not value:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return {"_invalid_json": True, "raw": value}


def _may_hold_skipped_rows(connection: sqlite3.Connection) -> bool:
    """Whether a search chain ever wrote a skipped row into this database.

    One primary-key lookup. False on every database no chain wrote to, which
    keeps the aggregates' SQL exactly what it was before 7.112.0.
    """
    try:
        row = connection.execute(
            "SELECT 1 FROM search_log_meta WHERE key = ?", (_SKIPPED_ROWS_KEY,)
        ).fetchone()
    except sqlite3.OperationalError:
        return False
    return row is not None


def _may_hold_webfetch_rows(connection: sqlite3.Connection) -> bool:
    """Whether ``search_log`` holds any ``web_fetch`` rows to split out by default."""
    try:
        row = connection.execute(
            "SELECT 1 FROM search_log_meta WHERE key = ?", (_WEBFETCH_ROWS_KEY,)
        ).fetchone()
    except sqlite3.OperationalError:
        return False
    return row is not None


def _webfetch_probe_recorded(connection: sqlite3.Connection) -> bool:
    """Whether a scan already proved ``search_log`` holds no ``web_fetch`` row.

    One primary-key lookup, taken only when ``_WEBFETCH_ROWS_KEY`` is absent.
    Without it a populated database with no ``web_fetch`` rows re-ran the scan
    (1.155 s / 32.5 MB) on every reader connection.
    """
    try:
        row = connection.execute(
            "SELECT 1 FROM search_log_meta WHERE key = ?", (_WEBFETCH_PROBE_KEY,)
        ).fetchone()
    except sqlite3.OperationalError:
        return False
    return row is not None


def _attempt_filter_where(
    *,
    provider: str | None,
    status: str | None,
    q: str | None,
    since_epoch: float | None,
    until_epoch: float | None,
    counted_only: bool = False,
    door: str | None = None,
    tool_kind: str | None = None,
    route_id: str | None = None,
    empty_only: bool = False,
    has_webfetch: bool = False,
) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if counted_only and status != SKIPPED_STATUS:
        # Aggregates count attempts. A chain entry that was skipped (7.112.0)
        # was never attempted, so it is listed but never counted: with no
        # chain set there are no such rows and every number is what it was.
        clauses.append("status != ?")
        params.append(SKIPPED_STATUS)
    providers = [part for part in provider.split(",") if part] if provider else []
    if providers:
        # Comma-separated values mean "any of these providers" (multi-select).
        placeholders = ",".join("?" * len(providers))
        clauses.append(f"provider IN ({placeholders})")
        params.extend(providers)
    if status:
        clauses.append("status = ?")
        params.append(status)
    if door:
        clauses.append("door = ?")
        params.append(door)
    if route_id:
        clauses.append("route_id = ?")
        params.append(route_id)
    if empty_only:
        clauses.append(
            "(empty_results = 1 OR (status = 'success' AND results_count = 0))"
        )
    if tool_kind == "web_fetch":
        clauses.append("(tool_kind = 'web_fetch' OR provider = 'web_fetch')")
    elif tool_kind == "search_docs":
        clauses.append("tool_kind = 'search_docs'")
    elif tool_kind == "web_search":
        clauses.append(
            "(COALESCE(tool_kind, 'web_search') = 'web_search' AND provider != 'web_fetch')"
        )
    elif (
        tool_kind != "all"
        and has_webfetch
        and "web_fetch" not in providers
        and not route_id
    ):
        clauses.append(
            "(COALESCE(tool_kind, 'web_search') != 'web_fetch' AND provider != 'web_fetch')"
        )
    if q:
        clauses.append(
            "(instr(lower(query), lower(?)) > 0"
            " OR instr(lower(COALESCE(input_json, '')), lower(?)) > 0"
            " OR " + _output_matches("id", "output_json") + ")"
        )
        params.extend((q, q, q, q))
    if since_epoch is not None:
        clauses.append("ts_epoch >= ?")
        params.append(since_epoch)
    if until_epoch is not None:
        clauses.append("ts_epoch <= ?")
        params.append(until_epoch)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return where, params


def _route_filter_where(
    *,
    provider: str | None,
    status: str | None,
    q: str | None,
    since_epoch: float | None,
    until_epoch: float | None,
    door: str | None = None,
    tool_kind: str | None = None,
    route_id: str | None = None,
    fallback_only: bool = False,
    empty_only: bool = False,
) -> tuple[str, list[Any]]:
    if tool_kind == "web_fetch":
        return "WHERE 1 = 0", []
    clauses: list[str] = []
    params: list[Any] = []
    if provider:
        clauses.append("instr(provider_path, '|' || ? || '|') > 0")
        params.append(provider)
    if status:
        clauses.append("status = ?")
        params.append(status)
    if door:
        clauses.append("door = ?")
        params.append(door)
    if route_id:
        clauses.append("route_id = ?")
        params.append(route_id)
    if fallback_only:
        clauses.append("fallback_used = 1")
    if empty_only:
        clauses.append("(status = 'success' AND results_count = 0)")
    if q:
        clauses.append(
            "(instr(lower(search_route_log.query), lower(?)) > 0"
            " OR EXISTS (SELECT 1 FROM search_log AS attempt"
            " WHERE attempt.route_id = search_route_log.route_id"
            " AND (instr(lower(COALESCE(attempt.input_json, '')), lower(?)) > 0"
            " OR " + _output_matches("attempt.id", "attempt.output_json") + ")))"
        )
        params.extend((q, q, q, q))
    if since_epoch is not None:
        clauses.append("ts_epoch >= ?")
        params.append(since_epoch)
    if until_epoch is not None:
        clauses.append("ts_epoch <= ?")
        params.append(until_epoch)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return where, params


def _attempt_stats(
    connection: sqlite3.Connection,
    where: str,
    params: list[Any],
    period: str,
) -> dict[str, Any]:
    rows = connection.execute(
        "SELECT ts_epoch, provider, status, duration_ms, results_count, cost_usd,"
        " door, tool_kind, error_kind, http_status, empty_results"
        f" FROM search_log {where}",
        params,
    ).fetchall()
    by_key = [
        _shaped_aggregate(row)
        for row in connection.execute(
            "SELECT provider, key_label, COUNT(*) AS requests,"
            " COALESCE(SUM(status = 'error'), 0) AS errors,"
            " AVG(duration_ms) AS avg_duration_ms,"
            " COALESCE(SUM(results_count), 0) AS results"
            f" FROM search_log {where} GROUP BY provider, key_label"
            " ORDER BY requests DESC, provider ASC, key_label ASC",
            params,
        ).fetchall()
    ]
    by_key = _merge_key_tries_into_by_key(connection, where, params, by_key)
    error_where = f"{where} {'AND' if where else 'WHERE'} status = 'error'"
    top_errors = [
        _row_dict(row)
        for row in connection.execute(
            "SELECT error_kind, error_message, COUNT(*) AS count"
            f" FROM search_log {error_where}"
            " GROUP BY error_kind, error_message"
            " ORDER BY count DESC, error_kind ASC, error_message ASC"
            " LIMIT ?",
            (*params, _TOP_ERRORS_LIMIT),
        ).fetchall()
    ]

    all_durations: list[float] = []
    requests_total = 0
    errors_total = 0
    empty_total = 0
    succeeded_total = 0
    results_total = 0
    cost_total: float | None = None
    web_fetch_count = 0
    web_search_count = 0
    search_docs_count = 0
    first_ts_epoch: float | None = None
    last_ts_epoch: float | None = None

    provider_acc: dict[str, _GroupAcc] = {}
    door_acc: dict[str, _GroupAcc] = {}
    tool_acc: dict[str, _GroupAcc] = {}
    error_kind_acc: dict[str, dict[str, Any]] = {}
    http_status_acc: dict[int, int] = {}

    for row in rows:
        ts_val = float(row["ts_epoch"])
        first_ts_epoch = (
            ts_val if first_ts_epoch is None else min(first_ts_epoch, ts_val)
        )
        last_ts_epoch = ts_val if last_ts_epoch is None else max(last_ts_epoch, ts_val)

        prov = str(row["provider"] or "unknown")
        status_val = str(row["status"] or "")
        is_error = status_val == "error"
        is_empty = _attempt_is_empty(
            status_val, row["empty_results"], row["results_count"]
        )
        is_succeeded = status_val == "success" and not is_empty
        res_count = int(row["results_count"] or 0)
        dur = row["duration_ms"]
        cost = row["cost_usd"]
        door_val = str(row["door"] or "unknown")
        raw_tool = str(row["tool_kind"] or "web_search")
        tool_val = "web_fetch" if prov == "web_fetch" else raw_tool

        requests_total += 1
        errors_total += int(is_error)
        empty_total += int(is_empty)
        succeeded_total += int(is_succeeded)
        results_total += res_count
        if cost is not None:
            cost_total = (cost_total or 0.0) + float(cost)
        if dur is not None:
            all_durations.append(float(dur))
        if tool_val == "web_fetch":
            web_fetch_count += 1
        elif tool_val == "search_docs":
            search_docs_count += 1
        else:
            web_search_count += 1

        _accumulate_group(
            provider_acc,
            prov,
            is_succeeded=is_succeeded,
            is_empty=is_empty,
            is_error=is_error,
            results_count=res_count,
            duration_ms=dur,
            cost_usd=cost,
        )
        _accumulate_group(
            door_acc,
            door_val,
            is_succeeded=is_succeeded,
            is_empty=is_empty,
            is_error=is_error,
            results_count=res_count,
            duration_ms=dur,
            cost_usd=cost,
        )
        _accumulate_group(
            tool_acc,
            tool_val,
            is_succeeded=is_succeeded,
            is_empty=is_empty,
            is_error=is_error,
            results_count=res_count,
            duration_ms=dur,
            cost_usd=cost,
        )
        if is_error:
            ek = str(row["error_kind"] or "unknown")
            ek_entry = error_kind_acc.get(ek)
            if ek_entry is None:
                error_kind_acc[ek] = {"error_kind": ek, "count": 1, "latest_ts": ts_val}
            else:
                ek_entry["count"] += 1
                ek_entry["latest_ts"] = max(float(ek_entry["latest_ts"]), ts_val)
        http_code = row["http_status"]
        if http_code is not None:
            code_int = int(http_code)
            http_status_acc[code_int] = http_status_acc.get(code_int, 0) + 1

    avg_dur, p50_dur, p95_dur, max_dur = _latency_summary(all_durations)
    by_provider = _finalize_provider_groups(provider_acc)
    by_door = _finalize_door_groups(door_acc)
    by_tool_kind = _finalize_tool_groups(tool_acc)
    by_error_kind = sorted(
        error_kind_acc.values(),
        key=lambda item: (-int(item["count"]), str(item["error_kind"])),
    )
    by_http_status = sorted(
        (
            {"http_status": code, "count": count}
            for code, count in http_status_acc.items()
        ),
        key=lambda item: (-int(item["count"]), int(item["http_status"])),
    )
    top_domains = _top_domains(connection, where, params)

    return {
        "totals": {
            "requests": requests_total,
            "successes": requests_total - errors_total,
            "succeeded": succeeded_total,
            "empty_results": empty_total,
            "errors": errors_total,
            "avg_duration_ms": avg_dur,
            "p50_latency_ms": p50_dur,
            "p95_latency_ms": p95_dur,
            "max_latency_ms": max_dur,
            "results": results_total,
            "cost_usd": cost_total,
            "web_fetch_count": web_fetch_count,
            "web_search_count": web_search_count,
            "search_docs_count": search_docs_count,
        },
        "by_provider": by_provider,
        "by_key": by_key,
        "by_door": by_door,
        "by_tool_kind": by_tool_kind,
        "by_error_kind": by_error_kind,
        "by_http_status": by_http_status,
        "top_domains": top_domains,
        "top_queries": [],
        "series": _series(rows, period),
        "top_errors": top_errors,
        "window": {
            "since_epoch": first_ts_epoch,
            "until_epoch": last_ts_epoch,
        },
    }


def _route_stats(
    connection: sqlite3.Connection,
    where: str,
    params: list[Any],
    period: str,
    *,
    routes_applicable: bool = True,
    routes_note: str | None = None,
) -> dict[str, Any]:
    totals = _row_dict(
        connection.execute(
            "SELECT COUNT(*) AS routes,"
            " COALESCE(SUM(status = 'error'), 0) AS errors,"
            " COALESCE(SUM(status = 'success' AND results_count = 0), 0) AS empty_results,"
            " COALESCE(SUM(fallback_used), 0) AS fallbacks,"
            " COALESCE(SUM(key_rotations), 0) AS key_rotations,"
            " COALESCE(SUM(skipped_count), 0) AS skipped_count,"
            " COALESCE(SUM(empty_fallback_count), 0) AS empty_fallback_count,"
            " AVG(attempt_count) AS avg_attempts,"
            " AVG(duration_ms) AS avg_duration_ms,"
            " COALESCE(SUM(results_count), 0) AS results,"
            " SUM(cost_usd) AS cost_usd"
            f" FROM search_route_log {where}",
            params,
        ).fetchone()
    )
    by_primary_provider = _route_breakdown(
        connection, "primary_provider", where, params
    )
    by_terminal_provider = _route_breakdown(
        connection, "terminal_provider", where, params
    )
    error_where = f"{where} {'AND' if where else 'WHERE'} status = 'error'"
    top_errors = [
        _row_dict(row)
        for row in connection.execute(
            "SELECT error_kind, error_message, COUNT(*) AS count"
            f" FROM search_route_log {error_where}"
            " GROUP BY error_kind, error_message"
            " ORDER BY count DESC, error_kind ASC, error_message ASC"
            " LIMIT ?",
            (*params, _TOP_ERRORS_LIMIT),
        ).fetchall()
    ]
    series_rows = connection.execute(
        "SELECT ts_epoch, terminal_provider AS provider, status, fallback_used,"
        f" results_count, duration_ms, cost_usd FROM search_route_log {where}",
        params,
    ).fetchall()
    bounds = _row_dict(
        connection.execute(
            f"SELECT MIN(ts_epoch) AS first_ts_epoch,"
            f" MAX(ts_epoch) AS last_ts_epoch FROM search_route_log {where}",
            params,
        ).fetchone()
    )
    last_row = connection.execute(
        f"SELECT {_ROUTE_COLUMNS} FROM search_route_log {where}"
        " ORDER BY ts_epoch DESC, id DESC LIMIT 1",
        params,
    ).fetchone()
    routes_total = int(totals["routes"])
    errors_total = int(totals["errors"])
    empty_total = int(totals["empty_results"])
    fallbacks_total = int(totals["fallbacks"])
    route_durations = [
        float(row["duration_ms"])
        for row in series_rows
        if row["duration_ms"] is not None
    ]
    _, p50_dur, p95_dur, max_dur = _latency_summary(route_durations)
    return {
        "applicable": routes_applicable,
        "note": routes_note,
        "totals": {
            "searches": routes_total,
            "successes": routes_total - errors_total,
            "succeeded": max(0, routes_total - errors_total - empty_total),
            "empty_results": empty_total,
            "errors": errors_total,
            "fallbacks": fallbacks_total,
            "fallback_rate": (
                round(fallbacks_total / routes_total, 6) if routes_total else 0.0
            ),
            "key_rotations": int(totals["key_rotations"]),
            "skipped_count": int(totals["skipped_count"]),
            "empty_fallback_count": int(totals["empty_fallback_count"]),
            "avg_attempts": _rounded(totals["avg_attempts"]),
            "avg_duration_ms": _rounded(totals["avg_duration_ms"]),
            "p50_latency_ms": p50_dur,
            "p95_latency_ms": p95_dur,
            "max_latency_ms": max_dur,
            "results": int(totals["results"]),
            "cost_usd": totals["cost_usd"],
        },
        "by_primary_provider": by_primary_provider,
        "by_terminal_provider": by_terminal_provider,
        "series": _route_series(series_rows, period),
        "top_errors": top_errors,
        "last_route": _route_dict(last_row) if last_row is not None else None,
        "window": {
            "since_epoch": bounds["first_ts_epoch"],
            "until_epoch": bounds["last_ts_epoch"],
        },
    }


def _route_breakdown(
    connection: sqlite3.Connection,
    column: str,
    where: str,
    params: list[Any],
) -> list[dict[str, Any]]:
    return [
        _shaped_route_aggregate(row)
        for row in connection.execute(
            f"SELECT {column} AS provider, COUNT(*) AS searches,"
            " COALESCE(SUM(status = 'error'), 0) AS errors,"
            " COALESCE(SUM(fallback_used), 0) AS fallbacks,"
            " AVG(duration_ms) AS avg_duration_ms,"
            " COALESCE(SUM(results_count), 0) AS results,"
            " SUM(cost_usd) AS cost_usd"
            f" FROM search_route_log {where} GROUP BY {column}"
            " ORDER BY searches DESC, provider ASC",
            params,
        ).fetchall()
    ]


def _shaped_route_aggregate(row: sqlite3.Row) -> dict[str, Any]:
    shaped = _row_dict(row)
    shaped["searches"] = int(shaped["searches"])
    shaped["errors"] = int(shaped["errors"])
    shaped["fallbacks"] = int(shaped["fallbacks"])
    shaped["avg_duration_ms"] = _rounded(shaped["avg_duration_ms"])
    shaped["results"] = int(shaped["results"])
    return shaped


def _route_dict(row: sqlite3.Row, *, redact_bodies: bool = False) -> dict[str, Any]:
    shaped = _row_dict(row)
    shaped["providers"] = _decode_provider_path(str(shaped.pop("provider_path")))
    shaped["fallback_used"] = bool(shaped["fallback_used"])
    if redact_bodies and "query" in shaped:
        shaped["query"] = ""
    return shaped


def _shaped_aggregate(row: sqlite3.Row) -> dict[str, Any]:
    shaped = _row_dict(row)
    shaped["requests"] = int(shaped["requests"])
    shaped["errors"] = int(shaped["errors"])
    shaped["avg_duration_ms"] = _rounded(shaped["avg_duration_ms"])
    shaped["results"] = int(shaped["results"])
    return shaped


@dataclass(slots=True)
class _SeriesBucketAcc:
    bucket: str
    provider: str
    count: int = 0
    succeeded: int = 0
    empty: int = 0
    errors: int = 0
    fallbacks: int = 0
    results: int = 0
    cost_usd: float | None = None
    durations: list[float] = field(default_factory=list)


@dataclass(slots=True)
class _GroupAcc:
    requests: int = 0
    succeeded: int = 0
    empty: int = 0
    errors: int = 0
    results: int = 0
    cost_usd: float | None = None
    durations: list[float] = field(default_factory=list)


def _series(rows: list[sqlite3.Row], period: str) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str], _SeriesBucketAcc] = {}
    for row in rows:
        cols = set(row.keys())
        bucket = _time_bucket(float(row["ts_epoch"]), period)
        provider = str(row["provider"] or "unknown")
        key = (bucket, provider)
        entry = buckets.get(key)
        if entry is None:
            entry = _SeriesBucketAcc(bucket=bucket, provider=provider)
            buckets[key] = entry
        status_val = str(row["status"] or "")
        is_error = status_val == "error"
        is_empty = _attempt_is_empty(
            status_val,
            row["empty_results"] if "empty_results" in cols else 0,
            row["results_count"],
        )
        is_succeeded = status_val == "success" and not is_empty
        entry.count += 1
        entry.succeeded += int(is_succeeded)
        entry.empty += int(is_empty)
        entry.errors += int(is_error)
        entry.results += int(row["results_count"] or 0)
        if "cost_usd" in cols and row["cost_usd"] is not None:
            entry.cost_usd = (entry.cost_usd or 0.0) + float(row["cost_usd"])
        if "duration_ms" in cols and row["duration_ms"] is not None:
            entry.durations.append(float(row["duration_ms"]))
    out: list[dict[str, Any]] = []
    for entry in sorted(
        buckets.values(), key=lambda item: (item.bucket, item.provider)
    ):
        avg_dur, p50_dur, p95_dur, _ = _latency_summary(entry.durations)
        out.append(
            {
                "bucket": entry.bucket,
                "provider": entry.provider,
                "requests": entry.count,
                "succeeded": entry.succeeded,
                "empty": entry.empty,
                "errors": entry.errors,
                "results": entry.results,
                "cost_usd": entry.cost_usd,
                "avg_latency_ms": avg_dur,
                "p50_latency_ms": p50_dur,
                "p95_latency_ms": p95_dur,
            }
        )
    return out


def _route_series(rows: list[sqlite3.Row], period: str) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str], _SeriesBucketAcc] = {}
    for row in rows:
        cols = set(row.keys())
        bucket = _time_bucket(float(row["ts_epoch"]), period)
        provider = str(row["provider"] or "unknown")
        key = (bucket, provider)
        entry = buckets.get(key)
        if entry is None:
            entry = _SeriesBucketAcc(bucket=bucket, provider=provider)
            buckets[key] = entry
        status_val = str(row["status"] or "")
        is_error = status_val == "error"
        res_count = int(row["results_count"] or 0)
        is_empty = status_val == "success" and res_count == 0
        is_succeeded = status_val == "success" and not is_empty
        entry.count += 1
        entry.succeeded += int(is_succeeded)
        entry.empty += int(is_empty)
        entry.errors += int(is_error)
        entry.fallbacks += int(row["fallback_used"])
        entry.results += res_count
        if "cost_usd" in cols and row["cost_usd"] is not None:
            entry.cost_usd = (entry.cost_usd or 0.0) + float(row["cost_usd"])
        if "duration_ms" in cols and row["duration_ms"] is not None:
            entry.durations.append(float(row["duration_ms"]))
    out: list[dict[str, Any]] = []
    for entry in sorted(
        buckets.values(), key=lambda item: (item.bucket, item.provider)
    ):
        avg_dur, p50_dur, p95_dur, _ = _latency_summary(entry.durations)
        out.append(
            {
                "bucket": entry.bucket,
                "provider": entry.provider,
                "searches": entry.count,
                "succeeded": entry.succeeded,
                "empty": entry.empty,
                "errors": entry.errors,
                "fallbacks": entry.fallbacks,
                "results": entry.results,
                "cost_usd": entry.cost_usd,
                "avg_latency_ms": avg_dur,
                "p50_latency_ms": p50_dur,
                "p95_latency_ms": p95_dur,
            }
        )
    return out


def _log_bodies_enabled(capture_content: bool) -> bool:
    if not capture_content:
        return False
    for env_name in ("WEBSEARCH_LOG_CAPTURE_CONTENT", "WEBSEARCH_LOG_BODIES"):
        raw = os.environ.get(env_name)
        if raw is not None and raw.strip().lower() in {"0", "false", "no", "off"}:
            return False
    return True


def _percentile(ordered: list[float], fraction: float) -> float | None:
    """Nearest-rank percentile of an already-sorted list; None when empty."""

    if not ordered:
        return None
    rank = math.ceil(fraction * len(ordered))
    return ordered[min(max(rank, 1), len(ordered)) - 1]


def _latency_summary(
    durations: list[float],
) -> tuple[float | None, float | None, float | None, float | None]:
    if not durations:
        return None, None, None, None
    ordered = sorted(durations)
    avg = sum(ordered) / len(ordered)
    return (
        _rounded(avg),
        _rounded(_percentile(ordered, 0.50)),
        _rounded(_percentile(ordered, 0.95)),
        _rounded(ordered[-1]),
    )


def _attempt_is_empty(status: Any, empty_results: Any, results_count: Any) -> bool:
    if status != "success":
        return False
    if bool(empty_results):
        return True
    return int(results_count or 0) == 0


def _accumulate_group(
    groups: dict[str, _GroupAcc],
    key: str,
    *,
    is_succeeded: bool,
    is_empty: bool,
    is_error: bool,
    results_count: int,
    duration_ms: Any,
    cost_usd: Any,
) -> None:
    entry = groups.get(key)
    if entry is None:
        entry = _GroupAcc()
        groups[key] = entry
    entry.requests += 1
    entry.succeeded += int(is_succeeded)
    entry.empty += int(is_empty)
    entry.errors += int(is_error)
    entry.results += results_count
    if cost_usd is not None:
        entry.cost_usd = (entry.cost_usd or 0.0) + float(cost_usd)
    if duration_ms is not None:
        entry.durations.append(float(duration_ms))


def _finalize_provider_groups(
    groups: dict[str, _GroupAcc],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for provider, entry in sorted(
        groups.items(), key=lambda item: (-item[1].requests, item[0])
    ):
        avg_dur, p50_dur, p95_dur, max_dur = _latency_summary(entry.durations)
        reqs = entry.requests
        res = entry.results
        rows.append(
            {
                "provider": provider,
                "requests": reqs,
                "succeeded": entry.succeeded,
                "empty": entry.empty,
                "errors": entry.errors,
                "avg_duration_ms": avg_dur,
                "p50_latency_ms": p50_dur,
                "p95_latency_ms": p95_dur,
                "max_latency_ms": max_dur,
                "results": res,
                "avg_results": _rounded(res / reqs) if reqs else None,
                "cost_usd": entry.cost_usd,
            }
        )
    return rows


def _finalize_door_groups(
    groups: dict[str, _GroupAcc],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for door, entry in sorted(
        groups.items(), key=lambda item: (-item[1].requests, item[0])
    ):
        avg_dur, p50_dur, p95_dur, _ = _latency_summary(entry.durations)
        rows.append(
            {
                "door": door,
                "requests": entry.requests,
                "succeeded": entry.succeeded,
                "empty": entry.empty,
                "errors": entry.errors,
                "avg_duration_ms": avg_dur,
                "p50_latency_ms": p50_dur,
                "p95_latency_ms": p95_dur,
                "cost_usd": entry.cost_usd,
            }
        )
    return rows


def _finalize_tool_groups(
    groups: dict[str, _GroupAcc],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for tool_kind, entry in sorted(
        groups.items(), key=lambda item: (-item[1].requests, item[0])
    ):
        avg_dur, _, _, _ = _latency_summary(entry.durations)
        rows.append(
            {
                "tool_kind": tool_kind,
                "requests": entry.requests,
                "succeeded": entry.succeeded,
                "errors": entry.errors,
                "avg_duration_ms": avg_dur,
                "cost_usd": entry.cost_usd,
            }
        )
    return rows


def _normalized_hostname(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if "://" in text:
        host = urlsplit(text).hostname
    elif "/" not in text and " " not in text and "." in text:
        host = text.split(":", 1)[0]
    else:
        return None
    if not host:
        return None
    cleaned = host.strip().lower().rstrip(".")
    return cleaned or None


def _extract_domains_from_row(
    output_raw: object,
    query: object,
    tool_kind: object,
    provider: object,
) -> list[str]:
    seen: set[str] = set()
    decoded = _decode_json(output_raw) if output_raw is not None else None
    if isinstance(decoded, dict) and not decoded.get("_truncated"):
        source_domains = decoded.get("source_domains")
        if isinstance(source_domains, list):
            for entry in source_domains:
                host = _normalized_hostname(entry)
                if host:
                    seen.add(host)
        for list_key in ("results", "sources"):
            items = decoded.get(list_key)
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        host = _normalized_hostname(item.get("url"))
                        if host:
                            seen.add(host)
                    elif isinstance(item, str):
                        host = _normalized_hostname(item)
                        if host:
                            seen.add(host)
        fetched_url = decoded.get("url")
        host = _normalized_hostname(fetched_url)
        if host:
            seen.add(host)
    if (
        (tool_kind == "web_fetch" or provider == "web_fetch")
        and isinstance(query, str)
        and query.startswith(("http://", "https://"))
    ):
        host = _normalized_hostname(query)
        if host:
            seen.add(host)
    return sorted(seen)


def _top_domains(
    connection: sqlite3.Connection,
    where: str,
    params: list[Any],
) -> list[dict[str, Any]]:
    domain_where = (
        f"{where} {'AND' if where else 'WHERE'} "
        "(output_json IS NOT NULL OR tool_kind = 'web_fetch' OR provider = 'web_fetch')"
    )
    rows = connection.execute(
        "SELECT id, provider, tool_kind, query, output_json"
        f" FROM search_log {domain_where}"
        " ORDER BY ts_epoch DESC, id DESC LIMIT ?",
        (*params, _TOP_DOMAINS_SCAN_LIMIT),
    ).fetchall()
    decoded_cache = _CONNECTION_PAYLOAD_CACHE.get(id(connection))
    counts: dict[str, int] = {}
    providers_by_domain: dict[str, set[str]] = {}
    for row in rows:
        provider = str(row["provider"] or "unknown")
        output_raw: object = row["output_json"]
        if decoded_cache is not None and isinstance(
            output_raw, bytes | bytearray | memoryview
        ):
            row_id = row["id"]
            if row_id in decoded_cache:
                raw_bytes = decoded_cache[row_id]
            else:
                try:
                    raw_bytes = _unwrap_payload(bytes(output_raw))
                except (zstd.ZstdError, ValueError, MemoryError) as exc:
                    logger.warning("Websearch log search result decode failed: {}", exc)
                    raw_bytes = None
                decoded_cache[row_id] = raw_bytes
            if raw_bytes is None:
                output_raw = None
            else:
                try:
                    output_raw = raw_bytes.decode("utf-8")
                except ValueError as exc:
                    logger.warning("Websearch log search result decode failed: {}", exc)
                    output_raw = None
        domains = _extract_domains_from_row(
            output_raw, row["query"], row["tool_kind"], provider
        )
        for domain in domains:
            counts[domain] = counts.get(domain, 0) + 1
            providers_by_domain.setdefault(domain, set()).add(provider)
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [
        {
            "domain": domain,
            "count": count,
            "providers": sorted(providers_by_domain[domain]),
        }
        for domain, count in ordered[:_TOP_DOMAINS_LIMIT]
    ]


def _top_queries(
    connection: sqlite3.Connection,
    where: str,
    params: list[Any],
) -> list[dict[str, Any]]:
    query_where = (
        f"{where} {'AND' if where else 'WHERE'} query != '' AND content_captured != 0"
    )
    rows = connection.execute(
        "SELECT query, COUNT(*) AS count,"
        " COALESCE(SUM(results_count), 0) AS results,"
        " MAX(ts_epoch) AS last_ts"
        f" FROM search_log {query_where}"
        " GROUP BY query"
        " ORDER BY count DESC, last_ts DESC, query ASC"
        " LIMIT ?",
        (*params, _TOP_QUERIES_LIMIT),
    ).fetchall()
    return [
        {
            "query": str(row["query"])[:QUERY_LOG_CHARS],
            "count": int(row["count"]),
            "results": int(row["results"]),
            "last_ts": row["last_ts"],
        }
        for row in rows
    ]


def _lifetime_stats(connection: sqlite3.Connection) -> dict[str, Any]:
    row = _row_dict(
        connection.execute(
            "SELECT COUNT(*) AS requests,"
            " COALESCE(SUM(status = 'error'), 0) AS errors,"
            " COALESCE(SUM(status = 'success' AND (empty_results = 1 OR results_count = 0)), 0) AS empty_results,"
            " COALESCE(SUM(results_count), 0) AS results,"
            " SUM(cost_usd) AS cost_usd,"
            " MIN(ts_epoch) AS first_ts,"
            " MAX(ts_epoch) AS last_ts,"
            " COALESCE(SUM(tool_kind = 'web_fetch' OR provider = 'web_fetch'), 0) AS web_fetch_count,"
            " COALESCE(SUM(tool_kind = 'search_docs'), 0) AS search_docs_count"
            " FROM search_log WHERE status != ?",
            (SKIPPED_STATUS,),
        ).fetchone()
    )
    requests_total = int(row["requests"])
    errors_total = int(row["errors"])
    empty_total = int(row["empty_results"])
    web_fetch_count = int(row["web_fetch_count"])
    search_docs_count = int(row["search_docs_count"])
    return {
        "requests": requests_total,
        "succeeded": max(0, requests_total - errors_total - empty_total),
        "errors": errors_total,
        "empty_results": empty_total,
        "results": int(row["results"]),
        "cost_usd": row["cost_usd"],
        "first_ts": row["first_ts"],
        "last_ts": row["last_ts"],
        "web_fetch_count": web_fetch_count,
        "search_docs_count": search_docs_count,
        "web_search_count": max(
            0, requests_total - web_fetch_count - search_docs_count
        ),
    }


def _time_bucket(ts_epoch: float, period: str) -> str:
    moment = datetime.fromtimestamp(ts_epoch, tz=UTC)
    if period == "hourly":
        return moment.strftime("%Y-%m-%dT%H:00")
    if period == "daily":
        return moment.strftime("%Y-%m-%d")
    if period == "weekly":
        iso = moment.isocalendar()
        return f"{iso.year}-W{iso.week:02d}"
    return f"{moment.year}-{moment.month:02d}"


def _encode_provider_path(providers: tuple[str, ...]) -> str:
    return f"|{'|'.join(providers)}|"


def _decode_provider_path(encoded: str) -> list[str]:
    return [provider for provider in encoded.split("|") if provider]


def _ensure_auto_vacuum(connection: sqlite3.Connection) -> None:
    """Enable incremental auto-vacuum so pruned pages leave the file.

    Without it ``_prune`` only moves pages onto the internal freelist: the
    database file grows forever under row-based retention. A fresh database
    adopts the pragma directly; an existing one (live installs started with
    ``auto_vacuum=0``) needs a one-time full ``VACUUM`` rebuild followed by
    ``ANALYZE`` so the planner keeps statistics for the rewritten pages. This
    runs on the writer thread at startup, never on a request path.
    """
    try:
        mode = connection.execute("PRAGMA auto_vacuum").fetchone()[0]
        if int(mode) == 2:
            return
        previous = connection.isolation_level
        connection.isolation_level = None
        try:
            # Autocommit: the pragma is a no-op inside a transaction and
            # VACUUM refuses to run inside one.
            connection.execute("PRAGMA auto_vacuum=INCREMENTAL")
            connection.execute("VACUUM")
            connection.execute("ANALYZE")
        finally:
            connection.isolation_level = previous
    except sqlite3.Error as exc:
        logger.warning("Websearch analytics auto_vacuum setup failed: {}", exc)


def _initialize_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(_SCHEMA)
    _ensure_column(
        connection,
        "search_log",
        "route_id",
        "ALTER TABLE search_log ADD COLUMN route_id TEXT",
    )
    _ensure_column(
        connection,
        "search_log",
        "attempt_number",
        "ALTER TABLE search_log ADD COLUMN attempt_number INTEGER NOT NULL DEFAULT 1",
    )
    for column, alter_sql in (
        ("input_json", "ALTER TABLE search_log ADD COLUMN input_json TEXT"),
        ("output_json", "ALTER TABLE search_log ADD COLUMN output_json TEXT"),
        (
            "provider_config_json",
            "ALTER TABLE search_log ADD COLUMN provider_config_json TEXT",
        ),
        ("input_chars", "ALTER TABLE search_log ADD COLUMN input_chars INTEGER"),
        ("output_chars", "ALTER TABLE search_log ADD COLUMN output_chars INTEGER"),
        ("input_sha256", "ALTER TABLE search_log ADD COLUMN input_sha256 TEXT"),
        ("output_sha256", "ALTER TABLE search_log ADD COLUMN output_sha256 TEXT"),
        (
            "content_captured",
            "ALTER TABLE search_log ADD COLUMN content_captured"
            " INTEGER NOT NULL DEFAULT 0",
        ),
    ):
        _ensure_column(connection, "search_log", column, alter_sql)
    for column, column_type in _CHAIN_ATTEMPT_COLUMNS:
        # Nullable with no default: a row written before 7.112.0 reads back
        # NULL ("not measured"), which is what it is.
        _ensure_column(
            connection,
            "search_log",
            column,
            f"ALTER TABLE search_log ADD COLUMN {column} {column_type}",
        )
    for column, column_def in _ATTEMPT_MIGRATION_COLUMNS:
        _ensure_column(
            connection,
            "search_log",
            column,
            f"ALTER TABLE search_log ADD COLUMN {column} {column_def}",
        )
    for column, column_def in _ROUTE_MIGRATION_COLUMNS:
        _ensure_column(
            connection,
            "search_route_log",
            column,
            f"ALTER TABLE search_route_log ADD COLUMN {column} {column_def}",
        )
    if not _may_hold_webfetch_rows(connection) and not _webfetch_probe_recorded(
        connection
    ):
        # The probe is a full scan of ``search_log``; its result is recorded
        # either way. A positive result has always marked itself, and a
        # negative one now does too -- otherwise the next reader connection
        # (``_connect_reader`` runs this function) paid the scan again. The
        # positive marker keeps the ``has_webfetch`` default clause on
        # databases that hold fetch rows exactly as before; a database with
        # none keeps the SQL, and so the plan, it ran before this marker.
        if connection.execute(
            "SELECT 1 FROM search_log"
            " WHERE provider = 'web_fetch' OR tool_kind = 'web_fetch' LIMIT 1"
        ).fetchone():
            connection.execute(_MARK_SKIPPED_ROWS_SQL, (_WEBFETCH_ROWS_KEY,))
        else:
            connection.execute(_MARK_SKIPPED_ROWS_SQL, (_WEBFETCH_PROBE_KEY,))
    connection.executescript(_POST_MIGRATION_SCHEMA)
    connection.commit()


def _merge_key_tries_into_by_key(
    connection: sqlite3.Connection,
    where: str,
    params: list[Any],
    by_key: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate intermediate try/failure/rotation counts from ``tries_json``."""

    tries_where = f"{where} {'AND' if where else 'WHERE'} tries_json IS NOT NULL"
    rows = connection.execute(
        f"SELECT provider, tries_json FROM search_log {tries_where}",
        params,
    ).fetchall()
    if not rows:
        return by_key
    try_stats: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        provider = str(row["provider"])
        raw_tries = row["tries_json"]
        if not isinstance(raw_tries, str) or not raw_tries:
            continue
        try:
            parsed = json.loads(raw_tries)
        except ValueError:
            continue
        if not isinstance(parsed, list):
            continue
        for entry in parsed:
            if not isinstance(entry, dict):
                continue
            key_index = entry.get("key_index")
            if isinstance(key_index, int) and not isinstance(key_index, bool):
                if key_index < 0:
                    continue
                resolved_index: int | None = key_index
            else:
                resolved_index = None
            if entry.get("kind") == "pool_benched":
                continue
            key_label = str(entry.get("key_label") or "")
            agg = try_stats.setdefault(
                (provider, key_label),
                {
                    "key_index": resolved_index,
                    "tries_total": 0,
                    "tries_failed": 0,
                    "tries_succeeded": 0,
                    "key_rotations": 0,
                },
            )
            agg["tries_total"] += 1
            if entry.get("ok"):
                agg["tries_succeeded"] += 1
            else:
                agg["tries_failed"] += 1
            if entry.get("rotated"):
                agg["key_rotations"] += 1
            if agg["key_index"] is None and resolved_index is not None:
                agg["key_index"] = resolved_index
    if not try_stats:
        return by_key
    merged: list[dict[str, Any]] = []
    for item in by_key:
        agg = try_stats.pop((str(item["provider"]), str(item["key_label"])), None)
        enriched = dict(item)
        if agg is not None:
            enriched["key_index"] = agg["key_index"]
            enriched["tries_total"] = agg["tries_total"]
            enriched["tries_failed"] = agg["tries_failed"]
            enriched["tries_succeeded"] = agg["tries_succeeded"]
            enriched["key_rotations"] = agg["key_rotations"]
        else:
            enriched["key_index"] = None
            enriched["tries_total"] = 0
            enriched["tries_failed"] = 0
            enriched["tries_succeeded"] = 0
            enriched["key_rotations"] = 0
        merged.append(enriched)
    for (provider, key_label), agg in try_stats.items():
        merged.append(
            {
                "provider": provider,
                "key_label": key_label,
                "key_index": agg["key_index"],
                "requests": 0,
                "errors": 0,
                "avg_duration_ms": None,
                "results": 0,
                "tries_total": agg["tries_total"],
                "tries_failed": agg["tries_failed"],
                "tries_succeeded": agg["tries_succeeded"],
                "key_rotations": agg["key_rotations"],
            }
        )
    merged.sort(
        key=lambda entry: (
            -int(entry["requests"]),
            -int(entry["tries_total"]),
            str(entry["provider"]),
            str(entry["key_label"]),
        )
    )
    return merged


def _ensure_column(
    connection: sqlite3.Connection,
    table: str,
    column: str,
    alter_sql: str,
) -> None:
    columns = {str(row[1]) for row in connection.execute(f"PRAGMA table_info({table})")}
    if column in columns:
        return
    try:
        connection.execute(alter_sql)
    except sqlite3.OperationalError:
        # A concurrent reader/writer initialization may have won the migration race.
        columns = {
            str(row[1]) for row in connection.execute(f"PRAGMA table_info({table})")
        }
        if column not in columns:
            raise


def _rounded(value: Any) -> float | None:
    return round(float(value), 3) if value is not None else None
