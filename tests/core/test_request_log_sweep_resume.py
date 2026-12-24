"""8.86.5: the whole-table orphan sweep is skipped, sliced and resumable.

Until 8.86.5 every server start swept eight whole tables for orphans inside the
first prune pass's transaction -- 78 s of writer blocking and ~4.5 GB of reads
on the 6 GB live log (measured 2026-12-06), even when the pass deleted nothing.
The sweep now runs on the writer's idle branch in bounded key ranges, records
its progress in a versioned marker, and is skipped entirely when the previous
process stopped cleanly with nothing owed.

The data contract is unchanged: the sliced sweep deletes exactly the rows the
whole-table statements deleted. ``_reference_sweep`` below is those statements,
verbatim, so the equality test compares every table row by row.

Most tests here drive a CLOSED store from the test thread: the writer's startup
pass (clean-shutdown consume, session row) has run, and the job is then called
directly with a deadline, which is the same call the idle branch makes. A live
writer thread would race the test for the plan.
"""

import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from my_claude_code.core import request_log as request_log_module
from my_claude_code.core.media_store import MediaOutputRecord
from my_claude_code.core.request_images import CapturedImage
from my_claude_code.core.request_log import (
    RequestLogStore,
    RequestRecord,
    RouteAttempt,
    RouteAttemptOutcome,
)

_RECORDS = 12
_BASE_TS = 1_790_000_000.0


# --------------------------------------------------------------- fixture data


def _record(index: int) -> RequestRecord:
    images: list[CapturedImage] = []
    if index % 2 == 0:
        images.append(
            CapturedImage(
                sha256="img-shared",
                kind="image",
                media_type="image/png",
                source_bytes=4,
            )
        )
    if index % 5 == 0:
        images.append(
            CapturedImage(
                sha256=f"img-{index}",
                kind="image",
                media_type="image/png",
                source_bytes=5,
            )
        )
    media: list[MediaOutputRecord] = []
    if index % 4 == 0:
        media.append(
            MediaOutputRecord(
                sha256="media-shared", mime="image/png", bytes=10, stored=True
            )
        )
    if index % 6 == 0:
        media.append(
            MediaOutputRecord(
                sha256=f"media-{index}",
                mime="image/png",
                bytes=11,
                stored=index % 12 == 0,
                idx=1,
            )
        )
    prompt = (
        f"unique prompt {index} " * 20
        if index % 3 == 0
        else f"shared prompt {index % 2} " * 20
    )
    return RequestRecord(
        id=f"r{index:02d}",
        ts_epoch=_BASE_TS + index,
        endpoint="/v1/messages",
        protocol="anthropic",
        requested_model="claude-sonnet-4-5",
        provider="nvidia_nim",
        resolved_model="test-model",
        stream=True,
        input_text=prompt,
        output_text=f"reply {index % 3}",
        tokens_in=10,
        tokens_out=20,
        duration_ms=120.0,
        status="success",
        images=tuple(images),
        media_outputs=tuple(media),
        attempts=(
            RouteAttempt(
                attempt=0,
                provider="nvidia_nim",
                model_ref="nvidia_nim/test-model",
                outcome=RouteAttemptOutcome.FAILED,
                error_kind="timeout",
                duration_ms=10.0,
            ),
            RouteAttempt(
                attempt=1,
                provider="nvidia_nim",
                model_ref="nvidia_nim/test-model",
                outcome=RouteAttemptOutcome.SUCCEEDED,
                duration_ms=110.0,
            ),
        ),
    )


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A database written by the real writer and closed cleanly."""

    path = tmp_path_factory.mktemp("sweep-template") / "requests.db"
    writer = RequestLogStore(path, max_rows=0)
    for index in range(_RECORDS):
        writer.enqueue(_record(index))
    # Let the writer drain and pay the startup sweep, so this close is clean
    # and writes the marker the tests later consume.
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if (
            writer._sweep_plan == []
            and not writer._startup_sweeps_owed
            and writer._queue.empty()
        ):
            break
        time.sleep(0.01)
    writer.close()
    with closing(sqlite3.connect(path)) as conn:
        counts = {
            table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in (
                "requests",
                "request_bodies",
                "body_blobs",
                "request_images",
                "image_blobs",
                "request_attempts",
                "request_media",
                "media_blobs",
            )
        }
    # Every table the sweeps touch has rows to lose, or the comparison is empty.
    assert all(counts.values()), counts
    return path


_ORPHANS = """
INSERT INTO request_bodies (request_id, sha, input_sha)
    VALUES ('gone', 'body-orphan', NULL);
INSERT INTO body_blobs (sha, dict_id, payload)
    VALUES ('body-orphan', NULL, x'00'), ('body-unnamed', NULL, x'00');
INSERT INTO request_attempts (request_id, attempt, provider, model_ref, outcome)
    SELECT 'gone', 0, provider, model_ref, outcome FROM request_attempts LIMIT 1;
INSERT INTO request_images (request_id, position, sha)
    VALUES ('gone', 0, 'img-orphan');
INSERT INTO image_blobs (sha, kind) VALUES ('img-orphan', 'image'), (NULL, 'image');
INSERT INTO request_media (request_id, direction, idx, sha256)
    VALUES ('gone', 'out', 0, 'media-orphan');
INSERT INTO media_blobs (sha256, mime, bytes, created_at, stored)
    VALUES ('media-orphan', 'image/png', 1, 1.0, 1);
INSERT INTO request_attempt_skips (request_id, set_id) VALUES ('gone', 1);
"""


def _insert_orphans(path: Path) -> None:
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript(_ORPHANS)


def _drop_clean_marker(path: Path) -> None:
    """Make the last stop look unclean, as a crash leaves it."""

    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "DELETE FROM request_log_meta WHERE key = ?",
            (request_log_module._CLEAN_SHUTDOWN_KEY,),
        )


def _marker(path: Path, key: str) -> str | None:
    with closing(sqlite3.connect(path)) as conn:
        row = conn.execute(
            "SELECT value FROM request_log_meta WHERE key = ?", (key,)
        ).fetchone()
    return None if row is None else str(row[0])


def _copy(template: Path, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(template.read_bytes())
    return target


def _dump(path: Path) -> dict[str, list[tuple[Any, ...]]]:
    """Every data table, every row; the markers and sessions are not data."""

    with closing(sqlite3.connect(path)) as conn:
        tables = [
            str(row[0])
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
            )
            if str(row[0])
            not in ("request_log_meta", "server_sessions", "sqlite_sequence")
        ]
        dump: dict[str, list[tuple[Any, ...]]] = {}
        for table in tables:
            keys = sorted(
                (int(row[5]), str(row[1]))
                for row in conn.execute(f'PRAGMA table_info("{table}")')
                if int(row[5])
            )
            order = ", ".join(f'"{name}"' for _, name in keys) or "rowid"
            dump[table] = conn.execute(
                f'SELECT * FROM "{table}" ORDER BY {order}'
            ).fetchall()
        return dump


# ------------------------------------------------------------- the old sweep


def _reference_sweep(path: Path, deleted_files: list[tuple[str, ...]]) -> None:
    """The eight whole-table statements of every pass before 7.72.2.

    ``media_blobs`` keeps its original ``NOT EXISTS`` form: the shipped sweep
    compares the same links with ``NOT IN`` (8.86.5), and this is what proves
    the two delete the same rows.
    """

    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "DELETE FROM request_bodies WHERE NOT EXISTS ("
            " SELECT 1 FROM requests WHERE requests.id ="
            " request_bodies.request_id)"
        )
        conn.execute(
            "DELETE FROM body_blobs WHERE NOT EXISTS ("
            " SELECT 1 FROM request_bodies WHERE request_bodies.sha ="
            " body_blobs.sha OR request_bodies.input_sha = body_blobs.sha)"
        )
        conn.execute(
            "DELETE FROM request_images WHERE NOT EXISTS ("
            " SELECT 1 FROM requests WHERE requests.id ="
            " request_images.request_id)"
        )
        conn.execute(
            "DELETE FROM request_attempts WHERE NOT EXISTS ("
            " SELECT 1 FROM requests WHERE requests.id ="
            " request_attempts.request_id)"
        )
        conn.execute(
            "DELETE FROM request_attempt_skips WHERE NOT EXISTS ("
            " SELECT 1 FROM requests WHERE requests.id ="
            " request_attempt_skips.request_id)"
        )
        conn.execute(
            "DELETE FROM image_blobs WHERE NOT EXISTS ("
            " SELECT 1 FROM request_images WHERE request_images.sha ="
            " image_blobs.sha)"
        )
        conn.execute(
            "DELETE FROM request_media WHERE NOT EXISTS ("
            " SELECT 1 FROM requests WHERE requests.id ="
            " request_media.request_id)"
        )
        orphaned = [
            str(row[0])
            for row in conn.execute(
                "SELECT sha256 FROM media_blobs WHERE stored = 1"
                " AND NOT EXISTS (SELECT 1 FROM request_media"
                " WHERE request_media.sha256 = media_blobs.sha256)"
            )
        ]
        conn.execute(
            "DELETE FROM media_blobs WHERE NOT EXISTS ("
            " SELECT 1 FROM request_media WHERE request_media.sha256 ="
            " media_blobs.sha256)"
        )
        if orphaned:
            deleted_files.append(tuple(sorted(orphaned)))


# ------------------------------------------------------------------- helpers


def _traced_store(
    monkeypatch: pytest.MonkeyPatch, path: Path, *, max_rows: int = 1_000
) -> tuple[RequestLogStore, list[str]]:
    """A store whose every connection's statements are recorded from the start."""

    statements: list[str] = []
    connect = RequestLogStore._connect

    def traced(self: RequestLogStore) -> sqlite3.Connection:
        conn = connect(self)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(RequestLogStore, "_connect", traced)
    return RequestLogStore(path, max_rows=max_rows), statements


def _closed_store(
    monkeypatch: pytest.MonkeyPatch, path: Path, *, max_rows: int = 1_000
) -> tuple[RequestLogStore, list[str]]:
    """A store whose startup passed and whose writer has stopped.

    The stop sentinel is queued before the writer can reach the idle branch, so
    the sweep is never run by the thread; the startup consume has run.
    """

    store, statements = _traced_store(monkeypatch, path, max_rows=max_rows)
    store.close()
    return store, statements


def _chunk_hook(
    monkeypatch: pytest.MonkeyPatch, store: RequestLogStore
) -> list[tuple[str, Any, float]]:
    """Record (table, cursor before, seconds) for every sweep chunk."""

    chunks: list[tuple[str, Any, float]] = []
    original = store._orphan_sweep_chunk

    def hooked(conn: sqlite3.Connection) -> None:
        table = store._sweep_plan[0] if store._sweep_plan else ""
        cursor = store._sweep_through.get(table)
        started = time.perf_counter()
        try:
            original(conn)
        finally:
            chunks.append((table, cursor, time.perf_counter() - started))

    monkeypatch.setattr(store, "_orphan_sweep_chunk", hooked)
    return chunks


def _drive_sweep(store: RequestLogStore) -> None:
    """Run the job from this thread until its plan is complete."""

    conn = store._connect()
    try:
        for _attempt in range(10):
            if store._run_orphan_sweep(conn, time.monotonic() + 30.0):
                return
    finally:
        conn.close()
    raise AssertionError("the sweep plan did not finish")


def _sweep_statements(statements: list[str]) -> list[str]:
    """Only the whole-table sweep's DELETEs, not prune's targeted ones."""

    found = []
    for sql in statements:
        text = " ".join(sql.split())
        for table, key in request_log_module._ORPHAN_SWEEP_KEYS.items():
            if text.startswith(f"DELETE FROM {table} WHERE {key}"):
                found.append(text)
                break
    return found


def _assert_cursors_never_repeat(
    chunks: list[tuple[str, Any, float]],
) -> None:
    seen: set[tuple[str, Any]] = set()
    for table, cursor, _elapsed in chunks:
        assert (table, cursor) not in seen, (table, cursor)
        seen.add((table, cursor))


@pytest.fixture
def deleted_files(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...]]:
    calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        request_log_module,
        "delete_media_files",
        lambda root, shas: calls.append(tuple(sorted(shas))),
    )
    return calls


# ----------------------------------------------------------- skip after clean


def test_a_clean_stop_writes_the_marker_and_the_next_start_does_not_sweep(
    template: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _copy(template, tmp_path / "clean" / "requests.db")
    store, statements = _closed_store(monkeypatch, path)

    assert store._startup_sweeps_owed == set()
    assert _sweep_statements(statements) == []
    # Driving the job when nothing is owed runs no statement at all.
    _drive_sweep(store)
    assert _sweep_statements(statements) == []
    # And the clean stop that ends this process writes the claim again.
    raw = _marker(path, request_log_module._CLEAN_SHUTDOWN_KEY)
    assert raw is not None
    state = json.loads(raw)
    assert state["v"] == 1
    assert isinstance(state["session"], int)
    assert set(state["watermarks"]) == {
        *request_log_module._ORPHAN_SWEEP_KEYS,
        "requests",
    }


def test_the_marker_is_written_after_the_final_drain(
    template: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ordering the claim depends on: the drain commits first, then the claim.

    The marker's ``requests`` watermark names the newest row that existed when
    it was written. A record still in the queue at that moment would have made
    the claim false, so the watermark must include it.
    """

    path = _copy(template, tmp_path / "ordering" / "requests.db")
    store, _statements = _traced_store(monkeypatch, path)
    latest = RequestRecord(
        id="the-last-one",
        ts_epoch=_BASE_TS + 1000,
        endpoint="/v1/messages",
        protocol="anthropic",
        requested_model="claude-sonnet-4-5",
        provider="nvidia_nim",
        resolved_model="test-model",
        input_text="what was in flight when the stop was asked for",
        output_text="an answer",
        tokens_in=10,
        tokens_out=5,
        duration_ms=10.0,
        status="success",
    )
    store.enqueue(latest)
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        with closing(sqlite3.connect(path)) as conn:
            if conn.execute(
                "SELECT 1 FROM requests WHERE id = 'the-last-one'"
            ).fetchall():
                break
        time.sleep(0.01)
    store.close()

    state = json.loads(_marker(path, request_log_module._CLEAN_SHUTDOWN_KEY) or "{}")
    with closing(sqlite3.connect(path)) as conn:
        newest = conn.execute("SELECT MAX(rowid) FROM requests").fetchone()[0]
        written = conn.execute(
            "SELECT rowid FROM requests WHERE id = 'the-last-one'"
        ).fetchone()[0]
    assert state["watermarks"]["requests"] == newest >= written


def test_a_partial_marker_is_unclean_and_is_consumed(
    template: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A value that does not parse is absent, which is unclean: sweep."""

    path = _copy(template, tmp_path / "partial" / "requests.db")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            'UPDATE request_log_meta SET value = value || \'{"v": 1, "sess\''
            " WHERE key = ?",
            (request_log_module._CLEAN_SHUTDOWN_KEY,),
        )

    store, statements = _closed_store(monkeypatch, path)
    assert store._startup_sweeps_owed == set(request_log_module._ORPHAN_SWEEP_TABLES)
    assert _marker(path, request_log_module._CLEAN_SHUTDOWN_KEY) is None
    _drive_sweep(store)
    assert _sweep_statements(statements)


def test_a_changed_high_water_key_makes_the_claim_stale(
    template: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row written behind the marker's back -- an older version, another tool."""

    path = _copy(template, tmp_path / "stale" / "requests.db")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "INSERT INTO body_blobs (sha, dict_id, payload) VALUES ('late', NULL, x'00')"
        )

    store, statements = _closed_store(monkeypatch, path)
    assert store._startup_sweeps_owed == set(request_log_module._ORPHAN_SWEEP_TABLES)
    _drive_sweep(store)

    swept = _sweep_statements(statements)
    assert any(sql.startswith("DELETE FROM body_blobs") for sql in swept)
    with closing(sqlite3.connect(path)) as conn:
        assert not conn.execute(
            "SELECT 1 FROM body_blobs WHERE sha = 'late'"
        ).fetchall()


def test_another_store_heartbeating_the_log_prevents_the_skip(
    template: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _copy(template, tmp_path / "foreign" / "requests.db")
    with closing(sqlite3.connect(path)) as conn, conn:
        # A second store on the same log, writing right now.
        conn.execute(
            "INSERT INTO server_sessions (started_at, last_seen_at, pid, listening)"
            " VALUES (?, ?, 4242, 1)",
            (time.time(), time.time()),
        )

    store, statements = _closed_store(monkeypatch, path)
    assert store._startup_sweeps_owed == set(request_log_module._ORPHAN_SWEEP_TABLES)
    _drive_sweep(store)
    assert _sweep_statements(statements)


# -------------------------------------------------------------- unclean start


def test_an_unclean_start_sweeps_every_table_once_and_removes_the_orphans(
    template: Path,
    tmp_path: Path,
    deleted_files: list[tuple[str, ...]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _copy(template, tmp_path / "unclean" / "requests.db")
    _drop_clean_marker(path)
    _insert_orphans(path)

    reference = _copy(path, tmp_path / "reference" / "requests.db")
    _reference_sweep(reference, deleted_files)
    reference_files = list(deleted_files)
    deleted_files.clear()

    store, statements = _closed_store(monkeypatch, path)
    assert store._startup_sweeps_owed == set(request_log_module._ORPHAN_SWEEP_TABLES)
    chunks = _chunk_hook(monkeypatch, store)
    _drive_sweep(store)

    # Every owed table was walked; no chunk repeated a range.
    assert {table for table, _, _ in chunks} == set(
        request_log_module._ORPHAN_SWEEP_TABLES
    )
    _assert_cursors_never_repeat(chunks)
    for table in request_log_module._ORPHAN_SWEEP_TABLES:
        table_chunks = [1 for name, _, _ in chunks if name == table]
        table_deletes = [
            sql
            for sql in _sweep_statements(statements)
            if sql.startswith(f"DELETE FROM {table} ")
        ]
        assert len(table_deletes) == len(table_chunks)

    assert deleted_files == reference_files == [("media-orphan",)]
    assert _dump(path) == _dump(reference)
    assert _marker(path, request_log_module._ORPHAN_SWEEP_KEY) is None


def test_a_sweep_interrupted_by_an_error_resumes_from_its_cursor(
    template: Path,
    tmp_path: Path,
    deleted_files: list[tuple[str, ...]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _copy(template, tmp_path / "resume" / "requests.db")
    _drop_clean_marker(path)
    _insert_orphans(path)
    reference = _copy(path, tmp_path / "reference2" / "requests.db")
    _reference_sweep(reference, deleted_files)
    deleted_files.clear()

    store, _statements = _closed_store(monkeypatch, path)
    original = store._orphan_sweep_chunk
    chunks: list[tuple[str, Any, float]] = []

    def record(conn: sqlite3.Connection) -> None:
        table = store._sweep_plan[0] if store._sweep_plan else ""
        cursor = store._sweep_through.get(table)
        started = time.perf_counter()
        try:
            original(conn)
        finally:
            chunks.append((table, cursor, time.perf_counter() - started))

    allowed = {"left": 3}

    def failing(conn: sqlite3.Connection) -> None:
        if allowed["left"] <= 0:
            raise sqlite3.OperationalError("disk I/O error")
        allowed["left"] -= 1
        record(conn)

    monkeypatch.setattr(store, "_orphan_sweep_chunk", failing)
    conn = store._connect()
    try:
        # One slice opens the plan, runs three chunks, and is cut short.
        assert store._run_orphan_sweep(conn, time.monotonic() + 30.0) is False
        assert store._sweep_plan
        marker = json.loads(_marker(path, request_log_module._ORPHAN_SWEEP_KEY) or "{}")
        assert marker["v"] == 1 and marker["plan"]
        # The marker records progress: tables already walked are not in it.
        assert set(marker["plan"]) < set(request_log_module._ORPHAN_SWEEP_TABLES)
        # A later slice resumes: the chunk that failed is retried, and nothing
        # already walked is walked again.
        monkeypatch.setattr(store, "_orphan_sweep_chunk", record)
        for _attempt in range(20):
            if not store._sweep_plan:
                break
            store._run_orphan_sweep(conn, time.monotonic() + 30.0)
        assert not store._sweep_plan
    finally:
        conn.close()

    _assert_cursors_never_repeat(chunks)
    assert _dump(path) == _dump(reference)
    assert _marker(path, request_log_module._ORPHAN_SWEEP_KEY) is None


# -------------------------------------------------------------- slicing bound


def test_a_slice_stops_at_its_budget_and_no_chunk_blocks_the_writer(
    template: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _copy(template, tmp_path / "slice" / "requests.db")
    _drop_clean_marker(path)
    _insert_orphans(path)

    store, _statements = _closed_store(monkeypatch, path)
    chunks = _chunk_hook(monkeypatch, store)
    conn = store._connect()
    try:
        # A budget already spent: the plan is opened, nothing is swept.
        assert store._run_orphan_sweep(conn, time.monotonic()) is False
        assert chunks == []
        assert store._sweep_plan
        while store._sweep_plan:
            store._run_orphan_sweep(conn, time.monotonic() + 30.0)
    finally:
        conn.close()

    # The CI-safe bound: a chunk is one key range and finishes well inside a
    # second on a loaded runner. On the live 6 GB log the slowest single
    # statement of the old sweep was ~12 s, which is why the walk is chunked.
    assert max(elapsed for _, _, elapsed in chunks) < 1.0
    _assert_cursors_never_repeat(chunks)


# ------------------------------------------------------------------- pragmas


def test_the_writer_bounds_the_wal_and_keeps_journal_mode_and_synchronous(
    template: Path, tmp_path: Path
) -> None:
    path = _copy(template, tmp_path / "pragma" / "requests.db")
    store = RequestLogStore(path, max_rows=1_000)
    conn = store._connect()
    try:
        assert conn.execute("PRAGMA journal_size_limit").fetchone()[0] == (
            64 * 1024 * 1024
        )
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 1  # NORMAL
    finally:
        conn.close()
        store.close()


# ----------------------------------------------------- equality, independently


def test_the_sliced_sweep_deletes_exactly_what_the_whole_tables_deleted(
    template: Path,
    tmp_path: Path,
    deleted_files: list[tuple[str, ...]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _copy(template, tmp_path / "equality" / "requests.db")
    _drop_clean_marker(path)
    _insert_orphans(path)
    reference = _copy(path, tmp_path / "equality-ref" / "requests.db")

    _reference_sweep(reference, deleted_files)
    reference_files = list(deleted_files)
    deleted_files.clear()

    store, _statements = _closed_store(monkeypatch, path)
    store._sweep_chunk_rows = 1  # a chunk per row: every range boundary
    _drive_sweep(store)

    assert deleted_files == reference_files
    assert _dump(path) == _dump(reference)
    with closing(sqlite3.connect(path)) as conn:
        # Nothing an orphan should have taken survived; nothing shared went.
        assert conn.execute("SELECT COUNT(*) FROM body_blobs").fetchone()[0] > 0
        assert conn.execute("SELECT COUNT(*) FROM image_blobs").fetchone()[0] > 0
        assert not conn.execute(
            "SELECT 1 FROM request_bodies WHERE request_id = 'gone'"
        ).fetchall()
        assert not conn.execute(
            "SELECT 1 FROM request_attempt_skips WHERE request_id = 'gone'"
        ).fetchall()


def test_a_rewritten_request_owes_the_blob_sweep_and_the_job_pays_it(
    template: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A debt is never lost: what a pass does not sweep now stays owed."""

    path = _copy(template, tmp_path / "debt" / "requests.db")
    store, user_statements = _closed_store(monkeypatch, path)
    _drive_sweep(store)
    assert store._full_sweeps_owed == set()

    conn = store._connect()
    try:
        # The same request id written again replaces its links, which is what
        # makes ``_flush`` owe the blob tables.
        store._flush([_record(0)], conn)
    finally:
        conn.close()
    assert "body_blobs" in store._full_sweeps_owed
    _drive_sweep(store)
    assert store._full_sweeps_owed == set()
    assert any(
        sql.startswith("DELETE FROM body_blobs")
        for sql in _sweep_statements(user_statements)
    )


# ------------------------------------------- F-DB-4b: chunk sizes per table


def test_a_new_table_starts_at_the_smallest_chunk(
    template: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The chunk a cheap table's deletes grew to does not carry into the next.

    F-DB-4b: on the 700k sweep the 3.30 s slice was a chunk (32,768 rows) sized
    for request_bodies carried straight into body_blobs; chunks now start at
    ``_SWEEP_CHUNK_ROWS`` for each table, adapt towards half the slice, and
    never exceed ``_SWEEP_CHUNK_ROWS_MAX``.
    """

    path = _copy(template, tmp_path / "chunk" / "requests.db")
    _drop_clean_marker(path)
    _insert_orphans(path)
    store, _statements = _closed_store(monkeypatch, path)
    store._sweep_chunk_rows = 4_096
    store._sweep_chunk_table = "a-cheap-table"
    conn = store._connect()
    try:
        assert store._run_orphan_sweep(conn, time.monotonic()) is False
        assert store._sweep_plan and store._sweep_plan[0] == "request_bodies"
        store._orphan_sweep_chunk(conn)
    finally:
        conn.close()
    assert store._sweep_chunk_table == "request_bodies"
    # Reset to the smallest chunk, then at most one doubling if it was fast.
    assert store._sweep_chunk_rows <= request_log_module._SWEEP_CHUNK_ROWS * 2
    assert (
        request_log_module._SWEEP_CHUNK_ROWS == request_log_module._SWEEP_CHUNK_ROWS_MIN
    )
    assert request_log_module._SWEEP_CHUNK_ROWS_MAX <= 4_096
    assert (
        request_log_module._SWEEP_CHUNK_TARGET_SECONDS
        == request_log_module._SWEEP_SLICE_SECONDS / 2
    )
