"""F-DB-4b: the three whole-table metadata sweeps run incrementally, off the prune transaction.

``prune`` used to run the tool-catalogue sweep, the stored-once request-values
sweep and the skipped-attempt-set sweep inside its own write transaction -- a
whole pass over every ``requests`` row (and over ``request_attempt_skips``)
with the write lock held: 65 + 128 + 21 ms at 100k rows, most of the 12.74 s
transaction at 700k. A pass that is due now only owes them, durably (a marker
row in the pass's own commit), and the writer's idle branch pays them in
bounded steps. The rows deleted are the ones the whole-table sweeps delete.
"""

import shutil
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from my_claude_code.core import request_log as request_log_module
from my_claude_code.core.request_log import (
    RequestLogStore,
    RequestRecord,
    RouteAttempt,
    RouteAttemptOutcome,
    _RetiredKind,
)

_BASE_TS = 1_790_000_000.0
_RETIRED_KEY = request_log_module._RETIRED_SWEEP_KEY


def _attempts(index: int) -> tuple[RouteAttempt, ...]:
    if index % 10 == 0:
        return ()
    skipped = tuple(
        RouteAttempt(
            attempt=attempt,
            provider="zen",
            model_ref=f"zen/model-{attempt}",
            outcome=RouteAttemptOutcome.SKIPPED,
            error_kind=("paused", "not_reached")[attempt % 2],
            error_message=(
                f"paused by you #{index // 10}"
                if attempt % 2 == 0
                else f"the chain ended #{index // 10}"
            ),
            key_index=0,
            key_label="sk-a...1x",
        )
        for attempt in range(1, 2 + (index % 3))
    )
    succeeded = RouteAttempt(
        attempt=0,
        provider="p1",
        model_ref="p1/answered",
        outcome=RouteAttemptOutcome.SUCCEEDED,
        duration_ms=100.0,
        ttft_ms=50.0,
        tokens_out=10,
    )
    return (succeeded, *skipped)


def _record(index: int) -> RequestRecord:
    return RequestRecord(
        id=f"r{index:04d}",
        ts_epoch=_BASE_TS + index,
        endpoint="/v1/messages",
        protocol="anthropic",
        provider="p1",
        resolved_model="p1/answered",
        status="success",
        input_text=f"prompt {index}",
        output_text="reply",
        tokens_in=10,
        tokens_out=10,
        duration_ms=100.0,
        headers={"x-req": f"req-{index}"},
        route_chain=f"p1/model-{index}",
        params={"seed": index},
        tools=({"name": f"tool-{index}", "input_schema": {"type": "object"}},),
        attempts=_attempts(index),
    )


def _build(path: Path, count: int = 120) -> Path:
    store = RequestLogStore(path, max_rows=0, search_index=False)
    for index in range(count):
        store.enqueue(_record(index))
    store.close(timeout=30)
    return path


def _copy(source: Path, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return target


def _store_for(path: Path) -> RequestLogStore:
    store = RequestLogStore(path, max_rows=0, search_index=False)
    store.close(timeout=30)
    store._last_tool_sweep = None
    store._full_sweeps_owed.clear()
    store._startup_sweeps_owed.clear()
    store._sweep_plan = None
    return store


def _tables(path: Path) -> dict[str, list[tuple[Any, ...]]]:
    """Every data table (not the markers or the session rows)."""

    skip = {"request_log_meta", "server_sessions"}
    with closing(sqlite3.connect(path)) as conn:
        tables = [
            str(row[0])
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
            )
            if str(row[0]) not in skip
        ]
        dump: dict[str, list[tuple[Any, ...]]] = {}
        for table in tables:
            dump[table] = conn.execute(f'SELECT * FROM "{table}" ORDER BY 1').fetchall()
        return dump


def _meta(path: Path, key: str) -> str | None:
    with closing(sqlite3.connect(path)) as conn:
        row = conn.execute(
            "SELECT value FROM request_log_meta WHERE key = ?", (key,)
        ).fetchone()
    return None if row is None else str(row[0])


def _age_sessions(path: Path) -> None:
    """Make every session heartbeat old, so no store counts as foreign-active."""

    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("UPDATE server_sessions SET last_seen_at = last_seen_at - 86400")


def _count(path: Path, table: str) -> int:
    with closing(sqlite3.connect(path)) as conn:
        return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


def _pay(store: RequestLogStore, deadline_seconds: float = 30.0) -> int:
    """Drive the idle job; returns how many slices it took."""

    conn = store._connect()
    slices = 0
    try:
        for _ in range(10_000):
            slices += 1
            if store._run_retired_sweep(conn, time.monotonic() + deadline_seconds):
                return slices
        raise AssertionError("the metadata sweep never finished")
    finally:
        conn.close()


def _traced(store: RequestLogStore, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    statements: list[str] = []
    connect = store._connect

    def traced() -> sqlite3.Connection:
        conn = connect()
        conn.set_trace_callback(lambda sql: statements.append(" ".join(sql.split())))
        return conn

    monkeypatch.setattr(store, "_connect", traced)
    return statements


def _reference_sweeps(store: RequestLogStore) -> None:
    """The three whole-table statements the old prune ran, in one transaction."""

    conn = store._connect()
    try:
        with conn:
            RequestLogStore._sweep_tool_catalogues(conn)
            RequestLogStore._sweep_request_values(conn)
            RequestLogStore._sweep_skip_sets(conn)
    finally:
        conn.close()


def test_the_prune_owes_the_sweeps_and_runs_none_in_its_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _build(tmp_path / "requests.db")
    store = _store_for(path)
    statements = _traced(store, monkeypatch)
    store._max_rows = 100
    assert store.prune() == 20

    # The pass itself ran none of the whole-table sweeps; it wrote the debt.
    in_prune = list(statements)
    assert not any("NOT IN ( SELECT tool_catalogue_sha" in sql for sql in in_prune)
    assert not any(
        "SELECT DISTINCT set_id FROM request_attempt_skips" in sql for sql in in_prune
    )
    assert not any(
        "SELECT headers_ref, route_chain_ref, params_ref FROM requests WHERE headers_ref IS NOT NULL OR"
        in sql
        for sql in in_prune
    )
    marker = _meta(path, _RETIRED_KEY)
    assert marker is not None
    assert '"plan"' in marker
    assert [kind.kind for kind in store._retired_plan] == list(
        request_log_module._RETIRED_SWEEP_TABLES
    )

    # Dead metadata is still there until the idle job pays it.
    assert _count(path, "tool_catalogues") >= 1
    slices = _pay(store)
    assert slices >= 1
    assert _meta(path, _RETIRED_KEY) is None
    assert store._retired_plan == []
    after = list(statements)
    assert any("DELETE FROM tool_catalogues" in sql for sql in after)
    assert any("DELETE FROM tool_schemas" in sql for sql in after)
    assert any("DELETE FROM request_values" in sql for sql in after)
    assert any("DELETE FROM attempt_skip_sets" in sql for sql in after)


def test_rows_written_during_the_mark_are_caught_up_in_bounded_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The delete step runs no delete while more new rows remain than one catch-up.

    The mark is complete at rowid ``hi``; rows written since are caught up in
    the write transaction, a bounded step at a time. A catalogue named only by
    such a row survives; the dead ones still go.
    """

    path = _build(tmp_path / "requests.db", count=60)
    with closing(sqlite3.connect(path)) as conn:
        gone = [
            str(row[0])
            for row in conn.execute(
                "SELECT id FROM requests ORDER BY ts_epoch DESC LIMIT -1 OFFSET 40"
            )
        ]
        marks = ", ".join("?" * len(gone))
        conn.execute(f"DELETE FROM requests WHERE id IN ({marks})", gone)
        conn.commit()
    monkeypatch.setattr(request_log_module, "_RETIRED_SWEEP_ROWS", 7)
    store = _store_for(path)
    kind = _RetiredKind("tool_catalogues")
    store._retired_loaded = True
    store._retired_plan = [kind]
    store._retired_named = set()
    conn = store._connect()
    try:
        while not store._retired_mark_step(conn, kind):
            pass
        assert kind.phase == "delete"
        hi = kind.hi
        assert hi is not None
        # Nine new requests arrive after the mark: more than one 7-row
        # catch-up step, each naming a fresh catalogue.
        other = RequestLogStore(path, max_rows=0, search_index=False)
        try:
            for index in range(1_000, 1_009):
                other.enqueue(_record(index))
        finally:
            other.close(timeout=30)
        assert store._retired_delete_step(conn, kind) is False
        assert kind.phase == "mark"
        assert kind.covered > hi
        assert kind.hi == int(
            conn.execute("SELECT MAX(rowid) FROM requests").fetchone()[0]
        )
    finally:
        conn.close()
    # The rest of the catch-up and the delete finish on the next slices.
    statements = _traced(store, monkeypatch)
    _pay(store)
    with closing(sqlite3.connect(path)) as raw:
        kept = {f"tool-{index}" for index in range(1_000, 1_009)} | {
            f"tool-{index}" for index in range(20, 60)
        }
        names = {str(row[0]) for row in raw.execute("SELECT name FROM tool_schemas")}
    assert kept <= names
    assert not names & {f"tool-{index}" for index in range(0, 20)}
    assert any(sql.startswith("DELETE FROM tool_catalogues") for sql in statements), (
        statements
    )


def test_the_sweeps_delete_exactly_what_the_whole_table_sweeps_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    template = _build(tmp_path / "template.db")
    assert _count(template, "request_values") > 0
    assert _count(template, "tool_catalogues") > 0
    assert _count(template, "attempt_skip_sets") > 0
    reference = _copy(template, tmp_path / "reference" / "requests.db")
    new = _copy(template, tmp_path / "new" / "requests.db")
    for side in (reference, new):
        with closing(sqlite3.connect(side)) as conn:
            gone = [
                str(row[0])
                for row in conn.execute(
                    "SELECT id FROM requests ORDER BY ts_epoch DESC LIMIT -1 OFFSET 100"
                )
            ]
            marks = ", ".join("?" * len(gone))
            conn.execute(
                f"DELETE FROM request_attempt_skips WHERE request_id IN ({marks})", gone
            )
            conn.execute(f"DELETE FROM requests WHERE id IN ({marks})", gone)
            conn.commit()

    ref_store = _store_for(reference)
    _reference_sweeps(ref_store)

    monkeypatch.setattr(request_log_module, "_RETIRED_SWEEP_ROWS", 7)
    store = _store_for(new)
    store._retired_loaded = True
    store._retired_plan = [
        _RetiredKind(name) for name in request_log_module._RETIRED_SWEEP_TABLES
    ]
    statements = _traced(store, monkeypatch)
    _pay(store)
    marks = [
        sql
        for sql in statements
        if sql.startswith(
            "SELECT rowid, tool_catalogue_sha FROM requests WHERE rowid >"
        )
    ]
    assert len(marks) >= 2, "the mark was expected to take several bounded steps"
    assert _meta(new, _RETIRED_KEY) is None

    assert _tables(new) == _tables(reference)
    # The dead rows really went: fewer values, catalogues, schemas, skip sets.
    assert _count(new, "request_values") < _count(template, "request_values")
    assert _count(new, "tool_catalogues") < _count(template, "tool_catalogues")
    assert _count(new, "tool_schemas") < _count(template, "tool_schemas")
    assert _count(new, "attempt_skip_sets") < _count(template, "attempt_skip_sets")


def test_the_debt_is_durable_and_a_clean_stop_is_not_claimed_while_it_is_owed(
    tmp_path: Path,
) -> None:
    path = _build(tmp_path / "requests.db")
    store = _store_for(path)
    store._max_rows = 100
    assert store.prune() == 20
    assert _meta(path, _RETIRED_KEY) is not None

    # A fresh store opened on the log sees the debt: it does not claim a clean
    # stop and its idle branch pays the metadata sweeps.
    again = RequestLogStore(path, max_rows=0, search_index=False)
    try:
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            if _meta(path, _RETIRED_KEY) is None:
                break
            time.sleep(0.05)
    finally:
        again.close(timeout=30)
    assert _meta(path, _RETIRED_KEY) is None
    assert _meta(path, request_log_module._CLEAN_SHUTDOWN_KEY) is not None


def test_a_rolled_back_pass_still_owes_the_metadata_sweeps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _build(tmp_path / "requests.db")
    store = _store_for(path)

    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(store, "_save_retired_plan", fail)
    store._max_rows = 100
    assert store.prune() == 0
    assert _meta(path, _RETIRED_KEY) is None
    assert store._retired_owed == set(request_log_module._RETIRED_SWEEP_TABLES)
    monkeypatch.undo()
    _pay(store)
    assert _meta(path, _RETIRED_KEY) is None
    assert store._retired_owed == set()


def test_a_skip_row_inserted_while_the_mark_runs_is_named(
    tmp_path: Path,
) -> None:
    """The hook ``_store_skip_packs`` uses keeps a set a mid-sweep write named."""

    path = _build(tmp_path / "requests.db")
    with closing(sqlite3.connect(path)) as conn, conn:
        # A set that some row names (kept), and one only the note names.
        kept_set = int(
            conn.execute("SELECT MAX(id) FROM attempt_skip_sets").fetchone()[0]
        )
        conn.execute(
            "INSERT INTO attempt_skip_sets (digest, attempts) VALUES (x'01', '[]')"
        )
        noted_set = int(
            conn.execute("SELECT MAX(id) FROM attempt_skip_sets").fetchone()[0]
        )
        conn.execute(
            "INSERT INTO attempt_skip_sets (digest, attempts) VALUES (x'00', '[]')"
        )
    store = _store_for(path)
    _age_sessions(path)
    store._writer_session_id = None
    store._retired_loaded = True
    kind = _RetiredKind("attempt_skip_sets")
    kind.started_at = time.time()
    kind.phase = "delete"
    store._retired_plan = [kind]
    store._retired_named = {kept_set}
    # The row naming ``noted_set`` was never in the mark's key walk: the hook
    # stands in for it, as ``_store_skip_packs`` calls it on the writer thread.
    store._retired_note_skip_sets((noted_set,))
    _pay(store)
    with closing(sqlite3.connect(path)) as conn:
        left = {int(row[0]) for row in conn.execute("SELECT id FROM attempt_skip_sets")}
    assert {kept_set, noted_set} <= left
    assert _meta(path, _RETIRED_KEY) is None


def test_store_skip_packs_notes_the_sets_it_inserts(
    tmp_path: Path,
) -> None:
    path = _build(tmp_path / "requests.db", count=4)
    store = _store_for(path)
    store._retired_loaded = True
    store._retired_plan = [_RetiredKind("attempt_skip_sets")]
    store._retired_named = set()
    conn = store._connect()
    try:
        with conn:
            store._flush([_record(501)], conn)
    finally:
        conn.close()
    with closing(sqlite3.connect(path)) as raw:
        named = {
            int(row[0])
            for row in raw.execute(
                "SELECT set_id FROM request_attempt_skips WHERE request_id = 'r0501'"
            )
        }
    assert named, "the flush stored no skipped-attempt pack"
    assert named <= store._retired_named


def test_another_store_writing_skips_makes_the_mark_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A foreign heartbeat since the mark ran: the exact whole mark, in the txn."""

    path = _build(tmp_path / "requests.db")
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        kept_set = int(
            conn.execute("SELECT MAX(id) FROM attempt_skip_sets").fetchone()[0]
        )
        # A row written by "another store" after the mark began: not hooked.
        conn.execute(
            "INSERT INTO request_attempt_skips (request_id, set_id, ts_epoch,"
            " key_index, key_label) VALUES ('r-foreign', ?, 1.0, 0, 'k')",
            (kept_set,),
        )
        # ... and its session heartbeat is recent.
        conn.execute(
            "INSERT INTO server_sessions (started_at, last_seen_at, pid, host,"
            " port, listening, version) VALUES (?, ?, 1, '127.0.0.1', 8082, 1, 'x')",
            (time.time(), time.time()),
        )
    store = _store_for(path)
    store._writer_session_id = None
    store._retired_loaded = True
    kind = _RetiredKind("attempt_skip_sets")
    kind.started_at = time.time()
    kind.phase = "delete"
    store._retired_plan = [kind]
    store._retired_named = set()
    statements = _traced(store, monkeypatch)
    _pay(store)
    assert any(
        "SELECT DISTINCT set_id FROM request_attempt_skips" in sql for sql in statements
    ), statements
    with closing(sqlite3.connect(path)) as conn:
        assert (
            conn.execute(
                "SELECT 1 FROM attempt_skip_sets WHERE id = ?", (kept_set,)
            ).fetchone()
            is not None
        )
