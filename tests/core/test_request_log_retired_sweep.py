"""F-DB-4b: the three whole-table metadata sweeps run incrementally, off the prune transaction.

``prune`` used to run the tool-catalogue sweep, the stored-once request-values
sweep and the skipped-attempt-set sweep inside its own write transaction -- a
whole pass over every ``requests`` row (and over ``request_attempt_skips``)
with the write lock held: 65 + 128 + 21 ms at 100k rows, most of the 12.74 s
transaction at 700k. A pass that is due now only owes them, durably (a marker
row in the pass's own commit), and the writer's idle branch pays them in
bounded steps. The rows deleted are the ones the whole-table sweeps delete.
"""

import dataclasses
import json
import random
import shutil
import sqlite3
import threading
import time
from collections.abc import Callable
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
from my_claude_code.core.tool_catalogue import split_member_shas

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

    assert _data_tables(new) == _data_tables(reference)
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
    """A skip row a mid-sweep write inserted keeps its set (R16).

    ``_store_skip_packs`` calls the hook right after inserting the row; since
    R16 the hook is only a hint: the delete transaction takes the whole mark
    from ``request_attempt_skips`` under its write lock, so the row is what
    keeps the set and a set no row names goes, noted or not.
    """

    path = _build(tmp_path / "requests.db")
    with closing(sqlite3.connect(path)) as conn, conn:
        # A set some existing row names, and a new set a mid-sweep write
        # inserts a row for (as ``_store_skip_packs`` does, then notes it).
        kept_set = int(
            conn.execute("SELECT MAX(id) FROM attempt_skip_sets").fetchone()[0]
        )
        digest, attempts = conn.execute(
            "SELECT digest, attempts FROM attempt_skip_sets WHERE id = ?",
            (kept_set,),
        ).fetchone()
        conn.execute(
            "INSERT INTO attempt_skip_sets (digest, attempts) VALUES (?, ?)",
            (bytes(digest) + b"x", attempts),
        )
        noted_set = int(
            conn.execute("SELECT MAX(id) FROM attempt_skip_sets").fetchone()[0]
        )
        conn.execute(
            "INSERT INTO request_attempt_skips"
            " (request_id, set_id, ts_epoch, key_index, key_label)"
            " VALUES ('r-mid-sweep', ?, 1.0, 0, 'k')",
            (noted_set,),
        )
        # A set nothing names: the hook notes it too, and the whole mark still
        # drops it.
        conn.execute(
            "INSERT INTO attempt_skip_sets (digest, attempts) VALUES (x'00', '[]')"
        )
        unnamed_set = int(
            conn.execute("SELECT MAX(id) FROM attempt_skip_sets").fetchone()[0]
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
    # The row written after the mark was never in its key walk; the hook is
    # what ``_store_skip_packs`` calls on the writer thread.
    store._retired_note_skip_sets((noted_set, unnamed_set))
    _pay(store)
    with closing(sqlite3.connect(path)) as conn:
        left = {int(row[0]) for row in conn.execute("SELECT id FROM attempt_skip_sets")}
    assert {kept_set, noted_set} <= left
    assert unnamed_set not in left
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


# -------------------------------------------- R16: authoritative recheck ----


def _at_ts(index: int, ts: float, **changes: Any) -> RequestRecord:
    return dataclasses.replace(_record(index), ts_epoch=ts, **changes)


def _out_of_order(path: Path) -> Path:
    """Three requests whose newest rowid holds the oldest timestamp.

    Prune orders by ``ts_epoch``, so a cap of two removes the row at rowid 3
    -- the newest rowid -- and the next request written takes rowid 3 again.
    """

    store = RequestLogStore(path, max_rows=0, search_index=False)
    store.enqueue(_at_ts(0, _BASE_TS + 100.0))
    store.enqueue(_at_ts(1, _BASE_TS + 200.0))
    store.enqueue(_at_ts(2, _BASE_TS + 50.0))
    store.close(timeout=30)
    return path


_REF_COLUMNS = (
    ("headers_ref", "request_values", "id"),
    ("route_chain_ref", "request_values", "id"),
    ("params_ref", "request_values", "id"),
    ("tool_catalogue_sha", "tool_catalogues", "sha"),
)


def _dangling(path: Path) -> dict[str, int]:
    """Counts of retained rows naming metadata that is no longer stored."""

    with closing(sqlite3.connect(path)) as conn:
        counts = {
            column: int(
                conn.execute(
                    f"SELECT COUNT(*) FROM requests WHERE {column} IS NOT NULL"
                    f" AND NOT EXISTS (SELECT 1 FROM {table} m"
                    f" WHERE m.{key} = requests.{column})"
                ).fetchone()[0]
            )
            for column, table, key in _REF_COLUMNS
        }
        schemas = {
            bytes(row[0]) for row in conn.execute("SELECT sha FROM tool_schemas")
        }
        counts["tool_schemas"] = sum(
            1
            for (member_shas,) in conn.execute(
                "SELECT member_shas FROM tool_catalogues"
            )
            for sha in split_member_shas(bytes(member_shas))
            if sha not in schemas
        )
        counts["attempt_skip_sets"] = int(
            conn.execute(
                "SELECT COUNT(*) FROM request_attempt_skips s WHERE NOT EXISTS"
                " (SELECT 1 FROM attempt_skip_sets a WHERE a.id = s.set_id)"
            ).fetchone()[0]
        )
    return counts


def _assert_no_dangling(path: Path) -> None:
    dangling = _dangling(path)
    assert not any(dangling.values()), dangling


_REFERENCE_SWEEPS = {
    "tool_catalogues": RequestLogStore._sweep_tool_catalogues,
    "request_values": RequestLogStore._sweep_request_values,
    "attempt_skip_sets": RequestLogStore._sweep_skip_sets,
}


def _reference_sweeps_for(store: RequestLogStore, kinds: tuple[str, ...]) -> None:
    conn = store._connect()
    try:
        with conn:
            for kind in kinds:
                _REFERENCE_SWEEPS[kind](conn)
    finally:
        conn.close()


def _data_tables(path: Path) -> dict[str, list[tuple[Any, ...]]]:
    """``_tables`` without the session rows' ``sqlite_sequence`` counter.

    The session table is excluded as a marker by ``_tables``; the counter
    ``server_sessions`` advances by one each time a store is opened to run
    the oracle on a copy, which is not data either.
    """

    tables = _tables(path)
    tables["sqlite_sequence"] = [
        row for row in tables["sqlite_sequence"] if str(row[0]) != "server_sessions"
    ]
    return tables


def _assert_matches_reference_sweeps(
    path: Path,
    tmp_path: Path,
    name: str,
    kinds: tuple[str, ...] = request_log_module._RETIRED_SWEEP_TABLES,
) -> None:
    """A drained fixed sweep leaves the tables the whole-table sweeps leave."""

    copy = _copy(path, tmp_path / name / "requests.db")
    reference = _store_for(copy)
    _reference_sweeps_for(reference, kinds)
    assert _data_tables(path) == _data_tables(copy)


def _complete_mark(store: RequestLogStore, name: str) -> _RetiredKind:
    """Run one kind's mark to completion on a store with no writer thread."""

    store._retired_loaded = True
    kind = _RetiredKind(name)
    store._retired_plan = [kind]
    store._retired_named = set()
    conn = store._connect()
    try:
        while not store._retired_mark_step(conn, kind):
            pass
    finally:
        conn.close()
    assert kind.phase == "delete"
    return kind


def _flush_direct(store: RequestLogStore, *records: RequestRecord) -> None:
    """Write through the real batch path, as the writer would."""

    conn = store._connect()
    try:
        store._inserts_since_prune = 0
        store._flush(list(records), conn)
        store._inserts_since_prune = 0
    finally:
        conn.close()


def test_a_reused_rowid_after_a_deferred_delete_keeps_its_new_values(
    tmp_path: Path,
) -> None:
    """R16 (audit P1): a busy-deferred delete must not trust the old mark.

    The mark completes, then the delete transaction meets another connection
    holding the write lock (``BEGIN IMMEDIATE``) and backs off, keeping its
    stale in-memory set. Prune then removes the oldest request, whose row is
    the newest rowid, and the next request (with its own new headers, route
    chain and params) lands on that reused rowid. On v8.96.14 the retry
    deleted the new value -- ``dangling=[('replacement', 3)]``.
    """

    path = _out_of_order(tmp_path / "requests.db")
    store = _store_for(path)
    kind = _complete_mark(store, "request_values")
    assert (kind.hi, kind.covered) == (3, 3)
    conn = store._connect()
    holder = sqlite3.connect(path, timeout=10, isolation_level=None)
    try:
        conn.execute("PRAGMA busy_timeout=50")
        holder.execute("BEGIN IMMEDIATE")
        # The delete transaction is deferred by the held write lock: the
        # plan stays in "delete" with the mark's stale set.
        assert store._run_retired_sweep(conn, time.monotonic() + 30.0) is False
        assert store._retired_plan[0].phase == "delete"
        marker = _meta(path, _RETIRED_KEY)
        assert marker is not None and '"phase": "delete"' in marker
        holder.execute("ROLLBACK")

        # Prune's own deletion (by timestamp) removes the top-rowid old row.
        with closing(sqlite3.connect(path)) as raw, raw:
            raw.execute(
                "DELETE FROM requests WHERE id IN ("
                " SELECT id FROM requests ORDER BY ts_epoch DESC LIMIT -1 OFFSET ?)",
                (2,),
            )
        # The replacement request reuses rowid 3 and stores its own values.
        store._inserts_since_prune = 0
        store._flush([_record(3)], conn)
        with closing(sqlite3.connect(path)) as raw:
            row = raw.execute(
                "SELECT rowid, headers_ref FROM requests WHERE id = 'r0003'"
            ).fetchone()
        assert row is not None and int(row[0]) == 3
        assert row[1] is not None
        assert int(row[1]) not in {int(value) for value in store._retired_named}
        _pay(store)
    finally:
        conn.close()
        holder.close()
    assert _meta(path, _RETIRED_KEY) is None
    _assert_no_dangling(path)
    got = store.get_request("r0003")
    assert got is not None
    assert got["headers"] == {"x-req": "req-3"}
    assert got["route_chain"] == "p1/model-3"
    assert got["params"] == {"seed": 3}
    _assert_matches_reference_sweeps(
        path, tmp_path, "reused-deferred", ("request_values",)
    )


def test_a_prune_deleting_an_old_ts_top_row_never_dangles_a_reused_row(
    tmp_path: Path,
) -> None:
    """R16 (audit P0 shape): a real prune removes the old top row; its rowid is reused."""

    path = _out_of_order(tmp_path / "requests.db")
    store = _store_for(path)
    store._max_rows = 2
    kind = _complete_mark(store, "request_values")
    assert (kind.hi, kind.covered) == (3, 3)
    assert store.prune() == 1
    # Prune owed the three sweeps durably; the request_values kind keeps its
    # completed mark and stale set (covered = 3).
    assert [k.kind for k in store._retired_plan] == list(
        request_log_module._RETIRED_SWEEP_TABLES
    )
    _flush_direct(store, _record(3))
    with closing(sqlite3.connect(path)) as raw:
        row = raw.execute("SELECT rowid FROM requests WHERE id = 'r0003'").fetchone()
    assert row is not None and int(row[0]) == 3, "the rowid was expected to be reused"
    _pay(store)
    assert _meta(path, _RETIRED_KEY) is None
    _assert_no_dangling(path)
    got = store.get_request("r0003")
    assert got is not None
    assert got["headers"] == {"x-req": "req-3"}
    assert got["params"] == {"seed": 3}
    _assert_matches_reference_sweeps(path, tmp_path, "reused-prune")


def test_clear_log_during_an_inflight_sweep_keeps_new_metadata(
    tmp_path: Path,
) -> None:
    """R16 (P2): Clear log cancels the retired plan; new metadata after it stays."""

    path = _build(tmp_path / "requests.db", count=12)
    store = _store_for(path)
    kind = _complete_mark(store, "request_values")
    assert (kind.hi, kind.covered) == (12, 12)
    errors: list[Exception] = []

    def clear() -> None:
        try:
            store.clear()
        except Exception as exc:  # recorded and asserted below
            errors.append(exc)

    thread = threading.Thread(target=clear)
    thread.start()
    thread.join(30)
    assert not thread.is_alive()
    assert errors == []
    assert _meta(path, _RETIRED_KEY) is None, "clear() left the retired sweep marker"
    assert store._retired_plan == [] and store._retired_loaded is False
    # New requests after the Clear: rowids start at 1 again while
    # request_values ids keep counting up past the old mark's coverage.
    writer = RequestLogStore(path, max_rows=0, search_index=False)
    try:
        writer.enqueue(_record(100))
        writer.enqueue(_record(101))
    finally:
        writer.close(timeout=30)
    _pay(store)
    assert _meta(path, _RETIRED_KEY) is None
    _assert_no_dangling(path)
    for index in (100, 101):
        got = store.get_request(f"r{index:04d}")
        assert got is not None
        assert got["headers"] == {"x-req": f"req-{index}"}
        assert got["params"] == {"seed": index}
    _assert_matches_reference_sweeps(
        path, tmp_path, "clear-inflight", ("request_values",)
    )


def test_tool_catalogues_and_schemas_survive_a_reused_rowid(tmp_path: Path) -> None:
    """R16 (P4): the catalogue and schema of a request on a reused rowid stay."""

    path = _out_of_order(tmp_path / "requests.db")
    store = _store_for(path)
    store._max_rows = 2
    kind = _complete_mark(store, "tool_catalogues")
    assert (kind.hi, kind.covered) == (3, 3)
    assert store.prune() == 1
    # A new tool, so a new catalogue and a schema of its own.
    _flush_direct(store, _record(3))
    with closing(sqlite3.connect(path)) as raw:
        row = raw.execute(
            "SELECT rowid, tool_catalogue_sha FROM requests WHERE id = 'r0003'"
        ).fetchone()
    assert row is not None and int(row[0]) == 3
    assert row[1] is not None
    sha = bytes(row[1])
    _pay(store)
    assert _meta(path, _RETIRED_KEY) is None
    _assert_no_dangling(path)
    with closing(sqlite3.connect(path)) as raw:
        raw.row_factory = sqlite3.Row
        catalogue = store._fetch_tool_catalogue(raw, sha)
    assert catalogue is not None
    assert [tool["name"] for tool in catalogue["tools"]] == ["tool-3"]
    found = store.requests_carrying_tool("tool-3")
    assert found["rows"] and found["rows"][0]["id"] == "r0003"
    got = store.get_request("r0003")
    assert got is not None and got["tool_catalogue"] is not None
    assert got["tool_catalogue"]["tools"][0]["name"] == "tool-3"
    _assert_matches_reference_sweeps(path, tmp_path, "reused-catalogue")


def test_a_late_foreign_skip_set_is_not_deleted_by_an_old_heartbeat(
    tmp_path: Path,
) -> None:
    """R16 (P7): a foreign store's skip set written after the mark survives.

    Its session heartbeat is older than the 120 s window the old fallback
    tested, so v8.96.14 trusted the mark and deleted the set; the whole mark
    under the delete transaction's write lock keeps it.
    """

    path = _build(tmp_path / "requests.db", count=12)
    store = _store_for(path)
    _age_sessions(path)
    store._writer_session_id = None
    kind = _complete_mark(store, "attempt_skip_sets")
    assert kind.phase == "delete"
    old = time.time() - 300.0
    with closing(sqlite3.connect(path)) as raw, raw:
        digest, attempts = raw.execute(
            "SELECT digest, attempts FROM attempt_skip_sets LIMIT 1"
        ).fetchone()
        raw.execute(
            "INSERT INTO server_sessions"
            " (started_at, last_seen_at, pid, host, port, listening, version)"
            " VALUES (?, ?, 4242, '127.0.0.1', 8082, 1, 'x')",
            (old, old),
        )
        cursor = raw.execute(
            "INSERT INTO attempt_skip_sets (digest, attempts) VALUES (?, ?)",
            (bytes(digest) + b"!", attempts),
        )
        foreign_set = int(cursor.lastrowid or 0)
        raw.execute(
            "INSERT INTO request_attempt_skips"
            " (request_id, set_id, ts_epoch, key_index, key_label)"
            " VALUES ('req-z-foreign', ?, 1.0, 0, 'k')",
            (foreign_set,),
        )
    assert foreign_set not in {int(set_id) for set_id in store._retired_named}
    _pay(store)
    assert _meta(path, _RETIRED_KEY) is None
    with closing(sqlite3.connect(path)) as raw:
        raw.row_factory = sqlite3.Row
        assert (
            raw.execute(
                "SELECT 1 FROM attempt_skip_sets WHERE id = ?", (foreign_set,)
            ).fetchone()
            is not None
        )
        sample = store._skip_rows(raw, ["r0001", "req-z-foreign"], cache=False)
    assert sample.get("r0001")
    assert len(sample.get("req-z-foreign", ())) == len(sample["r0001"])
    _assert_no_dangling(path)
    _assert_matches_reference_sweeps(
        path, tmp_path, "foreign-skip-set", ("attempt_skip_sets",)
    )


def test_same_id_rewrite_does_not_lose_its_new_value(tmp_path: Path) -> None:
    """R16: an ``INSERT OR REPLACE`` of one request keeps the new value.

    The replacement lands on a new rowid (the audit's P3: not a reuse
    vector), and the sweep must keep the rewritten row's value while it
    deletes the old one nothing names any more.
    """

    template = _build(tmp_path / "template.db", count=4)
    path = _copy(template, tmp_path / "run" / "requests.db")
    store = _store_for(path)
    kind = _complete_mark(store, "request_values")
    assert kind.phase == "delete"
    rewritten = dataclasses.replace(
        _record(3), headers={"x-req": "rewritten"}, params={"seed": 33}
    )
    _flush_direct(store, rewritten)
    with closing(sqlite3.connect(path)) as raw:
        row = raw.execute("SELECT rowid FROM requests WHERE id = 'r0003'").fetchone()
    assert kind.hi is not None
    assert row is not None and int(row[0]) > kind.hi, (
        "the rewrite was expected to take a rowid above the mark"
    )
    _pay(store)
    assert _meta(path, _RETIRED_KEY) is None
    _assert_no_dangling(path)
    got = store.get_request("r0003")
    assert got is not None
    assert got["headers"] == {"x-req": "rewritten"}
    assert got["params"] == {"seed": 33}
    _assert_matches_reference_sweeps(
        path, tmp_path, "same-id-rewrite", ("request_values",)
    )


def test_restart_between_mark_and_delete_still_keeps_reused_rows(
    tmp_path: Path,
) -> None:
    """R16 guard (audit P6): a restart resets progress and re-marks the reused row."""

    path = _out_of_order(tmp_path / "requests.db")
    store = _store_for(path)
    kind = _complete_mark(store, "request_values")
    assert (kind.hi, kind.covered) == (3, 3)
    with closing(sqlite3.connect(path)) as raw, raw:
        raw.execute(
            "DELETE FROM requests WHERE id IN ("
            " SELECT id FROM requests ORDER BY ts_epoch DESC LIMIT -1 OFFSET ?)",
            (2,),
        )
    _flush_direct(store, _record(3))
    assert _meta(path, _RETIRED_KEY) is not None
    # A fresh process: the marker is read again with its progress reset.
    again = _store_for(path)
    again._retired_loaded = False
    again._retired_plan = []
    again._retired_named.clear()
    again._retired_owed.clear()
    _pay(again)
    assert _meta(path, _RETIRED_KEY) is None
    _assert_no_dangling(path)
    got = again.get_request("r0003")
    assert got is not None and got["headers"] == {"x-req": "req-3"}
    _assert_matches_reference_sweeps(path, tmp_path, "restart", ("request_values",))


def test_in_order_prune_is_unchanged(tmp_path: Path) -> None:
    """R16 negative control (audit P5): in-order prune leaves the reference's tables."""

    template = _build(tmp_path / "template.db", count=60)
    new = _copy(template, tmp_path / "new" / "requests.db")
    reference = _copy(template, tmp_path / "reference" / "requests.db")
    for side in (new, reference):
        with closing(sqlite3.connect(side)) as conn, conn:
            gone = [
                str(row[0])
                for row in conn.execute(
                    "SELECT id FROM requests ORDER BY ts_epoch DESC LIMIT -1 OFFSET 40"
                )
            ]
            marks = ", ".join("?" * len(gone))
            conn.execute(
                f"DELETE FROM request_attempt_skips WHERE request_id IN ({marks})", gone
            )
            conn.execute(f"DELETE FROM requests WHERE id IN ({marks})", gone)
    records = [_record(index) for index in range(1_000, 1_005)]
    for side in (new, reference):
        _flush_direct(_store_for(side), *records)
    ref_store = _store_for(reference)
    _reference_sweeps(ref_store)
    store = _store_for(new)
    store._retired_loaded = True
    store._retired_plan = [
        _RetiredKind(name) for name in request_log_module._RETIRED_SWEEP_TABLES
    ]
    store._retired_named = set()
    _pay(store)
    assert _meta(new, _RETIRED_KEY) is None
    _assert_no_dangling(new)
    assert _data_tables(new) == _data_tables(reference)


def test_history_conversion_rowid_moves_do_not_dangle_values(
    tmp_path: Path,
) -> None:
    """R16: converting inline metadata mid-sweep moves rows; their values stay."""

    path = tmp_path / "requests.db"
    inline = RequestLogStore(
        path, max_rows=0, search_index=False, compress_bodies=False
    )
    inline.enqueue(_at_ts(0, _BASE_TS + 100.0))
    inline.enqueue(_at_ts(1, _BASE_TS + 200.0))
    inline.enqueue(_at_ts(2, _BASE_TS + 50.0))
    inline.close(timeout=30)
    store = _store_for(path)
    kind = _complete_mark(store, "request_values")
    assert (kind.hi, kind.covered) == (3, 3)
    # Prune removes the oldest row (rowid 3): the table's top rowid is 2 again,
    # under the mark's coverage of 3.
    with closing(sqlite3.connect(path)) as raw, raw:
        gone = [
            str(row[0])
            for row in raw.execute(
                "SELECT id FROM requests ORDER BY ts_epoch DESC LIMIT -1 OFFSET 2"
            )
        ]
        marks = ", ".join("?" * len(gone))
        raw.execute(
            f"DELETE FROM request_attempt_skips WHERE request_id IN ({marks})", gone
        )
        raw.execute(f"DELETE FROM requests WHERE id IN ({marks})", gone)
    conn = store._connect()
    try:
        # History conversion stores the two remaining inline rows once and
        # moves them to the end: rowid 1 -> 3 (the mark's covered rowid) and
        # rowid 2 -> 4.
        assert store._convert_metadata_step(conn)
        moved = conn.execute(
            "SELECT rowid, id, headers_ref FROM requests ORDER BY rowid"
        ).fetchall()
    finally:
        conn.close()
    assert [(int(row[0]), str(row[1])) for row in moved] == [
        (3, "r0000"),
        (4, "r0001"),
    ]
    assert all(row[2] is not None for row in moved), [tuple(r) for r in moved]
    _pay(store)
    assert _meta(path, _RETIRED_KEY) is None
    _assert_no_dangling(path)
    for index in (0, 1):
        got = store.get_request(f"r{index:04d}")
        assert got is not None
        assert got["headers"] == {"x-req": f"req-{index}"}
        assert got["params"] == {"seed": index}
    _assert_matches_reference_sweeps(
        path, tmp_path, "history-conversion", ("request_values",)
    )


def _build_interleaved_template(path: Path) -> Path:
    """30 requests: inline and compressed metadata, written out of ts order.

    The last two rows written are requests 1 and 0, so the newest rowids hold
    the oldest timestamps -- the shape a prune can remove and reuse.
    """

    inline = list(range(3, 30, 3))
    compressed = [index for index in range(30) if index not in set(inline)]
    compressed = [index for index in compressed if index not in (0, 1)] + [1, 0]
    for part, compress in ((inline, False), (compressed, True)):
        store = RequestLogStore(
            path, max_rows=0, search_index=False, compress_bodies=compress
        )
        for index in part:
            store.enqueue(_record(index))
        store.close(timeout=30)
    return path


def _sweep_step(store: RequestLogStore, conn: sqlite3.Connection) -> bool:
    """One step of the retired job, in ``_run_retired_sweep``'s own order.

    Returns True when nothing is left in the plan.
    """

    if not store._retired_plan:
        return True
    kind = store._retired_plan[0]
    if kind.phase == "mark":
        store._retired_mark_step(conn, kind)
        return False
    if store._retired_delete_step(conn, kind):
        store._retired_plan.pop(0)
        store._retired_named.clear()
        with conn:
            store._save_retired_plan(conn)
    return not store._retired_plan


def _flush_both(
    new_store: RequestLogStore, ref_store: RequestLogStore, records: list[RequestRecord]
) -> None:
    for store in (new_store, ref_store):
        _flush_direct(store, *records)
        store._full_sweeps_owed.clear()
        store._startup_sweeps_owed.clear()


def _prune_both(
    new_store: RequestLogStore, ref_store: RequestLogStore, cap: int
) -> int:
    removed = 0
    for store in (new_store, ref_store):
        store._last_tool_sweep = None
        store._full_sweeps_owed.clear()
        store._startup_sweeps_owed.clear()
        store._retired_owed.clear()
        store._max_rows = cap
        removed = store.prune()
        store._full_sweeps_owed.clear()
        store._startup_sweeps_owed.clear()
    return removed


def test_the_fixed_sweep_matches_the_reference_sweeps_on_identical_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R16 equality contract: seeded interleavings against the reference sweeps.

    Every seed runs the same schedule on two identical copies. The new copy's
    retired job is stepped slice by slice while prune, insert, same-id
    rewrite, history conversion and Clear log land between its slices; every
    data operation is mirrored on the reference copy. Once the fixed job has
    drained, the reference's whole-table sweeps run on its copy: the tables
    must agree exactly and no retained row may name missing metadata.
    """

    monkeypatch.setattr(request_log_module, "_RETIRED_SWEEP_ROWS", 4)
    template = _build_interleaved_template(tmp_path / "template.db")
    for seed in range(1, 9):
        rng = random.Random(seed)
        new = _copy(template, tmp_path / f"new-{seed}" / "requests.db")
        reference = _copy(template, tmp_path / f"ref-{seed}" / "requests.db")
        new_store = _store_for(new)
        ref_store = _store_for(reference)
        new_conn = new_store._connect()
        ref_conn = ref_store._connect()
        next_index = 1_000
        try:
            new_store._retired_loaded = True
            new_store._retired_plan = [
                _RetiredKind(name) for name in request_log_module._RETIRED_SWEEP_TABLES
            ]
            new_store._retired_named = set()
            for round_number in range(24):
                _sweep_step(new_store, new_conn)
                op = rng.choice(
                    ("insert", "insert", "replace", "prune", "convert", "clear")
                )
                if op == "insert":
                    count = rng.randint(1, 3)
                    records = [
                        _record(index)
                        for index in range(next_index, next_index + count)
                    ]
                    next_index += count
                    _flush_both(new_store, ref_store, records)
                elif op == "replace":
                    # Rewrite a request that is still retained, with fresh
                    # text for its metadata: a real same-id replacement never
                    # re-references anything an earlier sweep already deleted,
                    # so both copies stay directly comparable row for row.
                    with closing(sqlite3.connect(new)) as raw:
                        ids = [
                            str(row[0])
                            for row in raw.execute(
                                "SELECT id FROM requests ORDER BY id"
                            )
                        ]
                    if ids:
                        index = int(rng.choice(ids)[1:])
                        replaced = dataclasses.replace(
                            _record(index),
                            headers={"x-req": f"again-{index}-{round_number}"},
                            params={"seed": index, "again": round_number},
                            ts_epoch=_BASE_TS + 500.0 + round_number,
                        )
                        _flush_both(new_store, ref_store, [replaced])
                elif op == "prune":
                    with closing(sqlite3.connect(new)) as raw:
                        total = int(
                            raw.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
                        )
                    if total >= 2:
                        cap = total - rng.randint(1, min(4, total - 1))
                        assert _prune_both(new_store, ref_store, cap) >= 1
                elif op == "convert":
                    assert new_store._convert_metadata_step(new_conn)
                    assert ref_store._convert_metadata_step(ref_conn)
                elif op == "clear" and rng.random() < 0.15:
                    new_store.clear()
                    ref_store.clear()
            # A final prune that removes rows owes the sweeps on the final
            # state (after a Clear the plan is empty); the fixed job drains.
            with closing(sqlite3.connect(new)) as raw:
                total = int(raw.execute("SELECT COUNT(*) FROM requests").fetchone()[0])
            if total < 2:
                # A schedule that ended on Clear log has too few rows to
                # prune; write two so the final prune removes one and owes.
                count = 2 - total
                records = [_record(next_index + offset) for offset in range(count)]
                next_index += count
                _flush_both(new_store, ref_store, records)
                total += count
            assert _prune_both(new_store, ref_store, total - 1) >= 1
            for _step in range(20_000):
                if _sweep_step(new_store, new_conn):
                    break
            else:
                raise AssertionError("the fixed sweep never drained")
            assert _meta(new, _RETIRED_KEY) is None, seed
        finally:
            new_conn.close()
            ref_conn.close()
        _assert_no_dangling(new)
        _reference_sweeps(ref_store)
        produced = _data_tables(new)
        expected = _data_tables(reference)
        if produced != expected:
            for table in produced:
                if produced[table] != expected.get(table):
                    raise AssertionError(
                        (seed, table, produced[table], expected.get(table))
                    )
            raise AssertionError((seed, "missing tables", sorted(expected)))


class _PlanListHook(list[Any]):
    """A plan list whose ``sort`` (between the owe's merge and its save) calls back.

    Stands for a thread switch at the merge's sort key; the callback starts
    Clear Log's post-commit reset on another thread.
    """

    def __init__(self, on_sort: Callable[[], None]) -> None:
        super().__init__()
        self._on_sort: Callable[[], None] | None = on_sort

    def sort(self, *, key: Any = None, reverse: bool = False) -> None:
        hook = self._on_sort
        self._on_sort = None
        assert hook is not None
        hook()
        super().sort(key=key, reverse=reverse)


class _OwedSetHook(set[Any]):
    """An owed set whose ``update`` calls back before returning."""

    def __init__(self, on_update: Callable[[], None]) -> None:
        super().__init__()
        self._on_update: Callable[[], None] | None = on_update

    def update(self, *others: Any) -> None:
        hook = self._on_update
        self._on_update = None
        assert hook is not None
        hook()
        super().update(*others)


def _clear_reset(store: RequestLogStore) -> None:
    """The exact statements of ``clear()``'s post-commit in-memory reset."""

    with store._retired_lock:
        store._retired_plan = []
        store._retired_loaded = False
        store._retired_named.clear()
        store._retired_owed.clear()


def test_clear_reset_never_interleaves_inside_the_prunes_owe(tmp_path: Path) -> None:
    """PR554-C-C0-1: Clear Log's in-memory reset vs the prune's owe.

    A prune that removed rows owes the three metadata sweeps inside its own
    transaction. Clear Log's reset runs on the admin thread right after its
    erase commits. Without a shared lock the reset can land between the owe's
    merge and its save: the save then reads the emptied plan and deletes the
    marker -- the newly owed kinds are neither persisted nor in memory (dead
    metadata lingers until a later owe or a restart). Under the lock the two
    are serialised: either the reset ran first and the owe writes the marker
    truthfully from the empty plan, or the owe writes it first and the reset
    that follows leaves that truthful marker for the next idle slice.
    """

    path = _build(tmp_path / "requests.db", count=12)
    store = _store_for(path)
    # The state an earlier prune left: the plan is loaded and on disk.
    store._retired_loaded = True
    store._retired_plan = []
    store._retired_owed = set()
    conn = store._connect()
    try:
        with conn:
            store._owe_retired_sweeps(conn, *request_log_module._RETIRED_SWEEP_TABLES)
    finally:
        conn.close()
    assert _meta(path, _RETIRED_KEY) is not None

    reset_threads: list[threading.Thread] = []
    finished_inside: list[bool] = []

    def reset_on_the_admin_thread() -> None:
        thread = threading.Thread(target=_clear_reset, args=(store,))
        reset_threads.append(thread)
        thread.start()
        # Bounded: under the lock the reset cannot complete until this owe
        # returns; without it the reset finishes at once.
        thread.join(0.5)
        finished_inside.append(not thread.is_alive())

    store._retired_plan = _PlanListHook(reset_on_the_admin_thread)
    writer = store._connect()
    try:
        with writer:
            writer.execute(
                "DELETE FROM requests WHERE id IN ("
                " SELECT id FROM requests ORDER BY ts_epoch DESC LIMIT -1 OFFSET 2)"
            )
            store._owe_retired_sweeps(writer, *request_log_module._RETIRED_SWEEP_TABLES)
    finally:
        writer.close()
    for thread in reset_threads:
        thread.join(30)
        assert not thread.is_alive()
    assert finished_inside == [False], "the clear reset ran inside the owe"

    marker = _meta(path, _RETIRED_KEY)
    assert marker is not None, "the prune's owed sweeps were lost: no marker, no memory"
    owed = {entry["kind"] for entry in json.loads(marker)["plan"]}
    assert owed == set(request_log_module._RETIRED_SWEEP_TABLES)
    # The truthfully owed marker is paid against what is left of the log.
    _pay(store)
    assert _meta(path, _RETIRED_KEY) is None
    _assert_no_dangling(path)


def test_clear_reset_before_the_prunes_owe_is_re_owed_truthfully(
    tmp_path: Path,
) -> None:
    """PR554-C-C0-1, the other serialised order: reset first, then the owe."""

    path = _build(tmp_path / "requests.db", count=12)
    store = _store_for(path)
    store._retired_loaded = True
    store._retired_plan = [_RetiredKind("request_values")]
    store._retired_owed = set()
    _clear_reset(store)
    writer = store._connect()
    try:
        with writer:
            writer.execute("DELETE FROM requests WHERE id = 'r0001'")
            store._owe_retired_sweeps(writer, *request_log_module._RETIRED_SWEEP_TABLES)
    finally:
        writer.close()
    marker = _meta(path, _RETIRED_KEY)
    assert marker is not None
    owed = {entry["kind"] for entry in json.loads(marker)["plan"]}
    assert owed == set(request_log_module._RETIRED_SWEEP_TABLES)
    assert store._retired_loaded is True
    assert {kind.kind for kind in store._retired_plan} == owed
    _pay(store)
    assert _meta(path, _RETIRED_KEY) is None
    _assert_no_dangling(path)


def test_the_rollback_reset_keeps_its_owe_against_a_clear_reset(
    tmp_path: Path,
) -> None:
    """PR554-C-C0-1: a Clear Log reset arriving during the rollback reset."""

    path = _build(tmp_path / "requests.db", count=4)
    store = _store_for(path)
    store._retired_loaded = True
    store._retired_plan = []
    store._retired_owed = set()
    reset_threads: list[threading.Thread] = []
    finished_inside: list[bool] = []

    def reset_on_the_admin_thread() -> None:
        thread = threading.Thread(target=_clear_reset, args=(store,))
        reset_threads.append(thread)
        thread.start()
        thread.join(0.5)
        finished_inside.append(not thread.is_alive())

    store._retired_owed = _OwedSetHook(reset_on_the_admin_thread)
    store._retired_reset(*request_log_module._RETIRED_SWEEP_TABLES)
    for thread in reset_threads:
        thread.join(30)
        assert not thread.is_alive()
    assert finished_inside == [False], "the clear reset ran inside the reset"
    assert store._retired_plan == []
    assert store._retired_loaded is False


def test_every_retired_plan_mutator_takes_the_retired_lock(
    tmp_path: Path,
) -> None:
    """PR554-C-C0-1: the owe, the rollback reset and the skip-set hint all lock."""

    path = _build(tmp_path / "requests.db", count=4)
    store = _store_for(path)
    acquired: list[str] = []

    class _RecordingLock:
        def __init__(self) -> None:
            self._inner = threading.Lock()

        def __enter__(self) -> bool:
            self._inner.acquire()
            acquired.append(threading.current_thread().name)
            return True

        def __exit__(self, *_exc: object) -> None:
            self._inner.release()

    store.__dict__["_retired_lock"] = _RecordingLock()
    conn = store._connect()
    try:
        with conn:
            store._owe_retired_sweeps(conn, "request_values")
        store._retired_reset("request_values")
        store._retired_plan = [_RetiredKind("attempt_skip_sets")]
        store._retired_note_skip_sets((1,))
    finally:
        conn.close()
    assert len(acquired) == 3
