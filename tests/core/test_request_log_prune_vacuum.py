"""F-DB-4a: prune hands freed pages back in bounded incremental-vacuum steps.

``prune`` used to end with one unbounded ``PRAGMA incremental_vacuum``: after a
100k-row delete on the 700k log that reclaimed 57,457 pages in 3.31 s in a
single statement, holding the writer for all of it. The pass now runs
``PRAGMA incremental_vacuum(N)`` steps of at most ``_PRUNE_VACUUM_STEP_PAGES``
pages within one budget, and the writer's idle branch continues the rest from
the freelist. The same pages are reclaimed and the same rows are deleted; only
when the work happens moves.
"""

import re
import shutil
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from my_claude_code.core import request_log as request_log_module
from my_claude_code.core.request_log import RequestLogStore, RequestRecord

_STEP_SQL = re.compile(r"^PRAGMA incremental_vacuum\((\d+)\)$")


class _SteppingClock:
    """A time module proxy whose monotonic() advances a fixed step per call."""

    def __init__(self, step: float) -> None:
        self.now = 1_000.0
        self.step = step

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)

    def monotonic(self) -> float:
        self.now += self.step
        return self.now


def _records(count: int) -> list[RequestRecord]:
    return [
        RequestRecord(
            id=f"r{index:04d}",
            ts_epoch=1_790_000_000.0 + index,
            endpoint="/v1/messages",
            protocol="anthropic",
            provider="p1",
            resolved_model="p1/m",
            status="success",
            input_text=f"prompt {index} " * 900,
            output_text="reply " * 400,
            tokens_in=10,
            tokens_out=20,
            duration_ms=100.0,
        )
        for index in range(count)
    ]


def _build(path: Path, count: int = 220) -> Path:
    # Bodies stored as they are (no compression), so a deleted request frees
    # whole pages and the freelist is non-empty after a pass.
    store = RequestLogStore(path, max_rows=0, search_index=False, compress_bodies=False)
    for record in _records(count):
        store.enqueue(record)
    store.close(timeout=30)
    return path


def _copy(source: Path, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return target


def _store_for(path: Path) -> RequestLogStore:
    """A closed store with no inherited sweep debt."""

    store = RequestLogStore(path, max_rows=0, search_index=False)
    store.close(timeout=30)
    store._last_tool_sweep = None
    store._full_sweeps_owed.clear()
    store._startup_sweeps_owed.clear()
    store._sweep_plan = None
    return store


def _dump(path: Path) -> dict[str, list[tuple[Any, ...]]]:
    with closing(sqlite3.connect(path)) as conn:
        tables = [
            str(row[0])
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
            )
        ]
        dump: dict[str, list[tuple[Any, ...]]] = {}
        for table in tables:
            if table == "server_sessions":
                dump[table] = conn.execute(
                    "SELECT COUNT(*) FROM server_sessions"
                ).fetchall()
                continue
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


def _state(path: Path) -> tuple[int, int]:
    """(freelist pages, page count)."""

    with closing(sqlite3.connect(path)) as conn:
        return (
            int(conn.execute("PRAGMA freelist_count").fetchone()[0]),
            int(conn.execute("PRAGMA page_count").fetchone()[0]),
        )


def _is_incremental(db_path: Path) -> bool:
    with closing(sqlite3.connect(db_path)) as conn:
        return int(conn.execute("PRAGMA auto_vacuum").fetchone()[0]) == 2


def _traced(store: RequestLogStore, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    statements: list[str] = []
    connect = store._connect

    def traced() -> sqlite3.Connection:
        conn = connect()
        conn.set_trace_callback(lambda sql: statements.append(" ".join(sql.split())))
        return conn

    monkeypatch.setattr(store, "_connect", traced)
    return statements


def test_prune_runs_only_bounded_steps_within_its_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pass spends its slice in bounded steps and leaves the rest on the freelist."""

    template = _build(tmp_path / "template.db")
    assert _is_incremental(template)
    path = _copy(template, tmp_path / "run" / "requests.db")
    store = _store_for(path)
    statements = _traced(store, monkeypatch)
    monkeypatch.setattr(request_log_module, "_PRUNE_VACUUM_STEP_PAGES", 4)
    monkeypatch.setattr(request_log_module, "time", _SteppingClock(0.07))
    store._max_rows = 200
    assert store.prune() == 20

    vacuum = [sql for sql in statements if sql.startswith("PRAGMA incremental_vacuum")]
    assert vacuum, "the pass never vacuumed"
    for sql in vacuum:
        match = _STEP_SQL.match(sql)
        assert match is not None, sql
        assert 0 < int(match.group(1)) <= 4, sql
    assert not any(sql == "PRAGMA incremental_vacuum" for sql in statements)
    # The budget ran out after a few steps: pages are still on the freelist.
    assert len(vacuum) <= 10, vacuum
    assert _state(path)[0] > 0
    assert store._vacuum_owed is True


def test_the_sliced_vacuum_reclaims_the_same_pages_as_one_unbounded_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same rows deleted, same pages handed back, whatever the step size.

    The reference hands every free page back in one step (``N`` larger than
    the whole freelist -- the unbounded pragma's effect); the sliced side does
    one budget's worth in the pass, then the idle continuation.
    """

    template = _build(tmp_path / "template.db")
    reference = _copy(template, tmp_path / "reference" / "requests.db")
    sliced = _copy(template, tmp_path / "sliced" / "requests.db")

    ref_store = _store_for(reference)
    monkeypatch.setattr(request_log_module, "_PRUNE_VACUUM_STEP_PAGES", 10**9)
    monkeypatch.setattr(request_log_module, "_PRUNE_VACUUM_BUDGET_SECONDS", 60.0)
    ref_store._max_rows = 200
    assert ref_store.prune() == 20
    ref_free, ref_pages = _state(reference)
    assert ref_free == 0
    assert ref_store._vacuum_owed is False

    monkeypatch.setattr(request_log_module, "_PRUNE_VACUUM_STEP_PAGES", 3)
    monkeypatch.setattr(request_log_module, "_PRUNE_VACUUM_BUDGET_SECONDS", -1.0)
    store = _store_for(sliced)
    store._max_rows = 200
    assert store.prune() == 20
    # The budget was spent before a single step: nothing handed back yet.
    assert _state(sliced)[0] > 0
    assert store._vacuum_owed is True
    conn = store._connect()
    try:
        for _ in range(100_000):
            if store._run_prune_vacuum(conn, time.monotonic() + 10.0):
                break
        else:
            raise AssertionError("the idle continuation never finished")
    finally:
        conn.close()
    assert _state(sliced) == (0, ref_pages)
    assert _dump(sliced) == _dump(reference)


def test_a_default_prune_finishes_its_small_freelist_inside_the_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A small pass's freelist fits the budget: no debt, same end state."""

    path = _build(tmp_path / "requests.db")
    store = _store_for(path)
    statements = _traced(store, monkeypatch)
    store._max_rows = 200
    assert store.prune() == 20
    vacuum = [sql for sql in statements if sql.startswith("PRAGMA incremental_vacuum")]
    assert vacuum
    for sql in vacuum:
        match = _STEP_SQL.match(sql)
        assert match is not None, sql
        assert int(match.group(1)) == request_log_module._PRUNE_VACUUM_STEP_PAGES
    assert store._vacuum_owed is False
    assert _state(path)[0] == 0


def test_a_database_without_incremental_auto_vacuum_does_not_spin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pragma is a no-op without incremental mode: one step, then done."""

    # A plain database without incremental auto-vacuum: deletions leave a
    # freelist the pragma can never reclaim.
    path = tmp_path / "plain.db"
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.execute("PRAGMA auto_vacuum=0")
        conn.execute("CREATE TABLE t(x BLOB)")
        conn.executemany(
            "INSERT INTO t VALUES (?)", [(b"x" * 4096,) for _ in range(400)]
        )
        conn.execute("DELETE FROM t WHERE rowid <= 200")
    assert _is_incremental(path) is False
    free, _pages = _state(path)
    assert free > 0

    store = _store_for(_build(tmp_path / "other.db", count=2))
    statements: list[str] = []
    conn = sqlite3.connect(path, timeout=10)
    conn.set_trace_callback(lambda sql: statements.append(sql))
    try:
        store._vacuum_owed = True
        assert store._run_prune_vacuum(conn, time.monotonic() + 10.0) is True
    finally:
        conn.close()
    vacuum = [sql for sql in statements if sql.startswith("PRAGMA incremental_vacuum")]
    assert len(vacuum) == 1, vacuum
    assert store._vacuum_owed is False
    assert _state(path)[0] == free


def test_a_deadline_already_passed_runs_no_statement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _build(tmp_path / "requests.db")
    store = _store_for(path)
    monkeypatch.setattr(request_log_module, "_PRUNE_VACUUM_BUDGET_SECONDS", -1.0)
    monkeypatch.setattr(request_log_module, "_PRUNE_VACUUM_STEP_PAGES", 8)
    store._max_rows = 200
    assert store.prune() == 20
    free, pages = _state(path)
    assert free > 0
    store._vacuum_owed = False
    statements: list[str] = []
    conn = store._connect()
    conn.set_trace_callback(lambda sql: statements.append(sql))
    try:
        assert store._drain_freelist(conn, time.monotonic() - 1.0) is False
    finally:
        conn.close()
    assert not [sql for sql in statements if "incremental_vacuum" in sql]
    assert _state(path) == (free, pages)
    assert store._vacuum_owed is True
