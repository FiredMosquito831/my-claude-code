"""The recent-surfaces partial index, built in the background (8.86.10).

``recent_wire_surfaces`` is the dashboard's ``/admin/api/custom-providers``
payload: the newest ``max_rows`` attempts with a non-NULL ``params``, ordered
by ``ts_epoch``. Without an index its plan was a full scan of
``request_attempts`` plus a temp b-tree sort -- measured on a copy of the live
log at 45.5 s, 5.1 GB read and 3.3 GB of temp writes. The partial index this
file pins is 17.4 MB, builds in 5.8 s once, and answers in milliseconds.

The builder is deliberately not on the thread that opens the store: the build
holds SQLite's single write lock for its whole duration and SQLite cannot
slice a ``CREATE INDEX``. These tests pin where it runs, that it runs once per
log, that a failed build leaves the query correct on its old plan, and that
the answer is the same with and without the index.
"""

import inspect
import json
import sqlite3
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

from my_claude_code.core import request_log as request_log_module
from my_claude_code.core.request_log import (
    _ATTEMPT_PARAMS_TS_INDEX_NAME,
    RequestLogStore,
)

_INDEX = _ATTEMPT_PARAMS_TS_INDEX_NAME
_WIRE_SQL = (
    "SELECT provider, model_ref, params, outcome, ts_epoch"
    " FROM request_attempts"
    " WHERE ts_epoch IS NOT NULL AND params IS NOT NULL"
    " ORDER BY ts_epoch DESC LIMIT ?"
)


def _wait_for(predicate, *, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def _open(db_path: Path) -> RequestLogStore:
    store = RequestLogStore(db_path, max_rows=100)
    builder = store._params_index_thread
    if builder is not None:
        builder.join(timeout=10.0)
        assert not builder.is_alive(), "the index builder did not finish"
    return store


def _index_row(db_path: Path) -> dict[str, object] | None:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT name, partial FROM pragma_index_list('request_attempts')"
            " WHERE name = ?",
            (_INDEX,),
        ).fetchone()
        return None if row is None else dict(row)
    finally:
        conn.close()


def _index_columns(db_path: Path) -> list[str]:
    conn = sqlite3.connect(db_path)
    try:
        return [str(row[2]) for row in conn.execute(f"PRAGMA index_info({_INDEX})")]
    finally:
        conn.close()


def _index_sql(db_path: Path) -> str:
    conn = sqlite3.connect(db_path)
    try:
        (sql,) = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='index' AND name=?",
            (_INDEX,),
        ).fetchone()
        return str(sql)
    finally:
        conn.close()


def _plan(db_path: Path, *, limit: int = 50) -> str:
    conn = sqlite3.connect(db_path)
    try:
        return " | ".join(
            str(row[3])
            for row in conn.execute("EXPLAIN QUERY PLAN " + _WIRE_SQL, (limit,))
        )
    finally:
        conn.close()


def _drop_index(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(f"DROP INDEX {_INDEX}")
        conn.commit()
    finally:
        conn.close()


def _seed(store: RequestLogStore, count: int = 6) -> None:
    """Attempts with ``params``, plus one without it.

    Every attempt gets its parent ``requests`` row: since 8.86.5 the writer's
    idle branch sweeps attempts whose request is gone, and an attempt is never
    written without one in the product.
    """
    with store._connection() as conn:
        for index in range(count + 1):
            request_id = f"req-{index}"
            ts_epoch = 1_000_000.0 + index
            conn.execute(
                "INSERT INTO requests"
                " (id, ts_epoch, ts_iso, endpoint, protocol, status)"
                " VALUES (?, ?, ?, '/v1/messages', 'anthropic', 'success')",
                (
                    request_id,
                    ts_epoch,
                    datetime.fromtimestamp(ts_epoch, tz=UTC).isoformat(),
                ),
            )
            conn.execute(
                "INSERT INTO request_attempts"
                " (request_id, attempt, provider, model_ref, outcome, params,"
                " ts_epoch) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    request_id,
                    0,
                    "commandcode" if index % 2 else "groq",
                    f"commandcode/m{index}" if index % 2 else f"groq/m{index}",
                    "succeeded",
                    # The last row carries no params: the index's own predicate.
                    json.dumps({"wire": {"surface": "chat_completions"}})
                    if index < count
                    else None,
                    ts_epoch,
                ),
            )


def test_the_index_is_partial_on_ts_epoch(tmp_path: Path) -> None:
    db_path = tmp_path / "requests.db"
    store = _open(db_path)
    try:
        assert _index_row(db_path) == {"name": _INDEX, "partial": 1}
        assert _index_columns(db_path) == ["ts_epoch"]
        assert "WHERE params IS NOT NULL" in _index_sql(db_path)
        # The query is planned through it, with no ANALYZE statistics at all.
        assert f"USING INDEX {_INDEX}" in _plan(db_path)
    finally:
        store.close()


def test_the_builder_runs_once_per_log_off_the_opening_thread(
    tmp_path: Path, monkeypatch
) -> None:
    db_path = tmp_path / "requests.db"
    ran_on: list[threading.Thread] = []
    original = RequestLogStore._build_attempt_params_index

    def recording(self: RequestLogStore):
        ran_on.append(threading.current_thread())
        return original(self)

    monkeypatch.setattr(RequestLogStore, "_build_attempt_params_index", recording)
    store = _open(db_path)
    try:
        assert len(ran_on) == 1
        assert ran_on[0] is not threading.current_thread()
        assert ran_on[0].name == "mcc-request-log-params-index"
        assert ran_on[0] is store._params_index_thread
    finally:
        store.close()

    # A second open on the same log has nothing to build: one catalog read,
    # no thread, no second CREATE.
    reopened = RequestLogStore(db_path, max_rows=100)
    try:
        assert reopened._params_index_thread is None
        assert len(ran_on) == 1
    finally:
        reopened.close()


def test_the_statement_is_not_run_on_the_store_opening_thread() -> None:
    init_source = inspect.getsource(RequestLogStore._init_db)
    builder_source = inspect.getsource(RequestLogStore._build_attempt_params_index)
    assert "_start_attempt_params_index_build" in init_source
    assert request_log_module._ATTEMPT_PARAMS_TS_INDEX_NAME not in init_source
    assert "_ATTEMPT_PARAMS_TS_INDEX" in builder_source
    assert "CREATE INDEX" in request_log_module._ATTEMPT_PARAMS_TS_INDEX


def test_the_answer_is_identical_with_and_without_the_index(tmp_path: Path) -> None:
    db_path = tmp_path / "requests.db"
    store = _open(db_path)
    try:
        _seed(store)
        with_index = store.recent_wire_surfaces(max_rows=50)
        assert f"USING INDEX {_INDEX}" in _plan(db_path)

        _drop_index(db_path)
        assert f"USING INDEX {_INDEX}" not in _plan(db_path)
        assert "SCAN request_attempts" in _plan(db_path)
        without_index = store.recent_wire_surfaces(max_rows=50)
    finally:
        store.close()
    assert with_index == without_index
    assert "commandcode/m1" in with_index["by_model"]
    # The row with NULL params is outside the index and outside the answer.
    assert "groq/m6" not in with_index["by_model"]


def test_a_failed_build_leaves_the_query_correct(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "requests.db"
    store = _open(db_path)
    try:
        _seed(store)
        expected = store.recent_wire_surfaces(max_rows=50)
    finally:
        store.close()
    _drop_index(db_path)

    def fails(_self: RequestLogStore):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(RequestLogStore, "_build_attempt_params_index", fails)
    monkeypatch.setattr(
        request_log_module, "_ATTEMPT_PARAMS_TS_INDEX_RETRY_SECONDS", ()
    )
    failed = _open(db_path)
    try:
        assert _index_row(db_path) is None
        assert failed.recent_wire_surfaces(max_rows=50) == expected
    finally:
        failed.close()
