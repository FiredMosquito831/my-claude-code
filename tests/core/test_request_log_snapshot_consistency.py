"""R08 (owner Q16): every multi-statement aggregate reads one SQLite snapshot.

The readout used to run each SELECT on a legacy ``isolation_level=''``
connection with no explicit transaction: under WAL every statement took its
own snapshot, so a commit by another connection between two statements was
visible to the second and not the first -- impossible totals (a rule count
above the retained total), rule rows that disagreed with their own daily
series, a data mark that described no state the log was ever in.

Each test here drives the real store against a real synthetic WAL database
and commits one insert from a second connection at a deterministic seam
between two statements (a ``set_trace_callback`` hook fires as each statement
begins; the hook commits the write on its own connection). No SQL is mocked.
On v8.96.17 the seam produces the incoherent answer; with the deferred
``BEGIN``/``COMMIT`` read snapshot around the bundle every statement sees the
snapshot taken by the first, and the payload is coherent -- and identical to
the single-statement oracle on a quiet database.
"""

import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest

from my_claude_code.core import request_log as request_log_module
from my_claude_code.core.request_log import MatchedRows, RequestLogStore

BASE = 1_700_000_000.0  # 2023-11-14 22:13:20 UTC
DAY = 86_400.0

_REQ_COLUMNS = (
    "id",
    "ts_epoch",
    "ts_iso",
    "endpoint",
    "protocol",
    "status",
    "provider",
    "resolved_model",
    "requested_model",
    "key_label",
    "harness",
    "tokens_in",
    "tokens_out",
    "duration_ms",
    "ttft_ms",
    "cost_usd",
    "cost_source",
    "optimization",
    "optimization_tokens_saved",
)
_REQ_INSERT = (
    f"INSERT INTO requests ({', '.join(_REQ_COLUMNS)}) VALUES"
    f" ({', '.join('?' * len(_REQ_COLUMNS))})"
)

_ATTEMPT_INSERT = (
    "INSERT INTO request_attempts (request_id, attempt, provider, model_ref,"
    " outcome, error_kind, ts_epoch, ttft_ms, tokens_out)"
    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
)

_ROLLUP_INSERT = (
    "INSERT INTO request_stats_rollup (hour_epoch, is_local, provider,"
    " resolved_model, requested_model, status, endpoint, key_label,"
    " optimization, harness, requests, tokens_in, tokens_out)"
    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)


def _request_row(request_id: str, ts: float, **fields: Any) -> tuple[Any, ...]:
    values: dict[str, Any] = {
        "id": request_id,
        "ts_epoch": ts,
        "ts_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts)),
        "endpoint": "/v1/messages",
        "protocol": "anthropic",
        "status": "success",
        "provider": "p1",
        "resolved_model": "m1",
        "requested_model": "",
        "key_label": "k1",
        "harness": "claude_code",
        "tokens_in": 100,
        "tokens_out": 10,
        "duration_ms": 10.0,
        "ttft_ms": None,
        "cost_usd": None,
        "cost_source": None,
        "optimization": None,
        "optimization_tokens_saved": None,
    }
    values.update(fields)
    return tuple(values[name] for name in _REQ_COLUMNS)


@pytest.fixture(autouse=True)
def _quiet_writer(monkeypatch: pytest.MonkeyPatch) -> None:
    """No background writer thread in this file: the database is ours alone.

    The store's writer runs one-time migrations and backfills (the rollup
    backfill among them) as it starts, asynchronously. A test that seeds rows
    and measures a readout must not race them, so the writer loop returns at
    once; the schema is still created synchronously by ``__init__``.
    """

    monkeypatch.setattr(RequestLogStore, "_writer_loop", lambda self: None)


class _CommitBetweenStatements:
    """A sqlite3 trace hook that commits one insert as a statement begins.

    Installed on the read connection with ``set_trace_callback``: the callback
    runs as each statement starts, so the commit happens strictly after the
    previous statement finished and before the one starting now runs -- the
    exact point a separate writer's commit lands between two SELECTs. Only the
    first statement whose SQL contains ``trigger`` (and ``plus``, when given)
    fires. A write that cannot commit is recorded in ``errors`` rather than
    raised: the hook runs inside SQLite's trace call, where exceptions are
    swallowed.
    """

    def __init__(
        self,
        db_path: Path,
        trigger: str,
        insert_sql: str,
        insert_args: tuple[Any, ...],
        *,
        plus: str = "",
    ) -> None:
        self._db_path = db_path
        self._trigger = trigger
        self._plus = plus
        self._insert_sql = insert_sql
        self._insert_args = insert_args
        self.fired = 0
        self.errors: list[str] = []
        self.statements: list[str] = []

    def __call__(self, sql: str) -> None:
        normalised = " ".join(sql.split())
        self.statements.append(normalised)
        if self.fired or self._trigger not in normalised:
            return
        if self._plus and self._plus not in normalised:
            return
        self.fired += 1
        writer = sqlite3.connect(self._db_path, timeout=0.5)
        try:
            writer.execute(self._insert_sql, self._insert_args)
            writer.commit()
        except sqlite3.Error as exc:
            self.errors.append(str(exc))
        finally:
            writer.close()


def _open_store(tmp_path: Path) -> RequestLogStore:
    return RequestLogStore(
        tmp_path / "requests.db", max_rows=10_000, search_index=False
    )


def _seed(store: RequestLogStore, rows: list[tuple[Any, ...]]) -> None:
    conn = sqlite3.connect(store.db_path)
    try:
        conn.executemany(_REQ_INSERT, rows)
        conn.commit()
    finally:
        conn.close()


def _install_seam(
    monkeypatch: pytest.MonkeyPatch, store: RequestLogStore, seam: Any
) -> None:
    real_connect = store._connect

    def connect_with_seam() -> sqlite3.Connection:
        conn = real_connect()
        conn.set_trace_callback(seam)
        return conn

    monkeypatch.setattr(store, "_connect", connect_with_seam)


# ---------------------------------------------- R08: optimization_stats


def _rule_request(request_id: str, ts: float, rule: str, saving: int | None) -> tuple:
    return _request_row(
        request_id,
        ts,
        provider=None,
        optimization=rule,
        optimization_tokens_saved=saving,
    )


def test_optimizer_stats_are_one_snapshot_under_a_concurrent_commit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The count and the rule sums come from one snapshot: total >= local."""

    store = _open_store(tmp_path)
    try:
        _seed(
            store,
            [
                _rule_request("r1", BASE, "title_generation_skip", 1000),
                _rule_request("r2", BASE, "title_generation_skip", 500),
                _request_row("r3", BASE),
            ],
        )
        seam = _CommitBetweenStatements(
            store.db_path,
            "COALESCE(SUM(optimization_tokens_saved), 0)",
            _REQ_INSERT,
            _rule_request("seam", BASE, "title_generation_skip", 7),
        )
        _install_seam(monkeypatch, store, seam)
        answer = store.optimization_stats()
        assert seam.fired == 1
        assert seam.errors == []
        # The snapshot is a deferred BEGIN: SHARED read, never RESERVED.
        assert seam.statements[0] == "BEGIN"
        # The concurrent commit must not be visible to the later statements.
        assert answer["total_requests"] == 3
        assert answer["answered_locally"] == 2
        assert answer["total_requests"] >= answer["answered_locally"]
        assert answer["answered_locally"] == sum(
            row["requests"] for row in answer["rules"]
        )
        assert answer["tokens_saved"] == sum(
            row["tokens_saved"] for row in answer["rules"]
        )
    finally:
        store.close()


def test_optimizer_stats_rule_rows_and_daily_series_agree_under_a_concurrent_commit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A commit before the series query cannot make its days outrun the rows."""

    store = _open_store(tmp_path)
    try:
        _seed(store, [_rule_request("r1", BASE, "title_generation_skip", 1000)])
        seam = _CommitBetweenStatements(
            store.db_path,
            "GROUP BY rule, bucket",
            _REQ_INSERT,
            _rule_request("seam", BASE, "title_generation_skip", 4000),
        )
        _install_seam(monkeypatch, store, seam)
        answer = store.optimization_stats()
        assert seam.fired == 1
        assert seam.errors == []
        assert seam.statements[0] == "BEGIN"
        assert answer["rules"], answer
        for rule in answer["rules"]:
            assert sum(day["requests"] for day in rule["daily"]) == rule["requests"]
            assert (
                sum(day["tokens_saved"] for day in rule["daily"])
                == rule["tokens_saved"]
            )
        assert answer["answered_locally"] == 1
        assert answer["tokens_saved"] == 1000
    finally:
        store.close()


def test_optimizer_stats_equals_old_single_statement_oracle(tmp_path: Path) -> None:
    """Golden numbers: the split answer equals the pre-#518 single statement."""

    store = _open_store(tmp_path)
    try:
        _seed(
            store,
            [
                _rule_request("r1", BASE, "title_generation_skip", 1000),
                _rule_request("r2", BASE, "title_generation_skip", 1000),
                _rule_request("r3", BASE + DAY, "title_generation_skip", 500),
                _rule_request("r4", BASE, "suggestion_skip", None),
                _request_row("r5", BASE),
                _request_row("r6", BASE + DAY),
            ],
        )
        answer = store.optimization_stats()

        # The old combined query, as its own single statement on its own
        # connection: the oracle that shipped before #518.
        conn = sqlite3.connect(store.db_path)
        try:
            old_total, old_local, old_saved = conn.execute(
                "SELECT COUNT(*),"
                " SUM(CASE WHEN"
                f" {request_log_module._OPTIMIZATION_RULE_SQL}"
                " THEN 1 ELSE 0 END),"
                " COALESCE(SUM(optimization_tokens_saved), 0) FROM requests"
            ).fetchone()
        finally:
            conn.close()
        assert answer["total_requests"] == int(old_total or 0) == 6
        assert answer["answered_locally"] == int(old_local or 0) == 4
        assert answer["tokens_saved"] == int(old_saved or 0) == 2500

        # The golden document, field for field.
        assert answer["window"] == {"since": None, "until": None}
        assert answer["series_days"] == 14
        assert answer["rules"] == [
            {
                "rule": "title_generation_skip",
                "requests": 3,
                "tokens_saved": 2500,
                "tokens_reported": 3,
                "first_ts": BASE,
                "last_ts": BASE + DAY,
                "daily": [
                    {"bucket": "2023-11-14", "requests": 2, "tokens_saved": 2000},
                    {"bucket": "2023-11-15", "requests": 1, "tokens_saved": 500},
                ],
            },
            {
                "rule": "suggestion_skip",
                "requests": 1,
                "tokens_saved": 0,
                "tokens_reported": 0,
                "first_ts": BASE,
                "last_ts": BASE,
                "daily": [
                    {"bucket": "2023-11-14", "requests": 1, "tokens_saved": 0},
                ],
            },
        ]
    finally:
        store.close()


# ------------------------------------ R08: the same class, every included aggregate


def _check_stats_coherence(answer: dict[str, Any]) -> None:
    total = answer["total"]
    assert total == answer["success"] + answer["error"] + answer["cancelled"]
    assert sum(row["requests"] for row in answer["by_provider"]) == total
    assert sum(row["requests"] for row in answer["by_harness"]) == total
    assert sum(row["requests"] for row in answer["series"]) == total
    assert sum(row["tokens"] for row in answer["series"]) == (
        answer["tokens_in"] + answer["tokens_out"]
    )


def _stats_rows_case(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    store = _open_store(tmp_path)
    try:
        _seed(
            store,
            [
                _request_row("r1", BASE, duration_ms=10.0, ttft_ms=5.0),
                _request_row(
                    "r2",
                    BASE,
                    provider="p2",
                    status="error",
                    tokens_in=50,
                    tokens_out=0,
                    duration_ms=30.0,
                ),
            ],
        )
        seam = _CommitBetweenStatements(
            store.db_path,
            "SELECT duration_ms FROM requests",
            _REQ_INSERT,
            _request_row("seam", BASE, duration_ms=20.0, ttft_ms=5.0),
        )
        _install_seam(monkeypatch, store, seam)
        answer = store.stats()
        assert seam.fired == 1 and seam.errors == []
        assert seam.statements[0] == "BEGIN"
        assert answer["served_from"] == "rows"
        assert answer["total"] == 2
        _check_stats_coherence(answer)
    finally:
        store.close()


def _stats_rollup_case(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    store = _open_store(tmp_path)
    try:
        conn = sqlite3.connect(store.db_path)
        try:
            hour = int(BASE // 3600 * 3600)
            conn.executemany(
                _ROLLUP_INSERT,
                [
                    (
                        hour,
                        0,
                        "p1",
                        "m1",
                        "",
                        "success",
                        "/v1/messages",
                        "k1",
                        "",
                        "claude_code",
                        1,
                        100,
                        10,
                    )
                ],
            )
            conn.execute(
                "INSERT OR REPLACE INTO request_log_meta (key, value) VALUES (?, ?)",
                (request_log_module._ROLLUP_BACKFILL_KEY, "1"),
            )
            conn.commit()
        finally:
            conn.close()
        seam = _CommitBetweenStatements(
            store.db_path,
            "GROUP BY key ORDER BY requests DESC LIMIT",
            _ROLLUP_INSERT,
            (
                int(BASE // 3600 * 3600),
                0,
                "p2",
                "m1",
                "",
                "success",
                "/v1/messages",
                "k1",
                "",
                "claude_code",
                1,
                50,
                5,
            ),
        )
        _install_seam(monkeypatch, store, seam)
        answer = store.stats()
        assert seam.fired == 1 and seam.errors == []
        assert seam.statements[0] == "BEGIN"
        assert answer["served_from"] == "rollup"
        assert answer["total"] == 1
        assert sum(row["requests"] for row in answer["by_provider"]) == 1
        assert sum(row["requests"] for row in answer["series"]) == 1
        assert sum(row["tokens_in"] for row in answer["by_provider"]) == 100
        _check_stats_coherence(answer)
    finally:
        store.close()


def _cost_breakdown_case(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    store = _open_store(tmp_path)
    try:
        _seed(
            store,
            [
                _request_row("r1", BASE, cost_usd=1.0, cost_source="provider"),
                _request_row(
                    "r2", BASE, provider="p2", cost_usd=1.5, cost_source="models_dev"
                ),
            ],
        )
        seam = _CommitBetweenStatements(
            store.db_path,
            "SELECT cost_source, cost_usd",
            _REQ_INSERT,
            _request_row("seam", BASE, cost_usd=2.0, cost_source="provider"),
        )
        _install_seam(monkeypatch, store, seam)
        answer = store.cost_breakdown()
        assert seam.fired == 1 and seam.errors == []
        assert seam.statements[0] == "BEGIN"
        # PR-IO-1 collapsed cost_breakdown() to a single SELECT over requests:
        # deferred BEGIN starts the snapshot on that first SELECT, so the row
        # committed before it is visible consistently in every bucket (never
        # torn between totals and breakdowns).
        totals = answer["totals"]
        assert totals["requests"] == 3
        assert sum(row["requests"] for row in answer["by_provider"]) == 3
        assert sum(row["requests"] for row in answer["by_source"]) == 3
        assert (
            sum(row["reported_usd"] or 0 for row in answer["by_provider"])
            == (totals["reported_usd"])
        )
        assert (
            sum(row["estimated_usd"] or 0 for row in answer["by_provider"])
            == (totals["estimated_usd"])
        )
        assert totals["total_usd"] == (
            (totals["reported_usd"] or 0) + (totals["estimated_usd"] or 0)
        )
    finally:
        store.close()


def _ttft_percentiles_case(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    store = _open_store(tmp_path)
    try:
        _seed(store, [_request_row("r1", BASE, ttft_ms=None)])
        seam = _CommitBetweenStatements(
            store.db_path,
            "SELECT COUNT(*) FROM requests",
            _REQ_INSERT,
            _request_row("seam", BASE, ttft_ms=500.0),
        )
        _install_seam(monkeypatch, store, seam)
        answer = store.ttft_percentiles()
        assert seam.fired == 1 and seam.errors == []
        assert seam.statements[0] == "BEGIN"
        # A percentile cannot exist for zero measured rows while the count says
        # one row was measured.
        assert (answer["p50_ttft_ms"] is None) == (answer["measured"] == 0)
        assert answer["measured"] == 0
        assert answer["p50_ttft_ms"] is None and answer["p95_ttft_ms"] is None
    finally:
        store.close()


def _latency_by_model_case(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    store = _open_store(tmp_path)
    try:
        conn = sqlite3.connect(store.db_path)
        try:
            conn.execute(
                _ATTEMPT_INSERT,
                ("seed", 0, "p1", "p1/one", "succeeded", None, BASE, 250.0, 10),
            )
            conn.commit()
        finally:
            conn.close()
        seam = _CommitBetweenStatements(
            store.db_path,
            "a.rowid >=",
            _ATTEMPT_INSERT,
            ("seam", 0, "p1", "p1/one", "succeeded", None, BASE, 1000.0, 10),
        )
        _install_seam(monkeypatch, store, seam)
        rows = store.latency_by_model(since=None)
        assert seam.fired == 1 and seam.errors == []
        assert seam.statements[0] == "BEGIN"
        [row] = rows
        assert row["model_ref"] == "p1/one"
        assert row["attempts"] == 1 and row["ttft_measured"] == 1
        assert row["p50_source"] == "exact"
        # One measured sample: the median of the snapshot that counted it is
        # that sample, never a blend with a row counted after the snapshot.
        assert row["p50_ttft_ms"] == row["avg_ttft_ms"] == 250.0
    finally:
        store.close()


def _data_mark_case(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    store = _open_store(tmp_path)
    try:
        _seed(store, [_request_row("r1", BASE)])
        before = store.data_mark()
        seam = _CommitBetweenStatements(
            store.db_path,
            "SELECT COUNT(*) FROM requests",
            _REQ_INSERT,
            _request_row("seam", BASE),
        )
        _install_seam(monkeypatch, store, seam)
        mark = store.data_mark()
        assert seam.fired == 1 and seam.errors == []
        assert seam.statements[0] == "BEGIN"
        match = re.match(r"log-(\d+)-(\d+)-", mark)
        assert match is not None, mark
        high_water, rows = int(match.group(1)), int(match.group(2))
        # The mark names one state: the high-water rowid and the count can
        # never come from before and after the same commit.
        assert high_water >= rows
        assert mark == before
    finally:
        store.close()


@pytest.mark.parametrize(
    "case",
    [
        _stats_rows_case,
        _stats_rollup_case,
        _cost_breakdown_case,
        _ttft_percentiles_case,
        _latency_by_model_case,
        _data_mark_case,
    ],
    ids=[
        "stats-rows",
        "stats-rollup",
        "cost-breakdown",
        "ttft-percentiles",
        "latency-by-model",
        "data-mark",
    ],
)
def test_each_multi_statement_aggregate_reads_one_snapshot(
    case: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    case(monkeypatch, tmp_path)


# ------------------------ R08 on the free-text-search (matched=) path (PR557-C2)


class _DeleteBetweenStatements(_CommitBetweenStatements):
    """A trace hook that commits one delete as a statement begins."""

    def __init__(self, db_path: Path, trigger: str, request_id: str) -> None:
        super().__init__(
            db_path,
            trigger,
            "DELETE FROM requests WHERE id = ?",
            (request_id,),
        )


def _matched_stats_case(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A search's matched rows: the totals and the breakdowns share one snapshot.

    ``_rows_once`` copies the matched rowids into a temp table as the first
    statement inside ``_read_snapshot``; its commit used to end that snapshot,
    so the breakdowns and series read a newer database than the totals (total
    1 with every breakdown summing to 0). The seam deletes the matched row as
    the totals statement begins.
    """

    store = _open_store(tmp_path)
    try:
        _seed(
            store,
            [_request_row("r1", BASE, duration_ms=10.0, ttft_ms=5.0)],
        )
        seam = _DeleteBetweenStatements(
            store.db_path, "SELECT duration_ms FROM requests", "r1"
        )
        _install_seam(monkeypatch, store, seam)
        answer = store.stats(
            q="anyword", matched=MatchedRows(q="anyword", rowids="[1]")
        )
        assert seam.fired == 1 and seam.errors == []
        assert seam.statements[0] == "BEGIN"
        assert answer["served_from"] == "rows"
        assert answer["total"] == 1
        _check_stats_coherence(answer)
    finally:
        store.close()


def _matched_cost_breakdown_case(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A search's matched rows: the cost totals and breakdowns share one snapshot."""

    store = _open_store(tmp_path)
    try:
        _seed(
            store,
            [_request_row("r1", BASE, cost_usd=1.0, cost_source="provider")],
        )
        seam = _DeleteBetweenStatements(
            store.db_path, "SELECT cost_source, cost_usd", "r1"
        )
        _install_seam(monkeypatch, store, seam)
        answer = store.cost_breakdown(
            q="anyword", matched=MatchedRows(q="anyword", rowids="[1]")
        )
        assert seam.fired == 1 and seam.errors == []
        assert seam.statements[0] == "BEGIN"
        totals = answer["totals"]
        assert totals["requests"] == 1
        assert sum(row["requests"] for row in answer["by_provider"]) == 1
        assert sum(row["requests"] for row in answer["by_source"]) == 1
        assert totals["total_usd"] == 1.0
    finally:
        store.close()


@pytest.mark.parametrize(
    "case",
    [_matched_stats_case, _matched_cost_breakdown_case],
    ids=["matched-stats", "matched-cost-breakdown"],
)
def test_a_search_aggregate_reads_one_snapshot_across_its_matched_rows(
    case: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    case(monkeypatch, tmp_path)
