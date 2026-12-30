"""F-DB-2: the all-time latency sample pull reads the newest rowid band only.

``latency_by_model`` takes its p50/p95 from the newest ``_LATENCY_SAMPLE_ROWS``
measured attempts, ordered by ``rowid`` descending. As one statement over the
whole table that reads every matching attempt when the newest rows do not
match (2.64-4.58 s on a 700k-row log). The band pull (``_latency_samples_all_time``)
starts at the newest rowid and widens backwards until the same rows are inside
the band, which answers with exactly the same ordered rows on one snapshot
(0.37 s on the same log).

These tests keep the x-db investigation's 22 adversarial datasets as a
committed corpus (sized around the 20,000-row cap and the 32,768-rowid band),
pin that the band is used for the all-time window only, and validate the pull
against a concurrent writer on snapshots.
"""

import random
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from my_claude_code.core import request_log as request_log_module
from my_claude_code.core.request_log import (
    _LATENCY_BAND_WIDTH,
    _LATENCY_OUTCOME_GROUP_SQL,
    _LATENCY_OUTCOMES_SQL,
    _LATENCY_SAMPLE_ROWS,
    RequestLogStore,
    _latency_samples_all_time,
    _percentile,
    _rounded,
)

_LIMIT = _LATENCY_SAMPLE_ROWS + 1
_CAP = _LATENCY_SAMPLE_ROWS
_NOW = 1_797_869_608.0
_WEEK_AGO = _NOW - 7 * 86_400.0


def _reference_sample_sql(since_clause: str = "", join: str = "") -> str:
    return (
        "SELECT a.model_ref AS model_ref,"
        f" {_LATENCY_OUTCOME_GROUP_SQL} AS outcome,"
        " a.ttft_ms AS ttft_ms"
        " FROM request_attempts a"
        f"{join}"
        f" WHERE a.model_ref IS NOT NULL AND {_LATENCY_OUTCOMES_SQL}"
        " AND a.ttft_ms IS NOT NULL"
        f"{since_clause}"
        " ORDER BY a.rowid DESC LIMIT ?"
    )


def _reference_args(mode: str, since: float | None) -> list[Any]:
    if mode == "none":
        return [_LIMIT]
    return [since, _LIMIT]


def _reference_sql_for(mode: str) -> str:
    if mode == "none":
        return _reference_sample_sql()
    if mode == "dated":
        return _reference_sample_sql(" AND a.ts_epoch >= ?")
    return _reference_sample_sql(
        " AND r.ts_epoch >= ?", " JOIN requests r ON r.id = a.request_id"
    )


def _triples(rows: list[Any]) -> list[tuple[str, str, float]]:
    return [(str(r[0]), str(r[1]), float(r[2])) for r in rows]


def _attempt(
    rowid: int,
    ts: float | None,
    outcome: str = "succeeded",
    model_ref: str | None = "prov/m1",
    ttft: float | None = 100.0,
    error_kind: str | None = None,
) -> dict[str, Any]:
    return {
        "rowid": rowid,
        "request_id": f"req_{rowid}",
        "attempt": 0,
        "provider": "prov" if model_ref else None,
        "model_ref": model_ref,
        "outcome": outcome,
        "error_kind": error_kind,
        "ts_epoch": ts,
        "ttft_ms": ttft,
    }


_ATT_COLS = (
    "rowid",
    "request_id",
    "attempt",
    "provider",
    "model_ref",
    "outcome",
    "error_kind",
    "ts_epoch",
    "ttft_ms",
)
_ATT_INSERT = (
    "INSERT INTO request_attempts ("
    + ", ".join(_ATT_COLS)
    + ") VALUES ("
    + ", ".join("?" * len(_ATT_COLS))
    + ")"
)

# Counts are sized around the cap (20,000) and the first band (32,768 rowids)
# of the product, the way the investigation's corpus was sized around the same
# two numbers at a larger scale: the scenarios that need a tail longer than a
# band, or more matches than the cap, keep that property.
Datasets = list[tuple[str, str, float | None, list[dict[str, Any]], dict[str, float]]]


def _datasets() -> Datasets:
    """The 22 (name, mode, since, rows, request ts) scenarios of the corpus."""

    out: Datasets = []

    # S1 chronological, plenty of measured rows.
    rng = random.Random(1)
    rows = []
    for i in range(1, 36_001):
        outcome = rng.choices(["succeeded", "failed", "skipped"], [0.72, 0.10, 0.18])[0]
        ttft = (
            rng.uniform(50, 9000)
            if outcome != "skipped" and rng.random() < 0.8
            else None
        )
        rows.append(
            _attempt(i, _NOW - (36_000 - i) * 10.0, outcome, f"prov/m{i % 30}", ttft)
        )
    out.append(("S1_chronological", "none", None, rows, {}))
    out.append(("S1_chronological_7d_dated", "dated", _WEEK_AGO, rows, {}))

    # S2 timestamp ties spanning the 20,001st boundary.
    rows = []
    for i in range(1, 30_001):
        ts = _NOW - (30_000 - i) // 500 * 500.0
        outcome = "succeeded" if (i % 7) else "failed"
        ttft = float(i % 100) if (i % 5) != 0 else None
        rows.append(_attempt(i, ts, outcome, f"prov/tie{i % 11}", ttft))
    out.append(("S2_ts_ties", "none", None, rows, {}))
    out.append(("S2_ts_ties_window", "dated", _WEEK_AGO, rows, {}))

    # S3 sparse newest tail: the newest 40,000 rowids (more than one band) do
    # not match and the matches are older.
    rows = []
    for i in range(1, 62_001):
        if i > 22_000:
            outcome = "skipped" if i % 2 else "succeeded"
            ttft = None if i % 3 else 100.0
            model = None if i % 5 == 0 else "prov/tail"
        else:
            outcome = "succeeded"
            ttft = 100.0 + i
            model = f"prov/old{i % 9}"
        rows.append(_attempt(i, _NOW - (62_000 - i) * 5.0, outcome, model, ttft))
    out.append(("S3_sparse_newest_tail", "none", None, rows, {}))

    # S4 imported old timestamps at high rowids.
    rows = []
    for i in range(1, 30_001):
        ts = 1_700_000_000.0 + i if i > 12_000 else _NOW - (30_000 - i) * 30.0
        rows.append(_attempt(i, ts, "succeeded", f"prov/imp{i % 5}", 50.0 + (i % 1000)))
    req_ts = {f"req_{i}": float(rows[i - 1]["ts_epoch"]) for i in range(1, 30_001)}
    out.append(("S4_imported_old_ts_alltime", "none", None, rows, {}))
    out.append(("S4_imported_old_ts_7d_dated", "dated", _WEEK_AGO, rows, {}))
    out.append(("S4_imported_old_ts_7d_undated", "undated", _WEEK_AGO, rows, req_ts))

    # S5 deletions leave rowid gaps across the boundary.
    rng = random.Random(5)
    rows = []
    for i in range(1, 31_001):
        outcome = rng.choices(["succeeded", "failed", "skipped"], [0.7, 0.1, 0.2])[0]
        ttft = (
            rng.uniform(1, 500)
            if outcome != "skipped" and rng.random() < 0.85
            else None
        )
        rows.append(
            _attempt(i, _NOW - (31_000 - i) * 3.0, outcome, f"prov/del{i % 17}", ttft)
        )
    gaps = (
        set(range(20_990, 21_030))
        | set(range(9_000, 9_200))
        | set(range(29_500, 29_700))
    )
    rows = [r for r in rows if r["rowid"] not in gaps]
    out.append(("S5_deletions_gaps", "none", None, rows, {}))

    # S6 backfilled ts_epoch: assigned later, order unrelated to rowid.
    rng = random.Random(6)
    rows = []
    for i in range(1, 31_001):
        ts = (_NOW - rng.uniform(0, 60 * 86_400)) if rng.random() < 0.9 else None
        outcome = rng.choice(["succeeded", "failed", "skipped"])
        ttft = (
            rng.uniform(1, 500)
            if outcome != "skipped" and rng.random() < 0.85
            else None
        )
        rows.append(_attempt(i, ts, outcome, f"prov/bf{i % 13}", ttft))
    out.append(("S6_backfilled_ts_alltime", "none", None, rows, {}))
    out.append(("S6_backfilled_ts_7d_dated", "dated", _WEEK_AGO, rows, {}))

    # S7 non-chronological insertion (random ts by rowid).
    rng = random.Random(7)
    rows = []
    for i in range(1, 31_001):
        ts = _NOW - rng.uniform(0, 40 * 86_400)
        outcome = rng.choice(["succeeded", "failed", "skipped"])
        ttft = (
            rng.uniform(1, 500)
            if outcome != "skipped" and rng.random() < 0.85
            else None
        )
        rows.append(_attempt(i, ts, outcome, f"prov/nc{i % 19}", ttft))
    out.append(("S7_non_chronological", "none", None, rows, {}))
    out.append(("S7_non_chronological_7d_dated", "dated", _WEEK_AGO, rows, {}))

    # S8 NULL ts_epoch mixed in.
    rng = random.Random(8)
    rows = []
    for i in range(1, 31_001):
        ts = None if (i % 4 == 0) else _NOW - (31_000 - i) * 2.0
        rows.append(_attempt(i, ts, "succeeded", f"prov/nulls{i % 8}", 10.0 + i % 77))
    out.append(("S8_null_ts_alltime", "none", None, rows, {}))
    out.append(("S8_null_ts_7d_dated", "dated", _WEEK_AGO, rows, {}))

    # S9 outcome mix: interrupted failures, skipped, model_ref NULL.
    rng = random.Random(9)
    rows = []
    for i in range(1, 31_001):
        outcome = rng.choices(["succeeded", "failed", "skipped"], [0.6, 0.2, 0.2])[0]
        ek = "interrupted" if (outcome == "failed" and rng.random() < 0.4) else None
        model = None if rng.random() < 0.05 else f"prov/mix{i % 7}"
        ttft = (
            rng.uniform(1, 3000)
            if (outcome != "skipped" and model and rng.random() < 0.9)
            else None
        )
        rows.append(_attempt(i, _NOW - (31_000 - i) * 4.0, outcome, model, ttft, ek))
    out.append(("S9_outcome_mix", "none", None, rows, {}))

    # S10 undated join with orphan attempts (request_id not in requests).
    rows = []
    for i in range(1, 30_001):
        ts = _NOW - (30_000 - i) * 20.0 if i < 18_000 else 1_700_000_000.0 + i
        rows.append(_attempt(i, ts, "succeeded", f"prov/join{i % 6}", 20.0 + i % 500))
    req_ts = {
        f"req_{i}": float(rows[i - 1]["ts_epoch"])
        for i in range(1, 27_000)
        if i % 3 != 0
    }
    out.append(("S10_undated_join_orphans", "undated", _WEEK_AGO, rows, req_ts))

    # S11 fewer measured rows than the cap (exact, not sampled).
    rows = [
        _attempt(
            i,
            _NOW - (15_000 - i) * 100.0,
            "succeeded",
            f"prov/few{i % 4}",
            15.0 + i % 300,
        )
        for i in range(1, 15_001)
    ]
    out.append(("S11_fewer_than_cap", "none", None, rows, {}))

    # S12 exactly 20,000 vs 20,001 matching rows.
    for total in (_CAP, _LIMIT):
        rows = [
            _attempt(
                i, _NOW - (total - i) * 100.0, "succeeded", "prov/bound", 10.0 + i % 17
            )
            for i in range(1, total + 1)
        ]
        out.append((f"S12_exact_{total}", "none", None, rows, {}))

    # S13 identical values (ties in the model_ref/outcome/ttft triple).
    rows = [
        _attempt(i, _NOW - (25_000 - i) * 1.0, "succeeded", "prov/same", 100.0)
        for i in range(1, 25_001)
    ]
    out.append(("S13_identical_values", "none", None, rows, {}))

    # S14 matches clustered in the newest band with the one more needed far
    # back: the widening must stay geometric, not crawl.
    rows = []
    for i in range(1, 60_001):
        if i > 55_000:
            rows.append(
                _attempt(i, _NOW - (60_000 - i), "succeeded", "prov/cluster", 1.0)
            )
        elif i == 5_000:
            rows.append(
                _attempt(i, _NOW - (60_000 - i), "succeeded", "prov/cluster", 2.0)
            )
        else:
            rows.append(
                _attempt(i, _NOW - (60_000 - i), "skipped", "prov/cluster", None)
            )
    out.append(("S14_clustered_then_far", "none", None, rows, {}))
    return out


def _open_store(path: Path) -> RequestLogStore:
    store = RequestLogStore(path, max_rows=0, search_index=False)
    store.close(timeout=30)
    return store


@pytest.fixture(scope="module")
def corpus_store(tmp_path_factory: pytest.TempPathFactory) -> RequestLogStore:
    directory = tmp_path_factory.mktemp("latency-band")
    store = _open_store(directory / "requests.db")
    # The dated windows seek attempts.ts_epoch: the state every installed log
    # reaches once the backfill has run (the synth s700k carried the marker).
    with closing(sqlite3.connect(store.db_path)) as conn, conn:
        conn.execute(
            "INSERT OR REPLACE INTO request_log_meta (key, value) VALUES (?, ?)",
            (request_log_module._ATTEMPTS_TS_BACKFILL_KEY, str(time.time())),
        )
    return store


def _reset(conn: sqlite3.Connection) -> None:
    with conn:
        conn.execute("DELETE FROM request_attempts")
        conn.execute("DELETE FROM requests")
        # Clear IO2 latency rollup marker so raw sample-band fallback is tested.
        conn.execute(
            "DELETE FROM request_log_meta WHERE key = ?",
            (request_log_module._ATTEMPT_LATENCY_ROLLUP_BACKFILL_KEY,),
        )


def _insert(
    conn: sqlite3.Connection, rows: list[dict[str, Any]], req_ts: dict[str, float]
) -> None:
    conn.execute("BEGIN")
    conn.executemany(_ATT_INSERT, [tuple(r[c] for c in _ATT_COLS) for r in rows])
    if req_ts:
        request_cols = request_log_module._REQUEST_INSERT_COLUMNS
        request_rows = []
        for rid, ts in req_ts.items():
            values = {
                "id": rid,
                "ts_epoch": ts,
                "ts_iso": "2026-12-01T00:00:00+00:00",
                "endpoint": "/v1/messages",
                "protocol": "anthropic_messages",
                "stream": 1,
                "status": "success",
            }
            request_rows.append([values.get(c) for c in request_cols])
        conn.executemany(request_log_module._REQUEST_INSERT_SQL, request_rows)
    conn.execute("COMMIT")


def _expected_from_samples(
    samples: list[Any],
) -> tuple[dict[tuple[str, str], tuple[float | None, float | None]], str]:
    truncated = len(samples) > _CAP
    buckets: dict[tuple[str, str], list[float]] = {}
    for sample in samples[:_CAP]:
        buckets.setdefault(
            (str(sample["model_ref"]), str(sample["outcome"])), []
        ).append(float(sample["ttft_ms"]))
    out: dict[tuple[str, str], tuple[float | None, float | None]] = {}
    for key, values in buckets.items():
        ordered = sorted(values)
        out[key] = (
            _rounded(_percentile(ordered, 0.50)),
            _rounded(_percentile(ordered, 0.95)),
        )
    return out, "sampled" if truncated else "exact"


def _set_dated_marker(conn: sqlite3.Connection, present: bool) -> None:
    key = request_log_module._ATTEMPTS_TS_BACKFILL_KEY
    if present:
        conn.execute(
            "INSERT OR REPLACE INTO request_log_meta (key, value) VALUES (?, ?)",
            (key, str(time.time())),
        )
        conn.commit()
    else:
        conn.execute("DELETE FROM request_log_meta WHERE key = ?", (key,))
        conn.commit()


def test_the_band_pull_returns_the_same_ordered_rows_on_adversarial_datasets(
    corpus_store: RequestLogStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The x-db corpus: 22 scenarios; the all-time ones band vs reference."""

    store = corpus_store
    datasets = _datasets()
    assert len(datasets) == 22
    calls: list[int] = []
    original = request_log_module._latency_samples_all_time

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(request_log_module, "_latency_samples_all_time", counting)
    checked = 0
    with closing(store._connect()) as conn:
        for name, mode, since, rows, req_ts in datasets:
            calls.clear()
            _reset(conn)
            _insert(conn, rows, req_ts)
            _set_dated_marker(conn, mode != "undated")
            reference_rows = conn.execute(
                _reference_sql_for(mode), _reference_args(mode, since)
            ).fetchall()
            reference = _triples(reference_rows)
            if mode == "none":
                band = _triples(_latency_samples_all_time(conn))
                assert band == reference, name
                assert (len(band) > _CAP) == (len(reference) > _CAP), name
            store._stats_cache.clear()
            answer = store.latency_by_model(since=since)
            expected, source = _expected_from_samples(reference_rows)
            assert answer, name
            by_key = {(row["model_ref"], row["outcome"]): row for row in answer}
            # The answer lists at most the breakdown limit's groups; every
            # group it shows that has measured samples must carry exactly the
            # percentiles the reference sample gives it, and the sampled flag
            # every row reports is the pull's own.
            assert by_key.keys() & expected.keys(), name
            for key, row in by_key.items():
                assert row["p50_source"] == source, name
                if key in expected:
                    assert (row["p50_ttft_ms"], row["p95_ttft_ms"]) == expected[key], (
                        name
                    )
                else:
                    assert row["p50_ttft_ms"] is None and row["p95_ttft_ms"] is None, (
                        name
                    )
            if mode == "none":
                assert calls == [1], name
            else:
                assert calls == [], name
            checked += 1
        _set_dated_marker(conn, True)
    assert checked == len(datasets)


def test_the_all_time_call_uses_the_band_for_each_answer(
    corpus_store: RequestLogStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = corpus_store
    rows = next(r for n, m, s, r, t in _datasets() if n == "S1_chronological")
    calls: list[int] = []
    original = request_log_module._latency_samples_all_time

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(request_log_module, "_latency_samples_all_time", counting)
    with closing(store._connect()) as conn:
        _reset(conn)
        _insert(conn, rows, {})
    store._stats_cache.clear()
    store.latency_by_model(since=None)
    assert calls == [1]
    # A cached repeat runs no pull at all.
    store.latency_by_model(since=None)
    assert calls == [1]


def test_the_band_statements_run_in_one_read_transaction(
    corpus_store: RequestLogStore,
) -> None:
    store = corpus_store
    rows = next(r for n, m, s, r, t in _datasets() if n == "S13_identical_values")
    seen: list[str] = []
    with closing(store._connect()) as raw:
        _reset(raw)
        _insert(raw, rows, {})
    conn = store._connect()
    conn.set_trace_callback(lambda sql: seen.append(" ".join(sql.split())))
    try:
        _latency_samples_all_time(conn)
        assert not conn.in_transaction
    finally:
        conn.close()
    band_sql = [
        sql for sql in seen if "a.rowid >=" in sql and "FROM request_attempts" in sql
    ]
    assert band_sql, seen
    assert seen[0] == "BEGIN"
    assert seen[-1] == "ROLLBACK"


def test_the_band_never_reads_below_rowid_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _open_store(tmp_path / "requests.db")
    with closing(store._connect()) as conn:
        assert _latency_samples_all_time(conn) == []
        conn.execute("BEGIN")
        conn.execute(
            "INSERT INTO request_attempts (rowid, request_id, attempt, provider,"
            " model_ref, outcome, error_kind, ts_epoch, ttft_ms)"
            " VALUES (17, 'r1', 0, 'p', 'prov/one', 'succeeded', NULL, 1.0, 42.0)"
        )
        conn.execute("COMMIT")
        rows = _latency_samples_all_time(conn)
        assert _triples(rows) == [("prov/one", "succeeded", 42.0)]
        # A band that starts below the first rowid stops at rowid 0.
        assert _LATENCY_BAND_WIDTH > 17
        assert _triples(
            conn.execute(_reference_sample_sql(), (_LIMIT,)).fetchall()
        ) == [("prov/one", "succeeded", 42.0)]


def test_the_band_widens_geometrically_for_a_far_second_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _open_store(tmp_path / "requests.db")
    statements: list[str] = []
    with closing(store._connect()) as conn:
        _reset(conn)
        rows = []
        for i in range(1, 90_001):
            match = i == 1 or i > 89_000
            rows.append(
                _attempt(i, 1.0, "succeeded", "prov/cluster", 1.0 if match else None)
            )
        conn.execute("BEGIN")
        conn.executemany(_ATT_INSERT, [tuple(r[c] for c in _ATT_COLS) for r in rows])
        conn.execute("COMMIT")
    conn = store._connect()
    conn.set_trace_callback(lambda sql: statements.append(" ".join(sql.split())))
    try:
        got = _triples(_latency_samples_all_time(conn))
        conn.set_trace_callback(None)
        reference = _triples(
            conn.execute(_reference_sample_sql(), (_LIMIT,)).fetchall()
        )
    finally:
        conn.close()
    assert got == reference
    band_statements = [s for s in statements if "a.rowid >=" in s]
    assert 1 <= len(band_statements) <= 8, band_statements


def _reference_now(
    store: RequestLogStore, batches: list[list[dict[str, Any]]]
) -> tuple[int, list[tuple[str, str, float]]]:
    with closing(store._connect()) as conn:
        conn.execute("BEGIN")
        m = len(batches)
        rows = _triples(conn.execute(_reference_sample_sql(), (_LIMIT,)).fetchall())
        conn.rollback()
    return m, rows


def test_the_band_matches_the_reference_on_a_snapshot_a_writer_moves_under_it(
    tmp_path: Path,
) -> None:
    """Concurrent inserts: every pull equals the reference on some snapshot.

    The writer commits batches of matching attempts (each with a unique ttft)
    while the reader pulls. A batch is atomic, so any snapshot is "the seed
    rows plus the first m batches" for some m; a band pull run between the
    reader's two bracketing reference reads must equal the reference for one
    such m in that window. That is snapshot-equivalence under concurrent
    inserts: the pull never returns a mix of two snapshots.
    """

    store = _open_store(tmp_path / "requests.db")
    with closing(store._connect()) as conn:
        _reset(conn)
        seed = [
            _attempt(i, _NOW - (1_000 - i), "succeeded", f"prov/seed{i % 5}", 10.0 + i)
            for i in range(1, 1_001)
        ]
        conn.execute("BEGIN")
        conn.executemany(_ATT_INSERT, [tuple(r[c] for c in _ATT_COLS) for r in seed])
        conn.execute("COMMIT")

    batches: list[list[dict[str, Any]]] = []
    stop = threading.Event()
    started = threading.Event()
    writer_error: list[BaseException] = []

    def writer() -> None:
        try:
            with closing(
                sqlite3.connect(store.db_path, timeout=30, isolation_level=None)
            ) as w:
                w.execute("PRAGMA journal_mode=WAL")
                next_rowid = 1_001
                batch_no = 0
                while not stop.is_set() and batch_no < 400:
                    batch = [
                        _attempt(
                            next_rowid + k,
                            _NOW + batch_no,
                            "succeeded",
                            f"prov/w{batch_no % 3}",
                            float(1_000 + batch_no * 100 + k),
                        )
                        for k in range(1, 251)
                    ]
                    w.execute("BEGIN IMMEDIATE")
                    w.executemany(
                        _ATT_INSERT, [tuple(r[c] for c in _ATT_COLS) for r in batch]
                    )
                    w.execute("COMMIT")
                    batches.append(batch)
                    next_rowid += len(batch)
                    batch_no += 1
                    started.set()
        except BaseException as exc:  # pragma: no cover - surfaced below
            writer_error.append(exc)
            started.set()

    def expected_for(m: int) -> list[tuple[str, str, float]]:
        rows = [
            row
            for row in seed + [row for batch in batches[:m] for row in batch]
            if row["model_ref"]
            and row["outcome"] in ("succeeded", "failed")
            and row["ttft_ms"] is not None
        ]
        newest = sorted(rows, key=lambda r: r["rowid"], reverse=True)[:_LIMIT]
        return [(r["model_ref"], r["outcome"], float(r["ttft_ms"])) for r in newest]

    thread = threading.Thread(target=writer, name="wp7-concurrent-writer", daemon=True)
    thread.start()
    assert started.wait(30.0), "writer never started"
    checked = 0
    try:
        for _ in range(40):
            m_before, _ = _reference_now(store, batches)
            with closing(store._connect()) as conn:
                got = _triples(_latency_samples_all_time(conn))
            m_after, after_rows = _reference_now(store, batches)
            candidates = {tuple(expected_for(m)) for m in range(m_before, m_after + 1)}
            candidates.add(tuple(after_rows))
            assert tuple(got) in candidates, (
                m_before,
                m_after,
                len(got),
                len(candidates),
            )
            checked += 1
        assert not writer_error, writer_error
    finally:
        stop.set()
        thread.join(30.0)
    assert batches, "the writer committed nothing"
    assert checked == 40


def test_the_band_walk_is_bounded_by_the_table(tmp_path: Path) -> None:
    """No matching rows at all: the walk reaches rowid 0 in a few statements."""

    store = _open_store(tmp_path / "requests.db")
    rows = [
        _attempt(i, 1.0, "skipped", f"prov/s{i % 3}", None) for i in range(1, 200_001)
    ]
    with closing(store._connect()) as conn:
        _reset(conn)
        conn.execute("BEGIN")
        conn.executemany(_ATT_INSERT, [tuple(r[c] for c in _ATT_COLS) for r in rows])
        conn.execute("COMMIT")
    statements: list[str] = []
    conn = store._connect()
    conn.set_trace_callback(lambda sql: statements.append(" ".join(sql.split())))
    try:
        started = time.perf_counter()
        got = _latency_samples_all_time(conn)
        elapsed = time.perf_counter() - started
    finally:
        conn.close()
    assert got == []
    band_statements = [s for s in statements if "a.rowid >=" in s]
    assert 1 <= len(band_statements) <= 8, band_statements
    assert elapsed < 2.0
