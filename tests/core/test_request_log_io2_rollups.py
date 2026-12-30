"""Equality, coalescing, cutoff/resume, and lifecycle tests for PR-IO-2 rollups."""

import sqlite3
import time
from pathlib import Path
from typing import Any, Literal

import pytest

from my_claude_code.core import request_log as rl
from my_claude_code.core.request_log import (
    RequestLogStore,
    RequestRecord,
    RouteAttempt,
    RouteAttemptOutcome,
)

# Midnight-aligned UTC base so day-grain rollups cover exact boundaries.
BASE_DAY = 1_760_054_400.0  # 2025-10-10T00:00:00Z


def _req(
    rid: str,
    *,
    ts_epoch: float = BASE_DAY + 3600.0,
    provider: str | None = "alpha",
    resolved_model: str | None = "alpha/m1",
    requested_model: str | None = "alpha/m1",
    status: Literal["success", "error", "cancelled"] = "success",
    endpoint: str = "/v1/messages",
    key_label: str = "sk-a...1",
    optimization: str | None = None,
    harness: str | None = "claude_code",
    cost_usd: float | None = 0.01,
    cost_source: str | None = "provider",
    ttft_ms: float | None = 250.0,
    duration_ms: float | None = 1200.0,
    tokens_in: int | None = 100,
    tokens_out: int | None = 50,
    cache_read_tokens: int | None = 20,
    cache_write_tokens: int | None = 5,
    output_chars: int | None = 200,
    tool_call_count: int | None = 0,
    thinking_chars: int | None = 0,
    reasoning_tokens: int | None = 0,
    error_message: str | None = None,
    project_dir: str | None = r"C:\work\proj-a",
    session_id: str | None = "sess-0001-aaaa",
    agent_id: str | None = None,
    attempts: tuple[RouteAttempt, ...] = (),
) -> RequestRecord:
    return RequestRecord(
        id=rid,
        ts_epoch=ts_epoch,
        endpoint=endpoint,
        protocol="anthropic",
        requested_model=requested_model,
        provider=provider,
        resolved_model=resolved_model,
        stream=True,
        input_text=None,
        output_text=None,
        input_chars=100,
        output_chars=output_chars,
        reasoning=None,
        params=None,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        ttft_ms=ttft_ms,
        duration_ms=duration_ms,
        status=status,
        error_kind=None,
        error_message=error_message,
        headers=None,
        key_label=key_label,
        optimization=optimization,
        harness=harness,
        cost_usd=cost_usd,
        cost_source=cost_source,
        tool_call_count=tool_call_count,
        thinking_chars=thinking_chars,
        reasoning_tokens=reasoning_tokens,
        project_dir=project_dir,
        session_id=session_id,
        agent_id=agent_id,
        attempts=attempts,
    )


def _att(
    idx: int = 0,
    *,
    model_ref: str = "alpha/m1",
    provider: str = "alpha",
    outcome: RouteAttemptOutcome = RouteAttemptOutcome.SUCCEEDED,
    error_kind: str | None = None,
    ttft_ms: float | None = 200.0,
    first_reasoning_ms: float | None = 150.0,
    duration_ms: float | None = 1500.0,
    tokens_out: int | None = 40,
    gen_first_ms: float | None = 200.0,
    gen_last_ms: float | None = 1200.0,
) -> RouteAttempt:
    return RouteAttempt(
        attempt=idx,
        provider=provider,
        model_ref=model_ref,
        outcome=outcome,
        error_kind=error_kind,
        error_message=None,
        duration_ms=duration_ms,
        ttft_ms=ttft_ms,
        first_reasoning_ms=first_reasoning_ms,
        tokens_out=tokens_out,
        gen_first_ms=gen_first_ms,
        gen_last_ms=gen_last_ms,
    )


def _mark_prereqs_ready(db_path: Path) -> None:
    now = str(time.time())
    with sqlite3.connect(db_path) as conn:
        for key in (
            rl._COST_BACKFILL_KEY,
            rl._IS_LOCAL_BACKFILL_KEY,
            rl._HARNESS_BACKFILL_KEY,
            rl._ATTEMPTS_TS_BACKFILL_KEY,
            rl._ROLLUP_BACKFILL_KEY,
        ):
            conn.execute(
                "INSERT OR REPLACE INTO request_log_meta (key, value) VALUES (?, ?)",
                (key, now),
            )


def _clear_io2_done_markers(db_path: Path) -> None:
    with sqlite3.connect(db_path) as conn:
        for key in rl._IO2_BACKFILL_DONE_KEYS:
            conn.execute("DELETE FROM request_log_meta WHERE key = ?", (key,))


def _assert_pct_in_rank_bucket(
    actual: float | None, values: list[float], fraction: float
) -> None:
    if not values:
        assert actual is None
        return
    assert actual is not None
    ordered = sorted(values)
    target = min(float(len(ordered) - 1), max(0.0, fraction * (len(ordered) - 1)))
    low, high = rl._latency_bucket_edges(rl._latency_bucket(ordered[int(target)]))
    assert round(low, 2) <= actual <= round(high, 2), (
        f"{actual} not inside bucket [{low:.2f}, {high:.2f}] for rank {int(target)} "
        f"(val={ordered[int(target)]})"
    )


def _seed_diverse_store(tmp_path: Path) -> RequestLogStore:
    store = RequestLogStore(tmp_path / "requests.db", max_rows=1000)
    records = [
        _req(
            "r1",
            ts_epoch=BASE_DAY + 60,
            provider="alpha",
            resolved_model="alpha/m1",
            cost_usd=0.125,
            cost_source="provider",
            ttft_ms=100.0,
            project_dir=r"C:\work\a",
            session_id="sess-1",
            agent_id="agent-1",
            attempts=(
                _att(
                    0,
                    model_ref="beta/failer",
                    provider="beta",
                    outcome=RouteAttemptOutcome.FAILED,
                    ttft_ms=400.0,
                    first_reasoning_ms=None,
                    duration_ms=900.0,
                    tokens_out=None,
                    gen_first_ms=None,
                    gen_last_ms=None,
                ),
                _att(
                    1,
                    model_ref="alpha/m1",
                    provider="alpha",
                    outcome=RouteAttemptOutcome.SUCCEEDED,
                    ttft_ms=100.0,
                    first_reasoning_ms=80.0,
                    duration_ms=1600.0,
                    tokens_out=50,
                    gen_first_ms=100.0,
                    gen_last_ms=1100.0,
                ),
            ),
        ),
        _req(
            "r2",
            ts_epoch=BASE_DAY + 86400 + 60,
            provider="beta",
            resolved_model="beta/m2",
            cost_usd=0.05,
            cost_source="models_dev",
            harness="codex",
            ttft_ms=500.0,
            project_dir=r"C:\work\a",
            session_id="sess-1",
            agent_id="agent-2",
            attempts=(
                _att(
                    0,
                    model_ref="beta/m2",
                    provider="beta",
                    outcome=RouteAttemptOutcome.FAILED,
                    error_kind="interrupted",
                    ttft_ms=250.0,
                    duration_ms=2000.0,
                    tokens_out=10,
                    gen_first_ms=250.0,
                    gen_last_ms=900.0,
                ),
            ),
        ),
        # Thought-only no-answer success
        _req(
            "r3",
            ts_epoch=BASE_DAY + 86400 + 120,
            provider="alpha",
            resolved_model="alpha/m1",
            cost_usd=0.02,
            cost_source="litellm",
            ttft_ms=1200.0,
            output_chars=0,
            tool_call_count=0,
            thinking_chars=120,
            project_dir=r"C:\work\b",
            session_id="sess-2",
            agent_id=None,
        ),
        # Empty no-answer success
        _req(
            "r4",
            ts_epoch=BASE_DAY + 2 * 86400 + 60,
            provider="alpha",
            resolved_model="alpha/m1",
            cost_usd=None,
            cost_source="unpriced",
            ttft_ms=800.0,
            output_chars=0,
            tool_call_count=0,
            thinking_chars=0,
            reasoning_tokens=0,
            tokens_out=0,
            project_dir=r"C:\work\b",
            session_id="sess-1",
            agent_id="agent-1",
        ),
        # Local answer
        _req(
            "r5",
            ts_epoch=BASE_DAY + 2 * 86400 + 180,
            provider=None,
            resolved_model=None,
            requested_model=None,
            optimization="suggestion_mode_skip",
            cost_usd=None,
            cost_source=None,
            ttft_ms=None,
            duration_ms=5.0,
            output_chars=0,
            tool_call_count=0,
            project_dir=None,
            session_id=None,
        ),
        # Error row
        _req(
            "r6",
            ts_epoch=BASE_DAY + 2 * 86400 + 240,
            provider="beta",
            resolved_model="beta/m2",
            status="error",
            cost_usd=None,
            cost_source=None,
            ttft_ms=300.0,
            duration_ms=700.0,
            project_dir=r"C:\work\a",
            session_id="sess-3",
        ),
        # Unpriced video create row to update in place later
        _req(
            "r_video",
            ts_epoch=BASE_DAY + 2 * 86400 + 300,
            provider="gamma",
            resolved_model="gamma/vid",
            cost_usd=None,
            cost_source="unpriced",
            ttft_ms=None,
            project_dir=None,
            session_id=None,
        ),
        # Cost with NULL cost_source
        _req(
            "r_nullsrc",
            ts_epoch=BASE_DAY + 2 * 86400 + 360,
            provider="gamma",
            resolved_model="gamma/x",
            cost_usd=0.007,
            cost_source=None,
            ttft_ms=150.0,
            project_dir=None,
            session_id=None,
        ),
    ]
    for record in records:
        store.enqueue(record)
    store.close()
    _mark_prereqs_ready(store.db_path)
    return store


def test_all_five_rollups_match_raw_and_video_cost_update(tmp_path: Path) -> None:
    store = _seed_diverse_store(tmp_path)
    status = store.analytics_rollup_status()
    assert all(status.values()), status

    # Update video row cost in place (unpriced -> provider).
    assert store.set_request_video_seconds("r_video", 6.0, cost=(1.25, "provider"))
    # Second call on already-priced row must not replace cost or touch rollup.
    assert store.set_request_video_seconds("r_video", 8.0, cost=(9.99, "litellm"))

    # --- 1. cost_breakdown equality across local modes & filters ---
    for local in (None, "hide", "only"):
        extras: tuple[dict[str, Any], ...] = (
            {},
            {"provider": "alpha"},
            {"harness": "codex"},
            {"since": BASE_DAY + 86400},
            {"since": BASE_DAY, "until": BASE_DAY + 2 * 86400 - 1},
        )
        for extra in extras:
            store._stats_cache.clear()
            rollup_ans = store.cost_breakdown(local=local, **extra)
            with sqlite3.connect(store.db_path) as conn:
                saved = conn.execute(
                    "SELECT value FROM request_log_meta WHERE key = ?",
                    (rl._COST_ROLLUP_BACKFILL_KEY,),
                ).fetchone()[0]
                conn.execute(
                    "DELETE FROM request_log_meta WHERE key = ?",
                    (rl._COST_ROLLUP_BACKFILL_KEY,),
                )
            try:
                store._stats_cache.clear()
                raw_ans = store.cost_breakdown(local=local, **extra)
            finally:
                with sqlite3.connect(store.db_path) as conn:
                    conn.execute(
                        "INSERT INTO request_log_meta (key, value) VALUES (?, ?)",
                        (rl._COST_ROLLUP_BACKFILL_KEY, saved),
                    )
            assert rollup_ans == raw_ans, (local, extra)

    # --- 2. no_answer_breakdown byte-identical across local & status ---
    for local in (None, "hide", "only"):
        for st in (None, "success", "error", "success:empty"):
            store._stats_cache.clear()
            rollup_na = store.no_answer_breakdown(local=local, status=st)
            with sqlite3.connect(store.db_path) as conn:
                saved = conn.execute(
                    "SELECT value FROM request_log_meta WHERE key = ?",
                    (rl._NO_ANSWER_ROLLUP_BACKFILL_KEY,),
                ).fetchone()[0]
                conn.execute(
                    "DELETE FROM request_log_meta WHERE key = ?",
                    (rl._NO_ANSWER_ROLLUP_BACKFILL_KEY,),
                )
            try:
                store._stats_cache.clear()
                raw_na = store.no_answer_breakdown(local=local, status=st)
            finally:
                with sqlite3.connect(store.db_path) as conn:
                    conn.execute(
                        "INSERT INTO request_log_meta (key, value) VALUES (?, ?)",
                        (rl._NO_ANSWER_ROLLUP_BACKFILL_KEY, saved),
                    )
            assert rollup_na == raw_na, (local, st)

    # --- 3. origin_breakdown exact distinct counts across multi-day window ---
    for local in (None, "hide", "only"):
        wins: tuple[dict[str, Any], ...] = ({}, {"since": BASE_DAY + 86400})
        for win in wins:
            store._stats_cache.clear()
            rollup_orig = store.origin_breakdown(local=local, **win)
            with sqlite3.connect(store.db_path) as conn:
                saved = conn.execute(
                    "SELECT value FROM request_log_meta WHERE key = ?",
                    (rl._ORIGIN_ROLLUP_BACKFILL_KEY,),
                ).fetchone()[0]
                conn.execute(
                    "DELETE FROM request_log_meta WHERE key = ?",
                    (rl._ORIGIN_ROLLUP_BACKFILL_KEY,),
                )
            try:
                store._stats_cache.clear()
                raw_orig = store.origin_breakdown(local=local, **win)
            finally:
                with sqlite3.connect(store.db_path) as conn:
                    conn.execute(
                        "INSERT INTO request_log_meta (key, value) VALUES (?, ?)",
                        (rl._ORIGIN_ROLLUP_BACKFILL_KEY, saved),
                    )
            assert rollup_orig == raw_orig, (local, win)

    # --- 4. ttft_percentiles histogram vs exact raw ---
    store._stats_cache.clear()
    rollup_ttft = store.ttft_percentiles(local="hide")
    assert rollup_ttft["p50_source"] == "histogram"
    # Rare filter falls back cleanly to exact raw without p50_source=histogram.
    store._stats_cache.clear()
    filtered_ttft = store.ttft_percentiles(local="hide", provider="alpha")
    assert filtered_ttft.get("p50_source") != "histogram"
    with sqlite3.connect(store.db_path) as conn:
        saved = conn.execute(
            "SELECT value FROM request_log_meta WHERE key = ?",
            (rl._TTFT_HIST_BACKFILL_KEY,),
        ).fetchone()[0]
        conn.execute(
            "DELETE FROM request_log_meta WHERE key = ?",
            (rl._TTFT_HIST_BACKFILL_KEY,),
        )
    try:
        store._stats_cache.clear()
        raw_ttft = store.ttft_percentiles(local="hide")
    finally:
        with sqlite3.connect(store.db_path) as conn:
            conn.execute(
                "INSERT INTO request_log_meta (key, value) VALUES (?, ?)",
                (rl._TTFT_HIST_BACKFILL_KEY, saved),
            )
    assert rollup_ttft["measured"] == raw_ttft["measured"]
    raw_ttft_vals = [100.0, 500.0, 1200.0, 800.0, 300.0, 150.0]
    _assert_pct_in_rank_bucket(rollup_ttft["p50_ttft_ms"], raw_ttft_vals, 0.50)
    _assert_pct_in_rank_bucket(rollup_ttft["p95_ttft_ms"], raw_ttft_vals, 0.95)

    # --- 5. latency_by_model histogram vs exact raw ---
    store._stats_cache.clear()
    rollup_lat = store.latency_by_model(since=None)
    assert rollup_lat and all(r["p50_source"] == "histogram" for r in rollup_lat)
    with sqlite3.connect(store.db_path) as conn:
        saved = conn.execute(
            "SELECT value FROM request_log_meta WHERE key = ?",
            (rl._ATTEMPT_LATENCY_ROLLUP_BACKFILL_KEY,),
        ).fetchone()[0]
        conn.execute(
            "DELETE FROM request_log_meta WHERE key = ?",
            (rl._ATTEMPT_LATENCY_ROLLUP_BACKFILL_KEY,),
        )
    try:
        store._stats_cache.clear()
        raw_lat = store.latency_by_model(since=None)
    finally:
        with sqlite3.connect(store.db_path) as conn:
            conn.execute(
                "INSERT INTO request_log_meta (key, value) VALUES (?, ?)",
                (rl._ATTEMPT_LATENCY_ROLLUP_BACKFILL_KEY, saved),
            )
    assert len(rollup_lat) == len(raw_lat)
    raw_by_key = {(r["model_ref"], r["outcome"]): r for r in raw_lat}
    for row in rollup_lat:
        ref = raw_by_key[(row["model_ref"], row["outcome"])]
        for field in (
            "attempts",
            "ttft_measured",
            "avg_ttft_ms",
            "avg_first_reasoning_ms",
            "avg_generating_ms",
            "tokens_out",
            "gen_rate",
            "gen_measured",
            "gen_clock_measured",
            "throughput",
            "throughput_measured",
        ):
            assert row[field] == ref[field], (row["model_ref"], field)
        raw_vals = [
            v
            for k, v in (
                (("beta/failer", "failed"), 400.0),
                (("alpha/m1", "succeeded"), 100.0),
                (("beta/m2", "interrupted"), 250.0),
            )
            if k == (row["model_ref"], row["outcome"])
        ]
        _assert_pct_in_rank_bucket(row["p50_ttft_ms"], raw_vals, 0.50)
        _assert_pct_in_rank_bucket(row["p95_ttft_ms"], raw_vals, 0.95)


def test_double_count_guard_and_kill_resume_backfill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live rows (rowid > cutoff) flushed during chunked backfill never double-count."""
    monkeypatch.setattr(rl, "_IO2_BACKFILL_CHUNK_ROWS", 3)
    db_path = tmp_path / "requests.db"
    seed = RequestLogStore(db_path, max_rows=1000)
    for i in range(10):
        seed.enqueue(
            _req(
                f"hist-{i}",
                ts_epoch=BASE_DAY + i * 60,
                cost_usd=0.10,
                cost_source="provider",
                ttft_ms=100.0 + i * 10,
                output_chars=0 if i % 5 == 0 else 50,
                tool_call_count=0,
                thinking_chars=10 if i == 0 else 0,
                reasoning_tokens=0,
                tokens_out=0 if i == 5 else 20,
                attempts=(_att(0, model_ref="alpha/m1", ttft_ms=100.0 + i * 10),),
            )
        )
    seed.close()
    _mark_prereqs_ready(db_path)

    # Simulate an old pre-v8.114.0 DB: wipe IO2 rollups and markers, zero no_answer_*.
    with sqlite3.connect(db_path) as conn:
        for table in (
            "request_cost_rollup",
            "request_attempt_latency_rollup",
            "request_attempt_ttft_hist",
            "request_stats_ttft_hist",
            "request_origin_rollup",
            "request_origin_agents",
        ):
            conn.execute(f"DELETE FROM {table}")
        conn.execute(
            "UPDATE request_stats_rollup"
            " SET no_answer_thought_only = 0, no_answer_empty = 0"
        )
        for key in rl._IO2_ALL_META_KEYS:
            conn.execute("DELETE FROM request_log_meta WHERE key = ?", (key,))

    # Reopen store: writer initializes cutoffs BEFORE first flush.
    store = RequestLogStore(db_path, max_rows=1000)
    # Flush live rows (rowid > cutoff) right away.
    for i in range(4):
        store.enqueue(
            _req(
                f"live-{i}",
                ts_epoch=BASE_DAY + 3600 + i * 60,
                cost_usd=0.25,
                cost_source="provider",
                ttft_ms=500.0,
                output_chars=0 if i == 0 else 50,
                tool_call_count=0,
                thinking_chars=20 if i == 0 else 0,
                attempts=(_att(0, model_ref="alpha/m1", ttft_ms=500.0),),
            )
        )
    store.close()

    # Verify cutoffs were pinned at 10 (the historical rows), NOT 14!
    with sqlite3.connect(db_path) as conn:
        cutoff = conn.execute(
            "SELECT value FROM request_log_meta WHERE key = ?",
            (rl._COST_ROLLUP_CUTOFF_KEY,),
        ).fetchone()[0]
        assert int(cutoff) == 10
        # Simulate kill/resume mid-backfill: run one chunk, reopen, finish.
        conn.execute(
            "INSERT OR REPLACE INTO request_log_meta (key, value) VALUES (?, ?)",
            (rl._COST_ROLLUP_THROUGH_KEY, "4"),
        )
        conn.execute(
            "DELETE FROM request_cost_rollup WHERE hour_epoch = ?", (int(BASE_DAY),)
        )

    # Run backfill directly with mixed cutoffs (cost=10, origin=14) so the
    # per-rollup `cost_lo < last_rowid <= cost_hi` guard is genuinely exercised.
    resumed = RequestLogStore(db_path, max_rows=1000)
    with resumed._connection() as conn:
        conn.execute(
            "UPDATE request_log_meta SET value = '0' WHERE key = ?",
            (rl._COST_ROLLUP_THROUGH_KEY,),
        )
        conn.execute("DELETE FROM request_origin_rollup")
        conn.execute("DELETE FROM request_origin_agents")
        conn.execute(
            "INSERT OR REPLACE INTO request_log_meta (key, value) VALUES (?, ?)",
            (rl._ORIGIN_ROLLUP_CUTOFF_KEY, "14"),
        )
        conn.execute(
            "INSERT OR REPLACE INTO request_log_meta (key, value) VALUES (?, ?)",
            (rl._ORIGIN_ROLLUP_THROUGH_KEY, "0"),
        )
        conn.execute(
            "DELETE FROM request_log_meta WHERE key = ?",
            (rl._ORIGIN_ROLLUP_BACKFILL_KEY,),
        )
        resumed._run_io2_requests_backfill(conn)
        resumed._run_io2_attempts_backfill(conn)
    resumed.close()

    # Verify ZERO double-counting across EVERY table!
    with sqlite3.connect(db_path) as conn:
        total_req = conn.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
        assert total_req == 14
        cost_req = conn.execute(
            "SELECT SUM(requests) FROM request_cost_rollup"
        ).fetchone()[0]
        cost_usd = conn.execute(
            "SELECT SUM(cost_usd_sum) FROM request_cost_rollup"
        ).fetchone()[0]
        att_cnt = conn.execute(
            "SELECT SUM(attempts) FROM request_attempt_latency_rollup"
        ).fetchone()[0]
        ttft_cnt = conn.execute(
            "SELECT SUM(count) FROM request_stats_ttft_hist"
        ).fetchone()[0]
        orig_req = conn.execute(
            "SELECT SUM(requests) FROM request_origin_rollup"
        ).fetchone()[0]
        na_to = conn.execute(
            "SELECT SUM(no_answer_thought_only) FROM request_stats_rollup"
        ).fetchone()[0]
        na_empty = conn.execute(
            "SELECT SUM(no_answer_empty) FROM request_stats_rollup"
        ).fetchone()[0]

    assert cost_req == 14
    assert cost_usd == pytest.approx(10 * 0.10 + 4 * 0.25, abs=1e-9)
    assert att_cnt == 14
    assert ttft_cnt == 14
    assert orig_req == 14
    assert na_to == 2  # hist-0 + live-0
    assert na_empty == 1  # hist-5


def test_batch_coalescing_uses_single_upsert_per_bucket(tmp_path: Path) -> None:
    """20 requests in one batch hitting the same bucket = 1 UPSERT per table."""
    store = RequestLogStore(tmp_path / "requests.db", max_rows=1000)
    _mark_prereqs_ready(store.db_path)
    with store._connection() as conn:
        store._init_io2_rollup_cutoffs(conn)
    batch = [
        _req(
            f"b-{i}",
            ts_epoch=BASE_DAY + 60 + i,
            cost_usd=0.01,
            cost_source="provider",
            ttft_ms=200.0,
            attempts=(_att(0, model_ref="alpha/m1", ttft_ms=200.0),),
        )
        for i in range(20)
    ]
    traces: list[str] = []
    with store._connection() as conn:
        conn.set_trace_callback(traces.append)
        try:
            store._accumulate_rollup(conn, batch)
        finally:
            conn.set_trace_callback(None)
    store.close()

    for table in (
        "request_cost_rollup",
        "request_attempt_latency_rollup",
        "request_attempt_ttft_hist",
        "request_stats_ttft_hist",
        "request_origin_rollup",
        "request_origin_agents",
    ):
        hits = [t for t in traces if f"INTO {table}" in t]
        # 20 rows sharing one bucket -> 1 INSERT for tables with matching rows.
        expected = 0 if table == "request_origin_agents" else 1
        assert len(hits) == expected, (table, len(hits))


def test_prune_preserves_and_clear_empties_all_rollup_tables(tmp_path: Path) -> None:
    store = RequestLogStore(tmp_path / "requests.db", max_rows=2)
    for i in range(5):
        store.enqueue(
            _req(
                f"p-{i}",
                ts_epoch=BASE_DAY + i * 60,
                status="error" if i == 0 else "success",
                error_message="boom" if i == 0 else None,
                agent_id=f"ag-{i}",
                attempts=(_att(0, model_ref="alpha/m1", ttft_ms=200.0),),
            )
        )
    store.close()

    expected_tables = (
        "request_stats_rollup",
        "request_stats_latency",
        "request_stats_detail",
        "request_cost_rollup",
        "request_attempt_latency_rollup",
        "request_attempt_ttft_hist",
        "request_stats_ttft_hist",
        "request_origin_rollup",
        "request_origin_agents",
    )
    assert set(rl._ROLLUP_TABLES) == set(expected_tables)

    with sqlite3.connect(store.db_path) as conn:
        before = {
            t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in expected_tables
        }
    assert all(v > 0 for v in before.values()), before

    # prune() preserves every table in _ROLLUP_TABLES.
    store.prune()
    with sqlite3.connect(store.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 2
        for t in expected_tables:
            assert conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] == before[t]

    # clear() empties every table atomically (hard-coded list so dropping a
    # table from _ROLLUP_TABLES turns this test RED).
    store.clear()
    with sqlite3.connect(store.db_path) as conn:
        for t in expected_tables:
            assert conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] == 0, t


def test_pre_backfill_marker_falls_back_cleanly(tmp_path: Path) -> None:
    store = _seed_diverse_store(tmp_path)
    _clear_io2_done_markers(store.db_path)
    with sqlite3.connect(store.db_path) as conn:
        # Simulate pre-backfill zeroed counters so reading the rollup would lie.
        conn.execute(
            "UPDATE request_stats_rollup"
            " SET no_answer_thought_only = 0, no_answer_empty = 0"
        )
    status = store.analytics_rollup_status()
    assert not any(status.values()), status
    assert store.no_answer_breakdown()["total"] == 2
    assert store.cost_breakdown()["totals"]["requests"] == 8
    assert store.ttft_percentiles()["measured"] == 6
    assert len(store.origin_breakdown()["by_folder"]) == 2
    assert len(store.latency_by_model()) == 3


def test_old_version_base_tables_untouched(tmp_path: Path) -> None:
    store = _seed_diverse_store(tmp_path)
    with sqlite3.connect(store.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 8
        assert conn.execute("SELECT COUNT(*) FROM request_attempts").fetchone()[0] == 3
        # Verify zero new B-tree indexes were added on requests or request_attempts.
        idx_names = {
            str(r[0])
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
                " AND tbl_name IN ('requests', 'request_attempts')"
            )
        }
        assert not any("rollup" in n or "hist" in n or "io2" in n for n in idx_names)


def test_rollup_query_plans_never_scan_base_tables(tmp_path: Path) -> None:
    store = _seed_diverse_store(tmp_path)
    with sqlite3.connect(store.db_path) as conn:
        for sql in (
            "EXPLAIN QUERY PLAN SELECT * FROM request_cost_rollup",
            "EXPLAIN QUERY PLAN SELECT * FROM request_attempt_latency_rollup",
            "EXPLAIN QUERY PLAN SELECT * FROM request_attempt_ttft_hist",
            "EXPLAIN QUERY PLAN SELECT * FROM request_stats_ttft_hist",
            "EXPLAIN QUERY PLAN SELECT * FROM request_origin_rollup",
        ):
            plan = " ".join(str(r[3]) for r in conn.execute(sql).fetchall())
            assert "requests " not in plan.lower()
            assert "request_attempts" not in plan.lower()
