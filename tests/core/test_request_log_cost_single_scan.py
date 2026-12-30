"""cost_breakdown executes one requests scan with byte-exact equality (PR-IO-1)."""

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from my_claude_code.core.request_log import (
    _COST_DIMENSION_SQL,
    _COST_TOTAL_SQL,
    _UNPRICED_1H_WRITE_COST_SOURCE,
    _UNPRICED_COST_SOURCE,
    RequestLogStore,
    RequestRecord,
    _cost_row,
    _cost_sort_key,
)


def _reference_6scan(store: RequestLogStore, **kwargs: Any) -> dict[str, Any]:
    """Verbatim pre-PR-IO-1 6-scan reference implementation for equality proofs."""

    limit = max(1, min(int(kwargs.get("limit", 20)), 200))
    where, args = store._where(
        provider=kwargs.get("provider"),
        model=kwargs.get("model"),
        status=kwargs.get("status"),
        endpoint=kwargs.get("endpoint"),
        key=kwargs.get("key"),
        since=kwargs.get("since"),
        until=kwargs.get("until"),
        q=kwargs.get("q"),
        local=kwargs.get("local"),
        harness=kwargs.get("harness"),
        session=kwargs.get("session"),
        folder=kwargs.get("folder"),
        exit=kwargs.get("exit"),
        matched=kwargs.get("matched"),
    )
    measures = (
        "SUM(CASE WHEN cost_source = 'provider' THEN cost_usd END) AS reported_usd,"
        " SUM(CASE WHEN cost_source IS NOT NULL AND cost_source <> 'provider'"
        " THEN cost_usd END) AS estimated_usd,"
        f" {_COST_TOTAL_SQL} AS total_usd,"
        " SUM(CASE WHEN cost_usd IS NOT NULL THEN 1 ELSE 0 END) AS priced,"
        " COUNT(*) AS requests"
    )
    result: dict[str, Any] = {}
    with store._read_snapshot() as conn:
        totals = conn.execute(
            f"SELECT {measures} FROM requests{where}", args
        ).fetchone()
        result["totals"] = _cost_row(totals, key=None)
        result["by_source"] = [
            {
                "key": row["key"],
                "cost_usd": row["cost_usd"],
                "requests": row["requests"],
            }
            for row in conn.execute(
                "SELECT cost_source AS key, SUM(cost_usd) AS cost_usd,"
                f" COUNT(*) AS requests FROM requests{where}"
                f"{' AND' if where else ' WHERE'} cost_source IS NOT NULL"
                f" AND cost_source <> '{_UNPRICED_COST_SOURCE}'"
                f" AND cost_source <> '{_UNPRICED_1H_WRITE_COST_SOURCE}'"
                " GROUP BY cost_source ORDER BY cost_source",
                args,
            ).fetchall()
        ]
        for name, expression in _COST_DIMENSION_SQL.items():
            rows = conn.execute(
                f"SELECT {expression} AS key, {measures}"
                f" FROM requests{where} GROUP BY key",
                args,
            ).fetchall()
            ordered = sorted(
                (_cost_row(row, key=row["key"]) for row in rows),
                key=_cost_sort_key,
                reverse=True,
            )
            result[f"by_{name}"] = ordered[:limit]
    return result


def _sha256(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _seed_edge_cases(path: Path) -> RequestLogStore:
    store = RequestLogStore(path, max_rows=10_000)
    base = 1_735_000_000.0
    rows: list[RequestRecord] = [
        # Reported (provider)
        RequestRecord(
            id="rep-1",
            endpoint="/v1/messages",
            protocol="anthropic",
            provider="open_router",
            resolved_model="claude-sonnet",
            harness="claude_code",
            ts_epoch=base + 10,
            status="success",
            cost_usd=0.1,
            cost_source="provider",
        ),
        RequestRecord(
            id="rep-2",
            endpoint="/v1/messages",
            protocol="anthropic",
            provider="open_router",
            resolved_model="claude-sonnet",
            harness="claude_code",
            ts_epoch=base + 20,
            status="success",
            cost_usd=0.2,
            cost_source="provider",
        ),
        # Measured zero cost (must NOT become None!)
        RequestRecord(
            id="zero-1",
            endpoint="/v1/messages",
            protocol="anthropic",
            provider="nvidia_nim",
            resolved_model="free-model",
            harness="codex",
            ts_epoch=base + 30,
            status="success",
            cost_usd=0.0,
            cost_source="models_dev",
        ),
        # Estimated + backfill + precision edge cases
        RequestRecord(
            id="est-1",
            endpoint="/v1/chat/completions",
            protocol="openai",
            provider="deepseek",
            resolved_model="ds-v3",
            harness="opencode",
            ts_epoch=base + 86_400,
            status="success",
            cost_usd=0.000123456789,
            cost_source="models_dev",
        ),
        RequestRecord(
            id="est-2",
            endpoint="/v1/chat/completions",
            protocol="openai",
            provider="deepseek",
            resolved_model="ds-v3",
            harness="opencode",
            ts_epoch=base + 86_410,
            status="success",
            cost_usd=0.000987654321,
            cost_source="litellm_backfill",
        ),
        RequestRecord(
            id="est-3",
            endpoint="/v1/responses",
            protocol="responses",
            provider="mistral",
            resolved_model="mistral-large",
            harness="aider",
            ts_epoch=base + 172_800,
            status="success",
            cost_usd=100.0,
            cost_source="models_dev_backfill",
        ),
        RequestRecord(
            id="est-4",
            endpoint="/v1/responses",
            protocol="responses",
            provider="mistral",
            resolved_model="mistral-large",
            harness="aider",
            ts_epoch=base + 172_810,
            status="success",
            cost_usd=1e-12,
            cost_source="models_dev_backfill",
        ),
        # Unpriced sentinels (excluded from by_source)
        RequestRecord(
            id="unp-1",
            endpoint="/v1/messages",
            protocol="anthropic",
            provider="unknown_host",
            resolved_model="mystery",
            harness=None,
            ts_epoch=base + 172_820,
            status="success",
            cost_usd=None,
            cost_source="unpriced",
        ),
        RequestRecord(
            id="unp-1h",
            endpoint="/v1/messages",
            protocol="anthropic",
            provider="unknown_host",
            resolved_model="mystery",
            harness="z_tie",
            ts_epoch=base + 172_830,
            status="success",
            cost_usd=None,
            cost_source="unpriced_1h_write",
        ),
        # Tie-breaking on equal (0.0, 1) with unpriced harnesses
        RequestRecord(
            id="tie-a",
            endpoint="/v1/messages",
            protocol="anthropic",
            provider=None,
            resolved_model=None,
            harness="a_tie",
            ts_epoch=base + 172_840,
            status="success",
            cost_usd=None,
            cost_source=None,
        ),
        RequestRecord(
            id="tie-m",
            endpoint="/v1/messages",
            protocol="anthropic",
            provider=None,
            resolved_model=None,
            harness="m_tie",
            ts_epoch=base + 172_850,
            status="success",
            cost_usd=None,
            cost_source=None,
        ),
        # Local answer row (for local=hide / show / only)
        RequestRecord(
            id="local-1",
            endpoint="/v1/messages",
            protocol="anthropic",
            provider=None,
            resolved_model=None,
            harness="claude_code",
            optimization="title_generation_skip",
            ts_epoch=base + 172_860,
            status="success",
            cost_usd=None,
            cost_source=None,
        ),
        # Non-null cost_usd with NULL cost_source (counts in priced/requests only)
        RequestRecord(
            id="null-src",
            endpoint="/v1/messages",
            protocol="anthropic",
            provider="weird_host",
            resolved_model="w1",
            harness="claude_code",
            ts_epoch=base + 172_870,
            status="success",
            cost_usd=0.42,
            cost_source=None,
        ),
        # Non-null cost_source with NULL cost_usd (counts in by_source requests, cost_usd None)
        RequestRecord(
            id="null-cost",
            endpoint="/v1/messages",
            protocol="anthropic",
            provider="weird_host",
            resolved_model="w2",
            harness="claude_code",
            ts_epoch=base + 172_880,
            status="success",
            cost_usd=None,
            cost_source="litellm",
        ),
    ]
    for rec in rows:
        store.enqueue(rec)
    store.close()
    return RequestLogStore(path, max_rows=10_000)


def test_cost_breakdown_executes_exactly_one_requests_scan(
    tmp_path: Path, monkeypatch: Any
) -> None:
    store = _seed_edge_cases(tmp_path / "requests.db")
    try:
        statements: list[str] = []
        real_snapshot = store._read_snapshot

        class _TracingSnapshot:
            def __init__(self) -> None:
                self._cm = real_snapshot()

            def __enter__(self) -> sqlite3.Connection:
                conn = self._cm.__enter__()
                conn.set_trace_callback(statements.append)
                return conn

            def __exit__(self, *exc: Any) -> Any:
                return self._cm.__exit__(*exc)

        monkeypatch.setattr(store, "_read_snapshot", lambda: _TracingSnapshot())
        store.cost_breakdown(local="hide")
        request_selects = [
            stmt
            for stmt in statements
            if stmt.lstrip().upper().startswith("SELECT ")
            and "FROM REQUESTS" in stmt.upper()
        ]
        assert len(request_selects) == 1, request_selects
    finally:
        store.close()


def test_cost_breakdown_single_scan_matches_6scan_sha256(tmp_path: Path) -> None:
    store = _seed_edge_cases(tmp_path / "requests.db")
    base = 1_735_000_000.0
    try:
        cases: list[dict[str, Any]] = [
            {},
            {"local": "hide"},
            {"local": "all"},
            {"local": "only"},
            {"since": base + 50, "until": base + 172_815},
            {"since": base + 999_999},  # empty result
            {"limit": 2},
            {"harness": "claude_code"},
        ]
        for kwargs in cases:
            store._stats_cache.clear()
            ref = _reference_6scan(store, **kwargs)
            store._stats_cache.clear()
            got = store.cost_breakdown(**kwargs)
            assert got == ref, f"Mismatch for {kwargs}: {got!r} != {ref!r}"
            assert _sha256(got) == _sha256(ref), f"SHA-256 mismatch for {kwargs}"
    finally:
        store.close()
