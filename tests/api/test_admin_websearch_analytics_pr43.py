"""PR 43 Web Search Analytics Parity API & store tests (v8.78.0)."""

import csv
import io
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from my_claude_code.api.admin_websearch_routes import get_websearch_log_store
from my_claude_code.websearch.analytics import WebSearchLogStore
from my_claude_code.websearch.registry import SearchOutcome, SearchRouteOutcome
from tests.api.support import create_test_app

_BASE_TS = datetime(2026, 11, 20, 10, 0, tzinfo=UTC).timestamp()


@pytest.fixture
def log_store(tmp_path: Path):
    store = WebSearchLogStore(tmp_path / "logs" / "websearch.db", max_rows=250)
    yield store
    store.close()


@pytest.fixture
def client(
    log_store: WebSearchLogStore, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    app = create_test_app()
    app.dependency_overrides[get_websearch_log_store] = lambda: log_store
    yield TestClient(app, client=("127.0.0.1", 50000))
    app.dependency_overrides.clear()


def _seed_rich(store: WebSearchLogStore) -> None:
    durations = [10.0, 20.0, 30.0, 40.0, 50.0, 100.0]
    for idx, dur in enumerate(durations):
        is_empty = idx == 4
        is_error = idx == 5
        store.record(
            SearchOutcome(
                ts_epoch=_BASE_TS + idx * 60,
                ts_iso=datetime.fromtimestamp(_BASE_TS + idx * 60, tz=UTC).isoformat(),
                provider="exa" if idx % 2 == 0 else "tavily",
                key_index=0,
                key_label="exak…1111" if idx % 2 == 0 else "tvly…2222",
                query="python async" if idx < 3 else f"other query {idx}",
                results_count=0 if (is_empty or is_error) else 2,
                duration_ms=dur,
                status="error" if is_error else "success",
                error_kind="rate_limit" if is_error else None,
                error_message="429 too many" if is_error else None,
                cost_usd=0.002 if not is_error else None,
                route_id=f"r-{idx}",
                attempt_number=1,
                output_payload=(
                    {
                        "results": [
                            {"url": "https://docs.python.org/3/library/asyncio.html"},
                            {"url": "https://github.com/python/cpython"},
                        ]
                    }
                    if not (is_empty or is_error)
                    else None
                ),
                tool_kind="web_search",
                door="anthropic_stream" if idx < 3 else "rest",
                http_status=429 if is_error else 200,
                empty_results=is_empty,
            )
        )
        store.record_route(
            SearchRouteOutcome(
                route_id=f"r-{idx}",
                ts_epoch=_BASE_TS + idx * 60,
                ts_iso=datetime.fromtimestamp(_BASE_TS + idx * 60, tz=UTC).isoformat(),
                query="python async" if idx < 3 else f"other query {idx}",
                primary_provider="exa" if idx % 2 == 0 else "tavily",
                terminal_provider="exa" if idx % 2 == 0 else "tavily",
                provider_path=("exa",) if idx % 2 == 0 else ("tavily",),
                attempt_count=1,
                fallback_used=False,
                duration_ms=dur,
                status="error" if is_error else "success",
                results_count=0 if (is_empty or is_error) else 2,
                cost_usd=0.002 if not is_error else None,
                error_kind="rate_limit" if is_error else None,
                error_message="429 too many" if is_error else None,
                door="anthropic_stream" if idx < 3 else "rest",
            )
        )
    # Add a web_fetch row and a search_docs row
    store.record(
        SearchOutcome(
            ts_epoch=_BASE_TS + 600,
            ts_iso=datetime.fromtimestamp(_BASE_TS + 600, tz=UTC).isoformat(),
            provider="web_fetch",
            key_index=0,
            key_label="",
            query="https://docs.python.org/3/whatsnew/3.14.html",
            results_count=1,
            duration_ms=80.0,
            status="success",
            error_kind=None,
            error_message=None,
            cost_usd=None,
            tool_kind="web_fetch",
            door="tool_loop",
            http_status=200,
        )
    )
    store.record(
        SearchOutcome(
            ts_epoch=_BASE_TS + 660,
            ts_iso=datetime.fromtimestamp(_BASE_TS + 660, tz=UTC).isoformat(),
            provider="context7",
            key_index=0,
            key_label="c7…0001",
            query="fastapi docs",
            results_count=3,
            duration_ms=15.0,
            status="success",
            error_kind=None,
            error_message=None,
            cost_usd=None,
            tool_kind="search_docs",
            door="mcp",
            http_status=200,
            output_payload={"results": [{"url": "https://fastapi.tiangolo.com/"}]},
        )
    )
    store.flush()


class TestPr43AnalyticsParity:
    def test_percentiles_breakdowns_domains_queries_and_lifetime(
        self, client: TestClient, log_store: WebSearchLogStore
    ) -> None:
        _seed_rich(log_store)

        stats = client.get(
            "/admin/api/websearch/stats", params={"period": "daily", "tool_kind": "all"}
        ).json()

        totals = stats["totals"]
        # 6 web_search + 1 web_fetch + 1 search_docs = 8
        assert totals["requests"] == 8
        assert totals["succeeded"] == 6
        assert totals["empty_results"] == 1
        assert totals["errors"] == 1
        assert totals["web_search_count"] == 6
        assert totals["web_fetch_count"] == 1
        assert totals["search_docs_count"] == 1
        # sorted durations: [10, 15, 20, 30, 40, 50, 80, 100]
        # p50 = rank ceil(0.5*8)=4 -> 30.0; p95 = rank ceil(0.95*8)=8 -> 100.0
        assert totals["p50_latency_ms"] == 30.0
        assert totals["p95_latency_ms"] == 100.0
        assert totals["max_latency_ms"] == 100.0

        assert stats["retention_max_rows"] == 250
        assert stats["log_bodies_enabled"] is True
        assert stats["routes_applicable"] is True
        assert stats["routes_note"] is None

        # by_door & by_tool_kind & by_error_kind & by_http_status
        doors = {row["door"]: row for row in stats["by_door"]}
        assert doors["anthropic_stream"]["requests"] == 3
        assert doors["tool_loop"]["requests"] == 1
        tools = {row["tool_kind"]: row for row in stats["by_tool_kind"]}
        assert tools["web_search"]["requests"] == 6
        assert tools["web_fetch"]["requests"] == 1
        assert tools["search_docs"]["requests"] == 1
        assert stats["by_error_kind"][0]["error_kind"] == "rate_limit"
        assert stats["by_error_kind"][0]["count"] == 1
        statuses = {row["http_status"]: row["count"] for row in stats["by_http_status"]}
        assert statuses == {200: 7, 429: 1}

        # top_domains always shows hostnames without paths or query strings
        domains = {row["domain"]: row for row in stats["top_domains"]}
        assert "docs.python.org" in domains
        assert domains["docs.python.org"]["count"] == 5
        assert "github.com" in domains
        assert "fastapi.tiangolo.com" in domains

        # top_queries populated when capture is enabled
        assert stats["top_queries"][0]["query"] == "python async"
        assert stats["top_queries"][0]["count"] == 3

        # lifetime ignores time-window filters
        narrowed = client.get(
            "/admin/api/websearch/stats",
            params={
                "period": "daily",
                "since": str(int(_BASE_TS + 500)),
                "until": str(int(_BASE_TS + 700)),
            },
        ).json()
        assert (
            narrowed["totals"]["requests"] == 1
        )  # only search_docs (default hides web_fetch)
        assert narrowed["lifetime"]["requests"] == 8
        assert narrowed["lifetime"]["web_fetch_count"] == 1

    def test_web_fetch_filter_keeps_attempt_stats_and_sets_routes_note(
        self, client: TestClient, log_store: WebSearchLogStore
    ) -> None:
        _seed_rich(log_store)

        fetch_stats = client.get(
            "/admin/api/websearch/stats",
            params={"period": "daily", "tool_kind": "web_fetch"},
        ).json()
        assert fetch_stats["totals"]["requests"] == 1
        assert fetch_stats["totals"]["web_fetch_count"] == 1
        assert fetch_stats["totals"]["p50_latency_ms"] == 80.0
        assert fetch_stats["routes_applicable"] is False
        assert "web_fetch" in fetch_stats["routes_note"]
        assert fetch_stats["routes"]["applicable"] is False
        assert fetch_stats["routes"]["totals"]["searches"] == 0
        assert fetch_stats["top_domains"][0]["domain"] == "docs.python.org"

        fetch_routes = client.get(
            "/admin/api/websearch/routes", params={"tool_kind": "web_fetch"}
        ).json()
        assert fetch_routes["total"] == 0
        assert fetch_routes["routes_applicable"] is False
        assert "web_fetch" in fetch_routes["routes_note"]

    def test_top_queries_and_export_redacted_when_log_bodies_disabled(
        self,
        client: TestClient,
        log_store: WebSearchLogStore,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _seed_rich(log_store)
        monkeypatch.setenv("WEBSEARCH_LOG_BODIES", "false")

        stats = client.get("/admin/api/websearch/stats").json()
        assert stats["log_bodies_enabled"] is False
        assert stats["top_queries"] == []
        # top_domains still works (hostnames only, zero query/body leakage)
        assert stats["top_domains"]

        # Export must also redact query/input/output when disabled
        exported = client.get(
            "/admin/api/websearch/export",
            params={"format": "json", "fields": "provider,query,input,output"},
        ).json()
        assert exported
        assert all(row["query"] == "" for row in exported)
        assert all(row["input"] is None for row in exported)
        assert all(row["output"] is None for row in exported)

    def test_websearch_export_csv_and_epoch_since_until_bounds(
        self, client: TestClient, log_store: WebSearchLogStore
    ) -> None:
        _seed_rich(log_store)

        since_epoch = str(int(_BASE_TS + 100))
        until_epoch = str(int(_BASE_TS + 200))
        stats = client.get(
            "/admin/api/websearch/stats",
            params={"since": since_epoch, "until": until_epoch},
        ).json()
        assert stats["totals"]["requests"] == 2

        reqs = client.get(
            "/admin/api/websearch/requests",
            params={"since": since_epoch, "until": until_epoch},
        ).json()
        assert reqs["total"] == 2

        routes = client.get(
            "/admin/api/websearch/routes",
            params={"since": since_epoch, "until": until_epoch},
        ).json()
        assert routes["total"] == 2

        csv_resp = client.get(
            "/admin/api/websearch/export",
            params={
                "format": "csv",
                "since": since_epoch,
                "until": until_epoch,
                "fields": "provider,door,tool_kind,duration_ms",
            },
        )
        assert csv_resp.status_code == 200
        rows = list(csv.reader(io.StringIO(csv_resp.content.decode("utf-8-sig"))))
        assert len(rows) == 3  # header + 2 rows
        assert "Door" in rows[0]

        bad = client.get("/admin/api/websearch/stats", params={"since": "nan"})
        assert bad.status_code == 400
