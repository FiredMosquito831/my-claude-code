"""Tests for PR-IO-2 adaptive 2-tier refresh, LATENCY_DEFAULT_ENTRY & histogram UI."""

import json
import subprocess
from pathlib import Path

import pytest

from my_claude_code.application import derived_payloads

ADMIN_JS = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "my_claude_code"
    / "api"
    / "admin_static"
    / "admin.js"
)


def test_latency_default_entry_shares_max_age_when_unbacked() -> None:
    routes = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "my_claude_code"
        / "api"
        / "admin_routes.py"
    ).read_text(encoding="utf-8")
    assert derived_payloads.REQUESTS_ROLLUP_MAX_AGE_SECONDS == 60.0
    assert derived_payloads.ANALYTICS_MAX_AGE_SECONDS == 900.0
    assert "REQUESTS_ROLLUP_MAX_AGE_SECONDS" in routes
    assert "if latency_rollup_backed" in routes
    assert "else ANALYTICS_MAX_AGE_SECONDS" in routes
    assert "LATENCY_ALL_TIME_ENTRY else 0.0" not in routes


def test_admin_js_adaptive_two_tier_refresh_and_histogram_tooltip() -> None:
    source = ADMIN_JS.read_text(encoding="utf-8")
    for name in (
        "const REQUESTS_ROLLUP_MAX_AGE_MS = 60000;",
        "const REQUESTS_TOTALS_MAX_AGE_MS = 900000;",
        "function requestHasRawFilter(",
        "function requestAutoTotalsMaxAgeMs(",
        "function requestTotalsDue(",
        "function latencyPercentileCell(",
    ):
        assert name in source, name

    # Extract the three helper functions + latencyPercentileCell and execute in node.
    def _extract(marker: str) -> str:
        start = source.index(marker)
        brace = source.index("{", start)
        depth = 0
        for idx in range(brace, len(source)):
            ch = source[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return source[start : idx + 1]
        raise AssertionError(f"Unclosed block for {marker}")

    script = "\n".join(
        [
            "const REQUESTS_TOTALS_MAX_AGE_MS = 900000;",
            "const REQUESTS_ROLLUP_MAX_AGE_MS = 60000;",
            'const REQUESTS_ROLLUP_PANELS = ["cost", "latency", "ttft", "no_answer", "origin"];',
            'const NOT_MEASURED = "—";',
            "const formatChainDuration = (ms) => `${ms}ms`;",
            "const reqState = { rollupBacked: {}, totalsAt: 0, totalsSignature: 'sig' };",
            "const requestTotalsSignature = () => 'sig';",
            "const document = { createElement: () => ({ className: '', textContent: '', title: '' }) };",
            _extract("function requestHasRawFilter("),
            _extract("function requestAutoTotalsMaxAgeMs("),
            _extract("function requestTotalsDue("),
            _extract("function latencyPercentileCell("),
            """
const allBacked = { cost: true, latency: true, ttft: true, no_answer: true, origin: true };
reqState.rollupBacked = allBacked;
const now = Date.now();
reqState.totalsAt = now - 61000;
const out = {
  class1_age: requestAutoTotalsMaxAgeMs(new URLSearchParams("")),
  class1_due_at_61s: requestTotalsDue(new URLSearchParams("")),
  class2_q_age: requestAutoTotalsMaxAgeMs(new URLSearchParams("q=hello")),
  class2_q_due_at_61s: requestTotalsDue(new URLSearchParams("q=hello")),
  class2_exit_age: requestAutoTotalsMaxAgeMs(new URLSearchParams("exit=error")),
  class2_session_age: requestAutoTotalsMaxAgeMs(new URLSearchParams("session=abc")),
  class2_folder_age: requestAutoTotalsMaxAgeMs(new URLSearchParams("folder=demo")),
  hist_cell: latencyPercentileCell({ p50_ttft_ms: 250, p95_ttft_ms: 900, ttft_measured: 10, attempts: 10, p50_source: "histogram" }),
  exact_cell: latencyPercentileCell({ p50_ttft_ms: 250, p95_ttft_ms: 900, ttft_measured: 10, attempts: 10, p50_source: "exact" }),
};
reqState.rollupBacked = { ...allBacked, origin: false };
out.prebackfill_age = requestAutoTotalsMaxAgeMs(new URLSearchParams(""));
out.prebackfill_due_at_61s = requestTotalsDue(new URLSearchParams(""));
console.log(JSON.stringify(out));
""",
        ]
    )
    try:
        proc = subprocess.run(
            ["node", "-e", script],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
    except FileNotFoundError:
        pytest.skip("node not installed")
    data = json.loads(proc.stdout)
    # Class 1: all rollup-backed, no raw filter -> 60 s cadence.
    assert data["class1_age"] == 60000
    assert data["class1_due_at_61s"] is True
    # Class 2: raw filters -> 900 s (never auto-refreshed on 15s/60s pulse!).
    assert data["class2_q_age"] == 900000
    assert data["class2_q_due_at_61s"] is False
    assert data["class2_exit_age"] == 900000
    assert data["class2_session_age"] == 900000
    assert data["class2_folder_age"] == 900000
    # Class 2: pre-backfill / partial rollup -> 900 s.
    assert data["prebackfill_age"] == 900000
    assert data["prebackfill_due_at_61s"] is False
    # Honest histogram tooltip & ~ prefix.
    assert data["hist_cell"]["textContent"] == "~250ms"
    assert "histogram" in data["hist_cell"]["title"].lower()
    assert data["exact_cell"]["textContent"] == "250ms"
    assert "histogram" not in data["exact_cell"]["title"].lower()
