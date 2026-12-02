"""Offline tests for the golden wire-parity fixture and benchmark exporter."""

import json
import subprocess
import sys
from pathlib import Path

from scripts.rust_parity_baseline import (
    GOLDEN_SCHEMA_VERSION,
    build_golden_wire_fixtures,
    export_parity_baseline,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_build_golden_wire_fixtures_is_deterministic_and_complete() -> None:
    first = build_golden_wire_fixtures()
    second = build_golden_wire_fixtures()

    assert first == second
    assert first["schema_version"] == GOLDEN_SCHEMA_VERSION

    endpoints = first["endpoints"]
    assert set(endpoints) == {
        "/v1/messages",
        "/v1/chat/completions",
        "/v1/responses",
        "/v1/messages/count_tokens",
    }
    assert endpoints["/v1/messages/count_tokens"]["response"]["input_tokens"] > 0
    assert (
        endpoints["/v1/chat/completions"]["response"]["choices"][0]["message"]["role"]
        == "assistant"
    )

    translations = first["translations"]
    assert len(translations["anthropic_to_openai_messages"]) >= 3
    assert translations["openai_chat_to_anthropic"]["model"] == "gpt-4o"
    assert translations["openai_responses_to_anthropic"]["model"] == "o3-mini"

    sse_frames = first["sse_frames"]
    assert len(sse_frames["anthropic_sse_frames"]) == len(
        sse_frames["anthropic_raw_events"]
    )
    assert any(
        frame.startswith("data: ") and "[DONE]" in frame
        for frame in sse_frames["openai_chat_sse_frames"]
    )
    assert any(
        "response.completed" in frame
        for frame in sse_frames["openai_responses_sse_frames"]
    )


def test_export_parity_baseline_writes_manifest_and_benchmarks(tmp_path: Path) -> None:
    out_dir = tmp_path / "baseline"
    written = export_parity_baseline(
        out_dir,
        include_benchmarks=True,
        startup_samples=1,
        json_iterations=25,
    )

    assert written["bundle"].is_file()
    assert written["manifest"].is_file()
    assert written["benchmarks"].is_file()

    manifest = json.loads(written["manifest"].read_text(encoding="utf-8"))
    assert manifest["schema_version"] == GOLDEN_SCHEMA_VERSION
    assert manifest["include_benchmarks"] is True
    assert "golden_wire_fixtures.json" in manifest["fixture_sha256"]
    assert "fixtures/sse_frames.json" in manifest["fixture_sha256"]

    benchmarks = json.loads(written["benchmarks"].read_text(encoding="utf-8"))
    assert benchmarks["cold_cli_startup"]["samples"] == 1
    assert benchmarks["cold_cli_startup"]["min_ms"] > 0
    assert benchmarks["json_roundtrip"]["iterations"] == 25
    assert benchmarks["json_roundtrip"]["per_op_us"] > 0


def test_rust_parity_baseline_cli_invocation_is_offline(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli-export"
    completed = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "rust_parity_baseline.py"),
            "--output-dir",
            str(out_dir),
            "--skip-benchmarks",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        check=False,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout
    summary = json.loads(completed.stdout)
    assert Path(summary["files"]["bundle"]).is_file()
    assert not (out_dir / "benchmarks.json").exists()
