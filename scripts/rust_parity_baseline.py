"""Offline golden wire-parity fixture exporter and baseline benchmark tool.

Generates deterministic JSON fixtures for the core HTTP/SSE surfaces targeted by
the progressive Rust migration (`/v1/messages`, `/v1/chat/completions`,
`/v1/responses`, `/v1/messages/count_tokens`, Anthropic <-> OpenAI translation,
and SSE stream frames) along with offline startup and JSON parse timings.
"""

import argparse
import asyncio
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

from my_claude_code.core.anthropic.conversion import (
    AnthropicToOpenAIConverter,
    ReasoningReplayMode,
)
from my_claude_code.core.anthropic.models import (
    MessagesRequest,
    MessagesResponse,
    TokenCountRequest,
    TokenCountResponse,
)
from my_claude_code.core.anthropic.tokens import get_token_count
from my_claude_code.core.openai_chat_completions.adapter import (
    OpenAIChatCompletionsAdapter,
)
from my_claude_code.core.openai_chat_completions.models import (
    OpenAIChatCompletionRequest,
)
from my_claude_code.core.openai_responses.adapter import (
    OpenAIResponsesAdapter,
)
from my_claude_code.core.openai_responses.models import (
    OpenAIResponsesRequest,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
GOLDEN_SCHEMA_VERSION = 1
_FIXED_UNIX_TIMESTAMP = 1_700_000_000
_FIXED_COMPLETION_ID = "chatcmpl_baseline_000000000000000000000001"


@contextmanager
def _deterministic_wire_ids() -> Iterator[None]:
    """Freeze timestamps and UUIDs inside adapter helpers for repeatable exports."""
    counter = 0

    def _next_uuid() -> uuid.UUID:
        nonlocal counter
        counter += 1
        return uuid.UUID(int=counter)

    with (
        patch("time.time", return_value=float(_FIXED_UNIX_TIMESTAMP)),
        patch("uuid.uuid4", side_effect=_next_uuid),
    ):
        yield


def _sample_anthropic_request_payload() -> dict[str, Any]:
    return {
        "model": "claude-sonnet-4-5",
        "max_tokens": 1024,
        "system": [
            {
                "type": "text",
                "text": "You are a precise coding assistant.",
                "cache_control": {"type": "ephemeral"},
            }
        ],
        "messages": [
            {
                "role": "user",
                "content": "Read README.md and summarize the architecture.",
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "I should inspect README.md before summarizing.",
                        "signature": "sig_baseline_001",
                    },
                    {
                        "type": "tool_use",
                        "id": "toolu_baseline_001",
                        "name": "read_file",
                        "input": {"path": "README.md"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_baseline_001",
                        "content": "My Claude Code proxy architecture.",
                    }
                ],
            },
        ],
        "tools": [
            {
                "name": "read_file",
                "description": "Read a workspace file by relative path.",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            }
        ],
        "temperature": 0.2,
        "stream": False,
    }


def _sample_anthropic_message_response() -> dict[str, Any]:
    return {
        "id": "msg_baseline_001",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5",
        "content": [
            {
                "type": "thinking",
                "thinking": "The README explains the proxy and admin surface.",
                "signature": "sig_baseline_002",
            },
            {
                "type": "text",
                "text": "My Claude Code routes coding agents across providers.",
            },
            {
                "type": "tool_use",
                "id": "toolu_baseline_002",
                "name": "read_file",
                "input": {"path": "ARCHITECTURE.md"},
            },
        ],
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": {
            "input_tokens": 120,
            "output_tokens": 42,
            "cache_creation_input_tokens": 10,
            "cache_read_input_tokens": 30,
        },
    }


def _sample_openai_chat_request_payload() -> dict[str, Any]:
    return {
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Check status of README.md."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_baseline_001",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"path":"README.md"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_baseline_001",
                "content": "OK",
            },
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a workspace file.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            }
        ],
        "max_completion_tokens": 512,
        "temperature": 0.1,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def _sample_openai_responses_request_payload() -> dict[str, Any]:
    return {
        "model": "o3-mini",
        "instructions": "Respond with structured engineering notes.",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Inspect rust/Cargo.toml."}],
            }
        ],
        "tools": [
            {
                "type": "function",
                "name": "read_file",
                "description": "Read a file.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            }
        ],
        "reasoning": {"effort": "medium", "summary": "auto"},
        "max_output_tokens": 1024,
        "stream": True,
    }


def _sample_anthropic_sse_events() -> list[dict[str, Any]]:
    return [
        {
            "type": "message_start",
            "message": {
                "id": "msg_sse_baseline_001",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 64, "output_tokens": 0},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Hello from "},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "MCC."},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "tool_use",
                "id": "toolu_sse_001",
                "name": "read_file",
                "input": {},
            },
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {
                "type": "input_json_delta",
                "partial_json": '{"path":"README.md"}',
            },
        },
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 25},
        },
        {"type": "message_stop"},
    ]


def _format_anthropic_sse_frames(events: Sequence[dict[str, Any]]) -> list[str]:
    frames: list[str] = []
    for event in events:
        event_name = str(event["type"])
        payload = json.dumps(event, separators=(",", ":"), sort_keys=True)
        frames.append(f"event: {event_name}\ndata: {payload}\n\n")
    return frames


async def _iter_dict_events(
    events: Sequence[dict[str, Any]],
) -> AsyncIterator[dict[str, Any]]:
    for event in events:
        yield event


async def _collect_sse_frames(
    chat_request: OpenAIChatCompletionRequest,
    responses_request: OpenAIResponsesRequest,
    events: Sequence[dict[str, Any]],
) -> tuple[list[str], list[str]]:
    chat_adapter = OpenAIChatCompletionsAdapter()
    responses_adapter = OpenAIResponsesAdapter()

    chat_frames = [
        frame
        async for frame in chat_adapter.iter_sse_from_anthropic(
            _iter_dict_events(events),
            chat_request,
            completion_id=_FIXED_COMPLETION_ID,
        )
    ]

    responses_frames = [
        frame
        async for frame in responses_adapter.iter_sse_from_anthropic(
            _iter_dict_events(events),
            responses_request,
        )
    ]

    return chat_frames, responses_frames


def build_golden_wire_fixtures() -> dict[str, Any]:
    """Build deterministic offline wire-parity fixtures across core surfaces."""
    with _deterministic_wire_ids():
        anthropic_raw = _sample_anthropic_request_payload()
        anthropic_req = MessagesRequest.model_validate(anthropic_raw)
        anthropic_dump = anthropic_req.model_dump(mode="json", exclude_none=True)
        anthropic_resp = MessagesResponse.model_validate(
            _sample_anthropic_message_response()
        ).model_dump(mode="json")

        anthropic_to_openai_messages = AnthropicToOpenAIConverter.convert_messages(
            anthropic_req.messages,
            reasoning_replay=ReasoningReplayMode.REASONING_CONTENT,
        )

        chat_raw = _sample_openai_chat_request_payload()
        chat_req = OpenAIChatCompletionRequest.model_validate(chat_raw)
        chat_adapter = OpenAIChatCompletionsAdapter()
        chat_to_anthropic = chat_adapter.to_anthropic_payload(
            chat_req, allow_web_search=False
        )
        chat_completion_from_anthropic = chat_adapter.completion_from_anthropic_message(
            anthropic_resp,
            chat_req,
            completion_id=_FIXED_COMPLETION_ID,
        )

        responses_raw = _sample_openai_responses_request_payload()
        responses_req = OpenAIResponsesRequest.model_validate(responses_raw)
        responses_adapter = OpenAIResponsesAdapter()
        responses_to_anthropic = responses_adapter.to_anthropic_payload(
            responses_req, allow_web_search=False, allow_image_generation=False
        )

        count_req = TokenCountRequest.model_validate(
            {
                "model": anthropic_req.model,
                "messages": anthropic_raw["messages"],
                "system": anthropic_raw["system"],
                "tools": anthropic_raw["tools"],
            }
        )
        token_count = get_token_count(
            count_req.messages,
            system=count_req.system,
            tools=count_req.tools,
        )
        count_resp = TokenCountResponse(input_tokens=token_count).model_dump(
            mode="json"
        )

        sse_events = _sample_anthropic_sse_events()
        anthropic_sse_frames = _format_anthropic_sse_frames(sse_events)
        chat_sse_frames, responses_sse_frames = asyncio.run(
            _collect_sse_frames(chat_req, responses_req, sse_events)
        )

    return {
        "schema_version": GOLDEN_SCHEMA_VERSION,
        "endpoints": {
            "/v1/messages": {
                "request": anthropic_raw,
                "normalized_request": anthropic_dump,
                "response": anthropic_resp,
            },
            "/v1/chat/completions": {
                "request": chat_raw,
                "response": chat_completion_from_anthropic,
            },
            "/v1/responses": {
                "request": responses_raw,
                "anthropic_translation": responses_to_anthropic,
            },
            "/v1/messages/count_tokens": {
                "request": count_req.model_dump(mode="json", exclude_none=True),
                "response": count_resp,
            },
        },
        "translations": {
            "anthropic_to_openai_messages": anthropic_to_openai_messages,
            "openai_chat_to_anthropic": chat_to_anthropic,
            "openai_responses_to_anthropic": responses_to_anthropic,
            "anthropic_message_to_openai_chat": chat_completion_from_anthropic,
        },
        "sse_frames": {
            "anthropic_raw_events": sse_events,
            "anthropic_sse_frames": anthropic_sse_frames,
            "openai_chat_sse_frames": chat_sse_frames,
            "openai_responses_sse_frames": responses_sse_frames,
        },
    }


def run_benchmarks(
    *,
    startup_samples: int = 3,
    json_iterations: int = 500,
) -> dict[str, Any]:
    """Measure offline cold CLI startup latency and JSON parse/dump throughput."""
    if startup_samples < 1:
        raise ValueError("startup_samples must be >= 1")
    if json_iterations < 1:
        raise ValueError("json_iterations must be >= 1")

    cold_startup_ms: list[float] = []
    with tempfile.TemporaryDirectory(prefix="mcc-parity-bench-") as tmp_dir:
        env = dict(os.environ)
        env["MCC_CONFIG_DIR"] = tmp_dir
        env["PYTHONPATH"] = str(_SRC_ROOT)
        command = [
            sys.executable,
            "-c",
            "from my_claude_code.cli.entrypoints import help_command; help_command()",
        ]
        for _ in range(startup_samples):
            start = time.perf_counter()
            completed = subprocess.run(
                command,
                capture_output=True,
                check=False,
                text=True,
                env=env,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            if completed.returncode != 0:
                raise RuntimeError(
                    f"Cold CLI benchmark failed ({completed.returncode}): {completed.stderr}"
                )
            cold_startup_ms.append(round(elapsed_ms, 3))

    payload_text = json.dumps(_sample_anthropic_request_payload())
    json_start = time.perf_counter()
    for _ in range(json_iterations):
        parsed = json.loads(payload_text)
        json.dumps(parsed)
    json_total_ms = (time.perf_counter() - json_start) * 1000.0

    return {
        "schema_version": GOLDEN_SCHEMA_VERSION,
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "cold_cli_startup": {
            "command": "my_claude_code.cli.entrypoints:help_command",
            "samples": startup_samples,
            "samples_ms": cold_startup_ms,
            "min_ms": min(cold_startup_ms),
            "median_ms": round(statistics.median(cold_startup_ms), 3),
            "mean_ms": round(statistics.mean(cold_startup_ms), 3),
            "max_ms": max(cold_startup_ms),
        },
        "json_roundtrip": {
            "iterations": json_iterations,
            "payload_bytes": len(payload_text.encode("utf-8")),
            "total_ms": round(json_total_ms, 3),
            "per_op_us": round((json_total_ms * 1000.0) / json_iterations, 3),
        },
    }


def _write_json(path: Path, payload: Any) -> str:
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialized, encoding="utf-8", newline="\n")
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def export_parity_baseline(
    output_dir: Path,
    *,
    include_benchmarks: bool = True,
    startup_samples: int = 3,
    json_iterations: int = 500,
) -> dict[str, Path]:
    """Export golden wire fixtures and optional benchmarks into ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fixtures_dir = output_dir / "fixtures"
    fixtures = build_golden_wire_fixtures()

    written: dict[str, Path] = {}
    checksums: dict[str, str] = {}

    bundle_path = output_dir / "golden_wire_fixtures.json"
    checksums["golden_wire_fixtures.json"] = _write_json(bundle_path, fixtures)
    written["bundle"] = bundle_path

    per_surface: dict[str, Any] = {
        "messages.json": fixtures["endpoints"]["/v1/messages"],
        "chat_completions.json": fixtures["endpoints"]["/v1/chat/completions"],
        "responses.json": fixtures["endpoints"]["/v1/responses"],
        "count_tokens.json": fixtures["endpoints"]["/v1/messages/count_tokens"],
        "translations.json": fixtures["translations"],
        "sse_frames.json": fixtures["sse_frames"],
    }
    for filename, data in per_surface.items():
        file_path = fixtures_dir / filename
        checksums[f"fixtures/{filename}"] = _write_json(file_path, data)
        written[filename] = file_path

    if include_benchmarks:
        benchmarks = run_benchmarks(
            startup_samples=startup_samples,
            json_iterations=json_iterations,
        )
        bench_path = output_dir / "benchmarks.json"
        _write_json(bench_path, benchmarks)
        written["benchmarks"] = bench_path

    manifest_path = output_dir / "manifest.json"
    _write_json(
        manifest_path,
        {
            "schema_version": GOLDEN_SCHEMA_VERSION,
            "include_benchmarks": include_benchmarks,
            "fixture_sha256": checksums,
        },
    )
    written["manifest"] = manifest_path
    return written


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export deterministic golden wire-parity fixtures and baseline benchmarks."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for exported fixtures and benchmark JSON files.",
    )
    parser.add_argument(
        "--skip-benchmarks",
        action="store_true",
        help="Export deterministic golden wire fixtures only without running timing benchmarks.",
    )
    parser.add_argument(
        "--startup-samples",
        type=int,
        default=3,
        help="Number of cold CLI startup samples to measure (default: 3).",
    )
    parser.add_argument(
        "--json-iterations",
        type=int,
        default=500,
        help="Number of JSON parse/serialize iterations for the benchmark (default: 500).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    written = export_parity_baseline(
        args.output_dir.resolve(),
        include_benchmarks=not args.skip_benchmarks,
        startup_samples=args.startup_samples,
        json_iterations=args.json_iterations,
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir.resolve()),
                "files": {name: str(path) for name, path in sorted(written.items())},
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
