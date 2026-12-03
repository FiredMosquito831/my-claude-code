"""Cross-language differential & golden replay parity tests for PR R3 (`mcc-wire` & `mcc-route`)."""

import asyncio
import base64
import json
import os
import subprocess
from collections.abc import AsyncIterator
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from my_claude_code.core.anthropic.image_tokens import ImageTokenFamily
from my_claude_code.core.anthropic.models import MessagesRequest
from my_claude_code.core.anthropic.sse_aggregation import (
    aggregate_anthropic_sse_to_message,
)
from my_claude_code.core.anthropic.tokens import count_text_tokens, get_token_count
from my_claude_code.core.failures import FailureKind
from my_claude_code.providers.failure_policy import classify_provider_failure
from my_claude_code.providers.recovery.facts import (
    ALLOWED_FACT_KINDS,
    INFERRED_FACT_TTL_SECONDS,
    STATED_FACT_TTL_SECONDS,
    WITHHELD_FACT_TTL_SECONDS,
)
from scripts.rust_parity_baseline import build_golden_wire_fixtures

_REPO_ROOT = Path(__file__).resolve().parents[2]
_RUST_DIR = _REPO_ROOT / "rust"


def _resolve_mcc_cli_bin() -> Path:
    configured = os.environ.get("MCC_RUST_CLI_BIN", "").strip()
    if configured and Path(configured).is_file():
        return Path(configured)
    exe_name = "mcc-cli.exe" if os.name == "nt" else "mcc-cli"
    for profile in ("release", "debug"):
        candidate = _RUST_DIR / "target" / profile / exe_name
        if candidate.is_file():
            return candidate
    pytest.skip(f"{exe_name} is not built (set MCC_RUST_CLI_BIN or build rust/)")


def _run_cli(args: list[str], stdin_text: str | None = None) -> dict[str, Any]:
    cli = _resolve_mcc_cli_bin()
    proc = subprocess.run(
        [str(cli), *args],
        input=stdin_text,
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(proc.stdout)


def _make_image_b64(fmt: str, width: int, height: int) -> str:
    buf = BytesIO()
    Image.new("RGB", (width, height), color=(12, 34, 56)).save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_png_b64(width: int, height: int) -> str:
    return _make_image_b64("PNG", width, height)


def _make_gif_b64(width: int, height: int) -> str:
    return _make_image_b64("GIF", width, height)


def _make_webp_vp8x_b64(width: int, height: int) -> str:
    return _make_image_b64("WEBP", width, height)


async def _iter_frames(frames: list[str]) -> AsyncIterator[str]:
    for frame in frames:
        yield frame


def test_golden_wire_fixtures_parity_with_mcc_cli() -> None:
    fixtures = build_golden_wire_fixtures()

    # 1. Exact token count parity on golden /v1/messages/count_tokens fixture
    count_req = fixtures["endpoints"]["/v1/messages/count_tokens"]["request"]
    expected_tokens = fixtures["endpoints"]["/v1/messages/count_tokens"]["response"][
        "input_tokens"
    ]
    rust_count = _run_cli(["count-tokens", "--stdin"], stdin_text=json.dumps(count_req))
    assert rust_count["input_tokens"] == expected_tokens

    # 2. Anthropic -> OpenAI Chat request parity (with reasoning_replay=reasoning_content)
    anth_req = fixtures["endpoints"]["/v1/messages"]["request"]
    rust_chat_req = _run_cli(
        [
            "wire-translate",
            "--from",
            "anthropic",
            "--to",
            "openai_chat",
            "--kind",
            "request",
            "--reasoning-replay",
            "reasoning_content",
            "--stdin",
        ],
        stdin_text=json.dumps(anth_req),
    )
    py_chat_msgs = fixtures["translations"]["anthropic_to_openai_messages"]
    # Rust full request includes leading system message + trailing tool-turn close (" ")
    assert rust_chat_req["messages"][0]["role"] == "system"
    assert rust_chat_req["messages"][-1] == {"role": "user", "content": " "}
    core_msgs = rust_chat_req["messages"][1:-1]
    assert len(core_msgs) == len(py_chat_msgs)
    assert [m["role"] for m in core_msgs] == [m["role"] for m in py_chat_msgs]
    assert core_msgs[1]["reasoning_content"] == py_chat_msgs[1]["reasoning_content"]

    # 3. OpenAI Chat & Responses -> Anthropic request parity
    oai_chat_req = fixtures["endpoints"]["/v1/chat/completions"]["request"]
    rust_from_chat = _run_cli(
        [
            "wire-translate",
            "--from",
            "openai_chat",
            "--to",
            "anthropic",
            "--kind",
            "request",
            "--stdin",
        ],
        stdin_text=json.dumps(oai_chat_req),
    )
    assert (
        rust_from_chat["model"]
        == fixtures["translations"]["openai_chat_to_anthropic"]["model"]
    )
    assert len(rust_from_chat["messages"]) == len(
        fixtures["translations"]["openai_chat_to_anthropic"]["messages"]
    )

    oai_resp_req = fixtures["endpoints"]["/v1/responses"]["request"]
    rust_from_resp = _run_cli(
        [
            "wire-translate",
            "--from",
            "openai_responses",
            "--to",
            "anthropic",
            "--kind",
            "request",
            "--stdin",
        ],
        stdin_text=json.dumps(oai_resp_req),
    )
    assert (
        rust_from_resp["model"]
        == fixtures["translations"]["openai_responses_to_anthropic"]["model"]
    )

    # 4. SSE aggregation & translation parity against Python aggregator
    anth_sse_raw = "".join(fixtures["sse_frames"]["anthropic_sse_frames"])
    rust_sse_out = _run_cli(
        [
            "wire-translate",
            "--from",
            "anthropic",
            "--to",
            "anthropic",
            "--kind",
            "sse",
            "--stdin",
        ],
        stdin_text=anth_sse_raw,
    )
    py_agg, py_err = asyncio.run(
        aggregate_anthropic_sse_to_message(
            _iter_frames(fixtures["sse_frames"]["anthropic_sse_frames"])
        )
    )
    assert py_err is None
    assert rust_sse_out["message"]["id"] == py_agg["id"]
    assert rust_sse_out["message"]["stop_reason"] == py_agg["stop_reason"]
    assert rust_sse_out["message"]["usage"] == py_agg["usage"]

    oai_chat_sse_raw = "".join(fixtures["sse_frames"]["openai_chat_sse_frames"])
    rust_chat_sse = _run_cli(
        [
            "wire-translate",
            "--from",
            "openai_chat",
            "--to",
            "anthropic",
            "--kind",
            "sse",
            "--stdin",
        ],
        stdin_text=oai_chat_sse_raw,
    )
    assert rust_chat_sse["message"]["stop_reason"] == "end_turn"

    oai_resp_sse_raw = "".join(fixtures["sse_frames"]["openai_responses_sse_frames"])
    rust_resp_sse = _run_cli(
        [
            "wire-translate",
            "--from",
            "openai_responses",
            "--to",
            "anthropic",
            "--kind",
            "sse",
            "--stdin",
        ],
        stdin_text=oai_resp_sse_raw,
    )
    assert rust_resp_sse["message"]["stop_reason"] == "end_turn"

    # Rich OpenAI Chat SSE stream with reasoning, text, and tool_calls
    rich_chat_sse = (
        'data: {"id":"c_rich","model":"gpt-5","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"step 1"}}]}\n\n'
        'data: {"id":"c_rich","model":"gpt-5","choices":[{"index":0,"delta":{"content":"Hi"}}]}\n\n'
        'data: {"id":"c_rich","model":"gpt-5","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_9","type":"function","function":{"name":"read_file","arguments":"{\\"path\\":\\"a.txt\\"}"}}]}}]}\n\n'
        'data: {"id":"c_rich","model":"gpt-5","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":20,"completion_tokens":8}}\n\n'
        "data: [DONE]\n\n"
    )
    rich_out = _run_cli(
        [
            "wire-translate",
            "--from",
            "openai_chat",
            "--to",
            "anthropic",
            "--kind",
            "sse",
            "--stdin",
        ],
        stdin_text=rich_chat_sse,
    )
    assert rich_out["message"]["stop_reason"] == "tool_use"
    assert rich_out["message"]["content"][0]["thinking"] == "step 1"
    assert rich_out["message"]["content"][1]["text"] == "Hi"
    assert rich_out["message"]["content"][2]["input"] == {"path": "a.txt"}


def test_tokens_and_image_billing_differential_parity() -> None:
    samples = [
        "",
        "Hello, world!",
        "Special token text: <|endoftext|> and <|fim_prefix|>",
        "Unicode: café 日本語 🚀",
        "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
    ]
    for text in samples:
        rust_res = _run_cli(
            ["count-tokens", "--stdin"],
            stdin_text=json.dumps({"text": text}),
        )
        assert rust_res["text_tokens"] == count_text_tokens(text)

    images = [
        ("png_1000x1000", _make_png_b64(1000, 1000), "image/png"),
        ("png_3000x2000", _make_png_b64(3000, 2000), "image/png"),
        ("gif_320x240", _make_gif_b64(320, 240), "image/gif"),
        ("webp_1024x768", _make_webp_vp8x_b64(1024, 768), "image/webp"),
        ("unreadable_junk", "A" * 450_000, "image/png"),
    ]
    families = [
        ImageTokenFamily.ANTHROPIC,
        ImageTokenFamily.OPENAI_TILE,
        ImageTokenFamily.OPENAI_PATCH,
        ImageTokenFamily.GEMINI,
        ImageTokenFamily.DEEPSEEK,
        ImageTokenFamily.QWEN,
        ImageTokenFamily.PIXTRAL,
        ImageTokenFamily.UNKNOWN,
    ]
    for label, b64, media_type in images:
        for fam in families:
            req_dict: dict[str, Any] = {
                "model": "claude-sonnet-5",
                "max_tokens": 128,
                "system": f"Check {label}",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Inspect this image:"},
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": b64,
                                },
                            },
                        ],
                    }
                ],
                "tools": [
                    {
                        "name": "tag_image",
                        "description": "Attach tags",
                        "input_schema": {
                            "type": "object",
                            "properties": {"tags": {"type": "array"}},
                        },
                    }
                ],
            }
            parsed = MessagesRequest.model_validate(req_dict)
            py_total = get_token_count(
                parsed.messages,
                system=parsed.system,
                tools=parsed.tools,
                image_token_family=fam,
            )
            rust_out = _run_cli(
                ["count-tokens", "--stdin", "--family", fam.value],
                stdin_text=json.dumps({**req_dict, "image_family": fam.value}),
            )
            assert rust_out["input_tokens"] == py_total, (
                f"mismatch for {label} / {fam.value}"
            )

    # Multi-block system (+4 once for whole system, NOT +4 per block) + tool_result document & text mix
    multi_req: dict[str, Any] = {
        "model": "claude-sonnet-5",
        "max_tokens": 128,
        "system": [
            {"type": "text", "text": "System block one."},
            {"type": "text", "text": "System block two."},
            {"type": "text", "text": "System block three."},
        ],
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_doc_1",
                        "name": "read_pdf",
                        "input": {"path": "spec.pdf"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_doc_1",
                        "content": [
                            {"type": "text", "text": "Attached PDF summary"},
                            {
                                "type": "document",
                                "source": {
                                    "type": "base64",
                                    "media_type": "application/pdf",
                                    "data": "JVBERi0xLjQKJcOkw7zDtsOfCjIgMCBvYmoK",
                                },
                            },
                        ],
                    }
                ],
            },
        ],
    }
    parsed_multi = MessagesRequest.model_validate(multi_req)
    py_multi = get_token_count(
        parsed_multi.messages,
        system=parsed_multi.system,
        tools=parsed_multi.tools,
        image_token_family=ImageTokenFamily.ANTHROPIC,
    )
    rust_multi = _run_cli(
        ["count-tokens", "--stdin", "--family", "anthropic"],
        stdin_text=json.dumps({**multi_req, "image_family": "anthropic"}),
    )
    assert rust_multi["input_tokens"] == py_multi


def test_cross_protocol_and_gemini_wire_translation_parity() -> None:
    anth_req = {
        "model": "claude-sonnet-5",
        "max_tokens": 1024,
        "system": "Be concise.",
        "thinking": {"type": "enabled", "budget_tokens": 4096},
        "messages": [
            {"role": "user", "content": "Search repo for foo"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Checking grep"},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "grep",
                        "input": {"pattern": "foo"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": "src/main.rs:1: foo",
                    }
                ],
            },
        ],
        "tools": [
            {
                "name": "grep",
                "description": "Search pattern",
                "input_schema": {
                    "$schema": "http://json-schema.org/draft-07/schema#",
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {"pattern": {"type": "string"}},
                },
            }
        ],
    }

    gemini_req = _run_cli(
        [
            "wire-translate",
            "--from",
            "anthropic",
            "--to",
            "gemini",
            "--kind",
            "request",
            "--stdin",
        ],
        stdin_text=json.dumps(anth_req),
    )
    assert gemini_req["systemInstruction"]["parts"][0]["text"] == "Be concise."
    decls = gemini_req["tools"][0]["functionDeclarations"]
    assert decls[0]["name"] == "grep"
    assert "$schema" not in decls[0]["parameters"]
    assert "additionalProperties" not in decls[0]["parameters"]

    # Round-trip Gemini -> Anthropic request preserves tool pairing
    back_to_anth = _run_cli(
        [
            "wire-translate",
            "--from",
            "gemini",
            "--to",
            "anthropic",
            "--kind",
            "request",
            "--stdin",
        ],
        stdin_text=json.dumps(gemini_req),
    )
    assert back_to_anth["tools"][0]["name"] == "grep"
    assert back_to_anth["messages"][1]["content"][1]["type"] == "tool_use"
    assert back_to_anth["messages"][2]["content"][0]["type"] == "tool_result"

    # Gemini SSE -> Anthropic SSE aggregation parity
    gem_sse = (
        'data: {"responseId":"g1","modelVersion":"gemini-2.5-pro","candidates":[{"content":{"role":"model","parts":[{"thought":true,"text":"plan "}]}}]}\n\n'
        'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Done"},{"functionCall":{"name":"grep","args":{"pattern":"foo"}}}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":40,"cachedContentTokenCount":15,"candidatesTokenCount":10,"thoughtsTokenCount":5}}\n\n'
    )
    gem_translated = _run_cli(
        [
            "wire-translate",
            "--from",
            "gemini",
            "--to",
            "anthropic",
            "--kind",
            "sse",
            "--stdin",
        ],
        stdin_text=gem_sse,
    )
    msg = gem_translated["message"]
    assert msg["stop_reason"] == "tool_use"
    assert msg["usage"]["input_tokens"] == 25
    assert msg["usage"]["cache_read_input_tokens"] == 15
    assert msg["usage"]["output_tokens"] == 15
    assert msg["content"][0]["thinking"] == "plan "
    assert msg["content"][1]["text"] == "Done"
    assert msg["content"][2]["name"] == "grep"


def test_route_plan_reasoning_and_prompt_cache_parity(tmp_path: Path) -> None:
    snapshot = {
        "schema_version": 1,
        "generation_id": 42,
        "emitted_at_unix_ms": 1_700_000_000_000,
        "trigger": "test",
        "config_dir": str(tmp_path),
        "port": 8082,
        "server": {"host": "127.0.0.1", "port": 8082},
        "routes": {
            "default_model": "anthropic/claude-opus-5",
            "rails": {
                "default": ["anthropic/claude-opus-5", "openai/gpt-5"],
                "opus": [
                    "anthropic/claude-opus-5",
                    "open_router/anthropic/claude-sonnet-5",
                ],
            },
            "paused_rails": {
                "opus": ["anthropic/claude-opus-5"],
            },
            "model_fallbacks": {},
        },
        "providers": [
            {
                "provider_id": "anthropic",
                "enabled": True,
                "connected": True,
                "credentials": [{"slot_index": 0, "kind": "api_key"}],
            },
            {
                "provider_id": "open_router",
                "enabled": True,
                "connected": True,
                "credentials": [{"slot_index": 0, "kind": "api_key"}],
            },
            {
                "provider_id": "openai",
                "enabled": True,
                "connected": True,
                "credentials": [{"slot_index": 0, "kind": "api_key"}],
            },
        ],
    }
    snap_file = tmp_path / "snapshot.json"
    snap_file.write_text(json.dumps(snapshot), encoding="utf-8")

    # 1. `opus` skips paused primary `anthropic/claude-opus-5` -> picks `open_router/anthropic/claude-sonnet-5`
    # + adapts rejected `high` effort to `medium` + chooses 1h prompt cache for OpenRouter Claude
    opus_plan = _run_cli(
        [
            "route-plan",
            "--snapshot",
            str(snap_file),
            "--tier",
            "mcc/good",
            "--stdin",
        ],
        stdin_text=json.dumps(
            {
                "requested_max_tokens": 64000,
                "limits": {
                    "model_max": 32768,
                    "config_cap": 16384,
                    "learned_cap": 8192,
                    "default_max": 4096,
                },
                "reasoning_control": {
                    "enabled": True,
                    "effort": "high",
                    "budget_tokens": 12000,
                },
                "reasoning_dialect": "openai_chat",
                "rejected_efforts": ["high"],
                "tier_ttl": "15",
            }
        ),
    )
    assert opus_plan["plan"]["resolved_tier"] == "opus"
    assert opus_plan["plan"]["active_candidates"][0]["model_ref"] == (
        "open_router/anthropic/claude-sonnet-5"
    )
    assert opus_plan["max_output_tokens"] == 8192
    assert opus_plan["reasoning"]["effort"] == "medium"
    assert opus_plan["reasoning"]["budget_tokens"] == 8191
    assert opus_plan["prompt_cache"]["sent"]["wire"] == "1h"

    # 2. Unset `sonnet` falls back to `default` rail
    sonnet_plan = _run_cli(
        [
            "route-plan",
            "--snapshot",
            str(snap_file),
            "--tier",
            "claude-sonnet-5",
            "--stdin",
        ],
        stdin_text=json.dumps({"wire_protocol": "anthropic", "global_ttl": "5"}),
    )
    assert sonnet_plan["plan"]["inherited_default"] is True
    assert sonnet_plan["plan"]["resolved_tier"] == "default"
    assert sonnet_plan["prompt_cache"]["sent"]["wire"] == "5m"


def test_recovery_classifier_and_failure_policy_parity() -> None:
    cases: list[tuple[dict[str, Any], FailureKind, str, str | None, float | None]] = [
        (
            {
                "status_code": 400,
                "body": "max_output_tokens must be <= 16384",
            },
            FailureKind.MODEL_REJECTED,
            "clamp_max_tokens",
            "output_cap",
            STATED_FACT_TTL_SECONDS,
        ),
        (
            {
                "status_code": 400,
                "body": "Unsupported parameter: 'reasoning_effort'",
                "sent_reasoning_field": "reasoning_effort",
            },
            FailureKind.MODEL_REJECTED,
            "strip_reasoning_field",
            "reasoning_field_rejected",
            INFERRED_FACT_TTL_SECONDS,
        ),
        (
            {
                "status_code": 400,
                "body": "Unsupported parameter: 'response_format' json_schema",
                "sent_structured_output": True,
            },
            FailureKind.MODEL_REJECTED,
            "strip_structured_output",
            "structured_output_unsupported",
            INFERRED_FACT_TTL_SECONDS,
        ),
        (
            {
                "status_code": 400,
                "body": "tools exceeds maximum of 64 functions",
                "sent_tools_count": 128,
            },
            FailureKind.MODEL_REJECTED,
            "cap_tools_count",
            "responses_tools_max_count",
            STATED_FACT_TTL_SECONDS,
        ),
        (
            {
                "status_code": 400,
                "body": "invalid function.parameters: additionalProperties is unsupported",
                "sent_tools_count": 3,
            },
            FailureKind.MODEL_REJECTED,
            "sanitize_tool_schemas",
            "responses_tool_schema_keyword",
            STATED_FACT_TTL_SECONDS,
        ),
        (
            {
                "status_code": 400,
                "body": "This model is only supported in v1/responses",
                "surface": "chat_completions",
            },
            FailureKind.MODEL_REJECTED,
            "switch_surface",
            "preferred_surface_refused",
            INFERRED_FACT_TTL_SECONDS,
        ),
        (
            {
                "status_code": 400,
                "body": "The request body is malformed JSON.",
            },
            FailureKind.INVALID_REQUEST,
            "none",
            None,
            None,
        ),
        (
            {
                "status_code": 404,
                "body": "model_not_found: no such model",
            },
            FailureKind.UPSTREAM,
            "fail_withhold_model",
            "model_withheld",
            WITHHELD_FACT_TTL_SECONDS,
        ),
        (
            {
                "status_code": 402,
                "body": "Your credit balance is too low",
            },
            FailureKind.QUOTA,
            "rotate_credential",
            None,
            None,
        ),
        (
            {
                "status_code": 403,
                "body": "Country, region, or territory not supported",
            },
            FailureKind.AUTHENTICATION,
            "rotate_credential",
            None,
            None,
        ),
        (
            {
                "status_code": 429,
                "body": "Too many requests",
                "headers": [["Retry-After", "19"]],
            },
            FailureKind.RATE_LIMIT,
            "rotate_credential",
            None,
            None,
        ),
    ]

    def _noop_mark_rate_limited(_seconds: float) -> None:
        return None

    for ctx, expected_kind, expected_action, expected_fact, expected_ttl in cases:
        req = httpx.Request("POST", "https://example.invalid/v1/messages")
        hdrs = dict(ctx.get("headers", []))
        resp = httpx.Response(
            int(ctx["status_code"]),
            headers=hdrs,
            json={"error": {"message": str(ctx["body"])}},
            request=req,
        )
        py_exc = httpx.HTTPStatusError(
            str(ctx["body"]),
            request=req,
            response=resp,
        )
        py_failure = classify_provider_failure(
            py_exc,
            provider_name="test",
            read_timeout_s=None,
            request_id=None,
            mark_rate_limited=_noop_mark_rate_limited,
        )
        rust_out = _run_cli(
            ["recovery-classify", "--stdin"], stdin_text=json.dumps(ctx)
        )
        assert rust_out["failure"]["kind"] == py_failure.kind.value
        assert rust_out["failure"]["kind"] == expected_kind.value
        assert rust_out["action"] == expected_action
        if expected_fact is not None:
            assert expected_fact in ALLOWED_FACT_KINDS
            assert rust_out["facts"][0]["fact_kind"] == expected_fact
            assert rust_out["facts"][0]["ttl_seconds"] == expected_ttl

    # Additional Python recovery rungs: tools[].strict, output_config.effort, adaptive->manual
    strict_out = _run_cli(
        ["recovery-classify", "--stdin"],
        stdin_text=json.dumps(
            {
                "status_code": 400,
                "body": "tools.0.strict: Extra inputs are not permitted",
                "sent_tools_count": 1,
            }
        ),
    )
    assert strict_out["action"] == "strip_tool_strict"
    assert strict_out["facts"] == []

    oc_effort_out = _run_cli(
        ["recovery-classify", "--stdin"],
        stdin_text=json.dumps(
            {
                "status_code": 400,
                "body": "output_config.effort: Extra inputs are not permitted",
                "sent_reasoning_field": "output_config",
                "sent_structured_output": True,
            }
        ),
    )
    assert oc_effort_out["action"] == "strip_output_config_effort"
    assert oc_effort_out["facts"][0]["fact_kind"] == "reasoning_field_rejected"

    adaptive_out = _run_cli(
        ["recovery-classify", "--stdin"],
        stdin_text=json.dumps(
            {
                "status_code": 400,
                "body": "thinking.type: 'adaptive' is not supported",
                "sent_reasoning_field": "thinking",
            }
        ),
    )
    assert adaptive_out["action"] == "fallback_manual_thinking_budget"
    assert adaptive_out["facts"][0]["fact_kind"] == "effort_value_rejected"
    assert adaptive_out["facts"][0]["value"] == "thinking.type=adaptive"
