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
    # Rust full request includes leading system message, then matches Python core messages directly
    assert rust_chat_req["messages"][0]["role"] == "system"
    core_msgs = rust_chat_req["messages"][1:]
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


def _run_cli_raw(
    args: list[str], stdin_text: str | None = None
) -> subprocess.CompletedProcess[str]:
    cli = _resolve_mcc_cli_bin()
    return subprocess.run(
        [str(cli), *args],
        input=stdin_text,
        text=True,
        capture_output=True,
        check=False,
    )


def test_tool_name_codec_chat_and_responses_parity() -> None:
    from my_claude_code.core.anthropic.openai_tool_names import OpenAIToolNameCodec

    long_tool = "mcp__playwright__browser_take_very_detailed_screenshot_" + "x" * 35
    py_codec = OpenAIToolNameCodec.from_names([long_tool], max_length=64)
    wire_name = py_codec.encode(long_tool)
    assert len(wire_name) <= 64
    assert wire_name != long_tool
    assert py_codec.decode(wire_name) == long_tool

    # OpenAI Chat non-streaming response + SSE decoding
    chat_resp = {
        "id": "chatcmpl_alias",
        "model": "gpt-5",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": wire_name, "arguments": '{"a":1}'},
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    rust_chat_resp = _run_cli(
        [
            "wire-translate",
            "--from",
            "openai_chat",
            "--to",
            "anthropic",
            "--kind",
            "response",
            "--tool-names-json",
            json.dumps([long_tool]),
            "--stdin",
        ],
        stdin_text=json.dumps(chat_resp),
    )
    assert rust_chat_resp["content"][0]["name"] == long_tool

    chat_sse = (
        f'data: {{"id":"c1","model":"gpt-5","choices":[{{"index":0,"delta":{{"role":"assistant","tool_calls":[{{"index":0,"id":"call_2","type":"function","function":{{"name":"{wire_name}","arguments":"{{\\"b\\":2}}"}}}}]}}}}]}}\n\n'
        'data: {"id":"c1","model":"gpt-5","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":8,"completion_tokens":4}}\n\n'
        "data: [DONE]\n\n"
    )
    rust_chat_sse = _run_cli(
        [
            "wire-translate",
            "--from",
            "openai_chat",
            "--to",
            "anthropic",
            "--kind",
            "sse",
            "--tool-names-json",
            json.dumps([long_tool]),
            "--stdin",
        ],
        stdin_text=chat_sse,
    )
    assert rust_chat_sse["message"]["content"][0]["name"] == long_tool

    # OpenAI Responses non-streaming response + SSE decoding
    resp_json = {
        "id": "resp_alias",
        "model": "gpt-5",
        "status": "completed",
        "output": [
            {
                "type": "function_call",
                "call_id": "fc_1",
                "name": wire_name,
                "arguments": '{"k":1}',
            },
            {
                "type": "custom_tool_call",
                "call_id": "ct_1",
                "name": "apply_patch",
                "input": "*** Begin Patch",
            },
        ],
        "usage": {"input_tokens": 12, "output_tokens": 6},
    }
    rust_resp = _run_cli(
        [
            "wire-translate",
            "--from",
            "openai_responses",
            "--to",
            "anthropic",
            "--kind",
            "response",
            "--tool-names-json",
            json.dumps([long_tool]),
            "--stdin",
        ],
        stdin_text=json.dumps(resp_json),
    )
    assert rust_resp["content"][0]["name"] == long_tool
    assert rust_resp["content"][1]["name"] == "apply_patch"
    assert rust_resp["content"][1]["input"] == {"input": "*** Begin Patch"}

    resp_sse = (
        'event: response.created\ndata: {"type":"response.created","response":{"id":"r1","model":"gpt-5"}}\n\n'
        f'event: response.output_item.added\ndata: {{"type":"response.output_item.added","item":{{"id":"fc_a","type":"function_call","call_id":"c_a","name":"{wire_name}"}}}}\n\n'
        'event: response.function_call_arguments.delta\ndata: {"type":"response.function_call_arguments.delta","item_id":"fc_a","delta":"{\\"x\\":9}"}\n\n'
        f'event: response.output_item.done\ndata: {{"type":"response.output_item.done","item":{{"id":"fc_a","type":"function_call","call_id":"c_a","name":"{wire_name}","arguments":"{{\\"x\\":9}}"}}}}\n\n'
        'event: response.completed\ndata: {"type":"response.completed","response":{"id":"r1","status":"completed","usage":{"input_tokens":10,"output_tokens":5}}}\n\n'
    )
    rust_resp_sse = _run_cli(
        [
            "wire-translate",
            "--from",
            "openai_responses",
            "--to",
            "anthropic",
            "--kind",
            "sse",
            "--tool-names-json",
            json.dumps([long_tool]),
            "--stdin",
        ],
        stdin_text=resp_sse,
    )
    assert rust_resp_sse["message"]["content"][0]["name"] == long_tool
    assert rust_resp_sse["message"]["content"][0]["input"] == {"x": 9}


def test_anthropic_to_openai_chat_parity_fixes() -> None:
    from my_claude_code.core.anthropic.conversion import (
        AnthropicToOpenAIConverter,
        ReasoningReplayMode,
    )

    anth_req = {
        "model": "gpt-5",
        "max_tokens": 512,
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "first\nthought"},
                    {"type": "tool_use", "id": "tu_1", "name": "ls", "input": {}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": "a.py"},
                    {"type": "text", "text": "Continue"},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "tu_2", "name": "pwd", "input": {}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "tu_2", "content": "/repo"},
                ],
            },
        ],
    }
    py_msgs = AnthropicToOpenAIConverter.convert_messages(
        MessagesRequest.model_validate(anth_req).messages,
        reasoning_replay=ReasoningReplayMode.THINK_TAGS,
    )
    rust_chat = _run_cli(
        [
            "wire-translate",
            "--from",
            "anthropic",
            "--to",
            "openai_chat",
            "--kind",
            "request",
            "--reasoning-replay",
            "think_tags",
            "--stdin",
        ],
        stdin_text=json.dumps(anth_req),
    )
    rust_msgs = rust_chat["messages"]
    assert len(rust_msgs) == len(py_msgs)
    assert [m["role"] for m in rust_msgs] == [m["role"] for m in py_msgs]
    assert rust_msgs[0]["content"] == py_msgs[0]["content"]
    assert rust_msgs[0]["content"] == "<think>\nfirst\nthought\n</think>"
    assert rust_msgs[2] == py_msgs[2] == {"role": "assistant", "content": " "}
    assert rust_msgs[4]["content"] == py_msgs[4]["content"] == ""


def test_openai_chat_and_responses_inbound_parity() -> None:
    from my_claude_code.core.openai_chat_completions.input import (
        convert_request_to_anthropic_payload as convert_chat_request_to_anthropic,
    )
    from my_claude_code.core.openai_chat_completions.models import (
        OpenAIChatCompletionRequest,
    )
    from my_claude_code.core.openai_responses.input import (
        convert_request_to_anthropic_payload,
    )
    from my_claude_code.core.openai_responses.models import OpenAIResponsesRequest

    # 1. OpenAI Chat n != 1 returns 400 matching Python
    bad_n_proc = _run_cli_raw(
        [
            "wire-translate",
            "--from",
            "openai_chat",
            "--to",
            "anthropic",
            "--kind",
            "request",
            "--strict",
            "--stdin",
        ],
        stdin_text=json.dumps(
            {
                "model": "gpt-5",
                "n": 2,
                "messages": [{"role": "user", "content": "hi"}],
            }
        ),
    )
    assert bad_n_proc.returncode == 2
    err_payload = json.loads(bad_n_proc.stdout)
    assert err_payload["error"]["param"] == "n"

    # 2. OpenAI Chat rich fields parity
    chat_req = {
        "model": "gpt-5",
        "n": 1,
        "parallel_tool_calls": False,
        "service_tier": "priority",
        "prompt_cache_key": "pc_1",
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "summary",
                "strict": True,
                "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
            },
        },
        "tools": [
            {
                "type": "function",
                "function": {"name": "get_x", "parameters": {"type": "object"}},
            }
        ],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect"},
                    {
                        "type": "file",
                        "file": {
                            "filename": "spec.pdf",
                            "file_data": "data:application/pdf;base64,JVBERi0=",
                        },
                    },
                ],
            }
        ],
    }
    py_chat = convert_chat_request_to_anthropic(
        OpenAIChatCompletionRequest.model_validate(chat_req)
    )
    rust_chat = _run_cli(
        [
            "wire-translate",
            "--from",
            "openai_chat",
            "--to",
            "anthropic",
            "--kind",
            "request",
            "--strict",
            "--stdin",
        ],
        stdin_text=json.dumps(chat_req),
    )
    assert rust_chat["structured_output_spec"] == py_chat["structured_output_spec"]
    assert rust_chat["output_config"] == py_chat["output_config"]
    assert rust_chat["tool_choice"] == py_chat["tool_choice"]
    assert rust_chat["chat_envelope"] == py_chat["chat_envelope"]
    assert rust_chat["messages"] == py_chat["messages"]

    # 3. OpenAI Responses rich items parity
    resp_req = {
        "model": "gpt-5",
        "parallel_tool_calls": False,
        "input": [
            {
                "type": "local_shell_call",
                "call_id": "sh_1",
                "action": {"type": "exec", "command": ["ls"]},
            },
            {
                "type": "local_shell_call_output",
                "call_id": "sh_1",
                "output": "Cargo.toml",
            },
            {
                "type": "custom_tool_call",
                "call_id": "ct_1",
                "name": "apply_patch",
                "input": "*** Begin Patch",
            },
            {
                "type": "custom_tool_call_output",
                "call_id": "ct_1",
                "output": "ok",
            },
            {
                "type": "web_search_call",
                "action": {"type": "search", "query": "mcp"},
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Done?"}],
            },
        ],
        "tools": [
            {"type": "custom", "name": "apply_patch", "format": {"type": "text"}},
            {
                "type": "namespace",
                "name": "fs",
                "tools": [{"type": "function", "name": "read"}],
            },
        ],
    }
    py_resp = convert_request_to_anthropic_payload(
        OpenAIResponsesRequest.model_validate(resp_req)
    )
    rust_resp = _run_cli(
        [
            "wire-translate",
            "--from",
            "openai_responses",
            "--to",
            "anthropic",
            "--kind",
            "request",
            "--strict",
            "--stdin",
        ],
        stdin_text=json.dumps(resp_req),
    )
    assert rust_resp["messages"] == py_resp["messages"]
    assert rust_resp["tools"] == py_resp["tools"]
    assert rust_resp["tool_choice"] == py_resp["tool_choice"]


def test_gemini_thought_signatures_unicode_tokens_and_prompt_cache_parity(
    tmp_path: Path,
) -> None:
    # 1. Native Gemini thoughtSignature + fileData preservation
    gem_req = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "fileData": {
                            "mimeType": "application/pdf",
                            "fileUri": "https://example.com/a.pdf",
                        }
                    }
                ],
            },
            {
                "role": "model",
                "parts": [
                    {
                        "functionCall": {"id": "fc_1", "name": "ls", "args": {}},
                        "thoughtSignature": "sig_gem_1",
                    }
                ],
            },
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "id": "fc_1",
                            "name": "ls",
                            "response": {"result": "ok"},
                        }
                    }
                ],
            },
        ]
    }
    anth_from_gem = _run_cli(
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
        stdin_text=json.dumps(gem_req),
    )
    assert anth_from_gem["messages"][0]["content"][0]["type"] == "document"
    assert (
        anth_from_gem["messages"][1]["content"][0]["extra_content"]["google"][
            "thought_signature"
        ]
        == "sig_gem_1"
    )
    back_gem = _run_cli(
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
        stdin_text=json.dumps(anth_from_gem),
    )
    assert back_gem["contents"][1]["parts"][0]["thoughtSignature"] == "sig_gem_1"

    # 2. count_tokens parity on unicode server_tool_use + image_token_family="openai"
    count_payload = {
        "model": "claude-sonnet-5",
        "max_tokens": 128,
        "image_token_family": "openai_tile",
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "server_tool_use",
                        "id": "srv_1",
                        "name": "web_search",
                        "input": {"query": "café 日本語 🚀"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": _make_png_b64(1000, 1000),
                        },
                    }
                ],
            },
        ],
    }
    py_count = get_token_count(
        MessagesRequest.model_validate(count_payload).messages,
        image_token_family="openai_tile",
    )
    rust_count = _run_cli(
        ["count-tokens", "--stdin"], stdin_text=json.dumps(count_payload)
    )
    assert rust_count["input_tokens"] == py_count

    # 3. Prompt caching parity: provider_override_ttl, gateway Messages doors, Responses/Gemini
    snapshot = {
        "schema_version": 1,
        "generation_id": 1,
        "emitted_at_unix_ms": 1_700_000_000_000,
        "trigger": "test",
        "config_dir": str(tmp_path),
        "port": 8082,
        "server": {"host": "127.0.0.1", "port": 8082},
        "routes": {
            "default_model": "commandcode/claude-sonnet-5",
            "rails": {
                "default": ["commandcode/claude-sonnet-5"],
                "haiku": ["azure_openai/gpt-5"],
                "opus": ["gemini/gemini-2.5-pro"],
            },
            "paused_rails": {},
            "model_fallbacks": {},
        },
        "providers": [
            {
                "provider_id": "commandcode",
                "enabled": True,
                "connected": True,
                "credentials": [{"slot_index": 0, "kind": "api_key"}],
            },
            {
                "provider_id": "azure_openai",
                "enabled": True,
                "connected": True,
                "credentials": [{"slot_index": 0, "kind": "api_key"}],
            },
            {
                "provider_id": "gemini",
                "enabled": True,
                "connected": True,
                "credentials": [{"slot_index": 0, "kind": "api_key"}],
            },
        ],
    }
    snap_file = tmp_path / "snap_pc.json"
    snap_file.write_text(json.dumps(snapshot), encoding="utf-8")

    # Gateway Messages door ignores global_ttl/tier_ttl, honors provider_override_ttl
    gw_global_only = _run_cli(
        ["route-plan", "--snapshot", str(snap_file), "--tier", "default", "--stdin"],
        stdin_text=json.dumps({"wire_protocol": "anthropic", "global_ttl": "60"}),
    )
    assert gw_global_only["prompt_cache"] is None

    gw_provider_override = _run_cli(
        ["route-plan", "--snapshot", str(snap_file), "--tier", "default", "--stdin"],
        stdin_text=json.dumps(
            {
                "wire_protocol": "anthropic",
                "provider_override_ttl": "15",
                "global_ttl": "5",
            }
        ),
    )
    assert (
        gw_provider_override["prompt_cache"]["family"]["family_id"]
        == "anthropic_messages_gateway"
    )
    assert gw_provider_override["prompt_cache"]["sent"]["wire"] == "1h"

    # Responses surface on azure_openai resolves openai_retention ("24h")
    resp_azure = _run_cli(
        ["route-plan", "--snapshot", str(snap_file), "--tier", "haiku", "--stdin"],
        stdin_text=json.dumps(
            {"wire_protocol": "openai_responses", "provider_override_ttl": "30"}
        ),
    )
    assert resp_azure["prompt_cache"]["family"]["family_id"] == "openai_retention"
    assert resp_azure["prompt_cache"]["sent"]["wire"] == "24h"

    # Gemini surface resolves automatic (no lifetime sent)
    gem_pc = _run_cli(
        ["route-plan", "--snapshot", str(snap_file), "--tier", "opus", "--stdin"],
        stdin_text=json.dumps({"wire_protocol": "gemini", "global_ttl": "60"}),
    )
    assert gem_pc["prompt_cache"]["family"]["family_id"] == "automatic"
    assert gem_pc["prompt_cache"]["sent"] is None


def test_route_plan_parity_gateway_prefix_tier_collision_harness_tiers_and_duplicates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from my_claude_code.application.routing import ModelRouter
    from my_claude_code.config import harness_tiers as harness_tiers_module
    from my_claude_code.config.harness_tiers import HarnessTierOverride, HarnessTiers
    from my_claude_code.config.settings import Settings
    from my_claude_code.runtime.rust_snapshot import emit_runtime_snapshot

    ht_doc = HarnessTiers(
        harnesses={
            "opencode": {
                "good": HarnessTierOverride(
                    model=None,
                    fallbacks=("openai/gpt-5",),
                    paused=(),
                ),
                "medium": HarnessTierOverride(
                    model="anthropic/claude-sonnet-4",
                    fallbacks=("openai/gpt-5-mini",),
                    paused=(),
                ),
            }
        }
    )
    ht_path = tmp_path / "harness_tiers.json"
    ht_path.write_text(json.dumps(ht_doc.as_document()), encoding="utf-8")
    monkeypatch.setattr(harness_tiers_module, "harness_tiers_path", lambda: ht_path)

    settings = Settings(port=8083).model_copy(
        update={
            "model": "anthropic/claude-opus-4",
            "model_fallbacks": "openai/gpt-5",
            "model_opus": "open_router/anthropic/claude-opus-4.5",
            "model_opus_fallbacks": "openai/gpt-5, openai/gpt-5, anthropic/claude-opus-4",
            "model_sonnet": "anthropic/claude-sonnet-4",
            "model_sonnet_paused": "anthropic/claude-sonnet-4",
        }
    )
    snap_path = tmp_path / "runtime_snapshot.json"
    emit_runtime_snapshot(
        settings,
        config_dir=tmp_path,
        snapshot_path=snap_path,
        connected_provider_ids=("anthropic", "open_router", "openai"),
    )

    py_router = ModelRouter(settings, harness_tiers=lambda: ht_doc)

    def _rust_active_refs(
        tier_or_model: str, *, harness: str | None = None
    ) -> list[str]:
        args = [
            "route-plan",
            "--snapshot",
            str(snap_path),
            "--tier",
            tier_or_model,
        ]
        if harness is not None:
            args.extend(["--harness", harness])
        out = _run_cli(args)
        return [c["model_ref"] for c in out["plan"]["active_candidates"]]

    def _py_refs(tier_or_model: str, *, harness: str | None = None) -> list[str]:
        return [
            r.provider_model_ref
            for r in py_router.resolve_chain(tier_or_model, harness=harness)
        ]

    def _rust_provider_models(
        tier_or_model: str, *, harness: str | None = None
    ) -> list[tuple[str, str]]:
        args = [
            "route-plan",
            "--snapshot",
            str(snap_path),
            "--tier",
            tier_or_model,
        ]
        if harness is not None:
            args.extend(["--harness", harness])
        out = _run_cli(args)
        return [
            (c["provider_id"], c["model_id"]) for c in out["plan"]["active_candidates"]
        ]

    def _py_provider_models(
        tier_or_model: str, *, harness: str | None = None
    ) -> list[tuple[str, str]]:
        return [
            (r.provider_id, r.provider_model)
            for r in py_router.resolve_chain(tier_or_model, harness=harness)
        ]

    # 1. Gateway prefix stripping (`anthropic/openai/gpt-5` -> `openai/gpt-5`) vs native `anthropic/...`
    assert _rust_active_refs("anthropic/openai/gpt-5") == ["openai/gpt-5"]
    assert _rust_active_refs("anthropic/claude-sonnet-4") == [
        "anthropic/claude-sonnet-4"
    ]

    # 2. Direct provider/model containing tier words ("opus") is NEVER captured by tier rails or model_fallbacks
    for ref in (
        "open_router/anthropic/claude-opus-4.5",
        "anthropic/open_router/anthropic/claude-opus-4.5",
    ):
        assert (
            _rust_provider_models(ref)
            == _py_provider_models(ref)
            == [("open_router", "anthropic/claude-opus-4.5")]
        )

    # 3. Duplicate entries in tier chain preserved for retry-twice parity
    assert (
        _rust_active_refs("mcc/good")
        == _py_refs("mcc/good")
        == [
            "open_router/anthropic/claude-opus-4.5",
            "openai/gpt-5",
            "openai/gpt-5",
            "anthropic/claude-opus-4",
        ]
    )

    # 4. Harness tiers: middle-state global primary + harness fallbacks (`mcc/good` with `--harness opencode` matches Python, and Rust also accepts `mcc/opencode/good`)
    assert (
        _rust_active_refs("mcc/good", harness="opencode")
        == _py_refs("mcc/good", harness="opencode")
        == _rust_active_refs("mcc/opencode/good")
        == [
            "open_router/anthropic/claude-opus-4.5",
            "openai/gpt-5",
        ]
    )

    # 5. Harness context (`--harness opencode`) with `mcc/medium` isolates from global pause
    assert (
        _rust_active_refs("mcc/medium", harness="opencode")
        == _py_refs("mcc/medium", harness="opencode")
        == ["anthropic/claude-sonnet-4", "openai/gpt-5-mini"]
    )
