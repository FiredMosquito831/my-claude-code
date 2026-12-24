"""R7e: the wire summary redacts repeated leaves once per call, byte-identically.

One stripped request body carries the same short leaf text many times (roles,
block types, parameter names): the 128-tool corpus had 814 ``redact_string_value``
calls for 138 distinct strings. ``redact_wire_value`` now memoises string leaves
for the duration of one call (never across calls) and every shape pass has a
cheap necessary-condition prefilter (F-HP-4b/R7e). Output is unchanged.
"""

import json
from collections.abc import Mapping
from typing import Any

import pytest

from my_claude_code.core import wire_capture
from my_claude_code.core.wire_capture import (
    REDACTED,
    redact_string_value,
    redact_wire_value,
    summarize_wire_body,
)


def _reference_redact(value: Any, *, known_ids: frozenset[str] = frozenset()) -> Any:
    """``redact_wire_value`` before the per-call memo, verbatim semantics."""
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for raw_key, item in value.items():
            key = str(raw_key)
            out[key] = (
                REDACTED
                if wire_capture._is_secret_key(key)
                else _reference_redact(item, known_ids=known_ids)
            )
        return out
    if isinstance(value, str):
        return redact_string_value(value, known_ids=known_ids)
    if isinstance(value, list | tuple):
        return [_reference_redact(item, known_ids=known_ids) for item in value]
    return value


def _assert_same(value: Any, *, known_ids: frozenset[str] = frozenset()) -> None:
    assert json.dumps(redact_wire_value(value, known_ids=known_ids), default=str) == (
        json.dumps(_reference_redact(value, known_ids=known_ids), default=str)
    )


def test_repeated_nested_leaves_match_the_reference() -> None:
    body = {
        "model": "m",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "x" * 50},
                    {"type": "image", "source": {"media_type": "image/png"}},
                ],
            }
            for _ in range(30)
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": f"tool_{index}",
                    "parameters": {
                        "type": "object",
                        "properties": {f"p{j}": {"type": "string"} for j in range(4)},
                    },
                },
            }
            for index in range(20)
        ],
        "api_key": "nvapi-synthetic-0001",
        "prompt": ["text", "text", ("text", 5, None, True)],
        "empty": {},
    }
    _assert_same(body)
    _assert_same(body, known_ids=frozenset({"tool_0", "text"}))
    _assert_same(["text"] * 10 + [{"text": "text", "model": "m"}])
    # Leaves that differ only by their shape pass are still redacted.
    secrets = [
        "sk-abcdef1234567890",
        "nvapi-abcdefghijklmnop",
        "hf_abcdefghijklmnop",
        "gsk_abcdefghijklmnop",
        "github_pat_abcdefghijklmnop",
        "ghp_abcdefghijklmnop",
        "AIza" + "B" * 24,
        "csk-abcdefghijklmnop",
        "xai-abcdefghijklmnop",
        "fw_abcdefghijklmnop",
        "ya29." + "a" * 20,
        "AKIA" + "ABCDEFGHIJKLMNOP",
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.abcd",
        "Bearer synthetic-token",
    ]
    cleaned = redact_wire_value([*secrets, *secrets])
    assert all(
        secret not in item for secret, item in zip(secrets * 2, cleaned, strict=True)
    )


def test_each_distinct_leaf_is_redacted_once_per_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = wire_capture.redact_string_value
    calls: list[str] = []

    def counting(text: str, *, known_ids: frozenset[str] = frozenset()) -> str:
        calls.append(text)
        return real(text, known_ids=known_ids)

    monkeypatch.setattr(wire_capture, "redact_string_value", counting)
    body = {
        "messages": [
            {"role": "user", "content": [{"type": "text"}]} for _ in range(20)
        ],
        "tools": [{"name": "tool_a"}, {"name": "tool_b"}],
    }
    redact_wire_value(body)
    # Four distinct leaf strings (user, text, tool_a, tool_b); mapping keys are
    # never handed to redact_string_value. Each is redacted once, not 20+20 times.
    assert len(calls) == len(set(calls))
    assert len(calls) == 4
    first_calls = len(calls)
    # A second call is not cached: every leaf is redacted again.
    redact_wire_value(body)
    assert len(calls) == 2 * first_calls


def test_a_credential_installed_mid_call_is_not_masked_by_the_memo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The memo key carries the configured-credential digest set."""

    secret = "synthetic-credential-value-0123456789"
    real = wire_capture.redact_string_value

    def installing(text: str, *, known_ids: frozenset[str] = frozenset()) -> str:
        result = real(text, known_ids=known_ids)
        wire_capture.install_credential_digests((secret,))
        return result

    monkeypatch.setattr(wire_capture, "redact_string_value", installing)
    try:
        result = redact_wire_value([secret, secret])
        # First leaf decided before the digest existed (unchanged); the second
        # leaf sees the installed digest and is redacted -- exactly what the
        # un-memoised recursion did. A memo keyed on text alone would have
        # returned the first (unredacted) result for the second leaf.
        assert result[0] == secret
        assert result[1] == REDACTED
    finally:
        wire_capture.reset_credential_digests()


def test_summarize_keeps_the_same_summary_bytes() -> None:
    body = {
        "model": "m",
        "max_tokens": 100,
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "secret prompt"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "reply"}]},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "find things",
                    "parameters": {
                        "type": "object",
                        "properties": {"q": {"type": "string"}},
                    },
                },
            }
        ],
        "reasoning_effort": "high",
        "api_key": "nvapi-synthetic-0001",
        "temperature": 0.5,
    }
    summary = json.loads(summarize_wire_body(body))
    assert summary["model"] == "m"
    assert summary["max_tokens"] == 100
    assert summary["reasoning_effort"] == "high"
    assert summary["temperature"] == 0.5
    assert summary["api_key"] == REDACTED
    assert summary["tools"] == [{"name": "lookup", "params": ["q"]}]
    assert summary["messages"][0] == {
        "role": "user",
        "content": [{"type": "text", "chars": 13}],
    }
