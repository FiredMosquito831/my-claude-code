"""F-HP-4a: bounded redaction is byte-for-byte the whole-body redaction's prefix.

Three bounded paths are held against the whole-body reference over a synthetic
corpus (no real credentials):
* ``diagnostics.redact_sensitive_error_text_bounded`` vs
  ``diagnostics.redact_sensitive_error_text``;
* ``upstream_ladder.redact_try_body`` vs the unbounded
  ``json.dumps(redact_wire_value(...), default=str)`` it replaced;
* ``diagnostics.extract_upstream_error_detail`` vs whole redaction followed by
  the 16,384-byte display cap.

Shapes crossed with contexts: every credential prefix the scrubber knows,
Authorization headers, JSON values, escaped quotes, multiline values, URL
userinfo, whitespace-bearing values, marker runs and credentials placed across
the 64 KiB prefix cut.
"""

import json
from collections.abc import Mapping
from typing import Any

import pytest

from my_claude_code.core import diagnostics
from my_claude_code.core.diagnostics import (
    ERROR_DETAIL_DISPLAY_CAP_BYTES,
    attach_upstream_error_body,
    extract_upstream_error_detail,
    redact_sensitive_error_text,
    redact_sensitive_error_text_bounded,
)
from my_claude_code.core.upstream_ladder import redact_try_body
from my_claude_code.core.wire_capture import (
    redact_json_text_bounded,
    redact_wire_value,
)

SCAN_CUT = 64 * 1024

#: Synthetic credential-shaped values only (documented example placeholders).
SHAPES = (
    "sk-live-0123456789abcdef",
    "nvapi-abcdefghijklmnop0123",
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
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcdefgh",
    "plain-secret-value",
    "two word value",
    'with "escaped" quotes',
)

CONTEXTS = (
    "upstream rejected {s} today",
    "an isolated {s} inside a sentence",
    '{{"error":{{"message":"bad {s}"}}}}',
    '{{"api_key":"{s}"}}',
    '{{"password":"my {s} pass"}}',
    '{{"message":"a \\"{s}\\" b"}}',
    '{{"error": {{"type": "BadRequest", "message": "{s} with space"}}}}',
    "Authorization: Bearer {s}",
    "authorization: bearer {s} extra",
    "Authorization: Basic {s}",
    "X-Authorization: {s}",
    "token: {s}",
    "api_key = {s}",
    "password={s}",
    "secret: {s}",
    "line one\nAuthorization: Bearer {s}\nline two",
    "line one\r\napi_key: {s}\r\n",
    "https://user:{s}@api.example.com/v1/chat",
    "bearer {s}\n",
    "the run {s}xxxxxxxxxxxxxxxxxxxx",
)


def _small_corpus() -> list[str]:
    return [context.format(s=shape) for shape in SHAPES for context in CONTEXTS]


def _json_corpus() -> list[str]:
    """JSON-shaped bodies: compact, spaced, nested, escaped and long leaves."""
    bodies: list[Any] = []
    for shape in SHAPES:
        bodies.extend(
            (
                json.dumps({"error": {"message": f"bad {shape}"}}),
                json.dumps({"error": {"message": f"bad {shape}"}}, indent=2),
                json.dumps({"api_key": shape, "nested": {"token": shape}}),
                json.dumps(
                    {"error": {"message": f'a \\"{shape}\\" b', "n": 3, "f": 1.5}}
                ),
                json.dumps({"error": {"message": [f"item {shape}", shape, 7, None]}}),
            )
        )
    bodies.extend(
        (
            json.dumps({"error": "é" * 10 + " sk-abcdef1234567890 😀"}),
            json.dumps({"error": {"type": "BadRequest", "message": "y" * 5000}}),
            json.dumps({"error": "y" * 200_000}),
            json.dumps({"error": "sk-abcdef1234567890 " + "y" * 200_000}),
        )
    )
    return bodies


def _boundary_corpus() -> list[str]:
    """Credentials, markers and runs placed around the 64 KiB scan cut."""
    cases: list[str] = []
    tail = "y" * 20_000
    for position in (
        0,
        100,
        SCAN_CUT - 400,
        SCAN_CUT - 65,
        SCAN_CUT - 20,
        SCAN_CUT - 5,
        SCAN_CUT + 100,
    ):
        prefix = "the quick brown fox " * (position // 20 + 1)
        prefix = prefix[:position]
        cases.append(prefix + " sk-abcdef1234567890 " + tail)
        cases.append(prefix + " Authorization: Bearer " + "A" * 300 + " " + tail)
        cases.append(prefix + '|api_key="' + "B" * 300 + '"|' + tail)
        cases.append(prefix + "token: " + "C" * 300 + tail)
        cases.append(prefix + "bearer " + "D" * 300 + "! " + tail)
        cases.append(prefix + "g" * 300 + tail)
        cases.append(prefix + "AKIA" + "E" * 100 + "!" + tail)
        cases.append(
            prefix + "eyJ" + "F" * 100 + ".G" * 50 + "." + "H" * 50 + " " + tail
        )
        cases.append(prefix + "ab cd ef gh " + tail)
    return cases


def _prefix_equivalent(bounded: str, whole: str, limit: int) -> bool:
    if len(whole) <= limit:
        return bounded == whole
    return len(bounded) > limit and bounded[:limit] == whole[:limit]


@pytest.mark.parametrize("limit", [1, 5, 17, 800, 4096])
def test_bounded_text_redaction_matches_the_whole_body_prefix(limit: int) -> None:
    corpus = _small_corpus() + _boundary_corpus()
    for text in corpus:
        whole = redact_sensitive_error_text(text)
        bounded = redact_sensitive_error_text_bounded(text, limit)
        assert _prefix_equivalent(bounded, whole, limit), (limit, text[:120])


def _whole_try_body(body: Any, limit: int) -> tuple[str | None, bool]:
    """The unbounded reference ``redact_try_body`` replaced (F-HP-4a)."""
    if body is None:
        return None, False
    if isinstance(body, str):
        text = body.strip()
        if not text:
            return None, False
        try:
            parsed = json.loads(text)
        except ValueError:
            cleaned = redact_sensitive_error_text(text)
        else:
            cleaned = json.dumps(redact_wire_value(parsed), default=str)
    elif isinstance(body, Mapping | list | tuple):
        cleaned = json.dumps(redact_wire_value(body), default=str)
    else:
        cleaned = redact_sensitive_error_text(str(body))
    if limit > 0 and len(cleaned) > limit:
        return cleaned[:limit] + "…", True
    return cleaned, False


def test_try_body_json_str_matches_the_whole_body_reference() -> None:
    bodies: list[Any] = list(_json_corpus())
    bodies.extend(_small_corpus())
    for body in bodies:
        assert redact_try_body(body, 800) == _whole_try_body(body, 800), body[:80]


def test_try_body_mapping_and_list_match_the_whole_body_reference() -> None:
    bodies: list[Any] = [
        {"api_key": "nvapi-abcdefghijklmnop0123"},
        {"error": {"message": "bad token sk-abcdef1234567890 and 'two words'"}},
        {"api_key": "sk-x", "nested": {"password": "p", "list": [1, 2.5, None, True]}},
        ["sk-abcdef1234567890", {"token": "nvapi-abcdefghijklmnop0123"}, 42],
        {"unicode": "é😀\x00\n", "empty": {}, "list": []},
        {"error": "y" * 200_000},
        {"a": "sk-abcdef1234567890 " + "y" * 200_000, "b": {"c": [1, 2, 3]}},
        {"many": {f"k{i}": f"value sk-abcdef{i:010d} tail" for i in range(2000)}},
    ]
    for body in bodies:
        for limit in (0, 1, 17, 800, 5000):
            assert redact_try_body(body, limit) == _whole_try_body(body, limit), (
                limit,
                str(body)[:80],
            )


def test_try_body_json_paths_never_call_the_whole_body_redactor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bounded JSON branches must not build the whole redacted value."""

    from my_claude_code.core import wire_capture

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the whole-body redact_wire_value ran")

    monkeypatch.setattr(wire_capture, "redact_wire_value", refuse)
    many = {
        f"k{i:05d}": f"value sk-abcdef{i:010d} plain-secret-value tail"
        for i in range(2000)
    }
    for body in (json.dumps({"error": many}), {"error": many}):
        text, truncated = redact_try_body(body, 800)
        assert truncated is True
        assert text is not None
        assert text.startswith('{"error": {"k00000": ')
        assert "…" in text


def test_redact_json_text_bounded_equals_the_whole_serialisation_prefix() -> None:
    value = {
        "api_key": "nvapi-abcdefghijklmnop0123",
        "error": {
            "type": "BadRequest",
            "message": 'bad sk-abcdef1234567890 with é 😀 and "quotes"\nnewline',
        },
        "list": [1, 2.5, None, True, False, {"token": "plain-secret-value"}],
        "big": "y" * 5000,
    }
    whole = json.dumps(redact_wire_value(value), default=str)
    for limit in (1, 10, 50, 200, 800, len(whole) - 1, len(whole), len(whole) + 10):
        bounded = redact_json_text_bounded(value, limit=limit)
        assert _prefix_equivalent(bounded, whole, limit), limit


def _whole_detail_body(body: Any) -> tuple[str | None, bool]:
    text = diagnostics._normalize_body_text(body)
    if text is None:
        return None, False
    redacted = redact_sensitive_error_text(text)
    capped_text, capped = diagnostics._cap_text_bytes(redacted)
    return capped_text, capped


@pytest.mark.parametrize(
    "raw_body",
    [
        "plain text with token sk-abcdef1234567890",
        '{"error": {"type": "BadRequest", "message": "bad sk-abcdef1234567890"}}',
        b"bytes body api_key=plain-secret-value",
        {"error": {"message": "nested api_key sk-abcdef1234567890"}},
        ["list", "sk-abcdef1234567890", 3],
        "y" * 300_000,
        "sk-abcdef1234567890 " + "y" * 300_000,
        '{"error": {"message": "' + "y" * 300_000 + '"}}',
        "Authorization: Bearer " + "A" * 70_000 + " tail",
        "é" * 30_000 + " sk-abcdef1234567890 " + "y" * 100_000,
        "x" * (SCAN_CUT - 5) + "sk-" + "e" * 100 + "!",
    ],
    ids=[
        "plain",
        "json-short",
        "bytes",
        "dict",
        "list",
        "prose-300k",
        "token-prose-300k",
        "json-300k",
        "bearer-70k",
        "unicode",
        "boundary",
    ],
)
def test_extract_upstream_error_detail_matches_whole_redaction_then_cap(
    raw_body: Any,
) -> None:
    exc = RuntimeError()
    attach_upstream_error_body(exc, raw_body)
    detail = extract_upstream_error_detail(exc)
    expected_text, expected_capped = _whole_detail_body(raw_body)
    assert detail.body_text == expected_text
    assert detail.body_truncated == expected_capped
    assert len((detail.body_text or "").encode("utf-8")) <= (
        ERROR_DETAIL_DISPLAY_CAP_BYTES + 64
    )


def test_extract_does_not_redact_the_whole_oversized_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = diagnostics.redact_sensitive_error_text

    def refuse_huge(text: str) -> str:
        if len(text) > 200_000:
            raise AssertionError("the whole 4 MB body was redacted")
        return real(text)

    monkeypatch.setattr(diagnostics, "redact_sensitive_error_text", refuse_huge)
    exc = RuntimeError()
    attach_upstream_error_body(
        exc, "the quick brown fox jumps over a lazy dog " * 100_000
    )
    detail = extract_upstream_error_detail(exc)
    assert detail.body_text is not None
    assert detail.body_truncated
    assert "truncated after 16384 bytes" in detail.body_text
