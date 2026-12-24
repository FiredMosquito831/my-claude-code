"""F-HP-4b: pre-existing redaction weaknesses fixed; previously correct output kept.

The reference redactor (``redact_sensitive_error_text`` and the bounded form)
leaked verified shapes before this change. Each is pinned here with synthetic
credentials, together with the outputs that were already correct and must stay
byte-identical, and the bounded-redactor differential over the new constructs
across the 64 KiB cut.
"""

import json

import pytest

from my_claude_code.core.diagnostics import (
    redact_registered_sensitive_values,
    redact_sensitive_error_text,
    redact_sensitive_error_text_bounded,
    register_sensitive_values,
    reset_sensitive_values,
)
from my_claude_code.core.trace import sanitize_trace_value

SCAN_CUT = 64 * 1024

# --------------------------------------------------------------- leak fixes --


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        # Structured JSON values: whitespace, commas, braces, spaced JSON.
        ('{"api_key": "synthetic key with spaces"}', "synthetic key with spaces"),
        ('{"api_key":"synthetic key with spaces"}', "synthetic key with spaces"),
        ('{"api_key": "abc,def"}', "abc,def"),
        ('{"secret": "abc}"}', "abc}"),
        ('{"password": "my sensitive pass"}', "my sensitive pass"),
        ('{"access_token": "part one"}', "part one"),
        ('{"refresh_token": "part one"}', "part one"),
        ('{"client_secret": "part one"}', "part one"),
        ('{"x-api-key": "part one"}', "part one"),
        ('{"api-key": "part one"}', "part one"),
        # Escaped quotes and backslashes in quoted values.
        ('{"api_key":"abc\\"synthetic\\"def"}', 'abc\\"synthetic\\"def'),
        ('{"api_key": "abc\\"synthetic\\"def"}', "synthetic"),
        ('{"secret": "before \\"quoted\\" after"}', "quoted"),
        ("password='it\\'s a synthetic secret'", "s a synthetic secret"),
        ('api_key="escaped \\" inner \\" end"', "escaped"),
        # Whitespace-bearing and multiline quoted values.
        ('{"password": "line1\\nline2"}', "line1\\nline2"),
        ('password="line1\nline2"', "line1\nline2"),
        (
            '"authorization": "Bearer synthetic token with space"',
            "synthetic token with space",
        ),
        # Authorization header values with whitespace / parameter lists.
        ("Authorization: Bearer synthetic first second", "second"),
        ("Authorization: Bearer synthetic first", "synthetic"),
        (
            'Authorization: Digest username="synthetic", realm="r", '
            'response="deadbeefsynthetic"',
            "deadbeefsynthetic",
        ),
        (
            "Authorization: AWS4-HMAC-SHA256 Credential=SYNTHETICKEY/2026, "
            "SignedHeaders=host, Signature=deadbeefsynthetic",
            "deadbeefsynthetic",
        ),
        (
            "Authorization: Bearer syntheticline\n  continuation_secret",
            "continuation_secret",
        ),
        # URL userinfo.
        ("https://user:syntheticpass@api.example.com/v1", "syntheticpass"),
        ("socks5h://user:syntheticpass@203.0.113.7:1080", "syntheticpass"),
        (
            "connect to https://alice:syntheticpass@proxy.example:8443 failed",
            "syntheticpass",
        ),
    ],
)
def test_the_verified_leaks_are_redacted(text: str, secret: str) -> None:
    cleaned = redact_sensitive_error_text(text)
    assert secret not in cleaned, cleaned
    assert "<redacted>" in cleaned


def test_the_specific_old_outputs_no_longer_leak() -> None:
    """The exact shapes the investigation recorded as leaking before F-HP-4b."""

    cases = {
        '{"api_key": "synthetic key with spaces"}': '{"api_key": "<redacted>"}',
        '{"api_key": "abc,def"}': '{"api_key": "<redacted>"}',
        '{"secret": "abc}"}': '{"secret": "<redacted>"}',
        '{"api_key": "abc\\"def"}': '{"api_key": "<redacted>"}',
        "https://user:syntheticpass@example.invalid/path": (
            "https://<redacted>@example.invalid/path"
        ),
        "Authorization: Bearer abc def": "Authorization: <redacted>",
    }
    for text, expected in cases.items():
        assert redact_sensitive_error_text(text) == expected


def test_authorization_redaction_keeps_following_context() -> None:
    assert (
        redact_sensitive_error_text(
            "Authorization: Bearer synthetic_token (401) retry later"
        )
        == "Authorization: <redacted> (401) retry later"
    )
    # JSON punctuation after an unquoted header value in a message is kept.
    assert redact_sensitive_error_text(
        'bad field authorization: Bearer synthetic_token"}}'
    ) == ('bad field authorization: <redacted>"}}')
    # A long unbroken filler run is context, not a continuation of the value.
    filler = "x" * 6000
    cleaned = redact_sensitive_error_text(
        "connect failed authorization: Bearer synthetic_token " + filler
    )
    assert "synthetic_token" not in cleaned
    assert filler in cleaned
    # Another credential field later on the line is still hidden.
    cleaned = redact_sensitive_error_text(
        "authorization: Bearer synthetic_token token=another_synthetic (context)"
    )
    assert "synthetic_token" not in cleaned
    assert "another_synthetic" not in cleaned
    assert cleaned.endswith("(context)")


def test_url_without_userinfo_and_emails_are_unchanged() -> None:
    for text in (
        "https://api.example.com/v1/chat",
        "http://127.0.0.1:8082/admin?x=1",
        "contact ops@example.com for help",
        "file://server/share/path",
    ):
        assert redact_sensitive_error_text(text) == text


# ------------------------------------------- dynamically registered values --


def test_registered_value_is_redacted_in_json_escaped_form() -> None:
    reset_sensitive_values()
    value = 'ses_"quote"1234567890'
    try:
        register_sensitive_values((value,))
        for text in (
            json.dumps({"error": f"bad session {value}"}),
            json.dumps({"error": f"bad session {value}"}, ensure_ascii=False),
            f"raw text {value} here",
        ):
            cleaned = redact_sensitive_error_text(text)
            assert "1234567890" not in cleaned
            assert '"quote"' not in cleaned
            assert "<redacted>" in cleaned
    finally:
        reset_sensitive_values()


def test_registered_value_is_redacted_when_a_pattern_would_break_it() -> None:
    reset_sensitive_values()
    value = "session-prefix token=SYNTHETIC_VALUE suffix"
    try:
        register_sensitive_values((value,))
        cleaned = redact_sensitive_error_text(f"upstream echoed {value} end")
        assert cleaned == "upstream echoed <redacted> end"
    finally:
        reset_sensitive_values()


def test_a_registered_value_inside_a_larger_token_keeps_the_token_redacted() -> None:
    reset_sensitive_values()
    try:
        register_sensitive_values(("abcdefgh12345678",))
        assert redact_sensitive_error_text("key sk-abcdefgh12345678XYZ end") == (
            "key <redacted> end"
        )
    finally:
        reset_sensitive_values()


def test_registered_values_do_not_change_unrelated_text() -> None:
    reset_sensitive_values()
    assert redact_registered_sensitive_values("plain text") == "plain text"
    register_sensitive_values(("synthetic-session-id-123456",))
    try:
        assert redact_registered_sensitive_values("plain text") == "plain text"
        assert (
            redact_registered_sensitive_values(
                "session synthetic-session-id-123456 end"
            )
            == "session <redacted> end"
        )
    finally:
        reset_sensitive_values()


def test_registered_value_never_reaches_a_trace_snapshot() -> None:
    reset_sensitive_values()
    value = "synthetic-session-id-trace-1234567890"
    try:
        assert sanitize_trace_value({"text": f"prompt {value} end", "n": 1}) == {
            "text": f"prompt {value} end",
            "n": 1,
        }
        register_sensitive_values((value,))
        assert sanitize_trace_value({"text": f"prompt {value} end", "n": 1}) == {
            "text": "prompt <redacted> end",
            "n": 1,
        }
        # A registered value in a JSON-shaped metadata field (the source an
        # incoming session id can come from) is hidden too.
        assert sanitize_trace_value({"metadata": {"session_id": value}}) == {
            "metadata": {"session_id": "<redacted>"}
        }
    finally:
        reset_sensitive_values()


# ------------------------------------------------ previously correct output --


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Authorization: Bearer SYNTHETICTOKEN_abc123", "Authorization: <redacted>"),
        ("authorization: Basic U1lOVEhFVElDX2Jhc2lj", "authorization: <redacted>"),
        ('{"authorization":"Bearer SYNTH_JSON_xyz"}', '{"authorization":"<redacted>"}'),
        (
            '{"authorization": "Bearer SYNTH_JSON_xyz"}',
            '{"authorization": "<redacted>"}',
        ),
        ("x-api-key: SYNTH_XAPIKEY_0001", "x-api-key: <redacted>"),
        ("api_key=SYNTH_APIKEY_1234567890", "api_key=<redacted>"),
        ("apiKey: SYNTH_apikey_zz", "apiKey: <redacted>"),
        ("access_token=SYNTH_ACCESS_token_1", "access_token=<redacted>"),
        ("token=SYNTH_TOKEN_VALUE_1", "token=<redacted>"),
        ("client_secret=SYNTH_CLIENTSECRET_1", "client_secret=<redacted>"),
        ("secret: SYNTH_SECRET_1", "secret: <redacted>"),
        ("password=SYNTH_PASSWORD_1", "password=<redacted>"),
        ("password = SYNTH_PASSWORD_1 more", "password = <redacted> more"),
        ("see Bearer SYNTH_BEARER_PLAIN_1 now", "see Bearer <redacted> now"),
        ('{"api_key":"SYNTH_QUOTED_1"}', '{"api_key":"<redacted>"}'),
        ("'password': 'SYNTH_QUOTED_2'", "'password': '<redacted>'"),
        ('{"api_key": ""}', '{"api_key": ""}'),
        (
            '{"max_tokens": 4096, "tokens": [1, 2]}',
            '{"max_tokens": 4096, "tokens": [1, 2]}',
        ),
        ("key sk-synthetic0123456789abcdef end", "key <redacted> end"),
        ("nvapi-SYNTHETICKEY_1234567890", "<redacted>"),
        ("ya29.SYNTHETIC_a1b2c3d4e5f6g7h8", "<redacted>"),
        ("AKIAIOSFODNN7EXAMPLE", "<redacted>"),
        (
            "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJTWU5USCJ9.c2lnbmF0dXJlX3N5bnRo",
            "<redacted>",
        ),
        (
            "body sha 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
            "body sha 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
        ),
    ],
)
def test_previously_correct_output_is_unchanged(text: str, expected: str) -> None:
    assert redact_sensitive_error_text(text) == expected


# ------------------------------------- boundary-crossing (64 KiB cut) parity --


def _prefix_equivalent(bounded: str, whole: str, limit: int) -> bool:
    if len(whole) <= limit:
        return bounded == whole
    return len(bounded) > limit and bounded[:limit] == whole[:limit]


def _gap_boundary_corpus() -> list[tuple[str, str]]:
    tail = "gateway error: " * 2000
    out: list[tuple[str, str]] = []
    quoted_value = "synthetic secret value with spaces " * 4000
    positions = (10, 100, 700, SCAN_CUT - 700, SCAN_CUT - 100, SCAN_CUT - 5)
    for position in positions:
        prefix = "z" * position
        quoted = prefix + '{"api_key": "' + quoted_value + '"}' + tail
        out.append(("quoted-space", quoted))
        escaped = prefix + '{"api_key": "abc\\"' + ("synthetic " * 8000) + '"}' + tail
        out.append(("quoted-escaped", escaped))
        folded = (
            prefix
            + "Authorization: Bearer synthetic_one\n  second_two "
            + ("y" * 70000)
        )
        out.append(("auth-folded", folded))
        digest = (
            prefix
            + (
                'Authorization: Digest username="synthetic", realm="r", '
                'response="' + "deadbeef" * 100 + '"'
            )
            + tail
        )
        out.append(("auth-digest", digest))
        url = prefix + "https://user:" + ("syntheticpass" * 4000) + "@host.example/x"
        out.append(("url-userinfo", url))
    return out


@pytest.mark.parametrize("limit", [800, 16384, 65025])
def test_bounded_redaction_matches_whole_over_the_gap_constructs(limit: int) -> None:
    for label, text in _gap_boundary_corpus():
        whole = redact_sensitive_error_text(text)
        bounded = redact_sensitive_error_text_bounded(text, limit)
        assert _prefix_equivalent(bounded, whole, limit), (label, limit)
        capped = bounded[:limit]
        for secret in (
            "synthetic secret",
            "synthetic_one",
            "deadbeef",
            "syntheticpass",
        ):
            if secret in text[:limit] or secret in text:
                # The secret may only appear in the output if the whole-body
                # reference itself kept it at that position -- and it does not.
                assert secret not in capped, (label, limit, secret)


def test_a_quoted_value_spanning_the_cut_is_redacted_within_the_cap() -> None:
    body = (
        '{"error":{"message":"bad"}} '
        + '{"api_key": "'
        + ("first_part " * 20000)
        + '"}'
    )
    whole = redact_sensitive_error_text(body)
    bounded = redact_sensitive_error_text_bounded(body, 800)
    assert bounded[:800] == whole[:800]
    assert "first_part" not in bounded[:800]
