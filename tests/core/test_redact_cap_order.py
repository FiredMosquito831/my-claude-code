"""The upstream-try cap now runs before the redaction, byte for byte.

``redact_try_body`` redacted the whole upstream body and only then kept its
first 800 characters. ``redact_sensitive_error_text`` is seven regex passes
over the input, so a 4 MB error body (a gateway echoing the request, a proxy
error page) cost 1.95 s on the event loop to produce characters that were
discarded (hot-path cliff 4, measured at 8.86.2).

The text path now redacts a 64 KiB prefix when the result provably agrees
with the whole body's for every character that survives the cap, and falls
back to the whole body whenever the cut could land inside a credential (a
match running to the cut, a credential keyword or token prefix in the tail
window, or an unbroken token run longer than any keyword construct). The
tests below hold the new output against the pre-change implementation:
identical for every body under the bound, identical for the over-bound
corpora including secrets near the cut, and the fast path reads no more than
the prefix. The structured (JSON / mapping) branches are untouched, so their
bytes are the old code's by construction.
"""

import json
import time

from my_claude_code.core import diagnostics
from my_claude_code.core.diagnostics import redact_sensitive_error_text
from my_claude_code.core.upstream_ladder import redact_try_body
from my_claude_code.core.wire_capture import redact_wire_value

_SCAN_BOUND = 64 * 1024


def _old_redact_try_body(body: object, limit: int) -> tuple[str | None, bool]:
    """``redact_try_body`` immediately before this change, verbatim."""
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
    elif isinstance(body, dict | list | tuple):
        cleaned = json.dumps(redact_wire_value(body), default=str)
    else:
        cleaned = redact_sensitive_error_text(str(body))
    if limit > 0 and len(cleaned) > limit:
        return cleaned[:limit] + "…", True
    return cleaned, False


def _assert_unchanged(body: object) -> tuple[str | None, bool]:
    old = _old_redact_try_body(body, 800)
    new = redact_try_body(body, 800)
    assert new == old
    return new


def test_small_bodies_are_byte_identical() -> None:
    for body in (
        None,
        "",
        "   ",
        "the quick brown fox " * 50,
        "x" * 100 + " sk-abcdef1234567890 " + "y" * 100,
        "<html><body>error " * 100 + "</body></html>",
        json.dumps({"error": "denied", "api_key": "nvapi-plaintext"}),
        {"api_key": "nvapi-plaintext", "detail": "sk-abcdef1234567890"},
        ["sk-abcdef1234567890", {"token": "nvapi-plaintext"}],
        12345,
    ):
        _assert_unchanged(body)


def test_over_the_scan_bound_is_byte_identical() -> None:
    prose = ("the quick brown fox jumps over a lazy dog " * 100_000)[: 4 * 1024 * 1024]
    html = ("<div class='x'><span>error</span></div>" * 120_000)[: 4 * 1024 * 1024]
    json_body = json.dumps({"error": "y" * (1024 * 1024)})
    mapping = {"error": "y" * (200 * 1024)}
    for body in (prose, html, json_body, mapping):
        _assert_unchanged(body)


def test_secrets_at_any_position_redact_the_same() -> None:
    for position in (
        100,
        63_000,
        64 * 1024 - 20,
        65_000,
        70_000,
        4 * 1024 * 1024 - 100,
    ):
        body = "x" * position + " sk-abcdef1234567890 " + "x" * 200_000
        text, truncated = _assert_unchanged(body)
        assert truncated is True
        assert text is not None
        assert "sk-abcdef1234567890" not in text
    for position in (100, 63_000, 70_000):
        body = json.dumps(
            {"error": "x" * position + " sk-abcdef1234567890 " + "y" * 200_000}
        )
        text, _truncated = _assert_unchanged(body)
        assert text is not None
        assert "sk-abcdef1234567890" not in text


def test_a_credential_straddling_the_cut_redacts_the_same() -> None:
    """Every shape that could be cut in half: the guard must fall back."""
    cut = 64 * 1024
    bodies = [
        'authorization: "' + "A" * 200_000 + '" tail',
        'api_key="' + "B" * 200_000 + '"',
        "bearer " + "C" * 200_000 + " tail",
        "token: " + "D" * 200_000,
        "x" * (cut - 10) + "sk-" + "e" * 100 + "!",
        "x" * (cut - 5) + "AKIA" + "F" * 100 + "!",
        "x" * (cut - 5) + "ya29." + "G" * 100 + "!",
        "x" * (cut - 5) + "eyJ" + "H" * 100 + ".I" * 50 + "." + "J" * 50,
        "x" * (cut - 3) + "sk-" + "k" * 100,
        "x" * (cut - 20) + 'authorization: "Z' + "L" * 200,
        "x" * (cut - 2) + "ghp_" + "M" * 100,
        ("word " * 14_000) + 'authorization: "' + "P" * 200_000 + '"',
    ]
    for body in bodies:
        text, _truncated = _assert_unchanged(body)
        assert text is not None
        # No long run of the credential body survives the cap.
        for run in (
            "A" * 200,
            "B" * 200,
            "C" * 200,
            "D" * 200,
            "e" * 100,
            "F" * 100,
            "G" * 100,
            "H" * 100,
            "k" * 100,
            "L" * 200,
            "M" * 100,
            "P" * 200,
        ):
            assert run not in text


def test_the_fast_path_reads_only_a_bounded_prefix() -> None:
    body = ("the quick brown fox jumps over a lazy dog " * 100_000)[: 4 * 1024 * 1024]
    started = time.perf_counter()
    redacted = diagnostics.redact_sensitive_error_text_bounded(body, 800)
    bounded_ms = (time.perf_counter() - started) * 1000
    # The fast path returns the redacted prefix -- longer than the caller's
    # 800-character cap, so the same truncation decision is reached -- and
    # never the whole 4 MB body. The fallback returns the whole body redacted.
    assert 800 < len(redacted) <= _SCAN_BOUND

    started = time.perf_counter()
    text, truncated = redact_try_body(body, 800)
    elapsed_ms = (time.perf_counter() - started) * 1000

    assert truncated is True
    assert text is not None
    assert bounded_ms < 750, f"4 MB body took {bounded_ms:.0f} ms"
    assert elapsed_ms < 750, f"4 MB body took {elapsed_ms:.0f} ms"


def test_a_secret_past_the_cap_never_reaches_the_output() -> None:
    body = "x" * (4 * 1024 * 1024 - 100) + " sk-abcdef1234567890 " + "y" * 50
    text, truncated = _assert_unchanged(body)
    assert truncated is True
    assert text is not None
    assert "sk-abcdef1234567890" not in text
