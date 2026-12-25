"""R05: the redaction prefilters stay necessary conditions for non-ASCII text.

Python's ``re.IGNORECASE`` folds two non-ASCII look-alikes onto ASCII letters
-- U+0130/U+0131 (dotted/dotless I) onto ``i`` and U+017F (long s) onto ``s``
-- and ``str.lower()`` does not. The keyword and token-shape prefilters added
in #544 tested ``text.lower()``, so a credential spelled with a look-alike was
skipped by a prefilter the regex would have matched: v8.96.14 left a
long-s ``password=FAKE_VALUE`` readable where v8.96.4 redacted it.

The oracle here is the regex itself: the reference redactor is the same module
with every prefilter disabled. Synthetic ``FAKE_VALUE`` credentials only.
"""

import contextlib
import json
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from my_claude_code.core import diagnostics
from my_claude_code.core.anthropic.errors import anthropic_error_payload
from my_claude_code.core.diagnostics import (
    format_user_error_preview,
    redact_sensitive_error_text,
    redact_sensitive_error_text_bounded,
    register_sensitive_values,
    reset_sensitive_values,
    safe_exception_message,
)
from my_claude_code.core.gemini_api.errors import gemini_error_payload
from my_claude_code.core.openai_common.errors import openai_error_payload
from my_claude_code.core.wire_capture import (
    redact_json_text_bounded,
    redact_wire_value,
)

SUFFIX = "FAKE_VALUE_abcdefghijklmnop"
SCAN_CUT = diagnostics._REDACT_PREFIX_SCAN_CHARS

#: The non-ASCII look-alikes ``re.IGNORECASE`` folds onto ASCII letters while
#: ``str.lower()`` does not: dotted capital I, dotless small i, long s.
DOTTED_I = chr(0x0130)
DOTLESS_I = chr(0x0131)
LONG_S = chr(0x017F)

#: The shipped prefilters, kept before any test swaps in the reference tuple.
_SHIPPED_PREFILTERS = diagnostics._PASS_PREFILTERS


@contextlib.contextmanager
def _prefilters_disabled() -> Iterator[None]:
    """The unconditional redactor: the reference the prefilters must match."""

    diagnostics._PASS_PREFILTERS = (None,) * len(_SHIPPED_PREFILTERS)
    try:
        yield
    finally:
        diagnostics._PASS_PREFILTERS = _SHIPPED_PREFILTERS


def _reference(fn: Callable[..., str], *args: Any) -> str:
    with _prefilters_disabled():
        return fn(*args)


# ------------------------------------------------------- regressed corpus --

#: The 11 keyword-led rows and 11 token-shape rows the v8.96.4 vs v8.96.14
#: differential regressed (a fold look-alike in the only keyword of the text).
_REGRESSED_FOLD_ROWS: tuple[tuple[str, str, str], ...] = (
    ("kw-dotted-api-key", f"ap{DOTTED_I}_key={SUFFIX}", f"ap{DOTTED_I}_key=<redacted>"),
    (
        "kw-dotless-api-key",
        f"ap{DOTLESS_I}_key={SUFFIX}",
        f"ap{DOTLESS_I}_key=<redacted>",
    ),
    (
        "kw-dotted-api-dash",
        f"ap{DOTTED_I}-key={SUFFIX}",
        f"ap{DOTTED_I}-key=<redacted>",
    ),
    (
        "kw-dotless-api-dash",
        f"ap{DOTLESS_I}-key={SUFFIX}",
        f"ap{DOTLESS_I}-key=<redacted>",
    ),
    ("kw-dotted-apikey", f"ap{DOTTED_I}key={SUFFIX}", f"ap{DOTTED_I}key=<redacted>"),
    (
        "kw-dotless-apikey",
        f"ap{DOTLESS_I}key={SUFFIX}",
        f"ap{DOTLESS_I}key=<redacted>",
    ),
    (
        "kw-client-long-s-secret",
        f"client_{LONG_S}ecret={SUFFIX}",
        f"client_{LONG_S}ecret=<redacted>",
    ),
    (
        "kw-client-long-s-secret-dash",
        f"client-{LONG_S}ecret={SUFFIX}",
        f"client-{LONG_S}ecret=<redacted>",
    ),
    ("kw-long-s-secret", f"{LONG_S}ecret={SUFFIX}", f"{LONG_S}ecret=<redacted>"),
    (
        "kw-first-long-s-password",
        f"pa{LONG_S}sword={SUFFIX}",
        f"pa{LONG_S}sword=<redacted>",
    ),
    (
        "kw-second-long-s-password",
        f"pas{LONG_S}word={SUFFIX}",
        f"pas{LONG_S}word=<redacted>",
    ),
    ("shape-long-s-sk", f"x {LONG_S}k-{SUFFIX} y", "x <redacted> y"),
    ("shape-dotted-nvapi", f"x nvap{DOTTED_I}-{SUFFIX} y", "x <redacted> y"),
    ("shape-dotless-nvapi", f"x nvap{DOTLESS_I}-{SUFFIX} y", "x <redacted> y"),
    ("shape-long-s-gsk", f"x g{LONG_S}k_{SUFFIX} y", "x <redacted> y"),
    ("shape-dotted-github", f"x g{DOTTED_I}thub_pat_{SUFFIX} y", "x <redacted> y"),
    ("shape-dotless-github", f"x g{DOTLESS_I}thub_pat_{SUFFIX} y", "x <redacted> y"),
    ("shape-dotted-aiza", f"x A{DOTTED_I}za{SUFFIX} y", "x <redacted> y"),
    ("shape-dotless-aiza", f"x A{DOTLESS_I}za{SUFFIX} y", "x <redacted> y"),
    ("shape-long-s-csk", f"x c{LONG_S}k-{SUFFIX} y", "x <redacted> y"),
    ("shape-dotted-xai", f"x xa{DOTTED_I}-{SUFFIX} y", "x <redacted> y"),
    ("shape-dotless-xai", f"x xa{DOTLESS_I}-{SUFFIX} y", "x <redacted> y"),
)

#: The five samples the audit recorded, verbatim (escaped look-alikes).
_AUDIT_SAMPLES: tuple[tuple[str, str, str], ...] = (
    (
        "audit-sample-password",
        f"pa{LONG_S}{LONG_S}word=FAKE_VALUE",
        f"pa{LONG_S}{LONG_S}word=<redacted>",
    ),
    ("audit-sample-secret", f"{LONG_S}ecret=FAKE_VALUE", f"{LONG_S}ecret=<redacted>"),
    (
        "audit-sample-api-key",
        f"ap{DOTTED_I}_key=FAKE_VALUE",
        f"ap{DOTTED_I}_key=<redacted>",
    ),
    ("audit-sample-sk", f"{LONG_S}k-abcdefgh1234", "<redacted>"),
    (
        "audit-sample-aiza",
        f"A{DOTTED_I}zaabcdefghijklmnopqrstuv",
        "<redacted>",
    ),
)

#: 27 ASCII controls: the same families spelled in ASCII, plus two prose lines
#: that must stay byte-identical (false-positive controls).
_ASCII_CONTROLS: tuple[tuple[str, str, str], ...] = (
    ("ascii-api_key", f"api_key={SUFFIX}", "api_key=<redacted>"),
    ("ascii-api-key", f"api-key={SUFFIX}", "api-key=<redacted>"),
    ("ascii-apikey", f"apikey={SUFFIX}", "apikey=<redacted>"),
    ("ascii-API_KEY", f"API_KEY={SUFFIX}", "API_KEY=<redacted>"),
    ("ascii-access_token", f"access_token={SUFFIX}", "access_token=<redacted>"),
    ("ascii-access-token", f"access-token={SUFFIX}", "access-token=<redacted>"),
    ("ascii-refresh_token", f"refresh_token={SUFFIX}", "refresh_token=<redacted>"),
    ("ascii-refresh-token", f"refresh-token={SUFFIX}", "refresh-token=<redacted>"),
    ("ascii-token", f"token={SUFFIX}", "token=<redacted>"),
    ("ascii-client_secret", f"client_secret={SUFFIX}", "client_secret=<redacted>"),
    (
        "ascii-client-secret",
        f"client-secret={SUFFIX}",
        "client-secret=<redacted>",
    ),
    ("ascii-secret", f"secret={SUFFIX}", "secret=<redacted>"),
    ("ascii-password", f"password={SUFFIX}", "password=<redacted>"),
    ("ascii-TOKEN", f"TOKEN={SUFFIX}", "TOKEN=<redacted>"),
    ("ascii-Password", f"Password: {SUFFIX}", "Password: <redacted>"),
    ("ascii-sk", f"x sk-{SUFFIX} y", "x <redacted> y"),
    ("ascii-nvapi", f"x nvapi-{SUFFIX} y", "x <redacted> y"),
    ("ascii-hf", f"x hf_{SUFFIX} y", "x <redacted> y"),
    ("ascii-gsk", f"x gsk_{SUFFIX} y", "x <redacted> y"),
    ("ascii-github_pat", f"x github_pat_{SUFFIX} y", "x <redacted> y"),
    ("ascii-ghp", "x ghp_FAKEVALUEabcdefgh y", "x <redacted> y"),
    ("ascii-AIza", f"x AIza{SUFFIX} y", "x <redacted> y"),
    ("ascii-csk", f"x csk-{SUFFIX} y", "x <redacted> y"),
    ("ascii-xai", f"x xai-{SUFFIX} y", "x <redacted> y"),
    ("ascii-fw", f"x fw_{SUFFIX} y", "x <redacted> y"),
    ("prose-tokens", "max_tokens=1024 tokens=512", "max_tokens=1024 tokens=512"),
    (
        "prose-no-assignment",
        "the secret of the password reset is not shown",
        "the secret of the password reset is not shown",
    ),
)

_ALL_ROWS = (
    _REGRESSED_FOLD_ROWS
    + _AUDIT_SAMPLES
    + tuple(
        (f"audit-verbatim-{case_id}", text, expected)
        for case_id, text, expected in _AUDIT_SAMPLES
    )
    + _ASCII_CONTROLS
)


def test_the_corpus_has_the_documented_counts() -> None:
    """Anti-vacuity: 27 regressed rows, 5 audit samples, 27 ASCII controls."""

    assert len(_REGRESSED_FOLD_ROWS) + len(_AUDIT_SAMPLES) == 27
    assert len(_AUDIT_SAMPLES) == 5
    assert len(_ASCII_CONTROLS) == 27


@pytest.mark.parametrize(
    ("text", "expected"),
    [(text, expected) for _case_id, text, expected in _ALL_ROWS],
    ids=[case_id for case_id, _text, _expected in _ALL_ROWS],
)
def test_folded_credentials_are_redacted_like_the_unconditional_reference(
    text: str, expected: str
) -> None:
    reference = _reference(redact_sensitive_error_text, text)
    cleaned = redact_sensitive_error_text(text)
    assert cleaned == reference
    assert cleaned == expected


# ------------------------------------- necessary-condition soundness proof --


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            f"{LONG_S}ecret of the password is not written",
            f"{LONG_S}ecret of the password is not written",
        ),
        (
            f"pa{LONG_S}sword reset is not shown",
            f"pa{LONG_S}sword reset is not shown",
        ),
        ("max_tokens=1024 tokens=512", "max_tokens=1024 tokens=512"),
        (f"x {LONG_S}k- short y", f"x {LONG_S}k- short y"),
        ("sha256 deadbeef" + "0" * 56, "sha256 deadbeef" + "0" * 56),
    ],
)
def test_folded_false_positive_controls_are_unchanged(text: str, expected: str) -> None:
    assert redact_sensitive_error_text(text) == expected


#: One text each pattern matches; its fold variants must never be skipped by
#: the paired prefilter.
_PASS_SEEDS: tuple[str, ...] = (
    'api_key="FAKE abc"',
    "authorization: Bearer FAKEVALUE",
    "https://user:FAKEVALUE@host.example/path",
    "password=FAKEVALUE",
    "bearer FAKEVALUE",
    "sk-FAKEVALUE1234",
    "ya29.FAKEVALUE1234567890",
    "AKIAA1B2C3D4E5F6G7H8",
    "eyJFAKEVALUE1234.eyJFAKEVALUE5678.FAKEVALUE",
)

#: The non-ASCII characters Python's ``re.IGNORECASE`` folds onto an ASCII
#: letter where ``str.lower()`` does not.
_IGNORECASE_ONLY_FOLDS: dict[str, tuple[str, ...]] = {
    "i": (DOTTED_I, DOTLESS_I),
    "s": (LONG_S,),
}


def _fold_and_case_variants(seed: str) -> list[str]:
    variants: list[str] = []
    for index, char in enumerate(seed):
        if not char.isascii():
            continue
        alternatives: list[str] = list(_IGNORECASE_ONLY_FOLDS.get(char.lower(), ()))
        if char.isalpha():
            swapped = char.swapcase()
            if swapped != char:
                alternatives.append(swapped)
        variants.extend(seed[:index] + alt + seed[index + 1 :] for alt in alternatives)
    return variants


def test_prefilters_are_necessary_conditions_of_their_patterns() -> None:
    pairs = list(
        zip(
            diagnostics._SECRET_TEXT_REPLACEMENTS,
            diagnostics._PASS_PREFILTERS,
            strict=True,
        )
    )
    assert len(pairs) == 9
    corpus: list[str] = list(_PASS_SEEDS)
    corpus.extend(text for _case_id, text, _expected in _ALL_ROWS)
    for seed in _PASS_SEEDS:
        variants = _fold_and_case_variants(seed)
        assert variants, (seed, "no fold/case variant generated")
        corpus.extend(variants)
    matched_any = 0
    for (pattern, _replacement), prefilter in pairs:
        if prefilter is None:
            continue
        for text in corpus:
            if pattern.search(text) is None:
                continue
            matched_any += 1
            assert prefilter(text), (pattern.pattern[:70], text)
    assert matched_any > 0


# -- bounded and structured paths inherit the same necessary condition ------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"pa{LONG_S}{LONG_S}word=FAKE_VALUE", f"pa{LONG_S}{LONG_S}word=<redacted>"),
        (f"{LONG_S}ecret=FAKE_VALUE", f"{LONG_S}ecret=<redacted>"),
        (f"ap{DOTTED_I}_key=FAKE_VALUE", f"ap{DOTTED_I}_key=<redacted>"),
        (f"{LONG_S}k-abcdefgh1234", "<redacted>"),
        (f"A{DOTTED_I}zaabcdefghijklmnopqrstuv", "<redacted>"),
        (
            f'x client_{LONG_S}ecret="FAKE_VALUE with space" y',
            f'x client_{LONG_S}ecret="<redacted>" y',
        ),
        (
            f'{{"error": "upstream pa{LONG_S}{LONG_S}word=FAKE_VALUE"}}',
            f'{{"error": "upstream pa{LONG_S}{LONG_S}word=<redacted>"}}',
        ),
    ],
)
def test_folded_keywords_survive_a_round_trip_through_the_structured_wire_path(
    text: str, expected: str
) -> None:
    value = {"error": text}
    cleaned = redact_wire_value(value)
    reference = _reference(redact_wire_value, value)
    assert cleaned == reference
    assert cleaned == {"error": expected}
    if "FAKE_VALUE" not in expected:
        assert "FAKE_VALUE" not in json.dumps(cleaned)
    whole = json.dumps(cleaned, default=str)
    reference_whole = json.dumps(reference, default=str)
    for limit in (1, 5, 40, 200, len(whole), len(whole) + 10):
        bounded = redact_json_text_bounded(value, limit=limit)
        assert _prefix_equivalent(bounded, whole, limit), (text, limit)
        assert bounded[:limit] == reference_whole[:limit], (text, limit)


def _prefix_equivalent(bounded: str, whole: str, limit: int) -> bool:
    if len(whole) <= limit:
        return bounded == whole
    return len(bounded) > limit and bounded[:limit] == whole[:limit]


_FILLER = "word " * (SCAN_CUT // 4)
_MID_FOLD = (
    f"x pa{LONG_S}sword=FAKE_VALUE y {LONG_S}ecret=FAKE_VALUE {LONG_S}k-FAKEVALUE1234"
)
_BOUNDED_CASES: dict[str, str] = {
    "short": _MID_FOLD,
    "prefix": "head " + _MID_FOLD + " " + _FILLER,
    "tail-marker": (
        "head "
        + _MID_FOLD
        + " "
        + "z" * (SCAN_CUT - 600)
        + f" {LONG_S}ecret=FAKE_VALUE "
        + _FILLER
    ),
    "crossing": ("b" * (SCAN_CUT - 20) + " password=FAKE_VALUE_CROSSING " + _FILLER),
}


@pytest.mark.parametrize("case", ["short", "prefix", "tail-marker", "crossing"])
def test_bounded_folded_cases_equal_the_reference_prefix(case: str) -> None:
    text = _BOUNDED_CASES[case]
    if case != "short":
        assert len(text) > SCAN_CUT, "a bounded case must exceed the scan cut"
    reference_whole = _reference(redact_sensitive_error_text, text)
    bounded = redact_sensitive_error_text_bounded(text, 800)
    assert bounded[:800] == reference_whole[:800]
    assert "FAKE_VALUE" not in bounded[:800]
    if case == "crossing":
        # The ASCII credential that straddles the 64 KiB cut stays masked too.
        assert "password=" not in bounded[:800]


def test_registered_values_still_masked_and_folded_plain_text_uses_the_reference() -> (
    None
):
    reset_sensitive_values()
    quoted = 'ses_"quote"FAKE_1234567890'
    broken = "session-prefix token=FAKE_REG_VALUE suffix"
    try:
        register_sensitive_values((quoted,))
        for text in (
            f"raw {quoted} here",
            json.dumps({"error": f"bad {quoted}"}),
            json.dumps({"error": f"bad {quoted}"}, ensure_ascii=False),
        ):
            cleaned = redact_sensitive_error_text(text)
            assert quoted not in cleaned
            assert '"quote"' not in cleaned
            assert "<redacted>" in cleaned
        register_sensitive_values((broken,))
        assert (
            redact_sensitive_error_text(f"upstream echoed {broken} end")
            == "upstream echoed <redacted> end"
        )
        folded_text = f"pa{LONG_S}{LONG_S}word=FAKE_VALUE next {quoted}"
        cleaned = redact_sensitive_error_text(folded_text)
        assert cleaned == _reference(redact_sensitive_error_text, folded_text)
        assert cleaned == f"pa{LONG_S}{LONG_S}word=<redacted> next <redacted>"
        assert "FAKE_VALUE" not in cleaned
        assert quoted not in cleaned
    finally:
        reset_sensitive_values()


def test_error_doors_mask_a_folded_credential() -> None:
    message = (
        f"upstream rejected pa{LONG_S}{LONG_S}word=FAKE_VALUE "
        f"and {LONG_S}ecret=FAKE_VALUE"
    )

    def safe(text: str) -> str:
        return safe_exception_message(RuntimeError(text))

    def preview(text: str) -> str:
        return format_user_error_preview(RuntimeError(text))

    def anthropic(text: str) -> str:
        payload = anthropic_error_payload(
            error_type="invalid_request_error", message=text
        )
        return str(payload["error"]["message"])

    def openai(text: str) -> str:
        payload = openai_error_payload(message=text, error_type="invalid_request_error")
        return str(payload["error"]["message"])

    def gemini(text: str) -> str:
        payload = gemini_error_payload(message=text, code=400)
        return str(payload["error"]["message"])

    for door in (safe, preview, anthropic, openai, gemini):
        cleaned = door(message)
        assert cleaned == _reference(door, message)
        assert "FAKE_VALUE" not in cleaned
        assert cleaned.count("<redacted>") == 2
