"""R05 hardening: wire-capture credential key names match Unicode look-alikes.

Pre-existing since #206 and outside the R05 regression: ``_is_secret_key``
tested ``key.lower()`` against ``_SECRET_KEY_SUBSTRINGS`` / ``_SECRET_KEY_EXACT``,
while the value-shape patterns match with ``re.IGNORECASE``. Python's
``re.IGNORECASE`` folds U+0130/U+0131 (dotted/dotless I) onto ``i`` and
U+017F (long s) onto ``s``; ``str.lower()`` does not. A JSON key spelled
with a dotted-I ``api_key`` or a long-s ``secret`` was therefore not
classified as a credential field.

The lists, the ASCII key behaviour and every unrelated key stay unchanged:
ASCII keys keep the ``.lower()`` fast path, non-ASCII keys match the same two
lists through the regex engine. Synthetic ``FAKE_VALUE`` values only.
"""

import json

import pytest

from my_claude_code.core import wire_capture
from my_claude_code.core.wire_capture import (
    REDACTED,
    _is_secret_key,
    redact_json_text_bounded,
    redact_wire_value,
)

DOTTED_I = chr(0x0130)
DOTLESS_I = chr(0x0131)
LONG_S = chr(0x017F)
KELVIN = chr(0x212A)

#: The key lists exactly as #206 wrote them; this hardening does not edit them.
_ORIGINAL_SUBSTRINGS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "api-key",
    "authorization",
    "auth_token",
    "authtoken",
    "access_token",
    "refresh_token",
    "id_token",
    "bearer",
    "secret",
    "password",
    "passwd",
    "credential",
    "private_key",
    "session_key",
    "cookie",
)
_ORIGINAL_EXACT = frozenset({"key", "token", "auth", "authentication"})


def _legacy_is_secret_key(key: str) -> bool:
    """The pre-hardening ``.lower()`` classification (the differential oracle)."""

    lowered = key.lower()
    if lowered in wire_capture._SECRET_KEY_EXACT:
        return True
    return any(marker in lowered for marker in wire_capture._SECRET_KEY_SUBSTRINGS)


def test_the_key_lists_are_unchanged() -> None:
    assert tuple(wire_capture._SECRET_KEY_SUBSTRINGS) == _ORIGINAL_SUBSTRINGS
    assert wire_capture._SECRET_KEY_EXACT == _ORIGINAL_EXACT


# ------------------------------------------------- ASCII corpus (unchanged) --

_ASCII_FAMILIES: tuple[str, ...] = (
    *_ORIGINAL_SUBSTRINGS,
    *sorted(_ORIGINAL_EXACT),
    "apiKey",
    "X-Api-Key",
    "x-api-key",
    "nvidia-api-key",
    "authToken",
    "accessToken",
    "refreshToken",
    "idToken",
    "client_secret",
    "client-secret",
    "Bearer",
    "Authorization",
)

_ASCII_UNRELATED: tuple[str, ...] = (
    "model",
    "messages",
    "max_tokens",
    "tokens",
    "top_tokens",
    "route_key",
    "key_id",
    "keyboard",
    "prompt_cache_key",
    "monkey",
    "session",
    "session_id",
    "author",
    "author_id",
    "description",
    "note",
    "name",
    "input",
    "tools",
    "stream",
    "temperature",
    "metadata",
    "user",
    "tokenizer",
    "token_count",
    "cookbook",
)


def _ascii_corpus() -> list[str]:
    corpus: list[str] = []
    for word in _ASCII_FAMILIES + _ASCII_UNRELATED:
        corpus.extend({word, word.lower(), word.upper(), word.title(), word.swapcase()})
    return sorted(corpus)


def test_ascii_key_classification_is_byte_identical_to_the_legacy_rule() -> None:
    corpus = _ascii_corpus()
    assert all(key.isascii() for key in corpus)
    assert len(corpus) > 150
    for key in corpus:
        assert _is_secret_key(key) == _legacy_is_secret_key(key), key


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("api_key", True),
        ("apiKey", True),
        ("X-Api-Key", True),
        ("authorization", True),
        ("client_secret", True),
        ("password", True),
        ("bearer", True),
        ("cookie", True),
        ("auth_token", True),
        ("refresh_token", True),
        ("key", True),
        ("TOKEN", True),
        ("authentication", True),
        ("max_tokens", False),
        ("tokens", False),
        ("route_key", False),
        ("prompt_cache_key", False),
        ("author", False),
        ("session_id", False),
        ("description", False),
    ],
)
def test_ascii_control_keys_keep_their_classification(key: str, expected: bool) -> None:
    assert _is_secret_key(key) is expected
    assert _legacy_is_secret_key(key) is expected


# --------------------------------- folded keys (the hardening: now secret) --


@pytest.mark.parametrize(
    "key",
    [
        f"ap{DOTTED_I}_key",
        f"ap{DOTLESS_I}_key",
        f"ap{DOTTED_I}key",
        f"ap{DOTLESS_I}key",
        f"ap{DOTTED_I}-key",
        f"ap{DOTLESS_I}-key",
        f"author{DOTTED_I}zation",
        f"author{DOTLESS_I}zation",
        f"acce{LONG_S}s_token",
        f"refre{LONG_S}h_token",
        f"{DOTTED_I}d_token",
        f"{DOTLESS_I}d_token",
        f"client_{LONG_S}ecret",
        f"{LONG_S}ecret",
        f"pa{LONG_S}sword",
        f"pas{LONG_S}word",
        f"pa{LONG_S}swd",
        f"credent{DOTTED_I}al",
        f"pr{DOTTED_I}vate_key",
        f"{LONG_S}ession_key",
        f"sess{DOTTED_I}on_key",
        f"cook{DOTTED_I}e",
        f"authent{DOTTED_I}cation",
        f"authenticat{DOTLESS_I}on",
    ],
)
def test_folded_key_names_are_classified_as_credential_fields(key: str) -> None:
    assert not key.isascii()
    assert _legacy_is_secret_key(key) is False
    assert _is_secret_key(key) is True


# ---------------------------------- false-positive controls (unchanged) --


@pytest.mark.parametrize(
    "key",
    [
        "déscription",
        "naïve_note",
        "café",
        "résumé_key",
        "tokén",
        "passwörd",
        f"pa{LONG_S}{LONG_S}phrase",
        "max_ﬁtokens",
        chr(0xFF54) + "oken",
        "ключ",
        f"naïve_{LONG_S}ession",
    ],
)
def test_unrelated_non_ascii_keys_are_classified_as_before(key: str) -> None:
    assert not key.isascii()
    assert _legacy_is_secret_key(key) is False
    assert _is_secret_key(key) is False


def test_kelvin_sign_was_already_folded_by_lower() -> None:
    """Kelvin is not a gap: ``str.lower`` maps it onto ``k`` already."""

    for key in (f"api_{KELVIN}ey", f"{KELVIN}ey"):
        assert _legacy_is_secret_key(key) is True
        assert _is_secret_key(key) is True


# ------------------------- structured wire-capture round trip (the leak) --


@pytest.mark.parametrize(
    "key",
    [
        f"ap{DOTTED_I}_key",
        f"ap{DOTLESS_I}_key",
        f"{LONG_S}ecret",
        f"pa{LONG_S}sword",
        f"client_{LONG_S}ecret",
        f"refre{LONG_S}h_token",
        f"authent{DOTTED_I}cation",
    ],
)
def test_structured_wire_capture_redacts_folded_key_values(key: str) -> None:
    value = {"model": "synthetic", "nested": {key: "FAKE_VALUE", "note": "kept"}}
    expected = {
        "model": "synthetic",
        "nested": {key: REDACTED, "note": "kept"},
    }
    redacted = redact_wire_value(value)
    assert redacted == expected
    assert _is_secret_key(key) is True
    whole = json.dumps(expected, default=str)
    for limit in (1, 10, 40, len(whole), len(whole) + 10):
        bounded = redact_json_text_bounded(value, limit=limit)
        if len(whole) <= limit:
            assert bounded == whole
        else:
            assert len(bounded) > limit
            assert bounded[:limit] == whole[:limit]


def test_unrelated_folded_keys_keep_value_shape_redaction() -> None:
    assert redact_wire_value({"déscription": "sk-FAKEVALUE12345678"}) == {
        "déscription": REDACTED
    }
    assert redact_wire_value({"naïve_note": "plain note"}) == {
        "naïve_note": "plain note"
    }
