"""Record the outbound request body actually handed to a provider SDK.

The dashboard used to report the *client's* numbers: ``max_tokens`` and the
tool count were read off the inbound Anthropic request before routing, before
the output-token budget, before every provider postprocessor. A client asking
for 64,000 tokens against a model capped at 16,384 was logged as 64,000, and
four separate investigations chased a request builder that was working fine.

This module closes that gap the same way credential attribution and stream
recovery close theirs: the API boundary installs one mutable collector for the
life of a request, and the provider writes into it from the commit boundary --
the last statement before the body crosses into the SDK, after every mutation
the body will ever see. Mutating one shared object stays visible through any
number of context copies, which a ``ContextVar`` holding an immutable value
would not be.

Two rules govern what is stored:

* **No prompt text.** Message and system content is reduced to structure
  (roles, block types, character counts). The prompt is already captured once,
  behind a "View" control; duplicating it here would inflate a 163 MB database
  for no new information.
* **No credentials, ever.** Bodies can carry keys in ``extra_body``, in a
  provider-specific auth field, or inside a header-ish blob. Redaction is by
  key *name* and by value *shape*, and it is applied to the whole tree.

A third rule was added once the first measurement came in: **the size cap may
only cost structure, never a knob.** The old writer serialised with
``sort_keys=True`` and cut the resulting string at 8,000 characters, so a
Claude Code request with ~59 tools spent its whole budget inside ``tools`` and
every alphabetically later key fell off the end -- ``reasoning_effort``
survived in **0 of 212** truncated bodies stored in one day, and what remained
was a cut JSON string no reader could parse. Now every non-content key is
emitted whole and first; only ``messages``/``tools`` degrade, to counts and
names; and the output always parses as JSON.
"""

import hashlib
import hmac
import json
import re
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from json.encoder import encode_basestring_ascii
from typing import Any

from my_claude_code.core.diagnostics import (
    redact_sensitive_error_text,
    redact_sensitive_error_text_bounded,
)
from my_claude_code.core.reasoning import ReasoningAdaptation, ReasoningAdaptationKind

# Default bound on the stored JSON per attempt. It bounds the *message and
# tool structure* only: every other key is stored whole regardless, because a
# cut knob is exactly the defect this cap used to cause. Small enough that
# 65,000 attempt rows stay a rounding error next to the prompt blobs.
# ``config.constants.REQUEST_LOG_WIRE_BODY_MAX_CHARS_DEFAULT`` mirrors this
# number for the settings layer -- ``core`` may not import ``config`` -- and
# ``tests/core/test_wire_capture.py`` pins the two together.
DEFAULT_WIRE_BODY_MAX_CHARS = 8_000

# How many characters of one tool call's arguments the reply tally treats as
# ordinary. Measured over 400,000 real ``tool_use`` blocks from 2,233
# transcripts -- p99.99 = 46,162, max = 116,451, none above 131,072 -- while
# the smallest degenerate call measured on this machine carried 332,121. So it
# sits above every legitimate call and below every anomaly.
#
# It bounds nothing the client sees: a tool call of any size is still forwarded
# byte for byte, and nothing is truncated, refused, re-sent or repaired. The
# number decides one word in a log row -- and above it the arguments are not
# even parsed, so a broken model cannot make MCC spend the time the bound
# exists to save. ``0`` disables the bound.
# ``config.constants.REQUEST_LOG_TOOL_ARGUMENT_MAX_CHARS_DEFAULT`` mirrors this
# number for the settings layer -- ``core`` may not import ``config`` -- and
# ``tests/core/test_wire_capture.py`` pins the two together.
DEFAULT_TOOL_ARGUMENT_MAX_CHARS = 131_072

#: Longest tool name kept on one recorded call. The Anthropic protocol caps a
#: tool name at 128 characters, so this drops nothing a host may legally send;
#: it exists because the shape payload is capped at ``RESPONSE_SHAPE_MAX_CHARS``
#: and a name is structure, not an unbounded string.
MAX_TOOL_NAME_CHARS = 128

REDACTED = "<redacted>"

# A key whose *name* means its value is a credential, whatever the value looks
# like. Substring matching on purpose: providers spell the same idea
# ``api_key``, ``apiKey``, ``nvidia-api-key`` and ``X-Api-Key``.
_SECRET_KEY_SUBSTRINGS = (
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

# A bare ``token`` or ``key`` key is ambiguous -- ``max_tokens`` must survive,
# and so must a routing ``key`` -- so those are matched exactly rather than as
# substrings.
_SECRET_KEY_EXACT = frozenset({"key", "token", "auth", "authentication"})

# R05 hardening (pre-existing since #206, outside the R05 regression): the
# same two lists compiled with ``re.IGNORECASE``, for keys that are not ASCII.
# ``str.lower()`` does not fold U+0130/U+0131 (dotted/dotless I, matching
# ``i``) or U+017F (long s, matching ``s``) the way the regex engine does, so
# a look-alike key such as a dotted-I ``api_key`` or a long-s ``secret``
# escaped the substring check. ASCII keys keep the ``.lower()`` fast path,
# which is equivalent for them; only non-ASCII keys take the regex, and the
# lists themselves are unchanged.
_SECRET_KEY_EXACT_RE = re.compile(
    "(?i)(?:" + "|".join(re.escape(word) for word in sorted(_SECRET_KEY_EXACT)) + ")"
)
_SECRET_KEY_SUBSTRING_RE = re.compile(
    "(?i)(?:"
    + "|".join(re.escape(word) for word in sorted(_SECRET_KEY_SUBSTRINGS))
    + ")"
)

# Fields whose value is prompt text under some dialect. Their *structure* is
# kept; their characters are not.
_CONTENT_FIELDS = ("messages", "input", "system", "prompt", "instructions")

# Every spelling of "this request carries a reasoning instruction" across the
# dialects MCC speaks. Presence alone is not enough: an explicitly disabled
# field is the provider's way of saying reasoning was *not* requested.
_REASONING_KEYS = (
    "reasoning",
    "reasoning_effort",
    "reasoning_content",
    "thinking",
    "thinking_budget",
    "enable_thinking",
    "include_reasoning",
    "chat_template_kwargs",
    "output_config",
)

_DISABLED_VALUES = frozenset({"none", "disabled", "off", "false", "0", ""})

# A value that is nothing but a long run of hex or base64url is a credential
# often enough, and is *never* a knob worth reading, so it is redacted here on
# entropy alone.
#
# Deliberately NOT in ``core.diagnostics``: that scrubber runs over free error
# text, where a bare 64-hex run is usually a sha256 digest an operator needs to
# see. Here the values are structured -- one JSON leaf at a time, already
# stripped of prompt text -- so a whole-value match cannot swallow half a
# sentence, and the sentence it would have swallowed does not exist.
#
# Anchored whole-value on purpose. ``fullmatch`` means a session signature is
# redacted and a model id containing a hex-looking segment is not.
_ENTROPY_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # 32 or 64 hex characters: the MD5/SHA-1/SHA-256-shaped session tokens
    # several gateways mint.
    re.compile(r"[0-9a-fA-F]{32}"),
    re.compile(r"[0-9a-fA-F]{64}"),
    # A base64/base64url run of 40+ characters that carries at least one
    # digit and both cases. Prose and identifiers fail one of those three
    # tests; a random key passes all of them.
    re.compile(r"[A-Za-z0-9+/_-]{40,}={0,2}"),
)

# The shortest string that may be compared against a configured credential.
# Below this a "credential" is a placeholder ("test", "none", "changeme") and
# hashing it would redact every innocuous field that happens to repeat it.
MIN_HASHED_CREDENTIAL_CHARS = 16

# sha256 hex digests of the credentials this process is configured with.
#
# ``core`` may not import ``config``, and it must not hold a secret in memory
# either, so the digests are pushed down from the settings layer and the values
# themselves never arrive. Redaction by *shape* cannot catch a credential whose
# shape nobody published -- a custom provider's key can be any string at all --
# and a value equal to a key this proxy was configured with is a credential by
# definition, whatever it looks like and whatever key it sits under.
#
# Process-wide, so ``tests/conftest.py`` resets it between tests.
_CREDENTIAL_DIGESTS: frozenset[str] = frozenset()


def install_credential_digests(values: Iterable[str]) -> None:
    """Record sha256 digests of the configured credentials for redaction.

    The values are hashed immediately and discarded; nothing here ever logs a
    credential or a digest. Called from the settings-aware layer at startup and
    whenever configuration is reloaded.
    """
    global _CREDENTIAL_DIGESTS
    digests = {
        hashlib.sha256(value.encode("utf-8")).hexdigest()
        for value in values
        if isinstance(value, str) and len(value) >= MIN_HASHED_CREDENTIAL_CHARS
    }
    _CREDENTIAL_DIGESTS = frozenset(digests)


def reset_credential_digests() -> None:
    """Forget every configured-credential digest."""
    global _CREDENTIAL_DIGESTS
    _CREDENTIAL_DIGESTS = frozenset()


def _is_configured_credential(text: str) -> bool:
    """Whether ``text`` is exactly a credential this process was configured with."""
    if not _CREDENTIAL_DIGESTS or len(text) < MIN_HASHED_CREDENTIAL_CHARS:
        return False
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    # Constant time against every candidate, and never short-circuited on a
    # match, so the comparison leaks neither the value nor which key matched.
    matched = False
    for known in _CREDENTIAL_DIGESTS:
        matched |= hmac.compare_digest(digest, known)
    return matched


def _is_high_entropy_secret(text: str) -> bool:
    """Whether a whole value looks like a bare credential run."""
    stripped = text.strip()
    if len(stripped) < 32:
        return False
    for pattern in _ENTROPY_VALUE_PATTERNS:
        if not pattern.fullmatch(stripped):
            continue
        if pattern.pattern.startswith("[0-9a-fA-F]"):
            return True
        # The base64 rung needs the mixed-alphabet evidence; a 40-character
        # lowercase word is not a key.
        has_digit = any(character.isdigit() for character in stripped)
        has_upper = any(character.isupper() for character in stripped)
        has_lower = any(character.islower() for character in stripped)
        if has_digit and has_upper and has_lower:
            return True
    return False


def redact_string_value(text: str, *, known_ids: frozenset[str] = frozenset()) -> str:
    """Redact one structured string leaf, by exact match, entropy, then shape.

    ``known_ids`` (7.97.0) is declared data: model ids a catalogue lists. A
    value EQUAL to one of them skips the entropy rung only -- a Hugging Face id
    such as ``meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8`` is a 40+
    character run with digits and both cases, which is exactly what that rung
    exists to catch. The configured-credential match above it and the shape
    scrubber below it still run on every value, and nothing that is not an
    exact known id is treated any differently. Empty -- every caller but the
    "Everything known" view -- is the rule as it always was.
    """
    if _is_configured_credential(text):
        return REDACTED
    if text not in known_ids and _is_high_entropy_secret(text):
        return REDACTED
    return redact_sensitive_error_text(text)


def _is_secret_key(key: str) -> bool:
    if not key.isascii():
        # R05 hardening: match the same lists with the regex engine's
        # Unicode-aware case folding, the way the value-shape patterns in
        # ``core.diagnostics`` match their keywords.
        if _SECRET_KEY_EXACT_RE.fullmatch(key) is not None:
            return True
        return _SECRET_KEY_SUBSTRING_RE.search(key) is not None
    lowered = key.lower()
    if lowered in _SECRET_KEY_EXACT:
        return True
    return any(marker in lowered for marker in _SECRET_KEY_SUBSTRINGS)


def redact_wire_value(value: Any, *, known_ids: frozenset[str] = frozenset()) -> Any:
    """Recursively redact credentials by key name and by value shape.

    Four passes, because each alone leaks. A key named ``api_key`` is redacted
    whatever it holds, which covers a provider-specific auth field with an
    unrecognizable value. Every remaining string is then compared against the
    credentials this process was configured with (by digest -- see
    :func:`install_credential_digests`), which catches a configured key under
    any name and in any shape; screened for a bare high-entropy run, which
    catches the 32/64-hex and base64 session tokens no published prefix
    describes; and finally run through the project's credential-shape scrubber,
    which covers a key smuggled into a field nobody thought to name (``sk-``,
    ``nvapi-``, ``gsk_``, ``csk-``, ``xai-``, ``fw_``, ``ya29.``, ``AKIA``, a
    JWT, ``Bearer x``).

    ``known_ids`` reaches every string leaf; see :func:`redact_string_value`.

    R7e: leaves with the same text are redacted once per call (a per-call
    memo, never a cross-call cache) -- one stripped body repeats short leaves
    like ``text``/``user`` and parameter names many times. The memo key also
    carries the configured-credential digest set, so a config reload on
    another thread mid-call can never reuse an answer from the old set.
    """
    return _redact_wire_value(value, known_ids=known_ids, memo={})


def _redact_wire_value(
    value: Any,
    *,
    known_ids: frozenset[str],
    memo: dict[tuple[Any, ...], str],
) -> Any:
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for raw_key, item in value.items():
            key = str(raw_key)
            out[key] = (
                REDACTED
                if _is_secret_key(key)
                else _redact_wire_value(item, known_ids=known_ids, memo=memo)
            )
        return out
    if isinstance(value, str):
        cache_key = (value, known_ids, _CREDENTIAL_DIGESTS)
        cached = memo.get(cache_key)
        if cached is not None:
            return cached
        redacted = redact_string_value(value, known_ids=known_ids)
        memo[cache_key] = redacted
        return redacted
    if isinstance(value, list | tuple):
        return [
            _redact_wire_value(item, known_ids=known_ids, memo=memo) for item in value
        ]
    return value


class _WholeBodyRedaction(Exception):
    """Internal: a bounded JSON walk met input it cannot reproduce exactly."""


def _redacted_json_string(
    text: str, *, needed: int, known_ids: frozenset[str]
) -> tuple[str, bool]:
    """Return a prefix of ``redact_string_value(text)`` and whether it is whole.

    Exact classification (configured credential, high-entropy whole value) and
    the value-shape redaction all run exactly as :func:`redact_string_value`
    does, but for a string longer than ``needed`` characters only the bounded
    prefix redactor runs, which proves its first ``needed`` redacted characters
    equal the whole-body answer (F-HP-4a).
    """
    if _is_configured_credential(text):
        return REDACTED, True
    if text not in known_ids and _is_high_entropy_secret(text):
        return REDACTED, True
    bounded = redact_sensitive_error_text_bounded(text, needed)
    if len(bounded) > needed:
        return bounded[:needed], False
    return bounded, True


class _BoundedJsonWriter:
    """Stream ``json.dumps(redact_wire_value(value), default=str)`` up to a cap.

    Collects at most ``limit + 1`` characters: when the full serialization
    fits in ``limit`` characters it is the complete, exact output; otherwise
    the collected string is longer than ``limit`` and its first ``limit``
    characters are the full output's first ``limit`` (the caller adds its own
    truncation marker). Redaction is applied as each node is reached, never to
    text the cap discards, and nothing past the cap is serialized or redacted.
    """

    def __init__(self, *, limit: int, known_ids: frozenset[str]) -> None:
        self._cap = limit + 1
        self._known_ids = known_ids
        self._parts: list[str] = []
        self._written = 0
        self.overflow = False
        self._active: set[int] = set()

    def text(self) -> str:
        return "".join(self._parts)

    def write(self, chunk: str) -> None:
        if self.overflow or not chunk:
            return
        remaining = self._cap - self._written
        if len(chunk) > remaining:
            self._parts.append(chunk[:remaining])
            self._written = self._cap
            self.overflow = True
            return
        self._parts.append(chunk)
        self._written += len(chunk)
        if self._written >= self._cap:
            self.overflow = True

    def _enter(self, value: object) -> None:
        ident = id(value)
        if ident in self._active:
            # A cycle made ``redact_wire_value`` raise RecursionError; hand the
            # whole value to it so the old behaviour is kept exactly.
            raise _WholeBodyRedaction
        self._active.add(ident)

    def _leave(self, value: object) -> None:
        self._active.discard(id(value))

    def value(self, value: Any) -> None:
        if self.overflow:
            return
        if isinstance(value, Mapping):
            self._mapping(value)
        elif isinstance(value, str):
            self._string(value, redact=True)
        elif isinstance(value, list | tuple):
            self._array(value)
        elif value is None:
            self.write("null")
        elif value is True:
            self.write("true")
        elif value is False:
            self.write("false")
        elif isinstance(value, int | float):
            self.write(json.dumps(value))
        else:
            # ``json.dumps(..., default=str)``: the text is a JSON string and
            # was never run through redaction in the reference either.
            self._string(str(value), redact=False)

    def _string(self, text: str, *, redact: bool) -> None:
        self.write('"')
        if self.overflow:
            return
        remaining = self._cap - self._written
        if redact:
            piece, complete = _redacted_json_string(
                text, needed=remaining, known_ids=self._known_ids
            )
        elif len(text) > remaining:
            piece, complete = text[:remaining], False
        else:
            piece, complete = text, True
        # ``encode_basestring_ascii`` returns a quoted JSON string; the
        # opening quote is already written and the closing quote is written
        # below only when the whole string fit.
        self.write(encode_basestring_ascii(piece)[1:-1])
        if self.overflow or not complete:
            return
        self.write('"')

    def _mapping(self, value: Mapping[Any, Any]) -> None:
        self._enter(value)
        try:
            # ``redact_wire_value`` keys every output entry with ``str(key)``;
            # only a mapping that already keys by strings is reproduced exactly
            # without building the whole redacted dict first.
            for raw_key in value:
                if not isinstance(raw_key, str):
                    raise _WholeBodyRedaction
            self.write("{")
            first = True
            for key, item in value.items():
                if self.overflow:
                    return
                if not first:
                    self.write(", ")
                first = False
                if self.overflow:
                    return
                self.write(encode_basestring_ascii(key))
                if self.overflow:
                    return
                self.write(": ")
                if self.overflow:
                    return
                if _is_secret_key(key):
                    self.write(encode_basestring_ascii(REDACTED))
                else:
                    self.value(item)
            if not self.overflow:
                self.write("}")
        finally:
            self._leave(value)

    def _array(self, value: list[Any] | tuple[Any, ...]) -> None:
        self._enter(value)
        try:
            self.write("[")
            first = True
            for item in value:
                if self.overflow:
                    return
                if not first:
                    self.write(", ")
                first = False
                if self.overflow:
                    return
                self.value(item)
            if not self.overflow:
                self.write("]")
        finally:
            self._leave(value)


def redact_json_text_bounded(
    value: Any,
    *,
    limit: int,
    known_ids: frozenset[str] = frozenset(),
) -> str:
    """Redact and serialize a JSON-shaped value, bounded to ``limit`` characters.

    Byte-for-byte the output of ``json.dumps(redact_wire_value(value), default=str)``
    up to ``limit`` characters: the full serialization when it fits, otherwise
    a string longer than ``limit`` whose first ``limit`` characters equal the
    full output's. ``limit <= 0`` means no truncation and returns the full
    serialization (F-HP-4a; previously a 1 MB upstream error body cost
    383-480 ms on the event loop to produce its first 800 characters).
    """
    if limit <= 0:
        return json.dumps(redact_wire_value(value, known_ids=known_ids), default=str)
    writer = _BoundedJsonWriter(limit=limit, known_ids=known_ids)
    try:
        writer.value(value)
    except _WholeBodyRedaction:
        return json.dumps(redact_wire_value(value, known_ids=known_ids), default=str)
    return writer.text()


def _text_shape(text: str) -> dict[str, Any]:
    return {"type": "text", "chars": len(text)}


def _block_shape(block: Any) -> dict[str, Any]:
    """Reduce one content block to what it is, not what it says."""
    if isinstance(block, str):
        return _text_shape(block)
    if not isinstance(block, Mapping):
        return {"type": type(block).__name__}
    kind = str(block.get("type") or "unknown")
    shape: dict[str, Any] = {"type": kind}
    # A tool call's *name* is structure and is worth keeping; its arguments are
    # generated text and are not.
    name = block.get("name")
    if isinstance(name, str):
        shape["name"] = name
    for field_name in ("text", "thinking", "content", "input", "arguments"):
        payload = block.get(field_name)
        if isinstance(payload, str):
            shape["chars"] = len(payload)
            break
        if isinstance(payload, list | dict):
            shape["chars"] = len(json.dumps(payload, default=str))
            break
    source = block.get("source")
    if isinstance(source, Mapping):
        shape["media_type"] = str(source.get("media_type") or "")
    return shape


def _content_shape(content: Any) -> Any:
    if isinstance(content, str):
        return _text_shape(content)
    if isinstance(content, Sequence) and not isinstance(content, str | bytes):
        return [_block_shape(block) for block in content]
    if isinstance(content, Mapping):
        return _block_shape(content)
    return None


def _tool_call_name(call: Any) -> str:
    if not isinstance(call, Mapping):
        return ""
    inner = call.get("function")
    source = inner if isinstance(inner, Mapping) else call
    return str(source.get("name") or "")


def _reasoning_fields_shape(message: Mapping[str, Any]) -> dict[str, int]:
    """Return lightweight length/count metadata for present reasoning replay fields."""
    fields: dict[str, int] = {}
    for key in ("reasoning_content", "encrypted_content"):
        val = message.get(key)
        if isinstance(val, str) and val:
            fields[key] = len(val)
    reasoning_val = message.get("reasoning")
    if isinstance(reasoning_val, str) and reasoning_val:
        fields["reasoning"] = len(reasoning_val)
    elif isinstance(reasoning_val, bool) and reasoning_val:
        fields["reasoning"] = 1
    elif isinstance(reasoning_val, Mapping) and reasoning_val:
        fields["reasoning"] = len(reasoning_val)
    details_val = message.get("reasoning_details")
    if (
        isinstance(details_val, Sequence)
        and not isinstance(details_val, str | bytes)
        and details_val
    ):
        fields["reasoning_details"] = len(details_val)
    return fields


def _message_shape(message: Any) -> Any:
    if not isinstance(message, Mapping):
        return _content_shape(message)
    shape: dict[str, Any] = {}
    role = message.get("role")
    if role is not None:
        shape["role"] = str(role)
    kind = message.get("type")
    if kind is not None:
        shape["type"] = str(kind)
    name = message.get("name")
    if isinstance(name, str):
        shape["name"] = name
    if "content" in message:
        shape["content"] = _content_shape(message.get("content"))
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, Sequence) and not isinstance(tool_calls, str | bytes):
        shape["tool_calls"] = [{"name": _tool_call_name(c)} for c in tool_calls]
    reasoning_fields = _reasoning_fields_shape(message)
    if reasoning_fields:
        shape["reasoning_fields"] = reasoning_fields
    return shape


def _tool_shape(tool: Any) -> Any:
    """Keep a tool's identity and parameter names; drop its prose."""
    if not isinstance(tool, Mapping):
        return {"name": str(tool)}
    inner = tool.get("function")
    source = inner if isinstance(inner, Mapping) else tool
    shape: dict[str, Any] = {"name": str(source.get("name") or "")}
    kind = tool.get("type")
    if kind is not None and kind != "function":
        shape["type"] = str(kind)
    schema = source.get("parameters")
    if not isinstance(schema, Mapping):
        schema = source.get("input_schema")
    if isinstance(schema, Mapping):
        properties = schema.get("properties")
        if isinstance(properties, Mapping):
            shape["params"] = sorted(str(prop) for prop in properties)
    return shape


def strip_request_content(body: Mapping[str, Any]) -> dict[str, Any]:
    """Return the body with prompt text replaced by prompt structure.

    Everything that is not message or system content survives verbatim: model,
    ``max_tokens``, sampling parameters, stream flags, ``extra_body`` and every
    reasoning field. That is the whole point -- the debugging value is in the
    knobs, and the text is captured elsewhere.
    """
    out: dict[str, Any] = {}
    for raw_key, value in body.items():
        key = str(raw_key)
        if key == "tools":
            if isinstance(value, Sequence) and not isinstance(value, str | bytes):
                out[key] = [_tool_shape(tool) for tool in value]
            else:
                out[key] = value
            continue
        if key not in _CONTENT_FIELDS:
            out[key] = value
            continue
        if isinstance(value, str):
            out[key] = _text_shape(value)
        elif isinstance(value, Sequence) and not isinstance(value, str | bytes):
            out[key] = [_message_shape(item) for item in value]
        else:
            out[key] = _content_shape(value)
    return out


def is_reasoning_key(key: str) -> bool:
    """Whether a wire key is a reasoning instruction under some dialect.

    The fleet's single definition, public because the create-level reasoning
    safety net (``providers/openai_chat/reasoning_reject.py``) decides what a
    400 is allowed to strip from the same list. A new encoder field is covered
    everywhere the day it is added to ``_REASONING_KEYS`` above.
    """
    lowered = key.lower()
    return any(lowered.startswith(name) for name in _REASONING_KEYS)


def _looks_enabled(value: Any) -> bool:
    """Decide whether a reasoning field is an instruction or a disablement."""
    if value is None or value is False:
        return False
    if isinstance(value, str):
        return value.strip().lower() not in _DISABLED_VALUES
    if isinstance(value, Mapping):
        if not value:
            return False
        kind = value.get("type")
        if isinstance(kind, str) and kind.strip().lower() in _DISABLED_VALUES:
            return False
        if value.get("enabled") is False:
            return False
        # A nested container (``chat_template_kwargs``) counts only if
        # something inside it is itself an enabled reasoning instruction.
        nested = [item for k, item in value.items() if is_reasoning_key(str(k))]
        if nested:
            return any(_looks_enabled(item) for item in nested)
        return True
    if isinstance(value, list | tuple):
        return bool(value)
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        return value != 0
    return True


def reasoning_was_emitted(body: Mapping[str, Any]) -> bool:
    """Report whether the outbound body carries a reasoning instruction.

    ``reasoning_adaptation`` records what gating *decided*; this records what
    the encoder actually *did*. They diverge whenever a provider's encoder
    discards the policy -- ``commandcode`` uses an encoder whose ``encode()``
    body is a bare ``return`` -- and ~23,000 requests logged a plausible-looking
    adaptation for a policy that was then thrown away.
    """
    for raw_key, value in body.items():
        key = str(raw_key)
        if key.lower() == "output_config":
            # Only ``output_config.effort`` is a reasoning instruction; bare
            # structured-output ``{"format": ...}`` carries no reasoning ask.
            if isinstance(value, Mapping) and _looks_enabled(value.get("effort")):
                return True
            continue
        if is_reasoning_key(key) and _looks_enabled(value):
            return True
    extra = body.get("extra_body")
    return isinstance(extra, Mapping) and reasoning_was_emitted(extra)


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


# The sampling knobs an operator scans for first. Every parameter is kept now,
# so this tuple no longer decides *what* is summarised -- it decides the order
# the familiar ones are read in, ahead of the long alphabetical tail, and
# ``admin.js``'s ``WIRE_SAMPLING_FIELDS`` mirrors it for the same reason.
_SAMPLING_FIELDS = (
    "temperature",
    "top_p",
    "top_k",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "seed",
    "stop",
    "n",
)


_OUTPUT_ALLOWANCE_FIELDS = (
    "max_tokens",
    "max_completion_tokens",
    "max_output_tokens",
)


def wire_params_summary(body: Mapping[str, Any]) -> dict[str, Any]:
    """Return every non-content parameter of one outbound body.

    This used to keep a hand-picked shortlist -- model, the output allowance,
    a tool count, nine sampling fields and the reasoning keys -- and silently
    dropped everything else. That shortlist was written against the providers
    MCC spoke to at the time, so each new dialect quietly went unrecorded:
    ``min_p``, ``response_format``, ``stream_options``, ``tool_choice`` and
    ``parallel_tool_calls`` were all sent and none of them were visible to
    anyone debugging what left the process. The rule is now the same one the
    body writer follows: content is structure, everything else is a knob, and
    a knob is never dropped.

    ``tools`` stays a count because the list itself is the largest thing in a
    Claude Code body and the count is the parameter; ``_CONTENT_FIELDS`` stay
    out because they are prompt text, which is captured once in the Prompt
    pane. Every remaining top-level key, and every ``extra_body`` key under an
    ``extra_body.<name>`` label, survives verbatim through
    ``redact_wire_value`` -- which redacts by key name as well as by value
    shape, so a credential that reaches a field nobody thought to name is
    still removed here. Emission order is fixed rather than incidental, so the
    same body always produces the same dict and the pane always reads the same
    way.
    """
    summary: dict[str, Any] = {}
    # Names already spoken for by a summary row above, so the alphabetical
    # tail below does not print the same parameter under two labels.
    captured: set[str] = {"extra_body", "tools", *_CONTENT_FIELDS}
    model = body.get("model")
    if model is not None:
        summary["model"] = str(model)
    captured.add("model")
    for name in _OUTPUT_ALLOWANCE_FIELDS:
        allowance = _int_or_none(body.get(name))
        if allowance is not None:
            summary["max_tokens"] = allowance
            # Only the spelling that actually supplied the number is consumed:
            # a body carrying two of them is a genuine oddity, and the second
            # one still deserves a row of its own rather than a silent drop.
            captured.add(name)
            break
    tools = body.get("tools")
    if isinstance(tools, Sequence) and not isinstance(tools, str | bytes):
        summary["tools"] = len(tools)
    for name in _SAMPLING_FIELDS:
        value = body.get(name)
        if value is not None:
            summary[name] = redact_wire_value(value)
        captured.add(name)
    reasoning: dict[str, Any] = {}
    for raw_key, value in body.items():
        key = str(raw_key)
        if is_reasoning_key(key) and value is not None:
            reasoning[key] = redact_wire_value(value)
    extra = body.get("extra_body")
    if isinstance(extra, Mapping):
        for raw_key, value in extra.items():
            key = str(raw_key)
            if is_reasoning_key(key) and value is not None:
                reasoning[f"extra_body.{key}"] = redact_wire_value(value)
    if reasoning:
        summary["reasoning"] = reasoning
    # The tail: everything the named rows above did not claim. Redacting the
    # leftovers as one mapping rather than value by value is deliberate --
    # ``redact_wire_value`` only applies its by-name rule while descending a
    # Mapping, and a top-level ``authorization`` whose value looks like
    # nothing in particular is exactly the case that needs it.
    rest = {
        str(key): value
        for key, value in body.items()
        if str(key) not in captured
        and not is_reasoning_key(str(key))
        and value is not None
    }
    safe_rest = redact_wire_value(rest)
    for key in sorted(safe_rest):
        summary[key] = safe_rest[key]
    if isinstance(extra, Mapping):
        nested = {
            str(key): value
            for key, value in extra.items()
            if not is_reasoning_key(str(key)) and value is not None
        }
        safe_nested = redact_wire_value(nested)
        for key in sorted(safe_nested):
            summary[f"extra_body.{key}"] = safe_nested[key]
    return summary


# Keys the operator opens this panel for. Emitted first and whole, so a body
# that overruns its budget loses turn structure -- which is recoverable from
# the Prompt pane -- and never loses a knob, which is not recoverable at all.
_BULK_FIELDS = frozenset(_CONTENT_FIELDS) | {"tools"}


def _knob_sort_key(key: str) -> tuple[int, str]:
    """Order the non-bulk keys: model, reasoning, sampling, extra_body, rest.

    Deterministic, so the same body always serialises to the same string --
    which is what makes a stored body comparable across attempts, and testable.
    """

    if key == "model":
        return (0, "")
    if is_reasoning_key(key):
        return (1, key)
    if key in _SAMPLING_FIELDS:
        return (2, f"{_SAMPLING_FIELDS.index(key):02d}")
    if key == "extra_body":
        return (3, "")
    return (4, key)


def _shape_chars(value: Any) -> int:
    """Sum every ``chars`` count in a stripped content shape."""
    if isinstance(value, Mapping):
        total = 0
        for key, item in value.items():
            if key == "chars" and isinstance(item, int) and not isinstance(item, bool):
                total += item
            else:
                total += _shape_chars(item)
        return total
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        return sum(_shape_chars(item) for item in value)
    return 0


def _degraded_bulk(name: str, value: Any) -> dict[str, Any]:
    """The stand-in stored for a bulk field that does not fit the budget."""
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        if name == "tools":
            return {
                "_degraded": "names",
                "_count": len(value),
                "_names": [
                    str(item.get("name"))
                    for item in value
                    if isinstance(item, Mapping) and item.get("name") is not None
                ],
            }
        return {
            "_degraded": "list",
            "_count": len(value),
            "_chars": _shape_chars(value),
        }
    return {"_degraded": "content", "_chars": _shape_chars(value)}


def summarize_wire_body(
    body: Mapping[str, Any], *, limit: int = DEFAULT_WIRE_BODY_MAX_CHARS
) -> str:
    """Serialize the redacted, text-free body; always parseable JSON.

    Knobs first and whole -- even when they alone exceed ``limit`` -- then as
    much message and tool structure as the remaining budget allows. A field
    that does not fit is replaced by its own shape (a count, or tool names),
    and every degraded field is named in ``_degraded``, so the reader can say
    what is missing instead of printing a cut string.
    """

    safe = redact_wire_value(strip_request_content(body))
    out: dict[str, Any] = {
        key: safe[key]
        for key in sorted(
            (key for key in safe if key not in _BULK_FIELDS), key=_knob_sort_key
        )
    }
    degraded: list[str] = []
    # ``tools`` last: it is the largest field, so spending the budget on turn
    # structure first keeps the more diagnostic half of the body whole.
    bulk = [key for key in safe if key in _BULK_FIELDS and key != "tools"]
    if "tools" in safe:
        bulk.append("tools")
    for name in bulk:
        value = safe[name]
        out[name] = value
        if len(json.dumps(out, default=str)) <= limit:
            continue
        shape = _degraded_bulk(name, value)
        out[name] = shape
        degraded.append(name)
        if (
            name == "tools"
            and shape.get("_degraded") == "names"
            and len(json.dumps(out, default=str)) > limit
        ):
            out[name] = {"_degraded": "count", "_count": shape["_count"]}
    if degraded:
        out["_degraded"] = degraded
        out["_original_chars"] = len(json.dumps(safe, default=str))
        out["_limit"] = limit
    return json.dumps(out, default=str)


@dataclass(slots=True)
class WireRequest:
    """One outbound body, as it was handed to the provider SDK."""

    params: dict[str, Any]
    body_json: str
    reasoning_emitted: bool


@dataclass(slots=True)
class WireTrace:
    """Mutable per-request collector of outbound bodies, keyed by attempt."""

    body_limit: int = DEFAULT_WIRE_BODY_MAX_CHARS
    #: Handed to every reply tally started under this request (8.20.1), so the
    #: bound is read once per request from the settings layer and ``core``
    #: still imports no config.
    tool_argument_limit: int = DEFAULT_TOOL_ARGUMENT_MAX_CHARS
    current_attempt: int = 0
    requests: dict[int, WireRequest] = field(default_factory=dict)
    # What the provider layer changed about this request's reasoning after it
    # had already left routing -- a create-level strip forced by the host's own
    # 400. Merged with routing's verdict at commit time, not here, because the
    # request row holds one verdict and routing's is written first.
    reasoning_adaptations: list[ReasoningAdaptation] = field(default_factory=list)
    # What came back, by shape only, keyed by attempt. A missing entry means
    # the attempt was never measured -- an uninstrumented provider, or one that
    # never opened a stream -- which is a different statement from an empty
    # tally.
    responses: dict[int, dict[str, Any]] = field(default_factory=dict)
    # 7.109.0: what a price marketplace reported about each attempt -- its
    # own response headers, verbatim, and the charge it named. Written only
    # by a provider whose profile declares a marketplace, so for every other
    # attempt there is no entry and the request log carries no such key.
    marketplace: dict[int, dict[str, Any]] = field(default_factory=dict)

    def record(self, body: Mapping[str, Any]) -> None:
        # Last write wins: a create-level retry rewrites the body (dropping
        # ``stream_options``, lowering an output cap), and the body that
        # produced the attempt's outcome is the last one sent, not the first.
        self.requests[self.current_attempt] = WireRequest(
            params=wire_params_summary(body),
            body_json=summarize_wire_body(body, limit=self.body_limit),
            reasoning_emitted=reasoning_was_emitted(body),
        )


_WIRE_TRACE: ContextVar[WireTrace | None] = ContextVar("fcc_wire_trace", default=None)
_REASONING_SUPPRESSED: ContextVar[bool] = ContextVar(
    "mcc_reasoning_suppressed", default=False
)


def set_reasoning_suppressed(suppressed: bool) -> None:
    """Record whether gating suppressed/dropped reasoning for the attempt in flight."""
    _REASONING_SUPPRESSED.set(suppressed)


def reasoning_suppressed() -> bool:
    """Whether gating suppressed/dropped reasoning for the current routed attempt."""
    return _REASONING_SUPPRESSED.get()


def install_wire_trace(
    body_limit: int = DEFAULT_WIRE_BODY_MAX_CHARS,
    tool_argument_limit: int = DEFAULT_TOOL_ARGUMENT_MAX_CHARS,
) -> WireTrace:
    """Start recording outbound bodies for the current request."""
    slot = WireTrace(body_limit=body_limit, tool_argument_limit=tool_argument_limit)
    _WIRE_TRACE.set(slot)
    _REASONING_SUPPRESSED.set(False)
    return slot


@contextmanager
def paused_wire_trace() -> Iterator[None]:
    """Stop recording outbound bodies for the duration of a nested call.

    The trace is keyed by attempt index within one executor run, so a request
    MCC issues on its own behalf -- a describe call -- would write its body
    into the slot the client's own attempt 0 is about to claim. Pausing is the
    same answer ``paused_ladder`` gives to a diagnostic probe, for the same
    reason: a body recorded under someone else's attempt number is worse than
    no body at all.
    """
    token = _WIRE_TRACE.set(None)
    suppressed_token = _REASONING_SUPPRESSED.set(False)
    try:
        yield
    finally:
        _REASONING_SUPPRESSED.reset(suppressed_token)
        _WIRE_TRACE.reset(token)


def record_wire_request(body: Mapping[str, Any], **extra: Any) -> None:
    """Record the body about to cross into a provider SDK, if tracked.

    A no-op outside a tracked request, so providers exercised directly (unit
    tests, token counting, model discovery) need no special handling. ``extra``
    carries arguments the SDK receives alongside the body dict -- ``stream=True``
    is passed as a keyword, not packed into it -- so the recorded body is the
    whole call rather than most of it.
    """
    slot = _WIRE_TRACE.get()
    if slot is None:
        return
    slot.record({**body, **extra} if extra else body)


def record_marketplace_readback(
    *,
    headers: Mapping[str, str] | None = None,
    charged_usd: float | None = None,
    ceiling: Mapping[str, Any] | None = None,
) -> None:
    """Keep what a marketplace said about the current attempt (7.109.0).

    ``headers`` are its allow-listed response headers, verbatim; a later
    response of the same attempt (a create-level retry) replaces them, as the
    last body sent replaces the first. ``charged_usd`` is the cost it
    reported. ``ceiling`` is the price ceiling MCC sent on the attempt, on
    whichever door (the Chat door also records it beside its body). Absent
    stays absent -- never a zero standing in for silence. A no-op outside a
    tracked request.
    """
    slot = _WIRE_TRACE.get()
    if slot is None:
        return
    entry = slot.marketplace.setdefault(slot.current_attempt, {})
    if ceiling:
        entry["ceiling"] = dict(ceiling)
    if headers:
        entry["headers"] = {str(name): str(value) for name, value in headers.items()}
    if charged_usd is not None:
        entry["charged_usd"] = charged_usd
    if not entry:
        slot.marketplace.pop(slot.current_attempt, None)


def record_reasoning_adaptation(kind: ReasoningAdaptationKind, message: str) -> None:
    """Record that the provider layer changed this request's reasoning.

    ``reasoning_adaptation`` on the request row is written by routing, which
    decides before the request leaves. A create-level retry decides after it
    has already been refused, and the row has one verdict, so the two are
    merged at commit under the more severe kind
    (:func:`~my_claude_code.core.reasoning.combine_reasoning_adaptations`).
    A no-op outside a tracked request, like :func:`record_wire_request`.
    """
    slot = _WIRE_TRACE.get()
    if slot is None:
        return
    slot.reasoning_adaptations.append(ReasoningAdaptation(kind, message))


RESPONSE_SHAPE_MAX_CHARS = 2048
"""Hard cap on one attempt's shape record. It is a tally, not a transcript."""

_SHAPE_FIELDS = (
    "reasoning_content",
    "reasoning",
    "content",
    # The deprecated single-call delta (7.115.1), named beside the modern
    # ``tool_calls`` it was replaced by. Only the Chat door can carry it, and
    # only when a host still uses it -- so a reply without one records exactly
    # the fields it always did.
    "function_call",
    "tool_calls",
)


@dataclass(slots=True)
class ResponseShape:
    """A content-free tally of what one upstream reply actually contained.

    "reasoning requested 1, returned 0" is two measurements of two different
    things, and with nothing recorded about the reply there is no way to tell
    which half is wrong: a host that sent no reasoning, or a translation that
    dropped it. This records the second half -- which delta fields arrived, how
    many of each and how many characters, the finish reason, whether usage came
    and under which keys, and how long the first chunk took.

    Deliberately no text. Not a truncated sample, not a first line: the request
    pane next to it already carries a redacted body, and a "shape" that can
    quote the model is not a shape. Absent means not measured; zero means
    measured and empty, and those are different facts.
    """

    started_at: float
    counts: dict[str, int] = field(default_factory=dict)
    chars: dict[str, int] = field(default_factory=dict)
    finish_reason: str | None = None
    #: The upstream's own ``incomplete_details.reason``, verbatim and bounded,
    #: when its terminal frame carried one (8.0.1). Absent means the frame did
    #: not say; the Responses protocol only writes it on ``incomplete``.
    incomplete_reason: str | None = None
    usage_keys: tuple[str, ...] = ()
    first_chunk_ms: int | None = None
    chunks: int = 0
    #: What the reply said about reasoning beyond its visible text (7.103.0):
    #: thinking blocks and how many came back with their text withheld,
    #: redacted blocks, reasoning items and their summary parts, and the
    #: reasoning tokens the host reported. Counts only. Absent from the
    #: payload when nothing was counted, so a reply without any of it is
    #: recorded exactly as before.
    reasoning: dict[str, int] = field(default_factory=dict)
    #: Per open thinking block: ``[thinking chars, signature chars]``, keyed by
    #: the block's index, until its ``content_block_stop``. Never stored.
    open_thinking: dict[int, list[int]] = field(default_factory=dict)
    #: Per open tool call: ``[name, *argument fragments]``, keyed by the block's
    #: index, until its ``content_block_stop`` (8.20.1). The fragments are the
    #: reply's own argument text, held only long enough to measure it and never
    #: stored, sliced into the payload or returned.
    open_tool_calls: dict[int, list[str]] = field(default_factory=dict)
    #: Every finished tool call this reply carried, each already reduced to
    #: four facts -- ``name``, ``chars``, ``parsed``, ``class`` (8.20.1). The
    #: arguments themselves are never in here.
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    #: Above this many characters a call is ``over_bound`` and its arguments
    #: are not parsed. ``0`` disables the bound. Carried on the shape rather
    #: than read from settings, because ``core`` imports no config.
    tool_argument_limit: int = DEFAULT_TOOL_ARGUMENT_MAX_CHARS
    #: The first and last delta of *any* kind the upstream stream carried, in
    #: milliseconds from ``started_at`` -- the window a generation rate may be
    #: divided by (7.122.2). Taken where the provider parses its own frames,
    #: before the commit holdback, so a release, a recovery flush or a
    #: buffered tool call cannot move it. ``None`` means no token-bearing
    #: delta was seen, which is "not measured" and never a zero-length window.
    gen_first_ms: int | None = None
    gen_last_ms: int | None = None
    #: Whether the output-token count this reply will report was estimated
    #: rather than reported by the host (the Chat door's ``cl100k`` fallback).
    #: An estimate cannot back a rate, so the display suppresses it and marks
    #: the count instead.
    estimated_tokens: bool = False

    def note_chunk(self, now: float) -> None:
        """Record that a chunk arrived, timing the first one."""
        self.chunks += 1
        if self.first_chunk_ms is None:
            self.first_chunk_ms = max(0, int((now - self.started_at) * 1000))

    def note_field(self, name: str, size: int) -> None:
        """Record one delta on ``name`` carrying ``size`` characters."""
        self.counts[name] = self.counts.get(name, 0) + 1
        self.chars[name] = self.chars.get(name, 0) + max(0, size)

    def note_finish(self, reason: object) -> None:
        if isinstance(reason, str) and reason:
            self.finish_reason = reason[:64]

    def note_incomplete_reason(self, reason: object) -> None:
        """Record the host's own reason for stopping a turn early.

        Verbatim (it is one of a handful of protocol words, and the whole
        point is to read the word the host chose), bounded like the finish
        reason beside it. Never written unless the frame carried one, so a
        reply without the field is recorded exactly as before.
        """
        if isinstance(reason, str) and reason:
            self.incomplete_reason = reason[:64]

    def note_generation(self, first_at: float | None, last_at: float | None) -> None:
        """Record the provider's generation window on this reply's own clock.

        ``first_at``/``last_at`` are monotonic stamps from
        :class:`~my_claude_code.core.generation_rate.GenerationClock`, taken
        before the holdback. Stored as milliseconds from ``started_at`` --
        the same basis as ``first_chunk_ms`` beside them -- so the row means
        "this attempt started generating here". A window that ends before it
        began is not a measurement and is dropped rather than repaired.
        """
        if first_at is None or last_at is None or last_at < first_at:
            return
        self.gen_first_ms = max(0, int((first_at - self.started_at) * 1000))
        self.gen_last_ms = max(0, int((last_at - self.started_at) * 1000))

    def note_estimated_tokens(self) -> None:
        """Mark that this reply's output-token count is an estimate."""
        self.estimated_tokens = True

    def count_reasoning(self, name: str, amount: int = 1) -> None:
        """Count one reasoning structure the reply carried (no text)."""
        self.reasoning[name] = self.reasoning.get(name, 0) + max(0, amount)

    def note_reasoning_tokens(self, tokens: object) -> None:
        """Record the reasoning tokens the host reported for this reply."""
        if isinstance(tokens, int) and not isinstance(tokens, bool) and tokens >= 0:
            self.reasoning["reported_tokens"] = tokens

    def note_tool_call(self, name: str, arguments: str) -> None:
        """Record one finished tool call: four facts, and never its arguments.

        ``name`` is structure -- the wire recorder already keeps it and the
        request pane already shows it. ``arguments`` is the complete argument
        string the reply carried, and it is the only thing here that is
        content: nothing derived from it crosses this boundary except its
        length, whether ``json.loads`` accepted it, and whether the result was
        a JSON object. It is not stored, sliced, hashed, logged or returned,
        and the caller keeps no copy either.

        Over the bound the parse is skipped and ``parsed`` is ``None`` -- "not
        measured", which is not the same fact as ``False`` (a call that was
        measured and failed). A 332 KB argument string is not parsed just to
        call it large.
        """
        size = len(arguments)
        parsed: bool | None
        kind: str | None
        if self.tool_argument_limit > 0 and size > self.tool_argument_limit:
            parsed = None
            kind = "over_bound"
        else:
            try:
                value = json.loads(arguments)
            except json.JSONDecodeError, RecursionError:
                # ``RecursionError`` is not hypothetical: ``json.loads``
                # recurses once per nesting level, so 128 KiB of nothing but
                # open brackets overflows the stack. A tally that can raise
                # would turn a reply MCC can still forward into an internal
                # error, which is the one thing this record may never do.
                parsed = False
                kind = "unparseable"
            else:
                # The parsed value is read for its type and dropped here: it
                # is never returned, logged or stored.
                parsed = isinstance(value, dict)
                kind = None if parsed else "not_an_object"
        self.tool_calls.append(
            {
                "name": name[:MAX_TOOL_NAME_CHARS],
                "chars": size,
                "parsed": parsed,
                "class": kind,
            }
        )

    def note_usage(self, usage: object) -> None:
        """Record which usage keys arrived, never their values."""
        if usage is None:
            return
        keys = usage.keys() if isinstance(usage, Mapping) else _public_attrs(usage)
        self.usage_keys = tuple(sorted(str(key)[:48] for key in keys))[:24]

    def payload(self) -> dict[str, Any]:
        """Render the tally, bounded, for storage on the attempt."""
        fields = {
            name: {"deltas": self.counts[name], "chars": self.chars.get(name, 0)}
            for name in _SHAPE_FIELDS
            if name in self.counts
        }
        for name in sorted(self.counts):
            if name not in fields and len(fields) < 12:
                fields[name] = {
                    "deltas": self.counts[name],
                    "chars": self.chars.get(name, 0),
                }
        out: dict[str, Any] = {
            "fields": fields,
            "chunks": self.chunks,
            "finish_reason": self.finish_reason,
            "usage": bool(self.usage_keys),
            "usage_keys": list(self.usage_keys),
            "first_chunk_ms": self.first_chunk_ms,
        }
        # Written only when the terminal frame carried it, so every reply that
        # predates it -- and every completed one, which has no such reason --
        # keeps exactly the payload it always had.
        if self.incomplete_reason is not None:
            out["incomplete_reason"] = self.incomplete_reason
        if self.reasoning:
            out["reasoning"] = {
                name: self.reasoning[name] for name in sorted(self.reasoning)
            }
        # Written only when the reply carried at least one tool call, so every
        # reply without one -- and every row written before this release --
        # keeps exactly the payload it always had.
        if self.tool_calls:
            out["tool_calls"] = self._tool_call_payload()
        # Written only when the provider took the clock, so every reply that
        # predates it -- and every non-streamed one, which has nothing to
        # measure -- keeps exactly the payload it always had.
        if self.gen_first_ms is not None and self.gen_last_ms is not None:
            out["gen_first_ms"] = self.gen_first_ms
            out["gen_last_ms"] = self.gen_last_ms
        if self.estimated_tokens:
            out["estimated_tokens"] = True
        if len(json.dumps(out, default=str)) > RESPONSE_SHAPE_MAX_CHARS:
            out["usage_keys"] = []
            out["_degraded"] = True
        return out

    def _tool_call_payload(self) -> dict[str, Any]:
        """The tool-call tally: counts, and the four largest calls.

        Bounded by construction -- at most four entries, each name capped at
        ``MAX_TOOL_NAME_CHARS`` -- so it participates in the existing
        ``RESPONSE_SHAPE_MAX_CHARS`` cap without adding a second degradation
        mechanism.
        """
        calls = self.tool_calls
        largest = sorted(calls, key=lambda call: call["chars"], reverse=True)[:4]
        return {
            "calls": len(calls),
            "parsed": sum(1 for call in calls if call["parsed"] is True),
            "max_chars": max(call["chars"] for call in calls),
            "over_bound": sum(1 for call in calls if call["class"] == "over_bound"),
            "unparseable": sum(1 for call in calls if call["class"] == "unparseable"),
            "not_an_object": sum(
                1 for call in calls if call["class"] == "not_an_object"
            ),
            "largest": [dict(call) for call in largest],
        }


def _public_attrs(usage: object) -> list[str]:
    fields = getattr(usage, "model_fields", None)
    if isinstance(fields, Mapping):
        return [str(key) for key in fields]
    return [name for name in dir(usage) if not name.startswith("_")][:24]


def start_response_shape() -> ResponseShape | None:
    """Begin tallying one attempt's reply, or ``None`` outside a tracked request.

    Returning ``None`` rather than a throwaway object is what keeps this free
    for the paths that are not being captured: token counting, model discovery
    and every direct provider use do no work at all.
    """
    slot = _WIRE_TRACE.get()
    if slot is None:
        return None
    return ResponseShape(
        started_at=time.monotonic(),
        tool_argument_limit=slot.tool_argument_limit,
    )


def record_response_shape(shape: ResponseShape | None) -> None:
    """Store a finished tally against the current attempt, if tracked."""
    if shape is None:
        return
    slot = _WIRE_TRACE.get()
    if slot is None:
        return
    slot.responses[slot.current_attempt] = shape.payload()
