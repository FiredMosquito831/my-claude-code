"""Credential-safe diagnostics shared across product boundaries."""

import json
import re
import traceback
from collections.abc import Callable, Iterable
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from .failures import ExecutionFailure

ERROR_DETAIL_DISPLAY_CAP_BYTES = 16_384
_MAX_CAUSE_CHAIN_DEPTH = 4
_UPSTREAM_BODY_ATTR = "_fcc_upstream_error_body"
_UPSTREAM_BODY_TRUNCATED_ATTR = "_fcc_upstream_error_body_truncated"

#: Unquoted Authorization values (F-HP-4b). An HTTP Authorization header value
#: can carry more than one whitespace-free word: ``Bearer a b``, Digest's
#: ``key="value", key=value`` list, AWS SigV4's comma-separated parameters.
#: After the optional scheme and its first credential token, the patterns
#: below accept further whitespace-separated token68 words and comma-separated
#: ``name=value`` auth-params as part of the value. A token68 continuation is
#: bounded (the first credential token stays unbounded) so an unbroken filler
#: run on the same line -- diagnostic context after a header -- is not eaten.
_REDACT_AUTH_CONTINUATION_MAX_CHARS = 4096
_AUTH_PARAM_RE = r"[A-Za-z0-9_-]+=(?:\"(?:\\.|[^\"\\\n])*\"|[^\s,\"']+)"
_AUTH_TOKEN68_RE = (
    r"[A-Za-z0-9\-._~+/]{1,"
    + str(_REDACT_AUTH_CONTINUATION_MAX_CHARS)
    + r"}=*(?![A-Za-z0-9\-._~+/=])"
)
_AUTH_CONTINUATION_RE = (
    r"(?:(?:(?:[ \t]+|[ \t]*\r?\n[ \t]+)(?:"
    + _AUTH_PARAM_RE
    + r"|"
    + _AUTH_TOKEN68_RE
    + r"))|(?:[ \t]*,[ \t]*"
    + _AUTH_PARAM_RE
    + r"))*"
)


def _quoted_value_replacement(match: re.Match[str]) -> str:
    prefix = match.group("prefix")
    quote = match.group("dq") or match.group("sq")
    return f"{prefix}{quote}<redacted>{quote}"


_SECRET_TEXT_REPLACEMENTS: tuple[
    tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]], ...
] = (
    # Quoted credential values (JSON or a Python repr) for any credential key
    # or Authorization header (F-HP-4b). The quoted string is one value
    # whatever it holds: spaces, commas, braces, escaped quotes and escaped or
    # raw newlines disappear with it. Before this change only a quote-free,
    # whitespace-free token matched, so `"api_key": "a b"` and
    # `"api_key": "abc\"def"` (leaving `def"`) stayed readable. One pattern
    # covers both quote characters and all keys so the prefix scan stays one
    # pass. An unclosed quote (a truncated body) is redacted to its line end.
    (
        re.compile(
            r"(?i)(?P<prefix>[\"']?(?:authorization|api[_-]?key|"
            r"access[_-]?token|refresh[_-]?token|token|client[_-]?secret|"
            r"secret|password)[\"']?\s*[:=]\s*)"
            r"(?:(?:bearer|basic)\s+)?"
            r"(?:"
            r'(?P<dq>")'
            r'(?:(?:\\[\s\S]|[^"\\])+(?P=dq)|(?:\\.|[^"\\\n])+(?P=dq)?)'
            r"|"
            r"(?P<sq>')"
            r"(?:(?:\\[\s\S]|[^'\\])+(?P=sq)|(?:\\.|[^'\\\n])+(?P=sq)?)"
            r")"
        ),
        _quoted_value_replacement,
    ),
    # Authorization header value, unquoted: the scheme plus its credential
    # words (see _AUTH_CONTINUATION_RE), so `Authorization: Bearer a b`, a
    # Digest parameter list and a SigV4 Credential/Signature hide whole while
    # punctuation, quotes and long unbroken filler that end the header value
    # stay readable (F-HP-4b).
    (
        re.compile(
            r"(?i)(?P<prefix>[\"']?authorization[\"']?\s*[:=]\s*)"
            r"(?![ \t]*[\"'])"
            r"(?:(?:bearer|basic)[ \t]+)?"
            r"[^\"'\s,;&}\]]+" + _AUTH_CONTINUATION_RE
        ),
        r"\g<prefix><redacted>",
    ),
    # URL userinfo (`scheme://user:pass@host`): credentials carried in a URL
    # (a quoted proxy, a gateway error echoing its address). The scheme and
    # host stay readable; the userinfo does not (F-HP-4b).
    (
        re.compile(r"(?i)(?P<scheme>\b[a-z][a-z0-9+.-]*://)[^/\s@]+@"),
        r"\g<scheme><redacted>@",
    ),
    # Keyword-led unquoted values (the original pattern; quoted values were
    # handled above).
    (
        re.compile(
            r"(?i)(?P<prefix>[\"']?(?:api[_-]?key|access[_-]?token|"
            r"refresh[_-]?token|token|client[_-]?secret|secret|password)"
            r"[\"']?\s*[:=]\s*)(?P<quote>[\"']?)"
            r"[^\"'\s,;&}\]]+(?P=quote)"
        ),
        r"\g<prefix>\g<quote><redacted>\g<quote>",
    ),
    (re.compile(r"(?i)(bearer\s+)[^\s,;]+"), r"\1<redacted>"),
    (
        re.compile(
            r"(?i)(?<![a-z0-9])(?:sk-[a-z0-9._-]{8,}|"
            r"nvapi-[a-z0-9._-]{8,}|hf_[a-z0-9_-]{8,}|"
            r"gsk_[a-z0-9_-]{8,}|github_pat_[a-z0-9_]{8,}|"
            r"gh[pousr]_[a-z0-9]{8,}|AIza[a-z0-9_-]{20,}|"
            # Added in 6.54.0. Cerebras and Fireworks are supported providers,
            # so two of these were reachable from a live route; the rest are
            # shapes a user can paste into a custom provider or a header.
            r"csk-[a-z0-9._-]{8,}|xai-[a-z0-9._-]{8,}|"
            r"fw_[a-z0-9._-]{8,})"
            r"(?![a-z0-9])"
        ),
        "<redacted>",
    ),
    # Google OAuth access tokens. Case-sensitive prefix on purpose: ``ya29.``
    # is the literal Google issues, and matching it case-insensitively would
    # start eating ordinary words that happen to end in a dotted suffix.
    (
        re.compile(r"(?<![A-Za-z0-9])ya29\.[A-Za-z0-9._-]{10,}"),
        "<redacted>",
    ),
    # AWS access key ids: a fixed prefix and exactly sixteen uppercase
    # alphanumerics. Anchored on both sides so it cannot bite into a longer
    # identifier that merely starts with the same four letters.
    (
        re.compile(r"(?<![A-Za-z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Za-z0-9])"),
        "<redacted>",
    ),
    # A JSON Web Token, whatever it is called where it appears. Three
    # base64url segments and a ``eyJ`` header, which is ``{"`` encoded -- the
    # one shape here that cannot be anything but a token.
    (
        re.compile(
            r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
            r"\.[A-Za-z0-9_-]{4,}"
        ),
        "<redacted>",
    ),
)


def _prefilter_quote(text: str) -> bool:
    return '"' in text or "'" in text


def _prefilter_authorization_word(text: str) -> bool:
    return _AUTHORIZATION_WORD_RE.search(text) is not None


def _prefilter_url(text: str) -> bool:
    return "://" in text


def _prefilter_keyword(text: str) -> bool:
    # R05: Python's ``re.IGNORECASE`` folds two non-ASCII look-alikes onto
    # ASCII letters -- U+0130/U+0131 (dotted/dotless I) onto ``i`` and U+017F
    # (long s) onto ``s`` -- and ``str.lower()`` does not. A ``.lower()``
    # substring test is therefore a necessary condition only for ASCII text;
    # anything else falls through to the regex, the only oracle, exactly as
    # the pattern ran before the prefilter existed.
    if not text.isascii():
        return True
    lowered = text.lower()
    return any(
        keyword in lowered
        for keyword in ("token", "secret", "password", "api_key", "api-key", "apikey")
    )


_AUTHORIZATION_WORD_RE = re.compile(r"(?i)authorization")
_BEARER_WORD_RE = re.compile(r"(?i)bearer")
_SHAPE_PREFIXES: tuple[str, ...] = (
    "sk-",
    "nvapi-",
    "hf_",
    "gsk_",
    "github_pat_",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "aiza",
    "csk-",
    "xai-",
    "fw_",
)


def _prefilter_bearer(text: str) -> bool:
    return _BEARER_WORD_RE.search(text) is not None


def _prefilter_token_shapes(text: str) -> bool:
    # R05: same fold gap as ``_prefilter_keyword`` -- ``re.IGNORECASE`` matches
    # U+0130/U+0131 as ``i`` and U+017F as ``s`` inside the prefixes, and
    # ``str.lower()`` leaves them alone. ASCII keeps the substring fast path;
    # non-ASCII falls through to the regex.
    if not text.isascii():
        return True
    lowered = text.lower()
    return any(prefix in lowered for prefix in _SHAPE_PREFIXES)


def _prefilter_ya29(text: str) -> bool:
    return "ya29." in text


def _prefilter_akia(text: str) -> bool:
    return "AKIA" in text or "ASIA" in text


def _prefilter_jwt(text: str) -> bool:
    return "eyJ" in text


#: Cheap necessary-condition prefilter per pass, in the same order as
#: ``_SECRET_TEXT_REPLACEMENTS``. ``None`` means always run. A prefilter may
#: only answer "this pattern cannot match anywhere here"; it never decides a
#: match, so the output is byte-identical (F-HP-4b / R7e keep the added shapes
#: from scanning prose, JSON bodies and short leaves that cannot contain them).
_PASS_PREFILTERS: tuple[Callable[[str], bool] | None, ...] = (
    _prefilter_quote,  # quoted credential values
    _prefilter_authorization_word,  # unquoted Authorization value
    _prefilter_url,  # URL userinfo
    _prefilter_keyword,  # keyword-led unquoted values
    _prefilter_bearer,  # Bearer blanket
    _prefilter_token_shapes,  # sk-/nvapi-/hf_/gsk_/github_pat_/gh*_/AIza/csk-/xai-/fw_
    _prefilter_ya29,  # Google OAuth access token
    _prefilter_akia,  # AWS access key id
    _prefilter_jwt,  # JSON Web Token
)


@dataclass(frozen=True, slots=True)
class UpstreamErrorDetail:
    """Sanitized diagnostic detail extracted from an upstream exception."""

    status_code: int | None = None
    body_text: str | None = None
    exception_text: str | None = None
    cause_chain_text: str | None = None
    category_hint: str | None = None
    body_truncated: bool = False


REDACTED_VALUE = "<redacted>"

#: Registered literal values (8.91.0) that must never appear in a log line,
#: wire record, diagnostic or error message. Context-scoped: the opt-in
#: incoming-session-preservation policy registers the raw client session id it
#: forwards, for the request that forwards it, and nothing registers while
#: every policy is off -- so existing output is byte-identical.
_EPHEMERAL_SENSITIVE_VALUES: ContextVar[frozenset[str]] = ContextVar(
    "mcc_ephemeral_sensitive_values", default=frozenset()
)

#: Values at least this long are replaced wherever they occur in diagnostic
#: text; shorter ones only as a whole token, so a one-character id cannot
#: rewrite every sentence that happens to contain that letter.
_EPHEMERAL_SUBSTRING_MIN_CHARS = 8

#: The longest value the incoming-session validator admits (1-256 printable
#: ASCII); the bounded redactor uses it to keep the scan prefix covering the
#: caller's cap plus any registered value.
_MAX_EPHEMERAL_VALUE_CHARS = 256


def register_sensitive_values(values: Iterable[str]) -> None:
    """Register literal values no log line or wire record may carry (8.91.0).

    The incoming-session-preservation policy calls this with the raw client
    session id it is about to forward, so the request's own wire record, the
    upstream error text and the stored error message show ``<redacted>``
    instead of the value.
    """
    cleaned = frozenset(value for value in values if isinstance(value, str) and value)
    if not cleaned:
        return
    _EPHEMERAL_SENSITIVE_VALUES.set(_EPHEMERAL_SENSITIVE_VALUES.get() | cleaned)


def reset_sensitive_values() -> None:
    """Forget every registered sensitive value (test isolation)."""
    _EPHEMERAL_SENSITIVE_VALUES.set(frozenset())


def _token_pattern(value: str) -> re.Pattern[str]:
    return re.compile(r"(?<![A-Za-z0-9_-])" + re.escape(value) + r"(?![A-Za-z0-9_-])")


def _redact_registered_values(text: str) -> str:
    """Replace every registered sensitive value in ``text`` with the marker.

    Each value is removed in every form it can take in diagnostic text (F-HP-4b):

    * verbatim;
    * JSON-escaped, when the value carries characters a JSON string escapes
      (``"`` or ``\\``), because a normalized JSON body holds that form and not
      the literal value;
    * as the pattern pass leaves it, when the value itself contains something
      the credential patterns rewrite (``foo token=... bar``); the value is
      still one sensitive literal even though the pass broke its match.
    """
    values = _EPHEMERAL_SENSITIVE_VALUES.get()
    if not values or not text:
        return text
    for value in sorted(values, key=len, reverse=True):
        forms = [value]
        escaped = json.dumps(value, ensure_ascii=False)[1:-1]
        if escaped != value:
            forms.append(escaped)
        rewritten = _apply_secret_patterns(value)
        if rewritten != value:
            forms.append(rewritten)
        for form in forms:
            if len(value) >= _EPHEMERAL_SUBSTRING_MIN_CHARS:
                text = text.replace(form, REDACTED_VALUE)
            else:
                text = _token_pattern(form).sub(REDACTED_VALUE, text)
    return text


def redact_registered_sensitive_values(text: str) -> str:
    """Remove request-scoped registered values only, without shape redaction.

    For structured output whose text is intentionally kept verbatim -- the
    DEBUG trace payload -- so a registered value never reaches a log line while
    every other character stays byte-identical (F-HP-4b).
    """
    return _redact_registered_values(text)


def _apply_secret_patterns(text: str) -> str:
    for (pattern, replacement), prefilter in zip(
        _SECRET_TEXT_REPLACEMENTS, _PASS_PREFILTERS, strict=True
    ):
        if prefilter is not None and not prefilter(text):
            continue
        text = pattern.sub(replacement, text)
    return text


def redact_sensitive_error_text(text: str) -> str:
    """Redact recognizable credentials while preserving diagnostic context."""
    return _redact_registered_values(_apply_secret_patterns(text))


#: How much of an oversized diagnostic body the bounded redaction reads.
#: ``record_upstream_try`` keeps at most a ``limit``-character prefix of the
#: redacted text (800 by default), so redacting a long prefix of the body is
#: enough unless the cut lands inside a credential -- checked below.
_REDACT_PREFIX_SCAN_CHARS = 64 * 1024
#: The window at the end of that prefix inspected for a construct that could
#: continue past the cut.
_REDACT_PREFIX_TAIL_CHARS = 512
#: How many characters before the cut may sit in one unbroken token run. Any
#: provider credential a pattern describes is either keyword-led (bounded) or
#: a run this short; a longer run means a value may straddle the cut.
_REDACT_MAX_TRAILING_RUN_CHARS = 64

#: Starts of every construct the redaction patterns can match. A marker in the
#: tail window means a match could begin before the cut and finish after it.
_REDACT_TAIL_MARKER_RE = re.compile(
    r"(?i)://|authorization|api[_-]?key|access[_-]?token|refresh[_-]?token|"
    r"client[_-]?secret|secret|password|token|bearer|"
    r"sk-|nvapi-|hf_|gsk_|github_pat_|gh[pousr]_|aiza|csk-|xai-|fw_|ya29\.|"
    r"akia|asia|eyj"
)
#: Characters no credential-value class admits (whitespace, comma, semicolon):
#: a run that crosses one cannot be a value continuing past the cut.
_REDACT_RUN_BREAK_RE = re.compile(r"[\s,;]")
#: A quoted credential value (F-HP-4b) that is NOT closed on its own line.
#: Such a value may continue on later lines in the body -- the whole-body
#: redaction can match a multi-line quoted value -- so the prefix cannot be
#: trusted and the bounded redactor falls back to the whole body.
_REDACT_QUOTED_KEYWORDS = (
    r"(?:authorization|api[_-]?key|access[_-]?token|refresh[_-]?token|"
    r"token|client[_-]?secret|secret|password)"
)
_REDACT_UNCLOSED_QUOTED_RE = re.compile(
    r"(?i)" + _REDACT_QUOTED_KEYWORDS + r"[\"']?\s*[:=]\s*"
    r"(?:(?:bearer|basic)\s+)?"
    r"(?:\"(?!(?:\\.|[^\"\\\n])*\")|'(?!(?:\\.|[^'\\\n])*'))"
)


def _sub_reaching_end(
    pattern: re.Pattern[str],
    replacement: str | Callable[[re.Match[str]], str],
    text: str,
) -> tuple[str, bool]:
    """Substitute once and report whether any match ran to the end of ``text``."""
    reached = False
    end = len(text)

    def replay(match: re.Match[str]) -> str:
        nonlocal reached
        if match.end() == end:
            reached = True
        if isinstance(replacement, str):
            return match.expand(replacement)
        return replacement(match)

    return pattern.sub(replay, text), reached


def redact_sensitive_error_text_bounded(text: str, limit: int) -> str:
    """Redact *text* so its first *limit* redacted characters are exact.

    ``redact_sensitive_error_text`` costs a pass per shape pattern over the
    whole input, and the upstream-try record keeps only the first ``limit``
    characters of the result. A multi-megabyte error body (a gateway echoing
    the request, a proxy error page) therefore spent seconds of the event
    loop redacting text the caller truncated away (measured at 8.86.2: 1.95 s
    for a 4 MB body).

    A body longer than ``_REDACT_PREFIX_SCAN_CHARS`` is redacted from its
    prefix when the result provably matches the whole body's for every
    character that survives the caller's cap, and from the whole body
    otherwise. The proof is a boundary inspection, not a heuristic argument
    about typical text:

    * a match that runs to the end of the prefix may continue in the body
      (both the value classes and the trailing lookaheads change verdict at
      end-of-string), so any pass whose match reaches the prefix's end
      disqualifies it;
    * a marker (a credential keyword, token prefix or URL ``://``) inside the
      tail window may start such a match before the cut;
    * a trailing run longer than ``_REDACT_MAX_TRAILING_RUN_CHARS`` with no
      whitespace/comma/semicolon in it means the value at the cut is longer
      than any keyword-led construct, so its match may also be under way;
    * a quoted credential value that is not closed on its own line may go on
      to a closing quote later in the body (F-HP-4b), so a prefix holding one
      disqualifies itself;
    * a caller cap that reaches into the tail window (or a registered value
      that could straddle the cut at that cap) redacts the whole body.

    When none of those holds, every match inside the prefix is identical in
    the whole body, any match that starts after the cut alters only output at
    or after the redacted prefix's length, and that length exceeds ``limit``
    -- so the caller's cap keeps exactly the characters this returned.
    """
    if limit <= 0 or len(text) <= _REDACT_PREFIX_SCAN_CHARS:
        return redact_sensitive_error_text(text)
    if limit > _REDACT_PREFIX_SCAN_CHARS - _REDACT_PREFIX_TAIL_CHARS:
        # The caller's cap reaches into the boundary-inspection window itself;
        # redact the whole body so a construct near the cut is never misjudged.
        return redact_sensitive_error_text(text)
    if (
        _EPHEMERAL_SENSITIVE_VALUES.get()
        and limit + _MAX_EPHEMERAL_VALUE_CHARS >= _REDACT_PREFIX_SCAN_CHARS
    ):
        # A registered value could straddle the prefix cut at this cap; the
        # whole body is redacted so none of it is lost.
        return redact_sensitive_error_text(text)
    prefix = text[:_REDACT_PREFIX_SCAN_CHARS]
    tail = prefix[-_REDACT_PREFIX_TAIL_CHARS:]
    if _REDACT_TAIL_MARKER_RE.search(tail) is not None:
        return redact_sensitive_error_text(text)
    last_break_end = 0
    for match in _REDACT_RUN_BREAK_RE.finditer(tail):
        last_break_end = match.end()
    if len(tail) - last_break_end > _REDACT_MAX_TRAILING_RUN_CHARS:
        return redact_sensitive_error_text(text)
    if ('"' in prefix or "'" in prefix) and _REDACT_UNCLOSED_QUOTED_RE.search(
        prefix
    ) is not None:
        return redact_sensitive_error_text(text)
    sanitized = prefix
    for (pattern, replacement), prefilter in zip(
        _SECRET_TEXT_REPLACEMENTS, _PASS_PREFILTERS, strict=True
    ):
        if prefilter is not None and not prefilter(sanitized):
            continue
        sanitized, reaches_end = _sub_reaching_end(pattern, replacement, sanitized)
        if reaches_end:
            return redact_sensitive_error_text(text)
    if len(sanitized) <= limit:
        return redact_sensitive_error_text(text)
    return _redact_registered_values(sanitized)


def safe_exception_message(
    exc: BaseException,
    *,
    fallback: str = "Provider request failed unexpectedly.",
) -> str:
    """Return a redacted, non-empty exception message."""
    message = redact_sensitive_error_text(str(exc).strip())
    return message or fallback


def format_user_error_preview(exc: BaseException, *, max_len: int = 200) -> str:
    """Return a short redacted exception preview for chat surfaces."""
    return safe_exception_message(exc)[:max_len]


def attach_upstream_error_body(
    exc: Exception,
    body: bytes | str,
    *,
    truncated: bool = False,
) -> None:
    """Attach a bounded streamed response body for later safe formatting."""
    setattr(exc, _UPSTREAM_BODY_ATTR, body)
    setattr(exc, _UPSTREAM_BODY_TRUNCATED_ATTR, truncated)


def exception_cause_types(exc: BaseException) -> tuple[str, ...]:
    """Return exception cause type names without logging their contents."""
    return tuple(type(cause).__name__ for cause in _exception_causes(exc))


def redacted_exception_traceback(exc: BaseException) -> str:
    """Format a traceback while redacting recognizable credentials."""
    return redact_sensitive_error_text("".join(traceback.format_exception(exc)))


def extract_upstream_error_detail(exc: Exception) -> UpstreamErrorDetail:
    """Extract bounded, redacted body, exception, and cause-chain details."""
    raw_body = getattr(exc, _UPSTREAM_BODY_ATTR, None)
    body_truncated = bool(getattr(exc, _UPSTREAM_BODY_TRUNCATED_ATTR, False))
    if raw_body is None:
        raw_body = getattr(exc, "body", None)
    if raw_body is None:
        raw_body = _body_from_response(exc)

    body_text = _normalize_body_text(raw_body)
    if body_text is not None:
        # F-HP-4a: the display cap keeps the first 16,384 bytes. The bounded
        # redactor proves the first ERROR_DETAIL_DISPLAY_CAP_BYTES characters
        # of its answer equal the whole-body redaction's (each character is at
        # least one UTF-8 byte, so those characters cover the byte cap), and
        # falls back to the whole body when the cut could land inside a
        # credential.
        body_text = redact_sensitive_error_text_bounded(
            body_text, ERROR_DETAIL_DISPLAY_CAP_BYTES
        )
        body_text, capped = _cap_text_bytes(body_text)
        body_truncated = body_truncated or capped

    exception_text = str(exc).strip() or None
    if exception_text is not None:
        exception_text = redact_sensitive_error_text(exception_text)
        exception_text, _ = _cap_text_bytes(exception_text)

    return UpstreamErrorDetail(
        status_code=_status_code_from_exception(exc),
        body_text=body_text,
        exception_text=exception_text,
        cause_chain_text=_exception_cause_chain_text(exc),
        category_hint=_category_hint_from_body(raw_body, body_text),
        body_truncated=body_truncated,
    )


def format_execution_failure_message(
    failure: ExecutionFailure,
    detail: UpstreamErrorDetail,
    *,
    upstream_name: str,
    request_id: str | None = None,
) -> str:
    """Build a copyable, redacted diagnostic for a finalized execution failure."""
    stable_message = failure.message
    has_upstream_detail = detail.status_code is not None or detail.body_text is not None
    if not has_upstream_detail:
        lines = [stable_message]
        if detail.exception_text and detail.exception_text != stable_message:
            lines.extend(("", "Provider exception:", detail.exception_text))
        if detail.cause_chain_text:
            lines.extend(("", "Caused by:", detail.cause_chain_text))
        _append_request_id_lines(lines, request_id)
        return "\n".join(lines)

    if detail.status_code == 405:
        lines = [
            f"Upstream provider {upstream_name} rejected the request method "
            "or endpoint (HTTP 405)."
        ]
    elif detail.status_code is not None:
        lines = [
            f"Upstream provider {upstream_name} returned HTTP {detail.status_code}."
        ]
    else:
        lines = [f"Upstream provider {upstream_name} returned an error."]

    lines.append(f"Category: {detail.category_hint or failure.kind.value}")
    if stable_message and stable_message != lines[0]:
        lines.append(f"Mapped message: {stable_message}")
    lines.extend(("", "Upstream error:"))
    lines.append(detail.body_text or "(empty upstream error body)")
    if _body_truncation_line_needed(detail):
        lines.append(f"... [truncated after {ERROR_DETAIL_DISPLAY_CAP_BYTES} bytes]")
    _append_request_id_lines(lines, request_id)
    return "\n".join(lines)


def _body_truncation_line_needed(detail: UpstreamErrorDetail) -> bool:
    """Return whether a separate truncation marker is needed."""
    return detail.body_truncated and (
        detail.body_text is None
        or f"truncated after {ERROR_DETAIL_DISPLAY_CAP_BYTES} bytes"
        not in detail.body_text
    )


def _status_code_from_exception(exc: Exception) -> int | None:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    response = getattr(exc, "response", None)
    response_status = getattr(response, "status_code", None)
    return response_status if isinstance(response_status, int) else None


def _body_from_response(exc: Exception) -> Any:
    response = getattr(exc, "response", None)
    if response is None:
        return None
    try:
        return response.json()
    except Exception:
        pass
    try:
        return response.text
    except Exception:
        return None


def _normalize_body_text(body: Any) -> str | None:
    if body is None:
        return None
    if isinstance(body, bytes):
        text = body.decode("utf-8", errors="replace")
    elif isinstance(body, str):
        text = body
    else:
        try:
            return json.dumps(body, ensure_ascii=False, separators=(",", ":"))
        except TypeError:
            text = str(body)
    stripped = text.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
    except ValueError:
        return stripped
    return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))


def _cap_text_bytes(text: str) -> tuple[str, bool]:
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= ERROR_DETAIL_DISPLAY_CAP_BYTES:
        return text, False
    capped = encoded[:ERROR_DETAIL_DISPLAY_CAP_BYTES].decode("utf-8", errors="replace")
    return (
        f"{capped}\n... [truncated after {ERROR_DETAIL_DISPLAY_CAP_BYTES} bytes]",
        True,
    )


def _exception_causes(exc: BaseException) -> tuple[BaseException, ...]:
    causes: list[BaseException] = []
    seen = {id(exc)}
    current: BaseException | None = exc
    while current is not None and len(causes) < _MAX_CAUSE_CHAIN_DEPTH:
        next_exc = current.__cause__ or current.__context__
        if next_exc is None or id(next_exc) in seen:
            break
        seen.add(id(next_exc))
        causes.append(next_exc)
        current = next_exc
    return tuple(causes)


def _exception_cause_chain_text(exc: BaseException) -> str | None:
    lines: list[str] = []
    for cause in _exception_causes(exc):
        raw_text = str(cause).strip()
        lines.append(
            f"{type(cause).__name__}: {redact_sensitive_error_text(raw_text)}"
            if raw_text
            else type(cause).__name__
        )
    if not lines:
        return None
    text, _ = _cap_text_bytes("\n".join(lines))
    return text


def _category_hint_from_body(body: Any, body_text: str | None) -> str | None:
    parsed = body
    if isinstance(parsed, bytes):
        parsed = parsed.decode("utf-8", errors="replace")
    if isinstance(parsed, str):
        try:
            parsed = json.loads(parsed)
        except ValueError:
            parsed = None
    if isinstance(parsed, dict):
        error = parsed.get("error")
        if isinstance(error, dict):
            for key in ("type", "code"):
                value = error.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
        for key in ("type", "code"):
            value = parsed.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    if (
        body_text
        and "model" in body_text.lower()
        and "unsupported" in body_text.lower()
    ):
        return "upstream_model_error"
    return None


def _append_request_id_lines(lines: list[str], request_id: str | None) -> None:
    if request_id:
        lines.extend(("", f"Request ID: {request_id}"))
