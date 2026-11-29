"""Shared DuckDuckGo URL unwrapping, query hygiene, and domain-filter helpers."""

import re
from collections.abc import Iterable
from urllib.parse import unquote, urljoin, urlsplit

_DDG_HOST = "duckduckgo.com"
_DDG_RESULT_PATH = "/l/"
_DDG_AD_PATH = "/y.js"

DEFAULT_DDG_QUERY_MAX_CHARS = 400
MAX_DDG_SITE_INJECT_DOMAINS = 3

_LEADING_BANG_RE = re.compile(r"^(?:!+[A-Za-z0-9_]+\s+)+")
_EXPLICIT_SITE_RE = re.compile(r"(?i)(?:^|\s|\()site:")


def is_absolute_http_url(value: str) -> bool:
    """Return True when ``value`` parses as an ``http`` or ``https`` URL with a host."""

    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return parts.scheme in {"http", "https"} and bool(parts.hostname)


def duckduckgo_path(href: str) -> str | None:
    """Return the path when ``href`` targets ``duckduckgo.com``, else ``None``."""

    try:
        parts = urlsplit(href)
    except ValueError:
        return None
    if parts.scheme not in {"", "http", "https"}:
        return None
    if (parts.hostname or "").lower() != _DDG_HOST:
        return None
    return parts.path


def is_ddg_ad_url(href: str) -> bool:
    """Return True for DuckDuckGo ``/y.js`` ad click URLs (absolute or scheme-relative)."""

    return duckduckgo_path(href) == _DDG_AD_PATH


def _parameter_value(query: str, name: str) -> str | None:
    """Extract raw ``name=...`` to the end of ``query`` so unencoded ``&`` survives."""

    prefix = f"{name}="
    start = 0
    while start <= len(query):
        if query.startswith(prefix, start):
            return query[start + len(prefix) :]
        boundary = query.find("&", start)
        if boundary < 0:
            return None
        start = boundary + 1
    return None


def _without_rut(value: str) -> str:
    """Trim DuckDuckGo's trailing ``&rut=<token>`` without truncating earlier ``&``."""

    marker = "&rut="
    at = value.rfind(marker)
    if at < 0:
        return value
    token = value[at + len(marker) :]
    if not token or any(char in token for char in "&/?# "):
        return value
    return value[:at]


def _unwrap_uddg_query(query: str) -> str | None:
    value = _parameter_value(query, "uddg")
    if not value:
        return None
    value = _without_rut(value).strip()
    if not value:
        return None
    if is_absolute_http_url(value):
        return value
    decoded = unquote(value).strip()
    return decoded if is_absolute_http_url(decoded) else None


def unwrap_ddg_redirect(href: str, *, page_url: str | None = None) -> str | None:
    """Unwrap DuckDuckGo ``/l/?uddg=`` redirects and reject ``/y.js`` ad links.

    When ``page_url`` is omitted (used by the ``ddgs`` adapter), non-redirect
    URLs return ``None`` so the caller keeps the engine's ``href`` untouched.
    When ``page_url`` is provided (used by ``duckduckgo_lite.destination``),
    relative links are resolved against ``page_url`` and ad/unusable links
    return ``None``.
    """

    if page_url is None:
        if duckduckgo_path(href) != _DDG_RESULT_PATH:
            return None
        return _unwrap_uddg_query(urlsplit(href).query)

    cleaned = href.strip()
    if not cleaned:
        return None
    try:
        absolute = urljoin(page_url, cleaned)
        parts = urlsplit(absolute)
    except ValueError:
        return None
    host = (parts.hostname or "").lower()
    if host == _DDG_HOST and parts.path == _DDG_AD_PATH:
        return None
    if host == _DDG_HOST and parts.path == _DDG_RESULT_PATH:
        return _unwrap_uddg_query(parts.query)
    return absolute if is_absolute_http_url(absolute) else None


def sanitize_ddg_query(
    query: str, *, max_chars: int = DEFAULT_DDG_QUERY_MAX_CHARS
) -> str:
    """Collapse whitespace, neutralize accidental leading ``!bang``, and bound length."""

    collapsed = " ".join(query.split())
    if not collapsed:
        return ""
    cleaned = _LEADING_BANG_RE.sub("", collapsed).strip()
    if not cleaned:
        cleaned = collapsed
    if max_chars <= 0 or len(cleaned) <= max_chars:
        return cleaned

    head = cleaned[:max_chars]
    last_space = head.rfind(" ")
    if last_space > max_chars // 2:
        candidate = head[:last_space].rstrip()
    else:
        candidate = head.rstrip()
    if not candidate:
        candidate = head

    if candidate.count('"') % 2 == 1:
        if candidate.endswith('"'):
            candidate = candidate[:-1].rstrip()
        elif len(candidate) + 1 <= max_chars:
            candidate = f'{candidate}"'
        else:
            trimmed = candidate[:-1].rstrip()
            if trimmed.count('"') % 2 == 1 and len(trimmed) + 1 <= max_chars:
                candidate = f'{trimmed}"'
            else:
                idx = candidate.rfind('"')
                if idx >= 0:
                    candidate = (candidate[:idx] + candidate[idx + 1 :]).strip()
    return candidate or cleaned[:max_chars]


def normalize_domains(domains: Iterable[str]) -> tuple[str, ...]:
    """Normalize domain filter rules into deduplicated lowercase hostnames."""

    seen: set[str] = set()
    normalized: list[str] = []
    for raw in domains:
        text = raw.strip().lower()
        if not text:
            continue
        if "://" in text:
            try:
                host = (urlsplit(text).hostname or "").lower()
            except ValueError:
                continue
        else:
            host = text.split("/", 1)[0].split(":", 1)[0]
        host = host.strip(".")
        if host and host not in seen:
            seen.add(host)
            normalized.append(host)
    return tuple(normalized)


def inject_site_operators(
    query: str,
    allowed_domains: Iterable[str],
    *,
    max_site_clauses: int = MAX_DDG_SITE_INJECT_DOMAINS,
) -> str:
    """Append ``site:`` filters for up to ``max_site_clauses`` allowed domains."""

    if not query:
        return query
    allowed = normalize_domains(allowed_domains)
    if not allowed or len(allowed) > max_site_clauses:
        return query
    if _EXPLICIT_SITE_RE.search(query):
        return query
    if len(allowed) == 1:
        return f"{query} site:{allowed[0]}"
    clauses = " OR ".join(f"site:{host}" for host in allowed)
    return f"{query} ({clauses})"


def url_matches_domain_filters(
    url: str,
    *,
    allowed_domains: Iterable[str] = (),
    blocked_domains: Iterable[str] = (),
) -> bool:
    """Return True when ``url``'s host satisfies ``allowed_domains`` and ``blocked_domains``."""

    allowed = normalize_domains(allowed_domains)
    blocked = normalize_domains(blocked_domains)
    if not allowed and not blocked:
        return True
    try:
        host = (urlsplit(url).hostname or "").strip().lower().rstrip(".")
    except ValueError:
        return False
    if not host:
        return False
    for rule in blocked:
        if host == rule or host.endswith(f".{rule}"):
            return False
    if allowed:
        return any(host == rule or host.endswith(f".{rule}") for rule in allowed)
    return True
