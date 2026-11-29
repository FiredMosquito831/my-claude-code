"""DuckDuckGo adapter via the keyless ``ddgs`` metasearch package.

The package is synchronous, so calls run in a worker thread with fresh
engine instances per call (avoiding ``ddgs``'s stock ``wikipedia``/``grokipedia``
priority hijack in ``auto``, the ``duckduckgo``/``yahoo`` ``provider="bing"``
collision, dead ``RatelimitException`` catches, bare-region crashes, and
blocking ``ThreadPoolExecutor.__exit__(wait=True)`` stalls).

DuckDuckGo's own engine answers with its redirect link rather than the
destination (RESEARCH-DDG-WEBSEARCH.md D1): a result arrives as
``//duckduckgo.com/l/?uddg=<target>&rut=<token>`` and an ad as
``duckduckgo.com/y.js?...``. URL unwrapping and ad rejection live in the
shared helper :mod:`my_claude_code.core.websearch.hygiene` alongside query
hygiene and domain filtering.
"""

import asyncio
import time
from collections import deque
from collections.abc import Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Any, ClassVar

from ddgs import DDGS
from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException
from loguru import logger

from my_claude_code.config.duckduckgo_profiles import CHALLENGE_MARKERS
from my_claude_code.config.websearch_catalog import DDGS_SAFESEARCH_ALIASES
from my_claude_code.core.rate_limit import retry_after_seconds
from my_claude_code.core.websearch.hygiene import (
    inject_site_operators,
    is_ddg_ad_url,
    sanitize_ddg_query,
    unwrap_ddg_redirect,
    url_matches_domain_filters,
)
from my_claude_code.core.websearch.models import (
    WebSearchRequestOptions,
    WebSearchResponse,
    WebSearchResultItem,
)

from ..base import BaseWebSearchProvider
from ..errors import (
    KIND_DETAIL_CHALLENGE,
    KIND_DETAIL_TIMEOUT,
    WebSearchAuthError,
    WebSearchError,
    WebSearchInvalidRequestError,
    WebSearchQuotaError,
    WebSearchRateLimitError,
    WebSearchUpstreamError,
)
from ._common import TIME_RANGE_TO_DDGS

#: Preserve a reference to the real ``DDGS`` class so tests that monkeypatch
#: ``my_claude_code.websearch.adapters.ddgs.DDGS`` with a ``FakeDDGS`` stub
#: keep driving their stub directly.
_REAL_DDGS = DDGS

#: Curated web-first engine order for ``DDGS_BACKEND=""`` / ``"auto"``.
#: Excludes ``wikipedia`` / ``grokipedia`` priority hijacks (still selectable
#: explicitly) and skips ``disabled=True`` engines (``bing``, ``google``,
#: ``yandex``).
CURATED_AUTO_ENGINES: tuple[str, ...] = (
    "duckduckgo",
    "brave",
    "startpage",
    "mojeek",
    "yahoo",
)

#: Disabled text engines in ``ddgs==9.16.1``.
DISABLED_DDGS_ENGINES: frozenset[str] = frozenset({"bing", "google", "yandex"})

#: Grace window (seconds) to wait for remaining engines once at least one
#: engine has already returned results (but fewer than ``max_results``).
_SECONDARY_ENGINE_GRACE_SECONDS = 1.5

_BARE_REGION_MAP: dict[str, str] = {
    "ar": "ar-es",
    "au": "au-en",
    "br": "br-pt",
    "ca": "ca-en",
    "cn": "zh-cn",
    "de": "de-de",
    "en": "us-en",
    "es": "es-es",
    "fr": "fr-fr",
    "gb": "uk-en",
    "ie": "ie-en",
    "in": "in-en",
    "it": "it-it",
    "jp": "jp-jp",
    "kr": "kr-kr",
    "mx": "mx-es",
    "nl": "nl-nl",
    "nz": "nz-en",
    "pl": "pl-pl",
    "ru": "ru-ru",
    "se": "se-sv",
    "sg": "sg-en",
    "tw": "tw-tzh",
    "uk": "uk-en",
    "us": "us-en",
    "za": "za-en",
}

_VALID_SAFESEARCH = frozenset({"on", "moderate", "off"})
_VALID_TIMELIMITS = frozenset({"d", "w", "m", "y"})


class _DdgsHttpStatusError(DDGSException):
    """Non-200 HTTP response captured from a ``ddgs`` engine request."""

    def __init__(
        self,
        engine_name: str,
        status_code: int,
        *,
        headers: Mapping[str, str] | None = None,
        body: str = "",
    ) -> None:
        self.engine_name = engine_name
        self.status_code = status_code
        self.headers = headers or {}
        self.body = body
        super().__init__(f"{engine_name}: HTTP {status_code}")


class _DdgsChallengeError(DDGSException):
    """Bot check detected on an HTTP response with zero results."""

    def __init__(
        self,
        engine_name: str,
        status_code: int,
        markers: tuple[str, ...],
        *,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self.engine_name = engine_name
        self.status_code = status_code
        self.markers = markers
        self.headers = headers or {}
        super().__init__(
            f"{engine_name}: challenge detected (HTTP {status_code}; {', '.join(markers)})"
        )


@dataclass(slots=True)
class _EngineCapture:
    last_status: int | None = None
    last_headers: Mapping[str, str] | None = None
    last_body: str = ""


def normalize_ddgs_region(raw: str) -> str:
    """Normalize a ``DDGS_REGION`` value to ``xx-yy`` so engines never crash on split."""

    value = raw.strip().lower()
    if not value:
        return "us-en"
    if value == "wt-wt":
        return value
    if "-" in value:
        left, right = value.split("-", 1)
        left = left.strip()
        right = right.strip()
        if left and right:
            return f"{left}-{right}"
        if left in _BARE_REGION_MAP:
            return _BARE_REGION_MAP[left]
        return "us-en"
    if value in _BARE_REGION_MAP:
        return _BARE_REGION_MAP[value]
    if len(value) == 2 and value.isalpha():
        return f"{value}-{value}"
    return "us-en"


def normalize_ddgs_safesearch(raw: str) -> str:
    """Normalize ``DDGS_SAFESEARCH`` to ``on`` / ``moderate`` / ``off``."""

    value = raw.strip().lower()
    if not value:
        return "moderate"
    aliased = DDGS_SAFESEARCH_ALIASES.get(value, value)
    if aliased in _VALID_SAFESEARCH:
        return aliased
    logger.warning("Invalid DDGS_SAFESEARCH value {!r}; using 'moderate'", raw)
    return "moderate"


def normalize_ddgs_timelimit(raw: str) -> str | None:
    """Normalize ``DDGS_TIMELIMIT`` to ``d`` / ``w`` / ``m`` / ``y`` or ``None``."""

    value = raw.strip().lower()
    if not value:
        return None
    if value in _VALID_TIMELIMITS:
        return value
    logger.warning("Invalid DDGS_TIMELIMIT value {!r}; ignoring timelimit", raw)
    return None


def resolve_ddgs_engine_keys(
    backend: str, available_engines: Mapping[str, Any]
) -> list[str]:
    """Resolve ordered ``ddgs`` text engine names, avoiding encyclopedia hijacks."""

    cleaned = backend.strip().lower()
    if not cleaned or cleaned in {"auto", "all"}:
        return [name for name in CURATED_AUTO_ENGINES if name in available_engines]

    selected: list[str] = []
    seen: set[str] = set()
    for token in cleaned.split(","):
        name = token.strip().lower()
        if not name:
            continue
        if name in {"auto", "all"}:
            for auto_name in CURATED_AUTO_ENGINES:
                if auto_name in available_engines and auto_name not in seen:
                    seen.add(auto_name)
                    selected.append(auto_name)
            continue
        if name in available_engines:
            if name not in seen:
                seen.add(name)
                selected.append(name)
            continue
        if name in DISABLED_DDGS_ENGINES:
            logger.warning(
                "DDGS_BACKEND={!r} is disabled in ddgs 9.16.1; skipping", name
            )
        else:
            logger.warning("DDGS_BACKEND={!r} is unavailable in ddgs; skipping", name)

    if selected:
        return selected
    logger.warning(
        "No enabled DDGS backends matched {!r}; falling back to curated auto profile",
        backend,
    )
    return [name for name in CURATED_AUTO_ENGINES if name in available_engines]


def _challenge_markers(text: str) -> tuple[str, ...]:
    if not text:
        return ()
    folded = text.casefold()
    return tuple(marker for marker in CHALLENGE_MARKERS if marker.casefold() in folded)


class DdgsWebSearchProvider(BaseWebSearchProvider):
    """Keyless metasearch over public engines (DuckDuckGo/Brave/Startpage/Mojeek/Yahoo)."""

    PROVIDER_ID: ClassVar[str] = "ddgs"
    SUPPORTS_DOMAINS: ClassVar[bool] = True

    async def _search_with_key(
        self,
        query: str,
        key: str,
        key_index: int,
        *,
        max_results: int,
        allowed_domains: tuple[str, ...],
        blocked_domains: tuple[str, ...],
    ) -> WebSearchResponse:
        return await self._search_with_key_options(
            query,
            key,
            key_index,
            max_results=max_results,
            allowed_domains=allowed_domains,
            blocked_domains=blocked_domains,
            request_options=None,
        )

    async def _search_with_key_options(
        self,
        query: str,
        key: str,
        key_index: int,
        *,
        max_results: int,
        allowed_domains: tuple[str, ...],
        blocked_domains: tuple[str, ...],
        request_options: WebSearchRequestOptions | None = None,
    ) -> WebSearchResponse:
        clean_query = sanitize_ddg_query(query) or query
        upstream_query = inject_site_operators(clean_query, allowed_domains)
        fetch_limit = (
            min(max(max_results * 2, max_results), 30)
            if (allowed_domains or blocked_domains)
            else max_results
        )
        try:
            if request_options is None:
                rows = await asyncio.to_thread(
                    self._run_text_search,
                    upstream_query,
                    fetch_limit,
                )
            else:
                rows = await asyncio.to_thread(
                    self._run_text_search_options,
                    upstream_query,
                    fetch_limit,
                    request_options,
                )
        except RatelimitException as exc:
            raise WebSearchRateLimitError(
                self.provider_id, f"ddgs engine rate limit: {exc}"
            ) from exc
        except _DdgsChallengeError as exc:
            raise WebSearchRateLimitError(
                self.provider_id,
                f"ddgs bot check encountered ({exc})",
                status_code=exc.status_code,
                retry_after_seconds=retry_after_seconds(exc.headers),
                kind_detail=KIND_DETAIL_CHALLENGE,
            ) from exc
        except _DdgsHttpStatusError as exc:
            raise self._map_http_status_error(exc) from exc
        except TimeoutException as exc:
            raise WebSearchUpstreamError(
                self.provider_id,
                f"ddgs search timed out: {exc}",
                kind_detail=KIND_DETAIL_TIMEOUT,
            ) from exc
        except DDGSException as exc:
            raise self._map_ddgs_exception(exc) from exc
        except Exception as exc:
            raise WebSearchUpstreamError(
                self.provider_id,
                f"ddgs search failed ({type(exc).__name__}): {exc}",
            ) from exc
        safe_rows = rows if isinstance(rows, list) else []
        items = tuple(
            item
            for row in safe_rows
            if (item := _result_item(row)) is not None
            and url_matches_domain_filters(
                item.url,
                allowed_domains=allowed_domains,
                blocked_domains=blocked_domains,
            )
        )[:max_results]
        return WebSearchResponse(
            provider=self.provider_id,
            query=query,
            results=items,
            key_index=key_index,
            cost_usd=None,
            http_status=200,
        )

    def _map_http_status_error(self, exc: _DdgsHttpStatusError) -> WebSearchError:
        status = exc.status_code
        markers = _challenge_markers(exc.body)
        retry_after = retry_after_seconds(exc.headers)
        if status == 202 or markers:
            detail = f"HTTP {status}"
            if markers:
                detail = f"{detail}; {', '.join(markers)}"
            return WebSearchRateLimitError(
                self.provider_id,
                f"ddgs bot check encountered ({detail})",
                status_code=status,
                retry_after_seconds=retry_after,
                kind_detail=KIND_DETAIL_CHALLENGE,
            )
        if status == 429:
            return WebSearchRateLimitError(
                self.provider_id,
                f"ddgs engine rate limited (HTTP {status})",
                status_code=status,
                retry_after_seconds=retry_after,
            )
        if status in (401, 403):
            return WebSearchAuthError(
                self.provider_id,
                f"ddgs engine refused access (HTTP {status})",
                status_code=status,
            )
        if status == 402:
            return WebSearchQuotaError(
                self.provider_id,
                f"ddgs engine quota refused (HTTP {status})",
                status_code=status,
            )
        if status in (400, 404, 405, 422):
            return WebSearchInvalidRequestError(
                self.provider_id,
                f"ddgs engine rejected request (HTTP {status})",
                status_code=status,
            )
        return WebSearchUpstreamError(
            self.provider_id,
            f"ddgs search failed: HTTP {status}",
            status_code=status,
        )

    def _map_ddgs_exception(self, exc: DDGSException) -> WebSearchError:
        message = str(exc)
        lower = message.lower()
        if any(
            token in lower
            for token in ("202", "challenge", "anomaly-modal", "bots use duckduckgo")
        ):
            return WebSearchRateLimitError(
                self.provider_id,
                f"ddgs bot check encountered: {message}",
                kind_detail=KIND_DETAIL_CHALLENGE,
            )
        if any(
            token in lower
            for token in ("429", "ratelimit", "rate limit", "too many requests")
        ):
            return WebSearchRateLimitError(
                self.provider_id,
                f"ddgs engine rate limit: {message}",
                status_code=429,
            )
        if "timed out" in lower or "timeout" in lower:
            return WebSearchUpstreamError(
                self.provider_id,
                f"ddgs search timed out: {message}",
                kind_detail=KIND_DETAIL_TIMEOUT,
            )
        if "403" in lower and "forbidden" in lower:
            return WebSearchAuthError(
                self.provider_id,
                f"ddgs engine refused access: {message}",
                status_code=403,
            )
        return WebSearchUpstreamError(
            self.provider_id, f"ddgs search failed: {message}"
        )

    def _run_text_search(self, query: str, max_results: int) -> list[dict[str, Any]]:
        return self._run_text_search_options(query, max_results, None)

    def _run_text_search_options(
        self,
        query: str,
        max_results: int,
        request_options: WebSearchRequestOptions | None = None,
    ) -> list[dict[str, Any]]:
        if DDGS is not _REAL_DDGS:
            return self._run_legacy_ddgs_stub(query, max_results, request_options)
        return self._run_curated_text_search(query, max_results, request_options)

    def _run_legacy_ddgs_stub(
        self,
        query: str,
        max_results: int,
        request_options: WebSearchRequestOptions | None,
    ) -> list[dict[str, Any]]:
        options = self._config.options
        kwargs: dict[str, Any] = {"max_results": max_results}
        if backend := options.get("DDGS_BACKEND", ""):
            kwargs["backend"] = backend
        if region := options.get("DDGS_REGION", ""):
            kwargs["region"] = region
        timelimit = (
            TIME_RANGE_TO_DDGS.get(request_options.time_range, "")
            if request_options is not None and request_options.time_range is not None
            else ""
        ) or options.get("DDGS_TIMELIMIT", "")
        if timelimit:
            kwargs["timelimit"] = timelimit
        if safesearch := options.get("DDGS_SAFESEARCH", ""):
            kwargs["safesearch"] = DDGS_SAFESEARCH_ALIASES.get(
                safesearch.lower(), safesearch
            )
        return DDGS(
            proxy=self._config.proxy, timeout=int(self._config.http_timeout)
        ).text(query, **kwargs)

    def _run_curated_text_search(
        self,
        query: str,
        max_results: int,
        request_options: WebSearchRequestOptions | None,
    ) -> list[dict[str, Any]]:
        from ddgs.engines import ENGINES
        from ddgs.results import ResultsAggregator
        from ddgs.similarity import SimpleFilterRanker

        options = self._config.options
        text_engines = ENGINES["text"]
        engine_keys = resolve_ddgs_engine_keys(
            options.get("DDGS_BACKEND", ""), text_engines
        )

        raw_region = options.get("DDGS_REGION", "")
        if not raw_region and request_options is not None:
            country = (request_options.country or "").strip()
            language = (request_options.language or "").strip()
            if country and language:
                raw_region = f"{country}-{language}"
            elif country:
                raw_region = country
        region = normalize_ddgs_region(raw_region)

        raw_timelimit = (
            TIME_RANGE_TO_DDGS.get(request_options.time_range, "")
            if request_options is not None and request_options.time_range is not None
            else ""
        ) or options.get("DDGS_TIMELIMIT", "")
        timelimit = normalize_ddgs_timelimit(raw_timelimit)
        safesearch = normalize_ddgs_safesearch(options.get("DDGS_SAFESEARCH", ""))

        timeout_s = max(1.0, float(self._config.http_timeout))
        timeout_int = max(1, int(timeout_s))
        engines = []
        captures: dict[str, _EngineCapture] = {}
        for key in engine_keys:
            engine_cls = text_engines[key]
            engine = engine_cls(proxy=self._config.proxy, timeout=timeout_int)
            capture = _EngineCapture()
            captures[key] = capture
            _attach_request_capture(engine, capture)
            engines.append((key, engine))

        aggregator: ResultsAggregator[set[str]] = ResultsAggregator(
            {"href", "image", "url", "embed_url"}
        )
        errors: list[Exception] = []
        succeeded_engines: list[str] = []
        deadline = time.monotonic() + timeout_s
        grace_deadline: float | None = None
        max_concurrent = min(
            max(1, len(engines)),
            max(2, ((max_results or 10) + 9) // 10 + 1),
        )
        executor = ThreadPoolExecutor(
            max_workers=max_concurrent,
            thread_name_prefix="MCC-DDGS",
        )
        queued = deque(engines)
        pending: dict[Future[Any], str] = {}
        try:
            while queued or pending:
                if max_results and len(aggregator) >= max_results:
                    break
                if len(aggregator) > 0 and grace_deadline is None:
                    grace_deadline = min(
                        deadline, time.monotonic() + _SECONDARY_ENGINE_GRACE_SECONDS
                    )
                if grace_deadline is not None and time.monotonic() >= grace_deadline:
                    break
                while queued and len(pending) < max_concurrent:
                    key, engine = queued.popleft()
                    future = executor.submit(
                        engine.search,
                        query,
                        region=region,
                        safesearch=safesearch,
                        timelimit=timelimit,
                        page=1,
                    )
                    pending[future] = key

                if not pending:
                    break
                active_deadline = (
                    grace_deadline if grace_deadline is not None else deadline
                )
                wait_budget = active_deadline - time.monotonic()
                if wait_budget <= 0:
                    if len(aggregator) == 0:
                        errors.append(TimeoutException("timed out"))
                    break
                done, _ = wait(
                    pending.keys(),
                    timeout=wait_budget,
                    return_when=FIRST_COMPLETED,
                )
                if not done:
                    if len(aggregator) == 0:
                        errors.append(TimeoutException("timed out"))
                    break
                for future in done:
                    engine_key = pending.pop(future)
                    capture = captures[engine_key]
                    try:
                        rows = future.result()
                    except Exception as exc:
                        errors.append(exc)
                        logger.debug("ddgs engine {} failed: {!r}", engine_key, exc)
                        continue
                    if rows:
                        aggregator.extend(rows)
                        succeeded_engines.append(engine_key)
                    else:
                        markers = _challenge_markers(capture.last_body)
                        if capture.last_status in (202, 403, 429) or markers:
                            errors.append(
                                _DdgsChallengeError(
                                    engine_key,
                                    capture.last_status or 200,
                                    markers,
                                    headers=capture.last_headers,
                                )
                            )
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        results = aggregator.extract_dicts()
        if results:
            ranked = SimpleFilterRanker().rank(results, query)
            logger.debug(
                "ddgs succeeded via engines={} count={}",
                succeeded_engines,
                len(ranked),
            )
            return ranked[:max_results] if max_results else ranked

        if errors:
            raise _select_primary_error(errors)
        raise DDGSException("No results found.")


def _attach_request_capture(engine: Any, capture: _EngineCapture) -> None:
    """Wrap ``engine.request`` to preserve non-200 status/headers/body for classification."""

    http_client = getattr(engine, "http_client", None)
    if http_client is None:
        return

    def wrapped_request(*args: Any, **kwargs: Any) -> Any:
        resp = http_client.request(*args, **kwargs)
        status_code = getattr(resp, "status_code", None)
        inner = getattr(resp, "_resp", None)
        raw_headers = (
            getattr(inner, "headers", None)
            if inner is not None
            else getattr(resp, "headers", None)
        )
        headers = (
            {str(k).lower(): str(v) for k, v in raw_headers.items()}
            if raw_headers is not None and hasattr(raw_headers, "items")
            else None
        )
        body = getattr(resp, "text", "") or ""
        capture.last_status = status_code
        capture.last_headers = headers
        capture.last_body = body
        if status_code == 200:
            return body
        raise _DdgsHttpStatusError(
            getattr(engine, "name", "ddgs"),
            int(status_code) if status_code is not None else 502,
            headers=headers,
            body=body,
        )

    engine.request = wrapped_request


def _select_primary_error(errors: list[Exception]) -> Exception:
    """Pick the most informative failure across engines when zero results arrived."""

    def priority(exc: Exception) -> int:
        if isinstance(exc, (_DdgsChallengeError, RatelimitException)):
            return 0
        if isinstance(exc, _DdgsHttpStatusError):
            if exc.status_code in (202, 429):
                return 0
            if exc.status_code in (401, 402, 403):
                return 1
            return 2
        if isinstance(exc, TimeoutException):
            return 3
        return 4

    return min(errors, key=priority)


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _is_ad(href: str) -> bool:
    """Whether a row is an ad: the engine's ``y.js`` click link, either scheme form."""

    return is_ddg_ad_url(href)


def _result_item(row: Any) -> WebSearchResultItem | None:
    """One engine row as MCC's item: ``None`` for an ad or a row with no link."""

    if not isinstance(row, dict):
        return None
    href = _text(row.get("href"))
    if not href or _is_ad(href):
        return None
    destination = _destination(href)
    return WebSearchResultItem(
        title=_text(row.get("title")),
        url=href if destination is None else destination,
        snippet=_text(row.get("body")),
        content=None,
        published=None,
    )


def _destination(href: str) -> str | None:
    """The destination a ``/l/?uddg=`` redirect names, or ``None`` to keep ``href``."""

    return unwrap_ddg_redirect(href)
