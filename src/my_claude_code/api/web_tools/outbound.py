"""Outbound HTTP for web_search / web_fetch (client, body caps, logging)."""

import asyncio
import codecs
import math
import socket
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.message import Message
from urllib.parse import urljoin, urlparse
from uuid import uuid4
from weakref import WeakKeyDictionary

import aiohttp
import httpx
from aiohttp import ClientSession, ClientTimeout, TCPConnector
from aiohttp.abc import AbstractResolver, ResolveResult
from loguru import logger

from my_claude_code.config.duckduckgo_profiles import DuckDuckGoRequest
from my_claude_code.config.settings import Settings, get_settings
from my_claude_code.config.websearch_catalog import WEBSEARCH_CATALOG
from my_claude_code.core.rate_limit import retry_after_seconds
from my_claude_code.core.websearch.cache import SearchCacheKey, get_search_dedup_cache
from my_claude_code.core.websearch.models import (
    WebSearchRequestOptions,
    WebSearchResponse,
)
from my_claude_code.websearch.errors import (
    KIND_DETAIL_BAD_JSON,
    KIND_DETAIL_BENCHED,
    KIND_DETAIL_CHALLENGE,
    KIND_DETAIL_TIMEOUT,
    KIND_DETAIL_TRANSPORT,
    KIND_DETAIL_UNREADABLE_PAGE,
    WebSearchConfigError,
    WebSearchError,
    WebSearchInvalidRequestError,
    WebSearchRateLimitError,
)
from my_claude_code.websearch.options import read_websearch_options
from my_claude_code.websearch.registry import (
    SearchOutcome,
    SearchRouteOutcome,
    WebSearchRoute,
    _safe_config_url,
    current_telemetry_door,
    current_telemetry_tool_kind,
    ddgs_cache_key,
    emit_route_outcome,
    emit_search_outcome,
    resolve_search_route,
    resolve_websearch_proxy,
    search_with_logging,
    websearch_rotation_sink,
)

from . import constants, duckduckgo_lite, fetch_extract
from .constants import (
    _CLOUDFLARE_CHALLENGE_HEADER,
    _CLOUDFLARE_CHALLENGE_STATUS,
    _CLOUDFLARE_CHALLENGE_VALUE,
    _MAX_FETCH_CHARS,
    _MAX_SEARCH_RESULTS,
    _REDIRECT_RESPONSE_BODY_CAP_BYTES,
    _REQUEST_TIMEOUT_S,
    _WEB_FETCH_REDIRECT_STATUSES,
    _WEB_TOOL_HTTP_HEADERS,
)
from .egress import (
    WebFetchEgressPolicy,
    WebFetchEgressViolation,
    get_validated_stream_addrinfos_for_egress,
)
from .parsers import HTMLTextParser
from .search_chain import run_search_chain
from .search_key_charge import no_chain_key_charge
from .search_providers import runtime_provider

_LEGACY_PROVIDER_ID = "legacy"
_ERROR_MESSAGE_LOG_CHARS = 500
_ORIGINAL_HTTPX_ASYNC_CLIENT = httpx.AsyncClient
_LEGACY_HTTPX_CLIENTS: WeakKeyDictionary[
    asyncio.AbstractEventLoop, tuple[str | None, httpx.AsyncClient]
] = WeakKeyDictionary()


@dataclass(slots=True)
class _SearchRouteTrace:
    route_id: str
    ts_epoch: float
    query: str
    started: float
    primary_provider: str = "unresolved"
    terminal_provider: str = "unresolved"
    providers: list[str] = field(default_factory=list)
    attempt_count: int = 0
    status: str = "error"
    results_count: int = 0
    cost_usd: float | None = None
    error_kind: str | None = "internal"
    error_message: str | None = "web search route did not complete"
    door: str | None = None
    skipped_count: int = 0
    key_rotations: int = 0
    empty_fallback_count: int = 0

    def begin_attempt(self, provider: str) -> int:
        if not self.providers:
            self.primary_provider = provider
        self.providers.append(provider)
        self.terminal_provider = provider
        self.attempt_count += 1
        return self.attempt_count

    def record_skip(self, count: int = 1) -> None:
        self.skipped_count += max(0, count)

    def record_key_rotations(self, count: int) -> None:
        self.key_rotations += max(0, count)

    def record_empty_fallback(self, count: int = 1) -> None:
        self.empty_fallback_count += max(0, count)

    def succeed(
        self,
        provider: str,
        *,
        results_count: int,
        cost_usd: float | None,
    ) -> None:
        self.terminal_provider = provider
        self.status = "success"
        self.results_count = results_count
        self.cost_usd = cost_usd
        self.error_kind = None
        self.error_message = None

    def fail(self, provider: str, error: BaseException) -> None:
        self.terminal_provider = provider
        self.status = "error"
        self.results_count = 0
        self.cost_usd = None
        self.error_kind = _search_error_kind(error)
        self.error_message = str(error)

    def outcome(self) -> SearchRouteOutcome:
        providers = tuple(self.providers) or (self.primary_provider,)
        return SearchRouteOutcome(
            route_id=self.route_id,
            ts_epoch=self.ts_epoch,
            ts_iso=datetime.fromtimestamp(self.ts_epoch, tz=UTC).isoformat(),
            query=self.query,
            primary_provider=self.primary_provider,
            terminal_provider=self.terminal_provider,
            provider_path=providers,
            attempt_count=self.attempt_count,
            fallback_used=len(providers) > 1,
            duration_ms=_elapsed_ms(self.started),
            status=self.status,
            results_count=self.results_count,
            cost_usd=self.cost_usd,
            error_kind=self.error_kind,
            error_message=self.error_message,
            door=self.door,
            skipped_count=self.skipped_count,
            key_rotations=self.key_rotations,
            empty_fallback_count=self.empty_fallback_count,
        )


def _safe_public_host_for_logs(url: str) -> str:
    host = urlparse(url).hostname or ""
    return host[:253]


def _log_web_tool_failure(
    tool_name: str,
    error: BaseException,
    *,
    fetch_url: str | None = None,
) -> None:
    exc_type = type(error).__name__
    if isinstance(error, WebFetchEgressViolation):
        host = _safe_public_host_for_logs(fetch_url) if fetch_url else ""
        logger.warning(
            "web_tool_egress_rejected tool={} exc_type={} host={!r}",
            tool_name,
            exc_type,
            host,
        )
        return
    if tool_name == "web_fetch" and fetch_url:
        logger.warning(
            "web_tool_failure tool={} exc_type={} host={!r}",
            tool_name,
            exc_type,
            _safe_public_host_for_logs(fetch_url),
        )
    else:
        logger.warning("web_tool_failure tool={} exc_type={}", tool_name, exc_type)


def _web_tool_client_error_summary(
    tool_name: str,
    error: BaseException,
    *,
    verbose: bool,
) -> str:
    if tool_name == "web_search" and isinstance(error, WebSearchConfigError):
        return f"web_search unavailable: {error.message}"
    if (
        tool_name == "web_search"
        and isinstance(error, WebSearchError)
        and error.client_summary is not None
    ):
        # Worded by the search route used with no chain set (7.112.1).
        return error.client_summary
    if verbose:
        return f"{tool_name} failed: {type(error).__name__}"
    return "Web tool request failed."


async def _iter_response_body_under_cap(
    response: httpx.Response, max_bytes: int
) -> AsyncIterator[bytes]:
    if max_bytes <= 0:
        return
    received = 0
    async for chunk in response.aiter_bytes(chunk_size=65_536):
        if received >= max_bytes:
            break
        remaining = max_bytes - received
        if len(chunk) <= remaining:
            received += len(chunk)
            yield chunk
            if received >= max_bytes:
                break
        else:
            yield chunk[:remaining]
            break


async def _drain_response_body_capped(response: httpx.Response, max_bytes: int) -> None:
    async for _ in _iter_response_body_under_cap(response, max_bytes):
        pass


async def _read_response_body_capped(response: httpx.Response, max_bytes: int) -> bytes:
    return b"".join(
        [piece async for piece in _iter_response_body_under_cap(response, max_bytes)]
    )


_NUMERIC_RESOLVE_FLAGS = socket.AI_NUMERICHOST | socket.AI_NUMERICSERV
_NAME_RESOLVE_FLAGS = socket.NI_NUMERICHOST | socket.NI_NUMERICSERV


def getaddrinfo_rows_to_resolve_results(
    host: str, addrinfos: list[tuple]
) -> list[ResolveResult]:
    """Map :func:`socket.getaddrinfo` rows to aiohttp :class:`ResolveResult` (ThreadedResolver logic)."""
    out: list[ResolveResult] = []
    for family, _type, proto, _canon, sockaddr in addrinfos:
        if family == socket.AF_INET6:
            if len(sockaddr) < 3:
                continue
            if sockaddr[3]:
                resolved_host, port = socket.getnameinfo(sockaddr, _NAME_RESOLVE_FLAGS)
            else:
                resolved_host, port = sockaddr[:2]
        else:
            assert family == socket.AF_INET, family
            resolved_host, port = sockaddr[0], sockaddr[1]
            resolved_host = str(resolved_host)
            port = int(port)
        out.append(
            ResolveResult(
                hostname=host,
                host=resolved_host,
                port=int(port),
                family=family,
                proto=proto,
                flags=_NUMERIC_RESOLVE_FLAGS,
            )
        )
    return out


class _PinnedEgressStaticResolver(AbstractResolver):
    """Return only pre-validated :class:`ResolveResult` for the outbound request."""

    def __init__(self, results: list[ResolveResult]) -> None:
        self._results = results

    async def resolve(
        self, host: str, port: int = 0, family: int = socket.AF_INET
    ) -> list[ResolveResult]:
        return self._results

    async def close(self) -> None:  # pragma: no cover - aiohttp contract
        return


async def _read_aiohttp_body_capped(
    response: aiohttp.ClientResponse, max_bytes: int
) -> bytes:
    received = 0
    parts: list[bytes] = []
    async for chunk in response.content.iter_chunked(65_536):
        if received >= max_bytes:
            break
        remaining = max_bytes - received
        if len(chunk) <= remaining:
            received += len(chunk)
            parts.append(chunk)
        else:
            parts.append(chunk[:remaining])
            break
    return b"".join(parts)


async def _drain_aiohttp_body_capped(
    response: aiohttp.ClientResponse, max_bytes: int
) -> None:
    if max_bytes <= 0:
        return
    received = 0
    async for chunk in response.content.iter_chunked(65_536):
        received += len(chunk)
        if received >= max_bytes:
            break


@dataclass(frozen=True, slots=True)
class WebSearchRouteMeta:
    """Route and provider metadata returned alongside search results."""

    route_id: str
    primary_provider: str
    terminal_provider: str
    providers_tried: tuple[str, ...]
    fallback_used: bool
    supports_domain_filters: bool
    cache_hit: bool = False


def websearch_proxy_url() -> str | None:
    """Resolve ``WEBSEARCH_PROXY`` using the single registry proxy resolver."""

    return resolve_websearch_proxy()


def _provider_supports_domains(provider_id: str) -> bool:
    if provider_id == _LEGACY_PROVIDER_ID:
        return True
    descriptor = WEBSEARCH_CATALOG.get(provider_id)
    return bool(descriptor.supports_domains) if descriptor is not None else False


async def _run_web_search(
    query: str,
    settings: Settings | None = None,
    *,
    allowed_domains: tuple[str, ...] = (),
    blocked_domains: tuple[str, ...] = (),
) -> list[dict[str, str]]:
    """Run web_search using the configured, explicit fallback route.

    ``allowed_domains``/``blocked_domains`` come from the client's tool
    definition. Providers that cannot filter server-side drop them in
    :meth:`BaseWebSearchProvider.search`, which is recorded per attempt as
    ``supports_domain_filters``.
    """

    settings = settings if settings is not None else get_settings()
    _response, items, _meta = await _run_web_search_response(
        query,
        settings,
        allowed_domains=allowed_domains,
        blocked_domains=blocked_domains,
        capture_meta=False,
    )
    return items[:_MAX_SEARCH_RESULTS]


async def _run_web_search_response(
    query: str,
    settings: Settings | None = None,
    *,
    max_results: int = _MAX_SEARCH_RESULTS,
    allowed_domains: tuple[str, ...] = (),
    blocked_domains: tuple[str, ...] = (),
    provider_override: str | None = None,
    request_options: WebSearchRequestOptions | None = None,
    capture_meta: bool = True,
    bypass_cache: bool = False,
) -> tuple[WebSearchResponse | None, list[dict[str, str]], WebSearchRouteMeta]:
    """Run web_search across all dashboard modes, returning response, items, and route meta."""

    settings = settings if settings is not None else get_settings()
    normalized_override = (
        provider_override.strip().lower()
        if isinstance(provider_override, str) and provider_override.strip()
        else None
    )
    if normalized_override == "auto":
        normalized_override = None

    if not settings.web_search_enabled:
        trace = _SearchRouteTrace(
            route_id=uuid4().hex,
            ts_epoch=time.time(),
            query=query,
            started=time.perf_counter(),
            door=current_telemetry_door(),
        )
        trace.primary_provider = "disabled"
        trace.terminal_provider = "disabled"
        error = WebSearchConfigError(
            "disabled",
            "web search is disabled by WEB_SEARCH_ENABLED=false",
        )
        try:
            trace.fail(trace.terminal_provider, error)
            raise error
        finally:
            emit_route_outcome(trace.outcome())

    if normalized_override is not None:
        if (
            normalized_override != _LEGACY_PROVIDER_ID
            and normalized_override not in WEBSEARCH_CATALOG
        ):
            raise WebSearchInvalidRequestError(
                normalized_override,
                f"unknown web search provider: {normalized_override!r}",
            )
    elif settings.web_search_chain is not None:
        return await _chain_route_search_detail(
            query,
            settings,
            max_results=max_results,
            allowed_domains=allowed_domains,
            blocked_domains=blocked_domains,
            request_options=request_options,
            capture_meta=capture_meta,
            bypass_cache=bypass_cache,
        )

    trace = _SearchRouteTrace(
        route_id=uuid4().hex,
        ts_epoch=time.time(),
        query=query,
        started=time.perf_counter(),
        door=current_telemetry_door(),
    )
    captured_response: list[WebSearchResponse] = []
    try:
        if normalized_override is not None:
            route = WebSearchRoute(
                provider_ids=(
                    ()
                    if normalized_override == _LEGACY_PROVIDER_ID
                    else (normalized_override,)
                ),
                use_legacy_scrape=(normalized_override == _LEGACY_PROVIDER_ID),
                disabled=False,
            )
        else:
            route = resolve_search_route(settings)
        route_context = _route_context_snapshot(
            settings, route, max_results=max_results
        )
        if route.provider_ids:
            trace.primary_provider = route.provider_ids[0]
            trace.terminal_provider = route.provider_ids[0]
        elif route.use_legacy_scrape:
            trace.primary_provider = _LEGACY_PROVIDER_ID
            trace.terminal_provider = _LEGACY_PROVIDER_ID
        else:
            trace.primary_provider = "disabled" if route.disabled else "web_search"
            trace.terminal_provider = trace.primary_provider
        if route.disabled:
            error = WebSearchConfigError(
                "disabled",
                "web search is disabled by WEB_SEARCH_ENABLED=false",
            )
            trace.fail(trace.terminal_provider, error)
            raise error
        items: list[dict[str, str]] | None = None
        legacy_cache_hits: list[bool] = []
        first_empty_fallback: list[
            tuple[list[dict[str, str]], WebSearchResponse, str]
        ] = []
        if route.provider_ids:
            items = await _provider_web_search(
                query,
                settings,
                route,
                trace,
                route_context,
                max_results=max_results,
                allowed_domains=allowed_domains,
                blocked_domains=blocked_domains,
                request_options=request_options,
                on_response=captured_response.append if capture_meta else None,
                empty_fallback_out=first_empty_fallback,
                bypass_cache=bypass_cache,
            )
        if items is None:
            if route.use_legacy_scrape:
                try:
                    items = await _legacy_route_search(
                        query,
                        trace,
                        route_context,
                        max_results=max_results,
                        allowed_domains=allowed_domains,
                        blocked_domains=blocked_domains,
                        request_options=request_options,
                        cache_ttl_seconds=settings.web_search_cache_ttl_seconds,
                        bypass_cache=bypass_cache,
                        on_cache_hit=legacy_cache_hits.append,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    if not first_empty_fallback:
                        raise
                    empty_items, empty_resp, empty_provider = first_empty_fallback[0]
                    if capture_meta:
                        captured_response.append(empty_resp)
                    trace.succeed(
                        empty_provider,
                        results_count=0,
                        cost_usd=empty_resp.cost_usd,
                    )
                    items = empty_items
                else:
                    if not items and first_empty_fallback:
                        empty_items, empty_resp, empty_provider = first_empty_fallback[
                            0
                        ]
                        if capture_meta:
                            captured_response.append(empty_resp)
                        trace.succeed(
                            empty_provider,
                            results_count=0,
                            cost_usd=empty_resp.cost_usd,
                        )
                        items = empty_items
            else:
                error = WebSearchConfigError(
                    "web_search",
                    "web search has no configured route",
                )
                trace.fail(trace.terminal_provider, error)
                raise error
        response = captured_response[-1] if captured_response else None
        terminal = (
            response.provider if response is not None else trace.terminal_provider
        )
        providers_tried = (
            tuple(trace.providers)
            if trace.providers
            else ((terminal,) if terminal not in {"", "unresolved"} else ())
        )
        cache_hit = (
            response.cache_hit
            if response is not None
            else (legacy_cache_hits[-1] if legacy_cache_hits else False)
        )
        meta = WebSearchRouteMeta(
            route_id=trace.route_id,
            primary_provider=trace.primary_provider,
            terminal_provider=terminal,
            providers_tried=providers_tried,
            fallback_used=len(providers_tried) > 1,
            supports_domain_filters=_provider_supports_domains(terminal),
            cache_hit=cache_hit,
        )
        return response, items, meta
    except asyncio.CancelledError as error:
        trace.fail(trace.terminal_provider, error)
        raise
    except Exception as error:
        trace.fail(trace.terminal_provider, error)
        if isinstance(error, WebSearchError) and not isinstance(
            error, WebSearchConfigError
        ):
            error.client_summary = _no_chain_failure_summary(error)
        raise
    finally:
        emit_route_outcome(trace.outcome())


#: What a search service did, in MCC's own words (7.112.1). The provider's
#: own error text never reaches the client here.
_DETAIL_WORDS = {
    KIND_DETAIL_TIMEOUT: "did not answer in time",
    KIND_DETAIL_TRANSPORT: "could not be reached",
    KIND_DETAIL_BAD_JSON: "answered with a body that is not JSON",
    # 7.119.0: the keyless DuckDuckGo hop's results page has a layout none of
    # the declared page profiles reads (``duckduckgo_lite.read_answer``).
    KIND_DETAIL_UNREADABLE_PAGE: "answered with a results page MCC could not read",
}


def _what_the_service_did(error: WebSearchError) -> str:
    status = error.status_code
    if error.kind == "auth":
        return "refused access" if status == 403 else "rejected the API key"
    if error.kind == "quota":
        return "refused the search for a billing or plan limit"
    if error.kind == "invalid":
        return "refused the query or one of its parameters"
    detail = _DETAIL_WORDS.get(error.kind_detail or "")
    if detail is not None:
        return detail
    if status is not None and status >= 500:
        return "answered with a server error"
    return "failed"


def _no_chain_failure_summary(error: WebSearchError) -> str:
    """The client's sentence for a search that failed with no chain set.

    Before 7.112.1 every failure read "Web tool request failed." whatever
    happened. The ``error_code`` beside it is unchanged
    (``streaming._web_search_error_code``); this says what the code means:
    the provider, what it did, and for a 429 how long to wait.
    """
    provider = error.provider
    if isinstance(error, WebSearchRateLimitError):
        wait = error.retry_after_seconds
        if error.kind_detail == KIND_DETAIL_CHALLENGE:
            # 7.119.0: DuckDuckGo's bot check, named in MCC's own words
            # (``duckduckgo_lite``) -- never "no results".
            after = (
                f" Retry after {max(1, math.ceil(wait))}s."
                if wait is not None and wait > 0
                else ""
            )
            return f"web_search rate limited by {provider}: {error.message}{after}"
        if wait is not None and wait > 0:
            return (
                f"web_search rate limited by {provider}: retry after "
                f"{max(1, math.ceil(wait))}s"
            )
        return f"web_search rate limited by {provider}"
    if error.kind_detail == KIND_DETAIL_BENCHED:
        return f"web_search unavailable: {provider}: {error.message}"
    status = f" (HTTP {error.status_code})" if error.status_code is not None else ""
    return f"web_search unavailable: {provider} {_what_the_service_did(error)}{status}"


async def _chain_route_search(
    query: str,
    settings: Settings,
    *,
    allowed_domains: tuple[str, ...],
    blocked_domains: tuple[str, ...],
) -> list[dict[str, str]]:
    """``WEB_SEARCH_CHAIN`` is set: the chain door, with today's route trace.

    The trace, the route row it emits and the results' shape are the ones the
    route above uses; only the walk is the chain's (``search_chain.py``).
    """

    _response, items, _meta = await _chain_route_search_detail(
        query,
        settings,
        allowed_domains=allowed_domains,
        blocked_domains=blocked_domains,
        capture_meta=False,
    )
    return items


def _call_legacy_scrape(
    fn: Callable[..., Awaitable[list[dict[str, str]]]],
    query: str,
    *,
    allowed_domains: tuple[str, ...],
    blocked_domains: tuple[str, ...],
) -> Awaitable[list[dict[str, str]]]:
    if allowed_domains or blocked_domains:
        return fn(
            query,
            allowed_domains=allowed_domains,
            blocked_domains=blocked_domains,
        )
    return fn(query)


async def _chain_route_search_detail(
    query: str,
    settings: Settings,
    *,
    max_results: int = _MAX_SEARCH_RESULTS,
    allowed_domains: tuple[str, ...] = (),
    blocked_domains: tuple[str, ...] = (),
    request_options: WebSearchRequestOptions | None = None,
    capture_meta: bool = True,
    bypass_cache: bool = False,
) -> tuple[WebSearchResponse | None, list[dict[str, str]], WebSearchRouteMeta]:
    trace = _SearchRouteTrace(
        route_id=uuid4().hex,
        ts_epoch=time.time(),
        query=query,
        started=time.perf_counter(),
        door=current_telemetry_door(),
    )
    captured: list[WebSearchResponse | None] = []
    cache_hits: list[bool] = []
    try:
        if (
            not capture_meta
            and max_results == _MAX_SEARCH_RESULTS
            and request_options is None
            and not bypass_cache
        ):
            items = await run_search_chain(
                query,
                settings,
                trace,
                allowed_domains=allowed_domains,
                blocked_domains=blocked_domains,
                # Looked up per call, so a test that replaces the scraper on this
                # module replaces it for the chain too.
                legacy_scrape=lambda text: _call_legacy_scrape(
                    _legacy_web_search_scrape,
                    text,
                    allowed_domains=allowed_domains,
                    blocked_domains=blocked_domains,
                ),
                response_items=_web_search_response_items,
                on_cache_hit=cache_hits.append,
            )
        else:
            items = await run_search_chain(
                query,
                settings,
                trace,
                max_results=max_results,
                allowed_domains=allowed_domains,
                blocked_domains=blocked_domains,
                request_options=request_options,
                legacy_scrape=lambda text: _call_legacy_scrape(
                    _legacy_web_search_scrape,
                    text,
                    allowed_domains=allowed_domains,
                    blocked_domains=blocked_domains,
                ),
                response_items=lambda resp: _web_search_response_items(
                    resp, max_results=max_results
                ),
                on_response=captured.append,
                bypass_cache=bypass_cache,
                on_cache_hit=cache_hits.append,
            )
        response = captured[-1] if captured else None
        terminal = (
            response.provider if response is not None else trace.terminal_provider
        )
        providers_tried = (
            tuple(trace.providers)
            if trace.providers
            else ((terminal,) if terminal not in {"", "unresolved"} else ())
        )
        cache_hit = (
            response.cache_hit
            if response is not None
            else (cache_hits[-1] if cache_hits else False)
        )
        meta = WebSearchRouteMeta(
            route_id=trace.route_id,
            primary_provider=trace.primary_provider,
            terminal_provider=terminal,
            providers_tried=providers_tried,
            fallback_used=len(providers_tried) > 1,
            supports_domain_filters=_provider_supports_domains(terminal),
            cache_hit=cache_hit,
        )
        return response, items, meta
    except asyncio.CancelledError as error:
        trace.fail(trace.terminal_provider, error)
        raise
    except Exception as error:
        trace.fail(trace.terminal_provider, error)
        raise
    finally:
        emit_route_outcome(trace.outcome())


async def _provider_web_search(
    query: str,
    settings: Settings,
    route: WebSearchRoute,
    trace: _SearchRouteTrace,
    route_context: dict[str, object],
    *,
    max_results: int = _MAX_SEARCH_RESULTS,
    allowed_domains: tuple[str, ...] = (),
    blocked_domains: tuple[str, ...] = (),
    request_options: WebSearchRequestOptions | None = None,
    on_response: Callable[[WebSearchResponse], None] | None = None,
    empty_fallback_out: list[tuple[list[dict[str, str]], WebSearchResponse, str]]
    | None = None,
    bypass_cache: bool = False,
) -> list[dict[str, str]] | None:
    """Try the provider route; None means its terminal legacy fallback may run."""

    last_error: BaseException | None = None
    first_empty: tuple[list[dict[str, str]], WebSearchResponse, str] | None = None
    for attempt, provider_id in enumerate(route.provider_ids, start=1):
        has_more = attempt < len(route.provider_ids) or route.use_legacy_scrape
        mark_empty = settings.web_search_fallback_on_empty and has_more
        attempt_number = trace.begin_attempt(provider_id)
        attempt_ts = time.time()
        attempt_started = time.perf_counter()
        try:
            provider = await runtime_provider(settings, provider_id)
        except Exception as error:
            trace.fail(provider_id, error)
            _emit_manual_attempt(
                trace=trace,
                provider=provider_id,
                attempt_number=attempt_number,
                ts_epoch=attempt_ts,
                started=attempt_started,
                status="error",
                error=error,
                route_context=route_context,
                max_results=max_results,
            )
            raise
        try:
            with websearch_rotation_sink(trace.record_key_rotations):
                cache_ttl = (
                    settings.web_search_cache_ttl_seconds
                    if provider_id == "ddgs"
                    else None
                )
                if request_options is None:
                    response = await search_with_logging(
                        provider,
                        query,
                        max_results=max_results,
                        allowed_domains=allowed_domains,
                        blocked_domains=blocked_domains,
                        route_id=trace.route_id,
                        attempt_number=attempt_number,
                        route_context=route_context,
                        key_charge=no_chain_key_charge,
                        mark_empty_outcome=mark_empty,
                        bypass_cache=bypass_cache if cache_ttl is not None else False,
                        cache_ttl_seconds=cache_ttl,
                    )
                else:
                    response = await search_with_logging(
                        provider,
                        query,
                        max_results=max_results,
                        allowed_domains=allowed_domains,
                        blocked_domains=blocked_domains,
                        route_id=trace.route_id,
                        attempt_number=attempt_number,
                        route_context=route_context,
                        key_charge=no_chain_key_charge,
                        request_options=request_options,
                        mark_empty_outcome=mark_empty,
                        bypass_cache=bypass_cache if cache_ttl is not None else False,
                        cache_ttl_seconds=cache_ttl,
                    )
        except asyncio.CancelledError as error:
            trace.fail(provider_id, error)
            raise
        except WebSearchConfigError as error:
            # A selected provider missing credentials/base URL is an operator
            # error, not an upstream outage. Never hide it behind another search.
            trace.fail(provider_id, error)
            raise
        except WebSearchError as error:
            last_error = error
            trace.fail(provider_id, error)
            logger.warning(
                "web_search provider attempt failed provider={} attempt={}/{} error={}",
                provider_id,
                attempt,
                len(route.provider_ids),
                error,
            )
        except Exception as error:
            last_error = error
            trace.fail(provider_id, error)
            logger.warning(
                "web_search provider unexpected error provider={} attempt={}/{} error={}",
                provider_id,
                attempt,
                len(route.provider_ids),
                error,
            )
        else:
            if max_results == _MAX_SEARCH_RESULTS:
                results = _web_search_response_items(response)
            else:
                results = _web_search_response_items(response, max_results=max_results)
            if not results and mark_empty:
                trace.record_empty_fallback()
                if first_empty is None:
                    first_empty = (results, response, provider_id)
                continue
            if on_response is not None:
                on_response(response)
            trace.succeed(
                provider_id,
                results_count=len(results),
                cost_usd=response.cost_usd,
            )
            return results

    if route.use_legacy_scrape:
        if empty_fallback_out is not None and first_empty is not None:
            empty_fallback_out.append(first_empty)
        return None
    if first_empty is not None:
        empty_results, empty_resp, empty_provider = first_empty
        if on_response is not None:
            on_response(empty_resp)
        trace.succeed(
            empty_provider,
            results_count=0,
            cost_usd=empty_resp.cost_usd,
        )
        return empty_results
    if last_error is not None:
        raise last_error
    raise WebSearchConfigError(
        "web_search",
        "web search provider route is empty",
    )


async def _legacy_route_search(
    query: str,
    trace: _SearchRouteTrace,
    route_context: dict[str, object],
    *,
    max_results: int = _MAX_SEARCH_RESULTS,
    allowed_domains: tuple[str, ...] = (),
    blocked_domains: tuple[str, ...] = (),
    request_options: WebSearchRequestOptions | None = None,
    cache_ttl_seconds: int = 0,
    bypass_cache: bool = False,
    on_cache_hit: Callable[[bool], None] | None = None,
) -> list[dict[str, str]]:
    attempt_number = trace.begin_attempt(_LEGACY_PROVIDER_ID)
    ts_epoch = time.time()
    started = time.perf_counter()
    cache_key: SearchCacheKey | None = None
    if not bypass_cache and cache_ttl_seconds > 0:
        ddgs_options = read_websearch_options("ddgs", WEBSEARCH_CATALOG["ddgs"])
        cache_key = ddgs_cache_key(
            query,
            options=ddgs_options,
            max_results=max_results,
            allowed_domains=allowed_domains,
            blocked_domains=blocked_domains,
            request_options=request_options,
            provider_id=_LEGACY_PROVIDER_ID,
        )
        cached = get_search_dedup_cache().get(cache_key, cache_ttl_seconds)
        if isinstance(cached, list):
            results = [
                {**item, "provider": _LEGACY_PROVIDER_ID}
                for item in cached[:max_results]
            ]
            if on_cache_hit is not None:
                on_cache_hit(True)
            _emit_manual_attempt(
                trace=trace,
                provider=_LEGACY_PROVIDER_ID,
                attempt_number=attempt_number,
                ts_epoch=ts_epoch,
                started=started,
                status="success",
                results_count=len(results),
                results=results,
                route_context=route_context,
                max_results=max_results,
                allowed_domains=allowed_domains,
                blocked_domains=blocked_domains,
                cache_hit=True,
            )
            trace.succeed(
                _LEGACY_PROVIDER_ID,
                results_count=len(results),
                cost_usd=None,
            )
            return results
    try:
        raw_results = await _call_legacy_scrape(
            _legacy_route_scrape,
            query,
            allowed_domains=allowed_domains,
            blocked_domains=blocked_domains,
        )
    except Exception as error:
        trace.fail(_LEGACY_PROVIDER_ID, error)
        _emit_manual_attempt(
            trace=trace,
            provider=_LEGACY_PROVIDER_ID,
            attempt_number=attempt_number,
            ts_epoch=ts_epoch,
            started=started,
            status="error",
            error=error,
            route_context=route_context,
            max_results=max_results,
            allowed_domains=allowed_domains,
            blocked_domains=blocked_domains,
        )
        raise
    if cache_key is not None and cache_ttl_seconds > 0 and raw_results:
        get_search_dedup_cache().put(cache_key, raw_results, cache_ttl_seconds)
    if on_cache_hit is not None:
        on_cache_hit(False)
    results = [
        {**item, "provider": _LEGACY_PROVIDER_ID} for item in raw_results[:max_results]
    ]
    _emit_manual_attempt(
        trace=trace,
        provider=_LEGACY_PROVIDER_ID,
        attempt_number=attempt_number,
        ts_epoch=ts_epoch,
        started=started,
        status="success",
        results_count=len(results),
        results=results,
        route_context=route_context,
        max_results=max_results,
        allowed_domains=allowed_domains,
        blocked_domains=blocked_domains,
    )
    trace.succeed(
        _LEGACY_PROVIDER_ID,
        results_count=len(results),
        cost_usd=None,
    )
    return results


def _emit_manual_attempt(
    *,
    trace: _SearchRouteTrace,
    provider: str,
    attempt_number: int,
    ts_epoch: float,
    started: float,
    status: str,
    results_count: int = 0,
    results: list[dict[str, str]] | None = None,
    error: BaseException | None = None,
    route_context: dict[str, object] | None = None,
    max_results: int = _MAX_SEARCH_RESULTS,
    allowed_domains: tuple[str, ...] = (),
    blocked_domains: tuple[str, ...] = (),
    cache_hit: bool = False,
) -> None:
    input_payload: dict[str, object] = {
        "query": trace.query,
        "max_results": max_results,
        "allowed_domains": list(allowed_domains),
        "blocked_domains": list(blocked_domains),
    }
    output_payload: dict[str, object]
    if error is None:
        output_payload = {
            "provider": provider,
            "query": trace.query,
            "answer": None,
            "results": results or [],
            "result_count": results_count,
            "key_index": 0,
            "cost_usd": None,
        }
        if cache_hit:
            output_payload["cache_hit"] = True
    else:
        output_payload = {
            "error": {
                "kind": _search_error_kind(error),
                "type": type(error).__name__,
                "message": str(error)[:_ERROR_MESSAGE_LOG_CHARS],
            }
        }
    http_status: int | None = None
    if isinstance(error, WebSearchError):
        http_status = error.status_code
    elif isinstance(error, httpx.HTTPStatusError):
        http_status = error.response.status_code
    emit_search_outcome(
        SearchOutcome(
            ts_epoch=ts_epoch,
            ts_iso=datetime.fromtimestamp(ts_epoch, tz=UTC).isoformat(),
            provider=provider,
            key_index=0,
            key_label="",
            query=trace.query,
            results_count=results_count,
            duration_ms=_elapsed_ms(started),
            status=status,
            error_kind=_search_error_kind(error) if error is not None else None,
            error_message=(
                str(error)[:_ERROR_MESSAGE_LOG_CHARS] if error is not None else None
            ),
            cost_usd=None,
            route_id=trace.route_id,
            attempt_number=attempt_number,
            input_payload=input_payload,
            output_payload=output_payload,
            provider_config={
                "provider_id": provider,
                "credential_rotation": "none",
                "credential_count": 0,
                "base_url": None,
                "proxy": _safe_config_url(resolve_websearch_proxy()),
                "http_timeout_seconds": _REQUEST_TIMEOUT_S,
                "supports_domain_filters": provider == _LEGACY_PROVIDER_ID,
                "options": {},
                "route": route_context or {},
            },
            tool_kind=current_telemetry_tool_kind() or "web_search",
            door=trace.door or current_telemetry_door(),
            http_status=http_status,
            empty_results=(status == "success" and results_count == 0),
        )
    )


def _route_context_snapshot(
    settings: Settings,
    route: WebSearchRoute,
    *,
    max_results: int = _MAX_SEARCH_RESULTS,
) -> dict[str, object]:
    provider_path = list(route.provider_ids)
    if route.use_legacy_scrape:
        provider_path.append(_LEGACY_PROVIDER_ID)
    return {
        "web_search_enabled": settings.web_search_enabled,
        "search_chain": settings.web_search_chain,
        "resolved_provider_path": provider_path,
        "legacy_fallback": route.use_legacy_scrape,
        "disabled": route.disabled,
        "max_results": max_results,
        "digest_chars": settings.websearch_digest_chars,
        "digest_answer": settings.websearch_digest_answer,
    }


def _search_error_kind(error: BaseException) -> str:
    if isinstance(error, WebSearchError):
        return error.kind
    if isinstance(error, httpx.HTTPError):
        return "upstream"
    if isinstance(error, asyncio.CancelledError):
        return "cancelled"
    return "internal"


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 3)


def _web_search_response_items(
    response: WebSearchResponse,
    *,
    max_results: int = _MAX_SEARCH_RESULTS,
) -> list[dict[str, str]]:
    """Pass provider richness through to the streaming digest (title/url only
    was the v4.9.0 shape; snippet/content/published/answer/provider are additive).

    ``content`` is the provider's extracted page text, populated by exa,
    tavily, firecrawl, jina, brave, ollama and parallel when the operator turns
    the corresponding option on. It is deliberately carried separately from
    ``snippet`` so the digest can prefer the fuller text under its own cap.
    """

    return [
        {
            "title": item.title,
            "url": item.url,
            "snippet": item.snippet,
            "content": item.content or "",
            "published": item.published or "",
            "answer": response.answer or "",
            "provider": response.provider,
        }
        for item in response.results[:max_results]
    ]


async def _acquire_legacy_http_client(
    proxy_url: str | None,
) -> tuple[httpx.AsyncClient, bool]:
    """Return a pooled ``httpx.AsyncClient`` per (loop, proxy), or a fresh mocked one."""

    if httpx.AsyncClient is not _ORIGINAL_HTTPX_ASYNC_CLIENT:
        client = httpx.AsyncClient(
            timeout=_REQUEST_TIMEOUT_S,
            proxy=proxy_url,
            follow_redirects=True,
        )
        return client, True
    loop = asyncio.get_running_loop()
    cached = _LEGACY_HTTPX_CLIENTS.get(loop)
    if cached is not None:
        cached_proxy, cached_client = cached
        if cached_proxy == proxy_url and not cached_client.is_closed:
            return cached_client, False
        if not cached_client.is_closed:
            await cached_client.aclose()
    client = httpx.AsyncClient(
        timeout=_REQUEST_TIMEOUT_S,
        proxy=proxy_url,
        follow_redirects=True,
    )
    _LEGACY_HTTPX_CLIENTS[loop] = (proxy_url, client)
    return client, False


async def close_legacy_search_client() -> None:
    """Close any pooled legacy DuckDuckGo HTTP clients (shutdown/tests)."""

    entries = list(_LEGACY_HTTPX_CLIENTS.values())
    _LEGACY_HTTPX_CLIENTS.clear()
    for _proxy, client in entries:
        if not client.is_closed:
            await client.aclose()


async def _legacy_web_search_scrape(
    query: str,
    *,
    allowed_domains: tuple[str, ...] = (),
    blocked_domains: tuple[str, ...] = (),
) -> list[dict[str, str]]:
    """The keyless DuckDuckGo hop: the html form first, the lite page second.

    Routes through ``resolve_websearch_proxy()`` with connection pooling (strict
    TLS defaults untouched), inspects status/headers/challenge markers before
    raising, and forwards ``kl``/``df``/``kp`` + domain/query hygiene via
    :func:`duckduckgo_lite.search`.
    """

    proxy_url = resolve_websearch_proxy()
    client, should_close = await _acquire_legacy_http_client(proxy_url)

    async def fetch(
        request: DuckDuckGoRequest, fields: dict[str, str]
    ) -> duckduckgo_lite.Page:
        return await _duckduckgo_page(client, request, fields)

    try:
        return await duckduckgo_lite.search(
            query,
            fetch,
            interval=get_settings().websearch_legacy_min_interval_seconds,
            allowed_domains=allowed_domains,
            blocked_domains=blocked_domains,
        )
    finally:
        if should_close:
            await client.aclose()


async def _duckduckgo_page(
    client: httpx.AsyncClient, request: DuckDuckGoRequest, fields: dict[str, str]
) -> duckduckgo_lite.Page:
    """One declared request of the hop: read capped body and inspect status/challenges."""

    headers = dict(request.headers)
    if request.method == "POST":
        stream = client.stream(
            request.method, request.endpoint, headers=headers, data=fields
        )
    else:
        stream = client.stream(
            request.method, request.endpoint, headers=headers, params=fields
        )
    async with stream as response:
        body_bytes = await _read_response_body_capped(
            response, constants._MAX_WEB_FETCH_RESPONSE_BYTES
        )
        text = body_bytes.decode("utf-8", errors="replace")
        if response.status_code >= 400:
            markers = (
                duckduckgo_lite.challenge_markers(text)
                if response.status_code in {403, 429, 503}
                else ()
            )
            if markers:
                raise WebSearchRateLimitError(
                    duckduckgo_lite.PROVIDER_ID,
                    duckduckgo_lite._challenge_message(response.status_code, markers),
                    status_code=response.status_code,
                    retry_after_seconds=retry_after_seconds(response.headers),
                    kind_detail=KIND_DETAIL_CHALLENGE,
                )
            materialized = httpx.Response(
                status_code=response.status_code,
                headers=response.headers,
                content=body_bytes,
                request=response.request,
            )
            materialized.raise_for_status()
    return duckduckgo_lite.Page(
        status=response.status_code,
        text=text,
        url=str(response.url),
        headers=response.headers,
    )


async def _legacy_route_scrape(
    query: str,
    *,
    allowed_domains: tuple[str, ...] = (),
    blocked_domains: tuple[str, ...] = (),
) -> list[dict[str, str]]:
    """The hop as the route with no chain set runs it (7.119.0)."""

    try:
        return await _call_legacy_scrape(
            _legacy_web_search_scrape,
            query,
            allowed_domains=allowed_domains,
            blocked_domains=blocked_domains,
        )
    except httpx.HTTPStatusError as error:
        raise duckduckgo_lite.status_failure(error) from error


async def _run_web_fetch(url: str, egress: WebFetchEgressPolicy) -> dict[str, str]:
    """Fetch URL with manual redirects; each hop is DNS-pinned to validated addresses.

    Since 7.120.0 (RESEARCH-DDG-WEBSEARCH.md R3, USER DECISIONS Q6-Q8/Q12) the
    request names markdown first in its ``Accept`` header and carries MCC's
    product User-Agent, a Cloudflare challenge (403 + ``cf-mitigated:
    challenge``) is retried exactly once as the product itself, an HTML page's
    text is trafilatura's markdown when ``WEB_FETCH_EXTRACTOR`` says so, and
    the encoding is decided after the body is read -- before it, a
    ``text/html`` or ``application/pdf`` response without a charset failed
    outright (DDG-1's pinned finding).
    """

    payload, _extractor_used, _truncated = await _run_web_fetch_detail(
        url,
        egress,
        proxy_url=None,
    )
    return payload


async def _run_web_fetch_detail(
    url: str,
    egress: WebFetchEgressPolicy,
    *,
    extractor: str | None = None,
    max_chars: int | None = None,
    proxy_url: str | None = None,
) -> tuple[dict[str, str], str, bool]:
    """Fetch URL returning ``(payload_dict, extractor_used, truncated)``."""

    effective_max_chars = max_chars if max_chars is not None else _MAX_FETCH_CHARS
    effective_extractor = (
        extractor if extractor is not None else get_settings().web_fetch_extractor
    )
    current_url = url
    redirect_hops = 0
    challenge_retried = False

    while True:
        addr_infos = await asyncio.to_thread(
            get_validated_stream_addrinfos_for_egress, current_url, egress
        )
        if proxy_url is not None:
            async with (
                httpx.AsyncClient(
                    timeout=httpx.Timeout(_REQUEST_TIMEOUT_S),
                    headers=_WEB_TOOL_HTTP_HEADERS,
                    proxy=proxy_url,
                    follow_redirects=False,
                ) as client,
                client.stream("GET", current_url) as response,
            ):
                if response.status_code in _WEB_FETCH_REDIRECT_STATUSES:
                    await _drain_response_body_capped(
                        response, _REDIRECT_RESPONSE_BODY_CAP_BYTES
                    )
                    if redirect_hops >= constants._MAX_WEB_FETCH_REDIRECTS:
                        raise WebFetchEgressViolation(
                            "web_fetch exceeded maximum redirects "
                            f"({constants._MAX_WEB_FETCH_REDIRECTS})"
                        )
                    location = response.headers.get("location")
                    if not location or not location.strip():
                        raise WebFetchEgressViolation(
                            "web_fetch redirect response missing Location header"
                        )
                    current_url = urljoin(str(response.url), location.strip())
                    redirect_hops += 1
                    continue
                if not challenge_retried and _is_cloudflare_challenge_status(
                    response.status_code, response.headers
                ):
                    challenge_retried = True
                    await _drain_response_body_capped(
                        response, _REDIRECT_RESPONSE_BODY_CAP_BYTES
                    )
                    continue
                response.raise_for_status()
                content_type = response.headers.get("content-type", "text/plain")
                final_url = str(response.url)
                body_bytes = await _read_response_body_capped(
                    response, constants._MAX_WEB_FETCH_RESPONSE_BYTES
                )
                encoding = _response_encoding(content_type)
            break

        timeout = ClientTimeout(total=_REQUEST_TIMEOUT_S)
        host = urlparse(current_url).hostname or ""
        results = getaddrinfo_rows_to_resolve_results(host, addr_infos)
        resolver = _PinnedEgressStaticResolver(results)
        connector = TCPConnector(
            resolver=resolver,
            force_close=True,
        )
        try:
            async with (
                ClientSession(
                    timeout=timeout,
                    headers=_WEB_TOOL_HTTP_HEADERS,
                    connector=connector,
                ) as session,
                session.get(current_url, allow_redirects=False) as response,
            ):
                if response.status in _WEB_FETCH_REDIRECT_STATUSES:
                    await _drain_aiohttp_body_capped(
                        response, _REDIRECT_RESPONSE_BODY_CAP_BYTES
                    )
                    if redirect_hops >= constants._MAX_WEB_FETCH_REDIRECTS:
                        raise WebFetchEgressViolation(
                            "web_fetch exceeded maximum redirects "
                            f"({constants._MAX_WEB_FETCH_REDIRECTS})"
                        )
                    location = response.headers.get("location")
                    if not location or not location.strip():
                        raise WebFetchEgressViolation(
                            "web_fetch redirect response missing Location header"
                        )
                    current_url = urljoin(str(response.url), location.strip())
                    redirect_hops += 1
                    continue
                if not challenge_retried and _is_cloudflare_challenge(response):
                    # One honest second request for the same URL, as MCC's
                    # product rather than a browser (R3's opencode technique,
                    # Q12). A second challenge, or any other 403, raises below
                    # exactly as it always did: challenges are reported, never
                    # worked around (Q3).
                    challenge_retried = True
                    await _drain_aiohttp_body_capped(
                        response, _REDIRECT_RESPONSE_BODY_CAP_BYTES
                    )
                    continue
                response.raise_for_status()
                content_type = response.headers.get("content-type", "text/plain")
                final_url = str(response.url)
                body_bytes = await _read_aiohttp_body_capped(
                    response, constants._MAX_WEB_FETCH_RESPONSE_BYTES
                )
                # The body first, the encoding after (7.120.0). aiohttp's
                # ``get_encoding`` raises "Cannot compute fallback encoding of a
                # not yet read body" for a Content-Type without a charset, and
                # a body streamed under the cap never sets the attribute it
                # would read -- which is why a plain ``text/html`` or
                # ``application/pdf`` page failed outright before this release
                # (DDG-1's pinned finding). The rules are aiohttp's own: a
                # valid declared charset, else the session's utf-8 fallback
                # (``ClientSession._resolve_charset``'s default).
                encoding = _response_encoding(content_type)
        finally:
            await connector.close()

        break

    if "html" in content_type.lower():
        # The decode, the HTML parse and the extractor are 2.5-3.8 s on a
        # 2 MiB page (INVESTIGATION-LOOP-BLOCKERS L-01): both take a string
        # and return strings, so they run on a worker thread rather than
        # between two awaits on the event loop.
        payload, extractor_used, truncated = await asyncio.to_thread(
            _extract_html_page,
            body_bytes,
            encoding,
            final_url,
            effective_extractor,
            effective_max_chars,
        )
    else:
        text = body_bytes.decode(encoding, errors="replace")
        extractor_used = "plain"
        truncated = len(text) > effective_max_chars
        data = text[:effective_max_chars]
        payload = {
            "url": final_url,
            "title": final_url,
            "media_type": "text/plain",
            "data": data,
        }
    return payload, extractor_used, truncated


def _extract_html_page(
    body_bytes: bytes,
    encoding: str,
    final_url: str,
    extractor: str,
    max_chars: int,
) -> tuple[dict[str, str], str, bool]:
    """Decode and extract one HTML page without holding the event loop.

    Exactly the work the handler used to do inline after the last ``await``:
    the decode, ``HTMLTextParser`` and :func:`fetch_extract.text_detail_for`.
    The parser instance and every intermediate string are local to this call.
    """

    text = body_bytes.decode(encoding, errors="replace")
    parser = HTMLTextParser()
    parser.feed(text)
    title = parser.title or final_url
    data, extractor_used, truncated = fetch_extract.text_detail_for(
        text,
        "\n".join(parser.text_parts),
        extractor=extractor,
        max_chars=max_chars,
    )
    return (
        {
            "url": final_url,
            "title": title,
            "media_type": "text/plain",
            "data": data,
        },
        extractor_used,
        truncated,
    )


def _is_cloudflare_challenge_status(status: int, headers: Mapping[str, str]) -> bool:
    """Is this the 403 Cloudflare sends to ask a client to prove itself?"""

    return (
        status == _CLOUDFLARE_CHALLENGE_STATUS
        and headers.get(_CLOUDFLARE_CHALLENGE_HEADER, "").strip().lower()
        == _CLOUDFLARE_CHALLENGE_VALUE
    )


def _is_cloudflare_challenge(response: aiohttp.ClientResponse) -> bool:
    """Is this the 403 Cloudflare sends to ask a client to prove itself?"""

    return _is_cloudflare_challenge_status(response.status, response.headers)


def _response_encoding(content_type: str) -> str:
    """The charset a fetched body is decoded with (7.120.0).

    aiohttp's ``ClientResponse.get_encoding`` cannot answer for a body that
    was streamed rather than ``read()`` -- the attribute it needs stayed
    ``None``, which is the two-entry failure DDG-1 pinned. This is the same
    rule, applied once the bytes are in hand: the Content-Type's declared
    charset when it names one Python knows, else the session's fallback of
    utf-8 (``aiohttp.ClientSession._resolve_charset``'s default, which MCC
    never overrides). A declared charset it cannot resolve is ignored exactly
    as aiohttp ignores it.
    """

    header = Message()
    header["content-type"] = content_type
    declared = header.get_param("charset")
    if isinstance(declared, tuple):  # RFC 2231 parameter: (charset, lang, value)
        declared = declared[2]
    if isinstance(declared, str) and declared.strip():
        try:
            return codecs.lookup(declared.strip()).name
        except LookupError:
            pass
    return "utf-8"
