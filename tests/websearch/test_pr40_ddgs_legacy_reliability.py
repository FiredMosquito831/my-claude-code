"""PR 40 (`v8.75.0`) tests for ddgs and legacy DuckDuckGo search reliability."""

import time
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from loguru import logger
from starlette.requests import Request as StarletteRequest

from my_claude_code.api.web_tools import duckduckgo_lite, outbound
from my_claude_code.api.web_tools.rest_service import execute_websearch
from my_claude_code.config.duckduckgo_profiles import (
    DDGS_SAFESEARCH_TO_KP,
    HTML_REQUEST,
    LITE_REQUEST,
)
from my_claude_code.config.settings import Settings
from my_claude_code.config.websearch_catalog import WEBSEARCH_CATALOG
from my_claude_code.core.websearch.cache import (
    SearchDedupCache,
    build_search_cache_key,
    reset_search_dedup_cache,
)
from my_claude_code.core.websearch.hygiene import (
    inject_site_operators,
    is_ddg_ad_url,
    sanitize_ddg_query,
    unwrap_ddg_redirect,
    url_matches_domain_filters,
)
from my_claude_code.core.websearch.rest_models import WebSearchRestRequest
from my_claude_code.websearch.adapters import ddgs as ddgs_mod
from my_claude_code.websearch.adapters.ddgs import (
    CURATED_AUTO_ENGINES,
    DISABLED_DDGS_ENGINES,
    DdgsWebSearchProvider,
    normalize_ddgs_region,
    normalize_ddgs_safesearch,
    normalize_ddgs_timelimit,
    resolve_ddgs_engine_keys,
)
from my_claude_code.websearch.base import WebSearchProviderConfig
from my_claude_code.websearch.errors import (
    KIND_DETAIL_CHALLENGE,
    WebSearchAuthError,
    WebSearchRateLimitError,
    WebSearchUpstreamError,
)
from my_claude_code.websearch.registry import (
    SearchOutcome,
)
from my_claude_code.websearch.registry import (
    search as registry_search,
)
from tests.api.support import create_test_app

_REAL_HTTPX_ASYNC_CLIENT = httpx.AsyncClient


def _settings(**overrides: Any) -> Settings:
    return Settings(
        nvidia_nim_api_key="test_key",
        model="nvidia_nim/test-model",
        **overrides,
    )


def _ddgs_config(**options: str) -> WebSearchProviderConfig:
    return WebSearchProviderConfig(
        api_keys=(),
        credential_rotation="single",
        base_url=None,
        proxy=None,
        http_timeout=5.0,
        options=options,
    )


# ---------------------------------------------------------------------------
# Part A: Shared hygiene + SafeSearch kp + short-TTL dedup cache
# ---------------------------------------------------------------------------


def test_unwrap_ddg_redirect_preserves_unencoded_ampersands_and_rejects_ads() -> None:
    raw = (
        "//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fsearch%3Fq%3Da"
        "&page=2&sort=desc&rut=deadbeef"
    )
    assert unwrap_ddg_redirect(raw) == "https://example.com/search?q=a&page=2&sort=desc"
    assert unwrap_ddg_redirect("//duckduckgo.com/y.js?ad_domain=foo") is None
    assert (
        unwrap_ddg_redirect("https://duckduckgo.com/y.js?u3=https%3A%2F%2Fa.b") is None
    )
    assert is_ddg_ad_url("//duckduckgo.com/y.js?u3=1") is True
    assert is_ddg_ad_url("https://example.com/y.js") is False


def test_sanitize_ddg_query_strips_bangs_collapses_spaces_and_respects_400_char_cap() -> (
    None
):
    assert sanitize_ddg_query("  !g   !w  python   asyncio  docs ") == (
        "python asyncio docs"
    )
    assert sanitize_ddg_query("css !important rule") == "css !important rule"
    quoted = '"alpha ' + ("word " * 90) + 'omega"'
    capped = sanitize_ddg_query(quoted)
    assert len(capped) <= 400
    assert capped.count('"') % 2 == 0


def test_site_operators_and_domain_post_filtering() -> None:
    q3 = inject_site_operators(
        "python asyncio",
        allowed_domains=("https://docs.python.org/", "peps.python.org"),
    )
    assert q3 == "python asyncio (site:docs.python.org OR site:peps.python.org)"

    q4 = inject_site_operators(
        "python asyncio",
        allowed_domains=("a.org", "b.org", "c.org", "d.org"),
    )
    assert "site:" not in q4

    assert url_matches_domain_filters(
        "https://sub.docs.python.org/3/library/asyncio.html",
        allowed_domains=("docs.python.org",),
    )
    assert not url_matches_domain_filters(
        "https://evil.org/docs.python.org",
        allowed_domains=("docs.python.org",),
    )
    assert not url_matches_domain_filters(
        "https://bad.docs.python.org/page",
        allowed_domains=("docs.python.org",),
        blocked_domains=("bad.docs.python.org",),
    )


def test_duckduckgo_profiles_safesearch_kp_mapping() -> None:
    assert DDGS_SAFESEARCH_TO_KP == {
        "on": "1",
        "strict": "1",
        "moderate": "-1",
        "off": "-2",
    }
    html_fields = duckduckgo_lite.request_fields(
        HTML_REQUEST, "hello", {"DDGS_SAFESEARCH": "strict"}
    )
    lite_fields = duckduckgo_lite.request_fields(
        LITE_REQUEST, "hello", {"DDGS_SAFESEARCH": "moderate"}
    )
    off_fields = duckduckgo_lite.request_fields(
        HTML_REQUEST, "hello", {"DDGS_SAFESEARCH": "off"}
    )
    empty_fields = duckduckgo_lite.request_fields(
        HTML_REQUEST, "hello", {"DDGS_SAFESEARCH": ""}
    )
    assert html_fields["kp"] == "1"
    assert lite_fields["kp"] == "-1"
    assert off_fields["kp"] == "-2"
    assert "kp" not in empty_fields


def test_search_dedup_cache_ttl_and_key_dimensions() -> None:
    clock = [100.0]
    cache: SearchDedupCache[list[str]] = SearchDedupCache(clock=lambda: clock[0])
    k1 = build_search_cache_key(
        "ddgs",
        "asyncio",
        max_results=5,
        allowed_domains=("docs.python.org",),
        blocked_domains=(),
        region="us-en",
    )
    k2 = build_search_cache_key(
        "ddgs",
        "asyncio",
        max_results=5,
        allowed_domains=("peps.python.org",),
        blocked_domains=(),
        region="us-en",
    )
    cache.put(k1, ["result"], ttl_seconds=60)
    assert cache.get(k1, ttl_seconds=60) == ["result"]
    assert cache.get(k2, ttl_seconds=60) is None
    assert cache.get(k1, ttl_seconds=0) is None

    clock[0] = 161.0
    assert cache.get(k1, ttl_seconds=60) is None


# ---------------------------------------------------------------------------
# Part B: ddgs adapter reliability
# ---------------------------------------------------------------------------


def test_ddgs_descriptor_and_option_normalizers() -> None:
    assert DdgsWebSearchProvider.SUPPORTS_DOMAINS is True
    assert WEBSEARCH_CATALOG["ddgs"].supports_domains is True

    assert normalize_ddgs_region("us") == "us-en"
    assert normalize_ddgs_region("GB") == "uk-en"
    assert normalize_ddgs_region("DE-de") == "de-de"
    assert normalize_ddgs_region("") == "us-en"

    assert normalize_ddgs_safesearch("strict") == "on"
    assert normalize_ddgs_safesearch("HIGH") == "moderate"
    assert normalize_ddgs_safesearch("OFF") == "off"
    assert normalize_ddgs_timelimit("day") is None
    assert normalize_ddgs_timelimit("W") == "w"


def test_ddgs_curated_auto_and_disabled_engine_fallback() -> None:
    assert "wikipedia" not in CURATED_AUTO_ENGINES
    assert "grokipedia" not in CURATED_AUTO_ENGINES
    assert CURATED_AUTO_ENGINES == (
        "duckduckgo",
        "brave",
        "startpage",
        "mojeek",
        "yahoo",
    )

    available = dict.fromkeys(
        (*CURATED_AUTO_ENGINES, "wikipedia", "grokipedia"), object
    )
    assert resolve_ddgs_engine_keys("", available) == list(CURATED_AUTO_ENGINES)
    assert resolve_ddgs_engine_keys("auto", available) == list(CURATED_AUTO_ENGINES)

    logs: list[str] = []
    hid = logger.add(lambda msg: logs.append(str(msg)), level="WARNING")
    try:
        for disabled in sorted(DISABLED_DDGS_ENGINES):
            assert resolve_ddgs_engine_keys(disabled, available) == list(
                CURATED_AUTO_ENGINES
            )
    finally:
        logger.remove(hid)
    assert len(logs) >= 3
    assert any("disabled" in line for line in logs)


@pytest.mark.asyncio
async def test_ddgs_curated_auto_avoids_engine_collision_and_filters_domains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructed: list[dict[str, Any]] = []
    seen_queries: list[str] = []

    class FakeDdgEngine:
        name = "duckduckgo"
        provider = "bing"

        def __init__(
            self, proxy: str | None = None, timeout: float | None = None
        ) -> None:
            constructed.append(
                {"engine": "duckduckgo", "proxy": proxy, "timeout": timeout}
            )

        def search(self, query: str, **kwargs: Any) -> list[Any]:
            seen_queries.append(query)
            return [
                SimpleNamespace(
                    title="Ad",
                    href="//duckduckgo.com/y.js?ad_domain=bad",
                    body="sponsored",
                ),
                SimpleNamespace(
                    title="Python Docs",
                    href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.python.org%2F3&page=2&rut=1",
                    body="official",
                ),
                SimpleNamespace(
                    title="Other Site",
                    href="https://example.org/other",
                    body="filtered out",
                ),
            ]

    class FakeYahooEngine:
        name = "yahoo"
        provider = "bing"

        def __init__(
            self, proxy: str | None = None, timeout: float | None = None
        ) -> None:
            constructed.append({"engine": "yahoo", "proxy": proxy, "timeout": timeout})

        def search(self, query: str, **kwargs: Any) -> list[Any]:
            seen_queries.append(query)
            return [
                SimpleNamespace(
                    title="Yahoo Python",
                    href="https://docs.python.org/library",
                    body="yahoo hit",
                )
            ]

    class FakeWikiEngine:
        name = "wikipedia"
        provider = "wikipedia"

        def __init__(
            self, proxy: str | None = None, timeout: float | None = None
        ) -> None:
            raise AssertionError("wikipedia must not be initialized in curated auto")

    import ddgs.engines as ddgs_engines

    monkeypatch.setitem(ddgs_engines.ENGINES["text"], "duckduckgo", FakeDdgEngine)
    monkeypatch.setitem(ddgs_engines.ENGINES["text"], "yahoo", FakeYahooEngine)
    monkeypatch.setitem(ddgs_engines.ENGINES["text"], "wikipedia", FakeWikiEngine)
    monkeypatch.setattr(ddgs_mod, "CURATED_AUTO_ENGINES", ("duckduckgo", "yahoo"))

    cfg = WebSearchProviderConfig(
        api_keys=(),
        credential_rotation="single",
        base_url=None,
        proxy="http://127.0.0.1:8888",
        http_timeout=5.0,
        options={"DDGS_BACKEND": "auto"},
    )
    response = await DdgsWebSearchProvider(cfg).search(
        "!g python asyncio",
        max_results=5,
        allowed_domains=("docs.python.org",),
    )

    assert len(constructed) == 2
    assert all(entry["proxy"] == "http://127.0.0.1:8888" for entry in constructed)
    assert all(q == "python asyncio site:docs.python.org" for q in seen_queries)
    assert [item.url for item in response.results] == [
        "https://docs.python.org/3&page=2",
        "https://docs.python.org/library",
    ]
    assert all("example.org" not in item.url for item in response.results)


@pytest.mark.asyncio
async def test_ddgs_curated_auto_does_not_block_on_stalled_secondary_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ddgs.engines as ddgs_engines

    class FastEngine:
        name = "duckduckgo"
        provider = "duckduckgo"

        def __init__(
            self, proxy: str | None = None, timeout: float | None = None
        ) -> None:
            pass

        def search(self, query: str, **kwargs: Any) -> list[Any]:
            return [
                SimpleNamespace(
                    title="Fast",
                    href="https://example.org/fast",
                    body="fast result",
                )
            ]

    class HungEngine:
        name = "brave"
        provider = "brave"

        def __init__(
            self, proxy: str | None = None, timeout: float | None = None
        ) -> None:
            pass

        def search(self, query: str, **kwargs: Any) -> list[Any]:
            time.sleep(2.5)
            return []

    monkeypatch.setitem(ddgs_engines.ENGINES["text"], "duckduckgo", FastEngine)
    monkeypatch.setitem(ddgs_engines.ENGINES["text"], "brave", HungEngine)
    monkeypatch.setattr(ddgs_mod, "CURATED_AUTO_ENGINES", ("duckduckgo", "brave"))
    monkeypatch.setattr(ddgs_mod, "_SECONDARY_ENGINE_GRACE_SECONDS", 0.05)

    started = time.perf_counter()
    response = await DdgsWebSearchProvider(_ddgs_config()).search(
        "fast query", max_results=3
    )
    elapsed = time.perf_counter() - started

    assert [item.url for item in response.results] == ["https://example.org/fast"]
    assert elapsed < 1.0


@pytest.mark.asyncio
async def test_ddgs_classifies_http_status_retry_after_and_challenge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ddgs.engines as ddgs_engines

    class _StatusFakeEngine:
        name = "duckduckgo"
        provider = "duckduckgo"

        def __init__(
            self,
            status_code: int,
            content: bytes,
            headers: dict[str, str] | None = None,
        ) -> None:
            self._status = status_code
            self._content = content
            self._headers = headers or {}
            self.http_client = SimpleNamespace(
                request=lambda *a, **kw: SimpleNamespace(
                    status_code=self._status,
                    headers=self._headers,
                    content=self._content,
                    text=self._content.decode("utf-8", errors="replace"),
                )
            )

        def search(self, query: str, **kwargs: Any) -> None:
            self.request("POST", "https://html.duckduckgo.com/html/")
            return None

        def request(self, *args: Any, **kwargs: Any) -> Any:
            return self.http_client.request(*args, **kwargs)

    # 429 with Retry-After
    monkeypatch.setitem(
        ddgs_engines.ENGINES["text"],
        "duckduckgo",
        lambda **kw: _StatusFakeEngine(
            429, b"Too Many Requests", {"Retry-After": "12"}
        ),
    )
    with pytest.raises(WebSearchRateLimitError) as rl_exc:
        await DdgsWebSearchProvider(_ddgs_config(DDGS_BACKEND="duckduckgo")).search("q")
    assert rl_exc.value.retry_after_seconds == 12.0

    # 403 refusal
    monkeypatch.setitem(
        ddgs_engines.ENGINES["text"],
        "duckduckgo",
        lambda **kw: _StatusFakeEngine(403, b"Forbidden"),
    )
    with pytest.raises(WebSearchAuthError):
        await DdgsWebSearchProvider(_ddgs_config(DDGS_BACKEND="duckduckgo")).search("q")

    # 200 challenge body
    monkeypatch.setitem(
        ddgs_engines.ENGINES["text"],
        "duckduckgo",
        lambda **kw: _StatusFakeEngine(
            200, b"<html><form id='challenge-form'>bots use DuckDuckGo</form></html>"
        ),
    )
    with pytest.raises(WebSearchRateLimitError) as ch_exc:
        await DdgsWebSearchProvider(_ddgs_config(DDGS_BACKEND="duckduckgo")).search("q")
    assert ch_exc.value.kind_detail == KIND_DETAIL_CHALLENGE

    # 503 upstream
    monkeypatch.setitem(
        ddgs_engines.ENGINES["text"],
        "duckduckgo",
        lambda **kw: _StatusFakeEngine(503, b"Service Unavailable"),
    )
    with pytest.raises(WebSearchUpstreamError) as up_exc:
        await DdgsWebSearchProvider(_ddgs_config(DDGS_BACKEND="duckduckgo")).search("q")
    assert up_exc.value.status_code == 503


# ---------------------------------------------------------------------------
# Part C: legacy scrape reliability + end-to-end dedup cache + admin test bypass
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_legacy_uses_proxy_connection_pool_and_classifies_429_challenge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_clients: list[dict[str, Any]] = []

    class FakePooledClient:
        def __init__(self, **kwargs: Any) -> None:
            created_clients.append(kwargs)
            self.is_closed = False

        def stream(
            self,
            method: str,
            url: str,
            *,
            headers: Any = None,
            data: Any = None,
            params: Any = None,
        ) -> Any:
            resp = httpx.Response(
                200,
                content=(
                    b'<div class="result results_links">'
                    b'<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.python.org%2F3&rut=1">Py</a>'
                    b'<a class="result__snippet">Official</a>'
                    b"</div>"
                ),
                request=httpx.Request(method, url),
            )

            class _StreamCtx:
                async def __aenter__(self) -> httpx.Response:
                    return resp

                async def __aexit__(self, *exc: Any) -> None:
                    return None

            return _StreamCtx()

        async def aclose(self) -> None:
            self.is_closed = True

    monkeypatch.setattr(outbound.httpx, "AsyncClient", FakePooledClient)
    monkeypatch.setattr(outbound, "_ORIGINAL_HTTPX_ASYNC_CLIENT", FakePooledClient)
    monkeypatch.setattr(
        outbound, "resolve_websearch_proxy", lambda: "http://127.0.0.1:9999"
    )
    await outbound.close_legacy_search_client()

    try:
        rows1 = await outbound._legacy_web_search_scrape("python")
        rows2 = await outbound._legacy_web_search_scrape("python")
        assert len(rows1) == 1 and len(rows2) == 1
        assert len(created_clients) == 1
        assert created_clients[0]["proxy"] == "http://127.0.0.1:9999"
        assert "verify" not in created_clients[0]
    finally:
        await outbound.close_legacy_search_client()

    # Now verify 429 with DDG challenge marker is promoted to challenge rate_limit before raise_for_status.
    def challenge_429_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            content=b"<html>anomaly-modal: Unfortunately, bots use DuckDuckGo too.</html>",
            headers={"Retry-After": "9"},
            request=request,
        )

    monkeypatch.setattr(
        outbound.httpx,
        "AsyncClient",
        lambda *a, **kw: _REAL_HTTPX_ASYNC_CLIENT(
            transport=httpx.MockTransport(challenge_429_handler),
            follow_redirects=True,
        ),
    )
    with pytest.raises(WebSearchRateLimitError) as exc:
        await outbound._legacy_web_search_scrape("python")
    assert exc.value.kind_detail == KIND_DETAIL_CHALLENGE
    assert exc.value.retry_after_seconds == 9.0


@pytest.mark.asyncio
async def test_legacy_applies_domain_filtering_and_rest_dedup_cache_with_bypass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            content=(
                b'<div class="result results_links">'
                b'<a class="result__a" href="https://docs.python.org/3/library/os.html">OS</a>'
                b'<a class="result__snippet">OS module</a>'
                b"</div>"
                b'<div class="result results_links">'
                b'<a class="result__a" href="https://other.invalid/foo">Other</a>'
                b'<a class="result__snippet">Ignored</a>'
                b"</div>"
            ),
            request=request,
        )

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        outbound.httpx,
        "AsyncClient",
        lambda *a, **kw: real_async_client(
            transport=httpx.MockTransport(handler),
            follow_redirects=True,
        ),
    )
    settings = _settings(
        WEB_SEARCH_CHAIN="legacy",
        WEB_SEARCH_CACHE_TTL_SECONDS="60",
    )
    reset_search_dedup_cache()

    req = WebSearchRestRequest(
        query="!g python os",
        max_results=5,
        allowed_domains=["docs.python.org"],
    )
    starlette_req = StarletteRequest(
        {"type": "http", "method": "POST", "path": "/v1/websearch", "headers": []}
    )
    resp1 = await execute_websearch(starlette_req, req, settings, request_id="r1")
    resp2 = await execute_websearch(starlette_req, req, settings, request_id="r2")

    assert calls == 1
    assert resp1.cache_hit is False
    assert resp2.cache_hit is True
    assert resp1.supports_domain_filters is True
    assert [item.url for item in resp1.results] == [
        "https://docs.python.org/3/library/os.html"
    ]
    assert resp2.results == resp1.results

    # Registry ddgs search dedup & bypass_cache=True + /admin/api/websearch/providers/ddgs/test bypass
    ddgs_calls = 0

    def fake_run_text(
        self: DdgsWebSearchProvider, query: str, max_results: int
    ) -> list[dict[str, str]]:
        nonlocal ddgs_calls
        ddgs_calls += 1
        return [
            {
                "title": f"Hit {ddgs_calls}",
                "href": "https://example.org/hit",
                "body": "ok",
            }
        ]

    monkeypatch.setattr(DdgsWebSearchProvider, "_run_text_search", fake_run_text)
    ddgs_settings = _settings(WEB_SEARCH_CACHE_TTL_SECONDS="60")
    outcomes: list[SearchOutcome] = []
    provider = DdgsWebSearchProvider(_ddgs_config())
    r1 = await registry_search(
        provider,
        "cache probe",
        max_results=3,
        recorder=outcomes.append,
        cache_ttl_seconds=60,
    )
    r2 = await registry_search(
        provider,
        "cache probe",
        max_results=3,
        recorder=outcomes.append,
        cache_ttl_seconds=60,
    )
    r3 = await registry_search(
        provider,
        "cache probe",
        max_results=3,
        recorder=outcomes.append,
        bypass_cache=True,
        cache_ttl_seconds=60,
    )

    assert ddgs_calls == 2
    assert r1.cache_hit is False
    assert r2.cache_hit is True
    assert r3.cache_hit is False
    assert outcomes[1].output_payload is not None
    assert outcomes[1].output_payload.get("cache_hit") is True

    app = create_test_app(settings=ddgs_settings)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        # Warm cache on the manual test probe query ("web search", max_results=3)
        t1 = client.post("/admin/api/websearch/providers/ddgs/test")
        t2 = client.post("/admin/api/websearch/providers/ddgs/test")
    assert t1.status_code == 200 and t2.status_code == 200
    assert t1.json()["titles"] == ["Hit 3"]
    assert t2.json()["titles"] == ["Hit 4"]
    assert ddgs_calls == 4
