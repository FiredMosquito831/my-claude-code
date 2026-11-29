"""Tests for opt-in ``chatgpt_oauth`` standalone web search adapter, registry, and REST route."""

import json
from collections.abc import Iterator
from compression import zstd
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from my_claude_code.api.web_tools import outbound, search_chain
from my_claude_code.api.web_tools.search_providers import reset_runtime_providers
from my_claude_code.config.constants import CHATGPT_OAUTH_MANAGED_CREDENTIAL_REFERENCE
from my_claude_code.config.credential_names import (
    oauth_credential_id,
    oauth_pool_id,
    set_name,
)
from my_claude_code.config.paths import chatgpt_oauth_auth_path, reset_config_dir_cache
from my_claude_code.config.settings import Settings, get_settings
from my_claude_code.config.websearch_catalog import WEBSEARCH_CATALOG
from my_claude_code.core.chatgpt_oauth_websearch import (
    CHATGPT_OAUTH_WEBSEARCH_DEFAULT_MODEL,
    CHATGPT_OAUTH_WEBSEARCH_DEFAULT_REASONING_EFFORT,
    CHATGPT_OAUTH_WEBSEARCH_MAX_ALLOWED_DOMAINS,
    CHATGPT_OAUTH_WEBSEARCH_SOURCES_INCLUDE,
    CHATGPT_OAUTH_ZSTD_THRESHOLD_BYTES,
    CODEX_BASE_INSTRUCTIONS,
)
from my_claude_code.core.request_log import (
    get_request_log_store,
    set_request_log_path,
)
from my_claude_code.providers.chatgpt_oauth import credentials as oauth_creds
from my_claude_code.websearch.adapters.chatgpt_oauth import (
    ChatGPTOAuthWebSearchProvider,
)
from my_claude_code.websearch.analytics import reset_analytics_state
from my_claude_code.websearch.base import (
    WebSearchProviderConfig,
    WebSearchRequestOptions,
)
from my_claude_code.websearch.errors import (
    WebSearchAuthError,
    WebSearchConfigError,
    WebSearchQuotaError,
    WebSearchRateLimitError,
    WebSearchUpstreamError,
)
from my_claude_code.websearch.registry import (
    build_provider,
    build_providers,
    resolve_provider_id,
    resolve_search_route,
)
from tests.api.support import create_test_app
from tests.support.websearch_credentials import (
    NO_WEB_SEARCH_CREDENTIALS,
    forget_web_search_credentials,
)


@pytest.fixture
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    forget_web_search_credentials(monkeypatch)
    for var in (
        "WEB_SEARCH_PROVIDER",
        "WEB_SEARCH_CHAIN",
        "CHATGPT_OAUTH_WEBSEARCH_ENABLED",
        "CHATGPT_OAUTH_WEBSEARCH_MODEL",
        "CHATGPT_OAUTH_WEBSEARCH_REASONING_EFFORT",
        "CHATGPT_OAUTH_WEBSEARCH_CONTEXT_SIZE",
        "CHATGPT_OAUTH_WEBSEARCH_EXTERNAL_WEB_ACCESS",
        "CHATGPT_OAUTH_WEBSEARCH_INCLUDE_SOURCES",
        "CHATGPT_OAUTH_WEBSEARCH_LOCATION_COUNTRY",
        "CHATGPT_OAUTH_WEBSEARCH_LOCATION_CITY",
        "CHATGPT_OAUTH_WEBSEARCH_LOCATION_TIMEZONE",
        "CHATGPT_OAUTH_WEBSEARCH_ROTATION_POLICY",
        "CHATGPT_OAUTH_ACCESS_TOKEN",
        "CHATGPT_OAUTH_ACCESS_TOKEN_ROTATION",
        "CHATGPT_OAUTH_ACCOUNT_ID",
        "CHATGPT_OAUTH_BASE_URL",
        "CHATGPT_OAUTH_PROXY",
        "FCC_ENV_FILE",
        "MCC_ENV_FILE",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path / ".mcc"))
    monkeypatch.chdir(tmp_path)
    reset_config_dir_cache()
    set_request_log_path(tmp_path / "requests.db")
    yield tmp_path
    store = get_request_log_store()
    if store is not None:
        store.close()
    set_request_log_path(None)
    reset_analytics_state()
    reset_config_dir_cache()


def _write_managed_oauth_store(
    *,
    access_token: str = "managed-access-token",
    refresh_token: str = "managed-refresh-token",
    account_id: str = "acct_managed_1",
) -> Path:
    path = chatgpt_oauth_auth_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "accounts_version": 1,
        "tokens": {
            "access_token": access_token,
            "refresh_token": refresh_token,
            "account_id": account_id,
            "expires_at": 4_102_444_800,
        },
        "accounts": [
            {
                "id": account_id,
                "origin": "mcc",
                "write_back": False,
                "added_at": "2026-11-27T00:00:00Z",
                "ordinal": 1,
                "tokens": {
                    "access_token": access_token,
                    "refresh_token": refresh_token,
                    "account_id": account_id,
                    "expires_at": 4_102_444_800,
                },
            }
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _sse_response(
    events: list[dict[str, Any]],
    *,
    status: int = 200,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    chunks = [
        f"data: {json.dumps(event, separators=(',', ':'))}\n\n".encode()
        for event in events
    ]
    chunks.append(b"data: [DONE]\n\n")
    return httpx.Response(
        status,
        headers={"content-type": "text/event-stream", **(headers or {})},
        content=b"".join(chunks),
    )


def _sample_codex_sse_events() -> list[dict[str, Any]]:
    answer_text = "Latest Python 3.14 notes are documented at Python Docs and PEP 779."
    return [
        {
            "type": "response.output_item.done",
            "item": {
                "id": "ws_1",
                "type": "web_search_call",
                "status": "completed",
                "action": {
                    "type": "search",
                    "query": "python 3.14",
                    "sources": [
                        {
                            "url": "https://docs.python.org/3.14/",
                            "title": "Python 3.14 Docs",
                            "snippet": "Official 3.14 release documentation.",
                        },
                        {
                            "url": "https://spam.example.org/noise",
                            "title": "Spam Mirror",
                            "snippet": "Should be post-filtered.",
                        },
                    ],
                },
            },
        },
        {
            "type": "response.output_item.done",
            "item": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": answer_text,
                        "annotations": [
                            {
                                "type": "url_citation",
                                "url": "https://peps.python.org/pep-0779/",
                                "title": "PEP 779",
                                "start_index": 56,
                                "end_index": 63,
                            },
                            {
                                "type": "url_citation",
                                "url": "https://docs.python.org/3.14/",
                                "title": "Python 3.14 Documentation",
                                "start_index": 38,
                                "end_index": 49,
                            },
                        ],
                    }
                ],
            },
        },
        {
            "type": "response.completed",
            "response": {
                "id": "resp_ws_123",
                "status": "completed",
                "output": [],
            },
        },
    ]


class TestChatGPTOAuthRegistryGate:
    def test_catalog_contract_opt_in_and_no_anthropic_oauth(self) -> None:
        desc = WEBSEARCH_CATALOG["chatgpt_oauth"]
        assert desc.auth_kind == "oauth"
        assert desc.requires_key is False
        assert desc.supports_domains is True
        assert desc.auto_select is False
        assert "anthropic_oauth" not in WEBSEARCH_CATALOG

    def test_disabled_by_default_rejects_build_provider_and_stays_out_of_auto(
        self, isolated_env: Path
    ) -> None:
        del isolated_env
        _write_managed_oauth_store()
        settings = Settings.model_validate(
            {
                **NO_WEB_SEARCH_CREDENTIALS,
                "CHATGPT_OAUTH_ACCESS_TOKEN": CHATGPT_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
            }
        )
        assert settings.chatgpt_oauth_websearch_enabled is False
        with pytest.raises(
            WebSearchConfigError, match="CHATGPT_OAUTH_WEBSEARCH_ENABLED"
        ):
            build_provider(settings, "chatgpt_oauth")
        assert "chatgpt_oauth" not in build_providers(settings)
        assert resolve_provider_id(settings) == "ddgs"
        assert "chatgpt_oauth" not in resolve_search_route(settings).provider_ids

    def test_enabled_without_oauth_credentials_raises_config_error(
        self, isolated_env: Path
    ) -> None:
        del isolated_env
        settings = Settings.model_validate(
            {
                **NO_WEB_SEARCH_CREDENTIALS,
                "CHATGPT_OAUTH_WEBSEARCH_ENABLED": True,
            }
        )
        with pytest.raises(WebSearchConfigError, match="ChatGPT OAuth credentials"):
            build_provider(settings, "chatgpt_oauth")

    def test_enabled_with_credentials_still_never_auto_selected(
        self, isolated_env: Path
    ) -> None:
        del isolated_env
        _write_managed_oauth_store()
        settings = Settings.model_validate(
            {
                **NO_WEB_SEARCH_CREDENTIALS,
                "CHATGPT_OAUTH_WEBSEARCH_ENABLED": True,
                "CHATGPT_OAUTH_ACCESS_TOKEN": CHATGPT_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
                "WEB_SEARCH_PROVIDER": "auto",
            }
        )
        assert resolve_provider_id(settings) == "ddgs"
        assert "chatgpt_oauth" not in resolve_search_route(settings).provider_ids
        built = build_provider(settings, "chatgpt_oauth")
        assert isinstance(built, ChatGPTOAuthWebSearchProvider)


class TestChatGPTOAuthAdapter:
    @pytest.mark.asyncio
    async def test_codex_responses_request_and_sse_extraction(
        self, isolated_env: Path
    ) -> None:
        del isolated_env
        _write_managed_oauth_store(
            access_token="oauth-tok-123",
            account_id="acct_42",
        )
        settings = Settings.model_validate(
            {
                **NO_WEB_SEARCH_CREDENTIALS,
                "CHATGPT_OAUTH_WEBSEARCH_ENABLED": True,
                "CHATGPT_OAUTH_ACCESS_TOKEN": CHATGPT_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
                "CHATGPT_OAUTH_BASE_URL": "https://stub.codex.test/backend-api/codex",
            }
        )
        provider = build_provider(settings, "chatgpt_oauth")
        captured: list[httpx.Request] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return _sse_response(_sample_codex_sse_events())

        provider._client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        try:
            response = await provider.search(
                "python 3.14 release",
                max_results=5,
                allowed_domains=("docs.python.org", "peps.python.org"),
                blocked_domains=("spam.example.org",),
            )
        finally:
            await provider.close()

        assert len(captured) == 1
        req = captured[0]
        assert req.method == "POST"
        assert str(req.url) == "https://stub.codex.test/backend-api/codex/responses"
        assert req.headers["authorization"] == "Bearer oauth-tok-123"
        assert req.headers["openai-beta"] == "responses=experimental"
        assert req.headers["originator"] == "codex_cli_rs"
        assert req.headers["chatgpt-account-id"] == "acct_42"
        assert req.headers["accept"] == "text/event-stream"
        assert req.headers["x-client-request-id"]
        assert "content-encoding" not in req.headers

        body = json.loads(req.content.decode("utf-8"))
        assert CHATGPT_OAUTH_WEBSEARCH_DEFAULT_MODEL == "gpt-6-luna"
        assert CHATGPT_OAUTH_WEBSEARCH_DEFAULT_REASONING_EFFORT == "high"
        assert (
            CHATGPT_OAUTH_WEBSEARCH_SOURCES_INCLUDE == "web_search_call.action.sources"
        )
        assert body == {
            "model": "gpt-6-luna",
            "instructions": CODEX_BASE_INSTRUCTIONS,
            "store": False,
            "stream": True,
            "reasoning": {"effort": "high"},
            "include": ["web_search_call.action.sources"],
            "tools": [
                {
                    "type": "web_search",
                    "filters": {
                        "allowed_domains": ["docs.python.org", "peps.python.org"]
                    },
                }
            ],
            "tool_choice": {"type": "web_search"},
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "python 3.14 release"}],
                }
            ],
        }

        assert response.provider == "chatgpt_oauth"
        assert response.request_id == "resp_ws_123"
        assert response.http_status == 200
        assert (
            response.answer
            == "Latest Python 3.14 notes are documented at Python Docs and PEP 779."
        )
        urls = [item.url for item in response.results]
        assert urls == [
            "https://docs.python.org/3.14/",
            "https://peps.python.org/pep-0779/",
        ]
        assert response.results[0].title == "Python 3.14 Docs"
        assert response.results[1].title == "PEP 779"
        assert "PEP 779" in response.results[1].snippet

    @pytest.mark.asyncio
    async def test_401_refreshes_managed_credentials_and_retries(
        self, isolated_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        del isolated_env
        _write_managed_oauth_store(
            access_token="stale-access-token",
            account_id="acct_refresh",
        )
        refreshed_calls: list[str | None] = []

        def _fake_refresh(
            account_id: str | None = None, *, purpose: Any = None
        ) -> oauth_creds.ChatGPTOAuthCredentials:
            del purpose
            refreshed_calls.append(account_id)
            return oauth_creds.ChatGPTOAuthCredentials(
                access_token="fresh-access-token",
                account_id="acct_refresh",
                source_name=oauth_creds.CHATGPT_OAUTH_MANAGED_SOURCE_NAME,
            )

        monkeypatch.setattr(
            "my_claude_code.websearch.adapters.chatgpt_oauth.force_refresh_managed_chatgpt_oauth_credentials",
            _fake_refresh,
        )

        settings = Settings.model_validate(
            {
                **NO_WEB_SEARCH_CREDENTIALS,
                "CHATGPT_OAUTH_WEBSEARCH_ENABLED": True,
                "CHATGPT_OAUTH_ACCESS_TOKEN": CHATGPT_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
            }
        )
        provider = build_provider(settings, "chatgpt_oauth")
        auth_headers: list[str] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            auth_headers.append(request.headers["authorization"])
            if len(auth_headers) == 1:
                return httpx.Response(401, json={"error": {"message": "token expired"}})
            return _sse_response(_sample_codex_sse_events())

        provider._client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        try:
            response = await provider.search("refresh check")
        finally:
            await provider.close()

        assert refreshed_calls == ["acct_refresh"]
        assert auth_headers == [
            "Bearer stale-access-token",
            "Bearer fresh-access-token",
        ]
        assert len(response.results) == 3

    @pytest.mark.asyncio
    async def test_large_payload_uses_zstd_and_413_retries_with_zstd(
        self, isolated_env: Path
    ) -> None:
        del isolated_env
        provider = ChatGPTOAuthWebSearchProvider(
            WebSearchProviderConfig(
                api_keys=(),
                credential_rotation="single",
                base_url="https://stub.codex.test/backend-api",
                proxy=None,
                http_timeout=10.0,
                oauth_access_token="tok-direct",
                oauth_account_id="acct-direct",
            )
        )
        seen: list[tuple[str | None, dict[str, Any]]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            enc = request.headers.get("content-encoding")
            raw = zstd.decompress(request.content) if enc == "zstd" else request.content
            seen.append((enc, json.loads(raw.decode("utf-8"))))
            if (
                enc is None
                and seen[-1][1]["input"][0]["content"][0]["text"] == "retry-413"
            ):
                return httpx.Response(413, text="Payload Too Large")
            return _sse_response(_sample_codex_sse_events())

        provider._client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        try:
            await provider.search("retry-413")
            assert [item[0] for item in seen] == [None, "zstd"]

            seen.clear()
            big_query = "q" * CHATGPT_OAUTH_ZSTD_THRESHOLD_BYTES
            await provider.search(big_query)
            assert [item[0] for item in seen] == ["zstd"]
            assert seen[0][1]["input"][0]["content"][0]["text"] == big_query
        finally:
            await provider.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("events", "status", "expected_exc"),
        [
            ([], 429, WebSearchRateLimitError),
            ([], 402, WebSearchQuotaError),
            ([], 503, WebSearchUpstreamError),
            (
                [
                    {
                        "type": "error",
                        "error": {
                            "code": "rate_limit_exceeded",
                            "message": "slow down",
                        },
                    }
                ],
                200,
                WebSearchRateLimitError,
            ),
            (
                [
                    {
                        "type": "response.failed",
                        "response": {
                            "status": "failed",
                            "error": {
                                "code": "insufficient_quota",
                                "message": "quota out",
                            },
                        },
                    }
                ],
                200,
                WebSearchQuotaError,
            ),
            (
                [
                    {
                        "type": "error",
                        "error": {"code": "unauthorized", "message": "bad auth"},
                    }
                ],
                200,
                WebSearchAuthError,
            ),
        ],
    )
    async def test_error_mapping(
        self,
        isolated_env: Path,
        events: list[dict[str, Any]],
        status: int,
        expected_exc: type[Exception],
    ) -> None:
        del isolated_env
        provider = ChatGPTOAuthWebSearchProvider(
            WebSearchProviderConfig(
                api_keys=(),
                credential_rotation="single",
                base_url="https://stub.codex.test/backend-api",
                proxy=None,
                http_timeout=10.0,
                oauth_access_token="tok-direct",
            )
        )

        def _handler(_request: httpx.Request) -> httpx.Response:
            if status >= 400:
                return httpx.Response(status, json={"error": {"message": "failed"}})
            return _sse_response(events, status=status)

        provider._client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        try:
            with pytest.raises(expected_exc):
                await provider.search("err")
        finally:
            await provider.close()


class TestRestWebSearchChatGPTOAuthRoute:
    @pytest.mark.asyncio
    async def test_post_v1_websearch_rejects_disabled_and_succeeds_when_enabled(
        self, isolated_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        del isolated_env
        _write_managed_oauth_store(
            access_token="rest-oauth-tok", account_id="acct_rest"
        )

        disabled_settings = Settings.model_validate(
            {
                **NO_WEB_SEARCH_CREDENTIALS,
                "ENABLE_WEB_SERVER_TOOLS": True,
                "WEB_SEARCH_PROVIDER": "auto",
                "CHATGPT_OAUTH_WEBSEARCH_ENABLED": False,
                "CHATGPT_OAUTH_ACCESS_TOKEN": CHATGPT_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
                "REQUEST_LOG_ENABLED": False,
                "WEBSEARCH_LOG_ENABLED": False,
            }
        )
        app_disabled = create_test_app(disabled_settings)
        app_disabled.dependency_overrides[get_settings] = lambda: disabled_settings
        client_disabled = TestClient(app_disabled, client=("127.0.0.1", 50000))
        res_disabled = client_disabled.post(
            "/v1/websearch",
            json={"query": "mcc", "provider": "chatgpt_oauth"},
        )
        assert res_disabled.status_code == 503
        assert "CHATGPT_OAUTH_WEBSEARCH_ENABLED" in res_disabled.text

        enabled_settings = Settings.model_validate(
            {
                **NO_WEB_SEARCH_CREDENTIALS,
                "ENABLE_WEB_SERVER_TOOLS": True,
                "WEB_SEARCH_PROVIDER": "chatgpt_oauth",
                "CHATGPT_OAUTH_WEBSEARCH_ENABLED": True,
                "CHATGPT_OAUTH_ACCESS_TOKEN": CHATGPT_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
                "REQUEST_LOG_ENABLED": False,
                "WEBSEARCH_LOG_ENABLED": False,
            }
        )
        recorded: list[httpx.Request] = []

        async def _fake_runtime_provider(cfg: Settings, provider_id: str) -> Any:
            prov = build_provider(cfg, provider_id)
            old = prov.__dict__.get("_client")
            if old is not None:
                await old.aclose()

            def _dispatch(req: httpx.Request) -> httpx.Response:
                recorded.append(req)
                return _sse_response(_sample_codex_sse_events())

            prov.__dict__["_client"] = httpx.AsyncClient(
                transport=httpx.MockTransport(_dispatch)
            )
            return prov

        monkeypatch.setattr(outbound, "runtime_provider", _fake_runtime_provider)
        monkeypatch.setattr(search_chain, "runtime_provider", _fake_runtime_provider)
        app_enabled = create_test_app(enabled_settings)
        app_enabled.dependency_overrides[get_settings] = lambda: enabled_settings
        client_enabled = TestClient(app_enabled, client=("127.0.0.1", 50000))
        try:
            res_ok = client_enabled.post(
                "/v1/websearch",
                json={
                    "query": "python 3.14",
                    "provider": "chatgpt_oauth",
                    "allowed_domains": ["docs.python.org"],
                    "blocked_domains": ["spam.example.org"],
                },
            )
        finally:
            await reset_runtime_providers()

        assert res_ok.status_code == 200, res_ok.text
        payload = res_ok.json()
        assert payload["provider"] == "chatgpt_oauth"
        assert [r["url"] for r in payload["results"]] == [
            "https://docs.python.org/3.14/",
            "https://peps.python.org/pep-0779/",
        ]
        assert len(recorded) == 1
        assert recorded[0].headers["authorization"] == "Bearer rest-oauth-tok"


def _write_multi_account_oauth_store(
    accounts: list[tuple[str, str, str]],
    *,
    names: dict[str, str] | None = None,
) -> Path:
    path = chatgpt_oauth_auth_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    account_rows = [
        {
            "id": account_id,
            "origin": "mcc",
            "write_back": False,
            "added_at": f"2026-11-27T00:0{index}:00Z",
            "ordinal": index + 1,
            "tokens": {
                "access_token": access_token,
                "refresh_token": refresh_token,
                "account_id": account_id,
                "expires_at": 4_102_444_800,
            },
        }
        for index, (account_id, access_token, refresh_token) in enumerate(accounts)
    ]
    payload: dict[str, Any] = {
        "version": 1,
        "accounts_version": 1,
        "tokens": account_rows[0]["tokens"],
        "accounts": account_rows,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    if names:
        pool = oauth_pool_id("chatgpt_oauth")
        for account_id, display_name in names.items():
            set_name(pool, oauth_credential_id(account_id), display_name)
    return path


class TestChatGPTOAuthMultiAccountAndAdmin:
    @pytest.mark.asyncio
    async def test_payload_options_reasoning_location_context_external_and_domain_cap(
        self, isolated_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        del isolated_env
        _write_managed_oauth_store(access_token="opt-tok", account_id="acct_opt")
        monkeypatch.setenv("CHATGPT_OAUTH_WEBSEARCH_MODEL", "gpt-6.1-sol")
        monkeypatch.setenv("CHATGPT_OAUTH_WEBSEARCH_REASONING_EFFORT", "low")
        monkeypatch.setenv("CHATGPT_OAUTH_WEBSEARCH_CONTEXT_SIZE", "high")
        monkeypatch.setenv("CHATGPT_OAUTH_WEBSEARCH_EXTERNAL_WEB_ACCESS", "false")
        monkeypatch.setenv("CHATGPT_OAUTH_WEBSEARCH_INCLUDE_SOURCES", "false")
        monkeypatch.setenv("CHATGPT_OAUTH_WEBSEARCH_LOCATION_COUNTRY", "US")
        monkeypatch.setenv("CHATGPT_OAUTH_WEBSEARCH_LOCATION_CITY", "New York")
        monkeypatch.setenv(
            "CHATGPT_OAUTH_WEBSEARCH_LOCATION_TIMEZONE", "America/New_York"
        )
        settings = Settings.model_validate(
            {
                **NO_WEB_SEARCH_CREDENTIALS,
                "CHATGPT_OAUTH_WEBSEARCH_ENABLED": True,
                "CHATGPT_OAUTH_ACCESS_TOKEN": CHATGPT_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
            }
        )
        provider = build_provider(settings, "chatgpt_oauth")
        captured: list[httpx.Request] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return _sse_response(_sample_codex_sse_events())

        provider._client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        many_domains = (
            *(
                f"https://docs-{i}.example.com/path"
                for i in range(CHATGPT_OAUTH_WEBSEARCH_MAX_ALLOWED_DOMAINS + 5)
            ),
            "docs-0.example.com",
        )
        try:
            await provider.search(
                "latest ai news",
                allowed_domains=many_domains,
                request_options=WebSearchRequestOptions(time_range="week"),
            )
        finally:
            await provider.close()

        assert len(captured) == 1
        body = json.loads(captured[0].content.decode("utf-8"))
        assert body["model"] == "gpt-6.1-sol"
        assert body["reasoning"] == {"effort": "low"}
        assert "include" not in body
        tool = body["tools"][0]
        assert tool["type"] == "web_search"
        assert tool["search_context_size"] == "high"
        assert tool["external_web_access"] is False
        assert tool["user_location"] == {
            "type": "approximate",
            "country": "US",
            "city": "New York",
            "timezone": "America/New_York",
        }
        assert len(tool["filters"]["allowed_domains"]) == (
            CHATGPT_OAUTH_WEBSEARCH_MAX_ALLOWED_DOMAINS
        )
        assert tool["filters"]["allowed_domains"][0] == "docs-0.example.com"
        assert "the past 7 days" in body["instructions"]

    @pytest.mark.asyncio
    async def test_multi_account_pool_failover_on_429_and_quota(
        self, isolated_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        del isolated_env
        _write_multi_account_oauth_store(
            [
                ("acct_one", "tok-one", "ref-one"),
                ("acct_two", "tok-two", "ref-two"),
            ],
            names={"acct_one": "alice@example.com", "acct_two": "bob@example.com"},
        )
        settings = Settings.model_validate(
            {
                **NO_WEB_SEARCH_CREDENTIALS,
                "ENABLE_WEB_SERVER_TOOLS": True,
                "WEB_SEARCH_PROVIDER": "chatgpt_oauth",
                "CHATGPT_OAUTH_WEBSEARCH_ENABLED": True,
                "CHATGPT_OAUTH_ACCESS_TOKEN": CHATGPT_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
                "REQUEST_LOG_ENABLED": False,
                "WEBSEARCH_LOG_ENABLED": False,
            }
        )
        built = build_provider(settings, "chatgpt_oauth")
        assert built.config.api_keys == ("acct_one", "acct_two")
        assert built.config.credential_rotation == "failover"
        assert built.key_label(0) == "alice@example.com"
        assert built.key_label(1) == "bob@example.com"
        await built.close()

        seen_accounts: list[tuple[str, str]] = []
        cached_providers: dict[str, Any] = {}

        async def _fake_runtime_provider(cfg: Settings, provider_id: str) -> Any:
            existing = cached_providers.get(provider_id)
            if existing is not None:
                return existing
            prov = build_provider(cfg, provider_id)
            old = prov.__dict__.get("_client")
            if old is not None:
                await old.aclose()

            def _dispatch(req: httpx.Request) -> httpx.Response:
                auth = req.headers["authorization"]
                acct = req.headers["chatgpt-account-id"]
                seen_accounts.append((acct, auth))
                if acct == "acct_one":
                    return _sse_response(
                        [
                            {
                                "type": "error",
                                "error": {
                                    "code": "usage_limit_reached",
                                    "message": "weekly cap reached",
                                },
                            }
                        ]
                    )
                return _sse_response(_sample_codex_sse_events())

            prov.__dict__["_client"] = httpx.AsyncClient(
                transport=httpx.MockTransport(_dispatch)
            )
            cached_providers[provider_id] = prov
            return prov

        monkeypatch.setattr(outbound, "runtime_provider", _fake_runtime_provider)
        monkeypatch.setattr(search_chain, "runtime_provider", _fake_runtime_provider)
        app = create_test_app(settings)
        app.dependency_overrides[get_settings] = lambda: settings
        client = TestClient(app, client=("127.0.0.1", 50000))
        try:
            res_1 = client.post(
                "/v1/websearch",
                json={"query": "first query", "provider": "chatgpt_oauth"},
            )
            assert res_1.status_code == 200, res_1.text
            res_2 = client.post(
                "/v1/websearch",
                json={"query": "second query", "provider": "chatgpt_oauth"},
            )
            assert res_2.status_code == 200, res_2.text
        finally:
            for prov in cached_providers.values():
                await prov.close()
            await reset_runtime_providers()

        # First search tries acct_one (usage_limit_reached -> benched) then fails over to acct_two;
        # second search skips benched acct_one and goes straight to acct_two.
        assert seen_accounts == [
            ("acct_one", "Bearer tok-one"),
            ("acct_two", "Bearer tok-two"),
            ("acct_two", "Bearer tok-two"),
        ]

    @pytest.mark.asyncio
    async def test_multi_account_401_refreshes_only_attempted_slot(
        self, isolated_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        del isolated_env
        _write_multi_account_oauth_store(
            [
                ("acct_one", "stale-one", "ref-one"),
                ("acct_two", "valid-two", "ref-two"),
            ]
        )
        monkeypatch.setenv("CHATGPT_OAUTH_WEBSEARCH_ROTATION_POLICY", "round_robin")
        refreshed_calls: list[str | None] = []

        def _fake_refresh(
            account_id: str | None = None, *, purpose: Any = None
        ) -> oauth_creds.ChatGPTOAuthCredentials:
            del purpose
            refreshed_calls.append(account_id)
            return oauth_creds.ChatGPTOAuthCredentials(
                access_token="fresh-one",
                account_id=account_id or "acct_one",
                source_name=oauth_creds.CHATGPT_OAUTH_MANAGED_SOURCE_NAME,
            )

        monkeypatch.setattr(
            "my_claude_code.websearch.adapters.chatgpt_oauth.force_refresh_managed_chatgpt_oauth_credentials",
            _fake_refresh,
        )
        settings = Settings.model_validate(
            {
                **NO_WEB_SEARCH_CREDENTIALS,
                "CHATGPT_OAUTH_WEBSEARCH_ENABLED": True,
                "CHATGPT_OAUTH_ACCESS_TOKEN": CHATGPT_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
            }
        )
        provider = build_provider(settings, "chatgpt_oauth")
        assert provider.config.credential_rotation == "round_robin"
        seen: list[tuple[str, str]] = []

        def _handler(req: httpx.Request) -> httpx.Response:
            seen.append(
                (req.headers["chatgpt-account-id"], req.headers["authorization"])
            )
            if req.headers["authorization"] == "Bearer stale-one":
                return httpx.Response(401, json={"error": {"message": "expired"}})
            return _sse_response(_sample_codex_sse_events())

        provider._client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        try:
            await provider.search("slot refresh")
        finally:
            await provider.close()

        assert refreshed_calls == ["acct_one"]
        assert seen == [
            ("acct_one", "Bearer stale-one"),
            ("acct_one", "Bearer fresh-one"),
        ]

    @pytest.mark.asyncio
    async def test_single_account_preserves_search_pool_never_outage(
        self, isolated_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        del isolated_env
        _write_managed_oauth_store(access_token="solo-tok", account_id="acct_solo")
        settings = Settings.model_validate(
            {
                **NO_WEB_SEARCH_CREDENTIALS,
                "ENABLE_WEB_SERVER_TOOLS": True,
                "WEB_SEARCH_PROVIDER": "chatgpt_oauth",
                "CHATGPT_OAUTH_WEBSEARCH_ENABLED": True,
                "CHATGPT_OAUTH_ACCESS_TOKEN": CHATGPT_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
                "REQUEST_LOG_ENABLED": False,
                "WEBSEARCH_LOG_ENABLED": False,
            }
        )
        calls = 0

        async def _fake_runtime_provider(cfg: Settings, provider_id: str) -> Any:
            prov = build_provider(cfg, provider_id)
            old = prov.__dict__.get("_client")
            if old is not None:
                await old.aclose()

            def _dispatch(_req: httpx.Request) -> httpx.Response:
                nonlocal calls
                calls += 1
                if calls == 1:
                    return httpx.Response(503, json={"error": {"message": "busy"}})
                return _sse_response(_sample_codex_sse_events())

            prov.__dict__["_client"] = httpx.AsyncClient(
                transport=httpx.MockTransport(_dispatch)
            )
            return prov

        monkeypatch.setattr(outbound, "runtime_provider", _fake_runtime_provider)
        monkeypatch.setattr(search_chain, "runtime_provider", _fake_runtime_provider)
        app = create_test_app(settings)
        app.dependency_overrides[get_settings] = lambda: settings
        client = TestClient(app, client=("127.0.0.1", 50000))
        try:
            res_1 = client.post(
                "/v1/websearch",
                json={"query": "solo 1", "provider": "chatgpt_oauth"},
            )
            assert res_1.status_code == 502
            res_2 = client.post(
                "/v1/websearch",
                json={"query": "solo 2", "provider": "chatgpt_oauth"},
            )
            assert res_2.status_code == 200
        finally:
            await reset_runtime_providers()
        assert calls == 2

    def test_admin_config_and_websearch_providers_endpoint(
        self, isolated_env: Path
    ) -> None:
        del isolated_env
        _write_multi_account_oauth_store(
            [
                ("acct_a", "tok-a", "ref-a"),
                ("acct_b", "tok-b", "ref-b"),
            ],
            names={"acct_a": "Primary Team", "acct_b": "Backup Plus"},
        )
        settings = Settings.model_validate(
            {
                **NO_WEB_SEARCH_CREDENTIALS,
                "ENABLE_WEB_SERVER_TOOLS": True,
                "CHATGPT_OAUTH_WEBSEARCH_ENABLED": True,
                "CHATGPT_OAUTH_ACCESS_TOKEN": CHATGPT_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
                "REQUEST_LOG_ENABLED": False,
                "WEBSEARCH_LOG_ENABLED": False,
            }
        )
        app = create_test_app(settings)
        app.dependency_overrides[get_settings] = lambda: settings
        client = TestClient(app, client=("127.0.0.1", 50000))

        cfg_resp = client.get("/admin/api/config")
        assert cfg_resp.status_code == 200, cfg_resp.text
        cfg_data = cfg_resp.json()
        summary = cfg_data["websearch_oauth_summary"]["chatgpt_oauth"]
        assert summary["ready"] is True
        assert summary["account_count"] == 2
        assert [row["name"] for row in summary["accounts_summary"]] == [
            "Primary Team",
            "Backup Plus",
        ]

        prov_resp = client.get("/admin/api/websearch/providers")
        assert prov_resp.status_code == 200, prov_resp.text
        prov_data = prov_resp.json()
        oauth_entry = next(
            p for p in prov_data["providers"] if p["provider_id"] == "chatgpt_oauth"
        )
        assert oauth_entry["account_count"] == 2
        assert oauth_entry["enabled"] is True
        assert oauth_entry["configured"] is True
        assert oauth_entry["auto_select"] is False
        assert oauth_entry["model"] == CHATGPT_OAUTH_WEBSEARCH_DEFAULT_MODEL
        assert oauth_entry["reasoning_effort"] == (
            CHATGPT_OAUTH_WEBSEARCH_DEFAULT_REASONING_EFFORT
        )
        assert CHATGPT_OAUTH_WEBSEARCH_DEFAULT_MODEL in oauth_entry["codex_models"]
        assert [row["name"] for row in oauth_entry["accounts_summary"]] == [
            "Primary Team",
            "Backup Plus",
        ]

        remote_client = TestClient(app, client=("203.0.113.10", 50000))
        assert remote_client.get("/admin/api/websearch/providers").status_code == 403
