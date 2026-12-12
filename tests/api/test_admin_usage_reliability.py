"""PR 47 backend reliability, multi-account OAuth, SOCKS5 bound, coverage parity & passive quota."""

import asyncio
import time
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from my_claude_code.api import admin_usage_routes
from my_claude_code.config.provider_registry import (
    CustomProviderEntry,
    ProviderRegistry,
)
from my_claude_code.config.settings import Settings
from my_claude_code.config.usage_sources import endpoint_providers
from my_claude_code.core.usage.reading import READINGS, UsageCredential
from my_claude_code.core.usage_capture import OBSERVER
from my_claude_code.providers.anthropic_oauth import credentials as anthropic_creds
from my_claude_code.providers.antigravity_oauth.provider import (
    AntigravityOAuthProvider,
)
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.chatgpt_oauth import credentials as chatgpt_creds
from my_claude_code.providers.runtime import usage_reads
from tests.api.support import create_test_app

LOCAL_ORIGIN = {"Origin": "http://127.0.0.1:8082"}


@pytest.fixture(autouse=True)
def _clean_stores():
    OBSERVER.reset()
    READINGS.reset()
    yield
    OBSERVER.reset()
    READINGS.reset()


def _trap_recorders(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    fired: list[str] = []

    def trap(name: str) -> Any:
        def _raise(*args: Any, **kwargs: Any) -> None:
            fired.append(name)
            raise AssertionError(f"usage path reached {name}")

        return _raise

    from my_claude_code.application import route_health
    from my_claude_code.core import credential_rotation, rate_limit

    for method in ("fail", "succeed", "note_rate_limit", "mark_acquired"):
        monkeypatch.setattr(
            credential_rotation.RotationEngine, method, trap(method), raising=True
        )
    monkeypatch.setattr(
        rate_limit.RateLimitCooldown,
        "resolve",
        trap("RateLimitCooldown.resolve"),
        raising=True,
    )
    monkeypatch.setattr(
        route_health.RouteHealthRegistry,
        "record_failure",
        trap("RouteHealthRegistry.record_failure"),
        raising=True,
    )
    monkeypatch.setattr(
        route_health.RouteHealthRegistry,
        "record_success",
        trap("RouteHealthRegistry.record_success"),
        raising=True,
    )
    return fired


def _settings(tmp_path: Any, **overrides: Any) -> Settings:
    values: dict[str, Any] = {"MCC_CONFIG_DIR": str(tmp_path)}
    values.update(overrides)
    return Settings.model_validate(values)


def _mock_httpx_module(handler: Any) -> Any:
    class _Module:
        Headers = httpx.Headers
        Response = httpx.Response
        Request = httpx.Request
        TimeoutException = httpx.TimeoutException

        @staticmethod
        def AsyncClient(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
            return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    return _Module()


@pytest.mark.asyncio
async def test_usage_parallel_read_all_isolated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """U5: bounded parallel read-all prevents one stalled provider from blocking others."""

    fired = _trap_recorders(monkeypatch)
    configured_rows = [
        ("deepseek", "DeepSeek", 1),
        ("open_router", "OpenRouter", 1),
        ("kimi", "Kimi (Moonshot)", 1),
        ("opencode_go", "OpenCode Go", 1),
    ]
    monkeypatch.setattr(
        admin_usage_routes, "_configured_provider_ids", lambda: list(configured_rows)
    )
    monkeypatch.setattr(
        usage_reads,
        "resolve_credential",
        lambda endpoint, settings: UsageCredential(
            token="sk-fake-0123", label="sk-f…0123"
        ),
    )

    entered_slow = asyncio.Event()
    fast_completed = 0
    saw_fast_while_slow = -1

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal fast_completed, saw_fast_while_slow
        url = str(request.url)
        if "deepseek" in url:
            entered_slow.set()
            await asyncio.sleep(0.35)
            saw_fast_while_slow = fast_completed
            return httpx.Response(
                200,
                json={
                    "is_available": True,
                    "balance_infos": [{"currency": "USD", "total_balance": "9.00"}],
                },
            )
        # Wait briefly until deepseek is in-flight to prove concurrency!
        await asyncio.wait_for(entered_slow.wait(), timeout=0.3)
        fast_completed += 1
        if "openrouter" in url:
            return httpx.Response(200, json={"data": {"usage": 1.0, "limit": 10.0}})
        if "moonshot" in url:
            return httpx.Response(200, json={"data": {"available_balance": "5.00"}})
        return httpx.Response(
            200,
            json={
                "usage": {
                    "rolling": {"percent": 20, "resetsAt": "2026-12-01T10:00:00Z"}
                }
            },
        )

    monkeypatch.setattr(usage_reads, "httpx", _mock_httpx_module(handler))

    app = create_test_app(_settings(tmp_path))
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:8082"
    ) as client:
        response = await client.post(
            "/admin/api/usage/read-all", headers=LOCAL_ORIGIN, json={}
        )

    assert response.status_code == 200
    payload = response.json()
    # The concurrency is proved by the two counters, not a clock. Each fast
    # read waits until the slow one is in flight (``entered_slow``), so a
    # serialized walk cannot pass by running them first; the slow read records
    # how many had completed while it was still in flight, so running it first
    # fails too. A 0.75 s wall bound used to stand here; under xdist it
    # measured 0.79-0.87 s while this code was correct (PR 7e-2) -- it timed
    # the runner, not the overlap.
    assert fast_completed == 3
    assert saw_fast_while_slow == 3
    attempted = {item["provider_id"]: item for item in payload["attempted"]}
    assert set(attempted) == {"deepseek", "open_router", "kimi", "opencode_go"}
    assert all(item["state"] == "measured" for item in attempted.values())
    assert fired == []


@pytest.mark.asyncio
async def test_usage_oauth_background_refresh_and_401_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """U6: native OAuth refreshes when expired/on 401; shared CLI tokens are never mutated."""

    fired = _trap_recorders(monkeypatch)
    now = time.time()

    # 1) Anthropic native expired token -> proactive background refresh;
    #    shared token -> expired refusal without silent mutation.
    native_expired = anthropic_creds.AccountRecord(
        id="claude_native",
        tokens=anthropic_creds.OAuthTokens(
            access_token="sk-ant-expired",
            refresh_token="rt-native",
            expires_at=int(now - 60),
            source="mcc",
        ),
        origin=anthropic_creds.ORIGIN_MCC,
        write_back=False,
    )
    shared_expired = anthropic_creds.AccountRecord(
        id="claude_shared",
        tokens=anthropic_creds.OAuthTokens(
            access_token="sk-ant-shared-expired",
            refresh_token="rt-shared",
            expires_at=int(now - 60),
            source="mcc",
        ),
        origin=anthropic_creds.ORIGIN_CLAUDE_CODE,
        origin_path=str(tmp_path / ".credentials.json"),
        write_back=True,
    )
    refresh_calls: list[tuple[str, str]] = []

    async def fake_anthropic_refresh(
        tokens: anthropic_creds.OAuthTokens, *, account_id: str = "", proxy: str = ""
    ) -> anthropic_creds.OAuthTokens:
        refresh_calls.append((account_id, proxy))
        return anthropic_creds.OAuthTokens(
            access_token="sk-ant-refreshed-1",
            refresh_token="rt-native-2",
            expires_at=int(now + 3600),
            source="mcc",
        )

    monkeypatch.setattr(
        anthropic_creds,
        "load_accounts",
        lambda migrate=False: [native_expired, shared_expired],
    )
    monkeypatch.setattr(
        anthropic_creds,
        "account_for",
        lambda aid: native_expired if aid == "claude_native" else shared_expired,
    )
    monkeypatch.setattr(anthropic_creds, "refresh_tokens", fake_anthropic_refresh)

    # First HTTP call with sk-ant-refreshed-1 returns 401 -> triggers single 401 retry!
    seen_auth_headers: list[str] = []

    async def claude_handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("authorization", "")
        seen_auth_headers.append(auth)
        if len(seen_auth_headers) == 1:
            return httpx.Response(401, json={"error": "token revoked"})
        return httpx.Response(
            200,
            json={
                "five_hour": {"utilization": 25, "resets_at": "2026-12-01T05:00:00Z"},
                "seven_day": {"utilization": 40, "resets_at": "2026-12-07T00:00:00Z"},
            },
        )

    monkeypatch.setattr(usage_reads, "httpx", _mock_httpx_module(claude_handler))

    from my_claude_code.config.usage_sources import source_for

    outcomes = await usage_reads.perform_account_reads(
        source_for("anthropic_oauth"),
        settings=_settings(tmp_path),
        now=now,
        purpose="background",
    )

    assert "claude_native" in outcomes
    assert outcomes["claude_native"].reading is not None
    assert outcomes["claude_native"].reading.windows[0].used == "25"
    # Shared account was NOT refreshed and returned a not_sent refusal.
    assert "claude_shared" in outcomes
    assert outcomes["claude_shared"].reading is None
    assert outcomes["claude_shared"].record.not_sent is True
    assert "shared" in outcomes["claude_shared"].record.error.lower()
    # Both proactive refresh and 401 retry ran for native account only!
    assert len(refresh_calls) == 2
    assert all(aid == "claude_native" for aid, _proxy in refresh_calls)

    # 2) ChatGPT native expired refresh + 401 single retry.
    cg_native = chatgpt_creds.ChatGPTAccountRecord(
        id="cg_native",
        tokens={
            "access_token": "tok-cg-old",
            "refresh_token": "rt-cg",
            "expires_at": int(now - 30),
            "account_id": "org-1",
        },
        origin=chatgpt_creds.ORIGIN_MCC,
    )
    cg_shared = chatgpt_creds.ChatGPTAccountRecord(
        id="cg_shared",
        tokens={
            "access_token": "tok-cg-shared-old",
            "refresh_token": "rt-cg-shared",
            "expires_at": int(now - 30),
            "account_id": "org-shared",
        },
        origin=chatgpt_creds.ORIGIN_CODEX,
        origin_path=str(tmp_path / "auth.json"),
    )
    monkeypatch.setattr(
        chatgpt_creds,
        "load_chatgpt_accounts",
        lambda migrate=False: [cg_native, cg_shared],
    )
    monkeypatch.setattr(
        chatgpt_creds,
        "load_chatgpt_oauth_credentials",
        lambda pinned_account_id=None, purpose="background": (
            chatgpt_creds.ChatGPTOAuthCredentials(
                access_token="tok-cg-fresh-1",
                account_id="org-1",
                refresh_token="rt-cg-2",
                expires_at=int(now + 3600),
                source_name="fcc-managed",
            )
        ),
    )
    monkeypatch.setattr(
        chatgpt_creds,
        "force_refresh_managed_chatgpt_oauth_credentials",
        lambda account_id=None, purpose="background": (
            chatgpt_creds.ChatGPTOAuthCredentials(
                access_token="tok-cg-fresh-2",
                account_id="org-1",
                refresh_token="rt-cg-3",
                expires_at=int(now + 3600),
                source_name="fcc-managed",
            )
        ),
    )

    cg_auths: list[str] = []

    async def codex_handler(request: httpx.Request) -> httpx.Response:
        cg_auths.append(request.headers.get("authorization", ""))
        if len(cg_auths) == 1:
            return httpx.Response(401, json={"detail": "expired"})
        return httpx.Response(
            200,
            json={
                "plan_type": "pro",
                "rate_limit": {
                    "primary_window": {
                        "used_percent": 12,
                        "reset_at": "2026-12-01T05:00:00Z",
                    }
                },
            },
        )

    monkeypatch.setattr(usage_reads, "httpx", _mock_httpx_module(codex_handler))
    cg_outcomes = await usage_reads.perform_account_reads(
        source_for("chatgpt_oauth"),
        settings=_settings(tmp_path),
        now=now,
        purpose="background",
    )
    assert cg_outcomes["cg_native"].reading is not None
    assert cg_outcomes["cg_native"].reading.plan == "pro"
    assert cg_auths == ["Bearer tok-cg-fresh-1", "Bearer tok-cg-fresh-2"]
    assert cg_outcomes["cg_shared"].reading is None
    assert cg_outcomes["cg_shared"].record.not_sent is True
    assert fired == []


def test_usage_multi_account_chatgpt_and_claude(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """U7: all configured OAuth accounts are read and exposed in accounts[]."""

    fired = _trap_recorders(monkeypatch)
    now = time.time()

    cg_1 = chatgpt_creds.ChatGPTAccountRecord(
        id="acct_cg_1",
        tokens={
            "access_token": "tok-cg-1",
            "expires_at": int(now + 3600),
            "account_id": "org-1",
        },
    )
    cg_2 = chatgpt_creds.ChatGPTAccountRecord(
        id="acct_cg_2",
        tokens={
            "access_token": "tok-cg-2",
            "expires_at": int(now + 3600),
            "account_id": "org-2",
        },
    )
    cl_1 = anthropic_creds.AccountRecord(
        id="acct_cl_1",
        tokens=anthropic_creds.OAuthTokens(
            access_token="tok-cl-1",
            expires_at=int(now + 3600),
            account_email="one@example.test",
        ),
    )
    cl_2 = anthropic_creds.AccountRecord(
        id="acct_cl_2",
        tokens=anthropic_creds.OAuthTokens(
            access_token="tok-cl-2",
            expires_at=int(now + 3600),
            account_email="two@example.test",
        ),
    )
    monkeypatch.setattr(
        chatgpt_creds, "load_chatgpt_accounts", lambda migrate=False: [cg_1, cg_2]
    )
    monkeypatch.setattr(
        anthropic_creds, "load_accounts", lambda migrate=False: [cl_1, cl_2]
    )

    def multi_handler(request: httpx.Request) -> httpx.Response:
        acct = request.headers.get("chatgpt-account-id", "")
        auth = request.headers.get("authorization", "")
        if "wham/usage" in str(request.url):
            if acct == "org-2":
                return httpx.Response(503, json={"error": "maintenance"})
            return httpx.Response(
                200,
                json={
                    "plan_type": "plus",
                    "rate_limit": {
                        "primary_window": {
                            "used_percent": 33,
                            "reset_at": "2026-12-01T05:00:00Z",
                        }
                    },
                },
            )
        pct = 11 if "tok-cl-1" in auth else 55
        return httpx.Response(
            200,
            json={
                "five_hour": {"utilization": pct, "resets_at": "2026-12-01T05:00:00Z"}
            },
        )

    monkeypatch.setattr(usage_reads, "httpx", _mock_httpx_module(multi_handler))

    client = TestClient(
        create_test_app(_settings(tmp_path)), client=("127.0.0.1", 50000)
    )
    cg_resp = client.post(
        "/admin/api/usage/read",
        headers=LOCAL_ORIGIN,
        json={"provider_id": "chatgpt_oauth"},
    ).json()
    assert len(cg_resp["accounts"]) == 2
    by_cg = {item["account_id"]: item for item in cg_resp["accounts"]}
    assert by_cg["acct_cg_1"]["state"] == "measured"
    assert by_cg["acct_cg_2"]["state"] == "failed"
    assert "maintenance" in by_cg["acct_cg_2"]["error"]

    cl_resp = client.post(
        "/admin/api/usage/read",
        headers=LOCAL_ORIGIN,
        json={"provider_id": "anthropic_oauth"},
    ).json()
    assert len(cl_resp["accounts"]) == 2
    by_cl = {item["account_id"]: item for item in cl_resp["accounts"]}
    assert by_cl["acct_cl_1"]["reading"]["windows"][0]["used"] == "11"
    assert by_cl["acct_cl_2"]["reading"]["windows"][0]["used"] == "55"

    listing = client.get("/admin/api/usage", headers=LOCAL_ORIGIN).json()
    assert "generated_at" in listing
    assert "server_now" in listing
    cg_row = next(
        r for r in listing["providers"] if r["provider_id"] == "chatgpt_oauth"
    )
    assert len(cg_row["accounts"]) == 2
    assert fired == []


def test_usage_stale_while_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """U12: transient failures preserve last_good + last_good_at + error + next_eligible_at + stale=True."""

    monkeypatch.setattr(
        usage_reads,
        "resolve_credential",
        lambda endpoint, settings: UsageCredential(
            token="sk-fake-1111", label="sk-f…1111"
        ),
    )
    monkeypatch.setattr(
        usage_reads,
        "httpx",
        _mock_httpx_module(
            lambda _req: httpx.Response(
                200,
                json={
                    "is_available": True,
                    "balance_infos": [{"currency": "USD", "total_balance": "19.99"}],
                },
            )
        ),
    )

    client = TestClient(
        create_test_app(_settings(tmp_path)), client=("127.0.0.1", 50000)
    )
    first = client.post(
        "/admin/api/usage/read", headers=LOCAL_ORIGIN, json={"provider_id": "deepseek"}
    ).json()
    assert first["state"] == "measured"
    good_at = first["fetched_at"]

    # Age the attempt so the interval gate lets a second read happen, then return 429.
    from my_claude_code.core.usage.reading import ReadRecord

    READINGS.finish(
        "deepseek",
        READINGS.reading_for("deepseek"),
        ReadRecord(attempted_at=good_at - 3600, status_code=200),
    )
    monkeypatch.setattr(
        usage_reads,
        "httpx",
        _mock_httpx_module(
            lambda _req: httpx.Response(
                429,
                headers={"retry-after": "120"},
                json={"error": "slow down"},
            )
        ),
    )
    second = client.post(
        "/admin/api/usage/read", headers=LOCAL_ORIGIN, json={"provider_id": "deepseek"}
    ).json()
    assert second["state"] == "failed"
    assert second["stale"] is True
    assert second["last_good_at"] == good_at
    assert second["last_good"]["balances"][0]["amount"] == "19.99"
    assert second["error"]
    assert second["next_eligible_at"] is not None

    get_payload = client.get("/admin/api/usage", headers=LOCAL_ORIGIN).json()
    row = next(r for r in get_payload["providers"] if r["provider_id"] == "deepseek")
    assert row["stale"] is True
    assert row["last_good"]["balances"][0]["amount"] == "19.99"
    assert row["last_good_at"] == good_at
    assert row["error"] == second["error"]
    assert row["next_eligible_at"] == second["next_eligible_at"]


@pytest.mark.asyncio
async def test_antigravity_passive_quota(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """U13 + U8 + U11: Antigravity fetchAvailableModels quotaInfo surfaces passively in /admin/api/usage."""

    provider = AntigravityOAuthProvider(
        ProviderConfig(
            api_key="ag-test", base_url="https://daily-cloudcode-pa.googleapis.com"
        ),
        account_id="ag_acct_1",
        access_token="ag-token-unused",
    )
    provider._client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={
                    "models": {
                        "gemini-3-pro": {
                            "displayName": "Gemini 3 Pro",
                            "modelId": "gemini-3-pro",
                            "maxOutputTokens": 65536,
                            "quotaInfo": {
                                "remainingFraction": 0.42,
                                "resetTime": "2026-12-01T12:00:00Z",
                            },
                        }
                    }
                },
            )
        )
    )
    try:
        parse = await provider._fetch_roster()
        assert len(parse.entries) == 1
    finally:
        await provider._client.aclose()

    snap = OBSERVER.passive_quota_for("antigravity_oauth", "ag_acct_1")
    assert snap is not None
    assert snap.models[0]["remaining_fraction"] == 0.42
    assert snap.models[0]["reset_time"] == "2026-12-01T12:00:00Z"

    # Contract: PROVIDER_SOURCES stays at exact 7 endpoint providers (Q4=Opt A).
    assert len(endpoint_providers()) == 7

    # Coverage parity: configure Antigravity account & keyless custom provider.
    monkeypatch.setattr(admin_usage_routes, "configured_pools", lambda: [])
    monkeypatch.setattr(
        admin_usage_routes,
        "configured_oauth_pools",
        lambda: [("oauth:antigravity_oauth", [("ag_acct_1", "ag_acct_1")])],
    )
    registry = ProviderRegistry(tmp_path / "custom_providers.json")
    entry = CustomProviderEntry(
        provider_id="custom_keyless_local",
        display_name="Local Custom",
        base_url="http://127.0.0.1:8080/v1",
        api_keys=(),
        enabled=True,
    )
    monkeypatch.setattr(registry, "list_custom", lambda: (entry,))
    monkeypatch.setattr("my_claude_code.config.provider_registry._registry", registry)

    client = TestClient(
        create_test_app(_settings(tmp_path)), client=("127.0.0.1", 50000)
    )
    payload = client.get("/admin/api/usage", headers=LOCAL_ORIGIN).json()
    assert "antigravity_oauth" in payload["observer"]
    assert (
        payload["observer"]["antigravity_oauth"]["models"][0]["remaining_fraction"]
        == 0.42
    )

    cov = {row["provider_id"]: row for row in payload["coverage"]}
    assert "antigravity_oauth" in cov
    assert cov["antigravity_oauth"]["state"] == "measured"
    assert cov["antigravity_oauth"]["reading"]["windows"][0]["remaining"] == "42"
    assert "opencode" in cov
    assert "ollama" in cov
    assert "custom_keyless_local" in cov
    assert len(payload["providers"]) == 17  # unchanged declared table


@pytest.mark.asyncio
async def test_usage_reads_wraps_socks_handshake_bound(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """U9: _send wraps owned httpx.AsyncClient with bound_socks_handshake."""

    wrapped: list[httpx.AsyncClient] = []
    original_bound = usage_reads.bound_socks_handshake

    def spy_bound(client: httpx.AsyncClient) -> httpx.AsyncClient:
        wrapped.append(client)
        return original_bound(client)

    monkeypatch.setattr(usage_reads, "bound_socks_handshake", spy_bound)
    monkeypatch.setattr(
        usage_reads,
        "resolve_credential",
        lambda endpoint, settings: UsageCredential(
            token="sk-fake-socks", label="sk-f…ocks"
        ),
    )
    monkeypatch.setattr(
        usage_reads,
        "_exit_for",
        lambda declared, settings: ("", ""),
    )

    # Make owned client fail cleanly via ConnectError without opening any socket.
    async def fail_get(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx.AsyncClient, "get", fail_get)
    from my_claude_code.config.usage_sources import source_for

    outcome = await usage_reads.perform_read(
        source_for("deepseek"),
        settings=_settings(tmp_path),
        now=1000.0,
    )
    assert len(wrapped) == 1
    assert outcome.reading is None
    assert "ConnectError" in outcome.record.error
