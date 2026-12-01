"""Unit tests for discovery freshness, single-flight catalogues, and fallbacks."""

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from my_claude_code.application.model_metadata import ProviderModelInfo
from my_claude_code.config import claude_discovery
from my_claude_code.config.settings import Settings
from my_claude_code.core.usage_capture import OBSERVER
from my_claude_code.providers.antigravity_oauth.provider import (
    AntigravityOAuthProvider,
    AntigravityUnavailableError,
)
from my_claude_code.providers.base import BaseProvider, ProviderConfig, ProxyChainPlan
from my_claude_code.providers.credential_rotation import CredentialRotationState
from my_claude_code.providers.rate_limit import ProviderRateLimiter
from my_claude_code.providers.runtime import (
    litellm_prices,
    models_dev,
    openrouter_catalogue,
)
from my_claude_code.providers.runtime.discovery import (
    list_model_infos_with_fallback,
    live_connected_provider_ids,
)
from my_claude_code.providers.runtime.models_dev import (
    schedule_models_dev_refresh as real_schedule_models_dev_refresh,
)
from my_claude_code.providers.runtime.proxy_rotating import (
    ProxyRotatingProvider,
    ProxyRotationState,
)
from my_claude_code.providers.runtime.rotating import RotatingProvider


def _stub_leaf(
    *,
    infos: frozenset[ProviderModelInfo] | None = None,
    error: BaseException | None = None,
) -> tuple[BaseProvider, AsyncMock]:
    leaf = MagicMock(spec=BaseProvider)
    if error is not None:
        mock = AsyncMock(side_effect=error)
    else:
        mock = AsyncMock(return_value=infos or frozenset())
    leaf.list_model_infos = mock
    leaf.cleanup = AsyncMock()
    return leaf, mock


@pytest.mark.asyncio
async def test_d1_d11_models_dev_single_flight_and_backoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dev.reset_models_dev_refresh_state()
    path = tmp_path / "models-dev.json"
    fetch_calls = 0
    gate = asyncio.Event()

    async def slow_fetch(etag: str | None = None) -> models_dev.ModelsDevFetch:
        nonlocal fetch_calls
        fetch_calls += 1
        await gate.wait()
        return models_dev.ModelsDevFetch(
            index={"acme": {"api": "https://api.acme.example/v1", "models": {}}},
            etag='"v1"',
        )

    monkeypatch.setattr(models_dev, "fetch_models_dev_index", slow_fetch)
    monkeypatch.setattr(
        models_dev,
        "schedule_models_dev_refresh",
        real_schedule_models_dev_refresh,
    )

    t1 = models_dev.schedule_models_dev_refresh(path)
    t2 = models_dev.schedule_models_dev_refresh(path)
    assert t1 is not None and t2 is t1
    direct = asyncio.create_task(models_dev.refresh_models_dev_cache(path))
    await asyncio.sleep(0)
    gate.set()
    results = await asyncio.gather(t1, direct)
    assert results == [True, True]
    assert fetch_calls == 1

    # Failure triggers backoff so subsequent non-forced refreshes skip network.
    models_dev.reset_models_dev_refresh_state()
    fail_calls = 0

    async def broken_fetch(etag: str | None = None) -> None:
        nonlocal fail_calls
        fail_calls += 1
        return None

    monkeypatch.setattr(models_dev, "fetch_models_dev_index", broken_fetch)
    assert await models_dev.refresh_models_dev_cache(path) is False
    assert fail_calls == 1
    assert models_dev.schedule_models_dev_refresh(path) is None
    assert await models_dev.refresh_models_dev_cache(path) is False
    assert fail_calls == 1
    # force=True bypasses backoff.
    assert await models_dev.refresh_models_dev_cache(path, force=True) is False
    assert fail_calls == 2
    models_dev.reset_models_dev_refresh_state()


@pytest.mark.asyncio
async def test_d1_d11_litellm_single_flight_and_backoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    litellm_prices.reset_litellm_refresh_state()
    path = tmp_path / "litellm-prices.json"
    calls = 0
    gate = asyncio.Event()
    payload = {f"provider/m-{i}": {"input_cost_per_token": 1e-6} for i in range(3100)}

    async def slow_fetch(
        etag: str | None = None, url: str = litellm_prices.LITELLM_PRICES_URL
    ) -> litellm_prices.LiteLLMFetch:
        nonlocal calls
        calls += 1
        await gate.wait()
        return litellm_prices.LiteLLMFetch(index=payload, etag='"l1"', source_url=url)

    monkeypatch.setattr(litellm_prices, "fetch_litellm_prices", slow_fetch)
    t1 = litellm_prices.schedule_litellm_refresh(path)
    t2 = litellm_prices.schedule_litellm_refresh(path)
    assert t1 is not None and t2 is t1
    direct = asyncio.create_task(litellm_prices.refresh_litellm_cache(path))
    await asyncio.sleep(0)
    gate.set()
    assert await asyncio.gather(t1, direct) == [True, True]
    assert calls == 1

    litellm_prices.reset_litellm_refresh_state()
    fail_calls = 0

    async def failing_fetch(
        etag: str | None = None, url: str = litellm_prices.LITELLM_PRICES_URL
    ) -> None:
        nonlocal fail_calls
        fail_calls += 1
        return None

    monkeypatch.setattr(litellm_prices, "fetch_litellm_prices", failing_fetch)
    assert await litellm_prices.refresh_litellm_cache(path) is False
    assert fail_calls == 1
    assert litellm_prices.schedule_litellm_refresh(path) is None
    assert await litellm_prices.refresh_litellm_cache(path) is False
    assert fail_calls == 1
    litellm_prices.reset_litellm_refresh_state()


@pytest.mark.asyncio
async def test_d1_d11_openrouter_single_flight_and_backoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    openrouter_catalogue.reset_openrouter_live_refresh_state()
    path = tmp_path / "openrouter-models.json"
    settings = Settings.model_validate({"MODEL_METADATA_OPENROUTER_LIVE": "true"})
    calls = 0
    gate = asyncio.Event()
    rows = [{"id": f"org/m-{i}", "name": f"M{i}"} for i in range(60)]

    async def slow_fetch(url: str, *, proxy: str | None, timeout: float) -> Any:
        nonlocal calls
        calls += 1
        await gate.wait()
        return {"data": rows}

    monkeypatch.setattr(openrouter_catalogue, "fetch_openrouter_live", slow_fetch)
    t1 = openrouter_catalogue.schedule_openrouter_live_refresh(settings, path)
    t2 = openrouter_catalogue.schedule_openrouter_live_refresh(settings, path)
    assert t1 is not None and t2 is t1
    direct = asyncio.create_task(
        openrouter_catalogue.refresh_openrouter_live(settings, path)
    )
    await asyncio.sleep(0)
    gate.set()
    outcomes = await asyncio.gather(t1, direct)
    assert all(out.status == "fetched" for out in outcomes)
    assert calls == 1

    openrouter_catalogue.reset_openrouter_live_refresh_state()
    fail_calls = 0

    async def broken_fetch(url: str, *, proxy: str | None, timeout: float) -> Any:
        nonlocal fail_calls
        fail_calls += 1
        raise OSError("network down")

    monkeypatch.setattr(openrouter_catalogue, "fetch_openrouter_live", broken_fetch)
    first = await openrouter_catalogue.refresh_openrouter_live(settings, path)
    assert first.status == "failed"
    assert fail_calls == 1
    assert openrouter_catalogue.schedule_openrouter_live_refresh(settings, path) is None
    second = await openrouter_catalogue.refresh_openrouter_live(settings, path)
    assert second.status == "failed" and second.detail == "backoff"
    assert fail_calls == 1
    openrouter_catalogue.reset_openrouter_live_refresh_state()


@pytest.mark.asyncio
async def test_d4_rotating_and_proxy_fallback_without_mutating_health() -> None:
    req = httpx.Request("GET", "https://api.example/v1/models")
    auth_err = httpx.HTTPStatusError(
        "401", request=req, response=httpx.Response(401, request=req)
    )
    bad_leaf, bad_mock = _stub_leaf(error=auth_err)
    good_leaf, good_mock = _stub_leaf(
        infos=frozenset({ProviderModelInfo("fallback-model")})
    )
    rot_state = CredentialRotationState(
        2,
        policy="round_robin",
        rate_limit_seconds=60.0,
        lockout_tiers=(60.0,),
    )
    rotating = RotatingProvider(
        ProviderConfig(api_key="k1", base_url="https://api.example/v1"),
        [bad_leaf, good_leaf],
        rot_state,
        provider_id="example",
    )

    infos = await list_model_infos_with_fallback(rotating)
    assert {info.model_id for info in infos} == {"fallback-model"}
    assert bad_mock.await_count == 1
    assert good_mock.await_count == 1
    # RotationEngine state stays completely untouched.
    assert rot_state.selectable_indexes() == (0, 1)

    leg0, leg0_mock = _stub_leaf(error=httpx.ConnectError("proxy dead"))
    leg1, leg1_mock = _stub_leaf(
        infos=frozenset({ProviderModelInfo("proxy-leg-1-model")})
    )
    proxy_state = ProxyRotationState(
        2,
        policy="round_robin",
        labels=("p0", "p1"),
        provider_id="example",
    )
    proxy_rot = ProxyRotatingProvider(
        ProviderConfig(api_key="k1", base_url="https://api.example/v1"),
        [leg0, leg1],
        proxy_state,
        labels=("p0", "p1"),
        plan=ProxyChainPlan(policy="round_robin"),
        provider_id="example",
    )
    proxy_infos = await list_model_infos_with_fallback(proxy_rot)
    assert {info.model_id for info in proxy_infos} == {"proxy-leg-1-model"}
    assert leg0_mock.await_count == 1
    assert leg1_mock.await_count == 1
    assert proxy_state.selectable_indexes("") == (0, 1)


@pytest.mark.asyncio
async def test_d5_antigravity_list_model_infos_propagates_failure_and_keeps_quota() -> (
    None
):
    OBSERVER.reset()
    provider_err = AntigravityOAuthProvider(
        ProviderConfig(api_key="", base_url="https://cloudcode-pa.googleapis.com"),
        rate_limiter=ProviderRateLimiter(rate_limit=0, rate_window=60),
    )
    with pytest.raises(AntigravityUnavailableError):
        await provider_err.list_model_infos()

    transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            json={
                "models": {
                    "gemini-3.8-flash": {
                        "maxOutputTokens": 65536,
                        "quotaInfo": {
                            "remainingFraction": 0.75,
                            "resetTime": "2026-12-01T12:00:00Z",
                        },
                    }
                }
            },
        )
    )
    provider_ok = AntigravityOAuthProvider(
        ProviderConfig(
            api_key="ag-token",
            base_url="https://cloudcode-pa.googleapis.com",
        ),
        rate_limiter=ProviderRateLimiter(rate_limit=0, rate_window=60),
        account_id="ag-acct-1",
    )
    provider_ok._client = httpx.AsyncClient(transport=transport)
    infos = await provider_ok.list_model_infos()
    assert {info.model_id for info in infos} == {"gemini-3.8-flash"}
    snap = OBSERVER.passive_quota_for("antigravity_oauth", "ag-acct-1")
    assert snap is not None
    assert snap.models[0]["remaining_fraction"] == 0.75
    await provider_ok.cleanup()
    await provider_err.cleanup()
    OBSERVER.reset()


def test_d7_wsl_distributions_ttl_cache_expires(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    claude_discovery.clear_wsl_distributions_cache()
    monkeypatch.setattr(claude_discovery.sys, "platform", "win32")
    clock = {"now": 100.0}
    monkeypatch.setattr(claude_discovery.time, "monotonic", lambda: clock["now"])
    calls = 0

    def fake_probe() -> tuple[str, ...]:
        nonlocal calls
        calls += 1
        return (f"Ubuntu-{calls}",)

    monkeypatch.setattr(claude_discovery, "_probe_wsl_distributions", fake_probe)

    assert claude_discovery.wsl_distributions() == ("Ubuntu-1",)
    assert claude_discovery.wsl_distributions() == ("Ubuntu-1",)
    assert calls == 1

    clock["now"] += claude_discovery.WSL_DISTRIBUTIONS_CACHE_TTL_SECONDS + 1.0
    assert claude_discovery.wsl_distributions() == ("Ubuntu-2",)
    assert calls == 2
    claude_discovery.clear_wsl_distributions_cache()


def test_d9_models_dev_refresh_invalidates_api_hosts_and_fires_callbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dev.reset_models_dev_payload_cache()
    path = tmp_path / "models-dev.json"
    seen: list[Path] = []
    unregister = models_dev.register_on_refresh(seen.append)
    try:
        models_dev.write_models_dev_cache(
            {"one": {"api": "https://one.example/v1", "models": {}}},
            path=path,
        )
        assert "one.example" in models_dev.models_dev_api_hosts(path)

        async def _refresh(etag: str | None = None) -> models_dev.ModelsDevFetch:
            return models_dev.ModelsDevFetch(
                index={"two": {"api": "https://two.example/v1", "models": {}}},
                etag='"v2"',
            )

        monkeypatch.setattr(models_dev, "fetch_models_dev_index", _refresh)
        import asyncio as _asyncio

        assert _asyncio.run(models_dev.refresh_models_dev_cache(path)) is True
        hosts = models_dev.models_dev_api_hosts(path)
        assert "two.example" in hosts
        assert seen == [path]
    finally:
        unregister()
        models_dev.reset_models_dev_payload_cache()


def test_d2_live_connected_provider_ids_reads_oauth_stores(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path / ".mcc"))
    assert live_connected_provider_ids() == ()

    from my_claude_code.providers.chatgpt_oauth.credentials import (
        ChatGPTAccountRecord,
        save_chatgpt_accounts,
    )

    save_chatgpt_accounts(
        [
            ChatGPTAccountRecord(
                id="acct-1",
                ordinal=1,
                origin="mcc",
                tokens={"access_token": "tok"},
            )
        ]
    )
    assert "chatgpt_oauth" in live_connected_provider_ids()
