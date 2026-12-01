"""API & runtime integration tests for D2, D3, D8, and D9."""

import json
import time
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from my_claude_code.application.model_metadata import (
    ProviderDiscoveryFailure,
    ProviderModelInfo,
    ProviderModelRefreshResult,
)
from my_claude_code.config.settings import Settings
from my_claude_code.core.usage.reading import READINGS, Reading, ReadRecord
from my_claude_code.core.usage_capture import OBSERVER
from my_claude_code.providers.anthropic_oauth.credentials import OAuthTokens
from my_claude_code.providers.chatgpt_oauth.credentials import ChatGPTOAuthCredentials
from my_claude_code.runtime.bootstrap import build_asgi_app
from tests.api.support import (
    ModelListingProviderDouble,
    create_custom_provider_app,
    create_test_app,
    provider_manager_for_app,
)

_LOCAL = {"host": "127.0.0.1"}


def _client(app) -> TestClient:
    return TestClient(app, client=("127.0.0.1", 50000))


def test_d2_bootstrap_wires_live_connected_provider_ids(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path / ".mcc"))
    monkeypatch.setenv("LOG_FILE", str(tmp_path / "server.log"))
    asgi = build_asgi_app(Settings())
    manager = asgi.runtime.provider_manager
    assert manager._connected_provider_ids() == ()

    auth_dir = tmp_path / ".mcc" / "auth"
    auth_dir.mkdir(parents=True, exist_ok=True)
    (auth_dir / "chatgpt-oauth.json").write_text(
        json.dumps(
            {
                "version": 1,
                "accounts": [
                    {
                        "id": "acct-1",
                        "ordinal": 1,
                        "origin": "mcc",
                        "tokens": {"access_token": "tok"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert "chatgpt_oauth" in manager._connected_provider_ids()


def test_d3_oauth_lifecycle_invalidates_usage_and_syncs_discovery(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path / ".mcc"))
    READINGS.reset()
    OBSERVER.reset()
    try:
        app = create_test_app(
            Settings.model_validate({"OPENROUTER_API_KEY": "sk-or-test"})
        )
        runtime = app.state.services.admin
        sync_mock = AsyncMock(return_value=ProviderModelRefreshResult())
        monkeypatch.setattr(runtime, "sync_connected_provider", sync_mock)

        # Seed stale reading + observer snapshot for chatgpt_oauth/acct-1.
        assert (
            READINGS.claim(
                "chatgpt_oauth", now=1000.0, interval=60.0, account_id="acct-1"
            )
            == ""
        )
        READINGS.finish(
            "chatgpt_oauth",
            Reading.at(1000.0, plan="plus"),
            ReadRecord(attempted_at=1000.0, status_code=200),
            account_id="acct-1",
        )
        OBSERVER.observe(
            {"x-codex-primary-used-percent": "10"},
            status_code=200,
            provider_id="chatgpt_oauth",
            now=1000.0,
            account_id="acct-1",
        )

        # Import Codex account -> invalidates READINGS/OBSERVER and syncs provider.
        from my_claude_code.api import admin_routes

        monkeypatch.setattr(
            admin_routes,
            "import_codex_cli_tokens",
            lambda: ChatGPTOAuthCredentials(
                access_token="tok",
                account_id="acct-1",
                refresh_token="rtok",
                source_name="codex",
            ),
        )
        resp = _client(app).post("/admin/api/chatgpt-oauth/import-codex")
        assert resp.status_code == 200
        assert READINGS.reading_for("chatgpt_oauth", "acct-1") is None
        assert OBSERVER.latest_for("chatgpt_oauth", "acct-1") is None
        sync_mock.assert_awaited_once_with(
            "chatgpt_oauth", connected=True, refresh=True
        )

        # Rename must invalidate usage state WITHOUT rebuilding/syncing provider.
        sync_mock.reset_mock()
        assert (
            READINGS.claim(
                "chatgpt_oauth", now=1100.0, interval=60.0, account_id="acct-1"
            )
            == ""
        )
        READINGS.finish(
            "chatgpt_oauth",
            Reading.at(1100.0, plan="plus"),
            ReadRecord(attempted_at=1100.0, status_code=200),
            account_id="acct-1",
        )
        resp_rename = _client(app).put(
            "/admin/api/chatgpt-oauth/accounts/acct-1/name",
            json={"name": "Work"},
        )
        assert resp_rename.status_code == 200
        assert READINGS.reading_for("chatgpt_oauth", "acct-1") is None
        sync_mock.assert_not_awaited()

        # Anthropic complete -> invalidates anthropic_oauth usage and syncs.
        sync_mock.reset_mock()
        assert READINGS.claim("anthropic_oauth", now=1200.0, interval=60.0) == ""
        READINGS.finish(
            "anthropic_oauth",
            Reading.at(1200.0, plan="max"),
            ReadRecord(attempted_at=1200.0, status_code=200),
        )

        async def _fake_exchange(_code: str, _verifier: str, _state: str):
            return OAuthTokens(
                access_token="ant-tok",
                refresh_token="ant-rtok",
                expires_at=int(time.time()) + 3600,
                subscription_type="max",
            )

        monkeypatch.setattr(
            admin_routes, "exchange_anthropic_oauth_code", _fake_exchange
        )
        resp_ant = _client(app).post(
            "/admin/api/anthropic-oauth/complete",
            json={"pasted_code": "abc#state", "verifier": "ver"},
        )
        assert resp_ant.status_code == 200
        assert READINGS.reading_for("anthropic_oauth") is None
        sync_mock.assert_awaited_once_with(
            "anthropic_oauth", connected=True, refresh=True
        )
    finally:
        READINGS.reset()
        OBSERVER.reset()


def test_d8_models_status_endpoint_and_model_admin_surface_discovery_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path / ".mcc"))
    app = create_test_app(Settings.model_validate({"OPENROUTER_API_KEY": "sk-or-test"}))
    manager = provider_manager_for_app(app)
    manager.cache_model_infos("open_router", {ProviderModelInfo("acme/chat-1")})
    manager._record_discovery_results(
        ProviderModelRefreshResult(
            refreshed_provider_ids=("open_router",),
            failed_provider_ids=("groq",),
            failures=(
                ProviderDiscoveryFailure(
                    provider_id="groq",
                    error_type="ConnectError",
                    message="query failure: ConnectError",
                    status_code=None,
                ),
            ),
        )
    )

    resp = _client(app).get("/admin/api/models/status")
    assert resp.status_code == 200
    status = resp.json()["discovery_status"]
    assert status["failed_providers"] == ["groq"]
    assert status["providers"]["open_router"]["state"] == "ok"
    assert status["providers"]["open_router"]["model_count"] == 1
    assert status["providers"]["groq"]["state"] == "failed"
    assert status["providers"]["groq"]["error_type"] == "ConnectError"
    assert set(status["catalogues"]) == {"models_dev", "litellm", "openrouter"}

    # GET /admin/api/models keeps exact backwards-compatible shape.
    models_resp = _client(app).get("/admin/api/models")
    assert models_resp.status_code == 200
    assert set(models_resp.json()) == {
        "models",
        "failed_providers",
        "blind_models",
        "kinds",
        "kind_labels",
    }

    # GET /admin/api/model-admin carries enriched catalogue_refresh for the UI.
    page_resp = _client(app).get("/admin/api/model-admin")
    assert page_resp.status_code == 200
    assert page_resp.json()["catalogue_refresh"]["failed_providers"] == ["groq"]


def test_d9_custom_provider_crud_invalidates_usage_caches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    READINGS.reset()
    OBSERVER.reset()
    try:
        upstream = ModelListingProviderDouble(["m1"])
        app, _registry = create_custom_provider_app(
            monkeypatch, tmp_path, {"custom_acme": upstream}
        )
        client = _client(app)
        created = client.post(
            "/admin/api/custom-providers",
            json={
                "display_name": "Acme",
                "base_url": "https://api.acme.example/v1",
                "api_key": "sk-acme-1",
            },
        )
        assert created.status_code == 200
        pid = created.json()["provider_id"]

        assert READINGS.claim(pid, now=1000.0, interval=60.0) == ""
        READINGS.finish(
            pid,
            Reading.at(1000.0, plan="pro"),
            ReadRecord(attempted_at=1000.0, status_code=200),
        )
        OBSERVER.observe(
            {"x-ratelimit-remaining-requests": "50"},
            status_code=200,
            provider_id=pid,
            now=1000.0,
        )

        # Updating base_url invalidates stale usage readings and observer snapshots.
        updated = client.patch(
            f"/admin/api/custom-providers/{pid}",
            json={"base_url": "https://api2.acme.example/v1"},
        )
        assert updated.status_code == 200
        assert READINGS.reading_for(pid) is None
        assert OBSERVER.latest_for(pid) is None

        # Seed again and delete provider -> also invalidates.
        assert READINGS.claim(pid, now=1100.0, interval=60.0) == ""
        READINGS.finish(
            pid,
            Reading.at(1100.0, plan="pro"),
            ReadRecord(attempted_at=1100.0, status_code=200),
        )
        deleted = client.delete(f"/admin/api/custom-providers/{pid}")
        assert deleted.status_code == 200
        assert READINGS.reading_for(pid) is None
    finally:
        READINGS.reset()
        OBSERVER.reset()
