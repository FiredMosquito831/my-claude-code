"""R23: Refresh models drops the observed-served-models memo before the listing.

The memo (``core.request_log.observed_served_models``) is shared by background
listings for 60 s. An explicit Refresh models must not be answered from an
entry a background listing built before it, so the route resets the memo
first, before ``refresh_models`` starts the provider listing.
"""

from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from my_claude_code.api import admin_routes
from my_claude_code.application.model_metadata import ProviderModelRefreshResult
from my_claude_code.config.settings import Settings
from tests.api.support import create_test_app


def _local_client(app) -> TestClient:
    return TestClient(app, client=("127.0.0.1", 50000))


def test_the_refresh_route_resets_the_observed_models_memo_before_listing(
    monkeypatch,
) -> None:
    settings = Settings()
    settings.model = "deepseek/deepseek-chat"
    settings.deepseek_api_key = "deepseek-key"
    app = create_test_app(settings)
    runtime = app.state.services.admin
    calls: list[str] = []

    def spy_reset() -> None:
        calls.append("reset")

    async def refresh_models() -> ProviderModelRefreshResult:
        calls.append("refresh")
        return ProviderModelRefreshResult(refreshed_provider_ids=("deepseek",))

    monkeypatch.setattr(admin_routes, "reset_observed_served_models_cache", spy_reset)
    runtime.refresh_models = AsyncMock(side_effect=refresh_models)

    response = _local_client(app).post("/admin/api/models/refresh")

    assert response.status_code == 200
    assert calls == ["reset", "refresh"]
    runtime.refresh_models.assert_awaited_once_with()
