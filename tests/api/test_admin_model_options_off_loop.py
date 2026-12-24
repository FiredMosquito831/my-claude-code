"""The model-picker options are built on a worker, byte-identical (F-SW-7).

``GET /admin/api/models`` (and the refresh route after its refresh) ran
``_model_options`` inline on the event loop: the kind ladder resolved for
every configured, discovered and media-rail ref. It now runs in ``to_thread``;
the dict, its encoding and the route's headers are exactly what they were.
"""

import asyncio
import time
from typing import Any

import httpx
import pytest
from fastapi.responses import JSONResponse
from fastapi.routing import serialize_response
from fastapi.testclient import TestClient

from my_claude_code.api import admin_routes
from my_claude_code.application.model_metadata import (
    ProviderModelInfo,
    ProviderModelRefreshResult,
)
from my_claude_code.config.model_overrides import reset_model_overrides_cache
from my_claude_code.config.settings import Settings
from tests.api.support import create_test_app, provider_manager_for_app


async def _beat(gaps: list[float], stop: asyncio.Event, interval: float) -> None:
    """A heartbeat: how much later than ``interval`` each tick woke."""

    last = time.perf_counter()
    while not stop.is_set():
        await asyncio.sleep(interval)
        now = time.perf_counter()
        gaps.append((now - last - interval) * 1000.0)
        last = now


MODELS = "/admin/api/models"
REFRESH = "/admin/api/models/refresh"
ORIGIN = {"Origin": "http://127.0.0.1:8082"}


def _isolated_home(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    reset_model_overrides_cache()


def _app():
    settings = Settings()
    settings.model = "open_router/routed"
    settings.open_router_api_key = "open-router-key"
    app = create_test_app(settings)
    provider_manager_for_app(app).cache_model_infos(
        "open_router",
        {
            ProviderModelInfo("routed", max_output_tokens=16384),
            ProviderModelInfo("extra", context_length=128000),
        },
    )
    return app


def _local_client(app) -> TestClient:
    return TestClient(app, client=("127.0.0.1", 50000))


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


async def _fastapi_default_bytes(payload: Any) -> bytes:
    encoded = await serialize_response(response_content=payload)
    return bytes(JSONResponse(content=encoded).body)


def test_the_models_outside_route_is_the_same_worker_built_dict(monkeypatch, tmp_path):
    _isolated_home(monkeypatch, tmp_path)
    app = _app()
    services = app.state.services
    calls: list[bool] = []
    real = admin_routes._model_options

    def spy(services_arg, **kwargs):
        calls.append(_on_event_loop())
        return real(services_arg, **kwargs)

    monkeypatch.setattr(admin_routes, "_model_options", spy)
    expected_payload = real(services)
    expected_bytes = asyncio.run(_fastapi_default_bytes(expected_payload))

    response = _local_client(app).get(MODELS)

    assert response.status_code == 200
    assert calls == [False]
    assert response.content == expected_bytes
    assert response.json() == expected_payload
    assert response.json()["models"] == ["open_router/extra", "open_router/routed"]
    assert response.headers["content-type"] == "application/json"
    assert response.headers["cache-control"] == "no-store"


def test_the_refresh_route_builds_its_answer_on_a_worker(monkeypatch, tmp_path):
    _isolated_home(monkeypatch, tmp_path)
    app = _app()
    services = app.state.services
    refresh_result = ProviderModelRefreshResult(
        refreshed_provider_ids=("open_router",), failed_provider_ids=("groq",)
    )

    async def fake_refresh():
        return refresh_result

    calls: list[tuple[bool, Any]] = []
    real = admin_routes._model_options

    def spy(services_arg, *, refresh_result=None):
        calls.append((_on_event_loop(), refresh_result))
        return real(services_arg, refresh_result=refresh_result)

    monkeypatch.setattr(services.admin, "refresh_models", fake_refresh)
    monkeypatch.setattr(admin_routes, "_model_options", spy)

    response = _local_client(app).post(REFRESH, headers=ORIGIN)

    assert response.status_code == 200
    assert len(calls) == 1
    on_loop, passed_result = calls[0]
    assert on_loop is False
    assert passed_result is refresh_result
    body = response.json()
    assert body["failed_providers"] == ["groq"]
    assert body["models"] == ["open_router/extra", "open_router/routed"]


@pytest.mark.asyncio
async def test_a_slow_model_options_build_does_not_hold_the_event_loop(
    monkeypatch, tmp_path
):
    _isolated_home(monkeypatch, tmp_path)
    app = _app()
    real = admin_routes._model_options
    mark = {"slow": False}

    def maybe_slow(services_arg, **kwargs):
        if mark["slow"]:
            time.sleep(0.4)
        return real(services_arg, **kwargs)

    monkeypatch.setattr(admin_routes, "_model_options", maybe_slow)
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:8082"
    ) as client:
        # Warm the one-off first-request setup, then make the build slow. Best
        # of three attempts: a shared CI runner can deschedule the loop thread
        # for a burst, while an on-loop build stalls every attempt for 0.4 s.
        assert (await client.get(MODELS)).status_code == 200
        mark["slow"] = True
        interval = 0.01
        best_gap = float("inf")
        for _ in range(3):
            gaps: list[float] = []
            stop = asyncio.Event()

            heartbeat = asyncio.create_task(_beat(gaps, stop, interval))
            await asyncio.sleep(0.05)
            response = await client.get(MODELS)
            await asyncio.sleep(0.03)
            stop.set()
            await heartbeat
            best_gap = min(best_gap, max(gaps))

    assert response.status_code == 200
    assert response.json()["models"] == ["open_router/extra", "open_router/routed"]
    assert best_gap < 250.0, f"loop stalled {best_gap:.1f} ms building model options"
