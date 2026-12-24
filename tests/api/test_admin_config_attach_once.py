"""The config payload's provider readouts are attached once, on a worker (F-SW-4).

``GET /admin/api/config`` ran ``_attach_provider_status_endpoints`` twice: once
inside the worker payload builder without any context, and again on the event
loop with the cached model ids, observed surfaces and learned facts --
~10-60 ms warm on the loop (endpoint summaries 6.3-45 ms over the configured
providers, the cache-affinity policy ~4.5 ms), plus its loop-side input reads.
Now the payload builder attaches nothing for the route, which attaches the
full-context readouts exactly once, on a worker, with the same contents.
"""

import asyncio
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from my_claude_code.api import admin_routes
from my_claude_code.config.model_overrides import reset_model_overrides_cache
from my_claude_code.config.settings import Settings
from tests.api.support import create_test_app


async def _beat(gaps: list[float], stop: asyncio.Event, interval: float) -> None:
    """A heartbeat: how much later than ``interval`` each tick woke."""

    last = time.perf_counter()
    while not stop.is_set():
        await asyncio.sleep(interval)
        now = time.perf_counter()
        gaps.append((now - last - interval) * 1000.0)
        last = now


CONFIG = "/admin/api/config"


def _isolated_home(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    reset_model_overrides_cache()


def _settings() -> Settings:
    return Settings.model_validate(
        {
            "MODEL": "open_router/routed",
            "OPEN_ROUTER_API_KEY": "open-router-key",
            "COMMANDCODE_API_KEY": "cc-" + "1" * 24,
        }
    )


def _app():
    return create_test_app(_settings())


def _local_client(app) -> TestClient:
    return TestClient(app, client=("127.0.0.1", 50000))


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def test_the_readouts_are_attached_once_on_a_worker(monkeypatch, tmp_path):
    _isolated_home(monkeypatch, tmp_path)
    app = _app()
    services = app.state.services
    attach_calls: list[dict] = []
    cached_calls: list[bool] = []
    learned_calls: list[bool] = []
    real_attach = admin_routes._attach_provider_status_endpoints
    real_cached = services.admin.cached_model_ids
    real_learned = services.admin.learned_facts_by_model

    def spy_attach(payload, **kwargs):
        attach_calls.append(
            {
                "on_loop": _on_event_loop(),
                "thread": threading.get_ident(),
                "cached": kwargs.get("cached_models"),
                "observed": kwargs.get("observed_by_provider"),
                "learned": kwargs.get("learned"),
                "unlabeled": kwargs.get("unlabeled_by_provider"),
            }
        )
        return real_attach(payload, **kwargs)

    def spy_cached():
        cached_calls.append(_on_event_loop())
        return real_cached()

    def spy_learned():
        learned_calls.append(_on_event_loop())
        return real_learned()

    monkeypatch.setattr(admin_routes, "_attach_provider_status_endpoints", spy_attach)
    monkeypatch.setattr(services.admin, "cached_model_ids", spy_cached)
    monkeypatch.setattr(services.admin, "learned_facts_by_model", spy_learned)
    recent = services.admin.recent_wire_surfaces()

    response = _local_client(app).get(CONFIG)

    assert response.status_code == 200
    assert len(attach_calls) == 1, "the readouts must be attached exactly once"
    call = attach_calls[0]
    assert call["on_loop"] is False
    assert call["cached"] == real_cached()
    assert call["observed"] == recent.get("by_provider")
    assert call["learned"] == real_learned()
    assert call["unlabeled"] == recent.get("unlabeled_by_provider")
    assert cached_calls == [False]
    assert learned_calls == [False]


def test_the_config_payload_is_the_unattached_builder_plus_one_attach(
    monkeypatch, tmp_path
):
    _isolated_home(monkeypatch, tmp_path)
    app = _app()
    services = app.state.services
    fixed_status = {"providers": {}, "config_changed_at": None}
    monkeypatch.setattr(admin_routes, "_route_status", lambda *a, **k: _fixed())

    response = _local_client(app).get(CONFIG)

    assert response.status_code == 200
    served = response.json()
    expected = admin_routes._config_response_unattached()
    recent = services.admin.recent_wire_surfaces()
    admin_routes._attach_provider_status_endpoints(
        expected,
        cached_models=services.admin.cached_model_ids(),
        observed_by_provider=recent.get("by_provider"),
        learned=services.admin.learned_facts_by_model(),
        unlabeled_by_provider=recent.get("unlabeled_by_provider"),
    )
    expected["route_status"] = fixed_status
    assert served == expected
    statuses = served["provider_status"]
    assert statuses
    assert all("endpoint_summary" in entry for entry in statuses)
    assert all("cache_affinity_policy" in entry for entry in statuses)


async def _fixed():
    return {"providers": {}, "config_changed_at": None}


def test_the_cold_config_response_still_carries_the_basic_readouts(
    monkeypatch, tmp_path
):
    """Callers with no live services keep the payload they always had."""

    _isolated_home(monkeypatch, tmp_path)
    payload = admin_routes._config_response()
    expected = admin_routes._config_response_unattached()
    admin_routes._attach_provider_status_endpoints(expected)
    assert payload == expected
    by_id = {entry["provider_id"]: entry for entry in payload["provider_status"]}
    assert by_id
    assert all("endpoint_summary" in entry for entry in by_id.values())
    assert all("cache_affinity_policy" in entry for entry in by_id.values())


@pytest.mark.asyncio
async def test_a_slow_attach_does_not_hold_the_event_loop(monkeypatch, tmp_path):
    _isolated_home(monkeypatch, tmp_path)
    real_attach = admin_routes._attach_provider_status_endpoints
    seen: list[bool] = []

    def slow_attach(payload, **kwargs):
        seen.append(_on_event_loop())
        time.sleep(0.4)
        return real_attach(payload, **kwargs)

    monkeypatch.setattr(admin_routes, "_attach_provider_status_endpoints", slow_attach)
    app = _app()
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:8082"
    ) as client:
        # Warm the one-off first-request setup, then measure best of three
        # attempts: a shared CI runner can deschedule the loop thread for a
        # burst, while an on-loop attach stalls every attempt for 0.4 s.
        assert (await client.get(CONFIG)).status_code == 200
        interval = 0.01
        best_gap = float("inf")
        for _ in range(3):
            gaps: list[float] = []
            stop = asyncio.Event()

            heartbeat = asyncio.create_task(_beat(gaps, stop, interval))
            await asyncio.sleep(0.05)
            response = await client.get(CONFIG)
            await asyncio.sleep(0.03)
            stop.set()
            await heartbeat
            best_gap = min(best_gap, max(gaps))

    assert response.status_code == 200
    assert seen == [False] * 4
    assert best_gap < 250.0, f"loop stalled {best_gap:.1f} ms in the attach"


def test_an_attach_failure_still_answers_500_without_caching(monkeypatch, tmp_path):
    _isolated_home(monkeypatch, tmp_path)

    def explode(*_args, **_kwargs):
        raise RuntimeError("attach failed")

    monkeypatch.setattr(admin_routes, "_attach_provider_status_endpoints", explode)
    client = TestClient(
        _app(), client=("127.0.0.1", 50000), raise_server_exceptions=False
    )

    response = client.get(CONFIG)

    assert response.status_code == 500
    assert response.headers["cache-control"] == "no-store"
