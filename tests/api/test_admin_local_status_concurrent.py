"""Local provider status: concurrent probes on one client, config read off-loop.

F-SW-2: ``GET /admin/api/providers/local-status`` used to read the config
synchronously on the event loop and then await the three probes one after
another, each with a fresh ``httpx.AsyncClient(timeout=1.5)``. On Windows a
refused loopback connection takes ~1.2 s, so the route took ~3.85-3.9 s. It now
reads the config on a worker, enters ONE client per request with the same
1.5 s timeout, and runs the three probes concurrently, answering in the same
order with the same field shapes.
"""

import asyncio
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


LOCAL_STATUS = "/admin/api/providers/local-status"


def _isolated_home(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    reset_model_overrides_cache()


def _app():
    return create_test_app(
        Settings.model_validate(
            {"MODEL": "open_router/routed", "OPEN_ROUTER_API_KEY": "k"}
        )
    )


def _local_client(app) -> TestClient:
    return TestClient(app, client=("127.0.0.1", 50000))


def _config_response(base: dict[str, str]) -> dict:
    return {
        "fields": [{"key": key, "value": value} for key, value in base.items()],
    }


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


CONFIGURED = {
    "LM_STUDIO_BASE_URL": "http://127.0.0.1:1234",
    "LLAMACPP_BASE_URL": " http://127.0.0.1:8080/ ",
    "OLLAMA_BASE_URL": "http://127.0.0.1:11434",
}


class _Recorder:
    """A fake AsyncClient factory: one instance per ``async with``, and the
    three gets must OVERLAP -- each waits until all expected probes started."""

    def __init__(self, expected_concurrent: int, handler) -> None:
        self.expected_concurrent = expected_concurrent
        self.handler = handler
        self.instances: list[_RecorderClient] = []

    def __call__(self, *args, **kwargs):
        client = _RecorderClient(self, args, kwargs)
        self.instances.append(client)
        return client


class _RecorderClient:
    def __init__(self, recorder: _Recorder, args, kwargs) -> None:
        self.recorder = recorder
        self.args = args
        self.kwargs = kwargs
        self.entries = 0
        self.exits = 0
        self.urls: list[str] = []
        self._all_started = asyncio.Event()

    async def __aenter__(self):
        self.entries += 1
        return self

    async def __aexit__(self, *_exc):
        self.exits += 1
        return None

    async def get(self, url: str):
        self.urls.append(url)
        if self.entries != 1:
            raise AssertionError("the client must be entered before any probe")
        started = len(self.urls)
        if started >= self.recorder.expected_concurrent:
            self._all_started.set()
        else:
            try:
                await asyncio.wait_for(self._all_started.wait(), timeout=1.0)
            except TimeoutError:
                raise httpx.ConnectTimeout(
                    "probes were sequential: no other probe ever started"
                ) from None
        return self.recorder.handler(url)


def _install(monkeypatch, recorder: _Recorder) -> None:
    monkeypatch.setattr(admin_routes.httpx, "AsyncClient", recorder)


class _QuickClient(_RecorderClient):
    async def get(self, url: str):
        return httpx.Response(200, json={"data": []})


def test_the_three_probes_run_concurrently_on_one_client(monkeypatch, tmp_path):
    _isolated_home(monkeypatch, tmp_path)
    monkeypatch.setattr(
        admin_routes, "load_config_response", lambda: _config_response(CONFIGURED)
    )
    recorder = _Recorder(3, lambda url: httpx.Response(200, json={"data": []}))
    _install(monkeypatch, recorder)

    response = _local_client(_app()).get(LOCAL_STATUS)

    assert response.status_code == 200
    providers = response.json()["providers"]
    assert [entry["provider_id"] for entry in providers] == [
        "lmstudio",
        "llamacpp",
        "ollama",
    ]
    assert [entry["status"] for entry in providers] == ["reachable"] * 3
    # One client per request, entered once, carrying the unchanged 1.5 s
    # timeout and nothing else that would change how a probe is made.
    assert len(recorder.instances) == 1
    client = recorder.instances[0]
    assert client.args == ()
    assert client.kwargs == {"timeout": 1.5}
    assert client.entries == 1 and client.exits == 1
    assert client.urls == [
        "http://127.0.0.1:1234/models",
        "http://127.0.0.1:8080/models",
        "http://127.0.0.1:11434/api/tags",
    ]


def test_the_answer_is_the_same_shape_for_every_outcome(monkeypatch, tmp_path):
    _isolated_home(monkeypatch, tmp_path)
    base = {**CONFIGURED, "OLLAMA_BASE_URL": ""}
    monkeypatch.setattr(
        admin_routes, "load_config_response", lambda: _config_response(base)
    )

    def handler(url: str):
        if url.endswith(":1234/models"):
            return httpx.Response(204)
        if url.endswith(":8080/models"):
            return httpx.Response(503, json={"error": "busy"})
        raise httpx.ConnectError("refused")

    recorder = _Recorder(2, handler)
    _install(monkeypatch, recorder)

    body = _local_client(_app()).get(LOCAL_STATUS).json()

    assert body == {
        "providers": [
            {
                "provider_id": "lmstudio",
                "status": "reachable",
                "label": "Reachable",
                "base_url": "http://127.0.0.1:1234",
                "status_code": 204,
            },
            {
                "provider_id": "llamacpp",
                "status": "offline",
                "label": "Offline",
                "base_url": " http://127.0.0.1:8080/ ",
                "status_code": 503,
            },
            {
                "provider_id": "ollama",
                "status": "missing_url",
                "label": "Missing URL",
                "base_url": "",
            },
        ]
    }
    assert recorder.instances[0].urls == [
        "http://127.0.0.1:1234/models",
        "http://127.0.0.1:8080/models",
    ]


def test_a_probe_exception_keeps_its_error_type(monkeypatch, tmp_path):
    _isolated_home(monkeypatch, tmp_path)
    monkeypatch.setattr(
        admin_routes, "load_config_response", lambda: _config_response(CONFIGURED)
    )

    def handler(url: str):
        if ":11434" in url:
            raise httpx.ConnectError("refused")
        return httpx.Response(200, json={"data": []})

    _install(monkeypatch, _Recorder(3, handler))

    body = _local_client(_app()).get(LOCAL_STATUS).json()

    assert body["providers"][2] == {
        "provider_id": "ollama",
        "status": "offline",
        "label": "Offline",
        "base_url": "http://127.0.0.1:11434",
        "error_type": "ConnectError",
    }
    assert [entry["status"] for entry in body["providers"][:2]] == [
        "reachable",
        "reachable",
    ]


def test_the_config_is_read_on_a_worker_and_fresh_for_every_request(
    monkeypatch, tmp_path
):
    _isolated_home(monkeypatch, tmp_path)
    seen: list[bool] = []
    base = dict(CONFIGURED)

    def load():
        seen.append(_on_event_loop())
        return _config_response(base)

    monkeypatch.setattr(admin_routes, "load_config_response", load)
    recorder = _Recorder(3, lambda url: httpx.Response(200, json={"data": []}))
    _install(monkeypatch, recorder)
    client = _local_client(_app())

    assert client.get(LOCAL_STATUS).status_code == 200
    base["OLLAMA_BASE_URL"] = "http://127.0.0.1:22434"
    assert client.get(LOCAL_STATUS).status_code == 200

    assert seen == [False, False]
    assert recorder.instances[1].urls[2] == "http://127.0.0.1:22434/api/tags"


@pytest.mark.asyncio
async def test_a_slow_config_read_does_not_hold_the_event_loop(monkeypatch):
    def slow_config():
        time.sleep(0.4)
        return _config_response(CONFIGURED)

    monkeypatch.setattr(admin_routes, "load_config_response", slow_config)

    recorder = _Recorder(3, lambda url: httpx.Response(200, json={"data": []}))
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        admin_routes.httpx,
        "AsyncClient",
        lambda *a, **k: _QuickClient(recorder, a, k),
    )
    app = _app()
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
    async with real_async_client(
        transport=transport, base_url="http://127.0.0.1:8082"
    ) as client:
        # Warm the one-off first-request setup (path resolution, route imports)
        # that is not this test's subject; the measured requests still run the
        # 0.4 s config read on their worker. Best of three attempts: a shared
        # CI runner can deschedule the loop thread for a burst, while an
        # on-loop read stalls every attempt for its full 0.4 s.
        assert (await client.get(LOCAL_STATUS)).status_code == 200
        interval = 0.01
        best_gap = float("inf")
        for _ in range(3):
            gaps: list[float] = []
            stop = asyncio.Event()

            heartbeat = asyncio.create_task(_beat(gaps, stop, interval))
            await asyncio.sleep(0.05)
            response = await client.get(LOCAL_STATUS)
            await asyncio.sleep(0.03)
            stop.set()
            await heartbeat
            best_gap = min(best_gap, max(gaps))

    assert response.status_code == 200
    assert [entry["status"] for entry in response.json()["providers"]] == [
        "reachable"
    ] * 3
    assert best_gap < 250.0, f"loop stalled {best_gap:.1f} ms reading the config"
