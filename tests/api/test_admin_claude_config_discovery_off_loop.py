"""Claude settings discovery runs off the event loop (F-SW-3).

``GET /admin/api/claude-config/document`` called ``discover_settings_files()``
inline on the loop. On Windows that can shell out to ``wsl.exe --list --quiet``
(timeout 5 s, 30 s TTL, under a cache lock) and then probe UNC paths for every
WSL distribution; on a native host it walks home directories. The same
function, with the same complete result and order, now runs in ``to_thread``.
"""

import asyncio
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from my_claude_code.api import admin_claude_config_routes
from my_claude_code.config import claude_discovery
from my_claude_code.config.claude_discovery import DiscoveredSettings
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


DOCUMENT = "/admin/api/claude-config/document"


@pytest.fixture(autouse=True)
def _no_real_wsl(monkeypatch):
    """Never shell out to ``wsl.exe`` for a discovery question."""

    monkeypatch.setattr(claude_discovery, "wsl_distributions", lambda: ())


def _isolated_home(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    reset_model_overrides_cache()


def _app():
    return create_test_app(
        Settings.model_validate(
            {"MODEL": "open_router/routed", "OPEN_ROUTER_API_KEY": "k"}
        )
    )


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def test_discovery_runs_on_a_worker_and_returns_its_paths(monkeypatch, tmp_path):
    _isolated_home(monkeypatch, tmp_path)
    seen: list[bool] = []
    entries = [
        DiscoveredSettings(path=str(tmp_path / "a.json"), origin="windows", detail="x"),
        DiscoveredSettings(
            path=str(tmp_path / "b.json"), origin="wsl", detail="Ubuntu"
        ),
    ]

    def spy():
        seen.append(_on_event_loop())
        return entries

    monkeypatch.setattr(admin_claude_config_routes, "discover_settings_files", spy)

    response = TestClient(_app(), client=("127.0.0.1", 50000)).get(DOCUMENT)

    assert response.status_code == 200
    assert seen == [False], "discovery ran on the event loop"
    assert response.json()["candidates"] == [entry.path for entry in entries]


def test_the_candidates_are_exactly_the_complete_discovery(monkeypatch, tmp_path):
    _isolated_home(monkeypatch, tmp_path)
    native = tmp_path / ".claude" / "settings.json"
    native.parent.mkdir(parents=True)
    native.write_text('{"model": "claude-opus-5"}', encoding="utf-8")
    relocated = tmp_path / "relocated"
    relocated.mkdir()
    (relocated / "settings.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(relocated))
    wsl_entry = DiscoveredSettings(
        path=r"\\wsl.localhost\UbuntuWP5\home\me\.claude\settings.json",
        origin="wsl",
        detail="UbuntuWP5",
    )
    monkeypatch.setattr(
        claude_discovery,
        "_wsl_settings_from_windows",
        lambda: [] if claude_discovery.native_origin() != "windows" else [wsl_entry],
    )
    real_exists = claude_discovery._exists
    # Never touch a real UNC path: only the fabricated entry is "present".
    monkeypatch.setattr(
        claude_discovery,
        "_exists",
        lambda path: path == Path(wsl_entry.path) or real_exists(path),
    )

    expected = [entry.path for entry in claude_discovery.discover_settings_files()]
    response = TestClient(_app(), client=("127.0.0.1", 50000)).get(DOCUMENT)

    assert response.status_code == 200
    body = response.json()
    assert body["candidates"] == expected
    assert str(native) in expected
    assert str(relocated / "settings.json") in expected
    if claude_discovery.native_origin() == "windows":
        assert wsl_entry.path in expected
    assert body["default_path"] == str(claude_discovery.claude_settings_path())
    assert body["is_default"] is True


def test_an_explicit_path_keeps_the_same_candidates_and_fields(monkeypatch, tmp_path):
    _isolated_home(monkeypatch, tmp_path)
    project = tmp_path / "project" / ".claude" / "settings.json"
    project.parent.mkdir(parents=True)
    project.write_text('{"env": {"DEBUG": "1"}}', encoding="utf-8")

    response = TestClient(_app(), client=("127.0.0.1", 50000)).get(
        DOCUMENT, params={"path": str(project)}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["path"] == str(project)
    assert body["exists"] is True
    assert body["is_default"] is False
    assert body["values"] == {"env.DEBUG": "1"}
    assert body["candidates"] == [
        entry.path for entry in claude_discovery.discover_settings_files()
    ]


@pytest.mark.asyncio
async def test_a_slow_discovery_does_not_hold_the_event_loop(monkeypatch):
    def slow_discovery():
        time.sleep(0.4)
        return []

    monkeypatch.setattr(
        admin_claude_config_routes, "discover_settings_files", lambda: []
    )
    app = _app()
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:8082"
    ) as client:
        # Warm the first-request setup (path resolution, route imports) that is
        # not this test's subject, then switch discovery to a slow worker.
        # Best of three attempts: a shared CI runner can deschedule the loop
        # thread for a burst, while an on-loop discovery stalls every attempt
        # for its full 0.4 s.
        assert (await client.get(DOCUMENT)).status_code == 200
        monkeypatch.setattr(
            admin_claude_config_routes, "discover_settings_files", slow_discovery
        )
        interval = 0.01
        best_gap = float("inf")
        for _ in range(3):
            gaps: list[float] = []
            stop = asyncio.Event()

            heartbeat = asyncio.create_task(_beat(gaps, stop, interval))
            await asyncio.sleep(0.05)
            response = await client.get(DOCUMENT)
            await asyncio.sleep(0.03)
            stop.set()
            await heartbeat
            best_gap = min(best_gap, max(gaps))

    assert response.status_code == 200
    assert response.json()["candidates"] == []
    assert best_gap < 250.0, f"loop stalled {best_gap:.1f} ms in discovery"
