"""The version route answers from cache/static first and refreshes in background (F-SW-5).

``GET /admin/api/version`` used to await ``get_release_status()``: the first
call of a process (and every 6 h) waited on a GitHub fetch (2.37 s in the
dead-proxy probe) while reading the running version, the desktop receipt and
settings synchronously on the event loop. Now it answers at once with the
running version and whatever the release cache holds, starts at most one
background refresh when the cache is empty or stale, and never reports an
unknown ``latest`` as the running version or as an update being due. The check
route still awaits a forced fetch; the updater/installer is untouched.
"""

import asyncio
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from my_claude_code.api import admin_routes
from my_claude_code.application import release_updates
from my_claude_code.application.release_updates import (
    _CACHE_TTL_SECONDS,
    get_release_status,
    get_release_status_cached,
    reset_cache_for_tests,
)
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


VERSION = "/admin/api/version"
CHECK = "/admin/api/version/check"
ORIGIN = {"Origin": "http://127.0.0.1:8082"}
EXPECTED_KEYS = {
    "current",
    "latest",
    "update_available",
    "release_url",
    "release_name",
    "release_notes",
    "published_at",
    "checked_at",
    "restart_required",
    "staged_install",
    "pending_upgrade",
    "error",
    "dashboard_reconnect_timeout_seconds",
    "shell_installed_tag",
    "shell_pinned_tag",
    "shell_update_available",
}


@pytest.fixture(autouse=True)
def _clean_cache():
    reset_cache_for_tests()
    yield
    reset_cache_for_tests()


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


def _client(app) -> TestClient:
    return TestClient(app, client=("127.0.0.1", 50000))


def _release(tag: str) -> dict:
    return {
        "tag_name": tag,
        "html_url": f"https://example.invalid/releases/{tag}",
        "name": f"{tag} - title",
        "published_at": "2026-12-01T00:00:00Z",
        "body": "notes",
        "assets": [{"name": "my_claude_code.whl"}],
    }


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def test_the_first_version_request_answers_before_the_feed_does(monkeypatch, tmp_path):
    _isolated_home(monkeypatch, tmp_path)
    monkeypatch.setattr(release_updates, "current_version", lambda: "8.96.7")
    started = threading.Event()
    release = threading.Event()
    calls = 0

    async def gated_fetch():
        nonlocal calls
        calls += 1
        started.set()
        # Holds the feed for 5 s unless the test releases it: a route that
        # awaited the fetch could only answer after this returned, and would
        # then carry the fetched release instead of an unknown latest.
        await asyncio.to_thread(release.wait, 5.0)
        return _release("v9.0.0"), None

    monkeypatch.setattr(release_updates, "_fetch_latest_release", gated_fetch)

    with _client(_app()) as client:
        response = client.get(VERSION)

        assert response.status_code == 200
        body = response.json()
        assert set(body) == EXPECTED_KEYS
        # The running version is reported; the latest is unknown, not a copy
        # of the running version and not an update.
        assert body["current"] == "8.96.7"
        assert body["latest"] is None
        assert body["update_available"] is False
        assert body["checked_at"] is None
        assert body["error"] is None

        # The background refresh did start (and is still waiting on the feed).
        assert started.wait(2.0)
        assert calls == 1
        release.set()

        deadline = time.time() + 5.0
        while time.time() < deadline:
            later = client.get(VERSION).json()
            if later["latest"] is not None:
                break
            time.sleep(0.02)
        assert later["latest"] == "9.0.0"
        assert later["update_available"] is True
        assert later["checked_at"] is not None
        assert later["error"] is None
        assert calls == 1, "the fresh cache must not fetch again"


def test_a_fresh_cache_is_served_without_any_fetch(monkeypatch, tmp_path):
    _isolated_home(monkeypatch, tmp_path)
    monkeypatch.setattr(release_updates, "current_version", lambda: "8.96.7")
    calls = 0

    async def fast_fetch():
        nonlocal calls
        calls += 1
        return _release("v9.0.0"), None

    monkeypatch.setattr(release_updates, "_fetch_latest_release", fast_fetch)

    with _client(_app()) as client:
        checked = client.post(CHECK, headers=ORIGIN)
        assert checked.status_code == 200
        assert checked.json()["latest"] == "9.0.0"
        assert calls == 1

        response = client.get(VERSION)

    assert response.status_code == 200
    body = response.json()
    assert body["latest"] == "9.0.0"
    assert body["update_available"] is True
    assert body["checked_at"] == checked.json()["checked_at"]
    assert calls == 1, "a fresh cache must not start another fetch"


def test_a_stale_cache_is_answered_first_then_refreshed(monkeypatch, tmp_path):
    _isolated_home(monkeypatch, tmp_path)
    monkeypatch.setattr(release_updates, "current_version", lambda: "8.96.7")
    calls = 0
    release = threading.Event()
    gated = False

    async def fetch():
        nonlocal calls
        calls += 1
        if gated:
            await asyncio.to_thread(release.wait, 5.0)
            return _release("v10.0.0"), None
        return _release("v9.0.0"), None

    monkeypatch.setattr(release_updates, "_fetch_latest_release", fetch)

    with _client(_app()) as client:
        assert client.post(CHECK, headers=ORIGIN).json()["latest"] == "9.0.0"
        old_checked = client.get(VERSION).json()["checked_at"]
        gated = True
        stale_checked = time.time() - _CACHE_TTL_SECONDS - 60
        release_updates._CACHE._checked_at = stale_checked

        stale = client.get(VERSION)

        assert stale.status_code == 200
        body = stale.json()
        assert body["latest"] == "9.0.0", "the stale answer is served first"
        assert body["checked_at"] == stale_checked
        assert body["checked_at"] < old_checked
        assert calls == 2, "a stale cache starts one background refresh"
        release.set()

        deadline = time.time() + 5.0
        while time.time() < deadline:
            fresh = client.get(VERSION).json()
            if fresh["latest"] == "10.0.0":
                break
            time.sleep(0.02)
        assert fresh["latest"] == "10.0.0"
        assert fresh["update_available"] is True
        assert fresh["checked_at"] is not None
        assert fresh["checked_at"] > old_checked
        assert calls == 2


def test_an_unknown_latest_is_never_reported_as_current(monkeypatch, tmp_path):
    _isolated_home(monkeypatch, tmp_path)
    monkeypatch.setattr(release_updates, "current_version", lambda: "8.96.7")

    async def failing_fetch():
        return None, "Could not reach the release feed (ConnectError)."

    monkeypatch.setattr(release_updates, "_fetch_latest_release", failing_fetch)

    with _client(_app()) as client:
        first = client.get(VERSION).json()
        deadline = time.time() + 5.0
        while time.time() < deadline:
            after = client.get(VERSION).json()
            if after["error"] is not None:
                break
            time.sleep(0.02)

    assert first["current"] == "8.96.7"
    assert first["latest"] is None
    assert first["update_available"] is False
    # After a failed refresh: the error is reported, latest stays unknown and
    # is never replaced by the running version or an update claim.
    assert after["latest"] is None
    assert after["latest"] != after["current"]
    assert after["update_available"] is False
    assert after["error"] == "Could not reach the release feed (ConnectError)."
    assert after["checked_at"] is not None


def test_the_check_route_still_awaits_a_forced_fetch(monkeypatch, tmp_path):
    _isolated_home(monkeypatch, tmp_path)
    monkeypatch.setattr(release_updates, "current_version", lambda: "8.96.7")
    versions = ["v9.0.0", "v9.1.0"]
    calls = 0

    async def fetch():
        nonlocal calls
        tag = versions[min(calls, len(versions) - 1)]
        calls += 1
        return _release(tag), None

    monkeypatch.setattr(release_updates, "_fetch_latest_release", fetch)

    with _client(_app()) as client:
        assert client.get(VERSION).status_code == 200
        deadline = time.time() + 5.0
        while time.time() < deadline and calls == 0:
            time.sleep(0.02)
        first = client.get(VERSION).json()
        assert first["latest"] == "9.0.0"

        checked = client.post(CHECK, headers=ORIGIN)

    assert checked.status_code == 200
    assert calls == 2, "the check route must bypass the cache and fetch"
    assert checked.json()["latest"] == "9.1.0"
    assert checked.json()["update_available"] is True


def test_the_static_reads_run_on_a_worker(monkeypatch, tmp_path):
    _isolated_home(monkeypatch, tmp_path)
    seen: list[bool] = []

    async def fetch():
        return _release("v9.0.0"), None

    monkeypatch.setattr(release_updates, "_fetch_latest_release", fetch)

    def spy_current_version() -> str:
        seen.append(_on_event_loop())
        return "8.96.7"

    monkeypatch.setattr(release_updates, "current_version", spy_current_version)

    with _client(_app()) as client:
        assert client.get(VERSION).status_code == 200
        assert client.post(CHECK, headers=ORIGIN).status_code == 200

    assert len(seen) >= 2
    assert seen == [False] * len(seen), f"read on the event loop: {seen}"


@pytest.mark.asyncio
async def test_the_two_cached_calls_start_only_one_background_refresh(monkeypatch):
    monkeypatch.setattr(release_updates, "current_version", lambda: "8.96.7")
    release = asyncio.Event()
    calls = 0

    async def gated_fetch():
        nonlocal calls
        calls += 1
        await release.wait()
        return _release("v9.0.0"), None

    monkeypatch.setattr(release_updates, "_fetch_latest_release", gated_fetch)

    first, second = await asyncio.gather(
        get_release_status_cached(), get_release_status_cached()
    )
    await asyncio.sleep(0.01)

    assert first.latest is None and second.latest is None
    assert first.update_available is False and second.update_available is False
    assert calls == 1, "two concurrent callers must share one refresh"
    release.set()
    await asyncio.sleep(0.05)
    status = await get_release_status_cached()
    assert status.latest == "9.0.0"
    assert calls == 1


@pytest.mark.asyncio
async def test_a_slow_static_read_does_not_hold_the_event_loop(monkeypatch):
    def slow_current_version() -> str:
        time.sleep(0.4)
        return "8.96.7"

    async def fetch():
        return None, "offline"

    monkeypatch.setattr(release_updates, "current_version", slow_current_version)
    monkeypatch.setattr(release_updates, "_fetch_latest_release", fetch)
    app = _app()
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:8082"
    ) as client:
        # Warm the one-off first-request setup (path resolution, route imports)
        # that is not this test's subject; the measured requests still do the
        # 0.4 s static read on their worker. Best of three attempts: a shared
        # CI runner can deschedule the loop thread for a burst, while an
        # on-loop read stalls every attempt for its full 0.4 s.
        assert (await client.get(VERSION)).status_code == 200
        reset_cache_for_tests()
        interval = 0.01
        best_gap = float("inf")
        for _ in range(3):
            gaps: list[float] = []
            stop = asyncio.Event()

            heartbeat = asyncio.create_task(_beat(gaps, stop, interval))
            await asyncio.sleep(0.05)
            response = await client.get(VERSION)
            await asyncio.sleep(0.03)
            stop.set()
            await heartbeat
            best_gap = min(best_gap, max(gaps))

    assert response.status_code == 200
    assert response.json()["current"] == "8.96.7"
    assert best_gap < 250.0, f"loop stalled {best_gap:.1f} ms reading the version"
    reset_cache_for_tests()


@pytest.mark.asyncio
async def test_the_awaited_status_keeps_its_shape(monkeypatch):
    monkeypatch.setattr(release_updates, "current_version", lambda: "8.96.7")

    async def fetch():
        return _release("v9.0.0"), None

    monkeypatch.setattr(release_updates, "_fetch_latest_release", fetch)

    status = await get_release_status(force=True)

    assert status.as_dict()["latest"] == "9.0.0"
    assert status.as_dict()["update_available"] is True
    assert set(status.as_dict()) == EXPECTED_KEYS


def test_the_version_route_module_exports_the_cached_reader():
    assert admin_routes.get_release_status_cached is get_release_status_cached
