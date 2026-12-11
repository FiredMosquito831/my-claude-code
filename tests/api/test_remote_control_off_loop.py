"""Remote Control's SQLite writes and status reads run off the event loop (L-07).

``RemoteRuntimeHub._emit`` appends one SQLite row per event -- a connect with a
10 s busy timeout, an INSERT and a commit under the store's lock -- and
``status_snapshot`` reads sessions and devices from the same store and reads
(and may prune, i.e. rewrite) ``rc_runtime.json``. Both ran on the event loop
before 8.86.14: every RC event and every Admin -> Remote page load stalled
every request in flight for as long as the disk took.

These tests drive the real hub on a running loop and pin the equality
contract: the SQLite/file calls run on worker threads, and the rows, their
``seq``, their order and the snapshot payload are unchanged.
"""

import threading
import time
from typing import Any

import pytest

from my_claude_code.runtime.remote.hub import (
    _ACTIVE_STATUSES,
    RemoteRuntimeHub,
    _parse_allowed_dirs,
)

pytestmark = pytest.mark.local_serial


def _record_calls(
    monkeypatch: pytest.MonkeyPatch,
    target: Any,
    name: str,
    seen: list[tuple[str, str]],
) -> None:
    """Let ``target.name`` run where it is called, but record the thread."""

    real = getattr(target, name)

    def recording(*args: Any, **kwargs: Any) -> Any:
        seen.append((name, threading.current_thread().name))
        return real(*args, **kwargs)

    monkeypatch.setattr(target, name, recording)


@pytest.mark.asyncio
async def test_emit_appends_one_row_on_a_worker_and_keeps_its_seq(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One event -> one row, same ``seq``, same order, off the loop."""

    hub = RemoteRuntimeHub()
    seen: list[tuple[str, str]] = []
    _record_calls(monkeypatch, hub._store, "append_event", seen)
    loop_thread = threading.current_thread().name

    await hub._emit("sess-1", "session.state", {"status": "ready"})
    await hub._emit("sess-1", "session.state", {"status": "busy"})

    assert len(seen) == 2
    assert all(thread != loop_thread for _name, thread in seen)

    events = hub._store.list_events("sess-1")
    assert [event["seq"] for event in events] == [1, 2]
    assert [event["kind"] for event in events] == ["session.state"] * 2
    assert [event["payload"]["status"] for event in events] == ["ready", "busy"]


@pytest.mark.asyncio
async def test_status_snapshot_reads_off_the_loop_and_returns_the_same_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The SQLite and file reads leave the loop; the JSON is the old JSON."""

    hub = RemoteRuntimeHub()
    created = time.time()
    hub._store.create_session(
        {
            "id": "sess-1",
            "harness": "claude",
            "driver_tier": "tier_1",
            "title": "demo",
            "cwd": "C:/work",
            "permission_mode": "ask",
            "status": "running",
            "created_at": created,
            "updated_at": created,
        }
    )
    hub._store.register_device(
        device_id="device-1",
        label="phone",
        user_agent="test-agent",
        ip="127.0.0.1",
    )

    seen: list[tuple[str, str]] = []
    _record_calls(monkeypatch, hub._store, "list_sessions", seen)
    _record_calls(monkeypatch, hub._store, "list_devices", seen)
    _record_calls(monkeypatch, hub, "list_sidecars", seen)
    loop_thread = threading.current_thread().name

    snapshot = await hub.status_snapshot()

    # Each read ran, once, in the original order, and never on the loop.
    assert [name for name, _thread in seen] == [
        "list_sessions",
        "list_devices",
        "list_sidecars",
    ]
    assert all(thread != loop_thread for _name, thread in seen)

    # The payload is exactly what the synchronous body produced.
    settings = hub.current_settings()
    sessions = hub._store.list_sessions()
    expected = {
        "enabled": bool(settings.rc_enabled),
        "permission_mode": settings.rc_permission_mode,
        "allowed_dirs": [
            str(path) for path in _parse_allowed_dirs(settings.rc_allowed_dirs)
        ],
        "max_sessions": settings.rc_max_sessions,
        "active_sessions": sum(
            1 for session in sessions if session.get("status") in _ACTIVE_STATUSES
        ),
        "total_sessions": len(sessions),
        "tunnel_mode": settings.rc_tunnel_mode,
        "active_tunnel_mode": hub._tunnels.active_mode(),
        "device_count": len(hub._store.list_devices()),
        "sidecar_count": len(hub.list_sidecars()),
    }
    assert snapshot == expected
    # Key order is part of the response bytes the dashboard reads.
    assert list(snapshot) == list(expected)
    assert snapshot["total_sessions"] == 1
    assert snapshot["active_sessions"] == 1
    assert snapshot["device_count"] == 1
    assert snapshot["sidecar_count"] == 0
