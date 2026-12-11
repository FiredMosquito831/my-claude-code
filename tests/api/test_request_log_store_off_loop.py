"""The request-log store is never constructed on the event loop (L-06, R8).

``RequestLogStore._init_db`` runs on whatever thread calls
``get_request_log_store``: the schema scripts, thirteen migrations and their
indexes, under the process-wide ``_store_lock``. On a real log that is seconds
of work, and before 8.86.14 the first admin log page -- or the first model
request -- paid for it on the event loop while every other request waited.

These tests run the routes the way the server does (a real event loop via
``httpx.ASGITransport``) and pin three things:

* ``_init_db`` runs on a worker thread, never the loop thread, and the loop is
  still the one executing the route;
* the store it built is the shared singleton every later caller gets, and the
  next route call does not construct another;
* a store built through the awaited facade is byte-for-byte the same database
  as one built by the synchronous factory: same ``sqlite_master``, same
  ``request_log_meta`` markers.
"""

import asyncio
import sqlite3
import threading
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest

from my_claude_code.api.handler_policies import try_store_from_settings_off_loop
from my_claude_code.config.settings import Settings
from my_claude_code.core import request_log
from my_claude_code.core.request_log import (
    RequestLogStore,
    store_from_settings,
    store_from_settings_off_loop,
)
from tests.api.support import create_test_app

pytestmark = pytest.mark.local_serial


@asynccontextmanager
async def _client() -> AsyncIterator[httpx.AsyncClient]:
    """A client on the running loop, so the route really runs on that loop."""

    transport = httpx.ASGITransport(app=create_test_app(), client=("127.0.0.1", 50000))
    async with httpx.AsyncClient(transport=transport, base_url="http://mcc") as client:
        yield client


class _InitDbRecorder:
    """Records where ``RequestLogStore._init_db`` ran, and what it built."""

    def __init__(self) -> None:
        self.threads: list[str] = []
        self.has_running_loop: list[bool] = []
        self.stores: list[RequestLogStore] = []
        self._real = RequestLogStore._init_db

    def patched(self) -> Any:
        """The replacement, as a function so the class binds ``self`` to it."""

        recorder = self

        def recording(store: RequestLogStore) -> None:
            recorder.threads.append(threading.current_thread().name)
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                recorder.has_running_loop.append(False)
            else:
                recorder.has_running_loop.append(True)
            recorder.stores.append(store)
            recorder._real(store)

        return recording


@pytest.mark.asyncio
async def test_the_first_admin_log_route_builds_the_store_on_a_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The route answers on the loop; ``_init_db`` ran on a worker."""

    recorder = _InitDbRecorder()
    monkeypatch.setattr(RequestLogStore, "_init_db", recorder.patched())
    loop_thread = threading.current_thread()

    async with _client() as client:
        first = await client.get("/admin/api/requests", params={"limit": 5})
        # The same thread is still driving: the route itself never left it.
        same_thread = threading.current_thread()
        second = await client.get("/admin/api/requests", params={"limit": 5})

    assert first.status_code == 200
    assert second.status_code == 200
    assert same_thread is loop_thread
    # Built once, on a worker, with no running loop in that thread.
    assert len(recorder.threads) == 1
    assert recorder.has_running_loop == [False]
    assert recorder.threads[0] != loop_thread.name
    # The singleton: the factory hands back the very store that was built.
    assert request_log.get_request_log_store() is recorder.stores[0]
    # And the second route call did not build another one.
    assert len(recorder.stores) == 1


@pytest.mark.asyncio
async def test_the_async_resolvers_construct_off_the_loop_and_reuse_the_singleton(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The facade every async entrypoint uses, and its swallowing twin."""

    recorder = _InitDbRecorder()
    monkeypatch.setattr(RequestLogStore, "_init_db", recorder.patched())
    settings = Settings()
    loop_thread = threading.current_thread()

    store = await store_from_settings_off_loop(settings)

    assert store is not None
    assert len(recorder.threads) == 1
    assert recorder.threads[0] != loop_thread.name
    assert recorder.has_running_loop == [False]
    # The try_ twin answers the same singleton without building again.
    assert await try_store_from_settings_off_loop(settings) is store
    assert store is request_log.get_request_log_store()
    assert len(recorder.stores) == 1


@pytest.fixture
def two_paths(tmp_path: Path) -> Iterator[tuple[Path, Path]]:
    yield tmp_path / "off_loop.db", tmp_path / "sync.db"


def _schema(path: Path) -> list[tuple[str, str, str]]:
    conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT type, name, sql FROM sqlite_master"
            " WHERE name NOT LIKE 'sqlite_%'"
            " ORDER BY type, name"
        ).fetchall()
        return [(str(kind), str(name), str(sql)) for kind, name, sql in rows]
    finally:
        conn.close()


def _markers(path: Path) -> list[tuple[str, str]]:
    conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT key, value FROM request_log_meta ORDER BY key"
        ).fetchall()
        return [(str(key), str(value)) for key, value in rows]
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_the_store_built_off_the_loop_is_the_same_database(
    two_paths: tuple[Path, Path],
) -> None:
    """Same schema objects, same marker keys: only the thread changed."""

    off_loop_path, sync_path = two_paths
    request_log.set_request_log_path(off_loop_path)
    off_loop = await store_from_settings_off_loop(Settings())
    assert off_loop is not None
    request_log.set_request_log_path(sync_path)
    sync_built = store_from_settings(Settings())
    assert sync_built is not None

    off_loop.close()
    sync_built.close()

    assert _schema(off_loop_path) == _schema(sync_path)
    # The markers carry timestamps; the keys and their order are the invariant.
    assert [key for key, _value in _markers(off_loop_path)] == [
        key for key, _value in _markers(sync_path)
    ]
