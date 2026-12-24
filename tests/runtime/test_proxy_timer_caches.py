"""Proxy timers read the mtime-cached chains and skip clean flushes (F-SW-8).

``ProxyHealthTimer`` (30 s tick) dispatched two no-op ``to_thread`` flushes and
re-read and re-parsed ``proxy_chains.json`` through ``load_proxy_chains`` on
every tick; ``ProxyOrderTimer`` (60 s) re-read it too. They now read through
``current_proxy_chains`` -- the mtime-keyed cache the event loop already uses
-- and only dispatch a flush when the ledger says something is waiting. The
decisions are identical: an unreadable store is no work for either timer, the
same as the empty table ``load_proxy_chains`` used to give them, never the
cached stand-in table.
"""

import asyncio
import json
import os
import time
from pathlib import Path

import pytest

from my_claude_code.application.proxy_health_store import (
    health_flush_pending,
    install_listener,
    remove_listener,
)
from my_claude_code.application.proxy_speed_store import (
    flush_speed,
    record_check,
    speed_flush_pending,
)
from my_claude_code.config import proxy_chains as store_module
from my_claude_code.config.credentials import mask_proxy_label
from my_claude_code.config.proxy_chains import (
    ProxyChain,
    ProxyChainEntry,
    ProxyCheckRecord,
    load_proxy_chains,
    save_proxy_chains,
)
from my_claude_code.config.settings import Settings
from my_claude_code.core.proxy_rotation import PROXY_REACHABILITY, reset_proxy_health
from my_claude_code.core.proxy_speed import PROXY_SPEED
from my_claude_code.runtime import proxy_check_timer, proxy_order
from my_claude_code.runtime.proxy_check_timer import ProxyHealthTimer
from my_claude_code.runtime.proxy_order import ProxyOrderTimer, orderable_chains


@pytest.fixture
def store(tmp_path, monkeypatch):
    path = tmp_path / "proxy_chains.json"
    monkeypatch.setattr(store_module, "proxy_chains_path", lambda: path)
    store_module.reset_proxy_chains_cache()
    reset_proxy_health()
    yield path
    reset_proxy_health()
    store_module.reset_proxy_chains_cache()


def _settings() -> Settings:
    return Settings.model_validate(
        {
            "model": "nvidia_nim/primary",
            "nvidia_nim_api_key": "k",
            "PROXY_CHECK_CONFIRM_SPACING_SECONDS": 0,
        }
    )


def _timer(enabled: bool = True) -> ProxyHealthTimer:
    return ProxyHealthTimer(_settings, lambda: enabled)


def _seed(enabled: bool, *, order_by_speed: bool = False) -> tuple[str, str]:
    table = load_proxy_chains()
    table, proxy_id = table.add_endpoint("http://198.51.100.9:8080")
    table = table.with_chain(
        "nvidia_nim",
        ProxyChain(
            enabled=enabled,
            entries=(ProxyChainEntry(proxy=proxy_id),),
            order_by_speed=order_by_speed,
        ),
    )
    save_proxy_chains(table)
    endpoint = load_proxy_chains().proxies[proxy_id]
    return proxy_id, endpoint.label or mask_proxy_label(endpoint.url)


def _external_edit(path: Path, mutate) -> None:
    """Rewrite the store as another program would: no save, no cache notice."""

    document = json.loads(path.read_text(encoding="utf-8"))
    mutate(document)
    path.write_text(json.dumps(document), encoding="utf-8")
    future = time.time() + 5.0
    os.utime(path, (future, future))


def _probed_ids(monkeypatch) -> list[str]:
    probed: list[str] = []

    async def fake_check_endpoints(labels, targets, **_kwargs):
        probed.extend(labels)
        return {}

    monkeypatch.setattr(proxy_check_timer, "check_endpoints", fake_check_endpoints)
    return probed


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


@pytest.mark.asyncio
async def test_clean_ticks_dispatch_no_flushes_and_dirty_ones_do(
    store, monkeypatch
) -> None:
    calls = {"health": 0, "speed": 0}
    real_health = proxy_check_timer.flush_health
    real_speed = proxy_check_timer.flush_speed

    def spy_health():
        calls["health"] += 1
        return real_health()

    def spy_speed():
        calls["speed"] += 1
        return real_speed()

    monkeypatch.setattr(proxy_check_timer, "flush_health", spy_health)
    monkeypatch.setattr(proxy_check_timer, "flush_speed", spy_speed)
    proxy_id, label = _seed(enabled=False)

    # Clean: nothing failed, nothing sampled -- both flushes are skipped.
    assert await _timer(enabled=False).tick() == 0
    assert await _timer(enabled=False).tick() == 0
    assert calls == {"health": 0, "speed": 0}

    # A bench change and a speed sample: each flush runs exactly once, then
    # the next clean tick skips again.
    install_listener()
    try:
        PROXY_REACHABILITY.note_failure(label, "ConnectTimeout")
        record_check(
            label,
            "nvidia_nim",
            ProxyCheckRecord(ok=True, tls="strict", connect_ms=100, tunnel_ms=100),
        )
        assert health_flush_pending() is True
        assert speed_flush_pending() is True
        assert await _timer(enabled=False).tick() == 0
        assert calls == {"health": 1, "speed": 1}
        assert load_proxy_chains().proxies[proxy_id].health is not None
        assert await _timer(enabled=False).tick() == 0
        assert calls == {"health": 1, "speed": 1}
        assert health_flush_pending() is False
        assert speed_flush_pending() is False
    finally:
        remove_listener()


def test_the_pending_flags_follow_the_ledgers(store) -> None:
    reset_proxy_health()
    PROXY_SPEED.reset()
    remove_listener()
    assert health_flush_pending() is False
    assert speed_flush_pending() is False
    install_listener()
    try:
        PROXY_REACHABILITY.note_failure("198.51.100.9:8080", "ConnectTimeout")
        record_check(
            "198.51.100.9:8080",
            "nvidia_nim",
            ProxyCheckRecord(ok=True, tls="strict", connect_ms=100, tunnel_ms=100),
        )
        assert health_flush_pending() is True
        assert speed_flush_pending() is True
        assert flush_speed() is True
        assert speed_flush_pending() is False
    finally:
        remove_listener()
    assert health_flush_pending() is False


@pytest.mark.asyncio
async def test_the_health_tick_reads_chains_through_the_mtime_cache(
    store, monkeypatch
) -> None:
    proxy_id, label = _seed(enabled=True)
    PROXY_REACHABILITY.note_failure(label, "ConnectError")
    PROXY_REACHABILITY.restore(label, 1, 0.0, "ConnectError")
    assert PROXY_REACHABILITY.due_for_reprobe(label) is True
    seen_threads: list[bool] = []
    real_reader = proxy_check_timer.current_proxy_chains

    def spy_reader():
        seen_threads.append(_on_event_loop())
        return real_reader()

    monkeypatch.setattr(proxy_check_timer, "current_proxy_chains", spy_reader)

    def explode(*_args, **_kwargs):
        raise AssertionError("the timer must not re-read the store uncached")

    monkeypatch.setattr(store_module, "load_proxy_chains", explode)
    probed = _probed_ids(monkeypatch)

    await _timer(enabled=True).tick()

    assert probed == [proxy_id]
    # One cached read for the tick's due scan, one for the round's in-flight
    # set; both on the worker, and neither a disk parse.
    assert seen_threads == [False, False]


@pytest.mark.asyncio
async def test_an_external_store_edit_is_picked_up_by_the_next_tick(
    store, monkeypatch
) -> None:
    proxy_id, label = _seed(enabled=True, order_by_speed=True)
    PROXY_REACHABILITY.note_failure(label, "ConnectError")
    PROXY_REACHABILITY.restore(label, 1, 0.0, "ConnectError")
    probed = _probed_ids(monkeypatch)
    assert orderable_chains() == ("nvidia_nim",)

    # Warm the mtime cache with the enabled chain.
    await _timer(enabled=True).tick()
    assert probed == [proxy_id]

    # Another program switches the chain off (new content, later mtime).
    _external_edit(
        store,
        lambda doc: doc["chains"]["nvidia_nim"].update(
            {"enabled": False, "order_by_speed": False}
        ),
    )

    probed.clear()
    assert await _timer(enabled=True).tick() == 0
    assert probed == [], "the disabled chain must not be probed"
    assert orderable_chains() == ()


@pytest.mark.asyncio
async def test_an_unreadable_store_is_no_work_for_either_timer(
    store, monkeypatch
) -> None:
    proxy_id, label = _seed(enabled=True, order_by_speed=True)
    PROXY_REACHABILITY.note_failure(label, "ConnectError")
    PROXY_REACHABILITY.restore(label, 1, 0.0, "ConnectError")
    probed = _probed_ids(monkeypatch)
    # Warm the cache: current_proxy_chains would now keep this table as a
    # stand-in for an unreadable file.
    await _timer(enabled=True).tick()
    assert probed == [proxy_id]
    assert orderable_chains() == ("nvidia_nim",)

    probed.clear()
    store.write_text("{broken", encoding="utf-8")
    future = time.time() + 5.0
    os.utime(store, (future, future))

    assert await _timer(enabled=True).tick() == 0
    assert probed == [], "an unreadable store must not be probed from the stand-in"
    assert orderable_chains() == ()


@pytest.mark.asyncio
async def test_the_order_tick_reads_through_the_cache(store, monkeypatch) -> None:
    _seed(enabled=True, order_by_speed=True)
    assert orderable_chains() == ("nvidia_nim",)

    def explode(*_args, **_kwargs):
        raise AssertionError("orderable_chains must use the mtime cache")

    monkeypatch.setattr(store_module, "load_proxy_chains", explode)
    assert orderable_chains() == ("nvidia_nim",)

    seen_threads: list[bool] = []
    real_reader = proxy_order.current_proxy_chains

    def spy_reader():
        seen_threads.append(_on_event_loop())
        return real_reader()

    monkeypatch.setattr(proxy_order, "current_proxy_chains", spy_reader)

    async def fake_republish(_ids):
        return None

    def no_commit(*_args, **_kwargs):
        return {"written": False, "reason": "no change"}

    monkeypatch.setattr(proxy_order, "commit_speed_order", no_commit)
    timer = ProxyOrderTimer(_settings, fake_republish)

    assert await timer.tick() == ()
    assert seen_threads == [False]

    _external_edit(
        store, lambda doc: doc["chains"]["nvidia_nim"].update({"order_by_speed": False})
    )
    await timer.tick()
    assert seen_threads == [False, False]
    assert orderable_chains() == ()
