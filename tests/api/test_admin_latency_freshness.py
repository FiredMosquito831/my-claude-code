"""F-DB-6a: the all-time latency answer recomputes at most once a minute.

``/admin/api/requests/latency`` keeps its two opening windows on disk the way
the cost breakdown does. The default (7-day) document recomputes whenever the
log's data mark moves (the key is the question: a window includes recent rows).
The all-time document's key also carries the data mark, which moves on every
insert, so without a minimum age a busy log recomputed it back to back. Since
F-DB-6a a changed all-time key younger than ``ANALYTICS_MAX_AGE_SECONDS`` is
served as it stands with ``stale: true`` and ``refreshing: false``; the payload
shape is the same, and ``computed_at`` says how old the answer is.
"""

import time
from typing import Any

import pytest
from fastapi.testclient import TestClient

from my_claude_code.application import derived_payloads
from my_claude_code.application.derived_payloads import (
    ANALYTICS_MAX_AGE_SECONDS,
    LATENCY_ALL_TIME_ENTRY,
    derived_cache,
    latency_by_model_cache_key,
)
from my_claude_code.core.request_log import (
    RequestLogStore,
    RequestRecord,
    RouteAttempt,
    RouteAttemptOutcome,
    get_request_log_store,
)
from tests.api.support import create_test_app

_ROUTE = "/admin/api/requests/latency"


def _append(store: Any, record: RequestRecord) -> None:
    """Write one more request through a real writer on the same log."""

    writer = RequestLogStore(store.db_path, max_rows=int(store._max_rows))
    writer.enqueue(record)
    writer.close()


@pytest.fixture
def client():
    return TestClient(create_test_app(), client=("127.0.0.1", 50000))


def _record(request_id: str, model: str, ts: float) -> RequestRecord:
    return RequestRecord(
        id=request_id,
        endpoint="/v1/messages",
        protocol="anthropic",
        provider="p1",
        resolved_model=model,
        ts_epoch=ts,
        status="success",
        attempts=(
            RouteAttempt(
                attempt=0,
                provider="p1",
                model_ref=model,
                outcome=RouteAttemptOutcome.SUCCEEDED,
                duration_ms=100.0,
                ttft_ms=250.0,
                tokens_out=10,
            ),
        ),
    )


@pytest.fixture
def latency_store(tmp_path):
    store = get_request_log_store(tmp_path / "requests.db")
    assert store is not None
    store.enqueue(_record("first", "p1/one", time.time() - 120.0))
    store.close()
    yield store
    store.close()


def _settle(name: str) -> None:
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        with derived_payloads._refresh_lock:
            if name not in derived_payloads._refreshing:
                return
        time.sleep(0.01)
    raise AssertionError(f"refresh of {name} never finished")


def _shape(payload: dict[str, Any]) -> dict[str, Any]:
    """The answer without its freshness fields."""

    return {
        k: v
        for k, v in payload.items()
        if k not in {"stale", "computed_at", "refreshing"}
    }


def _live(store: Any) -> Any:
    """The store the routes are using now (the fixture's is closed and replaced)."""

    live = get_request_log_store(store.db_path)
    assert live is not None
    return live


def test_a_changed_all_time_key_inside_a_minute_serves_the_stored_answer_marked_stale(
    client, latency_store, monkeypatch
) -> None:
    store = latency_store
    first = client.get(_ROUTE, params={"days": 0}).json()
    assert first["enabled"] is True
    assert first["stale"] is False
    assert first["rows"]
    assert [r["model_ref"] for r in first["rows"]] == ["p1/one"]
    computed_at = first["computed_at"]
    store = _live(store)

    # A new attempt moves the data mark the all-time key is built from.
    _append(store, _record("second", "p1/new", time.time() - 30.0))

    calls: list[int] = []
    original = store.latency_by_model

    def counting(**kwargs: Any) -> Any:
        calls.append(1)
        return original(**kwargs)

    monkeypatch.setattr(store, "latency_by_model", counting)
    second = client.get(_ROUTE, params={"days": 0}).json()

    # The stored answer, marked stale, its age visible; no recomputation.
    assert second["stale"] is True
    assert second["computed_at"] == computed_at
    assert second["refreshing"] is False
    assert _shape(second) == _shape(first)
    assert calls == []
    with derived_payloads._refresh_lock:
        assert LATENCY_ALL_TIME_ENTRY not in derived_payloads._refreshing
    # A second look inside the same minute is still served from the document.
    assert client.get(_ROUTE, params={"days": 0}).json()["computed_at"] == computed_at
    assert calls == []


def test_the_all_time_answer_is_refreshed_once_it_is_a_minute_old(
    client, latency_store, monkeypatch
) -> None:
    store = latency_store
    first = client.get(_ROUTE, params={"days": 0}).json()
    assert first["stale"] is False
    store = _live(store)
    stored = derived_cache().read(LATENCY_ALL_TIME_ENTRY)
    assert stored is not None
    # The log moves on, and the stored document is now older than the limit.
    _append(store, _record("second", "p1/new", time.time() - 30.0))
    derived_cache().write(
        LATENCY_ALL_TIME_ENTRY,
        key=stored.key,
        payload=stored.payload,
        computed_at=time.time() - (ANALYTICS_MAX_AGE_SECONDS + 1.0),
    )
    calls: list[int] = []
    original = store.latency_by_model

    def counting(**kwargs: Any) -> Any:
        calls.append(1)
        return original(**kwargs)

    monkeypatch.setattr(store, "latency_by_model", counting)
    second = client.get(_ROUTE, params={"days": 0}).json()
    assert second["stale"] is True
    assert second["refreshing"] is True
    assert second["rows"] == first["rows"]
    _settle(LATENCY_ALL_TIME_ENTRY)
    assert calls == [1]
    fresh = client.get(_ROUTE, params={"days": 0}).json()
    assert fresh["stale"] is False
    assert fresh["computed_at"] > second["computed_at"]
    assert {row["model_ref"] for row in fresh["rows"]} == {"p1/one", "p1/new"}
    assert calls == [1]


def test_the_default_latency_window_still_recomputes_as_soon_as_the_key_moves(
    client, latency_store
) -> None:
    """PR-IO-2 (6A): un-backed LATENCY_DEFAULT_ENTRY shares ANALYTICS_MAX_AGE_SECONDS."""

    store = latency_store
    first = client.get(_ROUTE).json()
    assert first["stale"] is False
    assert [r["model_ref"] for r in first["rows"]] == ["p1/one"]
    _append(store, _record("second", "p1/new", time.time() - 30.0))
    young = client.get(_ROUTE).json()
    # Inside ANALYTICS_MAX_AGE_SECONDS (900 s), un-backed default stays stale
    # without spawning a raw scan on every single insert.
    assert young["stale"] is True
    assert young["refreshing"] is False
    stored = derived_cache().read(derived_payloads.LATENCY_DEFAULT_ENTRY)
    assert stored is not None
    derived_cache().write(
        derived_payloads.LATENCY_DEFAULT_ENTRY,
        key=stored.key,
        payload=stored.payload,
        computed_at=time.time() - (ANALYTICS_MAX_AGE_SECONDS + 1.0),
    )
    second = client.get(_ROUTE).json()
    assert second["stale"] is True
    assert second["refreshing"] is True
    _settle(derived_payloads.LATENCY_DEFAULT_ENTRY)
    fresh = client.get(_ROUTE).json()
    assert fresh["stale"] is False
    assert {row["model_ref"] for row in fresh["rows"]} == {"p1/one", "p1/new"}
    assert latency_by_model_cache_key(store, since=None).startswith("log-")


def test_a_derived_refresh_reads_past_the_five_second_store_cache(
    client, latency_store
) -> None:
    """F-DB-6a: a key carries the data mark, so its compute must query the log.

    The store's five-second cache is keyed on the window alone. A derived
    refresh that was answered from it would store rows computed under an older
    mark under the newer key, shown as fresh. ``fresh=True`` skips that cache.
    """

    store = latency_store
    cached_rows = store.latency_by_model(since=None)
    assert [row["model_ref"] for row in cached_rows] == ["p1/one"]
    _append(store, _record("second", "p1/new", time.time() - 30.0))
    # Inside five seconds: the plain call is the stored answer...
    assert [row["model_ref"] for row in store.latency_by_model(since=None)] == [
        "p1/one"
    ]
    # ...and the derived refresh's own compute sees the new row.
    fresh = store.latency_by_model(since=None, fresh=True)
    assert {row["model_ref"] for row in fresh} == {"p1/one", "p1/new"}


def test_fresh_latency_uses_one_snapshot_mark(client, latency_store, monkeypatch):
    """R21: the stored key is the mark the rows' snapshot was read under.

    A commit between the mark a request computed its key from and the rows'
    own read must not file the rows under the older key. The document's key is
    built from the data mark read inside the same read transaction as the
    rows, so the next request for the log as it stands is served as fresh.
    """

    store = _live(latency_store)
    original = store.latency_by_model
    inserted: list[str] = []

    def with_concurrent_insert(**kwargs: Any) -> Any:
        if kwargs.get("fresh") and not inserted:
            inserted.append("yes")
            _append(store, _record("concurrent", "p1/new", time.time() - 30.0))
        return original(**kwargs)

    monkeypatch.setattr(store, "latency_by_model", with_concurrent_insert)
    first = client.get(_ROUTE, params={"days": 0}).json()

    assert inserted == ["yes"]
    assert first["stale"] is False
    assert {row["model_ref"] for row in first["rows"]} == {"p1/one", "p1/new"}
    stored = derived_cache().read(LATENCY_ALL_TIME_ENTRY)
    assert stored is not None
    live = _live(store)
    # The key names the mark of the snapshot the rows were read in -- the log
    # after that commit -- not the mark read before it.
    assert stored.key == latency_by_model_cache_key(live, since=None)
    assert stored.key == derived_payloads.latency_by_model_cache_key_from_mark(
        live.data_mark(), since=None
    )
    second = client.get(_ROUTE, params={"days": 0}).json()
    assert second["stale"] is False
    assert second["computed_at"] == first["computed_at"]
