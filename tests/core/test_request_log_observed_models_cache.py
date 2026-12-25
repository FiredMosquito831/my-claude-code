"""The observed-served-models readout is memoised for a short TTL (L-1, R19).

The readout is proof-of-entitlement for a model listing, not a request-path
answer. It used to run its per-provider aggregate on every listing call (about
a second at production log size). A bounded TTL memo serves identical answers
inside its window and recomputes once it has expired, so a newly served model
appears with a stated staleness bound rather than never.
"""

import os
import sqlite3
import threading
import time

from my_claude_code.core import request_log
from my_claude_code.core.request_log import (
    RequestLogStore,
    RequestRecord,
    ServedModelObservation,
    observed_served_models,
)


def _write_log(path, rows: list[tuple[str, str, str, str]]) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS requests (id TEXT PRIMARY KEY, ts_iso TEXT,"
            " provider TEXT, resolved_model TEXT, status TEXT)"
        )
        conn.executemany(
            "INSERT INTO requests (id, ts_iso, provider, resolved_model, status)"
            " VALUES (?, ?, ?, ?, ?)",
            [
                (f"r{time.time_ns()}-{index}", ts, provider, model, status)
                for index, (ts, provider, model, status) in enumerate(rows)
            ],
        )
        conn.commit()
    finally:
        conn.close()


def test_the_observed_readout_is_reused_inside_the_ttl_then_recomputed(
    tmp_path, monkeypatch
):
    log = tmp_path / "requests.db"
    _write_log(
        log,
        [
            ("2026-09-01T00:00:00Z", "chatgpt_oauth", "gpt-5.6-luna", "success"),
            ("2026-09-02T00:00:00Z", "chatgpt_oauth", "gpt-5.6-luna", "success"),
        ],
    )
    now = [1_000.0]
    monkeypatch.setattr(
        request_log, "_observed_served_models_monotonic", lambda: now[0]
    )

    first = observed_served_models("chatgpt_oauth", db_path=log)
    assert [(item.model_id, item.successes, item.last_ts_iso) for item in first] == [
        ("gpt-5.6-luna", 2, "2026-09-02T00:00:00Z")
    ]

    # A newly served model lands while the memo is live. Inside the TTL the
    # previous answer is returned unchanged -- the documented staleness bound.
    _write_log(
        log,
        [
            ("2026-09-03T00:00:00Z", "chatgpt_oauth", "gpt-5.7-sol", "success"),
            ("2026-09-03T00:00:00Z", "chatgpt_oauth", "gpt-5.7-error", "error"),
        ],
    )
    now[0] += request_log._OBSERVED_SERVED_MODELS_TTL_SECONDS - 0.01
    still_cached = observed_served_models("chatgpt_oauth", db_path=log)
    assert still_cached == first

    # Once the TTL has passed the readout recomputes and sees the new model.
    now[0] += 0.02
    refreshed = observed_served_models("chatgpt_oauth", db_path=log)
    assert [(item.model_id, item.successes) for item in refreshed] == [
        ("gpt-5.7-sol", 1),
        ("gpt-5.6-luna", 2),
    ]


def test_the_memo_is_scoped_and_a_failure_is_never_remembered(tmp_path, monkeypatch):
    now = [2_000.0]
    monkeypatch.setattr(
        request_log, "_observed_served_models_monotonic", lambda: now[0]
    )
    missing = tmp_path / "appears-later.db"
    assert observed_served_models("chatgpt_oauth", db_path=missing) == ()

    # A missing file was a decline, not an answer: creating it answers now.
    _write_log(
        missing,
        [
            ("2026-09-04T00:00:00Z", "chatgpt_oauth", "gpt-a", "success"),
            ("2026-09-04T00:00:00Z", "openai", "gpt-b", "success"),
        ],
    )
    assert [
        item.model_id
        for item in observed_served_models("chatgpt_oauth", db_path=missing)
    ] == ["gpt-a"]
    assert [
        item.model_id for item in observed_served_models("openai", db_path=missing)
    ] == ["gpt-b"]

    # Limit is part of the key: a one-model view never shadows the full readout.
    limited = observed_served_models("chatgpt_oauth", db_path=missing, limit=1)
    assert len(limited) == 1

    # A broken database declines and is not memoised: once repaired, the next
    # call answers without waiting out a TTL.
    broken = tmp_path / "broken.db"
    broken.write_bytes(b"not a database")
    assert observed_served_models("chatgpt_oauth", db_path=broken) == ()
    broken.unlink()
    _write_log(
        broken,
        [("2026-09-05T00:00:00Z", "chatgpt_oauth", "gpt-fixed", "success")],
    )
    assert [
        item.model_id
        for item in observed_served_models("chatgpt_oauth", db_path=broken)
    ] == ["gpt-fixed"]


def test_a_malformed_db_path_declines_instead_of_raising(tmp_path, monkeypatch):
    """PR559-C1: a malformed db_path is a decline like base's is_file probe."""

    now = [2_000.0]
    monkeypatch.setattr(
        request_log, "_observed_served_models_monotonic", lambda: now[0]
    )
    log = tmp_path / "malformed-peer.db"
    _write_log(log, [("2026-09-04T00:00:00Z", "chatgpt_oauth", "gpt-a", "success")])
    assert [
        item.model_id for item in observed_served_models("chatgpt_oauth", db_path=log)
    ] == ["gpt-a"]

    # stat raises ValueError for an embedded NUL and for a lone surrogate
    # (UnicodeEncodeError); both decline with an empty tuple, never raise.
    assert (
        observed_served_models("chatgpt_oauth", db_path="bad" + chr(0) + "path.db")
        == ()
    )
    assert (
        observed_served_models("chatgpt_oauth", db_path="lone" + chr(0xD800) + ".db")
        == ()
    )
    # A directory is still a decline, as it was.
    assert observed_served_models("chatgpt_oauth", db_path=tmp_path) == ()
    # None of those disturbed the memo: the good path answers inside its TTL.
    assert [
        item.model_id for item in observed_served_models("chatgpt_oauth", db_path=log)
    ] == ["gpt-a"]


# --------------------------------------------------------------- R23 edges ---
# The memo's three documented edges: an explicit action must answer freshly;
# a slow older query finishing later must not replace a newer answer; and a
# different file put at the same path is a different database, not a hit.


def _models(provider: str, log) -> list[str]:
    return [item.model_id for item in observed_served_models(provider, db_path=log)]


def test_an_explicit_reset_drops_the_memo_for_the_next_call(tmp_path, monkeypatch):
    log = tmp_path / "requests.db"
    _write_log(log, [("2026-09-01T00:00:00Z", "chatgpt_oauth", "gpt-old", "success")])
    now = [1_000.0]
    monkeypatch.setattr(
        request_log, "_observed_served_models_monotonic", lambda: now[0]
    )

    first = observed_served_models("chatgpt_oauth", db_path=log)
    assert [item.model_id for item in first] == ["gpt-old"]
    _write_log(log, [("2026-09-02T00:00:00Z", "chatgpt_oauth", "gpt-fresh", "success")])
    now[0] += 1.0  # well inside the 60 s TTL
    assert observed_served_models("chatgpt_oauth", db_path=log) == first

    request_log.reset_observed_served_models_cache()

    refreshed = observed_served_models("chatgpt_oauth", db_path=log)
    assert [item.model_id for item in refreshed] == ["gpt-fresh", "gpt-old"]
    # The reset is an invalidation, not a clock jump: the new answer is
    # memoised again for its own TTL.
    assert observed_served_models("chatgpt_oauth", db_path=log) == refreshed


def test_a_path_scoped_reset_leaves_another_databases_memo_alone(tmp_path, monkeypatch):
    now = [2_000.0]
    monkeypatch.setattr(
        request_log, "_observed_served_models_monotonic", lambda: now[0]
    )
    first_log = tmp_path / "first.db"
    second_log = tmp_path / "second.db"
    _write_log(
        first_log, [("2026-09-01T00:00:00Z", "chatgpt_oauth", "a-old", "success")]
    )
    _write_log(
        second_log, [("2026-09-01T00:00:00Z", "chatgpt_oauth", "b-old", "success")]
    )
    assert _models("chatgpt_oauth", first_log) == ["a-old"]
    assert _models("chatgpt_oauth", second_log) == ["b-old"]
    _write_log(
        first_log, [("2026-09-02T00:00:00Z", "chatgpt_oauth", "a-new", "success")]
    )
    _write_log(
        second_log, [("2026-09-02T00:00:00Z", "chatgpt_oauth", "b-new", "success")]
    )

    request_log.reset_observed_served_models_cache(first_log)

    assert _models("chatgpt_oauth", first_log) == ["a-new", "a-old"]
    assert _models("chatgpt_oauth", second_log) == ["b-old"]


class _HoldingCursor:
    """Reads its rows at once, then holds them until released (older query)."""

    def __init__(self, cursor, read: threading.Event, release: threading.Event):
        self._cursor = cursor
        self._read = read
        self._release = release

    def fetchall(self):
        rows = self._cursor.fetchall()
        self._read.set()
        assert self._release.wait(10.0), "test never released the older query"
        return rows

    def close(self):
        self._cursor.close()


class _HoldingConnection:
    def __init__(self, inner, read: threading.Event, release: threading.Event):
        self._inner = inner
        self._read = read
        self._release = release

    def execute(self, *args, **kwargs):
        return _HoldingCursor(
            self._inner.execute(*args, **kwargs), self._read, self._release
        )

    def close(self):
        self._inner.close()


def _hold_first_query(monkeypatch, read: threading.Event, release: threading.Event):
    """Wrap ``sqlite3`` for the next call so its query is held after it reads."""

    real_connect = sqlite3.connect
    state = {"hold": True}

    def fake_connect(*args, **kwargs):
        connection = real_connect(*args, **kwargs)
        if not state["hold"]:
            return connection
        state["hold"] = False
        return _HoldingConnection(connection, read, release)

    class _ConnectOverride:
        """``sqlite3`` with one wrapped ``connect``; everything else is real."""

        def connect(self, *args, **kwargs):
            return fake_connect(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(sqlite3, name)

    monkeypatch.setattr(request_log, "sqlite3", _ConnectOverride())


def test_a_later_finishing_older_query_does_not_replace_a_newer_answer(
    tmp_path, monkeypatch
):
    log = tmp_path / "requests.db"
    _write_log(log, [("2026-09-01T00:00:00Z", "chatgpt_oauth", "gpt-old", "success")])
    now = [3_000.0]
    monkeypatch.setattr(
        request_log, "_observed_served_models_monotonic", lambda: now[0]
    )
    request_log.reset_observed_served_models_cache()
    older_read = threading.Event()
    release_older = threading.Event()
    _hold_first_query(monkeypatch, older_read, release_older)
    result: dict[str, tuple[ServedModelObservation, ...]] = {}

    def older():
        result["older"] = observed_served_models("chatgpt_oauth", db_path=log)

    thread = threading.Thread(target=older)
    thread.start()
    assert older_read.wait(10.0)
    # The newer observation starts later, on a log that already holds gpt-new.
    _write_log(log, [("2026-09-02T00:00:00Z", "chatgpt_oauth", "gpt-new", "success")])
    now[0] += 5.0
    newer = observed_served_models("chatgpt_oauth", db_path=log)
    assert [item.model_id for item in newer] == ["gpt-new", "gpt-old"]
    release_older.set()
    thread.join(10.0)
    assert not thread.is_alive()

    # The older query returned its own (older) rows to its caller...
    older_ids = [item.model_id for item in result["older"]]
    assert older_ids == ["gpt-old"]
    # ...but the newer answer is what stayed in the memo for the rest of its TTL.
    assert _models("chatgpt_oauth", log) == ["gpt-new", "gpt-old"]


def test_a_same_path_replacement_is_not_answered_from_the_old_file(
    tmp_path, monkeypatch
):
    log = tmp_path / "requests.db"
    _write_log(log, [("2026-09-01T00:00:00Z", "chatgpt_oauth", "gpt-old", "success")])
    now = [4_000.0]
    monkeypatch.setattr(
        request_log, "_observed_served_models_monotonic", lambda: now[0]
    )
    assert _models("chatgpt_oauth", log) == ["gpt-old"]

    replacement = tmp_path / "replacement.db"
    _write_log(
        replacement,
        [("2026-09-02T00:00:00Z", "chatgpt_oauth", "gpt-new-file", "success")],
    )
    os.replace(replacement, log)
    now[0] += 1.0  # the old entry would still be inside its TTL

    assert _models("chatgpt_oauth", log) == ["gpt-new-file"]


def test_a_query_started_before_an_explicit_reset_cannot_repopulate_the_cache(
    tmp_path, monkeypatch
):
    log = tmp_path / "requests.db"
    _write_log(log, [("2026-09-01T00:00:00Z", "chatgpt_oauth", "gpt-old", "success")])
    now = [5_000.0]
    monkeypatch.setattr(
        request_log, "_observed_served_models_monotonic", lambda: now[0]
    )
    older_read = threading.Event()
    release_older = threading.Event()
    _hold_first_query(monkeypatch, older_read, release_older)
    result: dict[str, tuple[ServedModelObservation, ...]] = {}

    def older():
        result["older"] = observed_served_models("chatgpt_oauth", db_path=log)

    thread = threading.Thread(target=older)
    thread.start()
    assert older_read.wait(10.0)
    # The explicit operator action: Refresh models clears the memo, and a new
    # success lands. No new query runs before the older one finishes, so only
    # the invalidation epoch can keep its pre-reset rows out of the memo.
    request_log.reset_observed_served_models_cache()
    _write_log(
        log, [("2026-09-02T00:00:00Z", "chatgpt_oauth", "gpt-refreshed", "success")]
    )
    release_older.set()
    thread.join(10.0)
    assert not thread.is_alive()
    assert [item.model_id for item in result["older"]] == ["gpt-old"]
    # The next call is answered freshly (at the same clock reading, so the
    # old entry's TTL would still have been live had it been stored).
    refreshed = observed_served_models("chatgpt_oauth", db_path=log)
    assert [item.model_id for item in refreshed] == ["gpt-refreshed", "gpt-old"]


def _store_record(request_id: str, model: str) -> RequestRecord:
    return RequestRecord(
        id=request_id,
        endpoint="/v1/messages",
        protocol="anthropic",
        requested_model="gpt",
        provider="chatgpt_oauth",
        resolved_model=model,
        stream=True,
        status="success",
    )


def _insert_success_row(path, model: str) -> None:
    """One success row in an already-migrated log (minimal NOT NULL columns)."""

    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "INSERT INTO requests (id, ts_epoch, ts_iso, endpoint, protocol,"
            " provider, resolved_model, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                f"row-{time.time_ns()}",
                time.time(),
                "2026-09-02T00:00:00Z",
                "/v1/messages",
                "anthropic",
                "chatgpt_oauth",
                model,
                "success",
            ),
        )
        conn.commit()
    finally:
        conn.close()


def test_clear_log_drops_the_memo_for_its_database(tmp_path, monkeypatch):
    path = tmp_path / "requests.db"
    store = RequestLogStore(path, max_rows=10)
    try:
        store.enqueue(_store_record("r1", "gpt-old"))
        store.close()
        now = [6_000.0]
        monkeypatch.setattr(
            request_log, "_observed_served_models_monotonic", lambda: now[0]
        )
        assert _models("chatgpt_oauth", store._db_path) == ["gpt-old"]
        store._mmap_size_capped = request_log._MMAP_MAX_BYTES

        store.clear()

        assert observed_served_models("chatgpt_oauth", db_path=store._db_path) == ()
        assert store._mmap_size_capped is None
    finally:
        store.close()


def test_a_query_started_before_clear_cannot_repopulate_the_memo(tmp_path, monkeypatch):
    path = tmp_path / "requests.db"
    store = RequestLogStore(path, max_rows=10)
    try:
        store.enqueue(_store_record("r1", "gpt-old"))
        store.close()
        now = [7_000.0]
        monkeypatch.setattr(
            request_log, "_observed_served_models_monotonic", lambda: now[0]
        )
        older_read = threading.Event()
        release_older = threading.Event()
        _hold_first_query(monkeypatch, older_read, release_older)
        result: dict[str, tuple[ServedModelObservation, ...]] = {}

        def older():
            result["older"] = observed_served_models(
                "chatgpt_oauth", db_path=store._db_path
            )

        thread = threading.Thread(target=older)
        thread.start()
        assert older_read.wait(10.0)
        store.clear()
        _insert_success_row(path, "gpt-after")
        release_older.set()
        thread.join(10.0)
        assert not thread.is_alive()
        assert [item.model_id for item in result["older"]] == ["gpt-old"]
        # Nothing newer ran between the clear and the old query finishing;
        # the path-scoped epoch still kept the pre-clear rows out of the memo.
        after = observed_served_models("chatgpt_oauth", db_path=store._db_path)
        assert [item.model_id for item in after] == ["gpt-after"]
        assert _models("chatgpt_oauth", store._db_path) == ["gpt-after"]
    finally:
        store.close()
