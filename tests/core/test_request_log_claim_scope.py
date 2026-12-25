"""8.86.24: a clean-shutdown claim is judged against the moment it was written.

8.86.5 skipped the whole-table orphan sweep after a clean stop, but its verdict
on another store's session row asked "did anyone beat in the last 120 seconds"
at the START of the next process. A store that went quiet a minute before the
clean stop -- the previous-previous server, a quickly failed start -- therefore
disqualified a claim that was still perfectly true, and every start paid the
whole-table sweep (~4.5 GB on the live 6 GB log).

The claim now records the moment it was written (``at``) and a foreign session
disqualifies it only when it beat at or after ``at - margin``, where the margin
is one writer heartbeat plus the store's close timeout: a store quiet for
longer than that cannot have committed a write after the claim. Every other
refusal is unchanged: a sweep marker still present, a session newer than the
marker's, a moved high-water key, an unreadable marker.

These tests build the marker from a real clean close (the template) and then
rewrite only what the case needs; the sweep is never driven by the writer
thread here, so ``_startup_sweeps_owed`` is the consume verdict.
"""

import contextlib
import dataclasses
import json
import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from my_claude_code.core import request_log as request_log_module
from my_claude_code.core.request_log import (
    RequestLogStore,
    RequestRecord,
    reset_request_log_writer_health,
)

_RECORD_TS = 1_790_000_000.0


def _record() -> RequestRecord:
    return RequestRecord(
        id="seed-1",
        ts_epoch=_RECORD_TS,
        endpoint="/v1/messages",
        protocol="anthropic",
        requested_model="claude-sonnet-4-5",
        provider="nvidia_nim",
        resolved_model="test-model",
        input_text="a prompt for the claim template",
        output_text="an answer",
        tokens_in=10,
        tokens_out=20,
        duration_ms=12.0,
        status="success",
    )


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A database written and closed cleanly, with its clean-shutdown marker."""

    path = tmp_path_factory.mktemp("claim-template") / "requests.db"
    writer = RequestLogStore(path, max_rows=0)
    writer.enqueue(_record())
    # Let the writer pay the startup sweep, so the close is clean and writes
    # the marker every case below starts from.
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if (
            writer._sweep_plan == []
            and not writer._startup_sweeps_owed
            and writer._queue.empty()
        ):
            break
        time.sleep(0.01)
    writer.close()
    assert _marker(path) is not None
    return path


# ------------------------------------------------------------------- helpers


def _copy(template: Path, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(template.read_bytes())
    return target


def _marker(path: Path) -> str | None:
    with closing(sqlite3.connect(path)) as conn:
        row = conn.execute(
            "SELECT value FROM request_log_meta WHERE key = ?",
            (request_log_module._CLEAN_SHUTDOWN_KEY,),
        ).fetchone()
    return None if row is None else str(row[0])


def _state(path: Path) -> dict[str, Any]:
    raw = _marker(path)
    assert raw is not None
    state: dict[str, Any] = json.loads(raw)
    return state


def _rewrite_marker(path: Path, **changes: Any) -> None:
    state = _state(path)
    state.update(changes)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "UPDATE request_log_meta SET value = ? WHERE key = ?",
            (
                json.dumps(state, sort_keys=True),
                request_log_module._CLEAN_SHUTDOWN_KEY,
            ),
        )


def _backdate_session(path: Path, *, last_seen: float, session_id: int = 1) -> None:
    """Move the template's own session row out of the way.

    The template's marker was written by the template writer, whose session is
    id 1 and whose heartbeat is `now` when a test starts. Every case below
    judges a marker that names a different session (10,000), so session 1 is a
    foreign store to it -- and must be quiet when the case says it is.
    """

    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "UPDATE server_sessions SET started_at = ?, last_seen_at = ? WHERE id = ?",
            (last_seen, last_seen, session_id),
        )


def _insert_session(
    path: Path,
    *,
    session_id: int,
    last_seen: float,
    started: float | None = None,
) -> None:
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "INSERT INTO server_sessions"
            " (id, started_at, last_seen_at, pid, listening)"
            " VALUES (?, ?, ?, 4242, 1)",
            (
                session_id,
                last_seen if started is None else started,
                last_seen,
            ),
        )


def _open_store(
    monkeypatch: pytest.MonkeyPatch, path: Path
) -> tuple[RequestLogStore, list[str]]:
    """Open and close, recording every statement the store runs."""

    statements: list[str] = []
    connect = RequestLogStore._connect

    def traced(self: RequestLogStore) -> sqlite3.Connection:
        conn = connect(self)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(RequestLogStore, "_connect", traced)
    store = RequestLogStore(path, max_rows=0)
    store.close()
    return store, statements


def _drive_sweep(store: RequestLogStore) -> None:
    """Run the owed job from this thread, as the writer's idle branch would."""

    conn = store._connect()
    try:
        for _attempt in range(10):
            if store._run_orphan_sweep(conn, time.monotonic() + 30.0):
                return
    finally:
        conn.close()
    raise AssertionError("the sweep plan did not finish")


def _sweep_statements(statements: list[str]) -> list[str]:
    found = []
    for sql in statements:
        text = " ".join(sql.split())
        for table, key in request_log_module._ORPHAN_SWEEP_KEYS.items():
            if text.startswith(f"DELETE FROM {table} WHERE {key}"):
                found.append(text)
                break
    return found


def _owed_everything(store: RequestLogStore) -> None:
    assert store._startup_sweeps_owed == set(request_log_module._ORPHAN_SWEEP_TABLES)


# ------------------------------------------------- (a) quiet before the margin


def test_a_foreign_session_quiet_before_the_margin_does_not_disqualify_the_claim(
    template: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The 8.86.5 false positive: a beat after the claim minus the margin.

    The beat is inside the old ``now - 120 s`` window -- the old code refused
    this claim -- but more than one heartbeat plus a close drain before the
    claim, so the store could not have written after it.
    """

    path = _copy(template, tmp_path / "quiet-before" / "requests.db")
    now = time.time()
    # A marker older than the beat's margin but younger than the old window:
    # the claim was written 5 s ago; the store went quiet 100 s ago.
    _rewrite_marker(path, session=10_000, at=now - 5)
    _backdate_session(path, last_seen=now - 100)
    _insert_session(path, session_id=2, last_seen=now - 100)

    store, statements = _open_store(monkeypatch, path)
    assert store._startup_sweeps_owed == set()
    # Even driven, the job runs no sweep statement: nothing is owed.
    _drive_sweep(store)
    assert _sweep_statements(statements) == []
    # Consumed: any marker left is this start's own clean claim, not the old
    # one (the old session id is 10,000).
    raw = _marker(path)
    assert raw is None or json.loads(raw)["session"] != 10_000


# --------------------------------------------------- (b) beating inside margin


def test_a_foreign_session_beating_after_the_margin_disqualifies_the_claim(
    template: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A beat inside the margin may be a store writing behind the claim's back."""

    path = _copy(template, tmp_path / "beating" / "requests.db")
    now = time.time()
    # Claim written 60 s ago; the store beat 30 s ago -- 30 s before the claim
    # is inside the 40 s margin, and it could still be running.
    _rewrite_marker(path, session=10_000, at=now - 60)
    _backdate_session(path, last_seen=now - 100)
    _insert_session(path, session_id=2, last_seen=now - 30)

    store, statements = _open_store(monkeypatch, path)
    _owed_everything(store)
    _drive_sweep(store)
    assert _sweep_statements(statements)
    assert _marker(path) is None


# ------------------------------------------------------- (c) a long downtime


def test_a_long_downtime_marker_with_a_stale_foreign_session_still_holds(
    template: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An old claim is not disqualified merely because a foreign row is old."""

    path = _copy(template, tmp_path / "long-downtime" / "requests.db")
    now = time.time()
    # The claim is a day old; the store went quiet 100 s before it.
    _rewrite_marker(path, session=10_000, at=now - 86_400)
    _backdate_session(path, last_seen=now - 86_500)
    _insert_session(path, session_id=2, last_seen=now - 86_500)

    store, statements = _open_store(monkeypatch, path)
    assert store._startup_sweeps_owed == set()
    _drive_sweep(store)
    assert _sweep_statements(statements) == []
    raw = _marker(path)
    assert raw is None or json.loads(raw)["session"] != 10_000


def test_a_foreign_beat_after_the_marker_refuses_even_when_it_is_old(
    template: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hole the scoped rule closes.

    A store that beat AFTER the claim wrote its marker may have written behind
    it. The old ``now - 120 s`` read missed that whenever the next start came
    more than two minutes later; the claim's own moment does not.
    """

    path = _copy(template, tmp_path / "beat-after" / "requests.db")
    now = time.time()
    # Claim an hour old; the foreign store beat 59 minutes ago, i.e. one
    # minute after the claim -- outside the old window, inside the scoped one.
    _rewrite_marker(path, session=10_000, at=now - 3600)
    _backdate_session(path, last_seen=now - 10_000)
    _insert_session(path, session_id=2, last_seen=now - 3540)

    store, _statements = _open_store(monkeypatch, path)
    _owed_everything(store)
    assert _marker(path) is None


# ------------------------------------------------- (d) a newer session id


def test_a_newer_session_id_still_refuses_the_claim(
    template: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A store that opened after the clean stop is not covered by it."""

    path = _copy(template, tmp_path / "newer-session" / "requests.db")
    # The template's marker names session 1; this store opened later and went
    # quiet long ago, so only the newer-session refusal can fire.
    _rewrite_marker(path, at=time.time() - 86_400)
    _insert_session(path, session_id=999, last_seen=time.time() - 86_500)

    store, _statements = _open_store(monkeypatch, path)
    _owed_everything(store)
    assert _marker(path) is None


# ------------------------------------------------ (e) a moved high-water key


def test_a_moved_high_water_key_still_refuses_a_scoped_claim(
    template: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scoped foreign rule must not let a write behind the claim through."""

    path = _copy(template, tmp_path / "high-water" / "requests.db")
    now = time.time()
    # The claim would otherwise hold: quiet foreign session, no sweep marker.
    _rewrite_marker(path, session=10_000, at=now - 5)
    _backdate_session(path, last_seen=now - 100)
    _insert_session(path, session_id=2, last_seen=now - 100)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "INSERT INTO body_blobs (sha, dict_id, payload) VALUES ('late', NULL, x'00')"
        )

    store, _statements = _open_store(monkeypatch, path)
    _owed_everything(store)
    assert _marker(path) is None


# ------------------------------------------------------- (f) a missing marker


def test_a_missing_marker_still_sweeps(
    template: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _copy(template, tmp_path / "missing" / "requests.db")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "DELETE FROM request_log_meta WHERE key = ?",
            (request_log_module._CLEAN_SHUTDOWN_KEY,),
        )

    store, statements = _open_store(monkeypatch, path)
    _owed_everything(store)
    _drive_sweep(store)
    assert _sweep_statements(statements)


# ------------------------------------------------- (g) a sweep marker present


def test_an_orphan_sweep_marker_still_refuses_the_claim(
    template: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _copy(template, tmp_path / "sweeping" / "requests.db")
    now = time.time()
    # Everything else would hold; only the in-flight sweep marker refuses.
    _rewrite_marker(path, session=10_000, at=now - 5)
    _backdate_session(path, last_seen=now - 100)
    _insert_session(path, session_id=2, last_seen=now - 100)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "INSERT INTO request_log_meta (key, value) VALUES (?, ?)",
            (
                request_log_module._ORPHAN_SWEEP_KEY,
                json.dumps({"v": 1, "plan": ["body_blobs"], "through": {}, "hi": {}}),
            ),
        )

    store, _statements = _open_store(monkeypatch, path)
    _owed_everything(store)
    assert _marker(path) is None


# ---------------------------------------------------- an unreadable claim time


@pytest.mark.parametrize(
    ("claimed_at", "label"),
    [
        (None, "missing"),
        ("yesterday", "text"),
        (float("nan"), "nan"),
        (10**400, "huge"),
    ],
)
def test_a_claim_without_a_usable_time_is_refused(
    template: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    claimed_at: Any,
    label: str,
) -> None:
    """No usable moment, no cutoff: the conservative side is a sweep."""

    path = _copy(
        template,
        tmp_path / f"unreadable-{label}" / "requests.db",
    )
    state = _state(path)
    state["session"] = 10_000
    if claimed_at is None:
        state.pop("at", None)
    else:
        state["at"] = claimed_at
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "UPDATE request_log_meta SET value = ? WHERE key = ?",
            (
                json.dumps(state, sort_keys=True),
                request_log_module._CLEAN_SHUTDOWN_KEY,
            ),
        )
    _backdate_session(path, last_seen=time.time() - 100)
    _insert_session(path, session_id=2, last_seen=time.time() - 100)

    store, _statements = _open_store(monkeypatch, path)
    _owed_everything(store)
    assert _marker(path) is None


# ------------------------------- R22: the heartbeat while a busy flush retries


class _SleepProxy:
    """A ``time`` proxy for request_log: real clock, hooked sleep, frozen monotonic."""

    def __init__(self) -> None:
        self.frozen: float | None = None
        self.on_sleep: Callable[[float], None] | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)

    def monotonic(self) -> float:
        if self.frozen is not None:
            return self.frozen
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        if self.on_sleep is not None:
            self.on_sleep(seconds)
            return
        time.sleep(seconds)


def _shrink_writer_busy_timeout(
    monkeypatch: pytest.MonkeyPatch, *, ms: int = 50
) -> None:
    """Only the writer thread's connection gives up on a held lock quickly."""

    original = RequestLogStore._connect

    def connect(self: RequestLogStore) -> sqlite3.Connection:
        conn = original(self)
        if threading.current_thread().name == "mcc-request-log-writer":
            conn.execute(f"PRAGMA busy_timeout={int(ms)}")
        return conn

    monkeypatch.setattr(RequestLogStore, "_connect", connect)


def _stale_session_rig(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, RequestLogStore, int, float]:
    """A closed store whose own session row is aged, with small retry timings."""

    monkeypatch.setattr(request_log_module, "_SESSION_HEARTBEAT_SECONDS", 0.05)
    monkeypatch.setattr(request_log_module, "_WRITER_BUSY_RETRY_START_SECONDS", 0.01)
    monkeypatch.setattr(request_log_module, "_WRITER_BUSY_RETRY_MAX_SECONDS", 0.02)
    path = tmp_path / "requests.db"
    seed = RequestLogStore(path, max_rows=0, search_index=False)
    seed.enqueue(_record())
    seed.close(timeout=30)
    store = RequestLogStore(path, max_rows=0, search_index=False)
    store.close(timeout=30)
    old = time.time() - 10_000.0
    with closing(sqlite3.connect(path)) as raw, raw:
        raw.execute("UPDATE server_sessions SET last_seen_at = ?", (old,))
        cursor = raw.execute(
            "INSERT INTO server_sessions"
            " (started_at, last_seen_at, pid, host, port, listening, version)"
            " VALUES (?, ?, 4242, '127.0.0.1', 8082, 1, 'x')",
            (old, old),
        )
        session = int(cursor.lastrowid or 0)
    store._writer_session_id = session
    return path, store, session, old


def _flush_through_a_held_lock(
    path: Path,
    store: RequestLogStore,
    record: RequestRecord,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[BaseException], float | None]:
    """Run one ``_flush`` that meets a held write lock, then beats and commits.

    The retry's sleep is gated: once the flush is inside the retry, the
    session row is read as it was before any beat, the lock is released and
    the retry goes on. Returns the flush's exceptions and that read value.
    """

    clock = _SleepProxy()
    slept = threading.Event()
    release = threading.Event()
    errors: list[BaseException] = []
    seen_before: list[float | None] = [None]

    def on_sleep(seconds: float) -> None:
        del seconds
        if not slept.is_set():
            slept.set()
            release.wait(20.0)

    clock.on_sleep = on_sleep
    monkeypatch.setattr(request_log_module, "time", clock)
    holder = sqlite3.connect(path, timeout=10, isolation_level=None)

    def flush() -> None:
        conn = store._connect()
        try:
            conn.execute("PRAGMA busy_timeout=50")
            store._flush([record], conn)
        except BaseException as exc:
            errors.append(exc)
        finally:
            conn.close()

    try:
        holder.execute("BEGIN IMMEDIATE")
        worker = threading.Thread(target=flush)
        worker.start()
        assert slept.wait(20.0), "the flush never met the held write lock"
        session = store._writer_session_id
        assert session is not None
        with closing(sqlite3.connect(path)) as probe:
            row = probe.execute(
                "SELECT last_seen_at FROM server_sessions WHERE id = ?", (session,)
            ).fetchone()
        seen_before[0] = None if row is None else float(row[0])
        holder.execute("ROLLBACK")
        release.set()
        worker.join(20.0)
        assert not worker.is_alive()
    finally:
        release.set()
        with contextlib.suppress(sqlite3.Error):
            holder.execute("ROLLBACK")
        holder.close()
    return errors, seen_before[0]


def test_a_prolonged_busy_retry_still_beats_the_session_heartbeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R22 (c): a flush stuck retrying a busy lock beats the session row.

    The heartbeat was written only at the top of the writer loop, so a batch
    retrying another connection's write lock for longer than the heartbeat
    interval left ``last_seen_at`` stale. On v8.96.14 nothing touched the
    session during the retry.
    """

    reset_request_log_writer_health()
    path, store, session, old = _stale_session_rig(tmp_path, monkeypatch)
    record = dataclasses.replace(_record(), id="busy-1")
    errors, before = _flush_through_a_held_lock(path, store, record, monkeypatch)
    assert errors == []
    assert before == old, "the session beat before the retry path did"
    with closing(sqlite3.connect(path)) as probe:
        row = probe.execute(
            "SELECT last_seen_at FROM server_sessions WHERE id = ?", (session,)
        ).fetchone()
        stored = probe.execute(
            "SELECT COUNT(*) FROM requests WHERE id = 'busy-1'"
        ).fetchone()[0]
    assert row is not None
    assert float(row[0]) > old, "the busy retry never beat the session heartbeat"
    assert stored == 1
    health = store.writer_health()
    assert health["dropped_batches"] == 0
    assert health["dropped_rows"] == 0


def test_a_live_store_with_a_stale_heartbeat_disqualifies_a_claim_until_it_beats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R22 (c): a beat inside a long retry makes another store's claim refuse.

    The claim's foreign-session cutoff is the stored heartbeat as before; the
    beat the retry path writes is what makes the live store visible to it.
    On v8.96.14 the heartbeat stayed stale and the claim wrongly held.
    """

    monkeypatch.setattr(request_log_module, "_CLEAN_SHUTDOWN_CLAIM_MARGIN_SECONDS", 1.0)
    path, store, session, _old = _stale_session_rig(tmp_path, monkeypatch)
    conn = store._connect()
    try:
        claim_session = session + 1
        stale_claim = {
            "v": 1,
            "session": claim_session,
            "at": time.time(),
            "watermarks": store._sweep_watermarks(conn),
        }
        # Raw values and a stale heartbeat: nothing refuses the claim yet.
        assert store._clean_shutdown_holds(conn, stale_claim) is True
    finally:
        conn.close()
    record = dataclasses.replace(_record(), id="busy-2")
    errors, _before = _flush_through_a_held_lock(path, store, record, monkeypatch)
    assert errors == []
    conn = store._connect()
    try:
        fresh_claim = {
            "v": 1,
            "session": claim_session,
            "at": time.time(),
            "watermarks": store._sweep_watermarks(conn),
        }
        # The store beat during its retry, inside the margin: a claim from
        # another session written now no longer holds.
        assert store._clean_shutdown_holds(conn, fresh_claim) is False
    finally:
        conn.close()


def test_a_long_close_drain_keeps_the_claim_margin_honest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R22 (c): a close drain extended past the claim margin still beats.

    ``close`` waits ``max(timeout, queued * _CLOSE_SECONDS_PER_RECORD)`` --
    past the claim margin once enough records are queued -- and the drained
    flush stalls on a held write lock. The retry path has to keep the
    session's heartbeat inside the margin so another store's claim sees the
    closing store alive. The shrunk margin is 5 s, wide enough that a slow
    runner's scheduling stall between the beat (real ``time.time()``) and the
    claim cannot flip the last assertion (PR554-C-C0-6); the drain outlasts
    it through the per-record close budget.
    """

    reset_request_log_writer_health()
    monkeypatch.setattr(request_log_module, "_SESSION_HEARTBEAT_SECONDS", 0.5)
    monkeypatch.setattr(request_log_module, "_CLEAN_SHUTDOWN_CLAIM_MARGIN_SECONDS", 5.0)
    monkeypatch.setattr(request_log_module, "_WRITER_BUSY_RETRY_START_SECONDS", 0.01)
    monkeypatch.setattr(request_log_module, "_WRITER_BUSY_RETRY_MAX_SECONDS", 0.02)
    margin = request_log_module._CLEAN_SHUTDOWN_CLAIM_MARGIN_SECONDS
    clock = _SleepProxy()
    clock.frozen = 1_000.0
    clock.on_sleep = lambda _seconds: None
    monkeypatch.setattr(request_log_module, "time", clock)
    _shrink_writer_busy_timeout(monkeypatch)
    path = tmp_path / "requests.db"
    store = RequestLogStore(path, max_rows=0, search_index=False, queue_max_size=800)
    holder = sqlite3.connect(path, timeout=10, isolation_level=None)
    close_thread: threading.Thread | None = None
    gate_enter = threading.Event()
    gate_go = threading.Event()
    touch_done = threading.Event()
    proceed = threading.Event()
    errors: list[BaseException] = []
    state = {"gate": True}
    try:
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and store._writer_session_id is None:
            time.sleep(0.01)
        session = store._writer_session_id
        assert session is not None, "the writer never opened its session"
        with closing(sqlite3.connect(path)) as raw, raw:
            raw.execute("UPDATE server_sessions SET last_seen_at = ?", (1.0,))
        holder.execute("BEGIN IMMEDIATE")
        real_touch = RequestLogStore._touch_session

        def gated(conn: sqlite3.Connection, session_id: int | None, now: float) -> None:
            if state["gate"] and session_id == session:
                # The first beat: the lock is released for its UPDATE, then
                # held again while the claim is judged.
                state["gate"] = False
                gate_enter.set()
                gate_go.wait(20.0)
                real_touch(conn, session_id, now)
                touch_done.set()
                proceed.wait(20.0)
                return
            real_touch(conn, session_id, now)

        monkeypatch.setattr(store, "_touch_session", gated)
        for index in range(700):
            store.enqueue(
                dataclasses.replace(
                    _record(), id=f"drain-{index:03d}", ts_epoch=_RECORD_TS + index
                )
            )

        def finish_close() -> None:
            try:
                store.close(timeout=0.5)
            except BaseException as exc:
                errors.append(exc)

        close_thread = threading.Thread(target=finish_close)
        close_thread.start()
        assert gate_enter.wait(5.0), "the draining writer never beat the session"
        assert clock.frozen is not None
        span = (store._close_deadline or clock.frozen) - clock.frozen
        assert span > margin, f"the drain {span:.2f}s must outlast the margin"
        # The lock is released for the heartbeat's UPDATE, then held again.
        holder.execute("ROLLBACK")
        gate_go.set()
        assert touch_done.wait(20.0)
        holder.execute("BEGIN IMMEDIATE")
        with closing(sqlite3.connect(path)) as probe:
            row = probe.execute(
                "SELECT last_seen_at FROM server_sessions WHERE id = ?", (session,)
            ).fetchone()
            assert row is not None
            claim = {
                "v": 1,
                "session": session + 100,
                "at": time.time(),
                "watermarks": RequestLogStore._sweep_watermarks(probe),
            }
            # The closing store beat inside the margin, so another store's
            # claim must not treat it as dead.
            assert store._clean_shutdown_holds(probe, claim) is False
    finally:
        state["gate"] = False
        gate_go.set()
        proceed.set()
        with contextlib.suppress(sqlite3.Error):
            holder.execute("ROLLBACK")
        holder.close()
        if close_thread is not None:
            close_thread.join(20.0)
            assert not close_thread.is_alive()
        if not store._closed.is_set():
            store.close(timeout=1.0)
    assert errors == []
