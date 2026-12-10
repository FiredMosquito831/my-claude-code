"""8.86.9: the chunk tail keeps its own document; a done history document is final.

The prompt chunk store (7.93.0) converts prompts written after the history
conversion finished on the writer's idle branch. Until 8.86.9 that tail reused
the history document's ``chunks`` part as its cursor and saved the whole
document on every step, so a document whose ``done_at`` says "finished" kept
changing every few seconds: its ``through`` advanced past the ``end`` it had
recorded, and every counter moved under a name that claims to be final.

Now the tail keeps ``through`` and its counters in ``chunk_tail_v1``
(``_CHUNK_TAIL_KEY``). The history document never changes once done; the
store's readout merges the two documents, so the numbers a reader sees are the
same ones the old single document produced. The tail is seeded once from the
history's own cursor, never from 0 -- on the live log that is about 1.68
million blob rowids that must not be walked again.
"""

import hashlib
import json
import random
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from my_claude_code.core import request_log as request_log_module
from my_claude_code.core.request_log import (
    _INPUT_FIELDS,
    RequestLogStore,
    RequestRecord,
    pack_fields,
)

_HISTORY = request_log_module._HISTORY_CONVERSION_KEY
_TAIL = request_log_module._CHUNK_TAIL_KEY
_TS = 1_790_000_000.0
_WORDS = (
    "alpha",
    "proxy",
    "8082",
    "README.md",
    "TODO",
    "Traceback",
    "pytest",
    "too",
    "long",
    "error",
    "429",
    "toolu_",
)


def _lines(rng: random.Random, count: int) -> str:
    return "\n".join(
        " ".join(rng.choice(_WORDS) for _ in range(rng.randint(4, 10)))
        for _ in range(count)
    )


def _record(index: int, *, prefix: str = "tail") -> RequestRecord:
    """A prompt that cuts into several chunks, as a real conversation does."""
    rng = random.Random(index)
    text = (
        f"system prompt of session {index % 3}\n"
        + "".join(f"rule {n}: be careful\n" for n in range(40))
        + _lines(rng, 30)
        + f"\nturn {index}:\n"
        + _lines(rng, 12)
    )
    return RequestRecord(
        id=f"{prefix}-{index:05d}",
        ts_epoch=_TS + index,
        endpoint="/v1/messages",
        protocol="anthropic",
        requested_model="claude-sonnet-4-5",
        provider="zen",
        resolved_model="big-pickle",
        status="success",
        input_text=text,
        output_text=f"reply {index} too long",
        tokens_in=10,
        tokens_out=20,
        duration_ms=10.0,
    )


def _prompt_bytes(record: RequestRecord) -> bytes:
    return pack_fields({"input_text": record.input_text}, _INPUT_FIELDS)


def _write(
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
    records: list[RequestRecord],
) -> None:
    """Write records and convert nothing (the writer's conversion is off)."""
    with monkeypatch.context() as patch:
        patch.setattr(
            RequestLogStore, "_run_history_conversion", lambda self, conn: None
        )
        patch.setattr(RequestLogStore, "_maybe_refresh_dictionaries", lambda self: None)
        store = RequestLogStore(path, max_rows=0, queue_max_size=len(records) + 10)
        for record in records:
            store.enqueue(record)
        store.close()


def _meta(path: Path, key: str) -> str | None:
    with closing(sqlite3.connect(path)) as conn:
        row = conn.execute(
            "SELECT value FROM request_log_meta WHERE key = ?", (key,)
        ).fetchone()
    return None if row is None else str(row[0])


def _history(path: Path) -> dict[str, Any]:
    raw = _meta(path, _HISTORY)
    assert raw is not None
    document = json.loads(raw)
    assert isinstance(document, dict)
    return document


def _tail(path: Path) -> dict[str, Any]:
    raw = _meta(path, _TAIL)
    return {} if raw is None else json.loads(raw)


def _top(path: Path) -> int:
    with closing(sqlite3.connect(path)) as conn:
        return int(
            conn.execute("SELECT COALESCE(MAX(rowid), 0) FROM body_blobs").fetchone()[0]
        )


def _wait(predicate: Any, timeout: float = 90.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("timed out")


def _history_done(path: Path) -> bool:
    raw = _meta(path, _HISTORY)
    if raw is None:
        return False
    document = json.loads(raw)
    return (
        document.get("done_at") is not None
        and (document.get("chunks") or {}).get("done_at") is not None
    )


def _chunked(path: Path) -> dict[str, bytes]:
    with closing(sqlite3.connect(path)) as conn:
        return {
            str(sha): bytes(payload)
            for sha, payload in conn.execute(
                "SELECT sha, payload FROM body_blobs WHERE dict_id = ?",
                (request_log_module._CHUNKED_DICT_ID,),
            )
        }


def _chunked_prompts(path: Path) -> set[str]:
    with closing(sqlite3.connect(path)) as conn:
        return {
            str(row[0])
            for row in conn.execute(
                "SELECT DISTINCT input_sha FROM request_bodies"
                " WHERE input_sha IS NOT NULL"
            )
        }


def _finish_history(path: Path) -> dict[str, Any]:
    """Let the real writer finish the history conversion, then close."""
    store = RequestLogStore(path, max_rows=0)
    try:
        _wait(lambda: _history_done(path))
    finally:
        store.close()
    return _history(path)


def _put(path: Path, key: str, document: dict[str, Any]) -> None:
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "INSERT OR REPLACE INTO request_log_meta (key, value) VALUES (?, ?)",
            (key, json.dumps(document, sort_keys=True)),
        )


def _delete(path: Path, key: str) -> None:
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("DELETE FROM request_log_meta WHERE key = ?", (key,))


def _copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(source)) as a, closing(sqlite3.connect(target)) as b:
        a.backup(b)


# ------------------------------------------------- the done document is final


def test_a_tail_step_saves_only_its_own_document_and_the_history_document_never_moves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The defect: a "done" document rewritten every few seconds by the tail."""
    path = tmp_path / "requests.db"
    _write(path, monkeypatch, [_record(index) for index in range(16)])
    _finish_history(path)
    final = _meta(path, _HISTORY)
    assert final is not None
    finished = json.loads(final)
    assert finished["done_at"] is not None
    through_at_finish = finished["chunks"]["through"]
    assert through_at_finish == _top(path)

    store = RequestLogStore(path, max_rows=0)
    steps: list[dict[str, Any]] = []
    real = RequestLogStore._convert_chunks_step

    def recording(
        self: RequestLogStore, conn: sqlite3.Connection, *, tail: bool = False
    ) -> bool:
        result = real(self, conn, tail=tail)
        if tail:
            steps.append({"tail": _tail(path), "history": _meta(path, _HISTORY)})
        return result

    monkeypatch.setattr(RequestLogStore, "_convert_chunks_step", recording)
    try:
        converted = int(_tail(path).get("converted") or 0)
        for batch in ([100, 101], [110, 111, 112], [120, 121, 122, 123]):
            for index in batch:
                store.enqueue(_record(index))
            converted += len(batch)
            expected = converted
            _wait(
                lambda expected=expected: (
                    int(_tail(path).get("converted") or 0) >= expected
                )
            )
        # The reader returns the same bytes it was given, from the chunks.
        for index in (100, 101, 110, 111, 112, 120, 121, 122, 123):
            stored = store.get_request(f"tail-{index:05d}")
            assert stored is not None
            assert stored["input_text"] == _record(index).input_text
    finally:
        store.close()

    assert len(steps) >= 3
    for step in steps:
        # Not one byte of the finished document moved, at any step.
        assert step["history"] == final
        assert step["tail"] != {}
    document = json.loads(final)
    assert document["chunks"]["through"] == through_at_finish
    assert document["chunks"]["done_at"] == finished["chunks"]["done_at"]
    assert document["done_at"] == finished["done_at"]
    assert document["returned_pages"] == finished["returned_pages"]
    tail = _tail(path)
    assert tail["through"] == _top(path)
    assert tail["converted"] == 9
    assert tail["failed"] == 0
    # Every prompt the tail converted is a chunk list whose address is the
    # stored one, and the set is exactly the prompts written since.
    chunked = _chunked(path)
    for index in (100, 101, 110, 111, 112, 120, 121, 122, 123):
        address = hashlib.sha256(_prompt_bytes(_record(index))).hexdigest()
        assert address in chunked
    assert set(chunked) == _chunked_prompts(path)


def test_the_tail_seeds_its_cursor_from_the_history_and_never_walks_from_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A seed of 0 would re-walk every prompt the history already converted."""
    path = tmp_path / "requests.db"
    _write(path, monkeypatch, [_record(index) for index in range(24)])
    finished = _finish_history(path)
    cursor = int(finished["chunks"]["through"])
    assert cursor == _top(path) > 24
    assert int(finished["chunks"]["converted"]) == 24

    # The log as 8.86.8 left it: no tail document, new prompts written but not
    # converted (that release's tail would have used the history's cursor).
    _delete(path, _TAIL)
    _write(path, monkeypatch, [_record(index) for index in (100, 101, 102, 103)])
    late_top = _top(path)
    assert late_top > cursor

    steps: list[dict[str, Any]] = []
    real = RequestLogStore._convert_chunks_step
    statements: list[str] = []
    real_connect = RequestLogStore._connect

    def traced(self: RequestLogStore) -> sqlite3.Connection:
        conn = real_connect(self)
        conn.set_trace_callback(statements.append)
        return conn

    def recording(
        self: RequestLogStore, conn: sqlite3.Connection, *, tail: bool = False
    ) -> bool:
        result = real(self, conn, tail=tail)
        if tail and not steps:
            steps.append({"tail": _tail(path), "history": _meta(path, _HISTORY)})
        return result

    monkeypatch.setattr(RequestLogStore, "_connect", traced)
    monkeypatch.setattr(RequestLogStore, "_convert_chunks_step", recording)
    # A step small enough that a walk from 0 could not reach the new rows.
    monkeypatch.setattr(request_log_module, "_CHUNKS_STEP_BLOBS", 5)
    store = RequestLogStore(path, max_rows=0)
    try:
        _wait(lambda: bool(steps) and steps[0]["tail"].get("through") == late_top)
    finally:
        store.close()

    first = steps[0]
    # Seeded at the history's cursor: one step reads the four new prompts and
    # nothing else. A seed of 0 would have stopped at rowid 5 of the history.
    assert first["tail"]["through"] == late_top
    assert first["tail"]["converted"] == 4
    assert first["tail"]["failed"] == 0
    assert first["history"] == _meta(path, _HISTORY)
    # The statement counter: one candidate query, then a payload read per new
    # prompt -- and never a payload read at or below the history's cursor,
    # which is what a walk from 0 would have done first.
    candidates = [
        sql
        for sql in statements
        if sql.startswith("SELECT b.rowid, b.sha, b.dict_id FROM body_blobs b")
    ]
    assert candidates
    point_reads = [
        sql
        for sql in statements
        if sql.startswith("SELECT payload FROM body_blobs WHERE rowid =")
    ]
    assert len(point_reads) == 4
    named = {
        int(sql.rsplit(" ", 1)[-1])
        for sql in point_reads
        if sql.rsplit(" ", 1)[-1].isdigit()
    }
    assert named and all(rowid > cursor for rowid in named)
    assert hashlib.sha256(_prompt_bytes(_record(100))).hexdigest() in _chunked(path)
    assert int(_tail(path)["converted"]) == 4


def test_the_seed_reads_the_history_cursor_and_never_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_load_chunk_tail_state``: its own document, else the history's cursor."""
    path = tmp_path / "requests.db"
    _write(path, monkeypatch, [_record(0)])
    with closing(sqlite3.connect(path)) as conn:
        top = int(
            conn.execute("SELECT COALESCE(MAX(rowid), 0) FROM body_blobs").fetchone()[0]
        )
        assert top > 0
        _put(path, _HISTORY, {"chunks": {"through": 41}, "done_at": 1.0})
        seeded = RequestLogStore._load_chunk_tail_state(conn, top=top)
        assert seeded == {
            "through": 41,
            "converted": 0,
            "kept": 0,
            "failed": 0,
            "bytes_before": 0,
            "bytes_after": 0,
        }
        # An unreadable document is seeded from the history too, never from 0.
        _put(path, _TAIL, {"through": "not a number"})
        assert RequestLogStore._load_chunk_tail_state(conn, top=top)["through"] == 41
        # Its own document, once written, is the cursor and the counters.
        _put(path, _TAIL, {"through": 12, "converted": 3, "bytes_after": 7})
        loaded = RequestLogStore._load_chunk_tail_state(conn, top=top)
        assert loaded["through"] == 12
        assert loaded["converted"] == 3
        assert loaded["bytes_after"] == 7
        assert loaded["kept"] == 0
        # No history document at all: nothing is known to be converted, and a
        # log this size is not walked from the start (the tail cannot run
        # before the history is done, so this is the conservative side).
        _delete(path, _TAIL)
        _delete(path, _HISTORY)
        assert RequestLogStore._load_chunk_tail_state(conn, top=top)["through"] == top


def test_a_tail_step_that_dies_half_way_moves_nothing_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The columns, the doc and the index commit together or not at all."""
    path = tmp_path / "requests.db"
    _write(path, monkeypatch, [_record(index) for index in range(8)])
    _finish_history(path)
    # Absent, or the seed a close that reached the tail wrote: either way this
    # must be exactly what is left after a step that dies.
    seed = _tail(path)
    _write(path, monkeypatch, [_record(index) for index in (100, 101, 102, 103)])
    late_top = _top(path)
    with closing(sqlite3.connect(path)) as conn:
        rows_before = conn.execute(
            "SELECT sha, dict_id, payload FROM body_blobs ORDER BY sha"
        ).fetchall()

    real = RequestLogStore._chunked_text
    died = threading.Event()

    def dying(self: RequestLogStore, envelope: bytes, **kw: Any) -> bytes | None:
        if kw.get("local") is not None and not died.is_set():
            died.set()
            raise sqlite3.OperationalError("disk I/O error (simulated)")
        return real(self, envelope, **kw)

    monkeypatch.setattr(RequestLogStore, "_chunked_text", dying)
    store = RequestLogStore(path, max_rows=0)
    try:
        assert died.wait(60)
        time.sleep(0.3)
        # The whole step rolled back: no row and no bookkeeping moved.
        with closing(sqlite3.connect(path)) as conn:
            assert (
                conn.execute(
                    "SELECT sha, dict_id, payload FROM body_blobs ORDER BY sha"
                ).fetchall()
                == rows_before
            )
        assert _tail(path) == seed
        # The next try (after the pause a failed step takes) resumes.
        store._history_retry_at = 0.0
        _wait(lambda: int(_tail(path).get("converted") or 0) >= 4)
    finally:
        store.close()
    tail = _tail(path)
    assert tail["failed"] == 0
    assert tail["through"] == late_top
    chunked = _chunked(path)
    for index in (100, 101, 102, 103):
        address = hashlib.sha256(_prompt_bytes(_record(index))).hexdigest()
        assert address in chunked
    assert set(chunked) == _chunked_prompts(path)


# --------------------------------------------------------------- readout


def test_the_readout_is_the_history_plus_the_tail_and_a_missing_tail_is_zeros(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same numbers the old single document produced, for the same work."""
    template = tmp_path / "template.db"
    _write(template, monkeypatch, [_record(0)])
    history_only = {
        "page_size": 4096,
        "returned_pages": 3,
        "bytes_at_end": 65536,
        "done_at": 1234.5,
        "chunks": {
            "through": 50,
            "end": 50,
            "done_at": 1234.0,
            "converted": 10,
            "kept": 2,
            "failed": 1,
            "bytes_before": 10_000,
            "bytes_after": 1_000,
        },
    }
    plain = dict(history_only)
    plain["chunks"] = dict(history_only["chunks"])
    plain["chunks"]["converted"] = 6
    plain["chunks"]["bytes_before"] = 7_000
    plain["chunks"]["bytes_after"] = 700
    tail = {
        "through": 60,
        "converted": 4,
        "kept": 0,
        "failed": 0,
        "bytes_before": 3_000,
        "bytes_after": 300,
    }

    def readout(path: Path) -> dict[str, Any]:
        """The payload the old code produced for the summed document."""
        store = RequestLogStore(path, max_rows=0, search_index=False)
        try:
            status = store.history_conversion_status()
        finally:
            store.close()
        return status

    # Before the change: one document holding every counter.
    before = tmp_path / "before.db"
    _copy(template, before)
    _put(before, _HISTORY, history_only)
    _delete(before, _TAIL)
    old = readout(before)
    assert old["chunk_store"]["prompts"] == 10
    assert old["state"] == "done" and old["percent"] == 100

    # After: the history holds what it converted, the tail holds the rest.
    split = tmp_path / "split.db"
    _copy(template, split)
    _put(split, _HISTORY, plain)
    _put(split, _TAIL, tail)
    merged = readout(split)
    assert merged == old
    assert merged["chunk_store"]["prompts"] == 10
    assert merged["chunk_store"]["bytes_before"] == 10_000
    assert merged["chunk_store"]["bytes_after"] == 1_000
    assert merged["chunk_store"]["failed"] == 1

    # A log the tail never touched reads exactly as before.
    untouched = tmp_path / "untouched.db"
    _copy(template, untouched)
    _put(untouched, _HISTORY, history_only)
    _delete(untouched, _TAIL)
    assert readout(untouched) == old
    assert readout(untouched)["chunk_store"] == {
        "prompts": 10,
        "bytes_before": 10_000,
        "bytes_after": 1_000,
        "failed": 1,
        "index_bytes": 0,
    }


def test_the_tail_document_never_moves_the_data_mark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A busy log rewrites it every few seconds; derived payloads must survive.

    ``data_mark`` hashes every ``request_log_meta`` value a derived payload was
    built against, except the conversion's own documents (their counters say
    how values are stored, never what they are). The tail's document belongs
    in that set: if it moved the mark, every Analytics payload would be thrown
    away every few seconds on a log that is serving traffic.
    """
    path = tmp_path / "requests.db"
    _write(path, monkeypatch, [_record(index) for index in range(8)])
    _finish_history(path)
    store = RequestLogStore(path, max_rows=0)
    try:
        store.enqueue(_record(100))
        _wait(lambda: int(_tail(path).get("converted") or 0) >= 1)
        mark = store.data_mark()
        document = _tail(path)
        _put(path, _TAIL, {**document, "converted": 999, "bytes_after": 123_456})
        assert store.data_mark() == mark
        # And the history document has always been in that set.
        history = _history(path)
        _put(path, _HISTORY, {**history, "returned_pages": 12})
        assert store.data_mark() == mark
    finally:
        store.close()


def test_a_finished_history_document_reads_as_done_for_an_older_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The document this release leaves is the one an older release reads."""
    path = tmp_path / "requests.db"
    _write(path, monkeypatch, [_record(index) for index in range(8)])
    _finish_history(path)
    finished = _meta(path, _HISTORY)
    assert finished is not None
    store = RequestLogStore(path, max_rows=0)
    try:
        for index in (100, 110):
            store.enqueue(_record(index))
        _wait(lambda: int(_tail(path).get("converted") or 0) >= 2)
    finally:
        store.close()
    assert _meta(path, _HISTORY) == finished
    document = json.loads(finished)
    # What 7.93.0's reader made of it: done, 100 %, never reopened.
    status = request_log_module._history_status(document)
    assert status == {
        "state": "done",
        "phase": None,
        "percent": 100,
        "returned_bytes": document["returned_pages"] * document["page_size"],
    }
    assert "reopened_for" not in document
    assert "chunk_tail" not in finished
    assert all(
        document[name]["done_at"] is not None
        for name in request_log_module._HISTORY_PHASES
    )


# ---------------------------------------------------------- clean shutdown


def test_a_graceful_close_with_the_tail_active_writes_the_clean_shutdown_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tail cannot block the claim: it holds no debt and a step is bounded.

    The claim is consumed at every start and written only at a graceful stop,
    so its absence mid-run says nothing. This drives one close with the tail
    live -- a seeded document, one prompt already converted and one written but
    not yet converted at the moment of the stop -- and the claim must exist.
    """
    path = tmp_path / "requests.db"
    _write(path, monkeypatch, [_record(index) for index in range(12)])
    _finish_history(path)
    store = RequestLogStore(path, max_rows=0)
    try:
        store.enqueue(_record(100))
        _wait(lambda: int(_tail(path).get("converted") or 0) >= 1)
        assert int(_tail(path)["through"]) > 0
        # The startup sweep has been paid and nothing is owed: the precondition
        # the claim's own rules describe, not something this test arranged.
        _wait(
            lambda: (
                store._sweep_plan == []
                and not store._startup_sweeps_owed
                and not store._full_sweeps_owed
            )
        )
        # One more prompt written behind the tail's back: its body is in the
        # log when the claim is made, and the tail never gets to it.
        store.enqueue(_record(101))
        time.sleep(0.05)
    finally:
        store.close()

    assert int(_tail(path)["converted"]) >= 1
    raw = _meta(path, "clean_shutdown_v1")
    assert raw is not None, "a graceful close with the tail active made no claim"
    claim = json.loads(raw)
    assert claim["v"] == 1
    assert isinstance(claim["session"], int)
    assert claim["watermarks"]["requests"] == _top_requests(path)
    # The tail's own document is still there and still the tail's.
    assert _tail(path)["through"] > 0


def _top_requests(path: Path) -> Any:
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute("SELECT MAX(rowid) FROM requests").fetchone()[0]
