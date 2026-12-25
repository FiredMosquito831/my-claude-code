"""The request log's search index (7.92.0): exactly the scan's rows, from an index.

Every search the index answers must return exactly the rows the scan of the
stored bodies returns (``_where`` + ``fcc_bodies_match``), in the same order,
however much of the log the index covers. These tests hold that on a log
written through the real writer, for each matching rule the scan has
(INVESTIGATION-REQUEST-LOG-SEARCH.md §5.4), and through every way the index
is written or emptied: at write time, by the build, by the catch-up of bodies
an older version wrote, by retention and by Clear log.
"""

import hashlib
import json
import queue
import random
import shutil
import sqlite3
import sys
import threading
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from my_claude_code.core import request_log as rl
from my_claude_code.core import request_search as rs
from my_claude_code.core.request_log import (
    _BODY_FIELDS,
    RequestLogStore,
    RequestRecord,
    pack_fields,
    search_units,
    searchable_text,
    unpack_bodies,
)
from tests.support.search_log import (
    CORPUS,
    build_bulk_search_log,
    build_search_log,
    old_search_index_coverage,
    settle_search_index,
)

FILTER_NAMES = (
    "provider",
    "model",
    "status",
    "endpoint",
    "key",
    "since",
    "until",
    "local",
    "harness",
    "session",
    "folder",
    "exit",
)
FILTER_SETS: tuple[dict[str, Any], ...] = (
    {"local": "hide"},
    {"local": "all"},
    {"local": "hide", "status": "error"},
    {"local": "hide", "provider": "zen"},
)
EXTRA_TERMS = (
    "eadm",
    "a.b",
    "a-b",
    "ok",
    "id",
    "日本",
    "naïve",
    "100%",
    "qa",
    "TOOLU_",
    "pytest",
    "app.py",
    "\\",
    "u0103",
    "Ăsta",
    "ĂSTA",
    "too\u3000long",
)


def _filters(**chosen: Any) -> dict[str, Any]:
    filters: dict[str, Any] = dict.fromkeys(FILTER_NAMES)
    filters.update(chosen)
    return filters


def scan_rows(store: RequestLogStore, q: str, **chosen: Any) -> list[tuple[int, float]]:
    """The scan's rows, newest first, as ``match_rows`` read them before 7.92.0."""

    conn = store._connect()
    try:
        return list(store._match_rows_pass(conn, q, _filters(**chosen)))
    finally:
        conn.close()


def index_rows(
    store: RequestLogStore, q: str, **chosen: Any
) -> list[tuple[int, float]]:
    return list(store.match_rows(q=q, **_filters(**chosen)))


@pytest.fixture
def force_index(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Use the index for every row past the first, whatever the planner prices.

    Returns a list that grows by one for every search the index prepared, so a
    test can show the index -- not the scan -- gave the answer.
    """

    monkeypatch.setattr(rl, "_SEARCH_SCAN_FIRST_ROWS", 0)
    monkeypatch.setattr(rl, "_SEARCH_COST_PASS_ROW", -1.0)
    monkeypatch.setattr(rl, "_SEARCH_SCAN_SECONDS_MIN", -1.0)
    prepared: list[int] = []
    original = rs.SearchIndex.prepare

    def counting(
        self: rs.SearchIndex, conn: sqlite3.Connection, plans: Any, **kw: Any
    ) -> Any:
        tables = original(self, conn, plans, **kw)
        prepared.append(len(plans))
        return tables

    monkeypatch.setattr(rs.SearchIndex, "prepare", counting)
    return prepared


def _wait(predicate: Any, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


def _index_conn(store: RequestLogStore) -> sqlite3.Connection:
    """The index file, opened without ever creating it."""

    assert store._search is not None
    return sqlite3.connect(store._search.path.as_uri() + "?mode=rw", uri=True)


def _indexed_keys(store: RequestLogStore) -> set[str]:
    """Addresses (hex) of the blobs the index holds; none before the file exists."""

    try:
        conn = _index_conn(store)
    except sqlite3.OperationalError:
        return set()
    try:
        return {bytes(row[0]).hex() for row in conn.execute("SELECT sha FROM blobs")}
    except sqlite3.OperationalError:
        return set()
    finally:
        conn.close()


def _log_blobs(store: RequestLogStore, below: int | None = None) -> set[str]:
    """Addresses of the blobs the log holds (with a rowid under ``below``)."""

    conn = store._connect()
    try:
        return {
            str(row[0])
            for row in conn.execute(
                "SELECT sha FROM body_blobs WHERE rowid < ?",
                (below if below is not None else 2**62,),
            )
        }
    finally:
        conn.close()


def _record(index: int, ts: float, **body: Any) -> RequestRecord:
    return RequestRecord(
        id=f"rec-{index:05d}",
        ts_epoch=ts,
        endpoint="/v1/messages",
        protocol="anthropic",
        requested_model="claude-opus-4-1",
        provider="zen",
        resolved_model="big-pickle",
        status="success",
        **body,
    )


def _write(path: Path, records: list[RequestRecord], **options: Any) -> None:
    store = RequestLogStore(
        path, max_rows=0, queue_max_size=len(records) + 10, **options
    )
    for record in records:
        store.enqueue(record)
    store.close()


def _assert_identical(store: RequestLogStore, terms: Any) -> int:
    checked = 0
    for q in terms:
        for chosen in FILTER_SETS:
            expected = scan_rows(store, q, **chosen)
            assert index_rows(store, q, **chosen) == expected, (q, chosen)
            reads: list[float] = []
            got = list(
                store.match_rows(q=q, **_filters(**chosen), on_read=reads.append)
            )
            assert got == expected, (q, chosen, "on_read")
            checked += 1
    return checked


# ---------------------------------------------------------------- chunking


def test_chunks_end_after_a_newline_and_rejoin_to_the_text() -> None:
    rng = random.Random(3)
    lines = [
        "".join(rng.choice("abcdefgh  →ș") for _ in range(rng.randint(0, 160)))
        for _ in range(4000)
    ]
    data = "\n".join(lines).encode("utf-8")
    chunks = rs.cut_chunks(data)
    assert b"".join(chunks) == data
    assert len(chunks) > 20
    for chunk in chunks[:-1]:
        assert chunk.endswith(b"\n")
        assert len(chunk) >= rs.CHUNK_MIN_BYTES


def test_a_growing_text_keeps_every_chunk_but_its_last() -> None:
    rng = random.Random(5)
    text = "\n".join(f"line {n} {rng.random()}" for n in range(3000)).encode()
    first = rs.cut_chunks(text)
    grown = rs.cut_chunks(text + b"\nmore lines\n" * 400)
    assert grown[: len(first) - 1] == first[:-1]


def test_a_single_long_line_is_never_cut() -> None:
    line = b"x" * (rs.CHUNK_MAX_BYTES * 2)
    assert rs.cut_chunks(line + b"\nend") == [line + b"\n", b"end"]


def test_plan_terms_folds_like_the_scan_and_routes_short_words_to_tests() -> None:
    plans = rs.plan_terms("README readme Abc ab é\x00x Ăsta")
    probes = [plan.probe for plan in plans]
    assert probes == [
        b"readme",
        b"abc",
        b"ab",
        "é\x00x".encode(),
        "Ăsta".encode(),
    ]
    by_probe = {plan.probe: plan for plan in plans}
    assert by_probe[b"abc"].exact
    assert by_probe[b"abc"].grams == ("abc",)
    assert by_probe[b"ab"].grams == ()
    assert by_probe["é\x00x".encode()].grams == ()
    assert not by_probe[b"readme"].exact
    assert by_probe[b"readme"].grams == ("adm", "dme", "ead", "rea")


# ------------------------------------------------------- what is indexed


def test_search_fields_are_the_body_fields_in_order() -> None:
    assert tuple(short for short, _name in _BODY_FIELDS) == rs.SEARCH_FIELDS


def test_units_hold_exactly_the_text_the_scan_reads() -> None:
    rng = random.Random(11)
    alphabet = 'abcAB ș\nĂ→"\\\x00x{}:,'
    for _ in range(300):
        values: dict[str, Any] = {}
        if rng.random() < 0.8:
            values["input_text"] = "".join(
                rng.choice(alphabet) for _ in range(rng.randint(0, 60))
            )
        if rng.random() < 0.7:
            values["output_text"] = "".join(
                rng.choice(alphabet) for _ in range(rng.randint(0, 30))
            )
        if rng.random() < 0.4:
            values["thinking_text"] = "".join(rng.choice(alphabet) for _ in range(20))
        if rng.random() < 0.5:
            values["tool_calls"] = [
                {
                    "id": "toolu_x",
                    "name": "Bash",
                    "input": {"command": "ls C:\\a", "n": 3},
                }
            ]
        raw = pack_fields(values, _BODY_FIELDS)
        read = search_units(raw, True)
        assert read is not None
        _fields, units = read
        haystack = (
            searchable_text(unpack_bodies(raw)).encode("utf-8", "surrogatepass").lower()
        )
        folded = [
            text.encode("utf-8", "surrogatepass").lower() for text in units.values()
        ]
        for _ in range(20):
            start = rng.randint(0, max(0, len(haystack) - 1))
            probe = haystack[start : start + rng.randint(1, 6)]
            for word in probe.split():
                assert (word in haystack) == any(word in text for text in folded)


def test_units_refuse_what_the_scan_reads_another_way() -> None:
    canonical = pack_fields({"input_text": "héllo"}, _BODY_FIELDS)
    assert search_units(canonical, True) == (1, {0: "héllo"})
    # Raw UTF-8, as an older writer could have stored it: the scan's byte
    # pre-filter reads it differently, so the index leaves it to the scan.
    assert search_units('{"i":"héllo"}'.encode(), True) is None
    assert search_units(b'{"i": "x"}', True) is None
    assert search_units(b"not json", True) is None
    assert search_units(b"[1]", True) is None
    # A field present with no text still hides the reply blob's field.
    assert search_units(pack_fields({"input_text": ""}, _BODY_FIELDS), True) == (1, {})


# ------------------------------------------------------- identity, end to end


def test_the_index_answers_every_search_exactly_like_the_scan(
    tmp_path: Path, force_index: list[int]
) -> None:
    store, _times = build_search_log(tmp_path / "requests.db", rows=600, seed=21)
    assert store.search_index_coverage() == {"rows": 600, "covered": 600}
    checked = _assert_identical(store, (*CORPUS, *EXTRA_TERMS))
    assert checked == (len(CORPUS) + len(EXTRA_TERMS)) * len(FILTER_SETS)
    assert len(force_index) >= checked // 2


@pytest.mark.parametrize("factor", [0, 10**9], ids=["forward", "links"])
def test_both_ways_from_chunks_to_blobs_answer_like_the_scan(
    tmp_path: Path, force_index: list[int], monkeypatch: pytest.MonkeyPatch, factor: int
) -> None:
    """All time, every word, through the links of its chunks and forward."""

    monkeypatch.setattr(rs, "_FORWARD_FACTOR", factor)
    store, _times = build_search_log(tmp_path / "requests.db", rows=400, seed=27)
    for q in (*CORPUS, *EXTRA_TERMS):
        assert index_rows(store, q, local="all") == scan_rows(store, q, local="all"), q
    assert force_index


def test_a_window_looked_up_through_its_own_blobs_answers_like_the_scan(
    tmp_path: Path, force_index: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every window reads only the blobs its own rows name (``scope``)."""

    monkeypatch.setattr(rl, "_SEARCH_SCOPE_SHARE", 2.0)
    scopes: list[int] = []
    real_window = RequestLogStore._search_window

    def recording(
        conn: sqlite3.Connection, where: str, args: Any
    ) -> tuple[set[int], int]:
        keys, uncovered = real_window(conn, where, args)
        scopes.append(len(keys))
        return keys, uncovered

    monkeypatch.setattr(RequestLogStore, "_search_window", staticmethod(recording))
    store, times = build_search_log(tmp_path / "requests.db", rows=500, seed=33)
    newest = max(times)
    for since in (None, newest - 3 * 86400, newest - 20 * 86400):
        for q in (*CORPUS, "e", "ok"):
            for chosen in FILTER_SETS:
                window = {**chosen, "since": since}
                assert index_rows(store, q, **window) == scan_rows(
                    store, q, **window
                ), (
                    q,
                    window,
                )
    assert scopes
    assert force_index


def test_a_window_mixing_covered_and_uncovered_rows_answers_like_the_scan(
    tmp_path: Path, force_index: list[int]
) -> None:
    store, _times = build_search_log(tmp_path / "requests.db", rows=500, seed=4)
    conn = _index_conn(store)
    keys = [int(row[0]) for row in conn.execute("SELECT key FROM blobs ORDER BY key")]
    with conn:
        conn.executemany(
            "DELETE FROM blobs WHERE key = ?", [(key,) for key in keys[::2]]
        )
    conn.close()
    coverage = store.search_index_coverage()
    assert coverage is not None
    assert 0 < coverage["covered"] < coverage["rows"]
    _assert_identical(store, CORPUS)
    assert force_index


def _count_prepare(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    prepared: list[int] = []
    original = rs.SearchIndex.prepare

    def counting(
        self: rs.SearchIndex, conn: sqlite3.Connection, plans: Any, **kw: Any
    ) -> Any:
        prepared.append(len(plans))
        return original(self, conn, plans, **kw)

    monkeypatch.setattr(rs.SearchIndex, "prepare", counting)
    return prepared


def test_a_window_within_its_first_rows_is_the_scans_own_statement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No index file is opened, nor any query added, for a window of few rows."""

    store, _times = build_search_log(tmp_path / "requests.db", rows=120, seed=11)
    attached: list[int] = []
    original = rs.SearchIndex.attach

    def counting(self: rs.SearchIndex, conn: sqlite3.Connection) -> bool:
        attached.append(1)
        return original(self, conn)

    monkeypatch.setattr(rs.SearchIndex, "attach", counting)
    assert rl._SEARCH_SCAN_FIRST_ROWS >= 120
    _assert_identical(store, CORPUS[:10])
    assert attached == []


def test_the_rest_of_a_pass_starts_below_the_last_timestamp_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, force_index: list[int]
) -> None:
    """A read limit inside a run of equal timestamps reads the whole run first.

    Every row once, none twice, in the scan's order: the first statement
    finishes the timestamp it stopped in, and the rest is strictly older.
    """

    path = tmp_path / "requests.db"
    _write(
        path,
        [
            _record(
                index,
                1000.0 + index // 7,
                input_text=f"row {index} " + ("needle" if index % 3 else "hay"),
                output_text="reply",
            )
            for index in range(60)
        ],
    )
    store = RequestLogStore(path, max_rows=0)
    store.close()
    for first in (1, 10, 13, 14, 59, 60):
        monkeypatch.setattr(rl, "_SEARCH_SCAN_FIRST_ROWS", first)
        for q in ("needle", "hay", "row", "zqxjvkw"):
            for chosen in ({"local": "all"}, {"local": "all", "since": 1004.0}):
                expected = scan_rows(store, q, **chosen)
                assert index_rows(store, q, **chosen) == expected, (first, q, chosen)
                reads: list[float] = []
                got = list(
                    store.match_rows(q=q, **_filters(**chosen), on_read=reads.append)
                )
                assert got == expected, (first, q, chosen, "on_read")
                # Every row of the window is read exactly once.
                assert len(reads) == (60 if "since" not in chosen else 60 - 28)
    assert force_index


def test_a_build_under_way_leaves_a_mostly_uncovered_window_to_the_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rows the index lacks cost the scan either way: too many, and the scan answers."""

    monkeypatch.setattr(rl, "_SEARCH_SCAN_FIRST_ROWS", 0)
    monkeypatch.setattr(rl, "_SEARCH_SCAN_SECONDS_MIN", 0.0)
    prepared = _count_prepare(monkeypatch)
    store, _times = build_search_log(
        tmp_path / "requests.db", rows=320, seed=5, inline_share=0.0
    )
    for q in ("zqxjvkw", CORPUS[0]):
        assert index_rows(store, q, local="all") == scan_rows(store, q, local="all")
    assert prepared, "a fully covered log is answered from the index"
    prepared.clear()
    conn = _index_conn(store)
    keys = [int(row[0]) for row in conn.execute("SELECT key FROM blobs ORDER BY key")]
    with conn:
        conn.executemany(
            "DELETE FROM blobs WHERE key = ?",
            [(key,) for number, key in enumerate(keys) if number % 10],
        )
    conn.close()
    coverage = store.search_index_coverage()
    assert coverage is not None
    assert coverage["covered"] < coverage["rows"] * 0.2
    for q in ("zqxjvkw", CORPUS[0]):
        for chosen in (
            {"local": "all"},
            {"local": "all", "since": sorted(_times)[192]},
        ):
            assert index_rows(store, q, **chosen) == scan_rows(store, q, **chosen)
    assert prepared == []


def test_a_words_postings_are_priced_whole_for_a_small_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A common trigram's postings are read whole, however few rows the window has."""

    monkeypatch.setattr(rl, "_SEARCH_SCAN_FIRST_ROWS", 0)
    monkeypatch.setattr(rl, "_SEARCH_SCAN_SECONDS_MIN", 0.0)
    prepared = _count_prepare(monkeypatch)
    store, times = build_search_log(
        tmp_path / "requests.db", rows=320, seed=6, inline_share=0.0
    )
    since = sorted(times)[288]  # 32 of 320 rows: a tenth of the log, scoped
    postings = {"count": 0}
    original = rs.SearchIndex.estimate

    def estimate(
        self: rs.SearchIndex, conn: sqlite3.Connection, plans: Any, **kw: Any
    ) -> Any:
        return {**original(self, conn, plans, **kw), "postings": postings["count"]}

    monkeypatch.setattr(rs.SearchIndex, "estimate", estimate)
    q = "zqx"
    assert index_rows(store, q, local="all", since=since) == scan_rows(
        store, q, local="all", since=since
    )
    assert prepared, "no postings to read: the index answers"
    prepared.clear()
    # 100,000 postings: 80 ms to read, against a 17 ms budget for 32 rows
    # (scaled by the window's tenth they would look like 8 ms).
    postings["count"] = 100_000
    assert index_rows(store, q, local="all", since=since) == scan_rows(
        store, q, local="all", since=since
    )
    assert prepared == []


def test_pricing_stops_reading_counts_once_the_postings_pass_the_budget(
    tmp_path: Path,
) -> None:
    """A trigram's count is read through its postings: past the budget, no more."""

    path = tmp_path / "requests.db"
    _write(path, [_record(1, 1000.0, input_text="alpha gamma", output_text="ok")])
    store = RequestLogStore(path, max_rows=0)
    store.close()
    assert store._search is not None
    conn = store._connect()
    try:
        assert store._search.attach(conn)
        plans = rs.plan_terms("alpha gamma")
        whole = store._search.estimate(conn, plans)
        capped = store._search.estimate(conn, plans, max_postings=0)
    finally:
        conn.close()
    assert whole["postings"] == 6  # alp lph pha gam amm mma, one chunk each
    assert capped["postings"] == 1  # the first trigram passed the budget
    assert whole["chunks"] >= 1


def test_a_build_says_how_long_it_has_left_only_after_running_a_while(
    tmp_path: Path,
) -> None:
    store, _times = build_search_log(tmp_path / "requests.db", rows=40, seed=3)
    now = time.time()
    running = {
        "state": "running",
        "started_at": now - 600,
        "total": 1_000,
        "done": 500,
        "session_done": 3,
    }
    with store._search_lock:
        store._search_build = {**running, "session_started": now - 2}
    status = store.search_index_status()
    assert status["percent"] == 50.0
    assert status["eta_seconds"] is None
    with store._search_lock:
        store._search_build = {
            **running,
            "session_started": now - 60,
            "session_done": 100,
        }
    status = store.search_index_status()
    assert status["eta_seconds"] == pytest.approx(300, rel=0.05)


def test_an_entry_under_another_address_is_never_answered_from_the_index(
    tmp_path: Path, force_index: list[int]
) -> None:
    store, _times = build_search_log(tmp_path / "requests.db", rows=300, seed=8)
    conn = _index_conn(store)
    with conn:
        # Every entry now names a content address the log does not hold.
        conn.execute("UPDATE blobs SET sha = randomblob(32)")
    conn.close()
    assert store.search_index_coverage() == {"rows": 300, "covered": 60}
    _assert_identical(store, CORPUS[:8])


def test_bodies_moved_to_other_rowids_stay_covered(
    tmp_path: Path, force_index: list[int]
) -> None:
    store, _times = build_search_log(tmp_path / "requests.db", rows=200, seed=12)
    conn = store._connect()
    with conn:
        # What a VACUUM, a copy or a later storage change may do: the same
        # bodies, under other rowids.
        conn.execute(
            "INSERT INTO body_blobs (rowid, sha, dict_id, payload)"
            " SELECT rowid + 1000000, sha || '-', dict_id, payload FROM body_blobs"
        )
        conn.execute("DELETE FROM body_blobs WHERE rowid < 1000000")
        conn.execute("UPDATE body_blobs SET sha = substr(sha, 1, 64)")
    conn.close()
    assert store.search_index_coverage() == {"rows": 200, "covered": 200}
    _assert_identical(store, CORPUS[:8])
    assert force_index


def test_without_the_index_file_every_search_is_the_scan(tmp_path: Path) -> None:
    store, _times = build_search_log(tmp_path / "requests.db", rows=200, seed=2)
    assert store._search is not None
    store._search.path.unlink()
    for name in ("-wal", "-shm"):
        store._search.path.with_name(store._search.path.name + name).unlink(
            missing_ok=True
        )
    _assert_identical(store, CORPUS[:6])
    assert not store._search.path.exists()


# ------------------------------------------------------- the §5.4 rules


def test_rule_1_every_word_split_on_any_whitespace(
    tmp_path: Path, force_index: list[int]
) -> None:
    path = tmp_path / "requests.db"
    _write(
        path,
        [
            _record(1, 1000.0, input_text="the answer was too long for it"),
            _record(2, 1001.0, input_text="long story", output_text="too bad"),
            _record(3, 1002.0, input_text="only too here"),
        ],
    )
    store = RequestLogStore(path, max_rows=0)
    store.close()
    for q in ("too long", "too\u3000long", "  too\tlong ", "long too", "too"):
        assert index_rows(store, q, local="all") == scan_rows(store, q, local="all")
    assert {row for row, _ts in index_rows(store, "too long", local="all")} == {1, 2}


def test_rule_2_case_folds_plain_letters_only(
    tmp_path: Path, force_index: list[int]
) -> None:
    path = tmp_path / "requests.db"
    _write(
        path,
        [
            _record(1, 1000.0, input_text="Ăsta e mesajul README"),
            _record(2, 1001.0, input_text="ăsta e bun readme"),
            _record(3, 1002.0, input_text="ĂSTA STA"),
        ],
    )
    store = RequestLogStore(path, max_rows=0)
    store.close()
    expected = {
        "ăsta": {2},
        "Ăsta": {1, 3},
        "ĂSTA": {1, 3},
        "readme": {1, 2},
        "ReadMe": {1, 2},
    }
    for q, rows in expected.items():
        got = index_rows(store, q, local="all")
        assert got == scan_rows(store, q, local="all")
        assert {row for row, _ts in got} == rows, q


def test_rule_3_tool_call_strings_reply_and_reasoning_are_searched(
    tmp_path: Path, force_index: list[int]
) -> None:
    path = tmp_path / "requests.db"
    tools = [
        {
            "id": "toolu_abc123",
            "name": "BashTool",
            "input": {"command": "rg needle C:\\x"},
        }
    ]
    _write(
        path,
        [
            _record(1, 1000.0, input_text="plain", tool_calls=tools),
            _record(2, 1001.0, input_text="plain", output_text="reply-only-word"),
            _record(3, 1002.0, input_text="plain", thinking_text="thought-only-word"),
            _record(4, 1003.0, input_text="command name id input"),
        ],
    )
    store = RequestLogStore(path, max_rows=0)
    store.close()
    expected = {
        "toolu_abc": {1},
        "BashTool": {1},
        "needle": {1},
        "C:\\x": {1},
        "reply-only": {2},
        "thought-only": {3},
        "command": {4},
    }
    for q, rows in expected.items():
        got = index_rows(store, q, local="all")
        assert got == scan_rows(store, q, local="all")
        assert {row for row, _ts in got} == rows, q


def test_rule_4_a_word_never_spans_two_fields(
    tmp_path: Path, force_index: list[int]
) -> None:
    path = tmp_path / "requests.db"
    _write(
        path,
        [
            _record(
                1,
                1000.0,
                input_text="ends with foo",
                output_text="bar starts here",
                tool_calls=[{"a": "abc", "b": "def"}],
            ),
        ],
    )
    store = RequestLogStore(path, max_rows=0)
    store.close()
    for q, found in (
        ("foobar", False),
        ("foo", True),
        ("abcdef", False),
        ("abc", True),
    ):
        got = index_rows(store, q, local="all")
        assert got == scan_rows(store, q, local="all")
        assert bool(got) is found, q


def test_rule_5_quotes_backslashes_and_control_characters(
    tmp_path: Path, force_index: list[int]
) -> None:
    path = tmp_path / "requests.db"
    _write(
        path,
        [
            _record(1, 1000.0, input_text='say "hi" to C:\\Users\\dev and tab\there'),
            _record(2, 1001.0, input_text="say hi to C:/Users/dev"),
        ],
    )
    store = RequestLogStore(path, max_rows=0)
    store.close()
    for q, rows in (
        ('"hi"', {1}),
        ('"hi', {1}),
        ("C:\\Users\\dev", {1}),
        ("\\", {1}),
        ("C:/Users", {2}),
    ):
        answered = len(force_index)
        got = index_rows(store, q, local="all")
        # The index itself answered: a quote reached the trigram query escaped.
        assert len(force_index) == answered + 1, q
        assert got == scan_rows(store, q, local="all")
        assert {row for row, _ts in got} == rows, q


def test_a_word_across_the_first_kilobyte_is_found(
    tmp_path: Path, force_index: list[int]
) -> None:
    # One long line: a chunk never ends inside a line, so no word is cut.
    text = "a" * 1015 + " straddling-word " + "b" * 2000
    path = tmp_path / "requests.db"
    _write(path, [_record(1, 1000.0, input_text=text)])
    store = RequestLogStore(path, max_rows=0)
    store.close()
    for q in ("straddling-word", "aaa straddling", "word bbb"):
        got = index_rows(store, q, local="all")
        assert got == scan_rows(store, q, local="all")
        assert [row for row, _ts in got] == [1], q


def test_rule_6_inline_rows_keep_their_like_wildcards(
    tmp_path: Path, force_index: list[int]
) -> None:
    path = tmp_path / "requests.db"
    _write(
        path, [_record(1, 1000.0, input_text="inline abc 100x")], compress_bodies=False
    )
    _write(path, [_record(2, 1001.0, input_text="stored abc 100x")])
    store = RequestLogStore(path, max_rows=0)
    store.close()
    # ``_`` and ``%`` are LIKE wildcards on inline rows only, as before.
    for q, rows in (("a_c", {1}), ("100%", {1}), ("abc", {1, 2})):
        got = index_rows(store, q, local="all")
        assert got == scan_rows(store, q, local="all")
        assert {row for row, _ts in got} == rows, q


def test_rule_7_the_prompt_blob_hides_a_reply_blob_field_of_the_same_name(
    tmp_path: Path, force_index: list[int]
) -> None:
    path = tmp_path / "requests.db"
    _write(
        path,
        [
            _record(1, 1000.0, input_text="current prompt", output_text="reply"),
            _record(2, 1001.0, input_text="other prompt", output_text="reply two"),
        ],
    )
    # A reply blob from before the prompt had its own blob also carries one:
    # the prompt blob's wins, so its old prompt must not be found.
    combined = pack_fields(
        {"input_text": "stale-prompt-word", "output_text": "combined-reply-word"},
        _BODY_FIELDS,
    )
    store = RequestLogStore(path, max_rows=0)
    store.close()
    conn = store._connect()
    with conn:
        dict_id, payload = store._compress_packed(combined)
        sha = hashlib.sha256(combined).hexdigest()
        conn.execute(
            "INSERT INTO body_blobs (sha, dict_id, payload) VALUES (?, ?, ?)",
            (sha, dict_id, payload),
        )
        conn.execute(
            "UPDATE request_bodies SET sha = ? WHERE request_id = 'rec-00001'", (sha,)
        )
    conn.close()
    store = RequestLogStore(path, max_rows=0)
    store.request_search_index_build()
    _wait(lambda: store.search_index_status()["state"] == "done")
    store.close()
    for q, rows in (
        ("stale-prompt-word", set()),
        ("combined-reply-word", {1}),
        ("current", {1}),
        ("prompt", {1, 2}),
    ):
        got = index_rows(store, q, local="all")
        assert got == scan_rows(store, q, local="all")
        assert {row for row, _ts in got} == rows, q
    assert force_index


def test_rule_8_nul_and_lone_surrogates_are_tested_not_trusted(
    tmp_path: Path, force_index: list[int]
) -> None:
    path = tmp_path / "requests.db"
    _write(
        path,
        [
            _record(1, 1000.0, input_text="a\x00bc then abc"),
            _record(2, 1001.0, input_text="a\x00bc only"),
            _record(3, 1002.0, input_text="lone \ud800 surrogate xy"),
            _record(4, 1003.0, input_text="ok"),
        ],
    )
    store = RequestLogStore(path, max_rows=0)
    store.close()
    conn = _index_conn(store)
    tested = conn.execute("SELECT COUNT(*) FROM chunks WHERE flags != 0").fetchone()[0]
    conn.close()
    assert tested >= 3
    for q, rows in (
        ("abc", {1}),
        ("a\x00bc", {1, 2}),
        ("xy", {3}),
        ("ok", {4}),
        ("o", {2, 3, 4}),
    ):
        got = index_rows(store, q, local="all")
        assert got == scan_rows(store, q, local="all")
        assert {row for row, _ts in got} == rows, q


def test_rule_10_the_index_holds_the_capped_text(
    tmp_path: Path, force_index: list[int]
) -> None:
    path = tmp_path / "requests.db"
    # 120 characters are stored: the edge word ends at character 120, the
    # tail word starts after it.
    text = "head-word " + "filler line\n" * 8 + "x" * 5 + "edge-word" + " tail-word"
    assert text.index("edge-word") + len("edge-word") == 120
    _write(path, [_record(1, 1000.0, input_text=text)], text_max_chars=120)
    store = RequestLogStore(path, max_rows=0)
    store.close()
    for q, found in (("head-word", True), ("edge-word", True), ("tail-word", False)):
        got = index_rows(store, q, local="all")
        assert got == scan_rows(store, q, local="all")
        assert bool(got) is found, q


# ------------------------------------------------------- how it is written


def test_new_rows_are_indexed_as_they_are_written(tmp_path: Path) -> None:
    path = tmp_path / "requests.db"
    store = RequestLogStore(path, max_rows=0)
    store.enqueue(_record(1, 1000.0, input_text="first prompt", output_text="answer"))
    store.close()
    conn = store._connect()
    blob_keys = {str(row[0]) for row in conn.execute("SELECT sha FROM body_blobs")}
    conn.close()
    assert _indexed_keys(store) == blob_keys
    assert store.search_index_status()["written"]["blobs"] == len(blob_keys)


def test_an_index_failure_never_costs_a_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(rs.SearchIndex, "add", broken)
    path = tmp_path / "requests.db"
    store = RequestLogStore(path, max_rows=0)
    store.enqueue(_record(1, 1000.0, input_text="kept anyway"))
    store.close()
    assert [row for row, _ts in scan_rows(store, "kept", local="all")] == [1]
    assert index_rows(store, "kept", local="all") == scan_rows(
        store, "kept", local="all"
    )


# Since 7.93.0 the history conversion indexes every older prompt it stores as
# chunks (that is where their chunks live); replies, reasoning and tool calls
# of older requests are still indexed only by the build. These tests are about
# the build, so the conversion's chunk part is off in them.
@pytest.mark.usefixtures("no_prompt_chunk_store")
def test_history_is_indexed_only_when_the_build_is_asked_for(
    tmp_path: Path, force_index: list[int]
) -> None:
    path = tmp_path / "requests.db"
    _write(
        path,
        [
            _record(n, 1000.0 + n, input_text=f"old prompt {n} too long")
            for n in range(40)
        ],
        search_index=False,
    )
    store = RequestLogStore(path, max_rows=0)
    # Nothing is indexed by itself: everything already logged is history.
    time.sleep(0.6)
    assert _indexed_keys(store) == set()
    assert store.search_index_status()["state"] == "idle"
    store.request_search_index_build()
    _wait(lambda: store.search_index_status()["state"] == "done")
    status = store.search_index_status()
    assert status["percent"] == 100.0
    assert status["done"] == status["total"]
    store.close()
    assert store.search_index_coverage() == {"rows": 40, "covered": 40}
    _assert_identical(store, ("too long", "prompt", "1", "zq"))


@pytest.mark.usefixtures("no_prompt_chunk_store")
def test_a_build_continues_after_a_restart_from_where_it_stopped(
    tmp_path: Path,
) -> None:
    path = tmp_path / "requests.db"
    _write(
        path,
        [_record(n, 1000.0 + n, input_text=f"prompt number {n}") for n in range(60)],
        search_index=False,
    )
    store = RequestLogStore(path, max_rows=0)
    store.close()
    conn = store._connect()
    keys = sorted(int(row[0]) for row in conn.execute("SELECT rowid FROM body_blobs"))
    conn.close()
    middle = keys[len(keys) // 2]
    # A build that stopped half-way: its saved cursor is the lowest key reached.
    sconn = _index_conn(store)
    with sconn:
        sconn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('build', ?)",
            (
                json.dumps(
                    {
                        "state": "running",
                        "started_at": 1.0,
                        "cursor": middle,
                        "total": len(keys),
                        "done": len(keys) - keys.index(middle),
                        "indexed": 0,
                    }
                ),
            ),
        )
    sconn.close()
    store = RequestLogStore(path, max_rows=0)
    assert store.search_index_status()["state"] == "running"
    _wait(lambda: store.search_index_status()["state"] == "done")
    store.close()
    # It continued below the cursor and never went back above it.
    assert _indexed_keys(store) == _log_blobs(store, below=middle)
    assert store.search_index_status()["done"] == len(keys)


@pytest.mark.usefixtures("no_prompt_chunk_store")
def test_pause_stops_the_build_and_continue_resumes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "requests.db"
    _write(
        path,
        [_record(n, 1000.0 + n, input_text=f"prompt {n}") for n in range(30)],
        search_index=False,
    )
    store = RequestLogStore(path, max_rows=0)
    # Paused before the writer's first idle step can run it.
    with store._search_lock:
        store._search_build = {"state": "paused", "started_at": 5.0, "cursor": None}
        store._search_build_dirty = True
    time.sleep(0.8)
    assert _indexed_keys(store) == set()
    assert store.search_index_status()["state"] == "paused"
    store.request_search_index_build()
    _wait(lambda: store.search_index_status()["state"] == "done")
    store.close()
    assert len(_indexed_keys(store)) == 30


def test_a_search_running_holds_the_build_back(tmp_path: Path) -> None:
    path = tmp_path / "requests.db"
    _write(
        path,
        [_record(n, 1000.0 + n, input_text=f"p {n}") for n in range(20)],
        search_index=False,
    )
    store = RequestLogStore(path, max_rows=0)
    store._search_enter()
    try:
        store.request_search_index_build()
        time.sleep(0.8)
        assert _indexed_keys(store) == set()
    finally:
        store._search_leave()
    _wait(lambda: store.search_index_status()["state"] == "done")
    store.close()


def test_a_reader_in_another_process_holds_the_build_back_once_the_wal_is_large(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The WAL cannot be reset under a foreign snapshot: the build waits, then goes on."""

    monkeypatch.setattr(rl, "_SEARCH_WAL_PAUSE_BYTES", 0)
    monkeypatch.setattr(rl, "_SEARCH_WALK_ROWS", 4)
    path = tmp_path / "requests.db"
    _write(
        path,
        [_record(n, 1000.0 + n, input_text=f"p {n}") for n in range(60)],
        search_index=False,
    )
    store = RequestLogStore(path, max_rows=0)
    # The writer thread has opened the file and made its tables.
    _wait(lambda: store._search_conn is not None)
    assert store._search is not None
    reader = sqlite3.connect(store._search.path, timeout=10)
    try:
        reader.execute("BEGIN")
        reader.execute("SELECT COUNT(*) FROM blobs").fetchone()
        store.request_search_index_build()
        time.sleep(1.5)
        held = store.search_index_status()["done"]
        time.sleep(1.0)
        assert store.search_index_status()["done"] == held
        assert store.search_index_status()["state"] == "running"
        assert held < 60
    finally:
        reader.rollback()
        reader.close()
    _wait(lambda: store.search_index_status()["state"] == "done")
    store.close()


def test_bodies_an_older_version_wrote_are_caught_up_on_the_next_start(
    tmp_path: Path, force_index: list[int]
) -> None:
    path = tmp_path / "requests.db"
    _write(path, [_record(1, 1000.0, input_text="indexed at write time")])
    # An older version knows nothing of the index file.
    _write(
        path,
        [_record(2, 1001.0, input_text="written by an older version")],
        search_index=False,
    )
    store = RequestLogStore(path, max_rows=0)
    conn = store._connect()
    blob_keys = {str(row[0]) for row in conn.execute("SELECT sha FROM body_blobs")}
    conn.close()
    # Caught up between requests, without being asked: it is newer than the
    # index, so it is not history.
    _wait(lambda: _indexed_keys(store) == blob_keys)
    store.close()
    assert index_rows(store, "older", local="all") == scan_rows(
        store, "older", local="all"
    )


def test_retention_takes_pruned_text_out_of_the_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Chunks go by mark and sweep (7.93.0), at most every few hours on a
    # real log; here after every prune.
    monkeypatch.setattr(rl, "_CHUNK_SWEEP_INTERVAL_SECONDS", 0.0)
    path = tmp_path / "requests.db"
    store = RequestLogStore(path, max_rows=5, queue_max_size=300)
    for n in range(120):
        store.enqueue(_record(n, 1000.0 + n, input_text=f"unique prompt {n} " * 20))
    _wait(lambda: store._queue.empty())

    def blob_keys() -> set[str]:
        conn = store._connect()
        try:
            return {str(row[0]) for row in conn.execute("SELECT sha FROM body_blobs")}
        finally:
            conn.close()

    # The prune deleted most rows; the sweep follows between requests.
    _wait(lambda: len(blob_keys()) < 120 and _indexed_keys(store) == blob_keys())

    def counts() -> tuple[int, int]:
        sconn = _index_conn(store)
        try:
            linked = sconn.execute(
                "SELECT COUNT(DISTINCT chunk) FROM links"
            ).fetchone()[0]
            chunks = sconn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        finally:
            sconn.close()
        return int(linked), int(chunks)

    # Then the mark and sweep removes every chunk nothing names but the
    # highest one, which is never deleted (an id is never handed out twice).
    _wait(lambda: counts()[1] - counts()[0] <= 1)
    store.close()
    linked, chunks = counts()
    assert chunks - linked in (0, 1)


def test_every_prompt_rebuilds_byte_for_byte_from_its_chunks(tmp_path: Path) -> None:
    """The chunk copy is lossless: what the prompt chunk store (N) will rely on.

    For every prompt-only blob, its chunks, in its manifest's order, packed the
    way the writer packs a prompt, hash back to the blob's own address.
    """

    store, _times = build_search_log(tmp_path / "requests.db", rows=300, seed=14)
    assert store._search is not None
    conn = _index_conn(store)
    checked = 0
    try:
        for key, sha in conn.execute("SELECT key, sha FROM blobs WHERE fields = 1"):
            manifest = conn.execute(
                "SELECT manifest FROM units WHERE key = ? AND field = 0", (key,)
            ).fetchone()
            pieces = []
            for chunk_id in rs.manifest_ids(bytes(manifest[0])):
                dict_id, data = conn.execute(
                    "SELECT dict_id, data FROM chunks WHERE id = ?", (chunk_id,)
                ).fetchone()
                pieces.append(store._search.chunk_text(conn, int(dict_id), bytes(data)))
            text = b"".join(pieces).decode("utf-8", "surrogatepass")
            packed = pack_fields({"input_text": text}, _BODY_FIELDS[:1])
            assert hashlib.sha256(packed).digest() == bytes(sha)
            checked += 1
    finally:
        conn.close()
    assert checked > 200


def test_clear_log_clears_the_index(tmp_path: Path) -> None:
    path = tmp_path / "requests.db"
    store = RequestLogStore(path, max_rows=0)
    store.enqueue(_record(1, 1000.0, input_text="secret words here"))
    _wait(lambda: bool(_indexed_keys(store)))
    store.clear()
    sconn = _index_conn(store)
    counts = [
        sconn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        for table in ("chunks", "blobs", "units", "links")
    ]
    sconn.close()
    assert counts == [0, 0, 0, 0]
    store.enqueue(_record(2, 1001.0, input_text="after the clear"))
    store.close()
    keys = _indexed_keys(store)
    # A PRODUCT race, not a flake (W-TESTS-2, 2026-10-31; Windows release run
    # 41083296763): the writer read record 1's blob from the log before
    # clear() and added it to the emptied index after it (forced through the
    # prompt chunk step, which reproduces that run's two addresses).
    assert len(keys) == 1, (
        "a body clear() erased is in the search index again: "
        f"{sorted(keys - _log_blobs(store))}"
    )
    assert index_rows(store, "after", local="all") == scan_rows(
        store, "after", local="all"
    )


# The three index writes, each forced the way W-TESTS-2 forced two of them
# (2026-10-31): a step reads a body from the log, ``clear()`` runs, and the
# step would then put that body's text into the index the clear emptied.
# 7.122.4 orders the two (``RequestLogStore._search_clear_lock`` +
# ``_index_write_allowed``), so the write is dropped instead.


def test_a_clear_inside_the_chunk_step_leaves_its_prompt_out_of_the_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_convert_chunks_step``: the blob is read, then the index is written."""

    path = tmp_path / "requests.db"
    store = RequestLogStore(path, max_rows=0)
    read = threading.Event()
    released = threading.Event()
    real_known = rs.SearchIndex.known

    def known(self: rs.SearchIndex, conn: sqlite3.Connection, shas: Any) -> set[bytes]:
        wanted = list(shas)
        if (
            sys._getframe(1).f_code.co_name == "_convert_chunks_step"
            and wanted
            and not read.is_set()
        ):
            read.set()
            released.wait(30)
        return real_known(self, conn, wanted)

    monkeypatch.setattr(rs.SearchIndex, "known", known)
    store.enqueue(_record(1, 1000.0, input_text="secret words here"))
    assert read.wait(30), "the chunk step never read a blob to index"
    store.clear()
    released.set()
    store.close()
    assert _indexed_keys(store) == set(), (
        "the prompt chunk step put a body clear() erased back into the index: "
        f"{sorted(_indexed_keys(store))}"
    )


def test_a_clear_while_a_batch_is_indexed_keeps_its_bodies_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_search_index_written``: the batch committed, then its bodies are indexed."""

    path = tmp_path / "requests.db"
    store = RequestLogStore(path, max_rows=0)
    read = threading.Event()
    released = threading.Event()
    real_units = RequestLogStore._search_blob_units

    def units(
        self: RequestLogStore,
        sconn: sqlite3.Connection,
        items: Any,
        *,
        canonical: bool,
    ) -> Any:
        if (
            sys._getframe(1).f_code.co_name == "_search_index_written"
            and not read.is_set()
        ):
            read.set()
            released.wait(30)
        return real_units(self, sconn, items, canonical=canonical)

    monkeypatch.setattr(RequestLogStore, "_search_blob_units", units)
    store.enqueue(_record(1, 1000.0, input_text="secret words here"))
    assert read.wait(30), "the writer never indexed a batch"
    store.clear()
    released.set()
    store.close()
    assert _indexed_keys(store) == set(), (
        "a batch clear() erased was indexed after it: "
        f"{sorted(_indexed_keys(store) - _log_blobs(store))}"
    )


def test_a_clear_while_rows_are_indexed_keeps_their_bodies_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_search_index_rows`` (the catch-up): rows read, bodies read, then indexed."""

    path = tmp_path / "requests.db"
    _write(path, [_record(1, 1000.0, input_text="indexed at write time")])
    # An older version knows nothing of the index file: the next start catches
    # its body up through ``_search_index_rows``.
    _write(
        path,
        [_record(2, 1001.0, input_text="written by an older version")],
        search_index=False,
    )
    read = threading.Event()
    released = threading.Event()
    real_units = RequestLogStore._search_blob_units

    def units(
        self: RequestLogStore,
        sconn: sqlite3.Connection,
        items: Any,
        *,
        canonical: bool,
    ) -> Any:
        caller = sys._getframe(1).f_code.co_name
        if caller in ("flush", "_search_index_rows") and items and not read.is_set():
            read.set()
            released.wait(30)
        return real_units(self, sconn, items, canonical=canonical)

    # Before the store starts: its writer thread catches the row up on its own.
    monkeypatch.setattr(RequestLogStore, "_search_blob_units", units)
    store = RequestLogStore(path, max_rows=0)
    assert read.wait(30), "the catch-up never read a blob to index"
    # ``clear()`` on its own thread: on this version it waits for the step's
    # write (that is the ordering), so it cannot be called from the thread that
    # releases the hold.
    clearer = threading.Thread(target=store.clear, name="clear")
    clearer.start()
    # Long enough for a clear of a two-record log when nothing orders it; on
    # this version it is still waiting, which is the point.
    clearer.join(2)
    released.set()
    clearer.join(60)
    assert not clearer.is_alive(), "clear() never returned"
    store.close()
    assert _indexed_keys(store) == set(), (
        "the catch-up put a body clear() erased back into the index: "
        f"{sorted(_indexed_keys(store))}"
    )


def test_a_python_without_the_trigram_tokenizer_keeps_searching_the_old_way(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        rl,
        "search_index_support",
        lambda: (
            False,
            "This Python's SQLite (3.31.1) cannot keep the search index (no such tokenizer: trigram).",
        ),
    )
    store, _times = build_search_log(tmp_path / "requests.db", rows=120, seed=9)
    assert store._search is None
    assert not (tmp_path / "requests-search.db").exists()
    status = store.search_index_status()
    assert status["available"] is False
    assert "trigram" in status["reason"]
    assert store.search_index_coverage() is None
    for q in CORPUS[:6]:
        assert index_rows(store, q, local="hide") == scan_rows(store, q, local="hide")


def test_the_support_check_passes_on_this_python() -> None:
    assert rs.search_index_support() == (True, None)


def test_a_newer_index_schema_is_left_alone(tmp_path: Path) -> None:
    path = tmp_path / "requests.db"
    index = rs.search_index_path(path)
    conn = sqlite3.connect(index)
    with conn:
        conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.execute("INSERT INTO meta VALUES ('schema', '99')")
    conn.close()
    store = RequestLogStore(path, max_rows=0)
    store.enqueue(_record(1, 1000.0, input_text="still logged"))
    store.close()
    assert store.search_index_status()["available"] is False
    assert [row for row, _ts in index_rows(store, "logged", local="all")] == [1]


# --------------------------------------- the sweep's access path (8.86.6)
#
# The sweep compares every entry the index holds against the log's addresses.
# Until 8.86.6 it did that one ``IN (...)`` batch per statement, which SQLite
# answers with one b-tree descent per address. These tests hold the new access
# path -- address-ordered slices, one range read of the log per slice -- to
# that reader's exact answer, and to a statement count that does not depend on
# how many addresses a slice holds.


class _CountingConnection(sqlite3.Connection):
    """A connection that remembers every statement it was asked to run."""

    statements: list[str]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.statements = []

    def execute(self, sql: str, parameters: Any = ()) -> sqlite3.Cursor:
        self.statements.append(" ".join(str(sql).split()))
        return super().execute(sql, parameters)


def _counting(path: Path) -> _CountingConnection:
    return sqlite3.connect(str(path), factory=_CountingConnection)


def _sweep_store(path: Path) -> RequestLogStore:
    """The real store object, without its threads: enough to call the sweep."""

    store = RequestLogStore.__new__(RequestLogStore)
    store._search = rs.SearchIndex(path)
    store._search_sweep_due = True
    store._search_sweep_from = None
    store._chunk_sweep_due = False
    store._search_sweep_passes = 0
    store._search_sweep_entries = 0
    store._search_sweep_bytes = 0
    store._queue = queue.Queue()
    store._search_lock = threading.Lock()
    store._search_active = 0
    return store


def _stale_as_8_86_5(
    conn: sqlite3.Connection, sconn: sqlite3.Connection, search: rs.SearchIndex
) -> list[int]:
    """The 8.86.5 reader, transcribed from a4e2643b: the equality oracle.

    One ``IN (...)`` statement of up to ``_SHA_LOOKUP_CHUNK`` addresses per
    batch, then the same ``remove`` the sweep has always used.
    """

    cursor = 0
    stale: list[int] = []
    while True:
        entries = [
            (int(row[0]), bytes(row[1]))
            for row in sconn.execute(
                "SELECT key, sha FROM blobs WHERE key > ? ORDER BY key LIMIT ?",
                (cursor, rl._SEARCH_SWEEP_ROWS),
            )
        ]
        if not entries:
            return stale
        addresses = [sha.hex() for _key, sha in entries]
        held: set[str] = set()
        for start in range(0, len(addresses), rl._SHA_LOOKUP_CHUNK):
            part = addresses[start : start + rl._SHA_LOOKUP_CHUNK]
            held.update(
                str(row[0])
                for row in conn.execute(
                    "SELECT sha FROM body_blobs"
                    f" WHERE sha IN ({', '.join('?' * len(part))})",
                    part,
                )
            )
        found = [key for key, sha in entries if sha.hex() not in held]
        if found:
            with sconn:
                search.remove(sconn, found)
        stale.extend(found)
        cursor = entries[-1][0]


def _index_dump(path: Path) -> list[tuple[Any, ...]]:
    """Everything a sweep may touch: blob keys, unit manifests and links."""

    conn = sqlite3.connect(rs.search_index_path(path))
    try:
        blobs = conn.execute(
            "SELECT key, sha, fields FROM blobs ORDER BY key"
        ).fetchall()
        units = conn.execute(
            "SELECT key, field, hex(manifest) FROM units ORDER BY key, field"
        ).fetchall()
        links = conn.execute(
            "SELECT chunk, key, field FROM links ORDER BY chunk, key, field"
        ).fetchall()
        return [*blobs, *units, *links]
    finally:
        conn.close()


def _index_keys(path: Path) -> set[int]:
    conn = sqlite3.connect(rs.search_index_path(path))
    try:
        return {int(row[0]) for row in conn.execute("SELECT key FROM blobs")}
    finally:
        conn.close()


def _stale_fixture(path: Path) -> None:
    """A log plus an index holding two kinds of stale entry.

    Both are real: bodies the log no longer holds (what a prune leaves in the
    index until its sweep), and addresses the log never held at all.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    records = [
        _record(n, 1000.0 + n, input_text=f"prompt {n} " * 40) for n in range(40)
    ]
    store = RequestLogStore(path, max_rows=0, queue_max_size=len(records) + 10)
    for record in records:
        store.enqueue(record)
    _wait(lambda: _indexed_keys(store) == _log_blobs(store))
    store.close()
    log = sqlite3.connect(path)
    try:
        with log:
            log.execute("DELETE FROM body_blobs WHERE rowid % 3 = 0")
    finally:
        log.close()
    index = sqlite3.connect(rs.search_index_path(path))
    try:
        with index:
            top = int(index.execute("SELECT MAX(key) FROM blobs").fetchone()[0])
            for n in range(3):
                index.execute(
                    "INSERT INTO blobs (key, sha, fields) VALUES (?, ?, 1)",
                    (top + 1 + n, hashlib.sha256(f"absent {n}".encode()).digest()),
                )
    finally:
        index.close()


def _log_entries(path: Path) -> int:
    conn = sqlite3.connect(rs.search_index_path(path))
    try:
        return int(conn.execute("SELECT COUNT(*) FROM blobs").fetchone()[0])
    finally:
        conn.close()


def test_the_sweep_removes_exactly_what_the_batched_lookups_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The equality oracle: same stale keys, same index afterwards."""

    monkeypatch.setattr(rl, "_SEARCH_SWEEP_ROWS", 7)
    old_path = tmp_path / "old" / "requests.db"
    new_path = tmp_path / "new" / "requests.db"
    _stale_fixture(old_path)
    _stale_fixture(new_path)
    assert _index_dump(old_path) == _index_dump(new_path), (
        "the two fixtures must be twins, or the comparison proves nothing"
    )
    entries = _log_entries(new_path)

    old_log, old_index = _counting(old_path), _counting(rs.search_index_path(old_path))
    try:
        old_before = _index_keys(old_path)
        removed_old = _stale_as_8_86_5(old_log, old_index, rs.SearchIndex(old_path))
        old_after = _index_keys(old_path)
    finally:
        old_index.close()
        old_log.close()

    store = _sweep_store(new_path)
    new_log = _counting(new_path)
    new_index = _counting(rs.search_index_path(new_path))
    try:
        new_before = _index_keys(new_path)
        assert store._search_sweep(new_log, new_index, time.monotonic() + 120.0)
        new_after = _index_keys(new_path)
    finally:
        new_index.close()
        new_log.close()

    assert removed_old, "the fixture must hold stale entries"
    assert set(removed_old) == old_before - old_after
    assert old_before - old_after == new_before - new_after
    assert _index_dump(old_path) == _index_dump(new_path)

    # The access path: no address list, and one range read of the log per
    # slice -- as many slices as the entry count needs, never one statement
    # per address.
    slices = -(-entries // 7)
    range_sql = (
        "SELECT sha FROM body_blobs WHERE sha >= ? AND sha <= ? ORDER BY sha LIMIT ?"
    )
    assert not any(" IN (" in sql for sql in new_log.statements), new_log.statements
    assert new_log.statements.count(range_sql) == slices, new_log.statements
    # The old reader, under the same slice size, issued one IN statement per
    # batch of five hundred addresses -- the count these tests replace.
    assert sum(1 for sql in old_log.statements if " IN (" in sql) == slices


def test_the_sweep_statement_count_does_not_follow_the_batch_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One range statement per slice, whatever ``_SHA_LOOKUP_CHUNK`` says."""

    monkeypatch.setattr(rl, "_SEARCH_SWEEP_ROWS", 5)
    # The one value the old reader's statement count was proportional to. If
    # any code still batches addresses, this makes it emit one statement per
    # address and the equality test's count above can no longer hold.
    monkeypatch.setattr(rl, "_SHA_LOOKUP_CHUNK", 1)
    path = tmp_path / "requests.db"
    _stale_fixture(path)
    entries = _log_entries(path)

    store = _sweep_store(path)
    log = _counting(path)
    index = _counting(rs.search_index_path(path))
    try:
        assert store._search_sweep(log, index, time.monotonic() + 120.0)
    finally:
        index.close()
        log.close()
    slices = -(-entries // 5)
    range_sql = (
        "SELECT sha FROM body_blobs WHERE sha >= ? AND sha <= ? ORDER BY sha LIMIT ?"
    )
    assert log.statements.count(range_sql) == slices, log.statements
    assert not any(" IN (" in sql for sql in log.statements), log.statements


def test_the_sweep_resumes_where_its_slice_budget_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exhausted budget: cursor kept, nothing half-done; the next call finishes."""

    monkeypatch.setattr(rl, "_SEARCH_SWEEP_ROWS", 5)
    whole_path = tmp_path / "whole" / "requests.db"
    part_path = tmp_path / "part" / "requests.db"
    _stale_fixture(whole_path)
    _stale_fixture(part_path)

    real = RequestLogStore._search_may_go
    calls = {"n": 0}

    def budget(self: RequestLogStore, deadline: float) -> bool:
        calls["n"] += 1
        return calls["n"] <= 2 and real(self, deadline)

    store = _sweep_store(part_path)
    log = sqlite3.connect(part_path)
    index = sqlite3.connect(rs.search_index_path(part_path))
    try:
        monkeypatch.setattr(RequestLogStore, "_search_may_go", budget)
        assert store._search_sweep(log, index, time.monotonic() + 120.0) is False
        assert store._search_sweep_due is True
        cursor = store._search_sweep_from
        assert isinstance(cursor, bytes) and cursor
        monkeypatch.setattr(RequestLogStore, "_search_may_go", real)
        assert store._search_sweep(log, index, time.monotonic() + 120.0) is True
        assert store._search_sweep_due is False
        assert store._search_sweep_from is None
    finally:
        index.close()
        log.close()

    # The interrupted-and-resumed sweep deletes what one pass deletes.
    whole = _sweep_store(whole_path)
    whole_log = sqlite3.connect(whole_path)
    whole_index = sqlite3.connect(rs.search_index_path(whole_path))
    try:
        assert whole._search_sweep(whole_log, whole_index, time.monotonic() + 120.0)
    finally:
        whole_index.close()
        whole_log.close()
    assert _index_dump(part_path) == _index_dump(whole_path)


def test_a_sparse_index_decides_every_entry_in_bounded_slices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A range cut at its row cap decides the entries below the cut, exactly.

    A fresh index on an old log holds a few addresses spread across the whole
    address space; without the cap one slice's range would be most of the log.
    """

    monkeypatch.setattr(rl, "_SEARCH_SWEEP_ROWS", 3)
    monkeypatch.setattr(rl, "_SEARCH_SWEEP_RANGE_ROWS", 2)
    bounded_path = tmp_path / "bounded" / "requests.db"
    whole_path = tmp_path / "whole" / "requests.db"
    _stale_fixture(bounded_path)
    _stale_fixture(whole_path)
    entries = _log_entries(bounded_path)

    store = _sweep_store(bounded_path)
    log = _counting(bounded_path)
    index = _counting(rs.search_index_path(bounded_path))
    try:
        assert store._search_sweep(log, index, time.monotonic() + 120.0)
    finally:
        index.close()
        log.close()

    whole = _sweep_store(whole_path)
    whole_log = sqlite3.connect(whole_path)
    whole_index = sqlite3.connect(rs.search_index_path(whole_path))
    try:
        assert whole._search_sweep(whole_log, whole_index, time.monotonic() + 120.0)
    finally:
        whole_index.close()
        whole_log.close()

    # The cut engaged: more slices than the entry count alone needs, and every
    # one of them a single capped range read ...
    range_sql = (
        "SELECT sha FROM body_blobs WHERE sha >= ? AND sha <= ? ORDER BY sha LIMIT ?"
    )
    slices = log.statements.count(range_sql)
    assert slices > -(-entries // 3)
    assert not any(" IN (" in sql for sql in log.statements), log.statements
    # ... and the answer is the uncapped sweep's own answer.
    assert _index_dump(bounded_path) == _index_dump(whole_path)


# ------------------------------------------------ the coverage count (8.86.7)
#
# The count the Requests page shows used to be a six-way LEFT JOIN: from every
# request into its two bodies and from there into the index twice, one point
# read per link (28.2 GB and 58 s on the live log, every ten minutes at the
# page's reuse window). It reads sets now. These tests hold it to the old
# query's answer -- verbatim, in ``old_search_index_coverage`` -- on every log
# shape whose coverage can differ, including the ones only a damaged or
# hand-edited log has.


class _InfoLines:
    """Records what the module logs at INFO, and ignores the other levels."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def info(self, message: str, *args: Any, **kwargs: Any) -> None:
        self.lines.append(message.format(*args, **kwargs))

    def warning(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def debug(self, *_args: Any, **_kwargs: Any) -> None:
        pass


def _attach(store: RequestLogStore) -> sqlite3.Connection:
    """A connection of ``store``'s own with its search index attached."""

    assert store._search is not None
    conn = store._connect()
    assert store._search.attach(conn)
    return conn


def _shapes(tmp_path: Path) -> list[tuple[str, RequestLogStore]]:
    """Logs whose coverage the new count must equal the old join's on."""

    def built(name: str, rows: int, *, seed: int, **kw: Any) -> RequestLogStore:
        path = tmp_path / name / "requests.db"
        path.parent.mkdir(parents=True, exist_ok=True)
        store, _times = build_search_log(path, rows=rows, seed=seed, **kw)
        settle_search_index(store)
        return store

    shapes: list[tuple[str, RequestLogStore]] = []

    empty_path = tmp_path / "empty" / "requests.db"
    empty_path.parent.mkdir(parents=True, exist_ok=True)
    RequestLogStore(empty_path, max_rows=0).close()
    shapes.append(("an empty log", RequestLogStore(empty_path, max_rows=0)))

    shapes.append(("legacy and compressed bodies", built("mixed", 120, seed=5)))
    shapes.append(
        ("every body compressed", built("compressed", 90, seed=3, inline_share=0.0))
    )

    chunked = built("chunked", 70, seed=4, inline_share=0.0)
    conn = chunked._connect()
    with conn:
        # Prompts kept as chunks of the index file (7.93.0): the link has no
        # address of its own and the prompt needs no body read either way.
        conn.execute("UPDATE request_bodies SET input_sha = NULL")
    conn.close()
    shapes.append(("every prompt stored as chunks", chunked))

    half = built("half", 80, seed=6)
    assert half._search is not None
    index = sqlite3.connect(half._search.path)
    with index:
        keys = [int(row[0]) for row in index.execute("SELECT key FROM blobs")]
        index.executemany(
            "DELETE FROM blobs WHERE key = ?", [(key,) for key in keys[::2]]
        )
    index.close()
    shapes.append(("half the bodies indexed", half))

    dangling = built("dangling", 70, seed=7)
    conn = dangling._connect()
    with conn:
        conn.execute("DELETE FROM body_blobs WHERE rowid % 4 = 0")
    conn.close()
    shapes.append(("a link naming a body the log no longer holds", dangling))

    orphan = built("orphan", 50, seed=8)
    conn = _attach(orphan)
    with conn:
        # A stored body whose request is gone: the old join never reached it.
        conn.execute(
            "INSERT OR REPLACE INTO request_bodies (request_id, sha, input_sha)"
            " SELECT 'gone-request', sha, input_sha FROM request_bodies LIMIT 1"
        )
    conn.close()
    shapes.append(("a body row whose request is gone", orphan))

    orphan_uncovered = built("orphan-uncovered", 50, seed=9)
    conn = _attach(orphan_uncovered)
    with conn:
        address = conn.execute("SELECT sha FROM body_blobs LIMIT 1").fetchone()[0]
        conn.execute(
            "INSERT OR REPLACE INTO request_bodies (request_id, sha, input_sha)"
            " VALUES ('gone-request', ?, NULL)",
            (str(address),),
        )
    conn.close()
    assert orphan_uncovered._search is not None
    index = sqlite3.connect(orphan_uncovered._search.path)
    with index:
        index.execute("DELETE FROM blobs WHERE sha = unhex(?)", (str(address),))
    index.close()
    shapes.append(("... whose link is not indexed either", orphan_uncovered))

    folded = built("folded", 60, seed=10)
    assert folded._search is not None
    conn = _attach(folded)
    with conn:
        conn.execute("UPDATE request_bodies SET sha = NULL WHERE rowid % 5 = 0")
        conn.execute("UPDATE request_bodies SET input_sha = NULL WHERE rowid % 3 = 0")
        # An address the index holds, upper-cased on both sides: the join is
        # the text, so it still finds the body and the address still matches.
        covered_sha = conn.execute(
            f"SELECT r.sha FROM request_bodies r JOIN {rs.SEARCH_SCHEMA}.blobs x"
            " ON x.sha = unhex(r.sha) LIMIT 1"
        ).fetchone()[0]
        # ... and one it will not hold, upper-cased on both sides: uncovered.
        bare_sha = conn.execute(
            "SELECT input_sha FROM request_bodies WHERE input_sha IS NOT NULL"
            " AND input_sha != ? LIMIT 1",
            (covered_sha,),
        ).fetchone()[0]
        conn.execute(
            "UPDATE request_bodies SET sha = upper(sha) WHERE sha = ?", (covered_sha,)
        )
        conn.execute(
            "UPDATE body_blobs SET sha = upper(sha) WHERE sha = ?", (covered_sha,)
        )
        conn.execute(
            "UPDATE request_bodies SET input_sha = upper(input_sha) WHERE input_sha = ?",
            (bare_sha,),
        )
        conn.execute(
            "UPDATE body_blobs SET sha = upper(sha) WHERE sha = ?", (bare_sha,)
        )
    conn.close()
    index = sqlite3.connect(folded._search.path)
    with index:
        index.execute("DELETE FROM blobs WHERE sha = unhex(?)", (str(bare_sha),))
    index.close()
    shapes.append(("null links and upper-cased addresses", folded))

    no_index = built("no-index", 50, seed=11, inline_share=0.0)
    assert no_index._search is not None
    # The store ``build_search_log`` returns has no writer running, so the
    # file stays gone and the count takes its no-index path: rows, none
    # covered. (Reopening the store would recreate and refill the file.)
    no_index._search.path.unlink()
    for suffix in ("-wal", "-shm"):
        no_index._search.path.with_name(no_index._search.path.name + suffix).unlink(
            missing_ok=True
        )
    shapes.append(("no index file to attach", no_index))
    return shapes


def test_the_coverage_count_is_the_old_joins_answer_on_every_log_shape(
    tmp_path: Path,
) -> None:
    """Equal to the query it replaced, integer for integer, on every shape."""

    shapes = _shapes(tmp_path)
    for label, store in shapes:
        settle_search_index(store)
        expected = old_search_index_coverage(store)
        assert store.search_index_coverage() == expected, label
    labelled = dict(shapes)
    assert labelled["an empty log"].search_index_coverage() == {
        "rows": 0,
        "covered": 0,
    }
    # Without a file to attach the count says what it always said: every row,
    # none of them answered from an index.
    assert labelled["no index file to attach"].search_index_coverage() == {
        "rows": 50,
        "covered": 0,
    }


def test_the_coverage_count_says_in_one_line_what_it_counted_and_how_long(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One INFO line per run: both numbers and the duration, nothing else."""

    store, _times = build_search_log(tmp_path / "requests.db", rows=40, seed=2)
    recorder = _InfoLines()
    monkeypatch.setattr(rl, "logger", recorder)
    coverage = store.search_index_coverage()
    assert coverage is not None
    assert len(recorder.lines) == 1, recorder.lines
    prefix = f"Search index coverage: {coverage['covered']} of {coverage['rows']}"
    assert recorder.lines[0].startswith(prefix + " requests covered in ")
    duration = recorder.lines[0][len(prefix + " requests covered in ") :]
    assert duration.endswith("s")
    assert float(duration[:-1]) >= 0.0
    assert store.search_index_coverage() == coverage
    assert len(recorder.lines) == 2, "one line per run, not one per store"


@pytest.mark.local_serial
def test_a_large_log_is_counted_from_sets_not_a_read_per_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """100,000 requests, 190,000 links: the count reads sets, and stays fast.

    Two guards, because the defect this replaced was disk, not time: on the
    live log the six-way join cost 28.2 GB and 58 s, but the same join on a
    log small enough to sit in the page cache is barely slower than the
    rewrite (measured: 4.84M and 4.30M SQLite VM steps), so a wall clock alone
    cannot refuse it. The statements the count runs are recorded, and the
    join -- which descends from every request into both blobs and the index --
    must not be among them. The time bound is the brief's; this machine
    measured 0.24 s per count, and the fixture's own expected answer is
    checked with it, so a wrong count cannot pass by being quick.
    """

    statements: list[str] = []
    original = RequestLogStore._connect

    def recording(self: RequestLogStore) -> sqlite3.Connection:
        conn = original(self)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(RequestLogStore, "_connect", recording)
    store, expected = build_bulk_search_log(tmp_path / "requests.db", rows=100_000)
    # The count opens its own connections; stopping the writer keeps its
    # statements out of the recording.
    store.close()
    best = None
    for _attempt in range(3):
        statements.clear()
        started = time.perf_counter()
        assert store.search_index_coverage() == expected
        took = time.perf_counter() - started
        best = took if best is None else min(best, took)
        assert not any("LEFT JOIN body_blobs" in sql for sql in statements), statements
        assert not any("FROM requests q" in sql for sql in statements), statements
    assert best is not None
    assert best < 2.0, f"counting 100,000 requests took {best:.2f}s"


# ------------------------------- retention drops its own entries (8.86.23)
#
# Until 8.86.23 every prune that deleted a request owed the index's whole-file
# sweep, so a capped log walked the 176.7 MB index every hundred requests
# (INVESTIGATION-INDEX-LIFECYCLE §5.3/Q1). The pass knows the addresses it
# deleted; these tests hold its incremental removal to the sweep's own answer
# on identical copies, and the status counters to the work they describe.

_SWEEP_BLOB_ENTRY = "SELECT COUNT(*) FROM blobs"
_SWEEP_LOG_ROWS = "SELECT COUNT(*) FROM body_blobs"


def _index_tables(path: Path) -> dict[str, list[tuple[Any, ...]]]:
    """Everything a retention pass may change in the index, row for row."""

    conn = sqlite3.connect(rs.search_index_path(path))
    try:
        return {
            "blobs": conn.execute(
                "SELECT key, hex(sha), fields FROM blobs ORDER BY key"
            ).fetchall(),
            "units": conn.execute(
                "SELECT key, field, hex(manifest) FROM units ORDER BY key, field"
            ).fetchall(),
            "links": conn.execute(
                "SELECT chunk, key, field FROM links ORDER BY chunk, key, field"
            ).fetchall(),
            "meta": conn.execute("SELECT key, value FROM meta ORDER BY key").fetchall(),
        }
    finally:
        conn.close()


def _log_tables(path: Path) -> dict[str, list[tuple[Any, ...]]]:
    """The log's own tables a prune touches; the incremental removal must not."""

    conn = sqlite3.connect(path)
    try:
        return {
            table: conn.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
            for table in ("requests", "request_bodies", "body_blobs")
        }
    finally:
        conn.close()


def _orphans(path: Path) -> tuple[int, int, int]:
    """``(units without a blob, links without a blob, blobs the log lacks)``."""

    index = sqlite3.connect(rs.search_index_path(path))
    log = sqlite3.connect(path)
    try:
        units = int(
            index.execute(
                "SELECT COUNT(*) FROM units u LEFT JOIN blobs b ON b.key = u.key"
                " WHERE b.key IS NULL"
            ).fetchone()[0]
        )
        links = int(
            index.execute(
                "SELECT COUNT(*) FROM links l LEFT JOIN blobs b ON b.key = l.key"
                " WHERE b.key IS NULL"
            ).fetchone()[0]
        )
        stale = len(
            {bytes(row[0]).hex() for row in index.execute("SELECT sha FROM blobs")}
            - {str(row[0]) for row in log.execute("SELECT sha FROM body_blobs")}
        )
        return units, links, stale
    finally:
        log.close()
        index.close()


def _scalar(path: Path, sql: str) -> int:
    conn = sqlite3.connect(path)
    try:
        return int(conn.execute(sql).fetchone()[0])
    finally:
        conn.close()


def _full_sweep(store: RequestLogStore) -> None:
    """Run the index's whole-file sweep, from its start, to completion."""

    assert store._search is not None
    log = sqlite3.connect(store.db_path)
    index = sqlite3.connect(store._search.path)
    try:
        store._search_sweep_from = None
        store._search_sweep_due = True
        assert store._search_sweep(log, index, time.monotonic() + 120.0)
    finally:
        index.close()
        log.close()


def _shared_records() -> list[RequestRecord]:
    """Records whose bodies are both unique and shared across the prune cut."""

    records = []
    for n in range(48):
        # Every fifth request reuses one of four prompt bodies; the rest have
        # one of their own, so a prune keeps some entries and drops others.
        if n % 5 == 0:
            input_text = f"shared prompt {n % 4} " * 40
        else:
            input_text = f"unique prompt {n} " * 20
        records.append(_record(n, 1_000.0 + n, input_text=input_text))
    return records


def _settled_store(path: Path, records: list[RequestRecord] | None = None) -> None:
    """Write ``records`` and wait until nothing background is left to move."""

    stored = len(records or [])
    store = RequestLogStore(path, max_rows=0, queue_max_size=stored + 10)
    try:
        for record in records or []:
            store.enqueue(record)
        _wait(lambda: store._queue.empty())
        _wait(lambda: store._history_done)
        _wait(lambda: _indexed_keys(store) == _log_blobs(store))
        _wait(lambda: not store._search_catchup_due)
    finally:
        store.close()


def test_a_prune_on_the_writer_drops_its_entries_without_owing_the_sweep(
    tmp_path: Path,
) -> None:
    """The production path: the writer's own prune, then its idle ticks.

    The prune knows the addresses it deleted, so their entries go with it and
    the whole-index walk stays unowed -- and a re-owed sweep would run on the
    writer's very next idle tick and move ``sweep.passes``.
    """

    path = tmp_path / "requests.db"
    store = RequestLogStore(path, max_rows=5, queue_max_size=300)
    try:
        _wait(lambda: not store._search_sweep_due)  # the start sweep finished
        before = store.search_index_status()
        assert before["sweep"]["passes"] == 1
        assert before["prune_removed"] == 0
        for n in range(105):
            store.enqueue(_record(n, 1_000.0 + n, input_text=f"prompt {n} " * 20))
        # The writer's pass runs once a hundred rows are in; the removal it
        # does is what moves the prune counter, and the index catches up with
        # the rows written after it between requests.
        _wait(lambda: store.search_index_status()["prune_removed"] > 0)
        _wait(lambda: store._queue.empty())
        _wait(lambda: _indexed_keys(store) == _log_blobs(store))
        assert len(_log_blobs(store)) == 5
        status = store.search_index_status()
        assert store._search_sweep_due is False, "the prune owed the whole walk"
        assert status["sweep"] == before["sweep"]
        assert status["prune_removed"] > 0
        # A second's worth of idle ticks changes nothing: no pass is due.
        time.sleep(0.5)
        settled = store.search_index_status()
        assert settled["sweep"] == before["sweep"]
        assert settled["prune_removed"] == status["prune_removed"]
    finally:
        store.close()


def test_a_pruned_index_equals_the_one_the_full_sweep_leaves(
    tmp_path: Path,
) -> None:
    """Two identical copies: the old path (prune + full sweep) and the new one.

    The reference copy re-owes the sweep after its prune, exactly what every
    prune did before 8.86.23; the new copy's prune removes its own entries.
    The tables must agree row for row, the log must be untouched, and a
    search must answer the same rows from either.
    """

    template = tmp_path / "template" / "requests.db"
    template.parent.mkdir()
    _settled_store(template, _shared_records())

    copies: dict[str, Path] = {}
    for side in ("reference", "new"):
        (tmp_path / side).mkdir()
        target = tmp_path / side / "requests.db"
        shutil.copyfile(template, target)
        shutil.copyfile(rs.search_index_path(template), rs.search_index_path(target))
        copies[side] = target
    reference, new = copies["reference"], copies["new"]
    assert _index_tables(reference) == _index_tables(new), "the copies must be twins"

    reference_store = RequestLogStore(reference, max_rows=0)
    new_store = RequestLogStore(new, max_rows=0)
    reference_store.close()
    new_store.close()
    # Both start from the same table -- the start sweep each process owes.
    _full_sweep(reference_store)
    _full_sweep(new_store)
    assert _index_tables(reference) == _index_tables(new)

    reference_store._max_rows = 32
    new_store._max_rows = 32
    assert reference_store.prune() == 16
    assert new_store.prune() == 16
    # The old path: a prune that removed rows owed the whole-index walk.
    reference_store._search_sweep_due = True
    _full_sweep(reference_store)
    assert new_store._search_sweep_due is False

    assert _log_tables(reference) == _log_tables(new)
    assert _index_tables(reference) == _index_tables(new)
    assert _orphans(new) == (0, 0, 0)
    assert new_store.search_index_status()["prune_removed"] > 0

    for q in ("shared", "unique", "prompt", "zqxjvkw"):
        expected = index_rows(reference_store, q, local="all")
        assert index_rows(new_store, q, local="all") == expected, q
        assert scan_rows(new_store, q, local="all") == expected, q
    _assert_identical(new_store, ("shared", "unique"))


def test_the_status_counts_the_sweep_and_the_prune_removals(tmp_path: Path) -> None:
    """The counters follow the work: one pass, its entries and bytes, removals.

    On this index one slice covers every entry, so the pass's estimate is
    exactly the entries it read and the body rows its address range covered.
    """

    path = tmp_path / "requests.db"
    _settled_store(
        path,
        [
            _record(n, 1_000.0 + n, input_text=f"unique prompt {n} " * 20)
            for n in range(60)
        ],
    )
    store = RequestLogStore(path, max_rows=0)
    store.close()
    before = store.search_index_status()
    assert before["prune_removed"] == 0
    entries = _scalar(rs.search_index_path(path), _SWEEP_BLOB_ENTRY)
    rows = _scalar(path, _SWEEP_LOG_ROWS)
    assert entries and rows

    _full_sweep(store)
    swept = store.search_index_status()
    assert swept["sweep"]["passes"] == before["sweep"]["passes"] + 1
    assert swept["sweep"]["entries"] == before["sweep"]["entries"] + entries
    assert swept["sweep"]["bytes"] == (
        before["sweep"]["bytes"]
        + entries * rl._SEARCH_SWEEP_ENTRY_BYTES
        + rows * rl._SEARCH_SWEEP_ROW_BYTES
    )

    # A prune with removals moves the prune counter only; a second one moves
    # it again and still leaves the sweep counter where the pass left it.
    store._max_rows = 30
    assert store.prune() == 30
    first = store.search_index_status()
    assert store._search_sweep_due is False, "the prune owed the whole walk"
    assert first["sweep"] == swept["sweep"], "the prune re-owed the whole walk"
    assert first["prune_removed"] == rows - _scalar(path, _SWEEP_LOG_ROWS)
    assert first["prune_removed"] > 0

    store._max_rows = 20
    assert store.prune() == 10
    second = store.search_index_status()
    assert second["sweep"] == swept["sweep"]
    assert second["prune_removed"] > first["prune_removed"]
    assert _orphans(path) == (0, 0, 0)


def test_a_start_still_runs_the_full_sweep(tmp_path: Path) -> None:
    """The sweep the brief keeps: every process start walks the whole index."""

    path = tmp_path / "requests.db"
    _settled_store(
        path,
        [
            _record(n, 1_000.0 + n, input_text=f"unique prompt {n} " * 20)
            for n in range(40)
        ],
    )
    entries = _scalar(rs.search_index_path(path), _SWEEP_BLOB_ENTRY)
    store = RequestLogStore(path, max_rows=0)
    try:
        _wait(lambda: store.search_index_status()["sweep"]["passes"] == 1)
        status = store.search_index_status()
        assert status["sweep"]["entries"] == entries
        assert status["sweep"]["bytes"] > 0
        assert status["prune_removed"] == 0
    finally:
        store.close()


def test_a_pass_too_large_to_name_its_rows_still_owes_the_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Above the targeted bound the pass names nothing: the walk stays owed."""

    path = tmp_path / "requests.db"
    _settled_store(
        path,
        [
            _record(n, 1_000.0 + n, input_text=f"unique prompt {n} " * 20)
            for n in range(40)
        ],
    )
    store = RequestLogStore(path, max_rows=0)
    store.close()
    _full_sweep(store)
    passes = store.search_index_status()["sweep"]["passes"]

    monkeypatch.setattr(rl, "_TARGETED_SWEEP_MAX_ROWS", 5)
    store._max_rows = 20
    assert store.prune() == 20
    assert store._search_sweep_due is True
    assert store.search_index_status()["prune_removed"] == 0
    assert store.search_index_status()["sweep"]["passes"] == passes

    # The owed walk cleans up exactly as it did before 8.86.23.
    _full_sweep(store)
    assert _orphans(path) == (0, 0, 0)
    assert store.search_index_status()["sweep"]["passes"] == passes + 1


# ------------------------------------- F-DB-7: the orphan count only when owed


def test_no_orphan_query_runs_when_every_stored_link_is_covered(
    tmp_path: Path,
) -> None:
    """With no uncovered link the orphan subtraction is zero and is not asked.

    F-DB-7: the orphan ``LEFT JOIN`` (0.048 s at 100k, 0.951 s at 700k rows)
    counts how many of the *uncovered* links belong to requests that are gone
    -- a subset of the uncovered links. When there are none it can subtract
    nothing, so the query is skipped and the answer is the old join's.
    """

    store, _times = build_search_log(
        tmp_path / "covered" / "requests.db", rows=60, seed=5
    )
    settle_search_index(store)
    expected = old_search_index_coverage(store)
    conn = _attach(store)
    statements: list[str] = []
    conn.set_trace_callback(lambda sql: statements.append(" ".join(sql.split())))
    try:
        rows, covered = RequestLogStore._count_search_coverage(conn)
    finally:
        conn.close()
    assert {"rows": rows, "covered": covered} == expected
    assert not any("LEFT JOIN requests" in sql for sql in statements), statements
    store.close()


def test_the_orphan_query_runs_and_is_still_exact_when_links_are_uncovered(
    tmp_path: Path,
) -> None:
    store, _times = build_search_log(
        tmp_path / "uncovered" / "requests.db", rows=40, seed=9
    )
    settle_search_index(store)
    assert store._search is not None
    conn = _attach(store)
    with conn:
        address = conn.execute("SELECT sha FROM body_blobs LIMIT 1").fetchone()[0]
        conn.execute(
            "INSERT OR REPLACE INTO request_bodies (request_id, sha, input_sha)"
            " VALUES ('gone-request', ?, NULL)",
            (str(address),),
        )
    conn.close()
    index = sqlite3.connect(store._search.path)
    with index:
        index.execute("DELETE FROM blobs WHERE sha = unhex(?)", (str(address),))
    index.close()
    expected = old_search_index_coverage(store)
    conn = _attach(store)
    statements: list[str] = []
    conn.set_trace_callback(lambda sql: statements.append(" ".join(sql.split())))
    try:
        rows, covered = RequestLogStore._count_search_coverage(conn)
    finally:
        conn.close()
    assert {"rows": rows, "covered": covered} == expected
    assert any("LEFT JOIN requests" in sql for sql in statements), statements
    store.close()


# ----------------------------------------- R22: index prune / connect edges


def test_a_connect_failure_removing_pruned_index_entries_re_owes_the_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R22 (b): a failed index connect owes the sweep and prune reports its rows.

    ``_remove_pruned_index_entries`` opened the index connection outside its
    ``try``: the failure escaped into prune's ``except sqlite3.Error``, which
    logged the pass as failed and returned 0 although the log DELETE had
    committed, and never set ``_search_sweep_due``. On v8.96.14 prune()
    returned 0 and the flag stayed False.
    """

    path = tmp_path / "requests.db"
    _settled_store(path, _shared_records())
    store = RequestLogStore(path, max_rows=0)
    store.close()
    _full_sweep(store)
    assert store._search_sweep_due is False
    assert store._search is not None
    search_path = store._search.path.resolve()
    real_connect = sqlite3.connect
    failures = {"left": 1}

    def flaky_connect(
        database: Any = None, *args: Any, **kwargs: Any
    ) -> sqlite3.Connection:
        if (
            database is not None
            and Path(str(database)).resolve() == search_path
            and failures["left"]
        ):
            failures["left"] -= 1
            raise sqlite3.OperationalError("unable to open database file")
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(rl.sqlite3, "connect", flaky_connect)
    store._max_rows = 32
    assert store.prune() == 16, "prune misreported the rows it committed"
    assert store._search_sweep_due is True, "the failed removal did not owe the sweep"
    assert store._search_prune_removed == 0
    # The next idle tick's sweep removes the stale entries the removal missed.
    log = store._connect()
    index = sqlite3.connect(store._search.path)
    try:
        store._search_conn = index
        store._search_conn_thread = threading.get_ident()
        deadline = time.monotonic() + 30.0
        while store._search_sweep_due and time.monotonic() < deadline:
            store._run_search_index(log)
        assert store._search_sweep_due is False
    finally:
        store._search_conn = None
        store._search_conn_thread = None
        index.close()
        log.close()
    assert _orphans(path) == (0, 0, 0)
    _assert_identical(store, ("shared", "unique"))


def test_a_reinserted_body_keeps_correct_search_after_the_entry_was_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    force_index: list[int],
) -> None:
    """R22 (a): a body re-inserted after a prune stays findable.

    Another writer re-inserts the same content-addressed body between the
    prune's commit and this pass's index removal; the pass then removes the
    entry. The index query's fallback predicate has to keep the row -- the
    plain scan stays authoritative and the index answers the same rows. The
    indexed branch is forced here, so a branch that treated the uncovered row
    as no match would fail.
    """

    template = tmp_path / "template" / "requests.db"
    template.parent.mkdir()
    _settled_store(template, _shared_records())
    path = tmp_path / "run" / "requests.db"
    path.parent.mkdir()
    shutil.copyfile(template, path)
    shutil.copyfile(rs.search_index_path(template), rs.search_index_path(path))
    store = RequestLogStore(path, max_rows=0)
    store.close()
    assert store._search is not None
    log = store._connect()
    index = sqlite3.connect(store._search.path)
    store._search_conn = index
    store._search_conn_thread = threading.get_ident()
    real_remove = RequestLogStore._remove_pruned_index_entries
    resurrected = _record(200, 2_000.0, input_text="unique prompt 3 " * 20)
    inserted = {"done": False}

    def raced_remove(shas: set[str], epoch: int) -> None:
        if not inserted["done"]:
            inserted["done"] = True
            # The second writer's request, same body text: stored after the
            # prune's log DELETE committed and before the entries go.
            store._flush([resurrected], log)
        real_remove(store, shas, epoch)

    monkeypatch.setattr(store, "_remove_pruned_index_entries", raced_remove)
    try:
        store._max_rows = 32
        assert store.prune() == 16
        assert inserted["done"], "the prune named its rows and never called the removal"
        # The body is back in the log, linked to the resurrected request...
        with closing(sqlite3.connect(path)) as raw:
            link = raw.execute(
                "SELECT input_sha FROM request_bodies WHERE request_id = 'rec-00200'"
            ).fetchone()
            assert link is not None and link[0] is not None
            sha = str(link[0])
            assert (
                raw.execute("SELECT 1 FROM body_blobs WHERE sha = ?", (sha,)).fetchone()
                is not None
            )
            rid = int(
                raw.execute(
                    "SELECT rowid FROM requests WHERE id = 'rec-00200'"
                ).fetchone()[0]
            )
        # ...while the raced removal took its index entry.
        with closing(sqlite3.connect(store._search.path)) as idx:
            assert (
                idx.execute(
                    "SELECT 1 FROM blobs WHERE sha = unhex(?)", (sha,)
                ).fetchone()
                is None
            )
        # Searching still finds it -- through the index's own fallback -- and
        # answers exactly what the plain scan answers.
        expected = scan_rows(store, "unique", local="all")
        got = index_rows(store, "unique", local="all")
        assert got == expected
        assert (rid, 2_000.0) in expected
        assert (rid, 2_000.0) in got
        assert force_index, "the index prepared the search"
        _assert_identical(store, ("unique", "shared"))
    finally:
        monkeypatch.setattr(store, "_remove_pruned_index_entries", real_remove)
        store._search_conn = None
        store._search_conn_thread = None
        index.close()
        log.close()
