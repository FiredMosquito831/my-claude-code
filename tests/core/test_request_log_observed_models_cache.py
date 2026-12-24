"""The observed-served-models readout is memoised for a short TTL (L-1, R19).

The readout is proof-of-entitlement for a model listing, not a request-path
answer. It used to run its per-provider aggregate on every listing call (about
a second at production log size). A bounded TTL memo serves identical answers
inside its window and recomputes once it has expired, so a newly served model
appears with a stated staleness bound rather than never.
"""

import sqlite3
import time

from my_claude_code.core import request_log
from my_claude_code.core.request_log import observed_served_models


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
