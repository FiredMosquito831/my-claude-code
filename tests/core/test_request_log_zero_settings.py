"""`REQUEST_LOG_MAX_ROWS=0` and `REQUEST_LOG_TEXT_MAX_CHARS=0` survive the read.

``getattr(settings, "request_log_max_rows", 50_000) or 50_000`` could not tell
a configured 0 from an unset value: it handed the fallback default to the store
instead of the 0 the operator saved. Both request-log settings give 0 a real,
documented meaning (``config/limits.py``: "0 keeps every request" and "0 stores
no text"), and a direct ``RequestLogStore(max_rows=0)`` already disables
pruning. These tests pin the store the settings produce, the prune that must
delete nothing at 0, the retune path, and the unchanged positive, default,
missing, ``None`` and malformed-value semantics.
"""

import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from my_claude_code.config.settings import Settings
from my_claude_code.core import request_log
from my_claude_code.core.request_log import (
    MAX_TEXT_CHARS,
    RequestLogStore,
    RequestRecord,
    retune_request_log_store,
    store_from_settings,
)

_BASE_TS = 1_790_000_000.0


def _record(index: int, *, text: str | None = None) -> RequestRecord:
    """One minimal record, newest last by ``ts_epoch``."""

    return RequestRecord(
        id=f"r{index:02d}",
        ts_epoch=_BASE_TS + index,
        endpoint="/v1/messages",
        protocol="anthropic",
        requested_model="claude-sonnet-4",
        provider="nvidia_nim",
        resolved_model="test-model",
        input_text=f"prompt {index}" if text is None else text,
        output_text=f"reply {index}" if text is None else text,
        status="success",
    )


def _rows(path: Path) -> list[tuple[str, str | None, str | None]]:
    """(id, input_text, output_text) of every stored request, oldest first."""

    with closing(sqlite3.connect(path)) as conn:
        return [
            (str(row[0]), row[1], row[2])
            for row in conn.execute(
                "SELECT id, input_text, output_text FROM requests ORDER BY ts_epoch"
            ).fetchall()
        ]


@pytest.fixture
def log_path(tmp_path: Path) -> Path:
    """A temp request-log database registered as the active path."""

    path = tmp_path / "requests.db"
    request_log.set_request_log_path(path)
    return path


def _seed(settings: Any, count: int) -> None:
    """Enqueue ``count`` records through the settings-built store, then close."""

    writer = store_from_settings(settings)
    assert writer is not None
    for index in range(count):
        writer.enqueue(_record(index))
    writer.close()


def test_env_max_rows_zero_builds_a_store_that_prunes_nothing(
    log_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``REQUEST_LOG_MAX_ROWS=0`` -> ``_max_rows`` 0, and ``prune()`` deletes nothing."""

    monkeypatch.setenv("REQUEST_LOG_MAX_ROWS", "0")
    settings = Settings()
    assert settings.request_log_max_rows == 0

    _seed(settings, 5)

    store = store_from_settings(settings)
    assert store is not None
    assert store._max_rows == 0
    assert store.prune() == 0
    assert [row[0] for row in _rows(log_path)] == [f"r{i:02d}" for i in range(5)]
    store.close()


def test_a_positive_max_rows_still_prunes_as_before(
    log_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same path with a positive cap deletes the oldest rows (control)."""

    monkeypatch.setenv("REQUEST_LOG_MAX_ROWS", "3")
    settings = Settings()
    assert settings.request_log_max_rows == 3

    _seed(settings, 5)

    store = store_from_settings(settings)
    assert store is not None
    assert store._max_rows == 3
    assert store.prune() == 2
    # The newest three by ts_epoch are kept; the oldest two are gone.
    assert [row[0] for row in _rows(log_path)] == ["r02", "r03", "r04"]
    store.close()


def test_the_default_settings_are_unchanged(log_path: Path) -> None:
    """No override: the shipped defaults reach the store exactly as before."""

    settings = Settings.model_validate({})
    assert settings.request_log_max_rows == 700_000
    assert settings.request_log_text_max_chars == 10_000_000

    store = store_from_settings(settings)
    assert store is not None
    assert store._max_rows == 700_000
    assert store._text_max_chars == 10_000_000
    assert store._compression_level == request_log._BODY_COMPRESSION_LEVEL
    assert store._queue_max_size == request_log._QUEUE_MAX_SIZE
    store.close()


def test_absent_or_none_settings_keep_the_old_fallback_defaults(log_path: Path) -> None:
    """Only an absent attribute or ``None`` falls back to the fallback default.

    The fallback numbers are the ones the ``getattr(...) or default`` form used
    when nothing at all was set: 50,000 rows and ``MAX_TEXT_CHARS``.
    """

    missing = store_from_settings(SimpleNamespace(request_log_enabled=True))
    assert missing is not None
    assert missing._max_rows == 50_000
    assert missing._text_max_chars == MAX_TEXT_CHARS
    assert missing._compression_level == request_log._BODY_COMPRESSION_LEVEL
    assert missing._queue_max_size == request_log._QUEUE_MAX_SIZE
    missing.close()

    request_log.reset_request_log_stores()
    none_values = store_from_settings(
        SimpleNamespace(
            request_log_enabled=True,
            request_log_max_rows=None,
            request_log_text_max_chars=None,
            request_log_compression_level=None,
            request_log_queue_max_size=None,
        )
    )
    assert none_values is not None
    assert none_values._max_rows == 50_000
    assert none_values._text_max_chars == MAX_TEXT_CHARS
    assert none_values._compression_level == request_log._BODY_COMPRESSION_LEVEL
    assert none_values._queue_max_size == request_log._QUEUE_MAX_SIZE
    none_values.close()


def test_retune_to_zero_reaches_the_open_store_and_prunes_nothing(
    log_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hot-apply retune path keeps a 0 instead of falling back to 50,000."""

    monkeypatch.setenv("REQUEST_LOG_MAX_ROWS", "123456")
    monkeypatch.setenv("REQUEST_LOG_TEXT_MAX_CHARS", "5000")
    _seed(Settings(), 5)

    store = store_from_settings(Settings())
    assert store is not None
    assert store._max_rows == 123456
    assert store._text_max_chars == 5000

    zero = Settings.model_validate(
        {"REQUEST_LOG_MAX_ROWS": "0", "REQUEST_LOG_TEXT_MAX_CHARS": "0"}
    )
    assert retune_request_log_store(zero) is store
    assert store._max_rows == 0
    assert store._text_max_chars == 0
    assert store.prune() == 0
    assert [row[0] for row in _rows(log_path)] == [f"r{i:02d}" for i in range(5)]

    # A later retune to a positive cap moves the same open store and prunes
    # against the new number, proving the retuned value is what the writer uses.
    assert (
        retune_request_log_store(Settings.model_validate({"REQUEST_LOG_MAX_ROWS": "2"}))
        is store
    )
    assert store._max_rows == 2
    assert store.prune() == 3
    assert [row[0] for row in _rows(log_path)] == ["r03", "r04"]
    store.close()


def test_text_max_chars_zero_is_kept_and_stores_no_text(
    log_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sibling with a documented 0: ``0 stores no text`` reaches the writer."""

    monkeypatch.setenv("REQUEST_LOG_TEXT_MAX_CHARS", "0")
    monkeypatch.setenv("REQUEST_LOG_COMPRESS_BODIES", "false")
    settings = Settings()
    assert settings.request_log_text_max_chars == 0

    store = store_from_settings(settings)
    assert store is not None
    assert store._text_max_chars == 0
    store.enqueue(_record(0, text="a prompt that must not be stored"))
    store.close()

    assert _rows(log_path) == [("r00", "", "")]


def test_a_positive_text_max_chars_still_caps_text(
    log_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Control for the sibling: a positive cap still truncates at that length."""

    monkeypatch.setenv("REQUEST_LOG_TEXT_MAX_CHARS", "4")
    monkeypatch.setenv("REQUEST_LOG_COMPRESS_BODIES", "false")
    settings = Settings()
    assert settings.request_log_text_max_chars == 4

    store = store_from_settings(settings)
    assert store is not None
    assert store._text_max_chars == 4
    store.enqueue(_record(0, text="abcdefgh"))
    store.close()

    assert _rows(log_path) == [("r00", "abcd", "abcd")]


def test_zero_valued_compression_and_queue_settings_keep_todays_behaviour(
    log_path: Path,
) -> None:
    """The two siblings with NO documented 0 meaning are deliberately untouched.

    ``REQUEST_LOG_COMPRESSION_LEVEL`` (valid range 1-22) and
    ``REQUEST_LOG_QUEUE_MAX_SIZE`` (100-10,000,000) are invalid at 0; Settings
    clamps them to the floor (1 and 100) before the store reads them.
    """

    clamped = Settings.model_validate(
        {
            "REQUEST_LOG_COMPRESSION_LEVEL": "0",
            "REQUEST_LOG_QUEUE_MAX_SIZE": "0",
        }
    )
    assert clamped.request_log_compression_level == 1
    assert clamped.request_log_queue_max_size == 100
    store = store_from_settings(clamped)
    assert store is not None
    assert store._compression_level == 1
    assert store._queue_max_size == 100
    store.close()

    # A raw object bypassing the Settings clamp keeps the pre-existing
    # `or default` fallback for a 0 in these two non-meaningful fields.
    request_log.reset_request_log_stores()
    raw = store_from_settings(
        SimpleNamespace(
            request_log_enabled=True,
            request_log_compression_level=0,
            request_log_queue_max_size=0,
        )
    )
    assert raw is not None
    assert raw._compression_level == request_log._BODY_COMPRESSION_LEVEL
    assert raw._queue_max_size == request_log._QUEUE_MAX_SIZE
    raw.close()


def test_the_int_setting_helper_keeps_zero_and_falls_back_only_on_none() -> None:
    """The shared helper's own contract, including a malformed value raising."""

    helper = request_log._int_setting_or_default
    assert helper(SimpleNamespace(value=0), "value", 50_000) == 0
    assert helper(SimpleNamespace(value="0"), "value", 50_000) == 0
    assert helper(SimpleNamespace(value=7), "value", 50_000) == 7
    assert helper(SimpleNamespace(value="7"), "value", 50_000) == 7
    assert helper(SimpleNamespace(value=None), "value", 50_000) == 50_000
    assert helper(SimpleNamespace(), "value", 50_000) == 50_000
    with pytest.raises(ValueError):
        helper(SimpleNamespace(value="not-a-number"), "value", 50_000)


def test_store_from_settings_with_zero_max_rows_is_a_real_store(
    log_path: Path,
) -> None:
    """The public factory accepts a plain 0 settings object unchanged."""

    store = store_from_settings(
        SimpleNamespace(request_log_enabled=True, request_log_max_rows=0)
    )
    assert isinstance(store, RequestLogStore)
    assert store is not None
    assert store._max_rows == 0
    store.close()
