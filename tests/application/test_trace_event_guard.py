"""F-HP-1b: the top-of-``trace_event`` guard and the raw-sink ``trace_enabled`` fix.

With a raw diagnostics setting on at ``LOG_LEVEL=INFO`` the raw sink is
installed at DEBUG, which lowered loguru's ``min_level`` to DEBUG and made
``trace_enabled()`` report True while no sink would keep a TRACE record. The
predicate now walks the live handler table and ignores the raw-only filter
(``RAW_ONLY_SINK_FILTER_ATTR``). ``trace_event`` asks it before building or
sanitizing its payload.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from loguru import logger

from my_claude_code.config import logging_config
from my_claude_code.config.logging_config import (
    configure_logging,
    configure_raw_diagnostics,
)
from my_claude_code.core import trace as trace_module
from my_claude_code.core.trace import trace_enabled, trace_event


def _rows(log_file: Path) -> list[dict]:
    logger.complete()
    text = log_file.read_text(encoding="utf-8").strip()
    return [json.loads(line) for line in text.splitlines()] if text else []


def _sanitize_refuses() -> Any:
    def refuse(_value: object) -> object:
        raise AssertionError("trace payload was built while no sink takes DEBUG")

    return refuse


def test_no_record_is_built_at_info(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_file = tmp_path / "info.log"
    configure_logging(str(log_file), force=True, level="INFO")
    assert trace_enabled() is False
    monkeypatch.setattr(trace_module, "sanitize_trace_value", _sanitize_refuses())

    trace_event(stage="provider", event="provider.request.sent", source="provider", n=1)

    assert _rows(log_file) == []


def test_the_debug_row_is_byte_identical_to_the_unguarded_payload(
    tmp_path: Path,
) -> None:
    log_file = tmp_path / "debug.log"
    configure_logging(str(log_file), force=True, level="DEBUG")
    assert trace_enabled() is True

    fields = {
        "stage": "provider",
        "event": "provider.request.sent",
        "source": "provider",
        "provider": "p",
        "request_id": "req_guard",
        "nested": {"api_key": "sk-secret", "list": [1, "two"]},
    }
    expected_payload = trace_module.sanitize_trace_value(fields)
    trace_event(**fields)

    rows = _rows(log_file)
    sent = [row for row in rows if row.get("event") == "provider.request.sent"]
    assert len(sent) == 1
    row = sent[0]
    assert row["level"] == "DEBUG"
    assert row["message"] == "TRACE provider.request.sent"
    assert row["module"] == "my_claude_code.core.trace"
    assert row["function"] == "trace_event"
    assert row["trace"] is True
    for key, value in expected_payload.items():
        assert row[key] == value
    assert row["nested"]["api_key"] == "<redacted>"
    # The payload keys survive as the exact sanitized mapping.
    payload_keys = list(expected_payload)
    assert [key for key in row if key in expected_payload] == payload_keys


def test_a_raw_only_sink_at_info_is_not_a_debug_sink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_dir = tmp_path / "logs"
    log_file = log_dir / "server.log"
    configure_logging(str(log_file), force=True, level="INFO")
    raw_path = log_dir / "raw-diagnostics.log"
    assert configure_raw_diagnostics(raw_path, sse=True)
    try:
        # The caveat: loguru's min_level is DEBUG because of the raw sink.
        assert logger._core.min_level == logger.level("DEBUG").no
        assert trace_enabled() is False

        monkeypatch.setattr(trace_module, "sanitize_trace_value", _sanitize_refuses())
        trace_event(stage="provider", event="provider.request.sent", source="provider")

        # Raw diagnostics themselves are unchanged.
        logger.debug("SSE_EVENT: content_block_delta - {}", 'data: {"x": 1}')
        logger.complete()
        assert _rows(log_file) == []
        raw = raw_path.read_text(encoding="utf-8")
        assert "RAW_SSE" in raw
        assert "TRACE" not in raw
    finally:
        configure_raw_diagnostics(raw_path, sse=False)


def test_mixed_debug_and_raw_sinks_keep_the_trace_row(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    log_file = log_dir / "server.log"
    configure_logging(str(log_file), force=True, level="DEBUG")
    raw_path = log_dir / "raw-diagnostics.log"
    assert configure_raw_diagnostics(raw_path, sse=True)
    try:
        assert trace_enabled() is True
        trace_event(stage="provider", event="provider.request.sent", source="provider")
        logger.debug("SSE_EVENT: ping")
        logger.complete()
        rows = _rows(log_file)
        sent = [row for row in rows if row.get("event") == "provider.request.sent"]
        assert len(sent) == 1
        assert sent[0]["trace"] is True
        raw = raw_path.read_text(encoding="utf-8")
        assert "RAW_SSE" in raw
        assert "TRACE" not in raw
    finally:
        configure_raw_diagnostics(raw_path, sse=False)


def test_an_unknown_debug_filter_counts_as_accepting(tmp_path: Path) -> None:
    log_file = tmp_path / "unknown.log"
    configure_logging(str(log_file), force=True, level="INFO")
    raw_path = tmp_path / "raw.log"
    assert configure_raw_diagnostics(raw_path, sse=True)
    seen: list[str] = []
    sink_id = logger.add(
        lambda message: seen.append(str(message)),
        level="DEBUG",
        format="{message}",
        filter=lambda _record: True,
    )
    try:
        assert trace_enabled() is True
        trace_event(stage="provider", event="provider.request.sent", source="provider")
        logger.complete()
        assert any("TRACE provider.request.sent" in item for item in seen)
    finally:
        logger.remove(sink_id)
        configure_raw_diagnostics(raw_path, sse=False)


def test_the_dynamic_level_change_still_flips_the_answer(tmp_path: Path) -> None:
    log_file = tmp_path / "dynamic.log"
    configure_logging(str(log_file), force=True, level="INFO")
    raw_path = tmp_path / "raw-dynamic.log"
    assert configure_raw_diagnostics(raw_path, sse=True)
    try:
        assert trace_enabled() is False
        configure_logging(str(log_file), level="DEBUG")
        assert trace_enabled() is True
        configure_logging(str(log_file), level="INFO")
        assert trace_enabled() is False
    finally:
        configure_raw_diagnostics(raw_path, sse=False)


def test_the_raw_only_marker_is_wired_between_the_two_modules() -> None:
    assert trace_module.RAW_ONLY_SINK_FILTER_ATTR == "mcc_raw_only_sink"
    assert logging_config._is_raw_record.mcc_raw_only_sink is True
    assert logging_config._is_raw_record({"message": "SSE_EVENT: x", "name": "m"})
    assert not logging_config._is_raw_record({"message": "TRACE x", "name": "m"})
