"""Tests for config/logging_config.py."""

import json
import logging
from pathlib import Path
from unittest.mock import patch

from loguru import logger

from my_claude_code.config import logging_config
from my_claude_code.config.logging_config import configure_logging


def test_configure_logging_creates_parent_directories(tmp_path) -> None:
    """Nested log path: parent directories are created before truncating."""
    log_file = tmp_path / "nested" / "dir" / "app.log"
    configure_logging(str(log_file), force=True)
    assert log_file.is_file()


def test_configure_logging_writes_json_to_file(tmp_path):
    """configure_logging writes JSON lines to the specified file."""
    log_file = str(tmp_path / "test.log")
    configure_logging(log_file, force=True)

    # Emit a log via stdlib (intercepted to loguru)
    logger = logging.getLogger("test.module")
    logger.info("Test message for JSON")

    # Force flush - loguru may buffer
    from loguru import logger as loguru_logger

    loguru_logger.complete()

    content = Path(log_file).read_text(encoding="utf-8")
    lines = [line for line in content.strip().split("\n") if line]
    assert len(lines) >= 1

    # Each line should be valid JSON
    for line in lines:
        record = json.loads(line)
        assert "text" in record or "message" in record or "record" in record


def test_configure_logging_idempotent(tmp_path):
    """configure_logging is idempotent - safe to call twice with force."""
    log_file = str(tmp_path / "test.log")
    configure_logging(log_file, force=True)
    configure_logging(log_file, force=True)  # Should not raise

    logger = logging.getLogger("test.idempotent")
    logger.info("After second configure")


def test_configure_logging_replaces_sink_when_path_changes(tmp_path):
    """A path-only restart switches destinations without truncating either file."""
    first_log = tmp_path / "first.log"
    second_log = tmp_path / "nested" / "second.log"
    configure_logging(first_log, force=True)

    logger.info("first destination")
    from loguru import logger as loguru_logger

    loguru_logger.complete()
    configure_logging(second_log)
    logger.info("second destination")
    loguru_logger.complete()

    first_text = first_log.read_text(encoding="utf-8")
    second_text = second_log.read_text(encoding="utf-8")
    assert "first destination" in first_text
    assert "second destination" not in first_text
    assert "second destination" in second_text


def test_telegram_bot_token_redacted_in_message_field(tmp_path) -> None:
    log_file = str(tmp_path / "redact.log")
    configure_logging(log_file, force=True, verbose_third_party=False)
    token = "123456:ABCDEF-ghij-klm"
    logger.info("Calling {}", f"https://api.telegram.org/bot{token}/getMe")
    logger.complete()
    text = Path(log_file).read_text(encoding="utf-8")
    assert token not in text
    assert "bot<redacted>/" in text or "redacted" in text


def test_bearer_substring_redacted_in_log_file(tmp_path) -> None:
    log_file = str(tmp_path / "bearer.log")
    configure_logging(log_file, force=True, verbose_third_party=False)
    secret = "ya29.secret-token-abc"
    logger.info("Request headers: Authorization: Bearer {}", secret)
    logger.complete()
    text = Path(log_file).read_text(encoding="utf-8")
    assert secret not in text
    assert "Bearer" in text


def test_httpx_logger_quieted_when_not_verbose_third_party(tmp_path) -> None:
    log_file = str(tmp_path / "quiet.log")
    configure_logging(log_file, force=True, verbose_third_party=False)
    assert logging.getLogger("httpx").level >= logging.WARNING
    assert logging.getLogger("httpcore").level >= logging.WARNING


def test_httpx_resets_to_notset_when_verbose_third_party(tmp_path) -> None:
    log_file = str(tmp_path / "verbose.log")
    configure_logging(log_file, force=True, verbose_third_party=True)
    assert logging.getLogger("httpx").level == logging.NOTSET


def test_configure_logging_respects_level(tmp_path) -> None:
    """INFO level suppresses DEBUG messages from the file sink."""
    log_file = str(tmp_path / "level.log")
    configure_logging(log_file, force=True, level="INFO")

    logger.debug("should not appear")
    logger.info("should appear")
    logger.complete()

    text = Path(log_file).read_text(encoding="utf-8")
    assert "should appear" in text
    assert "should not appear" not in text


def test_configure_logging_defaults_to_info(tmp_path) -> None:
    """Customer default keeps lifecycle logs while suppressing debug diagnostics."""
    log_file = str(tmp_path / "default.log")
    configure_logging(log_file, force=True)

    logger.debug("debug message")
    logger.info("info message")
    logger.complete()

    text = Path(log_file).read_text(encoding="utf-8")
    assert "debug message" not in text
    assert "info message" in text


def test_the_file_sink_buffers_on_the_emitter_and_keeps_its_own_rotation(
    tmp_path,
) -> None:
    """8.86.13: ``enqueue=False``; the bounded buffer is the emitter's contact.

    7.69.6 removed loguru's own ``rotation``/``retention`` from this call --
    loguru's rotation has no hook for "the rename failed because another
    process holds the file, keep going anyway" (INVESTIGATION-SELF-INFLICTED-
    LOAD.md §6). ``_ServerLogSink`` does its own size check and rename with
    that fallback, and ``_sweep_rotated_logs`` reads ``retain_files``.

    8.86.13 also removed ``enqueue=True``: loguru's queue is a few-KB OS pipe,
    and our per-record flush let a stalled sink block every thread that logs,
    the event loop included (INVESTIGATION-RACES-AND-LOCKS R1). The sink loguru
    writes to is a ``_BufferedLogSink`` -- append to memory, return -- and the
    unchanged ``_ServerLogSink`` is what its flusher thread writes through.
    """
    log_file = tmp_path / "bounded.log"

    with patch.object(logging_config.logger, "add", return_value=1) as add:
        sink_id, sink = logging_config._add_file_sink(log_file, "INFO", retain_files=10)

    assert sink_id == 1
    assert isinstance(sink, logging_config._BufferedLogSink)
    assert isinstance(sink._writer, logging_config._ServerLogSink)
    assert add.call_args.args[0] is sink
    assert "rotation" not in add.call_args.kwargs
    assert "retention" not in add.call_args.kwargs
    assert add.call_args.kwargs["enqueue"] is False
    assert add.call_args.kwargs["format"] is logging_config._serialize_with_context
    sink.stop()


def test_file_sink_retain_files_zero_still_builds_a_sink(tmp_path) -> None:
    """``retain_files=0`` (keep every rotated file) builds the same sink.

    The value is no longer read here at all -- ``_sweep_rotated_logs`` is
    where ``0`` means "keep them all" -- so this call succeeds identically
    either way.
    """
    log_file = tmp_path / "unbounded.log"

    with patch.object(logging_config.logger, "add", return_value=1):
        sink_id, sink = logging_config._add_file_sink(log_file, "INFO", retain_files=0)

    assert sink_id == 1
    assert isinstance(sink, logging_config._BufferedLogSink)
    sink.stop()


def test_configure_logging_handles_level_change_on_restart(tmp_path) -> None:
    """Restart with a different level replaces the sink without truncating."""
    log_file = str(tmp_path / "restart.log")

    # First call: DEBUG level
    configure_logging(log_file, force=True, level="DEBUG")
    logger.debug("first debug")
    logger.complete()

    # Second call: change to INFO (simulates supervised restart)
    configure_logging(log_file, level="INFO")
    logger.debug("second debug")
    logger.info("second info")
    logger.complete()

    text = Path(log_file).read_text(encoding="utf-8")
    # First DEBUG message was written before the level change
    assert "first debug" in text
    # Second DEBUG is suppressed by the new INFO level
    assert "second debug" not in text
    # INFO messages appear regardless
    assert "second info" in text


def test_configure_logging_skips_when_level_unchanged(tmp_path) -> None:
    """When level hasn't changed, the existing sink is reused."""
    log_file = str(tmp_path / "same.log")
    configure_logging(log_file, force=True, level="WARNING")
    logger.warning("first warning")
    logger.complete()

    # Second call with same level — should be a no-op for the sink
    configure_logging(log_file, level="WARNING")
    logger.warning("second warning")
    logger.complete()

    text = Path(log_file).read_text(encoding="utf-8")
    assert "first warning" in text
    assert "second warning" in text


def test_configure_logging_updates_verbosity_on_same_level(tmp_path) -> None:
    """When verbose_third_party changes but level stays the same, third-party
    logger levels are updated without touching the file sink."""
    log_file = str(tmp_path / "verbosity.log")

    # Start with verbosity off (third-party loggers at WARNING)
    configure_logging(log_file, force=True, level="DEBUG", verbose_third_party=False)
    assert logging.getLogger("httpx").level >= logging.WARNING
    assert logging.getLogger("httpcore").level >= logging.WARNING
    assert logging.getLogger("telegram").level >= logging.WARNING

    # Restart with same level but verbosity on
    configure_logging(log_file, level="DEBUG", verbose_third_party=True)
    assert logging.getLogger("httpx").level == logging.NOTSET
    assert logging.getLogger("httpcore").level == logging.NOTSET
    assert logging.getLogger("telegram").level == logging.NOTSET

    # Log file sink still works
    logger.info("still logging")
    logger.complete()
    assert "still logging" in Path(log_file).read_text(encoding="utf-8")


# ------------------------------------------------------- the sweep's own guard


def _rotated(directory: Path, count: int, *, stem: str = "server") -> list[Path]:
    """Create ``count`` rotated ``<stem>.<n>.log`` files, oldest first."""
    import os
    import time

    files = []
    base = time.time() - count
    for index in range(count):
        path = directory / f"{stem}.{index}.log"
        path.write_text(f"rotated {index}\n", encoding="utf-8")
        os.utime(path, (base + index, base + index))
        files.append(path)
    return files


def test_sweep_removes_only_the_oldest_beyond_the_cap(tmp_path) -> None:
    log_file = tmp_path / "server.log"
    log_file.write_text("current\n", encoding="utf-8")
    rotated = _rotated(tmp_path, 6)

    logging_config._sweep_rotated_logs(log_file, 2)

    assert log_file.exists()
    assert [path.name for path in sorted(tmp_path.glob("server.*.log"))] == [
        "server.4.log",
        "server.5.log",
    ]
    assert not rotated[0].exists()


def test_sweep_is_skipped_when_the_directory_holds_absurdly_many_files(
    tmp_path, monkeypatch
) -> None:
    """The guard tests what was *found*, not the cap.

    Until 6.41.1 the code read ``if retain_files >= _MAX_ROTATED_FILES`` --
    comparing a small user setting against 100,000, so it could never fire.
    The documented "refuse to bulk-delete on a guess" protection did not exist:
    a wrong glob or a wrong directory would have been swept anyway.
    """
    log_file = tmp_path / "server.log"
    log_file.write_text("current\n", encoding="utf-8")
    _rotated(tmp_path, 5)
    monkeypatch.setattr(logging_config, "_MAX_ROTATED_FILES", 3)

    logging_config._sweep_rotated_logs(log_file, 1)

    assert len(list(tmp_path.glob("server.*.log"))) == 5


def test_sweep_still_runs_just_below_the_guard(tmp_path, monkeypatch) -> None:
    """The guard must not be so eager that ordinary retention stops working."""
    log_file = tmp_path / "server.log"
    log_file.write_text("current\n", encoding="utf-8")
    _rotated(tmp_path, 4)
    monkeypatch.setattr(logging_config, "_MAX_ROTATED_FILES", 5)

    logging_config._sweep_rotated_logs(log_file, 1)

    assert len(list(tmp_path.glob("server.*.log"))) == 1


def test_sweep_never_touches_the_request_database(tmp_path) -> None:
    """The glob is ``server.*.log``; ``logs/`` also holds the analytics store."""
    log_file = tmp_path / "server.log"
    log_file.write_text("current\n", encoding="utf-8")
    _rotated(tmp_path, 5)
    database = tmp_path / "requests.db"
    database.write_bytes(b"sqlite")
    wal = tmp_path / "requests.db-wal"
    wal.write_bytes(b"wal")
    websearch = tmp_path / "websearch.db"
    websearch.write_bytes(b"sqlite")

    logging_config._sweep_rotated_logs(log_file, 1)

    assert database.exists()
    assert wal.exists()
    assert websearch.exists()


def test_retain_files_setting_rejects_a_value_outside_its_range(monkeypatch) -> None:
    """The bound lives on the field, not only in ``configure_logging``.

    A negative value was silently clamped to "keep all"; a value at or above
    the sweep's own guard disabled the sweep. Neither is a thing a user can
    mean, and neither said so.
    """
    import pytest
    from pydantic import ValidationError

    from my_claude_code.config.settings import Settings

    field = Settings.model_fields["server_log_retain_files"]
    bounds = {
        type(metadata).__name__: getattr(metadata, "ge", getattr(metadata, "le", None))
        for metadata in field.metadata
    }
    assert bounds, "server_log_retain_files must carry a range"

    def build(value: str) -> Settings:
        monkeypatch.setenv("SERVER_LOG_RETAIN_FILES", value)
        return Settings()

    with pytest.raises(ValidationError):
        build("-1")
    with pytest.raises(ValidationError):
        build("100001")
    assert build("0").server_log_retain_files == 0
    assert build("100000").server_log_retain_files == 100_000


def test_a_start_rotates_the_previous_server_log_instead_of_truncating_it(
    tmp_path,
) -> None:
    """R7: a restart used to destroy the one file that explains a restart.

    ``configure_logging`` opened with ``log_path.write_text("")``, so the
    history of every hang investigated so far had to be reconstructed from
    database rows and file mtimes.
    """

    log_path = tmp_path / "server.log"
    log_path.write_text("the run that is being investigated\n", encoding="utf-8")

    logging_config.configure_logging(log_path, force=True)
    logger.complete()

    rotated = sorted(tmp_path.glob("server.*.log"))
    assert len(rotated) == 1, rotated
    assert "the run that is being investigated" in rotated[0].read_text(
        encoding="utf-8"
    )
    # And the live log is the new run's, not the old one's.
    assert "the run that is being investigated" not in log_path.read_text(
        encoding="utf-8"
    )


def test_the_first_start_of_all_has_nothing_to_rotate(tmp_path) -> None:
    """No previous log, and an empty one, are both nothing to keep."""

    log_path = tmp_path / "server.log"
    logging_config.configure_logging(log_path, force=True)
    logger.complete()
    assert not list(tmp_path.glob("server.*.log"))

    # An empty file is not history either -- rotating it would spend one of the
    # retained slots on nothing.
    log_path.write_text("", encoding="utf-8")
    logging_config.configure_logging(log_path, force=True)
    logger.complete()
    assert not list(tmp_path.glob("server.*.log"))


def test_rotation_stays_inside_the_retain_cap(tmp_path) -> None:
    """The rotated logs a restart leaves behind are the sweep's to cap.

    Rotating on every start without a cap would turn a crash loop into a
    directory of thousands of files, so the two have to be one mechanism:
    ``SERVER_LOG_RETAIN_FILES`` counts loguru's rotations and these together.
    """

    log_path = tmp_path / "server.log"
    for run in range(6):
        log_path.write_text(f"run {run}\n", encoding="utf-8")
        logging_config.configure_logging(log_path, force=True, retain_files=2)
        logger.complete()

    rotated = sorted(tmp_path.glob("server.*.log"))
    assert len(rotated) == 2, rotated
    # The two kept are the newest two, so the most recent restart is always
    # the one still on disk.
    kept = {path.read_text(encoding="utf-8").strip() for path in rotated}
    assert kept == {"run 4", "run 5"}
