"""Atomic, non-secret disk persistence for UsageReadStore and UsageHeaderObserver.

Stores warm readings, attempt records (including ``last_good`` preservation),
and allow-listed passive header/quota snapshots in ``MCC_CONFIG_DIR/usage_cache.json``
so server restarts immediately serve warm usage metrics without waiting for new
upstream traffic.

Never persists credentials, OAuth tokens, API keys, cookies, or raw error bodies
(``IV.5``). All string fields pass through :func:`redact_sensitive_error_text`,
writes are staged atomically via a sibling temp file + ``os.replace`` with
``0o600`` permissions where supported, and corrupt/incompatible files are
discarded safely with a warning.
"""

import contextlib
import json
import os
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from loguru import logger

from my_claude_code.core.diagnostics import redact_sensitive_error_text
from my_claude_code.core.usage_capture import OBSERVER, UsageHeaderObserver

from .reading import READINGS, UsageReadStore

__all__ = [
    "USAGE_CACHE_SCHEMA_VERSION",
    "UsageCacheManager",
    "arm_usage_cache",
    "flush_usage_cache",
    "load_usage_cache",
    "reset_usage_cache",
    "save_usage_cache",
]

USAGE_CACHE_SCHEMA_VERSION = 1
_ATOMIC_TMP_SUFFIX = ".mcc-tmp"
_DEFAULT_DEBOUNCE_SECONDS = 1.5
_FORBIDDEN_KEY_NAMES = frozenset(
    {
        "access_token",
        "api_key",
        "api_keys",
        "authorization",
        "cookie",
        "cookies",
        "id_token",
        "password",
        "raw_body",
        "refresh_token",
        "secret",
        "set-cookie",
        "token",
    }
)


def _sanitize_value(value: Any) -> Any:
    """Recursively redact sensitive strings and strip any forbidden secret keys."""

    if isinstance(value, str):
        return redact_sensitive_error_text(value)
    if isinstance(value, list):
        return [_sanitize_value(item) for item in value]
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for raw_key, item in value.items():
            key = str(raw_key)
            if key.strip().lower() in _FORBIDDEN_KEY_NAMES:
                continue
            cleaned[key] = _sanitize_value(item)
        return cleaned
    return value


def _build_document(
    readings: UsageReadStore,
    observer: UsageHeaderObserver,
    *,
    written_at: float | None = None,
) -> dict[str, Any]:
    """Build a schema-versioned, secret-free usage cache document."""

    return {
        "schema_version": USAGE_CACHE_SCHEMA_VERSION,
        "written_at": time.time() if written_at is None else float(written_at),
        "readings": _sanitize_value(readings.export_state()),
        "observer": _sanitize_value(observer.export_state()),
    }


def _write_atomically(path: Path, data: Mapping[str, Any]) -> None:
    """Stage JSON bytes in a sibling file, apply 0o600 where supported, and replace."""

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + _ATOMIC_TMP_SUFFIX)
    payload = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8")
    try:
        tmp_path.write_bytes(payload)
        if os.name != "nt":
            with contextlib.suppress(OSError):
                os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, path)
        if os.name != "nt":
            with contextlib.suppress(OSError):
                os.chmod(path, 0o600)
    except OSError:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def save_usage_cache(
    path: Path,
    *,
    readings: UsageReadStore = READINGS,
    observer: UsageHeaderObserver = OBSERVER,
    written_at: float | None = None,
) -> None:
    """Write the current store and observer snapshots atomically to ``path``."""

    document = _build_document(readings, observer, written_at=written_at)
    _write_atomically(path, document)


def load_usage_cache(
    path: Path,
    *,
    readings: UsageReadStore = READINGS,
    observer: UsageHeaderObserver = OBSERVER,
) -> bool:
    """Load cached snapshots from ``path``; discard and warn on corrupt data."""

    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return False
    except OSError as exc:
        logger.warning("USAGE CACHE: cannot read {}: {}", path, exc)
        return False
    if not raw.strip():
        return False
    try:
        document = json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.warning("USAGE CACHE: discarding corrupt JSON in {}: {}", path, exc)
        return False
    if not isinstance(document, Mapping):
        logger.warning("USAGE CACHE: discarding non-object cache in {}", path)
        return False
    version = document.get("schema_version")
    if version != USAGE_CACHE_SCHEMA_VERSION:
        logger.warning(
            "USAGE CACHE: discarding unsupported schema_version {!r} in {}",
            version,
            path,
        )
        return False
    readings.load_state(_sanitize_value(document.get("readings")))
    observer.load_state(_sanitize_value(document.get("observer")))
    return True


class UsageCacheManager:
    """Debounced atomic persistence coordinator for usage readings and observers."""

    def __init__(
        self,
        *,
        readings: UsageReadStore = READINGS,
        observer: UsageHeaderObserver = OBSERVER,
        debounce_seconds: float = _DEFAULT_DEBOUNCE_SECONDS,
    ) -> None:
        self._readings = readings
        self._observer = observer
        self._debounce = max(0.0, float(debounce_seconds))
        self._lock = threading.Lock()
        self._path: Path | None = None
        self._timer: threading.Timer | None = None
        self._dirty = False

    @property
    def path(self) -> Path | None:
        with self._lock:
            return self._path

    def arm(self, path: Path) -> bool:
        """Bind to ``path``, load any warm snapshot, and subscribe to updates."""

        with self._lock:
            self._cancel_timer_locked()
            self._path = path
            self._dirty = False
        loaded = load_usage_cache(
            path, readings=self._readings, observer=self._observer
        )
        self._readings.set_on_change(self.mark_dirty)
        self._observer.set_on_change(self.mark_dirty)
        return loaded

    def mark_dirty(self) -> None:
        """Schedule a debounced write if persistence is armed."""

        flush_now = False
        with self._lock:
            if self._path is None:
                return
            self._dirty = True
            if self._debounce <= 0:
                flush_now = True
            elif self._timer is None:
                timer = threading.Timer(self._debounce, self.flush)
                timer.daemon = True
                self._timer = timer
                timer.start()
        if flush_now:
            self.flush()

    def flush(self) -> bool:
        """Write pending snapshots atomically now. Returns whether a write ran."""

        with self._lock:
            self._cancel_timer_locked()
            path = self._path
            if path is None or not self._dirty:
                return False
            self._dirty = False
        try:
            save_usage_cache(path, readings=self._readings, observer=self._observer)
            return True
        except OSError as exc:
            logger.warning("USAGE CACHE: failed to write {}: {}", path, exc)
            return False

    def reset(self) -> None:
        """Disarm persistence and cancel any pending timer without writing."""

        self._readings.set_on_change(None)
        self._observer.set_on_change(None)
        with self._lock:
            self._cancel_timer_locked()
            self._path = None
            self._dirty = False

    def _cancel_timer_locked(self) -> None:
        timer = self._timer
        self._timer = None
        if timer is not None:
            timer.cancel()


USAGE_CACHE = UsageCacheManager()


def arm_usage_cache(path: Path, *, debounce_seconds: float | None = None) -> bool:
    """Arm the process-wide usage cache at ``path`` and load warm snapshots."""

    if debounce_seconds is not None:
        with USAGE_CACHE._lock:
            USAGE_CACHE._debounce = max(0.0, float(debounce_seconds))
    return USAGE_CACHE.arm(path)


def flush_usage_cache() -> bool:
    """Flush any dirty snapshots to disk immediately."""

    return USAGE_CACHE.flush()


def reset_usage_cache() -> None:
    """Disarm the process-wide usage cache (for tests)."""

    USAGE_CACHE.reset()
