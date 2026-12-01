"""Single-flight coordination and failure backoff for external catalogue fetches."""

import asyncio
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_BACKOFF_BASE_SECONDS = 30.0
DEFAULT_BACKOFF_MAX_SECONDS = 3600.0


def _resolve_path(path: Path) -> Path:
    try:
        return path.resolve()
    except OSError:
        return path


def _swallow_task_exception(task: asyncio.Task[Any]) -> None:
    if task.cancelled():
        return
    task.exception()


@dataclass(slots=True)
class _PathRefreshState:
    consecutive_failures: int = 0
    backoff_until: float | None = None
    last_error: str = ""
    last_attempt_at: float | None = None
    last_success_at: float | None = None


class CatalogueRefreshCoordinator[T]:
    """Per-path single-flight task coalescer with exponential failure backoff."""

    def __init__(
        self,
        *,
        base_backoff_seconds: float = DEFAULT_BACKOFF_BASE_SECONDS,
        max_backoff_seconds: float = DEFAULT_BACKOFF_MAX_SECONDS,
    ) -> None:
        self._base_backoff_seconds = max(1.0, float(base_backoff_seconds))
        self._max_backoff_seconds = max(
            self._base_backoff_seconds, float(max_backoff_seconds)
        )
        self._lock = threading.Lock()
        self._in_flight: dict[tuple[Path, int], asyncio.Task[T]] = {}
        self._states: dict[Path, _PathRefreshState] = {}

    def is_backed_off(self, path: Path, *, now: float | None = None) -> bool:
        """Return whether ``path`` is currently inside a failure cooldown window."""

        resolved = _resolve_path(path)
        current = time.time() if now is None else float(now)
        with self._lock:
            state = self._states.get(resolved)
            return bool(
                state is not None
                and state.backoff_until is not None
                and current < state.backoff_until
            )

    def record_success(self, path: Path, *, now: float | None = None) -> None:
        """Clear failure streak and record a successful revalidation/fetch."""

        resolved = _resolve_path(path)
        current = time.time() if now is None else float(now)
        with self._lock:
            state = self._states.setdefault(resolved, _PathRefreshState())
            state.consecutive_failures = 0
            state.backoff_until = None
            state.last_error = ""
            state.last_attempt_at = current
            state.last_success_at = current

    def record_failure(
        self,
        path: Path,
        reason: str = "",
        *,
        retry_after: float | None = None,
        now: float | None = None,
    ) -> float:
        """Advance the failure streak and set the next backoff deadline."""

        resolved = _resolve_path(path)
        current = time.time() if now is None else float(now)
        with self._lock:
            state = self._states.setdefault(resolved, _PathRefreshState())
            state.consecutive_failures += 1
            exponent = min(state.consecutive_failures - 1, 16)
            delay = min(
                self._max_backoff_seconds,
                self._base_backoff_seconds * (2**exponent),
            )
            if retry_after is not None and retry_after > 0:
                delay = max(delay, min(self._max_backoff_seconds, float(retry_after)))
            state.backoff_until = current + delay
            state.last_error = reason.strip()
            state.last_attempt_at = current
            return delay

    def in_flight_task(
        self, path: Path, *, loop: asyncio.AbstractEventLoop | None = None
    ) -> asyncio.Task[T] | None:
        """Return the active in-flight task for ``path`` on ``loop``, if any."""

        if loop is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return None
        resolved = _resolve_path(path)
        key = (resolved, id(loop))
        with self._lock:
            task = self._in_flight.get(key)
            if task is not None and not task.done():
                return task
            return None

    def schedule(
        self,
        path: Path,
        coro_factory: Callable[[], Awaitable[T]],
        *,
        respect_backoff: bool = True,
    ) -> asyncio.Task[T] | None:
        """Return an in-flight task for ``path`` or create one if allowed."""

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None
        resolved = _resolve_path(path)
        key = (resolved, id(loop))
        now = time.time()
        with self._lock:
            existing = self._in_flight.get(key)
            if existing is not None and not existing.done():
                return existing
            if respect_backoff:
                state = self._states.get(resolved)
                if (
                    state is not None
                    and state.backoff_until is not None
                    and now < state.backoff_until
                ):
                    return None

            async def _runner() -> T:
                return await coro_factory()

            task = loop.create_task(_runner())
            self._in_flight[key] = task

            def _cleanup(finished: asyncio.Task[T]) -> None:
                with self._lock:
                    if self._in_flight.get(key) is finished:
                        self._in_flight.pop(key, None)
                _swallow_task_exception(finished)

            task.add_done_callback(_cleanup)
            return task

    async def run(
        self,
        path: Path,
        coro_factory: Callable[[], Awaitable[T]],
        *,
        respect_backoff: bool = True,
        backoff_result: T,
    ) -> T:
        """Join an active refresh for ``path`` or run a new single-flight fetch."""

        existing = self.in_flight_task(path)
        if existing is not None:
            return await asyncio.shield(existing)
        if respect_backoff and self.is_backed_off(path):
            return backoff_result
        task = self.schedule(path, coro_factory, respect_backoff=respect_backoff)
        if task is None:
            return backoff_result
        return await asyncio.shield(task)

    def status(self, path: Path, *, now: float | None = None) -> dict[str, Any]:
        """Return a JSON-safe status snapshot for ``path``."""

        resolved = _resolve_path(path)
        current = time.time() if now is None else float(now)
        with self._lock:
            state = self._states.get(resolved)
            in_flight = any(
                key[0] == resolved and not task.done()
                for key, task in self._in_flight.items()
            )
            if state is None:
                return {
                    "in_flight": in_flight,
                    "consecutive_failures": 0,
                    "backoff_until": None,
                    "backed_off": False,
                    "last_error": "",
                    "last_attempt_at": None,
                    "last_success_at": None,
                }
            backed_off = (
                state.backoff_until is not None and current < state.backoff_until
            )
            return {
                "in_flight": in_flight,
                "consecutive_failures": state.consecutive_failures,
                "backoff_until": state.backoff_until,
                "backed_off": backed_off,
                "last_error": state.last_error,
                "last_attempt_at": state.last_attempt_at,
                "last_success_at": state.last_success_at,
            }

    def reset(self) -> None:
        """Clear all failure backoff and task tracking state. Tests only."""

        with self._lock:
            self._in_flight.clear()
            self._states.clear()
