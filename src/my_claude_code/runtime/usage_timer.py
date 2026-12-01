"""Background Usage snapshot timer for ``mcc-server``.

Keeps ``UsageReadStore`` and ``MCC_CONFIG_DIR/usage_cache.json`` warm while the
server is running (including when the dashboard tab is closed or hidden), so
``GET /admin/api/usage`` returns fresh readings immediately without violating
``IV.22`` browser hidden-tab silence.

Design invariants:
- Enabled whenever ``USAGE_AUTO_REFRESH_SECONDS > 0`` with a 30-minute
  (``1800s``) server-side background polling floor; ``0`` disables completely
  (creates zero background tasks and makes zero upstream calls).
- Non-blocking on startup: waits an initial delay before the first tick and
  imports usage modules lazily inside ``tick()`` so cold startup import cost
  stays minimal.
- Respects per-provider cooldowns (``UsageReadStore.claim``), ``Retry-After``
  deadlines, exponential failure backoff, and jitter.
- Strictly isolated from ``RotationEngine``, ``RateLimitCooldown.resolve``,
  and ``RouteHealthRegistry``.
"""

import asyncio
import random
import time
from collections.abc import Callable
from typing import Any

from loguru import logger

from my_claude_code.config.constants import USAGE_AUTO_REFRESH_MAX_SECONDS
from my_claude_code.config.settings import Settings
from my_claude_code.runtime.timer_rearm import RearmableTimer

__all__ = [
    "BACKGROUND_USAGE_MINIMUM_SECONDS",
    "UsageRefreshTimer",
    "resolve_usage_background_interval",
]

#: Server-side background floor for active endpoint polling (30 minutes).
BACKGROUND_USAGE_MINIMUM_SECONDS = 30.0 * 60.0


def resolve_usage_background_interval(configured: object) -> float:
    """Return the background usage polling interval in seconds, or ``0`` for off."""

    if isinstance(configured, bool) or not isinstance(configured, (int, float)):
        return 0.0
    seconds = float(configured)
    if seconds <= 0.0:
        return 0.0
    ceiling = max(
        BACKGROUND_USAGE_MINIMUM_SECONDS, float(USAGE_AUTO_REFRESH_MAX_SECONDS)
    )
    return min(ceiling, max(seconds, BACKGROUND_USAGE_MINIMUM_SECONDS))


class UsageRefreshTimer(RearmableTimer):
    """Non-blocking background loop that warms readable usage snapshots."""

    def __init__(
        self,
        settings_provider: Callable[[], Settings],
        *,
        sleep: Callable[[float], object] | None = None,
        initial_delay_seconds: float = 15.0,
        jitter_seconds: float = 15.0,
        now_fn: Callable[[], float] = time.time,
    ) -> None:
        self._settings_provider = settings_provider
        self._sleep = sleep
        self._initial_delay = max(0.0, float(initial_delay_seconds))
        self._jitter_seconds = max(0.0, float(jitter_seconds))
        self._now = now_fn
        self._task: asyncio.Task[None] | None = None
        self._last_tick_at: float | None = None
        self._next_tick_at: float | None = None

    @property
    def running(self) -> bool:
        """Whether the background usage loop is active."""

        return self._task is not None and not self._task.done()

    @property
    def next_refresh_at(self) -> float | None:
        """Epoch seconds when the next tick is scheduled, or ``None``."""

        return self._next_tick_at

    @property
    def last_tick_at(self) -> float | None:
        """Epoch seconds when the last tick completed, or ``None``."""

        return self._last_tick_at

    def _interval_seconds(self) -> float:
        settings = self._settings_provider()
        return resolve_usage_background_interval(
            getattr(settings, "usage_auto_refresh_seconds", 0.0)
        )

    def start(self) -> bool:
        """Start the background loop unless ``USAGE_AUTO_REFRESH_SECONDS <= 0``."""

        if self.running:
            return True
        if self._interval_seconds() <= 0.0:
            logger.info(
                "Background usage refresh is off (USAGE_AUTO_REFRESH_SECONDS=0)"
            )
            return False
        self._task = asyncio.create_task(self.run())
        return True

    async def close(self) -> None:
        """Cancel the background loop and wait cleanly for it to exit."""

        task = self._task
        self._task = None
        self._next_tick_at = None
        if task is None or task.done():
            return
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async def run(self) -> None:
        """Wait initial startup delay, tick, sleep interval + jitter, repeat."""

        first_pass = True
        while True:
            interval = self._interval_seconds()
            if interval <= 0.0:
                self._next_tick_at = None
                logger.info("Background usage refresh switched off; loop ending")
                return
            if first_pass:
                first_pass = False
                wait = self._initial_delay
            else:
                jitter = (
                    random.uniform(0.0, self._jitter_seconds)
                    if self._jitter_seconds > 0.0
                    else 0.0
                )
                wait = interval + jitter
            if wait > 0.0:
                self._next_tick_at = self._now() + wait
                await self._wait(wait)
                # Re-check after sleeping in case config switched it off.
                interval = self._interval_seconds()
                if interval <= 0.0:
                    self._next_tick_at = None
                    return
            await self._loop_tick()

    async def tick(self) -> dict[str, str]:
        """Run one bounded background refresh pass across due readable providers."""

        settings = self._settings_provider()
        interval = resolve_usage_background_interval(
            getattr(settings, "usage_auto_refresh_seconds", 0.0)
        )
        if interval <= 0.0:
            return {}

        # Lazy imports so startup never eagerly drags HTTP/adapter modules.
        from my_claude_code.api.admin_usage_routes import _configured_provider_ids
        from my_claude_code.config.usage_sources import (
            CREDENTIAL_OAUTH_STORE,
            source_for,
        )
        from my_claude_code.core.usage.cache import flush_usage_cache
        from my_claude_code.core.usage.reading import (
            READINGS,
            ReadRecord,
            backoff_seconds,
        )
        from my_claude_code.providers.runtime.usage_reads import (
            eligible_oauth_accounts,
            is_default_credential_resolver,
            perform_account_reads,
            perform_read,
        )

        candidates = []
        for provider_id, _name, _count in _configured_provider_ids():
            declared = source_for(provider_id)
            if declared.endpoint is not None and declared.readable:
                candidates.append(declared)

        if not candidates:
            self._last_tick_at = self._now()
            return {}

        sem = asyncio.Semaphore(4)
        outcomes: dict[str, str] = {}

        async def _refresh_one(declared: Any) -> None:
            pid = declared.provider_id
            endpoint = declared.endpoint
            accounts: list[str] = []
            if (
                endpoint is not None
                and endpoint.credential == CREDENTIAL_OAUTH_STORE
                and is_default_credential_resolver()
            ):
                accounts = eligible_oauth_accounts(pid)

            now = self._now()
            if not accounts:
                prev = READINGS.record_for(pid)
                effective_interval = (
                    backoff_seconds(
                        interval,
                        prev.consecutive_failures,
                        cap=max(interval, float(USAGE_AUTO_REFRESH_MAX_SECONDS)),
                    )
                    if prev is not None
                    else interval
                )
                refusal = READINGS.claim(pid, now=now, interval=effective_interval)
                if refusal:
                    outcomes[pid] = f"skipped:{refusal}"
                    return
                async with sem:
                    try:
                        result = await perform_read(
                            declared,
                            settings=settings,
                            now=now,
                            purpose="background",
                        )
                    except asyncio.CancelledError:
                        READINGS.finish(
                            pid,
                            None,
                            ReadRecord(attempted_at=now, error="cancelled"),
                        )
                        raise
                    except Exception as exc:
                        READINGS.finish(
                            pid,
                            None,
                            ReadRecord(
                                attempted_at=now,
                                error=f"background read failed ({type(exc).__name__})",
                            ),
                        )
                        outcomes[pid] = "failed"
                        return
                    READINGS.finish(pid, result.reading, result.record)
                    outcomes[pid] = "ok" if result.reading is not None else "failed"
                return

            claimed: list[str] = []
            for acct in accounts:
                prev = READINGS.record_for(pid, acct)
                effective_interval = (
                    backoff_seconds(
                        interval,
                        prev.consecutive_failures,
                        cap=max(interval, float(USAGE_AUTO_REFRESH_MAX_SECONDS)),
                    )
                    if prev is not None
                    else interval
                )
                if not READINGS.claim(
                    pid, now=now, interval=effective_interval, account_id=acct
                ):
                    claimed.append(acct)
            if not claimed:
                outcomes[pid] = "skipped:interval"
                return
            async with sem:
                try:
                    acct_outcomes = await perform_account_reads(
                        declared,
                        settings=settings,
                        now=now,
                        purpose="background",
                        account_ids=claimed,
                    )
                except asyncio.CancelledError:
                    for acct in claimed:
                        READINGS.finish(
                            pid,
                            None,
                            ReadRecord(attempted_at=now, error="cancelled"),
                            account_id=acct,
                        )
                    raise
                except Exception as exc:
                    err = ReadRecord(
                        attempted_at=now,
                        error=f"background read failed ({type(exc).__name__})",
                    )
                    for acct in claimed:
                        READINGS.finish(pid, None, err, account_id=acct)
                    outcomes[pid] = "failed"
                    return
                any_ok = False
                for acct in claimed:
                    res = acct_outcomes.get(acct)
                    if res is None:
                        READINGS.finish(
                            pid,
                            None,
                            ReadRecord(
                                attempted_at=now,
                                error="no account outcome",
                                not_sent=True,
                            ),
                            account_id=acct,
                        )
                    else:
                        READINGS.finish(pid, res.reading, res.record, account_id=acct)
                        if res.reading is not None:
                            any_ok = True
                outcomes[pid] = "ok" if any_ok else "failed"

        try:
            await asyncio.gather(*(_refresh_one(c) for c in candidates))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Background usage refresh tick failed: exc_type={}",
                type(exc).__name__,
            )
        finally:
            await asyncio.to_thread(flush_usage_cache)
            self._last_tick_at = self._now()
        return outcomes

    async def _wait(self, seconds: float) -> None:
        if self._sleep is None:
            await asyncio.sleep(seconds)
            return
        outcome = self._sleep(seconds)
        if asyncio.iscoroutine(outcome):
            await outcome
