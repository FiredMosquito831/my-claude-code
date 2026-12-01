"""Tests for server-side background UsageRefreshTimer (U4 / Q1 / Q3)."""

import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest

from my_claude_code.config.settings import Settings
from my_claude_code.core.usage.cache import arm_usage_cache, reset_usage_cache
from my_claude_code.core.usage.reading import READINGS, UsageCredential
from my_claude_code.core.usage_capture import OBSERVER
from my_claude_code.providers.runtime import usage_reads
from my_claude_code.runtime.usage_timer import (
    BACKGROUND_USAGE_MINIMUM_SECONDS,
    UsageRefreshTimer,
    resolve_usage_background_interval,
)


@pytest.fixture(autouse=True)
def _clean():
    reset_usage_cache()
    OBSERVER.reset()
    READINGS.reset()
    yield
    reset_usage_cache()
    OBSERVER.reset()
    READINGS.reset()


def _settings(tmp_path: Path, seconds: float) -> Settings:
    return Settings.model_validate(
        {
            "MCC_CONFIG_DIR": str(tmp_path),
            "USAGE_AUTO_REFRESH_SECONDS": str(seconds),
        }
    )


def test_background_interval_floor_and_zero_off() -> None:
    assert resolve_usage_background_interval(0) == 0.0
    assert resolve_usage_background_interval(-10) == 0.0
    assert resolve_usage_background_interval(False) == 0.0
    assert resolve_usage_background_interval(30) == BACKGROUND_USAGE_MINIMUM_SECONDS
    assert resolve_usage_background_interval(1800) == 1800.0
    assert resolve_usage_background_interval(3600) == 3600.0
    assert resolve_usage_background_interval(9999) == 3600.0


@pytest.mark.asyncio
async def test_usage_refresh_timer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """UsageRefreshTimer respects 0=off, warms due providers at >=1800s, respects Retry-After, persists cache, and never touches recorders."""

    # 1) Disabled when USAGE_AUTO_REFRESH_SECONDS=0 (0 tasks, 0 calls).
    off_timer = UsageRefreshTimer(lambda: _settings(tmp_path, 0))
    assert off_timer.start() is False
    assert off_timer.running is False
    await off_timer.close()

    # 2) Trap request-path recorders to prove strict isolation.
    from my_claude_code.application import route_health
    from my_claude_code.core import credential_rotation, rate_limit

    fired: list[str] = []

    def trap(name: str) -> Any:
        def _raise(*args: Any, **kwargs: Any) -> None:
            fired.append(name)
            raise AssertionError(f"timer touched {name}")

        return _raise

    for method in ("fail", "succeed", "note_rate_limit", "mark_acquired"):
        monkeypatch.setattr(credential_rotation.RotationEngine, method, trap(method))
    monkeypatch.setattr(
        rate_limit.RateLimitCooldown, "resolve", trap("RateLimitCooldown.resolve")
    )
    monkeypatch.setattr(
        route_health.RouteHealthRegistry,
        "record_failure",
        trap("RouteHealthRegistry.record_failure"),
    )
    monkeypatch.setattr(
        route_health.RouteHealthRegistry,
        "record_success",
        trap("RouteHealthRegistry.record_success"),
    )

    # 3) Configure fake providers + mock HTTP + armed usage_cache.json.
    cache_path = tmp_path / "usage_cache.json"
    arm_usage_cache(cache_path, debounce_seconds=60.0)

    monkeypatch.setattr(
        "my_claude_code.api.admin_usage_routes._configured_provider_ids",
        lambda: [("deepseek", "DeepSeek", 1), ("open_router", "OpenRouter", 1)],
    )
    monkeypatch.setattr(
        usage_reads,
        "resolve_credential",
        lambda endpoint, settings: UsageCredential(
            token="sk-fake-timer", label="sk-f…imer"
        ),
    )

    calls: list[str] = []

    class _Module:
        Headers = httpx.Headers
        Response = httpx.Response
        Request = httpx.Request
        TimeoutException = httpx.TimeoutException

        @staticmethod
        def AsyncClient(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
            def handler(request: httpx.Request) -> httpx.Response:
                calls.append(str(request.url))
                if "deepseek" in str(request.url):
                    return httpx.Response(
                        200,
                        json={
                            "is_available": True,
                            "balance_infos": [
                                {"currency": "USD", "total_balance": "14.00"}
                            ],
                        },
                    )
                return httpx.Response(
                    429, headers={"retry-after": "3000"}, json={"error": "slow"}
                )

            return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(usage_reads, "httpx", _Module())

    now_box = [10_000.0]
    timer = UsageRefreshTimer(
        lambda: _settings(tmp_path, 1800),
        initial_delay_seconds=0.05,
        jitter_seconds=0.0,
        now_fn=lambda: now_box[0],
    )
    first_outcomes = await timer.tick()
    assert first_outcomes["deepseek"] == "ok"
    assert first_outcomes["open_router"] == "failed"
    assert len(calls) == 2
    assert cache_path.is_file()

    # Second tick immediately inside cooldown/interval skips both!
    now_box[0] = 10_100.0
    second_outcomes = await timer.tick()
    assert second_outcomes["deepseek"].startswith("skipped:")
    assert second_outcomes["open_router"].startswith("skipped:")
    assert len(calls) == 2

    # Advance 1850s: deepseek is due again, open_router is STILL in Retry-After (3000s)!
    now_box[0] = 11_850.0
    third_outcomes = await timer.tick()
    assert third_outcomes["deepseek"] == "ok"
    assert third_outcomes["open_router"] == "skipped:cooldown"
    assert len(calls) == 3

    # Start & close lifecycle cancels cleanly.
    assert timer.start() is True
    assert timer.running is True
    await asyncio.sleep(0)
    await timer.close()
    assert timer.running is False
    assert fired == []
