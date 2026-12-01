"""Atomic persistence, multi-account keying, stale-while-error, and clock injection."""

import json
import os
from pathlib import Path

import pytest

from my_claude_code.core.usage import parse_with
from my_claude_code.core.usage.cache import (
    USAGE_CACHE_SCHEMA_VERSION,
    arm_usage_cache,
    flush_usage_cache,
    load_usage_cache,
    reset_usage_cache,
    save_usage_cache,
)
from my_claude_code.core.usage.reading import (
    Balance,
    Reading,
    ReadRecord,
    UsageReadStore,
    Window,
)
from my_claude_code.core.usage_capture import UsageHeaderObserver


@pytest.fixture(autouse=True)
def _reset_cache_hooks():
    reset_usage_cache()
    yield
    reset_usage_cache()


def test_usage_cache_persistence(tmp_path: Path) -> None:
    """U4/IV.5: atomic disk persistence, 0o600 POSIX mode, secret scrubbing, and corrupt discard."""

    cache_path = tmp_path / "usage_cache.json"
    store = UsageReadStore()
    observer = UsageHeaderObserver()

    store.claim("deepseek", now=1000.0, interval=1800.0)
    store.finish(
        "deepseek",
        Reading.at(
            1000.0,
            balances=(Balance(id="usd", label="Balance (USD)", amount="12.34"),),
        ),
        ReadRecord(attempted_at=1000.0, status_code=200),
    )
    store.claim("chatgpt_oauth", account_id="acct_a", now=1005.0, interval=1800.0)
    store.finish(
        "chatgpt_oauth",
        Reading.at(
            1005.0,
            windows=(Window(id="primary", label="Primary", used="22", unit="percent"),),
            plan="plus",
        ),
        ReadRecord(attempted_at=1005.0, status_code=200),
        account_id="acct_a",
    )
    # Inject a failure carrying an accidental secret-shaped substring to prove redaction.
    store.claim("open_router", now=1010.0, interval=1800.0)
    store.finish(
        "open_router",
        None,
        ReadRecord(
            attempted_at=1010.0,
            status_code=401,
            error="rejected Bearer sk-live-secret-token-1234567890",
        ),
    )

    observer.observe(
        {
            "x-nous-credits-remaining-usd": "42.00",
            "authorization": "Bearer sk-should-never-capture",
        },
        status_code=200,
        provider_id="nous_portal",
        now=1020.0,
    )
    observer.observe_passive_quota(
        "antigravity_oauth",
        [
            {
                "model_id": "gemini-3-pro",
                "display_name": "Gemini 3 Pro",
                "remaining_fraction": 0.75,
                "reset_time": "2026-12-01T12:00:00Z",
            }
        ],
        now=1030.0,
        account_id="ag_1",
    )

    save_usage_cache(cache_path, readings=store, observer=observer, written_at=1040.0)
    assert cache_path.is_file()
    assert not cache_path.with_name(cache_path.name + ".mcc-tmp").exists()
    if os.name != "nt":
        assert (cache_path.stat().st_mode & 0o777) == 0o600

    raw_text = cache_path.read_text(encoding="utf-8")
    assert "sk-live-secret-token-1234567890" not in raw_text
    assert "sk-should-never-capture" not in raw_text
    document = json.loads(raw_text)
    assert document["schema_version"] == USAGE_CACHE_SCHEMA_VERSION

    restored_store = UsageReadStore()
    restored_observer = UsageHeaderObserver()
    assert (
        load_usage_cache(
            cache_path, readings=restored_store, observer=restored_observer
        )
        is True
    )

    ds_reading = restored_store.reading_for("deepseek")
    assert ds_reading is not None
    assert ds_reading.balances[0].amount == "12.34"

    cg_reading = restored_store.reading_for("chatgpt_oauth", "acct_a")
    assert cg_reading is not None
    assert cg_reading.plan == "plus"

    nous_snap = restored_observer.latest_for("nous_portal")
    assert nous_snap is not None
    assert nous_snap.values == {"x-nous-credits-remaining-usd": "42.00"}

    ag_snap = restored_observer.passive_quota_for("antigravity_oauth", "ag_1")
    assert ag_snap is not None
    assert ag_snap.models[0]["remaining_fraction"] == 0.75

    # Corrupt JSON or wrong schema version is safely discarded without raising.
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    assert (
        load_usage_cache(corrupt, readings=restored_store, observer=restored_observer)
        is False
    )

    bad_schema = tmp_path / "bad_schema.json"
    bad_schema.write_text(
        json.dumps({"schema_version": 999, "readings": []}), encoding="utf-8"
    )
    assert (
        load_usage_cache(
            bad_schema, readings=restored_store, observer=restored_observer
        )
        is False
    )


def test_usage_cache_manager_debounced_flush(tmp_path: Path) -> None:
    """Arming persistence marks updates dirty and flushes cleanly."""

    from my_claude_code.core.usage.reading import READINGS
    from my_claude_code.core.usage_capture import OBSERVER

    READINGS.reset()
    OBSERVER.reset()
    try:
        cache_path = tmp_path / "armed_usage_cache.json"
        arm_usage_cache(cache_path, debounce_seconds=60.0)
        READINGS.claim("kimi", now=2000.0, interval=1800.0)
        READINGS.finish(
            "kimi",
            Reading.at(
                2000.0, balances=(Balance(id="avail", label="Avail", amount="9.5"),)
            ),
            ReadRecord(attempted_at=2000.0, status_code=200),
        )
        assert flush_usage_cache() is True
        assert cache_path.is_file()
    finally:
        reset_usage_cache()
        READINGS.reset()
        OBSERVER.reset()


def test_usage_stale_while_error_and_clock_injection() -> None:
    """U12 + U14: last_good preserved across failures and adapters respect injected clock."""

    store = UsageReadStore()
    store.claim("deepseek", now=100.0, interval=30.0)
    store.finish(
        "deepseek",
        Reading.at(100.0, balances=(Balance(id="usd", label="USD", amount="50.00"),)),
        ReadRecord(attempted_at=100.0, status_code=200),
    )

    # Simulate 429 then timeout: last_good must stay intact with original fetched_at.
    store.claim("deepseek", now=200.0, interval=30.0)
    store.finish(
        "deepseek",
        None,
        ReadRecord(
            attempted_at=200.0,
            status_code=429,
            error="rate limited",
            retry_at=320.0,
        ),
    )
    last_good = store.last_good_reading_for("deepseek")
    last_attempt = store.last_attempt_for("deepseek")
    assert last_good is not None
    assert last_good.fetched_at == 100.0
    assert last_good.balances[0].amount == "50.00"
    assert last_attempt is not None
    assert last_attempt.error == "rate limited"
    assert last_attempt.retry_at == 320.0
    assert last_attempt.consecutive_failures == 1

    # Clock injection across all 7 adapters.
    injected_now = 1700000123.5
    bodies = {
        "openrouter": json.dumps({"data": {"usage": 1.0, "limit": 10.0}}).encode(),
        "deepseek": json.dumps(
            {
                "is_available": True,
                "balance_infos": [{"currency": "USD", "total_balance": "5.0"}],
            }
        ).encode(),
        "kimi": json.dumps({"data": {"available_balance": "10.0"}}).encode(),
        "commandcode": json.dumps({"credits": {"monthlyCredits": "20.0"}}).encode(),
        "opencode_go": json.dumps(
            {
                "usage": {
                    "rolling": {"percent": "12", "resetsAt": "2026-12-01T00:00:00Z"}
                }
            }
        ).encode(),
        "claude": json.dumps(
            {"five_hour": {"utilization": 15, "resets_at": "2026-12-01T05:00:00Z"}}
        ).encode(),
        "codex": json.dumps(
            {
                "rate_limit": {
                    "primary_window": {
                        "used_percent": 10,
                        "reset_at": "2026-12-01T05:00:00Z",
                    }
                }
            }
        ).encode(),
    }
    for adapter_name, body in bodies.items():
        reading = parse_with(adapter_name, body, now=injected_now)
        assert reading.fetched_at == injected_now, adapter_name
