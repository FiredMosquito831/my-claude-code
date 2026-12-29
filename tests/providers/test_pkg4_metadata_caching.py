"""PKG-4 Commit 3 tests: LiteLLM generation cache/parity (R-07) & custom alias memo (R-08)."""

import dataclasses
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from my_claude_code.config.provider_registry import (
    get_provider_registry,
    reset_provider_registry,
)
from my_claude_code.config.settings import Settings
from my_claude_code.providers.runtime import litellm_prices, models_dev


@pytest.fixture(autouse=True)
def _reset_caches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path / "cfg"))
    reset_provider_registry()
    litellm_prices.reset_litellm_model_map_cache()
    with models_dev._custom_alias_lock:
        models_dev._custom_alias_cache.clear()
    yield
    reset_provider_registry()
    litellm_prices.reset_litellm_model_map_cache()
    with models_dev._custom_alias_lock:
        models_dev._custom_alias_cache.clear()


def test_r07_litellm_defaults_stay_true_and_generation_cache_evicts_on_change(
    tmp_path: Path,
) -> None:
    s = Settings.model_validate({})
    assert s.model_metadata_litellm_enabled is True
    assert s.cost_source_litellm_enabled is True

    cache_path = tmp_path / "litellm-prices.json"
    idx_v1: dict[str, Any] = {
        "openai/gpt-test": {
            "litellm_provider": "openai",
            "mode": "chat",
            "max_input_tokens": 128000,
            "max_output_tokens": 16384,
            "supports_reasoning": True,
            "supports_vision": True,
            "reasoning_effort_levels": ["low", "medium", "high"],
            "input_cost_per_token_above_200k_tokens": 0.000005,
            "input_cost_per_token_priority": 0.000004,
            "output_cost_per_video_clip": {"5s": {"1080p": 0.5}},
            "search_context_cost_per_query": {"low": 0.01},
        }
    }
    litellm_prices.write_litellm_cache(
        idx_v1, cache_path, etag='"v1"', source_url=litellm_prices.LITELLM_PINNED_URL
    )
    cat1 = litellm_prices.litellm_model_catalogue(s, path=cache_path)
    assert cat1 is not None

    with patch.object(
        litellm_prices,
        "litellm_model_facts",
        wraps=litellm_prices.litellm_model_facts,
    ) as spy:
        f1 = cat1.lookup("openai", "gpt-test")
        cat2 = litellm_prices.litellm_model_catalogue(s, path=cache_path)
        assert cat2 is not None
        f2 = cat2.lookup("openai", "gpt-test")
        assert spy.call_count == 1
        assert f1 is f2
        assert f1 is not None
        assert f1.reasoning is not None
        assert f1.reasoning.value.effort_levels == ("low", "medium", "high")
        assert f1.pricing_extended is not None
        assert "context_tiers" in f1.pricing_extended.value
        assert "service_tiers" in f1.pricing_extended.value
        assert "video" in f1.pricing_extended.value
        assert "tools" in f1.pricing_extended.value

    # Updating file mark MUST evict generation cache immediately
    idx_v2 = {
        "openai/gpt-test": {
            **idx_v1["openai/gpt-test"],
            "max_output_tokens": 32768,
        }
    }
    litellm_prices.write_litellm_cache(
        idx_v2, cache_path, etag='"v2"', source_url=litellm_prices.LITELLM_PINNED_URL
    )
    st = cache_path.stat()
    os.utime(cache_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    cat3 = litellm_prices.litellm_model_catalogue(s, path=cache_path)
    assert cat3 is not None
    f3 = cat3.lookup("openai", "gpt-test")
    assert f3 is not None
    assert f3.max_output_tokens is not None
    assert f3.max_output_tokens.value == 32768


def test_r07_pricing_key_classifier_covers_all_buckets_faithfully() -> None:
    entry: dict[str, Any] = {
        "litellm_provider": "openai",
        "supports_vision": True,
        "supports_reasoning": False,
        "tiered_pricing": [{"up_to": 1000, "cost": 0.1}],
        "fedramp_uplift_multiplier": 1.2,
        "search_context_cost_per_query": {"high": 0.02},
        "ocr_cost_per_page": 0.002,
        "input_cost_per_image": 0.01,
        "output_cost_per_video_clip": {"10s": {"720p": 0.3}},
        "output_cost_per_second_1080p": 0.15,
        "input_cost_per_audio_per_second": 0.0002,
        "input_cost_per_token_above_128k_tokens_priority": 0.00001,
        "output_cost_per_token_flex": 0.00002,
        "input_cost_per_token_cache_hit": 0.0000005,
        "rpm": 100.0,
        "tpm": 50000.0,
        "output_vector_size": 1536.0,
        "prompt_cache_min_tokens": 1024.0,
    }
    facts = litellm_prices.litellm_model_facts({"openai/m": entry}, "openai", "m")
    assert facts is not None
    assert facts.capability_flags is not None
    assert facts.capability_flags.value == {
        "supports_vision": True,
        "supports_reasoning": False,
    }
    assert facts.pricing_extended is not None
    ext = facts.pricing_extended.value
    assert set(ext.keys()) == {
        "schedules",
        "multipliers",
        "tools",
        "document",
        "image",
        "video",
        "audio",
        "context_tiers",
        "service_tiers",
        "other",
    }
    assert facts.rpm is not None and facts.rpm.value == 100
    assert facts.tpm is not None and facts.tpm.value == 50000
    assert facts.embedding_dimensions is not None
    assert facts.embedding_dimensions.value == 1536
    assert facts.prompt_cache_min_tokens is not None
    assert facts.prompt_cache_min_tokens.value == 1024
    # Dataclass snapshot sanity (frozen/slots intact)
    assert dataclasses.is_dataclass(facts)


def test_r08_custom_alias_memo_caches_misses_reduces_mtime_and_invalidates_on_edit(
    tmp_path: Path,
) -> None:
    md_path = tmp_path / "models-dev.json"
    models_dev.write_models_dev_cache(
        {
            "acme": {
                "id": "acme",
                "api": "https://api.acme.example/v1",
                "models": {
                    "m1": {
                        "reasoning": True,
                        "limit": {"context": 64000, "output": 4096},
                        "modalities": {"input": ["text"], "output": ["text"]},
                    }
                },
            }
        },
        md_path,
    )
    reg = get_provider_registry()
    entry = reg.add(
        display_name="Shared Host Diff Path",
        base_url="https://api.acme.example/other/v1",
        api_keys=["sk-test-123"],
    )
    rev0 = reg.revision

    # Warm lookup: canonical endpoint mismatch -> None (R-01 / N-A2 intact!)
    assert models_dev._provider_bucket_alias(entry.provider_id, md_path) is None
    models_dev.model_reasoning_capability_tiered(entry.provider_id, "m1", md_path)

    orig_mtime = models_dev._cache_mtime
    mtime_calls = 0

    def _counting_mtime(path: Path) -> float | None:
        nonlocal mtime_calls
        mtime_calls += 1
        return orig_mtime(path)

    with (
        patch.object(models_dev, "_cache_mtime", _counting_mtime),
        patch.object(
            models_dev,
            "_models_dev_api_endpoints_at",
            side_effect=AssertionError("miss must be served from alias memo"),
        ),
    ):
        for _ in range(10):
            models_dev.model_reasoning_capability_tiered(
                entry.provider_id, "m1", md_path
            )
    # Previously 4.0 calls/lookup; now <= 2.0 (1 for tiered + 1 for cross-provider ref)
    assert mtime_calls / 10 <= 2.0

    # Editing registry bumps revision and immediately invalidates alias memo!
    reg.update(entry.provider_id, base_url="https://api.acme.example/v1")
    assert reg.revision > rev0
    assert models_dev._provider_bucket_alias(entry.provider_id, md_path) == "acme"

    # Explicit bucket override also takes effect immediately on next revision
    reg.update(
        entry.provider_id,
        base_url="https://api.acme.example:9443/other/v1",
        models_dev_bucket="acme",
    )
    assert models_dev._provider_bucket_alias(entry.provider_id, md_path) == "acme"
