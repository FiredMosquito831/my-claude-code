"""PKG-6 Commit 3: unlisted models on auto-bound custom_* fall back to ref/vote."""

from __future__ import annotations

from pathlib import Path

from my_claude_code.config.provider_registry import (
    get_provider_registry,
    reset_provider_registry,
)
from my_claude_code.core.model_ids import ResolutionTier
from my_claude_code.providers.runtime import models_dev


def _write_fixture(tmp_path: Path) -> Path:
    md_path = tmp_path / "models-dev.json"
    index: dict[str, object] = {
        "agnes": {
            "id": "agnes",
            "api": "https://apihub.agnes-ai.com/v1",
            "models": {
                "agnes-3.0-flash": {
                    "reasoning": True,
                    "reasoning_options": [{"type": "toggle"}],
                    "limit": {"context": 512000, "output": 65536},
                    "modalities": {"input": ["text", "image"], "output": ["text"]},
                }
            },
        },
        "openrouter": {
            "id": "openrouter",
            "api": "https://openrouter.ai/api/v1",
            "models": {
                "gpt-4o": {
                    "reasoning": False,
                    "limit": {"context": 128000, "output": 16384},
                    "modalities": {"input": ["text", "image"], "output": ["text"]},
                }
            },
        },
    }
    for i in range(3):
        index[f"peer-{i}"] = {
            "id": f"peer-{i}",
            "api": f"https://peer-{i}.example/v1",
            "models": {
                "deepseek-r1": {
                    "reasoning": True,
                    "reasoning_options": [
                        {"type": "effort", "values": ["low", "high"]}
                    ],
                    "limit": {"context": 128000, "output": 16400},
                    "modalities": {"input": ["text"], "output": ["text"]},
                }
            },
        }
    models_dev.write_models_dev_cache(index, md_path)
    return md_path


def test_auto_bound_custom_unlisted_models_fall_back_to_ref_and_vote(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path / ".mcc"))
    reset_provider_registry()
    md_path = _write_fixture(tmp_path)
    reg = get_provider_registry()
    auto = reg.add(
        display_name="Agnes Auto",
        base_url="https://apihub.agnes-ai.com/v1",
        api_keys=("sk-fake-auto",),
    )
    explicit = reg.add(
        display_name="Agnes Explicit",
        base_url="https://apihub.agnes-ai.com/v1",
        api_keys=("sk-fake-explicit",),
        models_dev_bucket="agnes",
    )

    # Binding flags: auto-matched is True; built-in and explicit are False.
    assert models_dev._provider_bucket_binding(auto.provider_id, md_path) == (
        "agnes",
        True,
    )
    assert models_dev._provider_bucket_binding("agnes", md_path) == (None, False)
    assert models_dev._provider_bucket_binding(explicit.provider_id, md_path) == (
        "agnes",
        False,
    )

    # Listed model on auto-bound custom still uses its own bucket row (tier 3).
    assert models_dev.model_output_limit_tiered(
        auto.provider_id, "agnes-3.0-flash", md_path
    ) == (65536, ResolutionTier.MODELS_DEV_BUCKET_EXACT)
    assert models_dev.model_context_length_tiered(
        auto.provider_id, "agnes-3.0-flash", md_path
    ) == (512000, ResolutionTier.MODELS_DEV_BUCKET_EXACT)

    # Unlisted gpt-4o on auto-bound custom falls back to OpenRouter reference (tier 5).
    cap_or, tiers_or = models_dev.model_reasoning_capability_tiered(
        auto.provider_id, "gpt-4o", md_path
    )
    assert cap_or is not None and cap_or.can_reason is False
    assert tiers_or["can_reason"] is ResolutionTier.OPENROUTER_EXACT
    assert models_dev.model_output_limit_tiered(
        auto.provider_id, "gpt-4o", md_path
    ) == (
        16384,
        ResolutionTier.OPENROUTER_EXACT,
    )
    assert models_dev.model_context_length_tiered(
        auto.provider_id, "gpt-4o", md_path
    ) == (128000, ResolutionTier.OPENROUTER_EXACT)

    # Unlisted deepseek-r1 on auto-bound custom falls back to >=3-bucket vote (tier 7).
    cap_vote, tiers_vote = models_dev.model_reasoning_capability_tiered(
        auto.provider_id, "deepseek-r1", md_path
    )
    assert cap_vote is not None and cap_vote.can_reason is True
    assert tiers_vote["can_reason"] is ResolutionTier.CROSS_PROVIDER_EXACT
    assert models_dev.model_output_limit_tiered(
        auto.provider_id, "deepseek-r1", md_path
    ) == (16400, ResolutionTier.CROSS_PROVIDER_EXACT)
    assert models_dev.model_context_length_tiered(
        auto.provider_id, "deepseek-r1", md_path
    ) == (128000, ResolutionTier.CROSS_PROVIDER_EXACT)

    # Negative controls: built-in AND explicitly-bound custom stay 100% bucket-exclusive!
    for exclusive_id in ("agnes", explicit.provider_id):
        for unlisted in ("gpt-4o", "deepseek-r1"):
            assert models_dev.model_reasoning_capability_tiered(
                exclusive_id, unlisted, md_path
            ) == (None, {})
            assert models_dev.model_output_limit_tiered(
                exclusive_id, unlisted, md_path
            ) == (None, None)
            assert models_dev.model_context_length_tiered(
                exclusive_id, unlisted, md_path
            ) == (None, None)
