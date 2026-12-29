"""PKG-6 Commit 2: conservative cross-check for negative reasoning claims."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from my_claude_code.core.model_ids import ResolutionTier
from my_claude_code.core.reasoning import ReasoningEffort
from my_claude_code.providers.runtime import litellm_prices, models_dev


def _write_md(tmp_path: Path, index: dict[str, object]) -> Path:
    path = tmp_path / "models-dev.json"
    models_dev.write_models_dev_cache(index, path)
    return path


def test_can_reason_false_contradicted_by_openrouter_turns_none_keeping_bucket_fields(
    tmp_path: Path,
) -> None:
    md_path = _write_md(
        tmp_path,
        {
            "302ai": {
                "name": "302.AI",
                "api": "https://api.302.ai/v1",
                "models": {
                    "deepseek-v3.2": {
                        "reasoning": False,
                        "limit": {"context": 128000, "output": 8192},
                        "modalities": {"input": ["text", "image"], "output": ["text"]},
                        "tool_call": True,
                    }
                },
            },
            "openrouter": {
                "name": "OpenRouter",
                "api": "https://openrouter.ai/api/v1",
                "models": {
                    "deepseek-v3.2": {
                        "reasoning": True,
                        "reasoning_options": [
                            {"type": "effort", "values": ["low", "high"]}
                        ],
                        "limit": {"context": 163840, "output": 64000},
                    }
                },
            },
        },
    )
    cap, tiers = models_dev.model_reasoning_capability_tiered(
        "302ai", "deepseek-v3.2", md_path
    )
    assert cap is not None
    assert cap.can_reason is None
    assert "can_reason" not in tiers
    # Own-bucket positive fields remain intact and are NOT overwritten by OpenRouter.
    assert models_dev.model_output_limit_tiered("302ai", "deepseek-v3.2", md_path) == (
        8192,
        ResolutionTier.MODELS_DEV_BUCKET_EXACT,
    )
    assert models_dev.model_context_length_tiered(
        "302ai", "deepseek-v3.2", md_path
    ) == (
        128000,
        ResolutionTier.MODELS_DEV_BUCKET_EXACT,
    )
    assert models_dev.model_vision_tiered("302ai", "deepseek-v3.2", md_path) == (
        True,
        ResolutionTier.MODELS_DEV_BUCKET_EXACT,
    )
    assert models_dev.model_tool_call_tiered("302ai", "deepseek-v3.2", md_path) == (
        True,
        ResolutionTier.MODELS_DEV_BUCKET_EXACT,
    )


def test_can_reason_false_contradicted_by_litellm_cache_turns_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    md_path = _write_md(
        tmp_path,
        {
            "302ai": {
                "name": "302.AI",
                "models": {
                    "gemini-3-flash-preview": {
                        "reasoning": False,
                        "limit": {"context": 128000, "output": 8192},
                    }
                },
            }
        },
    )
    lt_path = tmp_path / "litellm-prices.json"
    litellm_prices.write_litellm_cache(
        {
            "gemini/gemini-3-flash-preview": {
                "litellm_provider": "gemini",
                "supports_reasoning": True,
            },
            "gpt-4o": {
                "litellm_provider": "openai",
                "supports_reasoning": False,
            },
        },
        lt_path,
    )
    monkeypatch.setattr(litellm_prices, "litellm_cache_path", lambda: lt_path)
    monkeypatch.setattr(
        litellm_prices,
        "get_settings",
        lambda: SimpleNamespace(model_metadata_litellm_enabled=True),
    )
    cap, tiers = models_dev.model_reasoning_capability_tiered(
        "302ai", "gemini-3-flash-preview", md_path
    )
    assert cap is not None
    assert cap.can_reason is None
    assert "can_reason" not in tiers

    # Disabled toggle must fail closed (leave negative claim untouched).
    monkeypatch.setattr(
        litellm_prices,
        "get_settings",
        lambda: SimpleNamespace(model_metadata_litellm_enabled=False),
    )
    cap_off, tiers_off = models_dev.model_reasoning_capability_tiered(
        "302ai", "gemini-3-flash-preview", md_path
    )
    assert cap_off is not None
    assert cap_off.can_reason is False
    assert tiers_off["can_reason"] is ResolutionTier.MODELS_DEV_BUCKET_EXACT


def test_can_reason_false_contradicted_by_3_bucket_consensus_turns_none(
    tmp_path: Path,
) -> None:
    index: dict[str, object] = {
        "302ai": {
            "models": {
                "qwen3-30b-a3b": {
                    "reasoning": False,
                    "limit": {"context": 32768, "output": 8192},
                }
            }
        }
    }
    for i in range(3):
        index[f"peer-{i}"] = {
            "models": {
                "qwen3-30b-a3b": {
                    "reasoning": True,
                    "reasoning_options": [
                        {"type": "effort", "values": ["low", "high"]}
                    ],
                }
            }
        }
    md_path = _write_md(tmp_path, index)
    cap, tiers = models_dev.model_reasoning_capability_tiered(
        "302ai", "qwen3-30b-a3b", md_path
    )
    assert cap is not None
    assert cap.can_reason is None
    assert "can_reason" not in tiers


def test_toggle_only_and_empty_opts_contradicted_by_openrouter_and_consensus(
    tmp_path: Path,
) -> None:
    index: dict[str, object] = {
        "gw": {
            "models": {
                "toggle-model": {
                    "reasoning": True,
                    "reasoning_options": [{"type": "toggle"}],
                },
                "empty-model": {
                    "reasoning": True,
                    "reasoning_options": [],
                },
            }
        },
        "openrouter": {
            "models": {
                "toggle-model": {
                    "reasoning": True,
                    "reasoning_options": [
                        {"type": "effort", "values": ["low", "medium", "high"]}
                    ],
                }
            }
        },
    }
    for i in range(3):
        index[f"peer-{i}"] = {
            "models": {
                "empty-model": {
                    "reasoning": True,
                    "reasoning_options": [
                        {"type": "effort", "values": ["low", "high", "max"]}
                    ],
                }
            }
        }
    md_path = _write_md(tmp_path, index)

    cap_toggle, tiers_toggle = models_dev.model_reasoning_capability_tiered(
        "gw", "toggle-model", md_path
    )
    assert cap_toggle is not None
    assert cap_toggle.supports_effort_control is None
    assert cap_toggle.supports_toggle_control is True
    assert cap_toggle.supported_efforts == frozenset(
        {ReasoningEffort.LOW, ReasoningEffort.MEDIUM, ReasoningEffort.HIGH}
    )
    assert "supports_effort_control" not in tiers_toggle
    assert tiers_toggle["supported_efforts"] is ResolutionTier.OPENROUTER_EXACT

    cap_empty, tiers_empty = models_dev.model_reasoning_capability_tiered(
        "gw", "empty-model", md_path
    )
    assert cap_empty is not None
    assert cap_empty.supports_effort_control is None
    assert cap_empty.supported_efforts == frozenset(
        {ReasoningEffort.LOW, ReasoningEffort.HIGH, ReasoningEffort.MAX}
    )
    assert "supports_effort_control" not in tiers_empty
    assert tiers_empty["supported_efforts"] is ResolutionTier.CROSS_PROVIDER_EXACT


def test_uncontradicted_negatives_stay_unchanged(tmp_path: Path) -> None:
    md_path = _write_md(
        tmp_path,
        {
            "agnes": {
                "models": {
                    "plain-non-reasoning": {"reasoning": False},
                    "agnes-toggle-only": {
                        "reasoning": True,
                        "reasoning_options": [{"type": "toggle"}],
                    },
                    "agnes-empty-opts": {
                        "reasoning": True,
                        "reasoning_options": [],
                    },
                }
            },
            # Only 2 peers (below quorum 3) must NOT overturn negatives.
            "peer-0": {
                "models": {
                    "plain-non-reasoning": {"reasoning": True},
                    "agnes-toggle-only": {
                        "reasoning": True,
                        "reasoning_options": [{"type": "effort", "values": ["high"]}],
                    },
                }
            },
            "peer-1": {
                "models": {
                    "plain-non-reasoning": {"reasoning": True},
                    "agnes-toggle-only": {
                        "reasoning": True,
                        "reasoning_options": [{"type": "effort", "values": ["high"]}],
                    },
                }
            },
        },
    )
    cap_false, tiers_false = models_dev.model_reasoning_capability_tiered(
        "agnes", "plain-non-reasoning", md_path
    )
    assert cap_false is not None and cap_false.can_reason is False
    assert tiers_false["can_reason"] is ResolutionTier.MODELS_DEV_BUCKET_EXACT

    cap_toggle, tiers_toggle = models_dev.model_reasoning_capability_tiered(
        "agnes", "agnes-toggle-only", md_path
    )
    assert cap_toggle is not None
    assert cap_toggle.supports_effort_control is False
    assert cap_toggle.supports_toggle_control is True
    assert (
        tiers_toggle["supports_effort_control"]
        is ResolutionTier.MODELS_DEV_BUCKET_EXACT
    )

    cap_empty, tiers_empty = models_dev.model_reasoning_capability_tiered(
        "agnes", "agnes-empty-opts", md_path
    )
    assert cap_empty is not None
    assert cap_empty.supports_effort_control is False
    assert cap_empty.supports_toggle_control is False
    assert cap_empty.supports_budget_control is False
    assert (
        tiers_empty["supports_effort_control"] is ResolutionTier.MODELS_DEV_BUCKET_EXACT
    )
