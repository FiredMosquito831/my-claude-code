"""PR-D4 tests: universal LiteLLM parsing, decoupled toggles, ladder order & IV.24."""

from pathlib import Path
from typing import Any

from my_claude_code.api.model_admin import (
    _sourced,
    with_display_facts,
    with_litellm_metadata,
    with_openrouter_live,
)
from my_claude_code.api.request_pricing import media_rate_cards, rate_cards
from my_claude_code.application.cost import SOURCE_LITELLM
from my_claude_code.application.litellm_model_map import (
    LITELLM_SOURCE,
    LiteLLMModel,
    litellm_metadata_sidecar,
    litellm_wins_field,
)
from my_claude_code.application.openrouter_live import (
    LIVE_MATCH_EXACT,
    LiveModel,
)
from my_claude_code.config.settings import Settings
from my_claude_code.core.model_ids import ResolutionTier
from my_claude_code.providers.runtime import litellm_prices as lp


def _seed(path: Path, index: dict[str, Any]) -> Path:
    lp.write_litellm_cache(index, path)
    lp.reset_litellm_model_map_cache()
    return path


def test_both_litellm_toggles_default_to_true() -> None:
    settings = Settings.model_validate({})
    assert settings.model_metadata_litellm_enabled is True
    assert settings.cost_source_litellm_enabled is True


def test_metadata_and_billing_toggles_are_strictly_decoupled(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    cache = tmp_path / "cache" / "litellm-prices.json"
    _seed(
        cache,
        {
            "openai/decouple-model": {
                "litellm_provider": "openai",
                "mode": "chat",
                "max_input_tokens": 128000,
                "max_output_tokens": 16384,
                "supports_vision": True,
                "input_cost_per_token": 2e-6,
                "output_cost_per_token": 8e-6,
                "output_cost_per_image": 0.04,
            }
        },
    )

    both_off = Settings.model_validate(
        {
            "MODEL_METADATA_LITELLM_ENABLED": "false",
            "COST_SOURCE_LITELLM_ENABLED": "false",
        }
    )
    meta_only = Settings.model_validate(
        {
            "MODEL_METADATA_LITELLM_ENABLED": "true",
            "COST_SOURCE_LITELLM_ENABLED": "false",
        }
    )
    billing_only = Settings.model_validate(
        {
            "MODEL_METADATA_LITELLM_ENABLED": "false",
            "COST_SOURCE_LITELLM_ENABLED": "true",
        }
    )
    both_on = Settings.model_validate(
        {
            "MODEL_METADATA_LITELLM_ENABLED": "true",
            "COST_SOURCE_LITELLM_ENABLED": "true",
        }
    )

    absent = tmp_path / "missing.json"
    assert lp.litellm_refresh_is_due(both_off, absent) is False
    assert lp.litellm_refresh_is_due(meta_only, absent) is True
    assert lp.litellm_refresh_is_due(billing_only, absent) is True
    assert lp.litellm_refresh_is_due(both_on, absent) is True

    # Metadata presence follows MODEL_METADATA_LITELLM_ENABLED only.
    assert lp.litellm_model_catalogue(both_off, cache) is None
    assert lp.litellm_model_entries(both_off, "openai", "decouple-model", cache) is None
    assert lp.litellm_model_catalogue(billing_only, cache) is None
    assert (
        lp.litellm_model_entries(billing_only, "openai", "decouple-model", cache)
        is None
    )

    meta_cat = lp.litellm_model_catalogue(meta_only, cache)
    assert meta_cat is not None
    meta_entry = meta_cat("openai", "decouple-model")
    assert meta_entry is not None
    assert meta_entry.max_input_tokens is not None
    assert meta_entry.max_input_tokens.value == 128000
    assert (
        lp.litellm_model_entries(meta_only, "openai", "decouple-model", cache)
        is not None
    )

    # Billing follows COST_SOURCE_LITELLM_ENABLED only: metadata-only matches both-off.
    off_cards = rate_cards(
        "openai", "decouple-model", litellm_enabled=both_off.cost_source_litellm_enabled
    )
    meta_only_cards = rate_cards(
        "openai",
        "decouple-model",
        litellm_enabled=meta_only.cost_source_litellm_enabled,
    )
    billing_only_cards = rate_cards(
        "openai",
        "decouple-model",
        litellm_enabled=billing_only.cost_source_litellm_enabled,
    )
    assert not any(c.source == SOURCE_LITELLM for c in off_cards)
    assert not any(c.source == SOURCE_LITELLM for c in meta_only_cards)
    assert [c.source for c in off_cards] == [c.source for c in meta_only_cards]
    assert any(c.source == SOURCE_LITELLM for c in billing_only_cards)

    meta_media = media_rate_cards(
        "openai",
        "decouple-model",
        litellm_enabled=meta_only.cost_source_litellm_enabled,
    )
    billing_media = media_rate_cards(
        "openai",
        "decouple-model",
        litellm_enabled=billing_only.cost_source_litellm_enabled,
    )
    assert not any(c.source == SOURCE_LITELLM for c in meta_media)
    assert any(c.source == SOURCE_LITELLM for c in billing_media)


def test_capability_flags_are_strict_tristate() -> None:
    index = {
        "openai/tristate-model": {
            "litellm_provider": "openai",
            "supports_vision": True,
            "supports_function_calling": False,
            "supports_reasoning": "yes",  # non-bool ignored
            "supports_pdf_input": 1,  # int (not bool) ignored
            # supports_audio_input deliberately absent
        }
    }
    parsed = lp.litellm_model_facts(index, "openai", "tristate-model")
    assert parsed is not None
    assert parsed.capability_flag("supports_vision") is True
    assert parsed.capability_flag("supports_tool_calls") is False
    assert parsed.capability_flag("supports_reasoning") is None
    assert parsed.capability_flag("supports_pdf_input") is None
    assert parsed.capability_flag("supports_audio_input") is None
    assert parsed.capability_flags is not None
    assert set(parsed.capability_flags.value) == {
        "supports_vision",
        "supports_tool_calls",
    }


def test_universal_fields_limits_lifecycle_reasoning_hints_and_pricing_extended() -> (
    None
):
    index = {
        "openai/rich-model": {
            "litellm_provider": "openai",
            "mode": "chat",
            "max_input_tokens": 0,  # IV.16: 0 ignored
            "max_output_tokens": 32768.0,  # whole-number float accepted
            "successor_model": "openai/rich-model-v2",
            "deprecation_source": "https://example.invalid/deprecations",
            "deprecation_date": "2027-06-01",
            "output_vector_size": 3072.0,
            "prompt_cache_min_tokens": 2048.0,
            "supported_regions": ["us-central1", "global"],
            "supported_audio_formats": ["wav", "mp3"],
            "source": "https://example.invalid/docs",
            "alias_of": "openai/rich-model-canonical",
            "rpm": 300,
            "tpm": 1000000,
            "reasoning_effort_levels": ["low", "medium", "high", "low"],
            "default_reasoning_effort": "medium",
            "thinking_always_on": True,
            "thinking_on_by_default": False,
            "supports_adaptive_thinking": True,
            "supports_none_reasoning_effort": False,
            "supports_xhigh_reasoning_effort": True,
            "reasoning_contexts": ["auto", "current_turn"],
            "reasoning_modes": ["standard"],
            "supports_between_tools_thinking": True,
            "supports_thinking_cache_preservation": True,
            "supports_persistent_reasoning": False,
            "bedrock_output_config_effort_ceiling": "HIGH",
            "use_openai_responses_path": True,
            "uses_embed_content": False,
            "token_count_tokenizer": "o200k_base",
            "gemini_requires_thought_signature": True,
            "input_cost_per_token_batches": 1.5e-6,
            "input_cost_per_token_priority": 4e-6,
            "input_cost_per_token_above_200k_tokens": 6e-6,
            "input_cost_per_token_above_272k_tokens_flex": 3e-6,
            "output_cost_per_image_1K": 0.08,
            "output_cost_per_second_720p": 0.082513,
            "output_cost_per_video_clip": {"5s": 0.25, "10s": 0.5},
            "input_cost_per_audio_per_second": 0.00014,
            "ocr_cost_per_page": 0.003,
            "annotation_cost_per_page": 0.005,
            "search_context_cost_per_query": {"search_context_size_medium": 0.03},
            "input_cost_per_request": 0.0,  # literal zero preserved
            "fedramp_uplift_multiplier": 1.1,
            "tiered_pricing": [{"range": [0, 200000], "input_cost_per_token": 2e-6}],
        }
    }
    parsed = lp.litellm_model_facts(index, "openai", "rich-model")
    assert parsed is not None
    assert parsed.max_input_tokens is None  # 0 ignored
    assert (
        parsed.max_output_tokens is not None and parsed.max_output_tokens.value == 32768
    )
    assert parsed.replacement_model_id is not None
    assert parsed.replacement_model_id.value == "openai/rich-model-v2"
    assert parsed.deprecation_source is not None
    assert (
        parsed.embedding_dimensions is not None
        and parsed.embedding_dimensions.value == 3072
    )
    assert (
        parsed.prompt_cache_min_tokens is not None
        and parsed.prompt_cache_min_tokens.value == 2048
    )
    assert parsed.supported_regions is not None and parsed.supported_regions.value == (
        "global",
        "us-central1",
    )
    assert (
        parsed.supported_audio_formats is not None
        and parsed.supported_audio_formats.value == ("mp3", "wav")
    )
    assert (
        parsed.source_url is not None
        and parsed.source_url.value == "https://example.invalid/docs"
    )
    assert (
        parsed.alias_of is not None
        and parsed.alias_of.value == "openai/rich-model-canonical"
    )
    assert parsed.rpm is not None and parsed.rpm.value == 300
    assert parsed.tpm is not None and parsed.tpm.value == 1000000

    assert parsed.reasoning is not None
    r = parsed.reasoning.value
    assert r.effort_levels == ("low", "medium", "high")
    assert r.default_effort == "medium"
    assert r.mandatory is True
    assert r.default_enabled is False
    assert r.adaptive_thinking is True
    assert r.effort_flags == {"none": False, "xhigh": True}
    assert r.contexts == ("auto", "current_turn")
    assert r.modes == ("standard",)
    assert r.between_tools_thinking is True
    assert r.thinking_cache_preservation is True
    assert r.persistent_reasoning is False
    assert r.effort_ceiling == "high"

    assert parsed.dialect_hints is not None
    assert parsed.dialect_hints.value == {
        "use_openai_responses_path": True,
        "uses_embed_content": False,
        "token_count_tokenizer": "o200k_base",
        "gemini_requires_thought_signature": True,
    }

    assert parsed.pricing_extended is not None
    ext = parsed.pricing_extended.value
    assert ext["service_tiers"]["batches"]["input_cost_per_token"] == 1.5e-6
    assert ext["service_tiers"]["priority"]["input_cost_per_token"] == 4e-6
    assert ext["context_tiers"]["above_200k"]["input_cost_per_token"] == 6e-6
    assert ext["context_tiers"]["above_272k"]["input_cost_per_token_flex"] == 3e-6
    # Verbatim unit rates -- NEVER multiplied by 1e6!
    assert ext["image"]["output_cost_per_image_1K"] == 0.08
    assert ext["video"]["output_cost_per_second_720p"] == 0.082513
    assert ext["video"]["output_cost_per_video_clip"] == {"5s": 0.25, "10s": 0.5}
    assert ext["audio"]["input_cost_per_audio_per_second"] == 0.00014
    assert ext["document"]["ocr_cost_per_page"] == 0.003
    assert ext["document"]["annotation_cost_per_page"] == 0.005
    assert ext["tools"]["search_context_cost_per_query"] == {
        "search_context_size_medium": 0.03
    }
    assert ext["tools"]["input_cost_per_request"] == 0.0
    assert ext["multipliers"]["fedramp_uplift_multiplier"] == 1.1
    assert "tiered_pricing" in ext["schedules"]

    sidecar = litellm_metadata_sidecar(parsed)
    assert sidecar is not None
    assert sidecar["canonical"] is False
    assert sidecar["source"] == LITELLM_SOURCE


def test_ladder_order_provider_then_bucket_then_litellm_then_openrouter_then_vote() -> (
    None
):
    assert litellm_wins_field(100, ResolutionTier.PROVIDER_EXACT, 200) is False
    assert litellm_wins_field(100, ResolutionTier.MODELS_DEV_BUCKET_EXACT, 200) is False
    assert (
        litellm_wins_field(100, ResolutionTier.MODELS_DEV_BUCKET_TAG_STRIPPED, 200)
        is False
    )
    assert litellm_wins_field(100, ResolutionTier.OPENROUTER_EXACT, 200) is True
    assert litellm_wins_field(100, ResolutionTier.CROSS_PROVIDER_EXACT, 200) is True
    assert litellm_wins_field(None, None, 200) is True
    assert litellm_wins_field(None, None, None) is False

    base_payload: dict[str, Any] = {
        "max_output_tokens": _sourced(4096, "provider", ResolutionTier.PROVIDER_EXACT),
        "context_length": _sourced(
            64000, "models_dev", ResolutionTier.MODELS_DEV_BUCKET_EXACT
        ),
        "supports_vision": _sourced(
            False, "models_dev", ResolutionTier.OPENROUTER_EXACT
        ),
        "supports_tool_calls": _sourced(
            False, "approximate", ResolutionTier.CROSS_PROVIDER_EXACT
        ),
        "reasoning": {
            "can_reason": _sourced(None, "unknown", None),
            "supported_efforts": _sourced(None, "unknown", None),
            "mandatory": _sourced(None, "unknown", None),
            "default_enabled": _sourced(None, "unknown", None),
        },
        "declared_endpoints": _sourced(None, "unknown", None),
    }

    parsed = lp.litellm_model_facts(
        {
            "acme/m1": {
                "litellm_provider": "acme",
                "max_output_tokens": 9999,
                "max_input_tokens": 128000,
                "supports_vision": True,
                "supports_function_calling": True,
                "supports_reasoning": True,
                "reasoning_effort_levels": ["low", "high"],
                "thinking_always_on": True,
                "thinking_on_by_default": True,
                "ocr_cost_per_page": 0.003,
            }
        },
        "acme",
        "m1",
    )
    assert parsed is not None

    after_lite = with_litellm_metadata(base_payload, parsed)
    # Provider and models.dev bucket MUST NOT be overwritten.
    assert after_lite["max_output_tokens"]["value"] == 4096
    assert after_lite["max_output_tokens"]["also_stated"]["source"] == LITELLM_SOURCE
    assert after_lite["context_length"]["value"] == 64000
    assert after_lite["context_length"]["also_stated"]["source"] == LITELLM_SOURCE
    # OpenRouter reference (tier 5) and cross-provider vote (tier 7) MUST yield to LiteLLM.
    assert after_lite["supports_vision"]["value"] is True
    assert after_lite["supports_vision"]["source"] == LITELLM_SOURCE
    assert after_lite["supports_tool_calls"]["value"] is True
    assert after_lite["supports_tool_calls"]["source"] == LITELLM_SOURCE
    assert after_lite["reasoning"]["can_reason"]["value"] is True
    assert after_lite["reasoning"]["supported_efforts"]["value"] == ["low", "high"]
    assert after_lite["reasoning"]["mandatory"]["value"] is True
    assert after_lite["reasoning"]["default_enabled"]["value"] is True

    # OpenRouter live applied afterwards must NOT overwrite LiteLLM!
    live = LiveModel(
        slugs=("acme/m1",),
        match=LIVE_MATCH_EXACT,
        supports_vision=False,
        supports_tool_calls=False,
        can_reason=False,
    )
    after_live = with_openrouter_live(after_lite, live)
    assert after_live["supports_vision"]["value"] is True
    assert after_live["supports_vision"]["source"] == LITELLM_SOURCE
    assert after_live["supports_tool_calls"]["value"] is True
    assert after_live["supports_tool_calls"]["source"] == LITELLM_SOURCE
    assert after_live["reasoning"]["can_reason"]["value"] is True

    # Sidecar attached only when LiteLLM model has extended data.
    with_sidecar = with_display_facts(after_live, "acme", "m1", None, litellm=parsed)
    assert with_sidecar["litellm_metadata"]["canonical"] is False
    assert (
        with_sidecar["litellm_metadata"]["pricing_extended"]["document"][
            "ocr_cost_per_page"
        ]
        == 0.003
    )

    without_sidecar = with_display_facts(after_live, "acme", "m1", None, litellm=None)
    assert "litellm_metadata" not in without_sidecar


def test_iv24_isolation_holds_for_extended_litellm_fields() -> None:
    index = {
        "opencode_go/shared-slug": {
            "litellm_provider": "opencode_go",
            "max_input_tokens": 200000,
            "successor_model": "opencode_go/shared-v2",
            "supports_pdf_input": True,
            "ocr_cost_per_page": 0.004,
        },
        "mistral/shared-mistral": {
            "litellm_provider": "mistral",
            "max_input_tokens": 128000,
            "supports_vision": True,
        },
        "anthropic_google_cloud/claude-x": {
            "litellm_provider": "anthropic_google_cloud",
            "max_input_tokens": 500000,
            "supports_computer_use": True,
        },
    }
    assert lp.litellm_model_facts(index, "opencode", "shared-slug") is None
    go = lp.litellm_model_facts(index, "opencode_go", "shared-slug")
    assert go is not None and go.max_input_tokens is not None
    assert go.max_input_tokens.value == 200000
    assert lp.litellm_model_facts(index, "mistral_vibe", "shared-mistral") is None
    assert lp.litellm_model_facts(index, "anthropic", "claude-x") is None
    assert litellm_metadata_sidecar(LiteLLMModel()) is None


def test_na3_litellm_false_preserves_openrouter_exact_true_and_tier() -> None:
    payload_in: dict[str, Any] = {
        "reasoning": {
            "can_reason": _sourced(
                True, "models_dev", ResolutionTier.OPENROUTER_EXACT
            ),
        }
    }
    lite = lp.litellm_model_facts(
        {
            "vendor/model": {
                "litellm_provider": "vendor",
                "supports_reasoning": False,
            }
        },
        "vendor",
        "model",
    )
    assert lite is not None
    after_lite = with_litellm_metadata(payload_in, lite)
    can_reason = after_lite["reasoning"]["can_reason"]
    assert can_reason["value"] is True
    assert can_reason["tier"] == int(ResolutionTier.OPENROUTER_EXACT)
    assert can_reason["also_stated"]["value"] is False
    assert can_reason["also_stated"]["source"] == LITELLM_SOURCE

    # Because tier was preserved, with_openrouter_live() is NOT locked out and
    # still records LiteLLM's disagreeing False in also_stated.
    live = LiveModel(
        slugs=("vendor/model",),
        match=LIVE_MATCH_EXACT,
        own_list=False,
        can_reason=True,
    )
    after_live = with_openrouter_live(after_lite, live)
    live_can_reason = after_live["reasoning"]["can_reason"]
    assert live_can_reason["value"] is True
    assert live_can_reason["source"] == "openrouter_live"
    assert live_can_reason["also_stated"]["value"] is False
    assert live_can_reason["also_stated"]["source"] == LITELLM_SOURCE

    # Missing (None) field is still filled normally by LiteLLM.
    missing_payload: dict[str, Any] = {
        "reasoning": {
            "can_reason": _sourced(None, "unknown", None),
        }
    }
    filled = with_litellm_metadata(missing_payload, lite)
    assert filled["reasoning"]["can_reason"]["value"] is False
    assert filled["reasoning"]["can_reason"]["source"] == LITELLM_SOURCE
