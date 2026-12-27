"""Tests for PR-D3: universal models.dev and OpenRouter extended sidecar fields."""

import json
from pathlib import Path
from typing import Any

from my_claude_code.api.model_admin import with_display_facts
from my_claude_code.application.model_metadata import (
    ProviderModelInfo,
    canonical_model_info,
)
from my_claude_code.application.openrouter_live import (
    LIVE_MATCH_EXACT,
    LiveModel,
    openrouter_metadata_sidecar,
)
from my_claude_code.providers.runtime import models_dev
from my_claude_code.providers.runtime.models_dev import (
    DEPRECATED_FIELD,
    _flatten_index_uncached,
    extract_models_dev_extended,
    model_display_facts_lookup,
    models_dev_metadata_sidecar,
)
from my_claude_code.providers.runtime.openrouter_catalogue import (
    build_live_index,
    live_model_from_row,
    match_live_model,
    openrouter_live_media_card,
    write_openrouter_live_cache,
)


def _full_models_dev_entry(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "acme/pro",
        "limit": {"context": 262144, "input": 200000, "output": 32768},
        "structured_output": True,
        "temperature": False,
        "open_weights": True,
        "canonical_model_id": "acme/pro-canonical",
        "family": "acme-pro",
        "interleaved": {"field": "reasoning_content"},
        "status": "beta",
        "last_updated": "2026-12-01",
        "provider": {"api": "https://api.acme.example/v1", "shape": "responses"},
        "cost": {
            "input": 1.0,
            "output": 4.0,
            "tiers": [
                {
                    "input": 2.0,
                    "output": 8.0,
                    "tier": {"type": "context", "size": 200000},
                }
            ],
            "context_over_200k": {"input": 2.0, "output": 8.0},
        },
        "experimental": {"modes": {"fast": {"provider": {"body": {"tier": "fast"}}}}},
    }
    base.update(overrides)
    return base


def test_models_dev_extended_extracts_all_fields_and_preserves_shapes() -> None:
    entry = _full_models_dev_entry()
    ext = extract_models_dev_extended(entry)
    assert ext is not None
    assert ext["max_input_tokens"] == 200000
    assert ext["structured_output"] is True
    assert ext["temperature"] is False
    assert ext["open_weights"] is True
    assert ext["canonical_model_id"] == "acme/pro-canonical"
    assert ext["family"] == "acme-pro"
    assert ext["interleaved"] == {"field": "reasoning_content"}
    assert ext["lifecycle_status"] == "beta"
    assert ext["last_updated"] == "2026-12-01"
    assert ext["provider_api"] == "https://api.acme.example/v1"
    assert ext["provider_shape"] == "responses"
    assert ext["cost_tiers"] == entry["cost"]["tiers"]
    assert ext["context_over_200k"] == entry["cost"]["context_over_200k"]
    assert ext["experimental_modes"] == entry["experimental"]["modes"]

    # Mutating the returned copy must not mutate the source entry.
    ext["cost_tiers"][0]["input"] = 999.0
    assert entry["cost"]["tiers"][0]["input"] == 2.0
    ext["context_over_200k"]["input"] = 999.0
    assert entry["cost"]["context_over_200k"]["input"] == 2.0
    ext["interleaved"]["field"] = "mutated"
    assert entry["interleaved"]["field"] == "reasoning_content"


def test_models_dev_limit_input_zero_and_negative_ignored() -> None:
    assert extract_models_dev_extended({"limit": {"input": 0}}) is None
    assert extract_models_dev_extended({"limit": {"input": -10}}) is None
    assert extract_models_dev_extended({"limit": {"input": True}}) is None
    ext = extract_models_dev_extended({"limit": {"input": 128000}})
    assert ext == {"max_input_tokens": 128000}


def test_models_dev_tristate_booleans_and_interleaved_variants() -> None:
    ext = extract_models_dev_extended(
        {
            "structured_output": False,
            "temperature": True,
            "open_weights": False,
            "interleaved": True,
            "canonical_model_id": "  ",
            "family": "",
        }
    )
    assert ext == {
        "structured_output": False,
        "temperature": True,
        "open_weights": False,
        "interleaved": True,
    }
    assert extract_models_dev_extended({"interleaved": "reasoning_details"}) == {
        "interleaved": "reasoning_details"
    }
    assert extract_models_dev_extended({"interleaved": {}}) is None
    assert extract_models_dev_extended({"structured_output": "yes"}) is None


def test_models_dev_lifecycle_status_keeps_deprecated_field_bool() -> None:
    for status in ("current", "beta", "alpha", "deprecated"):
        row = {"status": status}
        ext = extract_models_dev_extended(row)
        assert ext == {"lifecycle_status": status}
        assert DEPRECATED_FIELD.reader(row) is (status == "deprecated")
    # Unrecognized or absent status stays omitted (sparse / IV.16).
    assert extract_models_dev_extended({}) is None
    assert extract_models_dev_extended({"status": "unknown-future"}) is None
    assert DEPRECATED_FIELD.reader({}) is False


def test_models_dev_sidecar_sparse_and_non_canonical() -> None:
    assert models_dev_metadata_sidecar(None) is None
    assert models_dev_metadata_sidecar({}) is None
    assert models_dev_metadata_sidecar({"description": "plain only"}) is None
    sidecar = models_dev_metadata_sidecar(
        {"family": "glm", "cost": {"tiers": [{"input": 0.5, "output": 1.0}]}},
        as_of="2026-12-27T00:00:00Z",
    )
    assert sidecar is not None
    assert sidecar["canonical"] is False
    assert sidecar["source"] == "models_dev"
    assert sidecar["as_of"] == "2026-12-27T00:00:00Z"
    assert sidecar["family"] == "glm"
    assert "max_input_tokens" not in sidecar
    assert "context_over_200k" not in sidecar


def test_openrouter_extended_fields_parsed_and_image_stays_unbilled(
    tmp_path: Path,
) -> None:
    row: dict[str, Any] = {
        "id": "acme/image-pro",
        "name": "Acme: Image Pro",
        "canonical_slug": "acme/image-pro-20261201",
        "alias_target": {"slug": "acme/image-latest", "name": "Acme: Image Latest"},
        "hugging_face_id": "acme/image-pro-hf",
        "is_open_weight": True,
        "top_provider": {
            "context_length": 131072,
            "max_completion_tokens": 16384,
            "is_moderated": False,
        },
        "per_request_limits": {"prompt_tokens": 64000},
        "architecture": {
            "input_modalities": ["text", "image"],
            "output_modalities": ["text", "image"],
            "tokenizer": "Llama3",
            "instruct_type": "llama3",
        },
        "reasoning": {
            "mandatory": False,
            "default_enabled": True,
            "supported_efforts": ["low", "high", "max"],
            "default_effort": "max",
            "persistent": True,
        },
        "endpoints": ["/api/v1/chat/completions", "/api/v1/responses"],
        "pricing": {
            "prompt": "0.000001",
            "completion": "0.000004",
            "web_search": "0.01",
            "overrides": [{"min_prompt_tokens": 200000, "prompt": "0.000002"}],
            "image": "0.0000015",
            "image_output": "0.00003",
        },
    }
    parsed = live_model_from_row(row)
    assert parsed is not None
    assert parsed.display_name == "Acme: Image Pro"
    assert parsed.canonical_slug == "acme/image-pro-20261201"
    assert parsed.alias_target == {
        "slug": "acme/image-latest",
        "name": "Acme: Image Latest",
    }
    assert parsed.hugging_face_id == "acme/image-pro-hf"
    assert parsed.is_open_weight is True
    assert parsed.is_moderated is False
    assert parsed.per_request_limits == {"prompt_tokens": 64000}
    assert parsed.tokenizer == "Llama3"
    assert parsed.instruct_type == "llama3"
    assert parsed.default_effort == "max"
    assert parsed.reasoning_persistent is True
    assert parsed.endpoints == ("/api/v1/chat/completions", "/api/v1/responses")
    assert parsed.web_search_price == "0.01"
    assert parsed.pricing_overrides == [
        {"min_prompt_tokens": 200000, "prompt": "0.000002"}
    ]
    assert parsed.image_price_raw == "0.0000015"

    sidecar = openrouter_metadata_sidecar(parsed)
    assert sidecar is not None
    assert sidecar["canonical"] is False
    assert sidecar["source"] == "openrouter_live"
    assert sidecar["web_search_price"] == "0.01"
    assert sidecar["image_price_raw"] == {
        "value": "0.0000015",
        "ambiguous_unit": True,
    }
    assert sidecar["openrouter_ids"] == ["acme/image-pro"]

    # pricing.image must NOT be billed or fed into MediaRateCard (MM-3).
    cache_path = write_openrouter_live_cache([row], tmp_path / "openrouter-models.json")
    card = openrouter_live_media_card("open_router", "acme/image-pro", cache_path)
    assert card is not None
    assert card.output_image_token_price == 0.00003
    assert card.per_image is None
    assert card.input_image_token_price is None

    # A row with ONLY pricing.image yields no MediaRateCard at all.
    image_only_row = {
        "id": "acme/image-ambiguous",
        "pricing": {"prompt": "0.000001", "completion": "0.000002", "image": "0.04"},
    }
    cache_only = write_openrouter_live_cache(
        [image_only_row], tmp_path / "openrouter-only.json"
    )
    assert (
        openrouter_live_media_card("open_router", "acme/image-ambiguous", cache_only)
        is None
    )


def test_openrouter_extended_merge_handles_dicts_and_lists_and_empty_strings() -> None:
    rows = [
        {
            "id": "vendor-a/shared",
            "name": "Shared",
            "canonical_slug": "shared-v1",
            "hugging_face_id": "",
            "alias_target": {"slug": "target/a", "name": "A"},
            "pricing": {"overrides": [{"min_prompt_tokens": 1000, "prompt": "0.1"}]},
            "endpoints": ["/v1/chat/completions"],
        },
        {
            "id": "vendor-b/shared",
            "name": "Shared",
            "canonical_slug": "shared-v2",
            "hugging_face_id": "   ",
            "alias_target": {"slug": "target/a", "name": "A"},
            "pricing": {"overrides": [{"min_prompt_tokens": 1000, "prompt": "0.1"}]},
            "endpoints": ["/v1/chat/completions"],
        },
    ]
    index = build_live_index(rows)
    merged = match_live_model(index, "novita", "shared")
    assert merged is not None
    assert merged.display_name == "Shared"
    assert merged.canonical_slug is None
    assert merged.hugging_face_id is None
    assert merged.alias_target == {"slug": "target/a", "name": "A"}
    assert merged.pricing_overrides == [{"min_prompt_tokens": 1000, "prompt": "0.1"}]
    assert merged.endpoints == ("/v1/chat/completions",)

    # Empty pre-PR-D3 LiveModel produces no sidecar.
    assert (
        openrouter_metadata_sidecar(LiveModel(slugs=("a/b",), match=LIVE_MATCH_EXACT))
        is None
    )
    assert openrouter_metadata_sidecar(None) is None


def test_with_display_facts_attaches_and_omits_sidecars(tmp_path: Path) -> None:
    cache_path = tmp_path / "models-dev.json"
    cache_path.write_text(
        json.dumps(
            {
                "fetched_at": "2026-12-27T00:00:00+00:00",
                "index": {
                    "acme": {
                        "models": {
                            "pro": {
                                "description": "Acme Pro",
                                "status": "beta",
                            }
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    models_dev.reset_display_fact_cache()
    display_lookup = model_display_facts_lookup(cache_path)

    info = ProviderModelInfo("pro", context_length=131072, supports_vision=True)
    canonical_before = canonical_model_info(info)
    base_payload: dict[str, Any] = {
        "description": {"value": None, "source": "unknown"},
        "knowledge_cutoff": {"value": None, "source": "unknown"},
    }
    entry = _full_models_dev_entry()
    live = LiveModel(
        slugs=("acme/pro",),
        match=LIVE_MATCH_EXACT,
        display_name="Acme: Pro",
        canonical_slug="acme/pro-2026",
        is_moderated=True,
        default_effort="high",
    )

    attached = with_display_facts(
        base_payload,
        "acme",
        "pro",
        info,
        display_facts=display_lookup,
        models_dev_entry=entry,
        models_dev_as_of="2026-12-27T00:00:00Z",
        openrouter_live=live,
    )
    assert attached["models_dev_metadata"]["canonical"] is False
    assert attached["models_dev_metadata"]["max_input_tokens"] == 200000
    assert attached["models_dev_metadata"]["lifecycle_status"] == "beta"
    assert attached["models_dev_metadata"]["cost_tiers"] == entry["cost"]["tiers"]
    assert attached["openrouter_metadata"]["canonical"] is False
    assert attached["openrouter_metadata"]["canonical_slug"] == "acme/pro-2026"
    assert attached["openrouter_metadata"]["is_moderated"] is True
    assert attached["openrouter_metadata"]["default_effort"] == "high"
    assert canonical_model_info(info) == canonical_before

    omitted = with_display_facts(
        base_payload,
        "acme",
        "pro",
        info,
        display_facts=display_lookup,
        models_dev_entry={"description": "no extended fields"},
        openrouter_live=LiveModel(slugs=("acme/pro",), match=LIVE_MATCH_EXACT),
    )
    assert "models_dev_metadata" not in omitted
    assert "openrouter_metadata" not in omitted


def test_ec4_flat_index_remains_order_independent_with_extended_fields() -> None:
    index = {
        "alpha": {
            "models": {
                "shared-1": {
                    "limit": {"context": 128000, "input": 100000},
                    "cost": {"input": 1.0, "output": 2.0},
                    "modalities": {"input": ["text", "image"]},
                    "status": "beta",
                    "open_weights": True,
                }
            }
        },
        "beta": {
            "models": {
                "shared-1": {
                    "limit": {"context": 64000, "input": 32000},
                    "cost": {"input": 1.5, "output": 2.0},
                    "modalities": {"input": ["text"]},
                    "status": "deprecated",
                    "open_weights": False,
                }
            }
        },
    }
    forward = _flatten_index_uncached(index)
    reversed_index = dict(reversed(list(index.items())))
    backward = _flatten_index_uncached(reversed_index)
    assert forward == backward
    assert forward["shared-1"].output_price == 2.0
    assert forward["shared-1"].context_length is None
    assert forward["shared-1"].input_price is None
    assert forward["shared-1"].supports_vision is None
