"""Tests for PR-D5: first-class models.dev & litellm discovery + additive custom_* ladder rung."""

from datetime import date
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from my_claude_code.api.model_admin import (
    PROVENANCE_LABELS,
    listing_payload,
)
from my_claude_code.application.model_metadata import (
    CATALOG_ONLY_NOTE,
    ModelListingEvidence,
    ModelListingProvenance,
    ProviderModelInfo,
)
from my_claude_code.config.constants import (
    DEFAULT_DISCOVERY_MODE,
    DISCOVERY_MODES,
    MODEL_DISCOVERY_CATALOG_SUPPLEMENT_DEFAULT,
)
from my_claude_code.config.provider_registry import (
    ProviderRegistry,
    get_provider_registry,
    normalize_catalog_identifier,
    normalize_discovery_mode,
    reset_provider_registry,
)
from my_claude_code.config.settings import Settings
from my_claude_code.core.model_ids import ResolutionTier
from my_claude_code.providers.base import BaseProvider
from my_claude_code.providers.runtime import (
    litellm_prices,
    models_dev,
)
from my_claude_code.providers.runtime.discovery import (
    ProviderModelDiscovery,
    list_available_catalog_providers,
    merge_catalog_supplement,
)
from my_claude_code.providers.runtime.model_cache import ProviderModelCache
from tests.api.support import create_test_app


def _write_models_dev_fixture(path: Path) -> None:
    models_dev.write_models_dev_cache(
        {
            "acme": {
                "name": "Acme AI",
                "api": "https://api.acme.example/v1",
                "npm": "@ai-sdk/openai-compatible",
                "doc": "https://docs.acme.example",
                "env": ["ACME_API_KEY"],
                "models": {
                    "acme-live": {
                        "name": "Acme Live",
                        "type": "chat",
                        "modalities": {"input": ["text", "image"], "output": ["text"]},
                        "limit": {"context": 128000, "output": 8192},
                        "cost": {"input": 1.5, "output": 6.0},
                    },
                    "acme-beta": {
                        "name": "Acme Beta",
                        "type": "chat",
                        "status": "beta",
                        "modalities": {"input": ["text"], "output": ["text"]},
                        "limit": {"context": 64000, "output": 4096},
                        "cost": {"input": 0.0, "output": 0.0},
                    },
                    "acme-alpha": {
                        "name": "Acme Alpha",
                        "type": "image",
                        "status": "alpha",
                        "modalities": {"input": ["text"], "output": ["image"]},
                        "limit": {"context": 0, "output": 0},
                    },
                    "acme-old": {
                        "name": "Acme Deprecated",
                        "type": "chat",
                        "status": "deprecated",
                        "modalities": {"input": ["text"], "output": ["text"]},
                        "limit": {"context": 32000, "output": 2048},
                    },
                },
            },
            "shared-a": {
                "name": "Shared A",
                "api": "https://shared.example/v1",
                "models": {
                    "shared-model": {
                        "limit": {"context": 111000, "output": 4096},
                        "modalities": {"input": ["text"], "output": ["text"]},
                    }
                },
            },
            "shared-b": {
                "name": "Shared B",
                "api": "https://shared.example/v1",
                "models": {
                    "shared-model": {
                        "limit": {"context": 222000, "output": 8192},
                        "modalities": {"input": ["text"], "output": ["text"]},
                    }
                },
            },
            "mistral": {
                "name": "Mistral",
                "api": "https://api.mistral.ai/v1",
                "models": {
                    "mistral-large": {
                        "limit": {"context": 128000, "output": 8192},
                        "modalities": {"input": ["text"], "output": ["text"]},
                    }
                },
            },
            "mistral-vibe-sibling": {
                "name": "Mistral Vibe Sibling",
                "api": "https://api.mistral.ai/v1",
                "models": {
                    "mistral-vibe-only": {
                        "limit": {"context": 64000, "output": 4096},
                        "modalities": {"input": ["text"], "output": ["text"]},
                    }
                },
            },
            "opencode": {
                "name": "OpenCode Zen",
                "api": "https://opencode.ai/inference/v1",
                "models": {
                    "zen-only": {
                        "limit": {"context": 64000, "output": 4096},
                        "modalities": {"input": ["text"], "output": ["text"]},
                    }
                },
            },
            "opencode-go": {
                "name": "OpenCode Go",
                "api": "https://opencode.ai/inference/v1",
                "models": {
                    "go-only": {
                        "limit": {"context": 64000, "output": 4096},
                        "modalities": {"input": ["text"], "output": ["text"]},
                    }
                },
            },
        },
        path=path,
    )


def _write_litellm_fixture(path: Path) -> None:
    litellm_prices.write_litellm_cache(
        {
            "opencode/zen-model": {
                "litellm_provider": "opencode",
                "mode": "chat",
                "max_input_tokens": 64000,
                "max_output_tokens": 4096,
                "input_cost_per_token": 1e-6,
                "output_cost_per_token": 2e-6,
                "supported_modalities": ["text"],
                "supported_output_modalities": ["text"],
            },
            "opencode_go/go-model": {
                "litellm_provider": "opencode_go",
                "mode": "chat",
                "max_input_tokens": 32000,
                "max_output_tokens": 4096,
            },
            "anthropic/claude-active": {
                "litellm_provider": "anthropic",
                "mode": "chat",
                "max_input_tokens": 200000,
                "max_output_tokens": 8192,
                "deprecation_date": "2099-01-01",
            },
            "anthropic/claude-retired": {
                "litellm_provider": "anthropic",
                "mode": "chat",
                "max_input_tokens": 100000,
                "deprecation_date": "2020-01-01",
                "successor_model": "claude-active",
            },
            "anthropic_google_cloud/claude-gcloud": {
                "litellm_provider": "anthropic_google_cloud",
                "mode": "chat",
                "max_input_tokens": 200000,
            },
            "fal_ai/fal-ai/flux/dev": {
                "litellm_provider": "fal_ai",
                "mode": "image_generation",
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
                "supported_modalities": ["text"],
                "supported_output_modalities": ["image"],
            },
            "acme/acme-ll-only": {
                "litellm_provider": "acme",
                "mode": "image_generation",
                "supported_modalities": ["text"],
                "supported_output_modalities": ["image"],
            },
            "acme/acme-live": {
                "litellm_provider": "acme",
                "mode": "chat",
                "max_input_tokens": 9999,
            },
        },
        path=path,
    )


def _stub_provider(
    infos: frozenset[ProviderModelInfo] | None = None,
    *,
    error: BaseException | None = None,
) -> tuple[BaseProvider, AsyncMock]:
    provider = MagicMock(spec=BaseProvider)
    if error is not None:
        mock = AsyncMock(side_effect=error)
    else:
        mock = AsyncMock(return_value=infos or frozenset())
    provider.list_model_infos = mock
    provider.cleanup = AsyncMock()
    return provider, mock


def _isolate_caches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[Path, Path]:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path / ".mcc"))
    reset_provider_registry()
    litellm_prices.reset_litellm_model_map_cache()
    md_path = tmp_path / ".mcc" / "cache" / "models-dev.json"
    ll_path = tmp_path / ".mcc" / "cache" / "litellm-prices.json"
    _write_models_dev_fixture(md_path)
    _write_litellm_fixture(ll_path)
    monkeypatch.setattr(models_dev, "models_dev_cache_path", lambda: md_path)
    monkeypatch.setattr(litellm_prices, "litellm_cache_path", lambda: ll_path)
    return md_path, ll_path


def test_defaults_and_provenance_enum() -> None:
    assert MODEL_DISCOVERY_CATALOG_SUPPLEMENT_DEFAULT is False
    assert DEFAULT_DISCOVERY_MODE == "live_listing"
    assert set(DISCOVERY_MODES) == {
        "live_listing",
        "models_dev",
        "litellm",
        "manual_only",
        "hybrid",
    }
    assert ModelListingProvenance.LITELLM == "litellm"
    assert ModelListingProvenance.LITELLM in PROVENANCE_LABELS
    row = listing_payload(
        ModelListingEvidence(
            provenance=ModelListingProvenance.LITELLM,
            detail=f"litellm (fal_ai) — {CATALOG_ONLY_NOTE}",
            offered_by_default=True,
        )
    )
    assert row is not None
    assert row["catalog_only"] is True
    assert CATALOG_ONLY_NOTE in row["detail"]
    md_row = listing_payload(
        ModelListingEvidence(
            provenance=ModelListingProvenance.MODELS_DEV,
            detail=f"models.dev (acme) — {CATALOG_ONLY_NOTE}",
        )
    )
    assert md_row is not None and md_row["catalog_only"] is True
    gw_row = listing_payload(
        ModelListingEvidence(provenance=ModelListingProvenance.GATEWAY)
    )
    assert gw_row is not None and gw_row["catalog_only"] is False


def test_models_dev_discovery_filters_deprecated_keeps_beta_alpha(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    md_path, _ll_path = _isolate_caches(monkeypatch, tmp_path)

    rows = models_dev.models_dev_discovery_infos("acme", path=md_path)
    by_id = {row.model_id: row for row in rows}
    assert set(by_id) == {"acme-live", "acme-beta", "acme-alpha"}
    assert "acme-old" not in by_id
    assert by_id["acme-live"].listing is not None
    assert by_id["acme-live"].listing.provenance is ModelListingProvenance.MODELS_DEV
    assert CATALOG_ONLY_NOTE in by_id["acme-live"].listing.detail
    beta_listing = by_id["acme-beta"].listing
    alpha_listing = by_id["acme-alpha"].listing
    assert beta_listing is not None and "[beta]" in beta_listing.detail
    assert alpha_listing is not None and "[alpha]" in alpha_listing.detail
    assert by_id["acme-beta"].input_price == 0.0
    assert by_id["acme-alpha"].context_length is None

    with_dep = models_dev.models_dev_discovery_infos(
        "acme", include_deprecated=True, path=md_path
    )
    assert "acme-old" in {row.model_id for row in with_dep}
    # IV.24: mistral_vibe has no bucket and must never leak mistral.
    assert models_dev.models_dev_discovery_infos("mistral_vibe", path=md_path) == ()


def test_litellm_discovery_respects_toggle_iv24_and_deprecation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _md_path, ll_path = _isolate_caches(monkeypatch, tmp_path)
    on = Settings.model_validate({"MODEL_METADATA_LITELLM_ENABLED": "true"})
    off = Settings.model_validate({"MODEL_METADATA_LITELLM_ENABLED": "false"})
    today = date(2026, 12, 27)

    assert (
        litellm_prices.litellm_discovery_infos(
            "opencode", settings=off, path=ll_path, today=today
        )
        == ()
    )

    zen = litellm_prices.litellm_discovery_infos(
        "opencode", settings=on, path=ll_path, today=today
    )
    go = litellm_prices.litellm_discovery_infos(
        "opencode_go", settings=on, path=ll_path, today=today
    )
    assert {r.model_id for r in zen} == {"zen-model"}
    assert {r.model_id for r in go} == {"go-model"}
    assert zen[0].listing is not None
    assert zen[0].listing.provenance is ModelListingProvenance.LITELLM
    assert CATALOG_ONLY_NOTE in zen[0].listing.detail
    assert zen[0].input_price == pytest.approx(1.0)
    assert zen[0].output_price == pytest.approx(2.0)

    # IV.24: mistral_vibe refused; anthropic excludes anthropic_google_cloud.
    assert (
        litellm_prices.litellm_discovery_infos(
            "mistral_vibe", settings=on, path=ll_path, today=today
        )
        == ()
    )
    anth = litellm_prices.litellm_discovery_infos(
        "anthropic", settings=on, path=ll_path, today=today
    )
    assert {r.model_id for r in anth} == {"claude-active"}
    anth_all = litellm_prices.litellm_discovery_infos(
        "anthropic", include_deprecated=True, settings=on, path=ll_path, today=today
    )
    assert {r.model_id for r in anth_all} == {"claude-active", "claude-retired"}
    retired = next(r for r in anth_all if r.model_id == "claude-retired")
    assert retired.listing is not None
    assert retired.listing.replacement_model_id == "claude-active"

    # Prefixed media provider preserves literal 0.0 prices.
    fal = litellm_prices.litellm_discovery_infos(
        "custom_fal",
        provider_override="fal_ai",
        settings=on,
        path=ll_path,
        today=today,
    )
    assert {r.model_id for r in fal} == {"fal-ai/flux/dev"}
    assert fal[0].input_price == 0.0


def test_list_available_catalog_providers_offline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    md_path, ll_path = _isolate_caches(monkeypatch, tmp_path)
    directory = list_available_catalog_providers(
        models_dev_path=md_path, litellm_path=ll_path
    )
    assert directory["counts"]["models_dev_providers"] >= 3
    assert directory["counts"]["litellm_providers"] >= 4
    md_ids = {row["bucket_id"] for row in directory["models_dev"]}
    ll_ids = {row["litellm_provider"] for row in directory["litellm"]}
    assert "acme" in md_ids
    assert "fal_ai" in ll_ids
    acme = next(row for row in directory["models_dev"] if row["bucket_id"] == "acme")
    assert acme["active_model_count"] == 3
    assert acme["deprecated_count"] == 1
    assert acme["api"] == "https://api.acme.example/v1"


def test_custom_host_resolution_is_unambiguous_and_feeds_ladder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    md_path, _ll_path = _isolate_caches(monkeypatch, tmp_path)

    # Unambiguous host resolves to its sole claimant.
    assert (
        models_dev.resolve_custom_catalog_bucket(
            "custom_acme",
            "https://api.acme.example/v1",
            path=md_path,
        )
        == "acme"
    )
    # Ambiguous shared hosts MUST return None (IV.24).
    assert (
        models_dev.resolve_custom_catalog_bucket(
            "custom_shared",
            "https://shared.example/v1",
            path=md_path,
        )
        is None
    )
    assert (
        models_dev.resolve_custom_catalog_bucket(
            "custom_opencode",
            "https://opencode.ai/inference/v1",
            path=md_path,
        )
        is None
    )
    assert (
        models_dev.resolve_custom_catalog_bucket(
            "custom_mistral",
            "https://api.mistral.ai/v1",
            path=md_path,
        )
        is None
    )
    # Explicit operator override wins even on a shared host.
    assert (
        models_dev.resolve_custom_catalog_bucket(
            "custom_opencode",
            "https://opencode.ai/inference/v1",
            explicit_models_dev_bucket="opencode-go",
            path=md_path,
        )
        == "opencode-go"
    )

    # Wire a custom provider with unambiguous host -> feeds rung 3-4 of the ladder.
    reg = get_provider_registry()
    entry = reg.add(
        display_name="My Acme",
        base_url="https://api.acme.example/v1",
        api_keys=("sk-acme-test",),
    )
    assert models_dev.models_dev_describes_provider(entry.provider_id, path=md_path)
    ctx, tier = models_dev.model_context_length_tiered(
        entry.provider_id, "acme-live", path=md_path
    )
    assert ctx == 128000
    assert tier is ResolutionTier.MODELS_DEV_BUCKET_EXACT

    # Live /models (rung 1-2) STILL wins over custom host bucket rung 3-4!
    live_info = ProviderModelInfo(
        model_id="acme-live",
        context_length=256000,
        supports_vision=False,
    )
    md_cache = models_dev.read_models_dev_cache(md_path)
    assert md_cache is not None
    enriched = models_dev.enrich_model_infos(
        (live_info,),
        md_cache.index,
        entry.provider_id,
    )
    assert enriched[0].context_length == 256000
    assert enriched[0].supports_vision is False
    # Only missing fields are gap-filled from rung 3-4.
    assert enriched[0].input_price == 1.5
    assert enriched[0].output_price == 6.0

    # Updating the custom provider to an ambiguous host must not return stale memo!
    shared_entry = reg.add(
        display_name="My Shared",
        base_url="https://shared.example/v1",
        api_keys=("sk-shared-test",),
    )
    assert not models_dev.models_dev_describes_provider(
        shared_entry.provider_id, path=md_path
    )
    reg.update(shared_entry.provider_id, models_dev_bucket="shared-b")
    ctx_b, tier_b = models_dev.model_context_length_tiered(
        shared_entry.provider_id, "shared-model", path=md_path
    )
    assert ctx_b == 222000
    assert tier_b is ResolutionTier.MODELS_DEV_BUCKET_EXACT
    reg.update(shared_entry.provider_id, models_dev_bucket="shared-a")
    ctx_a, tier_a = models_dev.model_context_length_tiered(
        shared_entry.provider_id, "shared-model", path=md_path
    )
    assert ctx_a == 111000
    assert tier_a is ResolutionTier.MODELS_DEV_BUCKET_EXACT


@pytest.mark.asyncio
async def test_discovery_modes_and_catalog_supplement_ec2(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _md_path, _ll_path = _isolate_caches(monkeypatch, tmp_path)
    reg = get_provider_registry()
    live_entry = reg.add(
        display_name="Live Acme",
        base_url="https://api.acme.example/v1",
        api_keys=("sk-acme",),
        litellm_provider="acme",
    )
    manual_entry = reg.add(
        display_name="Manual Acme",
        base_url="https://api.acme.example/v1",
        api_keys=("sk-acme",),
        discovery_mode="manual_only",
    )
    md_entry = reg.add(
        display_name="MD Acme",
        base_url="https://api.acme.example/v1",
        api_keys=("sk-acme",),
        discovery_mode="models_dev",
    )
    ll_entry = reg.add(
        display_name="LL Acme",
        base_url="https://api.acme.example/v1",
        api_keys=("sk-acme",),
        litellm_provider="acme",
        discovery_mode="litellm",
    )
    hybrid_entry = reg.add(
        display_name="Hybrid Acme",
        base_url="https://api.acme.example/v1",
        api_keys=("sk-acme",),
        litellm_provider="acme",
        discovery_mode="hybrid",
    )

    # Live S1 includes a deprecated model id ("acme-old") — Q8: NEVER hide live S1!
    live_infos = frozenset(
        {
            ProviderModelInfo(model_id="acme-live", context_length=200000),
            ProviderModelInfo(model_id="acme-old", context_length=32000),
        }
    )
    providers: dict[str, tuple[BaseProvider, AsyncMock]] = {
        live_entry.provider_id: _stub_provider(live_infos),
        manual_entry.provider_id: _stub_provider(live_infos),
        md_entry.provider_id: _stub_provider(live_infos),
        ll_entry.provider_id: _stub_provider(live_infos),
        hybrid_entry.provider_id: _stub_provider(live_infos),
    }

    def resolver(pid: str) -> BaseProvider:
        return providers[pid][0]

    # 1. Default OFF (EC-2): live_listing stays untouched; manual_only skips network;
    #    models_dev & litellm discover offline; hybrid merges live + catalog.
    settings_off = Settings.model_validate(
        {
            "MODEL_DISCOVERY_CATALOG_SUPPLEMENT": "false",
            "MODEL_METADATA_LITELLM_ENABLED": "true",
        }
    )
    cache_off = ProviderModelCache()
    disc_off = ProviderModelDiscovery(settings_off, resolver, cache_off)
    res_off = await disc_off.refresh_provider(live_entry.provider_id)
    assert res_off.refreshed_provider_ids == (live_entry.provider_id,)
    assert cache_off.cached_model_ids()[live_entry.provider_id] == {
        "acme-live",
        "acme-old",
    }

    res_manual = await disc_off.refresh_provider(manual_entry.provider_id)
    assert res_manual.refreshed_provider_ids == ()
    assert res_manual.failed_provider_ids == ()
    providers[manual_entry.provider_id][1].assert_not_awaited()

    res_md = await disc_off.refresh_provider(md_entry.provider_id)
    assert res_md.refreshed_provider_ids == (md_entry.provider_id,)
    providers[md_entry.provider_id][1].assert_not_awaited()
    assert cache_off.cached_model_ids()[md_entry.provider_id] == {
        "acme-live",
        "acme-beta",
        "acme-alpha",
    }

    res_ll = await disc_off.refresh_provider(ll_entry.provider_id)
    assert res_ll.refreshed_provider_ids == (ll_entry.provider_id,)
    providers[ll_entry.provider_id][1].assert_not_awaited()
    assert cache_off.cached_model_ids()[ll_entry.provider_id] == {
        "acme-live",
        "acme-ll-only",
    }

    res_hybrid = await disc_off.refresh_provider(hybrid_entry.provider_id)
    assert res_hybrid.refreshed_provider_ids == (hybrid_entry.provider_id,)
    hybrid_ids = cache_off.cached_model_ids()[hybrid_entry.provider_id]
    assert hybrid_ids == {
        "acme-live",
        "acme-old",
        "acme-beta",
        "acme-alpha",
        "acme-ll-only",
    }
    # Live S1 row kept verbatim (200000 context, no catalog-only listing).
    hybrid_live_pair = cache_off.cached_model_info_tiered(
        hybrid_entry.provider_id, "acme-live"
    )
    assert hybrid_live_pair is not None
    hybrid_live = hybrid_live_pair[0]
    assert hybrid_live.context_length == 200000
    assert hybrid_live.listing is None
    # Supplemented rows carry catalog-only provenance.
    hybrid_beta_pair = cache_off.cached_model_info_tiered(
        hybrid_entry.provider_id, "acme-beta"
    )
    assert hybrid_beta_pair is not None
    hybrid_beta = hybrid_beta_pair[0]
    assert hybrid_beta.listing is not None
    assert hybrid_beta.listing.provenance is ModelListingProvenance.MODELS_DEV
    assert CATALOG_ONLY_NOTE in hybrid_beta.listing.detail
    hybrid_ll_pair = cache_off.cached_model_info_tiered(
        hybrid_entry.provider_id, "acme-ll-only"
    )
    assert hybrid_ll_pair is not None
    hybrid_ll = hybrid_ll_pair[0]
    assert hybrid_ll.listing is not None
    assert hybrid_ll.listing.provenance is ModelListingProvenance.LITELLM
    assert CATALOG_ONLY_NOTE in hybrid_ll.listing.detail

    # 2. Global opt-in ON: live_listing appends missing catalog rows without
    #    overwriting live S1 rows.
    settings_on = Settings.model_validate(
        {
            "MODEL_DISCOVERY_CATALOG_SUPPLEMENT": "true",
            "MODEL_METADATA_LITELLM_ENABLED": "true",
        }
    )
    cache_on = ProviderModelCache()
    disc_on = ProviderModelDiscovery(settings_on, resolver, cache_on)
    await disc_on.refresh_provider(live_entry.provider_id)
    assert cache_on.cached_model_ids()[live_entry.provider_id] == {
        "acme-live",
        "acme-old",
        "acme-beta",
        "acme-alpha",
        "acme-ll-only",
    }
    on_live_pair = cache_on.cached_model_info_tiered(
        live_entry.provider_id, "acme-live"
    )
    assert on_live_pair is not None
    on_live = on_live_pair[0]
    assert on_live.context_length == 200000
    assert on_live.listing is None

    # 3. R10 epoch check prevents stale catalog supplement write.
    cache_stale = ProviderModelCache()
    disc_stale = ProviderModelDiscovery(settings_on, resolver, cache_stale)
    res_stale = await disc_stale.refresh_provider(
        live_entry.provider_id, accept_provider=lambda _pid: False
    )
    assert res_stale.refreshed_provider_ids == ()
    assert live_entry.provider_id not in cache_stale.cached_model_ids()


def test_merge_catalog_supplement_never_overwrites_live() -> None:
    live = (ProviderModelInfo(model_id="m1", context_length=500000),)
    catalog = (
        ProviderModelInfo(
            model_id="m1",
            context_length=1000,
            listing=ModelListingEvidence(
                provenance=ModelListingProvenance.MODELS_DEV,
                detail=CATALOG_ONLY_NOTE,
            ),
        ),
        ProviderModelInfo(
            model_id="m2",
            context_length=2000,
            listing=ModelListingEvidence(
                provenance=ModelListingProvenance.LITELLM,
                detail=CATALOG_ONLY_NOTE,
            ),
        ),
    )
    merged = merge_catalog_supplement(live, catalog)
    assert [m.model_id for m in merged] == ["m1", "m2"]
    assert merged[0].context_length == 500000
    assert merged[0].listing is None
    assert merged[1].listing is not None
    assert merged[1].listing.provenance is ModelListingProvenance.LITELLM


def test_custom_registry_persistence_and_validation(tmp_path: Path) -> None:
    storage = tmp_path / "custom_providers.json"
    reg = ProviderRegistry(path=storage)
    legacy = reg.add("Legacy", "https://legacy.example/v1", ("sk-leg",))
    raw_text = storage.read_text(encoding="utf-8")
    assert "models_dev_bucket" not in raw_text
    assert "litellm_provider" not in raw_text
    assert "discovery_mode" not in raw_text
    assert legacy.discovery_mode is None

    entry = reg.add(
        "Fal Media",
        "https://fal.run",
        ("sk-fal",),
        models_dev_bucket="fal-custom",
        litellm_provider="fal_ai",
        discovery_mode="litellm",
    )
    reloaded = ProviderRegistry(path=storage).get(entry.provider_id)
    assert reloaded is not None
    assert reloaded.models_dev_bucket == "fal-custom"
    assert reloaded.litellm_provider == "fal_ai"
    assert reloaded.discovery_mode == "litellm"
    desc = ProviderRegistry.descriptor_for(reloaded)
    assert desc.discovery_mode == "litellm"
    assert desc.models_dev_bucket == "fal-custom"
    assert desc.litellm_provider == "fal_ai"

    cleared = reg.update(
        entry.provider_id,
        models_dev_bucket=None,
        litellm_provider=None,
        discovery_mode=None,
    )
    assert cleared.models_dev_bucket is None
    assert cleared.litellm_provider is None
    assert cleared.discovery_mode is None

    with pytest.raises(ValueError, match="Invalid models_dev_bucket"):
        normalize_catalog_identifier("bad bucket name!", field_name="models_dev_bucket")
    with pytest.raises(ValueError, match="Unknown discovery_mode"):
        normalize_discovery_mode("telepathy")


def test_models_status_exposes_per_source_coordinator_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _isolate_caches(monkeypatch, tmp_path)
    app = create_test_app(Settings.model_validate({"OPENROUTER_API_KEY": "sk-or-test"}))
    client = TestClient(app, client=("127.0.0.1", 50000))
    resp = client.get("/admin/api/models/status")
    assert resp.status_code == 200
    data: dict[str, Any] = resp.json()
    assert set(data["discovery_status"]["catalogues"]) == {
        "models_dev",
        "litellm",
        "openrouter",
    }
    assert set(data["sources"]) == {"models_dev", "litellm", "openrouter_live"}
    for key in ("models_dev", "litellm", "openrouter_live"):
        src = data["sources"][key]
        assert "in_flight" in src
        assert "consecutive_failures" in src
        assert "backed_off" in src


def test_r01_na2_canonical_endpoint_matching_isolates_diff_port_path_and_scheme(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path / ".mcc"))
    reset_provider_registry()
    md_path = tmp_path / ".mcc" / "cache" / "models-dev.json"
    models_dev.write_models_dev_cache(
        {
            "fixture-gw": {
                "name": "Fixture Gateway",
                "api": "https://shared.example/v1",
                "models": {
                    "neg-model": {
                        "reasoning": False,
                        "limit": {"context": 32000, "output": 4096},
                        "modalities": {"input": ["text"], "output": ["text"]},
                        "provider": {"npm": "@ai-sdk/openai"},
                    },
                    "empty-opts-model": {
                        "reasoning": True,
                        "reasoning_options": [],
                        "limit": {"context": 32000, "output": 4096},
                    },
                },
            },
            "openrouter": {
                "name": "OpenRouter",
                "api": "https://openrouter.ai/api/v1",
                "models": {
                    "neg-model": {
                        "reasoning": True,
                        "reasoning_options": [
                            {"type": "effort", "values": ["low", "medium", "high"]}
                        ],
                        "limit": {"context": 200000, "output": 64000},
                    },
                    "empty-opts-model": {
                        "reasoning": True,
                        "reasoning_options": [
                            {"type": "effort", "values": ["low", "medium", "high"]}
                        ],
                        "limit": {"context": 200000, "output": 64000},
                    },
                    "or-only-model": {
                        "reasoning": True,
                        "limit": {"context": 128000, "output": 32000},
                    },
                },
            },
            "root-gw": {
                "name": "Root Gateway",
                "api": "https://root.example/",
                "models": {
                    "root-model": {
                        "reasoning": True,
                        "limit": {"context": 64000, "output": 8192},
                    }
                },
            },
        },
        path=md_path,
    )
    monkeypatch.setattr(models_dev, "models_dev_cache_path", lambda: md_path)
    cache = models_dev.read_models_dev_cache(md_path)
    assert cache is not None

    # Exact canonical matches (incl. default :443, trailing slash, redundant slash, empty vs "/").
    assert (
        models_dev.resolve_custom_catalog_bucket(
            "custom_exact", "https://SHARED.EXAMPLE:443//v1/", path=md_path
        )
        == "fixture-gw"
    )
    assert (
        models_dev.resolve_custom_catalog_bucket(
            "custom_root", "https://root.example", path=md_path
        )
        == "root-gw"
    )
    # Different port, different path, different scheme, userinfo, query, host-only MUST NOT match.
    for non_match in (
        "https://shared.example:9443/v1",
        "https://shared.example:9443/other/v1",
        "https://shared.example/other/v1",
        "https://shared.example/v2",
        "http://shared.example/v1",
        "https://user:pass@shared.example/v1",
        "https://shared.example/v1?env=staging",
        "shared.example",
    ):
        assert (
            models_dev.resolve_custom_catalog_bucket(
                "custom_mismatch", non_match, path=md_path
            )
            is None
        ), non_match

    # Host-only discovery hint stays available explicitly for browsing/Usage.
    hint = models_dev.models_dev_provider_for_host(
        "https://shared.example:9443/other/v1", path=md_path
    )
    assert hint is not None and hint[0] == "fixture-gw"

    reg = get_provider_registry()
    diff_entry = reg.add(
        display_name="Diff Port Path",
        base_url="https://shared.example:9443/other/v1",
        api_keys=("sk-fake-1",),
    )
    # N-A2: must not leak bucket_id, npm_overrides, or models_dev_describes_provider.
    assert models_dev.models_dev_bucket_id(cache.index, diff_entry.provider_id) is None
    assert (
        models_dev.models_dev_provider_npm_overrides(
            diff_entry.provider_id, path=md_path
        )
        == {}
    )
    assert not models_dev.models_dev_describes_provider(
        diff_entry.provider_id, path=md_path
    )
    # R-01: must NOT suppress reasoning or block OpenRouter reference enrichment.
    cap_neg, tiers_neg = models_dev.model_reasoning_capability_tiered(
        diff_entry.provider_id, "neg-model", path=md_path
    )
    assert cap_neg is not None and cap_neg.can_reason is True
    assert tiers_neg["can_reason"] is ResolutionTier.OPENROUTER_EXACT
    cap_empty, tiers_empty = models_dev.model_reasoning_capability_tiered(
        diff_entry.provider_id, "empty-opts-model", path=md_path
    )
    assert cap_empty is not None and cap_empty.supports_effort_control is True
    assert tiers_empty["can_reason"] is ResolutionTier.OPENROUTER_EXACT
    # Absent-from-wrong-bucket model still enriches via OpenRouter reference.
    out_limit, out_tier = models_dev.model_output_limit_tiered(
        diff_entry.provider_id, "or-only-model", path=md_path
    )
    assert out_limit == 32000
    assert out_tier is ResolutionTier.OPENROUTER_EXACT

    # Explicit operator binding STILL wins even on a mismatched URL.
    bound_entry = reg.add(
        display_name="Explicitly Bound",
        base_url="https://shared.example:9443/other/v1",
        api_keys=("sk-fake-2",),
        models_dev_bucket="fixture-gw",
    )
    assert (
        models_dev.models_dev_bucket_id(cache.index, bound_entry.provider_id)
        == "fixture-gw"
    )
    assert models_dev.models_dev_provider_npm_overrides(
        bound_entry.provider_id, path=md_path
    ) == {"neg-model": "@ai-sdk/openai"}
    cap_bound, tiers_bound = models_dev.model_reasoning_capability_tiered(
        bound_entry.provider_id, "neg-model", path=md_path
    )
    # PKG-6 Commit 2: fixture-gw says reasoning=False while openrouter says
    # reasoning=True, so the contradicted negative turns to None (unknown)
    # rather than silently suppressing reasoning; non-contradicted bucket
    # fields (npm_overrides above) remain explicitly bound.
    assert cap_bound is not None and cap_bound.can_reason is None
    assert "can_reason" not in tiers_bound
