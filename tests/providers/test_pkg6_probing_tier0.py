"""PKG-6 Commit 1: Tier-0 PROBED_DEPLOYMENT reasoning capability from FACT_EFFORT_ENUM."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from my_claude_code.api.model_admin import (
    SOURCE_LEARNED,
    TIER_LABELS,
    _capability_payload,
    _probed_capability_from_learned_rows,
)
from my_claude_code.application.model_metadata import (
    ProviderModelInfo,
)
from my_claude_code.application.reasoning_gating import (
    ReasoningPolicyOrigin,
    adapt_reasoning_policy,
)
from my_claude_code.config.provider_registry import get_provider_registry
from my_claude_code.core.model_ids import ResolutionTier
from my_claude_code.core.reasoning import (
    ReasoningControl,
    ReasoningDialect,
    ReasoningDialectOrigin,
    ReasoningEffort,
    ReasoningPolicy,
)
from my_claude_code.providers.recovery.facts import (
    FACT_EFFORT_ENUM,
    SOURCE_PROBE,
    STATED_FACT_TTL_SECONDS,
)
from my_claude_code.providers.recovery.store import (
    LearnedFactStore,
    reset_learned_fact_store,
    set_learned_fact_store,
)
from my_claude_code.providers.runtime import models_dev
from my_claude_code.providers.runtime.reasoning_probe import ReasoningProbeOutcome
from my_claude_code.runtime import application as application_module
from my_claude_code.runtime.application import ApplicationRuntime
from my_claude_code.runtime.provider_manager import ProviderRuntimeManager


def _write_agnes_models_dev(
    path: Path, *, reasoning: bool = True, options: list[dict[str, str]] | None = None
) -> Path:
    opts = [{"type": "toggle"}] if options is None else options
    payload: dict[str, object] = {
        "agnes": {
            "id": "agnes",
            "api": "https://apihub.agnes-ai.com/v1",
            "models": {
                "agnes-3.0-flash": {
                    "reasoning": reasoning,
                    "reasoning_options": opts,
                    "limit": {"context": 512000, "output": 65536},
                }
            },
        }
    }
    models_dev.write_models_dev_cache(payload, path)
    return path


@pytest.mark.asyncio
async def test_probe_persists_fact_effort_enum_and_replays_after_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    facts_path = tmp_path / "learned_facts.json"
    store = LearnedFactStore(path=facts_path, flush_debounce_seconds=0.0)
    set_learned_fact_store(store)
    try:
        reg = get_provider_registry()
        entry = reg.add(
            display_name="Agnes Test",
            base_url="https://apihub.agnes-ai.com/v1",
            api_keys=("sk-fake-test-key",),
        )
        runtime = object.__new__(ApplicationRuntime)
        runtime.__dict__["_learned_facts"] = store
        runtime.__dict__["_config_lock"] = asyncio.Lock()
        runtime.__dict__["cached_model_ids"] = lambda: {
            entry.provider_id: frozenset({"agnes-3.0-flash"})
        }
        runtime.__dict__["provider_manager"] = SimpleNamespace(
            replace=AsyncMock(return_value=None),
            current_settings=lambda: SimpleNamespace(),
        )
        monkeypatch.setattr(
            application_module,
            "masked_exit_for",
            lambda *a, **kw: SimpleNamespace(refused="", proxy=None, label=None),
        )
        monkeypatch.setattr(
            application_module,
            "probe_reasoning_dialect",
            AsyncMock(
                return_value=ReasoningProbeOutcome(
                    status="learned",
                    effort_enum=("none", "low", "medium", "high", "max"),
                    detail="400",
                    probed_at="2026-12-29T10:00:00+00:00",
                )
            ),
        )

        payload = await runtime.probe_custom_provider_dialect(entry.provider_id)
        assert payload["status"] == "learned"
        assert payload["model"] == "agnes-3.0-flash"

        # Persisted on disk with SOURCE_PROBE, 30d TTL, zero raw response text.
        raw = json.loads(facts_path.read_text(encoding="utf-8"))
        rows = [r for r in raw["facts"] if r["fact_kind"] == FACT_EFFORT_ENUM]
        assert len(rows) == 1
        row = rows[0]
        assert row["provider_id"] == entry.provider_id
        assert row["model_id"] == "agnes-3.0-flash"
        assert row["source"] == SOURCE_PROBE
        assert row["value"] == ["none", "low", "medium", "high", "max"]
        assert "bogus" not in row["evidence"]
        assert row["evidence"] == "probe 400"

        stored = store.facts_for_model(entry.provider_id, "agnes-3.0-flash")
        assert len(stored) == 1
        assert stored[0].ttl_seconds == STATED_FACT_TTL_SECONDS

        # Reload into a fresh store and confirm replay into RecoveryMemory.
        reloaded = LearnedFactStore(path=facts_path)
        reloaded.load()
        assert reloaded.memory_for(entry.provider_id).effort_enum_for(
            "agnes-3.0-flash"
        ) == ("none", "low", "medium", "high", "max")

        # Forget removes it from live memory immediately.
        assert (
            reloaded.forget(entry.provider_id, "agnes-3.0-flash", FACT_EFFORT_ENUM) == 1
        )
        assert (
            reloaded.memory_for(entry.provider_id).effort_enum_for("agnes-3.0-flash")
            is None
        )
    finally:
        reset_learned_fact_store()


@pytest.mark.parametrize(
    ("reasoning", "options"),
    [
        (True, [{"type": "toggle"}]),  # TOGGLE_ONLY
        (False, []),  # can_reason=False
        (True, []),  # reasoning_options=[] (_publishes_no_control)
    ],
)
@pytest.mark.parametrize(
    "origin",
    [
        ReasoningPolicyOrigin.ENV_OVERRIDE,
        ReasoningPolicyOrigin.CLIENT_REQUEST,
        ReasoningPolicyOrigin.MODEL_OVERRIDE,
        ReasoningPolicyOrigin.PROVIDER_OVERRIDE,
    ],
)
def test_tier0_probed_effort_enum_overrides_catalog_blocks(
    tmp_path: Path,
    reasoning: bool,
    options: list[dict[str, str]],
    origin: ReasoningPolicyOrigin,
) -> None:
    md_path = _write_agnes_models_dev(
        tmp_path / "models-dev.json", reasoning=reasoning, options=options
    )
    probed = models_dev.probed_capability_from_effort_enum(
        ("none", "low", "medium", "high", "max")
    )
    assert probed is not None

    cap, tiers = models_dev.model_reasoning_capability_tiered(
        "agnes", "agnes-3.0-flash", md_path, probed_capability=probed
    )
    assert cap is not None
    assert cap.can_reason is True
    assert cap.supports_effort_control is True
    assert cap.supported_efforts == frozenset(
        {
            ReasoningEffort.LOW,
            ReasoningEffort.MEDIUM,
            ReasoningEffort.HIGH,
            ReasoningEffort.MAX,
        }
    )
    assert tiers["can_reason"] is ResolutionTier.PROBED_DEPLOYMENT
    assert tiers["supports_effort_control"] is ResolutionTier.PROBED_DEPLOYMENT
    assert tiers["supported_efforts"] is ResolutionTier.PROBED_DEPLOYMENT

    dialect = ReasoningDialect(
        effort_field="reasoning_effort",
        effort_values=frozenset(
            {
                ReasoningEffort.LOW,
                ReasoningEffort.MEDIUM,
                ReasoningEffort.HIGH,
                ReasoningEffort.MAX,
            }
        ),
        origin=ReasoningDialectOrigin.DECLARED,
    )
    adapted, _ = adapt_reasoning_policy(
        ReasoningPolicy.on(effort=ReasoningEffort.MAX),
        cap,
        dialect=dialect,
        model_ref="agnes/agnes-3.0-flash",
        origin=origin,
    )
    assert adapted.control is ReasoningControl.ON
    assert adapted.effort is ReasoningEffort.MAX


def test_learned_refusal_on_host_dialect_still_wins_over_tier0(
    tmp_path: Path,
) -> None:
    md_path = _write_agnes_models_dev(tmp_path / "models-dev.json")
    probed = models_dev.probed_capability_from_effort_enum(
        ("none", "low", "medium", "high", "max")
    )
    cap = models_dev.resolve_model_reasoning_capability(
        "agnes", "agnes-3.0-flash", None, md_path, probed_capability=probed
    )
    assert cap is not None and cap.supports_effort_control is True

    # Host explicitly learned via real 400/422 that reasoning_effort is rejected.
    refused_dialect = ReasoningDialect(
        effort_field="reasoning_effort",
        effort_values=None,
        origin=ReasoningDialectOrigin.LEARNED,
        learned_rejections=(("reasoning_effort", "2026-12-29"),),
    )
    adapted, _ = adapt_reasoning_policy(
        ReasoningPolicy.on(effort=ReasoningEffort.MAX),
        cap,
        dialect=refused_dialect,
        model_ref="agnes/agnes-3.0-flash",
        origin=ReasoningPolicyOrigin.MODEL_OVERRIDE,
    )
    assert adapted.control is ReasoningControl.DEFAULT
    assert adapted.effort is None


def test_model_admin_renders_tier0_and_ignores_stale_effort_enum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    md_path = _write_agnes_models_dev(tmp_path / "models-dev.json")
    monkeypatch.setattr(models_dev, "models_dev_cache_path", lambda: md_path)

    fresh_rows = [
        {
            "fact_kind": FACT_EFFORT_ENUM,
            "value": ["none", "low", "medium", "high", "max"],
            "stale": False,
            "retired": False,
        }
    ]
    stale_rows = [
        {
            "fact_kind": FACT_EFFORT_ENUM,
            "value": ["none", "low", "medium", "high", "max"],
            "stale": True,
            "retired": False,
        }
    ]
    assert _probed_capability_from_learned_rows(stale_rows) is None
    probed = _probed_capability_from_learned_rows(fresh_rows)
    assert probed is not None

    payload = _capability_payload(
        "agnes",
        "agnes-3.0-flash",
        ProviderModelInfo(model_id="agnes-3.0-flash"),
        None,
        None,
        None,
        probed_capability=probed,
    )
    eff = payload["reasoning"]["supported_efforts"]
    assert eff["tier"] == ResolutionTier.PROBED_DEPLOYMENT.value
    assert eff["tier_label"] == TIER_LABELS[ResolutionTier.PROBED_DEPLOYMENT]
    assert eff["source"] == SOURCE_LEARNED
    assert payload["reasoning"]["supports_effort_control"]["value"] is True
    assert (
        payload["reasoning"]["supports_effort_control"]["tier"]
        == ResolutionTier.PROBED_DEPLOYMENT.value
    )


def test_provider_manager_reads_tier0_and_restores_on_forget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    md_path = _write_agnes_models_dev(tmp_path / "models-dev.json")
    monkeypatch.setattr(models_dev, "models_dev_cache_path", lambda: md_path)
    store = LearnedFactStore(path=tmp_path / "learned_facts.json")
    set_learned_fact_store(store)
    try:
        pm = object.__new__(ProviderRuntimeManager)
        pm.__dict__["_model_cache"] = SimpleNamespace(
            cached_model_reasoning_capability=lambda p, m: None,
            cached_model_info_tiered=lambda p, m: None,
        )
        # Before probe: catalog TOGGLE_ONLY stands.
        before = pm.model_reasoning_capability("agnes", "agnes-3.0-flash")
        assert before is not None and before.supports_effort_control is False

        # After probe: Tier-0 wins.
        store.memory_for("agnes").record_effort_enum(
            "agnes-3.0-flash", ("low", "medium", "high", "max"), evidence="probe 400"
        )
        after = pm.model_reasoning_capability("agnes", "agnes-3.0-flash")
        assert after is not None
        assert after.supports_effort_control is True
        assert after.supported_efforts == frozenset(
            {
                ReasoningEffort.LOW,
                ReasoningEffort.MEDIUM,
                ReasoningEffort.HIGH,
                ReasoningEffort.MAX,
            }
        )
        can, tier = pm.model_can_reason_tiered("agnes", "agnes-3.0-flash")
        assert can is True
        assert tier is ResolutionTier.PROBED_DEPLOYMENT

        # Forget restores catalog TOGGLE_ONLY immediately.
        store.forget("agnes", "agnes-3.0-flash", FACT_EFFORT_ENUM)
        restored = pm.model_reasoning_capability("agnes", "agnes-3.0-flash")
        assert restored is not None and restored.supports_effort_control is False
    finally:
        reset_learned_fact_store()
