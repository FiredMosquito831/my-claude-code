"""PKG-4 Commit 2 tests: off-loop catalog discovery (R-03) & lock/R10/diagnostics (N-A4)."""

import asyncio
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from my_claude_code.application.model_metadata import (
    CATALOG_ONLY_NOTE,
    ModelListingEvidence,
    ModelListingProvenance,
    ProviderModelInfo,
)
from my_claude_code.config.provider_registry import (
    get_provider_registry,
    reset_provider_registry,
)
from my_claude_code.config.settings import Settings
from my_claude_code.providers.runtime import discovery, litellm_prices, models_dev
from my_claude_code.providers.runtime.model_cache import ProviderModelCache


@pytest.fixture(autouse=True)
def _iso_cfg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path / "cfg"))
    reset_provider_registry()
    yield
    reset_provider_registry()


def _info(model_id: str, prov: ModelListingProvenance) -> ProviderModelInfo:
    return ProviderModelInfo(
        model_id=model_id,
        listing=ModelListingEvidence(
            provenance=prov,
            detail=(
                CATALOG_ONLY_NOTE if prov != ModelListingProvenance.GATEWAY else ""
            ),
        ),
    )


def test_r03_catalog_discovery_runs_off_event_loop() -> None:
    reg = get_provider_registry()
    entry = reg.add(
        display_name="Offloop GW",
        base_url="https://offloop.example/v1",
        api_keys=["sk-offloop-123"],
        models_dev_bucket="offloop",
        discovery_mode="models_dev",
    )
    settings = Settings.model_validate({"MODEL_METADATA_LITELLM_ENABLED": "false"})
    disc = discovery.ProviderModelDiscovery(
        settings,
        lambda _pid: (_ for _ in ()).throw(RuntimeError("unused")),
        ProviderModelCache(),
    )
    loop_thread_id = threading.get_ident()
    seen_threads: list[int] = []
    ticks = 0

    def _slow_catalog(*_args: Any, **_kwargs: Any) -> tuple[ProviderModelInfo, ...]:
        seen_threads.append(threading.get_ident())
        time.sleep(0.08)
        return (_info("m-1", ModelListingProvenance.MODELS_DEV),)

    async def _run() -> discovery.FetchedModelLists:
        nonlocal ticks
        done = asyncio.Event()

        async def _heartbeat() -> None:
            nonlocal ticks
            while not done.is_set():
                await asyncio.sleep(0.01)
                ticks += 1

        hb = asyncio.create_task(_heartbeat())
        try:
            with patch.object(discovery, "_catalog_discovery_infos", _slow_catalog):
                return await disc.fetch_model_lists((entry.provider_id,))
        finally:
            done.set()
            await hb

    fetched = asyncio.run(_run())
    assert seen_threads and all(tid != loop_thread_id for tid in seen_threads)
    assert ticks >= 2
    assert fetched.outcomes[0].listing == frozenset(
        {_info("m-1", ModelListingProvenance.MODELS_DEV)}
    )


def test_na4_hybrid_precomputes_catalog_rows_outside_cache_phase() -> None:
    reg = get_provider_registry()
    entry = reg.add(
        display_name="Hybrid Precompute",
        base_url="https://hybrid.example/v1",
        api_keys=["sk-hybrid-123"],
        models_dev_bucket="hybrid-bucket",
        discovery_mode="hybrid",
    )
    settings = Settings.model_validate({"MODEL_METADATA_LITELLM_ENABLED": "false"})
    cache = ProviderModelCache()
    live_row = _info("live-1", ModelListingProvenance.GATEWAY)
    cat_row = _info("cat-only", ModelListingProvenance.MODELS_DEV)

    class _FakeProvider:
        pass

    def _resolve(_pid: str) -> Any:
        return _FakeProvider()

    disc = discovery.ProviderModelDiscovery(settings, _resolve, cache)

    async def _run() -> None:
        with (
            patch.object(
                discovery,
                "list_model_infos_with_fallback",
                return_value=frozenset({live_row}),
            ),
            patch.object(
                discovery,
                "_catalog_discovery_infos",
                return_value=(cat_row,),
            ) as mock_cat,
        ):
            fetched = await disc.fetch_model_lists((entry.provider_id,))
            assert mock_cat.call_count == 1
            assert fetched.outcomes[0].catalog_rows == (cat_row,)

        # During cache_fetched_model_lists (which runs inside _replace_lock),
        # _catalog_discovery_infos MUST NOT be called again!
        with patch.object(
            discovery,
            "_catalog_discovery_infos",
            side_effect=AssertionError("must not run inside _replace_lock"),
        ):
            result = await disc.cache_fetched_model_lists(fetched)
        assert entry.provider_id in result.refreshed_provider_ids
        assert cache.cached_model_ids()[entry.provider_id] == frozenset(
            {"live-1", "cat-only"}
        )

    asyncio.run(_run())


def test_na4_r10_rechecks_accept_provider_after_offloop_catalog_build() -> None:
    settings = Settings.model_validate({"MODEL_METADATA_LITELLM_ENABLED": "false"})
    cache = ProviderModelCache()
    disc = discovery.ProviderModelDiscovery(
        settings,
        lambda _pid: (_ for _ in ()).throw(RuntimeError("unused")),
        cache,
    )
    live_row = _info("live-1", ModelListingProvenance.GATEWAY)
    cat_row = _info("cat-2", ModelListingProvenance.MODELS_DEV)
    fetched = discovery.FetchedModelLists(
        outcomes=(
            discovery.ProviderSweepOutcome(
                provider_id="custom_race",
                listing=frozenset({live_row}),
                supplement_from_catalog=True,
                catalog_rows=None,
            ),
        ),
        previous_ids={},
    )
    accept_calls = 0

    def _accept(_pid: str) -> bool:
        nonlocal accept_calls
        accept_calls += 1
        # Allowed before to_thread, superseded while worker runs!
        return accept_calls == 1

    async def _run() -> discovery.ProviderModelRefreshResult:
        with patch.object(
            discovery,
            "_catalog_discovery_infos",
            return_value=(cat_row,),
        ):
            return await disc.cache_fetched_model_lists(
                fetched, accept_provider=_accept
            )

    result = asyncio.run(_run())
    assert accept_calls == 2
    assert result.refreshed_provider_ids == ()
    assert not cache.has_provider("custom_race")


def test_na4_empty_offline_modes_log_diagnostic_reason(tmp_path: Path) -> None:
    reg = get_provider_registry()
    md_entry = reg.add(
        display_name="Empty MD",
        base_url="https://empty-md.example/v1",
        api_keys=["sk-empty-md"],
        discovery_mode="models_dev",
    )
    ll_entry = reg.add(
        display_name="Empty LL",
        base_url="https://empty-ll.example/v1",
        api_keys=["sk-empty-ll"],
        discovery_mode="litellm",
    )
    settings = Settings.model_validate({"MODEL_METADATA_LITELLM_ENABLED": "false"})
    disc = discovery.ProviderModelDiscovery(
        settings,
        lambda _pid: (_ for _ in ()).throw(RuntimeError("unused")),
        ProviderModelCache(),
    )
    warnings: list[str] = []

    with (
        patch.object(
            models_dev, "models_dev_cache_path", return_value=tmp_path / "missing.json"
        ),
        patch.object(
            litellm_prices,
            "litellm_cache_path",
            return_value=tmp_path / "missing-ll.json",
        ),
        patch.object(
            discovery.logger,
            "warning",
            side_effect=lambda msg, *args: warnings.append(msg.format(*args)),
        ),
    ):
        fetched = asyncio.run(
            disc.fetch_model_lists((md_entry.provider_id, ll_entry.provider_id))
        )

    assert len(fetched.outcomes) == 2
    md_out, ll_out = fetched.outcomes
    assert md_out.skipped is True
    assert md_out.skip_reason is not None and "models-dev.json" in md_out.skip_reason
    assert ll_out.skipped is True
    assert (
        ll_out.skip_reason is not None
        and "MODEL_METADATA_LITELLM_ENABLED" in ll_out.skip_reason
    )
    assert len(warnings) == 2
    assert any("models_dev" in w for w in warnings)
    assert any("litellm" in w for w in warnings)
