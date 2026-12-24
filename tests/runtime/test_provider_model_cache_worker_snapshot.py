"""R14: the catalogue-store worker gets the loop's snapshot, not a live read.

`_store_catalogue` runs on a to_thread worker and used to call
`self._model_cache.cached_model_infos_by_provider()` there while the event loop
could insert into the same dict. The snapshot is now taken on the loop and
passed in, so an insert after the snapshot cannot change or break the store.
"""

from typing import Any, cast

import pytest

from my_claude_code.application.model_metadata import (
    ProviderModelInfo,
    ProviderModelRefreshResult,
)
from my_claude_code.config.settings import Settings
from my_claude_code.providers.runtime.discovery import (
    FetchedModelLists,
    ProviderModelDiscovery,
)
from my_claude_code.providers.runtime.model_cache import ProviderModelCache
from my_claude_code.runtime.catalogue_store import (
    catalogue_scope_key,
    read_stored_catalogue,
)
from my_claude_code.runtime.provider_manager import ProviderRuntimeManager


class _Discovery:
    async def cache_fetched_model_lists(
        self, fetched: FetchedModelLists
    ) -> ProviderModelRefreshResult:
        return ProviderModelRefreshResult(refreshed_provider_ids=("nvidia_nim",))


@pytest.mark.asyncio
async def test_the_store_worker_writes_the_snapshot_taken_on_the_loop(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    manager = ProviderRuntimeManager(Settings.model_validate({}))
    cache = ProviderModelCache(("nvidia_nim",))
    cache.cache_model_infos("nvidia_nim", (ProviderModelInfo("snapshot-model"),))
    manager._model_cache = cache

    for method in (
        "schedule_openrouter_live_refresh",
        "schedule_litellm_refresh",
        "schedule_market_snapshot_refresh",
    ):
        monkeypatch.setattr(manager, method, lambda *args, **kwargs: None)

    original = manager._store_catalogue
    seen: list[tuple[Any, ...]] = []

    def store_after_loop_moved_on(*args: Any, **kwargs: Any) -> None:
        seen.append(args)
        # The loop inserted a newer catalogue after the snapshot was taken
        # (this runs on the worker, before the store reads its arguments).
        cache.cache_model_infos("nvidia_nim", (ProviderModelInfo("changed-later"),))
        return original(*args, **kwargs)

    monkeypatch.setattr(manager, "_store_catalogue", store_after_loop_moved_on)
    try:
        await manager._publish_fetched_generation(
            manager._current,
            cast(ProviderModelDiscovery, _Discovery()),
            FetchedModelLists(outcomes=(), previous_ids={}),
        )
    finally:
        await manager.close()

    assert len(seen) == 1
    # computed_at + the explicit catalogues snapshot + its scope key
    assert len(seen[0]) == 3
    stored = read_stored_catalogue(catalogue_scope_key(cache.cached_scope()))
    assert stored is not None
    catalogues, _written_at = stored
    assert [info.model_id for info in catalogues["nvidia_nim"]] == ["snapshot-model"]
