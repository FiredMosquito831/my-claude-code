"""Provider model-list discovery and background refresh."""

import asyncio
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import httpx
from loguru import logger

from my_claude_code.application.model_metadata import (
    ProviderDiscoveryFailure,
    ProviderModelInfo,
    ProviderModelRefreshResult,
)
from my_claude_code.config.constants import DEFAULT_DISCOVERY_MODE
from my_claude_code.config.model_refs import configured_chat_model_refs
from my_claude_code.config.provider_catalog import ProviderDescriptor
from my_claude_code.config.provider_registry import get_provider_registry
from my_claude_code.config.settings import Settings
from my_claude_code.core.diagnostics import redact_sensitive_error_text
from my_claude_code.core.failures import find_execution_failure
from my_claude_code.core.rate_limit import retry_after_seconds as parse_retry_after
from my_claude_code.providers.base import BaseProvider
from my_claude_code.providers.recovery import (
    learned_fact_store,
    upstream_status_code,
)

from . import litellm_prices, models_dev
from .config import provider_credential
from .direct_leg import AttributedLeg, DirectFallbackLeg
from .model_cache import ProviderModelCache
from .offload import resolve_provider_off_loop
from .opencode_credentials import (
    OpenCodeCredentialSplitProvider,
    credential_or_public,
)
from .proxy_rotating import ProxyRotatingProvider
from .rotating import RotatingProvider
from .validation import provider_query_failure_reason

ProviderResolver = Callable[[str], BaseProvider]
ModelInfoCache = Callable[[str, Iterable[ProviderModelInfo]], None]


#: A sweep that comes back with a fraction of what the cache already holds is
#: far more likely to be one bad upstream response than a gateway that retired
#: most of its catalogue in an hour, and adopting it would mark hundreds of
#: learned facts stale for nothing. LiteLLM refuses a fetched map below half
#: the bundled count for the same reason; CLIProxyAPI provider-diffs before
#: hot-swapping. Below :data:`SHRINK_GUARD_MINIMUM_MODELS` the ratio is noise,
#: so the guard does not apply at all.
SHRINK_GUARD_MINIMUM_MODELS = 8
SHRINK_GUARD_RATIO = 0.5
_MAX_DISCOVERY_CREDENTIAL_SLOTS = 8
_MAX_DISCOVERY_PROXY_LEGS = 5
_NON_FALLBACK_STATUSES = frozenset({400, 404, 405, 410, 422})


def live_connected_provider_ids() -> tuple[str, ...]:
    """Return OAuth provider ids that currently have usable stored credentials."""

    from my_claude_code.providers.anthropic_oauth.credentials import (
        load_claude_code_tokens,
    )

    from .factory import oauth_account_ids

    return tuple(
        provider_id
        for provider_id in ("anthropic_oauth", "chatgpt_oauth", "antigravity_oauth")
        if oauth_account_ids(provider_id)
        or (provider_id == "anthropic_oauth" and load_claude_code_tokens() is not None)
    )


def _should_try_fallback_candidate(exc: BaseException) -> bool:
    status = upstream_status_code(exc) if isinstance(exc, Exception) else None
    return status is None or status not in _NON_FALLBACK_STATUSES


async def _list_across_candidates(
    candidates: Sequence[BaseProvider],
) -> frozenset[ProviderModelInfo]:
    first_exc: Exception | None = None
    for index, candidate in enumerate(candidates):
        try:
            return await list_model_infos_with_fallback(candidate)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if first_exc is None:
                first_exc = exc
            if index + 1 >= len(candidates) or not _should_try_fallback_candidate(exc):
                raise first_exc from None
    assert first_exc is not None
    raise first_exc


async def list_model_infos_with_fallback(
    provider: BaseProvider,
) -> frozenset[ProviderModelInfo]:
    """Query ``list_model_infos`` across fallback keys and proxy legs.

    Lives outside frozen ``RotatingProvider`` and ``ProxyRotatingProvider`` so
    discovery survives a bad slot #0 or dead proxy leg #0 without touching
    request-path rotation or ``RotationEngine`` / ``ProxyRotationState``
    health ledgers.
    """

    if isinstance(provider, RotatingProvider):
        candidates = provider._providers[:_MAX_DISCOVERY_CREDENTIAL_SLOTS]
        if not candidates:
            return await provider.list_model_infos()
        return await _list_across_candidates(candidates)
    if isinstance(provider, ProxyRotatingProvider):
        # Respect the pool's selectable order without mutating state, and never
        # bypass proxy masking onto ``_direct_index`` during discovery listings.
        selectable = tuple(provider._state.selectable_indexes(""))
        indexes: list[int] = [
            idx for idx in selectable if 0 <= idx < len(provider._labels)
        ][:_MAX_DISCOVERY_PROXY_LEGS]
        if not indexes:
            indexes = list(range(min(len(provider._labels), _MAX_DISCOVERY_PROXY_LEGS)))
        if not indexes:
            return await provider.list_model_infos()
        candidates = [provider._pool.get(idx) for idx in indexes]
        return await _list_across_candidates(candidates)
    if isinstance(provider, OpenCodeCredentialSplitProvider):
        return await provider._listing(list_model_infos_with_fallback)
    if isinstance(provider, (AttributedLeg, DirectFallbackLeg)):
        return await provider.list_model_infos()
    return await provider.list_model_infos()


class CatalogueShrankError(RuntimeError):
    """A sweep returned so few models that it is treated as a failed sweep."""


async def cache_enriched_model_infos(
    provider_id: str,
    model_infos: Iterable[ProviderModelInfo],
    cache: ModelInfoCache,
    *,
    previous_ids: frozenset[str] | None = None,
    quiet: bool = False,
) -> tuple[ProviderModelInfo, ...]:
    """Enrich one provider's model list from models.dev, then cache it.

    Every provider is enriched from models.dev, not just the few that report
    nothing themselves. Enrichment only fills fields the provider left null, so
    a gateway that publishes its own modality metadata keeps it -- and the ~30
    providers that publish none stop being a blind spot. Without this, "this
    model cannot read images" was unanswerable for most of the catalog, and
    vision routing silently never fired.

    This is the single cache-and-publish seam. The admin "Refresh models"
    button used to cache raw infos while background discovery cached enriched
    ones, so the catalogue's contents depended on which one filled it. It is
    therefore also the one place that can say what *changed*: pass
    ``previous_ids`` and a provider whose set actually moved gets one INFO
    line, while a provider whose set is identical gets nothing at all --
    57 unchanged lines an hour is noise, which is why ``quiet`` demotes the
    per-provider cache line to DEBUG for timer-driven sweeps.
    """
    enrichment = await models_dev.enrich_provider_model_infos(
        model_infos, provider_id=provider_id
    )
    enriched = enrichment.infos
    current_ids = frozenset(info.model_id for info in enriched)
    if previous_ids is not None:
        _guard_against_a_collapsed_catalogue(provider_id, previous_ids, current_ids)
    cache(provider_id, enriched)
    if previous_ids is not None:
        _report_catalogue_change(provider_id, previous_ids, current_ids)
    logger.log(
        "DEBUG" if quiet else "INFO",
        "Provider model discovery cached: provider={} models={}",
        provider_id,
        len(enriched),
    )
    if enrichment.refresh is not None:
        _reenrich_when_the_first_fetch_lands(
            enrichment.refresh, provider_id, enriched, cache
        )
    return tuple(enriched)


def _reenrich_when_the_first_fetch_lands(
    refresh: asyncio.Task[bool],
    provider_id: str,
    infos: tuple[ProviderModelInfo, ...],
    cache: ModelInfoCache,
) -> None:
    """One more enrichment pass for a catalogue built before models.dev existed (8.18.0, F4).

    The first sweep of a fresh install runs with no models.dev cache, so every
    generic provider's records are cached with the fields that cache would have
    filled left ``None`` -- and the next sweep is an hour away. The Models page
    reads the ladder live and recovers the moment the fetch lands, so for that
    hour the page and every generated agent catalogue disagree about the same
    models. This closes it: when the fetch this pass scheduled completes, the
    same catalogue is enriched once more and cached again.

    Once, and only on the first-run branch: a warm install's cache is present,
    so ``enrichment.refresh`` is ``None`` and this is never called. The ids
    cannot change here (the same records, more fields filled), so no shrink
    guard and no catalogue-change line apply.
    """

    async def pass_once() -> None:
        try:
            refreshed = await refresh
        except Exception:
            return
        if not refreshed:
            return
        cache_path = models_dev.models_dev_cache_path()
        payload = models_dev.read_models_dev_cache(cache_path)
        if payload is None:
            return
        cache(
            provider_id,
            models_dev.enrich_model_infos(infos, payload.index, provider_id),
        )
        logger.info(
            "Provider model discovery re-enriched after the first models.dev"
            " fetch: provider={} models={}",
            provider_id,
            len(infos),
        )

    task = asyncio.get_running_loop().create_task(pass_once())
    task.add_done_callback(_swallow_background_outcome)


def _swallow_background_outcome(task: asyncio.Task[None]) -> None:
    """Retrieve a background task's exception so it is never logged as unretrieved."""

    if task.cancelled():
        return
    task.exception()


def _guard_against_a_collapsed_catalogue(
    provider_id: str, previous_ids: frozenset[str], current_ids: frozenset[str]
) -> None:
    if len(previous_ids) < SHRINK_GUARD_MINIMUM_MODELS:
        return
    if len(current_ids) >= len(previous_ids) * SHRINK_GUARD_RATIO:
        return
    raise CatalogueShrankError(
        f"{provider_id} returned {len(current_ids)} models against "
        f"{len(previous_ids)} cached; treating the sweep as failed rather "
        f"than deleting {len(previous_ids) - len(current_ids)} models"
    )


def _report_catalogue_change(
    provider_id: str, previous_ids: frozenset[str], current_ids: frozenset[str]
) -> None:
    """Say what moved, and retire the facts of a model that is gone."""

    added = current_ids - previous_ids
    removed = previous_ids - current_ids
    if not added and not removed:
        return
    logger.info(
        "catalogue changed: +{} -{} for {} (now {} models)",
        len(added),
        len(removed),
        provider_id,
        len(current_ids),
    )
    # A model that left took its deployment with it, so a cap or a refusal
    # measured against it is no longer evidence about anything. Retired, never
    # deleted: the row stays visible, and a model that comes back has to earn
    # its facts again -- a deployment that reappeared is not proven to be the
    # same deployment.
    store = learned_fact_store()
    for model_id in removed:
        store.retire_model(provider_id, model_id)


def _discovery_retry_after(exc: BaseException) -> float | None:
    if not isinstance(exc, Exception):
        return None
    failure = find_execution_failure(exc)
    if failure is not None and failure.retry_after_seconds is not None:
        return failure.retry_after_seconds
    if isinstance(exc, httpx.HTTPStatusError):
        return parse_retry_after(exc.response.headers)
    cause = exc.__cause__ or exc.__context__
    if isinstance(cause, httpx.HTTPStatusError):
        return parse_retry_after(cause.response.headers)
    return None


def discovery_failure(
    provider_id: str, exc: BaseException, settings: Settings
) -> ProviderDiscoveryFailure:
    """Describe one discovery failure for both the log and the API response."""
    status = upstream_status_code(exc) if isinstance(exc, Exception) else None
    return ProviderDiscoveryFailure(
        provider_id=provider_id,
        error_type=type(exc).__name__,
        message=redact_sensitive_error_text(
            provider_query_failure_reason(exc, settings)
        ),
        status_code=status,
        retry_after_seconds=_discovery_retry_after(exc),
    )


def referenced_provider_ids(settings: Settings) -> frozenset[str]:
    """Return provider ids referenced by configured chat model refs."""
    return frozenset(ref.provider_id for ref in configured_chat_model_refs(settings))


def model_cache_provider_ids_for_settings(
    settings: Settings,
    connected_provider_ids: tuple[str, ...] = (),
) -> tuple[str, ...]:
    """Return providers whose model metadata is valid for these settings.

    "Has a credential" is asked through
    :func:`~.opencode_credentials.credential_or_public`, which is identity for
    every provider but one. Zen with no key used to answer "no credential" and
    was therefore swept for nothing and listed as nothing -- an empty
    catalogue on the Models page of exactly the install 7.34.0 gave free
    models to. It has had a credential since that release: the anonymous
    ``public`` slot, which Zen's ``GET /models`` answers with the full
    catalogue (measured on ``/zen/v1``, the address before 7.92.3), and one
    that costs the operator's key nothing to spend.
    """
    descriptors = get_provider_registry().all_descriptors()
    available = {
        provider_id
        for provider_id, descriptor in descriptors.items()
        if descriptor.local
        or (
            descriptor.credential_env is not None
            and credential_or_public(
                provider_id,
                provider_credential(descriptor, settings).strip(),
                settings,
            )
        )
        or (descriptor.dynamic and descriptor.static_credential)
    } | set(connected_provider_ids)
    return tuple(provider_id for provider_id in descriptors if provider_id in available)


def model_list_provider_ids_for_settings(
    settings: Settings,
    connected_provider_ids: tuple[str, ...] = (),
) -> tuple[str, ...]:
    """Return providers worth discovering for this process configuration."""
    descriptors = get_provider_registry().all_descriptors()
    referenced_ids = referenced_provider_ids(settings)
    return tuple(
        provider_id
        for provider_id in model_cache_provider_ids_for_settings(
            settings, connected_provider_ids
        )
        if not descriptors[provider_id].local or provider_id in referenced_ids
    )


def list_available_catalog_providers(
    *,
    models_dev_path: Path | None = None,
    litellm_path: Path | None = None,
) -> dict[str, Any]:
    """Return read-only offline directory summaries over models.dev and LiteLLM.

    Powers keyless catalog browsing (Danube 032 parity, PR-D6). Zero outbound
    network calls; missing cache files yield empty lists.
    """

    md_providers = models_dev.list_models_dev_catalog_providers(path=models_dev_path)
    ll_providers = litellm_prices.list_litellm_catalog_providers(path=litellm_path)
    return {
        "models_dev": md_providers,
        "litellm": ll_providers,
        "counts": {
            "models_dev_providers": len(md_providers),
            "litellm_providers": len(ll_providers),
        },
    }


_CATALOG_DIR_CACHE_LOCK = threading.Lock()
_catalog_directory_cache: tuple[tuple[Any, ...], dict[str, Any]] | None = None


def reset_catalog_directory_cache() -> None:
    """Clear the cached offline catalog directory snapshot (tests/reloads)."""

    global _catalog_directory_cache
    with _CATALOG_DIR_CACHE_LOCK:
        _catalog_directory_cache = None


def _file_stat_key(path: Path) -> tuple[str, int | None, int | None]:
    resolved = str(path.resolve(strict=False))
    try:
        st = path.stat()
    except OSError:
        return (resolved, None, None)
    return (resolved, st.st_mtime_ns, st.st_size)


def _clone_catalog_entry(entry: dict[str, Any]) -> dict[str, Any]:
    cloned = dict(entry)
    for key, val in entry.items():
        if isinstance(val, list):
            cloned[key] = list(val)
    return cloned


def _clone_catalog_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    return {
        "models_dev": [_clone_catalog_entry(row) for row in snapshot["models_dev"]],
        "litellm": [_clone_catalog_entry(row) for row in snapshot["litellm"]],
        "counts": dict(snapshot["counts"]),
        "sources_available": dict(snapshot["sources_available"]),
    }


def catalog_directory_snapshot(
    *,
    models_dev_path: Path | None = None,
    litellm_path: Path | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    """Return offline directory summaries plus honest cache-availability flags.

    Uses the exact same local cache readers as ``list_available_catalog_providers``
    so callers never confuse a missing cache file with a valid empty catalog.
    Cached per ``(md_path, md_mtime_ns, md_size, ll_path, ll_mtime_ns, ll_size, today_iso)``
    and cloned on return so search/filter queries perform zero full-catalog rebuilds
    and callers can never mutate cached state. Zero outbound network calls.
    """

    global _catalog_directory_cache
    md_target = (
        models_dev_path
        if models_dev_path is not None
        else models_dev.models_dev_cache_path()
    )
    ll_target = (
        litellm_path
        if litellm_path is not None
        else litellm_prices.litellm_cache_path()
    )
    today_val = today if today is not None else date.today()
    cache_key = (
        *_file_stat_key(md_target),
        *_file_stat_key(ll_target),
        today_val.isoformat(),
    )
    with _CATALOG_DIR_CACHE_LOCK:
        if (
            _catalog_directory_cache is not None
            and _catalog_directory_cache[0] == cache_key
        ):
            return _clone_catalog_snapshot(_catalog_directory_cache[1])

    md_available = models_dev.read_models_dev_cache(md_target) is not None
    ll_available = litellm_prices._stored_map(ll_target) is not None
    md_providers = models_dev.list_models_dev_catalog_providers(path=md_target)
    ll_providers = litellm_prices.list_litellm_catalog_providers(
        path=ll_target, today=today_val
    )
    snapshot: dict[str, Any] = {
        "models_dev": md_providers,
        "litellm": ll_providers,
        "counts": {
            "models_dev_providers": len(md_providers),
            "litellm_providers": len(ll_providers),
        },
        "sources_available": {
            "models_dev": md_available,
            "litellm": ll_available,
        },
    }
    with _CATALOG_DIR_CACHE_LOCK:
        _catalog_directory_cache = (cache_key, _clone_catalog_snapshot(snapshot))
    return snapshot


def merge_catalog_supplement(
    live_infos: Iterable[ProviderModelInfo],
    catalog_infos: Iterable[ProviderModelInfo],
) -> tuple[ProviderModelInfo, ...]:
    """Append missing catalog-only model infos without overwriting live S1 rows.

    Preserves every live row verbatim and deduplicates strictly by ``model_id``.
    """

    merged: list[ProviderModelInfo] = list(live_infos)
    seen_ids = {info.model_id for info in merged}
    for info in catalog_infos:
        if info.model_id in seen_ids:
            continue
        seen_ids.add(info.model_id)
        merged.append(info)
    return tuple(merged)


def _catalog_discovery_infos(
    provider_id: str,
    descriptor: ProviderDescriptor | None,
    *,
    settings: Settings,
    sources: tuple[str, ...] = ("models_dev", "litellm"),
    include_deprecated: bool = False,
) -> tuple[ProviderModelInfo, ...]:
    """Gather offline S4 catalog discovery rows in reliability order (models.dev -> litellm)."""

    bucket_override = descriptor.models_dev_bucket if descriptor is not None else None
    litellm_override = descriptor.litellm_provider if descriptor is not None else None
    collected: list[ProviderModelInfo] = []
    seen_ids: set[str] = set()
    for source in sources:
        if source == "models_dev":
            rows = models_dev.models_dev_discovery_infos(
                provider_id,
                bucket_override=bucket_override,
                include_deprecated=include_deprecated,
            )
        elif source == "litellm":
            rows = litellm_prices.litellm_discovery_infos(
                provider_id,
                provider_override=litellm_override,
                include_deprecated=include_deprecated,
                settings=settings,
            )
        else:
            rows = ()
        for row in rows:
            if row.model_id in seen_ids:
                continue
            seen_ids.add(row.model_id)
            collected.append(row)
    return tuple(collected)


def _provider_discovery_mode(descriptor: ProviderDescriptor | None) -> str:
    if descriptor is None:
        return DEFAULT_DISCOVERY_MODE
    mode = getattr(descriptor, "discovery_mode", None)
    if isinstance(mode, str) and mode:
        return mode
    return DEFAULT_DISCOVERY_MODE


def _empty_catalog_reason(
    provider_id: str,
    descriptor: ProviderDescriptor | None,
    *,
    mode: str,
    settings: Settings,
) -> str:
    """Return a concise diagnostic explaining why offline catalog discovery was empty."""

    if mode == "litellm":
        if not litellm_prices.litellm_metadata_enabled(settings):
            return "MODEL_METADATA_LITELLM_ENABLED is false"
        if not litellm_prices.litellm_cache_path().is_file():
            return "litellm-prices.json cache file is missing"
        if descriptor is None or not descriptor.litellm_provider:
            return f"no LiteLLM entries matched provider {provider_id!r} (litellm_provider unset)"
        return (
            f"no non-deprecated LiteLLM entries matched provider {provider_id!r} "
            f"(litellm_provider={descriptor.litellm_provider!r})"
        )
    if not models_dev.models_dev_cache_path().is_file():
        return "models-dev.json cache file is missing"
    if descriptor is None or not descriptor.models_dev_bucket:
        return (
            f"no models.dev bucket matched provider {provider_id!r} "
            "(models_dev_bucket unset)"
        )
    return (
        f"no non-deprecated models.dev entries matched provider {provider_id!r} "
        f"(models_dev_bucket={descriptor.models_dev_bucket!r})"
    )


@dataclass(frozen=True, slots=True)
class ProviderSweepOutcome:
    """One provider's place in a sweep: its listing, or why it has none."""

    provider_id: str
    listing: frozenset[ProviderModelInfo] | None = None
    failure: ProviderDiscoveryFailure | None = None
    skipped: bool = False
    supplement_from_catalog: bool = False
    skip_reason: str | None = None
    catalog_rows: tuple[ProviderModelInfo, ...] | None = None


@dataclass(frozen=True, slots=True)
class FetchedModelLists:
    """One sweep's network results, before any cache write or publication.

    F-ST-7a: the periodic discovery tick runs the fetch outside the manager's
    replacement lock and caches/publishes this only if its generation is still
    the current one, so an admin replace never waits behind the network and a
    result that raced a replacement is discarded instead of published.
    """

    outcomes: tuple[ProviderSweepOutcome, ...]
    previous_ids: dict[str, frozenset[str]]


class ProviderModelDiscovery:
    """Refresh provider model-list metadata for one provider runtime."""

    def __init__(
        self,
        settings: Settings,
        provider_resolver: ProviderResolver,
        model_cache: ProviderModelCache,
        connected_provider_ids: tuple[str, ...] = (),
        *,
        quiet: bool = False,
    ) -> None:
        self._settings = settings
        self._provider_resolver = provider_resolver
        self._model_cache = model_cache
        self._connected_provider_ids = connected_provider_ids
        # A timer-driven sweep says nothing per provider unless the set moved.
        self._quiet = quiet

    async def warm_referenced_model_cache(
        self, *, accept_provider: Callable[[str], bool] | None = None
    ) -> ProviderModelRefreshResult:
        """Synchronously cache model metadata for routed providers."""
        return await self._refresh_model_infos(
            tuple(referenced_provider_ids(self._settings)),
            accept_provider=accept_provider,
        )

    def sweep_provider_ids(
        self,
        *,
        only_missing: bool = False,
        skip_provider_ids: frozenset[str] = frozenset(),
    ) -> tuple[str, ...]:
        """The providers one sweep queries for this settings snapshot.

        Pure selection -- no network, no cache write -- so the periodic tick
        can compute its selection before it starts fetching (F-ST-7a).
        ``skip_provider_ids`` is the periodic sweep's back-off list: a
        provider that answered 401 or 403 is left alone for a few ticks
        instead of being asked again on the hour.
        """

        provider_ids = model_list_provider_ids_for_settings(
            self._settings, self._connected_provider_ids
        )
        if skip_provider_ids:
            provider_ids = tuple(
                provider_id
                for provider_id in provider_ids
                if provider_id not in skip_provider_ids
            )
        if only_missing:
            provider_ids = tuple(
                provider_id
                for provider_id in provider_ids
                if not self._model_cache.has_provider(provider_id)
            )
        return provider_ids

    async def refresh_model_list_cache(
        self,
        *,
        only_missing: bool = False,
        skip_provider_ids: frozenset[str] = frozenset(),
        accept_provider: Callable[[str], bool] | None = None,
    ) -> ProviderModelRefreshResult:
        """Best-effort refresh of model lists for usable providers."""

        return await self._refresh_model_infos(
            self.sweep_provider_ids(
                only_missing=only_missing, skip_provider_ids=skip_provider_ids
            ),
            accept_provider=accept_provider,
        )

    async def refresh_provider(
        self,
        provider_id: str,
        *,
        accept_provider: Callable[[str], bool] | None = None,
    ) -> ProviderModelRefreshResult:
        """Refresh exactly one dynamically changed provider."""

        return await self._refresh_model_infos(
            (provider_id,), accept_provider=accept_provider
        )

    async def fetch_model_lists(
        self, provider_ids: tuple[str, ...]
    ) -> FetchedModelLists:
        """Resolve every provider and query its model list -- nothing cached.

        F-ST-7a: the network half of a sweep, separable from
        :meth:`cache_fetched_model_lists` so the periodic tick runs it outside
        the manager's replacement lock. Outcomes are kept in the sweep's own
        order (resolution failures first -- they never reached a task -- then
        one entry per task result in selection order) so the result built by
        the cache half is identical to the single-pass sweep's.
        """

        outcomes: list[ProviderSweepOutcome] = []
        tasks: dict[str, asyncio.Task[frozenset[ProviderModelInfo]]] = {}
        descriptors = get_provider_registry().all_descriptors()
        supplement_enabled = bool(
            getattr(self._settings, "model_discovery_catalog_supplement", False)
        )
        modes: dict[str, str] = {}
        # Read before anything is fetched: the diff below is against what the
        # catalogue held when this sweep started, not against itself.
        previous_ids = self._model_cache.cached_model_ids()
        for provider_id in provider_ids:
            descriptor = descriptors.get(provider_id)
            mode = _provider_discovery_mode(descriptor)
            modes[provider_id] = mode
            if mode == "manual_only":
                outcomes.append(
                    ProviderSweepOutcome(provider_id=provider_id, skipped=True)
                )
                continue
            if mode in {"models_dev", "litellm"}:
                catalog_rows = await asyncio.to_thread(
                    _catalog_discovery_infos,
                    provider_id,
                    descriptor,
                    settings=self._settings,
                    sources=(mode,),
                )
                if catalog_rows:
                    outcomes.append(
                        ProviderSweepOutcome(
                            provider_id=provider_id,
                            listing=frozenset(catalog_rows),
                        )
                    )
                else:
                    reason = _empty_catalog_reason(
                        provider_id,
                        descriptor,
                        mode=mode,
                        settings=self._settings,
                    )
                    logger.warning(
                        "CATALOG DISCOVERY EMPTY: provider={} mode={} reason={}",
                        provider_id,
                        mode,
                        reason,
                    )
                    outcomes.append(
                        ProviderSweepOutcome(
                            provider_id=provider_id,
                            skipped=True,
                            skip_reason=reason,
                        )
                    )
                continue
            # Resolving a provider builds an SSL context and an HTTP client --
            # tens of milliseconds each, seconds for the first one while the
            # OpenAI SDK is cold. Since F-START-1b that construction runs in a
            # worker thread, so the event loop is never held by it: /v1/messages
            # keeps answering and a cancel lands at once (a cancelled await
            # waits for the worker to land before the generation lease is
            # released; see ``offload.resolve_provider_off_loop``).
            await asyncio.sleep(0)
            try:
                provider = await resolve_provider_off_loop(
                    self._provider_resolver, provider_id
                )
            except Exception as exc:
                failure = self._record_discovery_failure(provider_id, exc)
                if mode == "hybrid" or supplement_enabled:
                    catalog_rows = await asyncio.to_thread(
                        _catalog_discovery_infos,
                        provider_id,
                        descriptor,
                        settings=self._settings,
                    )
                    if catalog_rows:
                        outcomes.append(
                            ProviderSweepOutcome(
                                provider_id=provider_id,
                                listing=frozenset(catalog_rows),
                            )
                        )
                        continue
                outcomes.append(
                    ProviderSweepOutcome(provider_id=provider_id, failure=failure)
                )
                continue
            tasks[provider_id] = asyncio.create_task(
                list_model_infos_with_fallback(provider)
            )

        if tasks:
            results = await asyncio.gather(*tasks.values(), return_exceptions=True)
            for (provider_id, _task), result in zip(
                tasks.items(), results, strict=True
            ):
                descriptor = descriptors.get(provider_id)
                mode = modes.get(provider_id, DEFAULT_DISCOVERY_MODE)
                should_supplement = mode == "hybrid" or supplement_enabled
                if isinstance(result, BaseException):
                    if isinstance(result, asyncio.CancelledError):
                        raise result
                    failure = self._record_discovery_failure(provider_id, result)
                    if mode == "hybrid" or (
                        supplement_enabled and failure.status_code in {404, 405}
                    ):
                        catalog_rows = await asyncio.to_thread(
                            _catalog_discovery_infos,
                            provider_id,
                            descriptor,
                            settings=self._settings,
                        )
                        if catalog_rows:
                            outcomes.append(
                                ProviderSweepOutcome(
                                    provider_id=provider_id,
                                    listing=frozenset(catalog_rows),
                                )
                            )
                            continue
                    outcomes.append(
                        ProviderSweepOutcome(
                            provider_id=provider_id,
                            failure=failure,
                        )
                    )
                    continue
                precomputed_catalog: tuple[ProviderModelInfo, ...] | None = None
                if should_supplement:
                    precomputed_catalog = await asyncio.to_thread(
                        _catalog_discovery_infos,
                        provider_id,
                        descriptor,
                        settings=self._settings,
                    )
                outcomes.append(
                    ProviderSweepOutcome(
                        provider_id=provider_id,
                        listing=result,
                        supplement_from_catalog=should_supplement,
                        catalog_rows=precomputed_catalog,
                    )
                )
        return FetchedModelLists(
            outcomes=tuple(outcomes), previous_ids=dict(previous_ids)
        )

    async def cache_fetched_model_lists(
        self,
        fetched: FetchedModelLists,
        *,
        accept_provider: Callable[[str], bool] | None = None,
    ) -> ProviderModelRefreshResult:
        """Enrich and cache what :meth:`fetch_model_lists` fetched.

        ``accept_provider`` is the owner's freshness check (R10): asked for a
        provider immediately before its outcome is cached or its failure
        recorded, and asked again after the per-provider yield right before
        the synchronous cache write, so a result a later-started refresh has
        already superseded is skipped -- never cached, recorded, or reported
        as refreshed or failed.
        """

        refreshed_provider_ids: list[str] = []
        failed_provider_ids: list[str] = []
        failures: list[ProviderDiscoveryFailure] = []
        descriptors = get_provider_registry().all_descriptors()
        for outcome in fetched.outcomes:
            provider_id = outcome.provider_id
            if outcome.skipped:
                continue
            if outcome.failure is not None or outcome.listing is None:
                if accept_provider is not None and not accept_provider(provider_id):
                    continue
                if outcome.failure is not None:
                    failures.append(outcome.failure)
                failed_provider_ids.append(provider_id)
                continue
            previous_ids = fetched.previous_ids.get(provider_id)
            # One yield per provider: enriching and caching a catalogue is
            # synchronous work, and a sweep of two dozen providers must hand
            # the loop back between them rather than publish all of them in
            # one uninterruptible block.
            await asyncio.sleep(0)
            if accept_provider is not None and not accept_provider(provider_id):
                continue
            listing: Iterable[ProviderModelInfo] = outcome.listing
            if outcome.supplement_from_catalog:
                if outcome.catalog_rows is not None:
                    catalog_rows = outcome.catalog_rows
                else:
                    catalog_rows = await asyncio.to_thread(
                        _catalog_discovery_infos,
                        provider_id,
                        descriptors.get(provider_id),
                        settings=self._settings,
                    )
                    if accept_provider is not None and not accept_provider(provider_id):
                        continue
                if catalog_rows:
                    listing = merge_catalog_supplement(outcome.listing, catalog_rows)
            try:
                await cache_enriched_model_infos(
                    provider_id,
                    listing,
                    self._model_cache.cache_model_infos,
                    previous_ids=previous_ids,
                    quiet=self._quiet,
                )
            except CatalogueShrankError as exc:
                failures.append(self._record_discovery_failure(provider_id, exc))
                failed_provider_ids.append(provider_id)
                continue
            refreshed_provider_ids.append(provider_id)

        return ProviderModelRefreshResult(
            refreshed_provider_ids=tuple(refreshed_provider_ids),
            failed_provider_ids=tuple(failed_provider_ids),
            failures=tuple(failures),
        )

    async def _refresh_model_infos(
        self,
        provider_ids: tuple[str, ...],
        *,
        accept_provider: Callable[[str], bool] | None = None,
    ) -> ProviderModelRefreshResult:
        return await self.cache_fetched_model_lists(
            await self.fetch_model_lists(provider_ids),
            accept_provider=accept_provider,
        )

    def _record_discovery_failure(
        self, provider_id: str, exc: BaseException
    ) -> ProviderDiscoveryFailure:
        failure = discovery_failure(provider_id, exc, self._settings)
        logger.warning(
            "Provider model discovery skipped: provider={} reason={}",
            provider_id,
            failure.message,
        )
        return failure
