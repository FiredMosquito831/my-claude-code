"""Single-owner provider generations and application model catalog."""

import asyncio
import contextlib
import json
import threading
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from loguru import logger

from my_claude_code.application.errors import ApplicationUnavailableError
from my_claude_code.application.litellm_model_map import LiteLLMCatalogue
from my_claude_code.application.model_kinds import (
    provider_first_modalities,
    provider_kind_words,
)
from my_claude_code.application.model_knowledge import (
    ROW_SOURCE_LITELLM,
    ROW_SOURCE_OPENROUTER_LIVE,
    ROW_SOURCE_PROVIDER,
    PublishedRow,
)
from my_claude_code.application.model_metadata import (
    DeclaredModalities,
    ModelReasoningCapability,
    ProviderModelDeclaration,
    ProviderModelInfo,
    ProviderModelRefreshResult,
)
from my_claude_code.application.openrouter_live import LiveCatalogue
from my_claude_code.application.ports import (
    CatalogueSnapshotInputs,
    RequestRuntimePort,
)
from my_claude_code.config.credentials import parse_credential_keys
from my_claude_code.config.marketplaces import (
    PROVIDER_MARKETPLACE,
    MarketplaceDialect,
    marketplace_for_provider,
)
from my_claude_code.config.model_overrides import (
    ModelParameterOverrides,
    current_model_overrides,
    model_ref_for,
)
from my_claude_code.config.provider_catalog import (
    PROVIDER_CATALOG,
    configured_credential_values,
)
from my_claude_code.config.provider_registry import get_provider_registry
from my_claude_code.config.settings import Settings
from my_claude_code.core.loop_health import loop_health
from my_claude_code.core.model_ids import ResolutionTier
from my_claude_code.core.reasoning import ReasoningDialect
from my_claude_code.core.stop_deadline import stop_deadline
from my_claude_code.core.trace import trace_event
from my_claude_code.core.wire_capture import (
    install_credential_digests,
    redact_wire_value,
)
from my_claude_code.providers.base import BaseProvider
from my_claude_code.providers.model_listing import set_declared_endpoints_snapshot
from my_claude_code.providers.runtime import ProviderRuntime
from my_claude_code.providers.runtime.discovery import (
    FetchedModelLists,
    ProviderModelDiscovery,
    model_cache_provider_ids_for_settings,
    model_list_provider_ids_for_settings,
)
from my_claude_code.providers.recovery.store import learned_fact_store
from my_claude_code.providers.runtime.litellm_prices import (
    litellm_cache_path,
    litellm_model_catalogue,
    litellm_model_entries,
    litellm_refresh_is_due,
    litellm_refresh_status,
    refresh_litellm_cache,
)
from my_claude_code.providers.runtime.marketplace_market import (
    refresh_market_snapshot,
)
from my_claude_code.providers.runtime.model_cache import ProviderModelCache
from my_claude_code.providers.runtime.models_dev import (
    declared_modalities_lookup,
    model_context_length_tiered,
    model_output_limit_tiered,
    model_prices_tiered,
    model_reasoning_capability_tiered,
    model_tool_call_tiered,
    model_vision_tiered,
    models_dev_cache_generation,
    models_dev_refresh_status,
    models_dev_type_lookup,
    probed_capability_from_effort_enum,
    register_on_refresh,
    resolve_model_reasoning_capability,
)
from my_claude_code.providers.runtime.openrouter_catalogue import (
    openrouter_live_cache_path,
    openrouter_live_catalogue,
    openrouter_live_is_due,
    openrouter_live_refresh_status,
    openrouter_live_rows,
    refresh_openrouter_live,
)
from my_claude_code.providers.runtime.validation import ConfiguredModelValidator
from my_claude_code.runtime.catalogue_store import (
    catalogue_scope_key,
    provider_rows_mark,
    provider_rows_source_digest,
    read_market_snapshot,
    read_stored_catalogue,
    read_stored_provider_rows,
    store_catalogue,
    store_market_snapshot,
    store_provider_rows,
)

ProviderRuntimeFactory = Callable[[Settings], ProviderRuntime]
ConnectedProviderIds = Callable[[], tuple[str, ...]]
CommitConfig = Callable[[], None]


class ModelCatalogPublisher(Protocol):
    """Synchronize an external view of the application model inventory."""

    def ensure_exists(self, runtime: RequestRuntimePort) -> None: ...

    def publish(self, runtime: RequestRuntimePort) -> None: ...

    #: The same two publications with the ladder walk sliced across the event
    #: loop. The synchronous pair stays for callers with no loop to protect
    #: (and for the recording doubles the tests build); the server always
    #: takes this pair.
    async def ensure_exists_async(self, runtime: RequestRuntimePort) -> None: ...

    async def publish_async(self, runtime: RequestRuntimePort) -> None: ...


@dataclass(slots=True)
class _CataloguePublicationRun:
    """One actual catalogue walk, and everyone waiting for it."""

    reason: str
    publication: Callable[[RequestRuntimePort], Awaitable[None]]
    waiters: list[asyncio.Future[None]] = field(default_factory=list)


class _CataloguePublicationQueue:
    """Single-flight plus a dirty flag for the model catalogue publication.

    The publication is the most repeated on-loop cost in the server (LOOP
    BLOCKERS L-03): a settings apply, a discovery sweep, a models.dev
    revalidation and a provider cache write all ask for one, and a single
    gesture -- one settings apply -- can fan out into four of them back to
    back. At 810 ms warm and 2 818 ms cold each, eleven triggers are 2.4-8.4 s
    of a held loop for one catalogue.

    So a request never walks on its own. The first one becomes the run in
    flight; anything that arrives while it walks marks the catalogue dirty and
    attaches to *one* follow-up run, which starts when the first finishes and
    sees every input that changed in the meantime. A burst of eleven triggers
    therefore costs at most two walks, and every caller still awaits a
    completed publication of the state as of its own request: a request that
    arrives mid-walk waits for the follow-up, never for the run that had
    already read its inputs.

    One gesture label per run. ``loop_health().working`` is entered around the
    whole walk -- not per slice, which would write one history entry per
    sixteen models and bury the dashboard -- so B0's named-gesture property
    survives the walk moving out of the trigger's call frame.

    Requests only exist while a loop does. A trigger with no running loop (the
    synchronous tests, a worker thread) drains the publication inline in the
    manager instead of queueing.
    """

    def __init__(self) -> None:
        self._current: _CataloguePublicationRun | None = None
        self._next: _CataloguePublicationRun | None = None
        self._task: asyncio.Task[None] | None = None
        self._closed = False

    def request(
        self,
        reason: str,
        publication: Callable[[RequestRuntimePort], Awaitable[None]],
        runtime: RequestRuntimePort,
    ) -> asyncio.Future[None]:
        """Ask for a publication; the future resolves when its state is written.

        The returned future belongs to the run that *includes* this request:
        the one in flight when there is none, otherwise the single follow-up
        that this and every other mid-walk request share.
        """

        loop = asyncio.get_running_loop()
        waiter: asyncio.Future[None] = loop.create_future()
        if self._closed:
            waiter.set_result(None)
            return waiter
        if self._current is None:
            run = _CataloguePublicationRun(reason, publication)
            run.waiters.append(waiter)
            self._current = run
            self._task = loop.create_task(self._drive(run, runtime))
            return waiter
        target = self._next
        if target is None:
            target = _CataloguePublicationRun(reason, publication)
            self._next = target
        target.waiters.append(waiter)
        return waiter

    async def _drive(
        self, run: _CataloguePublicationRun, runtime: RequestRuntimePort
    ) -> None:
        while True:
            try:
                with loop_health().working(run.reason):
                    await run.publication(runtime)
            except asyncio.CancelledError:
                # R20: the run's waiters are cancelled only now -- the
                # publication itself holds its worker flight until that write
                # settles before its cancellation reaches here. A queued
                # follow-up is promoted to its own drive rather than stranded,
                # and _current/_task are cleared so a later request() starts a
                # fresh publication instead of attaching to a dead run.
                self._settle(run, cancel=True)
                following = self._next
                self._next = None
                self._current = None
                self._task = None
                if following is not None:
                    try:
                        task = asyncio.get_running_loop().create_task(
                            self._drive(following, runtime)
                        )
                    except RuntimeError:  # pragma: no cover - loop shutting down
                        self._settle(following, cancel=True)
                    else:
                        self._current = following
                        self._task = task
                raise
            except Exception as exc:
                # What ``_run_model_catalog_publication`` has done for the
                # synchronous path since 8.21.0: one publication's failure is
                # one publication's failure, never the trigger's.
                logger.warning(
                    "Model catalog publication failed: exc_type={}",
                    type(exc).__name__,
                )
            self._settle(run)
            following = self._next
            if following is None:
                self._current = None
                self._task = None
                return
            self._current = following
            self._next = None
            run = following

    @staticmethod
    def _settle(run: _CataloguePublicationRun, *, cancel: bool = False) -> None:
        for waiter in run.waiters:
            if waiter.done():
                continue
            if cancel:
                waiter.cancel()
            else:
                waiter.set_result(None)
        run.waiters.clear()

    def _cancel_next(self) -> None:
        following = self._next
        self._next = None
        if following is not None:
            self._settle(following, cancel=True)

    async def settled(self) -> None:
        """Wait until no publication is in flight and none is scheduled."""

        while True:
            target = self._next or self._current
            if target is None:
                return
            waiter: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            target.waiters.append(waiter)
            await waiter

    async def close(self) -> None:
        """Drop the queued follow-up and let the run in flight finish."""

        self._closed = True
        self._cancel_next()
        task = self._task
        if task is None:
            return
        with contextlib.suppress(Exception):
            await task


def _running_loop() -> bool:
    """Whether this thread is inside a running event loop."""

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


@dataclass(slots=True, eq=False)
class _ProviderGeneration:
    generation_id: int
    settings: Settings
    runtime: ProviderRuntime
    active_leases: int = 0
    retired: bool = False
    closed: bool = False
    drained: asyncio.Event = field(default_factory=asyncio.Event)
    cleanup_task: asyncio.Task[bool] | None = None
    #: Provider objects this generation holds that another generation holds
    #: too, by provider id. Empty unless a scoped replace carried something
    #: (7.55.0); see :meth:`ProviderRuntimeManager._release_shared`.
    shared: dict[str, BaseProvider] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.drained.set()


class ProviderGenerationLease:
    """Idempotent lease retaining one provider generation."""

    def __init__(
        self,
        manager: ProviderRuntimeManager,
        generation: _ProviderGeneration,
    ) -> None:
        self._manager = manager
        self._generation = generation
        self._released = False

    @property
    def generation_id(self) -> int:
        return self._generation.generation_id

    @property
    def settings(self) -> Settings:
        return self._generation.settings

    def is_provider_cached(self, provider_id: str) -> bool:
        return self._generation.runtime.is_cached(provider_id)

    def resolve_provider(self, provider_id: str) -> BaseProvider:
        return self._generation.runtime.resolve_provider(provider_id)

    async def release(self) -> None:
        if self._released:
            return
        self._released = True
        await self._manager._release(self._generation)

    async def __aenter__(self) -> ProviderGenerationLease:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.release()


class ProviderRuntimeManager:
    """Own provider generations, leases, discovery, and model metadata."""

    def __init__(
        self,
        settings: Settings,
        *,
        runtime_factory: ProviderRuntimeFactory = ProviderRuntime,
        connected_provider_ids: ConnectedProviderIds = tuple,
        model_catalog_publisher: ModelCatalogPublisher | None = None,
        model_overrides: Callable[[], ModelParameterOverrides] = (
            current_model_overrides
        ),
    ) -> None:
        self._runtime_factory = runtime_factory
        self._connected_provider_ids = connected_provider_ids
        self._model_catalog_publisher = model_catalog_publisher
        # One walk at a time, one follow-up for everything that asks mid-walk
        # (8.86.12). Every trigger still observes a publication of its own
        # state; a burst of eleven costs two walks instead of eleven.
        self._catalogue_publications = _CataloguePublicationQueue()
        # A callable, never a table, for the reason routing's own preferences
        # are one: the Models page rewrites the file between any two requests.
        self._model_overrides = model_overrides
        self._replace_lock = asyncio.Lock()
        self._close_lock = asyncio.Lock()
        self._model_cache = ProviderModelCache(
            model_cache_provider_ids_for_settings(settings, connected_provider_ids())
        )
        self._refresh_task: asyncio.Task[None] | None = None
        # R10: one token per refresh flight in flight (periodic tick, manual
        # or background sweep, targeted one-provider refresh, connected-account
        # refresh). Each operation removes only its own token, so finishing one
        # refresh can never clear another's in-flight state.
        self._refresh_flights: set[int] = set()
        # PR555-C1: the sweep-level flights -- periodic tick, manual and
        # background sweeps -- whose presence makes the targeted-retry entry
        # point (``refresh_providers``, the discovery timer's due transients)
        # skip, as the pre-R10 ``refresh_in_flight`` did. A one-provider
        # refresh and a connected-account refresh are visible in
        # ``_refresh_flights`` but not here: they serialise on
        # ``_replace_lock`` and must not make a due retry be dropped.
        self._sweep_flights: set[int] = set()
        # R10: monotonic sequence assigned when a refresh's fetch starts; it is
        # also the flight's token. ``_published_refresh_epoch`` remembers, per
        # provider id, the highest sequence whose outcome has been accepted.
        self._refresh_sequence = 0
        self._published_refresh_epoch: dict[str, int] = {}
        self._discovery_status: dict[str, dict[str, Any]] = {}
        self._discovery_result_listener: (
            Callable[[ProviderModelRefreshResult], None] | None
        ) = None
        self._unregister_models_dev_refresh = register_on_refresh(
            self._on_models_dev_refreshed
        )
        # OpenRouter's live model list, fetched in the background after a
        # sweep when it is due (7.84.0). Held so a second sweep never starts a
        # second download and a close can cancel it.
        self._openrouter_live_task: asyncio.Task[None] | None = None
        # LiteLLM's price table, fetched the same way while
        # ``COST_SOURCE_LITELLM_ENABLED`` is on (7.97.0). Held for the same two
        # reasons: one download at a time, and a close can cancel it.
        self._litellm_task: asyncio.Task[None] | None = None
        # A marketplace's market snapshot (7.109.0), built after a sweep while
        # that marketplace has a key. Held for the same two reasons.
        self._market_task: asyncio.Task[None] | None = None
        # When the last sweep finished, for the dashboard's "last refreshed"
        # readout. None until one has completed in this process.
        self._last_refresh_at: float | None = None
        # True while the catalogue in memory is the one a previous process
        # wrote and no sweep has corrected it yet. The Models page says so, so
        # that "last refreshed 40 min ago" is not mistaken for a sweep this
        # process ran.
        self._catalogue_from_store = False
        # The stored provider rows (7.86.0), parsed once per file write for
        # the "Everything known" view: ((scope key, file mark), what was read).
        self._provider_rows_lock = threading.Lock()
        self._provider_rows_memo: (
            tuple[
                tuple[str, str | None],
                tuple[dict[str, dict[str, Any]], float] | None,
            ]
            | None
        ) = None
        # What the rows document was last written from (7.86.0): a sweep whose
        # rows are the same as the last one's skips the scrub and the compare,
        # which cost about a second of CPU on a 2,000-model catalogue.
        self._provider_rows_written: str | None = None
        self._next_generation_id = 2
        self._retired: dict[int, _ProviderGeneration] = {}
        # How many live generations hold each carried provider object, keyed
        # by ``id()``. Only a scoped replace ever puts anything here; the
        # generations' own ``shared`` maps keep the objects alive, so an id is
        # never reused while it has an entry.
        self._holders: dict[int, int] = {}
        self._unpublished: set[ProviderRuntime] = set()
        # R04: background closes scheduled when a construction flight lands on
        # a retired generation; held so the task is not collected mid-run.
        self._background_close_tasks: set[asyncio.Task[bool]] = set()
        self._closing = False
        self._closed = False
        self._current = _ProviderGeneration(
            generation_id=1,
            settings=settings,
            runtime=runtime_factory(settings),
        )
        self._bind_generation_runtime(self._current)
        self._trace_published(self._current, previous=None, reason="startup")
        _install_credential_digests(settings)

    @property
    def current_generation_id(self) -> int:
        return self._current.generation_id

    def catalogue_snapshot_inputs(self) -> CatalogueSnapshotInputs:
        """The revisions the resolved-catalogue snapshot keys on (8.21.0).

        Read on ``GET /v1/models``, so every part is an attribute read or one
        ``stat``: the generation id (a settings apply replaces the generation),
        the model cache's revision (a discovery sweep rewrote the stored
        metadata) and the models.dev index's own on-disk signature (a refreshed
        index changes the ladder's answers with no publish at all).
        """

        return CatalogueSnapshotInputs(
            generation_id=self._current.generation_id,
            model_cache_revision=self._model_cache.revision,
            models_dev_generation=models_dev_cache_generation(),
        )

    async def acquire(self) -> ProviderGenerationLease:
        # ``_closing`` is set inside ``close()``, i.e. in the lifespan shutdown,
        # i.e. only AFTER the whole drain window has already passed. The stop
        # deadline is set at the instant the stop is requested, so this is what
        # actually keeps a new lease from being taken during the drain -- and a
        # lease taken during the drain re-clears ``drained`` below, which is
        # precisely how new work used to push the finish line out forever.
        if self._closing or self._closed or stop_deadline().requested:
            raise ApplicationUnavailableError("Provider runtime is shutting down.")
        generation = self._current
        generation.active_leases += 1
        generation.drained.clear()
        return ProviderGenerationLease(self, generation)

    def current_settings(self) -> Settings:
        return self._current.settings

    def has_discoverable_providers(self) -> bool:
        """Whether the current configuration names any provider a sweep builds.

        F-START-1a: the startup prewarm consults this before importing the
        OpenAI SDK's resources closure -- a configuration with no provider to
        build does not pay for it. Same selection the discovery sweep makes
        (``model_list_provider_ids_for_settings``), read before any sweep has
        run.
        """

        return bool(
            model_list_provider_ids_for_settings(
                self._current.settings, self._connected_provider_ids()
            )
        )

    def cached_model_ids(self) -> dict[str, frozenset[str]]:
        return self._model_cache.cached_model_ids()

    def cached_model_supports_thinking(
        self, provider_id: str, model_id: str
    ) -> bool | None:
        return self._model_cache.cached_model_supports_thinking(provider_id, model_id)

    def cached_model_supports_vision(
        self, provider_id: str, model_id: str
    ) -> bool | None:
        return self._model_cache.cached_model_supports_vision(provider_id, model_id)

    def _probed_reasoning_capability(
        self, provider_id: str, model_id: str
    ) -> ModelReasoningCapability | None:
        """Tier-0 reasoning capability from a fresh ``FACT_EFFORT_ENUM`` probe."""
        words = learned_fact_store().memory_for(provider_id).effort_enum_for(model_id)
        return probed_capability_from_effort_enum(words)

    def model_reasoning_capability(
        self, provider_id: str, model_id: str
    ) -> ModelReasoningCapability | None:
        """Layer Tier-0 probe and provider thinking flag over models.dev metadata."""
        return resolve_model_reasoning_capability(
            provider_id,
            model_id,
            self._model_cache.cached_model_reasoning_capability(provider_id, model_id),
            probed_capability=self._probed_reasoning_capability(provider_id, model_id),
        )

    def model_reasoning_dialect(
        self, provider_id: str, model_id: str
    ) -> ReasoningDialect | None:
        """Which reasoning fields the HOST parses for this (provider, model).

        The second of the two facts gating needs, and the one nothing used to
        supply: ``model_reasoning_capability`` above says what the *model* can
        be told, this says what the *gateway in front of it* will read. A
        control reaches the wire only when both agree.

        Synchronous on purpose. ``ProviderRuntime.resolve_provider`` builds and
        caches the provider instance without awaiting anything, and a lease
        exists to hold a generation across ``await``s -- which a single
        in-line lookup never crosses. Constructing a provider can raise for one
        that is not configured at all, and that is simply unknown, so the whole
        lookup degrades to ``None`` rather than failing a request.
        """
        try:
            provider = self._current.runtime.resolve_provider(provider_id)
        except Exception:
            return None
        dialect = provider.reasoning_dialect(model_id)
        if dialect is None:
            return None
        return self._narrow_dialect_by_gateway(provider_id, model_id, dialect)

    def _narrow_dialect_by_gateway(
        self, provider_id: str, model_id: str, dialect: ReasoningDialect
    ) -> ReasoningDialect:
        """Narrow a provider-wide dialect by this model's own ``/models`` row.

        One gateway can parse different fields for different models --
        ``nous_portal`` publishes ``reasoning_effort`` for ``tencent/hy3:free``
        and not for ``meituan/longcat-2.0:free`` -- which is a statement no
        per-provider encoder can make. Only an authoritative rung (the
        provider's own catalogue, exact or tag-stripped) may narrow: a foreign
        catalogue does not know what this host parses.

        Narrowing only. Where the gateway advertises a field the profile has no
        way to emit, the dialect is left alone and the gap is logged: widening
        here would claim a wire shape the encoder cannot produce, and the fix
        for that is a profile change, not a runtime guess.
        """
        found = self._model_cache.cached_model_info_tiered(provider_id, model_id)
        if found is None or not found[1].is_authoritative:
            return dialect
        info, _tier = found
        published = info.supported_parameters
        if published is None:
            return dialect

        lists_effort = "reasoning_effort" in published
        lists_reasoning = "reasoning" in published
        is_openai_effort = (
            dialect.effort_field == "reasoning_effort"
            or dialect.effort_field.startswith("reasoning.")
        )
        effort_values = dialect.effort_values
        if (
            effort_values is not None
            and is_openai_effort
            and not (
                lists_effort
                or (lists_reasoning and dialect.effort_field.startswith("reasoning."))
            )
        ):
            effort_values = None
        # A chat-template or ``thinking``-object toggle is not an OpenAI
        # request parameter, so a gateway that never lists it is not denying
        # it. Only a toggle the gateway *could* have listed is narrowed away.
        toggle = dialect.toggle
        if toggle and dialect.toggle_field.startswith("reasoning"):
            toggle = lists_reasoning or lists_effort
        budget = dialect.budget
        if budget and dialect.budget_field.startswith("reasoning."):
            budget = lists_reasoning
        if lists_effort and dialect.effort_values is None:
            logger.debug(
                "REASONING DIALECT GAP: '{}/{}' advertises reasoning_effort but"
                " its provider profile has no effort field to send it through.",
                provider_id,
                model_id,
            )
        if (
            effort_values == dialect.effort_values
            and toggle == dialect.toggle
            and budget == dialect.budget
        ):
            return dialect
        return replace(
            dialect, effort_values=effort_values, toggle=toggle, budget=budget
        )

    def model_output_limit(self, provider_id: str, model_id: str) -> int | None:
        """Return the model's published output-token limit, if anything has one.

        The routing target's own ``/models`` payload is the authority and is
        consulted first; models.dev -- whose answer may itself come from the
        approximate cross-provider tier -- only fills the gap. The ordering is
        load-bearing: for ``nous_portal/tencent/hy3:free`` the gateway reports
        128,000 while the cross-provider modal value is 64,000, and letting the
        name match win would halve the model's real capacity for no reason
        (WORKING-NOTES 54).
        """
        return self.model_output_limit_tiered(provider_id, model_id)[0]

    def model_output_limit_tiered(
        self, provider_id: str, model_id: str
    ) -> tuple[int | None, ResolutionTier | None]:
        """The same ladder, plus the rung the number came from (tier 1-10).

        Tiers 1-2 are the routing target's own ``/models`` payload -- exact,
        then with the pricing/routing tag stripped. Tiers 3-10 are models.dev:
        its own bucket first, then the OpenRouter reference catalogue, then the
        approximate cross-provider vote last.
        """
        found = self._model_cache.cached_model_info_tiered(provider_id, model_id)
        if found is not None and found[0].max_output_tokens is not None:
            return found[0].max_output_tokens, found[1]
        return model_output_limit_tiered(provider_id, model_id)

    def model_context_length(self, provider_id: str, model_id: str) -> int | None:
        """Return the routed deployment's own context window, if it publishes one.

        Only the provider's ``/models`` payload answers this. models.dev's
        ``limit.context`` describes the model as its *originating* vendor ships
        it, which for a resold deployment is routinely wrong in the direction
        that matters -- a gateway serving a 262k model on a 32k deployment
        would have its real window overstated, and the output budget derived
        from it would not fit.

        The operator's own ``context_length`` on the model's row in
        ``model_overrides.json`` (7.87.0) answers before it: a number is the
        window, ``null`` makes it unknown (so no headroom bound applies).
        """
        stated = self._model_overrides().context_length(
            model_ref_for(provider_id, model_id)
        )
        if stated is not None:
            return stated.value
        return self._model_cache.cached_model_context_length(provider_id, model_id)

    def model_context_length_tiered(
        self, provider_id: str, model_id: str
    ) -> tuple[int | None, ResolutionTier | None]:
        """The context window down the same ten rungs the output limit walks.

        A sibling of :meth:`model_output_limit_tiered`, not a replacement for
        :meth:`model_context_length`. The two answer different questions and
        both are needed: the output budget must only ever be derived from the
        *routed deployment's own* window, because a gateway serving a 262k
        model on a 32k deployment would have its real window overstated and
        the budget would not fit -- so :meth:`model_context_length` stays
        provider-only and ``application/output_tokens`` keeps reading it.

        What a *catalogue* publishes is the other question. A CLI picker shown
        no window at all does not fall back to a smaller number; it falls back
        to its own invented one, or refuses the document. There the honest
        ordering is the full ladder: the deployment's own answer still wins
        outright, and only where nothing was published at all does models.dev
        get to speak -- tagged with the rung, so an approximate answer is
        visibly approximate.
        """
        found = self._model_cache.cached_model_info_tiered(provider_id, model_id)
        if found is not None and found[0].context_length is not None:
            return found[0].context_length, found[1]
        return model_context_length_tiered(provider_id, model_id)

    def model_vision_tiered(
        self, provider_id: str, model_id: str
    ) -> tuple[bool | None, ResolutionTier | None]:
        """Image-input support down the same ladder, provider first."""
        found = self._model_cache.cached_model_info_tiered(provider_id, model_id)
        if found is not None and found[0].supports_vision is not None:
            return found[0].supports_vision, found[1]
        return model_vision_tiered(provider_id, model_id)

    def model_tool_call_tiered(
        self, provider_id: str, model_id: str
    ) -> tuple[bool | None, ResolutionTier | None]:
        """models.dev's ``tool_call`` boolean, tiers 3-10 only.

        No provider rung: a gateway states tool support through its
        ``supported_parameters`` list, which ``derive_supports_tool_calls``
        reads and which stays the first and preferred answer. This is only
        consulted where that list was never published.
        """
        return model_tool_call_tiered(provider_id, model_id)

    def model_prices_tiered(
        self, provider_id: str, model_id: str
    ) -> dict[str, tuple[float | None, ResolutionTier | None]]:
        """The four published rates, each down the same ladder.

        ``ProviderModelInfo`` carries only the two uncached rates, so the
        provider rung answers those and the cache rates resolve from tier 3
        down or stay unknown.
        """
        resolved = model_prices_tiered(provider_id, model_id)
        found = self._model_cache.cached_model_info_tiered(provider_id, model_id)
        if found is None:
            return resolved
        info, tier = found
        if info.input_price is not None:
            resolved["input_price"] = (info.input_price, tier)
        if info.output_price is not None:
            resolved["output_price"] = (info.output_price, tier)
        return resolved

    def model_modalities_lookup(
        self,
    ) -> Callable[[str, str], tuple[DeclaredModalities | None, ResolutionTier | None]]:
        """What each model accepts and produces, down the ladder, provider first.

        Tiers 1-2 are the provider's own ``/models`` row -- the pair its list
        published, kept on the record since 7.79.0 -- and only where the row
        states none does models.dev answer, tiers 3-10, bound to the file as
        it is now (one ``stat``, then memo hits). The same order every other
        field walks: the routed deployment's own record outranks every
        catalogue. One lookup per listing. Read by ``application/model_kinds``
        to decide which lists offer a model; never by routing.
        """
        return provider_first_modalities(
            self._declaration_at, declared_modalities_lookup()
        )

    def model_kind_words_lookup(
        self,
    ) -> Callable[[str, str], tuple[tuple[str, ...] | None, ResolutionTier | None]]:
        """The provider's own type and endpoint words for each model (7.80.0).

        Tiers 1-2 only: no catalogue publishes them. ``application/model_kinds``
        reads them as the coarse kind rung, after both modality rungs.
        """
        return provider_kind_words(self._declaration_at)

    def models_dev_type_lookup(
        self,
    ) -> Callable[[str, str], tuple[str | None, ResolutionTier | None]]:
        """models.dev's ``type`` field for each model, bound to the current cache."""
        return models_dev_type_lookup()

    def openrouter_live_catalogue(self) -> LiveCatalogue | None:
        """OpenRouter's live model list as a rung for every provider (7.84.0).

        Bound to the stored file as it is now, under the current generation's
        settings: ``None`` when ``MODEL_METADATA_OPENROUTER_LIVE`` is off or no
        list has been fetched yet, which every consumer reads as "no such
        rung". Read by the Models page, the kind lists and the agent
        catalogues at their own seams; never by routing -- no method above
        that a request is built from consults it (user decision Q5).
        """
        return openrouter_live_catalogue(self._current.settings)

    def litellm_model_catalogue(self) -> LiteLLMCatalogue | None:
        """LiteLLM's model map as a metadata, kind and display rung (7.85.0).

        ``None`` unless ``MODEL_METADATA_LITELLM_ENABLED`` is on (on by default
        per USER DECISIONS 2026-12-26, Obj 1 Q2; decoupled from billing) and
        its file is on disk -- which every consumer reads as "no such rung".
        Read by the kind lists and the Models page at the seams that read
        OpenRouter's live list; never by routing, and never by pricing, which
        keeps its own rate-card walk gated on ``COST_SOURCE_LITELLM_ENABLED``.
        """
        return litellm_model_catalogue(self._current.settings)

    def model_can_reason_tiered(
        self, provider_id: str, model_id: str
    ) -> tuple[bool | None, ResolutionTier | None]:
        """Whether the model reasons, and the rung that said so (7.84.0).

        The ``can_reason`` half of :meth:`model_reasoning_capability`, with its
        rung: the provider's own record (tier 1-2, the same fold the cache
        applies), else models.dev's answer at the tier it came from. The
        catalogues need the rung to place OpenRouter's live answer, which
        goes above models.dev's tiers 5-10 and never above a provider or a
        bucket. Display and catalogues only.
        """
        probed = self._probed_reasoning_capability(provider_id, model_id)
        if probed is not None and probed.can_reason is not None:
            return probed.can_reason, ResolutionTier.PROBED_DEPLOYMENT
        found = self._model_cache.cached_model_info_tiered(provider_id, model_id)
        provider = self._model_cache.cached_model_reasoning_capability(
            provider_id, model_id
        )
        if (
            found is not None
            and provider is not None
            and provider.can_reason is not None
        ):
            return provider.can_reason, found[1]
        capability, tiers = model_reasoning_capability_tiered(provider_id, model_id)
        if capability is None or capability.can_reason is None:
            return None, None
        return capability.can_reason, tiers.get("can_reason")

    def schedule_openrouter_live_refresh(
        self, settings: Settings | None = None
    ) -> None:
        """Fetch OpenRouter's live list in the background if it is due (7.84.0).

        Due = the rung is on and the stored list is absent or older than the
        models.dev catalogue's own freshness. One download at a time; the path
        is bound here, on the caller's thread, never inside the task. Never on
        a request path: the sweep calls this after it has published.
        """
        if self._closing or self._closed:
            return
        task = self._openrouter_live_task
        if task is not None and not task.done():
            return
        current = settings if settings is not None else self._current.settings
        path = openrouter_live_cache_path()
        if not openrouter_live_is_due(current, path):
            return
        self._openrouter_live_task = asyncio.create_task(
            self._refresh_openrouter_live(current, path)
        )

    async def _refresh_openrouter_live(self, settings: Settings, path: Path) -> None:
        try:
            outcome = await refresh_openrouter_live(settings, path)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug(
                "OpenRouter live list refresh failed: exc_type={}", type(exc).__name__
            )
            return
        if outcome.status == "fetched":
            # The agent catalogues read the rung; republish them on the new list.
            await self._publish_model_catalog_async(
                "publishing the model catalogue (OpenRouter's live list arrived)"
            )

    def schedule_litellm_refresh(self, settings: Settings | None = None) -> None:
        """Fetch LiteLLM's table in the background if it is due (7.97.0).

        Due = ``MODEL_METADATA_LITELLM_ENABLED`` or
        ``COST_SOURCE_LITELLM_ENABLED`` is on and the table on disk is absent
        or older than ``LITELLM_CACHE_TTL_SECONDS``. Both toggles share this
        single download. Same shape as :meth:`schedule_openrouter_live_refresh`:
        one download at a time, the path bound here on the caller's thread,
        never on a request path. Both off, nothing is fetched.
        """
        if self._closing or self._closed:
            return
        task = self._litellm_task
        if task is not None and not task.done():
            return
        current = settings if settings is not None else self._current.settings
        path = litellm_cache_path()
        if not litellm_refresh_is_due(current, path):
            return
        self._litellm_task = asyncio.create_task(self._refresh_litellm(path))

    def schedule_market_snapshot_refresh(
        self, settings: Settings | None = None
    ) -> None:
        """Build every keyed marketplace's market snapshot in the background (7.109.0).

        After each sweep -- hourly, and on the operator's models refresh --
        for each provider that declares a marketplace AND has a key. With no
        key nothing is scheduled, so an install without InferHub reads nothing
        and writes nothing. One build at a time; never on a request path.
        """
        if self._closing or self._closed:
            return
        task = self._market_task
        if task is not None and not task.done():
            return
        current = settings if settings is not None else self._current.settings
        targets: list[tuple[str, MarketplaceDialect]] = []
        for provider_id in PROVIDER_MARKETPLACE:
            dialect = marketplace_for_provider(provider_id)
            descriptor = PROVIDER_CATALOG.get(provider_id)
            if dialect is None or descriptor is None:
                continue
            credential = getattr(current, descriptor.credential_attr or "", "")
            if not parse_credential_keys(
                credential if isinstance(credential, str) else ""
            ):
                continue
            targets.append((provider_id, dialect))
        if not targets:
            return
        self._market_task = asyncio.create_task(
            self._refresh_market_snapshots(current, tuple(targets))
        )

    async def refresh_market_snapshot_now(
        self, settings: Settings | None = None
    ) -> bool:
        """Build the market snapshot now, for the marketplace page's Refresh (7.110.0).

        The same build :meth:`schedule_market_snapshot_refresh` starts after
        a sweep -- same targets, same key rule, one at a time -- awaited: a
        build already running is joined rather than doubled. Returns whether
        a build ran; ``False`` when nothing was scheduled (no marketplace
        has a key, or the manager is closing). Shielded, so a page that stops
        waiting does not cancel the build.
        """
        task = self._market_task
        if task is None or task.done():
            self.schedule_market_snapshot_refresh(settings)
            task = self._market_task
        if task is None or task.done():
            return False
        await asyncio.shield(task)
        return True

    async def _refresh_market_snapshots(
        self,
        settings: Settings,
        targets: tuple[tuple[str, MarketplaceDialect], ...],
    ) -> None:
        for provider_id, dialect in targets:
            try:
                rows: dict[str, dict[str, Any]] = {}
                infos = self._model_cache.cached_model_infos_by_provider().get(
                    provider_id, ()
                )
                for info in infos:
                    if info.published_row is None:
                        continue
                    try:
                        row = json.loads(info.published_row)
                    except ValueError:
                        continue
                    if isinstance(row, dict):
                        rows[info.model_id] = row
                if not rows:
                    # A catalogue restored at start carries no list rows until
                    # the next sweep; the rows stored beside it are the same
                    # rows, already summarised.
                    stored = await asyncio.to_thread(self._stored_provider_rows)
                    if stored is not None:
                        rows = dict(stored[0].get(provider_id, {}))
                previous = await asyncio.to_thread(read_market_snapshot, dialect)
                outcome = await refresh_market_snapshot(
                    settings, provider_id, dialect, rows, previous
                )
                if outcome.payload is not None:
                    await asyncio.to_thread(
                        store_market_snapshot,
                        dialect,
                        outcome.payload,
                        computed_at=time.time(),
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug(
                    "Market snapshot refresh failed: exc_type={}", type(exc).__name__
                )

    async def _refresh_litellm(self, path: Path) -> None:
        try:
            refreshed = await refresh_litellm_cache(path)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug(
                "LiteLLM price table refresh failed: exc_type={}", type(exc).__name__
            )
            return
        if not refreshed:
            logger.debug("LiteLLM price table not refreshed; the copy on disk stays")
            return
        logger.info("LiteLLM price table refreshed: {}", path.name)
        # The kind lists and agent catalogues read the map's own words
        # (7.85.0); republish them on the new table, as the live list does.
        await self._publish_model_catalog_async(
            "publishing the model catalogue (the LiteLLM price table arrived)"
        )

    def _declaration_at(
        self, provider_id: str, model_id: str
    ) -> tuple[ProviderModelDeclaration | None, ResolutionTier] | None:
        found = self._model_cache.cached_model_info_tiered(provider_id, model_id)
        if found is None:
            return None
        info, tier = found
        return info.declared, tier

    def cached_prefixed_model_infos(self) -> tuple[ProviderModelInfo, ...]:
        return self._model_cache.cached_prefixed_model_infos()

    def model_published_rows(
        self, provider_id: str, model_id: str, openrouter_ids: Sequence[str]
    ) -> tuple[PublishedRow, ...]:
        """The stored rows "Everything known" shows for one model (7.86.0).

        Three of them, each from its own stored file and each scrubbed of
        anything credential-shaped: the provider's own list row as stored
        beside the catalogue (the view prefers the live record's own copy and
        reads this one after a restart, until the next sweep), OpenRouter's
        live rows for the ids its rung met, and LiteLLM's entries while
        LiteLLM pricing is on. Called on a worker thread, on demand; nothing a
        request, a list or a price reads goes through here.
        """

        settings = self._current.settings
        found: list[PublishedRow] = []
        stored = self._stored_provider_rows()
        if stored is not None:
            rows, written_at = stored
            row = rows.get(provider_id, {}).get(model_id)
            if row is not None:
                found.append(
                    PublishedRow(
                        source=ROW_SOURCE_PROVIDER,
                        key=model_id,
                        row=row,
                        match="stored beside the catalogue",
                        as_of=_iso_instant(written_at),
                    )
                )
        if openrouter_ids:
            live = openrouter_live_rows(settings, openrouter_ids)
            if live is not None:
                fetched_at, live_rows = live
                found.extend(
                    PublishedRow(
                        source=ROW_SOURCE_OPENROUTER_LIVE,
                        key=slug,
                        row=redact_wire_value(row),
                        as_of=fetched_at,
                    )
                    for slug, row in live_rows
                )
        entries = litellm_model_entries(settings, provider_id, model_id)
        if entries is not None:
            fetched_at, matched = entries
            found.extend(
                PublishedRow(
                    source=ROW_SOURCE_LITELLM,
                    key=key,
                    row=redact_wire_value(entry),
                    match=match,
                    as_of=fetched_at,
                )
                for key, entry, match in matched
            )
        return tuple(found)

    def model_published_row(
        self, provider_id: str, model_id: str
    ) -> dict[str, Any] | None:
        """The provider's own list row for one model, or ``None`` (7.111.0).

        The live record's copy (exact id, then tag stripped -- the model's own
        host, never a stranger's list), else the copy stored beside the
        catalogue, which is what a restart has until its first sweep. Read
        only to price a request that reported 1-hour prompt-cache writes (its
        ``pricing.input_cache_write_1h``) and for the Models page; never
        raises.
        """

        model_key = model_id
        try:
            found = self._model_cache.cached_model_info_tiered(provider_id, model_id)
        except Exception:
            found = None
        if found is not None:
            info, _tier = found
            model_key = info.model_id
            if info.published_row:
                try:
                    row = json.loads(info.published_row)
                except ValueError:
                    row = None
                if isinstance(row, dict):
                    return {str(key): value for key, value in row.items()}
        stored = self._stored_provider_rows()
        if stored is None:
            return None
        row = stored[0].get(provider_id, {}).get(model_key)
        return row if isinstance(row, dict) else None

    def _stored_provider_rows(
        self,
    ) -> tuple[dict[str, dict[str, Any]], float] | None:
        """The stored provider rows for this scope, read once per file write."""

        key = catalogue_scope_key(self._model_cache.cached_scope())
        try:
            stamp = provider_rows_mark()
            with self._provider_rows_lock:
                cached = self._provider_rows_memo
                if cached is not None and cached[0] == (key, stamp):
                    return cached[1]
            read = read_stored_provider_rows(key)
        except Exception as exc:
            logger.debug("Stored provider rows could not be read: {}", exc)
            return None
        with self._provider_rows_lock:
            self._provider_rows_memo = ((key, stamp), read)
        return read

    def cache_model_infos(
        self,
        provider_id: str,
        model_infos: Iterable[ProviderModelInfo],
    ) -> None:
        self._model_cache.cache_model_infos(provider_id, model_infos)
        self._publish_model_catalog(
            "publishing the model catalogue (a provider's models were cached)"
        )

    async def warm_referenced_model_cache(self) -> ProviderModelRefreshResult:
        """Warm routed provider catalogs before clients perform model discovery."""
        lease = await self.acquire()
        token = self._begin_refresh_flight()
        try:
            discovery = ProviderModelDiscovery(
                lease.settings,
                lease.resolve_provider,
                self._model_cache,
            )
            result = await discovery.warm_referenced_model_cache(
                accept_provider=self._refresh_publish_acceptor(token)
            )
            await self._ensure_model_catalog_async(
                "publishing the model catalogue (the referenced model cache was warmed)"
            )
            return result
        finally:
            self._end_refresh_flight(token)
            await lease.release()

    def _on_models_dev_refreshed(self, _path: Path) -> None:
        if self._closing or self._closed:
            return
        # Fires from the async refresh, on the loop: the request schedules the
        # walk so the refresh that just landed does not also hold the loop for
        # a whole catalogue.
        self._publish_model_catalog(
            "publishing the model catalogue (models.dev revalidated)"
        )

    def set_discovery_result_listener(
        self, listener: Callable[[ProviderModelRefreshResult], None] | None
    ) -> None:
        """Register a listener notified after discovery sweeps or retries."""

        self._discovery_result_listener = listener

    def is_provider_connected(self, provider_id: str) -> bool:
        """Return whether ``provider_id`` is currently reported connected."""

        return provider_id in self._connected_provider_ids()

    def _prune_discovery_status(self, available_ids: Iterable[str]) -> None:
        allowed = set(available_ids)
        for provider_id in list(self._discovery_status):
            if provider_id not in allowed:
                self._discovery_status.pop(provider_id, None)

    def _record_discovery_results(
        self,
        result: ProviderModelRefreshResult,
        *,
        at: float | None = None,
        notify: bool = True,
    ) -> None:
        now = time.time() if at is None else float(at)
        counts = self._model_cache.cached_model_ids()
        for provider_id in result.refreshed_provider_ids:
            self._discovery_status[provider_id] = {
                "state": "ok",
                "model_count": len(counts.get(provider_id, frozenset())),
                "error_type": "",
                "message": "",
                "status_code": None,
                "updated_at": now,
            }
        for failure in result.failures:
            self._discovery_status[failure.provider_id] = {
                "state": "failed",
                "model_count": len(counts.get(failure.provider_id, frozenset())),
                "error_type": failure.error_type,
                "message": failure.message,
                "status_code": failure.status_code,
                "updated_at": now,
            }
        if notify and self._discovery_result_listener is not None:
            try:
                self._discovery_result_listener(result)
            except Exception as exc:
                logger.debug(
                    "Discovery result listener failed: exc_type={}",
                    type(exc).__name__,
                )

    def discovery_status_snapshot(self) -> dict[str, Any]:
        """Return per-provider discovery states and external catalogue freshness."""

        providers = {
            provider_id: dict(entry)
            for provider_id, entry in sorted(self._discovery_status.items())
        }
        failed_providers = [
            provider_id
            for provider_id, entry in providers.items()
            if entry.get("state") == "failed"
        ]
        settings = self._current.settings
        return {
            "providers": providers,
            "failed_providers": failed_providers,
            "catalogues": {
                "models_dev": models_dev_refresh_status(),
                "litellm": litellm_refresh_status(settings),
                "openrouter": openrouter_live_refresh_status(settings),
            },
        }

    def _synchronize_model_cache_scope(self) -> None:
        """Drop metadata whose settings or connected account is no longer usable."""

        available = model_cache_provider_ids_for_settings(
            self._current.settings, self._connected_provider_ids()
        )
        self._model_cache.set_available_providers(available)
        self._prune_discovery_status(available)

    async def connected_provider_changed(
        self, provider_id: str, *, connected: bool
    ) -> ProviderModelRefreshResult:
        """Synchronize one connected account without replacing a generation."""

        async with self._replace_lock:
            if self._closing or self._closed:
                raise ApplicationUnavailableError("Provider runtime is shutting down.")
            if not connected:
                self._model_cache.remove_provider(provider_id)
                self._discovery_status.pop(provider_id, None)
                await self._publish_model_catalog_async(
                    "publishing the model catalogue (a provider disconnected)"
                )
                return ProviderModelRefreshResult()
            self._model_cache.add_provider(provider_id)
            token = self._begin_refresh_flight()
            try:
                discovery = ProviderModelDiscovery(
                    self._current.settings,
                    self._current.runtime.resolve_provider,
                    self._model_cache,
                    self._connected_provider_ids(),
                )
                result = await discovery.refresh_provider(
                    provider_id,
                    accept_provider=self._refresh_publish_acceptor(token),
                )
                self._record_discovery_results(result)
                await self._publish_model_catalog_async(
                    "publishing the model catalogue (a provider connected)"
                )
                return result
            finally:
                self._end_refresh_flight(token)

    async def refresh_providers(
        self, provider_ids: tuple[str, ...], *, quiet: bool = True
    ) -> ProviderModelRefreshResult:
        """Refresh a targeted subset of providers for bounded transient retries."""

        if self._closing or self._closed or self.sweep_in_flight or not provider_ids:
            return ProviderModelRefreshResult()
        async with self._replace_lock:
            if self._closing or self._closed:
                return ProviderModelRefreshResult()
            active = set(
                model_list_provider_ids_for_settings(
                    self._current.settings, self._connected_provider_ids()
                )
            )
            targets = tuple(pid for pid in provider_ids if pid in active)
            if not targets:
                return ProviderModelRefreshResult()
            token = self._begin_refresh_flight()
            try:
                discovery = ProviderModelDiscovery(
                    self._current.settings,
                    self._current.runtime.resolve_provider,
                    self._model_cache,
                    self._connected_provider_ids(),
                    quiet=quiet,
                )
                result = await discovery._refresh_model_infos(
                    targets,
                    accept_provider=self._refresh_publish_acceptor(token),
                )
                self._record_discovery_results(result, notify=False)
                if result.refreshed_provider_ids:
                    await self._publish_model_catalog_async(
                        "publishing the model catalogue (a targeted refresh)"
                    )
                return result
            finally:
                self._end_refresh_flight(token)

    async def refresh_provider_models(
        self,
        provider_id: str,
        *,
        attempts: int = 2,
        retry_delay: float = 0.25,
    ) -> ProviderModelRefreshResult:
        """Refresh exactly one mutated provider, with a bounded retry.

        A provider registered seconds ago is the one most likely to lose its
        first ``/models`` query -- a gateway that has not finished propagating
        the key answers 403 once and then serves the list fine. One retry turns
        that into a non-event; a periodic sweep is deliberately not the answer,
        because the sweep is what caused the race this replaces. R10: the
        refresh owns its own flight token and per-provider freshness sequence,
        so an in-flight periodic sweep's older result for this provider cannot
        overwrite it.
        """

        token = self._begin_refresh_flight()
        try:
            async with self._replace_lock:
                if self._closing or self._closed:
                    raise ApplicationUnavailableError(
                        "Provider runtime is shutting down."
                    )
                discovery = ProviderModelDiscovery(
                    self._current.settings,
                    self._current.runtime.resolve_provider,
                    self._model_cache,
                    self._connected_provider_ids(),
                )
                accept = self._refresh_publish_acceptor(token)
                result = ProviderModelRefreshResult()
                for attempt in range(max(1, attempts)):
                    if attempt:
                        await asyncio.sleep(retry_delay)
                    result = await discovery.refresh_provider(
                        provider_id, accept_provider=accept
                    )
                    if not result.failed_provider_ids:
                        break
                self._record_discovery_results(result)
                await self._publish_model_catalog_async(
                    "publishing the model catalogue (one provider refreshed)"
                )
                return result
        finally:
            self._end_refresh_flight(token)

    def _sync_declared_endpoints_snapshot(self) -> None:
        set_declared_endpoints_snapshot(
            self._model_cache.cached_model_infos_by_provider()
        )

    async def await_catalogue_publication(self) -> None:
        """Wait until every scheduled catalogue publication has finished.

        The synchronous seams (``cache_model_infos``, the models.dev refresh
        callback) schedule the walk instead of holding the loop for it, so a
        caller whose own action depends on the catalogue being current awaits
        this after them -- the admin Test button does, before answering.
        """

        await self._catalogue_publications.settled()

    async def _ensure_model_catalog_async(self, reason: str) -> None:
        """Request a startup publication and wait for the run that includes it."""

        await self._request_catalogue_publication_async(
            reason,
            lambda publisher: publisher.ensure_exists_async,
        )

    def _publish_model_catalog(self, reason: str) -> None:
        """Request a publication; drains inline when no loop runs."""

        self._request_catalogue_publication(
            reason,
            lambda publisher: publisher.publish,
            lambda publisher: publisher.publish_async,
        )

    async def _publish_model_catalog_async(self, reason: str) -> None:
        """Request a publication and wait for the run that includes it."""

        await self._request_catalogue_publication_async(
            reason,
            lambda publisher: publisher.publish_async,
        )

    def _request_catalogue_publication(
        self,
        reason: str,
        inline: Callable[[ModelCatalogPublisher], Callable[[RequestRuntimePort], None]],
        sliced: Callable[
            [ModelCatalogPublisher],
            Callable[[RequestRuntimePort], Awaitable[None]],
        ],
    ) -> None:
        """Schedule the publication, or run it here when there is no loop.

        A caller with no running loop -- the synchronous tests, a worker
        thread -- keeps the pre-8.86.12 behaviour: the walk runs in the caller
        and the call returns only once the files are written.
        """

        self._sync_declared_endpoints_snapshot()
        publisher = self._model_catalog_publisher
        if publisher is None:
            return
        if _running_loop():
            self._catalogue_publications.request(reason, sliced(publisher), self)
            return
        self._run_model_catalog_publication(reason, inline(publisher))

    async def _request_catalogue_publication_async(
        self,
        reason: str,
        sliced: Callable[
            [ModelCatalogPublisher],
            Callable[[RequestRuntimePort], Awaitable[None]],
        ],
    ) -> None:
        """Coalesce this request and wait for the run that includes it."""

        self._sync_declared_endpoints_snapshot()
        publisher = self._model_catalog_publisher
        if publisher is None:
            return
        await self._catalogue_publications.request(reason, sliced(publisher), self)

    def _run_model_catalog_publication(
        self,
        reason: str,
        publication: Callable[[RequestRuntimePort], None],
    ) -> None:
        try:
            with loop_health().working(reason):
                publication(self)
        except Exception as exc:
            logger.warning(
                "Model catalog publication failed: exc_type={}",
                type(exc).__name__,
            )

    async def validate_configured_models(self) -> None:
        lease = await self.acquire()
        try:
            validator = ConfiguredModelValidator(
                lease.settings,
                lease.resolve_provider,
                self._model_cache,
            )
            await validator.validate_configured_models()
        finally:
            await lease.release()

    def start_model_list_refresh(self) -> None:
        """Start one non-blocking refresh for the current generation."""
        if self._closing or self._closed:
            return
        if self._refresh_task is not None and not self._refresh_task.done():
            return
        generation = self._current
        # R10: a flight token registered synchronously at scheduling makes the
        # refresh visible to refresh_in_flight before the task first runs; the
        # done callback removes it even if the task is cancelled before it
        # starts. The sweep itself takes its own sequence token in
        # _refresh_generation when the fetch starts.
        scheduled = self._begin_refresh_flight(sweep=True)
        task = asyncio.create_task(
            self._refresh_generation_in_background(generation, only_missing=True)
        )
        task.add_done_callback(lambda _task: self._end_refresh_flight(scheduled))
        self._refresh_task = task

    async def refresh_model_list_cache(self) -> ProviderModelRefreshResult:
        """Run an explicit full refresh without racing replacement.

        Named for ``/health`` since 7.27.0, and named only. Measured at 2.8 s
        on a 52-provider scratch config, with concurrent probes at 1.5 s; the
        2026-09-11 addendum's F16 -- give the per-provider parse a worker or
        yield between providers -- is the fix, and it is a follow-up with its
        own release rather than a passenger on this one.
        """

        with loop_health().working("every provider's model list is being refreshed"):
            async with self._replace_lock:
                if self._closing or self._closed:
                    raise ApplicationUnavailableError(
                        "Provider runtime is shutting down."
                    )
                await self._cancel_refresh()
                return await self._refresh_generation(self._current, only_missing=False)

    @property
    def refresh_in_flight(self) -> bool:
        """Whether any model-list refresh flight is running right now (R10)."""

        return bool(self._refresh_flights)

    def _begin_refresh_flight(self, *, sweep: bool = False) -> int:
        """Start one refresh flight and return its token (R10).

        The token is the flight's own: only the operation that began it hands
        it to ``_end_refresh_flight``. The monotonic sequence doubles as the
        per-provider freshness epoch assigned when a refresh's fetch starts, so
        a result is ordered against every other refresh by when it began.
        ``sweep`` marks a sweep-level flight for ``sweep_in_flight``.
        """
        self._refresh_sequence += 1
        token = self._refresh_sequence
        self._refresh_flights.add(token)
        if sweep:
            self._sweep_flights.add(token)
        return token

    @property
    def sweep_in_flight(self) -> bool:
        """Whether a sweep-level refresh flight is running right now (R10).

        Only the periodic tick, the manual and the background sweeps: the
        targeted-retry guard consults this, so a one-provider refresh or a
        connected-account refresh in flight does not drop due transient
        retries (PR555-C1), exactly as the pre-R10 sweep flag behaved.
        """

        return bool(self._sweep_flights)

    def _end_refresh_flight(self, token: int) -> None:
        """Remove only this flight's own token (never another flight's)."""
        self._refresh_flights.discard(token)
        self._sweep_flights.discard(token)

    def _refresh_publish_acceptor(self, sequence: int) -> Callable[[str], bool]:
        """Per-provider freshness check for a result fetched at ``sequence`` (R10).

        Accepts one provider's outcome when no later-started refresh has
        already published that provider (its published epoch is not higher),
        and records this sequence as the provider's published epoch. Returns
        False for a provider a later-started refresh already published, so the
        older result is never cached, recorded, published or stored.
        """

        def accept(provider_id: str) -> bool:
            published = self._published_refresh_epoch.get(provider_id, 0)
            if published > sequence:
                logger.debug(
                    "Provider discovery result for {} superseded: a refresh "
                    "started later already published it",
                    provider_id,
                )
                return False
            if published < sequence:
                self._published_refresh_epoch[provider_id] = sequence
            return True

        return accept

    @property
    def catalogue_from_store(self) -> bool:
        """Whether the catalogue in memory was loaded rather than swept."""

        return self._catalogue_from_store

    def load_stored_catalogue(self) -> int:
        """Fill the model cache from the stored catalogue. Returns the models read.

        Called once, before the start sweep, on a worker thread: it is one file
        read and a parse, and the point of it is that the first Models page and
        the first ``/v1/models`` are answerable before any provider has been
        asked anything. The sweep runs behind readiness exactly as it does now
        and overwrites what it learns.

        Never fatal, and never a reason to fail a start -- an unreadable
        document just means the sweep is the only source, which is what every
        release before this one did.
        """

        if self._closing or self._closed:
            return 0
        key = catalogue_scope_key(self._model_cache.cached_scope())
        try:
            stored = read_stored_catalogue(key)
        except Exception as exc:
            logger.debug("Stored model catalogue could not be read: {}", exc)
            return 0
        if stored is None:
            return 0
        catalogues, written_at = stored
        loaded = 0
        for provider_id, infos in catalogues.items():
            self._model_cache.cache_model_infos(provider_id, infos)
            if self._model_cache.has_provider(provider_id):
                loaded += len(infos)
                self._discovery_status.setdefault(
                    provider_id,
                    {
                        "state": "stored",
                        "model_count": len(infos),
                        "error_type": "",
                        "message": "",
                        "status_code": None,
                        "updated_at": written_at,
                    },
                )
        if not loaded:
            return 0
        self._sync_declared_endpoints_snapshot()
        self._last_refresh_at = written_at
        self._catalogue_from_store = True
        # Deliberately not published to the harness catalogue documents. Those
        # are files in the user's own tool configs, the sweep a few seconds
        # later writes them with whatever it learns, and writing them twice per
        # start to say the same thing is exactly the churn the "do not rewrite
        # an unchanged catalogue" rule exists to stop.
        logger.info(
            "Loaded {} models from the stored catalogue written {:.0f}s ago",
            loaded,
            max(0.0, time.time() - written_at),
        )
        return loaded

    def _store_catalogue(
        self,
        computed_at: float,
        catalogues: Mapping[str, tuple[ProviderModelInfo, ...]] | None = None,
        key: str | None = None,
    ) -> None:
        """Write what the sweep just learned, unless it is already on disk.

        The worker receives the catalogue and scope-key snapshot taken on the
        loop before the thread starts (R14): reading the shared cache here ran
        while the loop could insert into it. Passing them keeps the store
        answer-identical and removes the concurrent dictionary iteration; the
        optional arguments keep the direct synchronous callers working.
        """

        if catalogues is None:
            catalogues = self._model_cache.cached_model_infos_by_provider()
        if key is None:
            key = catalogue_scope_key(self._model_cache.cached_scope())
        try:
            store_catalogue(catalogues, key, computed_at=computed_at)
        except Exception as exc:
            logger.debug("Model catalogue could not be stored: {}", exc)
        # 7.86.0: each record's own list row, beside the catalogue and never
        # inside it, for the Models page's "Everything known" view.
        try:
            source = provider_rows_source_digest(catalogues, key)
            if source != self._provider_rows_written:
                store_provider_rows(catalogues, key, computed_at=computed_at)
                self._provider_rows_written = source
        except Exception as exc:
            logger.debug("Provider list rows could not be stored: {}", exc)

    @property
    def last_catalogue_refresh_at(self) -> float | None:
        """Epoch seconds of the last completed sweep, or ``None``."""

        return self._last_refresh_at

    async def refresh_model_list_cache_periodic(
        self, skip_provider_ids: frozenset[str] = frozenset()
    ) -> ProviderModelRefreshResult:
        """One timer tick's sweep: fetched without the lock, ordered per provider.

        F-ST-7a: the *network* half of the sweep runs outside
        ``_replace_lock``. Holding the lock for the whole fetch made an admin
        replace, a provider refresh, a connected-account change and close()
        wait behind the hourly sweep for however long the slowest provider
        took. The tick still holds a generation lease for its whole run (the
        generation it started against cannot be cleaned up underneath it); it
        fetches with no lock, then takes the lock only for the replacement-
        critical section -- cache, record, publish, store -- and only if that
        generation is still the current one. A result that raced a replace is
        discarded, never cached or published (its replacement already chose
        which providers are available).

        R10: the tick does not cancel an in-flight refresh and does not hold
        ``_replace_lock`` over its fetch (the pre-#543 docstring said it did).
        Its results are ordered per provider by a monotonic refresh sequence
        assigned when the fetch starts: each provider's outcome is accepted
        only if no later-started refresh -- the manual button, a targeted
        one-provider refresh, a connected-account change, a background sweep --
        has already published that provider in the meantime. A stale tick can
        therefore neither overwrite a newer same-generation listing nor lose a
        disjoint provider's result, and a tick that lands while any refresh is
        in flight is skipped and logged at DEBUG, never held or queued.

        The only difference from the manual path is that it is quiet: 57
        "discovery cached" lines an hour would drown the log, so a
        timer-driven sweep speaks only about the providers whose catalogue
        actually changed.
        """

        if self._closing or self._closed:
            return ProviderModelRefreshResult()
        if self.refresh_in_flight:
            logger.debug(
                "Periodic model discovery tick skipped: a sweep is already running"
            )
            return ProviderModelRefreshResult()
        generation = self._current
        if generation.closed:
            return ProviderModelRefreshResult()
        # The flight token is this refresh's sequence: assigned before the
        # fetch starts so a later-started refresh has a higher one.
        sequence = self._begin_refresh_flight(sweep=True)
        # Same lease bookkeeping as _refresh_generation, taken synchronously
        # with the generation read so nothing can retire and clean it up
        # before the fetch starts.
        generation.active_leases += 1
        generation.drained.clear()
        try:
            discovery = ProviderModelDiscovery(
                generation.settings,
                generation.runtime.resolve_provider,
                self._model_cache,
                self._connected_provider_ids(),
                quiet=True,
            )
            provider_ids = discovery.sweep_provider_ids(
                only_missing=False, skip_provider_ids=skip_provider_ids
            )
            fetched = await discovery.fetch_model_lists(provider_ids)
            async with self._replace_lock:
                if self._closing or self._closed:
                    return ProviderModelRefreshResult()
                if self._current is not generation or generation.retired:
                    logger.debug(
                        "Periodic model discovery results discarded: the "
                        "configuration changed while the sweep was fetching"
                    )
                    return ProviderModelRefreshResult()
                return await self._publish_fetched_generation(
                    generation, discovery, fetched, sequence=sequence
                )
        finally:
            self._end_refresh_flight(sequence)
            await self._release(generation)

    async def replace(
        self,
        settings: Settings,
        *,
        commit: CommitConfig,
        reason: str = "admin_apply",
        background_refresh: bool = True,
        rebuild_provider_ids: frozenset[str] | None = None,
    ) -> int:
        """Prepare, commit, and atomically publish one replacement generation.

        ``background_refresh=False`` suppresses the fire-and-forget sweep of
        *every* provider's ``/models``. A caller that already knows which one
        provider changed follows the replace with
        :meth:`refresh_provider_models` instead: the sweep raced that caller's
        own probe and hit a brand-new upstream twice within the same second.

        ``rebuild_provider_ids`` scopes the rebuild (7.55.0). ``None`` -- what
        every settings apply, custom-provider change and dialect probe passes
        -- is the full rebuild it always was: the new generation starts empty
        and builds every provider afresh. A set says only those providers'
        build-time inputs changed. The new generation then *holds the previous
        generation's already-built object* for every other id -- the same
        client, the same credential pool with its counters and benches, the
        same limiter and proxy engine -- and builds only the named ones anew,
        lazily, as before. A proxy-chain save is the caller it exists for: a
        chain is read in one provider's constructor and nowhere else, so
        rebuilding every provider to pick one chain up reset every other
        provider's pool for nothing.

        Carrying is refused, and the replace falls back to a full rebuild, when
        ``settings`` is not the very snapshot the previous generation was built
        from: an object built from other settings is not the object these
        settings would build.

        An object two generations hold is closed exactly once, by whichever of
        them is closed last (:meth:`_release_shared`), so a lease still running
        on the retired generation keeps a live client and a shutdown closes
        each provider once.
        """
        async with self._replace_lock:
            if self._closing or self._closed:
                raise ApplicationUnavailableError("Provider runtime is shutting down.")
            await self._cancel_refresh()
            await self._retry_unpublished_cleanup()
            candidate_id = self._next_generation_id
            candidate_runtime: ProviderRuntime | None = None
            try:
                candidate_runtime = self._runtime_factory(settings)
                commit()
            except Exception as exc:
                trace_event(
                    stage="runtime",
                    event="provider_generation.replace_failed",
                    source="runtime",
                    current_generation_id=self._current.generation_id,
                    candidate_generation_id=candidate_id,
                    reason=reason,
                    exc_type=type(exc).__name__,
                )
                if candidate_runtime is not None:
                    await self._cleanup_unpublished(candidate_runtime)
                raise

            self._next_generation_id += 1
            assert candidate_runtime is not None
            # The redactor's exact-match rung follows the live configuration:
            # a key pasted into the dashboard is protected from the generation
            # it takes effect in, not from the next restart.
            _install_credential_digests(settings)
            previous = self._current
            candidate = _ProviderGeneration(
                generation_id=candidate_id,
                settings=settings,
                runtime=candidate_runtime,
            )
            self._bind_generation_runtime(candidate)
            # After the commit and before the swap, with no await in between: a
            # carried object never enters a runtime the failure path above
            # would clean up, and nothing can observe a half-carried runtime.
            carried = self._carry_providers(previous, candidate, rebuild_provider_ids)
            self._current = candidate
            available = model_cache_provider_ids_for_settings(
                settings, self._connected_provider_ids()
            )
            self._model_cache.set_available_providers(available)
            self._prune_discovery_status(available)
            await self._publish_model_catalog_async(
                "publishing the model catalogue (a settings change)"
            )
            previous.retired = True
            self._retired[previous.generation_id] = previous
            self._trace_published(
                candidate,
                previous=previous,
                reason=reason,
                rebuilt=rebuild_provider_ids,
                carried=carried,
            )
            self._trace_retired(previous, reason=reason)

            if background_refresh:
                scheduled = self._begin_refresh_flight(sweep=True)
                task = asyncio.create_task(
                    self._refresh_generation_in_background(
                        candidate, only_missing=False
                    )
                )
                task.add_done_callback(
                    lambda _task: self._end_refresh_flight(scheduled)
                )
                self._refresh_task = task
            if previous.active_leases == 0:
                await self._close_generation(previous, forced=False)
            return candidate.generation_id

    async def close(self) -> None:
        """Reject new leases, drain existing work, and close every generation."""
        async with self._close_lock:
            if self._closed:
                return
            async with self._replace_lock:
                self._closing = True
                self._unregister_models_dev_refresh()
                self._discovery_result_listener = None
                await self._cancel_refresh()
                await self._cancel_openrouter_live()
                await self._cancel_litellm()
                await self._cancel_market_snapshot()
                await self._cancel_catalogue_publication()
                current = self._current
                if not current.retired:
                    current.retired = True
                    self._retired[current.generation_id] = current
                    self._trace_retired(current, reason="shutdown")
                generations = tuple(self._retired.values())

            await self._drain(generations)
            generation_results = await asyncio.gather(
                *(
                    self._close_generation(generation, forced=False)
                    for generation in generations
                )
            )
            unpublished_closed = await self._retry_unpublished_cleanup()
            if not all(generation_results) or not unpublished_closed:
                raise RuntimeError("One or more provider runtimes failed to close.")
            self._model_cache.clear()
            self._closed = True

    async def _drain(self, generations: tuple[_ProviderGeneration, ...]) -> None:
        """Wait for every generation's leases to be released, bounded.

        ``drained`` is set only when ``active_leases`` reaches 0, and a lease is
        released only after the response that holds it finishes cleaning up. A
        response blocked on a silent upstream therefore made this wait -- which
        had no timeout at all before 6.41.0 -- the place a stop hung forever.
        The bound is the time the shared stop deadline has left, so a drain that
        overruns leaves the generation unclosed and ``close()`` reports failure
        rather than never returning.
        """

        waits = [generation.drained.wait() for generation in generations]
        if not waits:
            return
        deadline = stop_deadline()
        if not deadline.requested:
            await asyncio.gather(*waits)
            return
        try:
            await asyncio.wait_for(
                asyncio.gather(*waits), deadline.teardown_remaining()
            )
        except TimeoutError:
            held = sum(max(0, generation.active_leases) for generation in generations)
            pending = sum(
                generation.runtime.pending_construction_count()
                for generation in generations
            )
            logger.warning(
                "Provider drain did not finish within the graceful shutdown "
                "budget; {} lease(s) still held and {} provider construction(s) "
                "still in flight across {} generation(s).",
                held,
                pending,
                len(generations),
            )

    def _bind_generation_runtime(self, generation: _ProviderGeneration) -> None:
        """Let the runtime report a landed construction flight to this manager (R04)."""
        generation.runtime.set_construction_settled_listener(
            lambda: self._construction_settled(generation)
        )
        self._record_runtime_loop(generation)

    @staticmethod
    def _record_runtime_loop(generation: _ProviderGeneration) -> None:
        """Tell the runtime which loop its landing notification runs on (R04)."""
        with contextlib.suppress(RuntimeError):
            generation.runtime.record_event_loop(asyncio.get_running_loop())

    def _construction_settled(self, generation: _ProviderGeneration) -> None:
        """A worker construction flight of ``generation`` has landed (R04).

        Runs on the event loop from the worker future's done callback. While
        the flight was pending the generation stayed owned: ``_release`` did
        not mark it drained and ``_close_generation`` refused to close it.
        Once its last flight lands and no lease is held it is quiescent: mark
        it drained, and close it if it was retired -- the provider the worker
        just published is closed with the rest of its generation, exactly
        once, and a retried ``close()`` then succeeds.
        """
        if generation.runtime.has_pending_constructions():
            return
        if generation.active_leases != 0:
            return
        generation.drained.set()
        if generation.retired and not generation.closed:
            self._schedule_generation_close(generation)

    def _schedule_generation_close(self, generation: _ProviderGeneration) -> None:
        """Close a retired generation that just became quiescent, in the background."""
        if generation.closed:
            return
        task = generation.cleanup_task
        if task is not None and not task.done():
            return

        async def close_once() -> bool:
            return await self._close_generation(generation, forced=False)

        close_task: asyncio.Task[bool] = asyncio.create_task(
            close_once(),
            name=f"provider-generation-close-{generation.generation_id}",
        )
        self._background_close_tasks.add(close_task)

        def _closed(done: asyncio.Task[bool]) -> None:
            self._background_close_tasks.discard(done)
            if not done.cancelled():
                # A cleanup that failed has already logged itself; retrieve so
                # an unexpected failure is not an unretrieved task exception.
                done.exception()

        close_task.add_done_callback(_closed)

    async def _release(self, generation: _ProviderGeneration) -> None:
        if generation.active_leases <= 0:
            return
        self._record_runtime_loop(generation)
        generation.active_leases -= 1
        if generation.active_leases != 0:
            return
        if generation.runtime.has_pending_constructions():
            # R04: a worker construction is still in flight. Ownership of the
            # generation stays with it: drained is not set and nothing is
            # closed underneath it; the landing flight finishes the release
            # (see ``_construction_settled``).
            return
        generation.drained.set()
        if generation.retired and not self._closing:
            await self._close_generation(generation, forced=False)

    async def _refresh_generation(
        self,
        generation: _ProviderGeneration,
        *,
        only_missing: bool,
        quiet: bool = False,
        skip_provider_ids: frozenset[str] = frozenset(),
    ) -> ProviderModelRefreshResult:
        # R10: the flight token is this refresh's sequence, assigned when its
        # fetch starts; a later-started refresh therefore has a higher one.
        sequence = self._begin_refresh_flight(sweep=True)
        try:
            if generation.closed:
                return ProviderModelRefreshResult()
            generation.active_leases += 1
            generation.drained.clear()
            discovery = ProviderModelDiscovery(
                generation.settings,
                generation.runtime.resolve_provider,
                self._model_cache,
                self._connected_provider_ids(),
                quiet=quiet,
            )
            fetched = await discovery.fetch_model_lists(
                discovery.sweep_provider_ids(
                    only_missing=only_missing, skip_provider_ids=skip_provider_ids
                )
            )
            # F-ST-7b: a refreshed task abandoned at the stop deadline may
            # still land its fetch after the configuration was replaced (or
            # while the runtime is closing). Its lease kept the generation out
            # of cleanup, so nothing it touched was closed underneath it --
            # but a retired or closing generation's results are not published:
            # the replacement has already chosen which providers are available
            # and cleanup is about to close this generation's clients.
            if (
                generation.retired
                or self._current is not generation
                or self._closing
                or self._closed
            ):
                logger.debug(
                    "Provider model discovery results discarded: the "
                    "generation was retired while the sweep was finishing"
                )
                return ProviderModelRefreshResult()
            return await self._publish_fetched_generation(
                generation, discovery, fetched, sequence=sequence
            )
        finally:
            self._end_refresh_flight(sequence)
            await self._release(generation)

    async def _publish_fetched_generation(
        self,
        generation: _ProviderGeneration,
        discovery: ProviderModelDiscovery,
        fetched: FetchedModelLists,
        *,
        sequence: int | None = None,
    ) -> ProviderModelRefreshResult:
        """Cache, record, publish and store one sweep's fetched listings.

        The replacement-critical section of a sweep (F-ST-7a): the periodic
        tick calls it under ``_replace_lock`` after checking its generation is
        still current; the manual/background paths call it from
        ``_refresh_generation`` exactly where they always did.

        R10: ``sequence`` is the refresh sequence assigned when this sweep's
        fetch started. Each provider's outcome is accepted only when no
        later-started refresh already published that provider; a result whose
        every provider was superseded is not recorded, published or stored.
        ``None`` -- a direct call outside any refresh -- applies no ordering.
        """

        if fetched.outcomes:
            accept = (
                None if sequence is None else self._refresh_publish_acceptor(sequence)
            )
            result = await discovery.cache_fetched_model_lists(
                fetched, accept_provider=accept
            )
            if (
                accept is not None
                and not result.refreshed_provider_ids
                and not result.failed_provider_ids
            ):
                logger.debug(
                    "Provider model discovery results superseded: a newer "
                    "refresh published every provider in this sweep"
                )
                return result
        else:
            result = await discovery.cache_fetched_model_lists(fetched)
        self._last_refresh_at = time.time()
        self._catalogue_from_store = False
        self._record_discovery_results(result, at=self._last_refresh_at)
        await self._publish_model_catalog_async(
            "publishing the model catalogue (a discovery sweep)"
        )
        # Snapshot on the loop (R14): the worker must not iterate the shared
        # cache while an insert here can resize it. Both the catalogue and its
        # scope key come from the same loop-side moment.
        catalogues = self._model_cache.cached_model_infos_by_provider()
        scope_key = catalogue_scope_key(self._model_cache.cached_scope())
        # On a worker thread: a 1 MB document written under the event loop
        # is a stall on every configured provider's behalf, and nothing
        # waits for this.
        await asyncio.to_thread(
            self._store_catalogue,
            self._last_refresh_at,
            catalogues,
            scope_key,
        )
        # OpenRouter's live list rides on the sweep's cadence (7.84.0):
        # fetched in the background when due, never awaited here.
        self.schedule_openrouter_live_refresh(generation.settings)
        # So does LiteLLM's price table while its source is on (7.97.0).
        self.schedule_litellm_refresh(generation.settings)
        # And a keyed marketplace's market snapshot (7.109.0).
        self.schedule_market_snapshot_refresh(generation.settings)
        return result

    async def _refresh_generation_in_background(
        self,
        generation: _ProviderGeneration,
        *,
        only_missing: bool,
    ) -> None:
        try:
            await self._refresh_generation(generation, only_missing=only_missing)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Provider model discovery task failed: exc_type={}",
                type(exc).__name__,
            )

    async def _cancel_refresh(self) -> None:
        """Cancel the in-flight background sweep and wait for it to stop.

        Ownership first (F-ST-7b): the task holds its own generation lease
        for its whole run and releases it in its ``finally`` -- only after any
        in-flight provider construction has landed
        (``offload.resolve_provider_off_loop``) and only after the cancelled
        task has stopped here. So a task this method gives up waiting for is
        still leased: its generation cannot be cleaned up underneath it, and
        ``_refresh_generation`` discards its results if the generation was
        retired or the runtime is closing by the time its fetch lands.

        In ordinary operation (no stop requested) the wait has no timeout on
        purpose: waiting is what makes a replace deterministic, and there is no
        deadline to bound against. Once a stop has been requested, the wait is
        bounded by the shared teardown deadline; a task that outlives it is
        logged, and the lease it still holds keeps its generation unclosed, so
        ``close()`` reports the incomplete shutdown and stays retryable.
        """

        task = self._refresh_task
        self._refresh_task = None
        if task is None or task.done():
            return
        task.cancel()
        deadline = stop_deadline()
        if not deadline.requested:
            await asyncio.gather(task, return_exceptions=True)
            return
        done, _still_running = await asyncio.wait(
            {task}, timeout=deadline.teardown_remaining()
        )
        if task in done:
            if not task.cancelled():
                task.exception()
            return
        logger.warning(
            "Provider model discovery task did not stop within the graceful "
            "shutdown budget; its generation lease is still held."
        )

    async def _cancel_openrouter_live(self) -> None:
        task = self._openrouter_live_task
        self._openrouter_live_task = None
        if task is None or task.done():
            return
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async def _cancel_market_snapshot(self) -> None:
        task = self._market_task
        self._market_task = None
        if task is None or task.done():
            return
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async def _cancel_catalogue_publication(self) -> None:
        """Drop the queued follow-up and let the walk in flight finish.

        A walk interrupted between two harness files would leave the set half
        written, so this waits the run out rather than cancelling it: the
        queue's follow-up is cancelled, the current publication is finite and
        lock-free, and the next process republishes at startup anyway.
        """

        await self._catalogue_publications.close()

    async def _cancel_litellm(self) -> None:
        task = self._litellm_task
        self._litellm_task = None
        if task is None or task.done():
            return
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async def _cleanup_unpublished(self, runtime: ProviderRuntime) -> bool:
        self._unpublished.add(runtime)
        try:
            await runtime.cleanup()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Unpublished provider generation cleanup failed: exc_type={}",
                type(exc).__name__,
            )
            return False
        self._unpublished.discard(runtime)
        return True

    async def _retry_unpublished_cleanup(self) -> bool:
        all_closed = True
        for runtime in tuple(self._unpublished):
            if not await self._cleanup_unpublished(runtime):
                all_closed = False
        return all_closed

    async def _close_generation(
        self,
        generation: _ProviderGeneration,
        *,
        forced: bool,
    ) -> bool:
        if generation.closed:
            return True
        self._record_runtime_loop(generation)
        if (
            generation.active_leases != 0
            or generation.runtime.has_pending_constructions()
        ):
            # R04: a construction still in flight owns the generation until it
            # lands; closing now would close underneath a running worker.
            return False
        task = generation.cleanup_task
        if task is None:
            task = asyncio.create_task(
                self._run_generation_cleanup(generation, forced=forced),
                name=f"provider-generation-cleanup-{generation.generation_id}",
            )
            generation.cleanup_task = task
        return await asyncio.shield(task)

    def _carry_providers(
        self,
        previous: _ProviderGeneration,
        candidate: _ProviderGeneration,
        rebuild_provider_ids: frozenset[str] | None,
    ) -> tuple[str, ...] | None:
        """Hand every provider not being rebuilt to the new generation.

        Returns the carried ids, or ``None`` when nothing was attempted -- a
        full rebuild, asked for or fallen back to. Synchronous on purpose: the
        caller publishes the candidate on the very next line, and nothing can
        observe a half-carried runtime.
        """
        if rebuild_provider_ids is None:
            return None
        if candidate.settings is not previous.settings:
            logger.debug(
                "Scoped provider rebuild widened to a full one: the settings "
                "snapshot changed with it"
            )
            return None
        carried: list[str] = []
        for provider_id, provider in previous.runtime.cached_providers().items():
            if provider_id in rebuild_provider_ids:
                continue
            if not candidate.runtime.adopt(provider_id, provider):
                continue
            if previous.shared.get(provider_id) is not provider:
                previous.shared[provider_id] = provider
                self._holders[id(provider)] = self._holders.get(id(provider), 0) + 1
            candidate.shared[provider_id] = provider
            self._holders[id(provider)] = self._holders.get(id(provider), 0) + 1
            carried.append(provider_id)
        return tuple(carried)

    def _release_shared(self, generation: _ProviderGeneration) -> None:
        """Let go of carried objects some other live generation still holds.

        Runs at the top of a generation's cleanup, before its first await, so
        two generations closing concurrently (a shutdown) cannot both decide
        the other one will close an object. Every holder but the last detaches
        the object from its runtime without closing it; the last holder keeps
        it, and its own ``runtime.cleanup()`` closes it -- exactly once. A
        retired generation still leased when a newer one closes therefore
        keeps a live client, whichever of them finishes first.
        """
        for provider_id, provider in generation.shared.items():
            key = id(provider)
            remaining = self._holders.get(key, 1) - 1
            if remaining > 0:
                self._holders[key] = remaining
                generation.runtime.detach(provider_id, provider)
            else:
                self._holders.pop(key, None)
        generation.shared.clear()

    async def _run_generation_cleanup(
        self,
        generation: _ProviderGeneration,
        *,
        forced: bool,
    ) -> bool:
        task = asyncio.current_task()
        try:
            self._release_shared(generation)
            try:
                await generation.runtime.cleanup()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Provider generation cleanup failed: generation_id={} exc_type={}",
                    generation.generation_id,
                    type(exc).__name__,
                )
                return False

            generation.closed = True
            self._retired.pop(generation.generation_id, None)
            trace_event(
                stage="runtime",
                event="provider_generation.closed",
                source="runtime",
                generation_id=generation.generation_id,
                active_leases=generation.active_leases,
                forced=forced,
                outcome="ok",
            )
            return True
        finally:
            if not generation.closed and generation.cleanup_task is task:
                generation.cleanup_task = None

    @staticmethod
    def _trace_published(
        generation: _ProviderGeneration,
        *,
        previous: _ProviderGeneration | None,
        reason: str,
        rebuilt: frozenset[str] | None = None,
        carried: tuple[str, ...] | None = None,
    ) -> None:
        # A full rebuild's row is the row it always was; only a scoped one
        # says what it rebuilt and what it kept.
        scope: dict[str, object] = {}
        if rebuilt is not None:
            scope["rebuilt_provider_ids"] = sorted(rebuilt)
            scope["carried_provider_ids"] = None if carried is None else sorted(carried)
        trace_event(
            stage="runtime",
            event="provider_generation.published",
            source="runtime",
            generation_id=generation.generation_id,
            previous_generation_id=(
                previous.generation_id if previous is not None else None
            ),
            reason=reason,
            **scope,
        )

    @staticmethod
    def _trace_retired(generation: _ProviderGeneration, *, reason: str) -> None:
        trace_event(
            stage="runtime",
            event="provider_generation.retired",
            source="runtime",
            generation_id=generation.generation_id,
            active_leases=generation.active_leases,
            reason=reason,
        )


def _install_credential_digests(settings: Settings) -> None:
    """Hand the wire-body redactor the digests of this generation's credentials.

    ``core.wire_capture`` may not import ``config``, and must not hold a secret
    in memory in any case, so the values are hashed here and only the digests
    cross the boundary. Never fatal: redaction is a safety net, and a net that
    could refuse a configuration change would be a worse defect than the leak
    it prevents.
    """
    try:
        values = list(configured_credential_values(settings))
        # Custom providers keep their keys in ``custom_providers.json`` rather
        # than in ``Settings``, so the catalogue walk above cannot see them --
        # and a custom gateway's key is exactly the case shape rules can never
        # cover, since it may be any string at all.
        for entry in get_provider_registry().list_custom():
            values.extend(entry.api_keys)
        install_credential_digests(values)
    except Exception as exc:
        logger.debug("Credential digest install skipped: {}", type(exc).__name__)


def _iso_instant(epoch_seconds: float) -> str | None:
    """Epoch seconds as an ISO-8601 UTC instant, or ``None`` if unreadable."""

    try:
        return datetime.fromtimestamp(epoch_seconds, UTC).isoformat()
    except OverflowError, OSError, ValueError:
        return None
