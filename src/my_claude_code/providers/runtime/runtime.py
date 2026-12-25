"""One closable generation of lazily constructed provider clients."""

import asyncio
import contextlib
import threading
from collections.abc import Callable, MutableMapping

from loguru import logger

from my_claude_code.config.settings import Settings
from my_claude_code.providers.base import BaseProvider

from .factory import create_provider


class ProviderRuntime:
    """Own provider instances for one immutable settings snapshot."""

    def __init__(
        self,
        settings: Settings,
        providers: MutableMapping[str, BaseProvider] | None = None,
    ) -> None:
        self.settings = settings
        self._providers = providers if providers is not None else {}
        # R09: construction can run in a worker thread (discovery, the
        # configured-model validator) while the event loop resolves the same
        # or another provider for a request. One construction flight per
        # provider id: a second caller for the SAME id waits for the one
        # building it (never two clients for one id, one of which no
        # generation holds and cleanup could never close), while a different
        # id takes its own flight and never waits on this one. This lock
        # guards the flights table and the lifecycle state below only -- it is
        # never held across create_provider or an await, so an unrelated
        # provider's slow constructor can neither block the loop nor another
        # provider's construction.
        self._construction_lock = threading.Lock()
        self._flights: dict[str, threading.Lock] = {}
        # R04: ownership of an in-flight construction outlives the awaiting
        # coroutine. ``_pending_constructions`` counts the worker flights
        # registered by ``resolve_provider_off_loop`` before submitting them;
        # the generation's lease is not released and cleanup does not run
        # underneath them until the last flight lands. ``_closed`` is set when
        # cleanup starts: a provider built after that is never published into
        # ``_providers`` and is closed exactly once by the late closer on the
        # event loop that owns this runtime.
        self._closed = False
        self._pending_constructions = 0
        self._late_arrivals: list[BaseProvider] = []
        self._late_close_task: asyncio.Task[None] | None = None
        self._construction_loop: asyncio.AbstractEventLoop | None = None
        self._construction_settled: Callable[[], None] | None = None

    def _ensure_construction_state(self) -> None:
        """Create the construction state on a subclass that skipped ``__init__``.

        Test doubles that override ``resolve_provider``/``cleanup`` without
        calling ``super().__init__`` still inherit these methods; they start
        with the same idle lifecycle as a real runtime.
        """
        if getattr(self, "_construction_lock", None) is None:
            self._construction_lock = threading.Lock()
            self._flights = {}
            self._closed = False
            self._pending_constructions = 0
            self._late_arrivals = []
            self._late_close_task = None
            self._construction_loop = None
            self._construction_settled = None

    def record_event_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Remember the loop that owns this runtime (R04).

        Called by the generation owner on the loop. A landing construction that
        leaves no flight pending notifies the owner's listener through this
        loop (``_settle_construction``), so the listener always runs on the
        loop thread even though the worker that landed ran on its own thread.
        """
        self._ensure_construction_state()
        with self._construction_lock:
            self._construction_loop = loop

    def _settle_construction(self) -> None:
        """Settle one in-flight construction; notify the owner when none remain.

        R04: the worker's own ``finally``. When the last flight lands the
        listener is dispatched on the recorded event loop thread; with no loop
        recorded (a synchronous, loop-less use) it is called in place.
        """
        self._ensure_construction_state()
        listener: Callable[[], None] | None = None
        loop: asyncio.AbstractEventLoop | None = None
        with self._construction_lock:
            if self._pending_constructions > 0:
                self._pending_constructions -= 1
            if self._pending_constructions == 0:
                listener = self._construction_settled
                loop = self._construction_loop
        if listener is None:
            return
        if loop is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(listener)
                return
        listener()

    def pending_construction_count(self) -> int:
        """How many worker construction flights are still in flight (R04)."""
        self._ensure_construction_state()
        with self._construction_lock:
            return self._pending_constructions

    def has_pending_constructions(self) -> bool:
        """Whether any worker construction flight has not landed yet (R04)."""
        return self.pending_construction_count() > 0

    def set_construction_settled_listener(
        self, listener: Callable[[], None] | None
    ) -> None:
        """Install the generation owner's callback for a landing flight (R04)."""
        self._ensure_construction_state()
        with self._construction_lock:
            self._construction_settled = listener

    def is_cached(self, provider_id: str) -> bool:
        """Return whether a provider for this id is already cached."""
        return provider_id in self._providers

    def resolve_provider(self, provider_id: str) -> BaseProvider:
        """Return an existing provider or create it lazily (one flight per id).

        R04: a cache miss registers an in-flight construction before it starts
        and settles it in the ``finally``, whichever thread called it. While one
        is pending the generation's lease is not released and cleanup does not
        run; a construction that lands on a runtime whose cleanup has begun is
        never published and is closed by the late closer (``_publish_provider``).
        """
        provider = self._providers.get(provider_id)
        if provider is not None:
            return provider
        self._ensure_construction_state()
        with self._construction_lock:
            if self._closed:
                # R04: a closed generation never starts a construction it has
                # no way left to close.
                raise RuntimeError(
                    f"Provider runtime is closed; {provider_id!r} was not constructed."
                )
            self._pending_constructions += 1
        try:
            flight = self._construction_flight(provider_id)
            with flight:
                # Another caller on the same flight may just have built it.
                provider = self._providers.get(provider_id)
                if provider is not None:
                    return provider
                built = create_provider(provider_id, self.settings)
                return self._publish_provider(provider_id, built)
        finally:
            self._settle_construction()

    def _publish_provider(self, provider_id: str, built: BaseProvider) -> BaseProvider:
        """Publish a just-built provider, or close it late on a closed runtime.

        R04: cleanup may have started while this construction was in flight (a
        worker that outlived its generation). Such a provider is never
        published into ``_providers`` -- the closed generation never mutates
        afterwards -- and is handed to the async late closer, which closes it
        exactly once on the loop that owns this runtime.
        """
        late_loop: asyncio.AbstractEventLoop | None = None
        with self._construction_lock:
            if self._closed:
                self._late_arrivals.append(built)
                late_loop = self._construction_loop
            else:
                self._providers[provider_id] = built
                return built
        if late_loop is not None and not late_loop.is_closed():
            with contextlib.suppress(RuntimeError):
                late_loop.call_soon_threadsafe(self._schedule_late_close)
        raise RuntimeError(
            f"Provider runtime is closed; {provider_id!r} was constructed late "
            "and will be closed."
        )

    def _construction_flight(self, provider_id: str) -> threading.Lock:
        """The one flight lock for this provider id, created under the guard.

        Kept for the runtime's lifetime: a waiter may still hold a reference
        to a flight's lock, so removing the entry could let a third caller
        build the same provider twice, one of them orphaned. The table is
        bounded by the provider ids this generation ever resolves.
        """
        with self._construction_lock:
            flight = self._flights.get(provider_id)
            if flight is None:
                flight = threading.Lock()
                self._flights[provider_id] = flight
            return flight

    def _schedule_late_close(self) -> None:
        """Start the one background closer for providers that landed late (R04)."""
        if self._late_close_task is not None and not self._late_close_task.done():
            return
        self._late_close_task = asyncio.get_running_loop().create_task(
            self._close_late_arrivals(), name="mcc-provider-late-close"
        )

    async def _close_late_arrivals(self) -> None:
        """Close, exactly once, every provider constructed after cleanup began."""
        errors = await self._drain_late_arrivals()
        if errors:
            logger.warning(
                "Late provider construction cleanup failed: count={}", len(errors)
            )

    async def _drain_late_arrivals(self) -> list[Exception]:
        """Close claimed late arrivals; failed ones are kept for a retry."""
        errors: list[Exception] = []
        failed: list[BaseProvider] = []
        while True:
            with self._construction_lock:
                if not self._late_arrivals:
                    break
                provider = self._late_arrivals.pop(0)
            try:
                await provider.cleanup()
            except asyncio.CancelledError:
                with self._construction_lock:
                    self._late_arrivals.insert(0, provider)
                    self._late_arrivals.extend(failed)
                raise
            except Exception as exc:
                failed.append(provider)
                errors.append(exc)
        if failed:
            with self._construction_lock:
                self._late_arrivals.extend(failed)
        return errors

    def cached_providers(self) -> dict[str, BaseProvider]:
        """A snapshot of every provider this generation holds right now."""
        return dict(self._providers)

    def adopt(self, provider_id: str, provider: BaseProvider) -> bool:
        """Hold a provider another generation already built, unless one is here.

        How a proxy-chain save keeps every *other* provider's object -- its
        client, its credential pool and its benches -- across a generation
        replace (7.55.0). Returns whether the object was taken: an id this
        runtime already holds keeps what it has, so a runtime a factory
        pre-populated is never overridden and nothing it built is orphaned.
        """
        if provider_id in self._providers:
            return False
        self._providers[provider_id] = provider
        return True

    def detach(self, provider_id: str, provider: BaseProvider) -> bool:
        """Stop holding ``provider`` without closing it.

        For an object another live generation still holds: the one that holds
        it last is the one whose :meth:`cleanup` closes it. Only the exact
        object is detached, so a same-id provider this runtime built for
        itself is never let go by mistake.
        """
        if self._providers.get(provider_id) is not provider:
            return False
        del self._providers[provider_id]
        return True

    async def cleanup(self) -> None:
        """Release every provider client constructed by this generation.

        R04: the runtime is marked closed before the first await, so a worker
        that lands from here on is never published into ``_providers`` (the
        closed generation is not mutated afterwards) and is closed by the late
        closer, exactly once. A provider already held is closed once and
        popped; one whose cleanup raises stays held so a retried cleanup can
        try it again.
        """
        self._ensure_construction_state()
        with self._construction_lock:
            self._closed = True
            self._construction_loop = asyncio.get_running_loop()
        errors: list[Exception] = []
        for provider_id, provider in list(self._providers.items()):
            try:
                await provider.cleanup()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                errors.append(exc)
            else:
                self._providers.pop(provider_id, None)
        errors.extend(await self._drain_late_arrivals())
        if len(errors) == 1:
            raise errors[0]
        if len(errors) > 1:
            raise ExceptionGroup("One or more provider cleanups failed", errors)
