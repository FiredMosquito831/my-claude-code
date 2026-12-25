"""One closable generation of lazily constructed provider clients."""

import asyncio
import threading
from collections.abc import MutableMapping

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
        # guards the flights table only -- it is never held across
        # create_provider, so an unrelated provider's slow constructor can
        # neither block the loop nor another provider's construction.
        self._construction_lock = threading.Lock()
        self._flights: dict[str, threading.Lock] = {}

    def is_cached(self, provider_id: str) -> bool:
        """Return whether a provider for this id is already cached."""
        return provider_id in self._providers

    def resolve_provider(self, provider_id: str) -> BaseProvider:
        """Return an existing provider or create it lazily (one flight per id)."""
        provider = self._providers.get(provider_id)
        if provider is not None:
            return provider
        flight = self._construction_flight(provider_id)
        with flight:
            # Another caller on the same flight may just have built it.
            provider = self._providers.get(provider_id)
            if provider is not None:
                return provider
            built = create_provider(provider_id, self.settings)
            self._providers[provider_id] = built
            return built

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
        """Release every provider client constructed by this generation."""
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
        if len(errors) == 1:
            raise errors[0]
        if len(errors) > 1:
            raise ExceptionGroup("One or more provider cleanups failed", errors)
