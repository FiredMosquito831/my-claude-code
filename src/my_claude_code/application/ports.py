"""Typed capabilities consumed by application use cases."""

from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from my_claude_code.config.settings import Settings
from my_claude_code.core.anthropic import MessagesRequest
from my_claude_code.core.model_ids import ResolutionTier
from my_claude_code.core.reasoning import ReasoningDialect, ReasoningPolicy

from .litellm_model_map import LiteLLMCatalogue
from .model_knowledge import PublishedRow
from .model_metadata import (
    DeclaredModalities,
    ModelReasoningCapability,
    ProviderModelInfo,
)
from .openrouter_live import LiveCatalogue


class ProviderPort(Protocol):
    """Minimal provider capability required to execute one request."""

    @property
    def credential_label(self) -> str | None:
        """Masked label of the credential in use, or ``None`` if per-request."""
        ...

    def throttle_remaining(self, model: str | None = None) -> float:
        """Seconds this provider is in rate-limit cooldown for, 0 when free.

        Routing reads this so a chain can step over a provider that is only
        going to sleep inside its own limiter. Every provider reports it
        already; nothing above the provider layer used to look.

        ``model`` narrows the question to one model, because a pooled
        provider's 429 is scoped to the (key, model) pair. Providers with a
        single credential and one limiter ignore it; omitting it asks for the
        provider's best case over all models.
        """
        ...

    def preflight_stream(
        self,
        request: MessagesRequest,
        *,
        reasoning: ReasoningPolicy,
    ) -> None: ...

    def stream_response(
        self,
        request: MessagesRequest,
        *,
        input_tokens: int,
        request_id: str,
        reasoning: ReasoningPolicy,
    ) -> AsyncIterator[str]: ...


@runtime_checkable
class PooledCredentialPort(Protocol):
    """A provider that serves one request from a pool of credentials.

    Kept separate from :class:`ProviderPort` on purpose: only a rotating
    provider can answer either question, and every single-credential provider
    would otherwise have to grow two methods it can say nothing about. The
    executor asks with ``isinstance`` and does nothing when the answer is no,
    which is the same "skip the probe" branch a provider with no configured
    route already takes.
    """

    def stream_on_credential(
        self,
        key_index: int,
        request: MessagesRequest,
        input_tokens: int = 0,
        *,
        request_id: str | None = None,
        reasoning: ReasoningPolicy = ...,
    ) -> AsyncIterator[str]:
        """Stream one request on one named credential, bypassing selection."""
        ...

    async def escalate_model_bench_to_key(
        self, key_index: int, model: str, retry_after: float | None
    ) -> bool:
        """Promote a (key, model) bench to a whole-key cooldown."""
        ...


@runtime_checkable
class KeyHealthPort(Protocol):
    """A provider that exposes per-credential health snapshots."""

    def key_health(self) -> list[dict[str, Any]]:
        """Return per-key health rows for admin display."""
        ...


@dataclass(frozen=True, slots=True)
class MaskedExit:
    """Where one out-of-band request to a provider leaves this computer from.

    The Providers card's probes are not requests: nothing above them rotates,
    retries or falls back, so they cannot be handed a chain. They are handed one
    exit, picked by ``masked_exit_for`` from the chain real requests are built
    from.

    ``proxy`` is what the probe passes to ``httpx`` -- ``None`` or ``""`` is this
    computer's own address. ``label`` is the masked name of the chain entry that
    decided it, and ``None`` when no chain did (the static ``<PROVIDER>_PROXY``
    or the registry entry's proxy, the same value as before). ``refused`` is a
    sentence when nothing may carry the request: the caller sends nothing and
    shows it.
    """

    proxy: str | None
    label: str | None = None
    refused: str = ""


ProviderResolver = Callable[[str], ProviderPort]


class RequestRuntimeLease(Protocol):
    """One provider generation retained for a complete API response."""

    @property
    def generation_id(self) -> int: ...

    @property
    def settings(self) -> Settings: ...

    def is_provider_cached(self, provider_id: str) -> bool: ...

    def resolve_provider(self, provider_id: str) -> ProviderPort: ...

    async def release(self) -> None: ...

    async def __aenter__(self) -> RequestRuntimeLease: ...

    async def __aexit__(self, *_exc: object) -> None: ...


@dataclass(frozen=True, slots=True)
class CatalogueSnapshotInputs:
    """The runtime facts a resolved-catalogue snapshot keys on (8.21.0).

    Both halves are revisions, never a clock: ``generation_id`` moves when a
    settings apply replaces the provider generation, and
    ``model_cache_revision`` moves when a discovery sweep rewrites the stored
    provider metadata. ``models_dev_generation`` is the index file's own
    ``(mtime_ns, size)``, because a refreshed models.dev index changes the
    ladder's answers with no provider publish at all.

    Defined here rather than beside the snapshot because
    ``application.catalogue_snapshot`` imports ``application.catalogue_model``,
    which imports this module; a dataclass the port itself returns is the only
    place that keeps the import graph acyclic.
    """

    generation_id: int
    model_cache_revision: int
    models_dev_generation: tuple[int, int] | None = None


class RequestRuntimePort(Protocol):
    """Provider generation and model metadata required by application requests."""

    async def acquire(self) -> RequestRuntimeLease: ...

    def current_settings(self) -> Settings: ...

    def catalogue_snapshot_inputs(self) -> CatalogueSnapshotInputs: ...

    def cached_model_supports_thinking(
        self, provider_id: str, model_id: str
    ) -> bool | None: ...

    def cached_model_supports_vision(
        self, provider_id: str, model_id: str
    ) -> bool | None: ...

    def model_reasoning_capability(
        self, provider_id: str, model_id: str
    ) -> ModelReasoningCapability | None: ...

    def model_reasoning_dialect(
        self, provider_id: str, model_id: str
    ) -> ReasoningDialect | None: ...

    def model_output_limit(self, provider_id: str, model_id: str) -> int | None: ...

    def model_context_length(self, provider_id: str, model_id: str) -> int | None: ...

    def model_context_length_tiered(
        self, provider_id: str, model_id: str
    ) -> tuple[int | None, ResolutionTier | None]: ...

    def model_vision_tiered(
        self, provider_id: str, model_id: str
    ) -> tuple[bool | None, ResolutionTier | None]: ...

    def model_tool_call_tiered(
        self, provider_id: str, model_id: str
    ) -> tuple[bool | None, ResolutionTier | None]: ...

    def model_prices_tiered(
        self, provider_id: str, model_id: str
    ) -> dict[str, tuple[float | None, ResolutionTier | None]]: ...

    def model_modalities_lookup(
        self,
    ) -> Callable[
        [str, str], tuple[DeclaredModalities | None, ResolutionTier | None]
    ]: ...

    def model_kind_words_lookup(
        self,
    ) -> Callable[[str, str], tuple[tuple[str, ...] | None, ResolutionTier | None]]: ...

    def openrouter_live_catalogue(self) -> LiveCatalogue | None: ...

    def litellm_model_catalogue(self) -> LiteLLMCatalogue | None: ...

    def model_can_reason_tiered(
        self, provider_id: str, model_id: str
    ) -> tuple[bool | None, ResolutionTier | None]: ...

    def cached_prefixed_model_infos(self) -> tuple[ProviderModelInfo, ...]: ...

    def model_published_rows(
        self, provider_id: str, model_id: str, openrouter_ids: Sequence[str]
    ) -> tuple[PublishedRow, ...]:
        """The rows the "Everything known" view shows beside the record (7.86.0).

        The provider's own row as stored beside the catalogue, the OpenRouter
        live rows for ``openrouter_ids``, and LiteLLM's entries while LiteLLM
        pricing is on -- verbatim, scrubbed of anything credential-shaped.
        Read on a worker thread, on demand; nothing else reads them.
        """
        ...


@dataclass(frozen=True, slots=True)
class StopResult:
    """Implementation-neutral result retaining the existing ``/stop`` variants."""

    cancelled_count: int | None = None
    source: str | None = None


class TaskController(Protocol):
    """Stop managed work without exposing messaging or CLI resources."""

    async def stop_all(self) -> StopResult | None: ...


class AnthropicOAuthTokensPort(Protocol):
    """Read-only view of stored Anthropic subscription OAuth tokens."""

    access_token: str
    refresh_token: str
    expires_at: int | None
    subscription_type: str | None
    refresh_token_expires_at: int | None
    rate_limit_tier: str | None
    scopes: Sequence[str]
    source: str

    @property
    def has_refresh_token(self) -> bool: ...

    def is_expired(self) -> bool: ...


class AnthropicAccountRecordPort(Protocol):
    """Read-only view of one managed Anthropic OAuth account record."""

    id: str
    tokens: Any
    is_shared: bool
    origin: str
    origin_path: str
    write_back: bool
    pending_write_back: bool
    owns_a_source_file: bool
    ordinal: int


class ChatGPTAccountRecordPort(Protocol):
    """Read-only view of one managed ChatGPT OAuth account record."""

    id: str
    tokens: Mapping[str, Any]
    is_shared: bool
    origin: str
    origin_path: str
    write_back: bool
    pending_write_back: bool
    owns_a_source_file: bool
    ordinal: int
