"""LiteLLM's model map as one more rung of the kind and display ladders (7.85.0).

LiteLLM's ``model_prices_and_context_window.json`` -- decoupled behind
``MODEL_METADATA_LITELLM_ENABLED`` (on by default per USER DECISIONS
2026-12-26, Obj 1 Q2), sharing one cached download with
``COST_SOURCE_LITELLM_ENABLED`` -- states far more than prices: what each
model accepts and produces (``supported_modalities`` /
``supported_output_modalities``), its ``mode``, its endpoints
(``supported_endpoints``), lifecycle dates and successors
(``deprecation_date``, ``deprecation_source``, ``successor_model``), token and
rate limits (``max_input_tokens``, ``max_output_tokens``, ``rpm``, ``tpm``),
vector dimensions (``output_vector_size``), regions, audio formats,
``prompt_cache_min_tokens``, vendor doc ``source``, ``alias_of``, the full
``supports_*`` boolean matrix, reasoning fields, dialect hints, and extended
unit/tier/schedule pricing.

This module is the rung's vocabulary and placement rules and nothing else --
no I/O: ``providers/runtime/litellm_prices.py`` reads the file and matches an
entry with exact/alias ``LITELLM_PROVIDER_ALIASES`` isolation (IV.24). A
consumer handed ``None`` produces exactly what it produced before.

Where it sits (USER DECISIONS 2026-12-26, Obj 1 Q1, IV.18):

* Immediately **after** live provider ``/models`` (tiers 0-2) and the
  provider's own ``models.dev`` bucket (tiers 3-4);
* Immediately **before** OpenRouter's reference list (tiers 5-6 / live) and
  the cross-provider vote (tiers 7-10).

**Never routing, never billing.** Pricing reads LiteLLM through its own
rate-card walk gated solely on ``COST_SOURCE_LITELLM_ENABLED``; nothing here
alters request routing or request billing.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from my_claude_code.application.model_metadata import DeclaredModalities
from my_claude_code.core.model_ids import ResolutionTier

#: The badge a value from this rung carries on the Models page.
LITELLM_SOURCE = "litellm"
LITELLM_SOURCE_LABEL = "LiteLLM model map"

LITELLM_NOTE = (
    "From LiteLLM's model map (exact/alias provider match). Shown here and "
    "in catalogues only; routing and billing read their own toggles."
)


@dataclass(frozen=True, slots=True)
class LiteLLMStatement[T]:
    """One thing LiteLLM states about a model, and the entry that stated it."""

    value: T
    #: The LiteLLM key that stated it (``novita/deepseek/deepseek-v3``).
    key: str
    #: How that key met the routed id, in the pricing walk's own words
    #: (``prefixed key``, ``cross_provider_exact`` ...).
    match: str

    @property
    def tier_label(self) -> str:
        """``"LiteLLM, prefixed key (novita/x)"``: the badge's rung line."""

        return f"LiteLLM, {self.match} ({self.key})"


@dataclass(frozen=True, slots=True)
class LiteLLMReasoning:
    """Reasoning metadata published by LiteLLM for one model entry."""

    effort_levels: tuple[str, ...] = ()
    default_effort: str | None = None
    mandatory: bool | None = None
    default_enabled: bool | None = None
    adaptive_thinking: bool | None = None
    effort_flags: Mapping[str, bool] = field(default_factory=dict)
    contexts: tuple[str, ...] = ()
    modes: tuple[str, ...] = ()
    between_tools_thinking: bool | None = None
    thinking_cache_preservation: bool | None = None
    persistent_reasoning: bool | None = None
    effort_ceiling: str | None = None

    def to_sidecar(self) -> dict[str, Any]:
        """Return a compact JSON-serializable dict of populated fields."""

        out: dict[str, Any] = {}
        if self.effort_levels:
            out["effort_levels"] = list(self.effort_levels)
        if self.default_effort is not None:
            out["default_effort"] = self.default_effort
        if self.mandatory is not None:
            out["mandatory"] = self.mandatory
        if self.default_enabled is not None:
            out["default_enabled"] = self.default_enabled
        if self.adaptive_thinking is not None:
            out["adaptive_thinking"] = self.adaptive_thinking
        if self.effort_flags:
            out["effort_flags"] = dict(self.effort_flags)
        if self.contexts:
            out["contexts"] = list(self.contexts)
        if self.modes:
            out["modes"] = list(self.modes)
        if self.between_tools_thinking is not None:
            out["between_tools_thinking"] = self.between_tools_thinking
        if self.thinking_cache_preservation is not None:
            out["thinking_cache_preservation"] = self.thinking_cache_preservation
        if self.persistent_reasoning is not None:
            out["persistent_reasoning"] = self.persistent_reasoning
        if self.effort_ceiling is not None:
            out["effort_ceiling"] = self.effort_ceiling
        return out


@dataclass(frozen=True, slots=True)
class LiteLLMModel:
    """What LiteLLM's map states about one routed model. ``None`` = not stated.

    Each field comes from the first matching entry that states it, in the
    pricing walk's order. ``modalities`` holds both halves from ONE entry or
    nothing; ``words`` is one entry's ``mode`` followed by its endpoints, the
    coarse kind statement, exactly as the provider's own type-then-endpoints
    words are read. Extended fields live in optional non-canonical statements
    so callers that omit them stay compact and byte-identical.
    """

    modalities: LiteLLMStatement[DeclaredModalities] | None = None
    words: LiteLLMStatement[tuple[str, ...]] | None = None
    endpoints: LiteLLMStatement[tuple[str, ...]] | None = None
    deprecation_date: LiteLLMStatement[str] | None = None
    max_input_tokens: LiteLLMStatement[int] | None = None
    max_output_tokens: LiteLLMStatement[int] | None = None
    replacement_model_id: LiteLLMStatement[str] | None = None
    deprecation_source: LiteLLMStatement[str] | None = None
    embedding_dimensions: LiteLLMStatement[int] | None = None
    prompt_cache_min_tokens: LiteLLMStatement[int] | None = None
    supported_regions: LiteLLMStatement[tuple[str, ...]] | None = None
    supported_audio_formats: LiteLLMStatement[tuple[str, ...]] | None = None
    source_url: LiteLLMStatement[str] | None = None
    alias_of: LiteLLMStatement[str] | None = None
    rpm: LiteLLMStatement[int] | None = None
    tpm: LiteLLMStatement[int] | None = None
    capability_flags: LiteLLMStatement[Mapping[str, bool]] | None = None
    reasoning: LiteLLMStatement[LiteLLMReasoning] | None = None
    dialect_hints: LiteLLMStatement[Mapping[str, Any]] | None = None
    pricing_extended: LiteLLMStatement[Mapping[str, Any]] | None = None

    def capability_flag(self, name: str) -> bool | None:
        """Strict tri-state lookup for a normalized capability flag."""

        if self.capability_flags is None:
            return None
        value = self.capability_flags.value.get(name)
        return value if isinstance(value, bool) else None


def litellm_wins_field(
    existing: object,
    existing_tier: ResolutionTier | int | None,
    candidate: object,
) -> bool:
    """Whether LiteLLM's exact/alias answer fills or precedes tiers 5-10.

    Returns ``True`` when ``candidate`` is not ``None`` and either nothing
    above answered (``existing is None``), or the existing answer came from
    OpenRouter reference (tiers 5-6) or cross-provider voting (tiers 7-10).
    Provider statements (tiers 0-2, or non-``None`` with no tier) and a
    provider's own ``models.dev`` bucket (tiers 3-4) are NEVER overwritten.
    """

    if candidate is None:
        return False
    if existing is None:
        return True
    return existing_tier is not None and int(existing_tier) >= int(
        ResolutionTier.OPENROUTER_EXACT
    )


def litellm_metadata_sidecar(model: LiteLLMModel) -> dict[str, Any] | None:
    """Build the compact non-canonical ``litellm_metadata`` inspector sidecar.

    Returns ``None`` when the model carries no extended metadata beyond the
    original 7.85.0 fields. Every extended pricing value is kept verbatim in
    LiteLLM's published unit (never multiplied by ``1e6``).
    """

    out: dict[str, Any] = {}
    if model.max_input_tokens is not None:
        out["max_input_tokens"] = model.max_input_tokens.value
    if model.max_output_tokens is not None:
        out["max_output_tokens"] = model.max_output_tokens.value
    if model.replacement_model_id is not None:
        out["replacement_model_id"] = model.replacement_model_id.value
    if model.deprecation_source is not None:
        out["deprecation_source"] = model.deprecation_source.value
    if model.embedding_dimensions is not None:
        out["embedding_dimensions"] = model.embedding_dimensions.value
    if model.prompt_cache_min_tokens is not None:
        out["prompt_cache_min_tokens"] = model.prompt_cache_min_tokens.value
    if model.supported_regions is not None:
        out["supported_regions"] = list(model.supported_regions.value)
    if model.supported_audio_formats is not None:
        out["supported_audio_formats"] = list(model.supported_audio_formats.value)
    if model.source_url is not None:
        out["source_url"] = model.source_url.value
    if model.alias_of is not None:
        out["alias_of"] = model.alias_of.value
    if model.rpm is not None:
        out["rpm"] = model.rpm.value
    if model.tpm is not None:
        out["tpm"] = model.tpm.value
    if model.capability_flags is not None and model.capability_flags.value:
        out["capability_flags"] = dict(model.capability_flags.value)
    if model.reasoning is not None:
        reasoning_dict = model.reasoning.value.to_sidecar()
        if reasoning_dict:
            out["reasoning"] = reasoning_dict
    if model.dialect_hints is not None and model.dialect_hints.value:
        out["dialect_hints"] = dict(model.dialect_hints.value)
    if model.pricing_extended is not None and model.pricing_extended.value:
        out["pricing_extended"] = dict(model.pricing_extended.value)
    if not out:
        return None
    return {
        "canonical": False,
        "source": LITELLM_SOURCE,
        "source_label": LITELLM_SOURCE_LABEL,
        **out,
    }


type LiteLLMLookup = Callable[[str, str], LiteLLMModel | None]


@dataclass(frozen=True, slots=True)
class LiteLLMCatalogue:
    """One bound read of LiteLLM's stored map, like ``LiveCatalogue``.

    ``mark`` is the file's identity (``mtime_ns:size``), for a cache keyed on
    what a page was computed from.
    """

    mark: str
    lookup: LiteLLMLookup

    def __call__(self, provider_id: str, model_id: str) -> LiteLLMModel | None:
        return self.lookup(provider_id, model_id)


__all__ = [
    "LITELLM_NOTE",
    "LITELLM_SOURCE",
    "LITELLM_SOURCE_LABEL",
    "LiteLLMCatalogue",
    "LiteLLMLookup",
    "LiteLLMModel",
    "LiteLLMReasoning",
    "LiteLLMStatement",
    "litellm_metadata_sidecar",
    "litellm_wins_field",
]
