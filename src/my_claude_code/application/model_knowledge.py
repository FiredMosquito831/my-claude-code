"""Everything known about one model: the vocabulary of the view (7.86.0).

The metadata ladder reads each field off one rung -- the provider's own list,
OpenRouter's live list, models.dev's bucket, its OpenRouter copy, the
cross-provider vote, LiteLLM's map, a learned fact, an override, the vendor's
own client -- and keeps only the winner. The Models page's "Everything known"
view shows every rung's statement and every source's own row beside the value
the ladder used, loaded on demand for one model at a time.

This module is the shape those rows travel in between the runtime, which reads
the stored files, and the admin page, which assembles the view. No I/O, and
no consumer: nothing routes, lists, prices or caches on any of it.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from my_claude_code.core.model_ids import ResolutionTier

#: The provider's own list row, as stored beside the catalogue.
ROW_SOURCE_PROVIDER = "provider_list"
#: OpenRouter's live list, the row(s) the asking id met.
ROW_SOURCE_OPENROUTER_LIVE = "openrouter_live"
#: LiteLLM's map, the entries pricing's own walk meets (LiteLLM pricing on).
ROW_SOURCE_LITELLM = "litellm"

#: The three models.dev rungs, in the order the ladder reads them.
MODELS_DEV_RUNG_BUCKET = "bucket"
MODELS_DEV_RUNG_REFERENCE = "openrouter_copy"
MODELS_DEV_RUNG_VOTE = "vote"


@dataclass(frozen=True, slots=True)
class ModelDisplayFacts:
    """models.dev's four display facts for one model, each with its rung (7.85.0).

    ``(None, None)`` for a fact no rung states. ``deprecated`` is ``False``
    where models.dev lists the model as current, which is not a retirement.
    """

    release_date: tuple[str | None, ResolutionTier | None]
    knowledge_cutoff: tuple[str | None, ResolutionTier | None]
    description: tuple[str | None, ResolutionTier | None]
    deprecated: tuple[bool | None, ResolutionTier | None]


type ModelDisplayFactsLookup = Callable[[str, str], ModelDisplayFacts]


@dataclass(frozen=True, slots=True)
class ModelsDevStatement:
    """What one models.dev rung states about one field of one model (7.86.0).

    ``consulted`` is whether the ladder reads this rung for this provider at
    all: a provider with a models.dev bucket never reads outside it, so its
    OpenRouter-copy and vote statements are shown for completeness and are
    never an answer. ``reporters``/``agreement`` are the vote's sample (rows
    that stated the field at the rung that answered, and the share that
    agreed); ``None`` for a single-row rung.
    """

    rung: str
    tier: ResolutionTier
    value: Any
    consulted: bool = True
    reporters: int | None = None
    agreement: float | None = None


@dataclass(frozen=True, slots=True)
class ModelsDevRow:
    """One models.dev row a rung matched, verbatim (7.86.0)."""

    rung: str
    tier: ResolutionTier
    #: The models.dev provider id (bucket) the row is filed under.
    bucket: str
    #: The row's own id in that bucket.
    model_key: str
    row: Mapping[str, Any]
    consulted: bool = True


@dataclass(frozen=True, slots=True)
class ModelsDevKnowledge:
    """Every models.dev statement and row about one model (7.86.0)."""

    #: Whether models.dev has a bucket of this provider's own.
    has_bucket: bool
    #: When the bytes on disk were fetched, ISO-8601; ``None`` with no file.
    fetched_at: str | None
    statements: Mapping[str, tuple[ModelsDevStatement, ...]]
    rows: tuple[ModelsDevRow, ...]
    #: What :func:`enrich_model_infos` fills into the record at discovery --
    #: the provider-blind name match, own bucket first, field by field -- for
    #: the four fields it fills (``context_length``, ``input_price``,
    #: ``output_price``, ``supports_vision``). It records no rung, which is why
    #: the page says "provider /models or models.dev" for those fields.
    discovery_fill: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class PublishedRow:
    """One source's own row about one model, verbatim.

    ``key`` is the id the source files the row under (the provider's model
    id, an OpenRouter id, a LiteLLM key); ``match`` says how the asking id met
    it; ``as_of`` is when the source's copy was fetched or stored, ISO-8601.
    """

    source: str
    key: str
    row: Mapping[str, Any]
    match: str | None = None
    as_of: str | None = None


type PublishedRowsLookup = Callable[[str, str, Sequence[str]], tuple[PublishedRow, ...]]


__all__ = [
    "MODELS_DEV_RUNG_BUCKET",
    "MODELS_DEV_RUNG_REFERENCE",
    "MODELS_DEV_RUNG_VOTE",
    "ROW_SOURCE_LITELLM",
    "ROW_SOURCE_OPENROUTER_LIVE",
    "ROW_SOURCE_PROVIDER",
    "ModelDisplayFacts",
    "ModelDisplayFactsLookup",
    "ModelsDevKnowledge",
    "ModelsDevRow",
    "ModelsDevStatement",
    "PublishedRow",
    "PublishedRowsLookup",
]
