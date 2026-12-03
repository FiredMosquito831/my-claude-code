"""Payload construction for the admin Models page.

Three questions the dashboard could not answer before this module existed:

1. *Which models are shown, and why is this one missing?* Visibility is two
   glob lists (``core.model_visibility``), and an explicit model pick is just
   an exact-match pattern written into one of them. Nothing here invents a
   second store.
2. *What will actually be sent for this model?* Parameter overrides
   (``config.model_overrides``) have three states per parameter -- inherit,
   force-unset, force a value -- and the resolved answer is a merge of the
   provider row under the model row, decided per parameter.
3. *Where did MCC learn this model's limits?* Capability metadata is resolved
   from up to four layers of decreasing authority, and a value taken from the
   approximate cross-provider tier is a vote across same-named rows in *other*
   providers' buckets. That tier is why one gateway's free model is credited
   with a 1,048,576-token output limit off a single match. It must never look
   like a published number, so every field carries the tier it came from.

Read-only for capabilities; the visibility and override sections write through
the existing owners (``apply_admin_config`` and ``save_model_overrides``).
"""

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

from my_claude_code.api.marketplace_admin import marketplace_profile_update_problem
from my_claude_code.api.request_pricing import write_1h_price_statements
from my_claude_code.application.litellm_model_map import (
    LITELLM_SOURCE,
    LITELLM_SOURCE_LABEL,
    LiteLLMCatalogue,
    LiteLLMModel,
    LiteLLMStatement,
)
from my_claude_code.application.media.schemas import (
    SOURCE_LEARNED as MEDIA_SOURCE_LEARNED,
)
from my_claude_code.application.media.schemas import (
    SOURCE_OPERATOR as MEDIA_SOURCE_OPERATOR,
)
from my_claude_code.application.media.schemas import (
    SOURCE_PROVIDER_LIST as MEDIA_SOURCE_PROVIDER_LIST,
)
from my_claude_code.application.media.schemas import (
    known_field_lines,
)
from my_claude_code.application.model_kinds import (
    KIND_LABELS,
    KIND_SOURCE_LABELS,
    KIND_SOURCE_LITELLM_WORDS,
    KIND_SOURCE_MEDIA_RAIL,
    KIND_SOURCE_MODELS_DEV,
    KIND_SOURCE_OPENROUTER_LIVE,
    KIND_SOURCE_PROVIDER_LISTING,
    KIND_SOURCE_PROVIDER_WORDS,
    MODEL_KINDS,
    KindWordsLookup,
    ModalitiesLookup,
    ModelKind,
    ModelTypeLookup,
    declaration_words,
    kinds_from_modalities,
    kinds_from_words,
    live_kind_alternative,
    modalities_source,
    provider_first_modalities,
    provider_kind_words,
    refine_kinds_with_type,
    refine_kinds_with_words,
    resolve_model_kind,
)
from my_claude_code.application.model_knowledge import (
    MODELS_DEV_RUNG_BUCKET,
    MODELS_DEV_RUNG_REFERENCE,
    MODELS_DEV_RUNG_VOTE,
    ROW_SOURCE_LITELLM,
    ROW_SOURCE_OPENROUTER_LIVE,
    ROW_SOURCE_PROVIDER,
    ModelDisplayFacts,
    ModelDisplayFactsLookup,
    ModelsDevKnowledge,
    ModelsDevStatement,
    PublishedRow,
)
from my_claude_code.application.model_metadata import (
    DeclaredModalities,
    ModelListingEvidence,
    ModelListingProvenance,
    ModelReasoningCapability,
    ProviderModelDeclaration,
    ProviderModelInfo,
    ResponseSurface,
    ResponseSurfaceSource,
    declared_accepts_images,
)
from my_claude_code.application.openrouter_live import (
    LIVE_NOTE,
    LIVE_SOURCE,
    LIVE_SOURCE_LABEL,
    LiveCatalogue,
    LiveModel,
    live_fills_gap,
    live_wins_intrinsic,
)
from my_claude_code.config.constants import (
    PROMPT_CACHE_TTL_MAX_MINUTES,
    PROMPT_CACHE_TTL_MIN_MINUTES,
)
from my_claude_code.config.model_overrides import (
    ALLOWED_OVERRIDE_PARAMETERS,
    CONTEXT_LENGTH_OVERRIDE,
    MARKETPLACE_PROFILE_OVERRIDE,
    MAX_OUTPUT_TOKENS_OVERRIDE,
    OWNED_ELSEWHERE_PARAMETERS,
    PREFERENCE_OVERRIDE_PARAMETERS,
    PREFERRED_SURFACE_OVERRIDE,
    PROMPT_CACHE_TTL_OVERRIDE,
    REASONING_PREFERENCE_OVERRIDE,
    RESPONSE_SURFACE_OVERRIDE,
    ModelParameterOverrides,
    StatedContextLength,
    context_length_problem,
    current_model_overrides,
    model_ref_for,
    normalize_override_key,
    prompt_cache_ttl_problem,
)
from my_claude_code.config.model_refs import (
    ConfiguredChatModelRef,
    parse_model_name,
    parse_provider_type,
)
from my_claude_code.config.prompt_cache_lifetimes import (
    AUTOMATIC_PROMPT_CACHE,
    AUTOMATIC_PROMPT_CACHE_PROVIDERS,
    CHAT_PROVIDER_PROMPT_CACHE_FAMILY,
    MESSAGES_GATEWAY_PROMPT_CACHE_FAMILY,
    PROMPT_CACHE_LIFETIME_FAMILIES,
    PROVIDER_PROMPT_CACHE_FAMILY,
    UPSTREAM_ALIAS_PREFIX,
    UPSTREAM_PROMPT_CACHE_FAMILY,
    PromptCacheLifetimeFamily,
    chat_prompt_cache_family_id,
)
from my_claude_code.config.provider_catalog import PROVIDER_CATALOG
from my_claude_code.config.provider_registry import get_provider_registry
from my_claude_code.config.reasoning import ReasoningPreference
from my_claude_code.config.settings import Settings
from my_claude_code.core.client_family import ClientFamily
from my_claude_code.core.model_ids import ResolutionTier
from my_claude_code.core.model_visibility import (
    MODEL_PATTERN_SEPARATOR,
    ModelVisibility,
    is_glob,
)
from my_claude_code.core.reasoning import (
    AdaptiveExpression,
    ReasoningDialect,
    ReasoningDialectOrigin,
    ReasoningEffort,
    adaptive_expression,
    top_stated_effort,
)
from my_claude_code.core.tier_refs import TIER_PROMPT_CACHE_TTL_SETTINGS
from my_claude_code.core.wire_capture import redact_wire_value


def _default_uses_anthropic_messages(_model_id: str) -> bool:
    return False


COMMANDCODE_PROVIDER_ID = PROVIDER_CATALOG["commandcode"].provider_id


def _default_cached_http_endpoints(_provider_id: str, _model_id: str) -> Sequence[str]:
    return ()


def _default_cached_provider_http_endpoints(
    _provider_id: str, _model_ids: Sequence[str]
) -> Sequence[tuple[str, int]]:
    return ()


def _default_catalogue_discovered_surfaces(
    _provider_id: str, _model_id: str
) -> Sequence[Any]:
    return ()


def _default_catalogue_surface(_provider_id: str, _model_id: str) -> Any | None:
    return None


def _default_declared_surfaces_for(_provider_id: str) -> tuple[ResponseSurface, ...]:
    return ()


def _default_learned_effort_values(
    _words: tuple[str, ...],
) -> Sequence[tuple[str, str]]:
    return ()


def _default_learned_surface_last_confirmed(
    _provider_id: str, _model_id: str
) -> Any | None:
    return None


def _default_preferred_surface_refusal_time(
    _provider_id: str, _model_id: str, _surface: ResponseSurface
) -> Any | None:
    return None


def _default_surface_profile_for(_provider_id: str) -> Any | None:
    return None


def _default_cross_provider_match(_provider_id: str, _model_id: str) -> Any | None:
    return None


def _default_declared_modalities_lookup() -> ModalitiesLookup:
    return lambda _provider_id, _model_id: (None, None)


def _default_declared_modalities_tiered(
    _provider_id: str, _model_id: str
) -> tuple[DeclaredModalities | None, ResolutionTier | None]:
    return (None, None)


def _default_model_context_length_tiered(
    _provider_id: str, _model_id: str
) -> tuple[int | None, ResolutionTier | None]:
    return (None, None)


def _default_model_display_facts_lookup() -> ModelDisplayFactsLookup:
    empty = ModelDisplayFacts(
        release_date=(None, None),
        knowledge_cutoff=(None, None),
        description=(None, None),
        deprecated=(None, None),
    )
    return lambda _provider_id, _model_id: empty


def _default_model_output_limit_tiered(
    _provider_id: str, _model_id: str
) -> tuple[int | None, ResolutionTier | None]:
    return (None, None)


def _default_model_output_modalities_tiered(
    _provider_id: str, _model_id: str
) -> tuple[tuple[str, ...] | None, ResolutionTier | None]:
    return (None, None)


def _default_model_prices_tiered(
    _provider_id: str, _model_id: str
) -> dict[str, tuple[float | None, ResolutionTier | None]]:
    return {}


def _default_model_reasoning_capability_tiered(
    _provider_id: str, _model_id: str
) -> tuple[ModelReasoningCapability | None, Mapping[str, ResolutionTier]]:
    return (None, {})


def _default_model_tool_call_tiered(
    _provider_id: str, _model_id: str
) -> tuple[bool | None, ResolutionTier | None]:
    return (None, None)


def _default_model_vision_tiered(
    _provider_id: str, _model_id: str
) -> tuple[bool | None, ResolutionTier | None]:
    return (None, None)


def _default_models_dev_cache_path() -> Path:
    return Path("models-dev.json")


def _default_models_dev_describes_provider(_provider_id: str) -> bool:
    return False


def _default_models_dev_knowledge(
    _provider_id: str, _model_id: str
) -> ModelsDevKnowledge:
    return ModelsDevKnowledge(
        has_bucket=False,
        fetched_at=None,
        statements={},
        rows=(),
        discovery_fill={},
    )


def _default_models_dev_type_lookup() -> ModelTypeLookup:
    return lambda _provider_id, _model_id: (None, None)


commandcode_uses_anthropic_messages: Callable[[str], bool] = (
    _default_uses_anthropic_messages
)
CLIENT_FAMILY_ORDER: Mapping[Any, tuple[ResponseSurface, ...]] = {}
cached_declared_http_endpoints: Callable[[str, str], Sequence[str]] = (
    _default_cached_http_endpoints
)
cached_provider_http_endpoints: Callable[
    [str, Sequence[str]], Sequence[tuple[str, int]]
] = _default_cached_provider_http_endpoints
catalogue_discovered_surfaces: Callable[[str, str], Sequence[Any]] = (
    _default_catalogue_discovered_surfaces
)
catalogue_surface: Callable[[str, str], Any | None] = _default_catalogue_surface
declared_surfaces_for: Callable[[str], tuple[ResponseSurface, ...]] = (
    _default_declared_surfaces_for
)
learned_effort_values: Callable[[tuple[str, ...]], Sequence[tuple[str, str]]] = (
    _default_learned_effort_values
)
learned_surface_last_confirmed: Callable[[str, str], Any | None] = (
    _default_learned_surface_last_confirmed
)
preferred_surface_refusal_time: Callable[[str, str, ResponseSurface], Any | None] = (
    _default_preferred_surface_refusal_time
)
surface_profile_for: Callable[[str], Any | None] = _default_surface_profile_for
cross_provider_match: Callable[[str, str], Any | None] = _default_cross_provider_match
declared_modalities_lookup: Callable[[], ModalitiesLookup] = (
    _default_declared_modalities_lookup
)
declared_modalities_tiered: Callable[
    [str, str], tuple[DeclaredModalities | None, ResolutionTier | None]
] = _default_declared_modalities_tiered
model_context_length_tiered: Callable[
    [str, str], tuple[int | None, ResolutionTier | None]
] = _default_model_context_length_tiered
model_display_facts_lookup: Callable[[], ModelDisplayFactsLookup] = (
    _default_model_display_facts_lookup
)
model_output_limit_tiered: Callable[
    [str, str], tuple[int | None, ResolutionTier | None]
] = _default_model_output_limit_tiered
model_output_modalities_tiered: Callable[
    [str, str], tuple[tuple[str, ...] | None, ResolutionTier | None]
] = _default_model_output_modalities_tiered
model_prices_tiered: Callable[
    [str, str], dict[str, tuple[float | None, ResolutionTier | None]]
] = _default_model_prices_tiered
model_reasoning_capability_tiered: Callable[
    [str, str], tuple[ModelReasoningCapability | None, Mapping[str, ResolutionTier]]
] = _default_model_reasoning_capability_tiered
model_tool_call_tiered: Callable[
    [str, str], tuple[bool | None, ResolutionTier | None]
] = _default_model_tool_call_tiered
model_vision_tiered: Callable[[str, str], tuple[bool | None, ResolutionTier | None]] = (
    _default_model_vision_tiered
)
models_dev_cache_path: Callable[[], Path] = _default_models_dev_cache_path
models_dev_describes_provider: Callable[[str], bool] = (
    _default_models_dev_describes_provider
)
models_dev_knowledge: Callable[[str, str], ModelsDevKnowledge] = (
    _default_models_dev_knowledge
)
models_dev_type_lookup: Callable[[], ModelTypeLookup] = _default_models_dev_type_lookup


def set_model_admin_collaborators(
    *,
    commandcode_messages: Callable[[str], bool],
    client_family_order: Mapping[Any, tuple[ResponseSurface, ...]],
    declared_http_endpoints: Callable[[str, str], Sequence[str]],
    provider_http_endpoints: Callable[[str, Sequence[str]], Sequence[tuple[str, int]]],
    discovered_surfaces: Callable[[str, str], Sequence[Any]],
    surface_resolver: Callable[[str, str], Any | None],
    declared_surfaces: Callable[[str], tuple[ResponseSurface, ...]],
    effort_values: Callable[[tuple[str, ...]], Sequence[tuple[str, str]]],
    surface_last_confirmed: Callable[[str, str], Any | None],
    surface_refusal_time: Callable[[str, str, ResponseSurface], Any | None],
    surface_profile: Callable[[str], Any | None],
    cross_match: Callable[[str, str], Any | None],
    modalities_lookup: Callable[[], ModalitiesLookup],
    modalities_tiered: Callable[
        [str, str], tuple[DeclaredModalities | None, ResolutionTier | None]
    ],
    context_length_tiered: Callable[
        [str, str], tuple[int | None, ResolutionTier | None]
    ],
    display_facts_lookup: Callable[[], ModelDisplayFactsLookup],
    output_limit_tiered: Callable[[str, str], tuple[int | None, ResolutionTier | None]],
    output_modalities_tiered: Callable[
        [str, str], tuple[tuple[str, ...] | None, ResolutionTier | None]
    ],
    prices_tiered: Callable[
        [str, str], dict[str, tuple[float | None, ResolutionTier | None]]
    ],
    reasoning_capability_tiered: Callable[
        [str, str], tuple[ModelReasoningCapability | None, Mapping[str, ResolutionTier]]
    ],
    tool_call_tiered: Callable[[str, str], tuple[bool | None, ResolutionTier | None]],
    vision_tiered: Callable[[str, str], tuple[bool | None, ResolutionTier | None]],
    cache_path: Callable[[], Path],
    describes_provider: Callable[[str], bool],
    knowledge: Callable[[str, str], ModelsDevKnowledge],
    type_lookup: Callable[[], ModelTypeLookup],
) -> None:
    """Register the provider-owned model inspection collaborators."""

    global commandcode_uses_anthropic_messages
    global CLIENT_FAMILY_ORDER
    global cached_declared_http_endpoints
    global cached_provider_http_endpoints
    global catalogue_discovered_surfaces
    global catalogue_surface
    global declared_surfaces_for
    global learned_effort_values
    global learned_surface_last_confirmed
    global preferred_surface_refusal_time
    global surface_profile_for
    global cross_provider_match
    global declared_modalities_lookup
    global declared_modalities_tiered
    global model_context_length_tiered
    global model_display_facts_lookup
    global model_output_limit_tiered
    global model_output_modalities_tiered
    global model_prices_tiered
    global model_reasoning_capability_tiered
    global model_tool_call_tiered
    global model_vision_tiered
    global models_dev_cache_path
    global models_dev_describes_provider
    global models_dev_knowledge
    global models_dev_type_lookup

    commandcode_uses_anthropic_messages = commandcode_messages
    CLIENT_FAMILY_ORDER = client_family_order
    cached_declared_http_endpoints = declared_http_endpoints
    cached_provider_http_endpoints = provider_http_endpoints
    catalogue_discovered_surfaces = discovered_surfaces
    catalogue_surface = surface_resolver
    declared_surfaces_for = declared_surfaces
    learned_effort_values = effort_values
    learned_surface_last_confirmed = surface_last_confirmed
    preferred_surface_refusal_time = surface_refusal_time
    surface_profile_for = surface_profile
    cross_provider_match = cross_match
    declared_modalities_lookup = modalities_lookup
    declared_modalities_tiered = modalities_tiered
    model_context_length_tiered = context_length_tiered
    model_display_facts_lookup = display_facts_lookup
    model_output_limit_tiered = output_limit_tiered
    model_output_modalities_tiered = output_modalities_tiered
    model_prices_tiered = prices_tiered
    model_reasoning_capability_tiered = reasoning_capability_tiered
    model_tool_call_tiered = tool_call_tiered
    model_vision_tiered = vision_tiered
    models_dev_cache_path = cache_path
    models_dev_describes_provider = describes_provider
    models_dev_knowledge = knowledge
    models_dev_type_lookup = type_lookup


#: The ``model_id`` a fact about the whole provider is stored under.
#:
#: Mirrored rather than imported: ``api`` may not depend on ``providers``
#: (``tests/contracts/test_import_boundaries.py``), and one character is not
#: worth widening that boundary for. Pinned against
#: :data:`my_claude_code.providers.recovery.facts.PROVIDER_WIDE_MODEL_ID` in
#: ``tests/providers/test_responses_learned_refusals.py``, the way the config
#: package already mirrors an enum it may not import and pins the copy.
PROVIDER_WIDE_MODEL_ID = "*"

# Where one capability field came from, most authoritative first. The strings
# are part of the admin API: the page renders a badge per field from them.
SOURCE_PROVIDER = "provider"
SOURCE_PROVIDER_OR_MODELS_DEV = "provider_or_models_dev"
SOURCE_MODELS_DEV = "models_dev"
SOURCE_APPROXIMATE = "approximate"
SOURCE_HOST_DIALECT = "host_dialect"
# A fact this deployment taught MCC about itself, from its own rejection or
# from a probe. Not a lookup at any tier: nothing was consulted, something was
# measured.
SOURCE_LEARNED = "learned"

ReasoningDialectLookup = Callable[[str, str], ReasoningDialect | None]
SOURCE_UNKNOWN = "unknown"

SOURCE_LABELS: dict[str, str] = {
    SOURCE_PROVIDER: "provider /models",
    SOURCE_PROVIDER_OR_MODELS_DEV: "provider /models or models.dev",
    SOURCE_MODELS_DEV: "models.dev",
    SOURCE_APPROXIMATE: "approximate cross-provider",
    SOURCE_HOST_DIALECT: "host dialect",
    SOURCE_LEARNED: "learned from this host",
    SOURCE_UNKNOWN: "unknown",
}

# What each stored fact kind is called in the row's chip. Short, because the
# chip carries an age and a source beside it.
FACT_KIND_LABELS: dict[str, str] = {
    "output_cap": "output cap",
    "reasoning_field_rejected": "reasoning field refused",
    "model_withheld": "withheld from listings",
    "stream_usage_unsupported": "no streamed usage",
    "effort_enum": "effort words",
    # Added in 7.23.0 with the two Responses kinds below it: 7.12.0 introduced
    # this kind without a label, so every value-level reasoning refusal has
    # been drawing its own identifier in the Learned column ever since.
    "effort_value_rejected": "effort value refused",
    "vision_unsupported": "no vision",
    "tool_calls_unsupported": "no tool calls",
    "models_etag": "catalogue validator",
    "client_identity_required": "client identity checked",
    "response_surface": "wire surface",
    "responses_tool_name_max_length": "tool-name limit",
    "responses_tool_choice_auto_only": "tool_choice auto only",
    # Labelled here in the same commit that introduces the kind, deliberately:
    # 7.12.0 shipped ``effort_value_rejected`` without a row in this table, and
    # every value-level reasoning refusal drew its own raw identifier in the
    # Learned column until 7.23.0 noticed.
    "responses_tool_schema_keyword": "tool-schema keyword refused",
    # Labelled in the commit that introduces it, by the same rule.
    "responses_tools_max_count": "tools-count limit",
    # 7.98.0, labelled in the commit that introduces them, by the same rule:
    # what a media model's host said about one request field. Shown only.
    "media_param_required": "media field required",
    "media_param_refused": "media field refused",
    # 7.104.0, labelled in the commit that introduces it, by the same rule: a
    # prompt-cache lifetime this model's host refused; ``detail`` names it.
    "prompt_cache_lifetime_refused": "cache lifetime refused",
    # 8.12.3, labelled in the commit that introduces it, by the same rule: this
    # model's host refused a thinking block replayed in the conversation
    # history, so its unsigned blocks are left out again.
    "history_thinking_rejected": "history thinking refused",
    # 8.16.0, labelled in the commit that introduces it, by the same rule: this
    # model's Responses host refused a reasoning item MCC replayed in ``input``,
    # so its requests stop replaying carriers until the fact expires.
    "responses_reasoning_item_rejected": "reasoning item refused",
    # 8.32.0: an operator-preferred wire surface this model's host refused.
    "preferred_surface_refused": "preferred wire surface refused",
    # 8.40.0: the Chat reasoning delta channel this model actually streamed.
    "reasoning_channel": "reasoning wire field",
    # 8.44.0: structured-output format field rejected, using prompt fallback.
    "structured_output_unsupported": "no structured output",
    # 8.61.0: media endpoint ladder & parameter/encoding capability facts.
    "media_endpoint_surface": "media endpoint surface",
    "media_endpoint_refused": "media endpoint refused",
    "media_param_enum": "media field values",
    "media_encoding_refused": "media encoding refused",
}

#: Kinds whose label the Models page payload's ``fact_labels`` table does not
#: list. That table is served whole and pinned byte for byte by
#: ``tests/contracts/test_metadata_ladder_equality.py`` (the page must not move
#: while no such fact exists), and nothing on the page reads it: a learned row
#: carries its own ``fact_label`` from the full table above.
PAGE_TABLE_UNLISTED_FACT_KINDS: frozenset[str] = frozenset(
    {
        "media_param_required",
        "media_param_refused",
        "media_endpoint_surface",
        "media_endpoint_refused",
        "media_param_enum",
        "media_encoding_refused",
        "prompt_cache_lifetime_refused",
        "history_thinking_rejected",
        "responses_reasoning_item_rejected",
        "preferred_surface_refused",
        "reasoning_channel",
        "structured_output_unsupported",
    }
)

#: What the Models page says for a provider with no declared lifetime list.
#: Unknown, never "unsupported" (IV.16): nothing MCC reads lists one.
PROMPT_CACHE_LIFETIMES_UNKNOWN = "lifetime control not known for this host"
PROMPT_CACHE_LIFETIMES_UNKNOWN_NOTE = (
    "No lifetime list is declared for this host, so a prompt cache lifetime "
    "set on Model Config changes nothing on its requests: the client's own "
    "cache markers go exactly as sent."
)
PROMPT_CACHE_LIFETIMES_NOTE = (
    "A lifetime set on Model Config is adapted to these: the shortest that is "
    "at least the minutes asked for, else the longest. With none set, the "
    "client's own cache markers go exactly as sent."
)
#: A host that speaks Anthropic's Messages protocol and publishes no lifetime
#: (7.105.0, the user's Q7): what the row's source column says, and why.
PROMPT_CACHE_GATEWAY_LABEL = "lifetimes unknown — sent only when set on this row"
PROMPT_CACHE_GATEWAY_NOTE = (
    "This host speaks Anthropic's Messages protocol but publishes no cache "
    "lifetime, so Model Config's lifetimes never reach it. A lifetime set on "
    "this model's or its provider's override row is sent in Anthropic's own "
    "spelling of the nearest Anthropic lifetime (5 min or 1 h: the shortest at "
    "least the minutes asked, else 1 h) on the cache markers the client wrote; "
    "none is added. Whether the host passes it on is not known: the first "
    "refusal stops lifetimes for the whole host until you Forget it."
)
#: A host that caches on its own and takes no lifetime (7.106.0, the user's
#: Q11): what the row's source column says, and why.
PROMPT_CACHE_AUTOMATIC_LABEL = "caches automatically; no lifetime control"
PROMPT_CACHE_AUTOMATIC_NOTE = (
    "This host caches prompts on its own and takes no cache lifetime, so a "
    "lifetime set on Model Config or on an override row sends it nothing: the "
    "request goes exactly as it would with none set."
)
#: What each control on the overridable row says (model row, provider row).
PROMPT_CACHE_TTL_PREFERENCE_NOTE = (
    "Whole minutes from 1 to 60, adapted to the lifetimes this host takes. "
    "Force unset is From client on this row: MCC sets no lifetime for this "
    "model, even where a Model Config tier asks for one."
)
PROVIDER_PROMPT_CACHE_TTL_NOTE = (
    "A lifetime for every model under this provider, in whole minutes from 1 to "
    "60. Each model's own row wins where it states one, and each model's host "
    "adapts it to the lifetimes it takes. Force unset is From client for the "
    "whole provider."
)
#: Which Model Config lifetime a request on a route reads, as the page says it.
PROMPT_CACHE_ROUTE_NOTE = (
    "Which Model Config lifetime applies is chosen by the model name the client "
    "sends, as the thinking level is; the default shown is the one for each "
    "route that names this model, or PROMPT_CACHE_TTL for a direct "
    "provider/model ref."
)


#: Providers that send some of their models over Anthropic's Messages protocol
#: by a rule of their own rather than through a declared wire surface
#: (7.105.0). Each value is the very function the provider delegates on, so the
#: page and the request can never disagree about which models a lifetime can
#: reach. Every other gateway's Messages models are the ones whose resolved
#: wire surface is ``messages``.
def _commandcode_messages_rule(model_id: str) -> bool:
    return commandcode_uses_anthropic_messages(model_id)


MESSAGES_PROTOCOL_MODEL_RULES: Mapping[str, Callable[[str], bool]] = {
    COMMANDCODE_PROVIDER_ID: _commandcode_messages_rule,
}


def _family_payload(family: PromptCacheLifetimeFamily) -> dict[str, Any]:
    return {
        "label": family.label,
        "wire_field": family.wire_field,
        "lifetimes": [
            {
                "wire": lifetime.wire,
                "label": lifetime.label,
                "minutes": lifetime.minutes,
                "write_price": lifetime.write_price,
            }
            for lifetime in family.lifetimes
        ],
        "automatic_marker": family.automatic_marker,
        "source": family.source,
        # 7.105.0, appended: what decides for the family, and how it learns.
        "lifetimes_known": family.lifetimes_known,
        "rows_only": family.rows_only,
        "refusal_per_host": family.refusal_per_host,
        "default_wire": family.default_wire,
        # 7.106.0, appended: where a lifetime lands, and whether the host
        # takes none at all (it caches on its own).
        "placement": family.placement,
        "automatic": family.automatic,
    }


def _route_lifetime_setting(route: str) -> str:
    """The Model Config lifetime a route env key's requests read.

    ``MODEL_OPUS`` and ``MODEL_OPUS_FALLBACKS`` are the Opus route, whose
    requests carry an Opus name and so read ``PROMPT_CACHE_TTL_OPUS``; the
    default and the vision routes have no tier of their own here and read
    ``PROMPT_CACHE_TTL``. Derived from the tier table, never typed again.
    """

    for attr in TIER_PROMPT_CACHE_TTL_SETTINGS.values():
        tier_route = attr.replace("prompt_cache_ttl_", "model_").upper()
        if route in (tier_route, f"{tier_route}_FALLBACKS"):
            return attr.upper()
    return "PROMPT_CACHE_TTL"


def prompt_cache_gateway_models(page: Mapping[str, Any]) -> dict[str, str]:
    """Each model a non-Anthropic host serves over Anthropic's protocol (7.105.0).

    Read off the page itself: a model whose resolved wire surface is
    ``messages`` (OpenCode Zen's, a custom provider's Messages door), or one
    its provider's own delegation rule sends there (Command Code's
    ``claude-*``). The first-party Anthropic providers are declared by id and
    are not listed here.
    """

    found: dict[str, str] = {}
    for provider in page.get("providers", []) or []:
        provider_id = str(provider.get("provider_id") or "")
        if provider_id in PROVIDER_PROMPT_CACHE_FAMILY:
            continue
        rule = MESSAGES_PROTOCOL_MODEL_RULES.get(provider_id)
        for model in provider.get("models", []) or []:
            model_ref = str(model.get("model_ref") or "")
            model_id = str(model.get("model_id") or "")
            capabilities = model.get("capabilities") or {}
            surface = capabilities.get("response_surface") or {}
            on_messages = surface.get("value") == ResponseSurface.MESSAGES.value
            if on_messages or (rule is not None and rule(model_id)):
                found[model_ref] = MESSAGES_GATEWAY_PROMPT_CACHE_FAMILY
    return found


#: 7.111.0: the lifetime word whose write price the Models page shows.
_ONE_HOUR_WIRE = "1h"

PROMPT_CACHE_WRITE_1H_NOTE = (
    "What a request that writes 1-hour cache entries is priced at: the first "
    "source here that states the rate, in the order pricing reads them (this "
    "provider's own list, LiteLLM when its pricing is on, OpenRouter live). "
    "Where none does, such a request is stored as not priced rather than at "
    "the 5 min rate. Requests logged before 7.111.0 priced 1-hour writes at "
    "the 5 min rate and keep that price."
)


def prompt_cache_write_1h_prices(
    page: Mapping[str, Any],
    settings: Settings | None,
    gateway_models: Mapping[str, str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Each page model whose host takes a 1-hour lifetime -> the 1-hour write rates stated for it (7.111.0).

    Served beside the page (inside ``prompt_cache_lifetimes``), never inside
    its cached capability half. Only models of a family that sends ``1h`` are
    listed; an empty list means no source states the rate. USD per million.
    """

    litellm = bool(getattr(settings, "cost_source_litellm_enabled", False))
    live = bool(getattr(settings, "model_metadata_openrouter_live", False))
    gateways = gateway_models or {}
    found: dict[str, list[dict[str, Any]]] = {}
    for provider in page.get("providers", []) or []:
        provider_id = str(provider.get("provider_id") or "")
        for model in provider.get("models", []) or []:
            model_ref = str(model.get("model_ref") or "")
            model_id = str(model.get("model_id") or "")
            if not provider_id or not model_id:
                continue
            family_id = (
                gateways.get(model_ref)
                or PROVIDER_PROMPT_CACHE_FAMILY.get(provider_id)
                or chat_prompt_cache_family_id(provider_id, model_id)
            )
            family = PROMPT_CACHE_LIFETIME_FAMILIES.get(family_id or "")
            if family is None or not any(
                lifetime.wire == _ONE_HOUR_WIRE for lifetime in family.lifetimes
            ):
                continue
            found[model_ref] = write_1h_price_statements(
                provider_id,
                model_id,
                litellm_enabled=litellm,
                openrouter_live_enabled=live,
            )
    return found


def prompt_cache_lifetimes_payload(
    settings: Settings | None = None,
    configured: Iterable[ConfiguredChatModelRef] = (),
    gateway_models: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The lifetime table and what decides it, for the Models page (7.104.0).

    Served beside the page's capability half rather than inside it: the table
    is a fact about providers, not about any one model, and nothing in the
    capability ladder (or its pinned snapshot) moves for it. The page joins it
    to a model by the model's provider id -- or, for a gateway's Messages
    models, by the model's own ref (``models``) -- and narrows it by that
    model's own learned refusals, which it already carries.

    7.105.0 adds what the overridable row's default line needs: the stored
    value of each Model Config lifetime (``settings``) and, for each route that
    names a model, the lifetime setting its requests read (``routes``). Both
    move with a settings save, so they are never part of the cached half.
    """

    attrs = ("prompt_cache_ttl", *TIER_PROMPT_CACHE_TTL_SETTINGS.values())
    values = {
        attr.upper(): str(getattr(settings, attr)) if settings is not None else None
        for attr in attrs
    }
    routes: dict[str, list[str]] = {}
    for ref in configured:
        named = routes.setdefault(ref.model_ref, [])
        for source in ref.sources:
            setting = _route_lifetime_setting(source)
            if setting not in named:
                named.append(setting)
    return {
        "families": {
            family_id: _family_payload(family)
            for family_id, family in PROMPT_CACHE_LIFETIME_FAMILIES.items()
        },
        "providers": dict(PROVIDER_PROMPT_CACHE_FAMILY),
        "refused_fact_kind": "prompt_cache_lifetime_refused",
        "note": PROMPT_CACHE_LIFETIMES_NOTE,
        "unknown_label": PROMPT_CACHE_LIFETIMES_UNKNOWN,
        "unknown_note": PROMPT_CACHE_LIFETIMES_UNKNOWN_NOTE,
        # 7.105.0, appended. The override row's control: the 14th key, its
        # kind and bounds, and what it says on a model row and a provider row.
        # Its state is each row's own ``override`` entry, already on the page.
        "override_key": PROMPT_CACHE_TTL_OVERRIDE,
        "control": {
            "kind": PROMPT_CACHE_TTL_KIND,
            "minimum": PROMPT_CACHE_TTL_MIN_MINUTES,
            "maximum": PROMPT_CACHE_TTL_MAX_MINUTES,
            "model_note": PROMPT_CACHE_TTL_PREFERENCE_NOTE,
            "provider_note": PROVIDER_PROMPT_CACHE_TTL_NOTE,
        },
        "models": dict(gateway_models or {}),
        "gateway_label": PROMPT_CACHE_GATEWAY_LABEL,
        "gateway_note": PROMPT_CACHE_GATEWAY_NOTE,
        "settings": values,
        "routes": routes,
        "route_note": PROMPT_CACHE_ROUTE_NOTE,
        "global_setting": "PROMPT_CACHE_TTL",
        # 7.106.0, appended: the OpenAI-shaped hosts. ``providers`` above keeps
        # exactly the Anthropic declarations it always had; a model is joined
        # here, after them -- by the upstream its gateway id names, then by
        # its provider's own declaration, then by "caches automatically".
        "chat_providers": dict(CHAT_PROVIDER_PROMPT_CACHE_FAMILY),
        "upstreams": {
            provider_id: dict(authors)
            for provider_id, authors in UPSTREAM_PROMPT_CACHE_FAMILY.items()
        },
        "upstream_alias_prefix": UPSTREAM_ALIAS_PREFIX,
        "automatic_providers": sorted(AUTOMATIC_PROMPT_CACHE_PROVIDERS),
        "automatic_family": AUTOMATIC_PROMPT_CACHE,
        "automatic_label": PROMPT_CACHE_AUTOMATIC_LABEL,
        "automatic_note": PROMPT_CACHE_AUTOMATIC_NOTE,
    }


# Where a resolved wire surface came from, in the operator's words. A separate
# table from ``SOURCE_LABELS`` on purpose: that one names rungs of the
# capability ladder, and a surface is not resolved on it -- an endpoint is a
# fact about a deployment, never a number voted across catalogues.
SURFACE_SOURCE_LABELS: dict[str, str] = {
    ResponseSurfaceSource.OVERRIDE: "an operator override",
    ResponseSurfaceSource.LEARNED: "a probe of this deployment",
    # 7.114.0: a dated measurement shipped with the build. Weaker than
    # anything this install proved for itself -- which is why the resolver
    # reads the learned rung first -- and stronger than what the vendor
    # publishes, because somebody watched the door answer.
    ResponseSurfaceSource.MEASURED: "a measurement of this deployment",
    ResponseSurfaceSource.REGISTRY: "the vendor's published registry",
    # Two silences, two sentences. ``DEFAULT`` is reached only by a provider
    # that has one surface, where "only surface" is the whole truth. A gateway
    # that fronts three and has been told nothing about this model made a
    # *choice*, and saying "only surface" there would be false -- so it gets
    # its own label, and ``note`` carries which silence produced it: no entry
    # in the vendor's registry, or no cached copy of that registry yet.
    ResponseSurfaceSource.PROFILE: "this provider's declared first door",
    ResponseSurfaceSource.DEFAULT: "this provider's only surface",
}

# What each wire API is called in the override control. The enum values are
# what goes in the file and on the wire; these are what a person reads.
SURFACE_VALUE_LABELS: dict[ResponseSurface, str] = {
    ResponseSurface.CHAT_COMPLETIONS: "Chat Completions (/chat/completions)",
    ResponseSurface.RESPONSES: "Responses (/responses)",
    ResponseSurface.MESSAGES: "Messages (/messages)",
    ResponseSurface.UNSERVABLE: "Unservable",
}

SURFACE_SHORT_LABELS: dict[ResponseSurface, str] = {
    ResponseSurface.CHAT_COMPLETIONS: "Chat Completions",
    ResponseSurface.RESPONSES: "Responses",
    ResponseSurface.MESSAGES: "Messages",
    ResponseSurface.UNSERVABLE: "Unservable",
}

# Which capability field a fact narrows, so the chip can be drawn beside the
# ladder's claim about the same thing and the two can be compared. A fact with
# no entry here is still listed on the row; it simply narrows nothing the
# capability panel shows.
FACT_CAPABILITY_FIELDS: dict[str, str] = {
    "output_cap": "max_output_tokens",
    "vision_unsupported": "supports_vision",
    "tool_calls_unsupported": "supports_tool_calls",
}

# Where a learned fact's source word comes from, in the operator's language.
LEARNED_SOURCE_LABELS: dict[str, str] = {
    "rejection": "the host's own rejection",
    "probe": "a probe of this deployment",
    "observation": "observed on a response",
}

# Why a model is in the picker at all -- a different question from where any
# one of its numbers came from, and one the page could not answer before. A
# provider whose gateway has no ``/models`` has to source existence from
# somewhere, and "somewhere" ranges from the vendor's own shipped catalogue to
# a list somebody typed.
PROVENANCE_LABELS: dict[str, str] = {
    ModelListingProvenance.GATEWAY: "the provider's own /models",
    ModelListingProvenance.VENDOR_CLIENT: "the vendor's own client catalogue",
    ModelListingProvenance.OBSERVED: "served successfully for this credential",
    ModelListingProvenance.MODELS_DEV: "models.dev reference catalogue",
    ModelListingProvenance.SEED: "offline seed list -- unconfirmed",
}

# Where a host dialect came from, in the operator's words. Provenance, not
# confidence: "default" is the OpenAI standard field every compatible host is
# assumed to read, "declared" is a probe someone wrote down, and "learned" is
# the host's own 400 overruling both.
DIALECT_ORIGIN_LABELS: dict[ReasoningDialectOrigin, str] = {
    ReasoningDialectOrigin.DEFAULT: "default OpenAI dialect",
    ReasoningDialectOrigin.DECLARED: "declared by this provider",
    ReasoningDialectOrigin.LEARNED: "learned from the host's own rejection",
}

# What each rung of the ladder means, for the page's per-field tier column.
TIER_LABELS: dict[ResolutionTier, str] = {
    ResolutionTier.PROBED_DEPLOYMENT: "probed on this deployment",
    ResolutionTier.PROVIDER_EXACT: "provider /models, exact id",
    ResolutionTier.PROVIDER_TAG_STRIPPED: "provider /models, tag stripped",
    ResolutionTier.MODELS_DEV_BUCKET_EXACT: "models.dev bucket, exact id",
    ResolutionTier.MODELS_DEV_BUCKET_TAG_STRIPPED: ("models.dev bucket, tag stripped"),
    ResolutionTier.OPENROUTER_EXACT: "OpenRouter catalogue, exact id",
    ResolutionTier.OPENROUTER_TAG_STRIPPED: "OpenRouter catalogue, tag stripped",
    ResolutionTier.CROSS_PROVIDER_EXACT: "cross-provider, exact id",
    ResolutionTier.CROSS_PROVIDER_TAG_STRIPPED: "cross-provider, tag stripped",
    ResolutionTier.CROSS_PROVIDER_BARE_TAGGED: "cross-provider, bare model + tag",
    ResolutionTier.CROSS_PROVIDER_BARE_UNTAGGED: "cross-provider, bare model",
    ResolutionTier.FALLBACK_DEFAULT: "fallback default",
}

# Window the Models page measures reasoning over. A module constant, not a
# setting: the Models page is not a place to add a knob, and the chip names
# its own window in its text.
REASONING_MEASUREMENT_DAYS = 7

REASONING_FIELDS: tuple[str, ...] = (
    "can_reason",
    "supports_effort_control",
    "supports_toggle_control",
    "supports_budget_control",
    "supported_efforts",
    "mandatory",
    "default_enabled",
)

# The wire sentinel that deletes a parameter from an override row. JSON gives
# exactly two of the three states for free -- a value, and ``null`` for force
# unset -- so "inherit" needs a third token. ``null`` cannot double as "clear",
# because ``null`` is already the force-unset state, which is the point of the
# file.
INHERIT_SENTINEL = "inherit"

PROVIDER_SCOPE = "provider"
MODEL_SCOPE = "model"

# The two non-body preferences the editor may write, and the shape of each,
# so the page does not hardcode either name. ``enum`` is checked against the
# option list the row itself publishes; ``integer`` is bounded by the row's
# own resolved output limit. The prompt-cache lifetime (7.105.0) is not here:
# its control is described beside the page, in ``prompt_cache_lifetimes``,
# so the cached and pinned half of the page is byte for byte 7.104.0's.
PREFERENCE_PARAMETER_KINDS: dict[str, str] = {
    REASONING_PREFERENCE_OVERRIDE: "enum",
    MAX_OUTPUT_TOKENS_OVERRIDE: "integer",
}

#: The kind the page gives the prompt-cache lifetime's control (7.105.0).
PROMPT_CACHE_TTL_KIND = "minutes"

# The controls, which are not efforts: they say *how* to decide rather than
# how hard to think, and every row offers all three regardless of capability
# -- with ``off`` withdrawn on a model that cannot run without thinking.
REASONING_CONTROL_LABELS: dict[str, str] = {
    ReasoningPreference.CLIENT.value: "From client",
    ReasoningPreference.OFF.value: "Off",
    ReasoningPreference.ADAPTIVE.value: "Adaptive",
}

REASONING_RUNG_LABELS: dict[str, str] = {
    ReasoningEffort.MINIMAL.value: "Minimal",
    ReasoningEffort.LOW.value: "Low",
    ReasoningEffort.MEDIUM.value: "Medium",
    ReasoningEffort.HIGH.value: "High",
    ReasoningEffort.XHIGH.value: "X-High",
    ReasoningEffort.MAX.value: "Max",
}

# What each withdrawn or qualified option has to say for itself. Written once
# here rather than in the page, because the reason is a statement about the
# pipeline and the page is not where the pipeline is described.
UNVERIFIED_RUNG_NOTE = (
    "unverified -- nothing published this model's effort vocabulary, so this "
    "will be clamped to whatever it accepts and the request log will say what "
    "was sent"
)
NO_EFFORT_FIELD_NOTE = (
    "a level has no effect on this host -- it parses no effort field, so "
    "nothing is sent for it"
)
TOGGLE_ONLY_NOTE = (
    "this model only switches thinking on or off; a level here turns thinking "
    "on and is clamped to what the host spells"
)
MANDATORY_OFF_NOTE = (
    "this model cannot run with thinking disabled; an Off here would be "
    "rewritten to its lowest rung"
)
# Adaptive is offered on every host that can reason, because since 8.13.0
# every door either expresses it or says what it sent instead -- so these four
# notes describe an OUTCOME rather than a reason to withdraw the option. They
# are derived from the same ``adaptive_expression`` the encoders read, so the
# page and the wire cannot disagree about what "Adaptive" will do here.
ADAPTIVE_NATIVE_NOTE = (
    "this host has its own adaptive channel; it is asked to think as much as "
    "it decides it needs, with no level and no budget"
)
ADAPTIVE_BARE_ON_NOTE = (
    "this host can be told to reason without naming a level, which is what "
    "adaptive asks for; it is switched on and the model picks the amount"
)
ADAPTIVE_TOP_RUNG_NOTE = (
    "this host can only be told a level, so it is sent its highest published "
    "rung ({word}); the request log records the substitution"
)
ADAPTIVE_NOTHING_NOTE = (
    "this host parses no reasoning field; nothing is sent and the model's own "
    "default applies, which is what adaptive asks for"
)
NO_REASONING_NOTE = "this model does not reason; a preference here would be suppressed"
MAX_WIRE_NOTE = (
    'max means "the most this model will do"; on a host that spells a '
    "higher rung MCC sends that word and the request log records it"
)
OUTPUT_CAP_NOTE = (
    "A cap, not a request: a client asking for fewer tokens still gets fewer, "
    "and reasoning room is widened to your number rather than past it."
)
OUTPUT_NO_LIMIT_NOTE = (
    "Nothing publishes an output limit for this model, so your number becomes "
    "the limit."
)
PROVIDER_PREFERENCE_NOTE = (
    "A default for every model under this provider. Each model's own row wins "
    "where it states one, and each model clamps this to what it actually "
    "accepts."
)
PROVIDER_OUTPUT_NOTE = (
    "A cap for every model under this provider. Each model's own published "
    "limit still wins where it is lower."
)

# What the page must say out loud, because both are surprising.
HIDE_ONLY_NOTICE = (
    "Hiding a model only removes it from /v1/models and the admin pickers. "
    "A hidden model named in MODEL, MODEL_OPUS or a MODEL_*_FALLBACKS chain "
    "still resolves and still serves requests."
)
CONTEXT_LENGTH_SOURCE_NOTE = (
    "The routed deployment's own /models payload wins outright. Where it "
    "published nothing, the value comes off the same ten-rung ladder the "
    "output limit walks, and the tier beside it names the rung."
)
# The operator's own window (7.87.0): a source above every rung, kept out of
# ``SOURCE_LABELS`` so the page's label table is unchanged when nobody set one.
SOURCE_OPERATOR = "operator"
SOURCE_OPERATOR_LABEL = "operator override"
OPERATOR_CONTEXT_LENGTH_NOTE = (
    "Your number from this model's override row. It is the window routing "
    "keeps the output budget within and the one every generated agent "
    "catalogue publishes."
)
OPERATOR_CONTEXT_UNKNOWN_NOTE = (
    "Forced unknown on this model's override row: no window bounds the output "
    "budget, and the agent catalogues publish none (a CLI that requires one "
    "falls back to its own documented default)."
)


def _sourced(
    value: Any, source: str, tier: ResolutionTier | None = None, **extra: Any
) -> dict[str, Any]:
    """One capability field plus the rung of the ladder that stated it.

    ``source`` is the coarse badge the page has always rendered; ``tier`` is
    the exact rung (1-11) the resolver actually stopped at, which is what tells
    a "provider /models" answer that matched the id exactly from one that only
    matched after its pricing tag was stripped, and an approximate answer that
    kept the vendor prefix from one that fell back to the bare model name.
    """

    field: dict[str, Any] = {
        "value": value,
        "source": source,
        "source_label": SOURCE_LABELS[source],
        "approximate": source == SOURCE_APPROXIMATE,
        "reference": tier is not None and tier.is_reference,
        "tier": None if tier is None else int(tier),
        "tier_label": None if tier is None else TIER_LABELS[tier],
    }
    field.update(extra)
    return field


def _laddered(
    cached_value: Any,
    cached_source: str,
    cached_tier: ResolutionTier | None,
    resolved: tuple[Any, ResolutionTier | None],
    **extra: Any,
) -> dict[str, Any]:
    """One field the ladder resolves, tagged with the rung that answered it.

    The cached ``ProviderModelInfo`` wins outright, because that is the routed
    deployment's own record. Only where it holds nothing does models.dev
    speak, and then the rung is exact and reported: an answer off the
    approximate cross-provider tier is badged ``approximate`` exactly as the
    output limit's already is, so a page and a generated catalogue can never
    describe the same number differently.

    ``cached_source`` is the caller's, because the cached record is not one
    source for every field. ``supported_parameters`` is the gateway's alone,
    while ``context_length`` and the two uncached prices have already had
    models.dev merged into them by ``enrich_model_infos`` -- which records no
    rung, so that path honestly reports none.
    """

    if cached_value is not None:
        return _sourced(cached_value, cached_source, cached_tier, **extra)
    value, tier = resolved
    if value is None:
        return _sourced(None, SOURCE_UNKNOWN, **extra)
    source = (
        SOURCE_APPROXIMATE
        if tier is not None and tier.is_approximate
        else SOURCE_MODELS_DEV
    )
    return _sourced(value, source, tier, **extra)


def _provider_first(
    cached_value: Any,
    declared_value: Any,
    provider_tier: ResolutionTier | None,
    resolved: tuple[Any, ResolutionTier | None],
    **extra: Any,
) -> dict[str, Any]:
    """A record field whose provider rung can now name itself (7.83.0).

    ``context_length`` and the two uncached prices on a cached record may hold
    the provider's own number or models.dev's discovery-time fill, which
    records no rung -- so the page has always said "provider /models or
    models.dev". Where the provider's own row stated the very value the record
    holds, it is the provider's answer, at the tier the record was found at.
    Anything else reads exactly as it did before.
    """

    if declared_value is not None and cached_value == declared_value:
        return _sourced(cached_value, SOURCE_PROVIDER, provider_tier, **extra)
    return _laddered(
        cached_value, SOURCE_PROVIDER_OR_MODELS_DEV, None, resolved, **extra
    )


def _vision_field(
    cached_value: Any,
    declared: ProviderModelDeclaration | None,
    provider_tier: ResolutionTier | None,
    resolved: tuple[Any, ResolutionTier | None],
) -> dict[str, Any]:
    """The "reads images" row: the provider's own pair first, the second source beside it (8.18.0).

    Three provenances, and the badge names the one that answered:

    * **The provider's own row stated it** -- ``declared_accepts_images``
      answers and the record holds that answer, because the parser's fold
      wrote it at rung 1. Badged ``provider /models`` at the tier the record
      was found at, which is what makes the row say *tier 1* or *tier 2*
      instead of naming no rung at all.
    * **The record holds a value the pair cannot explain** -- models.dev's
      discovery-time fill wrote it, and that fill records no rung. It is
      badged ``models.dev``, which is the truthful answer and the one the page
      used to get wrong: ``provider /models or models.dev`` read as if the
      provider had said it. This is the case the spec's F3 is about: a record
      whose ``False`` comes off models.dev's flat index while the vote for the
      same model says image.
    * **The record holds nothing** -- the ladder answers exactly as it always
      has, badge and rung included.

    One edge the pair cannot see, measured at **0 rows** on the operator's
    catalogue and named here so a future reader does not have to rediscover
    it: the OpenRouter dialect's parser reads ``architecture.input_modalities``
    alone, while ``declared.modalities`` keeps a pair only when both halves
    (or the ``architecture.modality`` summary) are published. A row with the
    input list and neither of the other two would therefore hold a
    provider-stated value that this row badges ``models.dev``. Zero rows in
    the stored catalogue are in that state.

    Where the answer the page shows differs from what models.dev's own ladder
    says about the same model, the ladder's answer is shown beside it
    (``also_stated``), through the mechanism the page already uses for a
    second source. That is the row that makes the next disagreement visible
    without another investigation: ``novita/openai/gpt-oss-120b`` reads
    *"yes -- provider /models"* with *"also stated: no (models.dev bucket,
    exact id)"* beside it. Display only; nothing routes on either statement.
    """

    stated = declared_accepts_images(declared)
    if stated is None and declared is not None:
        stated = declared.vision
    ladder_value, ladder_tier = resolved
    second = None
    if ladder_value is not None:
        second = _sourced(ladder_value, SOURCE_MODELS_DEV, ladder_tier)
    if cached_value is None:
        return _laddered(None, SOURCE_UNKNOWN, None, resolved)
    if stated is not None and cached_value == stated:
        field = _sourced(cached_value, SOURCE_PROVIDER, provider_tier)
    elif stated is not None:
        # The pair states one answer and the record holds another: only a
        # record built before this release can be in that state, and the value
        # it holds is models.dev's.
        field = _sourced(cached_value, SOURCE_MODELS_DEV)
    else:
        # The pair is silent and the record holds a value: models.dev's
        # discovery-time fill, which is the only other writer of this field.
        field = _sourced(cached_value, SOURCE_MODELS_DEV)
    if second is not None and second["value"] != cached_value:
        field["also_stated"] = _statement(second)
    return field


def _provider_reasoning(
    info: ProviderModelInfo | None,
) -> ModelReasoningCapability | None:
    """The provider rung's reasoning record, as routing reads it.

    The same fold ``ProviderModelCache.cached_model_reasoning_capability``
    applies before the models.dev merge: a record whose list stated only a
    thinking flag -- a capability word, or (7.83.0) the generic reader's
    statement -- answers ``can_reason`` with it. Without the fold the page
    would credit models.dev with a value routing takes from the provider.
    """

    if info is None:
        return None
    capability = info.reasoning_capability
    if capability is None:
        if info.supports_thinking is None:
            return None
        return ModelReasoningCapability(can_reason=info.supports_thinking)
    if capability.can_reason is None and info.supports_thinking is not None:
        return replace(capability, can_reason=info.supports_thinking)
    return capability


def _reasoning_field_value(capability: ModelReasoningCapability, name: str) -> Any:
    value = getattr(capability, name)
    if name == "supported_efforts" and value is not None:
        return sorted(effort.value for effort in value)
    return value


def _reasoning_source(
    name: str,
    provider: ModelReasoningCapability | None,
    from_models_dev: ModelReasoningCapability | None,
    models_dev_tiers: Mapping[str, ResolutionTier],
    *,
    provider_tier: ResolutionTier | None,
) -> tuple[str, ResolutionTier | None]:
    """Which layer and which rung stated one reasoning field.

    ``resolve_model_reasoning_capability`` layers provider over models.dev over
    the provider's documented vocabulary, field by field, so the first layer
    with a stated value is the one whose value is on screen. The rung comes
    from the resolver itself rather than being re-derived here: models.dev's
    answer may have come off this provider's own bucket (tiers 3-4), off the
    OpenRouter reference catalogue (tiers 5-6), or off the approximate
    cross-provider vote (tiers 7-10), and only the resolver knows which, per
    field.

    Reference before approximate is no longer a strict precedence for the three
    reasoning-*control* fields. Where a provider has no models.dev bucket and
    both rungs state one of them, the more capable stated record wins and the
    rung reported here is the winner's -- so a field can read "cross-provider,
    exact id" beside a field on the same model that reads "OpenRouter
    catalogue, exact id". Numeric limits are unaffected and stay at the
    tightest rung.
    """

    if provider is not None and getattr(provider, name) is not None:
        return SOURCE_PROVIDER, provider_tier
    if from_models_dev is not None and getattr(from_models_dev, name) is not None:
        tier = models_dev_tiers.get(name)
        source = (
            SOURCE_APPROXIMATE
            if tier is not None and tier.is_approximate
            else SOURCE_MODELS_DEV
        )
        return source, tier
    return SOURCE_UNKNOWN, None


def dialect_payload(dialect: ReasoningDialect | None) -> dict[str, Any]:
    """What the HOST parses for this model, beside what the MODEL supports.

    Two visibly different statements, which the page used to conflate: "this
    model can reason" is a vote across catalogues, "this host parses
    reasoning_effort" is a declaration by the code that will build the body (or
    by the gateway's own ``supported_parameters``, per model). A control
    reaches the wire only when both say yes, so an operator looking at a model
    that sends nothing needs to see which half said no.
    """

    if dialect is None:
        return {
            "known": False,
            "source": SOURCE_UNKNOWN,
            "source_label": SOURCE_LABELS[SOURCE_UNKNOWN],
        }
    return {
        "known": True,
        "source": SOURCE_HOST_DIALECT,
        "source_label": SOURCE_LABELS[SOURCE_HOST_DIALECT],
        "effort_field": dialect.effort_field or None,
        "effort_values": (
            None
            if dialect.effort_values is None
            else sorted(effort.value for effort in dialect.effort_values)
        ),
        "toggle": dialect.toggle,
        "toggle_field": dialect.toggle_field or None,
        "budget": dialect.budget,
        "budget_field": dialect.budget_field or None,
        "off": dialect.off,
        "adaptive": dialect.adaptive,
        "origin": dialect.origin.value,
        "origin_label": DIALECT_ORIGIN_LABELS[dialect.origin],
        "learned_rejections": [
            {"field": field, "since": since}
            for field, since in dialect.learned_rejections
        ],
    }


def models_dev_cache_mark() -> str:
    """The models.dev cache file's identity: the pair its own parser keys on.

    ``(mtime_ns, size)`` rather than a digest of 4.9 MB of JSON -- the file is
    replaced atomically, and this is the same pair ``models_dev.py`` already
    uses for its in-process parse cache. It lives here, beside the other
    models.dev reads, because this module is the one the import policy names as
    the owner of that edge.
    """

    try:
        stat = models_dev_cache_path().stat()
    except OSError:
        return "absent"
    return f"{stat.st_mtime_ns}:{stat.st_size}"


#: Who stated a media row's outputs, in the kind ladder's own words.
MEDIA_OUTPUT_SOURCE_LABELS: Mapping[str, str] = {
    KIND_SOURCE_PROVIDER_LISTING: "the provider's model list",
    KIND_SOURCE_MODELS_DEV: "models.dev",
    KIND_SOURCE_OPENROUTER_LIVE: "OpenRouter's live model list",
}


def media_output_modalities(
    provider_id: str,
    model_id: str,
    modalities: ModalitiesLookup | None = None,
    live: LiveCatalogue | None = None,
) -> dict[str, Any]:
    """What a media model is declared to produce (7.67.0), provider first (7.80.0).

    Advisory, for the Models page's media rows: ``output`` is ``None`` when
    no source describes the model (unknown, never "text only"), ``tier`` names
    the rung the answer came from and ``source`` who stated it. ``modalities``
    is the runtime's kind ladder: where the provider's own list states a pair
    (tier 1-2), its outputs are the answer, as they are for the kind; otherwise
    models.dev's output list down its own rungs, exactly as before. Disk cache
    only, never a network call.

    ``live`` is OpenRouter's live list (7.84.0), placed as the kind places
    it: above models.dev's tiers 5-10 and in a gap, never above a bucket.
    """

    if modalities is not None:
        declared, declared_tier = modalities(provider_id, model_id)
        if (
            declared is not None
            and modalities_source(declared_tier) == KIND_SOURCE_PROVIDER_LISTING
        ):
            return _media_outputs(
                declared.outputs, declared_tier, KIND_SOURCE_PROVIDER_LISTING
            )
    output, tier = model_output_modalities_tiered(provider_id, model_id)
    answer = None if live is None else live(provider_id, model_id)
    pair = answer.modalities if answer is not None and answer.feeds_ladder else None
    if (
        answer is not None
        and pair is not None
        and live_wins_intrinsic(output, tier, pair.outputs)
    ):
        shown = _media_outputs(pair.outputs, None, KIND_SOURCE_OPENROUTER_LIVE)
        shown["tier"] = answer.tier_label
        return shown
    return _media_outputs(output, tier, KIND_SOURCE_MODELS_DEV)


def _media_outputs(
    output: Sequence[str] | None, tier: ResolutionTier | None, source: str
) -> dict[str, Any]:
    return {
        "output": None if output is None else list(output),
        "tier": None if tier is None else TIER_LABELS.get(tier, tier.name),
        "approximate": bool(tier is not None and tier.is_approximate),
        "source": None if output is None else source,
        "source_label": (
            None if output is None else MEDIA_OUTPUT_SOURCE_LABELS[source]
        ),
    }


def declared_model_kind(
    model_ref: str,
    placements: Mapping[str, frozenset[str]],
    modalities: ModalitiesLookup | None = None,
    kind_words: KindWordsLookup | None = None,
    live: LiveCatalogue | None = None,
    litellm: LiteLLMCatalogue | None = None,
    models_dev_type: ModelTypeLookup | None = None,
) -> ModelKind:
    """One ref's stated kind, from the ladder the caller hands in.

    The routes pass the request runtime's own two lookups
    (``model_modalities_lookup``, ``model_kind_words_lookup``: the provider's
    list first, then models.dev, then the provider's words), so the Models
    page, its media section and the lists they describe -- ``/v1/models``, the
    harness catalogues, the pickers -- cannot disagree about a model's kind
    (7.80.0). A caller rendering many rows passes one pair for all of them.
    With no lookup this reads models.dev alone, which is all a caller holding
    no provider record can ask. ``live`` is OpenRouter's live list (7.84.0),
    the same rung every list reads; ``litellm`` LiteLLM's map (7.85.0), bound
    only while LiteLLM pricing is on.
    """

    return resolve_model_kind(
        model_ref,
        modalities=modalities
        if modalities is not None
        else declared_modalities_lookup(),
        placements=placements,
        kind_words=kind_words,
        live=live,
        litellm=litellm,
        models_dev_type=models_dev_type
        if models_dev_type is not None
        else models_dev_type_lookup(),
    )


def model_kind_payload(
    kind: ModelKind, also_stated: ModelKind | None = None
) -> dict[str, Any]:
    """How the dashboard renders a :class:`ModelKind`.

    ``kinds`` is ``None`` when nothing stated one -- the "kind not known"
    group, never an empty list, which would mean "stated: none of these".
    ``also_stated`` (7.84.0) is OpenRouter's live statement where it differs
    from the rung that decided -- shown, never acted on; absent otherwise.
    """

    payload = _kind_fields(kind)
    if also_stated is not None:
        payload["also_stated"] = _kind_fields(also_stated)
    return payload


def _kind_fields(kind: ModelKind) -> dict[str, Any]:
    tier = kind.tier
    return {
        "kinds": (
            None
            if kind.kinds is None
            else [name for name in MODEL_KINDS if name in kind.kinds]
        ),
        "labels": (
            []
            if kind.kinds is None
            else [KIND_LABELS[name] for name in MODEL_KINDS if name in kind.kinds]
        ),
        "source": kind.source,
        "source_label": (
            None if kind.source is None else KIND_SOURCE_LABELS.get(kind.source)
        ),
        "tier": (
            kind.match
            if kind.match is not None
            else None
            if tier is None
            else TIER_LABELS.get(tier, tier.name)
        ),
        "approximate": bool(tier is not None and tier.is_approximate),
    }


#: Host-wide fact kinds that shape an outbound request and therefore belong on
#: every model row of that provider.
#:
#: Deliberately an allow-list rather than "every provider-wide fact": a
#: conditional-GET validator (``models_etag``) is plumbing for the catalogue
#: sweep and would add a row to every model on the page that tells the
#: operator nothing about their request. A tool-name ceiling is the opposite
#: -- it decides what the next body carries for this model -- and before
#: 7.23.0 a fact stored under :data:`PROVIDER_WIDE_MODEL_ID` had no row
#: anywhere at all.
ROW_WIDE_FACT_KINDS: frozenset[str] = frozenset(
    {
        "responses_tool_name_max_length",
        # Same test, same answer: a refused schema keyword decides what the
        # next body carries for every model behind this host's validator, so
        # it belongs on every model's row rather than on none of them.
        "responses_tool_schema_keyword",
        # A tools-count ceiling decides how many tools the next body offers
        # every model behind this host, so it is on every model's row too.
        "responses_tools_max_count",
        # A gateway's refused cache lifetime (7.105.0) is learned for the
        # whole host and stops lifetimes on every model behind it, so each of
        # those rows shows it -- with the Forget that re-opens it.
        "prompt_cache_lifetime_refused",
    }
)


def facts_for_row(
    learned: Mapping[str, Sequence[Mapping[str, Any]]],
    provider_id: str,
    model_id: str,
) -> list[Mapping[str, Any]]:
    """This model's own facts, plus the host-wide ones that shape its body."""

    rows = list(learned.get(learned_key(provider_id, model_id), ()))
    if model_id == PROVIDER_WIDE_MODEL_ID:
        return rows
    rows.extend(
        fact
        for fact in learned.get(learned_key(provider_id, PROVIDER_WIDE_MODEL_ID), ())
        if str(fact.get("fact_kind") or "") in ROW_WIDE_FACT_KINDS
    )
    return rows


def learned_key(provider_id: str, model_id: str) -> str:
    """The key a learned-fact lookup is addressed by, for one model."""

    return f"{provider_id}/{model_id}"


def _learned_disagreement(fact: Mapping[str, Any], claimed: Any) -> bool | None:
    """Whether a fact and the ladder's claim about the same field agree.

    ``None`` when the ladder has no claim to compare against -- an unknown is
    not a disagreement, and drawing it as one would make every unpublished
    field look like a catalogue caught lying.
    """

    if claimed is None:
        return None
    kind = str(fact.get("fact_kind") or "")
    value = fact.get("value")
    if kind == "output_cap":
        return isinstance(value, int) and isinstance(claimed, int) and value == claimed
    # Every other mapped kind is a bare negative: the fact says the capability
    # is absent, so the claim agrees only when it also says no.
    return claimed is False


def learned_payload(fact: Mapping[str, Any]) -> dict[str, Any]:
    """Render one stored fact for the Models page."""

    source = str(fact.get("source") or "")
    kind = str(fact.get("fact_kind") or "")
    return {
        "fact_kind": kind,
        "fact_label": FACT_KIND_LABELS.get(kind, kind),
        # Carried so *Forget* on this row names the row's own subject rather
        # than the model whose row it is drawn on. They are the same string
        # for every per-model fact; a host-wide one
        # (:data:`PROVIDER_WIDE_MODEL_ID`) is drawn on each affected model and
        # would otherwise be un-forgettable from the page that shows it.
        "model_id": str(fact.get("model_id") or ""),
        "value": fact.get("value"),
        "detail": fact.get("detail") or "",
        "source": source,
        "source_label": LEARNED_SOURCE_LABELS.get(source, source),
        "learned_at": fact.get("learned_at"),
        "last_confirmed_at": fact.get("last_confirmed_at"),
        "age_seconds": fact.get("age_seconds"),
        "ttl_seconds": fact.get("ttl_seconds"),
        # Stale means "no longer applied", never "deleted". The row stays so an
        # operator can see what MCC used to believe and why it stopped.
        "stale": bool(fact.get("stale")),
        "retired": bool(fact.get("retired")),
        "hits": fact.get("hits"),
        "evidence": fact.get("evidence") or "",
    }


def attach_learned_facts(
    capabilities: dict[str, Any], facts: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Hang each fact on the capability field it narrows, and list them all.

    The disagreement is the single most valuable thing this feature produces --
    it is a catalogue lying about a deployment -- so it is computed here and
    rendered without being clicked.
    """

    rendered: list[dict[str, Any]] = []
    for fact in facts:
        entry = learned_payload(fact)
        field_name = FACT_CAPABILITY_FIELDS.get(entry["fact_kind"])
        field = capabilities.get(field_name) if field_name else None
        if isinstance(field, dict):
            entry["field"] = field_name
            entry["agrees"] = _learned_disagreement(fact, _claimed(field))
            # Applied facts narrow the field they hang on; a stale one is
            # shown beside it and explicitly does not.
            field["learned"] = dict(entry)
        rendered.append(entry)
    return rendered


def _claimed(field: Mapping[str, Any]) -> Any:
    """The ladder's claim a learned fact is compared with.

    A value only OpenRouter's live list states (7.84.0) is no claim anything
    acts on, so the comparison is with what the ladder below it answered --
    ``None`` for a gap it filled, which is "nothing to compare".
    """

    if field.get("source") == LIVE_SOURCE:
        return field.get("ladder_value")
    return field.get("value")


def _modalities_text(modalities: DeclaredModalities) -> str:
    """``"text, image → text"``: what a model accepts, then what it produces."""

    return f"{', '.join(modalities.inputs)} → {', '.join(modalities.outputs)}"


def declared_payload(
    provider_id: str,
    model_id: str,
    declared: ProviderModelDeclaration | None,
    provider_tier: ResolutionTier | None,
    modalities_lookup: ModalitiesLookup | None = None,
) -> dict[str, dict[str, Any]]:
    """What the provider's own list says this model is, beside the ladder (7.79.0).

    Three rows, each in the capability panel's own shape:

    - ``declared_modalities`` walks the ladder like every other field: the
      provider's own row first (tier 1 or 2, as the record was found), then
      models.dev's declared pair down its ten rungs -- the same pair the kind
      is read from today. ``inputs``/``outputs`` carry the winning pair as
      lists so nothing has to parse the arrow back apart.
    - ``declared_type`` and ``declared_endpoints`` have no second source: only
      a provider's list publishes them, so they are the provider's words or
      "unknown".

    Display only. Nothing here feeds a kind, a list, a route or a price.
    """

    provider_modalities = None if declared is None else declared.modalities
    resolved, resolved_tier = (None, None)
    if provider_modalities is None:
        lookup = (
            modalities_lookup
            if modalities_lookup is not None
            else declared_modalities_tiered
        )
        resolved, resolved_tier = lookup(provider_id, model_id)
    shown = provider_modalities if provider_modalities is not None else resolved
    model_type = None if declared is None else declared.model_type
    endpoints = None if declared is None else declared.endpoints
    return {
        "declared_modalities": _laddered(
            None
            if provider_modalities is None
            else _modalities_text(provider_modalities),
            SOURCE_PROVIDER,
            provider_tier,
            (None if resolved is None else _modalities_text(resolved), resolved_tier),
            inputs=None if shown is None else list(shown.inputs),
            outputs=None if shown is None else list(shown.outputs),
        ),
        "declared_type": (
            _sourced(None, SOURCE_UNKNOWN)
            if model_type is None
            else _sourced(model_type, SOURCE_PROVIDER, provider_tier)
        ),
        "declared_endpoints": (
            _sourced(None, SOURCE_UNKNOWN)
            if endpoints is None
            else _sourced(list(endpoints), SOURCE_PROVIDER, provider_tier)
        ),
    }


def capability_payload(
    provider_id: str,
    model_id: str,
    info: ProviderModelInfo | None,
    provider_tier: ResolutionTier | None = None,
    dialect: ReasoningDialect | None = None,
    modalities_lookup: ModalitiesLookup | None = None,
    live: LiveCatalogue | None = None,
    litellm: LiteLLMCatalogue | None = None,
    display_facts: ModelDisplayFactsLookup | None = None,
) -> dict[str, Any]:
    """Read-only capability record for one model, tier-tagged per field.

    ``provider_tier`` is the rung the caller's own ``info`` was found at --
    tier 1 for an exact id, tier 2 when the pricing tag had to be stripped.
    It defaults to tier 1 because every existing caller looks the model up by
    its exact id.

    ``modalities_lookup`` is models.dev's declared-modalities lookup, bound
    once by a caller rendering many rows (the Models page binds it for the
    kind column already); ``None`` binds one for this row alone.

    ``live`` is OpenRouter's live list (7.84.0), applied by
    :func:`with_openrouter_live`; ``None`` is the record before 7.84.0.

    The display rows of 7.85.0 -- publication, retirement, knowledge cutoff,
    description -- are placed last by :func:`with_display_facts`, below
    whatever OpenRouter's live list already stated. ``litellm`` is LiteLLM's
    map, bound only while LiteLLM pricing is on; ``display_facts`` is
    models.dev's lookup for those rows, bound once by a caller rendering many
    rows (``None`` binds one for this row alone).
    """

    payload = _capability_payload(
        provider_id, model_id, info, provider_tier, dialect, modalities_lookup
    )
    if live is not None:
        payload = with_openrouter_live(payload, live(provider_id, model_id))
    return with_display_facts(
        payload,
        provider_id,
        model_id,
        info,
        provider_tier,
        display_facts=display_facts,
        litellm=None if litellm is None else litellm(provider_id, model_id),
    )


def _capability_payload(
    provider_id: str,
    model_id: str,
    info: ProviderModelInfo | None,
    provider_tier: ResolutionTier | None,
    dialect: ReasoningDialect | None,
    modalities_lookup: ModalitiesLookup | None,
) -> dict[str, Any]:
    described = models_dev_describes_provider(provider_id)
    provider_capability = _provider_reasoning(info)
    declared = None if info is None else info.declared
    if provider_tier is None and info is not None:
        provider_tier = ResolutionTier.PROVIDER_EXACT
    models_dev_capability, models_dev_tiers = model_reasoning_capability_tiered(
        provider_id, model_id
    )
    match = None if described else cross_provider_match(provider_id, model_id)

    provider_output = info.max_output_tokens if info is not None else None
    if provider_output is not None:
        output = _sourced(provider_output, SOURCE_PROVIDER, provider_tier)
    else:
        published, output_tier = model_output_limit_tiered(provider_id, model_id)
        if published is None:
            # Includes the case where the approximate tier matched but too few
            # of its rows published a limit to vote: unknown, not a guess.
            output = _sourced(None, SOURCE_UNKNOWN)
        elif output_tier is not None and output_tier.is_approximate:
            # The number the user most needs warned about: a mode across rows
            # that merely share a name. The counts reported are the ones the
            # vote was actually taken over, never the raw match count.
            output = _sourced(
                published,
                SOURCE_APPROXIMATE,
                output_tier,
                match_count=None if match is None else match.match_count,
                agreement=None if match is None else match.output_agreement,
                reporters=None if match is None else match.output_reporters,
            )
        else:
            output = _sourced(published, SOURCE_MODELS_DEV, output_tier)

    layers: dict[str, ModelReasoningCapability | None] = {
        SOURCE_PROVIDER: provider_capability,
        SOURCE_MODELS_DEV: models_dev_capability,
        SOURCE_APPROXIMATE: models_dev_capability,
    }
    reasoning: dict[str, Any] = {}
    for name in REASONING_FIELDS:
        source, tier = _reasoning_source(
            name,
            provider_capability,
            models_dev_capability,
            models_dev_tiers,
            provider_tier=provider_tier,
        )
        layer = layers.get(source)
        value = None if layer is None else _reasoning_field_value(layer, name)
        extra: dict[str, Any] = {}
        if source == SOURCE_APPROXIMATE and match is not None:
            extra = {"match_count": match.match_count}
        reasoning[name] = _sourced(value, source, tier, **extra)

    supported = info.supported_parameters if info is not None else None
    defaults = info.default_parameters if info is not None else None
    context = _provider_first(
        info.context_length if info is not None else None,
        None if declared is None else declared.context_length,
        provider_tier,
        model_context_length_tiered(provider_id, model_id),
        note=CONTEXT_LENGTH_SOURCE_NOTE,
    )
    vision = _vision_field(
        info.supports_vision if info is not None else None,
        declared,
        provider_tier,
        model_vision_tiered(provider_id, model_id),
    )
    # Tool support is derived from the gateway's own parameter list first --
    # ``derive_supports_tool_calls`` is the catalogue's copy of the same rule
    # -- and only then from models.dev's ``tool_call`` boolean. A gateway that
    # published no list has not said "no".
    derived_tools = (
        None
        if supported is None
        else bool(supported & frozenset({"tools", "tool_choice"}))
    )
    if derived_tools is None and declared is not None:
        # No parameter list, but the row's own capability words or flag said
        # (7.83.0): Novita ``features: ["function-calling"]``.
        derived_tools = declared.tool_calls
    tool_calls = _laddered(
        derived_tools,
        SOURCE_PROVIDER,
        provider_tier,
        model_tool_call_tiered(provider_id, model_id),
    )
    prices = model_prices_tiered(provider_id, model_id)
    return {
        "max_output_tokens": output,
        "context_length": context,
        "supports_vision": vision,
        # Three fields the page never carried at all, which is why a catalogue
        # could publish one and the page could not corroborate it.
        "supports_tool_calls": tool_calls,
        "input_price": _provider_first(
            info.input_price if info is not None else None,
            None if declared is None else declared.input_price,
            provider_tier,
            prices["input_price"],
        ),
        "output_price": _provider_first(
            info.output_price if info is not None else None,
            None if declared is None else declared.output_price,
            provider_tier,
            prices["output_price"],
        ),
        # No provider ``/models`` payload publishes a cache rate and
        # ``ProviderModelInfo`` has no field for one, so these two have no
        # cached rung at all and come off models.dev or not at all.
        "cache_read_price": _laddered(
            None, SOURCE_UNKNOWN, None, prices["cache_read_price"]
        ),
        "cache_write_price": _laddered(
            None, SOURCE_UNKNOWN, None, prices["cache_write_price"]
        ),
        # Almost nothing publishes a separate reasoning rate, and that is the
        # useful fact: where it is absent, reasoning tokens price as output,
        # which is what the hosts that publish nothing actually bill. Absent
        # is not zero and is rendered as "not reported".
        "reasoning_price": _laddered(
            None, SOURCE_UNKNOWN, None, prices["reasoning_price"]
        ),
        # Only a gateway publishes these two; models.dev has no equivalent, so
        # there is no second tier they could have come from.
        "supported_parameters": _sourced(
            None if supported is None else sorted(supported),
            SOURCE_UNKNOWN if supported is None else SOURCE_PROVIDER,
        ),
        "default_parameters": _sourced(
            None if defaults is None else [list(pair) for pair in defaults],
            SOURCE_UNKNOWN if defaults is None else SOURCE_PROVIDER,
        ),
        "reasoning": reasoning,
        "reasoning_dialect": dialect_payload(dialect),
        # Which of a multi-surface gateway's endpoints MCC will actually post
        # this model to, and why. ``None`` -- and therefore no row at all --
        # for every provider that has one surface, which is 39 of the 41.
        # ``include_preferences=False`` keeps the cached capability half and
        # ``test_metadata_ladder_equality.py`` byte-identical; the route
        # enriches multi-door rows beside the merge via
        # :func:`with_surface_preferences`.
        "response_surface": response_surface_payload(
            provider_id, model_id, include_preferences=False
        ),
        # What the provider's own list says the model is (7.79.0). Appended
        # last: every key above is exactly what it was before.
        **declared_payload(
            provider_id,
            model_id,
            None if info is None else info.declared,
            provider_tier,
            modalities_lookup,
        ),
    }


#: Numbers OpenRouter's live list fills only where every rung above it said
#: nothing (7.84.0): provider, then models.dev, then OpenRouter last.
LIVE_GAP_FIELDS: tuple[str, ...] = (
    "max_output_tokens",
    "context_length",
    "input_price",
    "output_price",
    "cache_read_price",
    "cache_write_price",
    "reasoning_price",
)
#: Intrinsic flags it answers above models.dev's tiers 5-10 and in a gap, and
#: never above the provider's own statement or a models.dev bucket.
LIVE_INTRINSIC_FIELDS: tuple[str, ...] = ("supports_vision", "supports_tool_calls")
#: Its three display facts, each a row of its own while the rung is on. The
#: listing date is the day OpenRouter listed the model, never its release.
LIVE_DISPLAY_FIELDS: tuple[tuple[str, str], ...] = (
    ("description", "description"),
    ("knowledge_cutoff", "knowledge_cutoff"),
    ("listed_on_openrouter", "listed_at"),
)
LISTED_ON_OPENROUTER_NOTE = (
    "The day OpenRouter added it to its list -- not the model's release date."
)


def _statement(field: Mapping[str, Any]) -> dict[str, Any]:
    """One field's answer and who gave it, for a second statement beside it."""

    return {
        "value": field.get("value"),
        "source": field.get("source"),
        "source_label": field.get("source_label"),
        "tier": field.get("tier"),
        "tier_label": field.get("tier_label"),
    }


def with_operator_context_length(
    payload: Mapping[str, Any], stated: StatedContextLength | None
) -> dict[str, Any]:
    """A capability record with the operator's context window placed (7.87.0).

    Applied last, after OpenRouter's live list and the display rows, so it
    sits above every rung. What the ladder answered is kept beside it as
    ``also_stated`` -- the extracted number and the rung that gave it -- so
    the page always shows both. ``stated is None`` (nothing on the row)
    returns the record unchanged.
    """

    out = dict(payload)
    if stated is None:
        return out
    base = out.get("context_length") or {}
    field: dict[str, Any] = {
        "value": stated.value,
        "source": SOURCE_OPERATOR,
        "source_label": SOURCE_OPERATOR_LABEL,
        "approximate": False,
        "reference": False,
        "tier": None,
        "tier_label": None,
        "note": (
            OPERATOR_CONTEXT_LENGTH_NOTE
            if stated.value is not None
            else OPERATOR_CONTEXT_UNKNOWN_NOTE
        ),
    }
    if base.get("value") is not None:
        field["also_stated"] = _statement(base)
    out["context_length"] = field
    return out


def _live_statement(value: Any, answer: LiveModel) -> dict[str, Any]:
    return {
        "value": value,
        "source": LIVE_SOURCE,
        "source_label": LIVE_SOURCE_LABEL,
        "tier": None,
        "tier_label": answer.tier_label,
        "openrouter_ids": list(answer.slugs),
    }


def _live_note(answer: LiveModel, note: str = LIVE_NOTE) -> str:
    return f"{answer.tier_label} ({', '.join(answer.slugs)}). {note}"


def _live_field(
    value: Any, answer: LiveModel, base: Mapping[str, Any], **extra: Any
) -> dict[str, Any]:
    """A field OpenRouter's live list answers, with what it stands in for.

    ``ladder_value`` is what the ladder below it answered -- ``None`` for a
    gap -- and is what a learned fact is compared with (:func:`_claimed`).
    Where that was a different value, both are shown (``also_stated``).
    """

    field: dict[str, Any] = {
        "value": value,
        "source": LIVE_SOURCE,
        "source_label": LIVE_SOURCE_LABEL,
        "approximate": False,
        "reference": False,
        "tier": None,
        "tier_label": answer.tier_label,
        "note": _live_note(answer),
        "openrouter_ids": list(answer.slugs),
        "ladder_value": base.get("value"),
    }
    field.update(extra)
    if base.get("value") is not None and base.get("value") != value:
        field["also_stated"] = _statement(base)
    if "learned" in base:
        field["learned"] = base["learned"]
    return field


def _live_intrinsic(
    field: Mapping[str, Any], value: Any, answer: LiveModel, **extra: Any
) -> Mapping[str, Any]:
    """An intrinsic field with the live answer placed: replaced, beside, or neither."""

    existing = field.get("value")
    if live_wins_intrinsic(existing, field.get("tier"), value):
        return _live_field(value, answer, field, **extra)
    if value is not None and existing is not None and value != existing:
        beside = dict(field)
        beside["also_stated"] = _live_statement(value, answer)
        return beside
    return field


def with_openrouter_live(
    payload: Mapping[str, Any], answer: LiveModel | None
) -> dict[str, Any]:
    """A capability record with OpenRouter's live answer placed per field (7.84.0).

    Called only while the rung is on and a list is stored; ``answer`` is
    ``None`` when the live list has no match for this model. Numbers fill
    gaps only; intrinsic flags go above models.dev's OpenRouter copy and the
    vote and never above a provider or a bucket, with both statements shown
    where they differ; the three display facts become rows of their own. For
    OpenRouter's own models (``own_list``) only those three are read.
    Everything else in ``payload`` is returned as it was.
    """

    out = dict(payload)
    if answer is not None and answer.feeds_ladder:
        for name in LIVE_GAP_FIELDS:
            field = out.get(name)
            value = getattr(answer, name)
            if isinstance(field, Mapping) and live_fills_gap(field.get("value"), value):
                out[name] = _live_field(value, answer, field)
        for name in LIVE_INTRINSIC_FIELDS:
            field = out.get(name)
            if isinstance(field, Mapping):
                out[name] = _live_intrinsic(field, getattr(answer, name), answer)
        reasoning = out.get("reasoning")
        if isinstance(reasoning, Mapping) and isinstance(
            reasoning.get("can_reason"), Mapping
        ):
            placed = dict(reasoning)
            placed["can_reason"] = _live_intrinsic(
                reasoning["can_reason"], answer.can_reason, answer
            )
            out["reasoning"] = placed
        modalities = out.get("declared_modalities")
        if isinstance(modalities, Mapping) and answer.modalities is not None:
            # The "accepts -> produces" row keeps the words it showed: a gap is
            # filled and a different pair is shown beside it, but a stated pair
            # is never re-worded (OpenRouter writes ``file`` where models.dev
            # writes ``pdf``). The KIND follows the rung's placement; this row
            # is the words, and words that were shown stay shown.
            pair = answer.modalities
            text = _modalities_text(pair)
            if modalities.get("value") is None:
                out["declared_modalities"] = _live_field(
                    text,
                    answer,
                    modalities,
                    inputs=list(pair.inputs),
                    outputs=list(pair.outputs),
                )
            elif modalities.get("value") != text:
                beside = dict(modalities)
                beside["also_stated"] = _live_statement(text, answer)
                out["declared_modalities"] = beside
    for key, attr in LIVE_DISPLAY_FIELDS:
        value = None if answer is None else getattr(answer, attr)
        if answer is None or value is None:
            out[key] = _sourced(None, SOURCE_UNKNOWN)
            continue
        out[key] = {
            "value": value,
            "source": LIVE_SOURCE,
            "source_label": LIVE_SOURCE_LABEL,
            "approximate": False,
            "reference": False,
            "tier": None,
            "tier_label": answer.tier_label,
            "note": _live_note(
                answer,
                LISTED_ON_OPENROUTER_NOTE
                if key == "listed_on_openrouter"
                else "Shown only; nothing reads it.",
            ),
            "openrouter_ids": list(answer.slugs),
        }
    return out


# -- 7.85.0: publication, retirement, knowledge cutoff, description ----------
#
# Display only: the four rows below are drawn on the Models page and listed in
# the catalogue provenance, and nothing routes, lists or prices on them. Each
# walks its own ladder, provider official first (user decisions 2026-10-08
# 20:57-21:00 and 21:00):
#
# - retirement: the vendor's own client catalogue -> the provider's list ->
#   LiteLLM's map (only while LiteLLM pricing is on) -> models.dev's
#   ``deprecated`` flag (a flag, never a day);
# - publication: the provider's list (a day it publishes; the OpenRouter
#   dialect's ``created`` is OpenRouter's listing day and is never read as one)
#   -> models.dev's release date down its ladder, a split vote to the earliest;
# - knowledge cutoff, description: the provider's list -> OpenRouter's live
#   list (7.84.0's rows) -> models.dev. Where the provider's own list says the
#   same as OpenRouter's, the badge is the provider's; where it says something
#   else, the provider's words are shown and OpenRouter's stay beside them
#   ("also stated") -- provider first since 7.86.0 (7.85.0 kept OpenRouter's
#   words shown there and the provider's beside them).

#: The four rows, in the order they are added to the record.
DISPLAY_FACT_FIELDS: tuple[str, ...] = (
    "description",
    "knowledge_cutoff",
    "retires_at",
    "published_at",
)
PUBLISHED_BY_PROVIDER_NOTE = (
    "The day the provider's own model list says it published this model. "
    "Shown only; nothing reads it."
)
RELEASED_PER_MODELS_DEV_NOTE = (
    "The vendor's release day, as models.dev catalogues it. Shown only; "
    "nothing reads it."
)
RETIRES_BY_PROVIDER_NOTE = (
    "The day the provider's own model list says it stops serving this model. "
    "Shown only: the model stays listed and routable."
)
RETIRES_BY_VENDOR_CLIENT_NOTE = (
    "The vendor's own client catalogue publishes this retirement. Shown only: "
    "the model stays listed and routable."
)
RETIRES_BY_LITELLM_NOTE = (
    "LiteLLM's model map lists this deprecation day (read because LiteLLM "
    "pricing is on). Shown only: the model stays listed and routable."
)
DEPRECATED_BY_MODELS_DEV = "deprecated (no date published)"
DEPRECATED_BY_MODELS_DEV_NOTE = (
    "models.dev marks this model deprecated and publishes no day. Shown only: "
    "the model stays listed and routable."
)
DISPLAY_ONLY_NOTE = "Shown only; nothing reads it."
LITELLM_ENDPOINTS_NOTE = (
    "LiteLLM's model map lists these endpoints (read because LiteLLM pricing "
    "is on); the provider's own list names none. Shown only."
)


#: models.dev's display-fact lookup, named here for callers outside this module
#: (the import policy lets only this module read ``models_dev`` directly).
type DisplayFactsLookup = ModelDisplayFactsLookup


def bound_display_facts() -> DisplayFactsLookup:
    """models.dev's display-fact lookup, bound once for a caller with many rows."""

    return model_display_facts_lookup()


def _litellm_field(
    value: Any, statement: LiteLLMStatement[Any], note: str
) -> dict[str, Any]:
    return {
        "value": value,
        "source": LITELLM_SOURCE,
        "source_label": LITELLM_SOURCE_LABEL,
        "approximate": False,
        "reference": False,
        "tier": None,
        "tier_label": statement.tier_label,
        "note": note,
    }


def _models_dev_field(
    value: Any, tier: ResolutionTier | None, note: str
) -> dict[str, Any]:
    source = (
        SOURCE_APPROXIMATE
        if tier is not None and tier.is_approximate
        else SOURCE_MODELS_DEV
    )
    return _sourced(value, source, tier, note=note)


def _display_text_row(
    existing: Any,
    provider_value: str | None,
    provider_tier: ResolutionTier | None,
    models_dev: tuple[str | None, ResolutionTier | None],
) -> dict[str, Any]:
    """Knowledge cutoff or description: provider -> OpenRouter live -> models.dev.

    ``existing`` is the row 7.84.0's OpenRouter live rung built (absent while
    that rung is off). The provider's own statement answers first, always
    (the user's provider-first rule): where OpenRouter's live list says the
    same, the badge is the provider's; where it says something else, the
    provider's words are shown and OpenRouter's stay beside them ("also
    stated") -- 7.85.0 kept OpenRouter's shown there and put the provider's
    beside it, which 7.86.0 turns round. Where the provider says nothing,
    OpenRouter's live row stands, then models.dev down its ladder.
    """

    provider = (
        None
        if provider_value is None
        else _sourced(
            provider_value, SOURCE_PROVIDER, provider_tier, note=DISPLAY_ONLY_NOTE
        )
    )
    if isinstance(existing, Mapping) and existing.get("value") is not None:
        if provider is None:
            return dict(existing)
        if provider_value != existing.get("value"):
            beside = _statement(existing)
            if "openrouter_ids" in existing:
                beside["openrouter_ids"] = existing["openrouter_ids"]
            provider["also_stated"] = beside
        return provider
    if provider is not None:
        return provider
    value, tier = models_dev
    if value is None:
        return _sourced(None, SOURCE_UNKNOWN)
    return _models_dev_field(value, tier, DISPLAY_ONLY_NOTE)


def _retirement_row(
    info: ProviderModelInfo | None,
    provider_tier: ResolutionTier | None,
    litellm: LiteLLMModel | None,
    deprecated: tuple[bool | None, ResolutionTier | None],
) -> dict[str, Any]:
    """The vendor's client -> the provider's list -> LiteLLM -> models.dev's flag."""

    listing = None if info is None else info.listing
    if listing is not None and listing.retirement_at:
        return _sourced(
            listing.retirement_at,
            SOURCE_PROVIDER,
            None,
            source_label=PROVENANCE_LABELS.get(listing.provenance, "vendor client"),
            note=RETIRES_BY_VENDOR_CLIENT_NOTE,
        )
    declared = None if info is None else info.declared
    if declared is not None and declared.retires_at is not None:
        return _sourced(
            declared.retires_at,
            SOURCE_PROVIDER,
            provider_tier,
            note=RETIRES_BY_PROVIDER_NOTE,
        )
    if litellm is not None and litellm.deprecation_date is not None:
        statement = litellm.deprecation_date
        return _litellm_field(statement.value, statement, RETIRES_BY_LITELLM_NOTE)
    flag, tier = deprecated
    if flag is True:
        return _models_dev_field(
            DEPRECATED_BY_MODELS_DEV, tier, DEPRECATED_BY_MODELS_DEV_NOTE
        )
    return _sourced(None, SOURCE_UNKNOWN)


def _publication_row(
    declared: ProviderModelDeclaration | None,
    provider_tier: ResolutionTier | None,
    released: tuple[str | None, ResolutionTier | None],
) -> dict[str, Any]:
    """The provider's list -> models.dev's release date. Never a listing day.

    OpenRouter's live list states no publication day -- its only date is the
    day OpenRouter listed the model, shown in its own row and never here.
    """

    if declared is not None and declared.published_at is not None:
        return _sourced(
            declared.published_at,
            SOURCE_PROVIDER,
            provider_tier,
            note=PUBLISHED_BY_PROVIDER_NOTE,
        )
    value, tier = released
    if value is None:
        return _sourced(None, SOURCE_UNKNOWN)
    return _models_dev_field(value, tier, RELEASED_PER_MODELS_DEV_NOTE)


def with_display_facts(
    payload: Mapping[str, Any],
    provider_id: str,
    model_id: str,
    info: ProviderModelInfo | None,
    provider_tier: ResolutionTier | None = None,
    *,
    display_facts: ModelDisplayFactsLookup | None = None,
    litellm: LiteLLMModel | None = None,
) -> dict[str, Any]:
    """A capability record with the four 7.85.0 display rows placed.

    Applied last, after OpenRouter's live list: ``description`` and
    ``knowledge_cutoff`` extend that rung's rows (or are new rows when it is
    off), ``retires_at`` and ``published_at`` are new. ``litellm`` is what
    LiteLLM's map states about this model while LiteLLM pricing is on --
    a retirement day, and endpoints where the provider's list names none.
    Every other key of ``payload`` is returned exactly as it was.
    """

    out = dict(payload)
    declared = None if info is None else info.declared
    if provider_tier is None and info is not None:
        provider_tier = ResolutionTier.PROVIDER_EXACT
    lookup = display_facts if display_facts is not None else bound_display_facts()
    facts = lookup(provider_id, model_id)
    out["description"] = _display_text_row(
        out.get("description"),
        None if declared is None else declared.description,
        provider_tier,
        facts.description,
    )
    out["knowledge_cutoff"] = _display_text_row(
        out.get("knowledge_cutoff"),
        None if declared is None else declared.knowledge_cutoff,
        provider_tier,
        facts.knowledge_cutoff,
    )
    out["retires_at"] = _retirement_row(info, provider_tier, litellm, facts.deprecated)
    out["published_at"] = _publication_row(declared, provider_tier, facts.release_date)
    endpoints = out.get("declared_endpoints")
    if (
        litellm is not None
        and litellm.endpoints is not None
        and isinstance(endpoints, Mapping)
        and endpoints.get("value") is None
    ):
        statement = litellm.endpoints
        out["declared_endpoints"] = _litellm_field(
            list(statement.value), statement, LITELLM_ENDPOINTS_NOTE
        )
    return out


def _discovered_surface_entries(
    provider_id: str, model_id: str
) -> list[dict[str, Any]]:
    """Known, non-guessed surfaces for one multi-door model, in discovery order (Q10)."""

    entries: list[dict[str, Any]] = []
    last_confirmed = learned_surface_last_confirmed(provider_id, model_id)
    for candidate in catalogue_discovered_surfaces(provider_id, model_id):
        entry: dict[str, Any] = {
            "value": candidate.surface.value,
            "label": SURFACE_VALUE_LABELS[candidate.surface],
            "source": candidate.source.value,
            "detail": candidate.detail,
        }
        if candidate.source is ResponseSurfaceSource.LEARNED and last_confirmed:
            entry["last_confirmed"] = last_confirmed
        entries.append(entry)
    return entries


def _preferred_refusal_message(
    provider_id: str,
    model_id: str,
    preferred: str,
    serving: ResponseSurface,
) -> str:
    """Format the Q9 refusal readout when the host refused ``preferred`` recently."""

    if not preferred:
        return ""
    try:
        pref_surface = ResponseSurface(preferred)
    except ValueError:
        return ""
    refused_at = preferred_surface_refusal_time(provider_id, model_id, pref_surface)
    if refused_at is None:
        return ""
    pref_name = SURFACE_SHORT_LABELS.get(pref_surface, preferred)
    if serving is ResponseSurface.UNSERVABLE:
        return (
            f"you prefer {pref_name}; this host refused it at {refused_at}; "
            "currently unservable"
        )
    serving_name = SURFACE_SHORT_LABELS.get(serving, serving.value)
    return (
        f"you prefer {pref_name}; this host refused it at {refused_at}; "
        f"serving {serving_name}"
    )


def response_surface_payload(
    provider_id: str,
    model_id: str,
    *,
    include_preferences: bool = True,
) -> dict[str, Any] | None:
    """The wire surface for one model, in the capability row's own shape.

    ``unservable`` is a value like any other here, and it always carries the
    reason in ``note``: a model this provider cannot reach keeps its row and
    says why, because a catalogue that quietly drops a model the vendor is
    giving away is the failure this whole feature exists to avoid.
    """

    resolved = catalogue_surface(provider_id, model_id)
    if resolved is None:
        return None
    speakable = speakable_surfaces(provider_id)
    payload: dict[str, Any] = {
        "value": resolved.surface.value,
        "source": resolved.source.value,
        "source_label": SURFACE_SOURCE_LABELS.get(resolved.source, resolved.source),
        "approximate": False,
        "reference": False,
        "tier": None,
        "tier_label": None,
        "note": resolved.detail,
        "label": resolved.label,
        # The surfaces this host *declares*, which is exactly the set the
        # operator may choose between. Offering more would be offering a door
        # the resolver would fold straight back to ``unservable``; offering
        # fewer would hide one the host says it serves.
        "offered": [
            {"value": surface.value, "label": SURFACE_VALUE_LABELS[surface]}
            for surface in speakable
        ],
        "override": override_response_surface(provider_id, model_id),
    }
    if not include_preferences:
        return payload
    overrides = current_model_overrides()
    effective, scope, model_val, provider_val = overrides.preferred_surface_detail(
        provider_id, model_ref_for(provider_id, model_id)
    )
    preferred_note = ""
    if effective:
        offered_values = {surface.value for surface in speakable}
        if effective not in offered_values:
            preferred_note = (
                f"Preferred surface {effective!r} is not declared for "
                f"{provider_id} and is ignored for this model."
            )
    payload["discovered"] = _discovered_surface_entries(provider_id, model_id)
    payload["preferred"] = effective or ""
    payload["preferred_scope"] = scope
    payload["model_preferred"] = model_val or ""
    payload["provider_preferred"] = provider_val or ""
    payload["preferred_refusal"] = _preferred_refusal_message(
        provider_id, model_id, effective or "", resolved.surface
    )
    payload["preferred_note"] = preferred_note
    return payload


def with_surface_preferences(
    page: dict[str, Any],
    overrides: ModelParameterOverrides,
    *,
    custom_surfaces_by_provider: Mapping[str, Sequence[str]] | None = None,
    observed_by_provider: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    unlabeled_by_provider: Mapping[str, Mapping[str, Any]] | None = None,
    unlabeled_by_model: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Attach live surface preferences, endpoint summaries, and model readouts.

    Applied on the Models page route outside ``build_capability_half`` so the
    pinned capability snapshot stays byte-identical and learned surface/refusal
    facts are never served stale from the disk cache. Writable
    ``surface_preference`` choosers remain strictly gated on ``len(offered) >= 2``
    while read-only ``endpoint_summary`` and ``endpoint_readout`` are emitted
    for every provider and model (single-door and multi-door).
    """

    custom_map = custom_surfaces_by_provider or {}
    observed_map = observed_by_provider or {}
    unlabeled_prov_map = unlabeled_by_provider or {}
    unlabeled_model_map = unlabeled_by_model or {}
    for provider in page.get("providers", []) or []:
        provider_id = str(provider.get("provider_id") or "")
        custom_surfaces = tuple(custom_map.get(provider_id) or ())
        models = provider.get("models", []) or []
        model_ids = tuple(
            str(model.get("model_id") or "")
            for model in models
            if model.get("model_id")
        )
        offered = speakable_surfaces(provider_id)
        if len(offered) >= 2:
            provider_row = overrides.providers.get(
                normalize_override_key(provider_id), {}
            )
            raw_pref = provider_row.get(PREFERRED_SURFACE_OVERRIDE)
            provider_pref = (
                raw_pref.strip()
                if isinstance(raw_pref, str) and raw_pref.strip()
                else ""
            )
            provider["surface_preference"] = {
                "offered": [
                    {"value": surface.value, "label": SURFACE_VALUE_LABELS[surface]}
                    for surface in offered
                ],
                "preferred": provider_pref,
            }
        observed_rows = provider.get("endpoint_observations")
        if observed_rows is None:
            observed_rows = observed_map.get(provider_id)
        provider["endpoint_summary"] = provider_endpoint_summary(
            provider_id,
            custom_surfaces=custom_surfaces,
            model_ids=model_ids,
            overrides=overrides,
            observed_rows=observed_rows,
            unlabeled_attempt=unlabeled_prov_map.get(provider_id),
        )
        for model in models:
            model_id = str(model.get("model_id") or "")
            pref_payload: dict[str, Any] | None = None
            if model_id and len(offered) >= 2:
                pref_payload = response_surface_payload(
                    provider_id, model_id, include_preferences=True
                )
                if pref_payload is not None:
                    model["surface_preference"] = pref_payload
            if model_id:
                model_ref = str(
                    model.get("model_ref") or model_ref_for(provider_id, model_id)
                )
                readout = model_endpoint_readout(
                    provider_id,
                    model_id,
                    custom_surfaces=custom_surfaces,
                    surface_pref=pref_payload,
                    last_used=model.get("last_used_endpoint"),
                    unlabeled_attempt=unlabeled_model_map.get(model_ref),
                )
                model["endpoint_readout"] = readout
                if (
                    model.get("last_used_endpoint") is None
                    and readout.get("last_used") is not None
                ):
                    model["last_used_endpoint"] = dict(readout["last_used"])
    return page


_ENDPOINT_DISPLAY_LABELS: dict[str, str] = {
    ResponseSurface.CHAT_COMPLETIONS.value: SURFACE_VALUE_LABELS[
        ResponseSurface.CHAT_COMPLETIONS
    ],
    ResponseSurface.RESPONSES.value: SURFACE_VALUE_LABELS[ResponseSurface.RESPONSES],
    ResponseSurface.MESSAGES.value: SURFACE_VALUE_LABELS[ResponseSurface.MESSAGES],
    "v1internal": "Cloud Code Internal (v1internal)",
}

_ENDPOINT_SHORT_LABELS: dict[str, str] = {
    ResponseSurface.CHAT_COMPLETIONS.value: SURFACE_SHORT_LABELS[
        ResponseSurface.CHAT_COMPLETIONS
    ],
    ResponseSurface.RESPONSES.value: SURFACE_SHORT_LABELS[ResponseSurface.RESPONSES],
    ResponseSurface.MESSAGES.value: SURFACE_SHORT_LABELS[ResponseSurface.MESSAGES],
    "v1internal": "v1internal",
}

_SINGLE_DOOR_PROVIDER_SURFACES: dict[str, tuple[tuple[str, str], ...]] = {
    "anthropic": (
        (
            ResponseSurface.MESSAGES.value,
            SURFACE_VALUE_LABELS[ResponseSurface.MESSAGES],
        ),
    ),
    "anthropic_oauth": (
        (
            ResponseSurface.MESSAGES.value,
            SURFACE_VALUE_LABELS[ResponseSurface.MESSAGES],
        ),
    ),
    "chatgpt_oauth": (
        (ResponseSurface.RESPONSES.value, "Responses (/codex/responses)"),
    ),
    "openai": ((ResponseSurface.RESPONSES.value, "Responses (/codex/responses)"),),
    "antigravity_oauth": (("v1internal", "Cloud Code Internal (v1internal)"),),
}


def _endpoint_entry(value: str, label: str | None = None) -> dict[str, str]:
    resolved = label or _ENDPOINT_DISPLAY_LABELS.get(value, value)
    return {"value": value, "label": resolved}


def _short_endpoint_label(value: str) -> str:
    return _ENDPOINT_SHORT_LABELS.get(value, value)


def _can_speak_entries_for_provider(
    provider_id: str,
    *,
    custom_surfaces: Sequence[str] = (),
) -> list[dict[str, str]]:
    """Ordered non-empty wire endpoints MCC can speak to ``provider_id``."""

    speakable = speakable_surfaces(provider_id)
    if speakable:
        entries = [_endpoint_entry(surface.value) for surface in speakable]
        if provider_id == COMMANDCODE_PROVIDER_ID and all(
            item["value"] != ResponseSurface.MESSAGES.value for item in entries
        ):
            entries.append(_endpoint_entry(ResponseSurface.MESSAGES.value))
        return entries
    if custom_surfaces:
        return [
            _endpoint_entry(surface.strip())
            for surface in custom_surfaces
            if isinstance(surface, str) and surface.strip()
        ] or [_endpoint_entry(ResponseSurface.CHAT_COMPLETIONS.value)]
    mapped = _SINGLE_DOOR_PROVIDER_SURFACES.get(provider_id)
    if mapped is not None:
        return [_endpoint_entry(value, label) for value, label in mapped]
    return [_endpoint_entry(ResponseSurface.CHAT_COMPLETIONS.value)]


def _observed_entries_for_provider(
    provider_id: str,
    *,
    observed_rows: Sequence[Mapping[str, Any]] | None = None,
    learned: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    seen_surfaces: set[str] = set()
    for row in observed_rows or ():
        surface = str(row.get("surface") or "").strip()
        if not surface:
            continue
        seen_surfaces.add(surface)
        entries.append(
            {
                "surface": surface,
                "label": _short_endpoint_label(surface),
                "count": int(row.get("count") or 0),
                "last_used_at": row.get("last_used_at"),
                "last_outcome": str(row.get("last_outcome") or ""),
                "source": "request_log",
            }
        )
    if learned:
        prefix = f"{provider_id}/"
        for model_ref, facts in learned.items():
            if not model_ref.startswith(prefix):
                continue
            for fact in facts or ():
                if fact.get("retired") or fact.get("fact_kind") != "response_surface":
                    continue
                detail = str(fact.get("detail") or "").strip()
                if not detail or detail in seen_surfaces:
                    continue
                seen_surfaces.add(detail)
                entries.append(
                    {
                        "surface": detail,
                        "label": _short_endpoint_label(detail),
                        "count": 0,
                        "last_used_at": fact.get("observed_at"),
                        "last_outcome": "learned",
                        "source": "learned",
                    }
                )
    return entries


def provider_endpoint_summary(
    provider_id: str,
    *,
    custom_surfaces: Sequence[str] = (),
    model_ids: Sequence[str] = (),
    overrides: ModelParameterOverrides | None = None,
    observed_rows: Sequence[Mapping[str, Any]] | None = None,
    learned: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    unlabeled_attempt: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Uniform read-only + optional multi-door chooser endpoint summary."""

    publishes_counts = cached_provider_http_endpoints(provider_id, model_ids)
    publishes = [
        {"value": token, "label": token, "model_count": count}
        for token, count in publishes_counts
    ]
    can_speak = _can_speak_entries_for_provider(
        provider_id, custom_surfaces=custom_surfaces
    )
    observed = _observed_entries_for_provider(
        provider_id, observed_rows=observed_rows, learned=learned
    )
    if not observed and len(can_speak) == 1 and isinstance(unlabeled_attempt, Mapping):
        sole_surface = can_speak[0]["value"]
        observed.append(
            {
                "surface": sole_surface,
                "label": _short_endpoint_label(sole_surface),
                "count": int(unlabeled_attempt.get("count") or 0),
                "last_used_at": unlabeled_attempt.get("last_used_at"),
                "last_outcome": str(unlabeled_attempt.get("last_outcome") or ""),
                "source": "request_log",
            }
        )
    speakable = speakable_surfaces(provider_id)
    if len(speakable) < 2 and len(custom_surfaces) >= 2:
        offered_values = tuple(
            s.strip() for s in custom_surfaces if isinstance(s, str) and s.strip()
        )
    else:
        offered_values = tuple(surface.value for surface in speakable)

    surface_preference: dict[str, Any] | None = None
    if len(offered_values) >= 2:
        active_overrides = (
            overrides if overrides is not None else current_model_overrides()
        )
        provider_row = active_overrides.providers.get(
            normalize_override_key(provider_id), {}
        )
        raw_pref = provider_row.get(PREFERRED_SURFACE_OVERRIDE)
        preferred = (
            raw_pref.strip() if isinstance(raw_pref, str) and raw_pref.strip() else ""
        )
        surface_preference = {
            "offered": [_endpoint_entry(value) for value in offered_values],
            "preferred": preferred,
        }

    speaks_short = ", ".join(_short_endpoint_label(item["value"]) for item in can_speak)
    if publishes:
        pub_short = ", ".join(str(item["value"]) for item in publishes[:3])
        if len(publishes) > 3:
            pub_short += ", ..."
        face_text = f"Speaks: {speaks_short} · Publishes: {pub_short}"
    else:
        face_text = f"Speaks: {speaks_short}"

    return {
        "publishes": publishes,
        "can_speak": can_speak,
        "observed": observed,
        "surface_preference": surface_preference,
        "default_ladder": _default_ladder_preview(offered_values),
        "face_text": face_text,
    }


_LADDER_FAMILIES: tuple[tuple[ClientFamily, str, ResponseSurface], ...] = (
    (
        ClientFamily.ANTHROPIC,
        "Harness requests Messages (/v1/messages)",
        ResponseSurface.MESSAGES,
    ),
    (
        ClientFamily.OPENAI,
        "Harness requests Responses (/v1/responses)",
        ResponseSurface.RESPONSES,
    ),
)

_KNOWN_ROUTING_SURFACES = frozenset(
    {"messages", "responses", "chat_completions", "generate_content", "v1internal"}
)


def _default_ladder_preview(offered_values: Sequence[str]) -> list[dict[str, Any]]:
    """Compute the active Auto fallback ladder per inbound family from offered doors."""

    discovered: list[ResponseSurface] = []
    for raw_val in offered_values:
        try:
            surface = ResponseSurface(raw_val)
        except ValueError:
            continue
        if surface not in discovered:
            discovered.append(surface)
    if len(discovered) < 2:
        return []

    preview: list[dict[str, Any]] = []
    for family, harness_label, direct_surface in _LADDER_FAMILIES:
        preference = CLIENT_FAMILY_ORDER.get(family, ())
        ordered = tuple(
            sorted(
                discovered,
                key=lambda surface: (
                    preference.index(surface)
                    if surface in preference
                    else len(preference),
                    discovered.index(surface),
                ),
            )
        )
        steps: list[dict[str, Any]] = []
        step_texts: list[str] = []
        for surface in ordered:
            translated = surface is not direct_surface
            mode = "with translation" if translated else "direct"
            short_label = SURFACE_SHORT_LABELS.get(surface, surface.value)
            steps.append(
                {
                    "value": surface.value,
                    "label": SURFACE_VALUE_LABELS.get(surface, surface.value),
                    "short_label": short_label,
                    "translated": translated,
                    "mode": mode,
                }
            )
            step_texts.append(f"{short_label} ({mode})")
        preview.append(
            {
                "family": family.value,
                "harness_label": harness_label,
                "steps": steps,
                "text": " \u2192 ".join(step_texts),
            }
        )
    return preview


def _inbound_endpoint_info(endpoint: Any, protocol: Any) -> dict[str, str]:
    raw_ep = str(endpoint or "").strip()
    raw_proto = str(protocol or "").strip()
    ep = raw_ep.lower()
    proto = raw_proto.lower()

    if "/messages" in ep:
        return {
            "value": "messages",
            "path": raw_ep,
            "label": f"Messages ({raw_ep})",
            "short_label": "Messages",
        }
    if "/responses" in ep:
        return {
            "value": "responses",
            "path": raw_ep,
            "label": f"Responses ({raw_ep})",
            "short_label": "Responses",
        }
    if "/chat/completions" in ep:
        return {
            "value": "chat_completions",
            "path": raw_ep,
            "label": f"Chat Completions ({raw_ep})",
            "short_label": "Chat Completions",
        }
    if "/v1beta" in ep or "generatecontent" in ep:
        return {
            "value": "generate_content",
            "path": raw_ep,
            "label": "Gemini (/v1beta generateContent)",
            "short_label": "Gemini",
        }
    if proto in {"anthropic", "anthropic_messages", "messages"}:
        path = raw_ep or "/v1/messages"
        return {
            "value": "messages",
            "path": path,
            "label": f"Messages ({path})",
            "short_label": "Messages",
        }
    if proto in {"openai_responses", "responses"}:
        path = raw_ep or "/v1/responses"
        return {
            "value": "responses",
            "path": path,
            "label": f"Responses ({path})",
            "short_label": "Responses",
        }
    if proto in {
        "openai",
        "openai_chat",
        "openai_chat_completions",
        "chat_completions",
    }:
        path = raw_ep or "/v1/chat/completions"
        return {
            "value": "chat_completions",
            "path": path,
            "label": f"Chat Completions ({path})",
            "short_label": "Chat Completions",
        }
    if proto in {"gemini", "google_gemini", "generate_content"}:
        return {
            "value": "generate_content",
            "path": raw_ep or "/v1beta",
            "label": "Gemini (/v1beta generateContent)",
            "short_label": "Gemini",
        }
    fallback = raw_ep or raw_proto or "Unknown"
    return {
        "value": fallback.lower(),
        "path": raw_ep,
        "label": fallback,
        "short_label": fallback,
    }


def _parse_wire_surface_info(
    raw_surface: Any, provider_id: str | None = None
) -> dict[str, str] | None:
    cleaned = str(raw_surface or "").strip() if isinstance(raw_surface, str) else ""
    pid = str(provider_id or "").strip()
    if cleaned:
        head = cleaned.split("(", 1)[0].strip().split()[0].lower()
        source_note = ""
        if "(" in cleaned and cleaned.endswith(")"):
            source_note = cleaned.split("(", 1)[1][:-1].strip()
        value_map = {
            "messages": "messages",
            "/messages": "messages",
            "responses": "responses",
            "/responses": "responses",
            "/codex/responses": "responses",
            "chat_completions": "chat_completions",
            "/chat/completions": "chat_completions",
            "generate_content": "generate_content",
            "gemini": "generate_content",
            "v1internal": "v1internal",
        }
        value = value_map.get(head, head)
        if pid in {"chatgpt_oauth", "openai"} and value == "responses":
            base_label = "Responses (/codex/responses)"
        elif value == "generate_content":
            base_label = "Gemini (/v1beta generateContent)"
        else:
            base_label = _ENDPOINT_DISPLAY_LABELS.get(value, value)
        short_label = (
            "Gemini" if value == "generate_content" else _short_endpoint_label(value)
        )
        full_label = f"{base_label} \u2014 {source_note}" if source_note else base_label
        return {
            "value": value,
            "raw": cleaned,
            "label": base_label,
            "full_label": full_label,
            "short_label": short_label,
            "source_note": source_note,
        }
    if pid:
        entries = _can_speak_entries_for_provider(pid)
        if len(entries) == 1:
            sole = entries[0]
            value = sole["value"]
            base_label = sole["label"]
            short_label = _short_endpoint_label(value)
            return {
                "value": value,
                "raw": value,
                "label": base_label,
                "full_label": f"{base_label} \u2014 single-door",
                "short_label": short_label,
                "source_note": "single-door",
            }
    return None


def _translation_summary(
    inbound: Mapping[str, str], outbound: Mapping[str, str] | None
) -> dict[str, Any]:
    if outbound is None:
        return {
            "translated": None,
            "translation_label": "",
            "short_translation": "",
        }
    in_val = inbound.get("value", "")
    out_val = outbound.get("value", "")
    if in_val in _KNOWN_ROUTING_SURFACES and out_val in _KNOWN_ROUTING_SURFACES:
        translated = in_val != out_val
        if translated:
            return {
                "translated": True,
                "translation_label": (
                    f"{inbound['label']} \u2192 {outbound['label']} (translated)"
                ),
                "short_translation": (
                    f"{inbound['short_label']} \u2192 {outbound['short_label']} (translated)"
                ),
            }
        return {
            "translated": False,
            "translation_label": (
                f"{inbound['label']} \u2192 {outbound['label']} "
                "(direct passthrough, no translation)"
            ),
            "short_translation": f"{inbound['short_label']} (direct)",
        }
    return {
        "translated": None,
        "translation_label": f"{inbound['label']} \u2192 {outbound['label']}",
        "short_translation": f"{inbound['short_label']} \u2192 {outbound['short_label']}",
    }


def _extract_attempt_wire_surface(attempt: Mapping[str, Any]) -> str | None:
    direct = attempt.get("wire_surface")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    params = attempt.get("params")
    if isinstance(params, Mapping):
        wire = params.get("wire")
        if isinstance(wire, Mapping):
            surface = wire.get("surface")
            if isinstance(surface, str) and surface.strip():
                return surface.strip()
    return None


def request_endpoint_routing(
    row: Mapping[str, Any],
    *,
    attempt_surfaces: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Derive harness endpoint, outbound provider endpoint, and translation status."""

    inbound = _inbound_endpoint_info(row.get("endpoint"), row.get("protocol"))
    row_provider = str(row.get("provider") or "").strip()
    raw_attempts = row.get("route_attempts")
    attempts: list[Mapping[str, Any]] = (
        [item for item in raw_attempts if isinstance(item, Mapping)]
        if isinstance(raw_attempts, Sequence)
        and not isinstance(raw_attempts, (str, bytes))
        else []
    )
    if not attempts and attempt_surfaces:
        attempts = [item for item in attempt_surfaces if isinstance(item, Mapping)]

    attempt_routes: list[dict[str, Any]] = []
    for item in attempts:
        att_provider = str(item.get("provider") or row_provider).strip()
        att_outcome = str(item.get("outcome") or "").strip()
        raw_ws = _extract_attempt_wire_surface(item)
        att_out = (
            _parse_wire_surface_info(raw_ws, att_provider)
            if (raw_ws or att_outcome != "skipped")
            else None
        )
        trans = _translation_summary(inbound, att_out)
        attempt_routes.append(
            {
                "attempt": item.get("attempt"),
                "provider": att_provider,
                "model_ref": str(item.get("model_ref") or ""),
                "outcome": att_outcome,
                "wire_surface": raw_ws or (att_out["value"] if att_out else ""),
                "provider_endpoint": att_out,
                "translated": trans["translated"],
                "translation_label": trans["translation_label"],
                "short_translation": trans["short_translation"],
            }
        )

    winner: Mapping[str, Any] | None = None
    for item in attempts:
        att_provider = str(item.get("provider") or "").strip()
        if item.get("outcome") == "succeeded" and (
            not row_provider or att_provider == row_provider
        ):
            winner = item
    if winner is None:
        for item in reversed(attempts):
            if item.get("outcome") != "skipped" and _extract_attempt_wire_surface(item):
                winner = item
                break
    if winner is None:
        route_attempt = row.get("route_attempt")
        if isinstance(route_attempt, int):
            winner = next(
                (item for item in attempts if item.get("attempt") == route_attempt),
                None,
            )
    if winner is None:
        for item in reversed(attempts):
            if item.get("outcome") != "skipped":
                winner = item
                break

    winner_raw_ws = (
        _extract_attempt_wire_surface(winner) if winner is not None else None
    )
    winner_provider = (
        str(winner.get("provider") or row_provider).strip()
        if winner is not None
        else row_provider
    )
    outbound = _parse_wire_surface_info(winner_raw_ws, winner_provider)
    top_trans = _translation_summary(inbound, outbound)

    raw_params = row.get("params")
    media_meta = raw_params.get("media") if isinstance(raw_params, Mapping) else None
    media_routing: dict[str, Any] | None = None
    if isinstance(media_meta, Mapping):
        media_surface = str(media_meta.get("surface") or "").strip() or None
        media_surface_source = (
            str(media_meta.get("surface_source") or "").strip() or None
        )
        raw_adapted = media_meta.get("adapted")
        media_adapted = (
            [str(item) for item in raw_adapted if item]
            if isinstance(raw_adapted, Sequence)
            and not isinstance(raw_adapted, (str, bytes))
            else []
        )
        if media_surface or media_surface_source or media_adapted:
            media_routing = {
                "surface": media_surface,
                "surface_source": media_surface_source,
                "adapted": media_adapted,
            }

    result: dict[str, Any] = {
        "harness_endpoint": inbound,
        "provider_endpoint": outbound,
        "translated": top_trans["translated"],
        "translation_label": top_trans["translation_label"],
        "short_translation": top_trans["short_translation"],
        "attempt_routes": attempt_routes,
    }
    if media_routing is not None:
        result["media_routing"] = media_routing
    return result


def model_endpoint_readout(
    provider_id: str,
    model_id: str,
    *,
    custom_surfaces: Sequence[str] = (),
    surface_pref: Mapping[str, Any] | None = None,
    last_used: Mapping[str, Any] | None = None,
    unlabeled_attempt: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Un-gated endpoint readout for one model (single-door or multi-door)."""

    publishes = list(cached_declared_http_endpoints(provider_id, model_id))
    is_cc_messages = (
        provider_id == COMMANDCODE_PROVIDER_ID
        and commandcode_uses_anthropic_messages(model_id)
    )
    if is_cc_messages:
        can_speak = [_endpoint_entry(ResponseSurface.MESSAGES.value)]
        effective = ResponseSurface.MESSAGES.value
        effective_label = _short_endpoint_label(effective)
        preferred = ""
        source_label = "commandcode native Messages delegate"
    elif surface_pref is not None:
        offered = surface_pref.get("offered")
        can_speak = (
            [dict(item) for item in offered if isinstance(item, Mapping)]
            if isinstance(offered, Sequence)
            else _can_speak_entries_for_provider(
                provider_id, custom_surfaces=custom_surfaces
            )
        )
        effective = str(surface_pref.get("value") or "")
        effective_label = _short_endpoint_label(effective) if effective else ""
        preferred = str(surface_pref.get("preferred") or "")
        source_label = str(surface_pref.get("source_label") or "")
    else:
        speakable = speakable_surfaces(provider_id)
        if speakable:
            can_speak = [_endpoint_entry(surface.value) for surface in speakable]
        else:
            can_speak = _can_speak_entries_for_provider(
                provider_id, custom_surfaces=custom_surfaces
            )
        effective = can_speak[0]["value"] if can_speak else ""
        effective_label = _short_endpoint_label(effective) if effective else ""
        preferred = ""
        source_label = "provider's native endpoint"

    resolved_last_used = dict(last_used) if isinstance(last_used, Mapping) else None
    if (
        resolved_last_used is None
        and len(can_speak) == 1
        and isinstance(unlabeled_attempt, Mapping)
    ):
        resolved_last_used = {
            "surface": can_speak[0]["value"],
            "outcome": str(unlabeled_attempt.get("outcome") or ""),
            "ts_epoch": unlabeled_attempt.get("ts_epoch"),
            "ts_iso": unlabeled_attempt.get("ts_iso"),
        }

    return {
        "publishes": publishes,
        "can_speak": can_speak,
        "effective": effective,
        "effective_label": effective_label,
        "preferred": preferred,
        "source_label": source_label,
        "last_used": resolved_last_used,
    }


def speakable_surfaces(provider_id: str) -> tuple[ResponseSurface, ...]:
    """Which wire APIs this provider says it serves, in the order it tries them.

    One question, two answers, and the same answer either way: a static
    provider declares its surfaces in its profile, a custom one on its registry
    entry. ``()`` for every single-surface provider -- 39 of the 41 and every
    custom entry that did not opt in -- so no control is offered where there is
    nothing to choose between.
    """

    profile = surface_profile_for(provider_id)
    if profile is not None:
        return profile.response_surfaces
    return declared_surfaces_for(provider_id)


def override_response_surface(provider_id: str, model_id: str) -> str:
    """The surface an operator pinned for this model, or ``""`` for none."""

    raw = current_model_overrides().non_body_override(
        RESPONSE_SURFACE_OVERRIDE, provider_id, model_ref_for(provider_id, model_id)
    )
    return raw if isinstance(raw, str) else ""


def exact_pattern(model_ref: str) -> str:
    """The pattern that matches exactly one model ref and nothing else."""

    return normalize_override_key(model_ref)


def apply_visibility_toggle(
    visibility: ModelVisibility, model_ref: str, *, visible: bool
) -> ModelVisibility:
    """Add or remove the exact-match pattern that shows or hides one model.

    An explicit tick is deliberately stored as a one-model glob rather than in
    a list of its own: a second store would have to be merged with the globs at
    every read, and the two would disagree the first time somebody edited one.

    A glob the user wrote can still win afterwards -- ticking a model back on
    while ``*:free`` sits in the deny list changes nothing visible -- so the
    caller reports the recomputed visibility rather than assuming the toggle
    took effect.
    """

    pattern = exact_pattern(model_ref)
    if not pattern:
        return visibility
    deny = tuple(entry for entry in visibility.deny if entry != pattern)
    allow = tuple(entry for entry in visibility.allow if entry != pattern)
    if not visible:
        return ModelVisibility(allow=allow, deny=(*deny, pattern))
    # An opt-in allow list hides everything it does not name, so showing a
    # model means naming it there too.
    if allow and not ModelVisibility(allow=allow, deny=deny).is_visible(model_ref):
        allow = (*allow, pattern)
    return ModelVisibility(allow=allow, deny=deny)


# A malformed-client guard, not a product ceiling: the largest legitimate bulk
# request is one provider's whole model list, and nothing here limits how many
# models a provider may publish. It exists so a bad client cannot write an
# unbounded ``MODEL_VISIBILITY_DENY`` line into the managed env file.
MODEL_VISIBILITY_BULK_LIMIT = 2000

_PATTERN_WILDCARDS = "*?["


def provider_glob(provider_id: str) -> str:
    """The one pattern that means "every model of this provider".

    The ``/*`` convention has exactly one definition so the writer, the remover
    and the tests can never disagree about it. ``fnmatchcase``'s ``*`` crosses
    ``/``, so ``nous_portal/*`` covers ``nous_portal/anthropic/claude-opus-4.6``
    as well as ``nous_portal/aion-2.0``.
    """

    return f"{normalize_override_key(provider_id)}/*"


def is_exact_ref_under(pattern: str, provider_id: str) -> bool:
    """Whether ``pattern`` is a wildcard-free ref belonging to ``provider_id``.

    This is the predicate that decides what "Show all" may delete. It
    deliberately does not run ``fnmatchcase``: "does this pattern happen to
    match only this provider's models today" is a different question from "did
    this pattern come from a tick on this provider", and only the second is
    safe to remove on the user's behalf.
    """

    prefix = f"{normalize_override_key(provider_id)}/"
    if not pattern.startswith(prefix):
        return False
    return not any(mark in pattern for mark in _PATTERN_WILDCARDS)


@dataclass(frozen=True, slots=True)
class BulkVisibilityOutcome:
    """The result of one bulk visibility edit, before it is persisted."""

    visibility: ModelVisibility
    removed_patterns: tuple[str, ...]
    wrote_glob: str | None
    wanted: Mapping[str, bool]


def _fold_toggles(
    visibility: ModelVisibility, wanted: Mapping[str, bool]
) -> ModelVisibility:
    """Apply the single-tick rule once per ref, in order.

    Reusing ``apply_visibility_toggle`` rather than reimplementing it is what
    stops the single and bulk paths from ever diverging.
    """

    for model_ref, visible in wanted.items():
        visibility = apply_visibility_toggle(visibility, model_ref, visible=visible)
    return visibility


def apply_visibility_bulk(
    visibility: ModelVisibility,
    *,
    action: str,
    refs: Iterable[str],
    provider_id: str | None = None,
    whole_provider: bool = False,
) -> BulkVisibilityOutcome:
    """Hide, show or invert many refs in one edit.

    A whole-provider hide is a *policy* and is written as one glob; a partial
    selection is a *fact* about a closed set and is written as exact patterns.
    ``invert`` is partial by nature -- the inverse of an open-ended set is not
    expressible as a glob -- so it always writes exact patterns.
    """

    model_refs = list(refs)
    if action == "invert":
        # Computed once against the incoming visibility, before any mutation:
        # folding hides and shows as we go would let the first write decide the
        # second ref's target.
        wanted = {ref: not visibility.is_visible(ref) for ref in model_refs}
        return BulkVisibilityOutcome(
            visibility=_fold_toggles(visibility, wanted),
            removed_patterns=(),
            wrote_glob=None,
            wanted=wanted,
        )
    if action not in {"hide", "show"}:
        raise ValueError(f"unknown bulk visibility action: {action!r}")
    visible = action == "show"
    wanted = dict.fromkeys(model_refs, visible)
    if not whole_provider or not provider_id:
        return BulkVisibilityOutcome(
            visibility=_fold_toggles(visibility, wanted),
            removed_patterns=(),
            wrote_glob=None,
            wanted=wanted,
        )

    glob = provider_glob(provider_id)
    if not visible:
        # The glob *shadows* the exact patterns beneath it; it does not delete
        # them. Deleting was defensible on the reasoning that the glob subsumes
        # them -- until the user presses Show all, at which point the per-model
        # choices they made before the Hide all are gone rather than restored.
        # Shadowing makes Hide all -> Show all an identity.
        if glob in visibility.deny:
            # Idempotent: the user already wrote this pattern by hand.
            return BulkVisibilityOutcome(
                visibility=visibility,
                removed_patterns=(),
                wrote_glob=None,
                wanted=wanted,
            )
        return BulkVisibilityOutcome(
            visibility=ModelVisibility(
                allow=visibility.allow, deny=(*visibility.deny, glob)
            ),
            removed_patterns=(),
            wrote_glob=glob,
            wanted=wanted,
        )

    allow = visibility.allow
    removed: list[str] = []
    if glob in visibility.deny:
        # Show all is first of all the undo of Hide all: lift the glob and the
        # exact patterns it was shadowing decide again, which is exactly the
        # state that preceded the Hide all. A second press clears those too.
        deny = tuple(pattern for pattern in visibility.deny if pattern != glob)
        removed.append(glob)
        return BulkVisibilityOutcome(
            visibility=ModelVisibility(allow=allow, deny=deny),
            removed_patterns=tuple(removed),
            wrote_glob=None,
            wanted=wanted,
        )

    def keep(pattern: str) -> bool:
        # No glob to lift, so what is left hiding this provider's models is the
        # exact patterns its own ticks wrote; showing them means removing them.
        if is_exact_ref_under(pattern, provider_id):
            removed.append(pattern)
            return False
        return True

    deny = tuple(pattern for pattern in visibility.deny if keep(pattern))
    wrote: str | None = None
    # An opt-in allow list hides everything it does not name, so showing a
    # whole provider means naming it there too -- the bulk mirror of
    # ``apply_visibility_toggle``'s allow-list rule.
    if allow and glob not in allow:
        allow = (*allow, glob)
        wrote = glob
    return BulkVisibilityOutcome(
        visibility=ModelVisibility(allow=allow, deny=deny),
        removed_patterns=tuple(removed),
        wrote_glob=wrote,
        wanted=wanted,
    )


ALLOW_LIST_SENTINEL = "__allow_list__"


def bulk_result_rows(
    visibility: ModelVisibility, wanted: Mapping[str, bool]
) -> list[dict[str, Any]]:
    """Per-ref truth after a bulk edit, naming the pattern that overruled it.

    The single-toggle path only ever said "a pattern in your allow/deny lists",
    which is not enough to act on when one glob quietly overrules an arbitrary
    subset of three hundred refs.
    """

    rows: list[dict[str, Any]] = []
    for model_ref, target in wanted.items():
        visible = visibility.is_visible(model_ref)
        row: dict[str, Any] = {
            "model_ref": model_ref,
            "visible": visible,
            "honored": visible == target,
            # What dictates this row's state now, which is what the row itself
            # has to keep saying long after the result panel is dismissed.
            "hidden_by": hiding_pattern(visibility, model_ref),
        }
        if not row["honored"]:
            # Never a ref's *own* exact pattern: after a whole-provider Show
            # that only lifted the glob, the exact patterns underneath are
            # deliberately still there, and naming one of them as the thing
            # that "overrules an exact tick" describes the design as a fault.
            row["blocked_by"] = row["hidden_by"]
        rows.append(row)
    return rows


def hiding_pattern(visibility: ModelVisibility, model_ref: str) -> str:
    """The pattern that hides ``model_ref`` other than its own exact tick.

    This is the difference between a row the select column can change and one
    it cannot. A model hidden by the exact pattern its own tick wrote is simply
    ``Hidden``: show it and it shows. A model hidden by ``nous_portal/*`` is
    ``Hidden by nous_portal/*``, and no amount of ticking will move it -- which
    is the "a per-model tick that does nothing" half of the original report.
    Empty string when the row is visible or hidden only by its own pattern.
    """

    if visibility.is_visible(model_ref):
        return ""
    own = exact_pattern(model_ref)
    candidate = model_ref.strip().casefold()
    # Declaration order is preserved by ``first_deny_match`` itself; see its
    # docstring for why that matters and how it avoids walking the list.
    matched = visibility.first_deny_match(candidate, ignoring=own)
    if matched:
        return matched
    if visibility.allow and not any(
        fnmatchcase(candidate, pattern) if is_glob(pattern) else pattern == candidate
        for pattern in visibility.allow
    ):
        return ALLOW_LIST_SENTINEL
    return ""


@dataclass(frozen=True, slots=True)
class GlobMigration:
    """A proposed fold of exact deny patterns into ``provider/*`` globs."""

    visibility: ModelVisibility
    providers: tuple[str, ...]
    removed_patterns: tuple[str, ...]
    added_patterns: tuple[str, ...]
    hidden_before: int
    hidden_after: int
    identical: bool


def migrate_exact_patterns_to_globs(
    visibility: ModelVisibility,
    provider_models: Mapping[str, Sequence[str]],
) -> GlobMigration:
    """Fold every wholly hidden provider's exact deny patterns into one glob.

    A real install reached 994 exact deny patterns and zero globs: a ~30 KB
    single line in the managed env file, parsed, folded and rewritten on every
    write. A provider whose every published model is individually denied is
    already expressing ``provider/*``; saying it in one pattern is the same
    policy in a fraction of the bytes.

    **It must never change what is visible.** The fold is therefore verified
    ref by ref against the catalogue it was derived from, and abandoned whole
    rather than partly if it would move a single model.
    """

    deny = list(visibility.deny)
    folded: list[str] = []
    removed: list[str] = []
    added: list[str] = []
    for provider_id in sorted(provider_models):
        refs = tuple(provider_models[provider_id])
        if not refs or any(visibility.is_visible(ref) for ref in refs):
            continue
        glob = provider_glob(provider_id)
        if glob in deny:
            continue
        under = [
            pattern for pattern in deny if is_exact_ref_under(pattern, provider_id)
        ]
        # Nothing to save: a provider hidden entirely by a pattern like
        # ``*:free`` is already expressed in one line.
        if not under:
            continue
        shadowed = set(under)
        deny = [pattern for pattern in deny if pattern not in shadowed]
        deny.append(glob)
        folded.append(provider_id)
        removed.extend(under)
        added.append(glob)

    every = [ref for refs in provider_models.values() for ref in refs]
    hidden_before = sum(1 for ref in every if not visibility.is_visible(ref))
    after = ModelVisibility(allow=visibility.allow, deny=tuple(deny))
    identical = all(
        after.is_visible(ref) == visibility.is_visible(ref) for ref in every
    )
    if not identical:
        # Proving the fold is a no-op is the whole licence for making it, so a
        # fold that cannot be proved is not offered at all.
        return GlobMigration(
            visibility=visibility,
            providers=(),
            removed_patterns=(),
            added_patterns=(),
            hidden_before=hidden_before,
            hidden_after=hidden_before,
            identical=False,
        )
    return GlobMigration(
        visibility=after,
        providers=tuple(folded),
        removed_patterns=tuple(removed),
        added_patterns=tuple(added),
        hidden_before=hidden_before,
        hidden_after=sum(1 for ref in every if not after.is_visible(ref)),
        identical=True,
    )


def render_patterns(patterns: Iterable[str]) -> str:
    """Render a pattern tuple back into its comma-separated env form."""

    return MODEL_PATTERN_SEPARATOR.join(patterns)


def visibility_payload(
    visibility: ModelVisibility,
    model_refs: Iterable[str],
    configured: Iterable[ConfiguredChatModelRef],
) -> dict[str, Any]:
    """The visibility section: the two lists, and what they currently hide."""

    refs = tuple(model_refs)
    hidden = [ref for ref in refs if not visibility.is_visible(ref)]
    # A configured route that is hidden is not broken -- it still serves -- but
    # it is the one case where the page would otherwise look like a model
    # vanished from the catalogue.
    hidden_routes = [
        {"model_ref": ref.model_ref, "sources": list(ref.sources)}
        for ref in configured
        if not visibility.is_visible(ref.model_ref)
    ]
    return {
        "allow": list(visibility.allow),
        "deny": list(visibility.deny),
        "allow_raw": render_patterns(visibility.allow),
        "deny_raw": render_patterns(visibility.deny),
        "hides_anything": visibility.hides_anything,
        "hidden_count": len(hidden),
        "visible_count": len(refs) - len(hidden),
        "hidden_model_refs": hidden,
        "hidden_route_refs": hidden_routes,
        "hide_only_notice": HIDE_ONLY_NOTICE,
    }


def effective_parameters(
    overrides: ModelParameterOverrides, provider_id: str, model_ref: str
) -> list[dict[str, Any]]:
    """What each editable parameter resolves to for one model.

    ``resolve`` merges per parameter, so the answer is not "the model row if it
    exists": a model row can force one parameter off while inheriting the rest
    of the provider row.
    """

    provider_row = overrides.providers.get(normalize_override_key(provider_id), {})
    model_row = overrides.models.get(normalize_override_key(model_ref), {})
    resolved = overrides.resolve(provider_id, model_ref)
    rows: list[dict[str, Any]] = []
    for name in sorted(ALLOWED_OVERRIDE_PARAMETERS):
        if name in resolved:
            action = "unset" if resolved[name] is None else "force"
        else:
            action = "inherit"
        rows.append(
            {
                "name": name,
                "action": action,
                "value": resolved.get(name),
                "from": (
                    MODEL_SCOPE
                    if name in model_row
                    else (PROVIDER_SCOPE if name in provider_row else None)
                ),
            }
        )
    return rows


def listing_payload(evidence: ModelListingEvidence | None) -> dict[str, Any] | None:
    """Why one model id is listed, for the row's provenance badge.

    ``None`` when nothing recorded a provenance, which is every provider whose
    gateway answers ``/models`` and every model the page reached through a
    configured route rather than through discovery. Absent rather than
    ``"unknown"``: a badge that says nothing is worse than no badge.
    """
    if evidence is None:
        return None
    return {
        "provenance": str(evidence.provenance),
        "provenance_label": PROVENANCE_LABELS.get(
            evidence.provenance, str(evidence.provenance)
        ),
        "detail": evidence.detail,
        # The vendor's own words, verbatim. A model with a retirement date is
        # still listed and still servable until that date passes; the page
        # says when, and what replaces it, rather than letting it vanish one
        # day with no explanation.
        "retirement_at": evidence.retirement_at,
        "replacement_model_id": evidence.replacement_model_id,
        "offered_by_default": evidence.offered_by_default,
    }


def _option(
    value: str, label: str, *, available: bool = True, reason: str | None = None
) -> dict[str, Any]:
    return {"value": value, "label": label, "available": available, "reason": reason}


def _dialect_from_payload(payload: Mapping[str, Any]) -> ReasoningDialect | None:
    """Rebuild the declared dialect a page payload carries, or ``None``.

    ``None`` -- not an empty dialect -- when nothing published one, because
    "unknown" must keep reading as unknown: a page that treated silence as
    "no channel" would withdraw a control the pipeline still honours.
    """

    if not payload.get("known"):
        return None
    values = payload.get("effort_values")
    return ReasoningDialect(
        effort_values=(
            None
            if values is None
            else frozenset(ReasoningEffort(word) for word in values)
        ),
        toggle=bool(payload.get("toggle")),
        budget=bool(payload.get("budget")),
        off=bool(payload.get("off")),
        adaptive=bool(payload.get("adaptive")),
        effort_field=payload.get("effort_field") or "",
        toggle_field=payload.get("toggle_field") or "",
        budget_field=payload.get("budget_field") or "",
    )


def _adaptive_note(dialect_payload: Mapping[str, Any]) -> str:
    """What selecting Adaptive actually sends on this host.

    The same ``adaptive_expression`` the encoders read, so the sentence on the
    page is a statement about the wire rather than a second opinion about it.
    """

    dialect = _dialect_from_payload(dialect_payload)
    if dialect is None:
        # Nothing declared: the encoder still has its own vocabulary, and the
        # request log records whatever it sends. Saying "unknown" here would
        # be honest but useless; this says what the pipeline promises.
        return ADAPTIVE_TOP_RUNG_NOTE.format(word="its highest published rung")
    expression = adaptive_expression(dialect)
    if expression is AdaptiveExpression.NATIVE:
        return ADAPTIVE_NATIVE_NOTE
    if expression is AdaptiveExpression.BARE_ON:
        return ADAPTIVE_BARE_ON_NOTE
    if expression is AdaptiveExpression.TOP_RUNG:
        top = top_stated_effort(dialect.effort_values)
        word = top.value if top is not None else "its highest published rung"
        return ADAPTIVE_TOP_RUNG_NOTE.format(word=word)
    return ADAPTIVE_NOTHING_NOTE


def max_wire_word(provider_id: str) -> str | None:
    """The word this host spells for ``max``, when it spells a different one.

    2026-09-13 Q7 stands: ``max`` is the stored value and ``ultra`` is a wire
    word a dialect produces from it, never a choice an operator makes. This
    is the read-only half of that -- the page may *say* which word will leave,
    and says nothing at all where it cannot know.

    Only a custom provider records its probed vocabulary, so this answers for
    those and returns ``None`` everywhere else; the generic
    :data:`MAX_WIRE_NOTE` still tells the operator that a top rung may be
    translated.
    """

    entry = get_provider_registry().get(provider_id)
    words = None if entry is None else entry.reasoning_effort_enum
    if not words:
        return None
    for rung, word in learned_effort_values(tuple(words)):
        if rung is ReasoningEffort.MAX:
            return word if word != ReasoningEffort.MAX.value else None
    return None


def reasoning_preference_options(
    reasoning: Mapping[str, Any],
    dialect: Mapping[str, Any],
    *,
    wire_word_for_max: str | None = None,
) -> list[dict[str, Any]]:
    """The rungs and controls this model may be given, and why not otherwise.

    Derived from the row's own resolved capability and the host's dialect --
    the same two objects gating intersects -- and never from a fixed list: the
    catalogue publishes genuinely heterogeneous vocabularies, and a six-option
    select would be wrong on most rows.

    The pipeline's own rule that **unknown never adds a restriction** is
    honoured rather than inverted: where nothing published a vocabulary every
    rung is offered and marked unverified, because hiding a usable setting
    behind a metadata gap is the worse of the two errors. Whatever is chosen
    is clamped by ``adapt_reasoning_policy`` exactly as a client's own ask is,
    and never rejected.
    """

    can_reason = reasoning.get("can_reason", {}).get("value")
    mandatory = reasoning.get("mandatory", {}).get("value")
    supported = reasoning.get("supported_efforts", {}).get("value")
    effort_control = reasoning.get("supports_effort_control", {}).get("value")
    toggle_control = reasoning.get("supports_toggle_control", {}).get("value")
    dialect_known = bool(dialect.get("known"))
    effort_values = dialect.get("effort_values") if dialect_known else None
    host_has_effort_field = not dialect_known or effort_values is not None

    if can_reason is False:
        return [
            _option(
                ReasoningPreference.CLIENT.value,
                REASONING_CONTROL_LABELS[ReasoningPreference.CLIENT.value],
                available=False,
                reason=NO_REASONING_NOTE,
            )
        ]

    options = [
        _option(
            ReasoningPreference.CLIENT.value,
            REASONING_CONTROL_LABELS[ReasoningPreference.CLIENT.value],
            reason="hand the client's own ask through on this model",
        ),
        _option(
            ReasoningPreference.OFF.value,
            REASONING_CONTROL_LABELS[ReasoningPreference.OFF.value],
            available=mandatory is not True,
            reason=MANDATORY_OFF_NOTE if mandatory is True else None,
        ),
        _option(
            ReasoningPreference.ADAPTIVE.value,
            REASONING_CONTROL_LABELS[ReasoningPreference.ADAPTIVE.value],
            # Offered everywhere since 8.13.0. Withdrawing it was the page
            # agreeing with a hole: the option was greyed on every host
            # without a native adaptive channel, and on those hosts selecting
            # it through the settings page or a tier sent nothing at all. The
            # note now states what will actually leave.
            reason=_adaptive_note(dialect),
        ),
    ]

    # The same intersection ``_channels`` computes, in ladder order rather
    # than alphabetical: a select whose rungs are not ordered low to high is
    # a different control from the one the settings page already has.
    for rung in ReasoningEffort:
        word = rung.value
        reasons: list[str] = []
        if supported is None:
            reasons.append(UNVERIFIED_RUNG_NOTE)
        elif word not in supported:
            # A rung this model does not spell is not offered at all: offering
            # it would invite ``nearest_effort`` to clamp UP, which surprises
            # everyone who tries it once.
            continue
        if not host_has_effort_field:
            reasons.append(NO_EFFORT_FIELD_NOTE)
        elif effort_values is not None and word not in effort_values:
            reasons.append(
                f"this host does not spell {word}; the nearest rung it does "
                "spell is sent instead"
            )
        if effort_control is False and toggle_control is True:
            reasons.append(TOGGLE_ONLY_NOTE)
        if rung is ReasoningEffort.MAX:
            reasons.append(
                f'max is sent as "{wire_word_for_max}" on this host'
                if wire_word_for_max
                else MAX_WIRE_NOTE
            )
        options.append(
            _option(
                word,
                REASONING_RUNG_LABELS[word],
                reason="; ".join(reasons) or None,
            )
        )
    return options


def _preference_state(row: Mapping[str, Any], name: str) -> dict[str, Any]:
    """The three states, for one preference key, in the editor's own words."""

    if name not in row:
        return {"state": "inherit", "value": None}
    value = row[name]
    return {"state": "unset" if value is None else "value", "value": value}


def model_preferences_payload(
    provider_id: str, capabilities: Mapping[str, Any], row: Mapping[str, Any]
) -> dict[str, Any]:
    """What this model row may be told to prefer, and what it is told now.

    Sits beside ``override`` and ``effective`` rather than inside them: the
    nine sampling parameters are fields of a request body and these two are
    statements about a decision, and the page draws them as two sections for
    that reason.
    """

    output = capabilities.get("max_output_tokens", {})
    limit = output.get("value")
    return {
        REASONING_PREFERENCE_OVERRIDE: {
            **_preference_state(row, REASONING_PREFERENCE_OVERRIDE),
            "options": reasoning_preference_options(
                capabilities.get("reasoning", {}),
                capabilities.get("reasoning_dialect", {}),
                wire_word_for_max=max_wire_word(provider_id),
            ),
            "capability_known": capabilities.get("reasoning", {})
            .get("supported_efforts", {})
            .get("value")
            is not None,
            "can_reason": capabilities.get("reasoning", {})
            .get("can_reason", {})
            .get("value"),
        },
        MAX_OUTPUT_TOKENS_OVERRIDE: {
            **_preference_state(row, MAX_OUTPUT_TOKENS_OVERRIDE),
            "limit": limit,
            "limit_source_label": output.get("source_label"),
            "limit_tier_label": output.get("tier_label"),
            "note": OUTPUT_CAP_NOTE if limit is not None else OUTPUT_NO_LIMIT_NOTE,
        },
    }


def provider_preferences_payload(row: Mapping[str, Any]) -> dict[str, Any]:
    """The same two controls, one level down the merge.

    The options cannot be capability-derived here, because a provider has many
    models with many vocabularies, so the whole configuration vocabulary is
    offered and each model clamps it -- which is what the pipeline does with
    the tier settings today.
    """

    return {
        REASONING_PREFERENCE_OVERRIDE: {
            **_preference_state(row, REASONING_PREFERENCE_OVERRIDE),
            "options": [
                _option(
                    preference.value,
                    REASONING_CONTROL_LABELS.get(preference.value)
                    or REASONING_RUNG_LABELS[preference.value],
                )
                for preference in ReasoningPreference
                if preference is not ReasoningPreference.INHERIT
            ],
            "capability_known": False,
            "note": PROVIDER_PREFERENCE_NOTE,
        },
        MAX_OUTPUT_TOKENS_OVERRIDE: {
            **_preference_state(row, MAX_OUTPUT_TOKENS_OVERRIDE),
            "limit": None,
            "limit_source_label": None,
            "limit_tier_label": None,
            "note": PROVIDER_OUTPUT_NOTE,
        },
    }


def _row_state(row: Mapping[str, Any]) -> dict[str, Any]:
    """Render one override row so absent, null and value stay distinguishable.

    A row is only ever built from keys that are present, so an absent key is
    absent here too; the two states that survive JSON are spelled out rather
    than left for the reader to infer from a ``null``.
    """

    return {
        name: {"state": "unset" if row[name] is None else "value", "value": row[name]}
        for name in sorted(row)
    }


def overrides_payload(overrides: ModelParameterOverrides) -> dict[str, Any]:
    """The whole override table, plus what the editor is allowed to touch."""

    return {
        "providers": {key: _row_state(row) for key, row in overrides.providers.items()},
        "models": {key: _row_state(row) for key, row in overrides.models.items()},
        "editable_parameters": sorted(ALLOWED_OVERRIDE_PARAMETERS),
        # Named rather than hardcoded in the page, for the same reason
        # ``editable_parameters`` is: adding a preference must be one change
        # here, not two.
        "preference_parameters": dict(sorted(PREFERENCE_PARAMETER_KINDS.items())),
        "owned_elsewhere": dict(sorted(OWNED_ELSEWHERE_PARAMETERS.items())),
        "inherit_sentinel": INHERIT_SENTINEL,
    }


def _model_entry(
    model_ref: str,
    info: ProviderModelInfo | None,
    *,
    visibility: ModelVisibility,
    overrides: ModelParameterOverrides,
    configured_refs: frozenset[str],
    dialect_lookup: ReasoningDialectLookup | None = None,
    measured: Mapping[str, Any] | None = None,
    learned: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    media_placements: Mapping[str, frozenset[str]] | None = None,
    kind_modalities: ModalitiesLookup | None = None,
    kind_words: KindWordsLookup | None = None,
    catalogue_modalities: ModalitiesLookup | None = None,
    live: LiveCatalogue | None = None,
    litellm: LiteLLMCatalogue | None = None,
    display_facts: ModelDisplayFactsLookup | None = None,
) -> dict[str, Any]:
    provider_id = parse_provider_type(model_ref)
    model_id = parse_model_name(model_ref) if "/" in model_ref else model_ref
    model_row = overrides.models.get(normalize_override_key(model_ref), {})
    # The capability record before either catalogue rung is placed: exactly
    # what ``capability_payload`` returns with no live list (the 7.85.0 display
    # rows are placed last, below, after OpenRouter's live list).
    capabilities = _capability_payload(
        provider_id,
        model_id,
        info,
        None,
        None if dialect_lookup is None else dialect_lookup(provider_id, model_id),
        catalogue_modalities,
    )
    learned_facts = attach_learned_facts(
        capabilities,
        () if learned is None else facts_for_row(learned, provider_id, model_id),
    )
    # What MCC may be told to decide is built from the ladder routing reads,
    # before OpenRouter's live list is placed (7.84.0): an output limit or a
    # "does not reason" only that list states must not bound a preference.
    preferences = model_preferences_payload(provider_id, capabilities, model_row)
    answer = None
    if live is not None:
        answer = live(provider_id, model_id) if "/" in model_ref else None
        capabilities = with_openrouter_live(capabilities, answer)
    capabilities = with_display_facts(
        capabilities,
        provider_id,
        model_id,
        info,
        display_facts=display_facts,
        litellm=(
            None
            if litellm is None or "/" not in model_ref
            else litellm(provider_id, model_id)
        ),
    )
    # The operator's own context window (7.87.0), above every rung and so
    # placed last; the ladder's answer stays beside it as ``also_stated``.
    capabilities = with_operator_context_length(
        capabilities, overrides.context_length(model_ref)
    )
    kind = declared_model_kind(
        model_ref, media_placements or {}, kind_modalities, kind_words, live, litellm
    )
    return {
        "model_ref": model_ref,
        "model_id": model_id,
        "visible": visibility.is_visible(model_ref),
        # Rendered permanently in the row, not announced once in a toast: a
        # state dictated by a glob must say which glob every time it is drawn.
        "hidden_by": hiding_pattern(visibility, model_ref),
        "configured": model_ref in configured_refs,
        # What kind of model this is -- chat, or one media rail's -- and who
        # said so (7.78.2), down the ladder provider first (7.80.0). ``kinds:
        # None`` is the "kind not known" group.
        "kind": model_kind_payload(kind, live_kind_alternative(kind, answer)),
        "has_metadata": info is not None,
        # Existence provenance, distinct from the per-field capability tiers
        # below it: this answers "why is this model in my picker", they answer
        # "where did this number come from".
        "listing": listing_payload(None if info is None else info.listing),
        "override": _row_state(model_row),
        "effective": effective_parameters(overrides, provider_id, model_ref),
        # What MCC may be told to DECIDE for this model, beside what it may be
        # told to SEND. Built from the capability record already computed
        # above, so every option on offer came off the same ladder the rest of
        # the row did and none of it is a hand-written table.
        "preferences": preferences,
        # What the log measured for this model over the window, or None
        # when it served no succeeded attempt in it. None rather than a
        # zeroed row: never measured is not the same fact as measured
        # zero, and the chip must not claim the first as the second.
        "reasoning_measured": None if measured is None else dict(measured),
        # What this deployment has taught MCC about itself, each entry with its
        # source, its age and whether it is still applied. Empty for the
        # common case, which is why the column is blank on most rows.
        "learned": learned_facts,
        "capabilities": capabilities,
    }


def model_refs_by_provider(
    model_infos: Iterable[ProviderModelInfo],
    configured: Iterable[ConfiguredChatModelRef],
) -> dict[str, str]:
    """Which provider each known model ref belongs to, and nothing else.

    This is the first four lines of :func:`build_models_page_payload` -- the
    union of the discovered catalogue with the configured route refs, keyed by
    ``parse_provider_type`` -- lifted out on its own.

    It exists because the visibility write routes needed exactly this map and
    were building the *entire* Models page to get it: every capability ladder,
    every visibility match, and two aggregate queries over a multi-gigabyte
    request log, all discarded except for one dictionary. That is the 6.24.0
    lesson (one write path, never re-derive the catalogue per tick) surviving
    on the client and being paid on the server instead.

    Iteration order matters and is deliberately the page's: refs sorted
    case-insensitively, grouped by provider, providers in sorted order. The
    bulk route turns this map into the list of refs it writes patterns for, so
    a different order would be a different -- still correct, but different --
    set of written patterns. ``test_the_bulk_map_equals_the_page_map`` holds
    the two orders equal, not merely the two key sets.
    """

    by_ref: dict[str, str] = {}
    refs = {info.model_id for info in model_infos}
    refs.update(ref.model_ref for ref in configured)
    grouped: dict[str, list[str]] = {}
    for model_ref in sorted(refs, key=str.casefold):
        grouped.setdefault(parse_provider_type(model_ref), []).append(model_ref)
    for provider_id, provider_refs in sorted(grouped.items(), key=lambda item: item[0]):
        for model_ref in provider_refs:
            by_ref[model_ref] = provider_id
    return by_ref


def build_models_page_payload(
    model_infos: Iterable[ProviderModelInfo],
    configured: Iterable[ConfiguredChatModelRef],
    visibility: ModelVisibility,
    overrides: ModelParameterOverrides,
    dialect_lookup: ReasoningDialectLookup | None = None,
    *,
    measured: Mapping[str, Mapping[str, Any]] | None = None,
    measured_days: int = REASONING_MEASUREMENT_DAYS,
    learned: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    catalogue_refresh: Mapping[str, Any] | None = None,
    image_estimates: Mapping[str, Mapping[str, Any]] | None = None,
    media_placements: Mapping[str, frozenset[str]] | None = None,
    kind_modalities: ModalitiesLookup | None = None,
    kind_words: KindWordsLookup | None = None,
    live: LiveCatalogue | None = None,
    litellm: LiteLLMCatalogue | None = None,
) -> dict[str, Any]:
    """Everything the Models page renders, in one request.

    Discovered models are unioned with configured route refs, and *neither* set
    is filtered by visibility: this is the one page where a hidden model has to
    stay listed, or it could never be un-hidden.

    ``kind_modalities``/``kind_words`` are the request runtime's kind ladder,
    which the route passes so every row's kind is the one the lists act on.
    Without them the ladder is built from the records handed in here -- each
    row's own record at tier 1, then models.dev -- the same rungs in the same
    order, short only of the runtime's tag-stripped lookup.

    ``live`` is OpenRouter's live list (7.84.0), bound once for every row;
    ``None`` -- the rung off, or nothing stored -- is the page before it.
    ``litellm`` is LiteLLM's map (7.85.0), bound once and only while LiteLLM
    pricing is on; ``None`` is the page without its rungs.
    """

    configured_list = tuple(configured)
    configured_refs = frozenset(ref.model_ref for ref in configured_list)
    by_ref: dict[str, ProviderModelInfo | None] = {}
    for info in model_infos:
        by_ref.setdefault(info.model_id, info)
    for ref in sorted(configured_refs, key=str.casefold):
        by_ref.setdefault(ref, None)

    grouped: dict[str, list[dict[str, Any]]] = {}
    # models.dev's pair, for the "accepts → produces" row (7.79.0), which
    # shows the row's own record first and walks models.dev only after it.
    catalogue_modalities = declared_modalities_lookup()
    # models.dev's four display facts (7.85.0), bound once for every row.
    display_facts = bound_display_facts()
    if kind_modalities is None or kind_words is None:

        def own_record(
            provider_id: str, model_id: str
        ) -> tuple[ProviderModelDeclaration | None, ResolutionTier] | None:
            info = by_ref.get(f"{provider_id}/{model_id}")
            if info is None:
                return None
            return info.declared, ResolutionTier.PROVIDER_EXACT

        if kind_modalities is None:
            kind_modalities = provider_first_modalities(
                own_record, catalogue_modalities
            )
        if kind_words is None:
            kind_words = provider_kind_words(own_record)
    for model_ref in sorted(by_ref, key=str.casefold):
        grouped.setdefault(parse_provider_type(model_ref), []).append(
            _model_entry(
                model_ref,
                by_ref[model_ref],
                visibility=visibility,
                overrides=overrides,
                configured_refs=configured_refs,
                dialect_lookup=dialect_lookup,
                measured=None if measured is None else measured.get(model_ref),
                learned=learned,
                media_placements=media_placements,
                kind_modalities=kind_modalities,
                kind_words=kind_words,
                catalogue_modalities=catalogue_modalities,
                live=live,
                litellm=litellm,
                display_facts=display_facts,
            )
        )

    provider_rows = [
        {
            "provider_id": provider_id,
            "override": _row_state(
                overrides.providers.get(normalize_override_key(provider_id), {})
            ),
            "preferences": provider_preferences_payload(
                overrides.providers.get(normalize_override_key(provider_id), {})
            ),
            "model_count": len(models),
            "hidden_count": sum(1 for model in models if not model["visible"]),
            "models": models,
            # How this host bills a picture, as declared on its descriptor, and
            # what that declaration has actually predicted. The two travel
            # together because neither is worth much alone: a family name
            # nobody has checked is a claim, and a billed-vs-estimated ratio
            # with no family attached says nothing about what to change.
            "image_token_family": _image_token_family(provider_id),
            "image_estimate": _image_estimate_row(image_estimates, provider_id),
        }
        for provider_id, models in sorted(grouped.items(), key=lambda item: item[0])
    ]
    return {
        "providers": provider_rows,
        "visibility": visibility_payload(visibility, tuple(by_ref), configured_list),
        "overrides": overrides_payload(overrides),
        "source_labels": dict(SOURCE_LABELS),
        "provenance_labels": dict(PROVENANCE_LABELS),
        "measured_days": measured_days,
        "fact_labels": {
            kind: label
            for kind, label in FACT_KIND_LABELS.items()
            if kind not in PAGE_TABLE_UNLISTED_FACT_KINDS
        },
        "learned_source_labels": dict(LEARNED_SOURCE_LABELS),
        "kind_labels": dict(KIND_LABELS),
        # When the background sweep last ran and when it is next due, so the
        # page can say "last refreshed 12 min ago, next in 48 min" rather than
        # leaving a catalogue's age unanswerable.
        "catalogue_refresh": dict(catalogue_refresh or {}),
    }


def _image_token_family(provider_id: str) -> str:
    """Return the image billing family this host declares."""
    descriptor = get_provider_registry().all_descriptors().get(provider_id)
    if descriptor is None:
        return "unknown"
    return str(getattr(descriptor, "image_token_family", "") or "unknown")


def _image_estimate_row(
    estimates: Mapping[str, Mapping[str, Any]] | None, provider_id: str
) -> dict[str, Any] | None:
    """Return one host's billed-vs-estimated readout, or None if unmeasured.

    ``None`` rather than a row of zeros: a host nobody has sent a picture to
    has not been measured, and printing "0 vs 0" would read as a verdict.
    """
    row = None if estimates is None else estimates.get(provider_id)
    if not row:
        return None
    billed = int(row.get("billed_tokens_in") or 0)
    estimated = int(row.get("est_tokens_in") or 0)
    return {
        "requests": int(row.get("requests") or 0),
        "images": int(row.get("images") or 0),
        "billed_tokens_in": billed,
        "est_tokens_in": estimated,
        "est_image_tokens": int(row.get("est_image_tokens") or 0),
        # The ratio the page actually reads. None when there is nothing to
        # divide by, which is a host that reported no usage at all -- itself a
        # finding, and one a 0.0 would hide.
        "ratio": (billed / estimated) if estimated > 0 else None,
    }


#: Every key the parameter grid may write: the nine body parameters, the two
#: preferences, the operator's context window (7.87.0, model rows only --
#: :func:`override_update_problem` refuses it on a provider row) and the
#: prompt-cache lifetime (7.105.0, provider and model rows).
EDITOR_OVERRIDE_PARAMETERS: frozenset[str] = (
    ALLOWED_OVERRIDE_PARAMETERS
    | PREFERENCE_OVERRIDE_PARAMETERS
    | frozenset(
        {
            CONTEXT_LENGTH_OVERRIDE,
            PROMPT_CACHE_TTL_OVERRIDE,
            # 7.109.0: the marketplace profile, by name, provider and model rows.
            MARKETPLACE_PROFILE_OVERRIDE,
        }
    )
)


def override_update_problem(scope: str, updates: Mapping[str, Any]) -> str | None:
    """Why one editor submission cannot be saved, or ``None`` if it can.

    Two keys are checked here. The context window is the one key whose value
    is a number every reader trusts as a model fact, so a 0, a negative or a
    fraction is refused at the door rather than stored and ignored later. The
    prompt-cache lifetime (7.105.0) is whole minutes from 1 to 60, the range
    Model Config offers, on either scope. ``null`` (force unknown / from
    client) and the inherit sentinel are always accepted.
    """

    lifetime = updates.get(PROMPT_CACHE_TTL_OVERRIDE, INHERIT_SENTINEL)
    if lifetime != INHERIT_SENTINEL and lifetime is not None:
        lifetime_problem = prompt_cache_ttl_problem(lifetime)
        if lifetime_problem is not None:
            return f"{PROMPT_CACHE_TTL_OVERRIDE} {lifetime_problem}"
    # 7.109.0: a marketplace profile name must name a profile that exists;
    # ``null`` ("the marketplace decides") and inherit are always accepted.
    profile = updates.get(MARKETPLACE_PROFILE_OVERRIDE, INHERIT_SENTINEL)
    if profile != INHERIT_SENTINEL and profile is not None:
        profile_problem = marketplace_profile_update_problem(profile)
        if profile_problem is not None:
            return profile_problem
    if CONTEXT_LENGTH_OVERRIDE not in updates:
        return None
    value = updates[CONTEXT_LENGTH_OVERRIDE]
    if value == INHERIT_SENTINEL:
        return None
    if scope != MODEL_SCOPE:
        return f"{CONTEXT_LENGTH_OVERRIDE} is set per model, not per provider"
    if value is None:
        return None
    problem = context_length_problem(value)
    return None if problem is None else f"{CONTEXT_LENGTH_OVERRIDE} {problem}"


def merged_override_row(
    existing: Mapping[str, Any], updates: Mapping[str, Any]
) -> dict[str, Any]:
    """Apply one editor submission to one override row.

    Anything outside :data:`ALLOWED_OVERRIDE_PARAMETERS` is dropped here as
    well as in the store: the allow-list is a security boundary and a value
    that reaches an upstream body must have passed it more than once.

    :data:`PREFERENCE_OVERRIDE_PARAMETERS` is admitted beside it and is NOT a
    widening of that boundary: those two keys are non-body operator statements
    that ``apply_model_parameter_overrides`` refuses to write into a body at
    all. The whole non-body set is deliberately not admitted --
    ``response_surface`` is written by the surface machinery and has no cell
    in this grid, so accepting it here would newly expose it. Its own control
    (7.33.0, the select on the wire surface row) writes through
    :func:`with_surface_override_row` instead, which validates the value
    against what the host declares -- something this grid could not do.
    """

    row = dict(existing)
    for name, value in updates.items():
        if name not in EDITOR_OVERRIDE_PARAMETERS:
            continue
        if value == INHERIT_SENTINEL:
            row.pop(name, None)
            continue
        row[name] = value
    return row


def with_surface_override_row(
    overrides: ModelParameterOverrides, *, key: str, surface: str
) -> ModelParameterOverrides:
    """Pin one model to a wire surface, or unpin it when ``surface`` is ``""``.

    A writer of its own rather than a widening of :func:`merged_override_row`,
    and the distinction is the point. That function is the parameter grid's,
    and the grid cannot check this value: whether ``responses`` is a legal
    answer depends on what the *provider* declares it serves, which is a
    question about a host and not about a row. The route above this validates
    against exactly that declaration, so the only surfaces that can be written
    here are ones the operator was actually offered.

    Model scope only. A whole provider pinned to one door would be a statement
    about every model it serves, and which door a model lives behind is a
    property of the model -- the premise the whole surface feature rests on.
    """

    folded = normalize_override_key(key)
    table = {name: dict(row) for name, row in overrides.models.items()}
    row = dict(table.get(folded, {}))
    if surface:
        row[RESPONSE_SURFACE_OVERRIDE] = surface
    else:
        row.pop(RESPONSE_SURFACE_OVERRIDE, None)
    if row:
        table[folded] = row
    else:
        table.pop(folded, None)
    return replace(overrides, models=table)


def with_preferred_surface_row(
    overrides: ModelParameterOverrides,
    *,
    scope: str,
    key: str,
    surface: str | None,
) -> ModelParameterOverrides:
    """Set or clear ``preferred_surface`` on one provider or model row."""

    folded = normalize_override_key(key)
    source = overrides.providers if scope == PROVIDER_SCOPE else overrides.models
    table = {name: dict(row) for name, row in source.items()}
    row = dict(table.get(folded, {}))
    cleaned = surface.strip() if isinstance(surface, str) else ""
    if cleaned:
        row[PREFERRED_SURFACE_OVERRIDE] = cleaned
    else:
        row.pop(PREFERRED_SURFACE_OVERRIDE, None)
    if row:
        table[folded] = row
    else:
        table.pop(folded, None)
    if scope == PROVIDER_SCOPE:
        return replace(overrides, providers=table)
    return replace(overrides, models=table)


def with_override_row(
    overrides: ModelParameterOverrides,
    *,
    scope: str,
    key: str,
    updates: Mapping[str, Any],
) -> ModelParameterOverrides:
    """Return the table with one provider or model row rewritten."""

    folded = normalize_override_key(key)
    source = overrides.providers if scope == PROVIDER_SCOPE else overrides.models
    table = {name: dict(row) for name, row in source.items()}
    row = merged_override_row(table.get(folded, {}), updates)
    if row:
        table[folded] = row
    else:
        table.pop(folded, None)
    if scope == PROVIDER_SCOPE:
        return replace(overrides, providers=table)
    return replace(overrides, models=table)


# -- 7.86.0: everything known about one model --------------------------------
#
# The Models page shows, per field, the value the ladder used and the rung that
# stated it. "Everything known" -- a disclosure under each model row, loaded on
# demand from ``GET /admin/api/models/knowledge`` -- shows beside it what EVERY
# source says about the same field, and every source's own row verbatim: the
# provider's list, OpenRouter's live list, models.dev's own bucket, its
# OpenRouter copy and the cross-provider vote, LiteLLM's map (while LiteLLM
# pricing is on), what this host taught MCC, the operator's own settings and
# the vendor's own client. Read-only and computed off the event loop for one
# model at a time; never part of the page payload and never read by routing,
# listing or pricing. The ``used`` cell of each field is the very cell the page
# draws, built by the page's own function on the page's own inputs.

#: The columns of the view, in ladder order.
KNOWLEDGE_SOURCE_PROVIDER = "provider_list"
KNOWLEDGE_SOURCE_FILL = "models_dev_fill"
KNOWLEDGE_SOURCE_LIVE = "openrouter_live"
KNOWLEDGE_SOURCE_BUCKET = "models_dev_bucket"
KNOWLEDGE_SOURCE_COPY = "models_dev_openrouter"
KNOWLEDGE_SOURCE_VOTE = "models_dev_vote"
KNOWLEDGE_SOURCE_LITELLM = "litellm"
KNOWLEDGE_SOURCE_LEARNED = "learned"
KNOWLEDGE_SOURCE_OPERATOR = "operator"
KNOWLEDGE_SOURCE_VENDOR = "vendor_client"

KNOWLEDGE_SOURCE_LABELS: dict[str, str] = {
    KNOWLEDGE_SOURCE_PROVIDER: "provider's own list",
    # What discovery fills into the record from models.dev where the row said
    # nothing -- a provider-blind name match that records no rung, which is
    # why the page says "provider /models or models.dev" for these fields.
    KNOWLEDGE_SOURCE_FILL: "models.dev, filled at discovery",
    KNOWLEDGE_SOURCE_LIVE: "OpenRouter live",
    KNOWLEDGE_SOURCE_BUCKET: "models.dev, own bucket",
    KNOWLEDGE_SOURCE_COPY: "models.dev, OpenRouter copy",
    KNOWLEDGE_SOURCE_VOTE: "models.dev, cross-provider vote",
    KNOWLEDGE_SOURCE_LITELLM: "LiteLLM model map",
    KNOWLEDGE_SOURCE_LEARNED: "learned from this host",
    KNOWLEDGE_SOURCE_OPERATOR: "your overrides and media rails",
    KNOWLEDGE_SOURCE_VENDOR: "vendor's own client",
}
KNOWLEDGE_SOURCES: tuple[str, ...] = tuple(KNOWLEDGE_SOURCE_LABELS)

_MODELS_DEV_RUNG_SOURCES: dict[str, str] = {
    MODELS_DEV_RUNG_BUCKET: KNOWLEDGE_SOURCE_BUCKET,
    MODELS_DEV_RUNG_REFERENCE: KNOWLEDGE_SOURCE_COPY,
    MODELS_DEV_RUNG_VOTE: KNOWLEDGE_SOURCE_VOTE,
}

#: 7.98.0: the view's row for a media model's request fields, by operation.
MEDIA_REQUEST_FIELDS_KEY = "media_request_fields"

#: Every field the view lists, ``(key, label)``, in the page's own order. A
#: ``reasoning.`` key names one field of the page's reasoning record.
KNOWLEDGE_FIELDS: tuple[tuple[str, str], ...] = (
    ("kind", "kind"),
    ("response_surface", "wire surface"),
    ("max_output_tokens", "output limit"),
    ("context_length", "context length"),
    ("supports_vision", "reads images"),
    ("supports_tool_calls", "takes tool calls"),
    ("declared_modalities", "accepts → produces"),
    ("declared_type", "model type (provider's word)"),
    ("declared_endpoints", "endpoints"),
    ("description", "description"),
    ("knowledge_cutoff", "knowledge cutoff"),
    ("published_at", "published"),
    ("listed_on_openrouter", "listed on OpenRouter"),
    ("retires_at", "retires"),
    ("input_price", "input price (USD / 1M)"),
    ("output_price", "output price (USD / 1M)"),
    ("cache_read_price", "cache read price (USD / 1M)"),
    ("cache_write_price", "cache write price (USD / 1M)"),
    ("reasoning_price", "reasoning price (USD / 1M)"),
    ("default_parameters", "gateway default parameters"),
    ("supported_parameters", "supported parameters"),
    # 7.98.0: listed only for a model on a media rail, so every other model's
    # view is exactly what it was.
    (MEDIA_REQUEST_FIELDS_KEY, "media request fields"),
    *((f"reasoning.{name}", name.replace("_", " ")) for name in REASONING_FIELDS),
)

#: The columns a media request field's rung is shown under: the operator's
#: statement, the host's refusal, and the provider's own ``/models`` row. The
#: catalogue declaration and MCC's adapter have no column of their own; what
#: they said is in the "MCC uses" cell, with its source on each field.
_MEDIA_FIELD_COLUMNS: tuple[tuple[str, str], ...] = (
    (MEDIA_SOURCE_OPERATOR, KNOWLEDGE_SOURCE_OPERATOR),
    (MEDIA_SOURCE_LEARNED, KNOWLEDGE_SOURCE_LEARNED),
    (MEDIA_SOURCE_PROVIDER_LIST, KNOWLEDGE_SOURCE_PROVIDER),
)
_MEDIA_FIELDS_NOTHING_KNOWN = "nothing known beyond the endpoint's own contract"


def _media_fields_cell(schemas: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The "MCC uses" cell of a media model's request-fields row."""

    lines = known_field_lines(schemas)
    return {
        "value": lines or [_MEDIA_FIELDS_NOTHING_KNOWN],
        "source": MEDIA_REQUEST_FIELDS_KEY,
        "source_label": "the request-field ladder",
        "schemas": dict(schemas),
    }


def _media_fields_said(schemas: Mapping[str, Mapping[str, Any]]) -> list[_Said]:
    """What each column's rung said, outranked or not."""

    said: list[_Said] = []
    for rung, column in _MEDIA_FIELD_COLUMNS:
        lines = known_field_lines(schemas, source=rung)
        if lines:
            said.append(_Said(MEDIA_REQUEST_FIELDS_KEY, column, lines, rung))
    return said


#: Which columns can have answered a page cell, by the cell's ``source``.
_USED_SOURCE_COLUMNS: dict[str, tuple[str, ...]] = {
    SOURCE_PROVIDER: (KNOWLEDGE_SOURCE_PROVIDER, KNOWLEDGE_SOURCE_VENDOR),
    # The record's own value: its row's, or what discovery filled from
    # models.dev where the row said nothing (the ladder's tiers answer only a
    # field the record left unset, and are badged with their tier then).
    SOURCE_PROVIDER_OR_MODELS_DEV: (KNOWLEDGE_SOURCE_PROVIDER, KNOWLEDGE_SOURCE_FILL),
    SOURCE_MODELS_DEV: (
        KNOWLEDGE_SOURCE_BUCKET,
        KNOWLEDGE_SOURCE_COPY,
        KNOWLEDGE_SOURCE_VOTE,
    ),
    SOURCE_APPROXIMATE: (KNOWLEDGE_SOURCE_VOTE,),
    LIVE_SOURCE: (KNOWLEDGE_SOURCE_LIVE,),
    LITELLM_SOURCE: (KNOWLEDGE_SOURCE_LITELLM,),
    SOURCE_LEARNED: (KNOWLEDGE_SOURCE_LEARNED,),
    # A wire surface's override (``ResponseSurfaceSource.OVERRIDE``); its
    # ``learned`` source is the learned column above.
    ResponseSurfaceSource.OVERRIDE.value: (KNOWLEDGE_SOURCE_OPERATOR,),
    # The operator's own context window (7.87.0).
    SOURCE_OPERATOR: (KNOWLEDGE_SOURCE_OPERATOR,),
    # A kind's own sources (``ModelKind.source``) where they are not spelled
    # like a field source above (``models_dev``, ``openrouter_live`` and
    # ``litellm`` are).
    KIND_SOURCE_PROVIDER_LISTING: (KNOWLEDGE_SOURCE_PROVIDER,),
    KIND_SOURCE_PROVIDER_WORDS: (KNOWLEDGE_SOURCE_PROVIDER,),
    KIND_SOURCE_LITELLM_WORDS: (KNOWLEDGE_SOURCE_LITELLM,),
    KIND_SOURCE_MEDIA_RAIL: (KNOWLEDGE_SOURCE_OPERATOR,),
}

#: A vendor's own client catalogue row, as the route hands it in: the label
#: naming the client and its version, and the row itself.
type VendorClientRow = tuple[str, Mapping[str, Any]]

_DEPRECATED_IS_CURRENT = "listed as current"
_PER_MILLION = Decimal(1_000_000)


@dataclass(frozen=True, slots=True)
class _Said:
    """One source's statement about one field, before it is rendered."""

    key: str
    source: str
    value: Any
    rung: str | None = None
    consulted: bool = True
    note: str | None = None


def knowledge_entry(
    model_ref: str,
    info: ProviderModelInfo | None,
    *,
    visibility: ModelVisibility,
    overrides: ModelParameterOverrides,
    configured_refs: frozenset[str],
    dialect_lookup: ReasoningDialectLookup | None,
    media_placements: Mapping[str, frozenset[str]] | None,
    kind_modalities: ModalitiesLookup | None,
    kind_words: KindWordsLookup | None,
    live: LiveCatalogue | None,
    litellm: LiteLLMCatalogue | None,
    learned: Mapping[str, Sequence[Mapping[str, Any]]] | None,
) -> dict[str, Any]:
    """One model's page row, exactly as the Models page route builds it.

    The route computes the capability half with nothing learned attached and
    merges the learned facts in afterwards (``models_page_cache``); this does
    the same two steps for one row, with the same bound lookups, so every cell
    is the cell the page shows.
    """

    entry = _model_entry(
        model_ref,
        info,
        visibility=visibility,
        overrides=overrides,
        configured_refs=configured_refs,
        dialect_lookup=dialect_lookup,
        measured=None,
        learned=None,
        media_placements=media_placements,
        kind_modalities=kind_modalities,
        kind_words=kind_words,
        catalogue_modalities=declared_modalities_lookup(),
        live=live,
        litellm=litellm,
        display_facts=bound_display_facts(),
    )
    provider_id = parse_provider_type(model_ref)
    model_id = parse_model_name(model_ref) if "/" in model_ref else model_ref
    entry["learned"] = attach_learned_facts(
        entry["capabilities"],
        () if learned is None else facts_for_row(learned, provider_id, model_id),
    )
    return entry


def page_cell(entry: Mapping[str, Any], key: str) -> Any:
    """The cell the page draws for one knowledge field, or ``None``."""

    if key == "kind":
        return entry.get("kind")
    capabilities = entry.get("capabilities") or {}
    if key.startswith("reasoning."):
        reasoning = capabilities.get("reasoning") or {}
        return reasoning.get(key.removeprefix("reasoning."))
    return capabilities.get(key)


def _kind_labels(kinds: Iterable[str] | None) -> list[str] | None:
    if kinds is None:
        return None
    named = set(kinds)
    return [KIND_LABELS[name] for name in MODEL_KINDS if name in named]


def _pair_kind(pair: DeclaredModalities | None) -> list[str] | None:
    return None if pair is None else _kind_labels(kinds_from_modalities(pair))


def _efforts(value: Any) -> list[str] | None:
    if value is None:
        return None
    return sorted(
        effort.value if isinstance(effort, ReasoningEffort) else str(effort)
        for effort in value
    )


def _provider_said(info: ProviderModelInfo | None) -> list[_Said]:
    """What the provider's own list row states, field by field.

    Read off the record exactly as the page reads it -- the declaration the
    row stated, the parameter list it published, the reasoning record its
    dialect built -- never off the record's fields models.dev may have filled.
    """

    if info is None:
        return []
    declared = info.declared
    values: dict[str, Any] = {"max_output_tokens": info.max_output_tokens}
    supported = info.supported_parameters
    tools = (
        None
        if supported is None
        else bool(supported & frozenset({"tools", "tool_choice"}))
    )
    if declared is not None:
        pair = declared.modalities
        if tools is None:
            tools = declared.tool_calls
        vision_said = declared_accepts_images(declared)
        if vision_said is None:
            vision_said = declared.vision
        words = declaration_words(declared)
        values.update(
            {
                "context_length": declared.context_length,
                "supports_vision": vision_said,
                "declared_modalities": None if pair is None else _modalities_text(pair),
                "kind": _kind_labels(
                    refine_kinds_with_words(kinds_from_modalities(pair), words)
                    if pair is not None
                    else kinds_from_words(words)
                ),
                "declared_type": declared.model_type,
                "declared_endpoints": (
                    None if declared.endpoints is None else list(declared.endpoints)
                ),
                "description": declared.description,
                "knowledge_cutoff": declared.knowledge_cutoff,
                "published_at": declared.published_at,
                "retires_at": declared.retires_at,
                "input_price": declared.input_price,
                "output_price": declared.output_price,
            }
        )
    values["supports_tool_calls"] = tools
    values["supported_parameters"] = None if supported is None else sorted(supported)
    defaults = info.default_parameters
    values["default_parameters"] = (
        None if defaults is None else [list(pair) for pair in defaults]
    )
    capability = _provider_reasoning(info)
    if capability is not None:
        for name in REASONING_FIELDS:
            values[f"reasoning.{name}"] = _reasoning_field_value(capability, name)
    return [
        _Said(key, KNOWLEDGE_SOURCE_PROVIDER, value)
        for key, value in values.items()
        if value is not None
    ]


def _live_said(answer: LiveModel | None) -> list[_Said]:
    """What OpenRouter's live list states, under the rung line the page uses."""

    if answer is None:
        return []
    rung = f"{answer.tier_label} ({', '.join(answer.slugs)})"
    note = (
        "OpenRouter's own list: this provider's rows already are it"
        if (answer.own_list)
        else None
    )
    values: dict[str, Any] = {
        "max_output_tokens": answer.max_output_tokens,
        "context_length": answer.context_length,
        "supports_vision": answer.supports_vision,
        "supports_tool_calls": answer.supports_tool_calls,
        "declared_modalities": (
            None if answer.modalities is None else _modalities_text(answer.modalities)
        ),
        "kind": _pair_kind(answer.modalities),
        "description": answer.description,
        "knowledge_cutoff": answer.knowledge_cutoff,
        "listed_on_openrouter": answer.listed_at,
        "input_price": answer.input_price,
        "output_price": answer.output_price,
        "cache_read_price": answer.cache_read_price,
        "cache_write_price": answer.cache_write_price,
        "reasoning_price": answer.reasoning_price,
        "reasoning.can_reason": answer.can_reason,
    }
    return [
        _Said(key, KNOWLEDGE_SOURCE_LIVE, value, rung, note=note)
        for key, value in values.items()
        if value is not None
    ]


def _models_dev_value(name: str, value: Any) -> Any:
    if name == "declared_modalities":
        return _modalities_text(value)
    if name == "deprecated":
        return DEPRECATED_BY_MODELS_DEV if value else _DEPRECATED_IS_CURRENT
    if name == "reasoning.supported_efforts":
        return _efforts(value)
    return value


def _models_dev_note(statement: ModelsDevStatement) -> str | None:
    note = None
    if statement.reporters is not None:
        note = f"{statement.reporters} same-named rows stated it"
        if statement.agreement is not None:
            note += f", {statement.agreement:.0%} agree"
    if not statement.consulted:
        note = "not read for this provider: it has a models.dev bucket of its own" + (
            "" if note is None else f"; {note}"
        )
    return note


def _models_dev_said(knowledge: ModelsDevKnowledge) -> list[_Said]:
    """Every models.dev rung's statement, under the view's field names."""

    said: list[_Said] = [
        _Said(
            key,
            KNOWLEDGE_SOURCE_FILL,
            value,
            "name match, the provider's own bucket first",
        )
        for key, value in knowledge.discovery_fill.items()
    ]
    type_by_rung = {
        stmt.rung: stmt for stmt in knowledge.statements.get("declared_type", ())
    }
    modalities_rungs: set[str] = set()
    for name, statements in knowledge.statements.items():
        key = "retires_at" if name == "deprecated" else name
        for statement in statements:
            source = _MODELS_DEV_RUNG_SOURCES[statement.rung]
            rung = TIER_LABELS.get(statement.tier, statement.tier.name)
            note = _models_dev_note(statement)
            said.append(
                _Said(
                    key,
                    source,
                    _models_dev_value(name, statement.value),
                    rung,
                    statement.consulted,
                    note,
                )
            )
            if name == "declared_modalities":
                modalities_rungs.add(statement.rung)
                raw_kinds = kinds_from_modalities(statement.value)
                type_stmt = type_by_rung.get(statement.rung)
                if type_stmt is not None and type_stmt.tier <= statement.tier:
                    raw_kinds = refine_kinds_with_type(raw_kinds, type_stmt.value)
                said.append(
                    _Said(
                        "kind",
                        source,
                        _kind_labels(raw_kinds),
                        rung,
                        statement.consulted,
                        note,
                    )
                )
    for rung_name, type_stmt in type_by_rung.items():
        if rung_name in modalities_rungs:
            continue
        type_kinds = kinds_from_words((type_stmt.value,))
        if type_kinds is None:
            continue
        source = _MODELS_DEV_RUNG_SOURCES[type_stmt.rung]
        rung = TIER_LABELS.get(type_stmt.tier, type_stmt.tier.name)
        note = _models_dev_note(type_stmt)
        said.append(
            _Said(
                "kind",
                source,
                _kind_labels(type_kinds),
                rung,
                type_stmt.consulted,
                note,
            )
        )
    return said


def _litellm_rate(entry: Mapping[str, Any], name: str) -> float | None:
    """A LiteLLM per-token rate as USD per million, exactly (no float noise)."""

    value = entry.get(name)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        return float(Decimal(str(value)) * _PER_MILLION)
    except InvalidOperation:
        return None


def _litellm_int(entry: Mapping[str, Any], *names: str) -> int | None:
    for name in names:
        value = entry.get(name)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


def _litellm_flag(entry: Mapping[str, Any], name: str) -> bool | None:
    value = entry.get(name)
    return value if isinstance(value, bool) else None


#: What LiteLLM's entries state beyond the kind rung's facts, shown only (spec
#: §11.1: "never a ladder value in this arc"). Rates are per token in the map.
_LITELLM_READINGS: tuple[tuple[str, Callable[[Mapping[str, Any]], Any]], ...] = (
    ("max_output_tokens", lambda e: _litellm_int(e, "max_output_tokens", "max_tokens")),
    ("context_length", lambda e: _litellm_int(e, "max_input_tokens")),
    ("supports_vision", lambda e: _litellm_flag(e, "supports_vision")),
    ("supports_tool_calls", lambda e: _litellm_flag(e, "supports_function_calling")),
    ("reasoning.can_reason", lambda e: _litellm_flag(e, "supports_reasoning")),
    ("input_price", lambda e: _litellm_rate(e, "input_cost_per_token")),
    ("output_price", lambda e: _litellm_rate(e, "output_cost_per_token")),
    ("cache_read_price", lambda e: _litellm_rate(e, "cache_read_input_token_cost")),
    (
        "cache_write_price",
        lambda e: _litellm_rate(e, "cache_creation_input_token_cost"),
    ),
    (
        "reasoning_price",
        lambda e: _litellm_rate(e, "output_cost_per_reasoning_token"),
    ),
)


def _litellm_said(
    model: LiteLLMModel | None, rows: Sequence[PublishedRow]
) -> list[_Said]:
    """LiteLLM's statements: the kind rung's own facts, then the entry's numbers.

    Each from the first entry in pricing's own walk that states it, as the
    kind rung reads its facts.
    """

    said: list[_Said] = []
    if model is not None:
        if model.modalities is not None:
            pair = model.modalities
            said.append(
                _Said(
                    "declared_modalities",
                    KNOWLEDGE_SOURCE_LITELLM,
                    _modalities_text(pair.value),
                    pair.tier_label,
                )
            )
            lite_kinds = kinds_from_modalities(pair.value)
            if model.words is not None:
                lite_kinds = refine_kinds_with_words(lite_kinds, model.words.value)
            said.append(
                _Said(
                    "kind",
                    KNOWLEDGE_SOURCE_LITELLM,
                    _kind_labels(lite_kinds),
                    pair.tier_label,
                )
            )
        elif model.words is not None:
            said.append(
                _Said(
                    "kind",
                    KNOWLEDGE_SOURCE_LITELLM,
                    _kind_labels(kinds_from_words(model.words.value)),
                    model.words.tier_label,
                )
            )
        if model.endpoints is not None:
            said.append(
                _Said(
                    "declared_endpoints",
                    KNOWLEDGE_SOURCE_LITELLM,
                    list(model.endpoints.value),
                    model.endpoints.tier_label,
                )
            )
        if model.deprecation_date is not None:
            said.append(
                _Said(
                    "retires_at",
                    KNOWLEDGE_SOURCE_LITELLM,
                    model.deprecation_date.value,
                    model.deprecation_date.tier_label,
                )
            )
    for key, read in _LITELLM_READINGS:
        for row in rows:
            value = read(row.row)
            if value is not None:
                said.append(
                    _Said(
                        key,
                        KNOWLEDGE_SOURCE_LITELLM,
                        value,
                        f"LiteLLM, {row.match} ({row.key})",
                    )
                )
                break
    return said


def _learned_said(facts: Sequence[Mapping[str, Any]]) -> list[_Said]:
    """What this host taught MCC, on the fields those facts narrow."""

    said: list[_Said] = []
    for fact in facts:
        kind = str(fact.get("fact_kind") or "")
        field_name = FACT_CAPABILITY_FIELDS.get(kind)
        if field_name is None:
            continue
        stale = bool(fact.get("stale"))
        said.append(
            _Said(
                field_name,
                KNOWLEDGE_SOURCE_LEARNED,
                fact.get("value") if kind == "output_cap" else False,
                str(fact.get("source_label") or fact.get("source") or ""),
                consulted=not stale,
                note="stale: no longer applied" if stale else None,
            )
        )
    return said


def _operator_said(
    model_ref: str,
    model_row: Mapping[str, Any],
    placements: Mapping[str, frozenset[str]] | None,
) -> list[_Said]:
    """What you set for this model: a wire surface, a context window (7.87.0),
    the media rails it is on."""

    said: list[_Said] = []
    if model_row.get(CONTEXT_LENGTH_OVERRIDE) is not None:
        said.append(
            _Said(
                "context_length",
                KNOWLEDGE_SOURCE_OPERATOR,
                model_row[CONTEXT_LENGTH_OVERRIDE],
                "your override",
            )
        )
    surface = model_row.get(RESPONSE_SURFACE_OVERRIDE)
    if isinstance(surface, str) and surface:
        said.append(
            _Said(
                "response_surface", KNOWLEDGE_SOURCE_OPERATOR, surface, "your override"
            )
        )
    rails = (placements or {}).get(model_ref)
    if rails:
        said.append(
            _Said(
                "kind",
                KNOWLEDGE_SOURCE_OPERATOR,
                _kind_labels(rails),
                "the media rails you saved it on",
            )
        )
    return said


def _vendor_said(
    info: ProviderModelInfo | None, vendor: VendorClientRow | None
) -> list[_Said]:
    """The vendor's own client catalogue: its retirement, and what it states.

    Codex's ``context_window`` and effort vocabulary are shown and never read
    by the ladder (``codex_catalogue``'s own rule).
    """

    said: list[_Said] = []
    listing = None if info is None else info.listing
    if listing is not None and listing.retirement_at:
        said.append(
            _Said(
                "retires_at",
                KNOWLEDGE_SOURCE_VENDOR,
                listing.retirement_at,
                PROVENANCE_LABELS.get(listing.provenance, str(listing.provenance)),
            )
        )
    if vendor is None:
        return said
    label, row = vendor
    window = row.get("context_window")
    if isinstance(window, int) and not isinstance(window, bool) and window > 0:
        said.append(_Said("context_length", KNOWLEDGE_SOURCE_VENDOR, window, label))
    description = row.get("description")
    if isinstance(description, str) and description.strip():
        said.append(
            _Said("description", KNOWLEDGE_SOURCE_VENDOR, description.strip(), label)
        )
    levels = row.get("supported_reasoning_levels")
    if isinstance(levels, list):
        efforts = sorted(
            {
                level["effort"]
                for level in levels
                if isinstance(level, Mapping) and isinstance(level.get("effort"), str)
            }
        )
        said.append(
            _Said(
                "reasoning.supported_efforts", KNOWLEDGE_SOURCE_VENDOR, efforts, label
            )
        )
    return said


def _comparable(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def knowledge_used_value(key: str, cell: Any) -> Any:
    """The value a page cell shows, in the form statements are written in."""

    if not isinstance(cell, Mapping):
        return None
    if key == "kind":
        return None if cell.get("kinds") is None else list(cell.get("labels") or [])
    return cell.get("value")


def _used_column(
    key: str, cell: Any, statements: Sequence[Mapping[str, Any]]
) -> str | None:
    """Which column's statement the page's cell is, or ``None``.

    The first column, in ladder order, of the kind the cell's own badge names
    whose statement is the very value shown. ``None`` for an unknown cell, and
    for a value no single column states (a record field models.dev filled at
    discovery, say, which records no rung).
    """

    value = knowledge_used_value(key, cell)
    if value is None or not isinstance(cell, Mapping):
        return None
    source = str(cell.get("source") or "")
    columns = _USED_SOURCE_COLUMNS.get(source, ())
    wanted = _comparable(value)
    for statement in statements:
        if statement["source"] in columns and _comparable(statement["value"]) == wanted:
            return str(statement["source"])
    return None


def _provider_column_label(info: ProviderModelInfo | None) -> str:
    listing = None if info is None else info.listing
    if listing is not None and listing.provenance != ModelListingProvenance.GATEWAY:
        return PROVENANCE_LABELS.get(listing.provenance, str(listing.provenance))
    return KNOWLEDGE_SOURCE_LABELS[KNOWLEDGE_SOURCE_PROVIDER]


def model_knowledge_payload(
    entry: Mapping[str, Any],
    info: ProviderModelInfo | None,
    *,
    live: LiveCatalogue | None,
    litellm: LiteLLMCatalogue | None,
    published_rows: Sequence[PublishedRow],
    vendor_row: VendorClientRow | None,
    model_row: Mapping[str, Any],
    provider_row: Mapping[str, Any],
    media_placements: Mapping[str, frozenset[str]] | None,
    catalogue_as_of: str | None,
    catalogue_ids: frozenset[str] = frozenset(),
    media_request_schemas: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Everything known about one model, beside what the ladder used.

    ``media_request_schemas`` (7.98.0) is the model's request schemas by
    operation when it sits on a media rail; it adds the "media request fields"
    row and nothing else. ``None`` -- every other model -- leaves the view
    exactly as it was.

    ``entry`` is :func:`knowledge_entry`'s row -- the page's own row -- so each
    field's ``used`` cell is the page's cell, verbatim, and ``used_source``
    names the column whose statement it is. Every other column says what that
    source states about the same field, whether the ladder reads it for this
    provider (``consulted``), and whether it agrees with the used value.
    ``rows`` is every source's own row, verbatim and scrubbed of anything
    credential-shaped.
    """

    model_ref = str(entry.get("model_ref") or "")
    provider_id = parse_provider_type(model_ref)
    model_id = parse_model_name(model_ref) if "/" in model_ref else model_ref
    prefixed = "/" in model_ref
    answer = live(provider_id, model_id) if live is not None and prefixed else None
    lite = litellm(provider_id, model_id) if litellm is not None and prefixed else None
    lite_rows = [row for row in published_rows if row.source == ROW_SOURCE_LITELLM]
    models_dev = models_dev_knowledge(provider_id, model_id)
    learned_facts = [
        dict(fact) for fact in entry.get("learned") or () if isinstance(fact, Mapping)
    ]
    said = [
        *_provider_said(info),
        *_live_said(answer),
        *_models_dev_said(models_dev),
        *_litellm_said(lite, lite_rows),
        *_learned_said(learned_facts),
        *_operator_said(model_ref, model_row, media_placements),
        *_vendor_said(info, vendor_row),
    ]
    media_cell: dict[str, Any] | None = None
    if media_request_schemas is not None:
        media_cell = _media_fields_cell(media_request_schemas)
        said.extend(_media_fields_said(media_request_schemas))
    provider_label = _provider_column_label(info)
    as_of: dict[str, str | None] = {
        KNOWLEDGE_SOURCE_PROVIDER: catalogue_as_of,
        KNOWLEDGE_SOURCE_FILL: models_dev.fetched_at,
        KNOWLEDGE_SOURCE_LIVE: None if live is None else live.fetched_at,
        KNOWLEDGE_SOURCE_BUCKET: models_dev.fetched_at,
        KNOWLEDGE_SOURCE_COPY: models_dev.fetched_at,
        KNOWLEDGE_SOURCE_VOTE: models_dev.fetched_at,
        KNOWLEDGE_SOURCE_LITELLM: next((row.as_of for row in lite_rows), None),
    }
    labels = {**KNOWLEDGE_SOURCE_LABELS, KNOWLEDGE_SOURCE_PROVIDER: provider_label}
    order = {source: index for index, source in enumerate(KNOWLEDGE_SOURCES)}
    fields_out: list[dict[str, Any]] = []
    for key, label in KNOWLEDGE_FIELDS:
        cell = media_cell if key == MEDIA_REQUEST_FIELDS_KEY else page_cell(entry, key)
        if cell is None:
            continue
        statements: list[dict[str, Any]] = [
            {
                "source": item.source,
                "source_label": labels[item.source],
                "rung": item.rung,
                "value": item.value,
                "consulted": item.consulted,
                "note": item.note,
                "as_of": as_of.get(item.source),
            }
            for item in sorted(
                (item for item in said if item.key == key and item.value is not None),
                key=lambda item: order[item.source],
            )
        ]
        used_value = knowledge_used_value(key, cell)
        used_source = _used_column(key, cell, statements)
        wanted = None if used_value is None else _comparable(used_value)
        if key == MEDIA_REQUEST_FIELDS_KEY:
            # The used cell is every rung's answer field by field, so no one
            # column's list is "the same value" or "a different one": each is
            # shown as what that rung said, never flagged as disagreeing.
            wanted = None
        marked = False
        for statement in statements:
            agrees = (
                None if wanted is None else _comparable(statement["value"]) == wanted
            )
            statement["agrees_with_used"] = agrees
            statement["used"] = bool(
                not marked and agrees and statement["source"] == used_source
            )
            marked = marked or statement["used"]
        fields_out.append(
            {
                "key": key,
                "label": label,
                "used": cell,
                "used_value": used_value,
                "used_source": used_source,
                "statements": statements,
            }
        )
    return {
        "model_ref": model_ref,
        "provider_id": provider_id,
        "model_id": model_id,
        "has_record": info is not None,
        "models_dev_has_bucket": models_dev.has_bucket,
        "sources": [
            {"id": source, "label": labels[source], "as_of": as_of.get(source)}
            for source in KNOWLEDGE_SOURCES
        ],
        "fields": fields_out,
        "rows": _knowledge_rows(
            model_id,
            info,
            answer,
            models_dev,
            published_rows,
            vendor_row,
            provider_label,
            catalogue_as_of,
            catalogue_ids,
        ),
        "learned": learned_facts,
        "operator": {
            "model_override": dict(model_row),
            "provider_override": dict(provider_row),
            "media_rails": sorted((media_placements or {}).get(model_ref, ())),
        },
    }


def _record_row(
    model_id: str, info: ProviderModelInfo | None, published: Sequence[PublishedRow]
) -> tuple[Mapping[str, Any], str] | None:
    """The provider's row: the live record's own copy, else the stored one."""

    text = None if info is None else info.published_row
    if text is not None:
        try:
            row = json.loads(text)
        except ValueError:
            row = None
        if isinstance(row, Mapping):
            return row, "as the last sweep read it"
    for stored in published:
        if stored.source == ROW_SOURCE_PROVIDER and stored.key == model_id:
            return stored.row, stored.match or "stored beside the catalogue"
    return None


def _row_entry(
    source: str,
    label: str,
    key: str,
    match: str | None,
    as_of: str | None,
    row: Mapping[str, Any],
    consulted: bool = True,
    *,
    known_ids: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    return {
        "source": source,
        "source_label": label,
        "key": key,
        "match": match,
        "as_of": as_of,
        "consulted": consulted,
        "row": redact_wire_value(row, known_ids=known_ids),
    }


def _knowledge_rows(
    model_id: str,
    info: ProviderModelInfo | None,
    answer: LiveModel | None,
    models_dev: ModelsDevKnowledge,
    published: Sequence[PublishedRow],
    vendor_row: VendorClientRow | None,
    provider_label: str,
    catalogue_as_of: str | None,
    catalogue_ids: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Every source's own row about this model, verbatim, scrubbed.

    ``catalogue_ids`` are the model ids the catalogue lists (7.97.0). With the
    ids each row below is filed under -- shown unredacted in its ``key`` column
    already -- they are the declared ids the scrubber's entropy rung leaves
    alone, so a long Hugging Face id inside a row reads as itself rather than
    ``<redacted>``. Every other value is scrubbed exactly as before.
    """

    known = (
        catalogue_ids
        | {model_id}
        | {stored.key for stored in published}
        | {found_row.model_key for found_row in models_dev.rows}
    )
    rows: list[dict[str, Any]] = []
    found = _record_row(model_id, info, published)
    if found is not None:
        row, where = found
        row_id = row.get("id")
        match = (
            "exact id"
            if not isinstance(row_id, str) or row_id == model_id
            else f"listed as an alias of {row_id}"
        )
        rows.append(
            _row_entry(
                KNOWLEDGE_SOURCE_PROVIDER,
                provider_label,
                model_id,
                f"{match}; {where}",
                catalogue_as_of,
                row,
                known_ids=known,
            )
        )
    rows.extend(
        _row_entry(
            KNOWLEDGE_SOURCE_LIVE,
            KNOWLEDGE_SOURCE_LABELS[KNOWLEDGE_SOURCE_LIVE],
            stored.key,
            None if answer is None else answer.tier_label,
            stored.as_of,
            stored.row,
            known_ids=known,
        )
        for stored in published
        if stored.source == ROW_SOURCE_OPENROUTER_LIVE
    )
    for found_row in models_dev.rows:
        source = _MODELS_DEV_RUNG_SOURCES[found_row.rung]
        rows.append(
            _row_entry(
                source,
                KNOWLEDGE_SOURCE_LABELS[source],
                f"{found_row.bucket}/{found_row.model_key}",
                TIER_LABELS.get(found_row.tier, found_row.tier.name),
                models_dev.fetched_at,
                found_row.row,
                found_row.consulted,
                known_ids=known,
            )
        )
    rows.extend(
        _row_entry(
            KNOWLEDGE_SOURCE_LITELLM,
            KNOWLEDGE_SOURCE_LABELS[KNOWLEDGE_SOURCE_LITELLM],
            stored.key,
            stored.match,
            stored.as_of,
            stored.row,
            known_ids=known,
        )
        for stored in published
        if stored.source == ROW_SOURCE_LITELLM
    )
    if vendor_row is not None:
        label, row = vendor_row
        rows.append(
            _row_entry(
                KNOWLEDGE_SOURCE_VENDOR,
                KNOWLEDGE_SOURCE_LABELS[KNOWLEDGE_SOURCE_VENDOR],
                model_id,
                label,
                None,
                row,
                known_ids=known,
            )
        )
    return rows
