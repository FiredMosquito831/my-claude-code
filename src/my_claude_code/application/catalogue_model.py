"""One neutral model record every harness catalogue is serialised from.

Before this module existed, each generated CLI catalogue invented its own
numbers. Codex's builder emitted ``"context_window": 200000`` and the same
four reasoning rungs for *every* model, and Pi's bundled extension emitted
``contextWindow: 128000`` and zero costs for every model, because both were
built from ``GET /v1/models`` -- whose payload carried an id, a display name
and nothing else until 8.21.0 gave it this record as a ``metadata`` object.
Neither had any way to reach the resolution ladder, so neither could have told
the truth even in principle.

:class:`CatalogueModel` is that missing input: the ladder's own answer for one
routable (provider, model), in MCC's vocabulary rather than any CLI's. The
per-CLI serialisers under ``application/catalogues`` are pure functions of a
tuple of these records, so a capability MCC knows reaches every CLI that has a
field for it, and a capability MCC does *not* know is visibly absent rather
than silently invented.

**Unknown stays unknown.** Every capability field is ``X | None`` and ``None``
means "no source stated this", which the ladder is careful to keep distinct
from a source stating the model lacks the capability. Nothing in this module
substitutes a number for a ``None``; where a CLI's schema forces a value, its
own serialiser supplies that CLI's documented default and records the
substitution. See ``application/catalogues/base.py``.

The record is built alongside :func:`my_claude_code.api.model_catalog.build_models_list_response`
from the same visibility filter, the same kind filter
(``application/model_kinds.chat_listing_filter``, 7.78.2), the same ref
enumeration and the same two-variant projection, so a model can never appear in
``/v1/models`` and not in a harness catalogue, or the reverse. Since 8.21.0 the
listing reads this record too: the tuple is held in
``application.catalogue_snapshot`` and each entry's ``metadata`` is the record
with the same gateway id, so the wire and the catalogues speak one vocabulary.
"""

import json
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from my_claude_code.application.model_kinds import chat_listing_filter
from my_claude_code.application.model_metadata import (
    ModelDefaultParameters,
    ModelReasoningCapability,
    ProviderModelInfo,
)
from my_claude_code.application.openrouter_live import (
    LiveCatalogue,
    LiveModel,
    live_fills_gap,
    live_wins_intrinsic,
)
from my_claude_code.application.ports import RequestRuntimePort
from my_claude_code.application.tier_chains import resolve_tier_chain
from my_claude_code.config.harness_tiers import EMPTY_HARNESS_TIERS, HarnessTiers
from my_claude_code.config.model_overrides import (
    CONTEXT_LENGTH_OVERRIDE,
    ModelParameterOverrides,
    current_model_overrides,
    model_ref_for,
)
from my_claude_code.config.model_refs import (
    configured_chat_model_refs,
    parse_model_name,
    parse_provider_type,
)
from my_claude_code.config.settings import Settings
from my_claude_code.core.gateway_model_ids import (
    gateway_model_id,
    no_thinking_gateway_model_id,
)
from my_claude_code.core.model_ids import ResolutionTier
from my_claude_code.core.model_visibility import ModelVisibility
from my_claude_code.core.tier_refs import (
    DEFAULT_TIER,
    TIER_LABELS,
    TIER_ORDER,
    tier_ref,
)

#: Request parameters whose presence in a gateway's published
#: ``supported_parameters`` list means the model accepts tool calls. Derived,
#: never assumed: a gateway that publishes no list at all leaves
#: ``supports_tool_calls`` ``None``, because "did not say" is not "cannot".
TOOL_CALL_PARAMETERS = frozenset({"tools", "tool_choice"})


@dataclass(frozen=True, slots=True)
class CatalogueFieldProvenance:
    """Which rung of the resolution ladder stated one capability field.

    The same provenance the admin Models page renders, carried into the
    catalogue layer so a dashboard card and a generated file can agree about
    whether a number is the provider's own answer or a cross-provider vote.
    """

    source: str
    source_label: str
    tier: int | None = None
    tier_label: str | None = None
    approximate: bool = False


#: The provenance of a field the operator stated in ``model_overrides.json``
#: (7.87.0), above every rung of the ladder. Spelled as the Models page
#: spells it, so the page and a generated catalogue name the same source.
OPERATOR_PROVENANCE = CatalogueFieldProvenance(
    source="operator", source_label="operator override"
)


#: ``(provider_id, model_id, info) -> {field: provenance}``. Injected rather
#: than imported: the ladder's tier bookkeeping lives behind the admin
#: capability inspector, which ``application`` may not import.
type CapabilityProvenanceLookup = Callable[
    [str, str, ProviderModelInfo | None], Mapping[str, CatalogueFieldProvenance]
]


@dataclass(frozen=True, slots=True)
class CatalogueModel:
    """One routable model, as MCC's ladder resolves it, for any CLI catalogue."""

    # -- identity ---------------------------------------------------------
    #: The id ``/v1/models`` advertises, e.g. ``anthropic/openrouter/gpt-5``.
    gateway_id: str
    #: ``<provider>/<model>`` with no gateway prefix.
    provider_model_ref: str
    display_name: str
    #: True for the ``claude-3-freecc-no-thinking/`` variant, which exists to
    #: trip Claude Code's client-side "claude-3- means no thinking" heuristic.
    force_no_thinking: bool = False
    #: True for the ref named by ``MODEL`` -- the route MCC itself starts on.
    #: A CLI that must pin one model to open a session (Cline, Crush, Goose)
    #: should pin this one: it is the route the operator chose and the one
    #: MCC's own default chain is built around, where "the first entry" is an
    #: enumeration artefact that can just as easily be a dead free tier.
    is_primary_route: bool = False

    # -- capabilities: every one None means "the ladder does not know" -----
    context_length: int | None = None
    max_output_tokens: int | None = None
    supports_vision: bool | None = None
    supports_tool_calls: bool | None = None
    reasoning: ModelReasoningCapability | None = None
    input_price: float | None = None
    output_price: float | None = None
    # The two cached rates, which no provider ``/models`` payload publishes:
    # they reach the record from models.dev alone, down the same ladder. A CLI
    # with a cache-rate field used to be told nothing for every model.
    cache_read_price: float | None = None
    cache_write_price: float | None = None
    supported_parameters: frozenset[str] | None = None
    default_parameters: ModelDefaultParameters | None = None

    # -- provenance, for the report and the dashboard ----------------------
    field_provenance: Mapping[str, CatalogueFieldProvenance] = field(
        default_factory=dict
    )
    # -- non-canonical Codex vendor tier metadata (8.42.0) -----------------
    # Carried from ``ProviderModelInfo.published_row`` for ``chatgpt_oauth`` /
    # ``openai`` so ``codex.py`` emits published tiers without changing
    # equality, hashing, repr, or non-Codex models.
    additional_speed_tiers: tuple[str, ...] = field(
        default=(), compare=False, hash=False, repr=False
    )
    service_tiers: tuple[tuple[tuple[str, Any], ...], ...] = field(
        default=(), compare=False, hash=False, repr=False
    )
    default_service_tier: str | None = field(
        default=None, compare=False, hash=False, repr=False
    )

    @property
    def provider_id(self) -> str:
        """Return the routing provider id."""

        return parse_provider_type(self.provider_model_ref)

    @property
    def provider_model_id(self) -> str:
        """Return the provider-native model id."""

        return parse_model_name(self.provider_model_ref)


def derive_supports_tool_calls(
    supported_parameters: frozenset[str] | None,
) -> bool | None:
    """Return tool-call support as the gateway's parameter list states it.

    ``None`` when no list was published: a gateway that says nothing has not
    said "no". Only a published list can produce ``False``.
    """

    if supported_parameters is None:
        return None
    return bool(supported_parameters & TOOL_CALL_PARAMETERS)


#: How many models one slice of the catalogue walk builds before the walk
#: hands the event loop back. The walk measured 810 ms warm and 2 818 ms cold
#: on a 1 200-model catalogue -- 0.7-2.3 ms per model -- so sixteen models is
#: an 11-37 ms slice, comfortably under the 50 ms a slice exists to stay
#: under. A slice nobody can feel, a loop that is never held for the whole
#: ladder.
CATALOGUE_BUILD_YIELD_EVERY = 16


def build_catalogue_models(
    settings: Settings,
    runtime: RequestRuntimePort,
    provenance: CapabilityProvenanceLookup | None = None,
    *,
    harness_id: str | None = None,
    harness_tiers: HarnessTiers | None = None,
    model_overrides: ModelParameterOverrides | None = None,
) -> tuple[CatalogueModel, ...]:
    """Resolve every visible routable model into the neutral catalogue record.

    Mirrors ``build_models_list_response`` exactly -- same visibility filter,
    same configured-then-discovered enumeration, same normal/no-thinking
    projection -- minus the ten fixed Claude protocol aliases, which are
    protocol names rather than routable refs and carry no capabilities to
    publish.

    ``harness_id`` names the coding agent this document is being built for, so
    the five tier aliases at the head of the list reflect *that* agent's
    overrides. It is optional because ``/admin/api/catalogue-models`` and the
    tests build one neutral list for nobody in particular, which is exactly the
    global chain.

    ``model_overrides`` is the operator's override table, read once for the
    whole document; ``None`` reads ``~/.mcc/model_overrides.json``. Only its
    per-model ``context_length`` (7.87.0) reaches a catalogue record.

    This is the synchronous driver: it drains :func:`catalogue_build_steps`
    without yielding, which is what a caller with no event loop to protect
    needs -- and it returns exactly what every release before 8.86.12
    returned. The publication path drives the same generator with a yield per
    slice (``runtime.harness_catalogues``), so a large catalogue never holds
    the loop for the whole walk.
    """

    steps = catalogue_build_steps(
        settings,
        runtime,
        provenance,
        harness_id=harness_id,
        harness_tiers=harness_tiers,
        model_overrides=model_overrides,
    )
    while True:
        try:
            next(steps)
        except StopIteration as stop:
            return stop.value


def catalogue_build_steps(
    settings: Settings,
    runtime: RequestRuntimePort,
    provenance: CapabilityProvenanceLookup | None = None,
    *,
    harness_id: str | None = None,
    harness_tiers: HarnessTiers | None = None,
    model_overrides: ModelParameterOverrides | None = None,
) -> Generator[None, None, tuple[CatalogueModel, ...]]:
    """:func:`build_catalogue_models` as a generator that yields between slices.

    Every yield is one :data:`CATALOGUE_BUILD_YIELD_EVERY`-model slice of the
    ladder walk, and the generator's return value is exactly the tuple the
    synchronous driver returns because both run this one body. A caller with an
    event loop drives it with ``next()`` plus ``await asyncio.sleep(0)``; a
    caller without one drains it. The catalogue is identical either way.

    One snapshot of the cached infos. The discovered-models phase used to call
    ``cached_prefixed_model_infos()`` twice (once to index the configured
    refs' records, once to enumerate them). One call now feeds both, which is
    the same tuple in one uninterrupted call and a *consistent* one across a
    sliced walk -- a sweep that lands mid-walk can no longer make the two
    phases disagree about which models exist.
    """

    infos = runtime.cached_prefixed_model_infos()
    overrides = (
        current_model_overrides() if model_overrides is None else model_overrides
    )
    visibility = ModelVisibility.from_raw(
        settings.model_visibility_allow, settings.model_visibility_deny
    )
    # OpenRouter's live list (7.84.0), bound once for the whole document:
    # ``None`` when the rung is off or nothing is stored, which builds exactly
    # what every release before it built.
    live = runtime.openrouter_live_catalogue()
    # Discovered models only, and the same predicate ``/v1/models`` applies:
    # a model whose stated kind is not chat (an image, speech or video model)
    # is not offered as one. A configured ref is listed whatever its kind.
    type_lookup_fn = getattr(runtime, "models_dev_type_lookup", None)
    chat_listable = chat_listing_filter(
        settings,
        runtime.model_modalities_lookup(),
        harness_tiers,
        kind_words=runtime.model_kind_words_lookup(),
        live=live,
        # LiteLLM's map (7.85.0): two kind rungs, only while LiteLLM pricing is
        # on; ``None`` otherwise, the predicate before 7.85.0 exactly.
        litellm=runtime.litellm_model_catalogue(),
        models_dev_type=None if type_lookup_fn is None else type_lookup_fn(),
    )
    primary_ref = settings.model.strip()
    infos_by_ref: dict[str, ProviderModelInfo] = {}
    for info in infos:
        infos_by_ref.setdefault(info.model_id, info)

    models: list[CatalogueModel] = []
    seen: set[str] = set()
    built = 0

    for ref in configured_chat_model_refs(settings):
        if not visibility.is_visible(ref.model_ref):
            continue
        _append_variants(
            models,
            seen,
            ref.model_ref,
            primary_ref=primary_ref,
            runtime=runtime,
            info=infos_by_ref.get(ref.model_ref),
            provenance=provenance,
            live=live,
            overrides=overrides,
        )
        built += 1
        if built % CATALOGUE_BUILD_YIELD_EVERY == 0:
            yield None

    for info in infos:
        if not visibility.is_visible(info.model_id):
            continue
        if not chat_listable(info.model_id):
            continue
        _append_variants(
            models,
            seen,
            info.model_id,
            primary_ref=primary_ref,
            runtime=runtime,
            info=info,
            provenance=provenance,
            live=live,
            overrides=overrides,
        )
        built += 1
        if built % CATALOGUE_BUILD_YIELD_EVERY == 0:
            yield None

    aliases = _tier_alias_models(
        settings,
        harness_tiers if harness_tiers is not None else EMPTY_HARNESS_TIERS,
        harness_id,
        models,
        runtime=runtime,
        live=live,
        overrides=overrides,
    )
    if not aliases:
        return tuple(models)
    # Aliases first. Ordering is the only discoverability lever this layer has:
    # it puts the tiers at the top of OpenCode's and Qwen's pickers and gives
    # them priority 0-5 in Codex. And Best carries ``is_primary_route`` -- the
    # DEFAULT_TIER, not whichever tier happens to lead TIER_ORDER -- so
    # ``select_starting_index`` -- unchanged -- seeds Cline's session model and
    # Crush's ``models.large`` on ``mcc/best``, which means those two open on
    # the route rather than on a ref that is frozen into their config file.
    demoted = [
        replace(model, is_primary_route=False) if model.is_primary_route else model
        for model in models
    ]
    return (*aliases, *demoted)


def _tier_alias_models(
    settings: Settings,
    harness_tiers: HarnessTiers,
    harness_id: str | None,
    models: list[CatalogueModel],
    *,
    runtime: RequestRuntimePort,
    live: LiveCatalogue | None = None,
    overrides: ModelParameterOverrides,
) -> tuple[CatalogueModel, ...]:
    """Build the six tier records, each a copy of the model it points at.

    **The primary's metadata, verbatim.** Every capability field, every
    ``field_provenance`` entry and every ``None`` travels with it untouched; only
    ``gateway_id`` and ``display_name`` are replaced. That is what lets no
    serialiser know a tier exists, and it is why the alternative -- a MIN across
    the chain -- is rejected: a minimum over two providers' answers is a number
    no source ever stated, which is precisely the invented number this module's
    docstring forbids. It would also silently downgrade the common case, since a
    fallback is only ever reached on a failure, and it would flip whenever the
    operator reordered a rail.

    **Both wire spellings, from one record.** ``provider_model_ref`` is the
    alias itself (``mcc/best``) and ``gateway_id`` its gateway form
    (``anthropic/mcc/best``), because the fleet is genuinely split: Codex,
    Command Code, OpenCode, Kilo, Pi and Kimi write the bare ref, while Cline,
    Crush, Droid, Gemini CLI, Qwen and Aider write the gateway id -- and the
    router accepts both. Carrying the *primary's* ref here instead would collide
    with the primary's own entry in every bare-ref serialiser, which dedupes by
    that id, and the alias would silently vanish from six of the thirteen
    pickers. ``mcc/best`` still splits into two non-empty segments, so
    ``parse_model_name`` never sees a slashless id and Pi's bundled extension
    -- which requires at least two segments after the gateway prefix -- accepts
    ``anthropic/mcc/best`` unchanged.

    **A tier is a route, not a listing of its target.** Until 6.56.0 a tier
    whose primary was not itself in this document got no entry at all, on the
    argument that an alias pointing at something absent cannot be selected.
    That confused two different facts. ``mcc/vision`` names ``MODEL_VISION``,
    and the router resolves it server-side whatever the picker lists -- so on
    an install whose vision model is hidden by ``MODEL_VISIBILITY_DENY``, or is
    a model whose provider publishes no thinking variant, the alias vanished
    from all thirteen catalogues while ``constants.MODEL_TIER_NAMES`` and the
    dashboard both went on promising it. Measured on this machine: four tiers
    in every generated document, ``mcc/vision`` in none, with ``MODEL_VISION``
    set the whole time.

    The alias is therefore built from the *primary's* record wherever one can
    be had -- preferring the thinking variant, accepting the no-thinking one --
    and skipped only when the ladder gives no primary at all, which is the one
    case where there is genuinely nothing to point at.
    """

    if not settings.harness_tier_aliases:
        return ()
    if not models:
        # No routable model at all. The aliases are names for routes, but a
        # document consisting *only* of names for routes is a catalogue with
        # nothing in it -- and ``runtime/harness_catalogues`` refuses to
        # overwrite a good file with an empty projection precisely so a
        # transient provider outage cannot wipe thirteen configs. Synthesising
        # five entries here would defeat that guard by making the projection
        # look non-empty.
        return ()
    by_ref: dict[str, CatalogueModel] = {}
    for model in models:
        if not model.force_no_thinking:
            by_ref.setdefault(model.provider_model_ref, model)
    # The fallback layer: a provider that publishes no thinking variant leaves
    # only the ``(no thinking)`` record, and a tier pointing at such a model
    # would otherwise be dropped for a reason that has nothing to do with it.
    for model in models:
        by_ref.setdefault(model.provider_model_ref, model)
    aliases: list[CatalogueModel] = []
    for tier in TIER_ORDER:
        chain = resolve_tier_chain(settings, harness_tiers, harness_id, tier)
        primary_ref = chain.primary
        if primary_ref is None:
            continue
        record = by_ref.get(primary_ref)
        if record is None:
            # The target is not in this document -- hidden by the visibility
            # filter, or served by a provider whose model list has not been
            # warmed. Resolve it directly rather than dropping the tier: the
            # numbers are the ladder's own answer for that model, exactly as
            # they would be if it were listed.
            record = _variant(
                _resolve(
                    primary_ref,
                    provider_id=parse_provider_type(primary_ref),
                    model_id=parse_model_name(primary_ref),
                    runtime=runtime,
                    info=None,
                    provenance=None,
                    live=live,
                    overrides=overrides,
                ),
                gateway_id=gateway_model_id(primary_ref),
                display_name=primary_ref,
                force_no_thinking=False,
                is_primary_route=False,
            )
        aliases.append(
            replace(
                record,
                gateway_id=gateway_model_id(tier_ref(tier)),
                provider_model_ref=tier_ref(tier),
                display_name=f"{TIER_LABELS[tier]} ({primary_ref})",
                force_no_thinking=False,
                # DEFAULT_TIER, not TIER_ORDER[0]: the order the tiers are
                # listed in is a display fact, and reading the first of them as
                # "the default" meant that putting a new tier at the top of the
                # picker would silently re-point all thirteen generated
                # catalogues at a route nobody has configured.
                is_primary_route=tier is DEFAULT_TIER,
            )
        )
    return tuple(aliases)


def _append_variants(
    models: list[CatalogueModel],
    seen: set[str],
    provider_model_ref: str,
    *,
    primary_ref: str,
    runtime: RequestRuntimePort,
    info: ProviderModelInfo | None,
    provenance: CapabilityProvenanceLookup | None,
    live: LiveCatalogue | None = None,
    overrides: ModelParameterOverrides,
) -> None:
    provider_id = parse_provider_type(provider_model_ref)
    model_id = parse_model_name(provider_model_ref)
    supports_thinking = runtime.cached_model_supports_thinking(provider_id, model_id)

    resolved = _resolve(
        provider_model_ref,
        provider_id=provider_id,
        model_id=model_id,
        runtime=runtime,
        info=info,
        provenance=provenance,
        live=live,
        overrides=overrides,
    )

    if supports_thinking is not False:
        _append_unique(
            models,
            seen,
            _variant(
                resolved,
                gateway_id=gateway_model_id(provider_model_ref),
                display_name=provider_model_ref,
                force_no_thinking=False,
                is_primary_route=provider_model_ref == primary_ref,
            ),
        )
    _append_unique(
        models,
        seen,
        _variant(
            resolved,
            gateway_id=no_thinking_gateway_model_id(provider_model_ref),
            display_name=f"{provider_model_ref} (no thinking)",
            force_no_thinking=True,
            is_primary_route=provider_model_ref == primary_ref,
        ),
    )


def _append_unique(
    models: list[CatalogueModel], seen: set[str], model: CatalogueModel
) -> None:
    if model.gateway_id in seen:
        return
    seen.add(model.gateway_id)
    models.append(model)


def _variant(
    resolved: CatalogueModel,
    *,
    gateway_id: str,
    display_name: str,
    force_no_thinking: bool,
    is_primary_route: bool,
) -> CatalogueModel:
    return CatalogueModel(
        gateway_id=gateway_id,
        provider_model_ref=resolved.provider_model_ref,
        display_name=display_name,
        force_no_thinking=force_no_thinking,
        is_primary_route=is_primary_route,
        context_length=resolved.context_length,
        max_output_tokens=resolved.max_output_tokens,
        supports_vision=resolved.supports_vision,
        supports_tool_calls=resolved.supports_tool_calls,
        # The no-thinking variant exists precisely to run without reasoning,
        # so it carries no reasoning capability to advertise. That is a
        # statement about the variant, not an unknown about the model.
        reasoning=None if force_no_thinking else resolved.reasoning,
        input_price=resolved.input_price,
        output_price=resolved.output_price,
        cache_read_price=resolved.cache_read_price,
        cache_write_price=resolved.cache_write_price,
        supported_parameters=resolved.supported_parameters,
        default_parameters=resolved.default_parameters,
        field_provenance=resolved.field_provenance,
        additional_speed_tiers=resolved.additional_speed_tiers,
        service_tiers=resolved.service_tiers,
        default_service_tier=resolved.default_service_tier,
    )


def _first_stated[T](cached: T | None, resolved: T | None) -> T | None:
    """The routed deployment's own record first, the ladder only after it.

    Stated once here rather than at four call sites, and stated the same way
    ``api/model_admin._laddered`` states it for the Models page, because these
    are the two surfaces that must never answer the same question differently.
    ``False`` and ``0.0`` are stated answers and are kept; only ``None`` --
    nobody said -- defers.
    """

    return resolved if cached is None else cached


#: The catalogue record's numbers OpenRouter's live list may fill (7.84.0),
#: each only where every rung above it said nothing.
_LIVE_GAP_FIELDS = (
    "context_length",
    "max_output_tokens",
    "input_price",
    "output_price",
    "cache_read_price",
    "cache_write_price",
)


def _with_live(
    model: CatalogueModel,
    *,
    provider_id: str,
    model_id: str,
    runtime: RequestRuntimePort,
    info: ProviderModelInfo | None,
    tool_calls_tier: ResolutionTier | None,
    answer: LiveModel,
) -> CatalogueModel:
    """OpenRouter's live answer, placed per field class (7.84.0).

    Intrinsic fields (image input, tool calls, whether it reasons) take the
    live value above models.dev's tiers 5-10 and in a gap, never above the
    provider's own statement or a bucket's (:func:`live_wins_intrinsic`).
    Numbers (window, output limit, the four prices) take it only where every
    rung above stated nothing. The output limit here is the catalogue's own
    field: routing's clamp reads ``model_output_limit`` and never this record.
    """

    changes: dict[str, object] = {}
    for name in _LIVE_GAP_FIELDS:
        value = getattr(answer, name)
        if live_fills_gap(getattr(model, name), value):
            changes[name] = value
    if info is None or info.supports_vision is None:
        vision, vision_tier = runtime.model_vision_tiered(provider_id, model_id)
        if live_wins_intrinsic(vision, vision_tier, answer.supports_vision):
            changes["supports_vision"] = answer.supports_vision
    if live_wins_intrinsic(
        model.supports_tool_calls, tool_calls_tier, answer.supports_tool_calls
    ):
        changes["supports_tool_calls"] = answer.supports_tool_calls
    can_reason, reason_tier = runtime.model_can_reason_tiered(provider_id, model_id)
    if live_wins_intrinsic(can_reason, reason_tier, answer.can_reason):
        base = model.reasoning or ModelReasoningCapability()
        changes["reasoning"] = replace(base, can_reason=answer.can_reason)
    return replace(model, **changes) if changes else model


def _codex_service_tier_metadata(
    provider_id: str, info: ProviderModelInfo | None
) -> tuple[tuple[str, ...], tuple[tuple[tuple[str, Any], ...], ...], str | None]:
    """Extract vendor-published Codex service-tier metadata from ``published_row``."""
    if (
        provider_id not in {"chatgpt_oauth", "openai"}
        or info is None
        or not isinstance(info.published_row, str)
        or not info.published_row
    ):
        return (), (), None
    try:
        row = json.loads(info.published_row)
    except ValueError:
        return (), (), None
    if not isinstance(row, Mapping):
        return (), (), None
    raw_speed = row.get("additional_speed_tiers")
    additional_speed_tiers = (
        tuple(item for item in raw_speed if isinstance(item, str) and item)
        if isinstance(raw_speed, list)
        else ()
    )
    raw_tiers = row.get("service_tiers")
    service_tiers = (
        tuple(
            tuple((str(k), v) for k, v in item.items())
            for item in raw_tiers
            if isinstance(item, Mapping)
        )
        if isinstance(raw_tiers, list)
        else ()
    )
    raw_default = row.get("default_service_tier")
    default_service_tier = (
        raw_default.strip()
        if isinstance(raw_default, str) and raw_default.strip()
        else None
    )
    return additional_speed_tiers, service_tiers, default_service_tier


def _resolve(
    provider_model_ref: str,
    *,
    provider_id: str,
    model_id: str,
    runtime: RequestRuntimePort,
    info: ProviderModelInfo | None,
    provenance: CapabilityProvenanceLookup | None,
    live: LiveCatalogue | None = None,
    overrides: ModelParameterOverrides,
) -> CatalogueModel:
    reasoning: ModelReasoningCapability | None = runtime.model_reasoning_capability(
        provider_id, model_id
    )
    supported = info.supported_parameters if info is not None else None
    # Every field below walks the same ten rungs the output limit already
    # walked, through the same runtime port, so a catalogue and the Models
    # page cannot answer the same question differently. ``derive_supports_
    # tool_calls`` still speaks first and ``None`` still means "nobody said":
    # only a published statement, on any rung, can produce ``False``.
    tool_calls = derive_supports_tool_calls(supported)
    if tool_calls is None and info is not None and info.declared is not None:
        # No parameter list, but the row's own capability words or flag said
        # (7.83.0) -- the provider rung, before models.dev, as on the page.
        tool_calls = info.declared.tool_calls
    # The rung the tool answer came from, for OpenRouter's live list (7.84.0):
    # ``None`` for the provider's own statement, which it never replaces.
    tool_calls_tier: ResolutionTier | None = None
    if tool_calls is None:
        tool_calls, tool_calls_tier = runtime.model_tool_call_tiered(
            provider_id, model_id
        )
    prices = runtime.model_prices_tiered(provider_id, model_id)
    additional_speed_tiers, service_tiers, default_service_tier = (
        _codex_service_tier_metadata(provider_id, info)
    )
    resolved = CatalogueModel(
        gateway_id=gateway_model_id(provider_model_ref),
        provider_model_ref=provider_model_ref,
        display_name=provider_model_ref,
        context_length=_first_stated(
            None if info is None else info.context_length,
            runtime.model_context_length_tiered(provider_id, model_id)[0],
        ),
        max_output_tokens=runtime.model_output_limit(provider_id, model_id),
        supports_vision=_first_stated(
            None if info is None else info.supports_vision,
            runtime.model_vision_tiered(provider_id, model_id)[0],
        ),
        supports_tool_calls=tool_calls,
        reasoning=reasoning,
        input_price=_first_stated(
            None if info is None else info.input_price, prices["input_price"][0]
        ),
        output_price=_first_stated(
            None if info is None else info.output_price, prices["output_price"][0]
        ),
        # No provider row carries a cache rate, so these two have no first
        # answer to prefer.
        cache_read_price=prices["cache_read_price"][0],
        cache_write_price=prices["cache_write_price"][0],
        supported_parameters=supported,
        default_parameters=info.default_parameters if info is not None else None,
        field_provenance=(
            {} if provenance is None else dict(provenance(provider_id, model_id, info))
        ),
        additional_speed_tiers=additional_speed_tiers,
        service_tiers=service_tiers,
        default_service_tier=default_service_tier,
    )
    answer = None if live is None else live(provider_id, model_id)
    if answer is not None and answer.feeds_ladder:
        resolved = _with_live(
            resolved,
            provider_id=provider_id,
            model_id=model_id,
            runtime=runtime,
            info=info,
            tool_calls_tier=tool_calls_tier,
            answer=answer,
        )
    return _with_operator_context_length(
        resolved, overrides, model_ref_for(provider_id, model_id)
    )


def _with_operator_context_length(
    model: CatalogueModel, overrides: ModelParameterOverrides, model_ref: str
) -> CatalogueModel:
    """The operator's context window, placed above every rung (7.87.0).

    Last, after OpenRouter's live list, so a forced unknown (``null``) is
    never refilled by a rung below it. The record the ladder built is not
    otherwise touched, and with nothing stated it is returned as it came.
    Its provenance is replaced only where provenance was asked for.
    """

    stated = overrides.context_length(model_ref)
    if stated is None:
        return model
    provenance = model.field_provenance
    if CONTEXT_LENGTH_OVERRIDE in provenance:
        provenance = {**provenance, CONTEXT_LENGTH_OVERRIDE: OPERATOR_PROVENANCE}
    return replace(model, context_length=stated.value, field_provenance=provenance)
