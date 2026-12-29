"""Model routing for Claude-compatible requests."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import overload

from loguru import logger

from my_claude_code.application.errors import UnknownProviderError
from my_claude_code.config.harness_tiers import HarnessTiers, current_harness_tiers
from my_claude_code.config.model_overrides import (
    MAX_OUTPUT_TOKENS_OVERRIDE,
    REASONING_PREFERENCE_OVERRIDE,
    ModelParameterOverrides,
    model_ref_for,
    normalize_override_key,
)
from my_claude_code.config.model_refs import (
    parse_model_name,
    parse_model_ref_chain,
    parse_model_ref_list,
    parse_provider_type,
)
from my_claude_code.config.provider_registry import get_provider_registry
from my_claude_code.config.reasoning import ReasoningPreference
from my_claude_code.config.settings import Settings
from my_claude_code.core.anthropic import (
    MessagesRequest,
    TokenCountRequest,
    request_carries_image,
)
from my_claude_code.core.anthropic.image_downscale import (
    ImageResize,
    downscale_request_images,
)
from my_claude_code.core.anthropic.image_tokens import ImageTokenFamily
from my_claude_code.core.anthropic.tool_result_media import (
    MediaDelivery,
    collect_tool_names,
    media_delivery,
    replace_request_media,
)
from my_claude_code.core.gateway_model_ids import decode_gateway_model_id
from my_claude_code.core.reasoning import (
    ReasoningAdaptation,
    ReasoningAdaptationKind,
    ReasoningControl,
    ReasoningDialect,
    ReasoningPolicy,
    ReasoningPolicyOrigin,
    combine_reasoning_adaptations,
)
from my_claude_code.core.tier_refs import (
    TIER_REASONING_SETTINGS,
    ModelTier,
    parse_tier_ref,
)

from .model_metadata import ModelReasoningCapability
from .output_tokens import (
    UNKNOWN_OUTPUT_TOKEN_LIMITS,
    OutputTokenLimits,
    resolve_max_output_tokens,
)
from .reasoning import reasoning_policy_origin, resolve_reasoning_policy
from .reasoning_budget import reconcile_reasoning_budget
from .reasoning_gating import adapt_reasoning_policy
from .tier_chains import TierChain, resolve_tier_chain

_ROUTE_SETTINGS = (
    # ``mythos`` and not ``cyber``: the alias is ``mcc/cyber``, but this table
    # is a SUBSTRING match over the requested model name, and a keyword
    # ``cyber`` would drag every model id containing those five letters onto
    # this rail. ``mcc/cyber`` never comes through here -- it is parsed by
    # ``parse_tier_ref``, which matches the tier segment exactly.
    ("mythos", "model_mythos", "reasoning_mythos", "model_mythos_fallbacks"),
    ("fable", "model_fable", "reasoning_fable", "model_fable_fallbacks"),
    ("opus", "model_opus", "reasoning_opus", "model_opus_fallbacks"),
    ("haiku", "model_haiku", "reasoning_haiku", "model_haiku_fallbacks"),
    ("sonnet", "model_sonnet", "reasoning_sonnet", "model_sonnet_fallbacks"),
)

# Which pause list covers a route, and the env var to name when every model on
# it is switched off. Pause is per route by definition -- the same ref paused
# on Opus keeps serving Sonnet -- so the plan carries the answer for the route
# it was built from rather than the executor guessing from a model ref.
_PAUSE_SETTINGS: dict[str, tuple[str, str]] = {
    "mythos": ("model_mythos_paused", "MODEL_MYTHOS_PAUSED"),
    "fable": ("model_fable_paused", "MODEL_FABLE_PAUSED"),
    "opus": ("model_opus_paused", "MODEL_OPUS_PAUSED"),
    "haiku": ("model_haiku_paused", "MODEL_HAIKU_PAUSED"),
    "sonnet": ("model_sonnet_paused", "MODEL_SONNET_PAUSED"),
}
_DEFAULT_PAUSE_SETTING = ("model_paused", "MODEL_PAUSED")
_VISION_PAUSE_SETTING = ("model_vision_paused", "MODEL_VISION_PAUSED")

# Which level of ``~/.mcc/model_overrides.json`` stated a preference, in the
# words the Models page already uses for its two editor scopes. Recorded on
# the routed request for the request log alone; no encoder reads either one.
MODEL_PREFERENCE_SCOPE = "model"
PROVIDER_PREFERENCE_SCOPE = "provider"


@dataclass(frozen=True, slots=True)
class ResolvedModel:
    original_model: str
    provider_id: str
    provider_model: str
    provider_model_ref: str
    reasoning_preference: ReasoningPreference


@dataclass(frozen=True, slots=True)
class RoutedMessagesRequest:
    """One request bound to one resolved model, with both reasoning policies.

    ``reasoning`` is the *applied* policy -- what is actually sent to the
    provider, after per-model capability gating. Every downstream consumer
    reads it for exactly that, and that meaning must not be flipped again.
    ``requested_reasoning`` is the same policy *before* gating: what the client
    and the tier configuration asked for. The two are equal whenever the model
    could accept the request unchanged, and differ exactly when the model's
    published capability forced a clamp, a substitution, or a suppression.

    ``output_limits`` carries everything known about how many tokens this model
    can emit, resolved here because the lookups live in this layer and
    ``core/anthropic/conversion.py`` -- where the body is built -- cannot reach
    settings or the model catalogue. It is only the *inputs* to the decision:
    the budget itself needs the prompt's token count, which is not known until
    execution, so :func:`apply_output_token_budget` finishes the job there.

    ``reasoning_dialect`` is the HOST fact gating already looks up and then
    throws away: which reasoning fields this gateway parses for this model. It
    is kept because two later decisions need it and neither can re-derive it --
    whether ``ADAPTIVE`` is spellable here at all (and therefore whether this
    attempt is really a thinking attempt, see :func:`_will_reason`), and, for
    the request log, which channel the rung left through. Carried as the
    dialect rather than as a boolean because the next consumer wants the
    channel's name, not just its existence.

    ``output_widened_from`` is the client's own ``max_tokens``, recorded only
    when the reasoning widening actually raised the number that will be sent.
    ``None`` means "the client's ask is the wire value's origin", which is the
    common case and needs no row in the request log.

    ``preference_sources`` names which level of the override file decided a
    per-model preference for this attempt -- pairs such as
    ``("reasoning_preference", "model")``. It exists for the request log and
    for nothing else: no encoder reads it, and empty is the normal state,
    because an operator who set no preference decided nothing. Recorded for
    the same stated reason ``output_widened_from`` is: it is a fact about the
    decision rather than about the body that left, and without it a wire value
    that came from the Models page is indistinguishable from one the client
    asked for.

    ``image_token_family`` is how the destination host bills a picture, read
    from its provider descriptor. It is carried rather than re-derived for the
    same reason ``reasoning_dialect`` is: two later consumers need it -- the
    downscaler above and the request log's stored estimate -- and neither is in
    a position to look up a provider descriptor. ``image_resizes`` is what the
    downscaler actually did, empty when it did nothing, which is the difference
    between "resizing is off" and "the picture was already small enough".

    ``image_delivery`` says how the pictures in this request travelled, and is
    resolved here for the same stated reason ``output_limits`` is: the model's
    published vision capability lives in this layer's lookup, and
    ``core/anthropic/conversion.py`` -- where the body is built -- cannot reach
    the model catalogue. Because the decision is made per attempt on a deep
    copy, a chain that falls back from a blind model to a sighted one re-derives
    it correctly for each rung, which one up-front mutation could not.
    """

    request: MessagesRequest
    resolved: ResolvedModel
    reasoning: ReasoningPolicy
    requested_reasoning: ReasoningPolicy
    reasoning_adaptation: ReasoningAdaptation
    output_limits: OutputTokenLimits = UNKNOWN_OUTPUT_TOKEN_LIMITS
    reasoning_dialect: ReasoningDialect | None = None
    output_widened_from: int | None = None
    preference_sources: tuple[tuple[str, str], ...] = ()
    image_delivery: MediaDelivery = MediaDelivery.NONE
    image_token_family: str = ImageTokenFamily.UNKNOWN.value
    image_resizes: tuple[ImageResize, ...] = ()


@dataclass(frozen=True, slots=True)
class RoutedTokenCountRequest:
    request: TokenCountRequest
    resolved: ResolvedModel


class RouteDiversion(StrEnum):
    """Why a plan does not start where the route's own model points.

    ``VISION_UNAVAILABLE`` is the exception: nothing moved, because there was
    nowhere to move to. It is recorded anyway -- an image sent to a route with
    no sighted model on it is the one case the operator most needs to see, and
    without a marker it is indistinguishable from an ordinary request.

    ``VISION_DESCRIBED`` is a second exception, and a different one: nothing
    moved because nothing had to. A sighted model was asked what the picture
    shows, its words took the picture's place, and the route's own model
    answered. It is a third thing that happened, not a re-labelling of the
    other two.
    """

    VISION = "vision"
    VISION_UNAVAILABLE = "vision_unavailable"
    VISION_DESCRIBED = "vision_described"


class LazyRouteChain(Sequence["RoutedMessagesRequest"]):
    """The routes for one chain, each built the first time it is asked for.

    Routing a rung is not free: it deep-copies the request, re-derives the
    image delivery for that host, runs a PIL pass to shrink oversized pictures
    to that host's billing family, and walks the models.dev ladder to decide
    what reasoning may be sent. Until 6.62.0 every rung of the chain was routed
    before the first attempt was made, so a three-rung chain carrying an image
    paid three PIL passes and three ladder walks to answer a request that rung
    one almost always answers.

    The deep copy itself is 0.27 ms on an 80 KB tool-heavy request and is
    deliberately kept: each attempt must own its own request, or a mutation
    made for one host would follow the request to the next.

    What is *not* lazy is the resolved chain. Which models are on the route,
    in what order, is known without routing any of them, and it is what the
    health registry, the pause list and the attempt ledger read -- so those
    ask :attr:`resolved_models` and force nothing.
    """

    __slots__ = ("_built", "_chain", "_route_for")

    def __init__(
        self,
        chain: tuple[ResolvedModel, ...],
        route_for: Callable[[ResolvedModel], RoutedMessagesRequest],
    ) -> None:
        if not chain:
            raise ValueError("A routed messages plan needs at least one attempt.")
        self._chain = chain
        self._route_for = route_for
        self._built: list[RoutedMessagesRequest | None] = [None] * len(chain)

    @property
    def resolved_models(self) -> tuple[ResolvedModel, ...]:
        """The chain this routes, without routing any of it."""
        return self._chain

    def __len__(self) -> int:
        return len(self._chain)

    @overload
    def __getitem__(self, index: int) -> RoutedMessagesRequest: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[RoutedMessagesRequest]: ...

    def __getitem__(
        self, index: int | slice
    ) -> RoutedMessagesRequest | Sequence[RoutedMessagesRequest]:
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self._chain))))
        position = index if index >= 0 else index + len(self._chain)
        if not 0 <= position < len(self._chain):
            raise IndexError(index)
        built = self._built[position]
        if built is None:
            built = self._route_for(self._chain[position])
            self._built[position] = built
        return built

    def __iter__(self) -> Iterator[RoutedMessagesRequest]:
        for position in range(len(self._chain)):
            yield self[position]


def chain_resolved_models(
    attempts: Sequence[RoutedMessagesRequest],
) -> tuple[ResolvedModel, ...]:
    """The resolved model behind each attempt, forcing nothing that is lazy."""

    if isinstance(attempts, LazyRouteChain):
        return attempts.resolved_models
    return tuple(attempt.resolved for attempt in attempts)


@dataclass(frozen=True, slots=True)
class RoutedMessagesPlan:
    """One request and the ordered alternates to try if it cannot be served.

    ``attempts[0]`` is what the route resolves to today; everything after it is
    a configured fallback. A plan with a single attempt behaves exactly like the
    unchained routing it replaces.

    ``diverted_from`` and ``diversion`` record a policy that replaced the head
    of the chain -- today only the vision adapter. Without them a diverted
    request is indistinguishable in the log from a route that simply points at
    that model, so nobody can tell the adapter is doing anything.

    ``probe_candidates`` maps a provider id to one model the operator has
    already configured on it. It is the executor's answer to "is this 429
    about the model or about the key?" when the chain holds no second model
    on the rate-limited provider: one 16-token question to a model already
    paid for settles it. Resolved here, where routes live, so the executor
    needs no router of its own -- and a provider with no configured route
    simply gets no entry, which is how "skip the probe" is expressed.
    """

    attempts: Sequence[RoutedMessagesRequest]
    diverted_from: str | None = None
    diversion: RouteDiversion | None = None
    probe_candidates: Mapping[str, ResolvedModel] = field(default_factory=dict)
    #: Refs on this plan the operator has paused on THIS route. They stay in
    #: ``attempts`` on purpose: the executor never runs them, and the request
    #: log still gets a row saying the model was skipped because it is paused.
    #: Removing them here instead would make a paused model vanish from the
    #: log entirely, which is the one thing the feature must not do.
    paused_refs: frozenset[str] = frozenset()
    #: The env var that holds ``paused_refs``, so an all-paused route can name
    #: the setting the reader has to change.
    paused_env_var: str = "MODEL_PAUSED"
    #: Set when the client named one of the five tier aliases. ``None`` for
    #: every Claude alias, every raw ref and every gateway id, which is what
    #: keeps a tier row in the request log distinguishable from all of them.
    tier_route: TierChain | None = None

    def __post_init__(self) -> None:
        if not self.attempts:
            raise ValueError("A routed messages plan needs at least one attempt.")

    @property
    def primary(self) -> RoutedMessagesRequest:
        return self.attempts[0]

    @property
    def has_fallbacks(self) -> bool:
        return len(self.attempts) > 1

    def resolved_models(self) -> tuple[ResolvedModel, ...]:
        """The chain, without routing any rung that has not been reached."""
        return chain_resolved_models(self.attempts)

    def model_refs(self) -> tuple[str, ...]:
        return tuple(resolved.provider_model_ref for resolved in self.resolved_models())


VisionCapabilityLookup = Callable[[str, str], bool | None]
# What one resolved model is known to accept for reasoning, and how many output
# tokens it can produce. Both are injected rather than looked up here so the
# application layer stays free of disk IO and provider imports, exactly as
# ``vision_lookup`` already is. Both default to absent, and an absent lookup
# means every model is unknown -- which by design changes nothing at all.
ReasoningCapabilityLookup = Callable[[str, str], ModelReasoningCapability | None]
ReasoningDialectLookup = Callable[[str, str], ReasoningDialect | None]
OutputLimitLookup = Callable[[str, str], int | None]
ContextLengthLookup = Callable[[str, str], int | None]


def apply_output_token_budget(
    routed: RoutedMessagesRequest, input_tokens: int
) -> RoutedMessagesRequest:
    """Bind one routed request's ``max_tokens`` to what its model can emit.

    Called once the prompt has been counted, because the context-headroom half
    of the decision needs that count. The resolved value is written onto the
    routed request itself, which is how it reaches
    ``build_base_request_body`` -- and every other provider dialect -- without
    ``core`` having to look anything up.

    An attempt that is going to think starts from the model's own published
    limit rather than from the client's ask, because the thinking and the
    answer are spent from this one number (WORKING-NOTES 54). The clamps are
    unchanged and still run in the same order afterwards, so the ceiling and
    the context headroom have the last word either way.

    ``limits.limit`` may be the operator's own per-model cap rather than the
    model's published limit (see ``ModelRouter._effective_output_limit``).
    That is deliberate and is the whole reason the cap is entered as a limit
    instead of as a requested value: the widening above raises the ask *to*
    ``limits.limit``, so a cap entered here bounds the widening by arithmetic
    rather than by a second rule that could be forgotten.
    """

    requested = routed.request.max_tokens
    resolved = resolve_max_output_tokens(
        requested,
        limits=routed.output_limits,
        input_tokens=input_tokens,
        model_ref=routed.resolved.provider_model_ref,
        for_reasoning=_will_reason(routed),
    )
    if resolved == requested:
        return routed
    return replace(
        routed,
        request=routed.request.model_copy(update={"max_tokens": resolved}),
        # Derived from the FINAL value, after the ceiling and the headroom have
        # had their say: a widening one of them immediately took back is not a
        # widening anybody should be told about. A ``requested is None`` case is
        # not a widening either -- the model's full limit for a client that
        # named nothing is what this function already did before any of this.
        output_widened_from=(
            requested
            if requested is not None and resolved is not None and resolved > requested
            else None
        ),
    )


def _will_reason(routed: RoutedMessagesRequest) -> bool:
    """Whether this attempt is going to ask the provider to think.

    ``requests_reasoning`` (core/reasoning.py) answers ``False`` for ADAPTIVE
    on purpose -- it names no effort and no budget, so a generic encoder sends
    nothing, and widening an allowance for an instruction that never leaves
    would be inventing a limit in the other direction. On the one host that
    *does* have an adaptive channel (``ReasoningDialect.adaptive``), ADAPTIVE
    really is a thinking request, so the dialect is consulted rather than the
    policy alone.
    """

    policy = routed.reasoning
    if policy.requests_reasoning:
        return True
    return (
        policy.control is ReasoningControl.ADAPTIVE
        and routed.reasoning_dialect is not None
        and routed.reasoning_dialect.adaptive
    )


def apply_reasoning_budget(routed: RoutedMessagesRequest) -> RoutedMessagesRequest:
    """Fit this request's thinking budget inside the answer it has to leave.

    Runs *after* :func:`apply_output_token_budget`, on purpose and in that
    order: the reasoning budget has to be reconciled against the very number
    that becomes ``max_tokens``, and that number is not final until the output
    budget has been resolved against the prompt's token count. Reconciling at
    gating time instead would use the client's raw ask, which the output budget
    may then lower -- or, since 6.8.0, raise.

    Nothing here knows about that raise and nothing here needs to. The rung's
    ratio is priced against ``routed.request.max_tokens``, so a widened
    allowance grows the thinking budget and the answer reserve
    (``min(answer_floor_max, output // 2)``) together, by arithmetic rather
    than by a second rule. On an effort-only host the rung itself is untouched
    and only the answer stops starving, which is the whole point.
    """

    limits = routed.output_limits
    effective_output = routed.request.max_tokens
    if effective_output is None:
        effective_output = limits.limit
    reasoning, adaptation = reconcile_reasoning_budget(
        routed.reasoning,
        effective_output=effective_output,
        floor_max=limits.answer_floor_max,
        model_ref=routed.resolved.provider_model_ref,
    )
    if reasoning == routed.reasoning:
        return routed
    return replace(
        routed,
        reasoning=reasoning,
        reasoning_adaptation=combine_reasoning_adaptations(
            routed.reasoning_adaptation, adaptation
        ),
    )


class ModelRouter:
    """Resolve incoming Claude model names to configured provider/model pairs."""

    def __init__(
        self,
        settings: Settings,
        *,
        vision_lookup: VisionCapabilityLookup | None = None,
        reasoning_capability_lookup: ReasoningCapabilityLookup | None = None,
        reasoning_dialect_lookup: ReasoningDialectLookup | None = None,
        output_limit_lookup: OutputLimitLookup | None = None,
        context_length_lookup: ContextLengthLookup | None = None,
        harness_tiers: Callable[[], HarnessTiers] | None = None,
        model_preferences: Callable[[], ModelParameterOverrides] | None = None,
    ):
        self._settings = settings
        # A callable, not a table: the router is built once per settings
        # generation and lives for thousands of requests, while
        # ``~/.mcc/harness_tiers.json`` is rewritten by the dashboard between
        # any two of them. ``current_harness_tiers`` re-reads only when the
        # file's own mtime changed, so this costs a stat per tier request and a
        # dashboard edit lands without a restart.
        self._harness_tiers = harness_tiers or current_harness_tiers
        # A callable for exactly the reason above, and left ``None`` by
        # default for a second one: a bare ``ModelRouter(settings)`` -- what
        # every test and every non-HTTP caller builds -- must keep deciding
        # precisely what it decided before this feature existed. ``None``
        # means "no preferences", which is the same "an absent lookup adds no
        # restriction" rule the vision, reasoning and output lookups already
        # follow. The HTTP handlers pass ``current_model_overrides``, which
        # re-reads only when the file's own mtime changed, so a save on the
        # Models page lands on the next request with no provider rebuild.
        self._model_preferences = model_preferences
        # Words the operator wrote that are not in the vocabulary. Remembered
        # so a typo is reported once rather than on every request it touches.
        self._reported_bad_preferences: set[str] = set()
        self._vision_lookup = vision_lookup
        self._reasoning_capability_lookup = reasoning_capability_lookup
        self._reasoning_dialect_lookup = reasoning_dialect_lookup
        self._output_limit_lookup = output_limit_lookup
        self._context_length_lookup = context_length_lookup
        # Resolved once per router: the routes it reads are fixed for the
        # life of one settings generation, and a request should not re-walk
        # five chains to answer a question it may never ask.
        self._probe_candidate_cache: dict[str, ResolvedModel] | None = None

    def resolve(
        self, claude_model_name: str, *, harness: str | None = None
    ) -> ResolvedModel:
        # Before ``_direct_provider_model``, deliberately. ``mcc/best`` already
        # "worked" before this feature -- by accident: ``mcc`` is not a
        # supported provider id, so the direct branch declined it,
        # ``_matched_route`` matched nothing, and ``_resolve_model_ref`` fell
        # through to ``settings.model`` with no fallbacks, no pause and no trace
        # in the log. Intercepting here replaces that silent behaviour rather
        # than layering another rule on top of it.
        tier = parse_tier_ref(claude_model_name)
        if tier is not None:
            return self._resolve_tier_chain(claude_model_name, tier, harness)[0][0]
        (
            direct_provider_id,
            direct_provider_model,
            force_reasoning_off,
        ) = self._direct_provider_model(claude_model_name)
        if direct_provider_id is not None and direct_provider_model is not None:
            reasoning_preference = (
                ReasoningPreference.OFF
                if force_reasoning_off
                else self._settings.reasoning_policy
            )
            logger.debug(
                "MODEL DIRECT: '{}' -> provider='{}' model='{}' reasoning={}",
                claude_model_name,
                direct_provider_id,
                direct_provider_model,
                reasoning_preference.value,
            )
            return ResolvedModel(
                original_model=claude_model_name,
                provider_id=direct_provider_id,
                provider_model=direct_provider_model,
                provider_model_ref=claude_model_name,
                reasoning_preference=reasoning_preference,
            )

        provider_model_ref = self._resolve_model_ref(claude_model_name)
        reasoning_preference = self._resolve_reasoning_preference(claude_model_name)
        provider_id = parse_provider_type(provider_model_ref)
        self._validate_provider_id(provider_id)
        provider_model = parse_model_name(provider_model_ref)
        if provider_model != claude_model_name:
            logger.debug(
                "MODEL MAPPING: '{}' -> '{}'", claude_model_name, provider_model
            )
        return ResolvedModel(
            original_model=claude_model_name,
            provider_id=provider_id,
            provider_model=provider_model,
            provider_model_ref=provider_model_ref,
            reasoning_preference=reasoning_preference,
        )

    @staticmethod
    def _validate_provider_id(provider_id: str) -> None:
        descriptors = get_provider_registry().all_descriptors()
        if provider_id not in descriptors:
            raise UnknownProviderError.for_provider(provider_id, descriptors)

    def _direct_provider_model(
        self, model_name: str
    ) -> tuple[str | None, str | None, bool]:
        supported_ids = get_provider_registry().supported_ids()
        decoded = decode_gateway_model_id(model_name)
        if decoded is not None:
            if decoded.provider_id not in supported_ids:
                return None, None, False
            return (
                decoded.provider_id,
                decoded.provider_model,
                decoded.force_reasoning_off,
            )

        provider_id, separator, provider_model = model_name.partition("/")
        if not separator:
            return None, None, False
        if provider_id not in supported_ids:
            return None, None, False
        if not provider_model:
            return None, None, False
        return provider_id, provider_model, False

    def resolve_chain(
        self, claude_model_name: str, *, harness: str | None = None
    ) -> tuple[ResolvedModel, ...]:
        """Resolve a Claude model name to its ordered primary/fallback chain.

        A client that names a provider and model directly gets exactly what it
        asked for: overriding an explicit choice with a configured fallback
        would silently answer a different question than the one asked.

        A ref listed more than once -- the primary again as a fallback, or a
        fallback twice -- is one entry per listing, in the listed positions
        (7.82.0): each is judged when it is reached, exactly like any other.
        """

        tier = parse_tier_ref(claude_model_name)
        if tier is not None:
            return self._resolve_tier_chain(claude_model_name, tier, harness)[0]

        primary = self.resolve(claude_model_name)
        direct_provider_id, _model, _off = self._direct_provider_model(
            claude_model_name
        )
        if direct_provider_id is not None:
            return (primary,)

        reasoning_preference = self._resolve_reasoning_preference(claude_model_name)
        resolved = [primary]
        for model_ref in self._fallback_model_refs(claude_model_name):
            provider_id = parse_provider_type(model_ref)
            try:
                self._validate_provider_id(provider_id)
            except UnknownProviderError:
                # A chain is a resilience feature: one unusable entry must not
                # take down a route whose primary is perfectly healthy.
                logger.warning(
                    "MODEL FALLBACK SKIPPED: '{}' names unknown provider '{}'",
                    model_ref,
                    provider_id,
                )
                continue
            resolved.append(
                ResolvedModel(
                    original_model=claude_model_name,
                    provider_id=provider_id,
                    provider_model=parse_model_name(model_ref),
                    provider_model_ref=model_ref,
                    reasoning_preference=reasoning_preference,
                )
            )
        return tuple(resolved)

    # ------------------------------------------------------------- tiers --

    def _tier_chain(self, tier: ModelTier, harness: str | None) -> TierChain:
        """Resolve one tier for one coding agent. The rule lives in
        ``application/tier_chains`` because the catalogue builder applies the
        same one when it writes each agent's picker entry, and a picker that
        promised a different model than the router serves would be worse than
        having no tiers at all.
        """

        return resolve_tier_chain(self._settings, self._harness_tiers(), harness, tier)

    def _resolve_tier_chain(
        self, claude_model_name: str, tier: ModelTier, harness: str | None
    ) -> tuple[tuple[ResolvedModel, ...], TierChain]:
        """Build a tier's chain, skipping entries that name unknown providers.

        ``original_model`` stays the alias the client sent, so the request log's
        ``requested_model`` reads ``mcc/best`` and the row can be found by the
        name the operator configured in the agent -- not by whatever it happened
        to resolve to on the day.
        """

        route = self._tier_chain(tier, harness)
        preference = self._tier_reasoning_preference(tier)
        resolved: list[ResolvedModel] = []
        # A repeated ref is one entry per listing (7.82.0).
        for model_ref in route.refs:
            if not model_ref:
                continue
            provider_id = parse_provider_type(model_ref)
            try:
                self._validate_provider_id(provider_id)
            except UnknownProviderError:
                # One bad override entry must not take a whole agent's tier
                # down, exactly as one bad fallback does not take down a chain.
                logger.warning(
                    "TIER ENTRY SKIPPED: '{}' on {} names unknown provider '{}'",
                    model_ref,
                    claude_model_name,
                    provider_id,
                )
                continue
            resolved.append(
                ResolvedModel(
                    original_model=claude_model_name,
                    provider_id=provider_id,
                    provider_model=parse_model_name(model_ref),
                    provider_model_ref=model_ref,
                    reasoning_preference=preference,
                )
            )
        if not resolved:
            # Every entry was unusable. Fall back to the one ref this install is
            # guaranteed to have: an alias that raises is worse than an alias
            # that answers with the route MCC itself starts on.
            fallback_ref = self._settings.model.strip()
            provider_id = parse_provider_type(fallback_ref)
            self._validate_provider_id(provider_id)
            resolved.append(
                ResolvedModel(
                    original_model=claude_model_name,
                    provider_id=provider_id,
                    provider_model=parse_model_name(fallback_ref),
                    provider_model_ref=fallback_ref,
                    reasoning_preference=preference,
                )
            )
            route = replace(route, refs=(fallback_ref,))
        logger.debug(
            "MODEL TIER: '{}' harness={} source={} -> {}",
            claude_model_name,
            route.harness or "unknown",
            route.source,
            " -> ".join(entry.provider_model_ref for entry in resolved),
        )
        return tuple(resolved), route

    def _tier_reasoning_preference(self, tier: ModelTier) -> ReasoningPreference:
        """Return the reasoning preference the tier's underlying route carries.

        Best and Vision have none: ``settings`` defines exactly four
        ``REASONING_*`` route overrides, so both fall through to the global
        policy. Per-harness reasoning overrides are deliberately out of scope --
        the file models a chain, not a reasoning pipeline.
        """

        attribute = TIER_REASONING_SETTINGS.get(tier)
        if attribute is not None:
            preference = getattr(self._settings, attribute)
            if preference is not ReasoningPreference.INHERIT:
                return preference
        return self._settings.reasoning_policy

    def _fallback_model_refs(self, claude_model_name: str) -> tuple[str, ...]:
        """Return the fallback chain that sits next to this route's primary."""

        route = self._matched_route(claude_model_name)
        if route is not None and isinstance(getattr(self._settings, route[1]), str):
            return parse_model_ref_chain(getattr(self._settings, route[3]))
        return parse_model_ref_chain(self._settings.model_fallbacks)

    def _resolve_model_ref(self, claude_model_name: str) -> str:
        """Resolve a Claude model name to the configured provider/model ref."""

        route = self._matched_route(claude_model_name)
        if route is not None:
            model = getattr(self._settings, route[1])
            if isinstance(model, str):
                return model
        return self._settings.model

    def _resolve_reasoning_preference(
        self, claude_model_name: str
    ) -> ReasoningPreference:
        """Resolve a route override without inspecting the provider model."""

        route = self._matched_route(claude_model_name)
        if route is not None:
            preference = getattr(self._settings, route[2])
            if preference is not ReasoningPreference.INHERIT:
                return preference
        return self._settings.reasoning_policy

    @staticmethod
    def _matched_route(model_name: str) -> tuple[str, str, str, str] | None:
        normalized = model_name.lower()
        return next(
            (route for route in _ROUTE_SETTINGS if route[0] in normalized),
            None,
        )

    def resolve_messages_request(
        self, request: MessagesRequest, *, harness: str | None = None
    ) -> RoutedMessagesRequest:
        """Return an internal routed request context."""
        return self._route_for(request, self.resolve(request.model, harness=harness))

    def resolve_messages_plan(
        self, request: MessagesRequest, *, harness: str | None = None
    ) -> RoutedMessagesPlan:
        """Return the primary routed request plus its configured fallbacks.

        ``harness`` is the coding agent behind this request, as
        ``core/client_fingerprint.harness_from_headers`` attributed it. It is
        read for exactly one thing -- which chain a tier alias resolves through
        -- and is ignored for every other model name, so a misattributed agent
        can never move a Claude alias or a raw ref.
        """
        tier = parse_tier_ref(request.model)
        if tier is not None:
            route_chain, tier_route = self._resolve_tier_chain(
                request.model, tier, harness
            )
        else:
            route_chain, tier_route = self.resolve_chain(request.model), None
        chain, vision_unavailable = self._apply_vision_policy(request, route_chain)
        diverted = chain[0].provider_model_ref != route_chain[0].provider_model_ref
        if diverted:
            diversion = RouteDiversion.VISION
        elif vision_unavailable:
            diversion = RouteDiversion.VISION_UNAVAILABLE
        else:
            diversion = None
        if tier_route is not None:
            paused_refs, paused_env_var = self._tier_paused_for(
                tier_route, chain, route_chain
            )
        else:
            paused_refs, paused_env_var = self._paused_for(
                request.model, chain, route_chain
            )
        plan = RoutedMessagesPlan(
            LazyRouteChain(chain, lambda resolved: self._route_for(request, resolved)),
            diverted_from=(route_chain[0].provider_model_ref if diverted else None),
            diversion=diversion,
            probe_candidates=self._probe_candidates(),
            paused_refs=paused_refs,
            paused_env_var=paused_env_var,
            tier_route=tier_route,
        )
        if plan.has_fallbacks or diverted:
            logger.debug(
                "MODEL CHAIN: '{}' -> {}",
                request.model,
                " -> ".join(plan.model_refs()),
            )
        return plan

    def _tier_paused_for(
        self,
        route: TierChain,
        chain: tuple[ResolvedModel, ...],
        route_chain: tuple[ResolvedModel, ...],
    ) -> tuple[frozenset[str], str]:
        """Pause resolution for a tier alias, by name rather than by heuristic.

        The vision adapter can still splice its own chain in front of any tier,
        so an entry the adapter contributed is judged by ``MODEL_VISION_PAUSED``
        and everything else by the tier's own list -- the same rule
        :meth:`_paused_for` applies to the Claude aliases, with the tier's list
        looked up by tier instead of by substring-matching the model name.
        """

        tier_paused = frozenset(route.paused)
        vision_paused = set(
            parse_model_ref_list(getattr(self._settings, _VISION_PAUSE_SETTING[0]))
        )
        route_refs = {resolved.provider_model_ref for resolved in route_chain}
        paused = {
            resolved.provider_model_ref
            for resolved in chain
            if resolved.provider_model_ref
            in (
                tier_paused
                if resolved.provider_model_ref in route_refs
                else vision_paused
            )
        }
        env_var = route.paused_label
        if chain and chain[0].provider_model_ref not in route_refs:
            env_var = _VISION_PAUSE_SETTING[1]
        return frozenset(paused), env_var

    def _paused_for(
        self,
        claude_model_name: str,
        chain: tuple[ResolvedModel, ...],
        route_chain: tuple[ResolvedModel, ...],
    ) -> tuple[frozenset[str], str]:
        """Which refs on this plan are switched off, and the key that says so.

        Scoped to the route each ref came from. A vision diversion splices the
        adapter's own chain in front of the tier's, and the adapter is a route
        like any other -- so an entry the adapter contributed is judged by
        ``MODEL_VISION_PAUSED`` and everything else by the tier's own list.
        """
        route = self._matched_route(claude_model_name)
        attr, env_var = (
            _PAUSE_SETTINGS[route[0]]
            if route is not None and isinstance(getattr(self._settings, route[1]), str)
            else _DEFAULT_PAUSE_SETTING
        )
        route_paused = set(parse_model_ref_list(getattr(self._settings, attr)))
        vision_paused = set(
            parse_model_ref_list(getattr(self._settings, _VISION_PAUSE_SETTING[0]))
        )
        route_refs = {resolved.provider_model_ref for resolved in route_chain}
        paused = {
            resolved.provider_model_ref
            for resolved in chain
            if resolved.provider_model_ref
            in (
                route_paused
                if resolved.provider_model_ref in route_refs
                else vision_paused
            )
        }
        # The adapter leads a diverted chain, so name its key when the head of
        # the plan is the adapter's rather than the tier's.
        if chain and chain[0].provider_model_ref not in route_refs:
            env_var = _VISION_PAUSE_SETTING[1]
        return frozenset(paused), env_var

    #: The order the probe walks the operator's own routes in. Haiku first
    #: because it is the declared small/cheap model; the provider's ``/models``
    #: catalogue is never consulted, because that is where hidden models and
    #: paid-tier surprises live.
    _PROBE_ROUTE_ORDER = ("haiku", "sonnet", "default", "fable", "opus", "mythos")

    def _probe_candidates(self) -> dict[str, ResolvedModel]:
        """One configured model per provider, for the diagnostic probe.

        Every entry comes from a route the operator wrote down -- the six
        model settings and their fallback lists -- resolved through the same
        ``resolve_chain`` the request itself uses. The first model that lands
        on a provider wins; a provider named by no route gets no entry at all,
        and the executor answers that by skipping the probe and doing exactly
        what 6.19.0 did.
        """
        if self._probe_candidate_cache is not None:
            return self._probe_candidate_cache
        candidates: dict[str, ResolvedModel] = {}
        for route_name in self._PROBE_ROUTE_ORDER:
            try:
                chain = self.resolve_chain(route_name)
            except Exception:
                # A route naming an unknown provider must not take down the
                # probe for every other route, exactly as one bad fallback
                # entry does not take down a chain.
                continue
            for resolved in chain:
                candidates.setdefault(resolved.provider_id, resolved)
        self._probe_candidate_cache = candidates
        return candidates

    def _apply_vision_policy(
        self, request: MessagesRequest, chain: tuple[ResolvedModel, ...]
    ) -> tuple[tuple[ResolvedModel, ...], bool]:
        """Keep an image-carrying request away from models known to be blind.

        Only a model *known* to reject images is diverted. An unknown
        capability is left alone: most providers publish no modality metadata
        at all, and rerouting on silence would move traffic away from models
        that handle images perfectly well.

        ``MODEL_VISION`` is the preferred destination, but it is not the only
        one. When it is unset, a chain entry that can see is still a better
        answer than sending the image to a model documented not to accept it --
        which either fails outright or, worse, answers about an image it never
        received.
        """
        if not request_carries_image(request):
            return chain, False
        if self._supports_vision(chain[0]) is not False:
            return chain, False

        vision_chain = self._vision_adapter_chain(chain[0])
        vision_model = vision_chain[0] if vision_chain else None
        vision_refs = {resolved.provider_model_ref for resolved in vision_chain}
        # A fallback that is itself known to be blind would answer a question
        # about an image it cannot see, which is worse than failing. The
        # adapter's own chain leads, then whatever on the route can still see.
        sighted = (
            *vision_chain[1:],
            *(
                resolved
                for resolved in chain
                if resolved.provider_model_ref not in vision_refs
                and self._supports_vision(resolved) is not False
            ),
        )
        if vision_model is not None:
            logger.info(
                "VISION ROUTE: '{}' carries an image and '{}' cannot read it;"
                " using '{}'",
                chain[0].original_model,
                chain[0].provider_model_ref,
                vision_model.provider_model_ref,
            )
            return (vision_model, *sighted), False
        if sighted:
            logger.info(
                "VISION ROUTE: '{}' carries an image and '{}' cannot read it;"
                " no MODEL_VISION is set, so the chain's '{}' leads instead",
                chain[0].original_model,
                chain[0].provider_model_ref,
                sighted[0].provider_model_ref,
            )
            return sighted, False
        logger.warning(
            "VISION ROUTE UNAVAILABLE: '{}' carries an image and no model on"
            " this route is known to accept one; trying '{}' anyway",
            chain[0].original_model,
            chain[0].provider_model_ref,
        )
        return chain, True

    def vision_describe_chain(
        self, request: MessagesRequest, *, harness: str | None = None
    ) -> tuple[ResolvedModel, ...]:
        """The models a describe call may use for this request, or ``()``.

        Empty means describe mode does not apply and the caller should route
        exactly as it always has -- because the mode is ``route``, because
        nothing in the request is visual, because the model the route picked
        can see perfectly well (Q14: a sighted primary gets the picture, which
        is strictly better and cheaper than two calls), or because no vision
        model is configured to ask.

        The route is resolved here rather than in the caller so that "which
        model would have answered" is decided in exactly one place. The chain
        that comes back is ``MODEL_VISION`` plus its own fallbacks, already
        stripped of entries known to be blind -- the same chain
        :meth:`_apply_vision_policy` would have diverted the whole request to.
        """
        if str(self._settings.vision_adapter_mode or "").strip().lower() != "describe":
            return ()
        if not request_carries_image(request):
            return ()
        tier = parse_tier_ref(request.model)
        if tier is not None:
            route_chain, _tier_route = self._resolve_tier_chain(
                request.model, tier, harness
            )
        else:
            route_chain = self.resolve_chain(request.model)
        if self._supports_vision(route_chain[0]) is not False:
            return ()
        return self._vision_adapter_chain(route_chain[0])

    def vision_describe_plan(
        self, describe_request: MessagesRequest, chain: tuple[ResolvedModel, ...]
    ) -> RoutedMessagesPlan:
        """Wrap the vision chain around one describe sub-request.

        An ordinary plan, deliberately: handing it to the same executor is what
        buys the health registry, the pause button, credential rotation, the
        retry policy and wire capture without a second copy of any of them, and
        guarantees a vision model benched by failures is skipped here exactly
        as it is everywhere else.
        """
        paused = frozenset(
            parse_model_ref_list(getattr(self._settings, _VISION_PAUSE_SETTING[0]))
        ) & {resolved.provider_model_ref for resolved in chain}
        return RoutedMessagesPlan(
            tuple(self._route_for(describe_request, resolved) for resolved in chain),
            probe_candidates=self._probe_candidates(),
            paused_refs=paused,
            paused_env_var=_VISION_PAUSE_SETTING[1],
        )

    def _vision_adapter_chain(
        self, primary: ResolvedModel
    ) -> tuple[ResolvedModel, ...]:
        """Resolve ``MODEL_VISION`` plus its own fallbacks into routable models.

        The adapter is a route like any other and gets the same safety net: a
        single unreachable vision model would otherwise lose every image on the
        machine. An entry known to reject images is dropped -- putting a blind
        model in a *vision* chain is always a mistake, not a preference. A ref
        listed more than once is one entry per listing (7.82.0).
        """
        if not self._settings.model_vision:
            return ()
        resolved: list[ResolvedModel] = []
        candidates = (
            self._settings.model_vision,
            *parse_model_ref_chain(self._settings.model_vision_fallbacks),
        )
        for model_ref in candidates:
            provider_id = parse_provider_type(model_ref)
            try:
                self._validate_provider_id(provider_id)
            except UnknownProviderError:
                logger.warning(
                    "VISION ROUTE SKIPPED: '{}' names unknown provider '{}'",
                    model_ref,
                    provider_id,
                )
                continue
            candidate = ResolvedModel(
                original_model=primary.original_model,
                provider_id=provider_id,
                provider_model=parse_model_name(model_ref),
                provider_model_ref=model_ref,
                reasoning_preference=primary.reasoning_preference,
            )
            if self._supports_vision(candidate) is False:
                logger.warning(
                    "VISION ROUTE SKIPPED: '{}' is known not to accept images",
                    model_ref,
                )
                continue
            resolved.append(candidate)
        return tuple(resolved)

    def _supports_vision(self, resolved: ResolvedModel) -> bool | None:
        if self._vision_lookup is None:
            return None
        return self._vision_lookup(resolved.provider_id, resolved.provider_model)

    def _resolve_image_delivery(
        self, routed: MessagesRequest, resolved: ResolvedModel
    ) -> MediaDelivery:
        """Settle how this attempt's images travel, and strip them if they cannot.

        The converter cannot make this call and must not try: it is handed a
        message list and nothing else, and threading a capability lookup down
        into every dialect module would put model metadata where none belongs.
        The decision is a fact about the *model*, not about the wire format, so
        it is made once here -- on the per-attempt deep copy the router already
        takes -- and by the time any body builder runs a blind model's request
        simply contains no visual blocks at all.
        """
        if not request_carries_image(routed):
            return MediaDelivery.NONE
        mode = (
            str(getattr(self._settings, "tool_result_image_delivery", "auto") or "auto")
            .strip()
            .lower()
        )
        if mode == "attach":
            delivery = MediaDelivery.ATTACH
        elif mode == "strip":
            delivery = MediaDelivery.STRIP
        else:
            delivery = media_delivery(self._supports_vision(resolved))
        if delivery is not MediaDelivery.STRIP:
            return delivery
        replaced = replace_request_media(
            routed.messages, tool_names=collect_tool_names(routed.messages)
        )
        if replaced:
            logger.info(
                "IMAGE DELIVERY: '{}' is published as not accepting images;"
                " replaced {} visual block(s) with a placeholder",
                resolved.provider_model_ref,
                replaced,
            )
        return MediaDelivery.STRIP

    def _image_token_family(self, resolved: ResolvedModel) -> str:
        """Return the billing family this host declares for images.

        Data on the provider descriptor, never inferred and never a model-name
        branch. A provider the registry does not know -- which is only ever a
        custom provider that was removed mid-request -- is ``unknown``, which
        charges Anthropic's formula and records that it did so.
        """
        descriptor = get_provider_registry().all_descriptors().get(resolved.provider_id)
        if descriptor is None:
            return ImageTokenFamily.UNKNOWN.value
        return str(getattr(descriptor, "image_token_family", "") or "unknown")

    def _downscale_images(
        self, routed: MessagesRequest, family: str, delivery: MediaDelivery
    ) -> tuple[ImageResize, ...]:
        """Shrink this attempt's oversized images on the copy, before it is sent.

        Beside :meth:`_resolve_image_delivery` and for its stated reason: the
        size an image should leave at depends on the destination's billing
        family, which is model metadata the converters cannot reach. Running it
        here also means a chain that falls back from one host to another
        re-derives the size for each rung.

        Skipped outright once delivery has settled on ``STRIP``: those blocks
        are already sentences by this point, so there is nothing left to
        resize and decoding them would be pure cost.
        """
        if delivery in (MediaDelivery.NONE, MediaDelivery.STRIP):
            return ()
        resizes = downscale_request_images(
            routed,
            max_long_edge=int(getattr(self._settings, "image_max_long_edge", 0) or 0),
            family=family,
            jpeg_quality=int(getattr(self._settings, "image_jpeg_quality", 0) or 0),
        )
        if resizes:
            logger.info(
                "IMAGE RESIZE: {} image(s) shrunk for '{}' ({})",
                len(resizes),
                family,
                ", ".join(resize.summary for resize in resizes),
            )
        return resizes

    def _route_for(
        self, request: MessagesRequest, resolved: ResolvedModel
    ) -> RoutedMessagesRequest:
        routed = request.model_copy(deep=True)
        routed.model = resolved.provider_model
        image_delivery = self._resolve_image_delivery(routed, resolved)
        image_token_family = self._image_token_family(resolved)
        image_resizes = self._downscale_images(
            routed, image_token_family, image_delivery
        )
        # The operator's own per-model answer enters exactly where the
        # client's does, and nowhere else: what leaves this line is a
        # ``ReasoningPreference`` produced the way one has always been
        # produced, so gating, the clamp, the adaptation record, the budget
        # and every wire encoder below run unmodified. It is resolved HERE
        # rather than on the ``ResolvedModel`` because this is the only
        # function that knows which rung of a fallback chain is being built:
        # ``LazyRouteChain`` calls it once per rung, so a chain whose rungs
        # carry different preferences gets each rung's own.
        preference, reasoning_source = self._model_reasoning_preference(resolved)
        policy = resolve_reasoning_policy(routed, preference)
        reasoning_origin = reasoning_policy_origin(
            preference, policy, override_scope=reasoning_source
        )
        # Looked up once and handed to both consumers: gating decides what may
        # be sent with it, and the routed request carries it onward so the
        # execution layer can answer "is this really a thinking attempt" for
        # ADAPTIVE without a second lookup.
        dialect = self._dialect_for(resolved)
        reasoning, reasoning_adaptation = self._gate_reasoning(
            policy, routed, resolved, dialect, origin=reasoning_origin
        )
        return RoutedMessagesRequest(
            request=routed,
            resolved=resolved,
            reasoning=reasoning,
            requested_reasoning=policy,
            reasoning_adaptation=reasoning_adaptation,
            output_limits=self._output_limits(resolved),
            reasoning_dialect=dialect,
            preference_sources=self._preference_sources(resolved, reasoning_source),
            image_delivery=image_delivery,
            image_token_family=image_token_family,
            image_resizes=image_resizes,
        )

    def _output_limits(self, resolved: ResolvedModel) -> OutputTokenLimits:
        """Collect what is known about this model's output capacity.

        An absent lookup means every model is unknown, which leaves the
        operator's fallback in charge -- the same "changes nothing at all"
        default the vision and reasoning lookups already have.
        """

        return OutputTokenLimits(
            limit=self._effective_output_limit(resolved),
            context_length=self._model_context_length(resolved),
            unknown_default=self._settings.max_output_tokens_unknown_default,
            floor=self._settings.max_output_tokens_floor,
            ceiling=self._settings.max_output_tokens_ceiling,
            context_margin=self._settings.max_output_tokens_context_margin,
            context_floor=self._settings.max_output_tokens_context_floor,
            answer_floor_max=self._settings.reasoning_answer_floor_max,
        )

    def _dialect_for(self, resolved: ResolvedModel) -> ReasoningDialect | None:
        """Which reasoning fields the HOST parses for this model.

        A fact the model's own capability record cannot state, because one
        gateway can parse a different set per model. An absent lookup means
        unknown, which leaves the model's capability in sole charge.
        """

        if self._reasoning_dialect_lookup is None:
            return None
        return self._reasoning_dialect_lookup(
            resolved.provider_id, resolved.provider_model
        )

    def _model_output_limit(self, resolved: ResolvedModel) -> int | None:
        if self._output_limit_lookup is None:
            return None
        return self._output_limit_lookup(resolved.provider_id, resolved.provider_model)

    def _effective_output_limit(self, resolved: ResolvedModel) -> int | None:
        """How many tokens this model may emit, after the operator's own cap.

        The cap is a CAP, entered as a lowered *limit* rather than as a
        requested value. Entering it as the request would be defeated by the
        first step of :func:`resolve_max_output_tokens`, which raises a
        thinking attempt's ask back to ``limits.limit`` and would therefore
        blow straight past the operator's number; it would also make
        ``output_widened_from`` start naming the cap instead of the client's
        own ``max_tokens``. As a limit it is arithmetic: the widening widens
        to the cap, the model-limit clamp lowers a greedy client to the cap,
        the floor cannot raise past it, and the operator ceiling and the
        context headroom still have the last word -- which is correct, because
        a bound that cannot be lowered is not a bound.

        ``min`` of the two, never the operator's number alone, because the
        stated requirement is that the value can never exceed what the model
        reported. Where nothing published a limit, the operator's number is
        the only statement anybody made, and becomes the limit.
        """

        published = self._model_output_limit(resolved)
        chosen = self._model_output_preference(resolved)
        if chosen is None:
            return published
        if published is None:
            return chosen
        return min(published, chosen)

    def _model_output_preference(self, resolved: ResolvedModel) -> int | None:
        overrides = self._preferences()
        if overrides is None:
            return None
        return overrides.max_output_tokens(
            resolved.provider_id,
            model_ref_for(resolved.provider_id, resolved.provider_model),
        )

    def _model_reasoning_preference(
        self, resolved: ResolvedModel
    ) -> tuple[ReasoningPreference, str | None]:
        """The operator's own per-model choice, or the route's.

        Returns the preference and, when the operator's file decided it, the
        level that did -- the second half being for the request log alone.
        An unparsable word leaves the route's answer in charge: a typo must
        not be able to change what is sent, and it is reported once rather
        than on every request it touches.
        """

        overrides = self._preferences()
        if overrides is None:
            return resolved.reasoning_preference, None
        word = overrides.reasoning_preference(
            resolved.provider_id,
            model_ref_for(resolved.provider_id, resolved.provider_model),
        )
        if word is None:
            return resolved.reasoning_preference, None
        try:
            preference = ReasoningPreference(word)
        except ValueError:
            if word not in self._reported_bad_preferences:
                self._reported_bad_preferences.add(word)
                logger.warning(
                    "MODEL PREFERENCES: '{}' is not a reasoning preference; "
                    "ignoring it for {}",
                    word,
                    resolved.provider_model_ref,
                )
            return resolved.reasoning_preference, None
        if preference is ReasoningPreference.INHERIT:
            return resolved.reasoning_preference, None
        return preference, self._preference_scope(
            overrides, resolved, REASONING_PREFERENCE_OVERRIDE
        )

    def _preferences(self) -> ModelParameterOverrides | None:
        if self._model_preferences is None:
            return None
        return self._model_preferences()

    def _preference_scope(
        self, overrides: ModelParameterOverrides, resolved: ResolvedModel, name: str
    ) -> str | None:
        """Which level of the override file stated ``name`` for this model.

        Mirrors ``resolve``'s own per-parameter merge exactly -- the model row
        shadows the provider row by *presence*, so a ``null`` on the model row
        silences the provider row rather than deferring to it.
        """

        model_row = overrides.models.get(
            normalize_override_key(
                model_ref_for(resolved.provider_id, resolved.provider_model)
            ),
            {},
        )
        if name in model_row:
            return MODEL_PREFERENCE_SCOPE if model_row[name] is not None else None
        provider_row = overrides.providers.get(
            normalize_override_key(resolved.provider_id), {}
        )
        if name in provider_row:
            return PROVIDER_PREFERENCE_SCOPE if provider_row[name] is not None else None
        return None

    def _preference_sources(
        self, resolved: ResolvedModel, reasoning_source: str | None
    ) -> tuple[tuple[str, str], ...]:
        """Which levels decided something, for the request log and nothing else.

        Empty whenever the operator set nothing, which is the normal state and
        the reason the request log writes no key at all for it.
        """

        sources: list[tuple[str, str]] = []
        if reasoning_source is not None:
            sources.append((REASONING_PREFERENCE_OVERRIDE, reasoning_source))
        overrides = self._preferences()
        if (
            overrides is not None
            and self._model_output_preference(resolved) is not None
        ):
            scope = self._preference_scope(
                overrides, resolved, MAX_OUTPUT_TOKENS_OVERRIDE
            )
            if scope is not None:
                sources.append((MAX_OUTPUT_TOKENS_OVERRIDE, scope))
        return tuple(sources)

    def _model_context_length(self, resolved: ResolvedModel) -> int | None:
        if self._context_length_lookup is None:
            return None
        return self._context_length_lookup(
            resolved.provider_id, resolved.provider_model
        )

    def _gate_reasoning(
        self,
        policy: ReasoningPolicy,
        request: MessagesRequest,
        resolved: ResolvedModel,
        dialect: ReasoningDialect | None,
        *,
        origin: ReasoningPolicyOrigin | None = None,
    ) -> tuple[ReasoningPolicy, ReasoningAdaptation]:
        """Narrow one resolved policy to what the resolved model accepts.

        ``dialect`` is passed in rather than looked up here so the route
        resolves it exactly once: the routed request keeps it too.
        """

        if (
            self._reasoning_capability_lookup is None
            and self._reasoning_dialect_lookup is None
        ):
            return policy, ReasoningAdaptation(ReasoningAdaptationKind.UNCHANGED, None)
        capability = (
            self._reasoning_capability_lookup(
                resolved.provider_id, resolved.provider_model
            )
            if self._reasoning_capability_lookup is not None
            else None
        )
        # The SAME number ``_output_limits`` hands the budget, cap included.
        # Gating prices the thinking allowance against it, so the two reading
        # different limits would be a silent disagreement no wire byte would
        # reveal -- gating budgeting for the published limit while the body
        # carries the operator's own cap.
        output_limit = self._effective_output_limit(resolved)
        return adapt_reasoning_policy(
            policy,
            capability,
            dialect=dialect,
            max_tokens=request.max_tokens,
            output_limit=output_limit,
            answer_floor_max=self._settings.reasoning_answer_floor_max,
            model_ref=resolved.provider_model_ref,
            origin=origin,
        )

    def resolve_token_count_request(
        self, request: TokenCountRequest
    ) -> RoutedTokenCountRequest:
        """Return an internal token-count request context."""
        resolved = self.resolve(request.model)
        routed = request.model_copy(
            update={"model": resolved.provider_model}, deep=True
        )
        return RoutedTokenCountRequest(request=routed, resolved=resolved)
