"""Declarative profiles for ordinary OpenAI-compatible providers."""

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any, Literal

from my_claude_code.application.errors import InvalidRequestError
from my_claude_code.application.model_metadata import (
    MUSE_SPARK_GO_MEASURED,
    MeasuredSurfaceSet,
    ResponseSurface,
)
from my_claude_code.config.constants import ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
from my_claude_code.config.marketplaces import INFERHUB_MARKETPLACE, MarketplaceDialect
from my_claude_code.config.settings import (
    configured_commandcode_session_identity,
    configured_mistral_prompt_cache_affinity,
)
from my_claude_code.core.anthropic import (
    CHAT_STOP_SEQUENCE_LIMIT,
    ReasoningReplayMode,
)
from my_claude_code.core.anthropic.models import MessagesRequest
from my_claude_code.core.anthropic.openai_tool_names import (
    OPENAI_TOOL_NAME_MAX_LENGTH,
)
from my_claude_code.core.reasoning import (
    ReasoningDialectOrigin,
    ReasoningEffort,
    ReasoningPolicy,
)
from my_claude_code.providers.model_listing import (
    RequiredPathValues,
    is_commandcode_messages_model,
)
from my_claude_code.providers.openai_responses import (
    RESPONSES_TOOL_SCHEMA_DIALECT,
    ToolSchemaDialect,
)

from .base_url import openai_v1_base_url
from .cache_affinity import (
    CACHE_AFFINITY_HEADER_NAME,
    COMMANDCODE_SESSION_HEADER_NAME,
    CacheAffinitySpec,
    SessionIdentitySpec,
    cache_affinity_spec_for_mode,
)
from .client_identity import ClientIdentity
from .extra_body import validate_extra_body_does_not_override_canonical_fields
from .opencode_catalogue import (
    OPENCODE_FREE_TIER_CATALOGUE,
    FreeTierToolCatalogue,
)
from .opencode_identity import OPENCODE_CLIENT_IDENTITY
from .reasoning import (
    LLAMACPP_REASONING,
    NO_REASONING,
    SPLIT_REASONING_OUTPUT,
    ChatTemplateReasoning,
    EffortOrThinkingBudgetReasoning,
    NamedEffortReasoning,
    ReasoningEncoder,
    ReasoningObject,
    ThinkingObjectReasoning,
)
from .reasoning_details import assistant_reasoning_details
from .request_policy import OpenAIChatPostprocessor, OpenAIChatRequestPolicy
from .vibe_identity import MISTRAL_VIBE_CLIENT_IDENTITY

_ALL_EFFORTS = tuple((effort, effort.value) for effort in ReasoningEffort)
_LOW_MEDIUM_HIGH = (
    (ReasoningEffort.MINIMAL, "low"),
    (ReasoningEffort.LOW, "low"),
    (ReasoningEffort.MEDIUM, "medium"),
    (ReasoningEffort.HIGH, "high"),
    (ReasoningEffort.XHIGH, "high"),
    (ReasoningEffort.MAX, "high"),
)
_MINIMAL_TO_XHIGH = (
    (ReasoningEffort.MINIMAL, "minimal"),
    (ReasoningEffort.LOW, "low"),
    (ReasoningEffort.MEDIUM, "medium"),
    (ReasoningEffort.HIGH, "high"),
    (ReasoningEffort.XHIGH, "xhigh"),
    (ReasoningEffort.MAX, "xhigh"),
)
_LOW_TO_MAX = (
    (ReasoningEffort.MINIMAL, "low"),
    (ReasoningEffort.LOW, "low"),
    (ReasoningEffort.MEDIUM, "medium"),
    (ReasoningEffort.HIGH, "high"),
    (ReasoningEffort.XHIGH, "high"),
    (ReasoningEffort.MAX, "max"),
)
# Agnes AI's effort words, as its host named them in a 400 on 2026-09-22:
# ``none|low|medium|high|max``. This is, rung for rung, the table
# ``learned_dialect.learned_effort_values`` builds from those words for a
# custom provider on the same host -- nearest rung at or below, so ``xhigh``
# goes out as ``high`` and only ``max`` as ``max``. Written out here rather
# than computed because ``learned_dialect`` imports this module;
# ``tests/providers/test_agnes.py`` pins the two equal.
_AGNES_EFFORTS = (
    (ReasoningEffort.MINIMAL, "low"),
    (ReasoningEffort.LOW, "low"),
    (ReasoningEffort.MEDIUM, "medium"),
    (ReasoningEffort.HIGH, "high"),
    (ReasoningEffort.XHIGH, "high"),
    (ReasoningEffort.MAX, "max"),
)

# The OpenAI Chat Completions standard control, and this file's default.
# ``reasoning_effort`` is defined by the API itself, so an OpenAI-compatible
# host either reads it or ignores it; the third case -- rejecting it -- is what
# ``reasoning_reject.py`` learns from, per model, in one request.
#
# The installed SDK (openai 2.54.0, ``openai/types/shared/reasoning_effort.py``)
# types the field as ``none|minimal|low|medium|high|xhigh|max``, but ``xhigh``,
# ``max`` and ``none`` are recent additions. Whether third-party gateways have
# them was probed on 2026-08-29 against every provider in this file with a
# credential on the machine; the table is in PR #221's body. It settled
# nothing: of the twenty hosts, sixteen had no credential configured at all,
# and the four that did answered before validating the body --
#
#     opencode      deepseek-v4-flash-free  400 on "bogus_value" AND on "medium"
#                                           (per-model upstream refusal, the
#                                           400 names no enum)
#     opencode_go   glm-5.3-flash           401 CreditsError, before validation
#     kimi_coding   kimi-k2-turbo-preview   500 to every request, bare included
#     novita        glm-5.3-flash           403 NOT_ENOUGH_BALANCE, before it
#
# -- so no host named an enum, and the conservative ladder stands: the four
# rungs an OpenAI-compatible host has been able to take since the field
# existed. ``xhigh`` and ``max`` clamp down to ``high``, which is what an
# effort scale is for, and ``none`` is never sent. A host that genuinely takes
# the wider enum declares it (``opencode`` does).
_OPENAI_STANDARD_EFFORTS = (
    (ReasoningEffort.MINIMAL, "minimal"),
    (ReasoningEffort.LOW, "low"),
    (ReasoningEffort.MEDIUM, "medium"),
    (ReasoningEffort.HIGH, "high"),
    (ReasoningEffort.XHIGH, "high"),
    (ReasoningEffort.MAX, "high"),
)

# No ``enabled_value``: an enabled value is a *default rung*, and a level-less
# "on" must not be answered with a level nobody asked for. No
# ``disabled_value``: ``reasoning_effort: "none"`` is part of the same recent
# addition as ``xhigh``, so OFF is spelled by sending nothing, which is what
# gating already does when a dialect has no OFF spelling.
OPENAI_STANDARD_REASONING = NamedEffortReasoning(
    _OPENAI_STANDARD_EFFORTS, origin=ReasoningDialectOrigin.DEFAULT
)

# Go's model registry states a distinct max rung (2026-10-26,
# opencode-go/deepseek-v4.1-flash). Keep every other existing Go mapping,
# including xhigh -> high and no OFF/on-default spelling. This declaration
# is still narrowed by each model's capability and learned refusals; it is
# not a claim that a live gateway probe verified every Go model.
_OPENCODE_GO_EFFORTS = tuple(
    (effort, "max" if effort is ReasoningEffort.MAX else value)
    for effort, value in _OPENAI_STANDARD_EFFORTS
)

#: The models.dev bucket carrying OpenCode Zen's model registry, including the
#: per-model ``provider.npm`` override that names each model's wire surface.
#: Zen and Go are the same vendor and the same credential. They are **not** the
#: same registry: models.dev files Go under ``opencode-go``, and the two rosters
#: disagree (CONFIRMED 2026-10-29 -- 21 ids shared, 16 Go-only, 109 Zen-only,
#: and seven ids whose published ``npm`` differs). Reading Zen's bucket for a Go
#: model is what 7.113.5 fixes; see :data:`OPENCODE_GO_REGISTRY_PROVIDER`.
OPENCODE_REGISTRY_PROVIDER = "opencode"

#: Go's own registry bucket. The value is MCC's *provider* id, not models.dev's
#: bucket name: the reader resolves it through ``PROVIDER_ID_ALIASES`` exactly
#: as the six other models.dev readers already do, so a models.dev spelling
#: never has to be written into a profile field whose type says "provider".
OPENCODE_GO_REGISTRY_PROVIDER = "opencode_go"


@dataclass(frozen=True, slots=True)
class OpenAIModelPagination:
    """Bounded numbered-pagination metadata for a model-list endpoint."""

    page_param: str = "page"
    first_page: int = 1
    current_page_path: tuple[str, ...] = ("pagination", "current_page")
    total_pages_path: tuple[str, ...] = ("pagination", "total_pages")
    max_pages: int = 100


@dataclass(frozen=True, slots=True)
class OpenAIModelListing:
    """Declarative model-list endpoint and response shape."""

    path: str | None = None
    query_params: tuple[tuple[str, str], ...] = ()
    collection_field: str | None = "data"
    id_field: str = "id"
    aliases_field: str | None = None
    required_path_values: RequiredPathValues = ()
    required_null_field: str | None = None
    required_sequence_items: tuple[tuple[str, str], ...] = ()
    exclude_missing_sequence_fields: bool = False
    tags_field: str | None = None
    thinking_tag: str = "reasoning"
    non_thinking_tag: str | None = None
    thinking_boolean_path: tuple[str, ...] | None = None
    pagination: OpenAIModelPagination | None = None
    supplementary_listings: tuple[OpenAIModelListing, ...] = ()
    default_declared_modalities: tuple[tuple[str, ...], tuple[str, ...]] | None = None
    default_model_type: str | None = None


ReasoningWireField = Literal["reasoning_content", "reasoning"]


def _delta_str_field(delta: Any, field: str) -> str | None:
    """Read a string delta attribute, falling back to ``model_extra``."""
    value = getattr(delta, field, None)
    if isinstance(value, str):
        return value
    model_extra = getattr(delta, "model_extra", None)
    if isinstance(model_extra, Mapping):
        extra_value = model_extra.get(field)
        if isinstance(extra_value, str):
            return extra_value
    return None


@dataclass(frozen=True, slots=True)
class OpenAIChatProfile:
    """Immutable transport and reasoning behavior for one provider."""

    request_policy: OpenAIChatRequestPolicy
    reasoning: ReasoningEncoder
    postprocessors: tuple[OpenAIChatPostprocessor, ...] = ()
    model_ids_are_routable: bool = True
    model_listing: OpenAIModelListing = OpenAIModelListing()
    normalize_base_url: bool = False
    reasoning_delta_field: ReasoningWireField = "reasoning_content"
    reasoning_delta_fallback_field: ReasoningWireField | None = None
    structured_reasoning_details: bool = False
    # What this host is told about the client calling it. ``None`` --
    # every profile but the two OpenCode ones -- means MCC sends nothing
    # beyond the SDK's own headers, which is what every release before
    # 6.69.0 sent to every host. A host that reads an identity off the
    # request declares one here; nothing in the construction path names a
    # provider or a model, which is the whole point of it being a field.
    client_identity: ClientIdentity | None = None
    # Which of this profile's wire surfaces carry the declared ``client_identity``
    # above. ``None`` -- every profile but Mistral Vibe's -- means every surface,
    # which is what the OpenCode declarations have always done and what this
    # field must not change for them. A host whose claim belongs to one door
    # states that door here; the doors it does not name get no header and no
    # default, so a claim is never stretched onto a surface it was not measured
    # on (Mistral Vibe: the Vibe CLI only ever calls Chat Completions).
    #
    # A field on the profile rather than a check on the provider id, exactly as
    # ``response_surfaces`` above is: "this claim belongs to this door" is a
    # property of the declaration, and nothing in the construction path names a
    # provider.
    client_identity_surfaces: frozenset[ResponseSurface] | None = None
    # Which wire surfaces this host serves, in the order they should be tried.
    # Empty -- every profile but the two OpenCode ones -- means one surface,
    # Chat Completions, and no surface resolution happens at all: that provider
    # sends the request it has always sent, on the endpoint it has always sent
    # it to, with nothing added to its request log.
    #
    # A flag on the profile rather than a check on the provider id, and that is
    # the point: "this gateway fronts more than one API" is a property of a
    # deployment, and the day another one does, it declares it here instead of
    # somebody adding a second name to an ``if``.
    response_surfaces: tuple[ResponseSurface, ...] = ()
    # The models.dev bucket whose per-model ``provider.npm`` overrides say
    # which surface each model is on. Empty means "nothing published", and the
    # resolver falls through to the learned facts and then to the default.
    surface_registry_provider: str = ""
    # Which of ``response_surfaces`` to knock on when *nobody* has an opinion:
    # no operator override, no learned fact, and no registry entry -- which is
    # every model on a fresh or keyless install, because its models.dev cache
    # is not fetched yet, and on any install whose fetch failed.
    #
    # ``None`` -- every profile but the two OpenCode ones -- keeps
    # ``response_surface.DEFAULT_SURFACE`` and the ``DEFAULT`` source, byte for
    # byte what a single-surface provider has always resolved to. A profile
    # that fronts several APIs states its own answer here instead of inheriting
    # a constant written for providers that have no choice to make.
    no_information_surface: ResponseSurface | None = None
    # Which doors a *dated measurement of this deployment* watched answer, per
    # model id (7.114.0). Empty -- every profile but ``opencode_go`` -- means
    # nothing was ever measured and the rungs below answer alone.
    #
    # A measurement outranks the vendor's published registry and is outranked
    # by anything this install proved for itself, so a shipped entry can never
    # pin a door a live probe has since disproved. Data keyed by model id, the
    # same shape ``surface_by_upstream`` and ``free_tier_tool_catalogue``
    # already use: the resolver stays a lookup and still reads no model name.
    measured_surfaces: tuple[tuple[str, MeasuredSurfaceSet], ...] = ()
    # Whether a model the vendor places on a surface this build cannot speak
    # is **probed** on first use instead of refused (7.114.0). False -- every
    # profile but the two OpenCode ones -- keeps the hard refusal, byte for
    # byte, exactly as it has been.
    #
    # A flag on the profile rather than a check on the provider id, and that
    # is the point, as it is for ``response_surfaces`` above: "this gateway
    # fronts more than one API and wants the doors it can speak tried" is a
    # property of a deployment. InferHub is the third multi-door host and does
    # NOT set it: its doors are declared per upstream, and a declared door is
    # never overruled by an unmeasured guess. 7.115.0 adds the second branch
    # that reads this (the unknown-surface first try); in this release only
    # the unservable branch does.
    optimistic_first_try: bool = False
    # The longest tool name this host's *Responses* endpoint accepts. ``None``
    # -- every profile but the two OpenCode ones -- sends names as the client
    # wrote them on that surface. OpenCode Zen refuses a name past 64
    # characters there ("`name` must be at most 64 characters, got 68": 1,040
    # failures on 2026-09-16), and Claude Code's MCP tool names run to 76.
    # Chat Completions is not governed by this field: that funnel has always
    # aliased through the same codec, so one tool has one alias on both doors.
    responses_tool_name_max_length: int | None = None
    # What this host's *Responses* validator refuses in a tool schema. ``None``
    # -- every profile today -- inherits the Responses default (``pattern``
    # carrying lookaround), and the sweep runs either way: what a host declares
    # is the vocabulary, never whether the seam runs. Declared beside the
    # tool-name ceiling because it is the same kind of statement about the same
    # tools array. Chat Completions is not governed by this field.
    responses_tool_schema_dialect: ToolSchemaDialect | None = None
    # What this host's *Chat Completions* validator refuses in a tool schema.
    # ``None`` -- every profile but Command Code's -- means no sweep at all:
    # the tools leave as the very objects the converter built, byte for byte
    # what every release before 7.105.1 sent. Unlike the Responses field
    # above there is no default, because no Chat host but this one has been
    # measured refusing a construct, and Agnes, LongCat and the ChatGPT
    # subscription accept the exact pattern Command Code refuses. A host
    # declares it only from its own measured refusals.
    chat_tool_schema_dialect: ToolSchemaDialect | None = None
    # This host classifies the request's *tool catalogue* on one tier, and
    # these are the spellings it wants. ``None`` -- every profile but the two
    # OpenCode ones -- means the tool names the client wrote go on the wire as
    # the client wrote them, which is what every release before 7.28.0 sent to
    # every host on every surface.
    #
    # A field rather than a branch, and declared next to the tool-name ceiling
    # above because it is the same kind of statement: "what this deployment
    # does to a body". The scope inside it is data too -- a free tag, an
    # operator's roster, a published price of zero -- so no model name appears
    # in any decision this profile drives. See
    # ``openai_chat/opencode_catalogue.py`` for the measurements.
    free_tier_tool_catalogue: FreeTierToolCatalogue | None = None
    # Which door each *upstream* of a multi-surface marketplace is behind, as
    # ``(prefix, surface)`` pairs: the first segment of a model id names the
    # upstream (``cc`` in ``cc/claude-opus-4-6``), and the marketplace serves
    # that upstream natively on one door. Consulted after the operator's pin,
    # a learned fact and the vendor registry, before
    # ``no_information_surface`` -- so a pin on the Models page always wins.
    # Empty -- every profile but InferHub's -- means the rung is never read
    # and the resolver answers exactly what it always did. Data, never a
    # model-name branch: the prefix is the marketplace's own namespace.
    surface_by_upstream: tuple[tuple[str, ResponseSurface], ...] = ()
    # The price marketplace this host is (``config/marketplaces.py``,
    # 7.109.0): how it takes a ceiling, what its refusal looks like, what its
    # reported cost means. ``None`` -- every profile but InferHub's -- means
    # no marketplace code runs for this host at all: no profile is looked up,
    # no header is added, no error is read differently, no cost is read
    # differently. The ``client_identity`` rule, for the same reason.
    marketplace: MarketplaceDialect | None = None
    # Whether this host's *Messages* door mints and checks signatures on the
    # thinking blocks it returns (8.12.2). ``True`` -- every profile but one --
    # is Anthropic's own rule and the behaviour every release before 8.12.2
    # had on every door: a ``thinking`` block with no signature cannot be the
    # host's, so it is left out of the history, and a tool follow-up whose
    # thinking was left out goes without the ``thinking`` field.
    #
    # OpenCode Go declares ``False`` because it was measured: of 16,783
    # ``/messages`` responses, 3,439 tallied a ``thinking`` channel and 28
    # tallied a ``signature`` beside it. Applying Anthropic's rule there
    # labelled the host's own reasoning foreign, dropped it, and then asked
    # for no reasoning on the next turn *because* it had dropped it -- 4,434
    # requests with no ``thinking`` field, 76.9 % of the turns that followed a
    # visible-thinking turn, against 11.8 % otherwise.
    #
    # A field on the profile rather than a check on the provider id, exactly
    # as ``response_surfaces`` and ``optimistic_first_try`` above are: "this
    # deployment answers Anthropic's protocol without Anthropic's signature
    # rule" is a property of a host, and the day another one does, it declares
    # it here instead of somebody adding a second name to an ``if``. It says
    # nothing about Chat Completions or Responses, which have no signature
    # concept at all.
    messages_signs_thinking: bool = True
    #: Whether this host's *Messages* door needs a ``tool_reference`` block
    #: inside a tool result replaced by text (8.85.2). ``False`` -- every
    #: profile but Command Code's -- forwards the client's block unchanged.
    #: Command Code's validator refuses the reference itself: a clean user turn
    #: whose ``tool_result`` carries one is answered ``400 Invalid input at
    #: messages.N.content`` (reproduced live on that door by a third party,
    #: 2026-11-26: references only -> 400, references replaced by text -> 200),
    #: and on this machine 29 of 29 Messages-door failures carried a
    #: ``ToolSearch`` follow-up against 17 of 17 successes without one.
    #:
    #: A field on the profile rather than a check on the provider id, exactly
    #: as ``messages_signs_thinking`` above: "this host's validator refuses a
    #: block Anthropic defines" is a property of a host, and the day another
    #: one does, it declares it here. It says nothing about Chat Completions or
    #: Responses, whose builders never see this field.
    messages_convert_tool_references: bool = False
    #: Whether this host's *Messages* door needs a user turn that mixes
    #: ``tool_result`` blocks with other blocks split into two consecutive user
    #: messages (8.85.2). ``False`` -- every profile but Command Code's --
    #: forwards the client's turn structure unchanged.
    #:
    #: The split is a stable partition (all tool results first, then every
    #: other block, both in original order), which is the order Anthropic's own
    #: tool-use guide states and what Anthropic combines back into one turn;
    #: it changes no block and adds exactly one ``{"role": "user"}`` wrapper.
    #: Command Code's validator rejected the mixed form in every recorded
    #: attempt; the trailing text it carries is perfectly confounded in this
    #: log with the ``tool_reference`` above, so both declarations ship
    #: together and either may prove redundant.
    messages_split_mixed_tool_turns: bool = False
    #: Whether this host's *Messages* SSE stream parses ``<think>...</think>``
    #: tags out of ``text_delta`` into ``thinking_delta`` blocks. ``True`` --
    #: every OpenAI-compatible gateway profile -- aligns non-Anthropic
    #: ``/messages`` doors with Chat Completions and Responses, while native
    #: ``AnthropicProvider`` / ``AnthropicOAuthProvider`` and Command Code's
    #: Claude delegate keep ``False`` so literal ``<think>`` in text stays text.
    messages_extract_think_tags: bool = True
    #: Declarative worker cache-affinity spec (``prompt_cache_key`` +
    #: ``x-affinity``). ``None`` -- every profile in ``OPENAI_CHAT_PROFILES``,
    #: including ``mistral_codestral``, ``opencode``, and
    #: ``GENERIC_OPENAI_PROFILE`` -- emits neither header nor body key.
    cache_affinity: CacheAffinitySpec | None = None
    #: Declarative provider session-identity header (8.88.0), separate from
    #: :attr:`cache_affinity`. ``None`` -- every profile but Command Code's --
    #: sends no session header and no body field for it.
    session_identity: SessionIdentitySpec | None = None
    #: Optional predicate identifying models on a hybrid provider (like
    #: ``commandcode``) that are delegated to a separate native protocol
    #: adapter rather than routed through ``OpenAIChatProvider`` surfaces.
    surface_excluded_model: Callable[[str], bool] | None = None

    @property
    def provider_name(self) -> str:
        return self.request_policy.provider_name

    @property
    def tool_schema_dialect(self) -> ToolSchemaDialect:
        """The dialect this host's Responses tools are swept with. Never absent."""

        if self.responses_tool_schema_dialect is not None:
            return self.responses_tool_schema_dialect
        return RESPONSES_TOOL_SCHEMA_DIALECT

    def base_url(self, configured: str) -> str:
        return openai_v1_base_url(configured) if self.normalize_base_url else configured

    def reasoning_delta_with_field(
        self, delta: Any
    ) -> tuple[ReasoningWireField | None, str | None]:
        """Return ``(actual_wire_field, reasoning_text)`` from a stream delta."""
        primary = self.reasoning_delta_field
        value = _delta_str_field(delta, primary)
        if value:
            return primary, value
        fallback = self.reasoning_delta_fallback_field
        fallback_value: str | None = None
        if fallback is not None:
            fallback_value = _delta_str_field(delta, fallback)
            if fallback_value:
                return fallback, fallback_value
        alternate: ReasoningWireField = (
            "reasoning" if primary == "reasoning_content" else "reasoning_content"
        )
        if alternate != fallback:
            alt_value = _delta_str_field(delta, alternate)
            if alt_value:
                return alternate, alt_value
        if value is not None:
            return primary, value
        if fallback is not None and fallback_value is not None:
            return fallback, fallback_value
        return None, None

    def reasoning_delta(self, delta: Any) -> str | None:
        return self.reasoning_delta_with_field(delta)[1]

    def apply_reasoning(
        self,
        body: dict[str, Any],
        _request: MessagesRequest,
        policy: ReasoningPolicy,
    ) -> None:
        self.reasoning.encode(body, policy)

    @property
    def request_postprocessors(self) -> tuple[OpenAIChatPostprocessor, ...]:
        return (*self.postprocessors, self.apply_reasoning)


def _apply_cohere_request_quirks(
    body: dict[str, Any], request: MessagesRequest, _policy: ReasoningPolicy
) -> None:
    _merge_allowed_cohere_extra_body(body, request.extra_body)


_COHERE_EXTRA_BODY_KEYS = frozenset(
    {
        "frequency_penalty",
        "presence_penalty",
        "response_format",
        "seed",
    }
)


def _merge_allowed_cohere_extra_body(body: dict[str, Any], extra_body: Any) -> None:
    if extra_body in (None, {}):
        return
    if not isinstance(extra_body, Mapping):
        raise InvalidRequestError("Cohere extra_body must be an object when provided.")

    unsupported = sorted(
        str(key) for key in extra_body if key not in _COHERE_EXTRA_BODY_KEYS
    )
    if unsupported:
        raise InvalidRequestError(
            "Cohere extra_body supports only these keys: "
            f"{sorted(_COHERE_EXTRA_BODY_KEYS)}. Unsupported: {unsupported}"
        )
    body.update({str(key): deepcopy(value) for key, value in extra_body.items()})


def _policy(
    provider_name: str,
    replay: ReasoningReplayMode,
    **kwargs: Any,
) -> OpenAIChatRequestPolicy:
    return OpenAIChatRequestPolicy(
        provider_name=provider_name,
        reasoning_replay=replay,
        **kwargs,
    )


# Every profile here speaks OpenAI Chat Completions, so every one declares a
# reasoning dialect. ``OPENAI_STANDARD_REASONING`` is the default: the field
# the API itself defines, over the four rungs every implementation has had.
# A profile names its own encoder only where the host was *probed* speaking
# something else -- a ``thinking`` object, a chat-template flag, a wider enum.
# What a *model* supports is not this file's business: the per-model capability
# gate decides whether the declared field is sent at all, which is why the
# 5.70.0 audit's "one encoder cannot be right for a mixed roster" verdicts are
# gone -- that objection was always about models, and models now have their own
# answer. A host that refuses the field says so with a 400, and
# ``reasoning_reject.py`` remembers it per model.
OPENAI_CHAT_PROFILES: dict[str, OpenAIChatProfile] = {
    "mistral_codestral": OpenAIChatProfile(
        _policy(
            "CODESTRAL",
            ReasoningReplayMode.THINK_TAGS,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
        ),
        OPENAI_STANDARD_REASONING,
    ),
    # 2026-08-29: WIRED. OpenCode Zen reasons by default -- 12,068 of 47,152
    # logged requests carried thinking while this profile sent nothing -- which
    # is why it looked healthy. It was not: the gateway *does* parse
    # ``reasoning_effort``, so a client asking for a particular effort, or for
    # reasoning OFF, was silently ignored. A deliberately invalid value is
    # rejected with the enum spelled out, identically across five models on two
    # different upstream stacks: "reasoning_effort: Invalid option: expected one
    # of max|xhigh|high|medium|low|minimal|none". That is exactly FCC's own
    # effort ladder plus a "none" rung, so the mapping is 1:1 and OFF has a real
    # wire value. A top-level ``reasoning`` object, a ``thinking`` object and
    # ``chat_template_kwargs`` are all accepted and silently discarded -- a
    # deliberately invalid ``reasoning: {"effort": "bogus_value"}`` still
    # returns 200 -- so none of those is the dialect.
    "opencode": OpenAIChatProfile(
        _policy(
            "OPENCODE",
            # Reasoning arrives as ``reasoning_content`` deltas, never as
            # ``<think>`` tags in ``content``, so assistant history is replayed
            # through the field it was received on. Probed: an assistant turn
            # carrying ``reasoning_content`` is accepted (HTTP 200).
            ReasoningReplayMode.REASONING_CONTENT,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
        ),
        # No ``enabled_value``, and that is a *finding*, not an omission --
        # OpenCode is the exact inverse of Command Code. A live A/B on
        # 2026-08-29 (identical prompt, ``max_tokens: 3000``, ``hy3-free``):
        #
        #     bare (no reasoning_effort)  HTTP 200  reasoning_tokens=3000
        #     reasoning_effort: "max"     HTTP 200  reasoning_tokens=903
        #     reasoning_effort: "minimal" HTTP 200  reasoning_tokens=836
        #     reasoning_effort: "none"    HTTP 200  reasoning_tokens=0
        #
        # so naming any rung here really does reduce reasoning, and inventing
        # an on-value for a policy that named no level would cost thinking.
        # Worse, the enum is validated by the *gateway* but forwarded to the
        # *model*: ``mimo-v2.5-free`` answers HTTP 400 "Upstream request
        # failed: [400] Invalid request parameters" to every rung, valid ones
        # included, while a bare request returns 200 and reasons. So the field
        # is safe only where per-model capability says the model has effort
        # control -- which is exactly the gate that already stands in front of
        # it, and the reason this profile must not gain a value it would send
        # unconditionally.
        NamedEffortReasoning(_ALL_EFFORTS, disabled_value="none"),
        client_identity=OPENCODE_CLIENT_IDENTITY,
        # Zen is a front door onto four APIs, and its own registry says which
        # one each model is behind. Two of the seven free models it lists today
        # -- both Muse Spark contributor models -- are Responses-only, which is
        # why every request MCC made to them before 6.74.0 came back a bare
        # HTTP 500 (CONFIRMED 2026-09-11: the same model, key and headers, 500
        # on /chat/completions and 200 on /responses minutes apart).
        # Messages joins the declaration in 7.13.0. Zen publishes
        # ``@ai-sdk/anthropic`` for twenty of the models in its registry, and
        # until now every one of them resolved to UNSERVABLE and was listed
        # with that reason; ``providers/anthropic_messages/`` already spoke the
        # protocol, so wiring it was a re-point, not a third adapter. No free
        # model is on that surface today -- see
        # ``openai_chat/messages_transport.py`` -- so nothing about the
        # servable roster changes yet; what changes is that it will not need a
        # release when one returns.
        response_surfaces=(
            ResponseSurface.CHAT_COMPLETIONS,
            ResponseSurface.RESPONSES,
            ResponseSurface.MESSAGES,
        ),
        surface_registry_provider=OPENCODE_REGISTRY_PROVIDER,
        # Chat Completions, and the count is the argument. Of the seven free
        # models Zen lists today five are on Chat Completions and two -- both
        # Muse Spark contributor models -- are on Responses, and the paid
        # roster spreads across all three. So the first door to knock on when
        # nobody knows is the one most of the roster is behind, and the two
        # that are not are carried by the surface rung in ``provider.py``: a
        # bare 500 on the wrong door is probed, proved and written down as a
        # learned fact within the same request. Measured against a fake Zen on
        # 2026-09-20 with no models.dev cache at all: a Responses-only model
        # answered 200 through the rung and its second request went straight
        # to ``/responses``, while a chat-only model was served on the first
        # call with no probe at all. Declaring ``responses`` here would invert
        # that -- five models paying a probe so two need not.
        no_information_surface=ResponseSurface.CHAT_COMPLETIONS,
        responses_tool_name_max_length=OPENAI_TOOL_NAME_MAX_LENGTH,
        free_tier_tool_catalogue=OPENCODE_FREE_TIER_CATALOGUE,
        # 7.114.0: the nine ``@ai-sdk/google`` models in Zen's registry are
        # declared on an API this build cannot speak, and until now that was
        # read as "unusable" and refused before any call. The vendor's
        # statement is still honoured -- that door is never dialled -- but the
        # host is now asked, with one probe, whether it also serves the model
        # on a door MCC does speak. Nothing is hidden: the row keeps the
        # vendor's reason until a probe has actually answered.
        optimistic_first_try=True,
        # Third-party ``/messages`` gateway: keep unsigned thinking unless the
        # host refuses a replayed block (recorded per model in
        # ``FACT_HISTORY_THINKING_REJECTED``).
        messages_signs_thinking=False,
    ),
    "opencode_go": OpenAIChatProfile(
        _policy(
            "OPENCODE_GO",
            ReasoningReplayMode.REASONING_CONTENT,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
        ),
        NamedEffortReasoning(_OPENCODE_GO_EFFORTS),
        client_identity=OPENCODE_CLIENT_IDENTITY,
        # The Go endpoint is the same vendor and the same credential as Zen, and
        # a different registry. models.dev files it under ``opencode-go``, whose
        # 37 models overlap Zen's 130 in 21 ids -- so before 7.113.5, while this
        # profile pointed at Zen's bucket, every Go-only id was looked up in a
        # roster that does not carry it, missed, and fell to the floor below.
        # Nothing about this host was measured -- the subscription behind this
        # machine's key is out of credit and answers 401 to everything -- which
        # is exactly why the registry is only the *first* source: a Go model
        # whose surface the registry gets wrong is corrected by one probe and
        # remembered, without a release.
        response_surfaces=(
            ResponseSurface.CHAT_COMPLETIONS,
            ResponseSurface.RESPONSES,
            ResponseSurface.MESSAGES,
        ),
        surface_registry_provider=OPENCODE_GO_REGISTRY_PROVIDER,
        # The same door as Zen, and for the same reason: the floor is what a
        # model gets when nobody -- not the registry, not a probe -- has said
        # anything, and Chat Completions is where most of either roster sits.
        # Nothing about this host has been measured, which is precisely when a
        # default should be the surface the rung can correct in one probe rather
        # than a guess that reroutes every model at once.
        no_information_surface=ResponseSurface.CHAT_COMPLETIONS,
        responses_tool_name_max_length=OPENAI_TOOL_NAME_MAX_LENGTH,
        free_tier_tool_catalogue=OPENCODE_FREE_TIER_CATALOGUE,
        # 7.114.0: the one model on this fleet with a measured multi-door set.
        # Two calls on ``/responses`` and two on ``/messages`` each answered
        # 200 with a real tool call on 2026-10-29; Chat Completions is in the
        # set because every request before that measurement was served on it.
        # ``muse-spark-1.2-contributor`` is deliberately absent -- it was never
        # measured, so it keeps the Responses door its registry publishes.
        measured_surfaces=(("muse-spark-1.3-contributor", MUSE_SPARK_GO_MEASURED),),
        # The same opt-in as Zen, for the same reason: this host's two
        # ``@ai-sdk/google`` models are probed on first use instead of
        # refused.
        optimistic_first_try=True,
        # Measured, not assumed (8.12.2): Go's ``/messages`` door tallied a
        # ``signature`` beside 28 of the 3,439 responses that carried a
        # ``thinking`` channel, across 16,783 requests on 2026-11-01..03. It
        # speaks Anthropic's protocol and does not sign, so Anthropic's
        # signature rule must not be applied to its own thinking.
        messages_signs_thinking=False,
    ),
    "vercel": OpenAIChatProfile(
        _policy(
            "VERCEL",
            ReasoningReplayMode.THINK_TAGS,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
        ),
        ReasoningObject(_ALL_EFFORTS),
    ),
    "huggingface": OpenAIChatProfile(
        _policy(
            "HUGGINGFACE",
            ReasoningReplayMode.DISABLED,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
        ),
        OPENAI_STANDARD_REASONING,
    ),
    "cohere": OpenAIChatProfile(
        _policy(
            "COHERE",
            ReasoningReplayMode.REASONING_CONTENT,
            strip_message_names=True,
            unsupported_body_keys=frozenset(
                {
                    "audio",
                    "logit_bias",
                    "metadata",
                    "modalities",
                    "n",
                    "parallel_tool_calls",
                    "prediction",
                    "service_tier",
                    "store",
                    "top_logprobs",
                }
            ),
        ),
        # Cohere documents ``thinking.type`` and ``thinking.token_budget`` as
        # its reasoning controls and publishes no effort vocabulary at all
        # (https://docs.cohere.com/docs/reasoning), so there is one on-value to
        # send and no scale to map onto. The clamp from a lower effort is
        # performed and recorded by capability gating against this encoder's
        # declared dialect (one rung, "high") rather than disappearing here.
        NamedEffortReasoning(
            tuple((effort, "high") for effort in ReasoningEffort),
            disabled_value="none",
            enabled_value="high",
        ),
        postprocessors=(_apply_cohere_request_quirks,),
    ),
    "wafer": OpenAIChatProfile(
        _policy(
            "WAFER",
            ReasoningReplayMode.REASONING_CONTENT,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
            default_max_tokens=ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
        ),
        NamedEffortReasoning(
            _LOW_TO_MAX,
            disabled_value="none",
            enabled_value="high",
        ),
    ),
    "kimi": OpenAIChatProfile(
        _policy(
            "KIMI",
            ReasoningReplayMode.REASONING_CONTENT,
            reject_extra_body_message=(
                "Kimi Chat Completions API does not support caller extra_body on requests."
            ),
            default_max_tokens=ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
        ),
        ThinkingObjectReasoning(
            enabled={"type": "enabled"},
            disabled={"type": "disabled"},
        ),
    ),
    "kimi_coding": OpenAIChatProfile(
        _policy(
            "KIMI_CODING",
            ReasoningReplayMode.REASONING_CONTENT,
            reject_extra_body_message=(
                "Kimi For Coding API does not support caller extra_body on requests."
            ),
            default_max_tokens=ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
        ),
        OPENAI_STANDARD_REASONING,
    ),
    "minimax": OpenAIChatProfile(
        _policy(
            "MINIMAX",
            ReasoningReplayMode.REASONING_CONTENT,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
            default_max_tokens=ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
            max_tokens_field="max_completion_tokens",
        ),
        SPLIT_REASONING_OUTPUT,
    ),
    "cerebras": OpenAIChatProfile(
        _policy(
            "CEREBRAS",
            ReasoningReplayMode.THINK_TAGS,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
            max_tokens_field="max_completion_tokens",
        ),
        NamedEffortReasoning(
            _LOW_MEDIUM_HIGH,
            disabled_value="none",
            enabled_value="medium",
        ),
        reasoning_delta_field="reasoning",
    ),
    "groq": OpenAIChatProfile(
        _policy(
            "GROQ",
            ReasoningReplayMode.REASONING_CONTENT,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
            max_tokens_field="max_completion_tokens",
            strip_message_names=True,
            unsupported_body_keys=frozenset({"logprobs", "logit_bias", "top_logprobs"}),
            normalize_n_to_one=True,
        ),
        NamedEffortReasoning(
            _LOW_MEDIUM_HIGH,
            disabled_value="none",
            enabled_value="medium",
        ),
    ),
    "sambanova": OpenAIChatProfile(
        _policy(
            "SAMBANOVA",
            ReasoningReplayMode.REASONING_CONTENT,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
        ),
        NamedEffortReasoning(
            _LOW_MEDIUM_HIGH,
            enabled_value="medium",
        ),
    ),
    "fireworks": OpenAIChatProfile(
        _policy(
            "FIREWORKS",
            ReasoningReplayMode.REASONING_CONTENT,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
            default_max_tokens=ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
        ),
        EffortOrThinkingBudgetReasoning(
            (
                (ReasoningEffort.MINIMAL, "low"),
                (ReasoningEffort.LOW, "low"),
                (ReasoningEffort.MEDIUM, "medium"),
                (ReasoningEffort.HIGH, "high"),
                (ReasoningEffort.XHIGH, "high"),
                (ReasoningEffort.MAX, "high"),
            ),
            enabled_value="high",
        ),
    ),
    "novita": OpenAIChatProfile(
        _policy(
            "NOVITA",
            ReasoningReplayMode.THINK_TAGS,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
        ),
        OPENAI_STANDARD_REASONING,
    ),
    "cline": OpenAIChatProfile(
        _policy(
            "CLINE",
            ReasoningReplayMode.DISABLED,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
            reasoning_details_source=assistant_reasoning_details,
        ),
        OPENAI_STANDARD_REASONING,
        model_listing=OpenAIModelListing(
            path="/ai/cline/recommended-models",
            collection_field="clinePass",
        ),
        reasoning_delta_field="reasoning",
        structured_reasoning_details=True,
    ),
    "zai": OpenAIChatProfile(
        _policy(
            "ZAI",
            ReasoningReplayMode.REASONING_CONTENT,
            reject_extra_body_message=(
                "Z.ai Chat Completions API does not support caller extra_body on requests."
            ),
            default_max_tokens=ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
        ),
        ThinkingObjectReasoning(
            enabled={"type": "enabled", "clear_thinking": False},
            disabled={"type": "disabled"},
        ),
    ),
    # TODO(probe): DashScope again -- ``enable_thinking`` rather than an
    # effort enum. See the ``alibaba`` note below.
    "qwencloud": OpenAIChatProfile(
        _policy(
            "QWENCLOUD",
            ReasoningReplayMode.REASONING_CONTENT,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
            default_max_tokens=ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
        ),
        OPENAI_STANDARD_REASONING,
    ),
    "qwencloud_coding": OpenAIChatProfile(
        _policy(
            "QWENCLOUD_CODING",
            ReasoningReplayMode.REASONING_CONTENT,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
        ),
        OPENAI_STANDARD_REASONING,
    ),
    "xai": OpenAIChatProfile(
        _policy(
            "XAI",
            ReasoningReplayMode.REASONING_CONTENT,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
            default_max_tokens=ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
        ),
        OPENAI_STANDARD_REASONING,
        model_listing=OpenAIModelListing(
            path="/language-models",
            collection_field="models",
            aliases_field="aliases",
            supplementary_listings=(
                OpenAIModelListing(
                    path="/image-generation-models",
                    collection_field="models",
                    aliases_field="aliases",
                    default_declared_modalities=(("text",), ("image",)),
                    default_model_type="image_generation",
                ),
                OpenAIModelListing(
                    path="/video-generation-models",
                    collection_field="models",
                    aliases_field="aliases",
                    default_declared_modalities=(("text",), ("video",)),
                    default_model_type="video_generation",
                ),
            ),
        ),
    ),
    "together": OpenAIChatProfile(
        _policy(
            "TOGETHER",
            ReasoningReplayMode.REASONING,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
            default_max_tokens=ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
        ),
        OPENAI_STANDARD_REASONING,
        model_listing=OpenAIModelListing(
            path="/models",
            collection_field=None,
        ),
        reasoning_delta_field="reasoning",
    ),
    "deepinfra": OpenAIChatProfile(
        _policy(
            "DEEPINFRA",
            ReasoningReplayMode.REASONING_CONTENT,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
            default_max_tokens=ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
        ),
        NamedEffortReasoning(
            _ALL_EFFORTS,
            disabled_value="none",
            enabled_value="high",
            use_extra_body=True,
        ),
        model_listing=OpenAIModelListing(
            path="https://api.deepinfra.com/models/list",
            collection_field=None,
            id_field="model_name",
            required_null_field="deprecated",
            tags_field="tags",
            non_thinking_tag="non-reasoning",
        ),
    ),
    # TODO(probe): SiliconFlow's native control is a numeric
    # ``thinking_budget`` (models.dev states a 128..32768 range on 19 of its
    # 24 reasoning rows, and no effort vocabulary at all). No encoder emits a
    # bare top-level numeric budget under that name yet; the standard field
    # below is a strictly better starting point than nothing.
    "siliconflow": OpenAIChatProfile(
        _policy(
            "SILICONFLOW",
            ReasoningReplayMode.REASONING_CONTENT,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
            default_max_tokens=ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
        ),
        OPENAI_STANDARD_REASONING,
        model_listing=OpenAIModelListing(
            path="/models",
            query_params=(("sub_type", "chat"),),
            supplementary_listings=(
                OpenAIModelListing(
                    path="/models",
                    query_params=(("sub_type", "text-to-image"),),
                    default_declared_modalities=(("text",), ("image",)),
                    default_model_type="text-to-image",
                ),
                OpenAIModelListing(
                    path="/models",
                    query_params=(("sub_type", "audio"),),
                    default_model_type="audio",
                ),
                OpenAIModelListing(
                    path="/models",
                    query_params=(("sub_type", "text-to-video"),),
                    default_declared_modalities=(("text",), ("video",)),
                    default_model_type="text-to-video",
                ),
                OpenAIModelListing(
                    path="/models",
                    query_params=(("sub_type", "embedding"),),
                    default_model_type="embedding",
                ),
                OpenAIModelListing(
                    path="/models",
                    query_params=(("sub_type", "rerank"),),
                    default_model_type="rerank",
                ),
                OpenAIModelListing(
                    path="/models",
                    query_params=(("sub_type", "image-to-image"),),
                    default_declared_modalities=(("image", "text"), ("image",)),
                    default_model_type="image-to-image",
                ),
            ),
        ),
    ),
    "nebius": OpenAIChatProfile(
        _policy(
            "NEBIUS",
            ReasoningReplayMode.REASONING_CONTENT,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
            default_max_tokens=ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
        ),
        NamedEffortReasoning(
            _MINIMAL_TO_XHIGH,
            disabled_value="none",
            enabled_value="xhigh",
        ),
        model_listing=OpenAIModelListing(
            path="/models",
            query_params=(("verbose", "true"),),
        ),
    ),
    "chutes": OpenAIChatProfile(
        _policy(
            "CHUTES",
            ReasoningReplayMode.DISABLED,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
            default_max_tokens=ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
        ),
        OPENAI_STANDARD_REASONING,
        model_listing=OpenAIModelListing(
            path="/models",
            tags_field="supported_features",
        ),
    ),
    "featherless": OpenAIChatProfile(
        _policy(
            "FEATHERLESS",
            ReasoningReplayMode.REASONING_CONTENT,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
            default_max_tokens=ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
        ),
        ChatTemplateReasoning(field="enable_thinking"),
        model_listing=OpenAIModelListing(
            path="/models",
            query_params=(
                ("capabilities", "chat,tool-use"),
                ("available_on_current_plan", "true"),
                ("status", "active"),
                ("per_page", "1000"),
            ),
            required_path_values=(
                (("features", "tool_use"), (True,)),
                (("is_gated",), (False,)),
                (("available_on_current_plan",), (True,)),
            ),
            pagination=OpenAIModelPagination(),
        ),
    ),
    # Agnes AI's page documents ``chat_template_kwargs.enable_thinking``, and
    # this profile used to send it. The host in front of the models is a
    # LiteLLM proxy over SGLang, and it was *probed* speaking
    # ``reasoning_effort``: on 2026-09-22 a bad value came back as a 400 naming
    # ``none|low|medium|high|max``, and 44,182 request bodies since then went
    # out with ``reasoning_effort: "max"`` through a custom provider on this
    # same base URL, with no rejection; reasoning came back on 41,500 of its
    # 41,504 successes. So
    # the built-in now sends exactly those bytes: the same effort table the
    # custom provider learned, ``none`` for OFF, and the same ``<think>``
    # replay. On 2026-09-26 ``reasoning_effort: "none"`` answered 200 with no
    # reasoning, and a bogus value was refused with the full SGLang literal.
    "agnes": OpenAIChatProfile(
        _policy(
            "AGNES",
            ReasoningReplayMode.THINK_TAGS,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
            default_max_tokens=ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
        ),
        NamedEffortReasoning(_AGNES_EFFORTS, disabled_value="none"),
    ),
    "wandb": OpenAIChatProfile(
        _policy(
            "WANDB",
            ReasoningReplayMode.DISABLED,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
            default_max_tokens=ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
            max_tokens_field="max_completion_tokens",
        ),
        ChatTemplateReasoning(field="enable_thinking"),
        reasoning_delta_field="reasoning",
    ),
    "zenmux": OpenAIChatProfile(
        _policy(
            "ZENMUX",
            ReasoningReplayMode.REASONING,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
            default_max_tokens=ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
            max_tokens_field="max_completion_tokens",
            reasoning_details_source=assistant_reasoning_details,
        ),
        ReasoningObject(_MINIMAL_TO_XHIGH),
        model_listing=OpenAIModelListing(
            thinking_boolean_path=("capabilities", "reasoning"),
        ),
        reasoning_delta_field="reasoning",
        reasoning_delta_fallback_field="reasoning_content",
        structured_reasoning_details=True,
    ),
    "bedrock": OpenAIChatProfile(
        _policy(
            "BEDROCK",
            ReasoningReplayMode.THINK_TAGS,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
        ),
        OPENAI_STANDARD_REASONING,
        normalize_base_url=True,
    ),
    "nararoute": OpenAIChatProfile(
        _policy(
            "NARAROUTE",
            ReasoningReplayMode.DISABLED,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
            default_max_tokens=ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
        ),
        NamedEffortReasoning(_LOW_MEDIUM_HIGH, enabled_value="medium"),
    ),
    # HyperCharm is the generic profile, deliberately: nothing about this host
    # asks for a bespoke one. ``/v1/models`` publishes no
    # ``supported_parameters``, so there is nothing to narrow the dialect with;
    # its per-model ``reasoning.effort_levels`` ladders differ model by model,
    # which is what the per-model capability gate in front of this encoder is
    # for, not what a provider-wide encoder can express. Reasoning arrives as
    # ``reasoning_content`` deltas (probed 2026-09-02), which is this file's
    # default. So: the standard ``reasoning_effort`` field, the reject-and-
    # remember net behind it, and the learned output cap.
    "hypercharm": OpenAIChatProfile(
        _policy(
            "HYPERCHARM",
            ReasoningReplayMode.DISABLED,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
            default_max_tokens=ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
        ),
        OPENAI_STANDARD_REASONING,
    ),
    # B.AI is a reseller over many vendors' models (its 429s name Tencent
    # Cloud and Zhipu), so what a model takes in ``reasoning_effort`` differs
    # model by model -- glm-5.3-flash takes ``low|high|max``, qwen took
    # ``xhigh`` -- and a host-wide probe on 2026-09-22 measured nothing. That
    # is the per-model gate's and reject-and-remember's job, not a
    # provider-wide table's. So this is the generic profile a custom provider
    # on https://api.b.ai/v1 runs on today, field for field (only the name in
    # log lines differs): ``<think>`` replay, the standard four-rung field, no
    # default output cap. ``tests/providers/test_bai.py`` pins the bodies equal.
    "bai": OpenAIChatProfile(
        _policy(
            "BAI",
            ReasoningReplayMode.THINK_TAGS,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
        ),
        OPENAI_STANDARD_REASONING,
        messages_signs_thinking=False,
    ),
    # InferHub (7.109.0): a price marketplace over pooled upstream
    # subscriptions, behind one key on three doors -- Chat Completions,
    # Anthropic Messages and Responses at api.inferhub.dev (RES §2.1). The
    # body is the generic custom-provider profile's, field for field
    # (``<think>`` replay until a probe says otherwise -- the user's Q13 --
    # the standard four-rung field, ``max_tokens``, which InferHub enforces
    # where it ignores ``max_completion_tokens``); what is InferHub's own is
    # declared beside it: the three doors, which upstream each door is native
    # for (Claude Code's ``cc`` on Messages keeps cache markers and signed
    # thinking; Codex's ``cx`` on Responses keeps instructions as instructions
    # -- the user's Q12), and the marketplace dialect that carries the price
    # ceiling. No reasoning-mode header is sent (Q14).
    "inferhub": OpenAIChatProfile(
        _policy(
            "INFERHUB",
            ReasoningReplayMode.THINK_TAGS,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
        ),
        OPENAI_STANDARD_REASONING,
        response_surfaces=(
            ResponseSurface.CHAT_COMPLETIONS,
            ResponseSurface.MESSAGES,
            ResponseSurface.RESPONSES,
        ),
        # InferHub translates every model on Chat Completions (RES §8.5).
        no_information_surface=ResponseSurface.CHAT_COMPLETIONS,
        surface_by_upstream=(
            ("cc", ResponseSurface.MESSAGES),
            ("cx", ResponseSurface.RESPONSES),
        ),
        marketplace=INFERHUB_MARKETPLACE,
        # Uniform across third-party ``MessagesTransport`` profiles: keep
        # unsigned thinking for non-signing models while strict Claude
        # upstreams retain signed blocks and auto-learn any 400 refusal.
        messages_signs_thinking=False,
    ),
    "tokenrouter": OpenAIChatProfile(
        _policy(
            "TOKENROUTER",
            ReasoningReplayMode.DISABLED,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
        ),
        OPENAI_STANDARD_REASONING,
    ),
    # Alibaba Model Studio speaks OpenAI Chat Completions and streams thinking
    # back as ``reasoning_content``, so reasoning is READ on the return path
    # regardless of what the request asks for.
    # TODO(probe): DashScope's own control is ``enable_thinking``, a toggle plus
    # a numeric budget rather than an effort enum, and the Coding Plan roster
    # proxies third-party models (GLM, Kimi, MiniMax) whose handling of it is
    # unchecked. A declared encoder for it is the right end state; the standard
    # field below is the interim, and ``extra_body`` still passes a user's own
    # control through verbatim.
    "alibaba": OpenAIChatProfile(
        _policy(
            "ALIBABA",
            ReasoningReplayMode.REASONING_CONTENT,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
        ),
        OPENAI_STANDARD_REASONING,
    ),
    "alibaba_cn": OpenAIChatProfile(
        _policy(
            "ALIBABA_CN",
            ReasoningReplayMode.REASONING_CONTENT,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
        ),
        OPENAI_STANDARD_REASONING,
    ),
    "alibaba_coding": OpenAIChatProfile(
        _policy(
            "ALIBABA_CODING",
            ReasoningReplayMode.REASONING_CONTENT,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
        ),
        OPENAI_STANDARD_REASONING,
    ),
    "alibaba_coding_cn": OpenAIChatProfile(
        _policy(
            "ALIBABA_CODING_CN",
            ReasoningReplayMode.REASONING_CONTENT,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
        ),
        OPENAI_STANDARD_REASONING,
    ),
    # Azure OpenAI addresses a *deployment*, and the deployment name is chosen
    # by the customer, so nothing in the request tells FCC whether it is talking
    # to a reasoning model. That is a per-model question with a per-model
    # answer now: the capability gate decides, and a deployment that refuses the
    # standard field answers with a 400 that is learned once.
    #
    # ``max_completion_tokens`` rather than ``max_tokens``: the o-series and
    # gpt-5 deployments reject the older field outright, and Azure accepts the
    # newer one across the Chat Completions models that support either.
    "azure_openai": OpenAIChatProfile(
        _policy(
            "AZURE_OPENAI",
            ReasoningReplayMode.THINK_TAGS,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
            max_tokens_field="max_completion_tokens",
            default_max_tokens=ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
        ),
        OPENAI_STANDARD_REASONING,
    ),
    "ollama_cloud": OpenAIChatProfile(
        _policy(
            "OLLAMA_CLOUD",
            ReasoningReplayMode.REASONING,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
            default_max_tokens=ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
        ),
        NamedEffortReasoning(
            _LOW_TO_MAX,
            disabled_value="none",
            enabled_value="high",
        ),
        reasoning_delta_field="reasoning",
    ),
    "llamacpp": OpenAIChatProfile(
        _policy(
            "LLAMACPP",
            ReasoningReplayMode.THINK_TAGS,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
            default_max_tokens=ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
        ),
        LLAMACPP_REASONING,
        normalize_base_url=True,
    ),
    "ollama": OpenAIChatProfile(
        _policy(
            "OLLAMA",
            ReasoningReplayMode.REASONING,
            include_extra_body=True,
            extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
            default_max_tokens=ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
        ),
        NamedEffortReasoning(
            _LOW_TO_MAX,
            disabled_value="none",
            enabled_value="high",
        ),
        normalize_base_url=True,
        reasoning_delta_field="reasoning",
    ),
}

# Fallback profile for dynamic custom providers: plain OpenAI-compatible Chat
# Completions with no provider-specific quirks.
# This profile backs every custom and dynamically configured provider, so the
# endpoint behind it is unknown by construction: it may be vLLM, llama.cpp, a
# corporate gateway or a vendor API. It gets the standard field like every
# other OpenAI-compatible host, because the alternative -- a hand-written
# verdict about an endpoint nobody can see -- is a guess either way, and this
# one is self-correcting: a gateway that refuses the field says so with a 400
# and is never asked again for that model. ``include_extra_body`` remains the
# escape hatch for a user who knows their endpoint's own control.
GENERIC_OPENAI_PROFILE = OpenAIChatProfile(
    _policy(
        "CUSTOM",
        ReasoningReplayMode.THINK_TAGS,
        include_extra_body=True,
        extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
    ),
    OPENAI_STANDARD_REASONING,
    messages_signs_thinking=False,
)


# Declarative profile shared by ``mistral`` and ``mistral_vibe`` (both live in
# ``_SPECIAL_PROVIDER_FACTORIES`` rather than ``OPENAI_CHAT_PROFILES`` because
# ``MistralProvider`` owns Mistral's native reasoning shape and stream
# normalisation). Kept beside ``OPENAI_CHAT_PROFILES`` so the Models page and
# ``POST /admin/api/model-admin/surface`` inspect the same single source of
# truth without importing ``providers.mistral`` (which would cycle).
#
# ``NO_REASONING`` is deliberate: ``MistralProvider`` applies its reasoning
# shape via ``apply_mistral_reasoning_request_shape`` inside
# ``_build_request_body`` rather than through ``_PROFILE.request_postprocessors``,
# and keeps the v7.58.0 standalone-profile replay baseline byte-identical.
MISTRAL_CHAT_PROFILE = OpenAIChatProfile(
    _policy(
        "MISTRAL",
        ReasoningReplayMode.REASONING_CONTENT,
        include_extra_body=True,
        extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
    ),
    NO_REASONING,
    response_surfaces=(
        ResponseSurface.CHAT_COMPLETIONS,
        ResponseSurface.RESPONSES,
    ),
    no_information_surface=ResponseSurface.CHAT_COMPLETIONS,
    cache_affinity=CacheAffinitySpec(
        header_name=CACHE_AFFINITY_HEADER_NAME,
        send_body_key=True,
        enabled=configured_mistral_prompt_cache_affinity,
    ),
)

# ``mistral_vibe``'s profile: ``MISTRAL_CHAT_PROFILE`` exactly, plus the
# opt-in client claim the Vibe CLI makes about itself (8.85.0). Every other
# field is inherited by construction rather than copied, so the two ids cannot
# drift the day the shared Mistral profile changes, and Studio's own profile
# object is untouched -- its bytes are the bytes it always sent.
#
# The claim is scoped to Chat Completions on purpose: the Vibe CLI only ever
# calls ``/v1/chat/completions``, and decision 6 of the 2026-12-04 investigation
# keeps the Responses door out of this PR entirely.
MISTRAL_VIBE_CHAT_PROFILE = replace(
    MISTRAL_CHAT_PROFILE,
    client_identity=MISTRAL_VIBE_CLIENT_IDENTITY,
    client_identity_surfaces=frozenset({ResponseSurface.CHAT_COMPLETIONS}),
)

_COMMANDCODE_EFFORTS = (
    # Command Code publishes no effort vocabulary of its own: every model row
    # in /v1/models carries a null ``supported_parameters``. The vocabulary
    # below is the one the gateway itself names when it rejects an unknown
    # value -- "Invalid option: expected one of low|medium|high|xhigh|max".
    (ReasoningEffort.MINIMAL, "low"),
    (ReasoningEffort.LOW, "low"),
    (ReasoningEffort.MEDIUM, "medium"),
    (ReasoningEffort.HIGH, "high"),
    (ReasoningEffort.XHIGH, "xhigh"),
    (ReasoningEffort.MAX, "max"),
)

# Declarative profile shared by ``CommandCodeProvider._openai`` and
# ``SPECIAL_SURFACE_PROFILES["commandcode"]``. Kept beside ``OPENAI_CHAT_PROFILES``
# so the Models page and surface admin routes inspect the same single source of
# truth without importing ``providers.commandcode`` (which would cycle).
#
# Live ``v8.40.0``-``v8.46.1`` captures proved Command Code streams
# ``delta.reasoning_content`` (2,035/2,035 vs 0 ``delta.reasoning``), so
# ``reasoning_replay=REASONING_CONTENT`` and ``reasoning_delta_field="reasoning_content"``
# are preserved. ``optimistic_first_try=False`` keeps cold starts without
# ``/models`` on ``CHAT_COMPLETIONS`` byte-identical, while multi-door models
# declaring ``("/chat/completions", "/messages", "/responses")`` in ``/models``
# route across all three doors (``MESSAGES -> RESPONSES -> CHAT_COMPLETIONS``
# for ``/v1/messages`` callers) and pure-``/messages`` / ``claude-*`` models
# remain on ``CommandCodeProvider._anthropic`` via ``surface_excluded_model``.
COMMANDCODE_CHAT_PROFILE = OpenAIChatProfile(
    _policy(
        "COMMANDCODE",
        ReasoningReplayMode.REASONING_CONTENT,
        include_extra_body=True,
        extra_body_validator=validate_extra_body_does_not_override_canonical_fields,
        # The one default-on clamp in the tree (decision of 2026-12-04): the
        # Chat schema documents ``stop`` as "up to 4 strings", so a longer
        # client list is cut to its first four and recorded on the request.
        # Every other profile leaves the field ``None`` and keeps today's
        # bytes; an operator opts a host in with the non-body
        # ``stop_sequence_limit`` key in ``model_overrides.json``.
        stop_sequence_limit=CHAT_STOP_SEQUENCE_LIMIT,
    ),
    NamedEffortReasoning(_COMMANDCODE_EFFORTS, enabled_value="max"),
    reasoning_delta_field="reasoning_content",
    reasoning_delta_fallback_field="reasoning",
    response_surfaces=(
        ResponseSurface.CHAT_COMPLETIONS,
        ResponseSurface.RESPONSES,
        ResponseSurface.MESSAGES,
    ),
    no_information_surface=ResponseSurface.CHAT_COMPLETIONS,
    optimistic_first_try=False,
    messages_signs_thinking=False,
    messages_extract_think_tags=True,
    # The two /messages normalisations (8.85.2): this door's validator refuses
    # a ``tool_reference`` block inside a tool result and the mixed tool-result
    # turn Claude Code writes beside it. Both are off on every other profile,
    # and both are read only by the Messages builder.
    messages_convert_tool_references=True,
    messages_split_mixed_tool_turns=True,
    # The vendor-required per-conversation session header (8.88.0, the one
    # default-ON outbound wire change of the 2026-12-19 affinity decisions):
    # Command Code's Provider API requires ``CommandCode-Session-Id`` on all
    # three doors from 2026-12-23 00:00 UTC. The value is the existing
    # restart-stable ``mcc-aff-...`` conversation digest (or a valid inbound
    # header the client sent); COMMANDCODE_SESSION_IDENTITY=false opts out.
    # Read per request, so a dashboard save reaches the next request.
    session_identity=SessionIdentitySpec(
        header_name=COMMANDCODE_SESSION_HEADER_NAME,
        enabled=configured_commandcode_session_identity,
    ),
    surface_excluded_model=is_commandcode_messages_model,
)

SPECIAL_SURFACE_PROFILES: dict[str, OpenAIChatProfile] = {
    "commandcode": COMMANDCODE_CHAT_PROFILE,
    "mistral": MISTRAL_CHAT_PROFILE,
    "mistral_vibe": MISTRAL_VIBE_CHAT_PROFILE,
}


def surface_profile_for(provider_id: str) -> OpenAIChatProfile | None:
    """Return the static OpenAI-chat surface profile for ``provider_id``, if any."""
    profile = OPENAI_CHAT_PROFILES.get(provider_id)
    if profile is not None:
        return profile
    return SPECIAL_SURFACE_PROFILES.get(provider_id)


def profile_with_cache_affinity(
    profile: OpenAIChatProfile,
    mode: str,
    *,
    header_name: str | None = None,
    body_key: str | None = None,
    session_header: str | None = None,
    incoming: bool = False,
) -> OpenAIChatProfile:
    """Return ``profile`` with cache affinity for ``mode``, or ``profile`` unchanged.

    ``header_name``, ``body_key`` and ``session_header`` (8.89.0) are the
    names the shared per-provider policy configures for a custom card; the
    defaults are the names every release since 8.29.0 wrote. ``incoming``
    (8.91.0) is the card's opt-in incoming client session preservation: off
    (the default), a generic ``session_header`` is MCC's restart-stable digest
    (``preserve_inbound=False``, ``last_resort_uuid=False``) and never forwards
    a client session id nor invents one; on, the session header and the
    affinity outputs carry the validated inbound id, falling back to the
    digest when it is unusable or absent.
    """
    spec = cache_affinity_spec_for_mode(
        mode, header_name=header_name, body_key=body_key, incoming=incoming
    )
    session: SessionIdentitySpec | None = (
        SessionIdentitySpec(
            header_name=session_header,
            preserve_inbound=False,
            last_resort_uuid=False,
            incoming=incoming,
        )
        if session_header
        else None
    )
    if spec is not None and session is not None:
        return replace(profile, cache_affinity=spec, session_identity=session)
    if spec is not None:
        return replace(profile, cache_affinity=spec)
    if session is not None:
        return replace(profile, session_identity=session)
    return profile
