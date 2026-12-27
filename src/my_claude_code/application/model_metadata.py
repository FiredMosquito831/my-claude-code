"""Application-owned model metadata."""

from dataclasses import dataclass, field, fields, is_dataclass
from datetime import date
from enum import Enum, StrEnum

from my_claude_code.core.reasoning import ReasoningEffort


class ModelListingProvenance(StrEnum):
    """Why one model id is in a provider's catalogue at all.

    Existence provenance, deliberately separate from the per-field
    :class:`~my_claude_code.core.model_ids.ResolutionTier` a capability value
    carries. The two answer different questions: the tier says where a
    *number* came from, this says why the row is on the page. A provider whose
    gateway publishes no ``/models`` has to answer the second question from
    somewhere, and the honest answer is not always the same rung.

    Ordered strongest-first, and that order is the merge order in
    :mod:`my_claude_code.providers.runtime.served_models`.
    """

    #: The provider's own ``/models`` endpoint answered.
    GATEWAY = "gateway"
    #: The backend's official client ships a catalogue, read from disk. No
    #: network, no credential, and it updates when the user updates that
    #: client.
    VENDOR_CLIENT = "vendor_client"
    #: This credential has already been served this id successfully. The
    #: strongest claim available offline: it is proof rather than a document.
    OBSERVED = "observed"
    #: A reference catalogue (models.dev) that describes the same vendor but
    #: not necessarily the same deployment.
    MODELS_DEV = "models_dev"
    #: LiteLLM's reference catalogue (``model_prices_and_context_window.json``)
    #: for an exact mapped ``litellm_provider`` (never prefix-guessed, IV.24).
    LITELLM = "litellm"
    #: A literal list compiled by hand. Nobody stands behind it; it exists so
    #: a fresh offline install has a non-empty picker.
    SEED = "seed"


#: Honest marker stamped on S4 catalog-only discovery rows so pickers and the
#: Models page never pretend an unprobed catalogue entry is confirmed on the
#: operator's API key (Obj 1 Q1=(a), IV.16, IV.24).
CATALOG_ONLY_NOTE = "catalog-only (unverified on your key)"

#: Provenance values representing external reference catalog discovery (S4)
#: rather than direct gateway/vendor/observed existence evidence (S1-S3).
CATALOG_DISCOVERY_PROVENANCE: frozenset[ModelListingProvenance] = frozenset(
    {
        ModelListingProvenance.MODELS_DEV,
        ModelListingProvenance.LITELLM,
    }
)


@dataclass(frozen=True, slots=True)
class ModelListingEvidence:
    """Why one model id is listed, and what its own catalogue said about it.

    Existence facts only. Nothing here is a capability, a limit or a price:
    those keep coming off the resolution ladder, whatever this says. A rung
    that can name a model but not measure it must be able to say so without
    smuggling a number in beside the name.

    ``retirement_at`` and ``replacement_model_id`` are the vendor's own words,
    stored verbatim as they were published. ``offered_by_default`` says the
    vendor's own catalogue offers this model by default; a model the vendor
    marked hidden does not reach a listing at all, so it never reaches this
    record either -- it stays routable, and this project's own visibility
    globs remain the operator's mechanism for hiding anything else.
    """

    provenance: ModelListingProvenance
    #: One sentence naming the source, for the admin page. Never a credential,
    #: never a token, never a path outside the vendor's own install.
    detail: str = ""
    #: The vendor's published retirement instant, verbatim. ``None`` means no
    #: retirement was published, never "not retired soon".
    retirement_at: str | None = None
    #: What the vendor says replaces this model once it retires.
    replacement_model_id: str | None = None
    #: ``True`` when the vendor's own catalogue offers the model by default.
    #: ``None`` when no source said either way -- which includes a vendor
    #: ``visibility`` value this build does not recognise, because unknown is
    #: not the same answer as "no".
    offered_by_default: bool | None = None


@dataclass(frozen=True, slots=True)
class ModelReasoningCapability:
    """What one model is known to support for reasoning/thinking control.

    Every field is ``None`` when models.dev (or a provider) has not stated an
    opinion, which is deliberately distinct from a value that states the
    model *lacks* the capability (e.g. ``can_reason=False``, or
    ``supports_effort_control=False``). A later PR that consumes this must be
    able to tell "known unsupported" from "unknown" so it only changes
    request-building behavior for capabilities it can actually confirm.

    The three ``supports_*_control`` booleans mirror the three
    ``reasoning_options`` entry types models.dev publishes (``effort``,
    ``toggle``, ``budget_tokens``) rather than a single enum/flag set, because
    a model can advertise more than one control style at once (e.g. both an
    effort enum and a raw token budget) and call sites care about each style
    independently (e.g. "can I send an effort string" vs "can I send a
    numeric budget").

    Three states must stay distinguishable, and every parser and merge here is
    written to preserve them:

    1. *unknown* -- no source had an opinion; every field is ``None``. The
       lookups return ``None`` in place of the whole object when not even the
       model was found.
    2. *known, no caller control* -- the model reasons but exposes no knob.
       models.dev spells this ``reasoning: true`` with ``reasoning_options:
       []`` (23% of its reasoning models), which parses to ``can_reason=True``
       with all three ``supports_*_control`` explicitly ``False``.
    3. *known, controllable* -- the usual effort/toggle/budget shapes.

    ``supported_efforts`` carries the same distinction one level down:
    ``None`` when no effort option was published at all, and an empty
    ``frozenset`` when one was published with no usable values.
    """

    can_reason: bool | None = None
    supports_effort_control: bool | None = None
    supports_toggle_control: bool | None = None
    supports_budget_control: bool | None = None
    # Populated only when ``supports_effort_control`` is True; the enum
    # values models.dev's ``effort`` values list maps onto, after dropping
    # any string that is not a member of ``ReasoningEffort`` (e.g. the stray
    # "default" value some entries carry). ``None`` means unknown; an empty
    # frozenset means the effort option is known to have no usable values.
    supported_efforts: frozenset[ReasoningEffort] | None = None
    # True only when the model cannot run with thinking disabled: an OFF
    # request is rewritten to the floor (lowest supported effort, or adaptive
    # when no vocabulary is known) instead, because the provider rejects
    # disabled thinking outright. ``None`` -- unknown -- must never change
    # behavior, exactly like every other field here. models.dev publishes no
    # such key on any of its 7,483 rows; OpenRouter-dialect gateways publish it
    # as ``reasoning.mandatory`` and that is the only source that populates it.
    mandatory: bool | None = None
    # Whether the model runs with thinking on unless the caller says otherwise.
    # Published by OpenRouter-dialect gateways as ``reasoning.default_enabled``
    # and by nothing else today. ``None`` -- unknown -- must never change
    # behavior; it is not the same as a known ``False``.
    #
    # Deliberately not consumed by gating. Every decision that could plausibly
    # read it is already answered better by a field that states the thing
    # directly: whether the model reasons is ``can_reason``, whether it can be
    # turned off is ``mandatory``, and whether a knob exists is the three
    # ``supports_*_control`` flags. The one remaining use -- emitting a
    # reasoning block because a model happens to default to thinking on --
    # would send reasoning nobody asked for, which is the opposite of what a
    # policy expressing no opinion means. Kept because it is real published
    # metadata surfaced in the admin model view, not because gating needs it.
    default_enabled: bool | None = None


@dataclass(frozen=True, slots=True)
class DeclaredModalities:
    """What a catalogue states a model accepts and produces (7.78.2).

    Both halves or neither: a model's *kind* -- chat, image, speech,
    transcription, video -- is read from the pair, and a value of this type
    exists only when a source stated both lists. Lower-case names as models.dev
    spells them (``text``, ``image``, ``audio``, ``video``, ``pdf``), sorted.
    """

    inputs: tuple[str, ...]
    outputs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ProviderModelDeclaration:
    """What the provider's own ``/models`` row states the model is (7.79.0).

    The words a provider publishes about a model's kind, kept as it published
    them: lower-cased, de-duplicated and sorted, nothing mapped or translated.
    ``None`` in any field means that row did not say -- or said it in a shape
    that could not be read, which is the same answer, because discovery must
    never start failing on a field nobody required.

    Read at the provider's own rung of the ladder (tier 1 or 2, exactly as
    every other field of :class:`ProviderModelInfo`). The three kind words are
    read by the kind ladder (7.80.0) and nothing else.

    Since 7.83.0 it also keeps the row's own numbers and flags for fields the
    record already carries -- context window, output limit, listed prices,
    reasoning and tool-call support. The listing parsers copy each one into the
    record's field of the same name wherever their own dialect left it unset,
    which is what makes the provider rung 1 of the ladder for those fields;
    models.dev only fills what is still unset after that. They are kept here
    as well because the record's own fields have models.dev merged into them
    by the discovery-time fill, which records no rung, and this is how the
    Models page can still say which of the two answered.

    Since 7.85.0 it keeps four display facts too -- the row's publication and
    retirement dates, its knowledge cutoff and its description -- which are the
    provider rung of the Models page's rows of the same names and are read by
    nothing else: no record field is filled from them.
    """

    #: Both halves from ONE row, or nothing: half a statement is not one, and
    #: a provider half paired with another source's half would be a pair no
    #: source ever stated.
    modalities: DeclaredModalities | None = None
    #: The provider's one-word model type -- Novita ``model_type`` ("chat"),
    #: Vercel ``type`` ("language", "image", "embedding" ...).
    model_type: str | None = None
    #: The endpoints the provider says serve this model -- Command Code
    #: ``supported_endpoints`` ("/chat/completions", "/messages"), Novita
    #: ``endpoints`` ("chat/completions", "anthropic", "responses").
    endpoints: tuple[str, ...] | None = None
    # -- 7.83.0: the row's own numbers and flags, appended so nothing above
    # -- moves. ``None`` everywhere means the row did not state it.
    #: The routed deployment's own context window, in tokens -- Novita
    #: ``context_size``, HyperCharm/Vercel ``context_window``, the OpenRouter
    #: dialect's ``top_provider.context_length``.
    context_length: int | None = None
    #: Its own ceiling on generated tokens -- ``max_output_tokens``, the
    #: OpenRouter dialect's ``top_provider.max_completion_tokens``, Vercel's
    #: ``max_tokens``.
    max_output_tokens: int | None = None
    #: Its own listed price per million uncached input tokens, in USD: the
    #: record's unit, whatever unit the row wrote it in.
    input_price: float | None = None
    #: The same for output tokens.
    output_price: float | None = None
    #: Whether the row states the model reasons. A capability WORD list (Novita
    #: ``features``, Vercel ``tags``) can only state ``True`` -- or ``False``
    #: through an explicit ``non-reasoning`` word -- because a word missing from
    #: a tag list is not a denial; an explicit boolean states either.
    reasoning: bool | None = None
    #: Whether the row states the model takes tool calls, under the same rule.
    tool_calls: bool | None = None
    #: Whether the row explicitly states the model reads images via a boolean
    #: capability flag (Mistral ``capabilities.vision``, HyperCharm
    #: ``capabilities.vision``). ``None`` when absent.
    vision: bool | None = None
    # -- 7.85.0: what the row says about the model beside its numbers, appended
    # -- so nothing above moves. Shown on the Models page; nothing routes, lists
    # -- or prices on any of them.
    #: The day the row says the model was published: Vercel's ``released``, or
    #: the list's ``created``/``created_at`` where that listing's values are
    #: real dates -- one value repeated on every row is a stamp of when the
    #: list was served, not a date about any model, and is never read. The
    #: OpenRouter dialect's ``created`` is the day OpenRouter listed the model
    #: and is never read as one either. ``YYYY-MM-DD`` for an epoch number;
    #: a published string verbatim.
    published_at: str | None = None
    #: The day the row says the model is retired from this list: the OpenRouter
    #: dialect's ``expiration_date``, Vercel's ``deprecated_at``. Verbatim, or
    #: ``YYYY-MM-DD`` for an epoch number.
    retires_at: str | None = None
    #: The row's own training-data cutoff, verbatim: the OpenRouter dialect's
    #: ``knowledge_cutoff``, Vercel's ``knowledge``.
    knowledge_cutoff: str | None = None
    #: The row's own one-paragraph description, verbatim (trimmed).
    description: str | None = None


#: The bare word a modality list uses for an image, and the MIME family the
#: OpenCode dialect uses instead. Both name an image; neither is a rewrite of
#: the other, which is why the declaration keeps the words as published.
IMAGE_MODALITY = "image"
IMAGE_MEDIA_TYPE_PREFIX = "image/"


def declared_accepts_images(declared: ProviderModelDeclaration | None) -> bool | None:
    """Whether the row's own input list names an image, or ``None`` (8.18.0).

    The provider's vocabulary is not one vocabulary: models.dev, OpenRouter,
    Novita, Nous and Kilo publish bare words (``image``), while OpenCode Zen
    and OpenCode Go publish MIME types (``image/gif``, ``image/jpeg``). Both
    name an image, and a reader that spoke only the bare word would make
    **88** OpenCode records blind -- every one of those models reads images.
    So the test is the word *or* its media family, and nothing else is
    rewritten: the declaration keeps the words the row published.

    A row that states no pair has said nothing -- ``None``, never ``False``.
    ``False`` is a real answer that routing acts on (it diverts the model's
    images and drops it out of the vision adapter chain), so it may only ever
    come from a row that published an input list with no image in it.

    It lives here rather than beside the parser that fills the field because
    the Models page has to read the same answer to badge it: two readers of one
    declaration is how a page and a route start disagreeing about one model.
    """

    if declared is None or declared.modalities is None:
        return None
    return any(
        word == IMAGE_MODALITY or word.startswith(IMAGE_MEDIA_TYPE_PREFIX)
        for word in declared.modalities.inputs
    )


type ModelDefaultParameterValue = str | int | float | bool
"""A scalar a provider may pin as a per-model default request parameter."""

type ModelDefaultParameters = tuple[tuple[str, ModelDefaultParameterValue], ...]
"""Provider-declared per-model default parameters, sorted by name.

A tuple of pairs rather than a mapping because :class:`ProviderModelInfo` is
hashable and lives in ``frozenset``s. Only scalar values are carried: every
pinned value observed upstream (``temperature``, ``top_p``, ``top_k``) is a
scalar, and a non-scalar default (an array such as ``stop``) is dropped rather
than encoded, because a partially-representable structure would be worse than
an absent one.
"""


@dataclass(frozen=True, slots=True)
class ProviderModelInfo:
    """Provider model metadata used to shape the application model catalog.

    Every optional field is ``None`` when the provider did not report it. That
    is deliberately distinct from a reported value that states the model lacks
    the capability (``supports_vision=False``) or has no such declaration
    (``default_parameters=()``). Consumers must only act on what a source
    actually stated.
    """

    model_id: str
    supports_thinking: bool | None = None
    # ``None`` means the provider does not report image support, which is not
    # the same as reporting that it has none: vision routing only diverts a
    # request when a model is known to lack it.
    supports_vision: bool | None = None
    context_length: int | None = None
    input_price: float | None = None
    output_price: float | None = None
    # The provider's own declared ceiling on generated tokens for this model
    # (OpenRouter dialect: ``top_provider.max_completion_tokens``). Distinct
    # from ``context_length``, which covers prompt plus completion. ``None``
    # means unreported; a non-positive upstream value is read as unreported
    # too, never as "this model can emit zero tokens".
    max_output_tokens: int | None = None
    # The complete ``supported_parameters`` list a gateway publishes, not just
    # the reasoning flag distilled from it. ``None`` means the provider did not
    # publish the list; an empty frozenset means it published an empty one.
    supported_parameters: frozenset[str] | None = None
    # Values the provider pins for this model and rejects being overridden
    # (observed live as ``400 top_p is immutable ... must be 0.95``).
    default_parameters: ModelDefaultParameters | None = None
    # Reasoning capability as the *provider* reports it, which outranks the
    # models.dev fallback field by field. ``None`` means the provider published
    # no reasoning block at all.
    reasoning_capability: ModelReasoningCapability | None = None
    # Why this id is in the catalogue at all, for providers that have to
    # answer that from something other than a gateway ``/models``. Never read
    # by routing and never consulted by the capability ladder: it is a
    # provenance record for the admin page and for the operator's own
    # judgement. ``None`` means nobody recorded one.
    listing: ModelListingEvidence | None = None
    # What the provider's own list row says this model is: its modalities, its
    # type word, its endpoint words, and (7.83.0) its own numbers and flags.
    # Appended last so no existing field moves. ``None`` means the row stated
    # nothing the reader keeps (or the record did not come from a row at all).
    # Nothing routes on it directly: routing reads the record's own fields
    # above, which the parsers fill from it at the provider rung.
    declared: ProviderModelDeclaration | None = None
    # The provider's own list row this record was read from, verbatim, as
    # compact JSON text (7.86.0). Every field the row publishes -- including
    # the ones no typed field above keeps -- for the Models page's
    # "Everything known" view and nothing else: nothing routes, lists, prices
    # or keys a cache on it. Outside equality and hashing, outside
    # :func:`canonical_model_info` and outside the stored catalogue document,
    # so two records that differ only here are the same record everywhere it
    # mattered before; the row is stored beside the catalogue instead
    # (``provider-rows``). ``None`` when the record did not come from a row.
    published_row: str | None = field(
        default=None,
        compare=False,
        hash=False,
        repr=False,
        metadata={"canonical": False, "document": False},
    )


@dataclass(frozen=True, slots=True)
class ProviderDiscoveryFailure:
    """Why one provider's model-list query failed, in reportable form.

    Discovery used to swallow this into a log line, so a dashboard card could
    read "healthy" while the catalogue for that provider stayed empty. The
    failure now travels back to the caller that triggered the refresh.
    """

    provider_id: str
    error_type: str
    message: str
    #: The HTTP status the upstream answered with, when the failure carried
    #: one. The periodic sweep backs off from 401 and 403 specifically -- a
    #: rejected credential asked again every hour is how a gateway decides to
    #: rate-limit the whole account -- and cannot tell those from a timeout
    #: without it.
    status_code: int | None = None
    #: Upstream ``Retry-After`` seconds when published on a discovery failure.
    retry_after_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class ProviderModelRefreshResult:
    """Per-provider outcome of one model-catalog refresh."""

    refreshed_provider_ids: tuple[str, ...] = ()
    failed_provider_ids: tuple[str, ...] = ()
    failures: tuple[ProviderDiscoveryFailure, ...] = ()

    def failure_for(self, provider_id: str) -> ProviderDiscoveryFailure | None:
        """Return the recorded failure for one provider, if it failed."""
        for failure in self.failures:
            if failure.provider_id == provider_id:
                return failure
        return None


class ResponseSurface(StrEnum):
    """Which wire protocol one model is actually served on.

    A gateway is not always one API. OpenCode Zen is a front door onto four:
    its own registry gives each model a ``provider.npm`` override that selects
    the surface, and a request sent to the wrong one is answered with a bare
    HTTP 500 that names nothing (vendor issue ``anomalyco/opencode#47969``).
    So "which endpoint" is a per-model property like any other capability, and
    it is read from metadata rather than from the model's name -- the rule
    ``test_no_header_value_is_derived_from_the_model_name`` already enforces
    one level up.

    :data:`UNSERVABLE` is a real answer, not an absence: it says MCC knows
    which surface this model needs and does not speak it. A model that resolves
    to it is still **listed**, with the reason shown. Nothing here ever hides a
    model.
    """

    #: ``POST <base>/chat/completions``. The default, and what every
    #: OpenAI-compatible profile has always sent.
    CHAT_COMPLETIONS = "chat_completions"
    #: ``POST <base>/responses``. Selected by ``provider.npm ==
    #: "@ai-sdk/openai"``; confirmed live against
    #: ``muse-spark-1.3-contributor-free`` on 2026-09-11.
    RESPONSES = "responses"
    #: ``POST <base>/messages``. Selected by ``provider.npm ==
    #: "@ai-sdk/anthropic"``. INFERRED from the package, never probed: the one
    #: free model on it has been withdrawn.
    MESSAGES = "messages"
    #: A surface this provider cannot speak at all (``@ai-sdk/google``), or one
    #: every probe failed on. Listed with the reason, never hidden.
    UNSERVABLE = "unservable"


class ResponseSurfaceSource(StrEnum):
    """Where a resolved :class:`ResponseSurface` came from.

    Ordered as the resolver reads them, strongest first: an operator said so,
    then MCC measured it, then the published registry, then the default nobody
    stands behind. Since 7.114.0 there are two measurements and the order
    between them is the point: what *this* deployment proved for itself
    (:data:`LEARNED`) outranks what an earlier dated measurement shipped
    (:data:`MEASURED`), which in turn outranks what the vendor publishes.
    """

    #: ``model_overrides.json`` named it.
    OVERRIDE = "override"
    #: A probe of this deployment succeeded on it and the fact was stored.
    LEARNED = "learned"
    #: A dated measurement of this deployment, shipped as a constant beside the
    #: resolver's own data (7.114.0). Weaker than anything this install proved
    #: for itself -- which is why it sits below :data:`LEARNED` -- and stronger
    #: than what the vendor publishes, because somebody watched the door answer.
    MEASURED = "measured"
    #: The vendor's own published registry (models.dev ``provider.npm``).
    REGISTRY = "registry"
    #: Nothing said anything, and the *profile* named the door to knock on
    #: first anyway. Only a profile that declares more than one surface can
    #: produce this: for a single-surface provider there is nothing to choose
    #: between, so it keeps :data:`DEFAULT` exactly as it always had.
    PROFILE = "profile"
    #: Nothing said anything, so the family's long-standing surface stands.
    DEFAULT = "default"


@dataclass(frozen=True, slots=True)
class ResolvedResponseSurface:
    """One model's surface, and why MCC believes it."""

    surface: ResponseSurface
    source: ResponseSurfaceSource
    #: One short clause for the Models page and the log line -- the npm
    #: package that selected it, or the probe that proved it. Never a
    #: credential, never response text.
    detail: str = ""
    #: True for a door MCC is *guessing* at: nobody vouched for it and no probe
    #: has proved it, so the walk asks it one tiny question before it carries
    #: the client's request (7.114.0, the unservable-probe). False everywhere
    #: else, including the profile's floor -- the floor is what a multi-surface
    #: host sends the client's request to when nobody has an opinion, and that
    #: has been true since the surface rung shipped.
    guessed: bool = False

    @property
    def label(self) -> str:
        """``"responses (registry)"`` -- what the Models page shows."""

        return f"{self.surface.value} ({self.source.value})"


@dataclass(frozen=True, slots=True)
class MeasuredSurfaceSet:
    """The doors a dated measurement of this deployment watched answer.

    7.114.0. A *set* rather than one surface, because a gateway that fronts
    several APIs can serve one model on more than one of them, and which one
    to use is then a preference about the inbound client rather than a fact
    about the model. ``surfaces`` is ordered strongest-first as measured, and
    that order is also the order a caller with no client preference keeps.

    ``measured_on`` is rendered on the Models page and is never used to make
    the entry expire: a shipped constant that aged out would move a working
    model back to a worse door with no event to notice. It is superseded by
    any learned fact this deployment writes, and by the next release.
    ``evidence`` is the bounded account of what was watched -- never a
    credential, never response text.

    Data on the profile, keyed by model id, exactly as ``surface_by_upstream``
    and ``free_tier_tool_catalogue`` are: the resolver stays a lookup and
    still reads no model name.
    """

    surfaces: tuple[ResponseSurface, ...]
    measured_on: date
    evidence: str


#: ``opencode_go/muse-spark-1.3-contributor``, measured 2026-10-29 against the
#: Go host: two calls on ``/responses`` and two on ``/messages``, each answered
#: HTTP 200 with a ``probe_ping`` tool_use and a clean ``end_turn``, one
#: upstream attempt per request. The Chat Completions door is included because
#: every request MCC made to this model before that measurement was served on
#: it -- 372 of them -- and a terminal rung is better stated than implied.
#:
#: ``muse-spark-1.2-contributor`` is deliberately absent: it was never
#: measured, so it keeps the door its registry publishes.
MUSE_SPARK_GO_MEASURED = MeasuredSurfaceSet(
    surfaces=(
        ResponseSurface.MESSAGES,
        ResponseSurface.RESPONSES,
        ResponseSurface.CHAT_COMPLETIONS,
    ),
    measured_on=date(2026, 10, 29),
    evidence=(
        "4 Go calls: 2 on /responses and 2 on /messages, each answered HTTP 200 "
        "with a probe_ping tool_use then end_turn DONE, exactly 1 upstream "
        "attempt per request"
    ),
)


def canonical_model_info(info: ProviderModelInfo) -> str:
    """One catalogue entry as text that does not change between processes.

    ``repr`` is not that text. Two of this dataclass's fields are
    ``frozenset``s of strings -- ``supported_parameters`` and
    ``reasoning_capability.supported_efforts`` -- and a set's ``repr`` lists its
    members in hash order, which CPython salts per process. A digest of
    ``repr(info)`` therefore names a *different* catalogue every time the server
    starts, even when not one model has moved.

    So: every field named, in declaration order; every set sorted; every enum by
    its value; nested records recursed into. A field whose type this cannot
    encode raises rather than being skipped, because a digest that silently
    ignores a field is a digest that says two different catalogues are the same.

    The one field left out is declared so on the dataclass itself
    (``metadata={"canonical": False}``): the provider's verbatim list row
    (7.86.0), which carries volatile keys -- benchmark scores, listing
    stamps -- that describe no catalogue fact this text is a digest of.
    """

    return _canonical(info)


def _canonical(value: object) -> str:
    if value is None:
        return "~"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Enum):
        return f"e:{value.value}"
    if isinstance(value, str):
        return f"s:{value}"
    if isinstance(value, int | float):
        return f"n:{value!r}"
    if isinstance(value, frozenset | set):
        return "{" + ",".join(sorted(_canonical(item) for item in value)) + "}"
    if isinstance(value, tuple | list):
        return "[" + ",".join(_canonical(item) for item in value) + "]"
    if is_dataclass(value) and not isinstance(value, type):
        return (
            type(value).__name__
            + "("
            + ",".join(
                f"{item.name}={_canonical(getattr(value, item.name))}"
                for item in fields(value)
                if item.metadata.get("canonical", True)
            )
            + ")"
        )
    raise TypeError(f"No canonical encoding for {type(value).__name__}")


#: Every field of the records a stored catalogue entry is made of. The codec
#: below is written out by hand rather than driven by type hints, because a
#: hand-written one says what each field means on the wire; these tuples are
#: what stops it drifting from the dataclasses, through
#: ``test_every_field_is_carried_by_the_codec``. Adding a field to any of the
#: records and not to its tuple fails that test rather than silently dropping
#: the field from every restored catalogue.
_MODEL_INFO_FIELDS: tuple[str, ...] = (
    "model_id",
    "supports_thinking",
    "supports_vision",
    "context_length",
    "input_price",
    "output_price",
    "max_output_tokens",
    "supported_parameters",
    "default_parameters",
    "reasoning_capability",
    "listing",
    "declared",
)
#: Fields of :class:`ProviderModelInfo` the stored document deliberately does
#: NOT carry, each stored somewhere else (7.86.0): the verbatim list row lives
#: in its own ``provider-rows`` document beside the catalogue, so the catalogue
#: document -- and every reader of it -- is exactly what 7.85.0 wrote.
_MODEL_INFO_STORED_ELSEWHERE: tuple[str, ...] = ("published_row",)
_DECLARATION_FIELDS: tuple[str, ...] = (
    "modalities",
    "model_type",
    "endpoints",
    "context_length",
    "max_output_tokens",
    "input_price",
    "output_price",
    "reasoning",
    "tool_calls",
    "vision",
    "published_at",
    "retires_at",
    "knowledge_cutoff",
    "description",
)
_MODALITIES_FIELDS: tuple[str, ...] = (
    "inputs",
    "outputs",
)
_REASONING_FIELDS: tuple[str, ...] = (
    "can_reason",
    "supports_effort_control",
    "supports_toggle_control",
    "supports_budget_control",
    "supported_efforts",
    "mandatory",
    "default_enabled",
)
_LISTING_FIELDS: tuple[str, ...] = (
    "provenance",
    "detail",
    "retirement_at",
    "replacement_model_id",
    "offered_by_default",
)


def _sorted_or_none(values: frozenset[str] | None) -> list[str] | None:
    """A set as a sorted list, and ``None`` as ``None``.

    Sorted because a stored document is compared against the next sweep's to
    decide whether anything changed, and set iteration order is not stable
    between processes -- an unsorted list would rewrite twelve catalogue
    documents every hour to say the same thing.
    """

    return None if values is None else sorted(values)


def model_info_document(info: ProviderModelInfo) -> dict[str, object]:
    """One catalogue entry as JSON-safe data, losing nothing.

    ``None`` survives everywhere it appears, because every optional field here
    distinguishes "the provider did not say" from "the provider said no", and a
    codec that collapsed the two would quietly rewrite what a provider
    published.
    """

    reasoning = info.reasoning_capability
    listing = info.listing
    declared = info.declared
    return {
        "model_id": info.model_id,
        "supports_thinking": info.supports_thinking,
        "supports_vision": info.supports_vision,
        "context_length": info.context_length,
        "input_price": info.input_price,
        "output_price": info.output_price,
        "max_output_tokens": info.max_output_tokens,
        "supported_parameters": _sorted_or_none(info.supported_parameters),
        "default_parameters": (
            None
            if info.default_parameters is None
            else [[name, value] for name, value in info.default_parameters]
        ),
        "reasoning_capability": (
            None
            if reasoning is None
            else {
                "can_reason": reasoning.can_reason,
                "supports_effort_control": reasoning.supports_effort_control,
                "supports_toggle_control": reasoning.supports_toggle_control,
                "supports_budget_control": reasoning.supports_budget_control,
                "supported_efforts": (
                    None
                    if reasoning.supported_efforts is None
                    else sorted(effort.value for effort in reasoning.supported_efforts)
                ),
                "mandatory": reasoning.mandatory,
                "default_enabled": reasoning.default_enabled,
            }
        ),
        "listing": (
            None
            if listing is None
            else {
                "provenance": listing.provenance.value,
                "detail": listing.detail,
                "retirement_at": listing.retirement_at,
                "replacement_model_id": listing.replacement_model_id,
                "offered_by_default": listing.offered_by_default,
            }
        ),
        # Last, so every key a 7.78 reader knows sits exactly where it did and
        # that reader -- which reads keys by name -- passes over this one.
        "declared": _declaration_document(declared),
    }


def _declaration_document(
    declared: ProviderModelDeclaration | None,
) -> dict[str, object] | None:
    if declared is None:
        return None
    modalities = declared.modalities
    return {
        "modalities": (
            None
            if modalities is None
            else {
                "inputs": list(modalities.inputs),
                "outputs": list(modalities.outputs),
            }
        ),
        "model_type": declared.model_type,
        "endpoints": None if declared.endpoints is None else list(declared.endpoints),
        # 7.83.0, appended: a 7.79-7.82 reader reads the three keys above by
        # name and passes over these.
        "context_length": declared.context_length,
        "max_output_tokens": declared.max_output_tokens,
        "input_price": declared.input_price,
        "output_price": declared.output_price,
        "reasoning": declared.reasoning,
        "tool_calls": declared.tool_calls,
        "vision": declared.vision,
        # 7.85.0, appended: a 7.83-7.84 reader reads every key above by name
        # and passes over these.
        "published_at": declared.published_at,
        "retires_at": declared.retires_at,
        "knowledge_cutoff": declared.knowledge_cutoff,
        "description": declared.description,
    }


def _bool_or_none(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def _int_or_none(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _float_or_none(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    return float(value) if isinstance(value, int | float) else None


def _str_or_none(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _reasoning_from_document(value: object) -> ModelReasoningCapability | None:
    if not isinstance(value, dict):
        return None
    raw_efforts = value.get("supported_efforts")
    efforts: frozenset[ReasoningEffort] | None = None
    if isinstance(raw_efforts, list):
        known = {effort.value: effort for effort in ReasoningEffort}
        efforts = frozenset(
            known[item]
            for item in raw_efforts
            if isinstance(item, str) and item in known
        )
    return ModelReasoningCapability(
        can_reason=_bool_or_none(value.get("can_reason")),
        supports_effort_control=_bool_or_none(value.get("supports_effort_control")),
        supports_toggle_control=_bool_or_none(value.get("supports_toggle_control")),
        supports_budget_control=_bool_or_none(value.get("supports_budget_control")),
        supported_efforts=efforts,
        mandatory=_bool_or_none(value.get("mandatory")),
        default_enabled=_bool_or_none(value.get("default_enabled")),
    )


def _listing_from_document(value: object) -> ModelListingEvidence | None:
    if not isinstance(value, dict):
        return None
    raw = value.get("provenance")
    known = {item.value: item for item in ModelListingProvenance}
    if not isinstance(raw, str) or raw not in known:
        # Provenance is the one field with no honest default: a listing that
        # cannot say why the model is in the catalogue is not a listing.
        return None
    detail = value.get("detail")
    return ModelListingEvidence(
        provenance=known[raw],
        detail=detail if isinstance(detail, str) else "",
        retirement_at=_str_or_none(value.get("retirement_at")),
        replacement_model_id=_str_or_none(value.get("replacement_model_id")),
        offered_by_default=_bool_or_none(value.get("offered_by_default")),
    )


def _words_from_document(value: object) -> tuple[str, ...] | None:
    if not isinstance(value, list):
        return None
    return tuple(item for item in value if isinstance(item, str))


def _modalities_from_document(value: object) -> DeclaredModalities | None:
    if not isinstance(value, dict):
        return None
    inputs = _words_from_document(value.get("inputs"))
    outputs = _words_from_document(value.get("outputs"))
    if inputs is None or outputs is None:
        # Both halves or neither, exactly as the parser states them.
        return None
    return DeclaredModalities(inputs=inputs, outputs=outputs)


def _declaration_from_document(value: object) -> ProviderModelDeclaration | None:
    """The stored declaration, or ``None`` -- never a raise.

    A document written before 7.79.0 has no ``declared`` key at all, and one
    damaged on disk may hold anything there: both read as "the row said
    nothing", which is what a fresh sweep would replace it with anyway. One
    written by 7.79-7.82 has no number or flag keys, which read as unstated,
    and one written before 7.85.0 has no date or text keys, which read the same.
    """

    if not isinstance(value, dict):
        return None
    return ProviderModelDeclaration(
        modalities=_modalities_from_document(value.get("modalities")),
        model_type=_str_or_none(value.get("model_type")),
        endpoints=_words_from_document(value.get("endpoints")),
        context_length=_int_or_none(value.get("context_length")),
        max_output_tokens=_int_or_none(value.get("max_output_tokens")),
        input_price=_float_or_none(value.get("input_price")),
        output_price=_float_or_none(value.get("output_price")),
        reasoning=_bool_or_none(value.get("reasoning")),
        tool_calls=_bool_or_none(value.get("tool_calls")),
        vision=_bool_or_none(value.get("vision")),
        published_at=_str_or_none(value.get("published_at")),
        retires_at=_str_or_none(value.get("retires_at")),
        knowledge_cutoff=_str_or_none(value.get("knowledge_cutoff")),
        description=_str_or_none(value.get("description")),
    )


def model_info_from_document(document: object) -> ProviderModelInfo | None:
    """Rebuild one catalogue entry, or ``None`` if the data is not one.

    ``None`` rather than a raise for the same reason the derived cache returns
    ``None`` on a half-written file: this is a cache, and the answer to an
    unreadable one is to discover the catalogue again, never to fail a start.
    """

    if not isinstance(document, dict):
        return None
    model_id = document.get("model_id")
    if not isinstance(model_id, str) or not model_id.strip():
        return None
    raw_parameters = document.get("supported_parameters")
    parameters: frozenset[str] | None = None
    if isinstance(raw_parameters, list):
        parameters = frozenset(item for item in raw_parameters if isinstance(item, str))
    raw_defaults = document.get("default_parameters")
    defaults: ModelDefaultParameters | None = None
    if isinstance(raw_defaults, list):
        defaults = tuple(
            (entry[0], entry[1])
            for entry in raw_defaults
            if isinstance(entry, list)
            and len(entry) == 2
            and isinstance(entry[0], str)
            and isinstance(entry[1], str | int | float | bool)
        )
    return ProviderModelInfo(
        model_id=model_id,
        supports_thinking=_bool_or_none(document.get("supports_thinking")),
        supports_vision=_bool_or_none(document.get("supports_vision")),
        context_length=_int_or_none(document.get("context_length")),
        input_price=_float_or_none(document.get("input_price")),
        output_price=_float_or_none(document.get("output_price")),
        max_output_tokens=_int_or_none(document.get("max_output_tokens")),
        supported_parameters=parameters,
        default_parameters=defaults,
        reasoning_capability=_reasoning_from_document(
            document.get("reasoning_capability")
        ),
        listing=_listing_from_document(document.get("listing")),
        declared=_declaration_from_document(document.get("declared")),
    )
