"""What kind of model a ref is -- chat, or one media rail's -- from declared data only.

Before 7.78.2 every discovered model was offered as a chat model: an image or
video model on a provider's ``/models`` list reached ``/v1/models``, all
thirteen generated harness catalogues (Aider's even marked it
``"mode": "chat"``) and every chat picker on Model Config, where choosing it
could only produce a failed request. And every media rail's picker offered all
of the chat models, which a media endpoint can never use.

A *kind* is one of :data:`MODEL_KINDS`: ``chat``, or the value of the
:class:`~my_claude_code.application.media.request.MediaRail` it belongs on
(``image``, ``tts``, ``asr``, ``video``). A model may have several -- a Gemini
model that hears audio and writes text is a chat model *and* can transcribe --
or none of them (an embedding model).

**Declared data only, never a name.** The kind walks the same ladder every
other capability field walks -- the provider's own ``/models`` row first,
then the catalogues, gap filling down -- in this order (7.80.0):

1. What the provider's own model list states the model accepts and produces
   (``ProviderModelInfo.declared.modalities``, kept since 7.79.0), found at
   tier 1 (exact id) or tier 2 (pricing tag stripped). The provider's own
   record outranks every catalogue, as it does for every field.
2. What models.dev catalogues the model as accepting and producing, read down
   its own rungs (``declared_modalities_tiered``): the provider's own bucket,
   then the OpenRouter reference, then the quorum-guarded cross-provider vote.
   **OpenRouter's own live model list** (7.84.0) sits here too, for every
   provider but OpenRouter itself (whose list IS rung 1): for a provider with
   no models.dev bucket it answers before models.dev's OpenRouter copy and
   the vote; for a provider with a bucket only where the bucket is silent --
   it never overrides a bucket (user decisions 2026-10-08 21:00 and 21:33).
3. The provider's coarser words for it: its model type (Novita
   ``model_type``, Vercel ``type``) and the endpoints it says serve the model
   (Command Code ``supported_endpoints``, new-api ``supported_endpoint_types``,
   Novita ``endpoints``), mapped through :data:`KIND_WORDS`. Only where both
   modality rungs are silent: "served on ``/chat/completions``" says less
   than "hears audio, writes text", so a coarse word never outranks a finer
   statement (it would have taken Transcription away from thirteen models
   that models.dev states can transcribe). A word the table does not know --
   Anthropic's ``type: "model"`` -- states nothing and the ladder goes on.
4. Where the operator put it: a ref saved on a media rail and on no chat rail
   is that rail's kind, because the operator said so -- consulted only when
   every published source is silent, so it can never override a declaration.

**LiteLLM's model map** (7.85.0) adds two rungs, and only while LiteLLM pricing
is on (``COST_SOURCE_LITELLM_ENABLED``) and its file is on disk -- the same
slot it holds for prices: its modality pair (spec rung 3b) where everything
above the cross-provider vote is silent, above the vote; and its ``mode`` and
endpoint words (5b) after the provider's own words in step 3, before the media
rail. Off, or not on disk, the ladder is the one above, exactly.

Nothing else. No ``"image" in model_id``, no provider-wide guess: a provider
that serves image generation also serves chat models, so what it declares says
nothing about any one model. Each answer carries the rung that stated it
(:attr:`ModelKind.source`, :attr:`ModelKind.tier`), which the Models page
shows beside the kind.

**Unknown is not unsupported.** When no source states a kind,
:attr:`ModelKind.kinds` is ``None`` and the model stays everywhere it was
before: in every chat list, and selectable on every media rail under a "kind
not known" group. Only a *stated* kind removes a model from a list.

**Hide-only.** This module decides what a list offers, never what a request
does. Routing, request bodies and the bytes sent upstream are untouched, and a
ref already saved on any rail keeps being listed where it is saved.
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from my_claude_code.application.litellm_model_map import LiteLLMLookup, LiteLLMModel
from my_claude_code.application.media.rails import rail_refs
from my_claude_code.application.media.request import RAIL_SETTINGS, MediaRail
from my_claude_code.application.model_metadata import (
    DeclaredModalities,
    ProviderModelDeclaration,
)
from my_claude_code.application.openrouter_live import (
    LiveLookup,
    LiveModel,
    live_wins_intrinsic,
)
from my_claude_code.config.harness_tiers import HarnessTiers, current_harness_tiers
from my_claude_code.config.model_refs import (
    configured_chat_model_refs,
    parse_model_name,
    parse_provider_type,
)
from my_claude_code.config.settings import Settings
from my_claude_code.core.model_ids import ResolutionTier

#: The kind every chat rail, tier alias and harness catalogue serves.
CHAT_KIND = "chat"
EMBEDDING_KIND = "embedding"
RERANK_KIND = "rerank"
REALTIME_KIND = "realtime"
OCR_KIND = "ocr"
MODERATION_KIND = "moderation"
DECISION_KIND = "decision"

NON_RAIL_KIND_LABELS: Mapping[str, str] = {
    EMBEDDING_KIND: "Embedding",
    RERANK_KIND: "Rerank",
    REALTIME_KIND: "Realtime",
    MODERATION_KIND: "Moderation",
    DECISION_KIND: "Decision",
}

#: Every kind, in display order: chat first, then the media rails in the order
#: Model Config draws them, then the six visible non-rail categories.
MODEL_KINDS: tuple[str, ...] = (
    CHAT_KIND,
    *(rail.value for rail in MediaRail),
    *NON_RAIL_KIND_LABELS,
)

#: The words the dashboard uses for each kind -- the rail labels themselves, so
#: a kind and the rail it belongs on can never be called two different things.
KIND_LABELS: Mapping[str, str] = {
    CHAT_KIND: "Chat",
    **{rail.value: RAIL_SETTINGS[rail].label for rail in MediaRail},
    **NON_RAIL_KIND_LABELS,
}

#: Where a stated kind came from, in ladder order. The strings are part of the
#: admin API (``kind.source``); the two provider rungs are 7.80.0's.
KIND_SOURCE_PROVIDER_LISTING = "provider_listing"
KIND_SOURCE_MODELS_DEV = "models_dev"
KIND_SOURCE_PROVIDER_WORDS = "provider_words"
KIND_SOURCE_MEDIA_RAIL = "media_rail"
#: 7.84.0: OpenRouter's own live model list, for a provider that is not
#: OpenRouter.
KIND_SOURCE_OPENROUTER_LIVE = "openrouter_live"
#: 7.85.0: LiteLLM's model map, its modality pair (3b) and its mode and
#: endpoint words (5b) -- only while LiteLLM pricing is on.
KIND_SOURCE_LITELLM = "litellm"
KIND_SOURCE_LITELLM_WORDS = "litellm_words"

KIND_SOURCE_LABELS: Mapping[str, str] = {
    KIND_SOURCE_MODELS_DEV: "models.dev modalities",
    KIND_SOURCE_MEDIA_RAIL: "your media rail",
    KIND_SOURCE_PROVIDER_LISTING: "the provider's model list",
    KIND_SOURCE_PROVIDER_WORDS: "the provider's model type or endpoints",
    KIND_SOURCE_OPENROUTER_LIVE: "OpenRouter's live model list",
    KIND_SOURCE_LITELLM: "LiteLLM's model map",
    KIND_SOURCE_LITELLM_WORDS: "LiteLLM's mode or endpoints",
}

#: ``(provider_id, model_id) -> (modalities, rung)``: what the ladder declares
#: one model accepts and produces, or ``(None, None)``. Rungs 1-2 are the
#: provider's own list, 3-10 models.dev. Injected because the ladder lives in
#: ``providers``, which ``application`` may not import.
type ModalitiesLookup = Callable[
    [str, str], tuple[DeclaredModalities | None, ResolutionTier | None]
]

#: ``(provider_id, model_id) -> (words, rung)``: the provider's own words for
#: one model -- its model type, then the endpoints it says serve it -- exactly
#: as its list published them, or ``(None, None)``. Rung 1 or 2 only: no
#: catalogue publishes these, so there is nothing further down to ask.
type KindWordsLookup = Callable[
    [str, str], tuple[tuple[str, ...] | None, ResolutionTier | None]
]

#: ``(provider_id, model_id) -> (declaration, rung)``: the provider's own
#: ``/models`` record for one model, found at tier 1 or 2, and what it
#: declares (``None`` when the row stated nothing); ``None`` when the provider's
#: list has no record of the model at all.
type DeclarationLookup = Callable[
    [str, str], tuple[ProviderModelDeclaration | None, ResolutionTier] | None
]

#: ``(provider_id, model_id) -> (model_type, rung)``: models.dev's own ``type``
#: field for one model, or ``(None, None)``.
type ModelTypeLookup = Callable[[str, str], tuple[str | None, ResolutionTier | None]]

#: The provider's own words for a kind, as the coarse rung reads them (7.80.0).
#:
#: Declared data, not a branch per provider: every key is a word some list
#: publishes as a model type or an endpoint (Novita, Vercel, Command Code,
#: new-api gateways, LiteLLM proxies, OpenAI's own paths), compared after
#: :func:`kind_word_key` has dropped a leading ``/`` and ``v1/``. A word that
#: names a visible non-rail category maps to that category's chip; an auxiliary
#: non-chat word (``extraction``, ``music``, ``evaluation``, ``search``,
#: ``guardrail``, ``vector_store``, ``completion``, ``fim``, ``non_chat``) maps
#: to the empty set, which is a stated "none of these". A word that is not here
#: at all (``batch-api``, Anthropic's ``model``) states nothing.
KIND_WORDS: Mapping[str, frozenset[str]] = {
    **dict.fromkeys(
        (
            "chat",
            "language",
            "text-generation",
            "chat/completions",
            "completions",
            "responses",
            "anthropic",
            "messages",
            "openai",
            "openai-response",
            "gemini",
            "conversational",
            "generatecontent",
            "generateanswer",
            "image-text-to-text",
            "audio-text-to-text",
            "video-text-to-text",
            "llm",
        ),
        frozenset({CHAT_KIND}),
    ),
    **dict.fromkeys(
        (
            "image",
            "image-generation",
            "image_generation",
            "images/generations",
            "image_edit",
            "images/edits",
            "text-to-image",
            "image-to-image",
            "predict",
            "images",
        ),
        frozenset({MediaRail.IMAGE.value}),
    ),
    **dict.fromkeys(
        (
            "video",
            "openai-video",
            "video_generation",
            "video-generation",
            "videos",
            "text-to-video",
            "image-to-video",
            "predictlongrunning",
        ),
        frozenset({MediaRail.VIDEO.value}),
    ),
    **dict.fromkeys(
        ("speech", "audio_speech", "audio/speech", "text-to-speech", "tts"),
        frozenset({MediaRail.TTS.value}),
    ),
    **dict.fromkeys(
        (
            "transcription",
            "audio_transcription",
            "audio/transcriptions",
            "audio/translations",
            "listen",
            "automatic-speech-recognition",
            "asr",
            "stt",
            "transcribe",
        ),
        frozenset({MediaRail.ASR.value}),
    ),
    **dict.fromkeys(
        ("audio",),
        frozenset({MediaRail.TTS.value, MediaRail.ASR.value}),
    ),
    **dict.fromkeys(
        (
            "embedding",
            "embeddings",
            "embedcontent",
            "text-embedding",
            "feature-extraction",
        ),
        frozenset({EMBEDDING_KIND}),
    ),
    **dict.fromkeys(
        ("rerank", "reranking", "jina-rerank"),
        frozenset({RERANK_KIND}),
    ),
    **dict.fromkeys(
        ("realtime",),
        frozenset({REALTIME_KIND}),
    ),
    **dict.fromkeys(
        ("realtime_transcription", "realtime/transcription_sessions"),
        frozenset({MediaRail.ASR.value, REALTIME_KIND}),
    ),
    **dict.fromkeys(
        ("ocr",),
        frozenset({OCR_KIND}),
    ),
    **dict.fromkeys(
        (
            "music",
            "music_generation",
            "music-generation",
            "audio_gen",
            "audio-gen",
            "audio/generations",
            "text-to-music",
            "text-to-audio",
            "sfx",
            "sound_effects",
            "sound-effects",
            "sound_generation",
            "sound-generation",
            "audio/sound-effects",
        ),
        frozenset({MediaRail.AUDIO_GEN.value}),
    ),
    **dict.fromkeys(
        (
            "moderation",
            "moderations",
            "classification",
            "text-classification",
            "token-classification",
        ),
        frozenset({MODERATION_KIND}),
    ),
    **dict.fromkeys(
        ("decision", "decisions"),
        frozenset({DECISION_KIND}),
    ),
    **dict.fromkeys(
        (
            "extraction",
            "evaluation",
            "search",
            "guardrail",
            "vector_store",
            "completion",
            "fim",
            "non_chat",
        ),
        frozenset(),
    ),
}

#: Words a modality list may use for what models.dev calls ``audio`` and
#: ``text``, plus OpenRouter and LiteLLM output modality words that map onto a
#: canonical kind or ``text``.
MODALITY_SYNONYMS: Mapping[str, str] = {
    "speech": "audio",
    "transcription": "text",
    "code": "text",
    "embeddings": EMBEDDING_KIND,
    "reranking": RERANK_KIND,
    "decisions": DECISION_KIND,
    "moderations": MODERATION_KIND,
}

#: Same-rung type words that designate an exclusive non-chat category and strip
#: the false ``chat`` kind that ``text -> text`` or ``audio, text -> text``
#: modalities would otherwise imply.
EXCLUSIVE_NON_CHAT_TYPES: Mapping[str, frozenset[str]] = {
    key: kinds
    for key, kinds in KIND_WORDS.items()
    if CHAT_KIND not in kinds
    and not (
        kinds <= frozenset({MediaRail.IMAGE.value, MediaRail.VIDEO.value}) and kinds
    )
}

#: Same-rung type words for image or video generation, which union into the
#: modality-derived kind set so multimodal ``text + image`` generators keep
#: both ``chat`` and ``image``.
ADDITIVE_MEDIA_TYPES: Mapping[str, frozenset[str]] = {
    key: kinds
    for key, kinds in KIND_WORDS.items()
    if kinds and kinds <= frozenset({MediaRail.IMAGE.value, MediaRail.VIDEO.value})
}

#: The media families a provider may publish as a MIME type instead of the bare
#: word (8.18.0). OpenCode Zen and Go publish ``image/png``, ``audio/mpeg`` and
#: ``video/mp4`` where every other list publishes ``image``, ``audio`` and
#: ``video``, and a reader that spoke only the bare word read those rows as
#: saying nothing about the family at all -- which made 88 OpenCode models look
#: blind to images and every audio-capable OpenCode model look unable to hear.
#: One mapping, read by every consumer of a modality list, so the kind, the
#: vision rung and the media rails cannot disagree about one row.
MODALITY_MEDIA_FAMILIES: frozenset[str] = frozenset({"image", "audio", "video"})

#: MIME types whose family is not the part before the slash.
MODALITY_MIME_TYPES: Mapping[str, str] = {
    "application/pdf": "pdf",
}


@dataclass(frozen=True, slots=True)
class ModelKind:
    """The kinds one ref is stated to be, and who stated them.

    ``kinds is None`` means no source said anything, which is never the same
    as an empty set (a source said it is none of the five).
    """

    kinds: frozenset[str] | None
    source: str | None = None
    tier: ResolutionTier | None = None
    #: How OpenRouter's live list met the id (``"OpenRouter live, exact id"``)
    #: when that rung stated the kind (7.84.0); it has no ladder tier.
    match: str | None = None

    @property
    def known(self) -> bool:
        """Whether any source stated this model's kind."""

        return self.kinds is not None

    def states(self, kind: str) -> bool | None:
        """Whether a source stated ``kind``; ``None`` when nothing was stated."""

        return None if self.kinds is None else kind in self.kinds

    def offered_on(self, kind: str) -> bool:
        """Whether a list of ``kind`` models may offer this one.

        True for a stated match and for an unknown kind -- an unknown model
        stays wherever it was -- and False only for a stated mismatch.
        """

        return self.kinds is None or kind in self.kinds

    @property
    def chat_listable(self) -> bool:
        """Whether a chat list (``/v1/models``, a catalogue, a chat picker) offers it."""

        return self.offered_on(CHAT_KIND)


UNKNOWN_KIND = ModelKind(kinds=None)


def kinds_from_modalities(modalities: DeclaredModalities) -> frozenset[str]:
    """The kinds a declared input/output pair amounts to.

    - chat: reads text and writes text;
    - image / video: writes an image / a video;
    - speech (``tts``): writes audio;
    - transcription (``asr``): hears audio and writes text.

    A row can satisfy several (a model writing ``text`` and ``image`` is a chat
    model that also draws), and a row satisfying none -- an embedding model --
    is a stated "none of these", not an unknown. A provider list's
    ``speech``/``transcription`` read as ``audio``/``text``
    (:data:`MODALITY_SYNONYMS`).
    """

    inputs = _modality_words(modalities.inputs)
    outputs = _modality_words(modalities.outputs)
    kinds: set[str] = set()
    if "text" in inputs and "text" in outputs:
        kinds.add(CHAT_KIND)
    if "image" in outputs:
        kinds.add(MediaRail.IMAGE.value)
    if "audio" in outputs:
        kinds.add(MediaRail.TTS.value)
    if "audio" in inputs and "text" in outputs:
        kinds.add(MediaRail.ASR.value)
    if "video" in outputs:
        kinds.add(MediaRail.VIDEO.value)
    if "ocr" in outputs:
        kinds.add(MediaRail.OCR.value)
    if (
        "music" in outputs
        or "sfx" in outputs
        or "sound_effects" in outputs
        or "audio_gen" in outputs
    ):
        kinds.add(MediaRail.AUDIO_GEN.value)
    for non_rail in NON_RAIL_KIND_LABELS:
        if non_rail in outputs:
            kinds.add(non_rail)
    return frozenset(kinds)


def refine_kinds_with_type(
    kinds: frozenset[str], model_type: str | None
) -> frozenset[str]:
    """Refine a modality-derived kind set with a same-rung ``type`` word."""

    if model_type is None:
        return kinds
    key = kind_word_key(model_type)
    exclusive = EXCLUSIVE_NON_CHAT_TYPES.get(key)
    if exclusive is not None:
        return exclusive
    additive = ADDITIVE_MEDIA_TYPES.get(key)
    if additive is not None:
        return kinds | additive
    return kinds


def refine_kinds_with_words(
    kinds: frozenset[str], words: Iterable[str] | None
) -> frozenset[str]:
    """Refine a modality-derived kind set with same-rung type/mode words."""

    if words is None:
        return kinds
    normalized = [kind_word_key(word) for word in words]
    if any(CHAT_KIND in (KIND_WORDS.get(key) or frozenset()) for key in normalized):
        refined = set(kinds)
        for key in normalized:
            additive = ADDITIVE_MEDIA_TYPES.get(key)
            if additive is not None:
                refined.update(additive)
        return frozenset(refined)
    exclusive_found: set[str] | None = None
    for key in normalized:
        exclusive = EXCLUSIVE_NON_CHAT_TYPES.get(key)
        if exclusive is not None:
            exclusive_found = (exclusive_found or set()) | exclusive
    if exclusive_found is not None:
        return frozenset(exclusive_found)
    refined = set(kinds)
    for key in normalized:
        additive = ADDITIVE_MEDIA_TYPES.get(key)
        if additive is not None:
            refined.update(additive)
    return frozenset(refined)


def _modality_words(items: Iterable[str]) -> set[str]:
    return {modality_word(item) for item in items}


def modality_word(word: str) -> str:
    """One published modality word as the bare word this module reads (8.18.0).

    Lower-cased and trimmed, then mapped: a MIME type loses its subtype
    (``image/png`` is ``image``, ``audio/mpeg`` is ``audio``, ``video/mp4`` is
    ``video``), ``application/pdf`` is ``pdf``, and the two dialect words
    :data:`MODALITY_SYNONYMS` names become their models.dev spelling. Anything
    else is returned as published -- ``file``, ``text`` and a word nobody has
    published yet included -- because a mapping table that guesses is worse
    than one that says "not a word I know".
    """

    trimmed = word.strip().lower()
    family, separator, _subtype = trimmed.partition("/")
    if separator and family in MODALITY_MEDIA_FAMILIES:
        return family
    mapped = MODALITY_MIME_TYPES.get(trimmed)
    if mapped is not None:
        return mapped
    return MODALITY_SYNONYMS.get(trimmed, trimmed)


def kind_word_key(word: str) -> str:
    """One published word as :data:`KIND_WORDS` spells it.

    Lower-cased, and an endpoint path loses its leading ``/`` and a ``v1/``
    version segment, so ``/v1/chat/completions``, ``/chat/completions`` and
    ``chat/completions`` are one word. Nothing else is rewritten.
    """

    key = word.strip().lower().lstrip("/")
    return key.removeprefix("v1/")


def kinds_from_words(words: Iterable[str]) -> frozenset[str] | None:
    """The kinds a provider's own type and endpoint words amount to.

    The union over every recognised word -- a model listed as ``chat`` and
    served on ``/images/generations`` is both -- and ``None`` when no word is
    recognised, because a list that said only things this table cannot read
    has not stated a kind. Recognised words that name no kind (``embedding``)
    give the empty set: a stated "none of these".
    """

    stated: set[str] | None = None
    for word in words:
        kinds = KIND_WORDS.get(kind_word_key(word))
        if kinds is None:
            continue
        stated = (stated or set()) | kinds
    return None if stated is None else frozenset(stated)


def declaration_words(declaration: ProviderModelDeclaration | None) -> tuple[str, ...]:
    """A declaration's model type, then its endpoints, as published."""

    if declaration is None:
        return ()
    words: list[str] = []
    if declaration.model_type is not None:
        words.append(declaration.model_type)
    words.extend(declaration.endpoints or ())
    return tuple(words)


def provider_first_modalities(
    declared_at: DeclarationLookup, catalogue: ModalitiesLookup
) -> ModalitiesLookup:
    """The modalities ladder with the provider's own list as its first rung.

    ``declared_at`` finds the provider's own record (tier 1 or 2) and
    ``catalogue`` is models.dev's lookup (tiers 3-10), consulted only where
    the record states no modality pair. A provider pair is both halves from
    one row (the reader never keeps half of one), so a provider half is never
    mixed with a catalogue half.
    """

    def lookup(
        provider_id: str, model_id: str
    ) -> tuple[DeclaredModalities | None, ResolutionTier | None]:
        found = declared_at(provider_id, model_id)
        if found is not None:
            declaration, tier = found
            if declaration is not None and declaration.modalities is not None:
                return declaration.modalities, tier
        return catalogue(provider_id, model_id)

    return lookup


def provider_kind_words(declared_at: DeclarationLookup) -> KindWordsLookup:
    """The provider's own type and endpoint words, at the rung they were found."""

    def lookup(
        provider_id: str, model_id: str
    ) -> tuple[tuple[str, ...] | None, ResolutionTier | None]:
        found = declared_at(provider_id, model_id)
        if found is None:
            return None, None
        declaration, tier = found
        words = declaration_words(declaration)
        return (words, tier) if words else (None, None)

    return lookup


def chat_placed_refs(settings: Settings, harness_tiers: HarnessTiers) -> frozenset[str]:
    """Every ref saved on a chat rail: global tiers, vision, any agent's tiers."""

    refs = {ref.model_ref for ref in configured_chat_model_refs(settings)}
    for tiers in harness_tiers.harnesses.values():
        for override in tiers.values():
            if override.model:
                refs.add(override.model)
            refs.update(override.fallbacks)
    return frozenset(refs)


def media_rail_placements(
    settings: Settings, harness_tiers: HarnessTiers | None = None
) -> dict[str, frozenset[str]]:
    """Refs saved on a media rail and on no chat rail, with their rails.

    A ref the operator saved on both kinds of rail has told us nothing about
    which it is, so it is left out here and stays unknown -- listed wherever it
    was -- unless a published source (its provider's list, models.dev) states
    its kind.
    """

    chat = chat_placed_refs(
        settings,
        harness_tiers if harness_tiers is not None else current_harness_tiers(),
    )
    placed: dict[str, set[str]] = {}
    for rail in MediaRail:
        for ref in rail_refs(settings, rail):
            if ref not in chat:
                placed.setdefault(ref, set()).add(rail.value)
    return {ref: frozenset(rails) for ref, rails in placed.items()}


def modalities_source(tier: ResolutionTier | None) -> str:
    """Which rung a modality pair came from: the provider's list (tier 1-2) or models.dev."""

    if tier is not None and tier <= ResolutionTier.PROVIDER_TAG_STRIPPED:
        return KIND_SOURCE_PROVIDER_LISTING
    return KIND_SOURCE_MODELS_DEV


#: Every modality word a kind can be read from (7.84.0): models.dev's own
#: (``text image audio video pdf``), the OpenRouter-dialect synonyms
#: (:data:`MODALITY_SYNONYMS`), ``file`` (OpenRouter's ``pdf``), and the
#: outputs that state "none of the five" (``embeddings``, ``rerank``).
#: OpenRouter's live list also writes words no kind rule reads -- ``decisions``
#: on 15 rows -- and a pair carrying one states no kind on that rung: an
#: unread word must not take a model out of a list (unknown is not
#: unsupported), so such a model keeps whatever the rest of the ladder says.
LIVE_KIND_MODALITY_WORDS = frozenset(
    {
        "text",
        "image",
        "audio",
        "video",
        "pdf",
        "file",
        "code",
        "speech",
        "transcription",
        "embeddings",
        "embedding",
        "rerank",
        "reranking",
        "realtime",
        "ocr",
        "music",
        "sfx",
        "sound_effects",
        "audio_gen",
        "moderation",
        "moderations",
        "decision",
        "decisions",
    }
)


def _live_pair(live: LiveModel | None) -> DeclaredModalities | None:
    """The pair OpenRouter's live list states, if it may decide a kind."""

    if live is None or not live.feeds_ladder or live.modalities is None:
        return None
    pair = live.modalities
    words = {word.strip().lower() for word in (*pair.inputs, *pair.outputs)}
    if not words <= LIVE_KIND_MODALITY_WORDS:
        return None
    return pair


def _litellm_pair(model: LiteLLMModel | None) -> tuple[DeclaredModalities, str] | None:
    """LiteLLM's pair and its rung line, if it may decide a kind (7.85.0).

    Under the same vocabulary guard as OpenRouter's live pair: LiteLLM writes
    ``code`` as an output on 8 entries, a word no kind rule reads, and an
    unread word must not take a model out of a list.
    """

    if model is None or model.modalities is None:
        return None
    pair = model.modalities.value
    words = {word.strip().lower() for word in (*pair.inputs, *pair.outputs)}
    if not words <= LIVE_KIND_MODALITY_WORDS:
        return None
    return pair, model.modalities.tier_label


def _litellm_fine_may_answer(
    declared: DeclaredModalities | None, tier: ResolutionTier | None
) -> bool:
    """Whether LiteLLM's pair (3b) is reached: nothing above the vote stated one.

    A provider's list (1-2), a models.dev bucket (3-4) and models.dev's
    OpenRouter copy (5-6) all outrank it; the cross-provider vote (7-10) does
    not -- the same slot LiteLLM holds for prices.
    """

    if declared is None:
        return True
    return tier is not None and tier.is_approximate


def live_kind_alternative(kind: ModelKind, live: LiveModel | None) -> ModelKind | None:
    """OpenRouter's live statement where it differs from the kind shown (7.84.0).

    For the Models page only, which shows both statements wherever the live
    list says something other than the rung that decided the kind -- the
    provider's own list or a models.dev bucket, which it never overrides.
    """

    pair = _live_pair(live)
    if pair is None or live is None or kind.source == KIND_SOURCE_OPENROUTER_LIVE:
        return None
    stated = kinds_from_modalities(pair)
    if stated == kind.kinds:
        return None
    return ModelKind(
        kinds=stated, source=KIND_SOURCE_OPENROUTER_LIVE, match=live.tier_label
    )


def resolve_model_kind(
    model_ref: str,
    *,
    modalities: ModalitiesLookup,
    placements: Mapping[str, frozenset[str]],
    kind_words: KindWordsLookup | None = None,
    live: LiveLookup | None = None,
    litellm: LiteLLMLookup | None = None,
    models_dev_type: ModelTypeLookup | None = None,
) -> ModelKind:
    """The stated kind of one ``provider/model`` ref, or :data:`UNKNOWN_KIND`.

    The modality pair first, down its own ladder (the provider's list, then
    models.dev); then the provider's type and endpoint words, where both are
    silent; the operator's media-rail placement only where every published
    source is silent, so a placement can never contradict a declaration -- a
    chat model someone put on the Image rail is still a chat model, and the
    Image rail's picker marks it rather than the chat lists losing it.

    ``live`` is OpenRouter's live list (7.84.0): below the provider's own
    pair, above models.dev's tiers 5-10 (which only a provider with no bucket
    reaches) and below a bucket's 3-4, and above the coarse words. ``None``
    is the ladder before 7.84.0, exactly.

    ``litellm`` is LiteLLM's model map (7.85.0), bound only while LiteLLM
    pricing is on: its pair above the vote where nothing above the vote
    stated one (3b), its mode and endpoint words after the provider's own
    words (5b). ``None`` is the ladder before 7.85.0, exactly.
    """

    if "/" in model_ref:
        provider_id = parse_provider_type(model_ref)
        model_id = parse_model_name(model_ref)
        declared, tier = modalities(provider_id, model_id)
        provider_words: tuple[str, ...] | None = None
        provider_words_tier: ResolutionTier | None = None
        provider_stated_words: frozenset[str] | None = None
        provider_forbids_chat = False
        if kind_words is not None:
            provider_words, provider_words_tier = kind_words(provider_id, model_id)
            if provider_words is not None:
                provider_stated_words = kinds_from_words(provider_words)
                normalized_words = {kind_word_key(word) for word in provider_words}
                provider_forbids_chat = (
                    "non_chat" in normalized_words
                    and CHAT_KIND not in (provider_stated_words or frozenset())
                )
        if (
            provider_forbids_chat
            and provider_stated_words
            and (
                declared is None
                or modalities_source(tier) != KIND_SOURCE_PROVIDER_LISTING
            )
        ):
            return ModelKind(
                kinds=provider_stated_words,
                source=KIND_SOURCE_PROVIDER_WORDS,
                tier=provider_words_tier,
            )

        def _respect_provider_non_chat(candidate: ModelKind) -> ModelKind:
            if not provider_forbids_chat:
                return candidate
            if candidate.kinds and CHAT_KIND not in candidate.kinds:
                return candidate
            return ModelKind(
                kinds=provider_stated_words or frozenset(),
                source=KIND_SOURCE_PROVIDER_WORDS,
                tier=provider_words_tier,
            )

        if declared is None or modalities_source(tier) != KIND_SOURCE_PROVIDER_LISTING:
            answer = None if live is None else live(provider_id, model_id)
            pair = _live_pair(answer)
            if (
                answer is not None
                and pair is not None
                and live_wins_intrinsic(declared, tier, pair)
            ):
                return _respect_provider_non_chat(
                    ModelKind(
                        kinds=kinds_from_modalities(pair),
                        source=KIND_SOURCE_OPENROUTER_LIVE,
                        match=answer.tier_label,
                    )
                )
        lite: LiteLLMModel | None = None
        if litellm is not None:
            lite = litellm(provider_id, model_id)
            stated_pair = (
                _litellm_pair(lite)
                if _litellm_fine_may_answer(declared, tier)
                else None
            )
            if stated_pair is not None:
                lite_kinds = kinds_from_modalities(stated_pair[0])
                if lite is not None and lite.words is not None:
                    lite_kinds = refine_kinds_with_words(lite_kinds, lite.words.value)
                return _respect_provider_non_chat(
                    ModelKind(
                        kinds=lite_kinds,
                        source=KIND_SOURCE_LITELLM,
                        match=stated_pair[1],
                    )
                )
        if declared is not None:
            source = modalities_source(tier)
            resolved_kinds = kinds_from_modalities(declared)
            if source == KIND_SOURCE_PROVIDER_LISTING:
                if (
                    provider_words is not None
                    and provider_words_tier is not None
                    and tier is not None
                    and provider_words_tier <= tier
                ):
                    resolved_kinds = refine_kinds_with_words(
                        resolved_kinds, provider_words
                    )
            elif models_dev_type is not None:
                md_type, md_type_tier = models_dev_type(provider_id, model_id)
                if md_type is not None and (
                    md_type_tier is None or tier is None or md_type_tier <= tier
                ):
                    resolved_kinds = refine_kinds_with_type(resolved_kinds, md_type)
            return _respect_provider_non_chat(
                ModelKind(
                    kinds=resolved_kinds,
                    source=source,
                    tier=tier,
                )
            )
        if models_dev_type is not None:
            md_type, md_type_tier = models_dev_type(provider_id, model_id)
            if md_type is not None:
                md_stated = kinds_from_words((md_type,))
                if md_stated is not None:
                    return _respect_provider_non_chat(
                        ModelKind(
                            kinds=md_stated,
                            source=KIND_SOURCE_MODELS_DEV,
                            tier=md_type_tier,
                        )
                    )
        if provider_stated_words is not None:
            return ModelKind(
                kinds=provider_stated_words,
                source=KIND_SOURCE_PROVIDER_WORDS,
                tier=provider_words_tier,
            )
        if lite is not None and lite.words is not None:
            stated = kinds_from_words(lite.words.value)
            if stated is not None:
                return _respect_provider_non_chat(
                    ModelKind(
                        kinds=stated,
                        source=KIND_SOURCE_LITELLM_WORDS,
                        match=lite.words.tier_label,
                    )
                )
    placed = placements.get(model_ref)
    if placed:
        return ModelKind(kinds=placed, source=KIND_SOURCE_MEDIA_RAIL)
    return UNKNOWN_KIND


def chat_listing_filter(
    settings: Settings,
    modalities: ModalitiesLookup,
    harness_tiers: HarnessTiers | None = None,
    kind_words: KindWordsLookup | None = None,
    live: LiveLookup | None = None,
    litellm: LiteLLMLookup | None = None,
    models_dev_type: ModelTypeLookup | None = None,
) -> Callable[[str], bool]:
    """The one predicate every chat listing applies to a *discovered* ref.

    ``/v1/models`` and every harness catalogue build their lists from the same
    enumeration (``application/catalogue_model``), and they must keep agreeing
    on which models exist; both take this predicate, built once per listing.
    Configured chat refs never pass through it: a ref saved on a chat rail is
    listed whatever its kind, because hiding it would hide the route the
    operator chose.
    """

    placements = media_rail_placements(settings, harness_tiers)

    def listable(model_ref: str) -> bool:
        return resolve_model_kind(
            model_ref,
            modalities=modalities,
            placements=placements,
            kind_words=kind_words,
            live=live,
            litellm=litellm,
            models_dev_type=models_dev_type,
        ).chat_listable

    return listable
