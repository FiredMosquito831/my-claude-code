"""Media model capability profile resolution across metadata rungs (8.60.0).

Resolves a unified :class:`MediaCapabilityProfile` per ``(model_ref)`` from:
1. Operator overrides
2. Learned deployment facts
3. Shipped / measured metadata (when supplied)
4. Provider's own ``ProviderModelInfo`` (``declared``, ``supported_parameters``,
   raw ``published_row`` fields such as ``supportedGenerationMethods`` and
   ``capabilities`` flags)
5. OpenRouter's live model list (``LiveModel``)
6. ``models.dev`` entry metadata
7. ``LiteLLM`` model map entry metadata
8. Provider ``MediaSurface`` defaults

Pure: no I/O, no clock unless supplied, imports ``config`` and ``core`` only.
Strictly ``IV.6``-compliant: zero model-name comparisons or vendor literals.
"""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any, Literal

from my_claude_code.application.litellm_model_map import LiteLLMModel
from my_claude_code.application.model_kinds import kind_word_key, modality_word
from my_claude_code.application.model_metadata import (
    DeclaredModalities,
    ProviderModelInfo,
)
from my_claude_code.application.openrouter_live import LIVE_MATCH_EXACT, LiveModel
from my_claude_code.config.media_surfaces import (
    MEDIA_ENCODING_JSON,
    MEDIA_OPERATION_IMAGE_EDIT,
    MEDIA_OPERATION_IMAGE_GENERATE,
    MEDIA_OPERATION_IMAGE_VARIATION,
    MEDIA_OPERATION_MUSIC_GENERATE,
    MEDIA_OPERATION_OCR,
    MEDIA_OPERATION_SFX_GENERATE,
    MEDIA_OPERATION_SPEECH,
    MEDIA_OPERATION_TRANSCRIBE,
    MEDIA_OPERATION_TRANSLATE,
    MEDIA_OPERATION_VIDEO_CREATE,
    MEDIA_OPERATION_VIDEO_EDIT,
    MEDIA_SHAPE_CHATGPT_OAUTH_RESPONSES_IMAGE,
    MEDIA_SHAPE_ELEVENLABS_SFX,
    MEDIA_SHAPE_GEMINI_NATIVE_OCR,
    MEDIA_SHAPE_GEMINI_TRANSCRIBE,
    MEDIA_SHAPE_GEMINI_TRANSLATE,
    MEDIA_SHAPE_GEMINI_TTS,
    MEDIA_SHAPE_MINIMAX_MUSIC,
    MEDIA_SHAPE_MISTRAL_IMAGE_TOOL,
    MEDIA_SHAPE_MISTRAL_OCR,
    MEDIA_SHAPE_OPENAI_AUDIO_GEN,
    MEDIA_SHAPE_OPENROUTER_AUDIO_GEN,
    MEDIA_SHAPE_VISION_OCR_CHAT,
    MediaSurface,
)

SOURCE_OPERATOR = "operator"
SOURCE_LEARNED = "learned"
SOURCE_MEASURED = "measured"
SOURCE_PROVIDER_LIST = "provider_list"
SOURCE_OPENROUTER_LIVE = "openrouter_live"
SOURCE_MODELS_DEV = "models_dev"
SOURCE_LITELLM = "litellm"
SOURCE_PROVIDER_DEFAULT = "provider_default"

FACT_MEDIA_PARAM_REQUIRED = "media_param_required"
FACT_MEDIA_PARAM_REFUSED = "media_param_refused"
FACT_MEDIA_PARAM_ENUM = "media_param_enum"
FACT_MEDIA_ENCODING_REFUSED = "media_encoding_refused"
FACT_MEDIA_MAX_UPLOAD_BYTES = "media_max_upload_bytes"
FACT_MEDIA_INPUT_MODE_REFUSED = "media_input_mode_refused"
FACT_MEDIA_VOICE_CATALOG = "media_voice_catalog"
_PROVIDER_WIDE_SUBJECT = "*"

#: Mirrors ``providers/recovery/facts.py`` TTL classes without importing ``providers``.
_STATED_FACT_TTL_SECONDS = 30 * 86_400.0
_INFERRED_FACT_TTL_SECONDS = 7 * 86_400.0
_MEDIA_FACT_TTL_SECONDS: Mapping[str, float] = {
    FACT_MEDIA_PARAM_REQUIRED: _STATED_FACT_TTL_SECONDS,
    FACT_MEDIA_PARAM_REFUSED: _STATED_FACT_TTL_SECONDS,
    FACT_MEDIA_PARAM_ENUM: _STATED_FACT_TTL_SECONDS,
    FACT_MEDIA_ENCODING_REFUSED: _STATED_FACT_TTL_SECONDS,
    FACT_MEDIA_MAX_UPLOAD_BYTES: _STATED_FACT_TTL_SECONDS,
    FACT_MEDIA_INPUT_MODE_REFUSED: _INFERRED_FACT_TTL_SECONDS,
    FACT_MEDIA_VOICE_CATALOG: _INFERRED_FACT_TTL_SECONDS,
}

#: Cross-provider quorum voting policy (``MM-2``, ``Q7=(a)``).
#: Only coarse modalities/operations and audio token prices may vote across
#: providers; host-specific enums, voices, limits, and transport modes must
#: never be inferred from sibling providers.
MEDIA_QUORUM_ALLOWED_FIELDS: frozenset[str] = frozenset(
    {
        "operations",
        "modalities",
        "input_audio_price",
        "output_audio_price",
    }
)
MEDIA_QUORUM_FORBIDDEN_FIELDS: frozenset[str] = frozenset(
    {
        "accepted_voices",
        "required_params",
        "refused_params",
        "mode",
        "accepted_sizes",
        "accepted_aspect_ratios",
        "accepted_resolutions",
        "accepted_durations",
        "input_modes",
        "preferred_input_mode",
    }
)
assert MEDIA_QUORUM_ALLOWED_FIELDS.isdisjoint(MEDIA_QUORUM_FORBIDDEN_FIELDS)


def media_field_may_quorum_vote(field_name: str) -> bool:
    """Return ``True`` iff ``field_name`` may use cross-provider quorum voting."""

    cleaned = field_name.strip()
    if cleaned in MEDIA_QUORUM_FORBIDDEN_FIELDS:
        return False
    return cleaned in MEDIA_QUORUM_ALLOWED_FIELDS


MediaFieldState = Literal["known", "unknown", "unsupported", "refused", "override"]
MediaFieldConfidence = Literal[
    "explicit", "probed", "declared", "inferred", "catalog", "none"
]


@dataclass(frozen=True, slots=True)
class MediaFieldValue[T]:
    """Immutable provenance envelope for one resolved media capability field."""

    value: T | None = None
    state: MediaFieldState = "unknown"
    source: str = "none"
    confidence: MediaFieldConfidence = "none"
    observed_at: str | None = None
    expires_at: str | None = None
    raw_key: str | None = None
    also: tuple[dict[str, Any], ...] = ()


def _json_safe_value(value: Any) -> Any:
    if isinstance(value, frozenset):
        return sorted(_json_safe_value(item) for item in value)
    if isinstance(value, set):
        return sorted(_json_safe_value(item) for item in value)
    if isinstance(value, tuple):
        return [_json_safe_value(item) for item in value]
    if isinstance(value, list):
        return [_json_safe_value(item) for item in value]
    if isinstance(value, Mapping):
        return {str(k): _json_safe_value(v) for k, v in value.items()}
    return value


def envelope_as_payload(
    envelope: Mapping[str, MediaFieldValue[Any]],
) -> dict[str, dict[str, Any]]:
    """Serialize a field provenance envelope into JSON-safe plain dicts."""

    return {
        name: {
            "value": _json_safe_value(entry.value),
            "state": entry.state,
            "source": entry.source,
            "confidence": entry.confidence,
            "observed_at": entry.observed_at,
            "expires_at": entry.expires_at,
            "raw_key": entry.raw_key,
            "also": [_json_safe_value(item) for item in entry.also],
        }
        for name, entry in sorted(envelope.items())
    }


def _confidence_for_source(source: str) -> MediaFieldConfidence:
    if source == SOURCE_OPERATOR:
        return "explicit"
    if source in {SOURCE_LEARNED, SOURCE_MEASURED}:
        return "probed"
    if source in {SOURCE_PROVIDER_LIST, SOURCE_PROVIDER_DEFAULT}:
        return "declared"
    if source in {SOURCE_OPENROUTER_LIVE, SOURCE_MODELS_DEV, SOURCE_LITELLM}:
        return "catalog"
    return "none"


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _format_iso_utc(dt: datetime) -> str:
    return dt.astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _fact_expires_at(
    observed_at: str | None,
    fact_kind: str,
    explicit_ttl: Any = None,
) -> str | None:
    parsed = _parse_iso_utc(observed_at)
    if parsed is None:
        return None
    if (
        isinstance(explicit_ttl, int | float)
        and not isinstance(explicit_ttl, bool)
        and explicit_ttl > 0
    ):
        ttl = float(explicit_ttl)
    else:
        ttl = _MEDIA_FACT_TTL_SECONDS.get(fact_kind, _INFERRED_FACT_TTL_SECONDS)
    return _format_iso_utc(parsed + timedelta(seconds=ttl))


class MediaEndpointSource(StrEnum):
    """Provenance rung identifiers ordered strongest-first."""

    OPERATOR = SOURCE_OPERATOR
    LEARNED = SOURCE_LEARNED
    MEASURED = SOURCE_MEASURED
    PROVIDER_LIST = SOURCE_PROVIDER_LIST
    OPENROUTER_LIVE = SOURCE_OPENROUTER_LIVE
    MODELS_DEV = SOURCE_MODELS_DEV
    LITELLM = SOURCE_LITELLM
    PROVIDER_DEFAULT = SOURCE_PROVIDER_DEFAULT


_CAPABILITY_OPERATIONS: frozenset[str] = frozenset(
    {
        MEDIA_OPERATION_IMAGE_GENERATE,
        MEDIA_OPERATION_IMAGE_EDIT,
        MEDIA_OPERATION_IMAGE_VARIATION,
        MEDIA_OPERATION_VIDEO_CREATE,
        MEDIA_OPERATION_VIDEO_EDIT,
        MEDIA_OPERATION_SPEECH,
        MEDIA_OPERATION_TRANSCRIBE,
        MEDIA_OPERATION_TRANSLATE,
        MEDIA_OPERATION_OCR,
        MEDIA_OPERATION_MUSIC_GENERATE,
        MEDIA_OPERATION_SFX_GENERATE,
    }
)

_SYNC_OPERATIONS: frozenset[str] = frozenset(
    {
        MEDIA_OPERATION_IMAGE_GENERATE,
        MEDIA_OPERATION_IMAGE_EDIT,
        MEDIA_OPERATION_IMAGE_VARIATION,
        MEDIA_OPERATION_SPEECH,
        MEDIA_OPERATION_TRANSCRIBE,
        MEDIA_OPERATION_TRANSLATE,
        MEDIA_OPERATION_OCR,
        MEDIA_OPERATION_MUSIC_GENERATE,
        MEDIA_OPERATION_SFX_GENERATE,
    }
)

_WORD_TO_OPERATIONS: Mapping[str, frozenset[str]] = {
    **dict.fromkeys(
        (
            "image",
            "image-generation",
            "image_generation",
            "images/generations",
            "text-to-image",
            "images",
            "predict",
        ),
        frozenset({MEDIA_OPERATION_IMAGE_GENERATE}),
    ),
    **dict.fromkeys(
        (
            "image_edit",
            "image-edit",
            "image_editing",
            "images/edits",
            "image-to-image",
        ),
        frozenset({MEDIA_OPERATION_IMAGE_EDIT}),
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
        frozenset({MEDIA_OPERATION_VIDEO_CREATE}),
    ),
    **dict.fromkeys(
        ("speech", "audio_speech", "audio/speech", "text-to-speech", "tts"),
        frozenset({MEDIA_OPERATION_SPEECH}),
    ),
    **dict.fromkeys(
        (
            "transcription",
            "audio_transcription",
            "audio/transcriptions",
            "automatic-speech-recognition",
            "asr",
            "stt",
            "transcribe",
            "realtime_transcription",
            "realtime/transcription_sessions",
        ),
        frozenset({MEDIA_OPERATION_TRANSCRIBE}),
    ),
    **dict.fromkeys(
        (
            "audio/translations",
            "translation",
            "translate",
            "audio_translation",
        ),
        frozenset({MEDIA_OPERATION_TRANSLATE}),
    ),
    **dict.fromkeys(
        ("ocr", "document-ocr", "document_ocr"),
        frozenset({MEDIA_OPERATION_OCR}),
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
        ),
        frozenset({MEDIA_OPERATION_MUSIC_GENERATE}),
    ),
    **dict.fromkeys(
        (
            "sfx",
            "sound_effects",
            "sound-effects",
            "sound_generation",
            "sound-generation",
            "audio/sound-effects",
        ),
        frozenset({MEDIA_OPERATION_SFX_GENERATE}),
    ),
    **dict.fromkeys(
        ("audio",),
        frozenset({MEDIA_OPERATION_SPEECH, MEDIA_OPERATION_TRANSCRIBE}),
    ),
}

_CAPABILITY_FLAG_TO_OPERATIONS: tuple[tuple[str, str], ...] = (
    ("ocr", MEDIA_OPERATION_OCR),
    ("audio_speech", MEDIA_OPERATION_SPEECH),
    ("audio_transcription", MEDIA_OPERATION_TRANSCRIBE),
    ("realtime_transcription", MEDIA_OPERATION_TRANSCRIBE),
    ("image_generation", MEDIA_OPERATION_IMAGE_GENERATE),
)

_JSON_ONLY_SHAPES: frozenset[str] = frozenset(
    {
        MEDIA_SHAPE_GEMINI_TTS,
        MEDIA_SHAPE_GEMINI_TRANSCRIBE,
        MEDIA_SHAPE_GEMINI_TRANSLATE,
        MEDIA_SHAPE_MISTRAL_IMAGE_TOOL,
        MEDIA_SHAPE_CHATGPT_OAUTH_RESPONSES_IMAGE,
        MEDIA_SHAPE_MISTRAL_OCR,
        MEDIA_SHAPE_GEMINI_NATIVE_OCR,
        MEDIA_SHAPE_VISION_OCR_CHAT,
        MEDIA_SHAPE_OPENAI_AUDIO_GEN,
        MEDIA_SHAPE_OPENROUTER_AUDIO_GEN,
        MEDIA_SHAPE_ELEVENLABS_SFX,
        MEDIA_SHAPE_MINIMAX_MUSIC,
    }
)
_MULTIPART_OPERATIONS: frozenset[str] = frozenset(
    {
        MEDIA_OPERATION_TRANSCRIBE,
        MEDIA_OPERATION_TRANSLATE,
        MEDIA_OPERATION_VIDEO_CREATE,
        MEDIA_OPERATION_OCR,
    }
)
_TEMPERATURE_MEDIA_OPERATIONS: frozenset[str] = frozenset(
    {
        MEDIA_OPERATION_TRANSCRIBE,
        MEDIA_OPERATION_TRANSLATE,
    }
)

#: OpenRouter ``supported_parameters`` names that are chat/reasoning/tool-only
#: and must not leak onto media capability profiles or media request schemas
#: (``D5``, ``IV.16``). ``temperature`` is handled separately: valid on
#: transcription/translation doors, excluded on other media-only models.
CHAT_ONLY_OPENROUTER_PARAMETERS: frozenset[str] = frozenset(
    {
        "frequency_penalty",
        "function_call",
        "functions",
        "include_reasoning",
        "logit_bias",
        "logprobs",
        "max_completion_tokens",
        "max_tokens",
        "min_p",
        "parallel_tool_calls",
        "prediction",
        "presence_penalty",
        "reasoning",
        "reasoning_effort",
        "repetition_penalty",
        "stop",
        "strict_tool_schemas",
        "structured_outputs",
        "tool_choice",
        "tools",
        "top_a",
        "top_k",
        "top_logprobs",
        "top_p",
        "verbosity",
        "web_search_options",
    }
)


def _filter_openrouter_media_parameters(
    params: frozenset[str], operations: frozenset[str]
) -> frozenset[str]:
    """Strip chat-only OpenRouter parameter names from a media profile."""

    keep_temperature = bool(operations & _TEMPERATURE_MEDIA_OPERATIONS)
    return frozenset(
        name
        for name in params
        if name not in CHAT_ONLY_OPENROUTER_PARAMETERS
        and (name != "temperature" or keep_temperature)
    )


@dataclass(frozen=True, slots=True)
class MediaCapabilityInputs:
    """All metadata inputs consulted when resolving one ref's capability profile."""

    provider_info: ProviderModelInfo | None = None
    surfaces: Sequence[MediaSurface] = ()
    openrouter_live: LiveModel | None = None
    models_dev_entry: Mapping[str, Any] | None = None
    litellm_entry: LiteLLMModel | None = None
    learned_facts: Sequence[Mapping[str, Any] | Any] = ()
    operator_overrides: Mapping[str, Any] = field(default_factory=dict)
    provider_list_as_of: str | None = None
    openrouter_live_as_of: str | None = None
    models_dev_as_of: str | None = None
    litellm_as_of: str | None = None


@dataclass(frozen=True, slots=True)
class MediaCapabilityProfile:
    """Resolved media capabilities and field-level provenance for one ref."""

    operations: frozenset[str] = frozenset()
    sync_mode: str = "unknown"
    accepts_encodings: frozenset[str] = frozenset()
    supports_mask: bool | None = None
    max_input_images: int | None = None
    accepted_sizes: tuple[str, ...] | None = None
    accepted_aspect_ratios: tuple[str, ...] | None = None
    accepted_resolutions: tuple[str, ...] | None = None
    accepted_durations: tuple[int | float, ...] | None = None
    accepted_formats: tuple[str, ...] | None = None
    accepted_voices: tuple[str, ...] | None = None
    supports_streaming: bool | None = None
    supported_generation_methods: frozenset[str] = frozenset()
    supported_parameters: frozenset[str] = frozenset()
    required_params: frozenset[str] = frozenset()
    refused_params: frozenset[str] = frozenset()
    field_provenance: Mapping[str, tuple[str, str | None]] = field(default_factory=dict)
    max_upload_bytes: int | None = None
    refused_input_modes: frozenset[str] = frozenset()
    envelope: Mapping[str, MediaFieldValue[Any]] = field(default_factory=dict)


def _safe_published_row(info: ProviderModelInfo | None) -> Mapping[str, Any]:
    if info is None or not info.published_row:
        return {}
    try:
        parsed = json.loads(info.published_row)
    except ValueError, TypeError:
        return {}
    return parsed if isinstance(parsed, Mapping) else {}


def _string_tuple(value: Any) -> tuple[str, ...] | None:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        return None
    items = [
        entry.strip() for entry in value if isinstance(entry, str) and entry.strip()
    ]
    return tuple(dict.fromkeys(items)) if items else None


def _number_tuple(value: Any) -> tuple[int | float, ...] | None:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        return None
    numbers: list[int | float] = []
    for entry in value:
        if isinstance(entry, bool) or not isinstance(entry, int | float):
            continue
        if entry not in numbers:
            numbers.append(entry)
    return tuple(numbers) if numbers else None


def _generation_methods_from_row(row: Mapping[str, Any]) -> frozenset[str]:
    for key in ("supportedGenerationMethods", "supported_generation_methods"):
        raw = row.get(key)
        if isinstance(raw, Sequence) and not isinstance(raw, str | bytes | bytearray):
            cleaned = frozenset(
                item.strip() for item in raw if isinstance(item, str) and item.strip()
            )
            if cleaned:
                return cleaned
    return frozenset()


def _operations_from_modalities(
    modalities: DeclaredModalities | None,
) -> frozenset[str]:
    if modalities is None:
        return frozenset()
    inputs = {modality_word(word) for word in modalities.inputs}
    outputs = {modality_word(word) for word in modalities.outputs}
    ops: set[str] = set()
    if "image" in outputs:
        ops.add(MEDIA_OPERATION_IMAGE_GENERATE)
        if "image" in inputs:
            ops.add(MEDIA_OPERATION_IMAGE_EDIT)
    if "video" in outputs:
        ops.add(MEDIA_OPERATION_VIDEO_CREATE)
    if "audio" in outputs:
        ops.add(MEDIA_OPERATION_SPEECH)
    if "audio" in inputs and "text" in outputs:
        ops.add(MEDIA_OPERATION_TRANSCRIBE)
    if "ocr" in outputs:
        ops.add(MEDIA_OPERATION_OCR)
    return frozenset(ops)


def _operations_from_words(words: Iterable[str] | None) -> frozenset[str]:
    if words is None:
        return frozenset()
    ops: set[str] = set()
    for word in words:
        if not isinstance(word, str):
            continue
        mapped = _WORD_TO_OPERATIONS.get(kind_word_key(word))
        if mapped:
            ops.update(mapped)
    return frozenset(ops)


def _modalities_from_mapping(
    entry: Mapping[str, Any] | None,
) -> DeclaredModalities | None:
    if not isinstance(entry, Mapping):
        return None
    for in_vals, out_vals in (
        (
            (entry.get("architecture") or {}).get("input_modalities")
            if isinstance(entry.get("architecture"), Mapping)
            else None,
            (entry.get("architecture") or {}).get("output_modalities")
            if isinstance(entry.get("architecture"), Mapping)
            else None,
        ),
        (entry.get("input_modalities"), entry.get("output_modalities")),
        (
            (entry.get("modalities") or {}).get("input")
            if isinstance(entry.get("modalities"), Mapping)
            else None,
            (entry.get("modalities") or {}).get("output")
            if isinstance(entry.get("modalities"), Mapping)
            else None,
        ),
    ):
        inputs = _string_tuple(in_vals)
        outputs = _string_tuple(out_vals)
        if inputs is not None and outputs is not None:
            return DeclaredModalities(
                inputs=tuple(word.lower() for word in inputs),
                outputs=tuple(word.lower() for word in outputs),
            )
    return None


def _row_words(row: Mapping[str, Any]) -> tuple[str, ...]:
    words: list[str] = []
    for key in (
        "model_type",
        "type",
        "reported_type",
        "mode",
        "task",
        "sub_type",
        "pipeline_tag",
    ):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            words.append(val.strip())
    for key in (
        "supported_endpoint_types",
        "supported_endpoints",
        "endpoints",
        "supportedGenerationMethods",
        "supported_generation_methods",
    ):
        seq = _string_tuple(row.get(key))
        if seq:
            words.extend(seq)
    return tuple(words)


def _operations_from_capabilities(row: Mapping[str, Any]) -> frozenset[str]:
    caps = row.get("capabilities")
    if not isinstance(caps, Mapping):
        return frozenset()
    ops: set[str] = set()
    for flag, operation in _CAPABILITY_FLAG_TO_OPERATIONS:
        if caps.get(flag) is True:
            ops.add(operation)
    if caps.get("audio") is True and caps.get("completion_chat") is True:
        ops.add(MEDIA_OPERATION_TRANSCRIBE)
    return frozenset(ops)


def _operations_from_provider_info(
    info: ProviderModelInfo | None,
    row: Mapping[str, Any],
    methods: frozenset[str],
) -> frozenset[str]:
    if info is None and not row:
        return frozenset()
    ops: set[str] = set()
    declared = None if info is None else info.declared
    if declared is not None:
        ops.update(_operations_from_modalities(declared.modalities))
        if declared.model_type is not None:
            ops.update(_operations_from_words((declared.model_type,)))
        ops.update(_operations_from_words(declared.endpoints))
    if row:
        ops.update(_operations_from_modalities(_modalities_from_mapping(row)))
        ops.update(_operations_from_words(_row_words(row)))
        ops.update(_operations_from_capabilities(row))
    ops.update(_operations_from_words(methods))
    return frozenset(ops)


def _operations_from_models_dev(entry: Mapping[str, Any] | None) -> frozenset[str]:
    if not isinstance(entry, Mapping):
        return frozenset()
    ops: set[str] = set(_operations_from_modalities(_modalities_from_mapping(entry)))
    words: list[str] = []
    for key in ("mode", "type"):
        val = entry.get(key)
        if isinstance(val, str) and val.strip():
            words.append(val.strip())
    ops.update(_operations_from_words(words))
    return frozenset(ops)


def _operations_from_litellm(entry: LiteLLMModel | None) -> frozenset[str]:
    if entry is None:
        return frozenset()
    ops: set[str] = set()
    if entry.modalities is not None:
        ops.update(_operations_from_modalities(entry.modalities.value))
    if entry.words is not None:
        ops.update(_operations_from_words(entry.words.value))
    if entry.endpoints is not None:
        ops.update(_operations_from_words(entry.endpoints.value))
    return frozenset(ops)


def _surface_encodings(surface: MediaSurface) -> frozenset[str]:
    if surface.encoding == MEDIA_ENCODING_JSON:
        return frozenset({"json"})
    if surface.shape in _JSON_ONLY_SHAPES:
        return frozenset({"json"})
    if surface.operation == MEDIA_OPERATION_IMAGE_EDIT:
        return frozenset({"multipart", "json"})
    if surface.operation in _MULTIPART_OPERATIONS:
        return frozenset({"multipart"})
    return frozenset({"json"})


@dataclass(frozen=True, slots=True)
class _LearnedParamFacts:
    required: frozenset[str]
    refused: frozenset[str]
    enums: dict[str, tuple[str, ...]]
    refused_encodings: frozenset[str]
    refused_input_modes: frozenset[str]
    max_upload_bytes: int | None
    voice_catalog: tuple[str, ...] | None
    required_meta: tuple[str | None, str | None] = (None, None)
    refused_meta: tuple[str | None, str | None] = (None, None)
    enum_meta: Mapping[str, tuple[str | None, str | None]] = field(default_factory=dict)
    encoding_refused_meta: tuple[str | None, str | None] = (None, None)
    input_mode_refused_meta: tuple[str | None, str | None] = (None, None)
    max_upload_meta: tuple[str | None, str | None] = (None, None)
    voice_catalog_meta: tuple[str | None, str | None] = (None, None)


def is_fact_stale(fact: object, now: datetime) -> bool:
    """Return whether a learned fact row or object is retired or stale."""

    if isinstance(fact, Mapping):
        if bool(fact.get("retired")):
            return True
        if "stale" in fact:
            return bool(fact.get("stale"))
        confirmed_raw = fact.get("last_confirmed_at") or fact.get("learned_at")
        confirmed = _parse_iso_utc(
            confirmed_raw if isinstance(confirmed_raw, str) else None
        )
        if confirmed is None:
            return False
        explicit_ttl = fact.get("ttl_seconds")
        fact_kind = str(fact.get("fact_kind") or "")
        if (
            isinstance(explicit_ttl, int | float)
            and not isinstance(explicit_ttl, bool)
            and explicit_ttl > 0
        ):
            ttl = float(explicit_ttl)
        else:
            ttl = _MEDIA_FACT_TTL_SECONDS.get(fact_kind, _INFERRED_FACT_TTL_SECONDS)
        return (now - confirmed).total_seconds() > ttl
    if bool(getattr(fact, "retired", False)):
        return True
    checker = getattr(fact, "is_stale", None)
    if callable(checker):
        return bool(checker(now))
    return False


def _fact_field(fact: object, name: str, default: Any = None) -> Any:
    if isinstance(fact, Mapping):
        return fact.get(name, default)
    return getattr(fact, name, default)


def _newest_meta(
    current: tuple[str | None, str | None],
    observed: str | None,
    expires: str | None,
) -> tuple[str | None, str | None]:
    if not observed:
        return current
    if not current[0] or observed >= current[0]:
        return (observed, expires)
    return current


def _positive_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def _param_facts(
    learned_facts: Sequence[Mapping[str, Any] | Any],
    *,
    operations: frozenset[str] = frozenset(),
    now: datetime | None = None,
) -> _LearnedParamFacts:
    """Extract fresh, operation-scoped learned media facts and their clocks.

    Facts whose ``detail`` carries an ``<operation>:<field>`` prefix only apply
    when ``operations`` is empty or includes that operation. Legacy unprefixed
    facts (no ``:``) remain applicable across operations. For contradicting
    enum rows, the newest ``last_confirmed_at``/``learned_at`` timestamp wins.
    """
    effective_now = now if now is not None else datetime.now(UTC)
    latest: dict[str, tuple[str, str, str | None, str | None]] = {}
    enum_latest: dict[str, tuple[tuple[str, ...], str, str | None, str | None]] = {}
    refused_encodings: set[str] = set()
    refused_input_modes: set[str] = set()
    encoding_meta: tuple[str | None, str | None] = (None, None)
    input_mode_meta: tuple[str | None, str | None] = (None, None)
    max_upload: tuple[int, str, str | None, str | None] | None = None
    voice_catalog: tuple[tuple[str, ...], bool, str, str | None, str | None] | None = (
        None
    )

    for row in learned_facts:
        if is_fact_stale(row, effective_now):
            continue
        fact_kind = str(_fact_field(row, "fact_kind") or "")
        detail = str(_fact_field(row, "detail") or "")
        raw_confirmed = (
            _fact_field(row, "last_confirmed_at")
            or _fact_field(row, "learned_at")
            or ""
        )
        confirmed = str(raw_confirmed)
        observed = confirmed.strip() or None
        expires = _fact_expires_at(observed, fact_kind, _fact_field(row, "ttl_seconds"))
        fact_subject = str(_fact_field(row, "model_id") or "").strip()
        is_provider_wide = fact_subject == _PROVIDER_WIDE_SUBJECT

        prefix, sep, field_name = detail.partition(":")
        if sep:
            op_name = prefix.strip()
            if operations and op_name not in operations:
                continue
            target = field_name.strip()
        else:
            target = detail.strip()

        if fact_kind == FACT_MEDIA_VOICE_CATALOG:
            voices = _string_tuple(_fact_field(row, "value"))
            if voices:
                is_specific = not is_provider_wide
                if voice_catalog is None:
                    voice_catalog = (voices, is_specific, confirmed, observed, expires)
                else:
                    _, prev_specific, prev_confirmed, _, _ = voice_catalog
                    if (is_specific and not prev_specific) or (
                        is_specific == prev_specific and confirmed >= prev_confirmed
                    ):
                        voice_catalog = (
                            voices,
                            is_specific,
                            confirmed,
                            observed,
                            expires,
                        )
            continue

        if fact_kind == FACT_MEDIA_MAX_UPLOAD_BYTES:
            limit = _positive_int(_fact_field(row, "value"))
            if limit is not None and (max_upload is None or confirmed >= max_upload[1]):
                max_upload = (limit, confirmed, observed, expires)
            continue

        if not target:
            continue
        if fact_kind in {FACT_MEDIA_PARAM_REQUIRED, FACT_MEDIA_PARAM_REFUSED}:
            prev = latest.get(target)
            if prev is None or confirmed > prev[1]:
                latest[target] = (fact_kind, confirmed, observed, expires)
        elif fact_kind == FACT_MEDIA_PARAM_ENUM:
            vals = _string_tuple(_fact_field(row, "value"))
            if vals:
                prev_enum = enum_latest.get(target)
                if prev_enum is None or confirmed >= prev_enum[1]:
                    enum_latest[target] = (vals, confirmed, observed, expires)
        elif fact_kind == FACT_MEDIA_ENCODING_REFUSED:
            refused_encodings.add(target.lower())
            encoding_meta = _newest_meta(encoding_meta, observed, expires)
        elif fact_kind == FACT_MEDIA_INPUT_MODE_REFUSED:
            refused_input_modes.add(target.lower())
            input_mode_meta = _newest_meta(input_mode_meta, observed, expires)

    required = frozenset(
        name
        for name, (kind, _, _, _) in latest.items()
        if kind == FACT_MEDIA_PARAM_REQUIRED
    )
    refused = frozenset(
        name
        for name, (kind, _, _, _) in latest.items()
        if kind == FACT_MEDIA_PARAM_REFUSED
    )
    req_meta: tuple[str | None, str | None] = (None, None)
    ref_meta: tuple[str | None, str | None] = (None, None)
    for kind, _, obs, exp in latest.values():
        if kind == FACT_MEDIA_PARAM_REQUIRED:
            req_meta = _newest_meta(req_meta, obs, exp)
        elif kind == FACT_MEDIA_PARAM_REFUSED:
            ref_meta = _newest_meta(ref_meta, obs, exp)
    enums = {name: vals for name, (vals, _, _, _) in enum_latest.items()}
    enum_meta = {name: (obs, exp) for name, (_, _, obs, exp) in enum_latest.items()}

    return _LearnedParamFacts(
        required=required,
        refused=refused,
        enums=enums,
        refused_encodings=frozenset(refused_encodings),
        refused_input_modes=frozenset(refused_input_modes),
        max_upload_bytes=None if max_upload is None else max_upload[0],
        voice_catalog=None if voice_catalog is None else voice_catalog[0],
        required_meta=req_meta,
        refused_meta=ref_meta,
        enum_meta=enum_meta,
        encoding_refused_meta=encoding_meta,
        input_mode_refused_meta=input_mode_meta,
        max_upload_meta=(
            (None, None) if max_upload is None else (max_upload[2], max_upload[3])
        ),
        voice_catalog_meta=(
            (None, None)
            if voice_catalog is None
            else (voice_catalog[3], voice_catalog[4])
        ),
    )


def _matching_surfaces(
    surfaces: Sequence[MediaSurface], operations: frozenset[str]
) -> tuple[MediaSurface, ...]:
    if not surfaces:
        return ()
    if not operations:
        return tuple(surfaces)
    matched = tuple(s for s in surfaces if s.operation in operations)
    return matched if matched else ()


def resolve_media_capability_profile(
    ref: str,
    inputs: MediaCapabilityInputs,
    *,
    operations: Iterable[str] | None = None,
    now: datetime | None = None,
) -> MediaCapabilityProfile:
    """Resolve one ref's unified :class:`MediaCapabilityProfile` across all rungs."""

    _ref_provider, _ref_sep, _ref_tail = ref.partition("/")
    target_id = _ref_tail if _ref_sep else _ref_provider
    provenance: dict[str, tuple[str, str | None]] = {}
    info = inputs.provider_info
    row = _safe_published_row(info)
    overrides = inputs.operator_overrides or {}
    methods = _generation_methods_from_row(row)
    if methods:
        provenance["supported_generation_methods"] = (
            SOURCE_PROVIDER_LIST,
            inputs.provider_list_as_of,
        )

    # -- operations ladder (operator -> provider -> openrouter -> models.dev -> litellm -> surfaces)
    profile_operations: frozenset[str] = frozenset()
    override_ops = _string_tuple(overrides.get("operations"))
    if override_ops is not None:
        profile_operations = frozenset(
            op for op in override_ops if op in _CAPABILITY_OPERATIONS
        )
        if profile_operations:
            provenance["operations"] = (SOURCE_OPERATOR, None)

    if not profile_operations:
        provider_ops = _operations_from_provider_info(info, row, methods)
        if provider_ops:
            profile_operations = provider_ops
            provenance["operations"] = (
                SOURCE_PROVIDER_LIST,
                inputs.provider_list_as_of,
            )

    if not profile_operations and inputs.openrouter_live is not None:
        live_ops = _operations_from_modalities(inputs.openrouter_live.modalities)
        if live_ops:
            profile_operations = live_ops
            provenance["operations"] = (
                SOURCE_OPENROUTER_LIVE,
                inputs.openrouter_live_as_of,
            )

    if not profile_operations and inputs.models_dev_entry is not None:
        md_ops = _operations_from_models_dev(inputs.models_dev_entry)
        if md_ops:
            profile_operations = md_ops
            provenance["operations"] = (SOURCE_MODELS_DEV, inputs.models_dev_as_of)

    if not profile_operations and inputs.litellm_entry is not None:
        ll_ops = _operations_from_litellm(inputs.litellm_entry)
        if ll_ops:
            profile_operations = ll_ops
            provenance["operations"] = (SOURCE_LITELLM, inputs.litellm_as_of)

    if not profile_operations and inputs.surfaces:
        surface_ops = frozenset(
            s.operation
            for s in inputs.surfaces
            if s.operation in _CAPABILITY_OPERATIONS
        )
        if surface_ops:
            profile_operations = surface_ops
            provenance["operations"] = (SOURCE_PROVIDER_DEFAULT, None)

    # -- supported_parameters -------------------------------------------------
    supported_params: frozenset[str] = frozenset()
    if info is not None and info.supported_parameters is not None:
        supported_params = info.supported_parameters
        provenance["supported_parameters"] = (
            SOURCE_PROVIDER_LIST,
            inputs.provider_list_as_of,
        )
    else:
        row_params = _string_tuple(row.get("supported_parameters"))
        if row_params is not None:
            supported_params = frozenset(row_params)
            provenance["supported_parameters"] = (
                SOURCE_PROVIDER_LIST,
                inputs.provider_list_as_of,
            )
        elif (
            inputs.openrouter_live is not None
            and inputs.openrouter_live.supported_parameters is not None
        ):
            filtered = _filter_openrouter_media_parameters(
                inputs.openrouter_live.supported_parameters, profile_operations
            )
            if filtered:
                supported_params = filtered
                provenance["supported_parameters"] = (
                    SOURCE_OPENROUTER_LIVE,
                    inputs.openrouter_live_as_of,
                )

    # -- sync_mode ------------------------------------------------------------
    sync_mode = "unknown"
    if isinstance(overrides.get("sync_mode"), str) and overrides["sync_mode"].strip():
        sync_mode = overrides["sync_mode"].strip()
        provenance["sync_mode"] = (SOURCE_OPERATOR, None)
    elif (
        MEDIA_OPERATION_VIDEO_CREATE in profile_operations
        or MEDIA_OPERATION_VIDEO_EDIT in profile_operations
        or any(m.lower() == "predictlongrunning" for m in methods)
    ):
        sync_mode = "async_job"
        provenance["sync_mode"] = provenance.get(
            "operations", (SOURCE_PROVIDER_DEFAULT, None)
        )
    elif profile_operations & _SYNC_OPERATIONS:
        sync_mode = "sync"
        provenance["sync_mode"] = provenance.get(
            "operations", (SOURCE_PROVIDER_DEFAULT, None)
        )

    matched_surfaces = _matching_surfaces(inputs.surfaces, profile_operations)
    # Scope learned param facts to the caller's requested operations when
    # supplied, otherwise to the profile's resolved operations.
    fact_operations = (
        frozenset(op.strip() for op in operations if isinstance(op, str) and op.strip())
        if operations is not None
        else profile_operations
    )
    facts = _param_facts(
        inputs.learned_facts,
        operations=fact_operations,
        now=now,
    )
    learned_required = facts.required
    learned_refused = facts.refused
    learned_enums = facts.enums
    refused_encodings = facts.refused_encodings
    refused_input_modes = facts.refused_input_modes

    # -- encodings ------------------------------------------------------------
    accepts_encodings: frozenset[str] = frozenset()
    override_encodings = _string_tuple(overrides.get("accepts_encodings"))
    if override_encodings is not None:
        accepts_encodings = frozenset(enc.lower() for enc in override_encodings)
        provenance["accepts_encodings"] = (SOURCE_OPERATOR, None)
    elif matched_surfaces:
        encs: set[str] = set()
        for surface in matched_surfaces:
            encs.update(_surface_encodings(surface))
        encs.difference_update(refused_encodings)
        accepts_encodings = frozenset(encs)
        if accepts_encodings:
            provenance["accepts_encodings"] = (SOURCE_PROVIDER_DEFAULT, None)

    # -- streaming ------------------------------------------------------------
    supports_streaming: bool | None = None
    if isinstance(overrides.get("supports_streaming"), bool):
        supports_streaming = overrides["supports_streaming"]
        provenance["supports_streaming"] = (SOURCE_OPERATOR, None)
    elif matched_surfaces:
        supports_streaming = any(s.stream for s in matched_surfaces)
        provenance["supports_streaming"] = (SOURCE_PROVIDER_DEFAULT, None)

    # -- formats & voices -----------------------------------------------------
    accepted_formats: tuple[str, ...] | None = _string_tuple(
        overrides.get("accepted_formats")
    )
    if accepted_formats is not None:
        provenance["accepted_formats"] = (SOURCE_OPERATOR, None)
    elif "response_format" in learned_enums:
        accepted_formats = learned_enums["response_format"]
        provenance["accepted_formats"] = (SOURCE_LEARNED, None)
    elif row_formats := _string_tuple(
        row.get("supported_formats") or row.get("formats")
    ):
        accepted_formats = row_formats
        provenance["accepted_formats"] = (
            SOURCE_PROVIDER_LIST,
            inputs.provider_list_as_of,
        )
    else:
        surface_formats = [
            fmt for s in matched_surfaces if s.formats for fmt in s.formats
        ]
        if surface_formats:
            accepted_formats = tuple(dict.fromkeys(surface_formats))
            provenance["accepted_formats"] = (SOURCE_PROVIDER_DEFAULT, None)

    accepted_voices: tuple[str, ...] | None = _string_tuple(
        overrides.get("accepted_voices")
    )
    voice_raw_key: str | None = None
    voice_meta: tuple[str | None, str | None] = (None, None)
    voice_also: list[dict[str, Any]] = []
    if accepted_voices is not None:
        provenance["accepted_voices"] = (SOURCE_OPERATOR, None)
        if facts.voice_catalog:
            voice_also.append(
                {
                    "source": SOURCE_LEARNED,
                    "raw_key": FACT_MEDIA_VOICE_CATALOG,
                    "value": list(facts.voice_catalog),
                    "observed_at": facts.voice_catalog_meta[0],
                }
            )
    elif "voice" in learned_enums:
        accepted_voices = learned_enums["voice"]
        provenance["accepted_voices"] = (SOURCE_LEARNED, None)
        voice_raw_key = FACT_MEDIA_PARAM_ENUM
        voice_meta = facts.enum_meta.get("voice", (None, None))
    elif facts.voice_catalog is not None:
        accepted_voices = facts.voice_catalog
        provenance["accepted_voices"] = (SOURCE_LEARNED, facts.voice_catalog_meta[0])
        voice_raw_key = FACT_MEDIA_VOICE_CATALOG
        voice_meta = facts.voice_catalog_meta
    elif row_voices := _string_tuple(row.get("supported_voices") or row.get("voices")):
        accepted_voices = row_voices
        provenance["accepted_voices"] = (
            SOURCE_PROVIDER_LIST,
            inputs.provider_list_as_of,
        )
        voice_raw_key = "supported_voices" if row.get("supported_voices") else "voices"
    elif (
        inputs.openrouter_live is not None
        and inputs.openrouter_live.own_list
        and inputs.openrouter_live.match == LIVE_MATCH_EXACT
        and len(inputs.openrouter_live.slugs) == 1
        and inputs.openrouter_live.slugs[0].strip().lower() == target_id.strip().lower()
        and inputs.openrouter_live.supported_voices
    ):
        # Q8=(a): OpenRouter voice IDs apply ONLY to open_router's own exact
        # slug -- never matched onto sibling providers sharing a bare model id.
        accepted_voices = inputs.openrouter_live.supported_voices
        provenance["accepted_voices"] = (
            SOURCE_OPENROUTER_LIVE,
            inputs.openrouter_live_as_of,
        )
        voice_raw_key = "supported_voices"
    else:
        surface_voices = [
            voice for s in matched_surfaces if s.voices for voice in s.voices
        ]
        if surface_voices:
            accepted_voices = tuple(dict.fromkeys(surface_voices))
            provenance["accepted_voices"] = (SOURCE_PROVIDER_DEFAULT, None)
            voice_raw_key = "voices"

    # -- sizes, aspect_ratios, resolutions, durations, mask, max_input_images -
    accepted_sizes = _resolve_string_list_field(
        "accepted_sizes",
        overrides,
        learned_enums.get("size"),
        row,
        ("supported_sizes", "sizes"),
        provenance,
        inputs.provider_list_as_of,
    )
    accepted_aspect_ratios = _resolve_string_list_field(
        "accepted_aspect_ratios",
        overrides,
        learned_enums.get("aspect_ratio"),
        row,
        ("supported_aspect_ratios", "aspect_ratios"),
        provenance,
        inputs.provider_list_as_of,
    )
    accepted_resolutions = _resolve_string_list_field(
        "accepted_resolutions",
        overrides,
        learned_enums.get("resolution"),
        row,
        ("supported_resolutions", "resolutions"),
        provenance,
        inputs.provider_list_as_of,
    )

    accepted_durations = _number_tuple(overrides.get("accepted_durations"))
    if accepted_durations is not None:
        provenance["accepted_durations"] = (SOURCE_OPERATOR, None)
    elif row_durations := _number_tuple(
        row.get("supported_durations") or row.get("durations")
    ):
        accepted_durations = row_durations
        provenance["accepted_durations"] = (
            SOURCE_PROVIDER_LIST,
            inputs.provider_list_as_of,
        )

    supports_mask: bool | None = None
    if isinstance(overrides.get("supports_mask"), bool):
        supports_mask = overrides["supports_mask"]
        provenance["supports_mask"] = (SOURCE_OPERATOR, None)
    elif isinstance(row.get("supports_mask"), bool):
        supports_mask = row["supports_mask"]
        provenance["supports_mask"] = (
            SOURCE_PROVIDER_LIST,
            inputs.provider_list_as_of,
        )

    max_input_images: int | None = None
    raw_max_images = overrides.get("max_input_images")
    if (
        isinstance(raw_max_images, int)
        and not isinstance(raw_max_images, bool)
        and raw_max_images > 0
    ):
        max_input_images = raw_max_images
        provenance["max_input_images"] = (SOURCE_OPERATOR, None)
    else:
        row_max_images = row.get("max_input_images")
        if (
            isinstance(row_max_images, int)
            and not isinstance(row_max_images, bool)
            and row_max_images > 0
        ):
            max_input_images = row_max_images
            provenance["max_input_images"] = (
                SOURCE_PROVIDER_LIST,
                inputs.provider_list_as_of,
            )

    # -- max_upload_bytes -----------------------------------------------------
    max_upload_bytes: int | None = _positive_int(overrides.get("max_upload_bytes"))
    if max_upload_bytes is not None:
        provenance["max_upload_bytes"] = (SOURCE_OPERATOR, None)
    elif facts.max_upload_bytes is not None:
        max_upload_bytes = facts.max_upload_bytes
        provenance["max_upload_bytes"] = (SOURCE_LEARNED, facts.max_upload_meta[0])
    else:
        row_max_upload = _positive_int(row.get("max_upload_bytes"))
        if row_max_upload is not None:
            max_upload_bytes = row_max_upload
            provenance["max_upload_bytes"] = (
                SOURCE_PROVIDER_LIST,
                inputs.provider_list_as_of,
            )

    # -- required_params / refused_params -------------------------------------
    op_req = frozenset(_string_tuple(overrides.get("required_params")) or ())
    op_ref = frozenset(_string_tuple(overrides.get("refused_params")) or ())
    required_params = op_req | (learned_required - op_ref)
    refused_params = op_ref | (learned_refused - op_req)
    if op_req:
        provenance["required_params"] = (SOURCE_OPERATOR, None)
    elif learned_required:
        provenance["required_params"] = (SOURCE_LEARNED, None)
    if op_ref:
        provenance["refused_params"] = (SOURCE_OPERATOR, None)
    elif learned_refused:
        provenance["refused_params"] = (SOURCE_LEARNED, None)
    if refused_input_modes:
        provenance["refused_input_modes"] = (
            SOURCE_LEARNED,
            facts.input_mode_refused_meta[0],
        )

    envelope = _build_field_envelope(
        provenance=provenance,
        operations=profile_operations,
        sync_mode=sync_mode,
        accepts_encodings=accepts_encodings,
        supports_mask=supports_mask,
        max_input_images=max_input_images,
        max_upload_bytes=max_upload_bytes,
        accepted_sizes=accepted_sizes,
        accepted_aspect_ratios=accepted_aspect_ratios,
        accepted_resolutions=accepted_resolutions,
        accepted_durations=accepted_durations,
        accepted_formats=accepted_formats,
        accepted_voices=accepted_voices,
        supports_streaming=supports_streaming,
        supported_generation_methods=methods,
        supported_parameters=supported_params,
        required_params=required_params,
        refused_params=refused_params,
        refused_input_modes=refused_input_modes,
        refused_encodings=refused_encodings,
        learned_facts=facts,
        voice_raw_key=voice_raw_key,
        voice_meta=voice_meta,
        voice_also=tuple(voice_also),
    )

    return MediaCapabilityProfile(
        operations=profile_operations,
        sync_mode=sync_mode,
        accepts_encodings=accepts_encodings,
        supports_mask=supports_mask,
        max_input_images=max_input_images,
        accepted_sizes=accepted_sizes,
        accepted_aspect_ratios=accepted_aspect_ratios,
        accepted_resolutions=accepted_resolutions,
        accepted_durations=accepted_durations,
        accepted_formats=accepted_formats,
        accepted_voices=accepted_voices,
        supports_streaming=supports_streaming,
        supported_generation_methods=methods,
        supported_parameters=supported_params,
        required_params=required_params,
        refused_params=refused_params,
        field_provenance=provenance,
        max_upload_bytes=max_upload_bytes,
        refused_input_modes=refused_input_modes,
        envelope=envelope,
    )


def _envelope_entry(
    field_name: str,
    value: Any,
    provenance: Mapping[str, tuple[str, str | None]],
    *,
    is_empty: bool,
    raw_key: str | None = None,
    observed_at: str | None = None,
    expires_at: str | None = None,
    force_refused: bool = False,
    bool_false_is_unsupported: bool = False,
    also: tuple[dict[str, Any], ...] = (),
) -> MediaFieldValue[Any]:
    prov = provenance.get(field_name)
    if is_empty or prov is None:
        return MediaFieldValue()
    source, prov_as_of = prov
    obs = observed_at if observed_at is not None else prov_as_of
    if source == SOURCE_OPERATOR:
        state: MediaFieldState = "override"
    elif force_refused:
        state = "refused"
    elif bool_false_is_unsupported and value is False:
        state = "unsupported"
    else:
        state = "known"
    return MediaFieldValue(
        value=value,
        state=state,
        source=source,
        confidence=_confidence_for_source(source),
        observed_at=obs,
        expires_at=expires_at,
        raw_key=raw_key,
        also=also,
    )


def _build_field_envelope(
    *,
    provenance: Mapping[str, tuple[str, str | None]],
    operations: frozenset[str],
    sync_mode: str,
    accepts_encodings: frozenset[str],
    supports_mask: bool | None,
    max_input_images: int | None,
    max_upload_bytes: int | None,
    accepted_sizes: tuple[str, ...] | None,
    accepted_aspect_ratios: tuple[str, ...] | None,
    accepted_resolutions: tuple[str, ...] | None,
    accepted_durations: tuple[int | float, ...] | None,
    accepted_formats: tuple[str, ...] | None,
    accepted_voices: tuple[str, ...] | None,
    supports_streaming: bool | None,
    supported_generation_methods: frozenset[str],
    supported_parameters: frozenset[str],
    required_params: frozenset[str],
    refused_params: frozenset[str],
    refused_input_modes: frozenset[str],
    refused_encodings: frozenset[str],
    learned_facts: _LearnedParamFacts,
    voice_raw_key: str | None,
    voice_meta: tuple[str | None, str | None],
    voice_also: tuple[dict[str, Any], ...],
) -> dict[str, MediaFieldValue[Any]]:
    def _enum_meta(
        enum_field: str, prov_key: str
    ) -> tuple[str | None, str | None, str | None]:
        prov = provenance.get(prov_key)
        if prov is not None and prov[0] == SOURCE_LEARNED:
            obs, exp = learned_facts.enum_meta.get(enum_field, (None, None))
            return obs, exp, FACT_MEDIA_PARAM_ENUM
        return None, None, None

    fmt_obs, fmt_exp, fmt_key = _enum_meta("response_format", "accepted_formats")
    size_obs, size_exp, size_key = _enum_meta("size", "accepted_sizes")
    ar_obs, ar_exp, ar_key = _enum_meta("aspect_ratio", "accepted_aspect_ratios")
    res_obs, res_exp, res_key = _enum_meta("resolution", "accepted_resolutions")

    req_prov = provenance.get("required_params")
    req_is_learned = req_prov is not None and req_prov[0] == SOURCE_LEARNED
    ref_prov = provenance.get("refused_params")
    ref_is_learned = ref_prov is not None and ref_prov[0] == SOURCE_LEARNED
    upload_prov = provenance.get("max_upload_bytes")
    upload_is_learned = upload_prov is not None and upload_prov[0] == SOURCE_LEARNED

    env: dict[str, MediaFieldValue[Any]] = {
        "operations": _envelope_entry(
            "operations", operations, provenance, is_empty=not operations
        ),
        "sync_mode": _envelope_entry(
            "sync_mode",
            sync_mode,
            provenance,
            is_empty=(sync_mode == "unknown" or not sync_mode),
        ),
        "accepts_encodings": _envelope_entry(
            "accepts_encodings",
            accepts_encodings,
            provenance,
            is_empty=not accepts_encodings,
        ),
        "supports_mask": _envelope_entry(
            "supports_mask",
            supports_mask,
            provenance,
            is_empty=supports_mask is None,
            bool_false_is_unsupported=True,
        ),
        "max_input_images": _envelope_entry(
            "max_input_images",
            max_input_images,
            provenance,
            is_empty=max_input_images is None,
        ),
        "max_upload_bytes": _envelope_entry(
            "max_upload_bytes",
            max_upload_bytes,
            provenance,
            is_empty=max_upload_bytes is None,
            raw_key=(
                FACT_MEDIA_MAX_UPLOAD_BYTES
                if upload_is_learned
                else ("max_upload_bytes" if max_upload_bytes is not None else None)
            ),
            observed_at=learned_facts.max_upload_meta[0] if upload_is_learned else None,
            expires_at=learned_facts.max_upload_meta[1] if upload_is_learned else None,
        ),
        "accepted_sizes": _envelope_entry(
            "accepted_sizes",
            accepted_sizes,
            provenance,
            is_empty=accepted_sizes is None,
            raw_key=size_key,
            observed_at=size_obs,
            expires_at=size_exp,
        ),
        "accepted_aspect_ratios": _envelope_entry(
            "accepted_aspect_ratios",
            accepted_aspect_ratios,
            provenance,
            is_empty=accepted_aspect_ratios is None,
            raw_key=ar_key,
            observed_at=ar_obs,
            expires_at=ar_exp,
        ),
        "accepted_resolutions": _envelope_entry(
            "accepted_resolutions",
            accepted_resolutions,
            provenance,
            is_empty=accepted_resolutions is None,
            raw_key=res_key,
            observed_at=res_obs,
            expires_at=res_exp,
        ),
        "accepted_durations": _envelope_entry(
            "accepted_durations",
            accepted_durations,
            provenance,
            is_empty=accepted_durations is None,
        ),
        "accepted_formats": _envelope_entry(
            "accepted_formats",
            accepted_formats,
            provenance,
            is_empty=accepted_formats is None,
            raw_key=fmt_key,
            observed_at=fmt_obs,
            expires_at=fmt_exp,
        ),
        "accepted_voices": _envelope_entry(
            "accepted_voices",
            accepted_voices,
            provenance,
            is_empty=accepted_voices is None,
            raw_key=voice_raw_key,
            observed_at=voice_meta[0],
            expires_at=voice_meta[1],
            also=voice_also,
        ),
        "supports_streaming": _envelope_entry(
            "supports_streaming",
            supports_streaming,
            provenance,
            is_empty=supports_streaming is None,
            bool_false_is_unsupported=True,
        ),
        "supported_generation_methods": _envelope_entry(
            "supported_generation_methods",
            supported_generation_methods,
            provenance,
            is_empty=not supported_generation_methods,
            raw_key="supportedGenerationMethods",
        ),
        "supported_parameters": _envelope_entry(
            "supported_parameters",
            supported_parameters,
            provenance,
            is_empty=not supported_parameters,
            raw_key="supported_parameters",
        ),
        "required_params": _envelope_entry(
            "required_params",
            required_params,
            provenance,
            is_empty=not required_params,
            raw_key=FACT_MEDIA_PARAM_REQUIRED if req_is_learned else None,
            observed_at=learned_facts.required_meta[0] if req_is_learned else None,
            expires_at=learned_facts.required_meta[1] if req_is_learned else None,
        ),
        "refused_params": _envelope_entry(
            "refused_params",
            refused_params,
            provenance,
            is_empty=not refused_params,
            raw_key=FACT_MEDIA_PARAM_REFUSED if ref_is_learned else None,
            observed_at=learned_facts.refused_meta[0] if ref_is_learned else None,
            expires_at=learned_facts.refused_meta[1] if ref_is_learned else None,
            force_refused=ref_is_learned,
        ),
        "refused_input_modes": _envelope_entry(
            "refused_input_modes",
            refused_input_modes,
            provenance,
            is_empty=not refused_input_modes,
            raw_key=FACT_MEDIA_INPUT_MODE_REFUSED if refused_input_modes else None,
            observed_at=learned_facts.input_mode_refused_meta[0],
            expires_at=learned_facts.input_mode_refused_meta[1],
            force_refused=bool(refused_input_modes),
        ),
        "refused_encodings": (
            MediaFieldValue(
                value=refused_encodings,
                state="refused",
                source=SOURCE_LEARNED,
                confidence="probed",
                observed_at=learned_facts.encoding_refused_meta[0],
                expires_at=learned_facts.encoding_refused_meta[1],
                raw_key=FACT_MEDIA_ENCODING_REFUSED,
            )
            if refused_encodings
            else MediaFieldValue()
        ),
    }
    return env


def _resolve_string_list_field(
    field_name: str,
    overrides: Mapping[str, Any],
    learned_values: tuple[str, ...] | None,
    row: Mapping[str, Any],
    row_keys: tuple[str, ...],
    provenance: dict[str, tuple[str, str | None]],
    provider_list_as_of: str | None,
) -> tuple[str, ...] | None:
    override_vals = _string_tuple(overrides.get(field_name))
    if override_vals is not None:
        provenance[field_name] = (SOURCE_OPERATOR, None)
        return override_vals
    if learned_values is not None:
        provenance[field_name] = (SOURCE_LEARNED, None)
        return learned_values
    for key in row_keys:
        row_vals = _string_tuple(row.get(key))
        if row_vals is not None:
            provenance[field_name] = (SOURCE_PROVIDER_LIST, provider_list_as_of)
            return row_vals
    return None


__all__ = [
    "CHAT_ONLY_OPENROUTER_PARAMETERS",
    "FACT_MEDIA_ENCODING_REFUSED",
    "FACT_MEDIA_INPUT_MODE_REFUSED",
    "FACT_MEDIA_MAX_UPLOAD_BYTES",
    "FACT_MEDIA_PARAM_ENUM",
    "FACT_MEDIA_VOICE_CATALOG",
    "MEDIA_OPERATION_OCR",
    "MEDIA_QUORUM_ALLOWED_FIELDS",
    "MEDIA_QUORUM_FORBIDDEN_FIELDS",
    "SOURCE_LEARNED",
    "SOURCE_LITELLM",
    "SOURCE_MEASURED",
    "SOURCE_MODELS_DEV",
    "SOURCE_OPENROUTER_LIVE",
    "SOURCE_OPERATOR",
    "SOURCE_PROVIDER_DEFAULT",
    "SOURCE_PROVIDER_LIST",
    "MediaCapabilityInputs",
    "MediaCapabilityProfile",
    "MediaEndpointSource",
    "MediaFieldConfidence",
    "MediaFieldState",
    "MediaFieldValue",
    "envelope_as_payload",
    "is_fact_stale",
    "media_field_may_quorum_vote",
    "resolve_media_capability_profile",
]
