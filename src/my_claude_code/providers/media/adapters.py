"""Translate a canonical media request into one wire-shape family's body.

One function per shape FAMILY, chosen by the provider's declared surface --
never by provider id or model name. The OpenAI Images shape needs no
translation: the client already spoke it, so the body is the client's own
fields with ``model`` set to the provider's model id, in the client's own
encoding -- JSON stays JSON, and a multipart upload goes out as multipart,
streamed from the spooled files (``multipart.py``).

The OpenAI videos shape is the same passthrough, with two declared twists a
host may need (``MediaSurface.encoding`` / ``renames``): a host that documents
JSON only gets the SDK's multipart form re-encoded as JSON, and a field the
host names differently is renamed.

Gemini's native ``generateContent`` (7.66.0) is the one shape that is
translated: speech becomes a text part with ``AUDIO`` out and the voice as a
prebuilt voice, a transcription the audio inline with a fixed instruction
(``core/gemini_native_media.py``). A field with no exact equivalent there is
not sent, and is named in ``WireBody.not_forwarded`` for the request log.
"""

import asyncio
import contextlib
import json
import re
from dataclasses import dataclass
from typing import Any

from my_claude_code.application.catalogues.codex import CODEX_BASE_INSTRUCTIONS
from my_claude_code.application.media.request import MediaAttempt, MediaUpload
from my_claude_code.config.media_drivers import driver_spec_for_shape
from my_claude_code.config.media_overrides import (
    MediaOverridesDocument,
    current_media_overrides,
    effective_media_override,
)
from my_claude_code.config.media_surfaces import (
    MEDIA_ENCODING_JSON,
    MEDIA_ENCODING_MULTIPART,
    MEDIA_OPERATION_IMAGE_VARIATION,
    MEDIA_OPERATION_SPEECH,
    MEDIA_SHAPE_AGNES_ASYNC,
    MEDIA_SHAPE_ASSEMBLYAI_TRANSCRIPTS,
    MEDIA_SHAPE_CHATGPT_OAUTH_RESPONSES_IMAGE,
    MEDIA_SHAPE_CUSTOM_ASYNC_JSON,
    MEDIA_SHAPE_DEEPGRAM_AUDIO,
    MEDIA_SHAPE_ELEVENLABS_AUDIO,
    MEDIA_SHAPE_ELEVENLABS_SFX,
    MEDIA_SHAPE_FAL_QUEUE,
    MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE,
    MEDIA_SHAPE_GEMINI_NATIVE_OCR,
    MEDIA_SHAPE_GEMINI_PREDICT_IMAGE,
    MEDIA_SHAPE_GEMINI_TRANSCRIBE,
    MEDIA_SHAPE_GEMINI_TRANSLATE,
    MEDIA_SHAPE_GEMINI_TTS,
    MEDIA_SHAPE_GEMINI_VEO_LRO,
    MEDIA_SHAPE_KLING_TASKS,
    MEDIA_SHAPE_LUMA_GENERATIONS,
    MEDIA_SHAPE_MINIMAX_MEDIA,
    MEDIA_SHAPE_MINIMAX_MUSIC,
    MEDIA_SHAPE_MISTRAL_IMAGE_TOOL,
    MEDIA_SHAPE_MISTRAL_OCR,
    MEDIA_SHAPE_NIM_RIVA_GRPC,
    MEDIA_SHAPE_OPENAI_AUDIO_GEN,
    MEDIA_SHAPE_OPENAI_IMAGES,
    MEDIA_SHAPE_OPENAI_SPEECH,
    MEDIA_SHAPE_OPENAI_TRANSCRIPTIONS,
    MEDIA_SHAPE_OPENAI_VIDEOS,
    MEDIA_SHAPE_OPENROUTER_AUDIO_GEN,
    MEDIA_SHAPE_OPENROUTER_CHAT_IMAGE,
    MEDIA_SHAPE_OPENROUTER_IMAGES,
    MEDIA_SHAPE_REPLICATE_PREDICTIONS,
    MEDIA_SHAPE_RUNWAY_TASKS,
    MEDIA_SHAPE_STABILITY_AUDIO,
    MEDIA_SHAPE_VISION_OCR_CHAT,
    MISTRAL_IMAGE_TOOL_TYPE,
    MediaSurface,
)
from my_claude_code.core.chatgpt_oauth_media import (
    CHATGPT_OAUTH_IMAGE_TOOL_OPTIONS,
    chatgpt_oauth_image_request,
)
from my_claude_code.core.gemini_native_media import (
    image_generate_request,
    image_predict_request,
    speech_request,
    transcribe_instruction,
    transcribe_request,
    translate_request,
    veo_lro_request,
)
from my_claude_code.core.mistral_media import image_tool_request
from my_claude_code.core.ocr_media import (
    gemini_ocr_request,
    mistral_ocr_request,
    vision_chat_ocr_request,
)
from my_claude_code.core.openrouter_media import (
    openrouter_chat_image_request,
    openrouter_images_request,
)

from .multipart import MultipartBody
from .translation import (
    data_uris_to_uploads,
    extract_image_url,
    has_decodable_data_uris,
    translate_size_and_aspect,
    upload_to_data_uri,
    uploads_to_data_uris,
)

#: Speech fields the Gemini TTS translation consumes: the text, and the
#: framing the leaf honours (a ``stream_format: "sse"`` never gets here).
_GEMINI_SPEECH_USED = frozenset({"input", "response_format", "stream_format"})
#: Transcription fields the Gemini translation consumes (a streamed request
#: never gets here).
_GEMINI_TRANSCRIBE_USED = frozenset({"language", "response_format", "stream"})
#: Audio-to-English translation fields Gemini native ``generateContent`` consumes.
_GEMINI_TRANSLATE_USED = frozenset({"response_format"})
#: Transcription fields the NVIDIA NIM Riva gRPC adapter consumes.
_NIM_RIVA_USED = frozenset({"language", "response_format", "stream"})
#: Image fields the Mistral tool translation consumes: the prompt, and nothing
#: else. A chat call has no ``n``, ``size``, ``quality`` or ``response_format``
#: to put them in, and MCC never translates one by guess -- each is named in
#: ``not_forwarded`` (spec §4.2, the rule ``_GEMINI_TRANSCRIBE_USED`` follows).
_MISTRAL_IMAGE_USED = frozenset({"prompt"})
_CHATGPT_OAUTH_IMAGE_USED = frozenset(
    {
        "prompt",
        "size",
        "quality",
        "background",
        "output_format",
        "moderation",
        "image",
        "images",
    }
)
_OPENROUTER_IMAGE_USED = frozenset(
    {"prompt", "size", "aspect_ratio", "image_size", "image_config", "images", "image"}
)
_OPENROUTER_IMAGES_USED = frozenset(
    {
        "prompt",
        "n",
        "response_format",
        "size",
        "resolution",
        "aspect_ratio",
        "image_size",
        "image_config",
        "seed",
        "provider",
        "input_references",
        "images",
        "image",
    }
)
_GEMINI_IMAGE_USED = frozenset(
    {"prompt", "size", "aspect_ratio", "image_size", "image_config", "images", "image"}
)
_GEMINI_PREDICT_USED = frozenset(
    {"prompt", "n", "size", "aspect_ratio", "image_config"}
)
_GEMINI_VEO_USED = frozenset(
    {
        "prompt",
        "seconds",
        "size",
        "aspect_ratio",
        "resolution",
        "negative_prompt",
        "seed",
        "input_reference",
        "video",
    }
)
_MISTRAL_OCR_USED = frozenset(
    {"file", "document", "document_url", "image_url", "pages", "include_image_base64"}
)
_GEMINI_OCR_USED = frozenset(
    {"file", "document", "document_url", "image_url", "prompt", "output_format"}
)
_VISION_OCR_CHAT_USED = frozenset(
    {"file", "document", "document_url", "image_url", "prompt", "output_format"}
)
_OFF_LOOP_SHAPES = frozenset(
    {
        MEDIA_SHAPE_AGNES_ASYNC,
        MEDIA_SHAPE_ASSEMBLYAI_TRANSCRIPTS,
        MEDIA_SHAPE_CHATGPT_OAUTH_RESPONSES_IMAGE,
        MEDIA_SHAPE_CUSTOM_ASYNC_JSON,
        MEDIA_SHAPE_DEEPGRAM_AUDIO,
        MEDIA_SHAPE_FAL_QUEUE,
        MEDIA_SHAPE_GEMINI_TRANSCRIBE,
        MEDIA_SHAPE_GEMINI_TRANSLATE,
        MEDIA_SHAPE_KLING_TASKS,
        MEDIA_SHAPE_LUMA_GENERATIONS,
        MEDIA_SHAPE_MINIMAX_MEDIA,
        MEDIA_SHAPE_OPENROUTER_CHAT_IMAGE,
        MEDIA_SHAPE_OPENROUTER_IMAGES,
        MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE,
        MEDIA_SHAPE_GEMINI_PREDICT_IMAGE,
        MEDIA_SHAPE_GEMINI_VEO_LRO,
        MEDIA_SHAPE_MISTRAL_OCR,
        MEDIA_SHAPE_GEMINI_NATIVE_OCR,
        MEDIA_SHAPE_REPLICATE_PREDICTIONS,
        MEDIA_SHAPE_RUNWAY_TASKS,
        MEDIA_SHAPE_VISION_OCR_CHAT,
    }
)


@dataclass(frozen=True, slots=True)
class WireBody:
    """What one attempt sends: a JSON object, or a streamed multipart form."""

    json: dict[str, Any] | None = None
    multipart: MultipartBody | None = None
    #: A JSON body already encoded, off the loop (it carries base64 audio).
    encoded: bytes | None = None
    #: Optional Content-Type override when ``encoded`` carries raw binary bytes.
    content_type: str | None = None
    #: Client fields this shape has no exact place for, so not sent.
    not_forwarded: tuple[str, ...] = ()
    #: Lossless or opt-in adaptations applied while building this body.
    adaptations: tuple[str, ...] = ()
    #: Spooled uploads created while building this body (must be closed after send).
    owned_uploads: tuple[MediaUpload, ...] = ()

    def close(self) -> None:
        """Close any temporary uploads allocated specifically for this body."""
        for upload in self.owned_uploads:
            with contextlib.suppress(OSError, ValueError):
                upload.file.close()


def _openai_images_body(
    attempt: MediaAttempt,
    *,
    surface: MediaSurface | None = None,
    approximate_mapping: bool = False,
) -> tuple[dict[str, Any], tuple[str, ...], tuple[str, ...]]:
    raw_body = dict(attempt.request.body)
    adaptations: tuple[str, ...] = ()
    not_forwarded: tuple[str, ...] = ()
    renames = dict(surface.renames) if surface is not None else {}
    if "size" in renames and renames["size"] == "aspect_ratio":
        raw_body, adaptations, not_forwarded = translate_size_and_aspect(
            raw_body,
            target_fields=("aspect_ratio", "resolution"),
            approximate=approximate_mapping,
        )
    elif "aspect_ratio" in renames and renames["aspect_ratio"] == "size":
        raw_body, adaptations, not_forwarded = translate_size_and_aspect(
            raw_body,
            target_fields=("size",),
            approximate=approximate_mapping,
        )
    body = (
        {renames.get(key, key): value for key, value in raw_body.items()}
        if renames
        else raw_body
    )
    body["model"] = attempt.resolved.provider_model
    if attempt.request.stream:
        body["stream"] = True
    else:
        body.pop("stream", None)
    return body, adaptations, not_forwarded


def _form_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _openai_multipart(
    attempt: MediaAttempt,
    renames: dict[str, str] | None = None,
    *,
    uploads: tuple[MediaUpload, ...] | None = None,
    skip_fields: frozenset[str] = frozenset(),
) -> MultipartBody:
    fields: list[tuple[str, str]] = [("model", attempt.resolved.provider_model)]
    for name, value in attempt.request.body.items():
        if name in {"model", "stream"} or name in skip_fields:
            continue
        values = value if isinstance(value, list) else [value]
        wire_name = name if renames is None else renames.get(name, name)
        fields.extend((wire_name, _form_value(item)) for item in values)
    if attempt.request.stream:
        fields.append(("stream", "true"))
    return MultipartBody.build(
        fields, attempt.request.uploads if uploads is None else uploads
    )


#: Form fields that are text by nature: never turned into numbers.
_TEXT_FIELDS = frozenset({"prompt", "model"})


_DECIMAL_RE = re.compile(r"^-?\d+\.\d+$")


def _from_form(value: Any) -> Any:
    """A form's string as the JSON value it stands for: numbers, true/false."""

    if isinstance(value, list):
        return [_from_form(item) for item in value]
    if not isinstance(value, str):
        return value
    if value.isascii() and value.isdigit():
        return int(value)
    if value.isascii() and _DECIMAL_RE.fullmatch(value):
        return float(value)
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    return value


_AGNES_VIDEO_USED = frozenset(
    {
        "model",
        "prompt",
        "mode",
        "seconds",
        "size",
        "aspect_ratio",
        "seed",
        "first_frame",
        "last_frame",
        "start_frame",
        "end_frame",
        "image_url",
        "input_reference",
        "images",
        "audios",
    }
)
_AGNES_VIDEO_MODES = frozenset({"text", "keyframe", "reference"})
_AGNES_MAX_REFERENCE_IMAGES = 5
_AGNES_MAX_REFERENCE_AUDIOS = 3


def _policy_ref_frame_mode(attempt: MediaAttempt) -> str | None:
    overrides = current_media_overrides()
    if not isinstance(overrides, MediaOverridesDocument) or overrides.is_empty:
        return None
    resolved_override = effective_media_override(
        overrides,
        attempt.resolved.provider_model_ref,
        attempt.request.operation,
    )
    policy = resolved_override.policy
    if policy is None or not isinstance(policy.ref_frame_mode, str):
        return None
    cleaned = policy.ref_frame_mode.strip().lower()
    return cleaned if cleaned in _AGNES_VIDEO_MODES else None


def _agnes_async_video_body(attempt: MediaAttempt) -> WireBody:
    """Agnes AI ``POST /v1/videos`` JSON contract (Danube 031/032)."""

    raw = attempt.request.body
    body: dict[str, Any] = {"model": attempt.resolved.provider_model}
    adaptations: list[str] = []
    if "prompt" in raw:
        body["prompt"] = raw["prompt"]
    if "seconds" in raw and raw["seconds"] is not None:
        seconds_val = raw["seconds"]
        if isinstance(seconds_val, int | float) and not isinstance(seconds_val, bool):
            body["seconds"] = (
                str(int(seconds_val))
                if float(seconds_val).is_integer()
                else f"{seconds_val:g}"
            )
        else:
            body["seconds"] = str(seconds_val).strip()
    for field_name in ("size", "aspect_ratio", "seed"):
        if field_name in raw and raw[field_name] is not None:
            body[field_name] = raw[field_name]

    first_frame = raw.get("first_frame") or raw.get("start_frame")
    if first_frame is None and raw.get("image_url") is not None:
        first_frame = raw["image_url"]
        adaptations.append("agnes:image_url->first_frame")
    last_frame = raw.get("last_frame") or raw.get("end_frame")
    images_raw = raw.get("images")
    images = list(images_raw) if isinstance(images_raw, list) else []
    audios_raw = raw.get("audios")
    audios = list(audios_raw) if isinstance(audios_raw, list) else []

    for upload in attempt.request.uploads:
        if upload.field in {"first_frame", "start_frame", "input_reference", "image"}:
            if first_frame is None:
                first_frame = upload_to_data_uri(upload)
        elif upload.field in {"last_frame", "end_frame"}:
            if last_frame is None:
                last_frame = upload_to_data_uri(upload)
        elif upload.field in {"images", "reference"}:
            images.append(upload_to_data_uri(upload))
        elif upload.field == "audios":
            audios.append(upload_to_data_uri(upload))

    if first_frame is not None:
        body["first_frame"] = first_frame
    if last_frame is not None:
        body["last_frame"] = last_frame
    if images:
        if len(images) > _AGNES_MAX_REFERENCE_IMAGES:
            images = images[:_AGNES_MAX_REFERENCE_IMAGES]
            adaptations.append("agnes:images_capped_5")
        body["images"] = images
    if audios:
        if len(audios) > _AGNES_MAX_REFERENCE_AUDIOS:
            audios = audios[:_AGNES_MAX_REFERENCE_AUDIOS]
            adaptations.append("agnes:audios_capped_3")
        body["audios"] = audios

    raw_mode = raw.get("mode")
    policy_mode = _policy_ref_frame_mode(attempt)
    if isinstance(raw_mode, str) and raw_mode.strip() in _AGNES_VIDEO_MODES:
        body["mode"] = raw_mode.strip()
    elif policy_mode is not None:
        body["mode"] = policy_mode
        adaptations.append("policy:default:mode")
    elif first_frame is not None or last_frame is not None:
        body["mode"] = "keyframe"
    elif images or audios:
        body["mode"] = "reference"
    else:
        body["mode"] = "text"

    notes = tuple(name for name in raw if name not in _AGNES_VIDEO_USED)
    if attempt.request.uploads:
        adaptations.append("encoding:multipart->json")
    return WireBody(
        json=body,
        encoded=json.dumps(body, separators=(",", ":")).encode("utf-8"),
        not_forwarded=notes,
        adaptations=tuple(adaptations),
    )


def _openai_videos_body(
    surface: MediaSurface,
    attempt: MediaAttempt,
    *,
    encoding_override: str | None = None,
) -> WireBody:
    """The client's create, in the host's declared encoding and field names.

    A JSON-only host gets JSON (encoding spooled uploads off-loop as ``data:``
    URIs); a form's values arrive as strings, so only theirs are converted (a
    JSON client's types are kept as it sent them). Any other host gets the
    client's own encoding.
    """

    request = attempt.request
    renames = dict(surface.renames)
    effective_encoding = (
        encoding_override or attempt.encoding_override or surface.encoding
    )
    form = bool(request.uploads) or request.multipart
    if effective_encoding == MEDIA_ENCODING_JSON:
        body: dict[str, Any] = {}
        for name, value in request.body.items():
            if name in {"model", "stream"}:
                continue
            converted = (
                _from_form(value) if form and name not in _TEXT_FIELDS else value
            )
            body[renames.get(name, name)] = converted
        adaptations: list[str] = []
        if request.uploads:
            for upload in request.uploads:
                field_name = renames.get(upload.field, upload.field)
                if field_name not in body:
                    body[field_name] = upload_to_data_uri(upload)
            adaptations.append("encoding:multipart->json")
            body["model"] = attempt.resolved.provider_model
            return WireBody(
                json=body,
                encoded=json.dumps(body).encode("utf-8"),
                adaptations=tuple(adaptations),
            )
        if form:
            adaptations.append("encoding:multipart->json")
        body["model"] = attempt.resolved.provider_model
        return WireBody(json=body, adaptations=tuple(adaptations))
    if effective_encoding == MEDIA_ENCODING_MULTIPART or form:
        adaptations_mp = (
            ("encoding:json->multipart",)
            if effective_encoding == MEDIA_ENCODING_MULTIPART and not form
            else ()
        )
        return WireBody(
            multipart=_openai_multipart(attempt, renames),
            adaptations=adaptations_mp,
        )
    body = {
        renames.get(name, name): value
        for name, value in request.body.items()
        if name not in {"model", "stream"}
    }
    body["model"] = attempt.resolved.provider_model
    return WireBody(json=body)


def _gemini_speech_body(surface: MediaSurface, attempt: MediaAttempt) -> WireBody:
    """Native TTS: the text, ``AUDIO`` out, a documented voice when one is named.

    A voice the host does not document is not sent (its default voice
    speaks); ``instructions``, ``speed`` and anything else with no exact
    equivalent are not sent either. Each is named in ``not_forwarded``.
    """

    body = attempt.request.body
    text = body.get("input")
    voice = body.get("voice")
    forwarded = (
        voice
        if isinstance(voice, str)
        and voice
        and (surface.voices is None or voice in surface.voices)
        else None
    )
    notes = tuple(
        name
        for name in body
        if name not in _GEMINI_SPEECH_USED
        and not (name == "voice" and forwarded is not None)
    )
    return WireBody(
        json=speech_request(text if isinstance(text, str) else "", forwarded),
        not_forwarded=notes,
    )


def _audio_upload(uploads: tuple[MediaUpload, ...]) -> MediaUpload:
    for upload in uploads:
        if upload.field == "file":
            return upload
    return uploads[0]


def _gemini_transcribe_body(attempt: MediaAttempt) -> WireBody:
    """Native ASR: the instruction and the audio inline. Reads the upload.

    Runs in a worker thread (``build_wire_body``): the spooled copy is read
    whole and base64-encoded into an already encoded JSON body.
    """

    request = attempt.request
    audio = _audio_upload(request.uploads)
    language = request.body.get("language")
    named = language.strip() if isinstance(language, str) else ""
    notes = [name for name in request.body if name not in _GEMINI_TRANSCRIBE_USED]
    if language is not None and not named:
        notes.append("language")
    notes.extend(upload.field for upload in request.uploads if upload is not audio)
    audio.file.seek(0)
    data = audio.file.read()
    audio.file.seek(0)
    return WireBody(
        encoded=transcribe_request(
            transcribe_instruction(named or None),
            audio.content_type or "application/octet-stream",
            data,
        ),
        not_forwarded=tuple(notes),
    )


def _gemini_translate_body(attempt: MediaAttempt) -> WireBody:
    """Native audio-to-English translation: the fixed instruction and the audio inline."""

    request = attempt.request
    audio = _audio_upload(request.uploads)
    notes = [name for name in request.body if name not in _GEMINI_TRANSLATE_USED]
    notes.extend(upload.field for upload in request.uploads if upload is not audio)
    audio.file.seek(0)
    data = audio.file.read()
    audio.file.seek(0)
    return WireBody(
        encoded=translate_request(
            audio.content_type or "application/octet-stream",
            data,
        ),
        not_forwarded=tuple(notes),
    )


def _mistral_image_body(attempt: MediaAttempt) -> WireBody:
    """The ``image_generation`` built-in tool on Chat Completions.

    Only the prompt is forwarded: it becomes one user message. Every other
    field the client sent has no place in a chat call and is named in
    ``not_forwarded`` rather than dropped silently or translated by guess.
    """

    body = attempt.request.body
    prompt = body.get("prompt")
    notes = tuple(name for name in body if name not in _MISTRAL_IMAGE_USED)
    return WireBody(
        json=image_tool_request(
            prompt if isinstance(prompt, str) else "",
            attempt.resolved.provider_model,
            MISTRAL_IMAGE_TOOL_TYPE,
        ),
        not_forwarded=notes,
    )


def _chatgpt_oauth_responses_image_body(attempt: MediaAttempt) -> WireBody:
    """Codex ``/codex/responses`` body with the built-in ``image_generation`` tool.

    ``mask`` uploads/fields and unsupported OpenAI Images options have no
    Codex Responses equivalent: never forwarded, and recorded in
    ``not_forwarded``. Multipart image uploads are encoded off-loop as ``data:``
    URI ``input_image`` parts with ``encoding:multipart->json`` recorded in
    ``adaptations``.
    """

    body = attempt.request.body
    image_uris: list[str] = []
    notes: list[str] = []
    adaptations: list[str] = []

    for upload in attempt.request.uploads:
        if upload.field.startswith("mask"):
            if "mask" not in notes:
                notes.append("mask")
            continue
        if upload.field.startswith("image"):
            image_uris.append(upload_to_data_uri(upload))
            if "encoding:multipart->json" not in adaptations:
                adaptations.append("encoding:multipart->json")
        elif upload.field not in notes:
            notes.append(upload.field)

    raw_images = body.get("images")
    if isinstance(raw_images, list | tuple):
        for entry in raw_images:
            url = extract_image_url(entry)
            if isinstance(url, str) and url.strip():
                image_uris.append(url.strip())

    single_image = body.get("image")
    if not image_uris and single_image is not None:
        url = extract_image_url(single_image)
        if isinstance(url, str) and url.strip():
            image_uris.append(url.strip())

    tool_options: dict[str, str] = {}
    for key in CHATGPT_OAUTH_IMAGE_TOOL_OPTIONS:
        if key in body:
            value = body[key]
            if isinstance(value, str) and value.strip():
                tool_options[key] = value.strip()
            elif key not in notes:
                notes.append(key)

    for name in body:
        if name not in _CHATGPT_OAUTH_IMAGE_USED and name not in notes:
            notes.append(name)

    payload = chatgpt_oauth_image_request(
        _prompt_text(attempt),
        attempt.resolved.provider_model,
        instructions=CODEX_BASE_INSTRUCTIONS,
        image_urls=image_uris,
        tool_options=tool_options,
    )
    return WireBody(
        json=payload,
        encoded=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        not_forwarded=tuple(notes),
        adaptations=tuple(adaptations),
    )


def _prompt_text(attempt: MediaAttempt) -> str:
    prompt = attempt.request.body.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return prompt
    if attempt.request.operation == MEDIA_OPERATION_IMAGE_VARIATION:
        return "Create a variation of this image."
    return ""


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str) and value.strip().isdigit():
        num = int(value.strip())
        return num if num > 0 else None
    return None


def _read_upload_bytes(upload: MediaUpload) -> tuple[str, bytes]:
    upload.file.seek(0)
    data = upload.file.read()
    upload.file.seek(0)
    return (upload.content_type or "image/png"), data


def _extract_input_images(attempt: MediaAttempt) -> list[tuple[str, bytes]]:
    if attempt.request.uploads:
        return [_read_upload_bytes(upload) for upload in attempt.request.uploads]
    raw_images = attempt.request.body.get("images")
    if isinstance(raw_images, list | tuple) and has_decodable_data_uris(
        attempt.request.body
    ):
        decoded = data_uris_to_uploads(raw_images)
        try:
            return [_read_upload_bytes(upload) for upload in decoded]
        finally:
            for upload in decoded:
                upload.file.close()
    return []


def _image_config_fields(body: dict[str, Any]) -> tuple[str | None, str | None]:
    config = body.get("image_config")
    cfg = config if isinstance(config, dict) else {}
    aspect = (
        body.get("aspect_ratio") or cfg.get("aspect_ratio") or cfg.get("aspectRatio")
    )
    img_size = body.get("image_size") or cfg.get("image_size") or cfg.get("imageSize")
    return (
        aspect.strip() if isinstance(aspect, str) and aspect.strip() else None,
        img_size.strip() if isinstance(img_size, str) and img_size.strip() else None,
    )


def _apply_extra_image_config(
    raw_body: dict[str, Any],
    extras: Any,
    *,
    allow_image_size: bool = True,
) -> list[str]:
    """Merge Gemini ``imageConfig`` sidecar values for native shapes that accept them."""
    if not isinstance(extras, dict):
        return []
    img_cfg = extras.get("image_config")
    if not isinstance(img_cfg, dict):
        return []
    forwarded: list[str] = []
    aspect = img_cfg.get("aspect_ratio")
    if isinstance(aspect, str) and aspect.strip() and "aspect_ratio" not in raw_body:
        raw_body["aspect_ratio"] = aspect.strip()
        forwarded.append("forwarded:generationConfig.imageConfig.aspectRatio")
    if allow_image_size:
        img_size = img_cfg.get("image_size")
        if (
            isinstance(img_size, str)
            and img_size.strip()
            and "image_size" not in raw_body
        ):
            raw_body["image_size"] = img_size.strip()
            forwarded.append("forwarded:generationConfig.imageConfig.imageSize")
    return forwarded


def _openrouter_chat_image_body(
    attempt: MediaAttempt, *, approximate_mapping: bool = False
) -> WireBody:
    raw_body = dict(attempt.request.body)
    forwarded = _apply_extra_image_config(raw_body, attempt.request.extras)
    cfg_aspect, image_size = _image_config_fields(raw_body)
    if cfg_aspect and "aspect_ratio" not in raw_body:
        raw_body["aspect_ratio"] = cfg_aspect
    translated, adaptations, size_nf = translate_size_and_aspect(
        raw_body,
        target_fields=("aspect_ratio", "resolution"),
        approximate=approximate_mapping,
    )
    aspect_ratio = translated.get("aspect_ratio")
    aspect_str = (
        aspect_ratio.strip()
        if isinstance(aspect_ratio, str) and aspect_ratio.strip()
        else None
    )
    uris: list[str] = []
    if attempt.request.uploads:
        uris.extend(upload_to_data_uri(upload) for upload in attempt.request.uploads)
    raw_images = attempt.request.body.get("images")
    if isinstance(raw_images, list | tuple):
        for entry in raw_images:
            url = extract_image_url(entry)
            if isinstance(url, str) and url.strip():
                uris.append(url.strip())
    single_image = attempt.request.body.get("image")
    if not uris and single_image is not None:
        url = extract_image_url(single_image)
        if isinstance(url, str) and url.strip():
            uris.append(url.strip())
    notes = list(size_nf)
    for name in attempt.request.body:
        if name not in _OPENROUTER_IMAGE_USED and name not in notes:
            notes.append(name)
    payload = openrouter_chat_image_request(
        _prompt_text(attempt),
        attempt.resolved.provider_model,
        image_data_uris=uris,
        aspect_ratio=aspect_str,
        image_size=image_size,
    )
    return WireBody(
        json=payload,
        encoded=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        not_forwarded=tuple(notes),
        adaptations=(*adaptations, *forwarded),
    )


def _openrouter_images_body(
    attempt: MediaAttempt, *, approximate_mapping: bool = False
) -> WireBody:
    """Dedicated OpenRouter ``POST /api/v1/images`` JSON request body."""

    raw_body = dict(attempt.request.body)
    forwarded = _apply_extra_image_config(raw_body, attempt.request.extras)
    cfg_aspect, image_size = _image_config_fields(raw_body)
    if cfg_aspect and "aspect_ratio" not in raw_body:
        raw_body["aspect_ratio"] = cfg_aspect
    if image_size and "resolution" not in raw_body:
        raw_body["resolution"] = image_size
    translated, adaptations, size_nf = translate_size_and_aspect(
        raw_body,
        target_fields=("aspect_ratio", "resolution"),
        approximate=approximate_mapping,
    )
    aspect_ratio = translated.get("aspect_ratio")
    aspect_str = (
        aspect_ratio.strip()
        if isinstance(aspect_ratio, str) and aspect_ratio.strip()
        else None
    )
    resolution = translated.get("resolution")
    resolution_str = (
        resolution.strip()
        if isinstance(resolution, str) and resolution.strip()
        else None
    )
    refs: list[Any] = []
    extra_adaptations: list[str] = []
    if attempt.request.uploads:
        refs.extend(upload_to_data_uri(upload) for upload in attempt.request.uploads)
        extra_adaptations.append("encoding:multipart->json")
    raw_refs = attempt.request.body.get("input_references")
    if isinstance(raw_refs, list | tuple):
        refs.extend(raw_refs)
    if not refs:
        raw_images = attempt.request.body.get("images")
        if isinstance(raw_images, list | tuple):
            for entry in raw_images:
                url = extract_image_url(entry)
                if isinstance(url, str) and url.strip():
                    refs.append(url.strip())
    if not refs and attempt.request.body.get("image") is not None:
        url = extract_image_url(attempt.request.body.get("image"))
        if isinstance(url, str) and url.strip():
            refs.append(url.strip())
    notes = list(size_nf)
    for name in attempt.request.body:
        if name not in _OPENROUTER_IMAGES_USED and name not in notes:
            notes.append(name)
    raw_n = attempt.request.body.get("n")
    n = _positive_int(raw_n)
    raw_seed = attempt.request.body.get("seed")
    seed = (
        raw_seed
        if isinstance(raw_seed, int) and not isinstance(raw_seed, bool)
        else None
    )
    raw_fmt = attempt.request.body.get("response_format")
    response_format = (
        raw_fmt.strip() if isinstance(raw_fmt, str) and raw_fmt.strip() else None
    )
    raw_provider = attempt.request.body.get("provider")
    provider_map = raw_provider if isinstance(raw_provider, dict) else None
    payload = openrouter_images_request(
        _prompt_text(attempt),
        attempt.resolved.provider_model,
        input_references=refs,
        aspect_ratio=aspect_str,
        resolution=resolution_str,
        n=n,
        response_format=response_format,
        seed=seed,
        provider=provider_map,
    )
    return WireBody(
        json=payload,
        encoded=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        not_forwarded=tuple(notes),
        adaptations=(*adaptations, *forwarded, *extra_adaptations),
    )


def _gemini_generate_content_image_body(
    attempt: MediaAttempt, *, approximate_mapping: bool = False
) -> WireBody:
    raw_body = dict(attempt.request.body)
    forwarded = _apply_extra_image_config(raw_body, attempt.request.extras)
    cfg_aspect, image_size = _image_config_fields(raw_body)
    if cfg_aspect and "aspect_ratio" not in raw_body:
        raw_body["aspect_ratio"] = cfg_aspect
    translated, adaptations, size_nf = translate_size_and_aspect(
        raw_body,
        target_fields=("aspect_ratio",),
        approximate=approximate_mapping,
    )
    aspect_ratio = translated.get("aspect_ratio")
    aspect_str = (
        aspect_ratio.strip()
        if isinstance(aspect_ratio, str) and aspect_ratio.strip()
        else None
    )
    input_images = _extract_input_images(attempt)
    notes = list(size_nf)
    for name in attempt.request.body:
        if name not in _GEMINI_IMAGE_USED and name not in notes:
            notes.append(name)
    payload = image_generate_request(
        _prompt_text(attempt),
        aspect_ratio=aspect_str,
        image_size=image_size,
        input_images=input_images,
    )
    return WireBody(
        json=payload,
        encoded=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        not_forwarded=tuple(notes),
        adaptations=(*adaptations, *forwarded),
    )


def _openrouter_images_body(
    attempt: MediaAttempt, *, approximate_mapping: bool = False
) -> WireBody:
    """Dedicated OpenRouter ``POST /api/v1/images`` JSON request body."""

    raw_body = dict(attempt.request.body)
    forwarded = _apply_extra_image_config(raw_body, attempt.request.extras)
    cfg_aspect, image_size = _image_config_fields(raw_body)
    if cfg_aspect and "aspect_ratio" not in raw_body:
        raw_body["aspect_ratio"] = cfg_aspect
    if image_size and "resolution" not in raw_body:
        raw_body["resolution"] = image_size
    translated, adaptations, size_nf = translate_size_and_aspect(
        raw_body,
        target_fields=("aspect_ratio", "resolution"),
        approximate=approximate_mapping,
    )
    aspect_ratio = translated.get("aspect_ratio")
    aspect_str = (
        aspect_ratio.strip()
        if isinstance(aspect_ratio, str) and aspect_ratio.strip()
        else None
    )
    resolution = translated.get("resolution")
    resolution_str = (
        resolution.strip()
        if isinstance(resolution, str) and resolution.strip()
        else None
    )
    refs: list[Any] = []
    extra_adaptations: list[str] = []
    if attempt.request.uploads:
        refs.extend(upload_to_data_uri(upload) for upload in attempt.request.uploads)
        extra_adaptations.append("encoding:multipart->json")
    raw_refs = attempt.request.body.get("input_references")
    if isinstance(raw_refs, list | tuple):
        refs.extend(raw_refs)
    if not refs:
        raw_images = attempt.request.body.get("images")
        if isinstance(raw_images, list | tuple):
            for entry in raw_images:
                url = extract_image_url(entry)
                if isinstance(url, str) and url.strip():
                    refs.append(url.strip())
    if not refs and attempt.request.body.get("image") is not None:
        url = extract_image_url(attempt.request.body.get("image"))
        if isinstance(url, str) and url.strip():
            refs.append(url.strip())
    notes = list(size_nf)
    for name in attempt.request.body:
        if name not in _OPENROUTER_IMAGES_USED and name not in notes:
            notes.append(name)
    raw_n = attempt.request.body.get("n")
    n = _positive_int(raw_n)
    raw_seed = attempt.request.body.get("seed")
    seed = (
        raw_seed
        if isinstance(raw_seed, int) and not isinstance(raw_seed, bool)
        else None
    )
    raw_fmt = attempt.request.body.get("response_format")
    response_format = (
        raw_fmt.strip() if isinstance(raw_fmt, str) and raw_fmt.strip() else None
    )
    raw_provider = attempt.request.body.get("provider")
    provider_map = raw_provider if isinstance(raw_provider, dict) else None
    payload = openrouter_images_request(
        _prompt_text(attempt),
        attempt.resolved.provider_model,
        input_references=refs,
        aspect_ratio=aspect_str,
        resolution=resolution_str,
        n=n,
        response_format=response_format,
        seed=seed,
        provider=provider_map,
    )
    return WireBody(
        json=payload,
        encoded=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        not_forwarded=tuple(notes),
        adaptations=(*adaptations, *forwarded, *extra_adaptations),
    )


def _gemini_predict_image_body(
    attempt: MediaAttempt, *, approximate_mapping: bool = False
) -> WireBody:
    raw_body = dict(attempt.request.body)
    forwarded = _apply_extra_image_config(
        raw_body, attempt.request.extras, allow_image_size=False
    )
    cfg_aspect, _image_size = _image_config_fields(raw_body)
    if cfg_aspect and "aspect_ratio" not in raw_body:
        raw_body["aspect_ratio"] = cfg_aspect
    translated, adaptations, size_nf = translate_size_and_aspect(
        raw_body,
        target_fields=("aspect_ratio",),
        approximate=approximate_mapping,
    )
    aspect_ratio = translated.get("aspect_ratio")
    aspect_str = (
        aspect_ratio.strip()
        if isinstance(aspect_ratio, str) and aspect_ratio.strip()
        else None
    )
    n = _positive_int(raw_body.get("n"))
    notes = list(size_nf)
    for name in attempt.request.body:
        if name not in _GEMINI_PREDICT_USED and name not in notes:
            notes.append(name)
    payload = image_predict_request(
        _prompt_text(attempt),
        n=n,
        aspect_ratio=aspect_str,
    )
    return WireBody(
        json=payload,
        encoded=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        not_forwarded=tuple(notes),
        adaptations=(*adaptations, *forwarded),
    )


def _openrouter_images_body(
    attempt: MediaAttempt, *, approximate_mapping: bool = False
) -> WireBody:
    """Dedicated OpenRouter ``POST /api/v1/images`` JSON request body."""

    raw_body = dict(attempt.request.body)
    forwarded = _apply_extra_image_config(raw_body, attempt.request.extras)
    cfg_aspect, image_size = _image_config_fields(raw_body)
    if cfg_aspect and "aspect_ratio" not in raw_body:
        raw_body["aspect_ratio"] = cfg_aspect
    if image_size and "resolution" not in raw_body:
        raw_body["resolution"] = image_size
    translated, adaptations, size_nf = translate_size_and_aspect(
        raw_body,
        target_fields=("aspect_ratio", "resolution"),
        approximate=approximate_mapping,
    )
    aspect_ratio = translated.get("aspect_ratio")
    aspect_str = (
        aspect_ratio.strip()
        if isinstance(aspect_ratio, str) and aspect_ratio.strip()
        else None
    )
    resolution = translated.get("resolution")
    resolution_str = (
        resolution.strip()
        if isinstance(resolution, str) and resolution.strip()
        else None
    )
    refs: list[Any] = []
    extra_adaptations: list[str] = []
    if attempt.request.uploads:
        refs.extend(upload_to_data_uri(upload) for upload in attempt.request.uploads)
        extra_adaptations.append("encoding:multipart->json")
    raw_refs = attempt.request.body.get("input_references")
    if isinstance(raw_refs, list | tuple):
        refs.extend(raw_refs)
    if not refs:
        raw_images = attempt.request.body.get("images")
        if isinstance(raw_images, list | tuple):
            for entry in raw_images:
                url = extract_image_url(entry)
                if isinstance(url, str) and url.strip():
                    refs.append(url.strip())
    if not refs and attempt.request.body.get("image") is not None:
        url = extract_image_url(attempt.request.body.get("image"))
        if isinstance(url, str) and url.strip():
            refs.append(url.strip())
    notes = list(size_nf)
    for name in attempt.request.body:
        if name not in _OPENROUTER_IMAGES_USED and name not in notes:
            notes.append(name)
    raw_n = attempt.request.body.get("n")
    n = _positive_int(raw_n)
    raw_seed = attempt.request.body.get("seed")
    seed = (
        raw_seed
        if isinstance(raw_seed, int) and not isinstance(raw_seed, bool)
        else None
    )
    raw_fmt = attempt.request.body.get("response_format")
    response_format = (
        raw_fmt.strip() if isinstance(raw_fmt, str) and raw_fmt.strip() else None
    )
    raw_provider = attempt.request.body.get("provider")
    provider_map = raw_provider if isinstance(raw_provider, dict) else None
    payload = openrouter_images_request(
        _prompt_text(attempt),
        attempt.resolved.provider_model,
        input_references=refs,
        aspect_ratio=aspect_str,
        resolution=resolution_str,
        n=n,
        response_format=response_format,
        seed=seed,
        provider=provider_map,
    )
    return WireBody(
        json=payload,
        encoded=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        not_forwarded=tuple(notes),
        adaptations=(*adaptations, *forwarded, *extra_adaptations),
    )


def _gemini_veo_lro_body(
    attempt: MediaAttempt, *, approximate_mapping: bool = False
) -> WireBody:
    raw_body = dict(attempt.request.body)
    translated, adaptations, size_nf = translate_size_and_aspect(
        raw_body,
        target_fields=("aspect_ratio", "resolution"),
        approximate=approximate_mapping,
    )
    params: dict[str, Any] = {}
    seconds_val = translated.get("seconds")
    if seconds_val is not None and not isinstance(seconds_val, bool):
        if isinstance(seconds_val, int | float):
            params["durationSeconds"] = (
                int(seconds_val)
                if float(seconds_val).is_integer()
                else float(seconds_val)
            )
        elif isinstance(seconds_val, str) and seconds_val.strip():
            try:
                num = float(seconds_val.strip())
                params["durationSeconds"] = int(num) if num.is_integer() else num
            except ValueError:
                pass
    aspect_ratio = translated.get("aspect_ratio")
    if isinstance(aspect_ratio, str) and aspect_ratio.strip():
        params["aspectRatio"] = aspect_ratio.strip()
    resolution = translated.get("resolution")
    if isinstance(resolution, str) and resolution.strip():
        params["resolution"] = resolution.strip()
    negative_prompt = translated.get("negative_prompt")
    if isinstance(negative_prompt, str) and negative_prompt.strip():
        params["negativePrompt"] = negative_prompt.strip()
    seed = translated.get("seed")
    if seed is not None and not isinstance(seed, bool):
        if isinstance(seed, int):
            params["seed"] = seed
        elif isinstance(seed, str) and seed.strip().isdigit():
            params["seed"] = int(seed.strip())

    input_image: tuple[str, bytes] | None = None
    if attempt.request.uploads:
        input_image = _read_upload_bytes(attempt.request.uploads[0])
    elif raw_body.get("input_reference") is not None:
        ref = raw_body["input_reference"]
        decoded = data_uris_to_uploads([ref])
        try:
            if decoded:
                input_image = _read_upload_bytes(decoded[0])
        finally:
            for upload in decoded:
                upload.file.close()

    notes = list(size_nf)
    for name in attempt.request.body:
        if name not in _GEMINI_VEO_USED and name not in notes:
            notes.append(name)
    payload = veo_lro_request(
        _prompt_text(attempt),
        params=params or None,
        input_image=input_image,
    )
    return WireBody(
        json=payload,
        encoded=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        not_forwarded=tuple(notes),
        adaptations=adaptations,
    )


def _parse_ocr_pages_form(value: Any) -> Any:
    if isinstance(value, list):
        parsed_items: list[int] = []
        for item in value:
            if isinstance(item, int) and not isinstance(item, bool):
                parsed_items.append(item)
            elif isinstance(item, str) and item.strip().isdigit():
                parsed_items.append(int(item.strip()))
            else:
                return value
        return parsed_items
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped:
        return None
    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                return parsed
        except ValueError:
            pass
    parts = [part.strip() for part in stripped.split(",") if part.strip()]
    if parts and all(part.isdigit() for part in parts):
        return [int(part) for part in parts]
    return value


def _mistral_ocr_body(attempt: MediaAttempt) -> WireBody:
    raw_body = dict(attempt.request.body)
    if attempt.request.multipart or attempt.request.uploads:
        if "pages" in raw_body:
            parsed_pages = _parse_ocr_pages_form(raw_body["pages"])
            if parsed_pages is None:
                raw_body.pop("pages", None)
            else:
                raw_body["pages"] = parsed_pages
        if "include_image_base64" in raw_body:
            raw_body["include_image_base64"] = _from_form(
                raw_body["include_image_base64"]
            )
    data_uri = (
        upload_to_data_uri(attempt.request.uploads[0])
        if attempt.request.uploads
        else None
    )
    adaptations: tuple[str, ...] = (
        ("encoding:multipart->json",) if attempt.request.uploads else ()
    )
    notes = tuple(name for name in raw_body if name not in _MISTRAL_OCR_USED)
    payload = mistral_ocr_request(
        raw_body, model=attempt.resolved.provider_model, data_uri=data_uri
    )
    return WireBody(
        json=payload,
        encoded=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        not_forwarded=notes,
        adaptations=adaptations,
    )


def _gemini_ocr_body(attempt: MediaAttempt) -> WireBody:
    raw_body = dict(attempt.request.body)
    data: bytes | None = None
    mime_type: str | None = None
    if attempt.request.uploads:
        mime_type, data = _read_upload_bytes(attempt.request.uploads[0])
    adaptations: tuple[str, ...] = (
        ("encoding:multipart->json",) if attempt.request.uploads else ()
    )
    notes = tuple(name for name in raw_body if name not in _GEMINI_OCR_USED)
    payload = gemini_ocr_request(raw_body, data=data, mime_type=mime_type)
    return WireBody(
        json=payload,
        encoded=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        not_forwarded=notes,
        adaptations=adaptations,
    )


def _vision_ocr_chat_body(attempt: MediaAttempt) -> WireBody:
    raw_body = dict(attempt.request.body)
    data_uri: str | None = None
    filename = "document.pdf"
    if attempt.request.uploads:
        upload = attempt.request.uploads[0]
        data_uri = upload_to_data_uri(upload)
        if upload.filename:
            filename = upload.filename
    adaptations: tuple[str, ...] = (
        ("encoding:multipart->json",) if attempt.request.uploads else ()
    )
    notes = tuple(name for name in raw_body if name not in _VISION_OCR_CHAT_USED)
    payload = vision_chat_ocr_request(
        raw_body,
        model=attempt.resolved.provider_model,
        data_uri=data_uri,
        filename=filename,
    )
    return WireBody(
        json=payload,
        encoded=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        not_forwarded=notes,
        adaptations=adaptations,
    )


def _needs_off_loop_encoding(
    surface: MediaSurface,
    attempt: MediaAttempt,
    *,
    encoding_override: str | None = None,
) -> bool:
    if surface.shape in _OFF_LOOP_SHAPES:
        return True
    effective_encoding = (
        encoding_override or attempt.encoding_override or surface.encoding
    )
    if effective_encoding == MEDIA_ENCODING_JSON and bool(attempt.request.uploads):
        return True
    return (
        effective_encoding == MEDIA_ENCODING_MULTIPART
        and not attempt.request.uploads
        and has_decodable_data_uris(attempt.request.body)
    )


async def build_wire_body(
    surface: MediaSurface,
    attempt: MediaAttempt,
    *,
    encoding_override: str | None = None,
    approximate_mapping: bool = False,
) -> WireBody:
    """``build_request_body``, off the loop when the body reads or decodes uploads."""

    if _needs_off_loop_encoding(surface, attempt, encoding_override=encoding_override):
        return await asyncio.to_thread(
            build_request_body,
            surface,
            attempt,
            encoding_override=encoding_override,
            approximate_mapping=approximate_mapping,
        )
    return build_request_body(
        surface,
        attempt,
        encoding_override=encoding_override,
        approximate_mapping=approximate_mapping,
    )


_OPENROUTER_AUDIO_GEN_USED = frozenset({"prompt", "lyrics", "output_format", "seed"})
_ELEVENLABS_SFX_USED = frozenset(
    {"prompt", "text", "duration_seconds", "prompt_influence", "loop", "output_format"}
)
_MINIMAX_MUSIC_USED = frozenset(
    {"prompt", "lyrics", "instrumental", "output_format", "duration_seconds"}
)


def _openai_audio_gen_body(attempt: MediaAttempt) -> WireBody:
    """OpenAI-style music/SFX JSON request body (passes canonical fields through)."""
    body = dict(attempt.request.body)
    body["model"] = attempt.resolved.provider_model
    return WireBody(
        json=body,
        encoded=json.dumps(body, separators=(",", ":")).encode("utf-8"),
    )


def _openrouter_audio_gen_body(attempt: MediaAttempt) -> WireBody:
    """OpenRouter chat/audio music generation request body."""
    raw = attempt.request.body
    prompt = _prompt_text(attempt)
    lyrics = raw.get("lyrics")
    content = prompt
    if isinstance(lyrics, str) and lyrics.strip():
        content = f"{prompt}\n\nLyrics:\n{lyrics.strip()}"
    payload: dict[str, Any] = {
        "model": attempt.resolved.provider_model,
        "modalities": ["audio", "text"],
        "messages": [{"role": "user", "content": content}],
    }
    output_format = raw.get("output_format")
    audio_cfg: dict[str, Any] = {}
    if isinstance(output_format, str) and output_format.strip():
        audio_cfg["format"] = output_format.strip().lower()
    if audio_cfg:
        payload["audio"] = audio_cfg
    seed = raw.get("seed")
    if isinstance(seed, int) and not isinstance(seed, bool):
        payload["seed"] = seed
    notes = tuple(name for name in raw if name not in _OPENROUTER_AUDIO_GEN_USED)
    return WireBody(
        json=payload,
        encoded=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        not_forwarded=notes,
    )


def _elevenlabs_sfx_body(attempt: MediaAttempt) -> WireBody:
    """ElevenLabs ``POST /sound-generation`` JSON request body."""
    raw = attempt.request.body
    text = raw.get("text")
    if not isinstance(text, str) or not text.strip():
        text = _prompt_text(attempt)
    payload: dict[str, Any] = {"text": text}
    duration = raw.get("duration_seconds")
    if (
        isinstance(duration, int | float)
        and not isinstance(duration, bool)
        and duration > 0
    ):
        payload["duration_seconds"] = float(duration)
    influence = raw.get("prompt_influence")
    if isinstance(influence, int | float) and not isinstance(influence, bool):
        payload["prompt_influence"] = float(influence)
    if isinstance(raw.get("loop"), bool):
        payload["loop"] = raw["loop"]
    adaptations: list[str] = []
    if "prompt" in raw and "text" not in raw:
        adaptations.append("prompt->text")
    notes = tuple(name for name in raw if name not in _ELEVENLABS_SFX_USED)
    return WireBody(
        json=payload,
        encoded=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        not_forwarded=notes,
        adaptations=tuple(adaptations),
    )


def _minimax_music_body(attempt: MediaAttempt) -> WireBody:
    """MiniMax ``POST /music_generation`` JSON request body."""
    raw = attempt.request.body
    payload: dict[str, Any] = {
        "model": attempt.resolved.provider_model,
        "prompt": _prompt_text(attempt),
    }
    lyrics = raw.get("lyrics")
    if isinstance(lyrics, str) and lyrics.strip():
        payload["lyrics"] = lyrics
    elif raw.get("instrumental") is True:
        payload["lyrics"] = "[Instrumental]"
    output_format = raw.get("output_format")
    if isinstance(output_format, str) and output_format.strip():
        payload["audio_setting"] = {"format": output_format.strip().lower()}
    notes = tuple(name for name in raw if name not in _MINIMAX_MUSIC_USED)
    return WireBody(
        json=payload,
        encoded=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        not_forwarded=notes,
    )


def _set_dotted_path(target: dict[str, Any], path: str, value: Any) -> None:
    """Assign ``value`` inside ``target`` along a dot-separated key path (zero ``eval``)."""

    parts = [segment for segment in path.split(".") if segment]
    if not parts:
        return
    cursor: dict[str, Any] = target
    for segment in parts[:-1]:
        existing = cursor.get(segment)
        if not isinstance(existing, dict):
            existing = {}
            cursor[segment] = existing
        cursor = existing
    cursor[parts[-1]] = value


def _seconds_int_or_float(value: Any) -> int | float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else value
    if isinstance(value, str) and value.strip():
        try:
            parsed = float(value.strip())
        except ValueError:
            return None
        return int(parsed) if parsed.is_integer() else parsed
    return None


def _seconds_string(value: Any) -> str | None:
    num = _seconds_int_or_float(value)
    if num is not None:
        return str(num)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _first_image_ref(attempt: MediaAttempt) -> tuple[str | None, bool]:
    raw = attempt.request.body
    for key in ("first_frame", "start_frame", "image_url", "image", "input_reference"):
        value = raw.get(key)
        extracted = extract_image_url(value) if value is not None else None
        if isinstance(extracted, str) and extracted.strip():
            return extracted.strip(), False
    for upload in attempt.request.uploads:
        if upload.field in {
            "first_frame",
            "start_frame",
            "image",
            "input_reference",
            "file",
        }:
            return upload_to_data_uri(upload), True
    return None, False


def _fal_queue_body(attempt: MediaAttempt) -> WireBody:
    """fal.ai queue JSON submission (model travels in the URL path)."""

    raw = attempt.request.body
    payload: dict[str, Any] = {}
    adaptations: list[str] = []
    for key, value in raw.items():
        if key in {"model", "stream"} or value is None:
            continue
        if key == "seconds":
            duration = _seconds_int_or_float(value)
            payload["duration"] = duration if duration is not None else value
            adaptations.append("seconds->duration")
        elif key == "start_frame":
            payload["image_url"] = value
            adaptations.append("start_frame->image_url")
        else:
            payload[key] = value
    image_ref, from_upload = _first_image_ref(attempt)
    if from_upload and image_ref is not None and "image_url" not in payload:
        payload["image_url"] = image_ref
        adaptations.append("encoding:multipart->json")
    return WireBody(
        json=payload,
        encoded=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        adaptations=tuple(adaptations),
    )


def _replicate_predictions_body(attempt: MediaAttempt) -> WireBody:
    """Replicate ``POST /v1/predictions`` JSON body (``{"input": {...}}``)."""

    raw = attempt.request.body
    adaptations: list[str] = []
    input_obj: dict[str, Any] = {}
    raw_input = raw.get("input")
    if isinstance(raw_input, dict):
        input_obj.update(raw_input)
    for key, value in raw.items():
        if key in {
            "model",
            "version",
            "webhook",
            "webhook_events_filter",
            "input",
            "stream",
        }:
            continue
        if value is None:
            continue
        if key == "seconds":
            duration = _seconds_int_or_float(value)
            input_obj["duration"] = duration if duration is not None else value
            adaptations.append("seconds->duration")
        elif key == "image_url":
            input_obj["image"] = value
            adaptations.append("image_url->image")
        else:
            input_obj[key] = value
    image_ref, from_upload = _first_image_ref(attempt)
    if from_upload and image_ref is not None and "image" not in input_obj:
        input_obj["image"] = image_ref
        adaptations.append("encoding:multipart->json")
    payload: dict[str, Any] = {"input": input_obj}
    if isinstance(raw.get("version"), str) and raw["version"].strip():
        payload["version"] = raw["version"].strip()
    elif attempt.resolved.provider_model:
        payload["model"] = attempt.resolved.provider_model
    for meta_key in ("webhook", "webhook_events_filter"):
        if meta_key in raw and raw[meta_key] is not None:
            payload[meta_key] = raw[meta_key]
    return WireBody(
        json=payload,
        encoded=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        adaptations=tuple(adaptations),
    )


_RUNWAY_USED = frozenset(
    {
        "model",
        "prompt",
        "promptText",
        "image_url",
        "start_frame",
        "promptImage",
        "input_reference",
        "seconds",
        "duration",
        "aspect_ratio",
        "ratio",
        "seed",
    }
)


def _runway_tasks_body(attempt: MediaAttempt) -> WireBody:
    """Runway ``POST /v1/*_to_video`` JSON body."""

    raw = attempt.request.body
    payload: dict[str, Any] = {"model": attempt.resolved.provider_model}
    adaptations: list[str] = []
    prompt_text = raw.get("promptText")
    if isinstance(prompt_text, str) and prompt_text.strip():
        payload["promptText"] = prompt_text
    elif "prompt" in raw and raw["prompt"] is not None:
        payload["promptText"] = raw["prompt"]
        adaptations.append("prompt->promptText")
    prompt_image = raw.get("promptImage")
    if prompt_image is not None:
        payload["promptImage"] = prompt_image
    else:
        image_ref, from_upload = _first_image_ref(attempt)
        if image_ref is not None:
            payload["promptImage"] = image_ref
            if from_upload:
                adaptations.append("encoding:multipart->json")
            elif "promptImage" not in raw:
                adaptations.append("image_url->promptImage")
    duration = _seconds_int_or_float(raw.get("duration") or raw.get("seconds"))
    if duration is not None:
        payload["duration"] = duration
        if "seconds" in raw and "duration" not in raw:
            adaptations.append("seconds->duration")
    ratio = raw.get("ratio") or raw.get("aspect_ratio")
    if isinstance(ratio, str) and ratio.strip():
        payload["ratio"] = ratio.strip()
        if "aspect_ratio" in raw and "ratio" not in raw:
            adaptations.append("aspect_ratio->ratio")
    if "seed" in raw and raw["seed"] is not None:
        payload["seed"] = raw["seed"]
    notes = tuple(name for name in raw if name not in _RUNWAY_USED)
    return WireBody(
        json=payload,
        encoded=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        not_forwarded=notes,
        adaptations=tuple(adaptations),
    )


_KLING_USED = frozenset(
    {
        "model",
        "model_name",
        "prompt",
        "negative_prompt",
        "seconds",
        "duration",
        "aspect_ratio",
        "image",
        "image_url",
        "start_frame",
        "end_frame",
        "image_tail",
        "mode",
        "cfg_scale",
    }
)


def _kling_tasks_body(attempt: MediaAttempt) -> WireBody:
    """Kling AI ``POST /v1/videos/*`` JSON body (duration encoded as string)."""

    raw = attempt.request.body
    payload: dict[str, Any] = {"model_name": attempt.resolved.provider_model}
    adaptations: list[str] = []
    if "prompt" in raw and raw["prompt"] is not None:
        payload["prompt"] = raw["prompt"]
    for key in ("negative_prompt", "aspect_ratio", "mode", "cfg_scale"):
        if key in raw and raw[key] is not None:
            payload[key] = raw[key]
    duration_str = _seconds_string(raw.get("duration") or raw.get("seconds"))
    if duration_str is not None:
        payload["duration"] = duration_str
        if "seconds" in raw and "duration" not in raw:
            adaptations.append("seconds->duration")
    image_ref, from_upload = _first_image_ref(attempt)
    if image_ref is not None:
        payload["image"] = image_ref
        if from_upload:
            adaptations.append("encoding:multipart->json")
        elif "image" not in raw:
            adaptations.append("image_url->image")
    tail = raw.get("image_tail") or raw.get("end_frame")
    if tail is None:
        for upload in attempt.request.uploads:
            if upload.field in {"end_frame", "image_tail", "last_frame"}:
                tail = upload_to_data_uri(upload)
                if "encoding:multipart->json" not in adaptations:
                    adaptations.append("encoding:multipart->json")
                break
    if tail is not None:
        payload["image_tail"] = tail
    notes = tuple(name for name in raw if name not in _KLING_USED)
    return WireBody(
        json=payload,
        encoded=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        not_forwarded=notes,
        adaptations=tuple(adaptations),
    )


_LUMA_USED = frozenset(
    {
        "model",
        "prompt",
        "aspect_ratio",
        "loop",
        "resolution",
        "duration",
        "seconds",
        "keyframes",
        "image_url",
        "start_frame",
        "end_frame",
    }
)


def _luma_generations_body(attempt: MediaAttempt) -> WireBody:
    """Luma Dream Machine ``POST /dream-machine/v1/generations`` JSON body."""

    raw = attempt.request.body
    payload: dict[str, Any] = {"model": attempt.resolved.provider_model}
    adaptations: list[str] = []
    if "prompt" in raw and raw["prompt"] is not None:
        payload["prompt"] = raw["prompt"]
    for key in ("aspect_ratio", "loop", "resolution"):
        if key in raw and raw[key] is not None:
            payload[key] = raw[key]
    duration_str = _seconds_string(raw.get("duration") or raw.get("seconds"))
    if duration_str is not None:
        payload["duration"] = duration_str
    keyframes: dict[str, Any] = (
        dict(raw["keyframes"]) if isinstance(raw.get("keyframes"), dict) else {}
    )
    frame0, from_upload = _first_image_ref(attempt)
    if frame0 is not None and "frame0" not in keyframes:
        keyframes["frame0"] = {"type": "image", "url": frame0}
        if from_upload:
            adaptations.append("encoding:multipart->json")
        else:
            adaptations.append("image_url->keyframes.frame0.url")
    frame1 = raw.get("end_frame")
    if frame1 is None:
        for upload in attempt.request.uploads:
            if upload.field in {"end_frame", "last_frame"}:
                frame1 = upload_to_data_uri(upload)
                if "encoding:multipart->json" not in adaptations:
                    adaptations.append("encoding:multipart->json")
                break
    if isinstance(frame1, str) and frame1.strip() and "frame1" not in keyframes:
        keyframes["frame1"] = {"type": "image", "url": frame1.strip()}
    if keyframes:
        payload["keyframes"] = keyframes
    notes = tuple(name for name in raw if name not in _LUMA_USED)
    return WireBody(
        json=payload,
        encoded=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        not_forwarded=notes,
        adaptations=tuple(adaptations),
    )


_MINIMAX_MEDIA_USED = frozenset(
    {
        "model",
        "prompt",
        "seconds",
        "duration",
        "resolution",
        "prompt_optimizer",
        "first_frame_image",
        "image_url",
        "start_frame",
        "input_reference",
    }
)


def _minimax_media_body(attempt: MediaAttempt) -> WireBody:
    """MiniMax ``POST /v1/video_generation`` JSON body."""

    raw = attempt.request.body
    payload: dict[str, Any] = {"model": attempt.resolved.provider_model}
    adaptations: list[str] = []
    if "prompt" in raw and raw["prompt"] is not None:
        payload["prompt"] = raw["prompt"]
    for key in ("resolution", "prompt_optimizer"):
        if key in raw and raw[key] is not None:
            payload[key] = raw[key]
    duration = _seconds_int_or_float(raw.get("duration") or raw.get("seconds"))
    if duration is not None:
        payload["duration"] = duration
        if "seconds" in raw and "duration" not in raw:
            adaptations.append("seconds->duration")
    first_frame = raw.get("first_frame_image")
    if first_frame is not None:
        payload["first_frame_image"] = first_frame
    else:
        image_ref, from_upload = _first_image_ref(attempt)
        if image_ref is not None:
            payload["first_frame_image"] = image_ref
            if from_upload:
                adaptations.append("encoding:multipart->json")
            else:
                adaptations.append("image_url->first_frame_image")
    notes = tuple(name for name in raw if name not in _MINIMAX_MEDIA_USED)
    return WireBody(
        json=payload,
        encoded=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        not_forwarded=notes,
        adaptations=tuple(adaptations),
    )


_ELEVENLABS_AUDIO_USED = frozenset(
    {
        "input",
        "text",
        "model",
        "model_id",
        "voice",
        "voice_id",
        "voice_settings",
        "language_code",
    }
)


def _elevenlabs_audio_body(attempt: MediaAttempt) -> WireBody:
    """ElevenLabs ``POST /v1/text-to-speech/{voice_id}`` JSON body."""

    raw = attempt.request.body
    text = raw.get("text")
    if not isinstance(text, str) or not text.strip():
        raw_input = raw.get("input")
        text = raw_input if isinstance(raw_input, str) else ""
    payload: dict[str, Any] = {
        "text": text,
        "model_id": str(raw.get("model_id") or attempt.resolved.provider_model),
    }
    adaptations: list[str] = []
    if "input" in raw and "text" not in raw:
        adaptations.append("input->text")
    for key in ("voice_settings", "language_code"):
        if key in raw and raw[key] is not None:
            payload[key] = raw[key]
    notes = tuple(name for name in raw if name not in _ELEVENLABS_AUDIO_USED)
    return WireBody(
        json=payload,
        encoded=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        not_forwarded=notes,
        adaptations=tuple(adaptations),
    )


def _deepgram_audio_body(attempt: MediaAttempt) -> WireBody:
    """Deepgram ``POST /v1/listen`` (ASR) and ``POST /v1/speak`` (TTS) body."""

    raw = attempt.request.body
    if attempt.request.operation == MEDIA_OPERATION_SPEECH:
        text = raw.get("text")
        if not isinstance(text, str) or not text.strip():
            raw_input = raw.get("input")
            text = raw_input if isinstance(raw_input, str) else ""
        payload: dict[str, Any] = {"text": text}
        return WireBody(
            json=payload,
            encoded=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
            adaptations=("input->text",)
            if "input" in raw and "text" not in raw
            else (),
        )
    if attempt.request.uploads:
        audio = _audio_upload(attempt.request.uploads)
        audio.file.seek(0)
        data = audio.file.read()
        audio.file.seek(0)
        return WireBody(
            encoded=data,
            content_type=audio.content_type or "application/octet-stream",
        )
    audio_url = raw.get("audio_url") or raw.get("url")
    payload_asr: dict[str, Any] = {}
    if isinstance(audio_url, str) and audio_url.strip():
        payload_asr["url"] = audio_url.strip()
    return WireBody(
        json=payload_asr,
        encoded=json.dumps(payload_asr, separators=(",", ":")).encode("utf-8"),
    )


_ASSEMBLYAI_USED = frozenset(
    {
        "audio_url",
        "file",
        "language",
        "language_code",
        "speech_model",
        "speaker_labels",
        "punctuate",
        "format_text",
        "model",
    }
)


def _assemblyai_transcripts_body(attempt: MediaAttempt) -> WireBody:
    """AssemblyAI ``POST /v2/transcript`` JSON body."""

    raw = attempt.request.body
    payload: dict[str, Any] = {}
    adaptations: list[str] = []
    audio_url = raw.get("audio_url")
    if isinstance(audio_url, str) and audio_url.strip():
        payload["audio_url"] = audio_url.strip()
    elif attempt.request.uploads:
        payload["audio_url"] = upload_to_data_uri(
            _audio_upload(attempt.request.uploads)
        )
        adaptations.append("encoding:multipart->json")
    lang = raw.get("language_code") or raw.get("language")
    if isinstance(lang, str) and lang.strip():
        payload["language_code"] = lang.strip()
        if "language" in raw and "language_code" not in raw:
            adaptations.append("language->language_code")
    for key in ("speech_model", "speaker_labels", "punctuate", "format_text"):
        if key in raw and raw[key] is not None:
            payload[key] = raw[key]
    notes = tuple(name for name in raw if name not in _ASSEMBLYAI_USED)
    return WireBody(
        json=payload,
        encoded=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        not_forwarded=notes,
        adaptations=tuple(adaptations),
    )


def _stability_audio_body(attempt: MediaAttempt) -> WireBody:
    """Stability multipart body (``POST /v2beta/stable-image/generate/core``)."""

    return WireBody(multipart=_openai_multipart(attempt))


def _custom_async_json_body(surface: MediaSurface, attempt: MediaAttempt) -> WireBody:
    """Declarative custom async JSON body driven by ``field_map``/``renames`` (zero ``eval``)."""

    spec = driver_spec_for_shape(surface.shape)
    field_map: dict[str, str] = {}
    if spec is not None:
        field_map.update(spec.field_map)
    if surface.renames:
        field_map.update(surface.renames)

    payload: dict[str, Any] = {}
    adaptations: list[str] = []
    for key, value in attempt.request.body.items():
        if key == "stream" or value is None:
            continue
        if key == "model":
            payload["model"] = attempt.resolved.provider_model
            continue
        target = field_map.get(key, key)
        if target != key:
            adaptations.append(f"{key}->{target}")
        if "." in target:
            _set_dotted_path(payload, target, value)
        else:
            payload[target] = value
    if "model" not in payload and attempt.resolved.provider_model:
        payload["model"] = attempt.resolved.provider_model
    for upload in attempt.request.uploads:
        target = field_map.get(upload.field, upload.field)
        uri = upload_to_data_uri(upload)
        if "." in target:
            _set_dotted_path(payload, target, uri)
        else:
            payload[target] = uri
        if "encoding:multipart->json" not in adaptations:
            adaptations.append("encoding:multipart->json")
    return WireBody(
        json=payload,
        encoded=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        adaptations=tuple(adaptations),
    )


def build_request_body(
    surface: MediaSurface,
    attempt: MediaAttempt,
    *,
    encoding_override: str | None = None,
    approximate_mapping: bool = False,
) -> WireBody:
    """The body for ``attempt`` on ``surface``'s wire shape.

    Operations that read or base64-encode/decode uploads run off-loop when
    called through :func:`build_wire_body`.
    """

    effective_encoding = (
        encoding_override or attempt.encoding_override or surface.encoding
    )
    if surface.shape == MEDIA_SHAPE_OPENAI_IMAGES:
        renames = dict(surface.renames) or None
        if attempt.request.uploads:
            if effective_encoding == MEDIA_ENCODING_JSON:
                body, adaptations, not_forwarded = _openai_images_body(
                    attempt,
                    surface=surface,
                    approximate_mapping=approximate_mapping,
                )
                image_uploads = tuple(
                    upload
                    for upload in attempt.request.uploads
                    if upload.field != "mask"
                )
                mask_uploads = tuple(
                    upload
                    for upload in attempt.request.uploads
                    if upload.field == "mask"
                )
                if "images" not in body and image_uploads:
                    body["images"] = uploads_to_data_uris(image_uploads)
                if "mask" not in body and mask_uploads:
                    body["mask"] = {"image_url": upload_to_data_uri(mask_uploads[0])}
                return WireBody(
                    json=body,
                    encoded=json.dumps(body).encode("utf-8"),
                    not_forwarded=not_forwarded,
                    adaptations=(*adaptations, "encoding:multipart->json"),
                )
            return WireBody(multipart=_openai_multipart(attempt, renames))
        if effective_encoding == MEDIA_ENCODING_MULTIPART or (
            effective_encoding != MEDIA_ENCODING_JSON and attempt.request.multipart
        ):
            if has_decodable_data_uris(attempt.request.body):
                decoded = data_uris_to_uploads(attempt.request.body.get("images", ()))
                if decoded:
                    return WireBody(
                        multipart=_openai_multipart(
                            attempt,
                            renames,
                            uploads=decoded,
                            skip_fields=frozenset({"images"}),
                        ),
                        adaptations=("encoding:json->multipart",),
                        owned_uploads=decoded,
                    )
            adaptations_mp = (
                ("encoding:json->multipart",) if not attempt.request.multipart else ()
            )
            return WireBody(
                multipart=_openai_multipart(attempt, renames),
                adaptations=adaptations_mp,
            )
        body, adaptations, not_forwarded = _openai_images_body(
            attempt,
            surface=surface,
            approximate_mapping=approximate_mapping,
        )
        if attempt.request.multipart and effective_encoding == MEDIA_ENCODING_JSON:
            adaptations = (*adaptations, "encoding:multipart->json")
        return WireBody(
            json=body,
            not_forwarded=not_forwarded,
            adaptations=adaptations,
        )
    if surface.shape == MEDIA_SHAPE_OPENAI_SPEECH:
        if effective_encoding == MEDIA_ENCODING_MULTIPART:
            return WireBody(
                multipart=_openai_multipart(attempt),
                adaptations=("encoding:json->multipart",),
            )
        # The client spoke this shape too: its fields (``stream_format``
        # included), the rail's model.
        body = dict(attempt.request.body)
        body["model"] = attempt.resolved.provider_model
        return WireBody(json=body)
    if surface.shape == MEDIA_SHAPE_OPENAI_TRANSCRIPTIONS:
        renames = dict(surface.renames)
        if effective_encoding == MEDIA_ENCODING_JSON:
            form = bool(attempt.request.uploads) or attempt.request.multipart
            body = {
                renames.get(name, name): (
                    _from_form(value) if form and name not in _TEXT_FIELDS else value
                )
                for name, value in attempt.request.body.items()
                if name not in {"model", "stream"}
            }
            adaptations_list: list[str] = []
            if attempt.request.uploads:
                for upload in attempt.request.uploads:
                    field_name = renames.get(upload.field, upload.field)
                    if field_name not in body:
                        body[field_name] = upload_to_data_uri(upload)
                adaptations_list.append("encoding:multipart->json")
            elif attempt.request.multipart:
                adaptations_list.append("encoding:multipart->json")
            body["model"] = attempt.resolved.provider_model
            return WireBody(
                json=body,
                encoded=json.dumps(body).encode("utf-8"),
                adaptations=tuple(adaptations_list),
            )
        # Always an upload (or explicitly forced multipart): streamed multipart.
        return WireBody(multipart=_openai_multipart(attempt, renames or None))
    if surface.shape == MEDIA_SHAPE_OPENAI_VIDEOS:
        return _openai_videos_body(
            surface, attempt, encoding_override=encoding_override
        )
    if surface.shape == MEDIA_SHAPE_AGNES_ASYNC:
        return _agnes_async_video_body(attempt)
    if surface.shape == MEDIA_SHAPE_GEMINI_TTS:
        return _gemini_speech_body(surface, attempt)
    if surface.shape == MEDIA_SHAPE_GEMINI_TRANSCRIBE:
        return _gemini_transcribe_body(attempt)
    if surface.shape == MEDIA_SHAPE_GEMINI_TRANSLATE:
        return _gemini_translate_body(attempt)
    if surface.shape == MEDIA_SHAPE_NIM_RIVA_GRPC:
        notes = tuple(
            name for name in attempt.request.body if name not in _NIM_RIVA_USED
        )
        return WireBody(not_forwarded=notes)
    if surface.shape == MEDIA_SHAPE_MISTRAL_IMAGE_TOOL:
        return _mistral_image_body(attempt)
    if surface.shape == MEDIA_SHAPE_CHATGPT_OAUTH_RESPONSES_IMAGE:
        return _chatgpt_oauth_responses_image_body(attempt)
    if surface.shape == MEDIA_SHAPE_OPENROUTER_CHAT_IMAGE:
        return _openrouter_chat_image_body(
            attempt, approximate_mapping=approximate_mapping
        )
    if surface.shape == MEDIA_SHAPE_OPENROUTER_IMAGES:
        return _openrouter_images_body(attempt, approximate_mapping=approximate_mapping)
    if surface.shape == MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE:
        return _gemini_generate_content_image_body(
            attempt, approximate_mapping=approximate_mapping
        )
    if surface.shape == MEDIA_SHAPE_GEMINI_PREDICT_IMAGE:
        return _gemini_predict_image_body(
            attempt, approximate_mapping=approximate_mapping
        )
    if surface.shape == MEDIA_SHAPE_GEMINI_VEO_LRO:
        return _gemini_veo_lro_body(attempt, approximate_mapping=approximate_mapping)
    if surface.shape == MEDIA_SHAPE_MISTRAL_OCR:
        return _mistral_ocr_body(attempt)
    if surface.shape == MEDIA_SHAPE_GEMINI_NATIVE_OCR:
        return _gemini_ocr_body(attempt)
    if surface.shape == MEDIA_SHAPE_VISION_OCR_CHAT:
        return _vision_ocr_chat_body(attempt)
    if surface.shape == MEDIA_SHAPE_OPENAI_AUDIO_GEN:
        return _openai_audio_gen_body(attempt)
    if surface.shape == MEDIA_SHAPE_OPENROUTER_AUDIO_GEN:
        return _openrouter_audio_gen_body(attempt)
    if surface.shape == MEDIA_SHAPE_ELEVENLABS_SFX:
        return _elevenlabs_sfx_body(attempt)
    if surface.shape == MEDIA_SHAPE_MINIMAX_MUSIC:
        return _minimax_music_body(attempt)
    if surface.shape == MEDIA_SHAPE_FAL_QUEUE:
        return _fal_queue_body(attempt)
    if surface.shape == MEDIA_SHAPE_REPLICATE_PREDICTIONS:
        return _replicate_predictions_body(attempt)
    if surface.shape == MEDIA_SHAPE_RUNWAY_TASKS:
        return _runway_tasks_body(attempt)
    if surface.shape == MEDIA_SHAPE_KLING_TASKS:
        return _kling_tasks_body(attempt)
    if surface.shape == MEDIA_SHAPE_LUMA_GENERATIONS:
        return _luma_generations_body(attempt)
    if surface.shape == MEDIA_SHAPE_MINIMAX_MEDIA:
        return _minimax_media_body(attempt)
    if surface.shape == MEDIA_SHAPE_ELEVENLABS_AUDIO:
        return _elevenlabs_audio_body(attempt)
    if surface.shape == MEDIA_SHAPE_DEEPGRAM_AUDIO:
        return _deepgram_audio_body(attempt)
    if surface.shape == MEDIA_SHAPE_ASSEMBLYAI_TRANSCRIPTS:
        return _assemblyai_transcripts_body(attempt)
    if surface.shape == MEDIA_SHAPE_STABILITY_AUDIO:
        return _stability_audio_body(attempt)
    if surface.shape == MEDIA_SHAPE_CUSTOM_ASYNC_JSON:
        return _custom_async_json_body(surface, attempt)
    raise ValueError(f"unknown media shape {surface.shape!r}")
