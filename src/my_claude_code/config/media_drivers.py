"""Declarative media driver protocol registry (zero ``eval``/``exec``).

Maps every declared ``MEDIA_SHAPE_*`` wire shape in :mod:`config.media_surfaces`
to an immutable :class:`MediaDriverSpec` carrying protocol metadata, retry
safety (``idempotent_submit``), redirect cap (``max_redirect_hops``), dotted-path
response selectors, status normalization, and dot-bounded poll-host allowlist
suffixes.

Leaf module: imports only stdlib and :mod:`config.media_surfaces`.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal
from urllib.parse import urlsplit

from .media_surfaces import (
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
)

ProtocolMode = Literal[
    "sync_json",
    "sync_binary",
    "sync_multipart",
    "async_poll",
    "async_two_step",
    "native_grpc",
    "chat_tool",
]
AuthMode = Literal["bearer", "header_raw", "token_header", "kling_hs256_jwt", "none"]
DriverEncoding = Literal["json", "multipart"]
InputMediaTransport = Literal[
    "multipart", "data_uri", "raw_b64", "file_id", "signed_url"
]
ProgressUnit = Literal["percent", "fraction"]

_ALLOWED_SCHEMES: frozenset[str] = frozenset({"http", "https"})

_COMMON_VIDEO_STATUS_MAP: tuple[tuple[str, str], ...] = (
    ("queued", "queued"),
    ("pending", "queued"),
    ("in_queue", "queued"),
    ("waiting", "queued"),
    ("submitted", "queued"),
    ("running", "in_progress"),
    ("processing", "in_progress"),
    ("in_progress", "in_progress"),
    ("generating", "in_progress"),
    ("rendering", "in_progress"),
    ("completed", "completed"),
    ("complete", "completed"),
    ("succeeded", "completed"),
    ("success", "completed"),
    ("done", "completed"),
    ("finished", "completed"),
    ("failed", "failed"),
    ("error", "failed"),
    ("cancelled", "failed"),
    ("canceled", "failed"),
    ("timeout", "failed"),
)


@dataclass(frozen=True, slots=True)
class MediaDriverSpec:
    """Immutable declarative specification for one media wire-shape driver."""

    driver_id: str
    protocol_mode: ProtocolMode
    auth_mode: AuthMode
    auth_header: str | None = None
    auth_scheme: str | None = None
    encoding: DriverEncoding | None = None
    input_media_transport: InputMediaTransport = "data_uri"
    field_map: tuple[tuple[str, str], ...] = ()
    response_extract: tuple[tuple[str, str], ...] = ()
    status_map: tuple[tuple[str, str], ...] = ()
    idempotent_submit: bool = False
    max_redirect_hops: int = 2
    supports_poll_url: bool = False
    allowed_poll_host_suffixes: tuple[str, ...] = ()
    progress_unit: ProgressUnit = "percent"
    error_requires_failure: bool = False
    error_code_path: str | None = None
    content_is_result_envelope: bool = False
    result_envelope_url_paths: tuple[str, ...] = ()


MEDIA_DRIVERS: Mapping[str, MediaDriverSpec] = MappingProxyType(
    {
        MEDIA_SHAPE_OPENAI_IMAGES: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_OPENAI_IMAGES,
            protocol_mode="sync_json",
            auth_mode="bearer",
            encoding=None,
            input_media_transport="multipart",
            response_extract=(
                ("created", "created"),
                ("data", "data"),
                ("usage", "usage"),
            ),
            idempotent_submit=False,
            max_redirect_hops=2,
        ),
        MEDIA_SHAPE_OPENAI_SPEECH: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_OPENAI_SPEECH,
            protocol_mode="sync_binary",
            auth_mode="bearer",
            encoding="json",
            input_media_transport="data_uri",
            idempotent_submit=False,
            max_redirect_hops=2,
        ),
        MEDIA_SHAPE_OPENAI_TRANSCRIPTIONS: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_OPENAI_TRANSCRIPTIONS,
            protocol_mode="sync_multipart",
            auth_mode="bearer",
            encoding="multipart",
            input_media_transport="multipart",
            response_extract=(
                ("text", "text"),
                ("usage", "usage"),
                ("duration", "duration"),
            ),
            idempotent_submit=False,
            max_redirect_hops=2,
        ),
        MEDIA_SHAPE_OPENAI_VIDEOS: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_OPENAI_VIDEOS,
            protocol_mode="async_poll",
            auth_mode="bearer",
            encoding=None,
            input_media_transport="multipart",
            response_extract=(
                ("id", "id"),
                ("status", "status"),
                ("poll_url", "polling_url"),
                ("content_url", "content_url"),
                ("seconds", "seconds"),
                ("progress", "progress"),
            ),
            status_map=_COMMON_VIDEO_STATUS_MAP,
            idempotent_submit=False,
            max_redirect_hops=2,
            supports_poll_url=True,
        ),
        MEDIA_SHAPE_GEMINI_TTS: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_GEMINI_TTS,
            protocol_mode="sync_json",
            auth_mode="header_raw",
            auth_header="x-goog-api-key",
            encoding="json",
            input_media_transport="raw_b64",
            response_extract=(
                (
                    "audio_b64",
                    "candidates.0.content.parts.0.inlineData.data",
                ),
                (
                    "mime_type",
                    "candidates.0.content.parts.0.inlineData.mimeType",
                ),
                ("usage", "usageMetadata"),
            ),
            idempotent_submit=False,
            max_redirect_hops=2,
        ),
        MEDIA_SHAPE_GEMINI_TRANSCRIBE: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_GEMINI_TRANSCRIBE,
            protocol_mode="sync_json",
            auth_mode="header_raw",
            auth_header="x-goog-api-key",
            encoding="json",
            input_media_transport="raw_b64",
            response_extract=(
                ("text", "candidates.0.content.parts.0.text"),
                ("usage", "usageMetadata"),
            ),
            idempotent_submit=False,
            max_redirect_hops=2,
        ),
        MEDIA_SHAPE_GEMINI_TRANSLATE: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_GEMINI_TRANSLATE,
            protocol_mode="sync_json",
            auth_mode="header_raw",
            auth_header="x-goog-api-key",
            encoding="json",
            input_media_transport="raw_b64",
            response_extract=(
                ("text", "candidates.0.content.parts.0.text"),
                ("usage", "usageMetadata"),
            ),
            idempotent_submit=False,
            max_redirect_hops=2,
        ),
        MEDIA_SHAPE_MISTRAL_IMAGE_TOOL: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_MISTRAL_IMAGE_TOOL,
            protocol_mode="chat_tool",
            auth_mode="bearer",
            encoding="json",
            input_media_transport="file_id",
            response_extract=(
                ("content", "choices.0.message.content"),
                ("usage", "usage"),
            ),
            idempotent_submit=False,
            max_redirect_hops=2,
        ),
        MEDIA_SHAPE_OPENROUTER_CHAT_IMAGE: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_OPENROUTER_CHAT_IMAGE,
            protocol_mode="chat_tool",
            auth_mode="bearer",
            encoding="json",
            input_media_transport="data_uri",
            field_map=(("size", "image_config.aspect_ratio"),),
            response_extract=(
                ("images", "choices.0.message.images"),
                ("content", "choices.0.message.content"),
                ("usage", "usage"),
            ),
            idempotent_submit=False,
            max_redirect_hops=2,
            allowed_poll_host_suffixes=("openrouter.ai",),
        ),
        MEDIA_SHAPE_OPENROUTER_IMAGES: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_OPENROUTER_IMAGES,
            protocol_mode="sync_json",
            auth_mode="bearer",
            encoding="json",
            input_media_transport="data_uri",
            field_map=(
                ("size", "aspect_ratio"),
                ("images", "input_references"),
            ),
            response_extract=(
                ("created", "created"),
                ("data", "data"),
                ("usage", "usage"),
            ),
            idempotent_submit=False,
            max_redirect_hops=2,
            allowed_poll_host_suffixes=("openrouter.ai",),
        ),
        MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE,
            protocol_mode="sync_json",
            auth_mode="header_raw",
            auth_header="x-goog-api-key",
            encoding="json",
            input_media_transport="raw_b64",
            field_map=(
                ("size", "generationConfig.imageConfig.aspectRatio"),
                ("image_size", "generationConfig.imageConfig.imageSize"),
            ),
            response_extract=(
                ("parts", "candidates.0.content.parts"),
                ("usage", "usageMetadata"),
            ),
            idempotent_submit=False,
            max_redirect_hops=2,
        ),
        MEDIA_SHAPE_GEMINI_PREDICT_IMAGE: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_GEMINI_PREDICT_IMAGE,
            protocol_mode="sync_json",
            auth_mode="header_raw",
            auth_header="x-goog-api-key",
            encoding="json",
            input_media_transport="raw_b64",
            field_map=(
                ("n", "parameters.sampleCount"),
                ("aspect_ratio", "parameters.aspectRatio"),
            ),
            response_extract=(("predictions", "predictions"),),
            idempotent_submit=False,
            max_redirect_hops=2,
        ),
        MEDIA_SHAPE_GEMINI_VEO_LRO: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_GEMINI_VEO_LRO,
            protocol_mode="async_poll",
            auth_mode="header_raw",
            auth_header="x-goog-api-key",
            encoding="json",
            input_media_transport="raw_b64",
            field_map=(
                ("seconds", "parameters.durationSeconds"),
                ("aspect_ratio", "parameters.aspectRatio"),
                ("resolution", "parameters.resolution"),
                ("negative_prompt", "parameters.negativePrompt"),
                ("seed", "parameters.seed"),
            ),
            response_extract=(
                ("id", "name"),
                ("done", "done"),
                ("progress", "metadata.progressPercent"),
                (
                    "content_url",
                    "response.generateVideoResponse.generatedSamples.0.video.uri",
                ),
            ),
            status_map=_COMMON_VIDEO_STATUS_MAP,
            idempotent_submit=False,
            max_redirect_hops=2,
            supports_poll_url=True,
            allowed_poll_host_suffixes=("googleapis.com",),
        ),
        MEDIA_SHAPE_MISTRAL_OCR: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_MISTRAL_OCR,
            protocol_mode="sync_json",
            auth_mode="bearer",
            encoding="json",
            input_media_transport="data_uri",
            response_extract=(
                ("pages", "pages"),
                ("pages_processed", "usage_info.pages_processed"),
            ),
            idempotent_submit=False,
            max_redirect_hops=2,
        ),
        MEDIA_SHAPE_GEMINI_NATIVE_OCR: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_GEMINI_NATIVE_OCR,
            protocol_mode="sync_json",
            auth_mode="header_raw",
            auth_header="x-goog-api-key",
            encoding="json",
            input_media_transport="raw_b64",
            response_extract=(
                ("parts", "candidates.0.content.parts"),
                ("usage", "usageMetadata"),
            ),
            idempotent_submit=False,
            max_redirect_hops=2,
        ),
        MEDIA_SHAPE_VISION_OCR_CHAT: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_VISION_OCR_CHAT,
            protocol_mode="chat_tool",
            auth_mode="bearer",
            encoding="json",
            input_media_transport="data_uri",
            response_extract=(
                ("text", "choices.0.message.content"),
                ("usage", "usage"),
            ),
            idempotent_submit=False,
            max_redirect_hops=2,
        ),
        MEDIA_SHAPE_NIM_RIVA_GRPC: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_NIM_RIVA_GRPC,
            protocol_mode="native_grpc",
            auth_mode="bearer",
            encoding=None,
            input_media_transport="raw_b64",
            idempotent_submit=False,
            max_redirect_hops=0,
        ),
        MEDIA_SHAPE_CHATGPT_OAUTH_RESPONSES_IMAGE: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_CHATGPT_OAUTH_RESPONSES_IMAGE,
            protocol_mode="chat_tool",
            auth_mode="bearer",
            encoding="json",
            input_media_transport="data_uri",
            response_extract=(("output", "output"), ("usage", "usage")),
            idempotent_submit=False,
            max_redirect_hops=2,
        ),
        MEDIA_SHAPE_AGNES_ASYNC: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_AGNES_ASYNC,
            protocol_mode="async_poll",
            auth_mode="bearer",
            encoding="json",
            input_media_transport="data_uri",
            field_map=(
                ("image_url", "first_frame"),
                ("start_frame", "first_frame"),
                ("end_frame", "last_frame"),
            ),
            response_extract=(
                ("id", "id"),
                ("status", "status"),
                ("content_url", "video_url"),
            ),
            status_map=_COMMON_VIDEO_STATUS_MAP,
            idempotent_submit=False,
            max_redirect_hops=2,
            supports_poll_url=True,
            allowed_poll_host_suffixes=("agnes-ai.com",),
        ),
        MEDIA_SHAPE_OPENAI_AUDIO_GEN: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_OPENAI_AUDIO_GEN,
            protocol_mode="sync_binary",
            auth_mode="bearer",
            encoding="json",
            input_media_transport="data_uri",
            response_extract=(
                ("audio", "audio"),
                ("b64_json", "b64_json"),
                ("url", "url"),
                ("data", "data"),
                ("usage", "usage"),
            ),
            idempotent_submit=False,
            max_redirect_hops=2,
        ),
        MEDIA_SHAPE_OPENROUTER_AUDIO_GEN: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_OPENROUTER_AUDIO_GEN,
            protocol_mode="chat_tool",
            auth_mode="bearer",
            encoding="json",
            input_media_transport="data_uri",
            response_extract=(
                ("audio", "choices.0.message.audio"),
                ("content", "choices.0.message.content"),
                ("usage", "usage"),
            ),
            idempotent_submit=False,
            max_redirect_hops=2,
            allowed_poll_host_suffixes=("openrouter.ai",),
        ),
        MEDIA_SHAPE_ELEVENLABS_SFX: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_ELEVENLABS_SFX,
            protocol_mode="sync_binary",
            auth_mode="header_raw",
            auth_header="xi-api-key",
            encoding="json",
            input_media_transport="data_uri",
            field_map=(("prompt", "text"),),
            idempotent_submit=False,
            max_redirect_hops=2,
            allowed_poll_host_suffixes=("elevenlabs.io",),
        ),
        MEDIA_SHAPE_MINIMAX_MUSIC: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_MINIMAX_MUSIC,
            protocol_mode="sync_json",
            auth_mode="bearer",
            encoding="json",
            input_media_transport="data_uri",
            response_extract=(
                ("audio", "data.audio"),
                ("duration_ms", "extra_info.audio_length"),
                ("usage", "usage"),
            ),
            idempotent_submit=False,
            max_redirect_hops=2,
            allowed_poll_host_suffixes=("minimax.chat", "minimax.io"),
        ),
        MEDIA_SHAPE_FAL_QUEUE: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_FAL_QUEUE,
            protocol_mode="async_poll",
            auth_mode="header_raw",
            auth_header="Authorization",
            auth_scheme="Key",
            encoding="json",
            input_media_transport="data_uri",
            field_map=(
                ("seconds", "duration"),
                ("start_frame", "image_url"),
            ),
            response_extract=(
                ("id", "request_id"),
                ("status", "status"),
                ("poll_url", "status_url"),
                ("content_url", "response_url"),
            ),
            status_map=(
                ("in_queue", "queued"),
                ("in_progress", "in_progress"),
                ("completed", "completed"),
                ("failed", "failed"),
            ),
            idempotent_submit=False,
            max_redirect_hops=2,
            supports_poll_url=True,
            allowed_poll_host_suffixes=("fal.run", "fal.ai"),
            content_is_result_envelope=True,
            result_envelope_url_paths=(
                "video.url",
                "data.video.url",
                "output.url",
                "audio.url",
                "images.0.url",
            ),
        ),
        MEDIA_SHAPE_REPLICATE_PREDICTIONS: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_REPLICATE_PREDICTIONS,
            protocol_mode="async_poll",
            auth_mode="token_header",
            auth_header="Authorization",
            auth_scheme="Token",
            encoding="json",
            input_media_transport="data_uri",
            field_map=(
                ("seconds", "duration"),
                ("size", "aspect_ratio"),
                ("image_url", "image"),
            ),
            response_extract=(
                ("id", "id"),
                ("status", "status"),
                ("poll_url", "urls.get"),
                ("content_url", "output"),
                ("error", "error"),
            ),
            status_map=(
                ("starting", "queued"),
                ("processing", "in_progress"),
                ("succeeded", "completed"),
                ("failed", "failed"),
                ("canceled", "failed"),
            ),
            idempotent_submit=False,
            max_redirect_hops=2,
            supports_poll_url=True,
            allowed_poll_host_suffixes=("api.replicate.com", "replicate.delivery"),
        ),
        MEDIA_SHAPE_RUNWAY_TASKS: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_RUNWAY_TASKS,
            protocol_mode="async_poll",
            auth_mode="bearer",
            encoding="json",
            input_media_transport="data_uri",
            field_map=(
                ("prompt", "promptText"),
                ("image_url", "promptImage"),
                ("start_frame", "promptImage"),
                ("seconds", "duration"),
                ("aspect_ratio", "ratio"),
            ),
            response_extract=(
                ("id", "id"),
                ("status", "status"),
                ("progress", "progress"),
                ("content_url", "output.0"),
                ("error", "failure"),
            ),
            status_map=(
                ("pending", "queued"),
                ("throttled", "queued"),
                ("running", "in_progress"),
                ("succeeded", "completed"),
                ("failed", "failed"),
                ("cancelled", "failed"),
            ),
            idempotent_submit=False,
            max_redirect_hops=2,
            supports_poll_url=True,
            allowed_poll_host_suffixes=("runwayml.com",),
            progress_unit="fraction",
        ),
        MEDIA_SHAPE_KLING_TASKS: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_KLING_TASKS,
            protocol_mode="async_poll",
            auth_mode="kling_hs256_jwt",
            encoding="json",
            input_media_transport="data_uri",
            field_map=(
                ("seconds", "duration"),
                ("image_url", "image"),
                ("start_frame", "image"),
                ("end_frame", "image_tail"),
            ),
            response_extract=(
                ("id", "data.task_id"),
                ("status", "data.task_status"),
                ("content_url", "data.task_result.videos.0.url"),
                ("error", "data.task_status_msg"),
            ),
            status_map=(
                ("submitted", "queued"),
                ("pending", "queued"),
                ("processing", "in_progress"),
                ("succeed", "completed"),
                ("failed", "failed"),
            ),
            idempotent_submit=False,
            max_redirect_hops=2,
            supports_poll_url=True,
            allowed_poll_host_suffixes=("klingai.com",),
            error_requires_failure=True,
            error_code_path="code",
        ),
        MEDIA_SHAPE_LUMA_GENERATIONS: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_LUMA_GENERATIONS,
            protocol_mode="async_poll",
            auth_mode="bearer",
            encoding="json",
            input_media_transport="data_uri",
            field_map=(
                ("image_url", "keyframes.frame0.url"),
                ("start_frame", "keyframes.frame0.url"),
                ("end_frame", "keyframes.frame1.url"),
            ),
            response_extract=(
                ("id", "id"),
                ("status", "state"),
                ("content_url", "assets.video"),
                ("error", "failure_reason"),
            ),
            status_map=(
                ("queued", "queued"),
                ("dreaming", "in_progress"),
                ("completed", "completed"),
                ("failed", "failed"),
            ),
            idempotent_submit=False,
            max_redirect_hops=2,
            supports_poll_url=True,
            allowed_poll_host_suffixes=("lumalabs.ai",),
        ),
        MEDIA_SHAPE_MINIMAX_MEDIA: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_MINIMAX_MEDIA,
            protocol_mode="async_poll",
            auth_mode="bearer",
            encoding="json",
            input_media_transport="data_uri",
            field_map=(
                ("seconds", "duration"),
                ("image_url", "first_frame_image"),
                ("start_frame", "first_frame_image"),
            ),
            response_extract=(
                ("id", "task_id"),
                ("status", "status"),
                ("file_id", "file_id"),
                ("content_url", "video_url"),
                ("error", "base_resp.status_msg"),
            ),
            status_map=(
                ("preparing", "queued"),
                ("queueing", "queued"),
                ("processing", "in_progress"),
                ("success", "completed"),
                ("fail", "failed"),
            ),
            idempotent_submit=False,
            max_redirect_hops=2,
            supports_poll_url=True,
            allowed_poll_host_suffixes=("minimax.chat", "minimax.io"),
            error_requires_failure=True,
            error_code_path="base_resp.status_code",
        ),
        MEDIA_SHAPE_ELEVENLABS_AUDIO: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_ELEVENLABS_AUDIO,
            protocol_mode="sync_binary",
            auth_mode="header_raw",
            auth_header="xi-api-key",
            encoding="json",
            input_media_transport="data_uri",
            field_map=(
                ("input", "text"),
                ("model", "model_id"),
            ),
            idempotent_submit=False,
            max_redirect_hops=2,
        ),
        MEDIA_SHAPE_DEEPGRAM_AUDIO: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_DEEPGRAM_AUDIO,
            protocol_mode="sync_json",
            auth_mode="token_header",
            auth_header="Authorization",
            auth_scheme="Token",
            encoding="json",
            input_media_transport="raw_b64",
            response_extract=(
                ("text", "results.channels.0.alternatives.0.transcript"),
                ("duration", "metadata.duration"),
            ),
            idempotent_submit=False,
            max_redirect_hops=2,
        ),
        MEDIA_SHAPE_ASSEMBLYAI_TRANSCRIPTS: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_ASSEMBLYAI_TRANSCRIPTS,
            protocol_mode="async_poll",
            auth_mode="header_raw",
            auth_header="Authorization",
            encoding="json",
            input_media_transport="data_uri",
            field_map=(
                ("language", "language_code"),
                ("file", "audio_url"),
            ),
            response_extract=(
                ("id", "id"),
                ("status", "status"),
                ("text", "text"),
                ("duration", "audio_duration"),
                ("error", "error"),
            ),
            status_map=(
                ("queued", "queued"),
                ("processing", "in_progress"),
                ("completed", "completed"),
                ("error", "failed"),
            ),
            idempotent_submit=False,
            max_redirect_hops=2,
            supports_poll_url=True,
            allowed_poll_host_suffixes=("assemblyai.com",),
        ),
        MEDIA_SHAPE_STABILITY_AUDIO: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_STABILITY_AUDIO,
            protocol_mode="sync_binary",
            auth_mode="bearer",
            encoding="multipart",
            input_media_transport="multipart",
            idempotent_submit=False,
            max_redirect_hops=2,
        ),
        MEDIA_SHAPE_CUSTOM_ASYNC_JSON: MediaDriverSpec(
            driver_id=MEDIA_SHAPE_CUSTOM_ASYNC_JSON,
            protocol_mode="async_poll",
            auth_mode="bearer",
            encoding="json",
            input_media_transport="data_uri",
            response_extract=(
                ("id", "id"),
                ("status", "status"),
                ("poll_url", "status_url"),
                ("content_url", "result_url"),
                ("error", "error"),
            ),
            status_map=_COMMON_VIDEO_STATUS_MAP,
            idempotent_submit=False,
            max_redirect_hops=2,
            supports_poll_url=True,
        ),
    }
)


def driver_spec_for_shape(shape: str) -> MediaDriverSpec | None:
    """Return the declared :class:`MediaDriverSpec` for ``shape``, or ``None``."""

    return MEDIA_DRIVERS.get(shape)


def extract_dotted_path(payload: Any, path: str) -> Any:
    """Safely traverse dicts/lists along ``path`` (zero ``eval``); ``None`` on miss."""

    if not isinstance(path, str) or not path:
        return None
    segments = path.split(".")
    if any(not segment for segment in segments):
        return None
    current: Any = payload
    for segment in segments:
        if isinstance(current, Mapping):
            if segment not in current:
                return None
            current = current[segment]
        elif isinstance(current, Sequence) and not isinstance(
            current, str | bytes | bytearray
        ):
            if not (segment.isascii() and segment.isdigit()):
                return None
            index = int(segment)
            if index < 0 or index >= len(current):
                return None
            current = current[index]
        else:
            return None
    return current


def _effective_port(scheme: str, explicit_port: int | None) -> int | None:
    if explicit_port is not None:
        return explicit_port
    if scheme == "http":
        return 80
    if scheme == "https":
        return 443
    return None


def _parse_origin(url: str) -> tuple[str, str, int] | None:
    try:
        parsed = urlsplit(url)
        scheme = parsed.scheme.lower()
        host = (parsed.hostname or "").lower().rstrip(".")
        port = _effective_port(scheme, parsed.port)
    except ValueError:
        return None
    if scheme not in _ALLOWED_SCHEMES or not host or port is None:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    return (scheme, host, port)


def poll_host_allowed(url: str, spec: MediaDriverSpec | None, base_url: str) -> bool:
    """Whether ``url`` matches ``base_url``'s origin or a dot-bounded driver suffix.

    This is an allowlist gate ONLY -- callers MUST still run full SSRF DNS/IP
    validation (``validate_media_download_url_async``) on every accepted URL so
    private/loopback/link-local/metadata addresses are never dialed.
    """

    target = _parse_origin(url)
    if target is None:
        return False
    base = _parse_origin(base_url)
    if base is not None and target == base:
        return True
    if spec is None or not spec.allowed_poll_host_suffixes:
        return False
    _, host, _ = target
    for raw_suffix in spec.allowed_poll_host_suffixes:
        suffix = raw_suffix.strip().lower().lstrip(".").rstrip(".")
        if not suffix:
            continue
        if host == suffix or host.endswith("." + suffix):
            return True
    return False
