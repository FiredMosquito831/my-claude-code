"""Which media operations a provider serves, declared rather than guessed.

A model id says nothing about the endpoint that serves it: ``gpt-image-2`` is
an Images-API model and ``gemini-3.1-flash-image`` a generateContent one, and
both are listed with ``output: ["image"]``. So the media router never picks an
adapter from a model name. It reads what the *provider* declares here -- the
same way ``response_surfaces`` declares which chat doors a host has -- and a
candidate whose provider declares nothing for the requested operation is
skipped without being charged a failure.

Leaf module: ``config`` imports nothing first-party.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import quote

#: The media operations MCC routes. Only image generation ships in 7.60.0;
#: the rest arrive one release each and are named here so the vocabulary is
#: one list.
MEDIA_OPERATION_IMAGE_GENERATE = "image_generate"
MEDIA_OPERATION_IMAGE_EDIT = "image_edit"
MEDIA_OPERATION_IMAGE_VARIATION = "image_variation"
MEDIA_OPERATION_SPEECH = "speech"
MEDIA_OPERATION_TRANSCRIBE = "transcribe"
MEDIA_OPERATION_TRANSLATE = "translate"
#: 7.64.0: a video is a job. ``video_create`` is the only routed operation
#: (the rail's chain decides who accepts it); the other three are calls on the
#: accepted job, pinned to the provider and key that accepted it.
MEDIA_OPERATION_VIDEO_CREATE = "video_create"
MEDIA_OPERATION_VIDEO_EDIT = "video_edit"
MEDIA_OPERATION_VIDEO_RETRIEVE = "video_retrieve"
MEDIA_OPERATION_VIDEO_CONTENT = "video_content"
MEDIA_OPERATION_VIDEO_DELETE = "video_delete"
#: 8.64.0: unified OCR rail (Mistral OCR, Gemini native OCR, vision-chat fallback).
MEDIA_OPERATION_OCR = "ocr"
#: 8.102.0: music and sound-effect generation rail (``MediaRail.AUDIO_GEN``).
MEDIA_OPERATION_MUSIC_GENERATE = "music_generate"
MEDIA_OPERATION_SFX_GENERATE = "sfx_generate"

#: Wire-shape families: one adapter per family, never per provider.
MEDIA_SHAPE_OPENAI_IMAGES = "openai_images"
MEDIA_SHAPE_OPENAI_SPEECH = "openai_speech"
MEDIA_SHAPE_OPENAI_TRANSCRIPTIONS = "openai_transcriptions"
MEDIA_SHAPE_OPENAI_VIDEOS = "openai_videos"
#: 7.66.0: Gemini's native ``generateContent`` serving speech (``AUDIO`` out)
#: and transcription (audio in, text out). Gemini's OpenAI-compatible layer
#: has neither ``audio/speech`` nor ``audio/transcriptions``.
MEDIA_SHAPE_GEMINI_TTS = "gemini_tts"
MEDIA_SHAPE_GEMINI_TRANSCRIBE = "gemini_transcribe"
#: 8.14.0: Mistral serves image generation as the ``image_generation`` BUILT-IN
#: TOOL on Chat Completions -- not ``POST /v1/images/generations``, which it
#: does not document at all -- and the picture is then fetched with a second
#: call, ``GET /v1/files/{file_id}/content``. One shape, because the body, the
#: answer and the byte retrieval all differ from every shape above.
MEDIA_SHAPE_MISTRAL_IMAGE_TOOL = "mistral_image_tool"
#: 8.63.0: OpenRouter Chat Completions image generation/editing (``modalities: ["image", "text"]``),
#: Gemini native image ``generateContent``, Imagen ``:predict``, and Veo ``:predictLongRunning``.
MEDIA_SHAPE_OPENROUTER_CHAT_IMAGE = "openrouter_chat_image"
MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE = "gemini_generate_content_image"
MEDIA_SHAPE_GEMINI_PREDICT_IMAGE = "gemini_predict_image"
MEDIA_SHAPE_GEMINI_VEO_LRO = "gemini_veo_lro"
#: 8.64.0: OCR wire shapes (Mistral ``POST /v1/ocr``, Gemini native ``generateContent``,
#: and OpenAI vision-chat fallback on ``POST /chat/completions``).
MEDIA_SHAPE_MISTRAL_OCR = "mistral_ocr"
MEDIA_SHAPE_GEMINI_NATIVE_OCR = "gemini_native_ocr"
MEDIA_SHAPE_VISION_OCR_CHAT = "vision_ocr_chat_fallback"
#: 8.65.0: NVIDIA NIM Riva gRPC offline ASR and Gemini native audio translation.
MEDIA_SHAPE_NIM_RIVA_GRPC = "nim_riva_grpc"
MEDIA_SHAPE_GEMINI_TRANSLATE = "gemini_translate"
#: 8.69.0: ChatGPT OAuth serves image generation/editing via the built-in
#: ``image_generation`` tool on Codex Responses (``POST /codex/responses``).
MEDIA_SHAPE_CHATGPT_OAUTH_RESPONSES_IMAGE = "chatgpt_oauth_responses_image"
#: 8.97.0: Agnes AI async video (``POST /v1/videos`` + ``GET /agnesapi?video_id=``).
MEDIA_SHAPE_AGNES_ASYNC = "agnes_async"
#: 8.101.0: OpenRouter dedicated Images API (``POST /api/v1/images``).
MEDIA_SHAPE_OPENROUTER_IMAGES = "openrouter_images"
#: 8.102.0: Music and SFX generation wire shapes.
MEDIA_SHAPE_OPENAI_AUDIO_GEN = "openai_audio_gen"
MEDIA_SHAPE_OPENROUTER_AUDIO_GEN = "openrouter_audio_gen"
MEDIA_SHAPE_ELEVENLABS_SFX = "elevenlabs_sfx"
MEDIA_SHAPE_MINIMAX_MUSIC = "minimax_music"
#: 8.107.0: Wave 2-4 declarative external media protocol drivers.
MEDIA_SHAPE_FAL_QUEUE = "fal_queue"
MEDIA_SHAPE_REPLICATE_PREDICTIONS = "replicate_predictions"
MEDIA_SHAPE_RUNWAY_TASKS = "runway_tasks"
MEDIA_SHAPE_KLING_TASKS = "kling_tasks"
MEDIA_SHAPE_LUMA_GENERATIONS = "luma_generations"
MEDIA_SHAPE_MINIMAX_MEDIA = "minimax_media"
MEDIA_SHAPE_ELEVENLABS_AUDIO = "elevenlabs_audio"
MEDIA_SHAPE_DEEPGRAM_AUDIO = "deepgram_audio"
MEDIA_SHAPE_ASSEMBLYAI_TRANSCRIPTS = "assemblyai_transcripts"
MEDIA_SHAPE_STABILITY_AUDIO = "stability_audio"
MEDIA_SHAPE_CUSTOM_ASYNC_JSON = "custom_async_json"

#: A surface whose host documents a JSON body only (``MediaSurface.encoding``).
MEDIA_ENCODING_JSON = "json"
MEDIA_ENCODING_MULTIPART = "multipart"
MEDIA_ENCODINGS: tuple[str, ...] = (MEDIA_ENCODING_JSON, MEDIA_ENCODING_MULTIPART)

MEDIA_OPERATIONS: tuple[str, ...] = (
    MEDIA_OPERATION_IMAGE_GENERATE,
    MEDIA_OPERATION_IMAGE_EDIT,
    MEDIA_OPERATION_IMAGE_VARIATION,
    MEDIA_OPERATION_SPEECH,
    MEDIA_OPERATION_TRANSCRIBE,
    MEDIA_OPERATION_TRANSLATE,
    MEDIA_OPERATION_VIDEO_CREATE,
    MEDIA_OPERATION_VIDEO_EDIT,
    MEDIA_OPERATION_VIDEO_RETRIEVE,
    MEDIA_OPERATION_VIDEO_CONTENT,
    MEDIA_OPERATION_VIDEO_DELETE,
    MEDIA_OPERATION_OCR,
    MEDIA_OPERATION_MUSIC_GENERATE,
    MEDIA_OPERATION_SFX_GENERATE,
)
MEDIA_SHAPES: tuple[str, ...] = (
    MEDIA_SHAPE_OPENAI_IMAGES,
    MEDIA_SHAPE_OPENAI_SPEECH,
    MEDIA_SHAPE_OPENAI_TRANSCRIPTIONS,
    MEDIA_SHAPE_OPENAI_VIDEOS,
    MEDIA_SHAPE_GEMINI_TTS,
    MEDIA_SHAPE_GEMINI_TRANSCRIBE,
    MEDIA_SHAPE_MISTRAL_IMAGE_TOOL,
    MEDIA_SHAPE_OPENROUTER_CHAT_IMAGE,
    MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE,
    MEDIA_SHAPE_GEMINI_PREDICT_IMAGE,
    MEDIA_SHAPE_GEMINI_VEO_LRO,
    MEDIA_SHAPE_MISTRAL_OCR,
    MEDIA_SHAPE_GEMINI_NATIVE_OCR,
    MEDIA_SHAPE_VISION_OCR_CHAT,
    MEDIA_SHAPE_NIM_RIVA_GRPC,
    MEDIA_SHAPE_GEMINI_TRANSLATE,
    MEDIA_SHAPE_CHATGPT_OAUTH_RESPONSES_IMAGE,
    MEDIA_SHAPE_AGNES_ASYNC,
    MEDIA_SHAPE_OPENROUTER_IMAGES,
    MEDIA_SHAPE_OPENAI_AUDIO_GEN,
    MEDIA_SHAPE_OPENROUTER_AUDIO_GEN,
    MEDIA_SHAPE_ELEVENLABS_SFX,
    MEDIA_SHAPE_MINIMAX_MUSIC,
    MEDIA_SHAPE_FAL_QUEUE,
    MEDIA_SHAPE_REPLICATE_PREDICTIONS,
    MEDIA_SHAPE_RUNWAY_TASKS,
    MEDIA_SHAPE_KLING_TASKS,
    MEDIA_SHAPE_LUMA_GENERATIONS,
    MEDIA_SHAPE_MINIMAX_MEDIA,
    MEDIA_SHAPE_ELEVENLABS_AUDIO,
    MEDIA_SHAPE_DEEPGRAM_AUDIO,
    MEDIA_SHAPE_ASSEMBLYAI_TRANSCRIPTS,
    MEDIA_SHAPE_STABILITY_AUDIO,
    MEDIA_SHAPE_CUSTOM_ASYNC_JSON,
)

#: The header Gemini's native API reads the key from (instead of Bearer).
GEMINI_API_KEY_HEADER = "x-goog-api-key"

#: Gemini's native ``generateContent``. Declared absolute: MCC has no Gemini
#: base-URL setting, and the catalogue's base is the OpenAI-compatible layer
#: (``.../v1beta/openai/``), not the native API.
GEMINI_GENERATE_CONTENT_PATH = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)
GEMINI_PREDICT_PATH = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:predict"
)
GEMINI_PREDICT_LONG_RUNNING_PATH = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:predictLongRunning"
)
GEMINI_OPERATION_GET_PATH = "https://generativelanguage.googleapis.com/v1beta/{id}"
GEMINI_FILE_DOWNLOAD_PATH = (
    "https://generativelanguage.googleapis.com/v1beta/files/{id}:download"
)
#: Agnes AI async video endpoints (Danube 017/031/032): create submits to
#: ``/v1/videos`` under ``AGNES_DEFAULT_BASE``; polling lives outside ``/v1``
#: at ``/agnesapi?video_id={id}``.
AGNES_VIDEO_CREATE_PATH = "videos"
AGNES_VIDEO_POLL_PATH = "https://apihub.agnes-ai.com/agnesapi?video_id={id}"

#: Gemini's prebuilt TTS voices, exactly as the "Prebuilt voices" table of
#: https://ai.google.dev/gemini-api/docs/speech-generation lists them (read
#: 2026-09-27: 30 voices). A client's ``voice`` outside this list is not
#: forwarded -- the host's default voice speaks -- and is logged under
#: ``media.not_forwarded``. The same page's Extended Voice Library and custom
#: ``voice_...`` ids are documented for the Interactions API, not for
#: ``generateContent``'s ``prebuiltVoiceConfig``, so they are not listed.
GEMINI_TTS_VOICES: tuple[str, ...] = (
    "Zephyr",
    "Puck",
    "Charon",
    "Kore",
    "Fenrir",
    "Leda",
    "Orus",
    "Aoede",
    "Callirrhoe",
    "Autonoe",
    "Enceladus",
    "Iapetus",
    "Umbriel",
    "Algieba",
    "Despina",
    "Erinome",
    "Algenib",
    "Rasalgethi",
    "Laomedeia",
    "Achernar",
    "Alnilam",
    "Schedar",
    "Gacrux",
    "Pulcherrima",
    "Achird",
    "Zubenelgenubi",
    "Vindemiatrix",
    "Sadachbia",
    "Sadaltager",
    "Sulafat",
)

#: OpenAI's documented prebuilt TTS voices for ``/v1/audio/speech``.
OPENAI_TTS_VOICES: tuple[str, ...] = (
    "alloy",
    "ash",
    "ballad",
    "coral",
    "echo",
    "fable",
    "onyx",
    "nova",
    "sage",
    "shimmer",
    "verse",
    "marin",
    "cedar",
)

#: 8.14.0: the built-in tool a Mistral image is asked for by. The VALUE is the
#: vendor's own: ``ImageGenerationTool.type`` is
#: ``Literal["image_generation"]`` in ``mistralai/client-python``
#: (``src/mistralai/client/models/imagegenerationtool.py``, read 2026-11-04),
#: and the same name appears in the request's tool union
#: (``ChatCompletionRequestTool``). It is a declared constant rather than a
#: literal in the adapter so that, if the spelling is ever wrong, one constant
#: changes and no adapter logic does (spec §10.2).
#:
#: What the vendor's types do NOT say, and no offline source settles: whether
#: the tool is asked for in ``tools[]`` by name, through ``tool_choice``, or
#: implicitly by the model (spec E12). MCC sends it in ``tools[]`` -- the one
#: placement every OpenAI-compatible built-in tool uses -- and a host that
#: wants another placement refuses the call, which is an ordinary charged
#: failure that falls through to the next model, never a silent wrong answer.
MISTRAL_IMAGE_TOOL_TYPE = "image_generation"

#: 8.14.0: where the picture is fetched from once the tool call names it:
#: ``GET {base}/files/{file_id}/content`` -- the "File access operation" of
#: Mistral's own API reference (spec E4). ``{id}`` is the upstream file id
#: (``job_path``). The bytes are a SECOND call: the chat answer carries a
#: reference, not the picture.
MISTRAL_IMAGE_FILE_CONTENT_PATH = "files/{id}/content"


@dataclass(frozen=True, slots=True)
class MediaSurface:
    """One media endpoint a provider serves.

    ``path`` is joined onto the provider's configured base URL (so a user who
    points a provider at a gateway moves its media endpoints with it), unless
    it is an absolute ``https://`` URL. ``{model}`` in it is the URL-quoted
    provider model id (``model_path``), for a host that names the model in
    the URL rather than in the body (Gemini's native API).

    ``stream`` is whether the endpoint is documented to stream partial results
    (OpenAI's ``image_generation.partial_image`` events). A client that asks
    for a stream is only routed to a surface that declares one; an
    undocumented stream is never assumed.
    """

    operation: str
    shape: str
    path: str
    stream: bool = False
    #: The output formats the host documents (``response_format``), or
    #: ``None`` when its reference does not list them. A client that NAMES
    #: a format outside a declared list skips this surface uncharged (user
    #: decision 9: no transcoding); with no list the host judges the name.
    formats: tuple[str, ...] | None = None
    #: ``"json"`` when the host documents a JSON body only: a client's
    #: multipart form is re-encoded as JSON, and a request carrying a file
    #: skips this surface uncharged (a file cannot go where only JSON is
    #: documented). ``None`` forwards the client's own encoding.
    encoding: str | None = None
    #: Client field -> host field, where the host names a parameter
    #: differently (OpenRouter's ``duration`` for OpenAI's ``seconds``).
    renames: tuple[tuple[str, str], ...] = ()
    #: The client query parameters forwarded on this surface; any other is
    #: dropped (DeepInfra's video content takes ``variant``).
    query: tuple[str, ...] = ()
    #: The header the key goes in, sent as the bare key; ``None`` is
    #: ``Authorization: Bearer <key>`` (Gemini's native API reads
    #: ``x-goog-api-key``).
    auth_header: str | None = None
    #: The voice names the host documents; a client's ``voice`` outside the
    #: list is not forwarded (and is logged as such). ``None``: the host
    #: judges the name.
    voices: tuple[str, ...] | None = None
    #: 7.95.0: a ``video_content`` path asked only when the host's retrieve
    #: answer names no URL for the finished file -- a custom provider's
    #: ``video`` box, whose host may serve OpenAI's ``videos/{id}/content``
    #: and never says so. ``False`` (every built-in): the path is the declared
    #: home of the file and is asked first.
    only_without_url: bool = False
    #: 8.61.0: optional distinct identifier when a provider declares multiple
    #: surfaces sharing a shape for the same operation.
    surface_id: str | None = None


def image_generation_surface(
    path: str = "images/generations",
    *,
    stream: bool = False,
    encoding: str | None = None,
) -> MediaSurface:
    """The OpenAI ``POST /images/generations`` shape at ``path``."""

    return MediaSurface(
        operation=MEDIA_OPERATION_IMAGE_GENERATE,
        shape=MEDIA_SHAPE_OPENAI_IMAGES,
        path=path,
        stream=stream,
        encoding=encoding,
    )


def image_edit_surface(
    path: str = "images/edits",
    *,
    stream: bool = False,
    encoding: str | None = None,
) -> MediaSurface:
    """The OpenAI ``POST /images/edits`` shape at ``path``.

    The client's own encoding is forwarded: a multipart upload goes out as
    multipart, streamed from the spooled files, and the JSON variant
    (``images: [{image_url}]``) goes out as JSON.
    """

    return MediaSurface(
        operation=MEDIA_OPERATION_IMAGE_EDIT,
        shape=MEDIA_SHAPE_OPENAI_IMAGES,
        path=path,
        stream=stream,
        encoding=encoding,
    )


def image_variation_surface(
    path: str = "images/variations", *, stream: bool = False
) -> MediaSurface:
    """The OpenAI ``POST /images/variations`` shape at ``path``."""

    return MediaSurface(
        operation=MEDIA_OPERATION_IMAGE_VARIATION,
        shape=MEDIA_SHAPE_OPENAI_IMAGES,
        path=path,
        stream=stream,
    )


def openrouter_image_generation_surface() -> MediaSurface:
    """OpenRouter's Chat Completions image generation (``modalities: ["image", "text"]``)."""

    return MediaSurface(
        operation=MEDIA_OPERATION_IMAGE_GENERATE,
        shape=MEDIA_SHAPE_OPENROUTER_CHAT_IMAGE,
        path="chat/completions",
        encoding=MEDIA_ENCODING_JSON,
    )


def openrouter_image_edit_surface() -> MediaSurface:
    """OpenRouter's Chat Completions image editing (``modalities: ["image", "text"]``)."""

    return MediaSurface(
        operation=MEDIA_OPERATION_IMAGE_EDIT,
        shape=MEDIA_SHAPE_OPENROUTER_CHAT_IMAGE,
        path="chat/completions",
        encoding=MEDIA_ENCODING_JSON,
    )


def openrouter_images_surface() -> MediaSurface:
    """OpenRouter's dedicated ``POST /api/v1/images`` image generation surface."""

    return MediaSurface(
        operation=MEDIA_OPERATION_IMAGE_GENERATE,
        shape=MEDIA_SHAPE_OPENROUTER_IMAGES,
        path="images",
        encoding=MEDIA_ENCODING_JSON,
        surface_id="openrouter_images",
    )


def openrouter_images_edit_surface() -> MediaSurface:
    """OpenRouter's dedicated ``POST /api/v1/images`` image editing surface."""

    return MediaSurface(
        operation=MEDIA_OPERATION_IMAGE_EDIT,
        shape=MEDIA_SHAPE_OPENROUTER_IMAGES,
        path="images",
        encoding=MEDIA_ENCODING_JSON,
        surface_id="openrouter_images",
    )


def gemini_generate_content_image_surface() -> MediaSurface:
    """Gemini native image generation on ``:generateContent``."""

    return MediaSurface(
        operation=MEDIA_OPERATION_IMAGE_GENERATE,
        shape=MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE,
        path=GEMINI_GENERATE_CONTENT_PATH,
        encoding=MEDIA_ENCODING_JSON,
        auth_header=GEMINI_API_KEY_HEADER,
    )


def gemini_generate_content_image_edit_surface() -> MediaSurface:
    """Gemini native image editing on ``:generateContent``."""

    return MediaSurface(
        operation=MEDIA_OPERATION_IMAGE_EDIT,
        shape=MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE,
        path=GEMINI_GENERATE_CONTENT_PATH,
        encoding=MEDIA_ENCODING_JSON,
        auth_header=GEMINI_API_KEY_HEADER,
    )


def gemini_predict_image_surface() -> MediaSurface:
    """Imagen native image generation on ``:predict``."""

    return MediaSurface(
        operation=MEDIA_OPERATION_IMAGE_GENERATE,
        shape=MEDIA_SHAPE_GEMINI_PREDICT_IMAGE,
        path=GEMINI_PREDICT_PATH,
        encoding=MEDIA_ENCODING_JSON,
        auth_header=GEMINI_API_KEY_HEADER,
    )


def gemini_veo_lro_surfaces() -> tuple[MediaSurface, ...]:
    """Veo native LRO surfaces: ``:predictLongRunning``, operation poll, and download."""

    return (
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_CREATE,
            shape=MEDIA_SHAPE_GEMINI_VEO_LRO,
            path=GEMINI_PREDICT_LONG_RUNNING_PATH,
            encoding=MEDIA_ENCODING_JSON,
            auth_header=GEMINI_API_KEY_HEADER,
        ),
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_RETRIEVE,
            shape=MEDIA_SHAPE_GEMINI_VEO_LRO,
            path=GEMINI_OPERATION_GET_PATH,
            auth_header=GEMINI_API_KEY_HEADER,
        ),
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_CONTENT,
            shape=MEDIA_SHAPE_GEMINI_VEO_LRO,
            path=GEMINI_FILE_DOWNLOAD_PATH,
            auth_header=GEMINI_API_KEY_HEADER,
            only_without_url=True,
        ),
    )


def agnes_video_surfaces() -> tuple[MediaSurface, ...]:
    """Agnes AI async video surfaces: ``POST /v1/videos`` + ``GET /agnesapi?video_id=``."""

    return (
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_CREATE,
            shape=MEDIA_SHAPE_AGNES_ASYNC,
            path=AGNES_VIDEO_CREATE_PATH,
            encoding=MEDIA_ENCODING_JSON,
        ),
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_RETRIEVE,
            shape=MEDIA_SHAPE_AGNES_ASYNC,
            path=AGNES_VIDEO_POLL_PATH,
            query=("model_name",),
        ),
    )


def speech_surface(
    path: str = "audio/speech",
    *,
    formats: tuple[str, ...] | None = None,
    stream: bool = False,
    voices: tuple[str, ...] | None = None,
    encoding: str | None = None,
) -> MediaSurface:
    """The OpenAI ``POST /audio/speech`` shape: the answer is the audio itself.

    ``stream`` (7.95.0) is whether the host documents ``stream_format:
    "sse"`` or chunked streaming; a streamed request on a rail where nothing
    declares it is answered from a whole answer instead.
    """

    return MediaSurface(
        operation=MEDIA_OPERATION_SPEECH,
        shape=MEDIA_SHAPE_OPENAI_SPEECH,
        path=path,
        stream=stream,
        formats=formats,
        voices=voices,
        encoding=encoding,
    )


def transcription_surface(
    path: str = "audio/transcriptions",
    *,
    stream: bool = False,
    encoding: str | None = None,
) -> MediaSurface:
    """The OpenAI ``POST /audio/transcriptions`` shape (multipart upload)."""

    return MediaSurface(
        operation=MEDIA_OPERATION_TRANSCRIBE,
        shape=MEDIA_SHAPE_OPENAI_TRANSCRIPTIONS,
        path=path,
        stream=stream,
        encoding=encoding,
    )


def translation_surface(
    path: str = "audio/translations",
    *,
    encoding: str | None = None,
) -> MediaSurface:
    """The OpenAI ``POST /audio/translations`` shape: speech in, English text out."""

    return MediaSurface(
        operation=MEDIA_OPERATION_TRANSLATE,
        shape=MEDIA_SHAPE_OPENAI_TRANSCRIPTIONS,
        path=path,
        encoding=encoding,
    )


def gemini_speech_surface() -> MediaSurface:
    """Gemini's native TTS: ``generateContent`` with ``AUDIO`` out.

    The host answers raw 16-bit PCM or WAV; a client that names ``wav`` or
    ``pcm`` gets that framing (a header added or removed, never a transcode),
    and any other named format skips this surface uncharged.
    """

    return MediaSurface(
        operation=MEDIA_OPERATION_SPEECH,
        shape=MEDIA_SHAPE_GEMINI_TTS,
        path=GEMINI_GENERATE_CONTENT_PATH,
        formats=("wav", "pcm"),
        auth_header=GEMINI_API_KEY_HEADER,
        voices=GEMINI_TTS_VOICES,
    )


def gemini_transcription_surface() -> MediaSurface:
    """Gemini's native ASR: the audio inline in ``generateContent``, text out."""

    return MediaSurface(
        operation=MEDIA_OPERATION_TRANSCRIBE,
        shape=MEDIA_SHAPE_GEMINI_TRANSCRIBE,
        path=GEMINI_GENERATE_CONTENT_PATH,
        formats=("json", "text"),
        auth_header=GEMINI_API_KEY_HEADER,
    )


def gemini_translation_surface() -> MediaSurface:
    """Gemini's native audio translation: audio inline in ``generateContent``, English text out."""

    return MediaSurface(
        operation=MEDIA_OPERATION_TRANSLATE,
        shape=MEDIA_SHAPE_GEMINI_TRANSLATE,
        path=GEMINI_GENERATE_CONTENT_PATH,
        formats=("json", "text"),
        auth_header=GEMINI_API_KEY_HEADER,
    )


def nim_riva_asr_surface() -> MediaSurface:
    """NVIDIA NIM's Riva gRPC offline ASR surface on ``grpc.nvcf.nvidia.com:443``."""

    return MediaSurface(
        operation=MEDIA_OPERATION_TRANSCRIBE,
        shape=MEDIA_SHAPE_NIM_RIVA_GRPC,
        path="grpc.nvcf.nvidia.com:443",
        formats=("json", "text"),
    )


def mistral_image_tool_surface() -> MediaSurface:
    """Mistral's ``image_generation`` built-in tool on Chat Completions.

    The client still asks for an image on ``/v1/images/generations``; this is
    what goes UPSTREAM instead. ``chat/completions`` is joined onto the
    provider's own base URL, so an operator pointing ``mistral`` at a gateway
    moves this with it.

    ``stream`` stays ``False``: the tool's streaming vocabulary is not
    documented anywhere MCC can read, and a client that asks for a stream is
    answered whole by the existing fold (spec §4.5). No ``formats`` either --
    a Mistral image is not asked for in a format, so a client's
    ``response_format`` is recorded as not forwarded rather than refused.
    """

    return MediaSurface(
        operation=MEDIA_OPERATION_IMAGE_GENERATE,
        shape=MEDIA_SHAPE_MISTRAL_IMAGE_TOOL,
        path="chat/completions",
    )


def chatgpt_oauth_image_generation_surface() -> MediaSurface:
    """ChatGPT OAuth Codex Responses ``image_generation`` generation surface."""

    return MediaSurface(
        operation=MEDIA_OPERATION_IMAGE_GENERATE,
        shape=MEDIA_SHAPE_CHATGPT_OAUTH_RESPONSES_IMAGE,
        path="codex/responses",
        encoding=MEDIA_ENCODING_JSON,
    )


def chatgpt_oauth_image_edit_surface() -> MediaSurface:
    """ChatGPT OAuth Codex Responses ``image_generation`` edit surface."""

    return MediaSurface(
        operation=MEDIA_OPERATION_IMAGE_EDIT,
        shape=MEDIA_SHAPE_CHATGPT_OAUTH_RESPONSES_IMAGE,
        path="codex/responses",
        encoding=MEDIA_ENCODING_JSON,
    )


def ocr_surface(
    path: str = "ocr", *, encoding: str = MEDIA_ENCODING_JSON
) -> MediaSurface:
    """Mistral's dedicated ``POST /v1/ocr`` surface."""

    return MediaSurface(
        operation=MEDIA_OPERATION_OCR,
        shape=MEDIA_SHAPE_MISTRAL_OCR,
        path=path,
        encoding=encoding,
    )


def music_generation_surface(
    path: str = "audio/generations", *, encoding: str = MEDIA_ENCODING_JSON
) -> MediaSurface:
    """OpenAI-style music/audio generation surface (``POST /audio/generations``)."""

    return MediaSurface(
        operation=MEDIA_OPERATION_MUSIC_GENERATE,
        shape=MEDIA_SHAPE_OPENAI_AUDIO_GEN,
        path=path,
        encoding=encoding,
    )


def sfx_generation_surface(
    path: str = "audio/sound-effects", *, encoding: str = MEDIA_ENCODING_JSON
) -> MediaSurface:
    """OpenAI-style sound-effect generation surface (``POST /audio/sound-effects``)."""

    return MediaSurface(
        operation=MEDIA_OPERATION_SFX_GENERATE,
        shape=MEDIA_SHAPE_OPENAI_AUDIO_GEN,
        path=path,
        encoding=encoding,
    )


def openrouter_music_generation_surface() -> MediaSurface:
    """OpenRouter chat/audio music generation surface (e.g. ``google/lyria-*``)."""

    return MediaSurface(
        operation=MEDIA_OPERATION_MUSIC_GENERATE,
        shape=MEDIA_SHAPE_OPENROUTER_AUDIO_GEN,
        path="chat/completions",
        encoding=MEDIA_ENCODING_JSON,
    )


def elevenlabs_sfx_surface() -> MediaSurface:
    """ElevenLabs sound-effect generation surface (``POST /sound-generation``)."""

    return MediaSurface(
        operation=MEDIA_OPERATION_SFX_GENERATE,
        shape=MEDIA_SHAPE_ELEVENLABS_SFX,
        path="sound-generation",
        encoding=MEDIA_ENCODING_JSON,
        auth_header="xi-api-key",
    )


def minimax_music_surface() -> MediaSurface:
    """MiniMax music generation surface (``POST /music_generation``)."""

    return MediaSurface(
        operation=MEDIA_OPERATION_MUSIC_GENERATE,
        shape=MEDIA_SHAPE_MINIMAX_MUSIC,
        path="music_generation",
        encoding=MEDIA_ENCODING_JSON,
    )


def fal_queue_surfaces() -> tuple[MediaSurface, ...]:
    """fal.ai async queue surfaces (``POST /{model}`` + status/response poll)."""

    return (
        MediaSurface(
            operation=MEDIA_OPERATION_IMAGE_GENERATE,
            shape=MEDIA_SHAPE_FAL_QUEUE,
            path="{model}",
            encoding=MEDIA_ENCODING_JSON,
            auth_header="Authorization",
        ),
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_CREATE,
            shape=MEDIA_SHAPE_FAL_QUEUE,
            path="{model}",
            encoding=MEDIA_ENCODING_JSON,
            auth_header="Authorization",
        ),
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_RETRIEVE,
            shape=MEDIA_SHAPE_FAL_QUEUE,
            path="requests/{id}/status",
            auth_header="Authorization",
        ),
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_CONTENT,
            shape=MEDIA_SHAPE_FAL_QUEUE,
            path="requests/{id}",
            auth_header="Authorization",
        ),
    )


def replicate_prediction_surfaces() -> tuple[MediaSurface, ...]:
    """Replicate async predictions surfaces (``POST /v1/predictions`` + poll)."""

    return (
        MediaSurface(
            operation=MEDIA_OPERATION_IMAGE_GENERATE,
            shape=MEDIA_SHAPE_REPLICATE_PREDICTIONS,
            path="v1/predictions",
            encoding=MEDIA_ENCODING_JSON,
            auth_header="Authorization",
        ),
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_CREATE,
            shape=MEDIA_SHAPE_REPLICATE_PREDICTIONS,
            path="v1/predictions",
            encoding=MEDIA_ENCODING_JSON,
            auth_header="Authorization",
        ),
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_RETRIEVE,
            shape=MEDIA_SHAPE_REPLICATE_PREDICTIONS,
            path="v1/predictions/{id}",
            auth_header="Authorization",
        ),
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_DELETE,
            shape=MEDIA_SHAPE_REPLICATE_PREDICTIONS,
            path="v1/predictions/{id}/cancel",
            auth_header="Authorization",
        ),
    )


def runway_task_surfaces(
    *, create_path: str = "v1/image_to_video"
) -> tuple[MediaSurface, ...]:
    """Runway async task surfaces (``POST /v1/*_to_video`` + ``GET /v1/tasks/{id}``)."""

    return (
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_CREATE,
            shape=MEDIA_SHAPE_RUNWAY_TASKS,
            path=create_path,
            encoding=MEDIA_ENCODING_JSON,
        ),
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_RETRIEVE,
            shape=MEDIA_SHAPE_RUNWAY_TASKS,
            path="v1/tasks/{id}",
        ),
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_DELETE,
            shape=MEDIA_SHAPE_RUNWAY_TASKS,
            path="v1/tasks/{id}",
        ),
    )


def kling_task_surfaces(
    *, create_path: str = "v1/videos/text2video"
) -> tuple[MediaSurface, ...]:
    """Kling AI async video task surfaces with pure-stdlib HS256 JWT auth."""

    retrieve_path = f"{create_path.rstrip('/')}/{{id}}"
    return (
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_CREATE,
            shape=MEDIA_SHAPE_KLING_TASKS,
            path=create_path,
            encoding=MEDIA_ENCODING_JSON,
        ),
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_RETRIEVE,
            shape=MEDIA_SHAPE_KLING_TASKS,
            path=retrieve_path,
        ),
    )


def luma_generation_surfaces() -> tuple[MediaSurface, ...]:
    """Luma Dream Machine async generation surfaces."""

    return (
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_CREATE,
            shape=MEDIA_SHAPE_LUMA_GENERATIONS,
            path="dream-machine/v1/generations",
            encoding=MEDIA_ENCODING_JSON,
        ),
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_RETRIEVE,
            shape=MEDIA_SHAPE_LUMA_GENERATIONS,
            path="dream-machine/v1/generations/{id}",
        ),
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_DELETE,
            shape=MEDIA_SHAPE_LUMA_GENERATIONS,
            path="dream-machine/v1/generations/{id}",
        ),
    )


def minimax_media_surfaces() -> tuple[MediaSurface, ...]:
    """MiniMax async video generation surfaces (``?task_id={id}`` poll)."""

    return (
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_CREATE,
            shape=MEDIA_SHAPE_MINIMAX_MEDIA,
            path="v1/video_generation",
            encoding=MEDIA_ENCODING_JSON,
        ),
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_RETRIEVE,
            shape=MEDIA_SHAPE_MINIMAX_MEDIA,
            path="v1/query/video_generation?task_id={id}",
        ),
    )


def elevenlabs_audio_surfaces() -> tuple[MediaSurface, ...]:
    """ElevenLabs sync binary TTS surface (``POST /v1/text-to-speech/{voice_id}``)."""

    return (
        MediaSurface(
            operation=MEDIA_OPERATION_SPEECH,
            shape=MEDIA_SHAPE_ELEVENLABS_AUDIO,
            path="v1/text-to-speech/{voice_id}",
            encoding=MEDIA_ENCODING_JSON,
            auth_header="xi-api-key",
        ),
    )


def deepgram_audio_surfaces() -> tuple[MediaSurface, ...]:
    """Deepgram sync ASR (``POST /v1/listen``) and TTS (``POST /v1/speak``) surfaces."""

    return (
        MediaSurface(
            operation=MEDIA_OPERATION_TRANSCRIBE,
            shape=MEDIA_SHAPE_DEEPGRAM_AUDIO,
            path="v1/listen",
            auth_header="Authorization",
        ),
        MediaSurface(
            operation=MEDIA_OPERATION_SPEECH,
            shape=MEDIA_SHAPE_DEEPGRAM_AUDIO,
            path="v1/speak",
            encoding=MEDIA_ENCODING_JSON,
            auth_header="Authorization",
        ),
    )


def assemblyai_transcript_surfaces() -> tuple[MediaSurface, ...]:
    """AssemblyAI async transcript surfaces (``POST /v2/transcript`` + poll)."""

    return (
        MediaSurface(
            operation=MEDIA_OPERATION_TRANSCRIBE,
            shape=MEDIA_SHAPE_ASSEMBLYAI_TRANSCRIPTS,
            path="v2/transcript",
            encoding=MEDIA_ENCODING_JSON,
            auth_header="Authorization",
        ),
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_RETRIEVE,
            shape=MEDIA_SHAPE_ASSEMBLYAI_TRANSCRIPTS,
            path="v2/transcript/{id}",
            auth_header="Authorization",
        ),
    )


def stability_audio_surfaces() -> tuple[MediaSurface, ...]:
    """Stability multipart generation surface (``POST /v2beta/stable-image/generate/core``)."""

    return (
        MediaSurface(
            operation=MEDIA_OPERATION_IMAGE_GENERATE,
            shape=MEDIA_SHAPE_STABILITY_AUDIO,
            path="v2beta/stable-image/generate/core",
            encoding=MEDIA_ENCODING_MULTIPART,
        ),
    )


def custom_async_json_surfaces(
    *,
    create_path: str = "jobs",
    retrieve_path: str = "jobs/{id}",
    content_path: str | None = None,
    auth_header: str | None = None,
    renames: tuple[tuple[str, str], ...] = (),
) -> tuple[MediaSurface, ...]:
    """Declarative custom async JSON job surfaces (zero ``eval``/``exec``)."""

    surfaces = [
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_CREATE,
            shape=MEDIA_SHAPE_CUSTOM_ASYNC_JSON,
            path=create_path,
            encoding=MEDIA_ENCODING_JSON,
            auth_header=auth_header,
            renames=renames,
        ),
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_RETRIEVE,
            shape=MEDIA_SHAPE_CUSTOM_ASYNC_JSON,
            path=retrieve_path,
            auth_header=auth_header,
        ),
    ]
    if content_path is not None:
        surfaces.append(
            MediaSurface(
                operation=MEDIA_OPERATION_VIDEO_CONTENT,
                shape=MEDIA_SHAPE_CUSTOM_ASYNC_JSON,
                path=content_path,
                auth_header=auth_header,
            )
        )
    return tuple(surfaces)


def gemini_ocr_surface() -> MediaSurface:
    """Gemini native ``generateContent`` document/image OCR surface."""

    return MediaSurface(
        operation=MEDIA_OPERATION_OCR,
        shape=MEDIA_SHAPE_GEMINI_NATIVE_OCR,
        path=GEMINI_GENERATE_CONTENT_PATH,
        encoding=MEDIA_ENCODING_JSON,
        auth_header=GEMINI_API_KEY_HEADER,
    )


def vision_ocr_chat_surface(
    path: str = "chat/completions", *, encoding: str = MEDIA_ENCODING_JSON
) -> MediaSurface:
    """Vision-chat fallback OCR surface on OpenAI ``POST /chat/completions``."""

    return MediaSurface(
        operation=MEDIA_OPERATION_OCR,
        shape=MEDIA_SHAPE_VISION_OCR_CHAT,
        path=path,
        encoding=encoding,
    )


def video_surfaces(
    *,
    create: str = "videos",
    retrieve: str = "videos/{id}",
    content: str | None = None,
    delete: str | None = None,
    encoding: str | None = None,
    renames: tuple[tuple[str, str], ...] = (),
    content_query: tuple[str, ...] = (),
    content_fallback: str | None = None,
) -> tuple[MediaSurface, ...]:
    """The OpenAI ``/videos`` job shape: create, then calls on the job.

    ``{id}`` in a path is the upstream job id (``job_path``). A host with no
    ``content`` path serves the finished video at a URL in its retrieve
    answer; a host with no ``delete`` path documents no delete.

    ``content_fallback`` (7.95.0) is a content path asked only when the
    retrieve answer carries no URL (``MediaSurface.only_without_url``); it is
    ignored when ``content`` is declared.
    """

    surfaces = [
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_CREATE,
            shape=MEDIA_SHAPE_OPENAI_VIDEOS,
            path=create,
            encoding=encoding,
            renames=renames,
        ),
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_RETRIEVE,
            shape=MEDIA_SHAPE_OPENAI_VIDEOS,
            path=retrieve,
        ),
    ]
    if content is not None:
        surfaces.append(
            MediaSurface(
                operation=MEDIA_OPERATION_VIDEO_CONTENT,
                shape=MEDIA_SHAPE_OPENAI_VIDEOS,
                path=content,
                query=content_query,
            )
        )
    elif content_fallback is not None:
        surfaces.append(
            MediaSurface(
                operation=MEDIA_OPERATION_VIDEO_CONTENT,
                shape=MEDIA_SHAPE_OPENAI_VIDEOS,
                path=content_fallback,
                only_without_url=True,
            )
        )
    if delete is not None:
        surfaces.append(
            MediaSurface(
                operation=MEDIA_OPERATION_VIDEO_DELETE,
                shape=MEDIA_SHAPE_OPENAI_VIDEOS,
                path=delete,
            )
        )
    return tuple(surfaces)


#: 7.67.0: the media endpoints a custom (hand-configured) provider may say it
#: serves, in the card's order. Each is OpenAI's own endpoint at its default
#: path, joined onto the provider's base URL; ``video`` is the job shape of
#: ``video_surfaces()`` (create + retrieve; the finished file is read from the
#: URL the host's retrieve answer carries -- and, since 7.95.0, from OpenAI's
#: own ``videos/{id}/content`` when that answer carries none). Declared by the
#: operator, like the chat ``surfaces`` beside it -- only they know what their
#: gateway fronts.
CUSTOM_MEDIA_VIDEO = "video"
#: Where OpenAI's ``/videos`` API serves a finished file: what a custom
#: provider's ``video`` box is asked for when its retrieve answer has no URL.
CUSTOM_VIDEO_CONTENT_FALLBACK = "videos/{id}/content"
CUSTOM_MEDIA_OPERATIONS: tuple[str, ...] = (
    MEDIA_OPERATION_IMAGE_GENERATE,
    MEDIA_OPERATION_IMAGE_EDIT,
    MEDIA_OPERATION_IMAGE_VARIATION,
    MEDIA_OPERATION_SPEECH,
    MEDIA_OPERATION_TRANSCRIBE,
    MEDIA_OPERATION_TRANSLATE,
    CUSTOM_MEDIA_VIDEO,
    MEDIA_OPERATION_VIDEO_EDIT,
    MEDIA_OPERATION_OCR,
    MEDIA_OPERATION_MUSIC_GENERATE,
    MEDIA_OPERATION_SFX_GENERATE,
)


def custom_media_surfaces(
    operations: tuple[str, ...],
    encodings: Mapping[str, str] | None = None,
) -> tuple[MediaSurface, ...]:
    """The surfaces a custom provider's declared operations stand for.

    Canonical order whatever order they were declared in; a name outside
    ``CUSTOM_MEDIA_OPERATIONS`` stands for nothing (the registry refuses one
    an operator submits). Nothing declared is ``()``: the custom provider
    every earlier release built, skipped uncharged by every media rail.
    """

    encoding_map = dict(encodings) if encodings else {}
    surfaces: list[MediaSurface] = []
    for operation in CUSTOM_MEDIA_OPERATIONS:
        if operation not in operations:
            continue
        encoding = encoding_map.get(operation)
        if operation == MEDIA_OPERATION_IMAGE_GENERATE:
            surfaces.append(image_generation_surface(encoding=encoding))
        elif operation == MEDIA_OPERATION_IMAGE_EDIT:
            surfaces.append(image_edit_surface(encoding=encoding))
        elif operation == MEDIA_OPERATION_IMAGE_VARIATION:
            surfaces.append(image_variation_surface())
        elif operation == MEDIA_OPERATION_SPEECH:
            surfaces.append(speech_surface(encoding=encoding))
        elif operation == MEDIA_OPERATION_TRANSCRIBE:
            surfaces.append(transcription_surface(encoding=encoding))
        elif operation == MEDIA_OPERATION_TRANSLATE:
            surfaces.append(translation_surface(encoding=encoding))
        elif operation == MEDIA_OPERATION_VIDEO_EDIT:
            surfaces.append(
                MediaSurface(
                    operation=MEDIA_OPERATION_VIDEO_EDIT,
                    shape=MEDIA_SHAPE_OPENAI_VIDEOS,
                    path="videos/edits",
                    encoding=encoding,
                )
            )
        elif operation == MEDIA_OPERATION_OCR:
            surfaces.append(ocr_surface(encoding=encoding or MEDIA_ENCODING_JSON))
        elif operation == MEDIA_OPERATION_MUSIC_GENERATE:
            surfaces.append(
                music_generation_surface(encoding=encoding or MEDIA_ENCODING_JSON)
            )
        elif operation == MEDIA_OPERATION_SFX_GENERATE:
            surfaces.append(
                sfx_generation_surface(encoding=encoding or MEDIA_ENCODING_JSON)
            )
        else:
            surfaces.extend(
                video_surfaces(
                    encoding=encoding,
                    content_fallback=CUSTOM_VIDEO_CONTENT_FALLBACK,
                )
            )
    return tuple(surfaces)


def job_path(path: str, job_id: str) -> str:
    """``path`` with ``{id}`` replaced by the URL-quoted upstream job id."""

    if "{raw_id}" in path:
        return path.replace("{raw_id}", quote(job_id.lstrip("/"), safe="/"))
    if path.endswith("/v1beta/{id}"):
        cleaned = job_id.lstrip("/")
        if "/" in cleaned:
            return path.replace("{id}", quote(cleaned, safe="/"))
        return path.replace("{id}", f"operations/{quote(cleaned, safe='')}")
    if path.endswith("operations/{id}"):
        cleaned = job_id.lstrip("/")
        if cleaned.startswith("operations/"):
            cleaned = cleaned.removeprefix("operations/")
        return path.replace("{id}", quote(cleaned, safe="/"))
    if path.endswith("files/{id}:download"):
        cleaned = job_id.lstrip("/")
        if cleaned.startswith("files/"):
            cleaned = cleaned.removeprefix("files/")
        return path.replace("{id}", quote(cleaned, safe=""))
    return path.replace("{id}", quote(job_id, safe=""))


def model_path(path: str, model: str) -> str:
    """``path`` with ``{model}`` replaced by the URL-quoted provider model id."""

    return path.replace("{model}", quote(model, safe=""))


def surface_key(surface: MediaSurface) -> str:
    """Stable identifier for ``surface`` (``surface_id`` when set, else ``shape``)."""

    return surface.surface_id or surface.shape


def surfaces_for(
    surfaces: tuple[MediaSurface, ...], operation: str
) -> tuple[MediaSurface, ...]:
    """All declared surfaces serving ``operation``, in declaration order."""

    return tuple(surface for surface in surfaces if surface.operation == operation)


_OPERATION_FALLBACKS: dict[str, str] = {
    MEDIA_OPERATION_IMAGE_VARIATION: MEDIA_OPERATION_IMAGE_EDIT,
    MEDIA_OPERATION_VIDEO_EDIT: MEDIA_OPERATION_VIDEO_CREATE,
}


def fallback_operation_for(operation: str) -> str | None:
    """Return the parent fallback operation for ``operation``, if any."""

    return _OPERATION_FALLBACKS.get(operation)


def effective_surfaces_for(
    surfaces: tuple[MediaSurface, ...], operation: str
) -> tuple[MediaSurface, ...]:
    """Surfaces for ``operation``, falling back to edit/create peers when undeclared."""

    direct = surfaces_for(surfaces, operation)
    if direct:
        return direct
    fallback_op = _OPERATION_FALLBACKS.get(operation)
    if fallback_op is not None:
        return surfaces_for(surfaces, fallback_op)
    return ()


def surface_for(
    surfaces: tuple[MediaSurface, ...], operation: str
) -> MediaSurface | None:
    """The first declared surface serving ``operation``, or ``None``."""

    for surface in surfaces:
        if surface.operation == operation:
            return surface
    return None


def media_url(base_url: str, path: str) -> str:
    """Join a surface path onto a provider's base URL."""

    if path.startswith(("https://", "http://")):
        return path
    return f"{base_url.rstrip('/')}/{path.lstrip('/')}"
