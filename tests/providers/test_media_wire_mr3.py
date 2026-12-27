"""Regression tests for PR-MR-3 media wire payload, translation, and cleanup fixes.

Covers M-11..M-14, M-16..M-20, M-26..M-28, and M-31..M-34.
"""

import asyncio
import base64
import hashlib
import io
import json
import tempfile
from collections.abc import AsyncIterator
from typing import Any, cast

import httpx
import pytest
from fastapi.testclient import TestClient

from my_claude_code.api.media_capture import (
    MediaCapture,
    MediaPricing,
    openai_media_protocol,
)
from my_claude_code.api.media_routes import _stream_body, _StreamObserver
from my_claude_code.api.media_video_routes import _video_cost
from my_claude_code.api.raw_diagnostics import DOOR_MEDIA, door_for_row
from my_claude_code.application.media.endpoint_ladder import (
    MediaEndpointCandidate,
    ResolvedMediaEndpointLadder,
)
from my_claude_code.application.media.executor import MediaExecutor
from my_claude_code.application.media.request import (
    MediaAttempt,
    MediaPlan,
    MediaRail,
    MediaRequest,
    MediaResponse,
    MediaUpload,
)
from my_claude_code.application.media_cost import MediaUsage
from my_claude_code.application.routing import ResolvedModel
from my_claude_code.config.media_surfaces import (
    MEDIA_ENCODING_JSON,
    MEDIA_ENCODING_MULTIPART,
    MEDIA_OPERATION_IMAGE_EDIT,
    MEDIA_OPERATION_IMAGE_GENERATE,
    MEDIA_OPERATION_OCR,
    MEDIA_OPERATION_TRANSCRIBE,
    MEDIA_OPERATION_VIDEO_EDIT,
    MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE,
    MEDIA_SHAPE_GEMINI_PREDICT_IMAGE,
    MEDIA_SHAPE_NIM_RIVA_GRPC,
    MEDIA_SHAPE_OPENAI_IMAGES,
    MEDIA_SHAPE_OPENAI_TRANSCRIPTIONS,
    MEDIA_SHAPE_OPENROUTER_CHAT_IMAGE,
    MediaSurface,
)
from my_claude_code.config.reasoning import ReasoningPreference
from my_claude_code.config.settings import Settings
from my_claude_code.core.gemini_api.media import image_ask
from my_claude_code.core.gemini_api.models import GeminiGenerateContentRequest
from my_claude_code.core.media_outputs import MediaOutputs
from my_claude_code.core.media_store import extension_for
from my_claude_code.core.mistral_media import parse_image_tool_answer
from my_claude_code.core.ocr_media import parse_gemini_ocr_answer
from my_claude_code.core.openai_images import sniff_image_mime
from my_claude_code.core.openai_transcriptions import parse_transcription_stream
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.failure_policy import ExecutionFailure, FailureKind
from my_claude_code.providers.media import adapters as adapters_module
from my_claude_code.providers.media import leaf as leaf_module
from my_claude_code.providers.media.leaf import MediaLeaf
from my_claude_code.providers.media.recovery import _nearest_enum_value
from my_claude_code.providers.media.registry import MediaRegistry
from my_claude_code.providers.media.translation import (
    data_uris_to_uploads,
    translate_size_and_aspect,
    uploads_to_data_uris,
)
from my_claude_code.providers.nvidia_nim.voice import transcribe_riva_bytes
from my_claude_code.providers.rate_limit import ProviderRateLimiter
from tests.api.support import create_test_app

PNG = b"\x89PNG\r\n\x1a\n" + b"\x07" * 32
MASK = b"\x89PNG\r\n\x1a\n" + b"\x08" * 32
WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 28


def _limiter() -> ProviderRateLimiter:
    return ProviderRateLimiter(
        rate_limit=100,
        rate_window=1,
        max_concurrency=4,
        max_retries=0,
        backoff_base_seconds=0.0,
        backoff_max_seconds=0.0,
        backoff_jitter_seconds=0.0,
    )


def _upload(field: str, data: bytes, content_type: str = "image/png") -> MediaUpload:
    return MediaUpload(
        field=field,
        filename=f"{field}.bin",
        content_type=content_type,
        size=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        file=io.BytesIO(data),
    )


def _attempt(
    operation: str,
    rail: MediaRail,
    body: dict[str, Any],
    *,
    uploads: tuple[MediaUpload, ...] = (),
    multipart: bool = False,
    extras: dict[str, Any] | None = None,
) -> MediaAttempt:
    return MediaAttempt(
        request=MediaRequest(
            operation=operation,
            rail=rail,
            model="prov/m1",
            body=body,
            uploads=uploads,
            multipart=multipart,
            extras=extras or {},
        ),
        resolved=ResolvedModel(
            original_model="prov/m1",
            provider_id="prov",
            provider_model="m1",
            provider_model_ref="prov/m1",
            reasoning_preference=ReasoningPreference.INHERIT,
        ),
    )


# ---------------------------------------------------------------- M-11


def test_m11_openai_json_edits_shape_and_mask_separation() -> None:
    img_up = _upload("image", PNG)
    mask_up = _upload("mask", MASK)
    assert uploads_to_data_uris((img_up,)) == [
        {"image_url": f"data:image/png;base64,{base64.b64encode(PNG).decode()}"}
    ]
    surface = MediaSurface(
        operation=MEDIA_OPERATION_IMAGE_EDIT,
        shape=MEDIA_SHAPE_OPENAI_IMAGES,
        path="images/edits",
        encoding=MEDIA_ENCODING_JSON,
    )
    wire = asyncio.run(
        adapters_module.build_wire_body(
            surface,
            _attempt(
                MEDIA_OPERATION_IMAGE_EDIT,
                MediaRail.IMAGE,
                {"prompt": "edit sky"},
                uploads=(img_up, mask_up),
            ),
        )
    )
    assert wire.encoded is not None
    payload = json.loads(wire.encoded)
    assert payload["images"] == [
        {"image_url": f"data:image/png;base64,{base64.b64encode(PNG).decode()}"}
    ]
    assert payload["mask"] == {
        "image_url": f"data:image/png;base64,{base64.b64encode(MASK).decode()}"
    }


# ---------------------------------------------------------------- M-12


def test_m12_gemini_image_config_preserved_for_native_shapes() -> None:
    req = GeminiGenerateContentRequest.model_validate(
        {
            "contents": [{"role": "user", "parts": [{"text": "a mountain"}]}],
            "generationConfig": {
                "responseModalities": ["IMAGE"],
                "imageConfig": {"aspectRatio": "16:9", "imageSize": "2K"},
            },
        }
    )
    ask = image_ask(req)
    assert ask.extras == {"image_config": {"aspect_ratio": "16:9", "image_size": "2K"}}
    # OpenAI pass-through body remains clean (no image_config leaked).
    assert "image_config" not in ask.body
    assert ask.body["response_format"] == "b64_json"

    native_surface = MediaSurface(
        operation=MEDIA_OPERATION_IMAGE_GENERATE,
        shape=MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE,
        path="models/{model}:generateContent",
        encoding=MEDIA_ENCODING_JSON,
    )
    wire = adapters_module.build_request_body(
        native_surface,
        _attempt(
            MEDIA_OPERATION_IMAGE_GENERATE,
            MediaRail.IMAGE,
            ask.body,
            extras=dict(ask.extras),
        ),
    )
    assert wire.json is not None
    assert wire.json["generationConfig"]["imageConfig"] == {
        "aspectRatio": "16:9",
        "imageSize": "2K",
    }
    assert "forwarded:generationConfig.imageConfig.aspectRatio" in wire.adaptations
    assert "forwarded:generationConfig.imageConfig.imageSize" in wire.adaptations

    predict_surface = MediaSurface(
        operation=MEDIA_OPERATION_IMAGE_GENERATE,
        shape=MEDIA_SHAPE_GEMINI_PREDICT_IMAGE,
        path="models/{model}:predict",
        encoding=MEDIA_ENCODING_JSON,
    )
    p_wire = adapters_module.build_request_body(
        predict_surface,
        _attempt(
            MEDIA_OPERATION_IMAGE_GENERATE,
            MediaRail.IMAGE,
            ask.body,
            extras=dict(ask.extras),
        ),
    )
    assert p_wire.json is not None
    assert p_wire.json["parameters"]["aspectRatio"] == "16:9"

    or_surface = MediaSurface(
        operation=MEDIA_OPERATION_IMAGE_GENERATE,
        shape=MEDIA_SHAPE_OPENROUTER_CHAT_IMAGE,
        path="chat/completions",
        encoding=MEDIA_ENCODING_JSON,
    )
    or_wire = adapters_module.build_request_body(
        or_surface,
        _attempt(
            MEDIA_OPERATION_IMAGE_GENERATE,
            MediaRail.IMAGE,
            ask.body,
            extras=dict(ask.extras),
        ),
    )
    assert or_wire.json is not None
    assert or_wire.json["image_config"] == {
        "aspect_ratio": "16:9",
        "image_size": "2K",
    }


# ---------------------------------------------------------------- M-13


def test_m13_nearest_enum_value_never_returns_arbitrary_first() -> None:
    assert _nearest_enum_value("800x600", ("1024x1024", "1792x1024")) is None
    assert _nearest_enum_value("unknown-style", ("vivid", "natural")) is None
    assert _nearest_enum_value("VIVID", ("vivid", "natural")) == "vivid"
    assert _nearest_enum_value(6, ("4", "8", "12")) == "4"


# ---------------------------------------------------------------- M-14


def test_m14_parse_gemini_ocr_answer_filters_thought_parts() -> None:
    raw = json.dumps(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "internal chain of thought", "thought": True},
                            {"text": "# Clean OCR Title"},
                        ]
                    }
                }
            ]
        }
    ).encode("utf-8")
    parsed = parse_gemini_ocr_answer(raw)
    assert parsed.text == "# Clean OCR Title"
    assert "internal chain" not in parsed.text


# ---------------------------------------------------------------- M-16


def test_m16_riva_grpc_as_second_ladder_candidate_dispatches_grpc(monkeypatch) -> None:
    http_surface = MediaSurface(
        operation=MEDIA_OPERATION_TRANSCRIBE,
        shape=MEDIA_SHAPE_OPENAI_TRANSCRIPTIONS,
        path="audio/transcriptions",
        encoding=MEDIA_ENCODING_MULTIPART,
    )
    riva_surface = MediaSurface(
        operation=MEDIA_OPERATION_TRANSCRIBE,
        shape=MEDIA_SHAPE_NIM_RIVA_GRPC,
        path="audio/transcriptions",
        encoding=MEDIA_ENCODING_MULTIPART,
    )
    calls: list[str] = []

    def fake_handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"http:{request.url}")
        return httpx.Response(404, json={"error": {"message": "not found"}})

    def fake_riva(
        audio_bytes: bytes,
        *,
        model: str,
        api_key: str,
        language: str | None = None,
        response_format: str = "json",
    ) -> tuple[bytes, str]:
        calls.append(f"riva:{model}:{response_format}")
        return b'{"text":"from riva"}', "application/json"

    monkeypatch.setattr(leaf_module, "transcribe_riva_bytes", fake_riva)

    def fake_ladder(
        model_ref: str, operation: str, surfaces: tuple[MediaSurface, ...]
    ) -> ResolvedMediaEndpointLadder:
        c1 = MediaEndpointCandidate(
            surface=http_surface,
            source="provider_default",
            detail="first",
        )
        c2 = MediaEndpointCandidate(
            surface=riva_surface,
            source="provider_default",
            detail="second",
        )
        return ResolvedMediaEndpointLadder(
            model_ref=model_ref,
            operation=operation,
            candidates=(c1, c2),
            winner=c1,
        )

    leaf = MediaLeaf(
        provider_id="prov",
        config=ProviderConfig(api_key="k", base_url="https://api.example.invalid/v1"),
        surfaces=(http_surface, riva_surface),
        rate_limiter=_limiter(),
        transport=httpx.MockTransport(fake_handler),
        endpoint_ladder=fake_ladder,
    )
    chunk = asyncio.run(
        leaf.execute(
            _attempt(
                MEDIA_OPERATION_TRANSCRIBE,
                MediaRail.ASR,
                {},
                uploads=(_upload("file", WAV, "audio/wav"),),
            )
        ).__anext__()
    )
    assert isinstance(chunk, MediaResponse)
    assert json.loads(chunk.body) == {"text": "from riva"}
    assert len(calls) == 2
    assert calls[0].startswith("http:")
    assert calls[1] == "riva:m1:json"


# ---------------------------------------------------------------- M-18


def test_m18_decoded_spooled_uploads_closed_after_send(monkeypatch) -> None:
    created_files: list[tempfile.SpooledTemporaryFile[bytes]] = []
    real_spool = tempfile.SpooledTemporaryFile

    def tracking_spool(*args: Any, **kwargs: Any):
        f = real_spool(*args, **kwargs)
        created_files.append(f)
        return f

    monkeypatch.setattr(
        "my_claude_code.providers.media.translation.tempfile.SpooledTemporaryFile",
        tracking_spool,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["content-type"].startswith("multipart/form-data")
        assert b"edit" in request.content
        return httpx.Response(200, json={"created": 1, "data": [{"b64_json": "AAAA"}]})

    surface = MediaSurface(
        operation=MEDIA_OPERATION_IMAGE_EDIT,
        shape=MEDIA_SHAPE_OPENAI_IMAGES,
        path="images/edits",
        encoding=MEDIA_ENCODING_MULTIPART,
    )
    leaf = MediaLeaf(
        provider_id="prov",
        config=ProviderConfig(api_key="k", base_url="https://api.example.invalid/v1"),
        surfaces=(surface,),
        rate_limiter=_limiter(),
        transport=httpx.MockTransport(handler),
    )
    b64 = base64.b64encode(PNG).decode()
    chunk = asyncio.run(
        leaf.execute(
            _attempt(
                MEDIA_OPERATION_IMAGE_EDIT,
                MediaRail.IMAGE,
                {
                    "prompt": "edit",
                    "images": [{"image_url": f"data:image/png;base64,{b64}"}],
                },
            )
        ).__anext__()
    )
    assert isinstance(chunk, MediaResponse)
    assert len(created_files) == 1
    assert created_files[0].closed


# ---------------------------------------------------------------- M-19


def test_m19_translate_size_and_aspect_records_drops() -> None:
    out1, _adapt1, nf1 = translate_size_and_aspect(
        {"size": "1024x1024", "aspect_ratio": "16:9"},
        target_fields=("aspect_ratio",),
    )
    assert out1 == {"aspect_ratio": "16:9"}
    assert "size" in nf1

    out2, _adapt2, nf2 = translate_size_and_aspect(
        {"aspect_ratio": "16:9", "resolution": "4k"},
        target_fields=("size",),
    )
    assert out2 == {"size": "1792x1024"}
    assert "resolution" in nf2

    out3, adapt3, nf3 = translate_size_and_aspect(
        {"aspect_ratio": "5:4", "resolution": "4k"},
        target_fields=("size",),
        approximate=True,
    )
    assert "size" in out3
    assert any(a.startswith("approx:") for a in adapt3)
    assert "resolution" in nf3

    _out4, _adapt4, nf4 = translate_size_and_aspect(
        {"size": "1000x800", "resolution": "4k"},
        target_fields=("aspect_ratio",),
        approximate=True,
    )
    assert "resolution" in nf4


# ---------------------------------------------------------------- M-20


def test_m20_transcription_json_reencoding_converts_form_values() -> None:
    surface = MediaSurface(
        operation=MEDIA_OPERATION_TRANSCRIBE,
        shape=MEDIA_SHAPE_OPENAI_TRANSCRIPTIONS,
        path="audio/transcriptions",
        encoding=MEDIA_ENCODING_JSON,
    )
    wire = asyncio.run(
        adapters_module.build_wire_body(
            surface,
            _attempt(
                MEDIA_OPERATION_TRANSCRIBE,
                MediaRail.ASR,
                {"temperature": "0.2", "prompt": "0.5", "verbose": "true"},
                uploads=(_upload("file", WAV, "audio/wav"),),
                multipart=True,
            ),
        )
    )
    assert wire.encoded is not None
    payload = json.loads(wire.encoded)
    assert payload["temperature"] == 0.2
    assert payload["prompt"] == "0.5"
    assert payload["verbose"] is True


# ---------------------------------------------------------------- M-26


def test_m26_stream_observer_bounded_and_sse_error_detection() -> None:
    # 2 MiB binary audio containing literal "event: error" must not retain 2 MiB or fail.
    observer = _StreamObserver(is_sse=False)
    chunk = b"\x00" * 1024 + b"event: error" + b"\x00" * (2 * 1024 * 1024)
    observer.feed(chunk)
    seen = observer.finish()
    assert len(seen) <= 4096
    assert observer.saw_error_event is False

    # SSE transcript containing "event: error" inside JSON data must NOT trigger error.
    sse_ok = _StreamObserver(is_sse=True)
    sse_ok.feed(b'data: {"delta":"log said event: error"}\n\n')
    sse_ok.finish()
    assert sse_ok.saw_error_event is False

    # Real SSE event: error frame split across chunk boundaries MUST trigger error.
    sse_err = _StreamObserver(is_sse=True)
    sse_err.feed(b'data: {"delta":"hi"}\n\nevent: ')
    sse_err.feed(b'error\ndata: {"message":"boom"}\n\n')
    sse_err.finish()
    assert sse_err.saw_error_event is True

    # SSE speech stream skips huge audio deltas while retaining *.done usage.
    speech_obs = _StreamObserver(is_sse=True, speech_sse=True)
    huge_delta = (
        b'data: {"type":"speech.audio.delta","audio":"' + b"A" * 200_000 + b'"}\n\n'
    )
    speech_obs.feed(huge_delta)
    speech_obs.feed(
        b'data: {"type":"speech.audio.done","usage":{"output_tokens":9}}\n\n'
    )
    kept = speech_obs.finish()
    assert len(kept) < 1024
    assert b"speech.audio.done" in kept


def test_m26_stream_body_end_to_end_audio_not_flagged_as_error() -> None:
    captured_status: list[str] = []

    class FakeCapture:
        async def finish(
            self, status: str, error: BaseException | None = None, outputs: Any = None
        ) -> None:
            captured_status.append(status)

    async def noop() -> None:
        return None

    async def empty_stream() -> AsyncIterator[MediaResponse]:
        if False:
            yield  # pragma: no cover

    first = MediaResponse(
        status_code=200,
        content_type="audio/mpeg",
        body=b"event: error" + b"\x11" * 10000,
    )

    async def drain() -> bytes:
        parts = [
            chunk
            async for chunk in _stream_body(
                first,
                empty_stream(),
                cast(MediaCapture, FakeCapture()),
                noop,
                lambda _b: MediaOutputs(),
            )
        ]
        return b"".join(parts)

    out = asyncio.run(drain())
    assert len(out) == len(first.body)
    assert captured_status == ["success"]


# ---------------------------------------------------------------- M-27


def test_m27_case_insensitive_multipart_header(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    settings = Settings.model_validate(
        {
            "TOGETHER_API_KEY": "tg-" + "b" * 40,
            "MODEL_ASR": "together/openai/whisper-large-v3",
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"text": "ok"})

    registry = MediaRegistry(transport=httpx.MockTransport(handler))
    with TestClient(create_test_app(settings, media=registry)) as client:
        boundary = "abc123"
        body = (
            (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="file"; filename="a.wav"\r\n'
                "Content-Type: audio/wav\r\n\r\n"
            ).encode()
            + WAV
            + f"\r\n--{boundary}--\r\n".encode()
        )
        resp = client.post(
            "/v1/audio/transcriptions",
            content=body,
            headers={"Content-Type": f"Multipart/Form-Data; boundary={boundary}"},
        )
    assert resp.status_code == 200, resp.text
    assert resp.json()["text"] == "ok"


# ---------------------------------------------------------------- M-28


def test_m28_mistral_ignores_bare_id_and_reads_list_content_inline() -> None:
    b64 = base64.b64encode(PNG).decode()
    raw_bad_id = json.dumps(
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_123456",
                                "type": "function",
                                "function": {
                                    "name": "other",
                                    "arguments": json.dumps(
                                        {"id": "not_a_file_id_123"}
                                    ),
                                },
                            }
                        ],
                    }
                }
            ]
        }
    ).encode()
    with pytest.raises(ValueError):
        parse_image_tool_answer(raw_bad_id)

    raw_list_inline = json.dumps(
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64}"},
                            }
                        ],
                    }
                }
            ]
        }
    ).encode()
    parsed = parse_image_tool_answer(raw_list_inline)
    assert parsed.inline_bytes == PNG


# ---------------------------------------------------------------- M-31


def test_m31_media_store_extensions_and_image_mime_sniff() -> None:
    assert extension_for("image/avif") == "avif"
    assert extension_for("image/svg+xml") == "svg"
    assert extension_for("audio/mp4") == "m4a"
    assert extension_for("audio/m4a") == "m4a"
    assert extension_for("audio/webm") == "webm"
    assert extension_for("video/quicktime") == "mov"
    assert extension_for("application/pdf") == "pdf"

    assert sniff_image_mime(b"\x00\x00\x00\x1cftypavif\x00\x00\x00\x00") == "image/avif"
    assert sniff_image_mime(b"\x00\x00\x00\x1cftypheic\x00\x00\x00\x00") == "image/heic"
    assert sniff_image_mime(b"II*\x00\x08\x00\x00\x00") == "image/tiff"
    assert sniff_image_mime(b"MM\x00*\x00\x00\x00\x08") == "image/tiff"


# ---------------------------------------------------------------- M-32


def test_m32_ocr_protocol_label() -> None:
    assert openai_media_protocol(MEDIA_OPERATION_OCR) == "ocr"
    assert door_for_row({"protocol": "ocr"}) == DOOR_MEDIA


# ---------------------------------------------------------------- M-33


@pytest.mark.parametrize("bad_fmt", ["srt", "vtt", "verbose_json", "diarized_json"])
def test_m33_riva_rejects_unsupported_response_format(bad_fmt: str) -> None:
    with pytest.raises(ExecutionFailure) as exc_info:
        transcribe_riva_bytes(
            WAV,
            model="nvidia/parakeet-ctc-1.1b-asr",
            api_key="nvapi-test",
            response_format=bad_fmt,
        )
    assert exc_info.value.kind == FailureKind.INVALID_REQUEST
    assert exc_info.value.status_code == 400
    assert bad_fmt in exc_info.value.message


# ---------------------------------------------------------------- M-34


def test_m34_video_cost_op_tokens_and_transcription_duration_and_strict_b64(
    monkeypatch,
) -> None:
    # (a) _video_cost passes job operation and usage tokens.
    seen_usages: list[MediaUsage] = []

    def fake_price(
        pricing: MediaPricing,
        provider: str,
        model: str,
        usage: MediaUsage,
        reported: float | None,
    ) -> tuple[float, str]:
        seen_usages.append(usage)
        return 0.42, "reported"

    monkeypatch.setattr(
        "my_claude_code.api.media_video_routes.price_media_row", fake_price
    )
    pricing = MediaPricing(enabled=True, mode="auto", litellm_enabled=False)
    job = {
        "provider": "prov",
        "model": "m1",
        "operation": MEDIA_OPERATION_VIDEO_EDIT,
        "usage_json": json.dumps({"input_tokens": 11, "output_tokens": 22}),
    }
    cost = asyncio.run(_video_cost(pricing, job, 5.0))
    assert cost == (0.42, "reported")
    assert seen_usages[0].operation == MEDIA_OPERATION_VIDEO_EDIT
    assert seen_usages[0].tokens_in == 11
    assert seen_usages[0].tokens_out == 22
    assert seen_usages[0].output_video_seconds == 5.0

    # (c) parse_transcription_stream reads top-level duration on *.done.
    sse = b'data: {"type":"transcript.text.done","text":"hello","duration":4.25}\n\n'
    outputs = parse_transcription_stream(sse)
    assert outputs.text == "hello"
    assert outputs.input_audio_seconds == 4.25

    # (d) data_uris_to_uploads accepts custom field and strictly validates base64.
    b64 = base64.b64encode(PNG).decode()
    uploads = data_uris_to_uploads(
        [
            {"image_url": "data:image/png;base64,!!!NOT_BASE64!!!"},
            {"image_url": f"data:image/png;base64,{b64}"},
        ],
        field="mask",
    )
    try:
        assert len(uploads) == 1
        assert uploads[0].field == "mask"
        assert uploads[0].filename == "mask_1.png"
    finally:
        for u in uploads:
            u.file.close()


def test_m34_executor_updates_held_stream_on_retry() -> None:
    closed: list[str] = []
    calls = 0

    class FakeStream:
        def __init__(self, label: str, *, fail: bool = False) -> None:
            self._label = label
            self._fail = fail
            self._done = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._fail:
                raise ExecutionFailure(
                    kind=FailureKind.UPSTREAM,
                    status_code=500,
                    message="transient",
                    retryable=True,
                )
            if self._done:
                raise StopAsyncIteration
            self._done = True
            return MediaResponse(
                status_code=200,
                content_type="application/json",
                body=b'{"ok":true}',
            )

        async def aclose(self) -> None:
            closed.append(self._label)

    class FakeProvider:
        credential_label = "k0"

        def supports(self, _request: MediaRequest) -> bool:
            return True

        def throttle_remaining(self, _model: str) -> float:
            return 0.0

        def preflight(self, _attempt: MediaAttempt) -> None:
            return None

        def execute(self, attempt: MediaAttempt, *, request_id: str | None = None):
            nonlocal calls
            calls += 1
            if calls == 1:
                return FakeStream("s1", fail=True)
            return FakeStream("s2", fail=False)

    def resolver(provider_id: str):
        return FakeProvider()

    executor = MediaExecutor(
        cast(Any, resolver),
        retry_first="retry_once",
    )
    attempt = _attempt(MEDIA_OPERATION_IMAGE_GENERATE, MediaRail.IMAGE, {"prompt": "p"})
    plan = MediaPlan(attempts=(attempt,))

    async def run() -> list[str]:
        stream = executor.execute(plan, request_id="r-held")
        held_ref = stream._held
        # Consume through retry; held_ref[0] should transition to s2 and close cleanly.
        seen_labels: list[str] = []
        async for chunk in stream:
            assert isinstance(chunk, MediaResponse)
            seen_labels.append("ok")
        await stream.aclose()
        assert held_ref[0] is None
        return seen_labels

    assert asyncio.run(run()) == ["ok"]
    assert closed == ["s1", "s2"]
    assert calls == 2
