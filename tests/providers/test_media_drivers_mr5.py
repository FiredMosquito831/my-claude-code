"""Tests for PR-MR-5: declarative media_drivers registry, openrouter_images, ref_frame_mode & adaptation report."""

import ast
import asyncio
import base64
import io
import json
import socket
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from my_claude_code.api.media_capture import MediaCapture
from my_claude_code.application.media.request import (
    MediaAttempt,
    MediaRail,
    MediaRequest,
    MediaUpload,
)
from my_claude_code.application.route_health import RouteHealthRegistry
from my_claude_code.application.routing import ResolvedModel
from my_claude_code.config import media_drivers, media_surfaces
from my_claude_code.config.media_drivers import (
    MEDIA_DRIVERS,
    MediaDriverSpec,
    driver_spec_for_shape,
    extract_dotted_path,
    poll_host_allowed,
)
from my_claude_code.config.media_overrides import (
    MediaOperationOverride,
    MediaOverridesDocument,
    MediaPolicyOverride,
    reset_media_overrides_cache,
    save_media_overrides,
)
from my_claude_code.config.media_surfaces import (
    MEDIA_OPERATION_IMAGE_EDIT,
    MEDIA_OPERATION_IMAGE_GENERATE,
    MEDIA_OPERATION_OCR,
    MEDIA_OPERATION_SPEECH,
    MEDIA_OPERATION_TRANSCRIBE,
    MEDIA_OPERATION_TRANSLATE,
    MEDIA_OPERATION_VIDEO_CREATE,
    MEDIA_OPERATION_VIDEO_RETRIEVE,
    MEDIA_SHAPE_AGNES_ASYNC,
    MEDIA_SHAPE_OPENROUTER_CHAT_IMAGE,
    MEDIA_SHAPE_OPENROUTER_IMAGES,
    MEDIA_SHAPES,
    agnes_video_surfaces,
    gemini_generate_content_image_surface,
    gemini_ocr_surface,
    gemini_predict_image_surface,
    gemini_speech_surface,
    gemini_transcription_surface,
    gemini_translation_surface,
    gemini_veo_lro_surfaces,
    image_generation_surface,
    mistral_image_tool_surface,
    ocr_surface,
    openrouter_image_generation_surface,
    openrouter_images_edit_surface,
    speech_surface,
    transcription_surface,
    video_surfaces,
    vision_ocr_chat_surface,
)
from my_claude_code.config.provider_catalog import PROVIDER_CATALOG
from my_claude_code.config.reasoning import ReasoningPreference
from my_claude_code.config.settings import Settings
from my_claude_code.core.failures import ExecutionFailure
from my_claude_code.core.media_outputs import (
    MediaOutputs,
    build_adaptation_report,
)
from my_claude_code.core.openrouter_media import (
    OpenRouterAnswerError,
    openrouter_images_request,
    parse_openrouter_images_answer,
)
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.media import adapters as media_adapters
from my_claude_code.providers.media.adapters import build_request_body, build_wire_body
from my_claude_code.providers.media.jobs import PinnedMediaClient
from my_claude_code.providers.media.leaf import MediaLeaf, validate_optional_job_url
from my_claude_code.providers.media.recovery import apply_media_preflight
from my_claude_code.providers.media.registry import MediaRegistry
from my_claude_code.providers.rate_limit import ProviderRateLimiter
from tests.api.support import create_test_app

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
PNG_B64 = base64.b64encode(PNG).decode("ascii")
PNG_DATA_URI = f"data:image/png;base64,{PNG_B64}"
TOKEN = "sk-test-auth-token-123456"
TEST_KEY = "sk-or-test-key-000000000000"


def _resolved(provider_id: str, model: str) -> ResolvedModel:
    ref = f"{provider_id}/{model}"
    return ResolvedModel(
        original_model=ref,
        provider_id=provider_id,
        provider_model=model,
        provider_model_ref=ref,
        reasoning_preference=ReasoningPreference.INHERIT,
    )


def _upload(
    field: str = "file",
    filename: str = "sample.bin",
    content_type: str = "image/png",
    data: bytes = PNG,
) -> MediaUpload:
    return MediaUpload(
        field=field,
        filename=filename,
        content_type=content_type,
        size=len(data),
        sha256="deadbeef",
        file=io.BytesIO(data),
    )


def _public_resolve(host: str, port: int) -> list[tuple[Any, ...]]:
    return [
        (
            socket.AF_INET,
            socket.SOCK_STREAM,
            socket.IPPROTO_TCP,
            "",
            ("93.184.216.34", port),
        )
    ]


def _metadata_resolve(host: str, port: int) -> list[tuple[Any, ...]]:
    return [
        (
            socket.AF_INET,
            socket.SOCK_STREAM,
            socket.IPPROTO_TCP,
            "",
            ("169.254.169.254", port),
        )
    ]


def _config(base_url: str, api_key: str = TEST_KEY) -> ProviderConfig:
    return ProviderConfig(
        api_key=api_key,
        base_url=base_url,
        http_connect_timeout=5.0,
        http_read_timeout=5.0,
        http_write_timeout=5.0,
    )


def _limiter() -> ProviderRateLimiter:
    return ProviderRateLimiter(
        rate_limit=0,
        rate_window=1.0,
        max_concurrency=2,
        max_retries=0,
        backoff_base_seconds=0.01,
        backoff_max_seconds=0.01,
        backoff_jitter_seconds=0.0,
    )


# ---------------------------------------------------------- registry invariants


def test_media_drivers_covers_all_media_shape_constants() -> None:
    shape_constants = {
        value
        for name, value in vars(media_surfaces).items()
        if name.startswith("MEDIA_SHAPE_") and isinstance(value, str)
    }
    assert shape_constants == set(MEDIA_SHAPES)
    assert set(MEDIA_DRIVERS.keys()) == shape_constants
    for shape in shape_constants:
        spec = driver_spec_for_shape(shape)
        assert isinstance(spec, MediaDriverSpec)
        assert spec.driver_id == shape
        assert spec.max_redirect_hops >= 0
    assert driver_spec_for_shape("nonexistent_shape") is None
    assert MEDIA_SHAPE_OPENROUTER_IMAGES in MEDIA_DRIVERS
    assert MEDIA_DRIVERS[MEDIA_SHAPE_OPENROUTER_IMAGES].protocol_mode == "sync_json"
    assert MEDIA_DRIVERS[MEDIA_SHAPE_OPENROUTER_IMAGES].auth_mode == "bearer"


def test_media_drivers_module_has_zero_eval_or_exec_and_stays_in_config() -> None:
    source = Path(media_drivers.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {"eval", "exec", "__import__"}
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("my_claude_code.providers")
            assert not node.module.startswith("my_claude_code.application")
            assert not node.module.startswith("my_claude_code.core")
            assert not node.module.startswith("my_claude_code.api")


def test_extract_dotted_path_safe_traversal() -> None:
    payload = {
        "choices": [
            {"message": {"content": "ok", "images": [{"url": "https://a.test/1.png"}]}}
        ],
        "nested": {"value": 0, "flag": False},
        "text": "abc",
    }
    assert extract_dotted_path(payload, "choices.0.message.content") == "ok"
    assert (
        extract_dotted_path(payload, "choices.0.message.images.0.url")
        == "https://a.test/1.png"
    )
    assert extract_dotted_path(payload, "nested.value") == 0
    assert extract_dotted_path(payload, "nested.flag") is False
    assert extract_dotted_path(payload, "choices.99.message") is None
    assert extract_dotted_path(payload, "choices.-1.message") is None
    assert extract_dotted_path(payload, "choices.foo.message") is None
    assert extract_dotted_path(payload, "text.0") is None
    assert extract_dotted_path(payload, "") is None
    assert extract_dotted_path(payload, "choices..0") is None
    assert extract_dotted_path(payload, "missing.key") is None
    assert extract_dotted_path(None, "a.b") is None


def test_poll_host_allowed_dot_bounded_and_ssrf_still_blocks_metadata() -> None:
    spec = MEDIA_DRIVERS[MEDIA_SHAPE_OPENROUTER_IMAGES]
    base = "https://api.example.com/v1"

    assert poll_host_allowed("https://api.example.com/jobs/1", spec, base) is True
    assert poll_host_allowed("https://openrouter.ai/api/v1/jobs/1", spec, base) is True
    assert (
        poll_host_allowed("https://cdn.openrouter.ai/assets/1.png", spec, base) is True
    )
    # Must NOT match lookalike suffix without dot boundary.
    assert (
        poll_host_allowed("https://evilopenrouter.ai/api/v1/jobs/1", spec, base)
        is False
    )
    assert (
        poll_host_allowed("https://user:pass@openrouter.ai/api/v1/jobs/1", spec, base)
        is False
    )
    assert poll_host_allowed("ftp://openrouter.ai/file", spec, base) is False

    agnes_spec = MEDIA_DRIVERS[MEDIA_SHAPE_AGNES_ASYNC]
    assert (
        poll_host_allowed(
            "https://apihub.agnes-ai.com/agnesapi?video_id=1", agnes_spec, base
        )
        is True
    )
    assert (
        poll_host_allowed(
            "https://evilagnes-ai.com/agnesapi?video_id=1", agnes_spec, base
        )
        is False
    )

    # Even when suffix matches, SSRF validation STILL rejects 169.254.169.254!
    async def run_ssrf_checks() -> None:
        # Allowed hostname resolving to metadata IP (DNS rebind) MUST be rejected.
        dropped = await validate_optional_job_url(
            "https://apihub.agnes-ai.com/agnesapi?video_id=1",
            trusted_origin=base,
            resolve_host=_metadata_resolve,
            provider_id="agnes",
            field="poll_url",
            driver_spec=agnes_spec,
        )
        assert dropped is None

        # Non-matching lookalike hostname resolving to public IP MUST also be rejected.
        dropped_lookalike = await validate_optional_job_url(
            "https://evilagnes-ai.com/agnesapi?video_id=1",
            trusted_origin=base,
            resolve_host=_public_resolve,
            provider_id="agnes",
            field="poll_url",
            driver_spec=agnes_spec,
        )
        assert dropped_lookalike is None

        # Direct PinnedMediaClient.call enforces both suffix and SSRF check.
        def handler(request: httpx.Request) -> httpx.Response:
            raise AssertionError(f"unexpected dial to {request.url}")

        leaf = MediaLeaf(
            provider_id="agnes",
            config=_config("https://apihub.agnes-ai.com/v1"),
            surfaces=agnes_video_surfaces(),
            rate_limiter=_limiter(),
            transport=httpx.MockTransport(handler),
            resolve_host=_metadata_resolve,
        )
        pinned = PinnedMediaClient(
            leaf, key_index=0, state=None, health=RouteHealthRegistry()
        )
        try:
            with pytest.raises(ExecutionFailure) as exc_info:
                await pinned.call(
                    MEDIA_OPERATION_VIDEO_RETRIEVE,
                    "vid_1",
                    model="agnes-video-2.5",
                    request_id="req-1",
                    job_dialect=MEDIA_SHAPE_AGNES_ASYNC,
                    poll_url="https://cdn.agnes-ai.com/status/vid_1",
                )
            assert exc_info.value.status_code == 502
            with pytest.raises(ExecutionFailure) as exc_lookalike:
                await pinned.call(
                    MEDIA_OPERATION_VIDEO_RETRIEVE,
                    "vid_1",
                    model="agnes-video-2.5",
                    request_id="req-2",
                    job_dialect=MEDIA_SHAPE_AGNES_ASYNC,
                    poll_url="https://evilagnes-ai.com/status/vid_1",
                )
            assert exc_lookalike.value.status_code == 502
        finally:
            await leaf.cleanup()

    asyncio.run(run_ssrf_checks())


# ------------------------------------------- golden wire-body equality checks


def test_existing_shapes_wire_bodies_unchanged() -> None:
    img_attempt = MediaAttempt(
        request=MediaRequest(
            operation=MEDIA_OPERATION_IMAGE_GENERATE,
            rail=MediaRail.IMAGE,
            model="openai/img-1",
            body={"prompt": "a red fox", "size": "1024x1024", "n": 1},
        ),
        resolved=_resolved("openai", "img-1"),
    )
    img_wire = build_request_body(image_generation_surface(), img_attempt)
    assert img_wire.json == {
        "prompt": "a red fox",
        "size": "1024x1024",
        "n": 1,
        "model": "img-1",
    }

    speech_attempt = MediaAttempt(
        request=MediaRequest(
            operation=MEDIA_OPERATION_SPEECH,
            rail=MediaRail.TTS,
            model="together/tts-1",
            body={"input": "hello", "voice": "alloy", "response_format": "mp3"},
        ),
        resolved=_resolved("together", "tts-1"),
    )
    speech_wire = build_request_body(speech_surface(), speech_attempt)
    assert speech_wire.json == {
        "input": "hello",
        "voice": "alloy",
        "response_format": "mp3",
        "model": "tts-1",
    }

    asr_attempt = MediaAttempt(
        request=MediaRequest(
            operation=MEDIA_OPERATION_TRANSCRIBE,
            rail=MediaRail.ASR,
            model="groq/whisper",
            body={"language": "en"},
            uploads=(_upload("file", "a.wav", "audio/wav", b"RIFF"),),
        ),
        resolved=_resolved("groq", "whisper"),
    )
    asr_wire = build_request_body(transcription_surface(), asr_attempt)
    assert asr_wire.multipart is not None

    vid_attempt = MediaAttempt(
        request=MediaRequest(
            operation=MEDIA_OPERATION_VIDEO_CREATE,
            rail=MediaRail.VIDEO,
            model="deepinfra/vid-1",
            body={"prompt": "ocean", "seconds": 5},
        ),
        resolved=_resolved("deepinfra", "vid-1"),
    )
    vid_wire = build_request_body(video_surfaces()[0], vid_attempt)
    assert vid_wire.json == {"prompt": "ocean", "seconds": 5, "model": "vid-1"}

    agnes_attempt = MediaAttempt(
        request=MediaRequest(
            operation=MEDIA_OPERATION_VIDEO_CREATE,
            rail=MediaRail.VIDEO,
            model="agnes/agnes-video-2.5",
            body={"prompt": "city", "seconds": 6, "image_url": "https://img/1.png"},
        ),
        resolved=_resolved("agnes", "agnes-video-2.5"),
    )
    agnes_wire = build_request_body(agnes_video_surfaces()[0], agnes_attempt)
    assert agnes_wire.json == {
        "model": "agnes-video-2.5",
        "prompt": "city",
        "seconds": "6",
        "first_frame": "https://img/1.png",
        "mode": "keyframe",
    }
    assert agnes_wire.adaptations == ("agnes:image_url->first_frame",)

    gem_img_wire = build_request_body(
        gemini_generate_content_image_surface(),
        MediaAttempt(
            request=MediaRequest(
                operation=MEDIA_OPERATION_IMAGE_GENERATE,
                rail=MediaRail.IMAGE,
                model="gemini/gemini-2.5-flash-image",
                body={"prompt": "owl", "size": "1024x1024"},
            ),
            resolved=_resolved("gemini", "gemini-2.5-flash-image"),
        ),
    )
    assert gem_img_wire.json is not None
    assert gem_img_wire.json["generationConfig"]["imageConfig"] == {
        "aspectRatio": "1:1"
    }

    gem_pred_wire = build_request_body(
        gemini_predict_image_surface(),
        MediaAttempt(
            request=MediaRequest(
                operation=MEDIA_OPERATION_IMAGE_GENERATE,
                rail=MediaRail.IMAGE,
                model="gemini/imagen-3",
                body={"prompt": "owl", "n": 2, "aspect_ratio": "16:9"},
            ),
            resolved=_resolved("gemini", "imagen-3"),
        ),
    )
    assert gem_pred_wire.json == {
        "instances": [{"prompt": "owl"}],
        "parameters": {"sampleCount": 2, "aspectRatio": "16:9"},
    }

    gem_veo_wire = build_request_body(
        gemini_veo_lro_surfaces()[0],
        MediaAttempt(
            request=MediaRequest(
                operation=MEDIA_OPERATION_VIDEO_CREATE,
                rail=MediaRail.VIDEO,
                model="gemini/veo-2",
                body={"prompt": "waves", "seconds": 5},
            ),
            resolved=_resolved("gemini", "veo-2"),
        ),
    )
    assert gem_veo_wire.json == {
        "instances": [{"prompt": "waves"}],
        "parameters": {"durationSeconds": 5},
    }

    gem_tts_wire = build_request_body(
        gemini_speech_surface(),
        MediaAttempt(
            request=MediaRequest(
                operation=MEDIA_OPERATION_SPEECH,
                rail=MediaRail.TTS,
                model="gemini/gemini-tts",
                body={"input": "hi", "voice": "Kore"},
            ),
            resolved=_resolved("gemini", "gemini-tts"),
        ),
    )
    assert gem_tts_wire.json is not None
    assert gem_tts_wire.json["generationConfig"]["responseModalities"] == ["AUDIO"]

    gem_asr_wire = build_request_body(
        gemini_transcription_surface(),
        MediaAttempt(
            request=MediaRequest(
                operation=MEDIA_OPERATION_TRANSCRIBE,
                rail=MediaRail.ASR,
                model="gemini/gemini-asr",
                body={"language": "fr"},
                uploads=(_upload("file", "a.wav", "audio/wav", b"RIFF"),),
            ),
            resolved=_resolved("gemini", "gemini-asr"),
        ),
    )
    assert gem_asr_wire.encoded is not None

    gem_tr_wire = build_request_body(
        gemini_translation_surface(),
        MediaAttempt(
            request=MediaRequest(
                operation=MEDIA_OPERATION_TRANSLATE,
                rail=MediaRail.ASR,
                model="gemini/gemini-asr",
                body={},
                uploads=(_upload("file", "a.wav", "audio/wav", b"RIFF"),),
            ),
            resolved=_resolved("gemini", "gemini-asr"),
        ),
    )
    assert gem_tr_wire.encoded is not None

    gem_ocr_wire = build_request_body(
        gemini_ocr_surface(),
        MediaAttempt(
            request=MediaRequest(
                operation=MEDIA_OPERATION_OCR,
                rail=MediaRail.OCR,
                model="gemini/gemini-flash",
                body={"prompt": "read"},
                uploads=(_upload("file", "p.png", "image/png", PNG),),
            ),
            resolved=_resolved("gemini", "gemini-flash"),
        ),
    )
    assert gem_ocr_wire.json is not None

    mistral_ocr_wire = build_request_body(
        ocr_surface(),
        MediaAttempt(
            request=MediaRequest(
                operation=MEDIA_OPERATION_OCR,
                rail=MediaRail.OCR,
                model="mistral/mistral-ocr-latest",
                body={"document_url": "https://x.test/a.pdf"},
            ),
            resolved=_resolved("mistral", "mistral-ocr-latest"),
        ),
    )
    assert mistral_ocr_wire.json == {
        "model": "mistral-ocr-latest",
        "document": {"type": "document_url", "document_url": "https://x.test/a.pdf"},
    }

    vision_ocr_wire = build_request_body(
        vision_ocr_chat_surface(),
        MediaAttempt(
            request=MediaRequest(
                operation=MEDIA_OPERATION_OCR,
                rail=MediaRail.OCR,
                model="open_router/vision",
                body={"image_url": "https://x.test/a.png"},
            ),
            resolved=_resolved("open_router", "vision"),
        ),
    )
    assert vision_ocr_wire.json is not None

    mistral_img_wire = build_request_body(
        mistral_image_tool_surface(),
        MediaAttempt(
            request=MediaRequest(
                operation=MEDIA_OPERATION_IMAGE_GENERATE,
                rail=MediaRail.IMAGE,
                model="mistral/mistral-medium",
                body={"prompt": "sun"},
            ),
            resolved=_resolved("mistral", "mistral-medium"),
        ),
    )
    assert mistral_img_wire.json is not None
    assert mistral_img_wire.json["tools"] == [{"type": "image_generation"}]

    or_chat_wire = build_request_body(
        openrouter_image_generation_surface(),
        MediaAttempt(
            request=MediaRequest(
                operation=MEDIA_OPERATION_IMAGE_GENERATE,
                rail=MediaRail.IMAGE,
                model="open_router/google/gemini-2.5-flash-image-preview",
                body={"prompt": "fox", "size": "1024x1024"},
            ),
            resolved=_resolved("open_router", "google/gemini-2.5-flash-image-preview"),
        ),
    )
    assert or_chat_wire.json == {
        "model": "google/gemini-2.5-flash-image-preview",
        "messages": [{"role": "user", "content": "fox"}],
        "modalities": ["image", "text"],
        "stream": False,
        "image_config": {"aspect_ratio": "1:1"},
    }


# ----------------------------------------------------------- openrouter_images


def test_openrouter_images_builder_parser_and_catalog_fallback_intact() -> None:
    surfaces = PROVIDER_CATALOG["open_router"].media_surfaces
    gen_shapes = [
        s.shape for s in surfaces if s.operation == MEDIA_OPERATION_IMAGE_GENERATE
    ]
    edit_shapes = [
        s.shape for s in surfaces if s.operation == MEDIA_OPERATION_IMAGE_EDIT
    ]
    # openrouter_chat_image stays intact ahead of openrouter_images.
    assert gen_shapes == [
        MEDIA_SHAPE_OPENROUTER_CHAT_IMAGE,
        MEDIA_SHAPE_OPENROUTER_IMAGES,
    ]
    assert edit_shapes == [
        MEDIA_SHAPE_OPENROUTER_CHAT_IMAGE,
        MEDIA_SHAPE_OPENROUTER_IMAGES,
    ]

    req = openrouter_images_request(
        "ceramic fox",
        "bytedance-seed/seedream-4.5",
        aspect_ratio="16:9",
        resolution="2K",
        n=2,
        response_format="b64_json",
        seed=42,
        input_references=[PNG_DATA_URI],
        provider={"data_collection": "deny"},
    )
    assert req == {
        "model": "bytedance-seed/seedream-4.5",
        "prompt": "ceramic fox",
        "n": 2,
        "response_format": "b64_json",
        "resolution": "2K",
        "aspect_ratio": "16:9",
        "seed": 42,
        "input_references": [PNG_DATA_URI],
        "provider": {"data_collection": "deny"},
    }

    parsed = parse_openrouter_images_answer(
        json.dumps(
            {
                "created": 1_700_000_999,
                "data": [{"b64_json": PNG_B64, "media_type": "image/png"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 100},
            }
        ).encode("utf-8")
    )
    assert json.loads(parsed.body) == {
        "created": 1_700_000_999,
        "data": [{"b64_json": PNG_B64}],
        "usage": {
            "prompt_tokens": 5,
            "completion_tokens": 100,
            "input_tokens": 5,
            "output_tokens": 100,
        },
    }
    with pytest.raises(OpenRouterAnswerError):
        parse_openrouter_images_answer(b'{"data": []}')

    async def run_wire() -> None:
        edit_wire = await build_wire_body(
            openrouter_images_edit_surface(),
            MediaAttempt(
                request=MediaRequest(
                    operation=MEDIA_OPERATION_IMAGE_EDIT,
                    rail=MediaRail.IMAGE,
                    model="open_router/openai/gpt-image-2",
                    body={
                        "prompt": "recolor",
                        "size": "1024x1024",
                        "unknown_opt": "x",
                    },
                    uploads=(_upload("image", "fox.png", "image/png", PNG),),
                ),
                resolved=_resolved("open_router", "openai/gpt-image-2"),
            ),
        )
        assert edit_wire.json == {
            "model": "openai/gpt-image-2",
            "prompt": "recolor",
            "aspect_ratio": "1:1",
            "input_references": [PNG_DATA_URI],
        }
        assert "unknown_opt" in edit_wire.not_forwarded
        assert "encoding:multipart->json" in edit_wire.adaptations

    asyncio.run(run_wire())


def test_openrouter_images_e2e_when_pinned_via_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("OPENROUTER_API_KEY", TEST_KEY)
    settings = Settings.model_validate(
        {
            "ANTHROPIC_AUTH_TOKEN": TOKEN,
            "OPENROUTER_API_KEY": TEST_KEY,
            "MODEL_IMAGE": "open_router/bytedance-seed/seedream-4.5",
        }
    )
    save_media_overrides(
        MediaOverridesDocument(
            models={
                "open_router/bytedance-seed/seedream-4.5": {
                    MEDIA_OPERATION_IMAGE_GENERATE: MediaOperationOverride(
                        surface=MEDIA_SHAPE_OPENROUTER_IMAGES
                    )
                }
            }
        ),
        path=tmp_path / "media_overrides.json",
    )
    reset_media_overrides_cache()
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "created": 1_700_001_234,
                "data": [{"b64_json": PNG_B64}],
            },
        )

    try:
        registry = MediaRegistry(
            transport=httpx.MockTransport(handler), resolve_host=_public_resolve
        )
        with TestClient(create_test_app(settings, media=registry)) as client:
            resp = client.post(
                "/v1/images/generations",
                headers={"Authorization": f"Bearer {TOKEN}"},
                json={"prompt": "cobalt vase", "size": "1024x1024"},
            )
            assert resp.status_code == 200, resp.text
            assert resp.json()["data"] == [{"b64_json": PNG_B64}]
    finally:
        reset_media_overrides_cache()

    assert len(seen) == 1
    assert seen[0].url.path == "/api/v1/images"
    body = json.loads(seen[0].content)
    assert body["model"] == "bytedance-seed/seedream-4.5"
    assert body["prompt"] == "cobalt vase"
    assert body["aspect_ratio"] == "1:1"


# ----------------------------------------------------------- ref_frame_mode


def test_ref_frame_mode_default_only_when_caller_omits_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = MediaOverridesDocument(
        models={
            "agnes/agnes-video-2.5": {
                MEDIA_OPERATION_VIDEO_CREATE: MediaOperationOverride(
                    policy=MediaPolicyOverride(ref_frame_mode="reference")
                )
            }
        }
    )
    monkeypatch.setattr(media_adapters, "current_media_overrides", lambda: doc)
    omitted = MediaAttempt(
        request=MediaRequest(
            operation=MEDIA_OPERATION_VIDEO_CREATE,
            rail=MediaRail.VIDEO,
            model="agnes/agnes-video-2.5",
            body={"prompt": "walk", "first_frame": "https://img/1.png"},
        ),
        resolved=_resolved("agnes", "agnes-video-2.5"),
    )
    updated, preflight_adapt = apply_media_preflight(
        omitted, agnes_video_surfaces()[0], overrides=doc
    )
    assert updated.request.body["mode"] == "reference"
    assert "policy:default:mode" in preflight_adapt

    # Direct build_request_body without preflight also honors policy default.
    direct_wire = build_request_body(agnes_video_surfaces()[0], omitted)
    assert direct_wire.json is not None
    assert direct_wire.json["mode"] == "reference"
    assert "policy:default:mode" in direct_wire.adaptations
    report = build_adaptation_report(direct_wire.adaptations)
    assert report is not None
    assert any(
        item["field"] == "mode" and item["reason"] == "policy_default"
        for item in report["defaulted"]
    )

    # Explicit caller mode ALWAYS wins over policy.ref_frame_mode.
    explicit = MediaAttempt(
        request=MediaRequest(
            operation=MEDIA_OPERATION_VIDEO_CREATE,
            rail=MediaRail.VIDEO,
            model="agnes/agnes-video-2.5",
            body={"prompt": "walk", "mode": "text"},
        ),
        resolved=_resolved("agnes", "agnes-video-2.5"),
    )
    upd_exp, adapt_exp = apply_media_preflight(
        explicit, agnes_video_surfaces()[0], overrides=doc
    )
    assert upd_exp.request.body["mode"] == "text"
    assert "policy:default:mode" not in adapt_exp

    direct_exp = build_request_body(agnes_video_surfaces()[0], explicit)
    assert direct_exp.json is not None
    assert direct_exp.json["mode"] == "text"
    assert "policy:default:mode" not in direct_exp.adaptations


# ----------------------------------------------------------- adaptation report


def test_build_adaptation_report_and_media_capture_additive_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert build_adaptation_report() is None

    report = build_adaptation_report(
        (
            "clamped:seconds(15->12)",
            "override:force:quality",
            "policy:default:mode",
            "forwarded:generationConfig.imageConfig.aspectRatio",
            "stripped:response_format(b64_json)",
            "agnes:image_url->first_frame",
            "size(1024x1024)->aspect_ratio(1:1)",
        ),
        (
            "generationConfig.imageConfig.aspectRatio",
            "custom_extra",
        ),
        provenance={"surface": "agnes_async", "surface_source": "provider_default"},
    )
    assert report is not None
    assert any(
        item["field"] == "seconds"
        and item["requested"] == "15"
        and item["sent"] == "12"
        for item in report["clamped"]
    )
    assert any(
        item["from"] == "quality" and item["reason"] == "override_force"
        for item in report["mapped"]
    )
    assert any(
        item["from"] == "image_url" and item["to"] == "first_frame"
        for item in report["mapped"]
    )
    assert any(
        item["from"] == "size(1024x1024)" and item["to"] == "aspect_ratio(1:1)"
        for item in report["mapped"]
    )
    assert any(
        item["field"] == "mode" and item["reason"] == "policy_default"
        for item in report["defaulted"]
    )
    dropped_fields = {item["field"] for item in report["dropped"]}
    assert "response_format" in dropped_fields
    assert "custom_extra" in dropped_fields
    # Forwarded fields must not also appear in dropped.
    assert "generationConfig.imageConfig.aspectRatio" not in dropped_fields

    # Idempotence when base report is re-passed through MediaCapture._params.
    idempotent = build_adaptation_report(
        ("clamped:seconds(15->12)", "policy:default:mode"),
        ("custom_extra",),
        base=report,
    )
    assert idempotent == report

    # MediaCapture keeps existing keys intact and adds params.media.adaptation only when non-empty.
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    settings = Settings.model_validate({})
    req = MediaRequest(
        operation=MEDIA_OPERATION_IMAGE_GENERATE,
        rail=MediaRail.IMAGE,
        model="open_router/test",
        body={"prompt": "cat"},
        not_forwarded=("unused_req_field",),
    )
    capture = MediaCapture(
        settings,
        request_id="req-adapt-1",
        endpoint="/v1/images/generations",
        request=req,
        headers={},
    )
    outputs = MediaOutputs(
        count=1,
        adaptations=("policy:default:mode", "clamped:n(4->1)"),
        not_forwarded=("response_format",),
        media_surface="openai_images",
        media_surface_source="provider_default",
    )
    params = capture._params(outputs)
    media = params["media"]
    assert media["surface"] == "openai_images"
    assert media["surface_source"] == "provider_default"
    assert media["adapted"] == ["policy:default:mode", "clamped:n(4->1)"]
    assert media["not_forwarded"] == ["unused_req_field", "response_format"]
    assert "adaptation" in media
    assert media["adaptation"]["defaulted"][0]["field"] == "mode"
    assert media["adaptation"]["clamped"][0]["field"] == "n"
    assert {item["field"] for item in media["adaptation"]["dropped"]} == {
        "unused_req_field",
        "response_format",
    }

    # Clean pass-through emits NO adaptation key.
    clean_req = MediaRequest(
        operation=MEDIA_OPERATION_IMAGE_GENERATE,
        rail=MediaRail.IMAGE,
        model="openai/img-1",
        body={"prompt": "cat"},
    )
    clean_capture = MediaCapture(
        settings,
        request_id="req-clean-1",
        endpoint="/v1/images/generations",
        request=clean_req,
        headers={},
    )
    clean_params = clean_capture._params(
        MediaOutputs(
            count=1,
            media_surface="openai_images",
            media_surface_source="provider_default",
        )
    )
    assert "adaptation" not in clean_params["media"]
    assert clean_params["media"]["surface"] == "openai_images"
    assert clean_params["media"]["surface_source"] == "provider_default"
