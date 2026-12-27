"""Unit tests for validation-first media dialect, encoding, and surface probing (8.80.0)."""

import asyncio
import json
from typing import Any

import httpx
import pytest

from my_claude_code.application.media.endpoint_ladder import (
    resolve_media_endpoint_ladder,
)
from my_claude_code.application.media.request import (
    MediaAttempt,
    MediaRail,
    MediaRequest,
)
from my_claude_code.application.routing import ResolvedModel
from my_claude_code.config.media_surfaces import (
    MEDIA_ENCODING_JSON,
    MEDIA_OPERATION_IMAGE_EDIT,
    MEDIA_OPERATION_IMAGE_GENERATE,
    MEDIA_OPERATION_OCR,
    MEDIA_OPERATION_VIDEO_CREATE,
    gemini_generate_content_image_surface,
    gemini_ocr_surface,
    gemini_veo_lro_surfaces,
    image_edit_surface,
    image_generation_surface,
    ocr_surface,
    video_surfaces,
)
from my_claude_code.config.reasoning import ReasoningPreference
from my_claude_code.providers.media.media_probe import (
    PROBE_SENTINEL_PARAM,
    probe_media_operation_dialect,
)
from my_claude_code.providers.media.recovery import apply_media_preflight
from my_claude_code.providers.recovery import (
    FACT_MEDIA_ENCODING_REFUSED,
    FACT_MEDIA_ENDPOINT_REFUSED,
    FACT_MEDIA_ENDPOINT_SURFACE,
    FACT_MEDIA_PARAM_ENUM,
    FACT_MEDIA_PARAM_REFUSED,
    FACT_MEDIA_PARAM_REQUIRED,
)


def _facts_as_rows(
    outcome_facts: tuple[Any, ...],
    *,
    provider_id: str,
    model_id: str,
) -> list[dict[str, Any]]:
    return [
        {
            "provider_id": provider_id,
            "model_id": model_id,
            "fact_kind": fact.fact_kind,
            "value": fact.value,
            "detail": fact.detail,
            "evidence": fact.evidence,
            "stale": False,
            "retired": False,
        }
        for fact in outcome_facts
    ]


def test_probe_learns_encoding_required_and_enum_and_feeds_preflight() -> None:
    seen_encodings: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        ctype = request.headers.get("content-type", "")
        seen_encodings.append(ctype)
        if ctype.startswith("multipart/form-data"):
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "multipart/form-data is not supported; please send application/json"
                    }
                },
            )
        body = json.loads(request.content)
        if "size" in body:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "param": "aspect_ratio",
                        "message": "aspect_ratio must be one of 16:9, 9:16",
                    }
                },
            )
        return httpx.Response(
            400,
            json={
                "code": "invalid_request",
                "message": "mode is required (request id: req-1)",
                "data": {"param": "mode"},
            },
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await probe_media_operation_dialect(
                "https://agnes.example/v1",
                "sk-test-1234567890",
                "agnes-video-2.5",
                MEDIA_OPERATION_VIDEO_CREATE,
                (video_surfaces()[0],),
                client=client,
            )

    outcome = asyncio.run(run())
    assert outcome.status == "learned"
    assert outcome.refused_encodings == ("multipart",)
    assert outcome.confirmed_surfaces == ("openai_videos",)
    assert outcome.required_params == ("mode",)
    assert dict(outcome.param_enums) == {"aspect_ratio": ("16:9", "9:16")}
    assert any(ctype.startswith("multipart/form-data") for ctype in seen_encodings)
    assert any(ctype == "application/json" for ctype in seen_encodings)

    fact_kinds = {(f.fact_kind, f.detail): f.value for f in outcome.facts}
    assert fact_kinds[(FACT_MEDIA_ENCODING_REFUSED, "video_create:multipart")] is True
    assert fact_kinds[(FACT_MEDIA_ENDPOINT_SURFACE, "video_create")] == [
        "openai_videos"
    ]
    assert fact_kinds[(FACT_MEDIA_PARAM_REQUIRED, "video_create:mode")] is True
    assert fact_kinds[(FACT_MEDIA_PARAM_ENUM, "video_create:aspect_ratio")] == [
        "16:9",
        "9:16",
    ]

    # Learned encoding refusal feeds apply_media_preflight on attempt 0.
    attempt = MediaAttempt(
        request=MediaRequest(
            operation=MEDIA_OPERATION_VIDEO_CREATE,
            rail=MediaRail.VIDEO,
            model="custom_agnes/agnes-video-2.5",
            body={"prompt": "a cat"},
            multipart=True,
        ),
        resolved=ResolvedModel(
            original_model="custom_agnes/agnes-video-2.5",
            provider_id="custom_agnes",
            provider_model="agnes-video-2.5",
            provider_model_ref="custom_agnes/agnes-video-2.5",
            reasoning_preference=ReasoningPreference.INHERIT,
        ),
    )
    updated, adaptations = apply_media_preflight(
        attempt,
        video_surfaces()[0],
        learned_facts=_facts_as_rows(
            outcome.facts,
            provider_id="custom_agnes",
            model_id="agnes-video-2.5",
        ),
    )
    assert updated.encoding_override == MEDIA_ENCODING_JSON
    assert "encoding:multipart->json" in adaptations


def test_probe_learns_json_encoding_refused_and_param_refused() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        ctype = request.headers.get("content-type", "")
        if ctype == "application/json":
            return httpx.Response(
                415,
                json={"error": {"message": "application/json is not supported"}},
            )
        raw = request.content.decode("utf-8", errors="ignore")
        if "aspect_ratio" in raw:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "param": "aspect_ratio",
                        "message": "aspect_ratio is not supported",
                    }
                },
            )
        return httpx.Response(
            400,
            json={"error": {"message": "image is required", "param": "image"}},
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await probe_media_operation_dialect(
                "https://edit.example/v1",
                "sk-test-1234567890",
                "edit-model",
                MEDIA_OPERATION_IMAGE_EDIT,
                (image_edit_surface(encoding=MEDIA_ENCODING_JSON),),
                client=client,
            )

    outcome = asyncio.run(run())
    assert outcome.status == "learned"
    assert outcome.refused_encodings == ("json",)
    assert "aspect_ratio" in outcome.refused_params
    assert "image" in outcome.required_params
    kinds = {(f.fact_kind, f.detail) for f in outcome.facts}
    assert (FACT_MEDIA_ENCODING_REFUSED, "image_edit:json") in kinds
    assert (FACT_MEDIA_PARAM_REFUSED, "image_edit:aspect_ratio") in kinds


@pytest.mark.parametrize(
    ("operation", "surfaces", "refused_path_part", "refused_key", "winner_key"),
    [
        (
            MEDIA_OPERATION_VIDEO_CREATE,
            (video_surfaces()[0], gemini_veo_lro_surfaces()[0]),
            "/videos",
            "openai_videos",
            "gemini_veo_lro",
        ),
        (
            MEDIA_OPERATION_IMAGE_GENERATE,
            (image_generation_surface(), gemini_generate_content_image_surface()),
            "/images/generations",
            "openai_images",
            "gemini_generate_content_image",
        ),
        (
            MEDIA_OPERATION_OCR,
            (ocr_surface(), gemini_ocr_surface()),
            "/ocr",
            "mistral_ocr",
            "gemini_native_ocr",
        ),
    ],
)
def test_probe_ladder_surfaces_learns_refused_and_confirmed_winner(
    operation: str,
    surfaces: tuple[Any, ...],
    refused_path_part: str,
    refused_key: str,
    winner_key: str,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(refused_path_part):
            return httpx.Response(404, json={"error": {"message": "Not found"}})
        return httpx.Response(
            400,
            json={"error": {"message": "prompt is required"}},
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await probe_media_operation_dialect(
                "https://gateway.example/v1",
                "sk-test-1234567890",
                "m1",
                operation,
                surfaces,
                client=client,
            )

    outcome = asyncio.run(run())
    assert outcome.status == "learned"
    assert refused_key in outcome.refused_surfaces
    assert winner_key in outcome.confirmed_surfaces
    assert any(
        f.fact_kind == FACT_MEDIA_ENDPOINT_REFUSED
        and f.detail == f"{operation}:{refused_key}"
        for f in outcome.facts
    )

    ladder = resolve_media_endpoint_ladder(
        "gw/m1",
        operation,
        surfaces=surfaces,
        learned_facts=_facts_as_rows(outcome.facts, provider_id="gw", model_id="m1"),
    )
    assert ladder.winner is not None
    assert (
        ladder.winner.surface.surface_id or ladder.winner.surface.shape
    ) == winner_key
    refused_rows = [c for c in ladder.candidates if c.refused]
    assert len(refused_rows) == 1
    assert (
        refused_rows[0].surface.surface_id or refused_rows[0].surface.shape
    ) == refused_key


def test_probe_stops_on_unprobeable_401_402_403_and_scrubs_secrets() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            401,
            json={"error": {"message": "Invalid Bearer sk-secretkey1234567890abcdef"}},
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await probe_media_operation_dialect(
                "https://auth.example/v1",
                "sk-secretkey1234567890abcdef",
                "m1",
                MEDIA_OPERATION_VIDEO_CREATE,
                (video_surfaces()[0], gemini_veo_lro_surfaces()[0]),
                client=client,
            )

    outcome = asyncio.run(run())
    assert outcome.status == "unprobeable"
    assert outcome.detail == "unprobeable (401)"
    assert outcome.facts == ()
    assert calls == 1
    assert "sk-secretkey" not in json.dumps(outcome.as_payload())


def test_probe_closes_200_without_streaming_and_never_records_internal_sentinel() -> (
    None
):
    stream_read = False

    class _StreamBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            nonlocal stream_read
            stream_read = True
            yield b"should-never-stream"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_StreamBody())

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await probe_media_operation_dialect(
                "https://permissive.example/v1",
                "sk-test-1234567890",
                "m1",
                MEDIA_OPERATION_IMAGE_GENERATE,
                (image_generation_surface(),),
                client=client,
            )

    outcome = asyncio.run(run())
    assert outcome.status == "ignored"
    assert stream_read is False
    assert all(PROBE_SENTINEL_PARAM not in f.detail for f in outcome.facts)


def test_probe_does_not_demote_surfaces_on_404_model_not_found() -> None:
    """M-08: 404 model_not_found stops probing without recording FACT_MEDIA_ENDPOINT_REFUSED."""
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        return httpx.Response(
            404,
            json={
                "error": {
                    "code": "model_not_found",
                    "message": "model 'typo' not found",
                }
            },
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await probe_media_operation_dialect(
                "https://gateway.example/v1",
                "sk-test-1234567890",
                "typo",
                MEDIA_OPERATION_VIDEO_CREATE,
                (video_surfaces()[0], gemini_veo_lro_surfaces()[0]),
                client=client,
            )

    outcome = asyncio.run(run())
    assert outcome.refused_surfaces == ()
    assert not any(f.fact_kind == FACT_MEDIA_ENDPOINT_REFUSED for f in outcome.facts)
    assert len(seen_paths) == 1
    assert outcome.status == "unknown"


def test_probe_per_field_sentinels_uncover_all_fields_against_fail_fast_validator() -> (
    None
):
    """M-24: per-field sentinel probes catch >1 refused field and never send core inputs."""
    seen_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_bodies.append(body)
        # Fail-fast validator: stops at the first invalid field it sees.
        if "size" in body:
            return httpx.Response(
                400,
                json={"error": {"param": "size", "message": "size is not supported"}},
            )
        if "aspect_ratio" in body:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "param": "aspect_ratio",
                        "message": "aspect_ratio must be one of 1:1, 16:9",
                    }
                },
            )
        if "response_format" in body:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "param": "response_format",
                        "message": "response_format is not supported",
                    }
                },
            )
        return httpx.Response(
            400,
            json={"error": {"param": "prompt", "message": "prompt is required"}},
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await probe_media_operation_dialect(
                "https://img.example/v1",
                "sk-test-1234567890",
                "m1",
                MEDIA_OPERATION_IMAGE_GENERATE,
                (image_generation_surface(),),
                client=client,
            )

    outcome = asyncio.run(run())
    assert "size" in outcome.refused_params
    assert "response_format" in outcome.refused_params
    assert dict(outcome.param_enums) == {"aspect_ratio": ("1:1", "16:9")}
    # Never send core billable inputs during probing.
    for body in seen_bodies:
        assert not ({"prompt", "input", "file", "document"} & set(body))


def test_probe_chat_wrapped_surface_reports_reachability_only() -> None:
    """M-24: empty chat body must not claim per-model image generation support."""
    from my_claude_code.config.media_surfaces import (
        openrouter_image_generation_surface,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400, json={"error": {"message": "messages must be non-empty"}}
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await probe_media_operation_dialect(
                "https://or.example/v1",
                "sk-test-1234567890",
                "text-only-model",
                MEDIA_OPERATION_IMAGE_GENERATE,
                (openrouter_image_generation_surface(),),
                client=client,
            )

    outcome = asyncio.run(run())
    assert outcome.confirmed_surfaces == ()
    assert not any(f.fact_kind == FACT_MEDIA_ENDPOINT_SURFACE for f in outcome.facts)
    assert outcome.status == "unknown"
    assert "reachable" in outcome.detail
    assert "not verified" in outcome.detail
