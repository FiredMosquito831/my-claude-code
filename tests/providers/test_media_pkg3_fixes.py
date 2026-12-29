"""Regression tests for PKG-3 Commit 4: N-B9, N-B11a/b/c/d/e/g."""

import asyncio
import io
import json
import socket
from typing import Any
from unittest.mock import patch

import httpx

from my_claude_code.application.cost import RateCard, SOURCE_MODELS_DEV
from my_claude_code.application.media.capabilities import (
    MediaCapabilityInputs,
    resolve_media_capability_profile,
)
from my_claude_code.application.media.endpoint_ladder import (
    MediaEndpointCandidate,
    ResolvedMediaEndpointLadder,
)
from my_claude_code.application.media.request import (
    MediaAttempt,
    MediaRail,
    MediaRequest,
    MediaUpload,
)
from my_claude_code.application.media_cost import (
    MediaRateCard,
    MediaUsage,
    split_models_dev_media_cards,
    token_cost,
)
from my_claude_code.application.openrouter_live import LIVE_MATCH_EXACT, LiveModel
from my_claude_code.application.routing import ResolvedModel
from my_claude_code.config.media_drivers import driver_spec_for_shape
from my_claude_code.config.media_surfaces import (
    MEDIA_OPERATION_IMAGE_GENERATE,
    MEDIA_OPERATION_OCR,
    MEDIA_OPERATION_VIDEO_CREATE,
    MEDIA_SHAPE_ASSEMBLYAI_TRANSCRIPTS,
    MEDIA_SHAPE_DEEPGRAM_AUDIO,
    MEDIA_SHAPE_FAL_QUEUE,
    MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE,
    MEDIA_SHAPE_MISTRAL_IMAGE_TOOL,
    MEDIA_SHAPE_MISTRAL_OCR,
    MEDIA_SHAPE_OPENAI_VIDEOS,
    MediaSurface,
    speech_surface,
)
from my_claude_code.config.reasoning import ReasoningPreference
from my_claude_code.core.model_ids import ResolutionTier
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.media import media_probe as mp
from my_claude_code.providers.media.leaf import MediaLeaf
from my_claude_code.providers.rate_limit import ProviderRateLimiter


def _resolved(provider_id: str, model: str) -> ResolvedModel:
    ref = f"{provider_id}/{model}"
    return ResolvedModel(
        original_model=ref,
        provider_id=provider_id,
        provider_model=model,
        provider_model_ref=ref,
        reasoning_preference=ReasoningPreference.INHERIT,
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


def _limiter(*, max_retries: int = 1) -> ProviderRateLimiter:
    return ProviderRateLimiter(
        rate_limit=0,
        rate_window=1.0,
        max_concurrency=2,
        max_retries=max_retries,
        backoff_base_seconds=0.001,
        backoff_max_seconds=0.001,
        backoff_jitter_seconds=0.0,
    )


def test_nb9_media_probe_uses_driver_auth_scheme() -> None:
    """N-B9: media_probe._auth_headers delegates to auth_headers_for_driver."""

    fal_spec = driver_spec_for_shape(MEDIA_SHAPE_FAL_QUEUE)
    dg_spec = driver_spec_for_shape(MEDIA_SHAPE_DEEPGRAM_AUDIO)
    aai_spec = driver_spec_for_shape(MEDIA_SHAPE_ASSEMBLYAI_TRANSCRIPTS)

    assert mp._auth_headers("k123", "Authorization", driver_spec=fal_spec) == {
        "Authorization": "Key k123"
    }
    assert mp._auth_headers("k123", None, driver_spec=dg_spec) == {
        "Authorization": "Token k123"
    }
    assert mp._auth_headers("k123", "Authorization", driver_spec=aai_spec) == {
        "Authorization": "k123"
    }
    # Default fallback unchanged when driver_spec is None
    assert mp._auth_headers("k123", None) == {"Authorization": "Bearer k123"}
    assert mp._auth_headers("k123", "xi-api-key") == {"xi-api-key": "k123"}


def test_nb11a_post_retry_override_recomputed_on_endpoint_switch() -> None:
    """N-B11a: switching endpoints inside _execute recomputes post_retry_override."""

    from dataclasses import replace

    fal_spec = driver_spec_for_shape(MEDIA_SHAPE_FAL_QUEUE)
    oai_spec = driver_spec_for_shape(MEDIA_SHAPE_OPENAI_VIDEOS)
    assert fal_spec is not None and oai_spec is not None
    # Surface 1 is non-idempotent (must NOT retry 502); surface 2 is idempotent (MAY retry 502).
    idempotent_spec = replace(oai_spec, idempotent_submit=True)

    s1 = MediaSurface(
        operation=MEDIA_OPERATION_VIDEO_CREATE,
        shape=MEDIA_SHAPE_FAL_QUEUE,
        path="fal/model",
        surface_id="s1",
    )
    s2 = MediaSurface(
        operation=MEDIA_OPERATION_VIDEO_CREATE,
        shape=MEDIA_SHAPE_OPENAI_VIDEOS,
        path="videos",
        surface_id="s2",
    )
    ladder = ResolvedMediaEndpointLadder(
        model_ref="custom/m",
        operation=MEDIA_OPERATION_VIDEO_CREATE,
        candidates=(
            MediaEndpointCandidate(surface=s1, source="provider_default"),
            MediaEndpointCandidate(surface=s2, source="provider_default"),
        ),
        winner=MediaEndpointCandidate(surface=s1, source="provider_default"),
    )
    calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.path)
        if req.url.path.endswith("/fal/model"):
            return httpx.Response(404, json={"error": "not found"})
        if calls.count("/videos") == 1:
            return httpx.Response(502, json={"error": "transient"})
        return httpx.Response(200, json={"id": "vid-ok", "status": "queued"})

    def fake_spec(shape: str):
        return idempotent_spec if shape == MEDIA_SHAPE_OPENAI_VIDEOS else fal_spec

    async def run() -> str:
        leaf = MediaLeaf(
            provider_id="custom",
            config=ProviderConfig(
                api_key="k",
                base_url="https://api.example.com",
                http_connect_timeout=5.0,
                http_read_timeout=5.0,
                http_write_timeout=5.0,
            ),
            surfaces=(s1, s2),
            rate_limiter=_limiter(max_retries=1),
            transport=httpx.MockTransport(handler),
            endpoint_ladder=lambda _ref, _op, _surfs: ladder,
            param_recovery_mode="safe",
            retry_ambiguous_post=False,
        )
        attempt = MediaAttempt(
            request=MediaRequest(
                operation=MEDIA_OPERATION_VIDEO_CREATE,
                rail=MediaRail.VIDEO,
                model="custom/m",
                body={"prompt": "hi"},
            ),
            resolved=_resolved("custom", "m"),
        )
        try:
            with patch(
                "my_claude_code.providers.media.leaf.driver_spec_for_shape",
                side_effect=fake_spec,
            ):
                chunks = [c async for c in leaf.execute(attempt, request_id="r1")]
        finally:
            await leaf.cleanup()
        assert len(chunks) == 1
        assert calls == ["/fal/model", "/videos", "/videos"]
        return "ok"

    assert asyncio.run(run()) == "ok"


def test_nb11b_file_bytes_and_download_thread_driver_spec_and_auth_header() -> None:
    """N-B11b: same-origin _file_bytes/_download send driver auth; cross-origin strips."""

    seen: list[tuple[str, dict[str, str]]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((str(req.url), {k.lower(): v for k, v in req.headers.items()}))
        return httpx.Response(200, content=b"IMG")

    async def run() -> None:
        fal_spec = driver_spec_for_shape(MEDIA_SHAPE_FAL_QUEUE)
        leaf = MediaLeaf(
            provider_id="fal",
            config=ProviderConfig(
                api_key="fal-k",
                base_url="https://queue.fal.run",
                http_connect_timeout=5.0,
                http_read_timeout=5.0,
                http_write_timeout=5.0,
            ),
            surfaces=(
                MediaSurface(
                    operation=MEDIA_OPERATION_IMAGE_GENERATE,
                    shape=MEDIA_SHAPE_MISTRAL_IMAGE_TOOL,
                    path="chat/completions",
                    auth_header="Authorization",
                ),
            ),
            rate_limiter=_limiter(max_retries=0),
            transport=httpx.MockTransport(handler),
            resolve_host=_public_resolve,
        )
        try:
            assert (
                await leaf._file_bytes(
                    "https://queue.fal.run/v1/files/f1/content",
                    request_id="r1",
                    driver_spec=fal_spec,
                    auth_header="Authorization",
                )
                == b"IMG"
            )
            assert (
                await leaf._download(
                    "https://queue.fal.run/v1/files/f2",
                    driver_spec=fal_spec,
                    auth_header="Authorization",
                )
                == b"IMG"
            )
            assert (
                await leaf._download(
                    "https://cdn.example.com/public.png",
                    driver_spec=fal_spec,
                    auth_header="Authorization",
                )
                == b"IMG"
            )
        finally:
            await leaf.cleanup()

        assert seen[0][1].get("authorization") == "Key fal-k"
        assert seen[1][1].get("authorization") == "Key fal-k"
        assert "authorization" not in seen[2][1]

    asyncio.run(run())


def test_nb11c_ocr_and_gemini_image_answers_preserve_adaptation() -> None:
    """N-B11c: _ocr_answer and _gemini_image_answer preserve adaptation=answer.adaptation."""

    import base64

    png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 8).decode()
    report = {"summary": "size->aspect_ratio", "dropped": []}

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/ocr"):
            return httpx.Response(200, json={"pages": [{"markdown": "hello"}]})
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "inlineData": {
                                        "mimeType": "image/png",
                                        "data": png_b64,
                                    }
                                }
                            ]
                        }
                    }
                ]
            },
        )

    async def run() -> None:
        leaf = MediaLeaf(
            provider_id="custom",
            config=ProviderConfig(
                api_key="k",
                base_url="https://api.example.com",
                http_connect_timeout=5.0,
                http_read_timeout=5.0,
                http_write_timeout=5.0,
            ),
            surfaces=(
                MediaSurface(
                    operation=MEDIA_OPERATION_OCR,
                    shape=MEDIA_SHAPE_MISTRAL_OCR,
                    path="v1/ocr",
                ),
                MediaSurface(
                    operation=MEDIA_OPERATION_IMAGE_GENERATE,
                    shape=MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE,
                    path="v1beta/models/{model}:generateContent",
                ),
            ),
            rate_limiter=_limiter(max_retries=0),
            transport=httpx.MockTransport(handler),
        )
        try:
            # Test via direct helper calls with a preset adaptation report
            from my_claude_code.application.media.request import MediaResponse
            from my_claude_code.providers.media.adapters import WireBody

            ocr_surface = leaf.surfaces[0]
            ocr_ans = await leaf._ocr_answer(
                ocr_surface,
                MediaResponse(
                    200,
                    "application/json",
                    json.dumps({"pages": [{"markdown": "hello"}]}).encode(),
                    adaptation=report,
                ),
                WireBody(json={}),
            )
            assert ocr_ans.adaptation == report

            gem_surface = leaf.surfaces[1]
            gem_ans = await leaf._gemini_image_answer(
                gem_surface,
                MediaResponse(
                    200,
                    "application/json",
                    json.dumps(
                        {
                            "candidates": [
                                {
                                    "content": {
                                        "parts": [
                                            {
                                                "inlineData": {
                                                    "mimeType": "image/png",
                                                    "data": png_b64,
                                                }
                                            }
                                        ]
                                    }
                                }
                            ]
                        }
                    ).encode(),
                    adaptation=report,
                ),
                WireBody(json={}),
            )
            assert gem_ans.adaptation == report
        finally:
            await leaf.cleanup()

    asyncio.run(run())


def test_nb11d_models_dev_audio_only_and_zero_prices_preserved() -> None:
    """N-B11d: verify split_models_dev_media_cards keeps audio-only & 0.0 prices."""

    exact, approx = split_models_dev_media_cards(
        {},
        {"input_audio_price": (3.0, ResolutionTier.MODELS_DEV_BUCKET_EXACT)},
    )
    assert exact is not None
    assert exact.tokens is None
    assert exact.input_audio_price == 3.0 / 1_000_000.0
    assert approx is not None
    assert approx.input_audio_price == 3.0 / 1_000_000.0

    # Zero prices are preserved as 0.0 (not dropped as None).
    exact_zero, _ = split_models_dev_media_cards(
        {
            "input_price": (0.0, ResolutionTier.MODELS_DEV_BUCKET_EXACT),
            "output_price": (0.0, ResolutionTier.MODELS_DEV_BUCKET_EXACT),
        },
        {},
    )
    assert exact_zero is not None
    assert exact_zero.tokens is not None
    assert exact_zero.tokens.input_price == 0.0
    assert exact_zero.tokens.output_price == 0.0


def test_nb11e_openrouter_supported_voices_requires_exact_full_slug() -> None:
    """N-B11e (MM-3 lesson): LIVE_MATCH_EXACT alone must not leak voices across slugs."""

    mismatched_slug = LiveModel(
        slugs=("vendor/other-speech",),
        match=LIVE_MATCH_EXACT,
        own_list=True,
        supported_voices=("voice-x",),
    )
    prof_mismatch = resolve_media_capability_profile(
        "open_router/vendor/speech-one",
        MediaCapabilityInputs(
            surfaces=(speech_surface(formats=("mp3",)),),
            openrouter_live=mismatched_slug,
        ),
    )
    assert prof_mismatch.accepted_voices is None

    ambiguous_slugs = LiveModel(
        slugs=("vendor/speech-one", "other/speech-one"),
        match=LIVE_MATCH_EXACT,
        own_list=True,
        supported_voices=("voice-x",),
    )
    prof_amb = resolve_media_capability_profile(
        "open_router/vendor/speech-one",
        MediaCapabilityInputs(
            surfaces=(speech_surface(formats=("mp3",)),),
            openrouter_live=ambiguous_slugs,
        ),
    )
    assert prof_amb.accepted_voices is None


def test_nb11g_token_cost_prices_image_tokens_when_text_totals_are_zero() -> None:
    """N-B11g: output_image_tokens > 0 must still price when tokens_in == tokens_out == 0."""

    card = MediaRateCard(
        source=SOURCE_MODELS_DEV,
        tokens=RateCard(
            source=SOURCE_MODELS_DEV,
            input_price=1e-6,
            output_price=2e-6,
        ),
        output_image_token_price=5e-5,
    )
    usage = MediaUsage(
        operation=MEDIA_OPERATION_IMAGE_GENERATE,
        tokens_in=0,
        tokens_out=0,
        output_image_tokens=100,
    )
    assert token_cost(usage, card) == 100 * 5e-5

    # Audio tokens alone also price cleanly when text totals are 0.
    card_audio = MediaRateCard(
        source=SOURCE_MODELS_DEV,
        tokens=RateCard(source=SOURCE_MODELS_DEV, input_price=1e-6, output_price=2e-6),
        output_audio_price=3e-5,
    )
    usage_audio = MediaUsage(
        operation="speech",
        tokens_in=0,
        tokens_out=0,
        output_audio_tokens=200,
    )
    assert token_cost(usage_audio, card_audio) == 200 * 3e-5


# ---------------------------------------------------------------- Commit 5: N-B12a, N-B12b, N-B12c


def test_nb12a_single_openrouter_images_body_definition() -> None:
    """N-B12a: adapters.py defines _openrouter_images_body exactly once."""

    import ast
    from pathlib import Path

    from my_claude_code.providers.media import adapters

    tree = ast.parse(
        Path(adapters.__file__).read_text(encoding="utf-8"),
        filename=adapters.__file__,
    )
    defs = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_openrouter_images_body"
    ]
    assert len(defs) == 1


def test_nb12b_honest_not_forwarded_for_sfx_and_minimax_music() -> None:
    """N-B12b: unserialized fields must appear in not_forwarded, not silently dropped."""

    from my_claude_code.providers.media.adapters import (
        _elevenlabs_sfx_body,
        _minimax_music_body,
    )

    sfx_attempt = MediaAttempt(
        request=MediaRequest(
            operation="sfx_generate",
            rail=MediaRail.AUDIO_GEN,
            model="elevenlabs/sound",
            body={
                "prompt": "thunder",
                "duration_seconds": 3,
                "output_format": "wav",
            },
        ),
        resolved=_resolved("elevenlabs", "sound"),
    )
    sfx_body = _elevenlabs_sfx_body(sfx_attempt)
    assert sfx_body.json is not None
    assert "output_format" not in sfx_body.json
    assert "output_format" in sfx_body.not_forwarded
    assert "duration_seconds" not in sfx_body.not_forwarded

    mm_attempt = MediaAttempt(
        request=MediaRequest(
            operation="music_generate",
            rail=MediaRail.AUDIO_GEN,
            model="minimax/music-01",
            body={
                "prompt": "ambient piano",
                "duration_seconds": 30,
                "output_format": "mp3",
            },
        ),
        resolved=_resolved("minimax", "music-01"),
    )
    mm_body = _minimax_music_body(mm_attempt)
    assert mm_body.json is not None
    assert "duration_seconds" not in mm_body.json
    assert "duration_seconds" in mm_body.not_forwarded
    assert "output_format" not in mm_body.not_forwarded


def test_nb12c_parse_audio_gen_answer_respects_allow_hex_flag() -> None:
    """N-B12c: nested data.audio must honor caller's allow_hex flag."""

    from my_claude_code.core.audio_gen_media import (
        AudioGenAnswerError,
        parse_audio_gen_answer,
    )

    # 25 bytes -> 50 hex chars (not divisible by 4, so base64 rejects it and only hex matches).
    hex_payload = (b"ID3\x04\x00\x00\x00\x00\x00\x00" + b"\x01" * 15).hex()
    body = json.dumps({"data": {"audio": hex_payload}}).encode()

    # Non-hex caller (allow_hex=False) must reject hex payload.
    try:
        parse_audio_gen_answer(body, "application/json", allow_hex=False)
        raise AssertionError("expected AudioGenAnswerError with allow_hex=False")
    except AudioGenAnswerError:
        pass

    # Explicit hex driver (e.g. minimax_music, allow_hex=True) still accepts it.
    parsed = parse_audio_gen_answer(body, "application/json", allow_hex=True)
    assert parsed.audio_bytes is not None
    assert parsed.audio_bytes.startswith(b"ID3")
