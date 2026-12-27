"""Tests for PR-MR-6: Wave 2-4 declarative media protocol drivers & auth_signers."""

import ast
import asyncio
import base64
import hashlib
import hmac
import io
import json
import socket
from pathlib import Path
from typing import Any

import httpx
import pytest

from my_claude_code.application.media.request import (
    MediaAttempt,
    MediaRail,
    MediaRequest,
    MediaResponse,
    MediaUpload,
)
from my_claude_code.application.route_health import RouteHealthRegistry
from my_claude_code.application.routing import ResolvedModel
from my_claude_code.config import media_drivers, media_surfaces
from my_claude_code.config.media_drivers import (
    MEDIA_DRIVERS,
    MediaDriverSpec,
    driver_spec_for_shape,
    poll_host_allowed,
)
from my_claude_code.config.media_surfaces import (
    MEDIA_OPERATION_IMAGE_GENERATE,
    MEDIA_OPERATION_SPEECH,
    MEDIA_OPERATION_TRANSCRIBE,
    MEDIA_OPERATION_VIDEO_CREATE,
    MEDIA_OPERATION_VIDEO_RETRIEVE,
    MEDIA_SHAPE_ASSEMBLYAI_TRANSCRIPTS,
    MEDIA_SHAPE_CUSTOM_ASYNC_JSON,
    MEDIA_SHAPE_DEEPGRAM_AUDIO,
    MEDIA_SHAPE_ELEVENLABS_AUDIO,
    MEDIA_SHAPE_FAL_QUEUE,
    MEDIA_SHAPE_KLING_TASKS,
    MEDIA_SHAPE_LUMA_GENERATIONS,
    MEDIA_SHAPE_MINIMAX_MEDIA,
    MEDIA_SHAPE_REPLICATE_PREDICTIONS,
    MEDIA_SHAPE_RUNWAY_TASKS,
    MEDIA_SHAPE_STABILITY_AUDIO,
    MEDIA_SHAPES,
    assemblyai_transcript_surfaces,
    custom_async_json_surfaces,
    deepgram_audio_surfaces,
    elevenlabs_audio_surfaces,
    fal_queue_surfaces,
    kling_task_surfaces,
    luma_generation_surfaces,
    minimax_media_surfaces,
    replicate_prediction_surfaces,
    runway_task_surfaces,
    stability_audio_surfaces,
)
from my_claude_code.config.reasoning import ReasoningPreference
from my_claude_code.core.failures import ExecutionFailure
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.media import auth_signers
from my_claude_code.providers.media.auth_signers import (
    auth_headers_for_driver,
    parse_kling_credential,
    sign_kling_hs256_jwt,
)
from my_claude_code.providers.media.jobs import PinnedMediaClient, parse_driver_job
from my_claude_code.providers.media.leaf import MediaLeaf
from my_claude_code.providers.rate_limit import ProviderRateLimiter

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 12
WAV = b"RIFF\x24\x00\x00\x00WAVEfmt "

WAVE2_SHAPES: tuple[str, ...] = (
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
    filename: str = "clip.wav",
    content_type: str = "audio/wav",
    data: bytes = WAV,
) -> MediaUpload:
    return MediaUpload(
        field=field,
        filename=filename,
        content_type=content_type,
        size=len(data),
        sha256="cafebabe",
        file=io.BytesIO(data),
    )


def _config(base_url: str, api_key: str = "test-key-value") -> ProviderConfig:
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


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


async def _run_single(leaf: MediaLeaf, attempt: MediaAttempt) -> MediaResponse:
    chunks = [chunk async for chunk in leaf.execute(attempt, request_id="req-w2")]
    assert len(chunks) == 1
    assert isinstance(chunks[0], MediaResponse)
    return chunks[0]


# ----------------------------------------------------------- coverage & safety


def test_all_34_shapes_registered_and_non_idempotent() -> None:
    shape_constants = {
        value
        for name, value in vars(media_surfaces).items()
        if name.startswith("MEDIA_SHAPE_") and isinstance(value, str)
    }
    assert len(shape_constants) == 34
    assert shape_constants == set(MEDIA_SHAPES)
    assert set(MEDIA_DRIVERS.keys()) == shape_constants
    for shape in WAVE2_SHAPES:
        spec = driver_spec_for_shape(shape)
        assert isinstance(spec, MediaDriverSpec)
        assert spec.driver_id == shape
        assert spec.idempotent_submit is False


def test_no_eval_exec_or_dynamic_import_in_drivers_and_auth_signers() -> None:
    for mod in (media_drivers, auth_signers):
        source = Path(mod.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"eval", "exec", "__import__"}


# ----------------------------------------------------------- auth_signers


def test_sign_kling_hs256_jwt_deterministic_and_validates_format() -> None:
    token_pair = sign_kling_hs256_jwt(
        "ak_demo", "sk_secret", ttl_seconds=600, now=1_700_000_000
    )
    token_comp = sign_kling_hs256_jwt(
        "ak_demo:sk_secret", ttl_seconds=600, now=1_700_000_000
    )
    assert token_pair == token_comp

    parts = token_pair.split(".")
    assert len(parts) == 3
    header = json.loads(_b64url_decode(parts[0]))
    payload = json.loads(_b64url_decode(parts[1]))
    assert header == {"alg": "HS256", "typ": "JWT"}
    assert payload["iss"] == "ak_demo"
    assert payload["nbf"] == 1_699_999_995
    assert payload["exp"] == 1_700_000_600
    assert payload["exp"] > payload["nbf"]

    signing_input = f"{parts[0]}.{parts[1]}".encode("ascii")
    expected_sig = hmac.new(b"sk_secret", signing_input, hashlib.sha256).digest()
    assert _b64url_decode(parts[2]) == expected_sig

    with pytest.raises(ValueError):
        parse_kling_credential("missing-colon")
    with pytest.raises(ValueError):
        sign_kling_hs256_jwt("no-colon-here")
    with pytest.raises(ValueError):
        sign_kling_hs256_jwt("ak_demo:", None)
    with pytest.raises(ValueError):
        sign_kling_hs256_jwt("ak_demo", "sk_secret", ttl_seconds=0)


def test_auth_headers_for_all_modes() -> None:
    assert auth_headers_for_driver(MEDIA_DRIVERS[MEDIA_SHAPE_FAL_QUEUE], "k1") == {
        "Authorization": "Key k1"
    }
    assert auth_headers_for_driver(
        MEDIA_DRIVERS[MEDIA_SHAPE_REPLICATE_PREDICTIONS], "r1"
    ) == {"Authorization": "Token r1"}
    assert auth_headers_for_driver(MEDIA_DRIVERS[MEDIA_SHAPE_DEEPGRAM_AUDIO], "d1") == {
        "Authorization": "Token d1"
    }
    assert auth_headers_for_driver(
        MEDIA_DRIVERS[MEDIA_SHAPE_ASSEMBLYAI_TRANSCRIPTS], "a1"
    ) == {"Authorization": "a1"}
    assert auth_headers_for_driver(
        MEDIA_DRIVERS[MEDIA_SHAPE_ELEVENLABS_AUDIO], "e1"
    ) == {"xi-api-key": "e1"}
    assert auth_headers_for_driver(MEDIA_DRIVERS[MEDIA_SHAPE_RUNWAY_TASKS], "rw1") == {
        "Authorization": "Bearer rw1"
    }
    assert auth_headers_for_driver(
        MEDIA_DRIVERS[MEDIA_SHAPE_CUSTOM_ASYNC_JSON],
        "c1",
        auth_header_override="x-custom-token",
    ) == {"x-custom-token": "c1"}
    kling_hdr = auth_headers_for_driver(
        MEDIA_DRIVERS[MEDIA_SHAPE_KLING_TASKS], "ak1:sk1", now=1_700_000_000
    )
    assert kling_hdr["Authorization"].startswith("Bearer ey")
    assert auth_headers_for_driver(MEDIA_DRIVERS[MEDIA_SHAPE_RUNWAY_TASKS], "") == {}
    none_spec = MediaDriverSpec(
        driver_id="none_test", protocol_mode="sync_json", auth_mode="none"
    )
    assert auth_headers_for_driver(none_spec, "ignored") == {}


# ------------------------------------------- poll host allowlist & SSRF guard


@pytest.mark.parametrize(
    ("shape", "allowed_host", "lookalike_host"),
    [
        (MEDIA_SHAPE_FAL_QUEUE, "queue.fal.run", "evilfal.run"),
        (MEDIA_SHAPE_FAL_QUEUE, "v3.fal.ai", "evilfal.ai"),
        (
            MEDIA_SHAPE_REPLICATE_PREDICTIONS,
            "api.replicate.com",
            "evilapi.replicate.com",
        ),
        (
            MEDIA_SHAPE_REPLICATE_PREDICTIONS,
            "cdn.replicate.delivery",
            "evilreplicate.delivery",
        ),
        (MEDIA_SHAPE_RUNWAY_TASKS, "api.dev.runwayml.com", "evilrunwayml.com"),
        (MEDIA_SHAPE_KLING_TASKS, "api.klingai.com", "evilklingai.com"),
        (MEDIA_SHAPE_LUMA_GENERATIONS, "api.lumalabs.ai", "evillumalabs.ai"),
        (MEDIA_SHAPE_MINIMAX_MEDIA, "api.minimax.io", "evilminimax.io"),
        (
            MEDIA_SHAPE_ASSEMBLYAI_TRANSCRIPTS,
            "api.assemblyai.com",
            "evilassemblyai.com",
        ),
    ],
)
def test_wave2_poll_host_allowlist_dot_bounded(
    shape: str, allowed_host: str, lookalike_host: str
) -> None:
    spec = MEDIA_DRIVERS[shape]
    base = "https://gateway.example.com"
    assert poll_host_allowed(f"https://{allowed_host}/status/1", spec, base) is True
    assert poll_host_allowed(f"https://{lookalike_host}/status/1", spec, base) is False
    assert (
        poll_host_allowed("https://169.254.169.254/latest/meta-data", spec, base)
        is False
    )


# ------------------------------------------- async status_map normalization


def test_parse_driver_job_honors_status_map_and_dotted_paths() -> None:
    fal_job = parse_driver_job(
        json.dumps(
            {
                "request_id": "fal-123",
                "status": "IN_QUEUE",
                "status_url": "https://queue.fal.run/fal-ai/flux/requests/fal-123/status",
                "response_url": "https://queue.fal.run/fal-ai/flux/requests/fal-123",
            }
        ).encode("utf-8"),
        MEDIA_DRIVERS[MEDIA_SHAPE_FAL_QUEUE],
    )
    assert fal_job is not None
    assert fal_job.id == "fal-123"
    assert fal_job.status == "queued"
    assert (
        fal_job.poll_url == "https://queue.fal.run/fal-ai/flux/requests/fal-123/status"
    )

    rep_job = parse_driver_job(
        json.dumps(
            {
                "id": "rep-1",
                "status": "starting",
                "urls": {"get": "https://api.replicate.com/v1/predictions/rep-1"},
                "output": ["https://replicate.delivery/out.mp4"],
            }
        ).encode("utf-8"),
        MEDIA_DRIVERS[MEDIA_SHAPE_REPLICATE_PREDICTIONS],
    )
    assert rep_job is not None
    assert rep_job.status == "queued"
    assert rep_job.poll_url == "https://api.replicate.com/v1/predictions/rep-1"
    assert rep_job.content_url == "https://replicate.delivery/out.mp4"

    luma_job = parse_driver_job(
        json.dumps(
            {
                "id": "luma-1",
                "state": "dreaming",
                "assets": {"video": "https://storage.lumalabs.ai/v.mp4"},
            }
        ).encode("utf-8"),
        MEDIA_DRIVERS[MEDIA_SHAPE_LUMA_GENERATIONS],
    )
    assert luma_job is not None
    assert luma_job.status == "in_progress"
    assert luma_job.content_url == "https://storage.lumalabs.ai/v.mp4"

    kling_job = parse_driver_job(
        json.dumps(
            {
                "data": {
                    "task_id": "kling-99",
                    "task_status": "succeed",
                    "task_result": {
                        "videos": [{"url": "https://cdn.klingai.com/k.mp4"}]
                    },
                }
            }
        ).encode("utf-8"),
        MEDIA_DRIVERS[MEDIA_SHAPE_KLING_TASKS],
    )
    assert kling_job is not None
    assert kling_job.id == "kling-99"
    assert kling_job.status == "completed"
    assert kling_job.progress == 100
    assert kling_job.content_url == "https://cdn.klingai.com/k.mp4"

    minimax_job = parse_driver_job(
        json.dumps(
            {
                "task_id": "mm-7",
                "status": "Fail",
                "base_resp": {"status_msg": "content filtered"},
            }
        ).encode("utf-8"),
        MEDIA_DRIVERS[MEDIA_SHAPE_MINIMAX_MEDIA],
    )
    assert minimax_job is not None
    assert minimax_job.id == "mm-7"
    assert minimax_job.status == "failed"
    assert minimax_job.error_message == "content filtered"

    aai_job = parse_driver_job(
        json.dumps({"id": "aai-1", "status": "error", "error": "bad audio"}).encode(
            "utf-8"
        ),
        MEDIA_DRIVERS[MEDIA_SHAPE_ASSEMBLYAI_TRANSCRIPTS],
    )
    assert aai_job is not None
    assert aai_job.status == "failed"
    assert aai_job.error_message == "bad audio"

    runway_job = parse_driver_job(
        json.dumps(
            {
                "id": "rw-1",
                "status": "RUNNING",
                "progress": 0.45,
                "output": ["https://cdn.runwayml.com/r.mp4"],
            }
        ).encode("utf-8"),
        MEDIA_DRIVERS[MEDIA_SHAPE_RUNWAY_TASKS],
    )
    assert runway_job is not None
    assert runway_job.status == "in_progress"
    assert runway_job.progress == 45
    assert runway_job.content_url == "https://cdn.runwayml.com/r.mp4"


# ------------------------------------------- fake-upstream wire round trips


def test_all_11_wave2_drivers_fake_upstream_round_trips() -> None:
    async def run() -> None:
        # 1. fal_queue (submit + poll + SSRF block)
        seen: list[httpx.Request] = []

        def fal_handler(req: httpx.Request) -> httpx.Response:
            seen.append(req)
            if req.method == "POST":
                return httpx.Response(
                    200,
                    json={
                        "request_id": "fal-r1",
                        "status": "IN_QUEUE",
                        "status_url": "https://queue.fal.run/fal-ai/kling/requests/fal-r1/status",
                        "response_url": "https://queue.fal.run/fal-ai/kling/requests/fal-r1",
                    },
                )
            return httpx.Response(
                200,
                json={"request_id": "fal-r1", "status": "COMPLETED"},
            )

        fal_leaf = MediaLeaf(
            provider_id="fal",
            config=_config("https://queue.fal.run", "fal_secret"),
            surfaces=fal_queue_surfaces(),
            rate_limiter=_limiter(),
            transport=httpx.MockTransport(fal_handler),
            resolve_host=_public_resolve,
        )
        try:
            ans = await _run_single(
                fal_leaf,
                MediaAttempt(
                    request=MediaRequest(
                        operation=MEDIA_OPERATION_VIDEO_CREATE,
                        rail=MediaRail.VIDEO,
                        model="fal/fal-ai/kling",
                        body={"prompt": "dawn", "seconds": 5},
                    ),
                    resolved=_resolved("fal", "fal-ai/kling"),
                ),
            )
            assert seen[0].url.path == "/fal-ai/kling"
            assert seen[0].headers["Authorization"] == "Key fal_secret"
            assert json.loads(seen[0].content) == {"prompt": "dawn", "duration": 5}
            assert (
                ans.poll_url
                == "https://queue.fal.run/fal-ai/kling/requests/fal-r1/status"
            )
            pinned = PinnedMediaClient(
                fal_leaf, key_index=0, state=None, health=RouteHealthRegistry()
            )
            polled = await pinned.call(
                MEDIA_OPERATION_VIDEO_RETRIEVE,
                "fal-r1",
                model="fal-ai/kling",
                request_id="req-poll",
                job_dialect=MEDIA_SHAPE_FAL_QUEUE,
                poll_url=ans.poll_url,
            )
            assert polled.status_code == 200
            assert seen[1].headers["Authorization"] == "Key fal_secret"
        finally:
            await fal_leaf.cleanup()

        # Verify SSRF metadata IP blocked even when hostname matches suffix.
        blocked_leaf = MediaLeaf(
            provider_id="fal",
            config=_config("https://gateway.example.com", "fal_secret"),
            surfaces=fal_queue_surfaces(),
            rate_limiter=_limiter(),
            transport=httpx.MockTransport(fal_handler),
            resolve_host=_metadata_resolve,
        )
        try:
            pinned_blocked = PinnedMediaClient(
                blocked_leaf, key_index=0, state=None, health=RouteHealthRegistry()
            )
            with pytest.raises(ExecutionFailure):
                await pinned_blocked.call(
                    MEDIA_OPERATION_VIDEO_RETRIEVE,
                    "fal-r1",
                    model="fal-ai/kling",
                    request_id="req-ssrf",
                    job_dialect=MEDIA_SHAPE_FAL_QUEUE,
                    poll_url="https://queue.fal.run/status/fal-r1",
                )
        finally:
            await blocked_leaf.cleanup()

        # 2. replicate_predictions
        rep_seen: list[httpx.Request] = []

        def rep_handler(req: httpx.Request) -> httpx.Response:
            rep_seen.append(req)
            return httpx.Response(
                201,
                json={
                    "id": "rep-42",
                    "status": "starting",
                    "urls": {"get": "https://api.replicate.com/v1/predictions/rep-42"},
                },
            )

        rep_leaf = MediaLeaf(
            provider_id="replicate",
            config=_config("https://api.replicate.com", "r8_tok"),
            surfaces=replicate_prediction_surfaces(),
            rate_limiter=_limiter(),
            transport=httpx.MockTransport(rep_handler),
            resolve_host=_public_resolve,
        )
        try:
            ans = await _run_single(
                rep_leaf,
                MediaAttempt(
                    request=MediaRequest(
                        operation=MEDIA_OPERATION_VIDEO_CREATE,
                        rail=MediaRail.VIDEO,
                        model="replicate/minimax/video-01",
                        body={"prompt": "surf", "seconds": 6},
                    ),
                    resolved=_resolved("replicate", "minimax/video-01"),
                ),
            )
            assert rep_seen[0].url.path == "/v1/predictions"
            assert rep_seen[0].headers["Authorization"] == "Token r8_tok"
            assert json.loads(rep_seen[0].content) == {
                "input": {"prompt": "surf", "duration": 6},
                "model": "minimax/video-01",
            }
            assert ans.poll_url == "https://api.replicate.com/v1/predictions/rep-42"
        finally:
            await rep_leaf.cleanup()

        # 3. runway_tasks
        rw_seen: list[httpx.Request] = []

        def rw_handler(req: httpx.Request) -> httpx.Response:
            rw_seen.append(req)
            return httpx.Response(200, json={"id": "rw-9", "status": "PENDING"})

        rw_leaf = MediaLeaf(
            provider_id="runway",
            config=_config("https://api.dev.runwayml.com", "rw_key"),
            surfaces=runway_task_surfaces(),
            rate_limiter=_limiter(),
            transport=httpx.MockTransport(rw_handler),
            resolve_host=_public_resolve,
        )
        try:
            await _run_single(
                rw_leaf,
                MediaAttempt(
                    request=MediaRequest(
                        operation=MEDIA_OPERATION_VIDEO_CREATE,
                        rail=MediaRail.VIDEO,
                        model="runway/gen3a_turbo",
                        body={
                            "prompt": "city",
                            "image_url": "https://img.example/1.png",
                            "seconds": 5,
                            "aspect_ratio": "1280:768",
                        },
                    ),
                    resolved=_resolved("runway", "gen3a_turbo"),
                ),
            )
            assert rw_seen[0].url.path == "/v1/image_to_video"
            assert rw_seen[0].headers["Authorization"] == "Bearer rw_key"
            assert json.loads(rw_seen[0].content) == {
                "model": "gen3a_turbo",
                "promptText": "city",
                "promptImage": "https://img.example/1.png",
                "duration": 5,
                "ratio": "1280:768",
            }
        finally:
            await rw_leaf.cleanup()

        # 4. kling_tasks (HS256 JWT auth + nested data.task_id)
        kl_seen: list[httpx.Request] = []

        def kl_handler(req: httpx.Request) -> httpx.Response:
            kl_seen.append(req)
            return httpx.Response(
                200, json={"data": {"task_id": "kl-1", "task_status": "submitted"}}
            )

        kl_leaf = MediaLeaf(
            provider_id="kling",
            config=_config("https://api.klingai.com", "ak_live:sk_live"),
            surfaces=kling_task_surfaces(),
            rate_limiter=_limiter(),
            transport=httpx.MockTransport(kl_handler),
            resolve_host=_public_resolve,
        )
        try:
            await _run_single(
                kl_leaf,
                MediaAttempt(
                    request=MediaRequest(
                        operation=MEDIA_OPERATION_VIDEO_CREATE,
                        rail=MediaRail.VIDEO,
                        model="kling/kling-v1-6",
                        body={"prompt": "forest", "seconds": 5},
                    ),
                    resolved=_resolved("kling", "kling-v1-6"),
                ),
            )
            assert kl_seen[0].url.path == "/v1/videos/text2video"
            bearer = kl_seen[0].headers["Authorization"].removeprefix("Bearer ")
            hdr = json.loads(_b64url_decode(bearer.split(".")[0]))
            pld = json.loads(_b64url_decode(bearer.split(".")[1]))
            assert hdr == {"alg": "HS256", "typ": "JWT"}
            assert pld["iss"] == "ak_live"
            assert json.loads(kl_seen[0].content) == {
                "model_name": "kling-v1-6",
                "prompt": "forest",
                "duration": "5",
            }
        finally:
            await kl_leaf.cleanup()

        # 5. luma_generations
        lu_seen: list[httpx.Request] = []

        def lu_handler(req: httpx.Request) -> httpx.Response:
            lu_seen.append(req)
            return httpx.Response(200, json={"id": "lu-1", "state": "queued"})

        lu_leaf = MediaLeaf(
            provider_id="luma",
            config=_config("https://api.lumalabs.ai", "luma_key"),
            surfaces=luma_generation_surfaces(),
            rate_limiter=_limiter(),
            transport=httpx.MockTransport(lu_handler),
            resolve_host=_public_resolve,
        )
        try:
            await _run_single(
                lu_leaf,
                MediaAttempt(
                    request=MediaRequest(
                        operation=MEDIA_OPERATION_VIDEO_CREATE,
                        rail=MediaRail.VIDEO,
                        model="luma/ray-2",
                        body={"prompt": "nebula", "start_frame": "https://img/a.png"},
                    ),
                    resolved=_resolved("luma", "ray-2"),
                ),
            )
            assert lu_seen[0].url.path == "/dream-machine/v1/generations"
            assert json.loads(lu_seen[0].content) == {
                "model": "ray-2",
                "prompt": "nebula",
                "keyframes": {"frame0": {"type": "image", "url": "https://img/a.png"}},
            }
        finally:
            await lu_leaf.cleanup()

        # 6. minimax_media (submit + query-param poll path)
        mm_seen: list[httpx.Request] = []

        def mm_handler(req: httpx.Request) -> httpx.Response:
            mm_seen.append(req)
            if req.method == "POST":
                return httpx.Response(
                    200, json={"task_id": "mm-88", "status": "Preparing"}
                )
            return httpx.Response(200, json={"task_id": "mm-88", "status": "Success"})

        mm_leaf = MediaLeaf(
            provider_id="minimax",
            config=_config("https://api.minimax.io", "mm_key"),
            surfaces=minimax_media_surfaces(),
            rate_limiter=_limiter(),
            transport=httpx.MockTransport(mm_handler),
            resolve_host=_public_resolve,
        )
        try:
            await _run_single(
                mm_leaf,
                MediaAttempt(
                    request=MediaRequest(
                        operation=MEDIA_OPERATION_VIDEO_CREATE,
                        rail=MediaRail.VIDEO,
                        model="minimax/video-01",
                        body={"prompt": "waves", "seconds": 6},
                    ),
                    resolved=_resolved("minimax", "video-01"),
                ),
            )
            pinned_mm = PinnedMediaClient(
                mm_leaf, key_index=0, state=None, health=RouteHealthRegistry()
            )
            await pinned_mm.call(
                MEDIA_OPERATION_VIDEO_RETRIEVE,
                "mm-88",
                model="video-01",
                request_id="req-mm-poll",
                job_dialect=MEDIA_SHAPE_MINIMAX_MEDIA,
            )
            assert mm_seen[0].url.path == "/v1/video_generation"
            assert (
                str(mm_seen[1].url)
                == "https://api.minimax.io/v1/query/video_generation?task_id=mm-88"
            )
        finally:
            await mm_leaf.cleanup()

        # 7. elevenlabs_audio (xi-api-key + {voice_id} path + sync binary)
        el_seen: list[httpx.Request] = []

        def el_handler(req: httpx.Request) -> httpx.Response:
            el_seen.append(req)
            return httpx.Response(
                200, headers={"content-type": "audio/mpeg"}, content=b"ID3mp3"
            )

        el_leaf = MediaLeaf(
            provider_id="elevenlabs",
            config=_config("https://api.elevenlabs.io", "xi_key"),
            surfaces=elevenlabs_audio_surfaces(),
            rate_limiter=_limiter(),
            transport=httpx.MockTransport(el_handler),
            resolve_host=_public_resolve,
        )
        try:
            ans = await _run_single(
                el_leaf,
                MediaAttempt(
                    request=MediaRequest(
                        operation=MEDIA_OPERATION_SPEECH,
                        rail=MediaRail.TTS,
                        model="elevenlabs/eleven_multilingual_v2",
                        body={"input": "hello there", "voice": "EXAVITQu4vr4xnSDxMaL"},
                    ),
                    resolved=_resolved("elevenlabs", "eleven_multilingual_v2"),
                ),
            )
            assert el_seen[0].url.path == "/v1/text-to-speech/EXAVITQu4vr4xnSDxMaL"
            assert el_seen[0].headers["xi-api-key"] == "xi_key"
            assert json.loads(el_seen[0].content) == {
                "text": "hello there",
                "model_id": "eleven_multilingual_v2",
            }
            assert ans.body == b"ID3mp3"
        finally:
            await el_leaf.cleanup()

        # 8. deepgram_audio (Token header + ASR JSON extraction + TTS binary)
        dg_seen: list[httpx.Request] = []

        def dg_handler(req: httpx.Request) -> httpx.Response:
            dg_seen.append(req)
            if req.url.path == "/v1/listen":
                return httpx.Response(
                    200,
                    json={
                        "metadata": {"duration": 2.5},
                        "results": {
                            "channels": [
                                {"alternatives": [{"transcript": "deepgram works"}]}
                            ]
                        },
                    },
                )
            return httpx.Response(
                200, headers={"content-type": "audio/mpeg"}, content=b"DGTTS"
            )

        dg_leaf = MediaLeaf(
            provider_id="deepgram",
            config=_config("https://api.deepgram.com", "dg_key"),
            surfaces=deepgram_audio_surfaces(),
            rate_limiter=_limiter(),
            transport=httpx.MockTransport(dg_handler),
            resolve_host=_public_resolve,
        )
        try:
            asr_ans = await _run_single(
                dg_leaf,
                MediaAttempt(
                    request=MediaRequest(
                        operation=MEDIA_OPERATION_TRANSCRIBE,
                        rail=MediaRail.ASR,
                        model="deepgram/nova-3",
                        body={},
                        uploads=(_upload(),),
                    ),
                    resolved=_resolved("deepgram", "nova-3"),
                ),
            )
            assert dg_seen[0].headers["Authorization"] == "Token dg_key"
            assert dg_seen[0].headers["Content-Type"] == "audio/wav"
            assert dg_seen[0].content == WAV
            assert json.loads(asr_ans.body) == {
                "text": "deepgram works",
                "duration": 2.5,
            }

            tts_ans = await _run_single(
                dg_leaf,
                MediaAttempt(
                    request=MediaRequest(
                        operation=MEDIA_OPERATION_SPEECH,
                        rail=MediaRail.TTS,
                        model="deepgram/aura-asteria-en",
                        body={"input": "speak now"},
                    ),
                    resolved=_resolved("deepgram", "aura-asteria-en"),
                ),
            )
            assert dg_seen[1].url.path == "/v1/speak"
            assert dg_seen[1].headers["Authorization"] == "Token dg_key"
            assert tts_ans.body == b"DGTTS"
        finally:
            await dg_leaf.cleanup()

        # 9. assemblyai_transcripts (bare Authorization header)
        aai_seen: list[httpx.Request] = []

        def aai_handler(req: httpx.Request) -> httpx.Response:
            aai_seen.append(req)
            return httpx.Response(200, json={"id": "aai-5", "status": "queued"})

        aai_leaf = MediaLeaf(
            provider_id="assemblyai",
            config=_config("https://api.assemblyai.com", "aai_raw"),
            surfaces=assemblyai_transcript_surfaces(),
            rate_limiter=_limiter(),
            transport=httpx.MockTransport(aai_handler),
            resolve_host=_public_resolve,
        )
        try:
            await _run_single(
                aai_leaf,
                MediaAttempt(
                    request=MediaRequest(
                        operation=MEDIA_OPERATION_TRANSCRIBE,
                        rail=MediaRail.ASR,
                        model="assemblyai/best",
                        body={
                            "audio_url": "https://cdn.example/a.mp3",
                            "language": "en",
                        },
                    ),
                    resolved=_resolved("assemblyai", "best"),
                ),
            )
            assert aai_seen[0].url.path == "/v2/transcript"
            assert aai_seen[0].headers["Authorization"] == "aai_raw"
            assert json.loads(aai_seen[0].content) == {
                "audio_url": "https://cdn.example/a.mp3",
                "language_code": "en",
            }
        finally:
            await aai_leaf.cleanup()

        # 10. stability_audio (multipart binary)
        st_seen: list[httpx.Request] = []

        def st_handler(req: httpx.Request) -> httpx.Response:
            st_seen.append(req)
            return httpx.Response(
                200, headers={"content-type": "image/png"}, content=PNG
            )

        st_leaf = MediaLeaf(
            provider_id="stability",
            config=_config("https://api.stability.ai", "sk-stab"),
            surfaces=stability_audio_surfaces(),
            rate_limiter=_limiter(),
            transport=httpx.MockTransport(st_handler),
            resolve_host=_public_resolve,
        )
        try:
            ans = await _run_single(
                st_leaf,
                MediaAttempt(
                    request=MediaRequest(
                        operation=MEDIA_OPERATION_IMAGE_GENERATE,
                        rail=MediaRail.IMAGE,
                        model="stability/core",
                        body={"prompt": "lighthouse", "output_format": "png"},
                    ),
                    resolved=_resolved("stability", "core"),
                ),
            )
            assert st_seen[0].url.path == "/v2beta/stable-image/generate/core"
            assert st_seen[0].headers["Authorization"] == "Bearer sk-stab"
            assert st_seen[0].headers["Content-Type"].startswith("multipart/form-data;")
            assert ans.body == PNG
        finally:
            await st_leaf.cleanup()

        # 11. custom_async_json (declarative dotted renames + custom auth header)
        cu_seen: list[httpx.Request] = []

        def cu_handler(req: httpx.Request) -> httpx.Response:
            cu_seen.append(req)
            return httpx.Response(
                200,
                json={
                    "id": "cu-7",
                    "status": "pending",
                    "status_url": "https://custom.example/jobs/cu-7",
                },
            )

        cu_leaf = MediaLeaf(
            provider_id="custom_vid",
            config=_config("https://custom.example", "cu_secret"),
            surfaces=custom_async_json_surfaces(
                create_path="api/submit",
                retrieve_path="api/jobs/{id}",
                auth_header="x-api-key",
                renames=(("prompt", "inputs.text"), ("seconds", "options.duration")),
            ),
            rate_limiter=_limiter(),
            transport=httpx.MockTransport(cu_handler),
            resolve_host=_public_resolve,
        )
        try:
            ans = await _run_single(
                cu_leaf,
                MediaAttempt(
                    request=MediaRequest(
                        operation=MEDIA_OPERATION_VIDEO_CREATE,
                        rail=MediaRail.VIDEO,
                        model="custom_vid/my-model",
                        body={"prompt": "mountain", "seconds": 4},
                    ),
                    resolved=_resolved("custom_vid", "my-model"),
                ),
            )
            assert cu_seen[0].url.path == "/api/submit"
            assert cu_seen[0].headers["x-api-key"] == "cu_secret"
            assert json.loads(cu_seen[0].content) == {
                "inputs": {"text": "mountain"},
                "options": {"duration": 4},
                "model": "my-model",
            }
            assert ans.poll_url == "https://custom.example/jobs/cu-7"
        finally:
            await cu_leaf.cleanup()

    asyncio.run(run())
