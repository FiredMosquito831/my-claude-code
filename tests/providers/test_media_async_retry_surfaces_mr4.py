"""Tests for PR-MR-4 (`v8.97.0`): M-04, M-06, M-15, and M-25."""

import asyncio
import json
import socket
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from my_claude_code.application.media.request import (
    MediaAttempt,
    MediaRail,
    MediaRequest,
)
from my_claude_code.application.route_health import RouteHealthRegistry
from my_claude_code.application.routing import ResolvedModel
from my_claude_code.config.media_surfaces import (
    AGNES_VIDEO_POLL_PATH,
    MEDIA_OPERATION_IMAGE_GENERATE,
    MEDIA_OPERATION_SPEECH,
    MEDIA_OPERATION_TRANSCRIBE,
    MEDIA_OPERATION_VIDEO_CREATE,
    MEDIA_OPERATION_VIDEO_RETRIEVE,
    MEDIA_SHAPE_AGNES_ASYNC,
    MEDIA_SHAPE_OPENAI_IMAGES,
    image_generation_surface,
    surface_for,
)
from my_claude_code.config.provider_catalog import PROVIDER_CATALOG
from my_claude_code.config.reasoning import ReasoningPreference
from my_claude_code.config.settings import Settings
from my_claude_code.core import request_log
from my_claude_code.core.failures import ExecutionFailure
from my_claude_code.core.openai_videos import (
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_IN_PROGRESS,
    STATUS_QUEUED,
    normalise_status,
    parse_job,
    video_object,
)
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.chatgpt_oauth.credentials import ChatGPTOAuthCredentials
from my_claude_code.providers.media.adapters import build_wire_body
from my_claude_code.providers.media.chatgpt_oauth import ChatGPTOAuthMediaNode
from my_claude_code.providers.media.jobs import PinnedMediaClient
from my_claude_code.providers.media.leaf import MediaLeaf
from my_claude_code.providers.media.registry import MediaRegistry
from my_claude_code.providers.rate_limit import ProviderRateLimiter
from tests.api.support import create_test_app

TOKEN = "proxy-" + "m" * 24
TEST_KEY = "sk-test-" + "k" * 32


def _public_resolve(host: str, port: int) -> list[tuple[Any, ...]]:
    del host
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]


def _image_attempt(model: str = "xai/grok-2-image") -> MediaAttempt:
    provider_id, _, model_id = model.partition("/")
    return MediaAttempt(
        request=MediaRequest(
            operation=MEDIA_OPERATION_IMAGE_GENERATE,
            rail=MediaRail.IMAGE,
            model=model,
            body={"prompt": "lighthouse"},
        ),
        resolved=ResolvedModel(
            original_model=model,
            provider_id=provider_id,
            provider_model=model_id,
            provider_model_ref=model,
            reasoning_preference=ReasoningPreference.INHERIT,
        ),
    )


def _config(
    *, base_url: str = "https://api.example.com/v1", routes_around: bool = False
) -> ProviderConfig:
    return ProviderConfig(
        api_key=TEST_KEY,
        base_url=base_url,
        http_read_timeout=10.0,
        http_connect_timeout=5.0,
        http_write_timeout=5.0,
        retry_attempts=2,
        retry_backoff_base_seconds=0.0,
        retry_backoff_max_seconds=0.0,
        retry_backoff_jitter_seconds=0.0,
        routes_around_model=routes_around,
    )


def _limiter(
    *, max_retries: int = 1, routes_around: bool = False
) -> ProviderRateLimiter:
    return ProviderRateLimiter(
        rate_limit=0,
        rate_window=60.0,
        max_concurrency=4,
        max_retries=max_retries,
        backoff_base_seconds=0.0,
        backoff_max_seconds=0.0,
        backoff_jitter_seconds=0.0,
        routes_around_model=routes_around,
    )


async def _drain(node: MediaLeaf | ChatGPTOAuthMediaNode, attempt: MediaAttempt) -> Any:
    return [chunk async for chunk in node.execute(attempt)]


def _media_job_rows(tmp_path: Path) -> list[dict[str, Any]]:
    request_log.reset_request_log_stores()
    conn = sqlite3.connect(tmp_path / "requests.db")
    conn.row_factory = sqlite3.Row
    try:
        return [
            dict(row)
            for row in conn.execute("SELECT * FROM media_jobs ORDER BY created_at")
        ]
    finally:
        conn.close()


# ---------------------------------------------------------------- M-04: Retry safety


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_m04_leaf_does_not_retry_ambiguous_5xx_post_when_default_off(
    status: int,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status, json={"error": {"message": f"err {status}"}})

    leaf = MediaLeaf(
        provider_id="xai",
        config=_config(),
        surfaces=(image_generation_surface(),),
        rate_limiter=_limiter(max_retries=2),
        transport=httpx.MockTransport(handler),
        retry_ambiguous_post=False,
    )

    async def run() -> None:
        with pytest.raises(ExecutionFailure):
            await _drain(leaf, _image_attempt())
        await leaf.cleanup()

    asyncio.run(run())
    assert calls == 1


@pytest.mark.parametrize(
    "exc_cls",
    [httpx.ReadTimeout, httpx.RemoteProtocolError],
)
def test_m04_leaf_does_not_retry_post_send_transport_errors_when_off(
    exc_cls: type[httpx.TransportError],
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise exc_cls("dropped after send", request=request)

    leaf = MediaLeaf(
        provider_id="xai",
        config=_config(),
        surfaces=(image_generation_surface(),),
        rate_limiter=_limiter(max_retries=2),
        transport=httpx.MockTransport(handler),
        retry_ambiguous_post=False,
    )

    async def run() -> None:
        with pytest.raises(ExecutionFailure):
            await _drain(leaf, _image_attempt())
        await leaf.cleanup()

    asyncio.run(run())
    assert calls == 1


@pytest.mark.parametrize(
    "exc_cls",
    [httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout],
)
def test_m04_leaf_retries_preconnect_errors_even_when_off(
    exc_cls: type[httpx.TransportError],
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise exc_cls("never reached host", request=request)
        return httpx.Response(200, json={"data": [{"b64_json": "AAAA"}]})

    leaf = MediaLeaf(
        provider_id="xai",
        config=_config(),
        surfaces=(image_generation_surface(),),
        rate_limiter=_limiter(max_retries=1),
        transport=httpx.MockTransport(handler),
        retry_ambiguous_post=False,
    )

    async def run() -> None:
        chunks = await _drain(leaf, _image_attempt())
        assert chunks[0].status_code == 200
        await leaf.cleanup()

    asyncio.run(run())
    assert calls == 2


def test_m04_leaf_retries_429_and_get_downloads_when_off() -> None:
    post_calls = 0

    def post_handler(request: httpx.Request) -> httpx.Response:
        nonlocal post_calls
        post_calls += 1
        if post_calls == 1:
            return httpx.Response(429, json={"error": {"message": "rate limited"}})
        return httpx.Response(200, json={"data": [{"b64_json": "AAAA"}]})

    leaf_429 = MediaLeaf(
        provider_id="xai",
        config=_config(routes_around=False),
        surfaces=(image_generation_surface(),),
        rate_limiter=_limiter(max_retries=1, routes_around=False),
        transport=httpx.MockTransport(post_handler),
        retry_ambiguous_post=False,
    )

    get_calls = 0

    def get_handler(request: httpx.Request) -> httpx.Response:
        nonlocal get_calls
        get_calls += 1
        if get_calls == 1:
            return httpx.Response(502, json={"error": {"message": "bad gateway"}})
        return httpx.Response(200, content=b"imgbytes")

    leaf_get = MediaLeaf(
        provider_id="xai",
        config=_config(),
        surfaces=(image_generation_surface(),),
        rate_limiter=_limiter(max_retries=1),
        transport=httpx.MockTransport(get_handler),
        retry_ambiguous_post=False,
        resolve_host=_public_resolve,
    )

    async def run() -> None:
        chunks = await _drain(leaf_429, _image_attempt())
        assert chunks[0].status_code == 200
        downloaded = await leaf_get._download("https://cdn.example.com/pic.png")
        assert downloaded == b"imgbytes"
        await leaf_429.cleanup()
        await leaf_get.cleanup()

    asyncio.run(run())
    assert post_calls == 2
    assert get_calls == 2


def test_m04_leaf_restores_retries_when_setting_enabled() -> None:
    def make_case(status: int, *, enabled: bool) -> int:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                return httpx.Response(status, json={"error": {"message": "transient"}})
            return httpx.Response(200, json={"data": [{"b64_json": "AAAA"}]})

        leaf = MediaLeaf(
            provider_id="xai",
            config=_config(),
            surfaces=(image_generation_surface(),),
            rate_limiter=_limiter(max_retries=1),
            transport=httpx.MockTransport(handler),
            retry_ambiguous_post=enabled,
        )

        async def run() -> None:
            if enabled:
                chunks = await _drain(leaf, _image_attempt())
                assert chunks[0].status_code == 200
            else:
                with pytest.raises(ExecutionFailure):
                    await _drain(leaf, _image_attempt())
            await leaf.cleanup()

        asyncio.run(run())
        return calls

    assert make_case(500, enabled=False) == 1
    assert make_case(500, enabled=True) == 2
    assert make_case(502, enabled=True) == 2


def test_m04_chatgpt_oauth_node_respects_retry_ambiguous_post(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "my_claude_code.providers.media.chatgpt_oauth.load_chatgpt_oauth_credentials",
        lambda **_kwargs: ChatGPTOAuthCredentials(
            access_token="eyJ.fake.token",
            account_id="acct-test-1",
            source_name="env",
        ),
    )

    def make_node(handler: Any, *, retry_ambiguous: bool) -> ChatGPTOAuthMediaNode:
        return ChatGPTOAuthMediaNode(
            provider_id="chatgpt_oauth",
            config=_config(base_url="https://chatgpt.com/backend-api"),
            surfaces=PROVIDER_CATALOG["chatgpt_oauth"].media_surfaces,
            rate_limiter=_limiter(max_retries=1),
            transport=httpx.MockTransport(handler),
            retry_ambiguous_post=retry_ambiguous,
        )

    attempt = _image_attempt("chatgpt_oauth/gpt-image-1")

    # 1) Off: 502 and ReadTimeout do NOT retry.
    calls_502 = 0

    def h_502(request: httpx.Request) -> httpx.Response:
        nonlocal calls_502
        calls_502 += 1
        return httpx.Response(502, json={"error": {"message": "bad gateway"}})

    calls_rt = 0

    def h_rt(request: httpx.Request) -> httpx.Response:
        nonlocal calls_rt
        calls_rt += 1
        raise httpx.ReadTimeout("timeout", request=request)

    # 2) Off: ConnectError DOES retry.
    calls_conn = 0

    def h_conn(request: httpx.Request) -> httpx.Response:
        nonlocal calls_conn
        calls_conn += 1
        raise httpx.ConnectError("refused", request=request)

    # 3) On: 502 DOES retry.
    calls_502_on = 0

    def h_502_on(request: httpx.Request) -> httpx.Response:
        nonlocal calls_502_on
        calls_502_on += 1
        return httpx.Response(502, json={"error": {"message": "bad gateway"}})

    async def run() -> None:
        n1 = make_node(h_502, retry_ambiguous=False)
        n2 = make_node(h_rt, retry_ambiguous=False)
        n3 = make_node(h_conn, retry_ambiguous=False)
        n4 = make_node(h_502_on, retry_ambiguous=True)
        for node in (n1, n2, n3, n4):
            with pytest.raises(ExecutionFailure):
                await _drain(node, attempt)
            await node.cleanup()

    asyncio.run(run())
    assert calls_502 == 1
    assert calls_rt == 1
    assert calls_conn == 2
    assert calls_502_on == 2


# ---------------------------------------------------------------- M-06: Surfaces & Agnes


def test_m06_broken_surfaces_removed_and_agnes_async_added() -> None:
    assert PROVIDER_CATALOG["openai"].media_surfaces == ()
    assert PROVIDER_CATALOG["cloudflare"].media_surfaces == ()

    hf_surfaces = PROVIDER_CATALOG["huggingface"].media_surfaces
    assert surface_for(hf_surfaces, MEDIA_OPERATION_IMAGE_GENERATE) is None
    assert surface_for(hf_surfaces, MEDIA_OPERATION_SPEECH) is not None
    assert surface_for(hf_surfaces, MEDIA_OPERATION_TRANSCRIBE) is not None

    agnes_surfaces = PROVIDER_CATALOG["agnes"].media_surfaces
    assert agnes_surfaces[0].shape == MEDIA_SHAPE_OPENAI_IMAGES
    assert agnes_surfaces[0].operation == MEDIA_OPERATION_IMAGE_GENERATE

    agnes_create = surface_for(agnes_surfaces, MEDIA_OPERATION_VIDEO_CREATE)
    agnes_poll = surface_for(agnes_surfaces, MEDIA_OPERATION_VIDEO_RETRIEVE)
    assert agnes_create is not None
    assert agnes_create.shape == MEDIA_SHAPE_AGNES_ASYNC
    assert agnes_create.path == "videos"
    assert agnes_poll is not None
    assert agnes_poll.shape == MEDIA_SHAPE_AGNES_ASYNC
    assert agnes_poll.path == AGNES_VIDEO_POLL_PATH
    assert "/agnesapi?video_id={id}" in agnes_poll.path


def test_m06_agnes_async_wire_body_modes_and_caps() -> None:
    create_surface = surface_for(
        PROVIDER_CATALOG["agnes"].media_surfaces, MEDIA_OPERATION_VIDEO_CREATE
    )
    assert create_surface is not None
    resolved = ResolvedModel(
        original_model="agnes/agnes-video-2.5-flash",
        provider_id="agnes",
        provider_model="agnes-video-2.5-flash",
        provider_model_ref="agnes/agnes-video-2.5-flash",
        reasoning_preference=ReasoningPreference.INHERIT,
    )

    async def run() -> None:
        # 1) Text mode
        w_text = await build_wire_body(
            create_surface,
            MediaAttempt(
                request=MediaRequest(
                    operation=MEDIA_OPERATION_VIDEO_CREATE,
                    rail=MediaRail.VIDEO,
                    model="agnes/agnes-video-2.5-flash",
                    body={
                        "prompt": "ocean waves",
                        "seconds": 6,
                        "size": "720P",
                        "aspect_ratio": "16:9",
                        "unknown_knob": 1,
                    },
                ),
                resolved=resolved,
            ),
        )
        assert w_text.json == {
            "model": "agnes-video-2.5-flash",
            "prompt": "ocean waves",
            "seconds": "6",
            "size": "720P",
            "aspect_ratio": "16:9",
            "mode": "text",
        }
        assert w_text.not_forwarded == ("unknown_knob",)

        # 2) Keyframe mode (maps legacy image_url -> first_frame)
        w_kf = await build_wire_body(
            create_surface,
            MediaAttempt(
                request=MediaRequest(
                    operation=MEDIA_OPERATION_VIDEO_CREATE,
                    rail=MediaRail.VIDEO,
                    model="agnes/agnes-video-2.5-flash",
                    body={
                        "prompt": "pan right",
                        "image_url": "https://cdn.example.com/frame1.png",
                        "last_frame": "https://cdn.example.com/frame2.png",
                    },
                ),
                resolved=resolved,
            ),
        )
        assert w_kf.json is not None
        assert w_kf.json["mode"] == "keyframe"
        assert w_kf.json["first_frame"] == "https://cdn.example.com/frame1.png"
        assert w_kf.json["last_frame"] == "https://cdn.example.com/frame2.png"
        assert "image_url" not in w_kf.json
        assert "agnes:image_url->first_frame" in w_kf.adaptations

        # 3) Reference mode caps images<=5 and audios<=3
        w_ref = await build_wire_body(
            create_surface,
            MediaAttempt(
                request=MediaRequest(
                    operation=MEDIA_OPERATION_VIDEO_CREATE,
                    rail=MediaRail.VIDEO,
                    model="agnes/agnes-video-2.5-flash",
                    body={
                        "prompt": "dance",
                        "images": [
                            f"https://cdn.example.com/{i}.png" for i in range(7)
                        ],
                        "audios": [
                            f"https://cdn.example.com/{i}.mp3" for i in range(5)
                        ],
                    },
                ),
                resolved=resolved,
            ),
        )
        assert w_ref.json is not None
        assert w_ref.json["mode"] == "reference"
        assert len(w_ref.json["images"]) == 5
        assert len(w_ref.json["audios"]) == 3
        assert "agnes:images_capped_5" in w_ref.adaptations
        assert "agnes:audios_capped_3" in w_ref.adaptations

    asyncio.run(run())


# ---------------------------------------------------------------- M-15: parse_job & status


@pytest.mark.parametrize(
    ("raw_status", "expected"),
    [
        ("in_queue", STATUS_QUEUED),
        ("waiting", STATUS_QUEUED),
        ("created", STATUS_QUEUED),
        ("pending", STATUS_QUEUED),
        ("submitted", STATUS_QUEUED),
        ("generating", STATUS_IN_PROGRESS),
        ("rendering", STATUS_IN_PROGRESS),
        ("active", STATUS_IN_PROGRESS),
        ("running", STATUS_IN_PROGRESS),
        ("processing", STATUS_IN_PROGRESS),
        ("done", STATUS_COMPLETED),
        ("finished", STATUS_COMPLETED),
        ("complete", STATUS_COMPLETED),
        ("completed", STATUS_COMPLETED),
        ("succeeded", STATUS_COMPLETED),
        ("timeout", STATUS_FAILED),
        ("timed_out", STATUS_FAILED),
        ("failed", STATUS_FAILED),
        ("expired", STATUS_FAILED),
    ],
)
def test_m15_normalise_status_synonyms(raw_status: str, expected: str) -> None:
    assert normalise_status(raw_status) == expected


def test_m15_parse_job_progress_percent_duration_seconds_and_urls() -> None:
    parsed = parse_job(
        json.dumps(
            {
                "video_id": "agnes_vid_42",
                "status": "generating",
                "durationSeconds": 8.5,
                "metadata": {"progressPercent": 63},
                "polling_url": "https://openrouter.ai/api/v1/videos/agnes_vid_42",
                "content_url": "https://cdn.example.com/agnes_vid_42.mp4",
            }
        ).encode()
    )
    assert parsed is not None
    assert parsed.id == "agnes_vid_42"
    assert parsed.status == STATUS_IN_PROGRESS
    assert parsed.progress == 63
    assert parsed.seconds == 8.5
    assert parsed.poll_url == "https://openrouter.ai/api/v1/videos/agnes_vid_42"
    assert parsed.content_url == "https://cdn.example.com/agnes_vid_42.mp4"

    # Server-only URLs must never appear in the client-facing Video object.
    obj = video_object(
        {
            "job_id": "video_abc",
            "provider": "agnes",
            "model": "agnes-video-2.5-flash",
            "created_at": 100,
        },
        parsed,
    )
    assert "poll_url" not in obj
    assert "content_url" not in obj
    assert obj["seconds"] == "8.5"
    assert obj["progress"] == 63


# ---------------------------------------------------------------- M-25: poll_url / content_url


def test_m25_video_routes_persist_and_poll_safe_urls_and_drop_ssrf(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    settings = Settings.model_validate(
        {
            "ANTHROPIC_AUTH_TOKEN": TOKEN,
            "OPENROUTER_API_KEY": TEST_KEY,
            "PROVIDER_RETRY_ATTEMPTS": "1",
            "MODEL_VIDEO": "open_router/openai/sora-2",
        }
    )
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.method == "POST":
            return httpx.Response(
                202,
                json={
                    "id": "or_vid_1",
                    "status": "in_queue",
                    "polling_url": "https://openrouter.ai/api/v1/custom-poll/or_vid_1",
                    "content_url": "https://cdn.example.com/final/or_vid_1.mp4",
                },
            )
        if request.url.path == "/api/v1/custom-poll/or_vid_1":
            return httpx.Response(
                200,
                json={"id": "or_vid_1", "status": "done", "durationSeconds": 5},
            )
        raise AssertionError(f"unexpected request {request.method} {request.url}")

    registry = MediaRegistry(
        transport=httpx.MockTransport(handler), resolve_host=_public_resolve
    )
    with TestClient(create_test_app(settings, media=registry)) as client:
        created = client.post(
            "/v1/videos",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json={"prompt": "mountains"},
        )
        assert created.status_code == 200, created.text
        body = created.json()
        assert body["status"] == STATUS_QUEUED
        assert "poll_url" not in body
        assert "content_url" not in body

        rows = _media_job_rows(tmp_path)
        assert len(rows) == 1
        assert (
            rows[0]["poll_url"] == "https://openrouter.ai/api/v1/custom-poll/or_vid_1"
        )
        assert rows[0]["content_url"] == "https://cdn.example.com/final/or_vid_1.mp4"

        polled = client.get(
            f"/v1/videos/{body['id']}",
            headers={"Authorization": f"Bearer {TOKEN}"},
        )
        assert polled.status_code == 200, polled.text
        assert polled.json()["status"] == STATUS_COMPLETED
        assert polled.json()["seconds"] == "5"

    assert seen[1].url == httpx.URL("https://openrouter.ai/api/v1/custom-poll/or_vid_1")
    assert seen[1].headers.get("authorization") == f"Bearer {TEST_KEY}"


def test_m25_ssrf_poll_url_dropped_on_create_and_blocked_on_direct_poll(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    settings = Settings.model_validate(
        {
            "ANTHROPIC_AUTH_TOKEN": TOKEN,
            "OPENROUTER_API_KEY": TEST_KEY,
            "PROVIDER_RETRY_ATTEMPTS": "1",
            "MODEL_VIDEO": "open_router/openai/sora-2",
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(
                202,
                json={
                    "id": "or_vid_ssrf",
                    "status": "queued",
                    "polling_url": "http://169.254.169.254/latest/meta-data/",
                    "content_url": "http://127.0.0.1:8080/internal.mp4",
                },
            )
        raise AssertionError(f"unexpected request {request.url}")

    registry = MediaRegistry(
        transport=httpx.MockTransport(handler), resolve_host=_public_resolve
    )
    with TestClient(create_test_app(settings, media=registry)) as client:
        resp = client.post(
            "/v1/videos",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json={"prompt": "test"},
        )
        assert resp.status_code == 200, resp.text

    rows = _media_job_rows(tmp_path)
    assert len(rows) == 1
    assert rows[0]["poll_url"] is None
    assert rows[0]["content_url"] is None

    # Direct PinnedMediaClient.call with metadata IP poll_url must fail closed.
    leaf = MediaLeaf(
        provider_id="open_router",
        config=_config(base_url="https://openrouter.ai/api/v1"),
        surfaces=PROVIDER_CATALOG["open_router"].media_surfaces,
        rate_limiter=_limiter(max_retries=0),
        transport=httpx.MockTransport(handler),
        resolve_host=_public_resolve,
    )
    pinned = PinnedMediaClient(
        leaf,
        key_index=0,
        state=None,
        health=RouteHealthRegistry(),
    )

    async def run() -> None:
        with pytest.raises(ExecutionFailure) as exc_info:
            await pinned.call(
                MEDIA_OPERATION_VIDEO_RETRIEVE,
                "or_vid_ssrf",
                model="openai/sora-2",
                request_id="req-ssrf",
                poll_url="http://169.254.169.254/latest/meta-data/",
            )
        assert exc_info.value.status_code == 502
        await leaf.cleanup()

    asyncio.run(run())


def test_m25_cross_origin_poll_url_strips_auth_headers() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"id": "j1", "status": "done"})

    leaf = MediaLeaf(
        provider_id="gemini",
        config=_config(
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
        ),
        surfaces=PROVIDER_CATALOG["gemini"].media_surfaces,
        rate_limiter=_limiter(max_retries=0),
        transport=httpx.MockTransport(handler),
        resolve_host=_public_resolve,
    )
    pinned = PinnedMediaClient(
        leaf,
        key_index=0,
        state=None,
        health=RouteHealthRegistry(),
    )

    async def run() -> None:
        await pinned.call(
            MEDIA_OPERATION_VIDEO_RETRIEVE,
            "j1",
            model="veo-3",
            request_id="req-xorigin",
            poll_url="https://queue.external.example/status/j1",
        )
        await leaf.cleanup()

    asyncio.run(run())
    assert len(seen) == 1
    assert seen[0].headers.get("authorization") is None
    assert seen[0].headers.get("x-goog-api-key") is None
