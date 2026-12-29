"""PKG-4 Commit 1 tests: HTTP MCP lease lifecycle (N-C5), input caps (N-C7) & ping skip."""

import asyncio
import base64
import json
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from my_claude_code.api import media_mcp_http_routes as mcp_http
from my_claude_code.application.media.ports import MediaProviderPort
from my_claude_code.application.media.request import (
    MediaAttempt,
    MediaChunk,
    MediaRail,
    MediaRequest,
    MediaResponse,
)
from my_claude_code.config.media_surfaces import (
    MEDIA_OPERATION_IMAGE_GENERATE,
    MEDIA_OPERATION_SPEECH,
    MEDIA_OPERATION_VIDEO_CREATE,
)
from my_claude_code.config.settings import Settings
from my_claude_code.core.request_log import get_request_log_store, set_request_log_path
from tests.api.support import create_test_app

TOKEN = "proxy-" + "p" * 24
PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"
    b"\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
)
PNG_B64 = base64.b64encode(PNG_BYTES).decode("ascii")
FAKE_MP3 = b"ID3\x04\x00\x00\x00\x00\x00\x00" + b"\x00" * 32


@pytest.fixture(autouse=True)
def _isolated_logs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path / ".mcc"))
    set_request_log_path(tmp_path / "requests.db")
    yield
    store = get_request_log_store()
    if store is not None:
        store.close()
    set_request_log_path(None)


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "ANTHROPIC_AUTH_TOKEN": TOKEN,
        "TOGETHER_API_KEY": "tg-" + "b" * 40,
        "OPENROUTER_API_KEY": "sk-or-" + "d" * 40,
        "MODEL": "deepseek/deepseek-chat",
        "MODEL_IMAGE": "together/black-forest-labs/FLUX.1-schnell",
        "MODEL_TTS": "open_router/openai/tts-1",
        "MODEL_VIDEO": "open_router/google/veo-3.1",
        "MEDIA_MCP_HTTP_ENABLED": True,
        "MEDIA_MCP_HTTP_ALLOW_LOCAL_FILES": False,
    }
    base.update(overrides)
    return Settings.model_validate(base)


def _auth() -> dict[str, str]:
    return {"Authorization": f"Bearer {TOKEN}"}


class _TrackingLease:
    def __init__(self, settings: Settings, tracker: dict[str, int]) -> None:
        self.settings = settings
        self.generation_id = 1
        self._tracker = tracker
        self._released = False

    async def release(self) -> None:
        self._tracker["released"] += 1
        self._tracker["active"] -= 1
        self._released = True


class _TrackingRequests:
    def __init__(self, settings: Settings, tracker: dict[str, int]) -> None:
        self._settings = settings
        self._tracker = tracker

    async def acquire(self) -> _TrackingLease:
        self._tracker["acquired"] += 1
        self._tracker["active"] += 1
        self._tracker["max_active"] = max(
            self._tracker["max_active"], self._tracker["active"]
        )
        return _TrackingLease(self._settings, self._tracker)


class _FakeMediaProvider(MediaProviderPort):
    def __init__(self) -> None:
        pass

    @property
    def credential_label(self) -> str | None:
        return "fake"

    def throttle_remaining(self, model: str | None = None) -> float:
        return 0.0

    def supports(self, request: MediaRequest) -> bool:
        return True

    def preflight(self, attempt: MediaAttempt) -> None:
        return None

    async def execute(
        self, attempt: MediaAttempt, *, request_id: str | None = None
    ) -> AsyncIterator[MediaChunk]:
        body = json.dumps(
            {"created": 1700000000, "data": [{"b64_json": PNG_B64}]}
        ).encode("utf-8")
        yield MediaResponse(
            status_code=200,
            body=body,
            content_type="application/json",
            media_surface="openai_images",
        )


def _make_request() -> Any:
    class _DummyReq:
        headers: ClassVar[dict[str, str]] = {}
        state: Any = type("S", (), {"request_id": "req-pkg4"})()

        async def is_disconnected(self) -> bool:
            return False

    return _DummyReq()


def _make_services(settings: Settings, tracker: dict[str, int]) -> Any:
    class _Media:
        def resolver(self, _settings: Settings) -> Any:
            return lambda _pid: _FakeMediaProvider()

    return type(
        "Svc",
        (),
        {
            "requests": _TrackingRequests(settings, tracker),
            "media": _Media(),
        },
    )()


class _ClosableStream:
    def __init__(self, exc: BaseException) -> None:
        self._exc = exc
        self.closed = False

    def __aiter__(self) -> _ClosableStream:
        return self

    async def __anext__(self) -> Any:
        raise self._exc

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.parametrize(
    "exc_to_raise",
    [
        asyncio.CancelledError(),
        RuntimeError("boom"),
        mcp_http._HttpToolError("bad input"),
    ],
)
def test_nc5_execute_media_direct_releases_lease_and_closes_stream(
    exc_to_raise: BaseException,
) -> None:
    settings = _settings()
    tracker = {"acquired": 0, "released": 0, "active": 0, "max_active": 0}
    services = _make_services(settings, tracker)
    stream = _ClosableStream(exc_to_raise)

    class _FakeExec:
        def execute(self, *_args: Any, **_kwargs: Any) -> Any:
            return stream

    media_req = MediaRequest(
        operation=MEDIA_OPERATION_SPEECH,
        rail=MediaRail.TTS,
        model="open_router/openai/tts-1",
        body={"input": "hi"},
    )

    async def _run() -> None:
        with (
            patch.object(mcp_http, "_executor", return_value=_FakeExec()),
            patch.object(
                mcp_http,
                "MediaRouter",
                return_value=type("R", (), {"plan": lambda _s, _r: object()})(),
            ),
            patch.object(mcp_http, "MediaCapture") as cap_cls,
        ):
            cap = cap_cls.return_value
            cap.finish = _async_noop
            cap.set_plan = lambda _p: None
            with pytest.raises(BaseException) as caught:
                await mcp_http._execute_media_direct(
                    _make_request(),
                    services,
                    settings,
                    media_req,
                    endpoint="/v1/audio/speech",
                )
            if isinstance(exc_to_raise, asyncio.CancelledError):
                assert isinstance(caught.value, asyncio.CancelledError)
            else:
                assert isinstance(caught.value, mcp_http._HttpToolError)

    asyncio.run(_run())
    assert tracker["acquired"] == 1
    assert tracker["released"] == 1
    assert tracker["active"] == 0
    assert stream.closed is True


async def _async_noop(*_args: Any, **_kwargs: Any) -> None:
    return None


@pytest.mark.parametrize(
    "exc_to_raise",
    [
        asyncio.CancelledError(),
        mcp_http._HttpToolError("bad video"),
        RuntimeError("upstream failure"),
    ],
)
def test_nc5_submit_video_direct_releases_lease_on_cancel_and_http_tool_error(
    exc_to_raise: BaseException,
) -> None:
    settings = _settings()
    tracker = {"acquired": 0, "released": 0, "active": 0, "max_active": 0}
    services = _make_services(settings, tracker)
    stream = _ClosableStream(exc_to_raise)

    class _FakeExec:
        def execute(self, *_args: Any, **_kwargs: Any) -> Any:
            return stream

    media_req = MediaRequest(
        operation=MEDIA_OPERATION_VIDEO_CREATE,
        rail=MediaRail.VIDEO,
        model="open_router/google/veo-3.1",
        body={"prompt": "cats"},
    )

    async def _run() -> None:
        with (
            patch.object(
                mcp_http, "store_from_settings_off_loop", return_value=object()
            ),
            patch.object(mcp_http, "_executor", return_value=_FakeExec()),
            patch.object(
                mcp_http,
                "MediaRouter",
                return_value=type("R", (), {"plan": lambda _s, _r: object()})(),
            ),
            patch.object(mcp_http, "MediaCapture") as cap_cls,
        ):
            cap = cap_cls.return_value
            cap.finish = _async_noop
            cap.set_plan = lambda _p: None
            with pytest.raises(BaseException) as caught:
                await mcp_http._submit_video_direct(
                    _make_request(),
                    services,
                    media_req,
                    endpoint="/v1/videos",
                )
            if isinstance(exc_to_raise, asyncio.CancelledError):
                assert isinstance(caught.value, asyncio.CancelledError)
            else:
                assert isinstance(caught.value, mcp_http._HttpToolError)

    asyncio.run(_run())
    assert tracker["acquired"] == 1
    assert tracker["released"] == 1
    assert tracker["active"] == 0
    assert stream.closed is True


def test_nc5_handle_media_mcp_does_not_double_acquire_lease() -> None:
    settings = _settings()
    app = create_test_app(settings=settings)
    services = app.state.services
    orig_acquire = services.requests.acquire
    stats = {"acquired": 0, "released": 0, "active": 0, "max_active": 0}

    async def _counting_acquire() -> Any:
        lease = await orig_acquire()
        stats["acquired"] += 1
        stats["active"] += 1
        stats["max_active"] = max(stats["max_active"], stats["active"])
        orig_release = lease.release

        async def _counting_release() -> None:
            stats["released"] += 1
            stats["active"] -= 1
            await orig_release()

        lease.release = _counting_release
        return lease

    services.requests.acquire = _counting_acquire

    fake_answer = mcp_http._DirectMediaAnswer(
        status_code=200,
        body=json.dumps({"data": [{"b64_json": PNG_B64}]}).encode("utf-8"),
        content_type="application/json",
        diagnostics={},
        request_id="req-1",
    )

    async def _fake_exec(
        _req: Any,
        _svc: Any,
        _set: Any,
        _mr: Any,
        *,
        endpoint: str,
        inline_images: bool = False,
        lease: Any = None,
        mark_lease_released: Any = None,
    ) -> mcp_http._DirectMediaAnswer:
        assert lease is not None
        assert stats["max_active"] == 1
        if mark_lease_released is not None:
            mark_lease_released()
        await lease.release()
        return fake_answer

    with (
        patch.object(mcp_http, "_execute_media_direct", side_effect=_fake_exec),
        patch.object(
            mcp_http,
            "_build_catalogue",
            return_value={
                "models": [
                    {
                        "ref": "together/black-forest-labs/FLUX.1-schnell",
                        "provider": "together",
                        "operations": [MEDIA_OPERATION_IMAGE_GENERATE],
                        "fields": {},
                    }
                ]
            },
        ),
    ):
        client = TestClient(app)
        resp = client.post(
            "/v1/mcp/media",
            headers=_auth(),
            json={
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "generate_image",
                    "arguments": {"prompt": "a tiny star"},
                },
            },
        )
    assert resp.status_code == 200
    assert stats["acquired"] == 1
    assert stats["released"] == 1
    assert stats["active"] == 0
    assert stats["max_active"] == 1


def test_nc7_decode_data_uri_rejects_oversized_before_decode() -> None:
    settings = _settings(MEDIA_UPLOAD_MAX_MB=1)
    # 1 MiB limit -> > 1.4M base64 chars rejected before calling base64.b64decode
    oversized_b64 = "A" * (2 * 1024 * 1024)
    uri = f"data:image/png;base64,{oversized_b64}"
    with (
        patch.object(
            mcp_http.base64,
            "b64decode",
            side_effect=AssertionError("b64decode must not run for oversized payload"),
        ),
        pytest.raises(mcp_http._HttpToolError, match="maximum allowed size"),
    ):
        mcp_http._decode_data_uri(uri, field="image", index=0, settings=settings)

    # Whitespace-padded oversized payload also rejected before b64decode
    padded = ("A" * 100 + "\n") * 20_000  # 2,000,000 non-ws chars
    with (
        patch.object(
            mcp_http.base64,
            "b64decode",
            side_effect=AssertionError("b64decode must not run for oversized payload"),
        ),
        pytest.raises(mcp_http._HttpToolError, match="maximum allowed size"),
    ):
        mcp_http._decode_data_uri(
            f"data:image/png;base64,{padded}",
            field="image",
            index=0,
            settings=settings,
        )

    # Valid small payload still decodes cleanly
    ok = mcp_http._decode_data_uri(
        f"data:image/png;base64,{PNG_B64}", field="image", index=0, settings=settings
    )
    assert ok.size == len(PNG_BYTES)
    assert ok.content_type == "image/png"


def test_nc7_fetch_public_url_enforces_streaming_cap_and_timeout() -> None:
    settings = _settings(MEDIA_UPLOAD_MAX_MB=1)
    captured_timeouts: list[Any] = []
    chunks_yielded = 0

    class _FakeStreamResp:
        def __init__(self, headers: dict[str, str], total_chunks: int) -> None:
            self.status_code = 200
            self.headers = headers
            self._total_chunks = total_chunks

        async def __aenter__(self) -> _FakeStreamResp:
            return self

        async def __aexit__(self, *_args: Any) -> None:
            return None

        async def aiter_bytes(self) -> AsyncIterator[bytes]:
            nonlocal chunks_yielded
            for _ in range(self._total_chunks):
                chunks_yielded += 1
                yield b"x" * (512 * 1024)

    class _FakeClient:
        def __init__(self, *args: Any, timeout: Any = None, **kwargs: Any) -> None:
            captured_timeouts.append(timeout)

        async def __aenter__(self) -> _FakeClient:
            return self

        async def __aexit__(self, *_args: Any) -> None:
            return None

        def stream(self, _method: str, _url: str) -> _FakeStreamResp:
            # No content-length header; streams 5 * 512 KiB = 2.5 MiB (limit 1 MiB)
            return _FakeStreamResp({"content-type": "image/png"}, total_chunks=5)

    async def _run() -> None:
        with (
            patch.object(mcp_http, "enforce_web_fetch_egress", return_value=None),
            patch.object(httpx, "AsyncClient", _FakeClient),
            pytest.raises(mcp_http._HttpToolError, match="maximum allowed size"),
        ):
            await mcp_http._fetch_public_url(
                "https://cdn.example.com/big.png",
                field="image",
                index=0,
                settings=settings,
            )

    asyncio.run(_run())
    assert len(captured_timeouts) == 1
    assert isinstance(captured_timeouts[0], httpx.Timeout)
    assert captured_timeouts[0].read is not None and captured_timeouts[0].read > 0
    # Must abort immediately on chunk 3 (1.5 MiB > 1 MiB), NOT read all 5 chunks
    assert chunks_yielded == 3


def test_ping_notification_and_initialize_skip_build_catalogue() -> None:
    app = create_test_app(settings=_settings())
    client = TestClient(app)
    with patch.object(
        mcp_http,
        "_build_catalogue",
        side_effect=AssertionError("_build_catalogue must be skipped"),
    ):
        r_ping = client.post(
            "/v1/mcp/media",
            headers=_auth(),
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        )
        assert r_ping.status_code == 200
        assert r_ping.json()["result"] == {}

        r_notif = client.post(
            "/v1/mcp/media",
            headers=_auth(),
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        )
        assert r_notif.status_code == 202

        r_init = client.post(
            "/v1/mcp/media",
            headers=_auth(),
            json={"jsonrpc": "2.0", "id": 2, "method": "initialize", "params": {}},
        )
        assert r_init.status_code == 200
        assert "protocolVersion" in r_init.json()["result"]
