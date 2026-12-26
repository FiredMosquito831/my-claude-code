"""Security tests for media downloads, redirect auth stripping, and multipart headers (PR-MR-1)."""

import asyncio
import io
import socket
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from my_claude_code.api.media_answer_fetch import fetch_answer_file
from my_claude_code.application.media.request import MediaUpload
from my_claude_code.application.route_health import RouteHealthRegistry
from my_claude_code.config.media_surfaces import (
    GEMINI_API_KEY_HEADER,
    MEDIA_OPERATION_VIDEO_CONTENT,
    MediaSurface,
)
from my_claude_code.core.failures import ExecutionFailure, FailureKind
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.media.download import (
    MAX_MEDIA_REDIRECTS,
    MediaDownloadBlockedError,
    is_same_origin,
    send_media_get,
    strip_credential_headers,
    validate_media_download_url,
    validate_media_download_url_async,
)
from my_claude_code.providers.media.jobs import PinnedMediaClient
from my_claude_code.providers.media.leaf import MediaLeaf
from my_claude_code.providers.media.multipart import MultipartBody
from my_claude_code.providers.rate_limit import ProviderRateLimiter

_PUBLIC_IP = "93.184.216.34"


def _public_dns(_host: str, port: int) -> list[tuple[Any, ...]]:
    return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (_PUBLIC_IP, port))]


def _dns_returning(
    *ips: str,
) -> Callable[[str, int], list[tuple[Any, ...]]]:
    def resolve(_host: str, port: int) -> list[tuple[Any, ...]]:
        return [
            (
                socket.AF_INET6 if ":" in ip else socket.AF_INET,
                socket.SOCK_STREAM,
                0,
                "",
                (ip, port),
            )
            for ip in ips
        ]

    return resolve


def _limiter(*, max_retries: int = 0) -> ProviderRateLimiter:
    return ProviderRateLimiter(
        rate_limit=100,
        rate_window=60.0,
        max_concurrency=4,
        max_retries=max_retries,
    )


def _leaf(
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    base_url: str = "https://generativelanguage.googleapis.com/v1beta",
    api_key: str = "AIzaSECRET",
    resolve_host: Callable[[str, int], list[tuple[Any, ...]]] | None = _public_dns,
    max_retries: int = 0,
    surfaces: tuple[MediaSurface, ...] = (
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_CONTENT,
            shape="gemini_veo_lro",
            path="files/{id}:download",
            auth_header=GEMINI_API_KEY_HEADER,
        ),
    ),
) -> MediaLeaf:
    return MediaLeaf(
        provider_id="gemini",
        config=ProviderConfig(api_key=api_key, base_url=base_url),
        surfaces=surfaces,
        rate_limiter=_limiter(max_retries=max_retries),
        transport=httpx.MockTransport(handler),
        resolve_host=resolve_host,
    )


# ------------------------------------------------------------ origin & headers


@pytest.mark.parametrize(
    ("url_a", "url_b", "expected"),
    [
        (
            "https://api.example.com/a",
            "https://API.EXAMPLE.COM:443/b?x=1",
            True,
        ),
        ("http://127.0.0.1:18599/a", "http://127.0.0.1:18599/b", True),
        ("http://api.example.com/a", "http://api.example.com:80/b", True),
        ("https://api.example.com/a", "http://api.example.com/a", False),
        ("https://api.example.com:443/a", "https://api.example.com:9443/a", False),
        ("https://api.example.com/a", "https://cdn.example.com/a", False),
        ("file:///etc/passwd", "file:///etc/passwd", False),
        ("http://[::1:bad/", "http://127.0.0.1/", False),
        ("", "https://api.example.com/", False),
    ],
)
def test_is_same_origin(url_a: str, url_b: str, expected: bool) -> None:
    assert is_same_origin(url_a, url_b) is expected


def test_strip_credential_headers_removes_known_and_custom() -> None:
    headers = {
        "Authorization": "Bearer s",
        "Proxy-Authorization": "Basic p",
        "X-Goog-Api-Key": "g",
        "xi-api-key": "e",
        "X-API-Key": "x",
        "API-Key": "a",
        "Cookie": "sid=1",
        "X-Custom-Vendor-Key": "c",
        "Accept": "video/mp4",
        "X-Request-Id": "req-1",
    }
    stripped = strip_credential_headers(headers, ("X-Custom-Vendor-Key",))
    assert stripped == {"Accept": "video/mp4", "X-Request-Id": "req-1"}


# ----------------------------------------------------------- SSRF URL guard


@pytest.mark.parametrize(
    "blocked_url",
    [
        "http://169.254.169.254/latest/meta-data/",
        "http://127.0.0.1/admin",
        "http://10.0.0.1/internal",
        "http://172.16.0.1/internal",
        "http://192.168.1.1/router",
        "http://100.64.0.1/cgnat",
        "http://0.0.0.0/",
        "http://[::1]/",
        "http://[fc00::1]/",
        "http://[fd00::1]/",
        "http://[fe80::1]/",
        "http://[::ffff:169.254.169.254]/latest/meta-data/",
        "http://[::ffff:127.0.0.1]/",
        "http://localhost/secret",
        "http://sub.localhost/secret",
        "http://printer.local/status",
        "file:///etc/passwd",
        "ftp://example.com/file.png",
        "https://user:pass@93.184.216.34/a.png",
        "http://",
    ],
)
def test_validate_media_download_url_blocks_unsafe_targets(blocked_url: str) -> None:
    with pytest.raises(MediaDownloadBlockedError):
        validate_media_download_url(
            blocked_url,
            trusted_origin="https://generativelanguage.googleapis.com/v1beta",
            resolve_host=_public_dns,
        )


def test_validate_media_download_url_blocks_dns_rebind_and_failures() -> None:
    with pytest.raises(MediaDownloadBlockedError, match="non-public address"):
        validate_media_download_url(
            "https://rebind.example.invalid/a.png",
            resolve_host=_dns_returning(_PUBLIC_IP, "169.254.169.254"),
        )

    with pytest.raises(MediaDownloadBlockedError, match="non-public address"):
        validate_media_download_url(
            "https://rebind6.example.invalid/a.png",
            resolve_host=_dns_returning("::ffff:10.0.0.5"),
        )

    def failing_dns(_host: str, _port: int) -> list[tuple[Any, ...]]:
        raise OSError("temporary failure")

    with pytest.raises(MediaDownloadBlockedError, match="could not resolve"):
        validate_media_download_url(
            "https://nx.example.invalid/a.png", resolve_host=failing_dns
        )

    with pytest.raises(MediaDownloadBlockedError, match="no addresses"):
        validate_media_download_url(
            "https://empty.example.invalid/a.png", resolve_host=lambda _h, _p: []
        )


def test_validate_media_download_url_does_not_leak_signed_query() -> None:
    secret_url = "http://169.254.169.254/latest/meta-data/?sig=TOPSECRETTOKEN"
    with pytest.raises(MediaDownloadBlockedError) as exc_info:
        validate_media_download_url(secret_url, resolve_host=_public_dns)
    assert "TOPSECRETTOKEN" not in str(exc_info.value)


def test_validate_media_download_url_allows_public_and_trusted_origin() -> None:
    assert (
        validate_media_download_url(
            "https://93.184.216.34/out.png", resolve_host=_public_dns
        )
        == "https://93.184.216.34/out.png"
    )
    assert (
        validate_media_download_url(
            "https://cdn.example.invalid/out.png", resolve_host=_public_dns
        )
        == "https://cdn.example.invalid/out.png"
    )

    local_origin = "http://127.0.0.1:18599"
    assert (
        validate_media_download_url(
            "http://127.0.0.1:18599/files/pic.png",
            trusted_origin=local_origin,
        )
        == "http://127.0.0.1:18599/files/pic.png"
    )
    # Different port on loopback is NOT trusted_origin and must be blocked.
    with pytest.raises(MediaDownloadBlockedError):
        validate_media_download_url(
            "http://127.0.0.1:9999/secret",
            trusted_origin=local_origin,
        )
    # Link-local metadata is NEVER trusted_origin.
    with pytest.raises(MediaDownloadBlockedError):
        validate_media_download_url(
            "http://169.254.169.254/latest/meta-data/",
            trusted_origin=local_origin,
        )


def test_validate_media_download_url_async_offloads_dns() -> None:
    seen: list[str] = []

    def resolve(host: str, port: int) -> list[tuple[Any, ...]]:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            seen.append(host)
            return _public_dns(host, port)
        raise AssertionError("DNS resolution ran on the event loop")

    async def run() -> str:
        return await validate_media_download_url_async(
            "https://cdn.example.invalid/a.png", resolve_host=resolve
        )

    assert asyncio.run(run()) == "https://cdn.example.invalid/a.png"
    assert seen == ["cdn.example.invalid"]


# ------------------------------------------- M-01 redirect credential stripping


@pytest.mark.parametrize(
    "auth_header",
    [None, "x-goog-api-key", "xi-api-key", "x-custom-vendor-key"],
)
def test_m01_cross_origin_redirect_strips_all_auth_headers(
    auth_header: str | None,
) -> None:
    seen: list[tuple[str, dict[str, str]]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((str(req.url), {k.lower(): v for k, v in req.headers.items()}))
        if req.url.host == "generativelanguage.googleapis.com":
            return httpx.Response(
                307, headers={"Location": "https://cdn.example.invalid/video.mp4"}
            )
        return httpx.Response(200, content=b"VIDEO")

    async def run() -> bytes:
        leaf = _leaf(handler)
        try:
            resp = await leaf.request(
                "GET",
                "https://generativelanguage.googleapis.com/v1beta/files/f1:download",
                auth=True,
                stream=False,
                auth_header=auth_header,
            )
            data = resp.content
            await resp.aclose()
            return data
        finally:
            await leaf.cleanup()

    assert asyncio.run(run()) == b"VIDEO"
    assert len(seen) == 2
    expected_hdr = (auth_header or "authorization").lower()
    assert expected_hdr in seen[0][1]
    assert expected_hdr not in seen[1][1]
    assert "authorization" not in seen[1][1]
    assert "x-goog-api-key" not in seen[1][1]
    assert "xi-api-key" not in seen[1][1]


def test_m01_same_origin_redirect_keeps_auth_header() -> None:
    seen: list[tuple[str, dict[str, str]]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((str(req.url), {k.lower(): v for k, v in req.headers.items()}))
        if req.url.path.endswith("/a"):
            return httpx.Response(302, headers={"Location": "/v1beta/files/b"})
        return httpx.Response(200, content=b"OK")

    async def run() -> bytes:
        leaf = _leaf(handler)
        try:
            resp = await leaf.request(
                "GET",
                "https://generativelanguage.googleapis.com/v1beta/files/a",
                auth=True,
                stream=False,
                auth_header="x-goog-api-key",
            )
            data = resp.content
            await resp.aclose()
            return data
        finally:
            await leaf.cleanup()

    assert asyncio.run(run()) == b"OK"
    assert len(seen) == 2
    assert seen[0][1]["x-goog-api-key"] == "AIzaSECRET"
    assert seen[1][1]["x-goog-api-key"] == "AIzaSECRET"


@pytest.mark.parametrize(
    "redirect_target",
    [
        "http://generativelanguage.googleapis.com/v1beta/files/b",
        "https://generativelanguage.googleapis.com:9443/v1beta/files/b",
    ],
)
def test_m01_scheme_downgrade_and_port_change_strip_auth(
    redirect_target: str,
) -> None:
    seen: list[dict[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append({k.lower(): v for k, v in req.headers.items()})
        if len(seen) == 1:
            return httpx.Response(302, headers={"Location": redirect_target})
        return httpx.Response(200, content=b"OK")

    async def run() -> None:
        leaf = _leaf(handler)
        try:
            resp = await leaf.request(
                "GET",
                "https://generativelanguage.googleapis.com/v1beta/files/a",
                auth=True,
                stream=False,
                auth_header="x-goog-api-key",
            )
            await resp.aclose()
        finally:
            await leaf.cleanup()

    asyncio.run(run())
    assert len(seen) == 2
    assert seen[0]["x-goog-api-key"] == "AIzaSECRET"
    assert "x-goog-api-key" not in seen[1]


def test_m01_direct_cross_origin_get_never_sends_auth() -> None:
    seen: list[dict[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append({k.lower(): v for k, v in req.headers.items()})
        return httpx.Response(200, content=b"IMG")

    async def run() -> bytes:
        leaf = _leaf(handler)
        try:
            resp = await leaf.request(
                "GET",
                "https://cdn.example.invalid/pic.png",
                auth=True,
                stream=False,
                auth_header="x-goog-api-key",
            )
            data = resp.content
            await resp.aclose()
            return data
        finally:
            await leaf.cleanup()

    assert asyncio.run(run()) == b"IMG"
    assert "x-goog-api-key" not in seen[0]
    assert "authorization" not in seen[0]


def test_send_media_get_strips_cookie_and_proxy_auth_cross_origin() -> None:
    seen: list[dict[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append({k.lower(): v for k, v in req.headers.items()})
        if req.url.host == "origin.example.invalid":
            return httpx.Response(
                302, headers={"Location": "https://cdn.example.invalid/file"}
            )
        return httpx.Response(200, content=b"STREAMED")

    async def run() -> bytes:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            _req, resp = await send_media_get(
                client,
                "https://origin.example.invalid/start",
                headers={
                    "Authorization": "Bearer tok",
                    "Proxy-Authorization": "Basic p",
                    "Cookie": "s=1",
                    "X-Custom-Key": "k",
                    "Accept": "*/*",
                },
                stream=True,
                trusted_origin="https://origin.example.invalid",
                extra_auth_headers=("X-Custom-Key",),
                resolve_host=_public_dns,
            )
            data = b"".join([chunk async for chunk in resp.aiter_bytes()])
            await resp.aclose()
            return data

    assert asyncio.run(run()) == b"STREAMED"
    assert len(seen) == 2
    for name in ("authorization", "proxy-authorization", "cookie", "x-custom-key"):
        assert name in seen[0]
        assert name not in seen[1]
    assert seen[1]["accept"] == "*/*"


def test_delete_does_not_follow_redirects() -> None:
    seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(str(req.url))
        return httpx.Response(
            302, headers={"Location": "https://cdn.example.invalid/other"}
        )

    async def run() -> int:
        leaf = _leaf(handler)
        try:
            resp = await leaf.request(
                "DELETE",
                "https://generativelanguage.googleapis.com/v1beta/files/f1",
                auth=True,
                stream=False,
                auth_header="x-goog-api-key",
            )
            code = resp.status_code
            await resp.aclose()
            return code
        finally:
            await leaf.cleanup()

    assert asyncio.run(run()) == 302
    assert seen == ["https://generativelanguage.googleapis.com/v1beta/files/f1"]


# -------------------------------------------- M-02 redirect hops & SSRF paths


def test_m02_two_redirects_succeed_three_redirects_fail_fast() -> None:
    dials: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        dials.append(str(req.url))
        if req.url.path == "/two-1":
            return httpx.Response(302, headers={"Location": "/two-2"})
        if req.url.path == "/two-2":
            return httpx.Response(302, headers={"Location": "/two-3"})
        if req.url.path == "/two-3":
            return httpx.Response(200, content=b"OK2")
        if req.url.path.startswith("/three-"):
            n = int(req.url.path.removeprefix("/three-"))
            return httpx.Response(302, headers={"Location": f"/three-{n + 1}"})
        return httpx.Response(200, content=b"UNEXPECTED")

    async def run() -> None:
        leaf = _leaf(handler, max_retries=2)
        try:
            resp = await leaf.request(
                "GET",
                "https://generativelanguage.googleapis.com/two-1",
                auth=True,
                stream=False,
            )
            assert resp.content == b"OK2"
            await resp.aclose()
            assert len(dials) == 3

            dials.clear()
            with pytest.raises(ExecutionFailure) as exc_info:
                await leaf.request(
                    "GET",
                    "https://generativelanguage.googleapis.com/three-1",
                    auth=True,
                    stream=False,
                )
            assert exc_info.value.kind is FailureKind.UPSTREAM
            assert exc_info.value.status_code == 502
            assert exc_info.value.retryable is False
            assert f"limit {MAX_MEDIA_REDIRECTS}" in exc_info.value.message
            assert dials == [
                "https://generativelanguage.googleapis.com/three-1",
                "https://generativelanguage.googleapis.com/three-2",
                "https://generativelanguage.googleapis.com/three-3",
            ]
        finally:
            await leaf.cleanup()

    asyncio.run(run())


def test_m02_redirect_to_metadata_blocked_without_dialing_target() -> None:
    dials: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        dials.append(str(req.url))
        return httpx.Response(
            302, headers={"Location": "http://169.254.169.254/latest/meta-data/"}
        )

    async def run() -> None:
        leaf = _leaf(handler, max_retries=2)
        client = PinnedMediaClient(
            leaf, key_index=0, state=None, health=RouteHealthRegistry()
        )
        try:
            with pytest.raises(ExecutionFailure) as exc_info:
                await client.download(
                    operation=None,
                    upstream_id="",
                    url="https://cdn.example.invalid/r1",
                    model="m",
                    request_id="req-ssrf",
                )
            assert exc_info.value.status_code == 502
            assert exc_info.value.retryable is False
            assert "169.254.169.254" in exc_info.value.message
            assert dials == ["https://cdn.example.invalid/r1"]
        finally:
            await leaf.cleanup()

    asyncio.run(run())


def test_m02_pinned_download_and_answer_fetch_block_direct_ssrf() -> None:
    dials: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        dials.append(str(req.url))
        return httpx.Response(200, content=b"SECRET")

    async def run() -> None:
        leaf = _leaf(handler, max_retries=2)
        client = PinnedMediaClient(
            leaf, key_index=0, state=None, health=RouteHealthRegistry()
        )
        try:
            with pytest.raises(ExecutionFailure) as exc_info:
                await fetch_answer_file(
                    client,
                    "http://169.254.169.254/latest/meta-data/",
                    model="m",
                    request_id="req-fetch",
                )
            assert exc_info.value.status_code == 502
            assert exc_info.value.retryable is False
            assert dials == []
        finally:
            await leaf.cleanup()

    asyncio.run(run())


def test_m02_leaf_download_helper_blocks_ssrf_without_retry() -> None:
    dials: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        dials.append(str(req.url))
        return httpx.Response(200, content=b"SECRET")

    async def run() -> None:
        leaf = _leaf(handler, max_retries=2)
        try:
            with pytest.raises(ExecutionFailure) as exc_info:
                await leaf._download("http://127.0.0.1:8080/internal.png")
            assert exc_info.value.status_code == 502
            assert exc_info.value.retryable is False
            assert dials == []
        finally:
            await leaf.cleanup()

    asyncio.run(run())


def test_m02_operator_trusted_local_origin_still_works() -> None:
    seen: list[tuple[str, dict[str, str]]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((str(req.url), {k.lower(): v for k, v in req.headers.items()}))
        return httpx.Response(200, content=b"LOCAL_OK")

    async def run() -> bytes:
        leaf = _leaf(
            handler,
            base_url="http://127.0.0.1:18599/v1",
            api_key="local-key",
            resolve_host=None,
        )
        try:
            resp = await leaf.request(
                "GET",
                "http://127.0.0.1:18599/v1/files/pic.png",
                auth=True,
                stream=False,
            )
            data = resp.content
            await resp.aclose()
            return data
        finally:
            await leaf.cleanup()

    assert asyncio.run(run()) == b"LOCAL_OK"
    assert seen[0][1]["authorization"] == "Bearer local-key"


# -------------------------------------------- M-03 multipart CRLF / NUL guard


@pytest.mark.parametrize(
    "bad_content_type",
    [
        "image/png\r\nX-Injected: evil",
        "image/png\nX-Injected: evil",
        "image/png\rX-Injected: evil",
        "image/png\x00evil",
    ],
)
def test_m03_multipart_rejects_control_chars_in_content_type(
    bad_content_type: str,
) -> None:
    upload = MediaUpload(
        field="image",
        filename="a.png",
        content_type=bad_content_type,
        size=3,
        sha256="abc",
        file=io.BytesIO(b"png"),
    )
    mp = MultipartBody.build([], [upload])
    with pytest.raises(ValueError, match="control characters"):
        _ = mp._file_head(upload)
    with pytest.raises(ValueError, match="control characters"):
        _ = mp.content_length

    async def consume() -> bytes:
        return b"".join([chunk async for chunk in mp.stream()])

    with pytest.raises(ValueError, match="control characters"):
        asyncio.run(consume())


@pytest.mark.parametrize(
    ("content_type", "expected"),
    [
        ("image/png", "image/png"),
        ("audio/mpeg", "audio/mpeg"),
        ("application/pdf", "application/pdf"),
        ("", "application/octet-stream"),
    ],
)
def test_m03_multipart_valid_content_types_byte_identical(
    content_type: str, expected: str
) -> None:
    upload = MediaUpload(
        field="file",
        filename="a\x00b.png",
        content_type=content_type,
        size=3,
        sha256="abc",
        file=io.BytesIO(b"png"),
    )
    mp = MultipartBody.build([], [upload])
    expected_head = (
        f"--{mp.boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="ab.png"\r\n'
        f"Content-Type: {expected}\r\n\r\n"
    ).encode()
    assert mp._file_head(upload) == expected_head
