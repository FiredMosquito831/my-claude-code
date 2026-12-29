"""SSRF-safe, credential-stripping bounded redirect follower for media downloads.

Pure stdlib + ``httpx`` helper shared by ``MediaLeaf`` and ``PinnedMediaClient``
(and therefore ``media_answer_fetch``). It enforces three invariants on every
hop of a media ``GET``:

1. Only ``http`` / ``https`` targets with no embedded userinfo are allowed;
   every non-``trusted_origin`` target must resolve exclusively to public
   global IP addresses (blocking loopback, RFC1918, link-local including
   ``169.254.169.254``, multicast, unspecified, reserved, CGNAT, and
   IPv4-mapped IPv6 equivalents).
2. Redirects are followed manually with ``follow_redirects=False`` up to
   :data:`MAX_MEDIA_REDIRECTS` hops, re-validating every hop before dialing.
3. Crossing origin (scheme, hostname, or effective port) strips **all**
   credential headers -- not only ``Authorization`` -- including vendor API
   key headers (``x-goog-api-key``, ``xi-api-key``, ``x-api-key``,
   ``api-key``, ``cookie``, ``proxy-authorization``) and any custom
   ``auth_header`` declared on the request's surface.
"""

import asyncio
import ipaddress
import socket
from collections.abc import AsyncIterator, Callable, Collection, Mapping, Sequence
from typing import Any
from urllib.parse import urlsplit

import httpx

#: Maximum number of redirect hops followed for a media GET download.
MAX_MEDIA_REDIRECTS = 2

#: Bounded response size caps to prevent unbounded RAM buffering.
MAX_RESULT_ENVELOPE_BYTES = 2 * 1024 * 1024
MAX_BUFFERED_DOWNLOAD_BYTES = 128 * 1024 * 1024
MAX_STREAM_DOWNLOAD_BYTES = 512 * 1024 * 1024

#: Lowercase header names stripped whenever a media GET crosses origin.
CREDENTIAL_HEADER_NAMES: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "x-goog-api-key",
        "xi-api-key",
        "x-api-key",
        "api-key",
        "cookie",
    }
)

_REDIRECT_STATUSES: frozenset[int] = frozenset({301, 302, 303, 307, 308})
_ALLOWED_SCHEMES: frozenset[str] = frozenset({"http", "https"})
_CGNAT_NETWORK = ipaddress.IPv4Network("100.64.0.0/10")

ResolveHost = Callable[[str, int], Sequence[tuple[Any, ...]]]


class MediaDownloadBlockedError(ValueError):
    """Raised when a media download target or redirect is rejected.

    ``reason`` deliberately names only the scheme, host, IP, or hop count --
    never a URL path or query string, because signed download URLs carry
    credentials in their query string.
    """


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
        host = (parsed.hostname or "").lower()
        port = _effective_port(scheme, parsed.port)
    except ValueError:
        return None
    if scheme not in _ALLOWED_SCHEMES or not host or port is None:
        return None
    return (scheme, host, port)


def is_same_origin(url_a: str, url_b: str) -> bool:
    """Whether two http(s) URLs share scheme, hostname, and effective port."""
    origin_a = _parse_origin(url_a)
    origin_b = _parse_origin(url_b)
    return origin_a is not None and origin_a == origin_b


def strip_credential_headers(
    headers: Mapping[str, str], extra_names: Collection[str] = ()
) -> dict[str, str]:
    """Return ``headers`` with all known and extra credential headers removed."""
    blocked = CREDENTIAL_HEADER_NAMES | {name.lower() for name in extra_names if name}
    return {k: v for k, v in headers.items() if k.lower() not in blocked}


def _default_resolve_host(host: str, port: int) -> list[tuple[Any, ...]]:
    return socket.getaddrinfo(
        host, port, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP
    )


def _strip_zone_id(raw: str) -> str:
    return raw.split("%", 1)[0]


def _assert_public_ip(
    address: ipaddress.IPv4Address | ipaddress.IPv6Address, host: str
) -> None:
    candidate: ipaddress.IPv4Address | ipaddress.IPv6Address = address
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        candidate = address.ipv4_mapped
    blocked = (
        candidate.is_private
        or candidate.is_loopback
        or candidate.is_link_local
        or candidate.is_multicast
        or candidate.is_unspecified
        or candidate.is_reserved
        or not candidate.is_global
        or (
            isinstance(candidate, ipaddress.IPv4Address) and candidate in _CGNAT_NETWORK
        )
    )
    if blocked:
        raise MediaDownloadBlockedError(
            f"host {host!r} resolves to a non-public address ({candidate})"
        )


def redact_url_for_log(url: str) -> str:
    """Return ``scheme://host[:port]/path`` with userinfo, query, and fragment removed."""
    try:
        parsed = urlsplit(url)
    except ValueError:
        return "<invalid-url>"
    if not parsed.scheme or not parsed.hostname:
        return "<redacted-url>"
    host = parsed.hostname
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{parsed.port}" if parsed.port is not None else host
    return f"{parsed.scheme.lower()}://{netloc}{parsed.path}"


async def read_bounded_bytes(
    response: httpx.Response, *, max_bytes: int = MAX_BUFFERED_DOWNLOAD_BYTES
) -> bytes:
    """Stream ``response`` into memory, aborting if it exceeds ``max_bytes``."""
    declared = response.headers.get("content-length")
    if declared is not None:
        try:
            if int(declared.strip()) > max_bytes:
                raise MediaDownloadBlockedError(
                    f"media download exceeds size limit ({max_bytes} bytes)"
                )
        except ValueError:
            pass
    chunks: list[bytes] = []
    total = 0
    async for chunk in response.aiter_bytes():
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise MediaDownloadBlockedError(
                f"media download exceeds size limit ({max_bytes} bytes)"
            )
        chunks.append(chunk)
    return b"".join(chunks)


async def iter_bounded_bytes(
    chunks: AsyncIterator[bytes], *, max_bytes: int = MAX_STREAM_DOWNLOAD_BYTES
) -> AsyncIterator[bytes]:
    """Yield streamed chunks while enforcing a hard ``max_bytes`` ceiling."""
    total = 0
    async for chunk in chunks:
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise MediaDownloadBlockedError(
                f"media download exceeds size limit ({max_bytes} bytes)"
            )
        yield chunk


def _check_static_url(
    url: str, *, trusted_origin: str | None, require_https: bool = False
) -> tuple[bool, str, int] | None:
    """Validate URL syntax and handle trusted-origin / literal-IP fast paths.

    Returns ``None`` when the URL is already accepted (trusted origin or valid
    public IP literal). Otherwise returns ``(True, hostname, port)`` meaning
    DNS resolution is required.
    """
    try:
        parsed = urlsplit(url)
        scheme = parsed.scheme.lower()
        hostname = parsed.hostname
        explicit_port = parsed.port
    except ValueError as exc:
        raise MediaDownloadBlockedError("malformed download URL") from exc

    if scheme not in _ALLOWED_SCHEMES:
        raise MediaDownloadBlockedError(f"unsupported URL scheme {scheme!r}")
    if not hostname:
        raise MediaDownloadBlockedError("download URL must include a host")
    if parsed.username is not None or parsed.password is not None:
        raise MediaDownloadBlockedError("download URL must not contain userinfo")

    port = _effective_port(scheme, explicit_port)
    if port is None:
        raise MediaDownloadBlockedError("download URL must include a valid port")

    if trusted_origin is not None and is_same_origin(url, trusted_origin):
        return None

    host_norm = hostname.lower().rstrip(".")
    if host_norm == "localhost" or host_norm.endswith(".localhost"):
        raise MediaDownloadBlockedError("localhost targets are not allowed")
    if host_norm.endswith(".local"):
        raise MediaDownloadBlockedError(".local hostnames are not allowed")

    try:
        literal = ipaddress.ip_address(_strip_zone_id(host_norm))
    except ValueError:
        if require_https and scheme != "https":
            raise MediaDownloadBlockedError(
                "cross-origin media download requires https"
            ) from None
        return (True, hostname, port)

    _assert_public_ip(literal, hostname)
    if require_https and scheme != "https":
        raise MediaDownloadBlockedError("cross-origin media download requires https")
    return None


def _validate_resolved_infos(infos: Sequence[tuple[Any, ...]], host: str) -> None:
    if not infos:
        raise MediaDownloadBlockedError(f"host {host!r} resolved to no addresses")
    for info in infos:
        sockaddr = info[-1]
        raw_addr = sockaddr[0]
        if not isinstance(raw_addr, str):
            raise MediaDownloadBlockedError(
                f"host {host!r} resolved to an invalid address"
            )
        try:
            resolved = ipaddress.ip_address(_strip_zone_id(raw_addr))
        except ValueError as exc:
            raise MediaDownloadBlockedError(
                f"host {host!r} resolved to an invalid address"
            ) from exc
        _assert_public_ip(resolved, host)


def validate_media_download_url(
    url: str,
    *,
    trusted_origin: str | None = None,
    resolve_host: ResolveHost | None = None,
    require_https: bool = False,
) -> str:
    """Validate a media download URL synchronously; raise on block."""
    needs_dns = _check_static_url(
        url, trusted_origin=trusted_origin, require_https=require_https
    )
    if needs_dns is None:
        return url
    _, hostname, port = needs_dns
    resolver = resolve_host or _default_resolve_host
    try:
        infos = resolver(hostname, port)
    except OSError as exc:
        raise MediaDownloadBlockedError(f"could not resolve host {hostname!r}") from exc
    _validate_resolved_infos(infos, hostname)
    return url


async def validate_media_download_url_async(
    url: str,
    *,
    trusted_origin: str | None = None,
    resolve_host: ResolveHost | None = None,
    require_https: bool = False,
) -> str:
    """Validate a media download URL, running DNS resolution off the event loop."""
    needs_dns = _check_static_url(
        url, trusted_origin=trusted_origin, require_https=require_https
    )
    if needs_dns is None:
        return url
    _, hostname, port = needs_dns
    resolver = resolve_host or _default_resolve_host
    try:
        infos = await asyncio.to_thread(resolver, hostname, port)
    except OSError as exc:
        raise MediaDownloadBlockedError(f"could not resolve host {hostname!r}") from exc
    _validate_resolved_infos(infos, hostname)
    return url


async def send_media_get(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: Mapping[str, str],
    params: Mapping[str, str] | None = None,
    stream: bool = False,
    trusted_origin: str | None = None,
    extra_auth_headers: Collection[str] = (),
    resolve_host: ResolveHost | None = None,
    max_redirects: int = MAX_MEDIA_REDIRECTS,
    require_https: bool = False,
) -> tuple[httpx.Request, httpx.Response]:
    """Send a GET with per-hop SSRF validation and cross-origin auth stripping."""
    await validate_media_download_url_async(
        url,
        trusted_origin=trusted_origin,
        resolve_host=resolve_host,
        require_https=require_https,
    )
    current_headers = (
        strip_credential_headers(headers, extra_auth_headers)
        if trusted_origin is not None and not is_same_origin(url, trusted_origin)
        else dict(headers)
    )
    request = client.build_request(
        "GET",
        url,
        headers=current_headers,
        params=dict(params) if params else None,
    )
    response = await client.send(request, stream=stream, follow_redirects=False)
    hops = 0
    while response.status_code in _REDIRECT_STATUSES:
        location = response.headers.get("location")
        if not location:
            break
        hops += 1
        if hops > max_redirects:
            await response.aclose()
            raise MediaDownloadBlockedError(
                f"too many redirects (limit {max_redirects})"
            )
        try:
            next_url = str(request.url.join(location))
        except (httpx.InvalidURL, ValueError) as exc:
            await response.aclose()
            raise MediaDownloadBlockedError("invalid redirect target") from exc
        try:
            await validate_media_download_url_async(
                next_url,
                trusted_origin=trusted_origin,
                resolve_host=resolve_host,
                require_https=require_https,
            )
        except BaseException:
            await response.aclose()
            raise
        if not is_same_origin(next_url, str(request.url)):
            current_headers = strip_credential_headers(
                current_headers, extra_auth_headers
            )
        await response.aclose()
        request = client.build_request("GET", next_url, headers=current_headers)
        response = await client.send(request, stream=stream, follow_redirects=False)
    return request, response
