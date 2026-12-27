"""Pure-stdlib authentication header signers for declarative media drivers.

Zero third-party dependencies, zero TLS changes, and zero secret logging:
errors never echo credential values.
"""

import base64
import hashlib
import hmac
import json
import time

from my_claude_code.config.media_drivers import MediaDriverSpec

_JWT_HEADER_B64 = (
    base64.urlsafe_b64encode(
        json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode(
            "utf-8"
        )
    )
    .rstrip(b"=")
    .decode("ascii")
)
_KLING_NBF_SKEW_SECONDS = 5


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def parse_kling_credential(credential: str) -> tuple[str, str]:
    """Split a composite ``"access_key:secret_key"`` Kling credential string."""

    access_key, sep, secret_key = credential.partition(":")
    ak = access_key.strip()
    sk = secret_key.strip()
    if not sep or not ak or not sk:
        raise ValueError(
            "kling_hs256_jwt credential must be in 'access_key:secret_key' format"
        )
    return ak, sk


def sign_kling_hs256_jwt(
    access_key: str,
    secret_key: str | None = None,
    *,
    ttl_seconds: int = 1800,
    now: float | None = None,
) -> str:
    """Sign an RFC 7519 HS256 JWT for Kling AI (``iss``, ``exp``, ``nbf``).

    Accepts either ``(access_key, secret_key)`` or a single composite
    ``"access_key:secret_key"`` string as ``access_key`` when ``secret_key``
    is ``None``.
    """

    if secret_key is None:
        ak, sk = parse_kling_credential(access_key)
    else:
        ak = access_key.strip()
        sk = secret_key.strip()
        if not ak or not sk:
            raise ValueError(
                "kling_hs256_jwt requires non-empty access_key and secret_key"
            )
    if isinstance(ttl_seconds, bool) or ttl_seconds <= 0:
        raise ValueError("kling_hs256_jwt ttl_seconds must be a positive integer")

    timestamp = int(time.time() if now is None else now)
    payload = {
        "iss": ak,
        "exp": timestamp + int(ttl_seconds),
        "nbf": timestamp - _KLING_NBF_SKEW_SECONDS,
    }
    payload_b64 = _b64url(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{_JWT_HEADER_B64}.{payload_b64}".encode("ascii")
    signature = hmac.new(sk.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{_JWT_HEADER_B64}.{payload_b64}.{_b64url(signature)}"


def auth_headers_for_driver(
    spec: MediaDriverSpec | None,
    api_key: str | None,
    *,
    auth_header_override: str | None = None,
    now: float | None = None,
) -> dict[str, str]:
    """Build upstream authentication headers for ``spec`` and ``api_key``."""

    if not api_key:
        return {}
    if spec is None:
        if auth_header_override:
            return {auth_header_override: api_key}
        return {"Authorization": f"Bearer {api_key}"}

    mode = spec.auth_mode
    if mode == "none":
        return {}
    if mode == "kling_hs256_jwt":
        token = sign_kling_hs256_jwt(api_key, now=now)
        return {"Authorization": f"Bearer {token}"}
    if mode == "token_header":
        header = auth_header_override or spec.auth_header or "Authorization"
        scheme = spec.auth_scheme or "Token"
        return {header: f"{scheme} {api_key}"}
    if mode == "header_raw":
        header = auth_header_override or spec.auth_header or "Authorization"
        if spec.auth_scheme:
            return {header: f"{spec.auth_scheme} {api_key}"}
        return {header: api_key}
    # mode == "bearer"
    if auth_header_override:
        return {auth_header_override: api_key}
    return {"Authorization": f"Bearer {api_key}"}


__all__ = [
    "auth_headers_for_driver",
    "parse_kling_credential",
    "sign_kling_hs256_jwt",
]
