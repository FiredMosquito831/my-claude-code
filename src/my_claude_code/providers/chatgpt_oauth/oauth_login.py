"""Headless ChatGPT/Codex OAuth device-flow login.

This mirrors the device-auth path used by OpenCode so Free Claude Code can
obtain ChatGPT/Codex OAuth tokens without requiring the official ``codex`` CLI.
"""

import platform
import time
from pathlib import Path
from typing import Any

import httpx

from my_claude_code.core.version import package_version
from my_claude_code.providers.oauth_account_store import (
    CREDENTIAL_STORE_BUSY_MESSAGE,
    CredentialStoreBusy,
    CredentialStoreWriteError,
    PersistOutcome,
    PersistStatus,
)

from .credentials import (
    CODEX_OAUTH_CLIENT_ID,
    CODEX_OAUTH_ORIGINATOR,
    CODEX_OAUTH_TOKEN_URL,
    ChatGPTOAuthError,
    extract_account_id_from_tokens,
    store_managed_chatgpt_oauth_tokens,
)

CHATGPT_OAUTH_ISSUER = "https://auth.openai.com"
CHATGPT_OAUTH_DEVICE_URL = f"{CHATGPT_OAUTH_ISSUER}/api/accounts/deviceauth/usercode"
CHATGPT_OAUTH_DEVICE_TOKEN_URL = f"{CHATGPT_OAUTH_ISSUER}/api/accounts/deviceauth/token"
CHATGPT_OAUTH_DEVICE_VERIFICATION_URL = f"{CHATGPT_OAUTH_ISSUER}/codex/device"
CHATGPT_OAUTH_DEVICE_CALLBACK = f"{CHATGPT_OAUTH_ISSUER}/deviceauth/callback"
CHATGPT_OAUTH_POLL_SAFETY_MS = 3000


class _PendingChatGPTOAuthLogin(Exception):
    """Internal signal that the user has not yet completed device authorization."""


class ChatGPTOAuthLoginError(Exception):
    """Raised when the ChatGPT OAuth login flow fails."""


class ChatGPTOAuthLoginTimeoutError(ChatGPTOAuthLoginError):
    """Raised when the user does not complete login before the deadline."""


def _user_agent() -> str:
    """Return the Codex OAuth client identity every endpoint of this provider uses.

    The inference path has sent this shape since it was written
    (``provider.py``'s own ``_user_agent``); the device flow sent the retired
    tool's name and a version instead -- not a spelling the vendor's own client
    uses. One provider, one identity.

    UNVERIFIED, and stated rather than assumed: that the device endpoints do not
    allow-list the old string. They accept an arbitrary UA today -- the old value
    was never the vendor's -- so this moves *toward* the vendor's own format, and
    a refusal would surface on the first sign-in attempt rather than silently.
    """
    return (
        f"{CODEX_OAUTH_ORIGINATOR}/{package_version()} "
        f"({platform.system()} {platform.release()}; {platform.machine()})"
    )


def _parse_device_response(response: httpx.Response) -> dict[str, Any]:
    if response.status_code != 200:
        raise ChatGPTOAuthLoginError(
            f"Device auth initiation failed: HTTP {response.status_code}"
        )
    data = response.json()
    if not isinstance(data, dict):
        raise ChatGPTOAuthLoginError("Device auth response was not a JSON object")
    return data


def _initiate_device_auth(
    http_client: httpx.Client | None = None,
) -> tuple[str, str, int]:
    """Start a device-auth flow and return (device_auth_id, user_code, interval_ms)."""
    client = http_client or httpx.Client()
    try:
        response = client.post(
            CHATGPT_OAUTH_DEVICE_URL,
            headers={
                "Content-Type": "application/json",
                "originator": CODEX_OAUTH_ORIGINATOR,
                "User-Agent": _user_agent(),
            },
            json={"client_id": CODEX_OAUTH_CLIENT_ID},
            timeout=httpx.Timeout(30.0),
        )
    finally:
        if http_client is None:
            client.close()

    data = _parse_device_response(response)
    device_auth_id = data.get("device_auth_id")
    user_code = data.get("user_code")
    interval = data.get("interval")
    if not isinstance(device_auth_id, str) or not device_auth_id:
        raise ChatGPTOAuthLoginError("Device auth response missing device_auth_id")
    if not isinstance(user_code, str) or not user_code:
        raise ChatGPTOAuthLoginError("Device auth response missing user_code")
    try:
        interval_ms = max(int(interval or 5), 1) * 1000
    except (TypeError, ValueError) as exc:
        raise ChatGPTOAuthLoginError(
            f"Device auth response contained invalid interval: {interval}"
        ) from exc
    return device_auth_id, user_code, interval_ms


def _poll_device_auth(
    device_auth_id: str,
    user_code: str,
    *,
    deadline: float,
    interval_ms: int = 5000,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Poll the device-auth token endpoint until success or timeout."""
    client = http_client or httpx.Client()
    try:
        while True:
            response = client.post(
                CHATGPT_OAUTH_DEVICE_TOKEN_URL,
                headers={
                    "Content-Type": "application/json",
                    "originator": CODEX_OAUTH_ORIGINATOR,
                    "User-Agent": _user_agent(),
                },
                json={
                    "device_auth_id": device_auth_id,
                    "user_code": user_code,
                },
                timeout=httpx.Timeout(30.0),
            )

            if response.status_code == 200:
                data = response.json()
                if isinstance(data, dict) and "authorization_code" in data:
                    return data
                raise ChatGPTOAuthLoginError(
                    "Device auth token response missing authorization_code"
                )

            if response.status_code not in {403, 404}:
                raise ChatGPTOAuthLoginError(
                    f"Device auth token polling failed: HTTP {response.status_code}"
                )

            if time.monotonic() >= deadline:
                raise ChatGPTOAuthLoginTimeoutError(
                    "Timed out waiting for ChatGPT OAuth login completion."
                )

            time.sleep((interval_ms + CHATGPT_OAUTH_POLL_SAFETY_MS) / 1000.0)
    finally:
        if http_client is None:
            client.close()


def _exchange_authorization_code(
    authorization_code: str,
    code_verifier: str,
    *,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Exchange an authorization code for OAuth tokens."""
    client = http_client or httpx.Client()
    try:
        response = client.post(
            CODEX_OAUTH_TOKEN_URL,
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "originator": CODEX_OAUTH_ORIGINATOR,
            },
            data={
                "grant_type": "authorization_code",
                "code": authorization_code,
                "redirect_uri": CHATGPT_OAUTH_DEVICE_CALLBACK,
                "client_id": CODEX_OAUTH_CLIENT_ID,
                "code_verifier": code_verifier,
            },
            timeout=httpx.Timeout(30.0),
        )
    finally:
        if http_client is None:
            client.close()

    if response.status_code != 200:
        raise ChatGPTOAuthLoginError(
            f"Token exchange failed: HTTP {response.status_code}"
        )
    data = response.json()
    if not isinstance(data, dict):
        raise ChatGPTOAuthLoginError("Token exchange response was not a JSON object")
    return data


def _write_managed_auth_file(
    tokens: dict[str, Any],
    *,
    auth_path: Path | None = None,
) -> Path:
    """Persist a complete renewable bundle to FCC's private credential store.

    R18 (owner Q15): this is an operator action. A store write that could not
    take the lock raises :class:`CredentialStoreBusy` (a typed write failure
    raises :class:`CredentialStoreWriteError`) instead of letting the caller
    print "Tokens saved" for a credential that was never stored.
    """

    try:
        result = store_managed_chatgpt_oauth_tokens(
            tokens, auth_path=auth_path, adopt_origin=True, explicit=True
        )
    except ChatGPTOAuthError as exc:
        raise ChatGPTOAuthLoginError(str(exc)) from exc
    outcome = result if isinstance(result, PersistOutcome) else None
    if outcome is not None and outcome.persisted and outcome.record is not None:
        return outcome.record
    if outcome is not None and outcome.busy:
        raise CredentialStoreBusy(outcome.detail or CREDENTIAL_STORE_BUSY_MESSAGE)
    raise CredentialStoreWriteError(
        (outcome.detail if outcome is not None else "")
        or "The credential store could not be written — please try again.",
        retryable=(outcome is not None and outcome.status is PersistStatus.RETRYABLE),
    )


def perform_chatgpt_oauth_login(
    *,
    timeout_seconds: float = 600.0,
    auth_path: Path | None = None,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Run the full ChatGPT/Codex device-auth flow and persist the tokens.

    Returns the token payload. Raises ChatGPTOAuthLoginError or
    ChatGPTOAuthLoginTimeoutError on failure.
    """
    device_auth_id, user_code, interval_ms = _initiate_device_auth(http_client)

    print(
        "\n".join(
            [
                "",
                "ChatGPT OAuth login",
                "===================",
                f"1. Open: {CHATGPT_OAUTH_DEVICE_VERIFICATION_URL}",
                f"2. Enter code: {user_code}",
                f"3. Waiting up to {int(timeout_seconds)} seconds for authorization...",
            ]
        ),
        flush=True,
    )

    deadline = time.monotonic() + timeout_seconds
    device_data = _poll_device_auth(
        device_auth_id,
        user_code,
        deadline=deadline,
        interval_ms=interval_ms,
        http_client=http_client,
    )

    authorization_code = device_data.get("authorization_code")
    code_verifier = device_data.get("code_verifier")
    if not isinstance(authorization_code, str) or not authorization_code:
        raise ChatGPTOAuthLoginError("Device auth response missing authorization_code")
    if not isinstance(code_verifier, str) or not code_verifier:
        raise ChatGPTOAuthLoginError("Device auth response missing code_verifier")

    tokens = _exchange_authorization_code(
        authorization_code,
        code_verifier,
        http_client=http_client,
    )

    access_token = tokens.get("access_token")
    if not isinstance(access_token, str) or not access_token:
        raise ChatGPTOAuthLoginError("Token exchange did not return an access_token")

    account_id = tokens.get("account_id")
    if not isinstance(account_id, str) or not account_id:
        account_id = extract_account_id_from_tokens(
            access_token=access_token,
            id_token=tokens.get("id_token"),
        )
    tokens["account_id"] = account_id

    path = _write_managed_auth_file(tokens, auth_path=auth_path)
    print(f"Tokens saved to: {path}", flush=True)
    if account_id:
        print(f"Account ID: {account_id}", flush=True)

    return tokens


def exchange_device_auth_for_tokens(
    device_auth_id: str,
    user_code: str,
    *,
    timeout_seconds: float = 5.0,
    auth_path: Path | None = None,
    http_client: httpx.Client | None = None,
) -> dict[str, Any] | None:
    """Poll for device-auth completion and exchange tokens.

    Returns the token payload on success, or ``None`` if the user has not yet
    completed authorization (the caller should retry). Raises
    ChatGPTOAuthLoginError for terminal failures.
    """
    try:
        device_data = _poll_device_auth(
            device_auth_id,
            user_code,
            deadline=time.monotonic() + timeout_seconds,
            http_client=http_client,
        )
    except ChatGPTOAuthLoginTimeoutError:
        return None

    authorization_code = device_data.get("authorization_code")
    code_verifier = device_data.get("code_verifier")
    if not isinstance(authorization_code, str) or not authorization_code:
        raise ChatGPTOAuthLoginError("Device auth response missing authorization_code")
    if not isinstance(code_verifier, str) or not code_verifier:
        raise ChatGPTOAuthLoginError("Device auth response missing code_verifier")

    tokens = _exchange_authorization_code(
        authorization_code,
        code_verifier,
        http_client=http_client,
    )

    access_token = tokens.get("access_token")
    if not isinstance(access_token, str) or not access_token:
        raise ChatGPTOAuthLoginError("Token exchange did not return an access_token")

    account_id = tokens.get("account_id")
    if not isinstance(account_id, str) or not account_id:
        account_id = extract_account_id_from_tokens(
            access_token=access_token,
            id_token=tokens.get("id_token"),
        )
    tokens["account_id"] = account_id
    _write_managed_auth_file(tokens, auth_path=auth_path)
    return tokens
