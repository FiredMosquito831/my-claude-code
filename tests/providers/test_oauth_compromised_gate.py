"""A store write under a compromised lock is refused (R3).

``proper-lockfile``'s ``onCompromised`` contract: when a holder's directory was
taken from it -- it stalled past the stale window, somebody broke the lock and
made their own -- the token that holder carries may be from before the
takeover. Writing it would overwrite the token the new holder stored, and with
a single-use refresh token that costs a credential. Every store therefore
checks the held lock's ``compromised`` flag before its write: the write is
skipped, the caller keeps serving the record it holds in memory, the request
never fails, and the refusal is logged once.

The compromised state is injected directly on the held lock, so these tests do
not depend on heartbeat timing. One store each: the ChatGPT store (native and
shared paths), MCC's Claude store, the Antigravity store, and Claude Code's own
file (the shared write-back). Every fixture is written by this module into
``tmp_path``; no credential file is read and no token endpoint is contacted.
"""

import asyncio
import contextlib
import hashlib
import json
import time
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from my_claude_code.providers import oauth_file_lock
from my_claude_code.providers.anthropic_oauth import credentials as anthropic
from my_claude_code.providers.anthropic_oauth import shared as anthropic_shared
from my_claude_code.providers.antigravity_oauth import credentials as antigravity
from my_claude_code.providers.chatgpt_oauth import credentials as chatgpt
from my_claude_code.providers.oauth_account_store import ORIGIN_CLAUDE_CODE, ORIGIN_MCC

_AUTH_CLAIM = "https://api.openai.com/auth"
_NOW = int(time.time())


@pytest.fixture(autouse=True)
def _isolated_names(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Names go to a scratch file, never the operator's own."""

    names = tmp_path / "credential_names.json"
    monkeypatch.setattr(
        "my_claude_code.config.credential_names.credential_names_path",
        lambda: names,
    )
    monkeypatch.setattr(chatgpt, "chatgpt_write_back_enabled", lambda: True)


def _write_json(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")


def _jwt(claims: dict[str, Any]) -> str:
    """An unsigned JWT-shaped token; MCC reads the expiry from its ``exp``."""

    import base64

    def part(document: dict[str, Any]) -> str:
        raw = json.dumps(document, separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    return f"{part({'alg': 'none', 'typ': 'JWT'})}.{part(claims)}.sig"


def _fingerprint(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]


@contextlib.contextmanager
def _compromised_sync_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    """Make every synchronous hold the ChatGPT module takes compromised."""

    real = oauth_file_lock.hold_sync_reentrant

    @contextlib.contextmanager
    def wrapper(
        lock_path: Path, timing: oauth_file_lock.LockTiming, **kwargs: Any
    ) -> Iterator[oauth_file_lock.HeldLock]:
        with real(lock_path, timing, **kwargs) as held:
            held.compromised = True
            yield held

    monkeypatch.setattr(chatgpt, "hold_sync_reentrant", wrapper)
    yield


def _compromised_async_hold(
    real: Any,
) -> Any:
    """A wrapper for an async lock helper that marks the hold compromised."""

    @contextlib.asynccontextmanager
    async def wrapper(
        lock_path: Path, timing: oauth_file_lock.LockTiming, **kwargs: Any
    ) -> AsyncIterator[oauth_file_lock.HeldLock]:
        async with real(lock_path, timing, **kwargs) as held:
            held.compromised = True
            yield held

    return wrapper


# ---------------------------------------------------------------------------
# The ChatGPT store: the reentrant store writer
# ---------------------------------------------------------------------------


def _chatgpt_store(tmp_path: Path) -> Path:
    store = tmp_path / "auth" / "chatgpt-oauth.json"
    tokens = {
        "access_token": _jwt(
            {"exp": _NOW + 3600, _AUTH_CLAIM: {"chatgpt_account_id": "a"}}
        ),
        "refresh_token": "rt-0",
        "account_id": "acct-a",
        "expires_at": _NOW + 3600,
    }
    _write_json(
        store,
        {
            "version": 1,
            "tokens": tokens,
            "accounts_version": 1,
            "accounts": [
                {
                    "id": "acct-a",
                    "tokens": tokens,
                    "origin": "mcc",
                    "origin_path": "",
                    "write_back": False,
                    "added_at": "2026-09-28T00:00:00Z",
                    "ordinal": 1,
                }
            ],
        },
    )
    return store


def test_a_compromised_chatgpt_store_hold_refuses_the_write(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The nested store writer joins the outer hold, so it must inherit it."""

    store = _chatgpt_store(tmp_path)
    before = store.read_bytes()
    with oauth_file_lock.hold_sync_reentrant(
        chatgpt.native_refresh_lock_path(store),
        oauth_file_lock.STORE_WRITE_LOCK_TIMING,
    ) as lock:
        lock.compromised = True
        record = chatgpt.add_or_update_chatgpt_account(
            {
                "access_token": "new-access",
                "refresh_token": "rt-1",
                "account_id": "acct-a",
            },
            auth_path=store,
        )
    assert record.tokens["access_token"] == "new-access", (
        "the caller still gets a record"
    )
    assert store.read_bytes() == before, "a compromised hold wrote the store"
    [stored] = chatgpt.load_chatgpt_accounts(auth_path=store)
    assert stored.tokens["refresh_token"] == "rt-0"


# ---------------------------------------------------------------------------
# The ChatGPT native refresh: the rotated token is served, never stored
# ---------------------------------------------------------------------------


def test_a_compromised_native_chatgpt_refresh_serves_the_token_and_skips_the_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = _chatgpt_store(tmp_path)
    expired = _jwt({"exp": _NOW - 600, _AUTH_CLAIM: {"chatgpt_account_id": "acct-a"}})
    document = json.loads(store.read_text(encoding="utf-8"))
    document["tokens"]["access_token"] = expired
    document["tokens"]["expires_at"] = _NOW - 600
    document["accounts"][0]["tokens"] = document["tokens"]
    _write_json(store, document)
    before = store.read_bytes()
    monkeypatch.setattr(chatgpt, "chatgpt_oauth_auth_path", lambda: store)
    monkeypatch.setattr(
        chatgpt,
        "_refresh_access_token",
        lambda refresh_token: ("rotated-access", "rotated-refresh", _NOW + 3600, None),
    )

    with _compromised_sync_hold(monkeypatch):
        credentials = chatgpt.load_chatgpt_oauth_credentials(purpose="request")

    assert credentials.access_token == "rotated-access", "the request must not fail"
    assert credentials.refresh_token == "rotated-refresh"
    assert store.read_bytes() == before, "a compromised hold wrote the store"


# ---------------------------------------------------------------------------
# The ChatGPT shared (Codex) refresh
# ---------------------------------------------------------------------------


def _chatgpt_shared_world(tmp_path: Path) -> tuple[Path, Path]:
    store = tmp_path / "auth" / "chatgpt-oauth.json"
    codex = tmp_path / "codex" / "auth.json"
    expired = _jwt({"exp": _NOW - 600, _AUTH_CLAIM: {"chatgpt_account_id": "acct-s"}})
    id_token = _jwt({"exp": _NOW + 3600, _AUTH_CLAIM: {"chatgpt_account_id": "acct-s"}})
    tokens: dict[str, Any] = {
        "access_token": expired,
        "refresh_token": "rt-shared-0",
        "id_token": id_token,
        "account_id": "acct-s",
    }
    _write_json(codex, {"tokens": tokens})
    stamp = codex.stat()
    _write_json(
        store,
        {
            "version": 1,
            "tokens": tokens,
            "accounts_version": 1,
            "accounts": [
                {
                    "id": "acct-s",
                    "tokens": tokens,
                    "origin": "codex",
                    "origin_path": str(codex),
                    "write_back": True,
                    "added_at": "2026-09-28T00:00:00Z",
                    "ordinal": 1,
                    "source_stamp": [stamp.st_mtime_ns, stamp.st_size],
                }
            ],
        },
    )
    return store, codex


def test_a_compromised_shared_chatgpt_refresh_serves_the_token_and_skips_the_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store, codex = _chatgpt_shared_world(tmp_path)
    before = store.read_bytes()
    monkeypatch.setattr(chatgpt, "chatgpt_oauth_auth_path", lambda: store)
    monkeypatch.setattr(
        chatgpt,
        "_refresh_access_token",
        lambda refresh_token: ("rotated-access", "rotated-refresh", _NOW + 3600, None),
    )

    with _compromised_sync_hold(monkeypatch):
        credentials = chatgpt.load_chatgpt_oauth_credentials(purpose="request")

    assert credentials.access_token == "rotated-access", "the request must not fail"
    assert store.read_bytes() == before, "a compromised hold wrote the store"
    # Codex's file is not MCC's store: its compare-and-swap guard still holds
    # the rotation, so the record survives even when MCC's copy is skipped.
    written = json.loads(codex.read_text(encoding="utf-8"))["tokens"]
    assert written["access_token"] == "rotated-access"


# ---------------------------------------------------------------------------
# MCC's Claude store (the native Anthropic refresh)
# ---------------------------------------------------------------------------


def _anthropic_world(tmp_path: Path) -> tuple[Path, anthropic.OAuthTokens]:
    store = tmp_path / "anthropic_oauth.json"
    tokens = anthropic.OAuthTokens(
        access_token="at-0",
        refresh_token="rt-0",
        account_uuid="uuid-a",
        expires_at=_NOW - 600,
        source="mcc",
    )
    document = anthropic._token_document(tokens)
    entry = {
        **document,
        "id": "uuid-a",
        "origin": ORIGIN_MCC,
        "originPath": "",
        "writeBack": False,
        "addedAt": "2026-09-28T00:00:00Z",
        "ordinal": 1,
    }
    _write_json(store, {**document, "accountsVersion": 1, "accounts": [entry]})
    return store, tokens


def test_a_compromised_native_anthropic_refresh_serves_the_token_and_skips_the_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store, tokens = _anthropic_world(tmp_path)
    before = store.read_bytes()
    monkeypatch.setattr(anthropic, "managed_store_path", lambda: store)
    monkeypatch.setattr(anthropic, "write_back_enabled", lambda: True)

    async def fake_post(refresh_token: str) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "access_token": "at-1",
                "refresh_token": "rt-1",
                "expires_in": 3600,
                "scope": "user:inference user:profile",
            },
        )

    monkeypatch.setattr(anthropic, "_post_refresh", fake_post)
    monkeypatch.setattr(
        anthropic, "hold_reentrant", _compromised_async_hold(anthropic.hold_reentrant)
    )

    refreshed = asyncio.run(anthropic.refresh_tokens(tokens, account_id="uuid-a"))

    assert refreshed.access_token == "at-1", "the request must not fail"
    assert refreshed.refresh_token == "rt-1"
    assert store.read_bytes() == before, "a compromised hold wrote the store"


# ---------------------------------------------------------------------------
# The Antigravity store
# ---------------------------------------------------------------------------


def test_a_compromised_antigravity_refresh_serves_the_token_and_skips_the_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = tmp_path / "antigravity" / "antigravity_oauth.json"
    tokens = antigravity.OAuthTokens(
        access_token="at-0",
        refresh_token="rt-0",
        expires_at=_NOW - 600,
        source="mcc",
    )
    antigravity.add_or_update_account(tokens, path=store)
    before = store.read_bytes()

    async def fake_post(refresh_token: str, *, timeout: float = 30.0) -> httpx.Response:
        return httpx.Response(
            200,
            json={"access_token": "at-1", "refresh_token": "rt-1", "expires_in": 3600},
        )

    monkeypatch.setattr(antigravity, "_post_refresh", fake_post)
    monkeypatch.setattr(antigravity, "hold", _compromised_async_hold(antigravity.hold))

    refreshed = asyncio.run(antigravity.refresh_tokens(tokens, path=store))

    assert refreshed.access_token == "at-1", "the request must not fail"
    assert refreshed.refresh_token == "rt-1"
    assert store.read_bytes() == before, "a compromised hold wrote the store"


# ---------------------------------------------------------------------------
# Claude Code's own file (the shared write-back retry)
# ---------------------------------------------------------------------------


def _shared_write_back_world(
    tmp_path: Path,
) -> tuple[Path, anthropic_shared.SharedSlot, bytes]:
    """A record whose pending write-back would land in Claude Code's file."""

    credentials = tmp_path / "claude" / ".credentials.json"
    _write_json(
        credentials,
        {
            "claudeAiOauth": {
                "accessToken": "file-access",
                "refreshToken": "rt-posted",
                "expiresAt": int((time.time() + 3600) * 1000),
                "scopes": ["user:inference"],
                "subscriptionType": "max",
            }
        },
    )
    tokens = anthropic.OAuthTokens(
        access_token="mcc-access",
        refresh_token="rt-rotated",
        account_uuid="uuid-a",
        expires_at=_NOW + 3600,
    )
    record = anthropic.AccountRecord(
        id="uuid-a",
        tokens=tokens,
        origin=ORIGIN_CLAUDE_CODE,
        origin_path=str(credentials),
        write_back=True,
        pending_write_back=True,
        pending_posted_fp=_fingerprint("rt-posted"),
    )
    slot = anthropic_shared.SharedSlot(
        slot="uuid-a",
        path=credentials,
        seen=anthropic.OAuthTokens(
            access_token="mcc-access",
            refresh_token="rt-rotated",
            account_uuid="uuid-a",
            expires_at=_NOW + 3600,
        ),
        stamp=None,
        record=record,
    )
    before = credentials.read_bytes()
    return credentials, slot, before


def test_a_compromised_shared_write_back_retry_leaves_claude_code_s_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    credentials, slot, before = _shared_write_back_world(tmp_path)

    real_try_acquire = anthropic_shared.try_acquire

    def compromised_try_acquire(
        lock_path: Path, timing: oauth_file_lock.LockTiming
    ) -> oauth_file_lock.HeldLock | None:
        held = real_try_acquire(lock_path, timing)
        if held is not None:
            held.compromised = True
        return held

    monkeypatch.setattr(anthropic_shared, "try_acquire", compromised_try_acquire)

    served = asyncio.run(anthropic_shared.retry_pending_write_back(slot))

    assert served.access_token == "mcc-access", "the caller must not fail"
    assert credentials.read_bytes() == before, "a compromised hold wrote the file"


def test_an_uncompromised_shared_write_back_retry_still_writes_control(
    tmp_path: Path,
) -> None:
    """The control: the same path writes when nothing was compromised."""

    credentials, slot, before = _shared_write_back_world(tmp_path)

    asyncio.run(anthropic_shared.retry_pending_write_back(slot))

    assert credentials.read_bytes() != before
    written = json.loads(credentials.read_text(encoding="utf-8"))["claudeAiOauth"]
    assert written["accessToken"] == "mcc-access"
    assert written["refreshToken"] == "rt-rotated"
