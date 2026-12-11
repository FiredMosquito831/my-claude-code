"""The shared OAuth stores: written under their own lock, replaced with retry.

R4's two defects, one test each:

* ``save_chatgpt_accounts`` and the Anthropic mirror's MCC-store writes were
  unlocked read-modify-writes of files the refresh path writes **under**
  ``<store>.refresh.lock``. A stale list could overwrite a just-rotated token.
  The write now takes that same lock; when it is busy a write is skipped and
  the load path serves exactly the bytes it already has.
* The ChatGPT and Antigravity stores called bare ``os.replace``. Windows
  refuses to replace a file another process is reading at that instant
  (``PermissionError``), the error escaped, and the client got a 500 with a
  spent refresh token that was never stored. The Anthropic twin already
  retried three times; all three now use the same helper.

Every fixture is written by hand into ``tmp_path``. No token endpoint is
contacted and no real credential file is read.
"""

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

from my_claude_code.providers import oauth_file_lock
from my_claude_code.providers.anthropic_oauth import credentials as anthropic
from my_claude_code.providers.anthropic_oauth import shared as anthropic_shared
from my_claude_code.providers.antigravity_oauth import credentials as antigravity
from my_claude_code.providers.chatgpt_oauth import credentials as chatgpt
from my_claude_code.providers.oauth_account_store import ORIGIN_CLAUDE_CODE, ORIGIN_MCC

#: The real budget is seconds; the tests that prove the SKIP path run it in
#: milliseconds. The stale window stays generous so the held lock is live.
FAST_STORE_LOCKS = oauth_file_lock.LockTiming(
    stale_seconds=30.0,
    heartbeat_seconds=0.0,
    retries=2,
    retry_min_seconds=0.01,
    retry_max_seconds=0.01,
    backoff=True,
    liveness_seconds=0.0,
)


@pytest.fixture(autouse=True)
def _isolated_names(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Names go to a scratch file, never the operator's own."""

    names = tmp_path / "credential_names.json"
    monkeypatch.setattr(
        "my_claude_code.config.credential_names.credential_names_path",
        lambda: names,
    )


def _write_json(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")


def _fail_replace_once(
    monkeypatch: pytest.MonkeyPatch, *, target: Path
) -> dict[str, int]:
    """``os.replace`` onto ``target`` raises ``PermissionError`` once, then works.

    Only replacements of the store under test are counted: the credential-name
    file beside it is written through the same ``os.replace``.
    """

    calls = {"n": 0}
    real = os.replace
    wanted = os.path.normcase(os.path.abspath(target))

    def flaky(source: Any, destination: Any) -> None:
        if os.path.normcase(os.path.abspath(destination)) == wanted:
            calls["n"] += 1
            if calls["n"] == 1:
                raise PermissionError(13, "simulated: another process holds the file")
        real(source, destination)

    monkeypatch.setattr(os, "replace", flaky)
    return calls


# ---------------------------------------------------------------------------
# One sharing violation must not lose the credential
# ---------------------------------------------------------------------------


def test_a_chatgpt_store_write_survives_one_sharing_violation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = tmp_path / "auth" / "chatgpt-oauth.json"
    calls = _fail_replace_once(monkeypatch, target=store)

    chatgpt.add_or_update_chatgpt_account(
        {"access_token": "at-1", "refresh_token": "rt-1", "account_id": "acct-1"},
        auth_path=store,
    )

    assert calls["n"] == 2
    [record] = chatgpt.load_chatgpt_accounts(auth_path=store)
    assert record.id == "acct-1"
    assert record.tokens["access_token"] == "at-1"


def test_an_antigravity_store_write_survives_one_sharing_violation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = tmp_path / "antigravity" / "antigravity_oauth.json"
    calls = _fail_replace_once(monkeypatch, target=store)

    antigravity.add_or_update_account(
        antigravity.OAuthTokens(access_token="at-1", refresh_token="rt-1"),
        path=store,
    )

    assert calls["n"] == 2
    [record] = antigravity.load_accounts(path=store)
    assert record.tokens.access_token == "at-1"


def test_an_anthropic_store_write_survives_one_sharing_violation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = tmp_path / "anthropic_oauth.json"
    monkeypatch.setattr(anthropic, "managed_store_path", lambda: store)
    calls = _fail_replace_once(monkeypatch, target=store)

    anthropic.add_or_update_account(
        anthropic.OAuthTokens(
            access_token="at-1", refresh_token="rt-1", account_uuid="uuid-1"
        ),
        origin=ORIGIN_MCC,
    )

    assert calls["n"] == 2
    [record] = anthropic.load_accounts()
    assert record.id == "uuid-1"
    assert record.tokens.access_token == "at-1"


# ---------------------------------------------------------------------------
# A busy store lock: the write is skipped, the load still answers
# ---------------------------------------------------------------------------


def _chatgpt_shared_world(tmp_path: Path) -> tuple[Path, Path]:
    """One SHARED record whose mirror predates Codex's file (a write to make)."""

    store = tmp_path / "auth" / "chatgpt-oauth.json"
    codex = tmp_path / "codex" / "auth.json"
    _write_json(
        codex,
        {
            "tokens": {
                "access_token": "codex-file-access",
                "refresh_token": "rt-file",
                "account_id": "acct-shared",
            }
        },
    )
    mirror = {
        "access_token": "mirror-access",
        "refresh_token": "rt-mirror",
        "account_id": "acct-shared",
    }
    _write_json(
        store,
        {
            "version": 1,
            "tokens": mirror,
            "accounts_version": 1,
            "accounts": [
                {
                    "id": "acct-shared",
                    "tokens": mirror,
                    "origin": "codex",
                    "origin_path": str(codex),
                    "write_back": True,
                    "added_at": "2026-09-28T00:00:00Z",
                    "ordinal": 1,
                    # Behind Codex's file: resolving the account writes.
                    "source_stamp": [0, 0],
                }
            ],
        },
    )
    return store, codex


def test_a_busy_chatgpt_store_lock_skips_the_write_and_the_load_serves_its_bytes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store, _ = _chatgpt_shared_world(tmp_path)
    monkeypatch.setattr(chatgpt, "chatgpt_oauth_auth_path", lambda: store)
    monkeypatch.setattr(chatgpt, "STORE_WRITE_LOCK_TIMING", FAST_STORE_LOCKS)
    before = store.read_bytes()
    held = oauth_file_lock.try_acquire(
        chatgpt.native_refresh_lock_path(store), FAST_STORE_LOCKS
    )
    assert held is not None
    try:
        served = chatgpt.load_chatgpt_oauth_credentials(
            pinned_account_id="acct-shared", purpose="request"
        )
        recorded = chatgpt.add_or_update_chatgpt_account(
            {
                "access_token": "new-access",
                "refresh_token": "rt-new",
                "account_id": "acct-shared",
            },
            auth_path=store,
        )
    finally:
        held.release()

    # The load path served the mirror and did not fail; the write path
    # returned the record it would have stored and skipped the write.
    assert served.access_token == "mirror-access"
    assert recorded.tokens["access_token"] == "new-access"
    assert store.read_bytes() == before
    [stored] = chatgpt.load_chatgpt_accounts(auth_path=store)
    assert stored.tokens["access_token"] == "mirror-access"


def _anthropic_shared_world(tmp_path: Path) -> tuple[Path, Path]:
    """MCC's store holding an imported record, and Claude Code's newer file."""

    store = tmp_path / "anthropic_oauth.json"
    claude = tmp_path / "claude"
    claude.mkdir()
    credentials = claude / ".credentials.json"
    _write_json(
        credentials,
        {
            "claudeAiOauth": {
                "accessToken": "file-access",
                "refreshToken": "rt-file",
                "expiresAt": int((time.time() + 3600) * 1000),
                "scopes": ["user:inference"],
                "subscriptionType": "max",
            }
        },
    )
    mirror_tokens = anthropic.OAuthTokens(
        access_token="mirror-access",
        refresh_token="rt-mirror",
        account_uuid="uuid-1",
    )
    document = anthropic._token_document(mirror_tokens)
    entry = {
        **document,
        "id": "uuid-1",
        "origin": ORIGIN_CLAUDE_CODE,
        "originPath": str(credentials),
        "writeBack": True,
        "addedAt": "2026-09-28T00:00:00Z",
        "ordinal": 1,
        "sourceStamp": [0, 0],
    }
    _write_json(store, {**document, "accountsVersion": 1, "accounts": [entry]})
    return store, credentials


def test_a_busy_anthropic_store_lock_skips_the_write_and_the_mirror_still_answers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store, credentials = _anthropic_shared_world(tmp_path)
    monkeypatch.setattr(anthropic, "managed_store_path", lambda: store)
    monkeypatch.setattr(anthropic, "claude_credentials_path", lambda: credentials)
    monkeypatch.setattr(anthropic, "STORE_WRITE_LOCK_TIMING", FAST_STORE_LOCKS)
    before = store.read_bytes()
    held = oauth_file_lock.try_acquire(
        anthropic.native_refresh_lock_path(), FAST_STORE_LOCKS
    )
    assert held is not None
    try:
        [record] = anthropic.load_accounts()
        slot = anthropic_shared.resolve_record(record, None)
        anthropic.add_or_update_account(
            anthropic.OAuthTokens(access_token="new-access", refresh_token="rt-new"),
            origin=ORIGIN_MCC,
            wait=True,
        )
    finally:
        held.release()

    # The mirror write was skipped, yet the file's token is what is served.
    assert slot.seen.access_token == "file-access"
    assert store.read_bytes() == before
    [stored] = anthropic.load_accounts()
    assert stored.id == "uuid-1"
    assert stored.tokens.access_token == "mirror-access"
