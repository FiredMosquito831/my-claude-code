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
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from my_claude_code.providers import oauth_file_lock
from my_claude_code.providers.anthropic_oauth import credentials as anthropic
from my_claude_code.providers.anthropic_oauth import shared as anthropic_shared
from my_claude_code.providers.antigravity_oauth import credentials as antigravity
from my_claude_code.providers.chatgpt_oauth import credentials as chatgpt
from my_claude_code.providers.oauth_account_store import (
    ORIGIN_CLAUDE_CODE,
    ORIGIN_MCC,
    CredentialStoreBusy,
    PersistOutcome,
    PersistStatus,
)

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
    """R18 (owner Q15): the corrected contract replaces skip-returns-record.

    The load path still serves the bytes it has; an explicit operator add is
    told the store is busy -- no record, no seeded name, no write.
    """

    store, _ = _chatgpt_shared_world(tmp_path)
    names = tmp_path / "credential_names.json"
    monkeypatch.setattr(chatgpt, "chatgpt_oauth_auth_path", lambda: store)
    monkeypatch.setattr(chatgpt, "STORE_WRITE_LOCK_TIMING", FAST_STORE_LOCKS)
    before = store.read_bytes()
    names_before = names.read_text(encoding="utf-8") if names.exists() else ""
    held = oauth_file_lock.try_acquire(
        chatgpt.native_refresh_lock_path(store), FAST_STORE_LOCKS
    )
    assert held is not None
    try:
        served = chatgpt.load_chatgpt_oauth_credentials(
            pinned_account_id="acct-shared", purpose="request"
        )
        outcome = chatgpt.add_or_update_chatgpt_account(
            {
                "access_token": "new-access",
                "refresh_token": "rt-new",
                "account_id": "acct-shared",
            },
            auth_path=store,
            explicit=True,
        )
    finally:
        held.release()

    # The load path served the mirror and did not fail...
    assert served.access_token == "mirror-access"
    # ...and the explicit wire-aware write reports contention, never a record.
    assert isinstance(outcome, PersistOutcome)
    assert outcome.status is PersistStatus.CONTENTION
    assert outcome.record is None and outcome.busy
    assert store.read_bytes() == before
    [stored] = chatgpt.load_chatgpt_accounts(auth_path=store)
    assert stored.tokens["access_token"] == "mirror-access"
    # Nothing was seeded as though the account had been added.
    names_after = names.read_text(encoding="utf-8") if names.exists() else ""
    assert names_after == names_before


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
    """R18 (owner Q15): the Anthropic mirror of the corrected busy contract."""

    store, credentials = _anthropic_shared_world(tmp_path)
    names = tmp_path / "credential_names.json"
    monkeypatch.setattr(anthropic, "managed_store_path", lambda: store)
    monkeypatch.setattr(anthropic, "claude_credentials_path", lambda: credentials)
    monkeypatch.setattr(anthropic, "STORE_WRITE_LOCK_TIMING", FAST_STORE_LOCKS)
    before = store.read_bytes()
    names_before = names.read_text(encoding="utf-8") if names.exists() else ""
    held = oauth_file_lock.try_acquire(
        anthropic.native_refresh_lock_path(), FAST_STORE_LOCKS
    )
    assert held is not None
    try:
        [record] = anthropic.load_accounts()
        slot = anthropic_shared.resolve_record(record, None)
        outcome = anthropic.add_or_update_account(
            anthropic.OAuthTokens(
                access_token="new-access",
                refresh_token="rt-new",
                account_uuid="uuid-1",
            ),
            origin=ORIGIN_MCC,
            explicit=True,
        )
    finally:
        held.release()

    # The mirror write was skipped, yet the file's token is what is served...
    assert slot.seen.access_token == "file-access"
    # ...and the explicit add reports contention rather than a record.
    assert isinstance(outcome, PersistOutcome)
    assert outcome.status is PersistStatus.CONTENTION
    assert outcome.record is None
    assert store.read_bytes() == before
    [stored] = anthropic.load_accounts()
    assert stored.id == "uuid-1"
    assert stored.tokens.access_token == "mirror-access"
    names_after = names.read_text(encoding="utf-8") if names.exists() else ""
    assert names_after == names_before


# ---------------------------------------------------------------------------
# R18 (owner Q15): explicit mutations report a typed outcome
# ---------------------------------------------------------------------------


def _seed_chatgpt_store(store: Path, account_id: str = "acct-1") -> None:
    store.parent.mkdir(parents=True, exist_ok=True)
    tokens = {
        "access_token": "at-old",
        "refresh_token": "rt-old",
        "id_token": "id-old",
        "account_id": account_id,
    }
    _write_json(
        store,
        {
            "version": 1,
            "tokens": tokens,
            "accounts_version": 1,
            "accounts": [
                {
                    "id": account_id,
                    "tokens": tokens,
                    "origin": ORIGIN_MCC,
                    "origin_path": "",
                    "write_back": False,
                    "added_at": "2026-09-28T00:00:00Z",
                    "ordinal": 1,
                }
            ],
        },
    )


def _hold_chatgpt_lock(store: Path) -> Any:
    held = oauth_file_lock.try_acquire(
        chatgpt.native_refresh_lock_path(store), FAST_STORE_LOCKS
    )
    assert held is not None
    return held


def _hold_anthropic_lock() -> Any:
    held = oauth_file_lock.try_acquire(
        anthropic.native_refresh_lock_path(), FAST_STORE_LOCKS
    )
    assert held is not None
    return held


def test_an_explicit_chatgpt_add_reports_busy_instead_of_a_record_when_the_store_lock_is_held(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = tmp_path / "auth" / "chatgpt-oauth.json"
    _seed_chatgpt_store(store)
    names = tmp_path / "credential_names.json"
    monkeypatch.setattr(chatgpt, "STORE_WRITE_LOCK_TIMING", FAST_STORE_LOCKS)
    before = store.read_bytes()
    held = _hold_chatgpt_lock(store)
    try:
        outcome = chatgpt.add_or_update_chatgpt_account(
            {
                "access_token": "at-new",
                "refresh_token": "rt-new",
                "id_token": "id-new",
                "account_id": "acct-1",
            },
            auth_path=store,
            explicit=True,
        )
    finally:
        held.release()
    assert isinstance(outcome, PersistOutcome)
    assert outcome.status is PersistStatus.CONTENTION
    assert outcome.record is None
    assert "busy" in outcome.detail.lower()
    assert store.read_bytes() == before
    assert not names.exists()


def test_an_explicit_chatgpt_add_reports_busy_with_zero_retries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A real held lock dir beyond retries: no sleeps (retries=0)."""

    store = tmp_path / "auth" / "chatgpt-oauth.json"
    _seed_chatgpt_store(store)
    timing = oauth_file_lock.LockTiming(
        stale_seconds=30.0,
        heartbeat_seconds=0.0,
        retries=0,
        retry_min_seconds=0.0,
        retry_max_seconds=0.0,
        backoff=False,
        liveness_seconds=0.0,
    )
    monkeypatch.setattr(chatgpt, "STORE_WRITE_LOCK_TIMING", timing)
    before = store.read_bytes()
    held = _hold_chatgpt_lock(store)
    try:
        outcome = chatgpt.add_or_update_chatgpt_account(
            {"access_token": "at-new", "refresh_token": "rt-new", "account_id": "new"},
            auth_path=store,
            explicit=True,
        )
    finally:
        held.release()
    assert isinstance(outcome, PersistOutcome)
    assert outcome.status is PersistStatus.CONTENTION
    assert store.read_bytes() == before


def test_an_explicit_anthropic_add_and_update_report_busy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = tmp_path / "anthropic_oauth.json"
    monkeypatch.setattr(anthropic, "managed_store_path", lambda: store)
    monkeypatch.setattr(anthropic, "STORE_WRITE_LOCK_TIMING", FAST_STORE_LOCKS)
    seed = anthropic.add_or_update_account(
        anthropic.OAuthTokens(
            access_token="at-old",
            refresh_token="rt-old",
            account_uuid="uuid-1",
        ),
        origin=ORIGIN_MCC,
        explicit=True,
    )
    assert isinstance(seed, PersistOutcome)
    assert seed.persisted and seed.record is not None
    before = store.read_bytes()
    held = _hold_anthropic_lock()
    try:
        added = anthropic.add_or_update_account(
            anthropic.OAuthTokens(
                access_token="at-new",
                refresh_token="rt-new",
                account_uuid="uuid-2",
            ),
            origin=ORIGIN_MCC,
            explicit=True,
        )
        updated = anthropic.update_account_record(
            "uuid-1", explicit=True, write_back=True
        )
    finally:
        held.release()
    for outcome in (added, updated):
        assert isinstance(outcome, PersistOutcome)
        assert outcome.status is PersistStatus.CONTENTION
        assert outcome.record is None
    assert store.read_bytes() == before


def test_remove_distinguishes_missing_from_busy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    chat_store = tmp_path / "auth" / "chatgpt-oauth.json"
    _seed_chatgpt_store(chat_store, "acct-1")
    anthropic_store = tmp_path / "anthropic_oauth.json"
    monkeypatch.setattr(chatgpt, "STORE_WRITE_LOCK_TIMING", FAST_STORE_LOCKS)
    monkeypatch.setattr(anthropic, "STORE_WRITE_LOCK_TIMING", FAST_STORE_LOCKS)
    monkeypatch.setattr(anthropic, "managed_store_path", lambda: anthropic_store)
    anthropic.add_or_update_account(
        anthropic.OAuthTokens(
            access_token="at-old", refresh_token="rt-old", account_uuid="uuid-1"
        ),
        origin=ORIGIN_MCC,
        explicit=True,
    )
    held_chat = _hold_chatgpt_lock(chat_store)
    held_anthropic = _hold_anthropic_lock()
    try:
        # Busy and present: contention, never "missing".
        busy = chatgpt.remove_chatgpt_account(
            "acct-1", auth_path=chat_store, explicit=True
        )
        assert isinstance(busy, PersistOutcome)
        assert busy.status is PersistStatus.CONTENTION
        # Missing (whatever the lock says): a genuinely valid no-op.
        missing = chatgpt.remove_chatgpt_account(
            "not-there", auth_path=chat_store, explicit=True
        )
        assert isinstance(missing, PersistOutcome)
        assert missing.status is PersistStatus.NO_OP
        anthropic_busy = anthropic.remove_account("uuid-1", explicit=True)
        assert isinstance(anthropic_busy, PersistOutcome)
        assert anthropic_busy.status is PersistStatus.CONTENTION
        anthropic_missing = anthropic.remove_account("not-there", explicit=True)
        assert isinstance(anthropic_missing, PersistOutcome)
        assert anthropic_missing.status is PersistStatus.NO_OP
    finally:
        held_chat.release()
        held_anthropic.release()
    # Once the lock is free the same explicit remove persists.
    removed = chatgpt.remove_chatgpt_account(
        "acct-1", auth_path=chat_store, explicit=True
    )
    assert isinstance(removed, PersistOutcome)
    assert removed.status is PersistStatus.PERSISTED
    assert removed.record is not None and removed.record.id == "acct-1"
    assert chatgpt.load_chatgpt_accounts(auth_path=chat_store) == []
    anthropic_removed = anthropic.remove_account("uuid-1", explicit=True)
    assert isinstance(anthropic_removed, PersistOutcome)
    assert anthropic_removed.status is PersistStatus.PERSISTED
    assert anthropic.load_accounts() == []


def test_an_explicit_add_persists_identically_and_survives_a_restart(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Equality: explicit success writes byte-identical store files today would."""

    legacy_store = tmp_path / "legacy" / "chatgpt-oauth.json"
    explicit_store = tmp_path / "explicit" / "chatgpt-oauth.json"
    tokens = {
        "access_token": "at-1",
        "refresh_token": "rt-1",
        "id_token": "id-1",
        "account_id": "acct-1",
    }
    legacy = chatgpt.add_or_update_chatgpt_account(dict(tokens), auth_path=legacy_store)
    assert not isinstance(legacy, PersistOutcome)
    outcome = chatgpt.add_or_update_chatgpt_account(
        dict(tokens), auth_path=explicit_store, explicit=True
    )
    assert isinstance(outcome, PersistOutcome)
    assert outcome.status is PersistStatus.PERSISTED
    assert outcome.record is not None and outcome.record.id == "acct-1"
    assert outcome.record.tokens["access_token"] == "at-1"
    # Byte-identical documents: the explicit path changed the answer, not the write.
    assert explicit_store.read_bytes() == legacy_store.read_bytes()
    # A name was seeded for the persisted account.
    names = tmp_path / "credential_names.json"
    assert names.exists() and "acct-1" in names.read_text(encoding="utf-8")
    # Subsequent restart: a fresh read of the store sees the credential.
    [reloaded] = chatgpt.load_chatgpt_accounts(auth_path=explicit_store)
    assert reloaded.id == "acct-1"
    assert reloaded.tokens["access_token"] == "at-1"


def test_an_explicit_anthropic_add_persists_identically_and_survives_a_restart(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    legacy_store = tmp_path / "legacy-anthropic.json"
    explicit_store = tmp_path / "explicit-anthropic.json"
    tokens = anthropic.OAuthTokens(
        access_token="at-1",
        refresh_token="rt-1",
        account_uuid="uuid-1",
        account_email="person@example.test",
        subscription_type="max",
    )
    monkeypatch.setattr(anthropic, "managed_store_path", lambda: legacy_store)
    legacy = anthropic.add_or_update_account(tokens, origin=ORIGIN_MCC)
    assert not isinstance(legacy, PersistOutcome)
    monkeypatch.setattr(anthropic, "managed_store_path", lambda: explicit_store)
    outcome = anthropic.add_or_update_account(tokens, origin=ORIGIN_MCC, explicit=True)
    assert isinstance(outcome, PersistOutcome)
    assert outcome.status is PersistStatus.PERSISTED
    assert outcome.record is not None and outcome.record.id == "uuid-1"
    assert explicit_store.read_bytes() == legacy_store.read_bytes()
    names = tmp_path / "credential_names.json"
    assert names.exists() and "uuid-1" in names.read_text(encoding="utf-8")
    [reloaded] = anthropic.load_accounts()
    assert reloaded.id == "uuid-1" and reloaded.tokens.access_token == "at-1"


def test_an_explicit_write_failure_is_reported_then_retried(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A transient write failure is honest, retryable and leaves no cache state."""

    store = tmp_path / "auth" / "chatgpt-oauth.json"
    _seed_chatgpt_store(store, "acct-1")
    before = store.read_bytes()
    names = tmp_path / "credential_names.json"
    real_write = chatgpt._atomic_write_private_json

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise PermissionError(13, "simulated: another process holds the file")

    monkeypatch.setattr(chatgpt, "_atomic_write_private_json", refuse)
    outcome = chatgpt.add_or_update_chatgpt_account(
        {"access_token": "at-new", "refresh_token": "rt-new", "account_id": "acct-1"},
        auth_path=store,
        explicit=True,
    )
    assert isinstance(outcome, PersistOutcome)
    assert outcome.status is PersistStatus.RETRYABLE
    assert outcome.record is None
    assert store.read_bytes() == before
    assert not names.exists()
    # Retry once the sharing violation is gone: the same explicit call persists.
    monkeypatch.setattr(chatgpt, "_atomic_write_private_json", real_write)
    retried = chatgpt.add_or_update_chatgpt_account(
        {"access_token": "at-new", "refresh_token": "rt-new", "account_id": "acct-1"},
        auth_path=store,
        explicit=True,
    )
    assert isinstance(retried, PersistOutcome)
    assert retried.status is PersistStatus.PERSISTED
    [stored] = chatgpt.load_chatgpt_accounts(auth_path=store)
    assert stored.tokens["access_token"] == "at-new"


def test_a_permanent_explicit_write_failure_is_not_retryable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = tmp_path / "auth" / "chatgpt-oauth.json"
    _seed_chatgpt_store(store, "acct-1")

    def broken(*args: Any, **kwargs: Any) -> None:
        raise OSError(28, "simulated: no space left")

    monkeypatch.setattr(chatgpt, "_atomic_write_private_json", broken)
    outcome = chatgpt.add_or_update_chatgpt_account(
        {"access_token": "at-new", "refresh_token": "rt-new", "account_id": "acct-1"},
        auth_path=store,
        explicit=True,
    )
    assert isinstance(outcome, PersistOutcome)
    assert outcome.status is PersistStatus.PERMANENT
    assert outcome.record is None


def test_concurrent_explicit_writers_and_readers_keep_the_store_whole(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = tmp_path / "auth" / "chatgpt-oauth.json"
    _seed_chatgpt_store(store, "acct-0")
    errors: list[BaseException] = []
    reads: list[int] = []
    stop = threading.Event()

    def writer(index: int) -> None:
        try:
            # Concurrent readers can make a replace retry run out on Windows
            # (a sharing violation, reported honestly as RETRYABLE): retry the
            # same explicit mutation until it lands.
            for _ in range(20):
                outcome = chatgpt.add_or_update_chatgpt_account(
                    {
                        "access_token": f"at-{index}",
                        "refresh_token": f"rt-{index}",
                        "id_token": f"id-{index}",
                        "account_id": f"acct-{index}",
                    },
                    auth_path=store,
                    explicit=True,
                )
                if outcome.persisted:
                    break
                assert outcome.status in (
                    PersistStatus.CONTENTION,
                    PersistStatus.RETRYABLE,
                )
                time.sleep(0.02)
            assert outcome.persisted
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    def reader() -> None:
        try:
            while not stop.is_set():
                records = chatgpt.load_chatgpt_accounts(auth_path=store)
                reads.append(len(records))
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    readers = [threading.Thread(target=reader, daemon=True) for _ in range(2)]
    for thread in readers:
        thread.start()
    writers = [threading.Thread(target=writer, args=(i,)) for i in range(1, 5)]
    for thread in writers:
        thread.start()
    for thread in writers:
        thread.join(30.0)
    stop.set()
    for thread in readers:
        thread.join(30.0)
    assert errors == []
    assert reads, "no concurrent read happened"
    # A read racing a replace can come back empty (the load path serves what it
    # has, never raises); a read that got the document sees at least the seed.
    assert max(reads) >= 1
    assert all(0 <= count <= 5 for count in reads)
    final_ids = {record.id for record in chatgpt.load_chatgpt_accounts(auth_path=store)}
    assert final_ids == {"acct-0", "acct-1", "acct-2", "acct-3", "acct-4"}


def test_an_explicit_sign_in_reports_busy_when_the_store_lock_is_held(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The anthropic sign-in flow surfaces contention instead of claiming success."""

    import asyncio

    from my_claude_code.providers.anthropic_oauth import oauth_login

    store = tmp_path / "anthropic_oauth.json"
    monkeypatch.setattr(anthropic, "managed_store_path", lambda: store)
    monkeypatch.setattr(anthropic, "STORE_WRITE_LOCK_TIMING", FAST_STORE_LOCKS)

    class _Response:
        status_code = 200

        def json(self) -> dict[str, Any]:
            return {
                "access_token": "at-signin",
                "refresh_token": "rt-signin",
                "expires_in": 3600,
                "account": {"uuid": "uuid-signin"},
            }

    class _Client:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> _Client:
            return self

        async def __aexit__(self, *args: Any) -> bool:
            return False

        async def post(self, *args: Any, **kwargs: Any) -> _Response:
            return _Response()

    monkeypatch.setattr(oauth_login.httpx, "AsyncClient", _Client)
    held = _hold_anthropic_lock()
    try:
        with pytest.raises(CredentialStoreBusy):
            asyncio.run(oauth_login.exchange_code_for_account("code", "verifier"))
    finally:
        held.release()
    assert not store.exists()
    # Retried once the store is free: the same sign-in persists and returns.
    record, tokens = asyncio.run(
        oauth_login.exchange_code_for_account("code", "verifier")
    )
    assert record.id == "uuid-signin"
    assert tokens.access_token == "at-signin"
    [stored] = anthropic.load_accounts()
    assert stored.tokens.access_token == "at-signin"


def test_browser_login_status_reports_busy_when_the_store_lock_is_held(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The browser-login poll says busy -- never "Login successful"."""

    from types import SimpleNamespace

    from my_claude_code.providers.chatgpt_oauth import browser_login

    path = tmp_path / "auth" / "chatgpt-oauth.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(chatgpt, "STORE_WRITE_LOCK_TIMING", FAST_STORE_LOCKS)
    flow = SimpleNamespace(
        done=threading.Event(),
        tokens={
            "access_token": "at-synthetic",
            "refresh_token": "rt-synthetic",
            "id_token": "id-synthetic",
            "account_id": "acct-synthetic",
        },
        expired=False,
    )
    flow.done.set()
    monkeypatch.setattr(browser_login, "_SERVER", SimpleNamespace(active_flow=flow))
    held = _hold_chatgpt_lock(path)
    try:
        status = browser_login.browser_login_status(auth_path=path)
    finally:
        held.release()
    assert status["status"] == "error"
    assert "busy" in status["message"].lower()
    assert "saved" not in status["message"].lower()
    assert not path.exists()
    # With the lock free the same poll completes and persists the credential.
    retried = browser_login.browser_login_status(auth_path=path)
    assert retried["status"] == "complete"
    assert "saved" in retried["message"].lower()
    [stored] = chatgpt.load_chatgpt_accounts(auth_path=path)
    assert stored.tokens["access_token"] == "at-synthetic"
