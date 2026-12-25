"""``--list``, ``--add`` and ``--remove`` on both OAuth login commands.

None of these asks Anthropic or OpenAI anything, so all three must work under
a non-tty -- the same guarantee ``--help`` already had, for the same reason: a
console entry point that needs a terminal to tell you what it holds is one you
cannot use from a script.
"""

from pathlib import Path

import pytest

from my_claude_code.config.credential_names import (
    oauth_credential_id,
    oauth_pool_id,
    set_name,
)
from my_claude_code.providers import oauth_file_lock
from my_claude_code.providers.anthropic_oauth import cli as anthropic_cli
from my_claude_code.providers.anthropic_oauth import credentials as creds
from my_claude_code.providers.anthropic_oauth.cli import (
    anthropic_oauth_login_command,
)
from my_claude_code.providers.chatgpt_oauth import browser_login
from my_claude_code.providers.chatgpt_oauth import credentials as chat
from my_claude_code.providers.chatgpt_oauth.browser_login import (
    chatgpt_oauth_login_command,
)
from my_claude_code.providers.oauth_account_store import (
    ORIGIN_MCC,
    CredentialStoreBusy,
)


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        "my_claude_code.config.credential_names.credential_names_path",
        lambda: tmp_path / "credential_names.json",
    )
    monkeypatch.setattr(
        creds, "managed_store_path", lambda: tmp_path / "anthropic_oauth.json"
    )
    creds._REFRESH_LOCKS.clear()


def _seed(count: int = 2) -> list[str]:
    ids = []
    for index in range(count):
        record = creds.add_or_update_account(
            creds.OAuthTokens(
                access_token=f"sk-ant-oat01-secret-{index}",
                refresh_token=f"sk-ant-ort01-secret-{index}",
                expires_at=9_999_999_999,
                account_uuid=f"uuid-{index}",
                subscription_type="max",
            ),
            origin=ORIGIN_MCC,
        )
        ids.append(record.id)
    return ids


def test_list_prints_every_account_and_no_token(capsys) -> None:
    account_ids = _seed(2)
    set_name(
        oauth_pool_id("anthropic_oauth"),
        oauth_credential_id(account_ids[0]),
        "the work one",
    )

    anthropic_oauth_login_command(["--list"])

    output = capsys.readouterr().out
    assert account_ids[0] in output
    assert account_ids[1] in output
    assert "the work one" in output
    assert "max" in output
    # Not one token character, on any row.
    assert "sk-ant-oat01-secret-0" not in output
    assert "sk-ant-ort01-secret-1" not in output


def test_list_works_under_a_non_tty(monkeypatch, capsys) -> None:
    """No prompt, no ``input()``, no consent notice -- it just prints."""
    _seed(1)

    def no_input(*args, **kwargs):
        raise AssertionError("--list must never prompt")

    monkeypatch.setattr("builtins.input", no_input)
    anthropic_oauth_login_command(["--list"])

    assert "uuid-0" in capsys.readouterr().out


def test_list_says_so_when_nothing_is_stored(capsys) -> None:
    anthropic_oauth_login_command(["--list"])

    assert "No Claude subscription accounts are stored." in capsys.readouterr().out


def test_remove_takes_an_account_id(capsys) -> None:
    account_ids = _seed(2)

    anthropic_oauth_login_command(["--remove", account_ids[0]])

    assert [record.id for record in creds.load_accounts()] == [account_ids[1]]
    assert "Disconnected" in capsys.readouterr().out


def test_remove_needs_an_id_and_says_so(capsys) -> None:
    _seed(1)

    with pytest.raises(SystemExit) as exit_info:
        anthropic_oauth_login_command(["--remove"])

    assert exit_info.value.code == 1
    assert "--remove needs an account id" in capsys.readouterr().err


def test_remove_reports_an_unknown_id_rather_than_pretending(capsys) -> None:
    _seed(1)

    with pytest.raises(SystemExit) as exit_info:
        anthropic_oauth_login_command(["--remove", "not-a-real-account"])

    assert exit_info.value.code == 1
    assert len(creds.load_accounts()) == 1


def test_add_is_a_known_option_and_does_not_prompt_to_replace(
    monkeypatch, capsys
) -> None:
    """``--add`` is accepted, and the notice says ADDS rather than replaces."""
    _seed(1)
    monkeypatch.setattr("builtins.input", lambda *args, **kwargs: "no")

    anthropic_oauth_login_command(["--add"])

    output = capsys.readouterr().out
    assert "Continuing ADDS another account." in output
    assert "Continuing will replace it." not in output
    assert "Aborted. Nothing was changed." in output


def test_an_unknown_option_is_still_refused(capsys) -> None:
    with pytest.raises(SystemExit) as exit_info:
        anthropic_oauth_login_command(["--nonsense"])

    assert exit_info.value.code == 1
    assert "Unknown option" in capsys.readouterr().err


def test_the_chatgpt_command_lists_and_removes(monkeypatch, tmp_path, capsys) -> None:
    path = tmp_path / "chatgpt-oauth.json"
    monkeypatch.setattr(chat, "chatgpt_oauth_auth_path", lambda: path)
    chat.add_or_update_chatgpt_account(
        {"access_token": "super-secret", "account_id": "acct-1"}, auth_path=path
    )
    chat.add_or_update_chatgpt_account(
        {"access_token": "also-secret", "account_id": "acct-2"}, auth_path=path
    )

    monkeypatch.setattr("sys.argv", ["mcc-chatgpt-oauth-login", "--list"])
    chatgpt_oauth_login_command()
    output = capsys.readouterr().out
    assert "acct-1" in output and "acct-2" in output
    assert "super-secret" not in output

    monkeypatch.setattr("sys.argv", ["mcc-chatgpt-oauth-login", "--remove", "acct-1"])
    chatgpt_oauth_login_command()

    assert [r.id for r in chat.load_chatgpt_accounts(auth_path=path)] == ["acct-2"]


def test_the_chatgpt_help_works_under_a_non_tty(monkeypatch, capsys) -> None:
    monkeypatch.setattr("sys.argv", ["mcc-chatgpt-oauth-login", "--help"])

    chatgpt_oauth_login_command()

    assert "--remove <account id>" in capsys.readouterr().out


# ------------------------------------------ R18: the CLI is honest about a busy store


_FAST_STORE_LOCKS = oauth_file_lock.LockTiming(
    stale_seconds=30.0,
    heartbeat_seconds=0.0,
    retries=1,
    retry_min_seconds=0.01,
    retry_max_seconds=0.01,
    backoff=True,
    liveness_seconds=0.0,
)


def test_anthropic_cli_remove_reports_busy_not_no_stored_account(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    monkeypatch.setattr(creds, "STORE_WRITE_LOCK_TIMING", _FAST_STORE_LOCKS)
    account_ids = _seed(1)
    held = oauth_file_lock.try_acquire(
        creds.native_refresh_lock_path(), _FAST_STORE_LOCKS
    )
    assert held is not None
    try:
        with pytest.raises(SystemExit) as exit_info:
            anthropic_oauth_login_command(["--remove", account_ids[0]])
    finally:
        held.release()
    assert exit_info.value.code == 1
    captured = capsys.readouterr()
    assert "Credential store busy — please try again." in captured.err
    assert "No stored Claude account" not in captured.err
    assert "Disconnected" not in captured.out
    # Nothing was removed while the lock was busy.
    assert [record.id for record in creds.load_accounts()] == account_ids


def test_anthropic_cli_remove_of_a_missing_account_still_says_no_stored_account(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.setattr(creds, "STORE_WRITE_LOCK_TIMING", _FAST_STORE_LOCKS)
    _seed(1)
    held = oauth_file_lock.try_acquire(
        creds.native_refresh_lock_path(), _FAST_STORE_LOCKS
    )
    assert held is not None
    try:
        with pytest.raises(SystemExit) as exit_info:
            anthropic_oauth_login_command(["--remove", "not-a-real-account"])
    finally:
        held.release()
    assert exit_info.value.code == 1
    assert "No stored Claude account not-a-real-account." in capsys.readouterr().err


def test_anthropic_cli_sign_in_reports_busy_instead_of_signed_in(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    async def busy_exchange(code, verifier, state=None):
        del code, verifier, state
        raise CredentialStoreBusy("Credential store busy — please try again.")

    monkeypatch.setattr(anthropic_cli, "exchange_code", busy_exchange)
    answers = iter(["yes", "pasted-code-synthetic"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    with pytest.raises(SystemExit) as exit_info:
        anthropic_oauth_login_command(["--paste", "--no-browser"])
    assert exit_info.value.code == 1
    captured = capsys.readouterr()
    assert "Credential store busy — please try again." in captured.err
    assert "Signed in." not in captured.out
    assert "was stored" not in captured.out


def test_chatgpt_cli_remove_reports_busy_not_no_stored_account(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    path = tmp_path / "chatgpt-oauth.json"
    monkeypatch.setattr(chat, "chatgpt_oauth_auth_path", lambda: path)
    monkeypatch.setattr(chat, "STORE_WRITE_LOCK_TIMING", _FAST_STORE_LOCKS)
    for account_id in ("acct-1", "acct-2"):
        chat.add_or_update_chatgpt_account(
            {
                "access_token": "a",
                "refresh_token": "r",
                "id_token": "i",
                "account_id": account_id,
            },
            auth_path=path,
        )
    held = oauth_file_lock.try_acquire(
        chat.native_refresh_lock_path(path), _FAST_STORE_LOCKS
    )
    assert held is not None
    try:
        monkeypatch.setattr(
            "sys.argv", ["mcc-chatgpt-oauth-login", "--remove", "acct-1"]
        )
        with pytest.raises(SystemExit) as exit_info:
            chatgpt_oauth_login_command()
        captured = capsys.readouterr()
        assert exit_info.value.code == 1
        assert "Credential store busy — please try again." in captured.err
        assert "No stored ChatGPT account" not in captured.err
        assert "Disconnected" not in captured.out
        # A genuinely missing account is still the honest "no stored" answer.
        monkeypatch.setattr(
            "sys.argv", ["mcc-chatgpt-oauth-login", "--remove", "acct-missing"]
        )
        with pytest.raises(SystemExit) as missing_info:
            chatgpt_oauth_login_command()
        assert missing_info.value.code == 1
        assert "No stored ChatGPT account acct-missing." in capsys.readouterr().err
    finally:
        held.release()
    assert [r.id for r in chat.load_chatgpt_accounts(auth_path=path)] == [
        "acct-1",
        "acct-2",
    ]


def test_chatgpt_cli_sign_in_reports_busy_instead_of_tokens_saved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    path = tmp_path / "chatgpt-oauth.json"
    monkeypatch.setattr(chat, "chatgpt_oauth_auth_path", lambda: path)
    monkeypatch.setattr(chat, "STORE_WRITE_LOCK_TIMING", _FAST_STORE_LOCKS)
    tokens = {
        "access_token": "at-synthetic",
        "refresh_token": "rt-synthetic",
        "id_token": "id-synthetic",
        "account_id": "acct-synthetic",
    }

    def busy_login() -> None:
        browser_login._write_managed_auth_file(dict(tokens), auth_path=path)

    monkeypatch.setattr(browser_login, "perform_chatgpt_oauth_login", busy_login)
    held = oauth_file_lock.try_acquire(
        chat.native_refresh_lock_path(path), _FAST_STORE_LOCKS
    )
    assert held is not None
    try:
        monkeypatch.setattr("sys.argv", ["mcc-chatgpt-oauth-login", "--device"])
        with pytest.raises(SystemExit) as exit_info:
            chatgpt_oauth_login_command()
    finally:
        held.release()
    assert exit_info.value.code == 1
    captured = capsys.readouterr()
    assert "Credential store busy — please try again." in captured.err
    assert "Tokens saved" not in captured.out
    assert not path.exists()
