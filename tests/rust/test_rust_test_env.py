"""Offline unit tests for ``scripts/rust_test_env.ps1`` and its helper."""

import json
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from scripts.rust_test_env_helper import (
    backup_sqlite_database,
    rewrite_dotenv_text,
    sync_config_dir,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "rust_test_env.ps1"


def test_ps1_script_has_no_utf8_bom() -> None:
    raw = _SCRIPT_PATH.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "PowerShell script must be UTF-8 no BOM"
    assert not raw.startswith((b"\xff\xfe", b"\xfe\xff"))
    text = raw.decode("utf-8")
    assert "$IsWindows" not in text, (
        "Avoid PS6+ $IsWindows under Set-StrictMode -Version Latest for PS 5.1 compatibility"
    )


def test_rewrite_dotenv_text_isolates_ports_and_write_back_without_losing_keys() -> (
    None
):
    source = (
        "# Production settings\r\n"
        "PORT=8082\r\n"
        "MODEL=anthropic/claude-sonnet-4-5\r\n"
        "NVIDIA_NIM_API_KEY=nvapi-super-secret\r\n"
        "PROXY_RUNNER_PORTS=41000-41999\r\n"
        "REMOTE_PORT=9010\r\n"
        "ANTHROPIC_OAUTH_WRITE_BACK=1\r\n"
    )

    rewritten = rewrite_dotenv_text(source, port=8083)

    assert "# Production settings\r\n" in rewritten
    assert "PORT=8083\r\n" in rewritten
    assert "MODEL=anthropic/claude-sonnet-4-5\r\n" in rewritten
    assert "NVIDIA_NIM_API_KEY=nvapi-super-secret\r\n" in rewritten
    assert "PROXY_RUNNER_PORTS=42000-42999\r\n" in rewritten
    assert "REMOTE_PORT=9110\r\n" in rewritten
    assert "MCC_OAUTH_SHARED_WRITE_BACK=0\r\n" in rewritten
    assert "ANTHROPIC_OAUTH_WRITE_BACK=0\r\n" in rewritten
    assert "CHATGPT_OAUTH_WRITE_BACK=0\r\n" in rewritten


def test_rewrite_dotenv_text_preserves_empty_remote_port_and_adds_missing_keys() -> (
    None
):
    rewritten = rewrite_dotenv_text(
        "REMOTE_PORT=\nCUSTOM_URL=https://example.invalid\n"
    )

    assert "REMOTE_PORT=\n" in rewritten
    assert "CUSTOM_URL=https://example.invalid\n" in rewritten
    assert "PORT=8083\n" in rewritten
    assert "PROXY_RUNNER_PORTS=42000-42999\n" in rewritten
    assert "MCC_OAUTH_SHARED_WRITE_BACK=0\n" in rewritten


def test_sqlite_backup_clones_live_wal_database_cleanly(tmp_path: Path) -> None:
    src_dir = tmp_path / "source-mcc"
    dst_root = tmp_path / "rust-test"
    src_dir.mkdir()

    src_db = src_dir / "requests.db"
    src_env = src_dir / ".env"
    src_env.write_text("PORT=8082\nOPENAI_API_KEY=sk-test\n", encoding="utf-8")
    (src_dir / "server.pid").write_text("99999", encoding="utf-8")
    (src_dir / "desktop.lock").write_text("locked", encoding="utf-8")
    (src_dir / "model_overrides.json").write_text('{"a": 1}\n', encoding="utf-8")

    # Keep the source DB open in WAL mode with uncheckpointed frames while syncing.
    with closing(sqlite3.connect(src_db)) as live_conn:
        live_conn.execute("PRAGMA journal_mode=WAL;")
        live_conn.execute("PRAGMA wal_autocheckpoint=0;")
        live_conn.execute("CREATE TABLE requests (id INTEGER PRIMARY KEY, path TEXT);")
        live_conn.execute("INSERT INTO requests (id, path) VALUES (1, '/v1/messages');")
        live_conn.commit()
        live_conn.execute(
            "INSERT INTO requests (id, path) VALUES (2, '/v1/responses');"
        )
        live_conn.commit()

        report = sync_config_dir(src_dir, dst_root / "data", port=18603)

    assert "requests.db" in report["backed_up_dbs"]
    assert "server.pid" in report["skipped_files"]
    assert "desktop.lock" in report["skipped_files"]
    assert not (dst_root / "data" / "server.pid").exists()
    assert not (dst_root / "data" / "desktop.lock").exists()
    assert (dst_root / "data" / "model_overrides.json").read_text(encoding="utf-8") == (
        '{"a": 1}\n'
    )

    with closing(sqlite3.connect(dst_root / "data" / "requests.db")) as cloned_conn:
        rows = cloned_conn.execute(
            "SELECT id, path FROM requests ORDER BY id"
        ).fetchall()
    assert rows == [(1, "/v1/messages"), (2, "/v1/responses")]

    # desktop-profile WebView2 cache dir must be excluded from clone.
    (src_dir / "desktop-profile").mkdir()
    (src_dir / "desktop-profile" / "cache.db").write_bytes(b"sqlite")
    resync = sync_config_dir(src_dir, dst_root / "data", port=18603)
    assert not (dst_root / "data" / "desktop-profile").exists()
    assert "cache.db" not in resync["backed_up_dbs"]

    # Source config dir and .env must remain completely untouched.
    assert src_env.read_text(encoding="utf-8") == "PORT=8082\nOPENAI_API_KEY=sk-test\n"

    # Re-running backup overwrites stale WAL/DB cleanly.
    backup_sqlite_database(src_db, dst_root / "data" / "requests.db")
    with closing(sqlite3.connect(dst_root / "data" / "requests.db")) as cloned_again:
        assert cloned_again.execute("SELECT COUNT(*) FROM requests").fetchone() == (2,)


@pytest.mark.skipif(
    sys.platform != "win32" and shutil.which("pwsh") is None,
    reason="PowerShell (pwsh) is not installed on this runner",
)
def test_rust_test_env_dry_run_command_generation(tmp_path: Path) -> None:
    shell_exe = shutil.which("pwsh") or shutil.which("powershell")
    assert shell_exe is not None

    src_dir = tmp_path / "prod-mcc"
    test_root = tmp_path / "rust-test-root"
    completed = subprocess.run(
        [
            shell_exe,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(_SCRIPT_PATH),
            "-Action",
            "Sync",
            "-Install",
            "-Start",
            "-OpenBrowser",
            "-LaunchDesktop",
            "-SourceConfigDir",
            str(src_dir),
            "-TestRoot",
            str(test_root),
            "-Port",
            "18603",
            "-DryRun",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        check=False,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout
    out = completed.stdout
    assert "rust_test_env_helper.py" in out
    assert "--port 18603" in out
    assert "42000-42999" in out
    assert "uv venv" in out
    assert "cargo build --release" in out
    assert "--no-port-takeover" in out
    assert "mcc-proxy" in out
    assert "--spawn-backend" in out
    assert "MCC_RUST_DATA_PLANE=1" in out
    assert "MCC_RUST_CLI_BIN=" in out
    assert "MCC_SHELL_SEPARATE_INSTANCE=1" in out
    assert "WEBVIEW2_USER_DATA_FOLDER=" in out
    assert not test_root.exists()


@pytest.mark.skipif(
    sys.platform != "win32" and shutil.which("pwsh") is None,
    reason="PowerShell (pwsh) is not installed on this runner",
)
def test_rust_test_env_dry_run_python_only_rollback(tmp_path: Path) -> None:
    shell_exe = shutil.which("pwsh") or shutil.which("powershell")
    assert shell_exe is not None

    src_dir = tmp_path / "prod-mcc"
    test_root = tmp_path / "rust-test-root-py"
    completed = subprocess.run(
        [
            shell_exe,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(_SCRIPT_PATH),
            "-Action",
            "Start",
            "-SourceConfigDir",
            str(src_dir),
            "-TestRoot",
            str(test_root),
            "-Port",
            "18604",
            "-RustDataPlane:$false",
            "-DryRun",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        check=False,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout
    out = completed.stdout
    assert "MCC_RUST_DATA_PLANE=0" in out
    assert "mcc-server.exe" in out
    assert "--spawn-backend" not in out


@pytest.mark.skipif(
    sys.platform != "win32" and shutil.which("pwsh") is None,
    reason="PowerShell (pwsh) is not installed on this runner",
)
def test_rust_test_env_status_reports_not_running_when_empty(tmp_path: Path) -> None:
    shell_exe = shutil.which("pwsh") or shutil.which("powershell")
    assert shell_exe is not None

    test_root = tmp_path / "empty-root"
    completed = subprocess.run(
        [
            shell_exe,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(_SCRIPT_PATH),
            "-Action",
            "Status",
            "-TestRoot",
            str(test_root),
            "-Port",
            "18603",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        check=False,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout
    payload = json.loads(completed.stdout)
    assert payload["running"] is False
    assert payload["healthy"] is False
    assert payload["port"] == 18603
