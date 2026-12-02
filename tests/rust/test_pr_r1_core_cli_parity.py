"""PR R1 parity and zero-WMI verification between Rust ``mcc-cli`` and Python."""

import http.server
import json
import os
import socket
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from my_claude_code.cli import port_diagnostics, port_takeover
from my_claude_code.cli.claude_env import (
    build_claude_proxy_env,
    build_minimal_claude_proxy_env,
)
from my_claude_code.cli.launchers.common import preflight_result
from my_claude_code.config import owner_only, paths
from my_claude_code.config.settings import get_settings
from my_claude_code.core import mcc_processes, rust_bridge
from my_claude_code.providers import oauth_file_lock

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_mcc_cli_bin() -> Path:
    configured = os.environ.get("MCC_RUST_CLI_BIN", "").strip()
    if configured and Path(configured).is_file():
        return Path(configured)
    exe_name = "mcc-cli.exe" if sys.platform == "win32" else "mcc-cli"
    for profile in ("release", "debug"):
        candidate = _REPO_ROOT / "rust" / "target" / profile / exe_name
        if candidate.is_file():
            return candidate
    pytest.skip(f"{exe_name} is not built (set MCC_RUST_CLI_BIN or build rust/)")


def _run_cli(
    bin_path: Path, *args: str, input_bytes: bytes | None = None
) -> dict | list:
    completed = subprocess.run(
        [str(bin_path), *args],
        input=input_bytes,
        capture_output=True,
        check=True,
        timeout=20,
    )
    return json.loads(completed.stdout.decode("utf-8"))


def test_rust_bridge_respects_disable_flag_and_monkeypatch_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bin_path = _resolve_mcc_cli_bin()
    monkeypatch.setenv("MCC_RUST_CLI_BIN", str(bin_path))
    monkeypatch.delenv("MCC_USE_RUST_CORE", raising=False)
    assert rust_bridge.resolve_rust_cli_bin() == str(bin_path)

    monkeypatch.setenv("MCC_USE_RUST_CORE", "0")
    assert rust_bridge.resolve_rust_cli_bin() is None

    monkeypatch.delenv("MCC_USE_RUST_CORE", raising=False)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: None)
    assert rust_bridge.subprocess_is_monkeypatched() is True
    assert rust_bridge.run_rust_cli_json(["version", "--json"]) is None


@pytest.mark.local_serial
def test_process_scan_liveness_and_chains_parity_with_zero_wmi_spawns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bin_path = _resolve_mcc_cli_bin()
    monkeypatch.setenv("MCC_RUST_CLI_BIN", str(bin_path))
    monkeypatch.delenv("MCC_USE_RUST_CORE", raising=False)

    # Guard against fallback into Python's PowerShell / tasklist / netstat paths.
    # Because mcc_processes checks `_scan_windows is _DEFAULT_SCAN_WINDOWS`,
    # we also verify directly via a child script without patching `_scan_windows`
    # that zero powershell/tasklist/netstat invocations occur!
    child_code = """
import json, os, socket, subprocess
from my_claude_code.core import mcc_processes
from my_claude_code.cli import port_diagnostics, port_takeover

seen_cmds = []
orig_popen = subprocess.Popen

class SpyPopen(orig_popen):
    def __init__(self, args, *pargs, **kwargs):
        cmd_list = [str(a) for a in args] if isinstance(args, (list, tuple)) else [str(args)]
        seen_cmds.append(cmd_list)
        super().__init__(args, *pargs, **kwargs)

subprocess.Popen = SpyPopen

procs = mcc_processes.scan_processes()
chains = mcc_processes.mcc_server_chains(procs)
alive_self = mcc_processes.process_is_alive(os.getpid())
alive_dead = mcc_processes.process_is_alive(99999999)

sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.bind(("127.0.0.1", 0))
sock.listen(1)
port = sock.getsockname()[1]
try:
    endpoints = mcc_processes.listening_endpoints()
    owner = port_diagnostics.diagnose_port_owner("127.0.0.1", port)
    ident = port_takeover.identify_process(os.getpid())
finally:
    sock.close()

print(json.dumps({
    "self_pid": os.getpid(),
    "seen_cmds": seen_cmds,
    "has_self": any(p.pid == os.getpid() for p in procs),
    "chains_count": len(chains),
    "alive_self": alive_self,
    "alive_dead": alive_dead,
    "listener_seen": (port, os.getpid()) in endpoints,
    "owner_pid": owner.pid if owner else None,
    "ident_pid": ident.pid,
    "ident_has_image_or_cmd": bool(ident.image or ident.command),
}))
"""
    completed = subprocess.run(
        [sys.executable, "-c", child_code],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "MCC_RUST_CLI_BIN": str(bin_path)},
    )
    report = json.loads(completed.stdout)

    assert report["has_self"] is True
    assert report["alive_self"] is True
    assert report["alive_dead"] is False
    assert report["listener_seen"] is True
    assert report["owner_pid"] == report["self_pid"]
    assert report["ident_pid"] == report["self_pid"]
    assert report["ident_has_image_or_cmd"] is True

    # Every command invoked through the bridge must be mcc-cli, zero WMI/PowerShell/tasklist/netstat.
    assert len(report["seen_cmds"]) >= 5
    for cmd in report["seen_cmds"]:
        exe_name = Path(cmd[0]).name.lower()
        assert exe_name in {"mcc-cli", "mcc-cli.exe"}, f"unexpected spawn: {cmd}"
        joined = " ".join(cmd).lower()
        for forbidden in ("powershell", "tasklist", "netstat", "get-ciminstance"):
            assert forbidden not in joined


@pytest.mark.local_serial
def test_port_diagnostics_skips_python_ladder_when_rust_cli_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bin_path = _resolve_mcc_cli_bin()
    monkeypatch.setenv("MCC_RUST_CLI_BIN", str(bin_path))
    monkeypatch.delenv("MCC_USE_RUST_CORE", raising=False)

    def explode(*_a: object, **_k: object) -> list[object]:
        raise AssertionError(
            "Python _ladder should not be called when Rust CLI is active"
        )

    monkeypatch.setattr(port_diagnostics, "_ladder", explode)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    port = sock.getsockname()[1]
    try:
        owner = port_diagnostics.diagnose_port_owner("127.0.0.1", port)
        assert owner is not None
        assert owner.pid == os.getpid()
        ident = port_takeover.identify_process(os.getpid())
        assert ident.pid == os.getpid()
        assert ident.image or ident.command
    finally:
        sock.close()

    # After closing the socket, the port must be cleanly reported free (not undetermined).
    free_lookup = port_diagnostics.lookup_port_owner("127.0.0.1", port)
    assert free_lookup.owner is None
    assert free_lookup.undetermined is False


@pytest.mark.local_serial
def test_stop_process_via_rust_stops_child_without_touching_self(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bin_path = _resolve_mcc_cli_bin()
    monkeypatch.setenv("MCC_RUST_CLI_BIN", str(bin_path))
    monkeypatch.delenv("MCC_USE_RUST_CORE", raising=False)

    assert mcc_processes.stop_process(os.getpid(), grace=0.1) is False

    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        assert mcc_processes.process_is_alive(child.pid) is True
        assert mcc_processes.stop_process(child.pid, grace=2.0) is True
        child.wait(timeout=5)
        assert mcc_processes.process_is_alive(child.pid) is False
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)


def test_owner_only_acl_and_bytes_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_path = _resolve_mcc_cli_bin()
    payload = b'{\n  "token": "secret-123"\n}\n'

    rust_file = tmp_path / "rust_secret.json"
    py_file = tmp_path / "py_secret.json"

    rust_res = _run_cli(
        bin_path,
        "owner-only-write",
        "--path",
        str(rust_file),
        "--stdin",
        input_bytes=payload,
    )
    assert isinstance(rust_res, dict)
    assert rust_res["restricted"] is True
    assert rust_file.read_bytes() == payload
    assert not (tmp_path / "rust_secret.json.fcc-tmp").exists()

    monkeypatch.setenv("MCC_RUST_CLI_BIN", str(bin_path))
    monkeypatch.delenv("MCC_USE_RUST_CORE", raising=False)
    assert owner_only.write_owner_only_bytes(py_file, payload) is True
    assert py_file.read_bytes() == payload

    if sys.platform == "win32":

        def _aces(path: Path) -> list[str]:
            raw = subprocess.run(
                ["icacls", str(path)], capture_output=True, text=True, check=True
            ).stdout.replace(str(path), "")
            return [
                line.strip()
                for line in raw.splitlines()
                if ":" in line and not line.strip().startswith("Successfully")
            ]

        assert _aces(rust_file) == _aces(py_file)
        # Also verify Python fallback (MCC_USE_RUST_CORE=0) produces identical ACEs.
        py_fallback_file = tmp_path / "py_fallback_secret.json"
        monkeypatch.setenv("MCC_USE_RUST_CORE", "0")
        assert owner_only.write_owner_only_bytes(py_fallback_file, payload) is True
        assert _aces(rust_file) == _aces(py_fallback_file)
    else:
        assert stat.S_IMODE(rust_file.stat().st_mode) == 0o600
        assert stat.S_IMODE(py_file.stat().st_mode) == 0o600


def test_proper_lockfile_interop_between_python_and_rust(tmp_path: Path) -> None:
    bin_path = _resolve_mcc_cli_bin()
    target = tmp_path / "oauth_creds.json"
    lock_dir = oauth_file_lock.lock_dir_for(target)
    timing = oauth_file_lock.LockTiming(
        stale_seconds=2.0,
        heartbeat_seconds=0.0,
        retries=0,
        retry_min_seconds=0.05,
        retry_max_seconds=0.1,
        backoff=False,
        liveness_seconds=0.0,
    )

    # 1. Python acquires lock -> Rust sees busy.
    held_py = oauth_file_lock.try_acquire(lock_dir, timing)
    assert held_py is not None
    rust_busy = subprocess.run(
        [str(bin_path), "lock-test", "--path", str(target), "--stale", "2", "--try"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert rust_busy.returncode == 1
    assert json.loads(rust_busy.stdout)["busy"] is True
    assert not (tmp_path / "oauth_creds.json.lock.owner").exists()
    held_py.release()

    # 2. Rust acquires and keeps lock -> Python sees busy, then breaks once stale.
    rust_keep = _run_cli(
        bin_path, "lock-test", "--path", str(target), "--stale", "2", "--keep-locked"
    )
    assert isinstance(rust_keep, dict)
    assert rust_keep["acquired"] is True
    assert rust_keep["released"] is False
    assert oauth_file_lock.try_acquire(lock_dir, timing) is None
    assert not (tmp_path / "oauth_creds.json.lock.owner").exists()

    # Backdate lock directory mtime past stale_seconds=2 -> Python breaks it cleanly.
    old = time.time() - 10.0
    os.utime(lock_dir, (old, old))
    held_after_stale = oauth_file_lock.try_acquire(lock_dir, timing)
    assert held_after_stale is not None
    held_after_stale.release()

    # 3. Python leaves a stale lock -> Rust breaks it cleanly.
    stale_py = oauth_file_lock.try_acquire(lock_dir, timing)
    assert stale_py is not None
    os.utime(lock_dir, (old, old))
    rust_break = _run_cli(
        bin_path, "lock-test", "--path", str(target), "--stale", "2", "--try"
    )
    assert isinstance(rust_break, dict)
    assert rust_break["acquired"] is True
    assert rust_break["released"] is True
    assert not lock_dir.exists()


def test_launch_env_matches_python_settings_and_env_builders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_path = _resolve_mcc_cli_bin()
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("HOST", raising=False)
    monkeypatch.delenv("PORT", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("ENABLE_WEB_SERVER_TOOLS", raising=False)
    from my_claude_code.config.settings import Settings

    env_path = tmp_path / ".env"
    env_path.write_text(
        "HOST=0.0.0.0\nPORT=18083\nANTHROPIC_AUTH_TOKEN=tok-parity-123\nENABLE_WEB_SERVER_TOOLS=true\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        Settings, "model_config", {**Settings.model_config, "env_file": (env_path,)}
    )

    paths.reset_config_dir_cache()
    get_settings.cache_clear()
    try:
        settings = get_settings()
        py_url = f"http://127.0.0.1:{settings.port}"
        py_min_env = build_minimal_claude_proxy_env(
            proxy_root_url=py_url,
            auth_token=settings.anthropic_auth_token,
            base_env={},
            enable_model_discovery=True,
            enable_web_server_tools=settings.enable_web_server_tools,
        )
        py_legacy_env = build_claude_proxy_env(
            proxy_root_url=py_url,
            auth_token=settings.anthropic_auth_token,
            base_env={},
        )
    finally:
        get_settings.cache_clear()
        paths.reset_config_dir_cache()

    rust_min = _run_cli(
        bin_path,
        "launch-env",
        "--agent",
        "claude",
        "--config-dir",
        str(tmp_path),
        "--discover-models",
    )
    assert isinstance(rust_min, dict)
    assert rust_min["proxy_root_url"] == py_url
    assert rust_min["set"] == py_min_env

    rust_legacy = _run_cli(
        bin_path,
        "launch-env",
        "--agent",
        "claude-old",
        "--config-dir",
        str(tmp_path),
    )
    assert isinstance(rust_legacy, dict)
    assert rust_legacy["set"] == py_legacy_env


def test_health_probe_matches_python_preflight_result() -> None:
    bin_path = _resolve_mcc_cli_bin()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/health":
                body = b'{"status":"healthy"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("X-MCC-Pid", "4242")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        py_res = preflight_result(f"http://127.0.0.1:{port}")
        rust_res = _run_cli(bin_path, "health-probe", "--port", str(port), "--json")
        assert isinstance(rust_res, dict)
        assert rust_res["ok"] is py_res.ok is True
        assert rust_res["status_code"] == py_res.status_code == 200
        assert (
            rust_res["headers"].get("x-mcc-pid") == py_res.header("x-mcc-pid") == "4242"
        )
    finally:
        server.shutdown()
        server.server_close()
