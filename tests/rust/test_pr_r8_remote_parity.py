"""Cross-language parity tests for PR R8 (`mcc-remote` & `mcc-cli remote-*` commands)."""

import base64
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from my_claude_code.api.remote_auth import _sign_device_token, _verify_device_token
from my_claude_code.runtime.remote.discovery import is_within_allowed_roots
from my_claude_code.runtime.remote.hub import RemoteRuntimeHub, driver_tier_for_harness
from my_claude_code.runtime.remote.notifications import (
    _format_notification_content,
    build_vapid_jwt,
    load_or_create_vapid_keys,
)
from my_claude_code.runtime.remote.pty_bridge import win_exec_argv
from my_claude_code.runtime.remote.qr import encode_qr_matrix, render_qr_svg
from my_claude_code.runtime.remote.sidecar import (
    read_rc_runtime,
    upsert_rc_runtime_entry,
)
from my_claude_code.runtime.remote.store import RemoteStore
from my_claude_code.runtime.remote.tunnels import _normalize_public_url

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
    args: list[str],
    *,
    stdin_text: str | None = None,
    check: bool = True,
) -> tuple[int, dict[str, Any]]:
    cli = _resolve_mcc_cli_bin()
    proc = subprocess.run(
        [str(cli), *args],
        input=stdin_text,
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=30,
        check=False,
    )
    if check and proc.returncode != 0:
        raise AssertionError(
            f"mcc-cli {args} exited {proc.returncode}:\n"
            f"stdout={proc.stdout}\nstderr={proc.stderr}"
        )
    parsed = json.loads(proc.stdout) if proc.stdout.strip() else {}
    return proc.returncode, parsed


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(raw: str) -> bytes:
    return base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4))


def test_qr_svg_byte_for_byte_parity_across_versions_1_to_10() -> None:
    payloads = [
        "https://a.ts.net/rc?p=1",  # v1/v2
        "https://laptop.ts.net/rc?pair=" + ("a" * 10),  # v2/v3
        "https://laptop.ts.net/rc?pair=" + ("b" * 30),  # v4
        "https://laptop.ts.net/rc?pair=" + ("c" * 55),  # v5
        "https://laptop.ts.net/rc?pair=" + ("d" * 80),  # v6
        "https://laptop.ts.net/rc?pair=" + ("e" * 110),  # v7
        "https://laptop.ts.net/rc?pair=" + ("f" * 145),  # v8
        "https://laptop.ts.net/rc?pair=" + ("g" * 185),  # v9
        "https://laptop.ts.net/rc?pair=" + ("h" * 230),  # v10
        "https://host.example/rc?a=1&b=<tag>'\"x",  # HTML escaping parity
    ]
    seen_versions: set[int] = set()
    for url in payloads:
        py_svg = render_qr_svg(url)
        py_size = len(encode_qr_matrix(url))
        _, rust_out = _run_cli(["remote-qr", "--url", url])
        assert rust_out["ok"] is True
        assert rust_out["module_count"] == py_size
        assert rust_out["svg"] == py_svg
        seen_versions.add(int(rust_out["version"]))

    assert 1 in seen_versions or 2 in seen_versions
    assert 7 in seen_versions
    assert 10 in seen_versions

    _, custom_out = _run_cli(
        [
            "remote-qr",
            "--url",
            "https://box.ts.net/rc",
            "--quiet-zone",
            "2",
            "--module-px",
            "4",
        ]
    )
    assert custom_out["svg"] == render_qr_svg(
        "https://box.ts.net/rc", quiet_zone=2, module_px=4
    )

    rc, _ = _run_cli(["remote-qr", "--url", "x" * 300], check=False)
    assert rc != 0


def test_remote_store_bidirectional_binary_db_interoperability(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg_dir = tmp_path / "mcc_cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("MCC_CONFIG_DIR", str(cfg_dir))
    db_path = cfg_dir / "rc_sessions.db"

    py_store = RemoteStore()
    try:
        py_secret = py_store.get_or_create_signing_secret("")
        assert len(py_secret) == 64

        py_store.create_session(
            {
                "id": "rc_py_1",
                "harness": "claude",
                "driver_tier": "tier_1b_claude",
                "title": "Py Created",
                "cwd": str(tmp_path),
                "permission_mode": "ask",
                "status": "running",
                "model": "claude-sonnet",
                "reasoning_effort": "high",
                "provider_id": "anthropic",
                "origin": "rc_server",
                "pid": 4321,
                "sidecar_pid": 8765,
                "created_at": 1000.0,
                "updated_at": 1001.0,
            }
        )
        py_ev = py_store.append_event(
            "rc_py_1", "session.state", {"status": "running", "note": "from-py"}
        )
        py_store.create_approval(
            approval_id="ap_py_1",
            session_id="rc_py_1",
            tool_name="Bash",
            tool_use_id="tu_py_1",
            tool_input={"command": "echo hi"},
        )
        py_store.upsert_push_subscription(
            endpoint="https://push.example/py",
            p256dh="pk_py",
            auth="auth_py",
            device_id="dev_py",
        )
        py_store.register_device(
            device_id="dev_py",
            label="Python Phone",
            user_agent="TestUA/1.0",
            ip="ip:127.0.0.1",
        )
        py_token = _sign_device_token(py_secret, "dev_py", 1_700_000_001)

        # 1. Rust reads the exact DB & JSON files written by Python
        _, inspected = _run_cli(
            [
                "remote-store-inspect",
                "--db",
                str(db_path),
                "--session-id",
                "rc_py_1",
            ]
        )
        assert inspected["session"]["id"] == "rc_py_1"
        assert inspected["session"]["pid"] == 4321
        assert inspected["session"]["sidecar_pid"] == 8765
        assert inspected["session"]["reasoning_effort"] == "high"
        assert len(inspected["events"]) == 1
        assert inspected["events"][0]["seq"] == py_ev["seq"]
        assert inspected["events"][0]["payload"] == {
            "status": "running",
            "note": "from-py",
        }
        assert len(inspected["pending_approvals"]) == 1
        assert inspected["pending_approvals"][0]["input"] == {"command": "echo hi"}
        assert len(inspected["push_subscriptions"]) == 1
        assert (
            inspected["push_subscriptions"][0]["endpoint"] == "https://push.example/py"
        )
        assert len(inspected["devices"]) == 1
        assert inspected["devices"][0]["device_id"] == "dev_py"

        # 2. Rust mutates the SAME DB (updates py session, appends event, creates rust session, signs token)
        rust_batch = {
            "create_sessions": [
                {
                    "id": "rc_rs_2",
                    "harness": "codex",
                    "driver_tier": "tier_1a_codex",
                    "title": "Rust Created",
                    "cwd": str(tmp_path),
                    "worktree_path": "",
                    "branch_name": "",
                    "permission_mode": "auto_edits",
                    "status": "idle",
                    "model": "gpt-5.4",
                    "reasoning_effort": "medium",
                    "provider_id": "openai",
                    "external_session_id": "",
                    "server_url": "",
                    "attach_hint": "",
                    "origin": "cli_rc",
                    "pid": 9999,
                    "sidecar_pid": None,
                    "created_at": 1002.0,
                    "updated_at": 1003.0,
                    "last_error": "",
                }
            ],
            "update_sessions": [
                {
                    "session_id": "rc_py_1",
                    "fields": {"status": "exited", "pid": None},
                }
            ],
            "append_events": [
                {
                    "session_id": "rc_py_1",
                    "kind": "session.exited",
                    "payload": {"returncode": 0, "by": "rust"},
                }
            ],
            "resolve_approvals": [
                {
                    "approval_id": "ap_py_1",
                    "status": "approved",
                    "decision": "allow_once",
                }
            ],
            "register_devices": [
                {
                    "device_id": "dev_rs",
                    "label": "Rust Tablet",
                    "user_agent": "RustUA/1.0",
                    "ip": "ip:127.0.0.1",
                }
            ],
            "configured_secret": "",
            "sign_token": {
                "secret": py_secret,
                "device_id": "dev_rs",
                "issued_at": 1_700_000_002,
            },
            "verify_token": {"secret": py_secret, "token": py_token},
            "inspect_session_id": "rc_py_1",
            "since_seq": 0,
        }
        _, roundtrip = _run_cli(
            ["remote-store-roundtrip", "--db", str(db_path), "--stdin"],
            stdin_text=json.dumps(rust_batch),
        )
        assert roundtrip["signing_secret"] == py_secret
        assert roundtrip["verified_device_id"] == "dev_py"
        rust_signed_token = roundtrip["signed_token"]
        assert _verify_device_token(py_secret, rust_signed_token) == "dev_rs"

        # 3. Python reads all mutations made by Rust on the SAME rc_sessions.db & rc_devices.json
        py_updated = py_store.get_session("rc_py_1")
        assert py_updated is not None
        assert py_updated["status"] == "exited"
        assert py_updated["pid"] is None

        py_rs_sess = py_store.get_session("rc_rs_2")
        assert py_rs_sess is not None
        assert py_rs_sess["harness"] == "codex"
        assert py_rs_sess["origin"] == "cli_rc"

        py_events = py_store.list_events("rc_py_1", since_seq=py_ev["seq"])
        assert len(py_events) == 1
        assert py_events[0]["kind"] == "session.exited"
        assert py_events[0]["payload"] == {"returncode": 0, "by": "rust"}

        assert py_store.list_pending_approvals("rc_py_1") == []
        device_ids = {d["device_id"] for d in py_store.list_devices()}
        assert {"dev_py", "dev_rs"} <= device_ids
    finally:
        py_store.close()


def test_live_rust_pty_bridge_spawn_write_resize_scrollback_and_win_exec_argv(
    tmp_path: Path,
) -> None:
    script = tmp_path / "echo_pty.py"
    script.write_text(
        "\n".join(
            [
                "import sys",
                "sys.stdout.write('READY\\n')",
                "sys.stdout.flush()",
                "for line in sys.stdin:",
                "    s = line.strip()",
                "    if s == 'QUIT':",
                "        sys.stdout.write('BYE\\n')",
                "        sys.stdout.flush()",
                "        break",
                "    if s:",
                "        sys.stdout.write(f'OUT:{s.upper()}\\n')",
                "        sys.stdout.flush()",
            ]
        ),
        encoding="utf-8",
    )

    payload = {
        "argv": [sys.executable, "-u", str(script)],
        "cwd": str(tmp_path),
        "cols": 100,
        "rows": 30,
        "steps": [
            {"wait_for": "READY", "resize": [132, 42], "write": "hello rust pty\r"},
            {"wait_for": "OUT:HELLO RUST PTY", "write": "QUIT\r"},
            {"wait_for": "BYE"},
        ],
        "wait_for_exit": True,
        "timeout_ms": 10000,
    }
    _, out = _run_cli(
        ["remote-pty-run", "--stdin"],
        stdin_text=json.dumps(payload),
    )
    assert out["ok"] is True
    assert isinstance(out["pid"], int) and out["pid"] > 0
    assert out["exit_code"] == 0
    assert "READY" in out["output_text"]
    assert "OUT:HELLO RUST PTY" in out["output_text"]
    assert "BYE" in out["output_text"]
    scrollback = base64.b64decode(out["scrollback_b64"])
    assert b"READY" in scrollback
    assert b"OUT:HELLO RUST PTY" in scrollback
    assert out["win_exec_argv"] == win_exec_argv([sys.executable, "-u", str(script)])


def test_hub_sidecar_tunnel_and_ws_codecs_parity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    allowed = tmp_path / "allowed"
    sub = allowed / "proj"
    outside = tmp_path / "outside"
    sub.mkdir(parents=True)
    outside.mkdir(parents=True)

    rt_path = tmp_path / "rc_runtime.json"
    upsert_rc_runtime_entry_py = {
        "session_id": "rc_alive",
        "harness": "claude",
        "cwd": str(sub),
        "host": "127.0.0.1",
        "port": 49123,
        "secret": "secret-token-0123456789",
        "pid": os.getpid(),
        "sidecar_pid": os.getpid(),
        "started_at": 1000.0,
    }
    stale_entry = {
        "session_id": "rc_dead",
        "harness": "claude",
        "cwd": str(sub),
        "host": "127.0.0.1",
        "port": 49124,
        "secret": "secret-token-0123456789",
        "pid": 999999998,
        "sidecar_pid": 999999999,
        "started_at": 999.0,
    }

    ts_sample = json.dumps(
        {
            "BackendState": "Running",
            "Self": {"HostName": "box", "DNSName": "box.ts.net."},
            "TailscaleIPs": ["100.64.1.2"],
        }
    )
    tel_sample = {
        "reported_cost_usd": 0.015,
        "inflight": [{"request_id": "r1", "phase": "streaming", "attempt": 0}],
    }
    db_path = tmp_path / "hub.db"

    hub_req = {
        "db_path": str(db_path),
        "session_id": "rc_hub_1",
        "since_seq": 0,
        "emit": [
            {"session_id": "rc_hub_1", "kind": "turn.completed", "payload": {"n": 1}}
        ],
        "ws_pty_texts": [
            '{"type":"resize","cols":140,"rows":45}',
            '{"type":"input","data":"ls\\n"}',
            "pwd\n",
        ],
        "ws_origin_check": {
            "origin": "http://127.0.0.1:8082",
            "host": "127.0.0.1:8082",
            "client_host": "127.0.0.1",
        },
        "telemetry": tel_sample,
        "harness": "codex",
        "driver_mode": "auto",
        "allowed_dirs_raw": str(allowed),
        "candidate_dir": str(sub),
        "tunnel_parse": {
            "tailscale_json": ts_sample,
            "binary_path": "/usr/bin/tailscale",
            "port": 18567,
            "bind_host": "127.0.0.1",
            "override_host": "",
            "serve_active": False,
            "quick_tunnel_line": "INF +https://demo-unit.trycloudflare.com",
            "raw_public_url": "box.ts.net/",
        },
        "sidecar_runtime": {
            "runtime_path": str(rt_path),
            "entries": [upsert_rc_runtime_entry_py, stale_entry],
            "prune_stale": True,
            "auth_frame": {"type": "auth", "secret": "secret-token-0123456789"},
            "expected_secret": "secret-token-0123456789",
        },
    }
    _, out = _run_cli(["remote-hub-event", "--stdin"], stdin_text=json.dumps(hub_req))
    assert out["driver_tier"] == driver_tier_for_harness("codex", driver_mode="auto")
    assert out["candidate_allowed"] is is_within_allowed_roots(sub, [allowed.resolve()])
    assert out["telemetry_digest"] == RemoteRuntimeHub._telemetry_digest(tel_sample)
    assert out["ws_origin_ok"] is True
    assert out["ws_pty_decoded"] == [
        {"kind": "resize", "cols": 140, "rows": 45},
        {
            "kind": "bytes",
            "data_b64": base64.b64encode(b"ls\n").decode("ascii"),
        },
        {
            "kind": "bytes",
            "data_b64": base64.b64encode(b"pwd\n").decode("ascii"),
        },
    ]
    assert len(out["replayed_events"]["live"]) == 1
    assert out["replayed_events"]["live"][0]["kind"] == "turn.completed"
    assert out["tunnel"]["tailscale"]["serve_url"] == _normalize_public_url(
        "box.ts.net/"
    )
    assert out["tunnel"]["quick_tunnel_url"] == "https://demo-unit.trycloudflare.com"
    assert out["tunnel"]["normalized_public_url"] == _normalize_public_url(
        "box.ts.net/"
    )
    assert out["sidecar"]["alive_session_ids"] == ["rc_alive"]
    assert out["sidecar"]["auth_ok"] is True

    # Python reads the same rc_runtime.json written by Rust
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    py_entries = read_rc_runtime(prune_stale=False)
    assert list(py_entries.keys()) == ["rc_alive"]
    upsert_rc_runtime_entry(
        {
            "session_id": "rc_alive_2",
            "harness": "terminal",
            "cwd": str(sub),
            "host": "127.0.0.1",
            "port": 49125,
            "secret": "secret-token-0123456789",
            "pid": os.getpid(),
            "sidecar_pid": os.getpid(),
            "started_at": 1001.0,
        }
    )
    assert "rc_alive_2" in read_rc_runtime(prune_stale=True)


def test_notifications_vapid_jwt_aes128gcm_and_formatting_parity(
    tmp_path: Path,
) -> None:
    vapid_path = tmp_path / "rc_vapid.json"
    ua_priv = ec.generate_private_key(ec.SECP256R1())
    ua_pub = ua_priv.public_key().public_bytes(
        encoding=serialization.Encoding.X962,
        format=serialization.PublicFormat.UncompressedPoint,
    )
    auth_secret = os.urandom(16)
    plaintext = json.dumps({"title": "Approval needed", "session_id": "rc_1"}).encode(
        "utf-8"
    )
    endpoint = "https://updates.push.services.mozilla.com/wpush/v2/abc123"
    session = {"id": "rc_1", "title": "claude — demo", "harness": "claude"}
    tel = {
        "reported_cost_usd": 0.015,
        "last_request": {"ttft_ms": 120.4, "model": "claude-sonnet"},
    }

    req = {
        "vapid_path": str(vapid_path),
        "jwt": {
            "private_pem": "",
            "endpoint": endpoint,
            "subject": "mailto:rc@localhost",
            "ttl_seconds": 43200,
        },
        "encrypt": {
            "plaintext_b64": base64.b64encode(plaintext).decode("ascii"),
            "p256dh": _b64url_encode(ua_pub),
            "auth": _b64url_encode(auth_secret),
        },
        "format": {
            "session": session,
            "kind": "turn.completed",
            "payload": {},
            "telemetry": tel,
        },
    }
    _, out = _run_cli(["remote-notify-build", "--stdin"], stdin_text=json.dumps(req))

    # Python loads exact same rc_vapid.json created by Rust
    py_keys = load_or_create_vapid_keys(vapid_path)
    assert py_keys == out["vapid_keys"]

    # Python verifies Rust's ES256 VAPID JWT signature
    hdr_b64, claims_b64, sig_b64 = out["jwt"].split(".")
    assert json.loads(_b64url_decode(hdr_b64)) == {"typ": "JWT", "alg": "ES256"}
    assert json.loads(_b64url_decode(claims_b64))["aud"] == (
        "https://updates.push.services.mozilla.com"
    )
    raw_sig = _b64url_decode(sig_b64)
    assert len(raw_sig) == 64
    r_val = int.from_bytes(raw_sig[:32], "big")
    s_val = int.from_bytes(raw_sig[32:], "big")
    pub_key = ec.EllipticCurvePublicKey.from_encoded_point(
        ec.SECP256R1(), _b64url_decode(py_keys["public_key_b64url"])
    )
    pub_key.verify(
        encode_dss_signature(r_val, s_val),
        f"{hdr_b64}.{claims_b64}".encode("ascii"),
        ec.ECDSA(hashes.SHA256()),
    )

    # Python also builds a JWT with Rust's key without error
    assert build_vapid_jwt(private_pem=py_keys["ec_private_pem"], endpoint=endpoint)

    # Python decrypts Rust's RFC 8291 aes128gcm ciphertext
    frame = base64.b64decode(out["encrypted_b64"])
    salt = frame[:16]
    rs, key_id_len = struct.unpack("!IB", frame[16:21])
    assert rs == 4096
    assert key_id_len == 65
    as_pub_bytes = frame[21 : 21 + key_id_len]
    encrypted = frame[21 + key_id_len :]
    as_pub_key = ec.EllipticCurvePublicKey.from_encoded_point(
        ec.SECP256R1(), as_pub_bytes
    )
    shared = ua_priv.exchange(ec.ECDH(), as_pub_key)
    ikm = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=auth_secret,
        info=b"WebPush: info\x00" + ua_pub + as_pub_bytes,
    ).derive(shared)
    cek = HKDF(
        algorithm=hashes.SHA256(),
        length=16,
        salt=salt,
        info=b"Content-Encoding: aes128gcm\x00",
    ).derive(ikm)
    nonce = HKDF(
        algorithm=hashes.SHA256(),
        length=12,
        salt=salt,
        info=b"Content-Encoding: nonce\x00",
    ).derive(ikm)
    decrypted = AESGCM(cek).decrypt(nonce, encrypted, None)
    assert decrypted.endswith(b"\x02")
    assert decrypted[:-1] == plaintext

    # Alert formatting parity
    py_fmt = _format_notification_content(session, "turn.completed", {}, telemetry=tel)
    assert py_fmt is not None
    assert (
        out["formatted"]["title"],
        out["formatted"]["body"],
        out["formatted"]["urgency"],
    ) == py_fmt
    assert out["messenger_text"] == f"[MCC RC] {py_fmt[0]}\n{py_fmt[1]}"
