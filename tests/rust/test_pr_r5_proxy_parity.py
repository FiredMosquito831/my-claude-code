"""PR R5 end-to-end Rust mcc-proxy gateway, failover, corrupt-gzip, WebSocket, and dual-mode parity tests."""

import base64
import hashlib
import http.server
import json
import os
import socket
import socketserver
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from my_claude_code.config.settings import Settings
from my_claude_code.core.anthropic import Message, get_token_count
from my_claude_code.core.request_log import RequestLogStore
from my_claude_code.runtime.rust_snapshot import build_runtime_snapshot

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_mcc_proxy_bin() -> Path:
    configured = os.environ.get("MCC_RUST_PROXY_BIN", "").strip()
    if configured and Path(configured).is_file():
        return Path(configured)
    exe_name = "mcc-proxy.exe" if sys.platform == "win32" else "mcc-proxy"
    for profile in ("release", "debug"):
        candidate = _REPO_ROOT / "rust" / "target" / profile / exe_name
        if candidate.is_file():
            return candidate
    pytest.skip(f"{exe_name} is not built (set MCC_RUST_PROXY_BIN or build rust/)")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_request(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=body, method=method)
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.getcode()), resp_headers, resp.read()
    except urllib.error.HTTPError as exc:
        resp_headers = {k.lower(): v for k, v in exc.headers.items()}
        return int(exc.code), resp_headers, exc.read()


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


class _MockUpstreamState:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.corrupt_gzip_mode = False
        self.zstd_payloads_seen: list[int] = []


def _start_mock_openai_upstream(
    state: _MockUpstreamState,
) -> tuple[_ThreadedHTTPServer, int]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw_body = self.rfile.read(length) if length > 0 else b""
            auth = self.headers.get("Authorization", "")
            content_enc = self.headers.get("Content-Encoding", "")
            if content_enc.lower() == "zstd":
                state.zstd_payloads_seen.append(len(raw_body))

            parsed = {}
            if not content_enc:
                parsed = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            state.calls.append(
                {
                    "path": self.path,
                    "auth": auth,
                    "content_encoding": content_enc,
                    "body": parsed,
                }
            )

            if state.corrupt_gzip_mode:
                err_bytes = json.dumps(
                    {
                        "error": {
                            "message": "corrupt gzip invalid param",
                            "type": "invalid_request_error",
                        }
                    }
                ).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Encoding", "gzip")
                self.send_header("CF-Ray", "999test-OTP")
                self.send_header("Retry-After", "5")
                self.send_header("Content-Length", str(len(err_bytes)))
                self.end_headers()
                self.wfile.write(err_bytes)
                return

            if "sk-bad-429" in auth:
                err_bytes = json.dumps(
                    {
                        "error": {
                            "message": "Rate limit reached",
                            "type": "rate_limit_error",
                        }
                    }
                ).encode("utf-8")
                self.send_response(429)
                self.send_header("Content-Type", "application/json")
                self.send_header("Retry-After", "30")
                self.send_header("Content-Length", str(len(err_bytes)))
                self.end_headers()
                self.wfile.write(err_bytes)
                return

            if parsed.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                chunks = [
                    {
                        "id": "chatcmpl-stream-1",
                        "object": "chat.completion.chunk",
                        "model": parsed.get("model", "gpt-5"),
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": "Hello "},
                                "finish_reason": None,
                            }
                        ],
                    },
                    {
                        "id": "chatcmpl-stream-1",
                        "object": "chat.completion.chunk",
                        "model": parsed.get("model", "gpt-5"),
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": "from Rust!"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 12,
                            "completion_tokens": 5,
                            "total_tokens": 17,
                        },
                    },
                ]
                for chunk in chunks:
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            resp_bytes = json.dumps(
                {
                    "id": "chatcmpl-sync-1",
                    "object": "chat.completion",
                    "model": parsed.get("model", "gpt-5"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "Pong from mock OpenAI",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 4,
                        "total_tokens": 14,
                    },
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_bytes)))
            self.end_headers()
            self.wfile.write(resp_bytes)

    server = _ThreadedHTTPServer(("127.0.0.1", 0), Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


def _start_mock_python_backend() -> tuple[_ThreadedHTTPServer, int]:
    ws_guid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

    class BackendHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def do_GET(self) -> None:
            if self.path == "/health":
                body = b'{"status":"healthy"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if (
                self.path.startswith("/rc/ws")
                and (self.headers.get("Upgrade") or "").lower() == "websocket"
            ):
                key = self.headers.get("Sec-WebSocket-Key", "")
                accept = base64.b64encode(
                    hashlib.sha1((key + ws_guid).encode("ascii")).digest()
                ).decode("ascii")
                self.send_response(101, "Switching Protocols")
                self.send_header("Upgrade", "websocket")
                self.send_header("Connection", "Upgrade")
                self.send_header("Sec-WebSocket-Accept", accept)
                self.end_headers()
                # Read one masked text frame and echo it back unmasked
                hdr = self.rfile.read(2)
                if len(hdr) == 2:
                    masked = (hdr[1] & 0x80) != 0
                    length = hdr[1] & 0x7F
                    mask_key = self.rfile.read(4) if masked else b""
                    payload = bytearray(self.rfile.read(length))
                    if masked:
                        for idx in range(len(payload)):
                            payload[idx] ^= mask_key[idx % 4]
                    reply_frame = bytes([0x81, len(payload)]) + bytes(payload)
                    self.wfile.write(reply_frame)
                    self.wfile.flush()
                return

            if self.path == "/admin/api/version":
                body = json.dumps({"version": "test-backend", "loopback": True}).encode(
                    "utf-8"
                )
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            body = b'{"detail":"not found"}'
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = _ThreadedHTTPServer(("127.0.0.1", 0), BackendHandler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


def _start_mcc_proxy(
    bin_path: Path,
    *,
    port: int,
    snapshot_path: Path,
    backend_url: str | None = None,
    static_dir: Path | None = None,
    db_path: Path | None = None,
) -> subprocess.Popen[bytes]:
    cmd = [
        str(bin_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--snapshot",
        str(snapshot_path),
    ]
    if backend_url:
        cmd.extend(["--backend-url", backend_url])
    if static_dir:
        cmd.extend(["--static-dir", str(static_dir)])
    if db_path:
        cmd.extend(["--db-path", str(db_path)])

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            stderr = (
                proc.stderr.read().decode("utf-8", errors="replace")
                if proc.stderr
                else ""
            )
            raise RuntimeError(f"mcc-proxy exited early ({proc.returncode}): {stderr}")
        try:
            status, _, _ = _http_request(f"http://127.0.0.1:{port}/health", timeout=0.5)
            if status == 200:
                return proc
        except OSError:
            pass
        time.sleep(0.05)
    proc.terminate()
    raise TimeoutError("mcc-proxy did not become healthy in time")


def _write_test_snapshot(
    snapshot_path: Path,
    *,
    config_dir: Path,
    port: int,
    upstream_port: int,
    auth_token: str = "proxy-secret-xyz",
    generation_id: int = 1,
    default_model: str = "custom_mock/gpt-5",
) -> dict[str, Any]:
    settings = Settings(
        host="127.0.0.1",
        port=port,
        model="nvidia_nim/meta/llama-3.3-70b-instruct",
    ).model_copy(update={"anthropic_auth_token": auth_token})
    snap = build_runtime_snapshot(
        settings,
        generation_id=generation_id,
        trigger="r5_test",
        config_dir=config_dir,
    )
    snap["routes"]["default_model"] = default_model
    snap["routes"]["rails"] = {"default": [default_model]}
    snap["providers"].append(
        {
            "provider_id": "custom_mock",
            "display_name": "Mock OpenAI",
            "provider_type": "custom_openai",
            "custom": True,
            "base_url": f"http://127.0.0.1:{upstream_port}/v1",
            "enabled": True,
            "connected": True,
            "models": ["gpt-5"],
            "headers": {},
            "effective_surfaces": ["chat"],
            "proxy_chain": [],
            "credentials": [
                {
                    "slot_index": 0,
                    "kind": "api_key",
                    "label": "sk-bad-...429",
                    "source": "test",
                    "enabled": True,
                    "account_id": None,
                    "expires_at_unix_s": None,
                    "secret": "sk-bad-429-key",
                    "refresh_token": None,
                    "metadata": {},
                },
                {
                    "slot_index": 1,
                    "kind": "api_key",
                    "label": "sk-good-...ok",
                    "source": "test",
                    "enabled": True,
                    "account_id": None,
                    "expires_at_unix_s": None,
                    "secret": "sk-good-ok-key",
                    "refresh_token": None,
                    "metadata": {},
                },
            ],
        }
    )
    snapshot_path.write_text(json.dumps(snap), encoding="utf-8")
    return snap


def test_mcc_proxy_end_to_end_gateway_failover_corrupt_gzip_ws_and_reload(
    tmp_path: Path,
) -> None:
    proxy_bin = _resolve_mcc_proxy_bin()
    upstream_state = _MockUpstreamState()
    upstream_srv, upstream_port = _start_mock_openai_upstream(upstream_state)
    backend_srv, backend_port = _start_mock_python_backend()

    config_dir = tmp_path / "mcc-cfg"
    config_dir.mkdir()
    static_dir = tmp_path / "admin_static"
    static_dir.mkdir()
    (static_dir / "index.html").write_text(
        "<html><body>MCC Admin</body></html>", encoding="utf-8"
    )
    (static_dir / "admin.css").write_text("body { color: #fff; }", encoding="utf-8")

    proxy_port = _free_port()
    snapshot_path = config_dir / "runtime_snapshot.json"
    db_path = config_dir / "requests.db"
    auth_token = "proxy-secret-xyz"
    _write_test_snapshot(
        snapshot_path,
        config_dir=config_dir,
        port=proxy_port,
        upstream_port=upstream_port,
        auth_token=auth_token,
    )

    proc = _start_mcc_proxy(
        proxy_bin,
        port=proxy_port,
        snapshot_path=snapshot_path,
        backend_url=f"http://127.0.0.1:{backend_port}",
        static_dir=static_dir,
        db_path=db_path,
    )
    base = f"http://127.0.0.1:{proxy_port}"
    try:
        # 1. /health + OPTIONS /health
        st, hdrs, body = _http_request(f"{base}/health")
        assert st == 200
        assert json.loads(body) == {"status": "healthy"}
        assert hdrs["x-mcc-rust-data-plane"] == "1"
        assert int(hdrs["x-mcc-pid"]) == proc.pid

        st_opt, hdrs_opt, _ = _http_request(f"{base}/health", method="OPTIONS")
        assert st_opt == 204
        assert hdrs_opt["allow"] == "GET, HEAD, OPTIONS"

        # 2. Inbound auth parity across all 4 token placements
        st_401, _, body_401 = _http_request(f"{base}/v1/models")
        assert st_401 == 401
        assert json.loads(body_401) == {"detail": "Missing proxy authentication token"}

        st_bad, _, body_bad = _http_request(
            f"{base}/v1/models", headers={"Authorization": "Bearer wrong-tok"}
        )
        assert st_bad == 401
        assert json.loads(body_bad) == {"detail": "Invalid proxy authentication token"}

        for hdrs_ok, suffix in [
            ({"Authorization": f"Bearer {auth_token}"}, ""),
            ({"x-api-key": auth_token}, ""),
            ({"x-goog-api-key": auth_token}, ""),
            ({}, f"?key={auth_token}"),
        ]:
            st_ok, _, _ = _http_request(f"{base}/v1/models{suffix}", headers=hdrs_ok)
            assert st_ok == 200

        # 3. /v1/messages/count_tokens exact parity
        tok_payload = {
            "model": "claude-sonnet-4-20250514",
            "system": "Be concise.",
            "messages": [{"role": "user", "content": "Hello Rust proxy gateway"}],
        }
        st_tok, _, body_tok = _http_request(
            f"{base}/v1/messages/count_tokens",
            method="POST",
            headers={"x-api-key": auth_token, "Content-Type": "application/json"},
            body=json.dumps(tok_payload).encode("utf-8"),
        )
        assert st_tok == 200
        expected_tokens = get_token_count(
            [Message(role="user", content="Hello Rust proxy gateway")],
            tok_payload["system"],
            None,
        )
        assert json.loads(body_tok)["input_tokens"] == expected_tokens

        # 4. /v1/messages non-streaming with IV.8 429 failover (key 0 -> key 1)
        msg_payload = {
            "model": "custom_mock/gpt-5",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "ping"}],
        }
        st_msg, hdrs_msg, body_msg = _http_request(
            f"{base}/v1/messages",
            method="POST",
            headers={
                "Authorization": f"Bearer {auth_token}",
                "Content-Type": "application/json",
            },
            body=json.dumps(msg_payload).encode("utf-8"),
        )
        assert st_msg == 200
        assert hdrs_msg["x-mcc-rust-gateway"] == "1"
        msg_json = json.loads(body_msg)
        assert msg_json["content"][0]["text"] == "Pong from mock OpenAI"
        assert len(upstream_state.calls) == 2
        assert "sk-bad-429" in upstream_state.calls[0]["auth"]
        assert "sk-good-ok" in upstream_state.calls[1]["auth"]

        # 5. /v1/messages streaming SSE
        stream_payload = dict(msg_payload, stream=True)
        st_sse, hdrs_sse, body_sse = _http_request(
            f"{base}/v1/messages",
            method="POST",
            headers={
                "Authorization": f"Bearer {auth_token}",
                "Content-Type": "application/json",
            },
            body=json.dumps(stream_payload).encode("utf-8"),
        )
        assert st_sse == 200
        assert "text/event-stream" in hdrs_sse["content-type"]
        sse_text = body_sse.decode("utf-8")
        assert "event: message_start" in sse_text
        assert "event: message_stop" in sse_text
        text_parts: list[str] = []
        for line in sse_text.splitlines():
            if not line.startswith("data: "):
                continue
            ev_payload = json.loads(line[len("data: ") :])
            if ev_payload.get("type") == "content_block_delta":
                delta = ev_payload.get("delta", {})
                if delta.get("type") == "text_delta":
                    text_parts.append(str(delta.get("text", "")))
        assert "".join(text_parts) == "Hello from Rust!"

        # 6. Corrupt-gzip >=400 preserves HTTP 400 + headers
        upstream_state.corrupt_gzip_mode = True
        st_cg, hdrs_cg, body_cg = _http_request(
            f"{base}/v1/messages",
            method="POST",
            headers={
                "Authorization": f"Bearer {auth_token}",
                "Content-Type": "application/json",
            },
            body=json.dumps(msg_payload).encode("utf-8"),
        )
        upstream_state.corrupt_gzip_mode = False
        assert st_cg == 400
        assert hdrs_cg["cf-ray"] == "999test-OTP"
        assert hdrs_cg["retry-after"] == "5"
        assert "content-encoding" not in hdrs_cg
        assert b"undecodable body" in body_cg

        # 7. Admin static + traversal rejection + reverse proxy /admin/api/version + WebSocket /rc/ws
        st_adm, hdrs_adm, body_adm = _http_request(f"{base}/admin")
        assert st_adm == 200
        assert hdrs_adm["cache-control"] == "no-store"
        assert b"MCC Admin" in body_adm

        st_css, _, body_css = _http_request(f"{base}/admin/assets/admin.css")
        assert st_css == 200
        assert b"color: #fff" in body_css

        st_trav, _, _ = _http_request(f"{base}/admin/assets/..%2fsecret")
        assert st_trav == 404

        st_api, _, body_api = _http_request(f"{base}/admin/api/version")
        assert st_api == 200
        assert json.loads(body_api)["version"] == "test-backend"

        # WebSocket 101 upgrade tunnel test over raw TCP socket
        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        with socket.create_connection(
            ("127.0.0.1", proxy_port), timeout=5.0
        ) as ws_sock:
            req_bytes = (
                f"GET /rc/ws HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{proxy_port}\r\n"
                f"Upgrade: websocket\r\n"
                f"Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {ws_key}\r\n"
                f"Sec-WebSocket-Version: 13\r\n\r\n"
            ).encode("ascii")
            ws_sock.sendall(req_bytes)
            handshake = b""
            while b"\r\n\r\n" not in handshake:
                chunk = ws_sock.recv(1024)
                assert chunk
                handshake += chunk
            assert b"101 Switching Protocols" in handshake
            # Send masked WebSocket text frame "hello-ws"
            payload = b"hello-ws"
            mask = b"\x11\x22\x33\x44"
            masked_payload = bytes(
                payload[i] ^ mask[i % 4] for i in range(len(payload))
            )
            frame = bytes([0x81, 0x80 | len(payload)]) + mask + masked_payload
            ws_sock.sendall(frame)
            resp_frame = ws_sock.recv(64)
            assert resp_frame[0] == 0x81
            rlen = resp_frame[1] & 0x7F
            assert resp_frame[2 : 2 + rlen] == payload

        # 8. RuntimeSnapshot hot reload on disk + /_internal/snapshot
        updated = _write_test_snapshot(
            snapshot_path,
            config_dir=config_dir,
            port=proxy_port,
            upstream_port=upstream_port,
            auth_token="reloaded-token-999",
            generation_id=2,
            default_model="custom_mock/gpt-5",
        )
        deadline = time.monotonic() + 3.0
        reloaded = False
        while time.monotonic() < deadline:
            st_new, _, _ = _http_request(
                f"{base}/v1/models",
                headers={"Authorization": "Bearer reloaded-token-999"},
            )
            if st_new == 200:
                reloaded = True
                break
            time.sleep(0.1)
        assert reloaded

        updated["generation_id"] = 3
        updated["routes"]["default_model"] = "custom_mock/gpt-5-turbo"
        st_push, _, body_push = _http_request(
            f"{base}/_internal/snapshot",
            method="POST",
            headers={"Content-Type": "application/json"},
            body=json.dumps(updated).encode("utf-8"),
        )
        assert st_push == 200
        assert json.loads(body_push)["generation_id"] == 3

        # Wait for TelemetryRecorder SQLite commit BEFORE TerminateProcess on Windows
        deadline = time.monotonic() + 3.0
        committed_rows: list[dict] = []
        committed_total = 0
        while time.monotonic() < deadline:
            if db_path.exists():
                store = RequestLogStore(db_path)
                try:
                    rows, total = store.list_requests(limit=20)
                    statuses = {row["status"] for row in rows}
                    if total >= 2 and "success" in statuses and "error" in statuses:
                        committed_rows = rows
                        committed_total = total
                        break
                finally:
                    store.close()
            time.sleep(0.05)
        assert committed_total >= 2
        assert len(committed_rows) >= 2
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        upstream_srv.shutdown()
        backend_srv.shutdown()

    # Verify telemetry written by mcc-proxy is readable by Python RequestLogStore
    store = RequestLogStore(db_path)
    try:
        rows, total = store.list_requests(limit=20)
        assert total >= 2
        assert len(rows) >= 2
        statuses = {row["status"] for row in rows}
        assert "success" in statuses
        assert "error" in statuses
    finally:
        store.close()


def test_dual_mode_python_vs_rust_data_plane_differential(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify differential parity between Python FastAPI (MCC_RUST_DATA_PLANE=0) and Rust mcc-proxy (1)."""
    import asyncio

    from fastapi.testclient import TestClient

    from tests.api.support import create_test_app, runtime_for_app

    proxy_bin = _resolve_mcc_proxy_bin()
    config_dir = tmp_path / "diff-cfg"
    config_dir.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("MCC_CONFIG_DIR", str(config_dir))
    monkeypatch.delenv("MCC_ENV_FILE", raising=False)
    monkeypatch.delenv("FCC_ENV_FILE", raising=False)
    proxy_port = _free_port()
    snapshot_path = config_dir / "runtime_snapshot.json"
    token = "diff-secret-token"

    settings = Settings(
        host="127.0.0.1",
        port=proxy_port,
        model="nvidia_nim/meta/llama-3.3-70b-instruct",
    ).model_copy(update={"anthropic_auth_token": token})
    snap = build_runtime_snapshot(
        settings,
        generation_id=1,
        trigger="diff_test",
        config_dir=config_dir,
    )
    snapshot_path.write_text(json.dumps(snap), encoding="utf-8")

    # Python FastAPI app (MCC_RUST_DATA_PLANE=0)
    py_app = create_test_app(settings)

    # Rust mcc-proxy (MCC_RUST_DATA_PLANE=1)
    proc = _start_mcc_proxy(proxy_bin, port=proxy_port, snapshot_path=snapshot_path)
    base = f"http://127.0.0.1:{proxy_port}"
    try:
        with TestClient(py_app) as py_client:
            # 1. /health parity
            py_h = py_client.get("/health")
            ru_st, _, ru_body = _http_request(f"{base}/health")
            assert py_h.status_code == ru_st == 200
            assert py_h.json() == json.loads(ru_body) == {"status": "healthy"}

            # 2. OPTIONS /health parity
            py_opt = py_client.options("/health")
            ru_opt_st, ru_opt_hdrs, _ = _http_request(
                f"{base}/health", method="OPTIONS"
            )
            assert py_opt.status_code == ru_opt_st == 204
            assert (
                py_opt.headers["allow"] == ru_opt_hdrs["allow"] == "GET, HEAD, OPTIONS"
            )

            # 3. 401 auth envelope parity
            py_401 = py_client.get("/v1/models")
            ru_401_st, _, ru_401_body = _http_request(f"{base}/v1/models")
            assert py_401.status_code == ru_401_st == 401
            assert py_401.json() == json.loads(ru_401_body)

            # 4. /v1/messages/count_tokens parity
            tok_req = {
                "model": "claude-sonnet-4-20250514",
                "messages": [{"role": "user", "content": "Differential token check"}],
            }
            py_tok = py_client.post(
                "/v1/messages/count_tokens",
                headers={"Authorization": f"Bearer {token}"},
                json=tok_req,
            )
            ru_tok_st, _, ru_tok_body = _http_request(
                f"{base}/v1/messages/count_tokens",
                method="POST",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
                body=json.dumps(tok_req).encode(),
            )
            assert py_tok.status_code == ru_tok_st == 200
            assert py_tok.json() == json.loads(ru_tok_body)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        asyncio.run(runtime_for_app(py_app).close())


def test_mcc_proxy_optimizations_metadata_recovery_learned_facts_and_inflight(
    tmp_path: Path,
) -> None:
    proxy_bin = _resolve_mcc_proxy_bin()
    recorded_bodies: list[dict[str, Any]] = []

    class _RecoveryHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            recorded_bodies.append(payload)
            max_toks = int(
                payload.get("max_tokens") or payload.get("max_completion_tokens") or 0
            )
            if max_toks > 256:
                body = json.dumps(
                    {
                        "error": {
                            "message": "max_tokens must be <= 256",
                            "type": "invalid_request_error",
                        }
                    }
                ).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            ok = json.dumps(
                {
                    "id": "chatcmpl-rec-1",
                    "object": "chat.completion",
                    "model": payload.get("model", "gpt-5"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Recovered OK"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 3},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(ok)))
            self.end_headers()
            self.wfile.write(ok)

    upstream_port = _free_port()
    upstream_srv = http.server.ThreadingHTTPServer(
        ("127.0.0.1", upstream_port), _RecoveryHandler
    )
    threading.Thread(target=upstream_srv.serve_forever, daemon=True).start()

    config_dir = tmp_path / "mcc-r12-cfg"
    config_dir.mkdir()
    snapshot_path = config_dir / "runtime_snapshot.json"
    db_path = config_dir / "requests.db"
    auth_token = "r12-proxy-secret"
    snap = _write_test_snapshot(
        snapshot_path,
        config_dir=config_dir,
        port=0,
        upstream_port=upstream_port,
        auth_token=auth_token,
    )
    proxy_port = _free_port()
    snap["port"] = proxy_port
    snap["server"]["port"] = proxy_port
    snap["settings"]["enable_tool_result_trimming"] = True
    snap["settings"]["tool_result_trim_read"] = "on"
    snap["settings"]["tool_result_trim_threshold_chars"] = 120
    snap["settings"]["tool_result_trim_keep_head_chars"] = 20
    snap["settings"]["tool_result_trim_keep_tail_chars"] = 20
    snap["settings"]["tool_result_trim_protect_recent_results"] = 0
    snap["models_metadata"] = {
        "anthropic/custom_mock/gpt-5": {
            "kind": "chat",
            "display_name": "GPT-5",
            "context_length": 128000,
            "max_output_tokens": 16384,
            "supports_vision": True,
            "supports_tool_calls": True,
            "reasoning": {"can_reason": True, "supported_efforts": ["low", "high"]},
            "input_price": 1.0,
            "output_price": 2.0,
            "supported_parameters": ["max_tokens", "temperature"],
            "default_parameters": [],
            "declared_surfaces": [],
        },
        "custom_mock/gpt-5": {
            "kind": "chat",
            "display_name": "GPT-5",
            "context_length": 128000,
            "max_output_tokens": 16384,
            "supports_vision": True,
            "supports_tool_calls": True,
            "reasoning": {"can_reason": True, "supported_efforts": ["low", "high"]},
            "input_price": 1.0,
            "output_price": 2.0,
            "supported_parameters": ["max_tokens", "temperature"],
            "default_parameters": [],
            "declared_surfaces": [],
        },
    }
    snapshot_path.write_text(json.dumps(snap), encoding="utf-8")

    proc = _start_mcc_proxy(
        proxy_bin,
        port=proxy_port,
        snapshot_path=snapshot_path,
        db_path=db_path,
    )
    base = f"http://127.0.0.1:{proxy_port}"
    import sqlite3

    from my_claude_code.application.cost import ALL_COST_SOURCES, SOURCE_MODELS_DEV

    cost_rows: list[tuple[Any, Any]] = []
    try:
        # 1. /v1/models returns populated metadata
        st_m, _, body_m = _http_request(
            f"{base}/v1/models",
            headers={"Authorization": f"Bearer {auth_token}"},
        )
        assert st_m == 200
        models_payload = json.loads(body_m)
        gpt5_entry = next(
            d
            for d in models_payload["data"]
            if d["id"] == "anthropic/custom_mock/gpt-5"
        )
        assert gpt5_entry["metadata"]["context_length"] == 128000
        assert gpt5_entry["metadata"]["max_output_tokens"] == 16384

        # 2. Early probe + title skip execute locally without calling upstream
        st_probe, _, body_probe = _http_request(
            f"{base}/v1/messages",
            method="POST",
            headers={"x-api-key": auth_token, "Content-Type": "application/json"},
            body=json.dumps(
                {
                    "model": "claude-sonnet-4-20250514",
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": "Say OK"}],
                }
            ).encode(),
        )
        assert st_probe == 200
        assert json.loads(body_probe)["content"][0]["text"] == "OK"
        assert len(recorded_bodies) == 0

        # 3. Tool-result trimming + 400 recovery clamps max_tokens and writes learned_facts.json
        long_read = "\n".join(f"{i:04d}\t" + ("x" * 30) for i in range(1, 25))
        st_rec, _, body_rec = _http_request(
            f"{base}/v1/messages",
            method="POST",
            headers={"x-api-key": auth_token, "Content-Type": "application/json"},
            body=json.dumps(
                {
                    "model": "custom_mock/gpt-5",
                    "max_tokens": 1024,
                    "messages": [
                        {
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "tool_use",
                                    "id": "tu_read_1",
                                    "name": "Read",
                                    "input": {"file_path": "a.txt"},
                                }
                            ],
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": "tu_read_1",
                                    "content": long_read,
                                },
                                {"type": "text", "text": "summarize"},
                            ],
                        },
                    ],
                }
            ).encode(),
        )
        assert st_rec == 200
        assert json.loads(body_rec)["content"][0]["text"] == "Recovered OK"
        assert len(recorded_bodies) == 2
        assert recorded_bodies[1]["max_tokens"] == 256
        wire_str = json.dumps(recorded_bodies[1])
        assert "TRIMMED THIS TOOL RESULT" in wire_str

        facts_file = config_dir / "learned_facts.json"
        assert facts_file.is_file()
        facts_doc = json.loads(facts_file.read_text(encoding="utf-8"))
        assert facts_doc["version"] == 2
        cap_facts = [
            f
            for f in facts_doc["facts"]
            if f["fact_kind"] == "output_cap" and f["value"] == 256
        ]
        assert len(cap_facts) == 1
        assert "learned_at" in cap_facts[0]
        assert cap_facts[0]["hits"] == 1

        from my_claude_code.providers.recovery.store import LearnedFactStore

        py_facts = LearnedFactStore(flush_debounce_seconds=0.0)
        py_facts.enable_persistence(facts_file)
        assert py_facts.memory_for("custom_mock").cap_for("gpt-5") == 256

        # 4. /admin/api/requests/in-flight responds cleanly
        st_inf, _, body_inf = _http_request(f"{base}/admin/api/requests/in-flight")
        assert st_inf == 200
        inf_json = json.loads(body_inf)
        assert inf_json["enabled"] is True
        assert inf_json["total"] == 0

        # Wait for the background SQLite writer thread to flush before terminating mcc-proxy
        # (Windows Popen.terminate is a hard kill and does not run graceful shutdown).
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if db_path.is_file():
                with sqlite3.connect(db_path) as conn:
                    cost_rows = conn.execute(
                        "SELECT cost_usd, cost_source FROM requests WHERE status = 'success' AND provider = 'custom_mock'"
                    ).fetchall()
                if cost_rows:
                    break
            time.sleep(0.05)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        upstream_srv.shutdown()

    # Verify cost_usd & cost_source persisted in requests.db + request_stats_detail rollup
    assert len(cost_rows) == 1
    cost_usd, cost_source = cost_rows[0]
    assert cost_source == SOURCE_MODELS_DEV
    assert cost_source in ALL_COST_SOURCES
    # 12 input @ $1/M + 3 output @ $2/M = 0.000018 USD
    assert cost_usd == pytest.approx((12 * 1.0 + 3 * 2.0) / 1_000_000.0)
    with sqlite3.connect(db_path) as conn:
        detail_rows = conn.execute(
            "SELECT kind, a, b, count, requests FROM request_stats_detail WHERE provider = 'custom_mock'"
        ).fetchall()
    assert detail_rows, "expected request_stats_detail rows for recovered attempt"
    assert any(row[0] == "fallback" and row[3] >= 1 for row in detail_rows)
