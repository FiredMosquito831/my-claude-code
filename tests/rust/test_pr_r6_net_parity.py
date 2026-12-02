"""Cross-language parity tests for PR R6 (`mcc-net` & `mcc-cli net-*` commands)."""

import asyncio
import contextlib
import datetime
import ipaddress
import json
import os
import socket
import ssl
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from my_claude_code.application.proxy_check import (
    CHECK_DEPTH_REQUEST,
    TLS_INTERCEPTED,
    TLS_STRICT,
    TLS_UNKNOWN,
    check_proxy,
)
from my_claude_code.application.proxy_ingest import candidate_id
from my_claude_code.application.tor_control import (
    NewnymGuard,
    read_tor_status,
    send_newnym,
)
from my_claude_code.config.credentials import mask_proxy_label
from my_claude_code.config.proxy_feeds import ProxyFeed
from my_claude_code.config.wireguard_profiles import (
    ProfileError,
    RunnerTunnel,
    parse_wireguard_file,
    render_wireproxy_config,
)
from my_claude_code.runtime.proxy_runner_process import creation_token
from tests.support.fake_tor_control import FakeTorControl, run_fake_tor

_REPO_ROOT = Path(__file__).resolve().parents[2]
_WIREGUARD_FIXTURES = _REPO_ROOT / "tests" / "fixtures" / "wireguard"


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
    env: dict[str, str] | None = None,
    check: bool = True,
) -> tuple[int, dict[str, Any]]:
    cli = _resolve_mcc_cli_bin()
    proc = subprocess.run(
        [str(cli), *args],
        input=stdin_text,
        text=True,
        encoding="utf-8",
        capture_output=True,
        env=env,
        timeout=30,
        check=False,
    )
    if check and proc.returncode != 0:
        raise AssertionError(
            f"mcc-cli {' '.join(args)} exited {proc.returncode}:\n"
            f"stdout={proc.stdout}\nstderr={proc.stderr}"
        )
    return proc.returncode, json.loads(proc.stdout)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


# ---------------------------------------------------------------------------
# 1. proxy_fetch / proxy_feeds parity
# ---------------------------------------------------------------------------


@pytest.mark.local_serial
def test_proxy_fetch_and_feeds_url_parsing_parity() -> None:
    lines_text = (
        "# header comment\n"
        "10.0.0.1:8080\n"
        "alice:s3cr3t@10.0.0.2:3128\n"
        "socks5://10.0.0.3:1080\n"
        "socks5h://10.0.0.3:1080\n"
        "https://10.0.0.4:8443\n"
        "socks4://10.0.0.5:1080\n"
        "http://[::1]:8080\n"
    )
    _, rs_lines = _run_cli(
        ["net-parse-proxies", "--stdin", "--default-scheme", "http"],
        stdin_text=lines_text,
    )
    cands = rs_lines["candidates"]
    assert rs_lines["count"] == len(cands) == 5
    assert [c["url"] for c in cands] == [
        "http://10.0.0.1:8080",
        "http://alice:s3cr3t@10.0.0.2:3128",
        "socks5h://10.0.0.3:1080",
        "https://10.0.0.4:8443",
        "http://[::1]:8080",
    ]
    for c in cands:
        assert c["label"] == mask_proxy_label(c["url"])
        assert c["id"] == candidate_id(c["address"])

    # JSON feed parity against Python ProxyFeed parsers
    feeds: list[tuple[str, str]] = [
        (
            "proxyscrape",
            json.dumps(
                {
                    "proxies": [
                        {
                            "alive": True,
                            "anonymity": "elite",
                            "ip": "45.86.229.39",
                            "port": 11000,
                            "protocol": "socks5",
                            "ssl": True,
                            "timeout": 261.4,
                            "uptime": 13.79,
                            "ip_data": {
                                "countryCode": "ES",
                                "as": "AS62005 BlueVPS OU",
                            },
                        },
                        {
                            "alive": True,
                            "ip": "198.51.100.2",
                            "port": 8080,
                            "protocol": "https",
                            "ssl": True,
                        },
                        {
                            "alive": True,
                            "ip": "202.179.76.105",
                            "port": 51951,
                            "protocol": "socks4",
                        },
                        {
                            "alive": False,
                            "ip": "1.2.3.4",
                            "port": 8080,
                            "protocol": "http",
                        },
                    ]
                }
            ),
        ),
        (
            "hproxy",
            json.dumps(
                [
                    {
                        "ip": "135.125.232.151",
                        "port": 1080,
                        "protocols": ["http", "socks5"],
                        "anonymity": "elite",
                        "country": "fr",
                        "latency_ms": 34,
                        "uptime_pct": 99.2,
                        "alive": True,
                    }
                ]
            ),
        ),
        (
            "databay",
            json.dumps(
                {
                    "data": [
                        {
                            "ip": "146.19.49.195",
                            "port": 1080,
                            "iso": "us",
                            "protocol": "Socks5",
                            "ssl": True,
                            "anonymity": "elite",
                            "latency": 1605,
                            "uptime": 88.6,
                            "lastChecked": "2026-09-15T19:26:44Z",
                        }
                    ]
                }
            ),
        ),
        (
            "proxifly",
            json.dumps(
                [
                    {
                        "protocol": "socks5",
                        "ip": "208.102.51.6",
                        "port": 58208,
                        "https": False,
                        "anonymity": "transparent",
                        "geolocation": {"country": "US"},
                    }
                ]
            ),
        ),
        (
            "monosans",
            json.dumps(
                [
                    {
                        "protocol": "http",
                        "host": "5.129.254.51",
                        "port": 8888,
                        "timeout": 0.17,
                        "asn": {"autonomous_system_organization": "Jsc timeweb"},
                        "geolocation": {"country": {"names": {"en": "Russia"}}},
                    }
                ]
            ),
        ),
        (
            "geonode",
            json.dumps(
                {
                    "data": [
                        {
                            "ip": "112.5.173.148",
                            "anonymityLevel": "elite",
                            "asn": "AS9808",
                            "country": "cn",
                            "latency": 278.4,
                            "port": "63180",
                            "protocols": ["socks5"],
                            "upTime": 94.5,
                        }
                    ]
                }
            ),
        ),
    ]

    for fmt, body in feeds:
        py_feed = ProxyFeed(
            id=f"fd_{fmt}",
            name=fmt,
            url=f"https://example.invalid/{fmt}.json",
            parser=fmt,
            homepage="",
        )
        py_endpoints = py_feed.parse(body)
        _, rs_explicit = _run_cli(
            ["net-parse-proxies", "--stdin", "--format", fmt],
            stdin_text=body,
        )
        _, rs_auto = _run_cli(
            ["net-parse-proxies", "--stdin", "--format", "auto"],
            stdin_text=body,
        )
        assert rs_explicit == rs_auto
        assert rs_explicit["count"] == len(py_endpoints)
        for py_ep, rs_cand in zip(py_endpoints, rs_explicit["candidates"], strict=True):
            assert rs_cand["url"] == py_ep.url
            assert rs_cand["address"] == py_ep.address
            assert rs_cand["label"] == mask_proxy_label(py_ep.url)
            assert rs_cand["id"] == candidate_id(py_ep.address)
            assert rs_cand["protocol"] == py_ep.protocol
            assert rs_cand["country"] == py_ep.country
            assert rs_cand["anonymity"] == py_ep.anonymity
            assert rs_cand["https_ok"] == py_ep.https_ok
            assert rs_cand["latency_ms"] == py_ep.latency_ms
            assert rs_cand["uptime_pct"] == py_ep.uptime_pct
            assert rs_cand["asn"] == py_ep.asn


# ---------------------------------------------------------------------------
# 2. tor_control parity against local mock Tor ControlPort
# ---------------------------------------------------------------------------


@pytest.mark.local_serial
def test_tor_control_auth_newnym_and_bounds_parity(tmp_path: Path) -> None:
    # 2a. SAFECOOKIE + GETINFO + SIGNAL NEWNYM + NewnymGuard
    fake = FakeTorControl(
        cookie_path=tmp_path / "tor1" / "control_auth_cookie",
        socks_ports=(19250, 19251),
    )
    with run_fake_tor(fake):
        py_reading = asyncio.run(read_tor_status(fake.port))
        _, rs_reading = _run_cli(
            ["net-tor-probe", "--port", str(fake.port), "--auth", "cookie"]
        )

        assert rs_reading["ok"] is True
        assert rs_reading["auth_method"] == py_reading.auth_method == "SAFECOOKIE"
        assert rs_reading["version"] == py_reading.version == "0.4.8.13"
        assert rs_reading["circuit_established"] == py_reading.circuit_established
        assert rs_reading["bootstrap"] == py_reading.bootstrap
        assert rs_reading["socks_listeners"] == list(py_reading.socks_listeners or ())
        assert rs_reading["sentence"] == py_reading.sentence

        cookie_hex = fake.cookie.hex()
        assert cookie_hex not in rs_reading["sentence"].lower()
        for cmd in fake.seen():
            assert cookie_hex not in cmd.lower()

        # SIGNAL NEWNYM + local NewnymGuard rate limit
        py_guard = NewnymGuard()
        py_first = asyncio.run(send_newnym(fake.port, guard=py_guard))
        py_second = asyncio.run(send_newnym(fake.port, guard=py_guard))
        _, rs_newnym_batch = _run_cli(
            [
                "net-tor-probe",
                "--port",
                str(fake.port),
                "--auth",
                "cookie",
                "--newnym-count",
                "2",
            ]
        )
        outcomes = rs_newnym_batch["outcomes"]
        assert len(outcomes) == 2
        assert outcomes[0]["accepted"] is py_first.accepted is True
        assert outcomes[0]["refused_locally"] is py_first.refused_locally is False
        assert outcomes[1]["accepted"] is py_second.accepted is False
        assert outcomes[1]["refused_locally"] is py_second.refused_locally is True
        assert outcomes[1]["wait_seconds"] > 0
        assert outcomes[1]["sentence"] == py_second.sentence

    # 2b. COOKIE fallback
    fake_cookie = FakeTorControl(
        cookie_path=tmp_path / "tor2" / "control_auth_cookie",
        methods=("COOKIE",),
    )
    with run_fake_tor(fake_cookie):
        py_c = asyncio.run(read_tor_status(fake_cookie.port))
        _, rs_c = _run_cli(
            ["net-tor-probe", "--port", str(fake_cookie.port), "--auth", "cookie"]
        )
        assert rs_c["ok"] is True
        assert rs_c["auth_method"] == py_c.auth_method == "COOKIE"
        assert rs_c["sentence"] == py_c.sentence

    # 2c. HASHEDPASSWORD (good and bad, verifying secret never leaks)
    pw = "s3cr3t-control-pw"
    fake_pw = FakeTorControl(
        cookie_path=tmp_path / "tor3" / "control_auth_cookie",
        methods=("HASHEDPASSWORD",),
        password=pw,
    )
    with run_fake_tor(fake_pw):
        py_good = asyncio.run(
            read_tor_status(fake_pw.port, auth="password", password=pw)
        )
        _, rs_good = _run_cli(
            [
                "net-tor-probe",
                "--port",
                str(fake_pw.port),
                "--auth",
                "password",
                "--password",
                pw,
            ]
        )
        assert rs_good["ok"] is True
        assert rs_good["auth_method"] == py_good.auth_method == "HASHEDPASSWORD"
        assert pw not in rs_good["sentence"]

        py_bad = asyncio.run(
            read_tor_status(fake_pw.port, auth="password", password="wrong-pw")
        )
        _, rs_bad = _run_cli(
            [
                "net-tor-probe",
                "--port",
                str(fake_pw.port),
                "--auth",
                "password",
                "--password",
                "wrong-pw",
            ]
        )
        assert rs_bad["ok"] is False
        assert py_bad.ok is False
        assert "wrong-pw" not in rs_bad["sentence"]
        assert b"wrong-pw".hex() not in rs_bad["sentence"]

    # 2d. NULL auth
    fake_null = FakeTorControl(
        cookie_path=tmp_path / "tor4" / "control_auth_cookie",
        methods=("NULL",),
    )
    with run_fake_tor(fake_null):
        py_null = asyncio.run(read_tor_status(fake_null.port, auth="cookie"))
        _, rs_null = _run_cli(
            ["net-tor-probe", "--port", str(fake_null.port), "--auth", "null"]
        )
        assert rs_null["ok"] is True
        assert rs_null["auth_method"] == py_null.auth_method == "NULL"
        assert rs_null["sentence"] == py_null.sentence

    # 2e. Lying server rejected before AUTHENTICATE
    fake_liar = FakeTorControl(
        cookie_path=tmp_path / "tor5" / "control_auth_cookie",
        lie_about_cookie=True,
    )
    with run_fake_tor(fake_liar):
        py_lie = asyncio.run(read_tor_status(fake_liar.port))
        _, rs_lie = _run_cli(
            ["net-tor-probe", "--port", str(fake_liar.port), "--auth", "cookie"]
        )
        assert rs_lie["ok"] is False
        assert py_lie.ok is False
        assert "could not prove it knows tor's cookie" in rs_lie["sentence"]
        assert not any(c.startswith("AUTHENTICATE") for c in fake_liar.seen())

    # 2f. Reply-line bound (_MAX_REPLY_LINES = 512)
    stop_flood = threading.Event()
    flood_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    flood_sock.bind(("127.0.0.1", 0))
    flood_sock.listen(4)
    flood_port = int(flood_sock.getsockname()[1])

    def _serve_flood() -> None:
        flood_sock.settimeout(0.2)
        while not stop_flood.is_set():
            try:
                conn, _ = flood_sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                conn.recv(1024)
                payload = b"".join(
                    f"250-LINE-{i}\r\n".encode("ascii") for i in range(520)
                )
                conn.sendall(payload + b"250 OK\r\n")

    flood_thread = threading.Thread(target=_serve_flood, daemon=True)
    flood_thread.start()
    try:
        py_flood = asyncio.run(read_tor_status(flood_port, timeout=2.0))
        _, rs_flood = _run_cli(
            ["net-tor-probe", "--port", str(flood_port), "--timeout", "2.0"]
        )
        assert py_flood.ok is False
        assert rs_flood["ok"] is False
        assert "too long" in rs_flood["sentence"]
        assert "too long" in py_flood.sentence
    finally:
        stop_flood.set()
        flood_sock.close()
        flood_thread.join(timeout=2.0)

    # 2g. Closed port error handling
    closed = _free_port()
    py_closed = asyncio.run(read_tor_status(closed, timeout=1.0))
    _, rs_closed = _run_cli(
        ["net-tor-probe", "--port", str(closed), "--timeout", "1.0"]
    )
    assert py_closed.ok is False
    assert rs_closed["ok"] is False


# ---------------------------------------------------------------------------
# 3. proxy_check parity against local mock sockets + strict TLS origin
# ---------------------------------------------------------------------------


def _write_test_ca_and_leaf(tmp_path: Path) -> tuple[Path, Path, Path]:
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    now = datetime.datetime.now(datetime.UTC)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "MCC Test CA")])
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()),
            critical=False,
        )
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .sign(ca_key, hashes.SHA256())
    )

    leaf_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    leaf_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    leaf_cert = (
        x509.CertificateBuilder()
        .subject_name(leaf_name)
        .issuer_name(ca_name)
        .public_key(leaf_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(leaf_key.public_key()),
            critical=False,
        )
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_subject_key_identifier(
                ca_cert.extensions.get_extension_for_class(
                    x509.SubjectKeyIdentifier
                ).value
            ),
            critical=False,
        )
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=True,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.SubjectAlternativeName(
                [
                    x509.DNSName("localhost"),
                    x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
                ]
            ),
            critical=False,
        )
        .add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]),
            critical=False,
        )
        .sign(ca_key, hashes.SHA256())
    )

    ca_pem = tmp_path / "test_ca.pem"
    leaf_pem = tmp_path / "test_leaf.pem"
    leaf_key_pem = tmp_path / "test_leaf.key"
    ca_pem.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    leaf_pem.write_bytes(leaf_cert.public_bytes(serialization.Encoding.PEM))
    leaf_key_pem.write_bytes(
        leaf_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    return ca_pem, leaf_pem, leaf_key_pem


class _MockProxySuite:
    def __init__(self, ca_pem: Path, leaf_pem: Path, leaf_key_pem: Path) -> None:
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._socks: list[socket.socket] = []

        self.tls_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.tls_ctx.load_cert_chain(certfile=str(leaf_pem), keyfile=str(leaf_key_pem))
        del ca_pem

        self.origin_port = self._listen(self._handle_tls_origin)
        self.proxy_407_port = self._listen(self._handle_407)
        self.proxy_stall_port = self._listen(self._handle_stall)
        self.proxy_ok_port = self._listen(self._handle_connect_tunnel)
        self.closed_port = _free_port()

    def _listen(self, handler: Any) -> int:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(16)
        srv.settimeout(0.2)
        self._socks.append(srv)
        port = int(srv.getsockname()[1])

        def _accept_loop() -> None:
            while not self._stop.is_set():
                try:
                    client, _ = srv.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                t = threading.Thread(target=handler, args=(client,), daemon=True)
                t.start()

        t = threading.Thread(target=_accept_loop, daemon=True)
        t.start()
        self._threads.append(t)
        return port

    def _handle_tls_origin(self, client: socket.socket) -> None:
        with client:
            try:
                with self.tls_ctx.wrap_socket(client, server_side=True) as tls_conn:
                    tls_conn.settimeout(2.0)
                    raw = b""
                    while b"\r\n\r\n" not in raw:
                        chunk = tls_conn.recv(4096)
                        if not chunk:
                            return
                        raw += chunk
                    req_line = raw.split(b"\r\n", 1)[0].decode("latin-1", "replace")
                    parts = req_line.split(" ")
                    method = parts[0] if parts else "GET"
                    path = parts[1] if len(parts) > 1 else "/"
                    if path == "/cdn-cgi/trace":
                        body = b"fl=123f45\nip=104.28.1.2\nloc=NL\nwarp=on\n"
                        resp = (
                            b"HTTP/1.1 200 OK\r\n"
                            b"Content-Type: text/plain\r\n"
                            + f"Content-Length: {len(body)}\r\n".encode("ascii")
                            + b"Connection: close\r\n\r\n"
                            + (b"" if method == "HEAD" else body)
                        )
                    else:
                        body = b"{}"
                        resp = (
                            b"HTTP/1.1 200 OK\r\n"
                            b"Content-Type: application/json\r\n"
                            + f"Content-Length: {len(body)}\r\n".encode("ascii")
                            + b"Connection: close\r\n\r\n"
                            + (b"" if method == "HEAD" else body)
                        )
                    tls_conn.sendall(resp)
            except OSError:
                return

    def _handle_407(self, client: socket.socket) -> None:
        with client:
            try:
                client.settimeout(2.0)
                client.recv(4096)
                client.sendall(
                    b"HTTP/1.1 407 Proxy Authentication Required\r\n"
                    b"Content-Length: 0\r\n\r\n"
                )
            except OSError:
                return

    def _handle_stall(self, client: socket.socket) -> None:
        with client:
            try:
                client.settimeout(2.0)
                client.recv(4096)
            except OSError:
                return
            self._stop.wait(timeout=3.0)

    def _handle_connect_tunnel(self, client: socket.socket) -> None:
        upstream: socket.socket | None = None
        try:
            client.settimeout(3.0)
            buf = b""
            while b"\r\n\r\n" not in buf:
                chunk = client.recv(4096)
                if not chunk:
                    return
                buf += chunk
            head, extra = buf.split(b"\r\n\r\n", 1)
            first = head.split(b"\r\n", 1)[0].decode("latin-1", "replace")
            target = first.split(" ")[1]
            host, _, port_str = target.rpartition(":")
            connect_host = "127.0.0.1" if host == "localhost" else host
            upstream = socket.create_connection(
                (connect_host, int(port_str)), timeout=3.0
            )
            client.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            if extra:
                upstream.sendall(extra)

            def _pump(src: socket.socket, dst: socket.socket) -> None:
                try:
                    while not self._stop.is_set():
                        data = src.recv(4096)
                        if not data:
                            break
                        dst.sendall(data)
                except OSError:
                    pass
                finally:
                    with contextlib.suppress(OSError):
                        dst.shutdown(socket.SHUT_WR)

            t1 = threading.Thread(target=_pump, args=(client, upstream), daemon=True)
            t2 = threading.Thread(target=_pump, args=(upstream, client), daemon=True)
            t1.start()
            t2.start()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)
        except OSError:
            return
        finally:
            if upstream is not None:
                upstream.close()
            client.close()

    def close(self) -> None:
        self._stop.set()
        for srv in self._socks:
            srv.close()
        for t in self._threads:
            t.join(timeout=2.0)


@pytest.mark.local_serial
def test_proxy_check_concurrent_parity_against_mock_sockets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ca_pem, leaf_pem, leaf_key_pem = _write_test_ca_and_leaf(tmp_path)
    suite = _MockProxySuite(ca_pem, leaf_pem, leaf_key_pem)
    try:
        dest = f"https://localhost:{suite.origin_port}/v1"
        closed_url = f"http://127.0.0.1:{suite.closed_port}"
        auth_407_url = f"http://127.0.0.1:{suite.proxy_407_port}"
        stall_url = f"http://127.0.0.1:{suite.proxy_stall_port}"
        ok_url = f"http://user:pw@127.0.0.1:{suite.proxy_ok_port}"

        # Without SSL_CERT_FILE: strict TLS rejects the untrusted leaf cert as intercepted.
        clean_env = {k: v for k, v in os.environ.items() if k != "SSL_CERT_FILE"}
        monkeypatch.delenv("SSL_CERT_FILE", raising=False)
        py_intercepted = asyncio.run(
            check_proxy(ok_url, dest, timeout=2.0, depth=CHECK_DEPTH_REQUEST)
        )
        _, rs_intercepted_batch = _run_cli(
            [
                "net-check-proxies",
                "--destination",
                dest,
                "--proxy",
                ok_url,
                "--timeout",
                "2.0",
            ],
            env=clean_env,
        )
        rs_intercepted = rs_intercepted_batch["results"][0]["record"]
        assert py_intercepted.ok is False
        assert py_intercepted.tls == TLS_INTERCEPTED
        assert rs_intercepted["ok"] is False
        assert rs_intercepted["tls"] == TLS_INTERCEPTED

        # With SSL_CERT_FILE pointing to our test CA: all 4 scenarios run concurrently in Rust
        # and match Python's per-scenario verdicts.
        trusted_env = {**clean_env, "SSL_CERT_FILE": str(ca_pem)}
        monkeypatch.setenv("SSL_CERT_FILE", str(ca_pem))

        py_closed = asyncio.run(
            check_proxy(closed_url, dest, timeout=2.5, depth=CHECK_DEPTH_REQUEST)
        )
        py_407 = asyncio.run(
            check_proxy(auth_407_url, dest, timeout=1.0, depth=CHECK_DEPTH_REQUEST)
        )
        py_stall = asyncio.run(
            check_proxy(stall_url, dest, timeout=0.45, depth=CHECK_DEPTH_REQUEST)
        )
        py_ok = asyncio.run(
            check_proxy(
                ok_url,
                dest,
                timeout=2.0,
                exit_ip_url="provider",
                depth=CHECK_DEPTH_REQUEST,
            )
        )

        _, rs_batch = _run_cli(
            ["net-check-proxies", "--stdin"],
            stdin_text=json.dumps(
                {
                    "proxies": [closed_url, auth_407_url, stall_url, ok_url],
                    "destination": dest,
                    "timeout_secs": 0.45,
                    "connect_timeout_secs": 2.5,
                    "max_concurrency": 4,
                    "exit_ip_url": "provider",
                }
            ),
            env=trusted_env,
        )
        assert rs_batch["count"] == 4
        results = rs_batch["results"]
        assert [r["url"] for r in results] == [
            closed_url,
            auth_407_url,
            stall_url,
            ok_url,
        ]
        assert results[3]["label"] == mask_proxy_label(ok_url)

        r_closed, r_407, r_stall, r_ok = [r["record"] for r in results]

        assert r_closed["ok"] is py_closed.ok is False
        assert r_closed["tls"] == py_closed.tls == TLS_UNKNOWN
        assert r_closed["failure"] == py_closed.failure == "refused"

        assert r_407["ok"] is py_407.ok is False
        assert r_407["tls"] == py_407.tls == TLS_UNKNOWN
        assert r_407["failure"] == py_407.failure == "tunnel"

        assert r_stall["ok"] is py_stall.ok is False
        assert r_stall["tls"] == py_stall.tls == TLS_UNKNOWN
        assert r_stall["failure"] in {"tls_timeout", "other"}
        assert py_stall.failure in {"tls_timeout", "other"}

        assert r_ok["ok"] is py_ok.ok is True
        assert r_ok["tls"] == py_ok.tls == TLS_STRICT
        assert r_ok["exit_ip"] == py_ok.exit_ip == "104.28.1.2"
        assert r_ok["exit_country"] == py_ok.exit_country == "NL"
        assert r_ok["exit_warp"] == py_ok.exit_warp == "on"
        assert r_ok["exit_via"] == py_ok.exit_via == "provider"

        # TLS depth parity: completes handshake via CONNECT without sending HEAD or provider trace
        py_tls_only = asyncio.run(
            check_proxy(
                ok_url,
                dest,
                timeout=2.0,
                exit_ip_url="provider",
                depth="tls",
            )
        )
        _, rs_tls_batch = _run_cli(
            [
                "net-check-proxies",
                "--destination",
                dest,
                "--proxy",
                ok_url,
                "--timeout",
                "2.0",
                "--exit-ip-url",
                "provider",
                "--depth",
                "tls",
            ],
            env=trusted_env,
        )
        r_tls = rs_tls_batch["results"][0]["record"]
        assert r_tls["ok"] is py_tls_only.ok is True
        assert r_tls["depth"] == py_tls_only.depth == "tls"
        assert r_tls["tls"] == py_tls_only.tls == TLS_STRICT
        assert r_tls.get("tunnel_ms") is not None
        assert r_tls.get("tls_ms") is not None
        assert r_tls.get("first_byte_ms") is None
        assert r_tls.get("exit_ip", "") == py_tls_only.exit_ip == ""
    finally:
        suite.close()


# ---------------------------------------------------------------------------
# 4. wireproxy TOML rendering, profile validation, and injection rejection
# ---------------------------------------------------------------------------


@pytest.mark.local_serial
def test_wireproxy_render_validation_and_injection_parity() -> None:
    fixtures = [
        ("wg-NL-FREE-12.conf", []),
        (
            "se-sto-wg-001.conf",
            [
                RunnerTunnel(41002, "se-sto-wg-socks5-001.relays.mullvad.net", 1080),
                RunnerTunnel(41003, "nl-ams-wg-socks5-002.relays.mullvad.net", 1080),
            ],
        ),
        ("wgcf-profile.conf", []),
    ]

    for fname, tunnels in fixtures:
        conf_text = (_WIREGUARD_FIXTURES / fname).read_text(encoding="utf-8")
        py_imp = parse_wireguard_file(conf_text, fname)
        py_toml = render_wireproxy_config(
            py_imp.profile,
            source_id="src_runner_test",
            socks_port=41000,
            username="mcc-0a1b2c3d",
            password="f" * 32,
            tunnels=tunnels,
        )

        _, rs_res = _run_cli(
            ["net-wireproxy-render", "--stdin"],
            stdin_text=json.dumps(
                {
                    "conf": conf_text,
                    "filename": fname,
                    "source_id": "src_runner_test",
                    "socks_port": 41000,
                    "username": "mcc-0a1b2c3d",
                    "password": "f" * 32,
                    "tunnels": [
                        {
                            "local_port": t.local_port,
                            "host": t.host,
                            "port": t.port,
                        }
                        for t in tunnels
                    ],
                }
            ),
        )
        assert rs_res["ok"] is True
        assert rs_res["name"] == py_imp.name
        assert rs_res["vendor"] == py_imp.vendor
        assert rs_res["notes"] == list(py_imp.notes)
        assert rs_res["is_warp"] == py_imp.profile.is_warp
        assert rs_res["check_alive"] == py_imp.profile.check_alive
        assert rs_res["toml"] == py_toml

    # wg-quick system keys and DNS search domains dropped with matching notes
    proton = (_WIREGUARD_FIXTURES / "wg-NL-FREE-12.conf").read_text(encoding="utf-8")
    with_system = proton.replace(
        "DNS = 10.2.0.1",
        "DNS = 10.2.0.1, corp.example\nPostUp = iptables -A x\nTable = off",
    )
    py_sys = parse_wireguard_file(with_system)
    _, rs_sys = _run_cli(
        ["net-wireproxy-render", "--stdin", "--parse-only"],
        stdin_text=with_system,
    )
    assert rs_sys["ok"] is True
    assert rs_sys["profile"]["dns"] == list(py_sys.profile.dns)
    assert rs_sys["notes"] == list(py_sys.notes)

    # Profile validation errors
    bad_key = "not-a-key"
    invalid_confs = [
        "",
        proton.split("[Peer]")[0],
        proton.replace("PrivateKey", "Jc = 4\nPrivateKey"),
        proton.replace("192.0.2.12:51820", "192.0.2.12"),
        proton.replace("10.2.0.2/32", "ten"),
        proton.replace("[Interface]", "[Interfaze]"),
        f"PrivateKey = {bad_key}",
    ]
    for bad_conf in invalid_confs:
        with pytest.raises(ProfileError):
            parse_wireguard_file(bad_conf)
        code, rs_err = _run_cli(
            ["net-wireproxy-render", "--stdin"],
            stdin_text=bad_conf,
            check=False,
        )
        assert code != 0
        assert rs_err["ok"] is False
        assert rs_err["error"]

    # TOML injection rejection in source_id / username / password / tunnel host
    good_profile = parse_wireguard_file(proton).profile
    injection_cases: list[dict[str, Any]] = [
        {"source_id": "src\n[Exec]", "username": "u", "password": "p", "tunnels": []},
        {"source_id": "src", "username": "u#comment", "password": "p", "tunnels": []},
        {"source_id": "src", "username": "u", "password": "p=injected", "tunnels": []},
        {"source_id": "src", "username": "", "password": "p", "tunnels": []},
        {
            "source_id": "src",
            "username": "u",
            "password": "p",
            "tunnels": [{"local_port": 41002, "host": "bad;host", "port": 1080}],
        },
    ]
    for case in injection_cases:
        py_tunnels = [
            RunnerTunnel(t["local_port"], t["host"], t["port"]) for t in case["tunnels"]
        ]
        with pytest.raises(ProfileError):
            render_wireproxy_config(
                good_profile,
                source_id=case["source_id"],
                socks_port=41000,
                username=case["username"],
                password=case["password"],
                tunnels=py_tunnels,
            )
        code, rs_inj = _run_cli(
            ["net-wireproxy-render", "--stdin"],
            stdin_text=json.dumps({"conf": proton, "socks_port": 41000, **case}),
            check=False,
        )
        assert code != 0
        assert rs_inj["ok"] is False

    # creation_token parity
    self_pid = os.getpid()
    _, rs_tok = _run_cli(
        ["net-wireproxy-render", "--creation-token-pid", str(self_pid)]
    )
    assert rs_tok["token"] == creation_token(self_pid)
    _, rs_zero = _run_cli(["net-wireproxy-render", "--creation-token-pid", "0"])
    assert rs_zero["token"] is None
