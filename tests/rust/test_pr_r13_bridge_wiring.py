"""Integration tests for PR R13 Python -> mcc-cli rust_bridge delegations."""

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from my_claude_code.application.tor_control import read_tor_status
from my_claude_code.core.rust_bridge import run_rust_cli_json
from my_claude_code.runtime.remote.qr import render_qr_svg
from tests.support.fake_tor_control import FakeTorControl, run_fake_tor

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


def test_run_rust_cli_json_supports_stdin_and_respects_disable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli = _resolve_mcc_cli_bin()
    monkeypatch.setenv("MCC_RUST_CLI_BIN", str(cli))
    monkeypatch.delenv("MCC_USE_RUST_CORE", raising=False)

    res = run_rust_cli_json(
        ["net-parse-proxies", "--stdin", "--format", "lines"],
        input_data="1.2.3.4:8080\n",
    )
    assert isinstance(res, dict)
    assert res["count"] == 1
    assert res["candidates"][0]["address"] == "1.2.3.4:8080"

    monkeypatch.setenv("MCC_USE_RUST_CORE", "0")
    assert (
        run_rust_cli_json(["net-parse-proxies", "--stdin"], input_data="1.2.3.4:8080")
        is None
    )


def test_qr_render_uses_rust_bridge_and_matches_python_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli = _resolve_mcc_cli_bin()
    text = "https://example.invalid/pair?code=PR-R13-TEST"

    monkeypatch.setenv("MCC_RUST_CLI_BIN", str(cli))
    monkeypatch.delenv("MCC_USE_RUST_CORE", raising=False)
    svg_rust = render_qr_svg(text, quiet_zone=4, module_px=6)

    monkeypatch.setenv("MCC_USE_RUST_CORE", "0")
    svg_py = render_qr_svg(text, quiet_zone=4, module_px=6)

    assert svg_rust == svg_py
    assert "<svg " in svg_rust


@pytest.mark.local_serial
def test_tor_status_delegates_to_rust_cli_and_matches_python(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli = _resolve_mcc_cli_bin()
    fake = FakeTorControl(
        cookie_path=tmp_path / "tor" / "control_auth_cookie",
        socks_ports=(19350,),
    )
    with run_fake_tor(fake):
        monkeypatch.setenv("MCC_RUST_CLI_BIN", str(cli))
        monkeypatch.delenv("MCC_USE_RUST_CORE", raising=False)
        rust_reading = asyncio.run(read_tor_status(fake.port))

        monkeypatch.setenv("MCC_USE_RUST_CORE", "0")
        py_reading = asyncio.run(read_tor_status(fake.port))

        assert rust_reading.ok is True
        assert rust_reading.auth_method == py_reading.auth_method == "SAFECOOKIE"
        assert rust_reading.version == py_reading.version
        assert rust_reading.sentence == py_reading.sentence
        assert rust_reading.socks_listeners == py_reading.socks_listeners

        # Guard: if subprocess.run is monkeypatched, bridge disables gracefully
        def _fail_run(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError(
                "should not be called via rust_bridge when monkeypatched"
            )

        monkeypatch.delenv("MCC_USE_RUST_CORE", raising=False)
        monkeypatch.setattr(subprocess, "run", _fail_run)
        guarded = asyncio.run(read_tor_status(fake.port))
        assert guarded.ok is True
