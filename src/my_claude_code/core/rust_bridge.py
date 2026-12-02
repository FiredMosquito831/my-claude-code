"""Optional fast-path bridge to the native ``mcc-cli`` Rust binary.

Stays a pure leaf in ``core`` (stdlib imports only) so import-boundary
contracts remain intact. When ``MCC_RUST_CLI_BIN`` is set (or an adjacent
``mcc-cli`` binary sits beside ``sys.executable``), callers can delegate
OS-heavy process/port/ACL work to native Win32/POSIX APIs with zero WMI or
PowerShell overhead. Whenever the binary is absent, disabled via
``MCC_USE_RUST_CORE=0``, or a test monkeypatches ``subprocess.run``, callers
fall back cleanly to their existing Python implementation.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

RUST_CLI_BIN_ENV = "MCC_RUST_CLI_BIN"
USE_RUST_CORE_ENV = "MCC_USE_RUST_CORE"

_DISABLED_VALUES = frozenset({"0", "false", "no", "off"})
_ORIG_SUBPROCESS_RUN = subprocess.run


def rust_core_enabled() -> bool:
    """Return whether the Rust fast-path bridge is enabled."""

    raw = os.environ.get(USE_RUST_CORE_ENV, "").strip().lower()
    return raw not in _DISABLED_VALUES


def subprocess_is_monkeypatched() -> bool:
    """Return True when a test replaced ``subprocess.run``."""

    return subprocess.run is not _ORIG_SUBPROCESS_RUN


def no_window_creationflags() -> int:
    """Return Windows ``CREATE_NO_WINDOW`` flags for hidden background probes.

    Returns ``0`` on non-Windows platforms, which CPython's ``subprocess``
    accepts as a no-op across Linux, macOS, and Windows.
    """

    if sys.platform != "win32":
        return 0
    return int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))


def resolve_rust_cli_bin() -> str | None:
    """Return the path to ``mcc-cli`` if configured or installed beside Python."""

    if not rust_core_enabled():
        return None

    configured = os.environ.get(RUST_CLI_BIN_ENV, "").strip()
    if configured:
        candidate = Path(configured)
        if candidate.is_file():
            return str(candidate)
        return None

    exe_name = "mcc-cli.exe" if sys.platform == "win32" else "mcc-cli"
    try:
        adjacent = Path(sys.executable).resolve().parent / exe_name
        if adjacent.is_file():
            return str(adjacent)
    except OSError:
        pass
    return None


def run_rust_cli_json(
    args: list[str],
    *,
    timeout: float = 5.0,
    input_data: bytes | str | None = None,
) -> Any | None:
    """Invoke ``mcc-cli`` and parse its JSON stdout, or return ``None`` on fallback."""

    if subprocess_is_monkeypatched():
        return None
    binary = resolve_rust_cli_bin()
    if binary is None:
        return None
    stdin_text: str | None = None
    if input_data is not None:
        stdin_text = (
            input_data.decode("utf-8")
            if isinstance(input_data, (bytes, bytearray))
            else str(input_data)
        )
    try:
        if sys.platform == "win32":
            completed = _ORIG_SUBPROCESS_RUN(
                [binary, *args],
                input=stdin_text,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=timeout,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        else:
            completed = _ORIG_SUBPROCESS_RUN(
                [binary, *args],
                input=stdin_text,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=timeout,
                check=False,
            )
    except OSError, subprocess.SubprocessError:
        return None
    if completed.returncode != 0:
        return None
    try:
        return json.loads(completed.stdout)
    except ValueError:
        return None
