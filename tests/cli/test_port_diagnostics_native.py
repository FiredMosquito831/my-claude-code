"""The native Windows rung: first in the ladder, and it spawns nothing.

8.86.27 puts the kernel's listener table (``core.win32_process.
listening_endpoints``, ``GetExtendedTcpTable``) ahead of ``ss``/``netstat`` on
Windows, so the ordinary port-owner diagnosis creates no process at all and
answers in about a millisecond instead of paying a ``netstat`` spawn (39 ms)
every time the 10 s status document is built.

The recorded-answer contract (``tests/contracts/test_port_owner_equality.py``)
still replays the command ladder with this rung stood down, untouched. This
module pins the rung itself: where it sits, what it answers, that it stops the
walk when it could read the table, and that its live answer is the same
``PortOwner`` the command ladder gave on this machine.
"""

import os
import socket
import subprocess
import sys

import pytest

from my_claude_code.cli import port_diagnostics
from my_claude_code.cli.port_diagnostics import (
    PortOwner,
    diagnose_port_owner,
    lookup_port_owner,
)
from my_claude_code.core import win32_process

pytestmark = pytest.mark.skipif(
    sys.platform != "win32", reason="the native rung exists only on Windows"
)


def _free_port() -> int:
    """Bind an ephemeral socket, note the port and release it."""

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _refuse(*args, **kwargs):
    raise AssertionError("the port-owner diagnosis must not create a process")


def test_the_native_rung_comes_first_on_windows(monkeypatch) -> None:
    monkeypatch.setattr(port_diagnostics, "_PLATFORM", "win32")
    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", True)

    rungs = port_diagnostics._ladder()

    assert rungs[0] is port_diagnostics._native_rung
    # The two original rungs keep their relative order behind it.
    assert rungs[1] is port_diagnostics._ss_rung
    assert rungs[2] is port_diagnostics._netstat_rung
    assert len(rungs) == 3


def test_the_native_rung_is_absent_when_it_cannot_answer(monkeypatch) -> None:
    """Stood down, or off Windows, the ladder is the pre-8.86.27 list."""

    monkeypatch.setattr(port_diagnostics, "_PLATFORM", "win32")
    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", False)
    rungs = port_diagnostics._ladder()
    assert rungs == [port_diagnostics._ss_rung, port_diagnostics._netstat_rung]

    for platform in ("linux", "darwin"):
        monkeypatch.setattr(port_diagnostics, "_PLATFORM", platform)
        monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", True)
        assert all(
            rung is not port_diagnostics._native_rung
            for rung in port_diagnostics._ladder()
        )


@pytest.mark.local_serial
def test_the_diagnosis_spawns_nothing(monkeypatch) -> None:
    """A listener this process owns, found with ``subprocess`` forbidden."""

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    port = sock.getsockname()[1]
    try:
        monkeypatch.setattr(subprocess, "run", _refuse)
        monkeypatch.setattr(subprocess, "Popen", _refuse)

        owner = diagnose_port_owner("127.0.0.1", port)

        free = _free_port()
        missing = diagnose_port_owner("127.0.0.1", free)
    finally:
        sock.close()

    assert owner == PortOwner(pid=os.getpid(), name=None, command=None)
    assert missing is None


def test_a_read_table_ends_the_walk(monkeypatch) -> None:
    """A final answer is a fact: no later rung may be asked, none spawned."""

    monkeypatch.setattr(port_diagnostics, "_PLATFORM", "win32")
    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", True)

    def explode(*args, **kwargs):
        raise AssertionError("a rung after a final answer must not run")

    monkeypatch.setattr(port_diagnostics, "_ss_rung", explode)
    monkeypatch.setattr(port_diagnostics, "_netstat_rung", explode)

    lookup = lookup_port_owner("127.0.0.1", _free_port())

    assert lookup.owner is None
    assert lookup.undetermined is False


def test_a_table_that_cannot_be_read_falls_through_to_the_commands(
    monkeypatch,
) -> None:
    """Q7: the command rungs stay the bounded fallback; never WMI."""

    monkeypatch.setattr(port_diagnostics, "_PLATFORM", "win32")
    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", True)
    monkeypatch.setattr(win32_process, "listening_endpoints", lambda: None)

    netstat = (
        "  TCP    0.0.0.0:8082           0.0.0.0:0              LISTENING       9999\n"
    )

    def run(command, *args, **kwargs):
        if command[0] == "netstat":
            return type("R", (), {"returncode": 0, "stdout": netstat, "stderr": ""})()
        raise FileNotFoundError(2, "No such file or directory", command[0])

    monkeypatch.setattr(subprocess, "run", run)

    assert diagnose_port_owner("0.0.0.0", 8082) == PortOwner(
        pid=9999, name=None, command=None
    )


@pytest.mark.live
@pytest.mark.local_serial
def test_the_native_owner_is_the_answer_the_command_ladder_gave(monkeypatch) -> None:
    """Every listening port on this machine: same ``PortOwner`` both ways."""

    endpoints = win32_process.listening_endpoints()
    assert endpoints, "nothing is listening on this machine"
    ports = sorted({port for port, _ in endpoints})

    native = {port: diagnose_port_owner("127.0.0.1", port) for port in ports}

    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", False)
    old = {port: diagnose_port_owner("127.0.0.1", port) for port in ports}

    differences = {}
    for port in ports:
        previous = old[port]
        current = native[port]
        if previous == current:
            continue
        # A holder that exited between the two observations is churn, not a
        # difference: the old answer names a pid that is provably gone. Any
        # other disagreement fails.
        if (
            previous is not None
            and previous.pid is not None
            and win32_process.process_alive(previous.pid) is False
        ):
            continue
        differences[port] = (previous, current)
    assert differences == {}
    for owner in native.values():
        if owner is not None:
            assert owner.name is None
            assert owner.command is None
