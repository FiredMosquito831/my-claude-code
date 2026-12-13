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
from collections.abc import Callable

import pytest

from my_claude_code.cli import port_diagnostics
from my_claude_code.cli.port_diagnostics import (
    PortOwner,
    PortOwnerLookup,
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


def _stable_disagreements(
    ports: list[int],
    native: dict[int, PortOwner | None],
    ladder: dict[int, PortOwnerLookup],
    reread: Callable[
        [], tuple[dict[int, PortOwner | None], dict[int, PortOwnerLookup]]
    ],
    alive: Callable[[int], bool | None],
) -> dict[int, tuple[PortOwner | None, PortOwner | None]]:
    """The ``(ladder, native)`` pairs that stay different across a re-read.

    A listener that starts or stops between the native snapshot and the
    command ladder is churn, not a disagreement: the two observations are
    milliseconds apart and either side can be the one that moved. When the
    sides differ, both are read once more; a port whose answer changed on
    either side is excluded -- whichever direction it appeared or disappeared
    -- and a port whose answers are unchanged on both sides is a real
    disagreement and is returned. A ladder that cannot answer at all (or
    stops answering mid-test) skips: that is the environment, not a mismatch.
    """

    unavailable = [
        f"port {port}: {lookup.reason or 'no listing'}"
        for port, lookup in ladder.items()
        if lookup.undetermined
    ]
    if unavailable:
        pytest.skip(
            "the command ladder could not answer here: " + "; ".join(unavailable[:3])
        )

    initial: dict[int, tuple[PortOwner | None, PortOwner | None]] = {}
    for port in ports:
        previous, current = ladder[port].owner, native[port]
        if previous == current:
            continue
        # A holder that exited between the two observations is churn too: the
        # old answer names a pid that is provably gone.
        if (
            previous is not None
            and previous.pid is not None
            and alive(previous.pid) is False
        ):
            continue
        initial[port] = (previous, current)
    if not initial:
        return {}

    native_again, ladder_again = reread()
    unavailable = [
        f"port {port}: {lookup.reason or 'no listing'}"
        for port, lookup in ladder_again.items()
        if lookup.undetermined
    ]
    if unavailable:
        pytest.skip(
            "the command ladder stopped answering during the re-read: "
            + "; ".join(unavailable[:3])
        )
    return {
        port: (previous, current)
        for port, (previous, current) in initial.items()
        if native_again[port] == current and ladder_again[port].owner == previous
    }


@pytest.mark.live
@pytest.mark.local_serial
def test_the_native_owner_is_the_answer_the_command_ladder_gave(monkeypatch) -> None:
    """Every listening port on this machine: same ``PortOwner`` both ways.

    The native snapshot is read first; the command ladder is then asked with
    the native rung stood down. A port whose listener starts or stops between
    the two observations differs for that reason alone, so a disagreement is
    compared again only after both sides are read a second time: a port that
    appears or disappears is excluded, and a port the two sides still answer
    differently for is a real one and fails.
    """

    endpoints = win32_process.listening_endpoints()
    assert endpoints, "nothing is listening on this machine"
    ports = sorted({port for port, _ in endpoints})

    native = {port: diagnose_port_owner("127.0.0.1", port) for port in ports}

    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", False)
    ladder = {port: lookup_port_owner("127.0.0.1", port) for port in ports}

    def reread() -> tuple[dict[int, PortOwner | None], dict[int, PortOwnerLookup]]:
        monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", True)
        native_again = {port: diagnose_port_owner("127.0.0.1", port) for port in ports}
        monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", False)
        ladder_again = {port: lookup_port_owner("127.0.0.1", port) for port in ports}
        return native_again, ladder_again

    differences = _stable_disagreements(
        ports, native, ladder, reread, win32_process.process_alive
    )
    assert differences == {}
    for owner in native.values():
        if owner is not None:
            assert owner.name is None
            assert owner.command is None


def _lookup(owner: PortOwner | None) -> PortOwnerLookup:
    return PortOwnerLookup(owner=owner)


def _stable(
    native: dict[int, PortOwner | None],
    ladder: dict[int, PortOwner | None],
    native_again: dict[int, PortOwner | None],
    ladder_again: dict[int, PortOwner | None],
    *,
    alive: Callable[[int], bool | None] = lambda pid: True,
) -> dict[int, tuple[PortOwner | None, PortOwner | None]]:
    """Run the comparison with fabricated reads (no spawns, no kernel calls)."""

    return _stable_disagreements(
        sorted(native),
        native,
        {port: _lookup(owner) for port, owner in ladder.items()},
        lambda: (
            native_again,
            {port: _lookup(owner) for port, owner in ladder_again.items()},
        ),
        alive,
    )


def test_a_listener_that_disappeared_between_the_reads_is_churn() -> None:
    """Native saw port 5000; by the re-read it was gone from BOTH sides."""

    owner = PortOwner(pid=111, name=None, command=None)
    assert (
        _stable(
            {5000: owner},
            {5000: None},
            {5000: None},
            {5000: None},
        )
        == {}
    )


def test_a_listener_that_appeared_between_the_reads_is_churn() -> None:
    """The ladder saw port 5600 first; the native re-read sees it too."""

    owner = PortOwner(pid=222, name=None, command=None)
    assert (
        _stable(
            {5600: None},
            {5600: owner},
            {5600: owner},
            {5600: owner},
        )
        == {}
    )


def test_a_stable_owner_mismatch_is_still_a_disagreement() -> None:
    """Unchanged on both sides and still different: the old strict failure."""

    owner = PortOwner(pid=333, name=None, command=None)
    assert _stable({5700: owner}, {5700: None}, {5700: owner}, {5700: None}) == {
        5700: (None, owner)
    }
    assert _stable({5800: None}, {5800: owner}, {5800: None}, {5800: owner}) == {
        5800: (owner, None)
    }


def test_a_ladder_that_cannot_answer_skips() -> None:
    """No listing at all is an environment answer, never a mismatch."""

    def refuse() -> tuple[dict, dict]:
        raise AssertionError("an undetermined ladder must skip before a re-read")

    with pytest.raises(pytest.skip.Exception):
        _stable_disagreements(
            [5000],
            {5000: None},
            {
                5000: PortOwnerLookup(
                    owner=None, undetermined=True, reason="netstat was not found"
                )
            },
            refuse,
            lambda pid: True,
        )


def test_a_reference_that_stops_answering_mid_test_skips() -> None:
    """A ladder that answered once and then failed is not a stable mismatch."""

    owner = PortOwner(pid=444, name=None, command=None)

    with pytest.raises(pytest.skip.Exception):
        _stable_disagreements(
            [5000],
            {5000: owner},
            {5000: PortOwnerLookup(owner=None)},
            lambda: (
                {5000: owner},
                {
                    5000: PortOwnerLookup(
                        owner=None,
                        undetermined=True,
                        reason="netstat timed out after 2 s",
                    )
                },
            ),
            lambda pid: True,
        )


def test_a_ladder_pid_that_exited_is_churn() -> None:
    """The old allowance: a pid named by the ladder that is provably gone."""

    owner = PortOwner(pid=555, name=None, command=None)
    assert (
        _stable(
            {5900: owner},
            {5900: owner},
            {5900: owner},
            {5900: owner},
        )
        == {}
    )
    assert (
        _stable(
            {5900: None},
            {5900: owner},
            {5900: None},
            {5900: owner},
            alive=lambda pid: False,
        )
        == {}
    )


def _wire_live_test(monkeypatch, native_answers, ladder_answers) -> None:
    """Script the live test's two read seams, one answer per call."""

    native_answers = iter(native_answers)
    ladder_answers = iter(ladder_answers)
    module = sys.modules[__name__]

    def native_read(host: str, port: int) -> PortOwner | None:
        return next(native_answers)

    def ladder_read(host: str, port: int) -> PortOwnerLookup:
        return next(ladder_answers)

    monkeypatch.setattr(module, "diagnose_port_owner", native_read)
    monkeypatch.setattr(module, "lookup_port_owner", ladder_read)
    monkeypatch.setattr(
        win32_process, "listening_endpoints", lambda: frozenset({(5000, 111)})
    )
    monkeypatch.setattr(win32_process, "process_alive", lambda pid: True)


def test_the_live_comparison_excludes_a_port_that_disappeared(monkeypatch) -> None:
    """The release failure: native saw it, the ladder did not, then both don't."""

    owner = PortOwner(pid=111, name=None, command=None)
    _wire_live_test(monkeypatch, [owner, None], [_lookup(None), _lookup(None)])

    test_the_native_owner_is_the_answer_the_command_ladder_gave(monkeypatch)


def test_the_live_comparison_excludes_a_port_that_appeared(monkeypatch) -> None:
    """The other direction: the ladder saw it first, the native re-read does."""

    owner = PortOwner(pid=222, name=None, command=None)
    _wire_live_test(monkeypatch, [None, owner], [_lookup(owner), _lookup(owner)])

    test_the_native_owner_is_the_answer_the_command_ladder_gave(monkeypatch)


def test_the_live_comparison_fails_a_stable_mismatch(monkeypatch) -> None:
    """Both sides unchanged and still different: the old strict failure."""

    owner = PortOwner(pid=333, name=None, command=None)
    _wire_live_test(monkeypatch, [owner, owner], [_lookup(None), _lookup(None)])

    with pytest.raises(AssertionError):
        test_the_native_owner_is_the_answer_the_command_ladder_gave(monkeypatch)
