"""``core.win32_process``: the zero-WMI calls, and the callers that use them.

The module is the W1 replacement for the two WMI call sites in the Python
runtime. These tests drive its assembly logic through the module's own small
seams (``_toolhelp_rows``, ``_open_process``, ``_query_*``) rather than through
the real kernel, and they pin the caller wiring on every platform by pinning
``_WINDOWS``/``_NATIVE_AVAILABLE``. The two Windows-only tests read this
machine: one is the zero-spawn assertion (Contract W), the other checks the
pid-0 liveness rule against the real kernel.
"""

import ctypes
import os
import subprocess
import sys

import pytest

from my_claude_code.cli import port_takeover
from my_claude_code.core import mcc_processes, win32_process
from my_claude_code.core.win32_process import NativeProcess


def test_the_struct_sizes_are_the_measured_ones() -> None:
    """The investigation measured 568 bytes (x64) and 24; a typo in a field
    silently changes both the walk and the listener stride."""

    assert win32_process._ROW_STRIDE == 24
    assert win32_process._V4_PORT_OFFSET == 8
    assert win32_process._V6_ROW_STRIDE == 56
    assert win32_process._V6_PORT_OFFSET == 20
    # UNICODE_STRING's Buffer pointer is aligned after Length+MaximumLength,
    # so its offset is the pointer size: 8 on x64, 4 on x86.
    assert ctypes.sizeof(ctypes.c_void_p) == win32_process._POINTER_OFFSET
    if sys.platform == "win32" and ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(win32_process._PROCESSENTRY32W) == 568


def test_the_image_buffer_is_not_the_fixed_1024_bug() -> None:
    assert win32_process._IMAGE_BUFFER_UNITS == 32768
    assert win32_process._IMAGE_RETRY_UNITS > win32_process._IMAGE_BUFFER_UNITS


def test_the_p1_normalisation_is_a_superset_of_the_old_strip() -> None:
    assert win32_process._normalise("  a\r\nb\tc  ") == "a  b c"
    assert win32_process._normalise("   ") is None
    assert win32_process._normalise("") is None


# ------------------------------------------------------------ the table walk


def test_the_table_keeps_image_and_parent_when_a_process_cannot_be_opened(
    monkeypatch,
) -> None:
    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", True)
    monkeypatch.setattr(
        win32_process,
        "_toolhelp_rows",
        lambda: [(10, 1, "a.exe"), (11, 10, "b.exe"), (12, 1, "c.exe")],
    )
    opened: list[int] = []

    def open_process(pid):
        opened.append(pid)
        return None if pid == 11 else 1000 + pid

    monkeypatch.setattr(win32_process, "_open_process", open_process)
    monkeypatch.setattr(
        win32_process, "_query_image", lambda handle: f"C:\\x\\{handle}.exe"
    )
    monkeypatch.setattr(
        win32_process, "_query_started_at", lambda handle: float(handle)
    )
    monkeypatch.setattr(
        win32_process,
        "_query_command",
        lambda handle: (f"cmd {handle}", False),
    )
    closed: list[int] = []
    monkeypatch.setattr(win32_process, "_close_handle", closed.append)

    table = win32_process.process_table()

    assert table is not None
    assert [row.pid for row in table] == [10, 11, 12]
    denied = table[1]
    assert (denied.parent_pid, denied.image) == (10, "b.exe")
    assert (denied.executable, denied.command, denied.started_at) == (None, None, None)
    assert denied.command_unreadable is False
    assert sorted(closed) == [1010, 1012]
    assert opened == [10, 11, 12]


def test_a_table_that_cannot_be_read_is_none_not_an_empty_list(monkeypatch) -> None:
    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", True)
    monkeypatch.setattr(win32_process, "_toolhelp_rows", lambda: None)
    assert win32_process.process_table() is None


def test_an_empty_walk_is_an_empty_table(monkeypatch) -> None:
    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", True)
    monkeypatch.setattr(win32_process, "_toolhelp_rows", lambda: [])
    assert win32_process.process_table() == []


# ----------------------------------------------- command_unreadable, 3 cases


def test_a_read_command_is_readable(monkeypatch) -> None:
    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", True)
    monkeypatch.setattr(win32_process, "_open_process", lambda pid: 7)
    monkeypatch.setattr(
        win32_process, "_query_image", lambda handle: r"C:\x\python.exe"
    )
    monkeypatch.setattr(win32_process, "_query_started_at", lambda handle: 1000.0)
    monkeypatch.setattr(
        win32_process, "_query_command", lambda handle: ("python x.py", False)
    )
    monkeypatch.setattr(win32_process, "_close_handle", lambda handle: None)

    identity = win32_process.process_identity(1234)

    assert identity is not None
    assert identity.command == "python x.py"
    assert identity.command_unreadable is False
    assert identity.image == "python.exe"


def test_an_opened_process_whose_read_failed_is_marked_unreadable(monkeypatch) -> None:
    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", True)
    monkeypatch.setattr(win32_process, "_open_process", lambda pid: 7)
    monkeypatch.setattr(
        win32_process, "_query_image", lambda handle: r"C:\x\python.exe"
    )
    monkeypatch.setattr(win32_process, "_query_started_at", lambda handle: None)
    monkeypatch.setattr(win32_process, "_query_command", lambda handle: (None, True))
    monkeypatch.setattr(win32_process, "_close_handle", lambda handle: None)

    identity = win32_process.process_identity(1234)

    assert identity is not None
    assert identity.command is None
    # The process EXISTS and the read failed -- the fact W5 will read.
    assert identity.command_unreadable is True


def test_a_process_that_cannot_be_opened_is_described_from_the_table(
    monkeypatch,
) -> None:
    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", True)
    monkeypatch.setattr(win32_process, "_open_process", lambda pid: None)
    monkeypatch.setattr(win32_process, "_toolhelp_row", lambda pid: (pid, 4, "System"))

    identity = win32_process.process_identity(4)

    assert identity is not None
    assert identity.image == "System"
    # No handle, so no read was attempted: "could not open" is not "the read
    # failed". The conservative ``is_mcc`` treats both as not ours anyway.
    assert identity.command is None
    assert identity.command_unreadable is False


def test_a_pid_that_is_not_on_the_machine_at_all_is_none(monkeypatch) -> None:
    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", True)
    monkeypatch.setattr(win32_process, "_open_process", lambda pid: None)
    monkeypatch.setattr(win32_process, "_toolhelp_row", lambda pid: None)
    assert win32_process.process_identity(0x7FFFFFF0) is None


def test_an_empty_command_is_readable_not_unreadable(monkeypatch) -> None:
    """``read and empty`` is a read; W5 must not call it "cannot tell"."""

    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", True)
    monkeypatch.setattr(win32_process, "_open_process", lambda pid: 7)
    monkeypatch.setattr(win32_process, "_query_image", lambda handle: None)
    monkeypatch.setattr(win32_process, "_query_started_at", lambda handle: None)
    monkeypatch.setattr(win32_process, "_query_command", lambda handle: (None, False))
    monkeypatch.setattr(win32_process, "_close_handle", lambda handle: None)

    identity = win32_process.process_identity(1234)
    assert identity is not None
    assert identity.command is None
    assert identity.command_unreadable is False


# --------------------------------------- class 60 is a C string (synthetic)


class _SyntheticClass60:
    """A fake ``ntdll`` that answers class 60 with one ``UNICODE_STRING``.

    The real call is two-step: a size query, then a buffer holding the
    ``UNICODE_STRING`` followed by the string its ``Buffer`` points at. This
    writes that exact layout into the caller's buffer, so ``_query_command``'s
    own parsing is what is under test -- no kernel, no WMI, no Windows.
    """

    def __init__(self, text: str, status: int = 0) -> None:
        self.text = text
        # ``NTSTATUS`` is a C ``int32``: values at or above 0x80000000 arrive
        # negative, and the module compares the size query as unsigned.
        self.status = status - (1 << 32) if status >= (1 << 31) else status
        self.calls = 0

    def NtQueryInformationProcess(
        self, handle, info_class, buffer, size, written
    ) -> int:
        self.calls += 1
        # ``wstring_at`` reads ``c_wchar`` units: two bytes on Windows (the
        # real class-60 encoding), four on the Linux CI host. Writing the
        # payload in the host's own unit keeps this test the same parsing
        # everywhere; ``Length`` stays "two bytes per character", which is
        # what ``_query_command`` divides by two.
        units = (ctypes.c_wchar * len(self.text))(*self.text)
        payload = ctypes.string_at(ctypes.addressof(units), ctypes.sizeof(units))
        pointer_offset = win32_process._POINTER_OFFSET
        pointer_size = win32_process._POINTER_SIZE
        text_offset = pointer_offset + pointer_size
        needed = text_offset + len(payload) + ctypes.sizeof(ctypes.c_wchar)
        if buffer is None:
            written._obj.value = needed
            # A refusal has no size to ask for: it arrives on the size query.
            return self.status or (0xC0000004 - (1 << 32))
        if self.status:
            return self.status
        length = 2 * len(self.text)
        buffer[0:2] = length.to_bytes(2, "little")
        buffer[2:4] = (length + 2).to_bytes(2, "little")
        buffer[pointer_offset:text_offset] = (
            ctypes.addressof(buffer) + text_offset
        ).to_bytes(pointer_size, "little")
        buffer[text_offset : text_offset + len(payload)] = payload
        written._obj.value = needed
        return 0


def test_a_class_60_command_is_cut_at_the_first_nul(monkeypatch) -> None:
    """The release-runner shape: a service command line carries NUL separators.

    WMI's ``CommandLine`` is a C string, so the tail past the first NUL is not
    part of the command. Measured verbatim on the Windows suite runner.
    """

    monkeypatch.setattr(
        win32_process,
        "_ntdll",
        _SyntheticClass60(
            "C:\\Windows\\system32\\wbem\\wmiprvse.exe\x00-secured\x00-Embedding"
        ),
    )

    assert win32_process._query_command(1234) == (
        "C:\\Windows\\system32\\wbem\\wmiprvse.exe",
        False,
    )


def test_a_class_60_command_without_a_nul_is_unchanged(monkeypatch) -> None:
    command = '"C:\\x\\python.exe" -m my_claude_code.cli.entrypoints'
    monkeypatch.setattr(win32_process, "_ntdll", _SyntheticClass60(command))

    assert win32_process._query_command(1234) == (command, False)


def test_a_class_60_command_still_gets_the_p1_normalisation(monkeypatch) -> None:
    monkeypatch.setattr(win32_process, "_ntdll", _SyntheticClass60("  a\r\nb\tc  "))

    assert win32_process._query_command(1234) == ("a  b c", False)


def test_an_empty_class_60_payload_is_a_read_empty_command(monkeypatch) -> None:
    monkeypatch.setattr(win32_process, "_ntdll", _SyntheticClass60(""))

    assert win32_process._query_command(1234) == (None, False)


def test_a_refused_class_60_read_is_unreadable(monkeypatch) -> None:
    fake = _SyntheticClass60("never read", status=0xC000010A)
    monkeypatch.setattr(win32_process, "_ntdll", fake)

    assert win32_process._query_command(1234) == (None, True)
    # A refusal has no size to ask for: the refusal itself is the answer.
    assert fake.calls == 1


# --------------------------------------------------------------- the listeners

#: A recorded ``netstat -ano`` block: two IPv4 listeners, the same two on IPv6,
#: and one established outbound connection that is not a listener.
_RECORDED_NETSTAT = (
    "  Proto  Local Address          Foreign Address        State           PID\n"
    "  TCP    0.0.0.0:8082           0.0.0.0:0              LISTENING       35280\n"
    "  TCP    127.0.0.1:18777        0.0.0.0:0              LISTENING       4242\n"
    "  TCP    [::]:8082              [::]:0                 LISTENING       35280\n"
    "  TCP    [::1]:18777            [::]:0                 LISTENING       4242\n"
    "  TCP    192.168.1.5:51234      166.117.181.48:443     ESTABLISHED     63484\n"
)


def test_the_recorded_netstat_corpus_keeps_its_exact_endpoints() -> None:
    assert mcc_processes._listening_endpoints_from(_RECORDED_NETSTAT) == frozenset(
        {(8082, 35280), (18777, 4242)}
    )


def test_both_families_are_required(monkeypatch) -> None:
    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", True)
    monkeypatch.setattr(
        win32_process,
        "_listener_rows",
        lambda family, stride, offset: (
            [(8082, 42)] if family == win32_process.AF_INET else None
        ),
    )
    # IPv6 could not be read: the answer is "undetermined", never a half table.
    assert win32_process.listening_endpoints() is None


def test_both_families_are_merged(monkeypatch) -> None:
    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", True)
    monkeypatch.setattr(
        win32_process,
        "_listener_rows",
        lambda family, stride, offset: (
            [(8082, 42)]
            if family == win32_process.AF_INET
            else [(8082, 42), (9000, 43)]
        ),
    )
    assert win32_process.listening_endpoints() == frozenset({(8082, 42), (9000, 43)})


def test_the_socket_table_sizing_retries_are_bounded(monkeypatch) -> None:
    """A growing table is retried; a broken one is None, never a hang."""

    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", True)
    calls: list[int] = []

    class _Fake:
        @staticmethod
        def GetExtendedTcpTable(buffer, size_ref, order, family, table_class, reserved):
            calls.append(1)
            return win32_process.ERROR_INSUFFICIENT_BUFFER

    monkeypatch.setattr(win32_process, "_iphlpapi", _Fake())
    assert win32_process._listener_rows(2, 24, 8) is None
    assert len(calls) == 1 + win32_process._TABLE_ATTEMPTS


# ---------------------------------------------------------------- the callers


def test_scan_maps_the_native_table_onto_process_facts(monkeypatch) -> None:
    monkeypatch.setattr(mcc_processes, "_WINDOWS", True)
    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", True)
    monkeypatch.setattr(
        win32_process,
        "process_table",
        lambda: [
            NativeProcess(
                pid=5,
                parent_pid=4,
                image="python.exe",
                executable=r"C:\x\python.exe",
                command="python -m my_claude_code.cli.entrypoints",
                started_at=1234.5,
                command_unreadable=False,
            )
        ],
    )

    facts = mcc_processes.scan_processes()

    assert facts == [
        mcc_processes.ProcessFacts(
            pid=5,
            parent_pid=4,
            image="python.exe",
            executable=r"C:\x\python.exe",
            command="python -m my_claude_code.cli.entrypoints",
            started_at=1234.5,
        )
    ]


def test_scan_answers_nothing_rather_than_wmi(monkeypatch) -> None:
    """Q7: no WMI, ever. A table that could not be read is ``[]``."""

    monkeypatch.setattr(mcc_processes, "_WINDOWS", True)
    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", True)
    monkeypatch.setattr(win32_process, "process_table", lambda: None)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: pytest.fail("the scan must never spawn WMI again"),
    )

    assert mcc_processes.scan_processes() == []


def test_a_stand_down_module_spawns_nothing_either(monkeypatch) -> None:
    monkeypatch.setattr(mcc_processes, "_WINDOWS", True)
    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", False)
    monkeypatch.setattr(
        win32_process, "process_table", lambda: pytest.fail("stood down")
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: pytest.fail("the scan must never spawn WMI again"),
    )

    assert mcc_processes.scan_processes() == []


def test_liveness_maps_unknown_to_alive(monkeypatch) -> None:
    monkeypatch.setattr(mcc_processes, "_WINDOWS", True)
    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", True)
    monkeypatch.setattr(win32_process, "process_alive", lambda pid: True)
    assert mcc_processes.process_is_alive(1) is True
    monkeypatch.setattr(win32_process, "process_alive", lambda pid: False)
    assert mcc_processes.process_is_alive(1) is False
    monkeypatch.setattr(win32_process, "process_alive", lambda pid: None)
    assert mcc_processes.process_is_alive(1) is True


def test_the_native_listeners_need_no_fallback(monkeypatch) -> None:
    monkeypatch.setattr(mcc_processes, "_WINDOWS", True)
    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", True)
    monkeypatch.setattr(
        win32_process, "listening_endpoints", lambda: frozenset({(8082, 42)})
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: pytest.fail("netstat must not run when the table answers"),
    )

    assert mcc_processes.listening_endpoints() == frozenset({(8082, 42)})


def test_the_one_allowed_fallback_is_one_netstat(monkeypatch) -> None:
    """Q7: only when the socket table cannot be read, and only ``netstat``."""

    monkeypatch.setattr(mcc_processes, "_WINDOWS", True)
    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", True)
    monkeypatch.setattr(win32_process, "listening_endpoints", lambda: None)
    monkeypatch.setattr(mcc_processes, "_NETSTAT_FALLBACK_LOGGED", False)
    commands: list[list[str]] = []

    class _Completed:
        returncode = 0
        stdout = (
            "  Proto  Local Address    Foreign Address   State      PID\n"
            "  TCP    0.0.0.0:8082     0.0.0.0:0         LISTENING  4242\n"
            "  TCP    [::]:9000        [::]:0            LISTENING  4243\n"
        )

    def run(command, *args, **kwargs):
        commands.append(list(command))
        return _Completed()

    monkeypatch.setattr(subprocess, "run", run)

    found = mcc_processes.listening_endpoints()

    assert found == frozenset({(8082, 4242), (9000, 4243)})
    assert commands == [["netstat", "-ano"]]
    assert mcc_processes._NETSTAT_FALLBACK_LOGGED is True


def test_a_failed_fallback_is_the_old_empty_answer(monkeypatch) -> None:
    monkeypatch.setattr(mcc_processes, "_WINDOWS", True)
    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", True)
    monkeypatch.setattr(win32_process, "listening_endpoints", lambda: None)
    monkeypatch.setattr(mcc_processes, "_NETSTAT_FALLBACK_LOGGED", True)
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(OSError("no netstat"))
    )

    assert mcc_processes.listening_endpoints() == frozenset()


def test_identify_process_maps_the_native_identity(monkeypatch) -> None:
    monkeypatch.setattr(port_takeover, "_WINDOWS", True)
    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", True)
    monkeypatch.setattr(
        win32_process,
        "process_identity",
        lambda pid: NativeProcess(
            pid=pid,
            parent_pid=None,
            image="python.exe",
            executable=r"C:\x\python.exe",
            command='"C:\\x\\python.exe" "C:\\x\\mcc-server.exe"',
        ),
    )

    identity = port_takeover.identify_process(1234)

    assert identity.pid == 1234
    assert identity.image == "python.exe"
    assert "mcc-server" in (identity.command or "")
    assert identity.is_mcc is True


def test_identify_process_stands_down_without_spawning(monkeypatch) -> None:
    monkeypatch.setattr(port_takeover, "_WINDOWS", True)
    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", False)
    monkeypatch.setattr(
        win32_process, "process_identity", lambda pid: pytest.fail("stood down")
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: pytest.fail("no WMI, no tasklist, nothing"),
    )

    identity = port_takeover.identify_process(1234)

    assert (identity.image, identity.command) == (None, None)
    assert identity.is_mcc is False


# ---------------------- command_readable: read / failed read / could not open


def _native_identity(monkeypatch, answer) -> None:
    monkeypatch.setattr(port_takeover, "_WINDOWS", True)
    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", True)
    monkeypatch.setattr(win32_process, "process_identity", lambda pid: answer)


def test_identify_process_reports_a_read_command_line_as_readable(monkeypatch) -> None:
    _native_identity(
        monkeypatch,
        NativeProcess(
            pid=1234,
            parent_pid=None,
            image="python.exe",
            executable=r"C:\x\python.exe",
            command='"C:\\x\\python.exe" -m my_claude_code.cli.entrypoints',
        ),
    )

    identity = port_takeover.identify_process(1234)

    assert identity.command_readable is True
    assert identity.is_mcc is True


def test_identify_process_reads_an_empty_command_line_as_readable(monkeypatch) -> None:
    """Read and empty is a read, not "cannot tell" (W1's opened-path shape)."""

    _native_identity(
        monkeypatch, NativeProcess(pid=1234, parent_pid=None, image="python.exe")
    )

    identity = port_takeover.identify_process(1234)

    assert identity.command is None
    assert identity.command_readable is True


def test_identify_process_marks_a_failed_read_unreadable(monkeypatch) -> None:
    """The process was opened and the class-60 read failed."""

    _native_identity(
        monkeypatch,
        NativeProcess(
            pid=1234,
            parent_pid=None,
            image="python.exe",
            executable=r"C:\x\python.exe",
            command_unreadable=True,
        ),
    )

    identity = port_takeover.identify_process(1234)

    assert identity.command is None
    assert identity.command_readable is False
    # The conservative stop decision does not change: unknown is not ours.
    assert identity.is_mcc is False


def test_identify_process_marks_an_unopenable_process_unreadable(monkeypatch) -> None:
    """Handle denial: the process exists (Toolhelp names it) but no read ran.

    W1's ``command_unreadable`` is deliberately false here ("there was no read
    to fail"), so the mapping must not treat its complement as "readable".
    """

    _native_identity(
        monkeypatch,
        NativeProcess(pid=1234, parent_pid=4, image="python.exe"),
    )

    identity = port_takeover.identify_process(1234)

    assert identity.image == "python.exe"
    assert identity.command_readable is False


def test_identify_process_marks_a_missing_pid_unreadable(monkeypatch) -> None:
    _native_identity(monkeypatch, None)

    identity = port_takeover.identify_process(1234)

    assert (identity.image, identity.command) == (None, None)
    assert identity.command_readable is False


# ------------------------------------------------------- live, Windows only


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows native path")
def test_the_windows_paths_spawn_no_process_at_all(monkeypatch) -> None:
    """Contract W: scan, identify, listeners and liveness spawn nothing.

    Stronger than the branch's "every spawn is mcc-cli" assertion: there is no
    spawn, so there is no WMI, no PowerShell and no tasklist on these paths.
    """

    calls: list[str] = []

    def spy(*args, **kwargs):
        calls.append(str(args[0] if args else kwargs))
        raise AssertionError("a process was spawned on a native Windows path")

    monkeypatch.setattr(subprocess, "run", spy)
    monkeypatch.setattr(subprocess, "Popen", spy)

    facts = mcc_processes.scan_processes()
    assert facts, "the real machine must have processes"
    self_identity = port_takeover.identify_process(os.getpid())
    assert self_identity.image == "python.exe"
    assert self_identity.command, "class 60 must read our own command line"
    endpoints = mcc_processes.listening_endpoints()
    assert endpoints is not None, "the socket table must be readable here"
    assert mcc_processes.process_is_alive(os.getpid()) is True

    assert calls == []


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows native path")
def test_pid_zero_liveness_is_documented_and_false() -> None:
    """The idle pseudo-process is unopenable: False, without a call volume."""

    assert win32_process.process_alive(0) is False
    assert win32_process.process_alive(-1) is False
    assert win32_process.process_alive(os.getpid()) is True
    assert win32_process.process_alive(0x7FFFFFF0) is False
