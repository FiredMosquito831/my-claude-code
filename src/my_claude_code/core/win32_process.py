"""Windows process facts without WMI: Toolhelp32, class 60, GetExtendedTcpTable.

Until 8.86.26 the Python runtime asked the WMI provider for process facts in
two places: the bulk table (``core.mcc_processes``: ``Get-CimInstance
Win32_Process``, a 20 s bound) and one pid's command line
(``cli.port_takeover``: ``Get-CimInstance ... -Filter 'ProcessId=N'``, 5 s).
The provider is a service; when it stalls, either call costs the whole bound
and the 10-second desktop status path pays it again on the next tick. On this
machine the provider's own event log recorded 175 cancelled
``Win32_Process`` enumerations in two hours -- the query shape MCC sends.

Everything here is a kernel call through ``ctypes``, so there is no provider,
no child process, no console and no PATH lookup to stall behind:

* ``CreateToolhelp32Snapshot`` / ``Process32FirstW`` / ``Process32NextW`` --
  pid, parent pid and the image name ``tasklist`` and WMI both print;
* ``OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)`` per pid, then
  ``QueryFullProcessImageNameW`` (a 32768-unit buffer, retried once with a
  larger one on ``ERROR_INSUFFICIENT_BUFFER`` -- the fixed-1024 bug is not
  reproduced), ``GetProcessTimes`` at 100 ns and
  ``NtQueryInformationProcess(ProcessCommandLineInformation = 60)``;
* ``GetExtendedTcpTable`` with ``TCP_TABLE_OWNER_PID_LISTENER`` for IPv4 and
  IPv6 -- both, or "undetermined" (never a silently dropped family);
* ``OpenProcess`` + ``GetExitCodeProcess`` for liveness.

Every call is read-only. Nothing here opens with ``PROCESS_VM_READ``, reads a
PEB offset, walks a remote address space, signals a process or spawns one. The
measured cost of the whole table is ~44 ms for ~400 processes, one port lookup
~0.5 ms and one liveness check ~5 us.

**Command lines.** Class 60 is the primary route and needs only
``PROCESS_QUERY_LIMITED_INFORMATION``. It answered for 299 of 301 openable
processes on the measuring machine, including 8 whose command line WMI
returned ``$null`` for. The PEB fallback the Rust branch uses was measured on
the same run and added nothing (2 attempts, 0 successes) while requiring
``PROCESS_VM_READ`` and hard-coded offsets, so it is deliberately **not** here:
an unreadable command line is ``None`` with ``command_unreadable=True``, which
is the fact W5 needs and which no decision reads as "ours".

**Liveness and pid 0.** ``pid 0`` is the System Idle pseudo-process; it cannot
be opened (``OpenProcess`` fails with ``ERROR_INVALID_PARAMETER`` 87, the same
error a dead pid gives) and there is nothing to signal. This module therefore
returns ``False`` for it without a call. No production caller asks about pid
0; the old ``tasklist`` substring test said ``True`` because ``"0"`` occurs
somewhere in every tasklist output. ``pid 4`` (System) opens with
``ERROR_ACCESS_DENIED`` and is ``True`` -- it exists.

**The seam.** :data:`_NATIVE_AVAILABLE` and the four entry points
(:func:`process_table`, :func:`process_identity`, :func:`listening_endpoints`,
:func:`process_alive`) are module attributes on purpose: callers look them up
at call time, so a test can stand the native path down
(``_NATIVE_AVAILABLE = False``) or answer for it without touching this
machine's real kernel tables. On a non-Windows host the module imports
cleanly, ``_NATIVE_AVAILABLE`` is ``False`` and every entry point answers
"cannot tell" (``None``).

**Fallback policy (Q7).** There is none to WMI, ever. The caller's only
fallback is one bounded ``netstat -ano`` when the socket table cannot be read
(``listening_endpoints() is None``), and nothing at all everywhere else.
"""

import ctypes
import sys
from dataclasses import dataclass
from typing import Any

# ----------------------------------------------------------------- constants

#: ``TH32CS_SNAPPROCESS`` -- every process on the machine.
TH32CS_SNAPPROCESS = 0x00000002

#: Enough to read an image path, nothing more (never ``PROCESS_VM_READ``).
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

ERROR_INSUFFICIENT_BUFFER = 122
ERROR_INVALID_PARAMETER = 87
ERROR_ACCESS_DENIED = 5

AF_INET = 2
AF_INET6 = 23
TCP_TABLE_OWNER_PID_LISTENER = 3

#: ``STATUS_INFO_LENGTH_MISMATCH`` -- the size query's expected answer.
STATUS_INFO_LENGTH_MISMATCH = 0xC0000004

#: ``ProcessCommandLineInformation``, the class that needs no ``PROCESS_VM_READ``.
PROCESS_COMMAND_LINE_INFORMATION = 60

#: 1970-01-01 as a FILETIME, in 100 ns ticks.
FILETIME_EPOCH_DELTA = 116444736000000000
TICKS_PER_SECOND = 10_000_000.0

INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
STILL_ACTIVE = 259

#: The measured maximum Win32 path is under 32768 UTF-16 units; the investigation
#: found the Rust branch's fixed 1024-unit buffer turns a long path into ``None``.
_IMAGE_BUFFER_UNITS = 32768
_IMAGE_RETRY_UNITS = 65536

#: A listener table can grow between the size query and the read; bound the retry.
_TABLE_ATTEMPTS = 3

_V6_ROW_STRIDE = 56
_V4_ROW_STRIDE = 24
_V4_PORT_OFFSET = 8
_V6_PORT_OFFSET = 20

#: ``UNICODE_STRING``: Length (2) + MaximumLength (2), then the pointer, aligned.
_POINTER_SIZE = ctypes.sizeof(ctypes.c_void_p)
_POINTER_OFFSET = 8 if _POINTER_SIZE == 8 else 4


# ------------------------------------------------------------------- structs


class _FILETIME(ctypes.Structure):
    _fields_ = [
        ("dwLowDateTime", ctypes.c_uint32),
        ("dwHighDateTime", ctypes.c_uint32),
    ]


class _PROCESSENTRY32W(ctypes.Structure):
    """``tagPROCESSENTRY32W``: 568 bytes on x64 (measured)."""

    _fields_ = [
        ("dwSize", ctypes.c_uint32),
        ("cntUsage", ctypes.c_uint32),
        ("th32ProcessID", ctypes.c_uint32),
        ("th32DefaultHeapID", ctypes.c_void_p),
        ("th32ModuleID", ctypes.c_uint32),
        ("cntThreads", ctypes.c_uint32),
        ("th32ParentProcessID", ctypes.c_uint32),
        ("pcPriClassBase", ctypes.c_int32),
        ("dwFlags", ctypes.c_uint32),
        ("szExeFile", ctypes.c_wchar * 260),
    ]


class _MIB_TCPROW_OWNER_PID(ctypes.Structure):
    """``MIB_TCPROW_OWNER_PID``: 24 bytes (measured)."""

    _fields_ = [
        ("dwState", ctypes.c_uint32),
        ("dwLocalAddr", ctypes.c_uint32),
        ("dwLocalPort", ctypes.c_uint32),
        ("dwRemoteAddr", ctypes.c_uint32),
        ("dwRemotePort", ctypes.c_uint32),
        ("dwOwningPid", ctypes.c_uint32),
    ]


_ROW_STRIDE = ctypes.sizeof(_MIB_TCPROW_OWNER_PID)


# ------------------------------------------------------------------ bindings


def _bind_windows_dlls() -> tuple[Any, Any, Any] | None:
    """Load and type the three DLLs, or ``None`` off Windows / on failure."""

    if sys.platform != "win32":
        return None
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        ntdll = ctypes.WinDLL("ntdll")
        iphlpapi = ctypes.WinDLL("iphlpapi", use_last_error=True)
    except OSError:
        return None

    kernel32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    kernel32.CreateToolhelp32Snapshot.argtypes = (ctypes.c_uint32, ctypes.c_uint32)
    kernel32.Process32FirstW.restype = ctypes.c_int
    kernel32.Process32FirstW.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(_PROCESSENTRY32W),
    )
    kernel32.Process32NextW.restype = ctypes.c_int
    kernel32.Process32NextW.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(_PROCESSENTRY32W),
    )
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.OpenProcess.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32)
    kernel32.QueryFullProcessImageNameW.restype = ctypes.c_int
    kernel32.QueryFullProcessImageNameW.argtypes = (
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_wchar_p,
        ctypes.POINTER(ctypes.c_uint32),
    )
    kernel32.GetProcessTimes.restype = ctypes.c_int
    kernel32.GetProcessTimes.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(_FILETIME),
        ctypes.POINTER(_FILETIME),
        ctypes.POINTER(_FILETIME),
        ctypes.POINTER(_FILETIME),
    )
    kernel32.GetExitCodeProcess.restype = ctypes.c_int
    kernel32.GetExitCodeProcess.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
    )
    kernel32.CloseHandle.restype = ctypes.c_int
    kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)

    ntdll.NtQueryInformationProcess.restype = ctypes.c_int32
    ntdll.NtQueryInformationProcess.argtypes = (
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    )

    iphlpapi.GetExtendedTcpTable.restype = ctypes.c_uint32
    iphlpapi.GetExtendedTcpTable.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint32,
    )
    return kernel32, ntdll, iphlpapi


_BINDINGS = _bind_windows_dlls()
_kernel32: Any = _BINDINGS[0] if _BINDINGS is not None else None
_ntdll: Any = _BINDINGS[1] if _BINDINGS is not None else None
_iphlpapi: Any = _BINDINGS[2] if _BINDINGS is not None else None

#: False off Windows, and false when a test has stood the native path down.
#: Callers read this module attribute at call time.
_NATIVE_AVAILABLE = _BINDINGS is not None


# ---------------------------------------------------------------------- data


@dataclass(frozen=True, slots=True)
class NativeProcess:
    """What the kernel says about one process. Read-only."""

    pid: int
    #: ``None`` when the snapshot gave no parent (never in practice; the field
    #: is optional so a partial row is representable).
    parent_pid: int | None = None
    #: ``PROCESSENTRY32W.szExeFile``, exactly the name tasklist/WMI print.
    image: str | None = None
    #: ``QueryFullProcessImageNameW``: the *resolved* path, not the one the
    #: process was started through (a measured, benign divergence from WMI).
    executable: str | None = None
    #: Class 60's command line, normalised as ``_WINDOWS_SCAN_SCRIPT`` did
    #: (``\\r``/``\\n``/``\\t`` -> space, stripped).
    command: str | None = None
    #: ``GetProcessTimes`` creation time as a Unix epoch, at 100 ns.
    started_at: float | None = None
    #: True iff the process was opened and the command-line read failed.
    #: False when it was read (including "read and empty") and false when the
    #: process could not be opened at all (there was no read to fail).
    command_unreadable: bool = False


# ------------------------------------------------------------- kernel calls


def _open_process(
    pid: int, access: int = PROCESS_QUERY_LIMITED_INFORMATION
) -> int | None:
    if _kernel32 is None:
        return None
    handle = _kernel32.OpenProcess(access, 0, pid)
    return int(handle) if handle else None


def _close_handle(handle: int) -> None:
    _kernel32.CloseHandle(handle)


def _toolhelp_rows() -> list[tuple[int, int, str | None]] | None:
    """The whole process table, or ``None`` when it cannot be read."""

    if _kernel32 is None:
        return None
    snapshot = _kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if snapshot in (None, 0, INVALID_HANDLE_VALUE):
        return None
    rows: list[tuple[int, int, str | None]] = []
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        if not _kernel32.Process32FirstW(snapshot, ctypes.byref(entry)):
            # Measured on this machine: an empty walk is ``ERROR_NO_MORE_FILES``
            # and today's ``_scan_windows`` answered ``[]`` for it.
            return rows
        while True:
            rows.append(
                (
                    int(entry.th32ProcessID),
                    int(entry.th32ParentProcessID),
                    entry.szExeFile or None,
                )
            )
            entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
            if not _kernel32.Process32NextW(snapshot, ctypes.byref(entry)):
                break
    finally:
        _close_handle(snapshot)
    return rows


def _query_image(handle: int) -> str | None:
    """The resolved image path: 32768 units, one larger retry on error 122."""

    for units in (_IMAGE_BUFFER_UNITS, _IMAGE_RETRY_UNITS):
        buffer = ctypes.create_unicode_buffer(units)
        length = ctypes.c_uint32(units)
        ok = _kernel32.QueryFullProcessImageNameW(
            handle, 0, buffer, ctypes.byref(length)
        )
        if ok:
            return buffer.value or None
        if ctypes.get_last_error() != ERROR_INSUFFICIENT_BUFFER:
            return None
    return None


def _query_started_at(handle: int) -> float | None:
    """``GetProcessTimes`` creation time as a Unix epoch, at 100 ns."""

    created = _FILETIME()
    exited = _FILETIME()
    kernel = _FILETIME()
    user = _FILETIME()
    ok = _kernel32.GetProcessTimes(
        handle,
        ctypes.byref(created),
        ctypes.byref(exited),
        ctypes.byref(kernel),
        ctypes.byref(user),
    )
    if not ok:
        return None
    ticks = (created.dwHighDateTime << 32) | created.dwLowDateTime
    if ticks < FILETIME_EPOCH_DELTA:
        return None
    return (ticks - FILETIME_EPOCH_DELTA) / TICKS_PER_SECOND


def _normalise(text: str) -> str | None:
    """The P1 normalisation: control whitespace becomes a space, then strip."""

    return text.replace("\r", " ").replace("\n", " ").replace("\t", " ").strip() or None


def _query_command(handle: int) -> tuple[str | None, bool]:
    """Class 60: ``(command, command_unreadable)``.

    The buffer receives a ``UNICODE_STRING`` whose ``Buffer`` points into the
    same allocation, followed by the string itself.
    """

    needed = ctypes.c_uint32(0)
    status = _ntdll.NtQueryInformationProcess(
        handle,
        PROCESS_COMMAND_LINE_INFORMATION,
        None,
        0,
        ctypes.byref(needed),
    )
    if status < 0 and (status & 0xFFFFFFFF) != STATUS_INFO_LENGTH_MISMATCH:
        # A refusal (measured: 0xC000010A for two protected processes) has no
        # size to ask for; the read failed.
        return None, True
    size = max(int(needed.value), 16)
    buffer = ctypes.create_string_buffer(size)
    written = ctypes.c_uint32(0)
    status = _ntdll.NtQueryInformationProcess(
        handle,
        PROCESS_COMMAND_LINE_INFORMATION,
        buffer,
        size,
        ctypes.byref(written),
    )
    if status < 0:
        return None, True
    length = int.from_bytes(buffer.raw[0:2], "little")
    if not length:
        # A successful read with nothing to read is readable, not unreadable.
        return None, False
    pointer = int.from_bytes(
        buffer.raw[_POINTER_OFFSET : _POINTER_OFFSET + _POINTER_SIZE], "little"
    )
    if not pointer:
        return None, True
    # A command line is a C string: WMI's ``CommandLine`` ends at the first
    # NUL. Class 60 can answer a longer ``UNICODE_STRING`` (measured on the
    # release runner: ``wmiprvse.exe\0-secured\0-Embedding``); that tail is
    # past the terminator and is not part of the command.
    text = ctypes.wstring_at(pointer, length // 2).split("\x00", 1)[0]
    return _normalise(text), False


def _listener_rows(
    family: int, stride: int, port_offset: int
) -> list[tuple[int, int]] | None:
    """Listening ``(port, pid)`` rows of one address family, or ``None``."""

    if _iphlpapi is None:
        return None
    size = ctypes.c_uint32(0)
    status = _iphlpapi.GetExtendedTcpTable(
        None,
        ctypes.byref(size),
        0,
        family,
        TCP_TABLE_OWNER_PID_LISTENER,
        0,
    )
    if status == 0 and size.value == 0:
        return []
    if status != ERROR_INSUFFICIENT_BUFFER:
        return None
    for _attempt in range(_TABLE_ATTEMPTS):
        buffer = ctypes.create_string_buffer(size.value)
        status = _iphlpapi.GetExtendedTcpTable(
            buffer,
            ctypes.byref(size),
            0,
            family,
            TCP_TABLE_OWNER_PID_LISTENER,
            0,
        )
        if status == ERROR_INSUFFICIENT_BUFFER:
            # The table grew between the sizing call and this one; ``size`` is
            # updated, so the next attempt has a buffer that fits.
            continue
        if status != 0:
            return None
        raw = buffer.raw
        count = int.from_bytes(raw[0:4], "little")
        rows: list[tuple[int, int]] = []
        for index in range(count):
            start = 4 + index * stride
            row = raw[start : start + stride]
            if len(row) < stride:
                return None
            # The port is stored in network byte order inside a DWORD.
            raw_port = int.from_bytes(row[port_offset : port_offset + 4], "little")
            port = ((raw_port & 0xFF) << 8) | ((raw_port >> 8) & 0xFF)
            pid = int.from_bytes(row[stride - 4 : stride], "little")
            rows.append((port, pid))
        return rows
    return None


# ------------------------------------------------------------------ the seam


def process_table() -> list[NativeProcess] | None:
    """Every process, enriched. ``None`` = the table could not be read.

    The rows keep Toolhelp's image and parent id even when the process cannot
    be opened for enrichment (measured: 105 of 408 on the investigating
    machine); the enrichment fields are then ``None``, which is the shape
    today's access-denied answers already had.
    """

    if not _NATIVE_AVAILABLE:
        return None
    rows = _toolhelp_rows()
    if rows is None:
        return None
    table: list[NativeProcess] = []
    for pid, parent_pid, image in rows:
        handle = _open_process(pid)
        if handle is None:
            table.append(NativeProcess(pid=pid, parent_pid=parent_pid, image=image))
            continue
        try:
            executable = _query_image(handle)
            started_at = _query_started_at(handle)
            command, command_unreadable = _query_command(handle)
        finally:
            _close_handle(handle)
        table.append(
            NativeProcess(
                pid=pid,
                parent_pid=parent_pid,
                image=image,
                executable=executable,
                command=command,
                started_at=started_at,
                command_unreadable=command_unreadable,
            )
        )
    return table


def _toolhelp_row(pid: int) -> tuple[int, int, str | None] | None:
    """One pid's ``(pid, parent_pid, image)`` from a fresh snapshot, or None.

    The one-pid path uses this only when ``OpenProcess`` was refused: an
    elevated process (or ``System``/``Registry``) cannot be opened by a
    non-elevated caller, and the old ``tasklist`` answer still named it. Losing
    that name would turn a positively identified MCC image into "an
    unidentified process", which is a decision regression dressed as a speedup.
    """

    rows = _toolhelp_rows()
    if rows is None:
        return None
    for row_pid, parent_pid, image in rows:
        if row_pid == pid:
            return row_pid, parent_pid, image
    return None


def process_identity(pid: int) -> NativeProcess | None:
    """One pid's facts. ``None`` = the pid is not on the machine at all.

    An unopenable pid (access denied, or the idle/System pseudo-processes) is
    still described by the Toolhelp row -- the same image name ``tasklist``
    printed -- with the command ``None`` because there was no handle to read it
    from.
    """

    if not _NATIVE_AVAILABLE or pid < 0:
        return None
    handle = _open_process(pid)
    if handle is None:
        row = _toolhelp_row(pid)
        if row is None:
            return None
        _, parent_pid, image = row
        return NativeProcess(pid=pid, parent_pid=parent_pid, image=image)
    try:
        executable = _query_image(handle)
        started_at = _query_started_at(handle)
        command, command_unreadable = _query_command(handle)
    finally:
        _close_handle(handle)
    return NativeProcess(
        pid=pid,
        parent_pid=None,
        image=_image_name(executable),
        executable=executable,
        command=command,
        started_at=started_at,
        command_unreadable=command_unreadable,
    )


def _image_name(executable: str | None) -> str | None:
    """The basename tasklist would print, from the resolved path."""

    if not executable:
        return None
    return executable.replace("/", "\\").rsplit("\\", 1)[-1] or None


def listening_endpoints() -> frozenset[tuple[int, int]] | None:
    """Every listening ``(port, pid)`` from both families, or ``None``.

    ``None`` means the socket table could not be read as a whole: if either
    family fails, no answer is given at all. A half-table silently dropping
    IPv6 is exactly the class of bug this contract exists to prevent.
    """

    if not _NATIVE_AVAILABLE:
        return None
    ipv4 = _listener_rows(AF_INET, _ROW_STRIDE, _V4_PORT_OFFSET)
    ipv6 = _listener_rows(AF_INET6, _V6_ROW_STRIDE, _V6_PORT_OFFSET)
    if ipv4 is None or ipv6 is None:
        return None
    return frozenset(ipv4) | frozenset(ipv6)


def process_alive(pid: int) -> bool | None:
    """Whether ``pid`` exists. ``None`` = cannot tell (every caller says alive).

    ``pid 0`` is the System Idle pseudo-process: unopenable, unsignalable and
    asked about by no production caller, so it is ``False`` without a call.
    ``OpenProcess`` failing with ``ERROR_INVALID_PARAMETER`` is a dead pid
    (measured); ``ERROR_ACCESS_DENIED`` is one that exists but cannot be
    opened, which is alive; anything else is unknown.
    """

    if not _NATIVE_AVAILABLE:
        return None
    if pid <= 0:
        return False
    handle = _kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid)
    if not handle:
        error = ctypes.get_last_error()
        if error == ERROR_INVALID_PARAMETER:
            return False
        if error == ERROR_ACCESS_DENIED:
            return True
        return None
    try:
        code = ctypes.c_uint32(0)
        if not _kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return None
        return code.value == STILL_ACTIVE
    finally:
        _close_handle(handle)
