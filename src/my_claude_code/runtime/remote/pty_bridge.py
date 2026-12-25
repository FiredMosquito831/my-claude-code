"""Cross-platform interactive PTY bridge (Windows ctypes ConPTY + POSIX pty)."""

import asyncio
import contextlib
import ctypes
import os
import subprocess
import sys
import threading
from collections import deque
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from loguru import logger

from my_claude_code.application.remote_ports import PtySubscriberOverflow

if sys.platform != "win32":
    import fcntl
    import pty
    import signal
    import struct
    import termios

_SCROLLBACK_MAX_BYTES = 256 * 1024
_READ_CHUNK_SIZE = 4096

#: F-MEM-4: one attached terminal viewer's output queue is bounded by chunks.
#: The PTY reader produces ``_READ_CHUNK_SIZE`` chunks; 1,024 of them is about
#: 4 MiB of headroom (far more than a live terminal needs to keep up) and
#: finite where the queue used to be unbounded. A viewer that falls further
#: behind is NEVER silently truncated: its stream ends with
#: ``PtySubscriberOverflow`` (carrying the undelivered byte count), the overflow
#: is counted and logged, and the client can reconnect to replay scrollback.
_SUBSCRIBER_QUEUE_MAX_CHUNKS = 1024


class _Subscriber:
    """One attached viewer: a bounded chunk queue and its overflow state."""

    __slots__ = (
        "dropped_bytes",
        "dropped_from_seq",
        "dropped_to_seq",
        "finished",
        "overflowed",
        "queue",
    )

    def __init__(self, max_chunks: int) -> None:
        self.queue: asyncio.Queue[tuple[int | None, bytes] | None] = asyncio.Queue(
            maxsize=max_chunks
        )
        self.overflowed = False
        self.finished = False
        self.dropped_bytes = 0
        #: R19: the exact half-open chunk-sequence range this subscriber never
        #: received, when every dropped item carried a sequence number.
        self.dropped_from_seq: int | None = None
        self.dropped_to_seq: int | None = None


@dataclass(frozen=True, slots=True)
class PtySequenceGap:
    """A range of chunk sequences that is no longer retained for replay (R19)."""

    from_seq: int
    to_seq: int

    @property
    def lost_chunks(self) -> int:
        return max(0, self.to_seq - self.from_seq)


class PtySubscribers:
    """Bounded per-subscriber output queues for one PTY, with explicit overflow.

    Shared by ``PtySession`` (the reader thread posts to the loop) and
    ``SidecarPtyClient`` (its reader runs on the loop). Registration is guarded
    by a thread lock; ``deliver``/``offer``/``finish``/``mark_overflowed``/
    ``stream`` run on the owner's loop. Every queued item is ``(seq, chunk)``
    (``seq`` is ``None`` on paths that carry no sequence information, such as
    an old sidecar server's frames); ``stream`` yields the bytes unchanged and
    ``stream_sequenced`` yields the paired ``(seq, bytes)``.
    """

    def __init__(self, *, max_chunks: int = _SUBSCRIBER_QUEUE_MAX_CHUNKS) -> None:
        self._lock = threading.Lock()
        self._subs: set[_Subscriber] = set()
        self._max_chunks = max(1, int(max_chunks))
        #: A viewer's chunks refused because its queue was full (each counted
        #: once as an overflow event when it first happens, plus its bytes).
        self.overflow_events = 0
        self.overflow_bytes = 0

    def register(self) -> _Subscriber:
        sub = _Subscriber(self._max_chunks)
        with self._lock:
            self._subs.add(sub)
        return sub

    def discard(self, sub: _Subscriber) -> None:
        with self._lock:
            self._subs.discard(sub)

    def _snapshot(self) -> list[_Subscriber]:
        with self._lock:
            return list(self._subs)

    def _record_drop(self, sub: _Subscriber, size: int, seq: int | None) -> None:
        sub.dropped_bytes += size
        self.overflow_bytes += size
        if seq is not None:
            if sub.dropped_from_seq is None:
                sub.dropped_from_seq = seq
            if sub.dropped_to_seq is None or seq + 1 > sub.dropped_to_seq:
                sub.dropped_to_seq = seq + 1

    def deliver(
        self,
        recipients: Sequence[_Subscriber],
        chunk: bytes,
        seq: int | None = None,
    ) -> None:
        """Offer one chunk to the recipients chosen when it was emitted (on the loop)."""
        for sub in recipients:
            if sub.overflowed:
                self._record_drop(sub, len(chunk), seq)
                continue
            try:
                sub.queue.put_nowait((seq, chunk))
            except asyncio.QueueFull:
                sub.overflowed = True
                self.overflow_events += 1
                self._record_drop(sub, len(chunk), seq)
                logger.warning(
                    "PTY subscriber fell behind its {}-chunk queue; its terminal "
                    "stream ends with an explicit overflow after {} undelivered bytes",
                    self._max_chunks,
                    sub.dropped_bytes,
                )

    def offer(self, chunk: bytes, seq: int | None = None) -> None:
        """Offer one chunk to every live subscriber without blocking (on the loop)."""
        self.deliver(self._snapshot(), chunk, seq)

    def offer_to_healthy(self, chunk: bytes, seq: int | None = None) -> None:
        """Offer one chunk to the live subscribers that have not overflowed.

        PR558-C1: after a pump gap was reported, the viewers attached at that
        moment end with the gap and count nothing more as lost; the chunk that
        follows the gap is live for whoever subscribed since (their replay
        predates it), and must not be counted as a drop on the closing ones.
        """

        self.deliver(
            [sub for sub in self._snapshot() if not sub.overflowed], chunk, seq
        )

    def finish(self, recipients: Sequence[_Subscriber] | None = None) -> None:
        """Signal end-of-stream to every subscriber (best effort if a queue is full)."""
        targets = self._snapshot() if recipients is None else recipients
        for sub in targets:
            sub.finished = True
            with contextlib.suppress(asyncio.QueueFull):
                sub.queue.put_nowait(None)

    def mark_overflowed(
        self,
        dropped_bytes: int,
        *,
        from_seq: int | None = None,
        to_seq: int | None = None,
    ) -> None:
        """Tell every subscriber its stream lost bytes (e.g. an upstream sidecar gap)."""
        for sub in self._snapshot():
            if sub.overflowed:
                continue
            sub.overflowed = True
            sub.dropped_bytes += max(0, int(dropped_bytes))
            self.overflow_events += 1
            self.overflow_bytes += max(0, int(dropped_bytes))
            if from_seq is not None and (
                sub.dropped_from_seq is None or from_seq < sub.dropped_from_seq
            ):
                sub.dropped_from_seq = from_seq
            if to_seq is not None and (
                sub.dropped_to_seq is None or to_seq > sub.dropped_to_seq
            ):
                sub.dropped_to_seq = to_seq
            # Wake a viewer waiting on an empty queue so it sees the gap now.
            with contextlib.suppress(asyncio.QueueFull):
                sub.queue.put_nowait(None)

    def _overflow_error(self, sub: _Subscriber) -> PtySubscriberOverflow:
        return PtySubscriberOverflow(
            sub.dropped_bytes,
            from_seq=sub.dropped_from_seq,
            to_seq=sub.dropped_to_seq,
        )

    async def stream(self, sub: _Subscriber) -> AsyncGenerator[bytes]:
        """Yield a subscriber's queued chunks, then raise on any gap.

        Every chunk that did make it into the bounded queue is still delivered;
        once the queue is empty a flagged overflow raises
        ``PtySubscriberOverflow`` with the undelivered byte count (and lost
        chunk range when known), and a normal end returns. A gap is therefore
        never mistaken for a clean end.
        """
        try:
            while True:
                if sub.queue.empty():
                    if sub.overflowed:
                        raise self._overflow_error(sub)
                    if sub.finished:
                        return
                item = await sub.queue.get()
                if item is None:
                    if sub.overflowed:
                        raise self._overflow_error(sub)
                    return
                yield item[1]
        finally:
            self.discard(sub)

    async def stream_sequenced(
        self, sub: _Subscriber
    ) -> AsyncGenerator[tuple[int | None, bytes]]:
        """Like :meth:`stream`, but yields the ``(seq, chunk)`` pairs."""
        try:
            while True:
                if sub.queue.empty():
                    if sub.overflowed:
                        raise self._overflow_error(sub)
                    if sub.finished:
                        return
                item = await sub.queue.get()
                if item is None:
                    if sub.overflowed:
                        raise self._overflow_error(sub)
                    return
                yield item
        finally:
            self.discard(sub)


def win_exec_argv(argv: Sequence[str]) -> list[str]:
    """Wrap ``.cmd`` / ``.bat`` shims with ``cmd.exe /c`` for CreateProcess on Windows."""

    items = list(argv)
    if (
        sys.platform == "win32"
        and items
        and items[0].lower().endswith((".cmd", ".bat"))
    ):
        return ["cmd.exe", "/c", *items]
    return items


if sys.platform == "win32":
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE = 0x00020016
    _EXTENDED_STARTUPINFO_PRESENT = 0x00080000
    _CREATE_UNICODE_ENVIRONMENT = 0x00000400
    _INFINITE = 0xFFFFFFFF

    class _COORD(ctypes.Structure):
        _fields_ = [("X", ctypes.c_int16), ("Y", ctypes.c_int16)]

    class _SECURITY_ATTRIBUTES(ctypes.Structure):
        _fields_ = [
            ("nLength", wintypes.DWORD),
            ("lpSecurityDescriptor", wintypes.LPVOID),
            ("bInheritHandle", wintypes.BOOL),
        ]

    class _STARTUPINFOW(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("lpReserved", wintypes.LPWSTR),
            ("lpDesktop", wintypes.LPWSTR),
            ("lpTitle", wintypes.LPWSTR),
            ("dwX", wintypes.DWORD),
            ("dwY", wintypes.DWORD),
            ("dwXSize", wintypes.DWORD),
            ("dwYSize", wintypes.DWORD),
            ("dwXCountChars", wintypes.DWORD),
            ("dwYCountChars", wintypes.DWORD),
            ("dwFillAttribute", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("wShowWindow", wintypes.WORD),
            ("cbReserved2", wintypes.WORD),
            ("lpReserved2", ctypes.POINTER(ctypes.c_ubyte)),
            ("hStdInput", wintypes.HANDLE),
            ("hStdOutput", wintypes.HANDLE),
            ("hStdError", wintypes.HANDLE),
        ]

    class _STARTUPINFOEXW(ctypes.Structure):
        _fields_ = [
            ("StartupInfo", _STARTUPINFOW),
            ("lpAttributeList", wintypes.LPVOID),
        ]

    class _PROCESS_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("hProcess", wintypes.HANDLE),
            ("hThread", wintypes.HANDLE),
            ("dwProcessId", wintypes.DWORD),
            ("dwThreadId", wintypes.DWORD),
        ]

    _kernel32.CreatePipe.argtypes = [
        ctypes.POINTER(wintypes.HANDLE),
        ctypes.POINTER(wintypes.HANDLE),
        ctypes.POINTER(_SECURITY_ATTRIBUTES),
        wintypes.DWORD,
    ]
    _kernel32.CreatePipe.restype = wintypes.BOOL

    _kernel32.CreatePseudoConsole.argtypes = [
        _COORD,
        wintypes.HANDLE,
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    _kernel32.CreatePseudoConsole.restype = ctypes.c_long

    _kernel32.ResizePseudoConsole.argtypes = [wintypes.HANDLE, _COORD]
    _kernel32.ResizePseudoConsole.restype = ctypes.c_long

    _kernel32.ClosePseudoConsole.argtypes = [wintypes.HANDLE]
    _kernel32.ClosePseudoConsole.restype = None

    _kernel32.InitializeProcThreadAttributeList.argtypes = [
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    _kernel32.InitializeProcThreadAttributeList.restype = wintypes.BOOL

    _kernel32.UpdateProcThreadAttribute.argtypes = [
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.c_size_t,
        wintypes.LPVOID,
        ctypes.c_size_t,
        wintypes.LPVOID,
        wintypes.LPVOID,
    ]
    _kernel32.UpdateProcThreadAttribute.restype = wintypes.BOOL

    _kernel32.DeleteProcThreadAttributeList.argtypes = [wintypes.LPVOID]
    _kernel32.DeleteProcThreadAttributeList.restype = None

    _kernel32.CreateProcessW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.LPWSTR,
        ctypes.POINTER(_SECURITY_ATTRIBUTES),
        ctypes.POINTER(_SECURITY_ATTRIBUTES),
        wintypes.BOOL,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.LPCWSTR,
        ctypes.POINTER(_STARTUPINFOEXW),
        ctypes.POINTER(_PROCESS_INFORMATION),
    ]
    _kernel32.CreateProcessW.restype = wintypes.BOOL

    _kernel32.ReadFile.argtypes = [
        wintypes.HANDLE,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        wintypes.LPVOID,
    ]
    _kernel32.ReadFile.restype = wintypes.BOOL

    _kernel32.WriteFile.argtypes = [
        wintypes.HANDLE,
        wintypes.LPCVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        wintypes.LPVOID,
    ]
    _kernel32.WriteFile.restype = wintypes.BOOL

    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL

    _kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _kernel32.WaitForSingleObject.restype = wintypes.DWORD

    _kernel32.GetExitCodeProcess.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.DWORD),
    ]
    _kernel32.GetExitCodeProcess.restype = wintypes.BOOL

    _kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _kernel32.TerminateProcess.restype = wintypes.BOOL


def _build_win_env_block(env: Mapping[str, str]) -> ctypes.Array[ctypes.c_wchar]:
    pairs = [
        f"{k}={v}"
        for k, v in sorted(env.items())
        if "\x00" not in k and "\x00" not in v and "=" not in k
    ]
    block = "\x00".join(pairs) + "\x00\x00"
    return ctypes.create_unicode_buffer(block)


class PtySession:
    """Async cross-platform interactive PTY session with scrollback replay."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._pid: int | None = None
        self._closed = False
        self._exit_code: int | None = None
        self._on_exit: Callable[[int], None] | None = None
        self._scrollback: deque[tuple[int, bytes]] = deque()
        self._scrollback_bytes = 0
        #: R19: every emitted chunk carries a monotonic sequence number (1-based),
        #: so replay and live output share one cursor.
        self._next_seq = 1
        #: F-MEM-4: bounded per-viewer queues; see PtySubscribers.
        self._subscribers = PtySubscribers()
        self._lock = threading.Lock()
        self._reader_thread: threading.Thread | None = None
        self._waiter_thread: threading.Thread | None = None

        # Windows ConPTY handles
        self._hpc: Any = None
        self._in_write: Any = None
        self._out_read: Any = None
        self._h_process: Any = None

        # POSIX handles
        self._master_fd: int | None = None
        self._posix_proc: subprocess.Popen[bytes] | None = None

    @property
    def pid(self) -> int | None:
        return self._pid

    @property
    def exit_code(self) -> int | None:
        return self._exit_code

    def scrollback_bytes(self) -> bytes:
        with self._lock:
            return b"".join(chunk for _seq, chunk in self._scrollback)

    @property
    def next_seq(self) -> int:
        """The sequence number the next non-empty emitted chunk will carry."""

        with self._lock:
            return self._next_seq

    def _append_output(self, chunk: bytes) -> None:
        if not chunk:
            return
        with self._lock:
            seq = self._next_seq
            self._next_seq += 1
            self._scrollback.append((seq, chunk))
            self._scrollback_bytes += len(chunk)
            while self._scrollback_bytes > _SCROLLBACK_MAX_BYTES and self._scrollback:
                _dropped_seq, dropped = self._scrollback.popleft()
                self._scrollback_bytes -= len(dropped)
            # Recipients are chosen under the same lock as the scrollback append
            # and a subscriber's replay snapshot + registration: a viewer that
            # subscribes after this point gets the chunk only in its replay, and
            # one registered before it gets it only as live data (R13).
            recipients = self._subscribers._snapshot()
        loop = self._loop
        if loop is not None and not loop.is_closed():
            # Bounded queues and the overflow state live on the owner's loop.
            loop.call_soon_threadsafe(self._subscribers.deliver, recipients, chunk, seq)

    def _finish_subscribers(self) -> None:
        with self._lock:
            recipients = self._subscribers._snapshot()
            loop = self._loop
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(self._subscribers.finish, recipients)

    async def subscribe(self) -> AsyncGenerator[bytes]:
        with self._lock:
            initial = b"".join(chunk for _seq, chunk in self._scrollback)
            already_closed = self._closed
            sub = None if already_closed else self._subscribers.register()
        stream = self._subscribers.stream(sub) if sub is not None else None
        try:
            if initial:
                yield initial
            if already_closed or sub is None or stream is None:
                return
            async for item in stream:
                yield item
        finally:
            # R14: a viewer that closes at the first replay (before the inner
            # stream was ever entered) must still be discarded right here, not
            # only through the inner generator's finaliser.
            if stream is not None:
                with contextlib.suppress(Exception):
                    await stream.aclose()
            if sub is not None:
                self._subscribers.discard(sub)

    async def subscribe_sequenced(
        self, *, after_seq: int | None = None
    ) -> AsyncGenerator[tuple[int, bytes] | PtySequenceGap]:
        """Replay retained chunks after *after_seq* (each with its sequence
        number), report an explicit :class:`PtySequenceGap` for any emitted
        range that is no longer retained, then stream live ``(seq, chunk)``
        pairs. Registration and the replay snapshot are taken under the same
        lock as ``_append_output``: nothing is replayed twice and nothing is
        lost at the history -> live boundary (R19).
        """
        with self._lock:
            entries = list(self._scrollback)
            already_closed = self._closed
            next_seq = self._next_seq
            if after_seq is None:
                replay = entries
                gap = None
            else:
                replay = [(seq, chunk) for seq, chunk in entries if seq > after_seq]
                available_from = replay[0][0] if replay else next_seq
                gap = (
                    PtySequenceGap(after_seq + 1, available_from)
                    if after_seq + 1 < available_from
                    else None
                )
            sub = None if already_closed else self._subscribers.register()
        stream = self._subscribers.stream_sequenced(sub) if sub is not None else None
        try:
            if gap is not None:
                yield gap
            for entry in replay:
                yield entry
            if already_closed or sub is None or stream is None:
                return
            async for item_seq, item in stream:
                # PtySession always assigns a sequence, and live items are
                # always newer than the cursor; an unsequenced or stale item
                # cannot be ordered and is skipped.
                if item_seq is None:
                    continue
                if after_seq is not None and item_seq <= after_seq:
                    continue
                yield (item_seq, item)
        finally:
            if stream is not None:
                with contextlib.suppress(Exception):
                    await stream.aclose()
            if sub is not None:
                self._subscribers.discard(sub)

    async def spawn(
        self,
        argv: Sequence[str],
        *,
        cwd: str,
        env: Mapping[str, str] | None = None,
        cols: int = 120,
        rows: int = 36,
        on_exit: Callable[[int], None] | None = None,
    ) -> None:
        self._loop = asyncio.get_running_loop()
        self._on_exit = on_exit
        merged_env = dict(os.environ if env is None else env)
        merged_env.setdefault("TERM", "xterm-256color")
        merged_env.setdefault("COLORTERM", "truecolor")
        bounded_cols = max(20, min(int(cols), 500))
        bounded_rows = max(5, min(int(rows), 200))

        if sys.platform == "win32":
            await asyncio.to_thread(
                self._spawn_windows,
                list(argv),
                cwd,
                merged_env,
                bounded_cols,
                bounded_rows,
            )
        else:
            await asyncio.to_thread(
                self._spawn_posix,
                list(argv),
                cwd,
                merged_env,
                bounded_cols,
                bounded_rows,
            )

    def _spawn_windows(
        self,
        argv: list[str],
        cwd: str,
        env: dict[str, str],
        cols: int,
        rows: int,
    ) -> None:
        assert sys.platform == "win32"
        sa = _SECURITY_ATTRIBUTES(
            nLength=ctypes.sizeof(_SECURITY_ATTRIBUTES),
            lpSecurityDescriptor=None,
            bInheritHandle=False,
        )
        in_read = wintypes.HANDLE()
        in_write = wintypes.HANDLE()
        out_read = wintypes.HANDLE()
        out_write = wintypes.HANDLE()

        if not _kernel32.CreatePipe(
            ctypes.byref(in_read), ctypes.byref(in_write), ctypes.byref(sa), 0
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        if not _kernel32.CreatePipe(
            ctypes.byref(out_read), ctypes.byref(out_write), ctypes.byref(sa), 0
        ):
            _kernel32.CloseHandle(in_read)
            _kernel32.CloseHandle(in_write)
            raise ctypes.WinError(ctypes.get_last_error())

        hpc = wintypes.HANDLE()
        hr = _kernel32.CreatePseudoConsole(
            _COORD(cols, rows), in_read, out_write, 0, ctypes.byref(hpc)
        )
        # Close child-side pipe ends in parent immediately so EOF works reliably.
        _kernel32.CloseHandle(in_read)
        _kernel32.CloseHandle(out_write)
        if hr != 0:
            _kernel32.CloseHandle(in_write)
            _kernel32.CloseHandle(out_read)
            raise OSError(
                f"CreatePseudoConsole failed with HRESULT 0x{hr & 0xFFFFFFFF:08x}"
            )

        attr_size = ctypes.c_size_t(0)
        _kernel32.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(attr_size))
        attr_buf = (ctypes.c_ubyte * attr_size.value)()
        if not _kernel32.InitializeProcThreadAttributeList(
            attr_buf, 1, 0, ctypes.byref(attr_size)
        ):
            _kernel32.ClosePseudoConsole(hpc)
            _kernel32.CloseHandle(in_write)
            _kernel32.CloseHandle(out_read)
            raise ctypes.WinError(ctypes.get_last_error())

        if not _kernel32.UpdateProcThreadAttribute(
            attr_buf,
            0,
            _PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE,
            wintypes.LPVOID(hpc.value),
            ctypes.sizeof(wintypes.HANDLE),
            None,
            None,
        ):
            _kernel32.DeleteProcThreadAttributeList(attr_buf)
            _kernel32.ClosePseudoConsole(hpc)
            _kernel32.CloseHandle(in_write)
            _kernel32.CloseHandle(out_read)
            raise ctypes.WinError(ctypes.get_last_error())

        si_ex = _STARTUPINFOEXW()
        si_ex.StartupInfo.cb = ctypes.sizeof(_STARTUPINFOEXW)
        # Clear inherited redirected parent pipes so ConPTY owns child stdio.
        si_ex.StartupInfo.dwFlags = 0x00000100
        si_ex.lpAttributeList = ctypes.cast(attr_buf, wintypes.LPVOID)
        pi = _PROCESS_INFORMATION()

        cmdline = subprocess.list2cmdline(win_exec_argv(argv))
        cmd_buf = ctypes.create_unicode_buffer(cmdline)
        env_buf = _build_win_env_block(env)

        ok = _kernel32.CreateProcessW(
            None,
            cmd_buf,
            None,
            None,
            False,
            _EXTENDED_STARTUPINFO_PRESENT | _CREATE_UNICODE_ENVIRONMENT,
            env_buf,
            cwd,
            ctypes.byref(si_ex),
            ctypes.byref(pi),
        )
        _kernel32.DeleteProcThreadAttributeList(attr_buf)
        if not ok:
            err = ctypes.get_last_error()
            _kernel32.ClosePseudoConsole(hpc)
            _kernel32.CloseHandle(in_write)
            _kernel32.CloseHandle(out_read)
            raise ctypes.WinError(err)

        _kernel32.CloseHandle(pi.hThread)
        self._hpc = hpc
        self._in_write = in_write
        self._out_read = out_read
        self._h_process = pi.hProcess
        self._pid = int(pi.dwProcessId)

        self._reader_thread = threading.Thread(
            target=self._read_loop_windows,
            name=f"rc-conpty-read-{self._pid}",
            daemon=True,
        )
        self._waiter_thread = threading.Thread(
            target=self._wait_loop_windows,
            name=f"rc-conpty-wait-{self._pid}",
            daemon=True,
        )
        self._reader_thread.start()
        self._waiter_thread.start()

    def _read_loop_windows(self) -> None:
        assert sys.platform == "win32"
        buf = ctypes.create_string_buffer(_READ_CHUNK_SIZE)
        bytes_read = wintypes.DWORD(0)
        while True:
            handle = self._out_read
            if handle is None:
                break
            ok = _kernel32.ReadFile(
                handle, buf, _READ_CHUNK_SIZE, ctypes.byref(bytes_read), None
            )
            if not ok or bytes_read.value == 0:
                break
            self._append_output(buf.raw[: bytes_read.value])
        self._finish_subscribers()

    def _wait_loop_windows(self) -> None:
        assert sys.platform == "win32"
        handle = self._h_process
        if handle is None:
            return
        _kernel32.WaitForSingleObject(handle, _INFINITE)
        code = wintypes.DWORD(0)
        if _kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            self._exit_code = int(code.value)
        else:
            self._exit_code = -1
        # Close ConPTY once child exits so ReadFile unblocks if no descendant holds it.
        self._cleanup_handles_windows()
        if (
            self._on_exit is not None
            and self._loop is not None
            and not self._loop.is_closed()
        ):
            cb = self._on_exit
            rc = self._exit_code
            self._loop.call_soon_threadsafe(cb, rc)

    def _cleanup_handles_windows(self) -> None:
        assert sys.platform == "win32"
        with self._lock:
            if self._closed:
                return
            self._closed = True
            hpc, self._hpc = self._hpc, None
            in_write, self._in_write = self._in_write, None
            out_read, self._out_read = self._out_read, None
            h_proc, self._h_process = self._h_process, None
        if hpc is not None:
            with contextlib.suppress(OSError):
                _kernel32.ClosePseudoConsole(hpc)
        if in_write is not None:
            with contextlib.suppress(OSError):
                _kernel32.CloseHandle(in_write)
        if out_read is not None:
            with contextlib.suppress(OSError):
                _kernel32.CloseHandle(out_read)
        if h_proc is not None:
            with contextlib.suppress(OSError):
                _kernel32.CloseHandle(h_proc)
        self._finish_subscribers()

    def _spawn_posix(
        self,
        argv: list[str],
        cwd: str,
        env: dict[str, str],
        cols: int,
        rows: int,
    ) -> None:
        assert sys.platform != "win32"
        master_fd, slave_fd = pty.openpty()
        winsize = struct.pack("HHHH", rows, cols, 0, 0)
        fcntl.ioctl(slave_fd, termios.TIOCSWINSZ, winsize)
        try:
            proc = subprocess.Popen(
                argv,
                cwd=cwd,
                env=env,
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                start_new_session=True,
                close_fds=True,
            )
        except BaseException:
            os.close(master_fd)
            os.close(slave_fd)
            raise
        os.close(slave_fd)
        self._master_fd = master_fd
        self._posix_proc = proc
        self._pid = int(proc.pid)

        self._reader_thread = threading.Thread(
            target=self._read_loop_posix,
            name=f"rc-pty-read-{self._pid}",
            daemon=True,
        )
        self._waiter_thread = threading.Thread(
            target=self._wait_loop_posix,
            name=f"rc-pty-wait-{self._pid}",
            daemon=True,
        )
        self._reader_thread.start()
        self._waiter_thread.start()

    def _read_loop_posix(self) -> None:
        while True:
            fd = self._master_fd
            if fd is None:
                break
            try:
                chunk = os.read(fd, _READ_CHUNK_SIZE)
            except OSError:
                break
            if not chunk:
                break
            self._append_output(chunk)
        self._finish_subscribers()

    def _wait_loop_posix(self) -> None:
        proc = self._posix_proc
        if proc is None:
            return
        rc = proc.wait()
        self._exit_code = int(rc)
        self._cleanup_handles_posix()
        if (
            self._on_exit is not None
            and self._loop is not None
            and not self._loop.is_closed()
        ):
            cb = self._on_exit
            self._loop.call_soon_threadsafe(cb, self._exit_code)

    def _cleanup_handles_posix(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            fd, self._master_fd = self._master_fd, None
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)
        self._finish_subscribers()

    async def write(self, data: bytes) -> None:
        if not data or self._closed:
            return
        if sys.platform == "win32":
            handle = self._in_write
            if handle is None:
                return

            def _write_win() -> None:
                written = wintypes.DWORD(0)
                _kernel32.WriteFile(
                    handle, data, len(data), ctypes.byref(written), None
                )

            await asyncio.to_thread(_write_win)
        else:
            fd = self._master_fd
            if fd is None:
                return
            await asyncio.to_thread(os.write, fd, data)

    async def resize(self, cols: int, rows: int) -> None:
        if self._closed:
            return
        bounded_cols = max(20, min(int(cols), 500))
        bounded_rows = max(5, min(int(rows), 200))
        if sys.platform == "win32":
            hpc = self._hpc
            if hpc is not None:
                await asyncio.to_thread(
                    _kernel32.ResizePseudoConsole,
                    hpc,
                    _COORD(bounded_cols, bounded_rows),
                )
        else:
            fd = self._master_fd
            if fd is not None:
                winsize = struct.pack("HHHH", bounded_rows, bounded_cols, 0, 0)
                with contextlib.suppress(OSError):
                    fcntl.ioctl(fd, termios.TIOCSWINSZ, winsize)
                if self._pid is not None:
                    with contextlib.suppress(OSError):
                        os.killpg(os.getpgid(self._pid), signal.SIGWINCH)

    async def send_signal(self, sig_name: str = "SIGINT") -> None:
        if self._closed:
            return
        if sig_name.upper() == "SIGINT":
            await self.write(b"\x03")
            return
        if sys.platform != "win32" and self._pid is not None:
            sig = getattr(signal, sig_name.upper(), signal.SIGTERM)
            with contextlib.suppress(OSError):
                os.killpg(os.getpgid(self._pid), sig)

    async def close(self) -> None:
        if sys.platform == "win32":
            await asyncio.to_thread(self._close_windows)
        else:
            await asyncio.to_thread(self._close_posix)

    def _close_windows(self) -> None:
        assert sys.platform == "win32"
        pid = self._pid
        h_proc = self._h_process
        if pid is not None and h_proc is not None:
            flags = int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                subprocess.run(
                    ["taskkill", "/PID", str(pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5.0,
                    creationflags=flags,
                    check=False,
                )
            with contextlib.suppress(OSError):
                _kernel32.TerminateProcess(h_proc, 1)
        self._cleanup_handles_windows()
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=2.0)

    def _close_posix(self) -> None:
        assert sys.platform != "win32"
        proc = self._posix_proc
        if proc is not None and proc.poll() is None:
            with contextlib.suppress(OSError):
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGTERM)
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError):
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=2.0)
        self._cleanup_handles_posix()
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=2.0)
