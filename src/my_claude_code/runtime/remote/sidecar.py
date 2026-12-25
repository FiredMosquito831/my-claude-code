"""Detached PTY sidecar worker, loopback TCP control protocol, and rc_runtime.json registry."""

import argparse
import asyncio
import base64
import contextlib
import ctypes
import hmac
import json
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import (
    AsyncGenerator,
    Callable,
    Iterator,
    Mapping,
    Sequence,
)
from pathlib import Path
from typing import Any

from loguru import logger

from my_claude_code.cli.process_registry import kill_pid_tree_best_effort
from my_claude_code.config.paths import CONFIG_DIR_ENV, rc_runtime_path
from my_claude_code.runtime.remote.pty_bridge import (
    PtySequenceGap,
    PtySession,
    PtySubscriberOverflow,
    PtySubscribers,
)
from my_claude_code.runtime.remote.store import _atomic_write_text

_SCROLLBACK_MAX_BYTES = 256 * 1024
_TCP_STREAM_LIMIT = 2 * 1024 * 1024
_AUTH_TIMEOUT_SECONDS = 5.0
_READY_TIMEOUT_SECONDS = 10.0
_LOCK_TIMEOUT_SECONDS = 3.0
_LOCK_STALE_SECONDS = 15.0
#: F-MEM-4: the sidecar's per-TCP-client frame queue stays bounded at 4,096
#: frames. A client that falls behind is handled on its own: its frames wait
#: for room in the per-client flush task for at most ``_CLIENT_OUT_WAIT_SECONDS``
#: each (the pump never waits for it, so one slow client cannot stall every
#: other viewer). Past that bound the client is marked overflowed, its drain
#: loop delivers the frames already queued, then sends one explicit
#: {"type":"overflow"} frame carrying the raw undelivered bytes and the exact
#: lost chunk-sequence range, and closes.
_CLIENT_OUT_QUEUE_MAX = 4096
_CLIENT_OUT_WAIT_SECONDS = 30.0
#: R19: frames one stalled client may hold outside its 4,096-frame queue while
#: its own flush task waits for room. Bounded by the pump's own PTY subscriber
#: queue bound (1,024 chunks), so per-client memory stays finite.
_CLIENT_OUT_PENDING_MAX = 1024


class _ClientOut:
    """One connected TCP client's bounded frame queue and overflow state."""

    __slots__ = (
        "dropped_bytes",
        "dropped_from_seq",
        "dropped_to_seq",
        "flush_task",
        "overflowed",
        "pending",
        "queue",
    )

    def __init__(self) -> None:
        self.queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(
            maxsize=_CLIENT_OUT_QUEUE_MAX
        )
        #: Ordered ``(frame, raw_size, seq)`` frames waiting for room in this
        #: client's queue; ``None`` frames are the end marker.
        self.pending: deque[tuple[dict[str, Any] | None, int, int | None]] = deque()
        self.overflowed = False
        self.dropped_bytes = 0
        #: R19: exact half-open chunk-sequence range never delivered to this
        #: client (frames still in ``queue`` are delivered before the notice).
        self.dropped_from_seq: int | None = None
        self.dropped_to_seq: int | None = None
        self.flush_task: asyncio.Task[None] | None = None


_RUNTIME_LOCK = threading.RLock()


# ------------------------------------------------------------ PID liveness --


def is_pid_alive(pid: int | None) -> bool:
    """Return True if *pid* refers to a currently running non-zombie process."""

    if pid is None or isinstance(pid, bool):
        return False
    try:
        pid_int = int(pid)
    except ValueError, TypeError:
        return False
    if pid_int <= 0:
        return False

    if sys.platform == "win32":
        return _is_pid_alive_windows(pid_int)

    try:
        os.kill(pid_int, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False

    stat_path = Path(f"/proc/{pid_int}/stat")
    if stat_path.is_file():
        with contextlib.suppress(OSError):
            text = stat_path.read_text(encoding="utf-8", errors="replace")
            rparen = text.rfind(")")
            if rparen != -1:
                rest = text[rparen + 2 :].lstrip()
                if rest.startswith("Z"):
                    return False
    return True


def _is_pid_alive_windows(pid: int) -> bool:
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    process_query_limited = 0x1000
    error_access_denied = 5
    still_active = 259

    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetExitCodeProcess.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    handle = kernel32.OpenProcess(process_query_limited, False, pid)
    if not handle:
        return ctypes.get_last_error() == error_access_denied
    try:
        code = wintypes.DWORD(0)
        ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        return bool(ok and code.value == still_active)
    finally:
        kernel32.CloseHandle(handle)


# ------------------------------------------------------- rc_runtime.json I/O --


@contextlib.contextmanager
def _runtime_file_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(f"{path.name}.lock")
    deadline = time.monotonic() + _LOCK_TIMEOUT_SECONDS
    acquired_fd: int | None = None
    with _RUNTIME_LOCK:
        while True:
            try:
                acquired_fd = os.open(
                    str(lock_path),
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                    0o600,
                )
                break
            except FileExistsError:
                with contextlib.suppress(OSError):
                    age = time.time() - lock_path.stat().st_mtime
                    if age > _LOCK_STALE_SECONDS:
                        lock_path.unlink()
                        continue
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.015)
            except OSError:
                break
        try:
            yield
        finally:
            if acquired_fd is not None:
                with contextlib.suppress(OSError):
                    os.close(acquired_fd)
                with contextlib.suppress(OSError):
                    lock_path.unlink()


def _read_raw_runtime_locked(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return {}
    if not isinstance(raw, dict):
        return {}
    sidecars = raw.get("sidecars")
    if not isinstance(sidecars, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for sid, entry in sidecars.items():
        if isinstance(sid, str) and isinstance(entry, dict):
            out[sid] = dict(entry)
    return out


def _write_raw_runtime_locked(
    path: Path, sidecars: Mapping[str, Mapping[str, Any]]
) -> None:
    payload = (
        json.dumps(
            {"sidecars": dict(sidecars)},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    for attempt in range(4):
        try:
            _atomic_write_text(path, payload, private=True)
            return
        except PermissionError:
            if attempt >= 3:
                raise
            time.sleep(0.02 * (attempt + 1))


def _entry_is_alive(entry: Mapping[str, Any]) -> bool:
    sidecar_pid = entry.get("sidecar_pid")
    child_pid = entry.get("pid")
    if not is_pid_alive(sidecar_pid):
        return False
    return not (child_pid is not None and not is_pid_alive(child_pid))


def read_rc_runtime(*, prune_stale: bool = True) -> dict[str, dict[str, Any]]:
    """Read active sidecar entries from ``rc_runtime.json``, optionally pruning dead PIDs."""

    path = rc_runtime_path()
    with _runtime_file_lock(path):
        entries = _read_raw_runtime_locked(path)
        if not prune_stale or not entries:
            return entries
        alive = {sid: rec for sid, rec in entries.items() if _entry_is_alive(rec)}
        if len(alive) != len(entries):
            _write_raw_runtime_locked(path, alive)
        return alive


def upsert_rc_runtime_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Insert or update one sidecar entry in ``rc_runtime.json`` (0o600, atomic)."""

    session_id = str(entry.get("session_id") or "").strip()
    if not session_id:
        raise ValueError("session_id is required in rc_runtime entry")
    path = rc_runtime_path()
    record = dict(entry)
    with _runtime_file_lock(path):
        entries = _read_raw_runtime_locked(path)
        alive = {sid: rec for sid, rec in entries.items() if _entry_is_alive(rec)}
        alive[session_id] = record
        _write_raw_runtime_locked(path, alive)
    return record


def remove_rc_runtime_entry(session_id: str) -> bool:
    """Remove *session_id* from ``rc_runtime.json`` if present."""

    path = rc_runtime_path()
    with _runtime_file_lock(path):
        entries = _read_raw_runtime_locked(path)
        if session_id not in entries:
            return False
        entries.pop(session_id, None)
        _write_raw_runtime_locked(path, entries)
    return True


# --------------------------------------------------------- Sidecar Server --


class SidecarServer:
    """Owns one ``PtySession`` and serves an authenticated loopback TCP control channel."""

    def __init__(
        self,
        *,
        session_id: str,
        harness: str,
        cwd: str,
        title: str,
        permission_mode: str,
        argv: Sequence[str],
        env: Mapping[str, str] | None = None,
        secret: str,
        cols: int = 120,
        rows: int = 36,
        model: str = "",
        driver_tier: str = "tier_3_pty",
        origin: str = "rc_server",
        register_runtime: bool = True,
    ) -> None:
        self._session_id = session_id
        self._harness = harness
        self._cwd = cwd
        self._title = title
        self._permission_mode = permission_mode
        self._argv = list(argv)
        self._env = dict(os.environ if env is None else env)
        self._secret = secret
        self._cols = cols
        self._rows = rows
        self._model = model
        self._driver_tier = driver_tier
        self._origin = origin
        self._register_runtime = register_runtime

        self._pty = PtySession()
        self._running = False
        self._returncode: int | None = None
        self._scrollback_buf: deque[tuple[int, bytes]] = deque()
        self._scrollback_size = 0
        #: R19: last output sequence the pump broadcast (None before any); the
        #: next frame any client sees carries ``_pump_cursor + 1``.
        self._pump_cursor: int | None = None
        #: Ranges the pump could not replay from the PTY's retained scrollback.
        self._pump_gaps: list[tuple[int, int]] = []
        self._clients: set[_ClientOut] = set()
        #: F-MEM-4: explicit overflow counters (never silent drops).
        self._client_overflows = 0
        self._client_overflow_bytes = 0
        self._pump_overflows = 0
        self._pump_overflow_bytes = 0
        self._server: asyncio.Server | None = None
        self._pump_task: asyncio.Task[None] | None = None
        self._stop_task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._stopping = False
        self._port: int = 0

    @property
    def port(self) -> int:
        return self._port

    @property
    def child_pid(self) -> int | None:
        return self._pty.pid

    def _append_scrollback(self, seq: int, chunk: bytes) -> None:
        self._scrollback_buf.append((seq, chunk))
        self._scrollback_size += len(chunk)
        while self._scrollback_size > _SCROLLBACK_MAX_BYTES and self._scrollback_buf:
            _dropped_seq, dropped = self._scrollback_buf.popleft()
            self._scrollback_size -= len(dropped)

    def _note_pump_gap(self, from_seq: int, to_seq: int) -> None:
        """Remember an unreplayable chunk range the pump had to skip (R19)."""

        if to_seq <= from_seq:
            return
        if self._pump_gaps and from_seq <= self._pump_gaps[-1][1]:
            last_from, last_to = self._pump_gaps[-1]
            self._pump_gaps[-1] = (min(last_from, from_seq), max(last_to, to_seq))
            return
        self._pump_gaps.append((from_seq, to_seq))

    def _record_client_drop(
        self, client: _ClientOut, raw_size: int, seq: int | None
    ) -> None:
        client.dropped_bytes += raw_size
        self._client_overflow_bytes += raw_size
        if seq is not None:
            if client.dropped_from_seq is None:
                client.dropped_from_seq = seq
            if client.dropped_to_seq is None or seq + 1 > client.dropped_to_seq:
                client.dropped_to_seq = seq + 1

    def _mark_client_overflowed(self, client: _ClientOut) -> None:
        """Mark one client overflowed: its pending frames never reached it."""

        if client.overflowed:
            return
        client.overflowed = True
        self._client_overflows += 1
        pending = list(client.pending)
        client.pending.clear()
        for _frame, raw_size, seq in pending:
            self._record_client_drop(client, raw_size, seq)
        flush_task = client.flush_task
        if (
            flush_task is not None
            and flush_task is not asyncio.current_task()
            and not flush_task.done()
        ):
            flush_task.cancel()
        logger.warning(
            "sidecar client fell behind its {}-frame queue; its stream ends "
            "with an explicit overflow after {} undelivered bytes",
            _CLIENT_OUT_QUEUE_MAX,
            client.dropped_bytes,
        )
        with contextlib.suppress(asyncio.QueueFull):
            client.queue.put_nowait(None)

    async def _flush_client_pending(self, client: _ClientOut) -> None:
        """Move one stalled client's pending frames into its queue, one at a time.

        Runs per client, so a slow client only ever delays itself: each frame
        waits at most ``_CLIENT_OUT_WAIT_SECONDS`` for room in this client's
        own queue; past that the client is marked overflowed, its frames that
        did fit the queue are still delivered, and its drain loop then sends
        the explicit overflow notice (R19).
        """

        try:
            while client.pending and not client.overflowed:
                frame, _raw_size, _seq = client.pending[0]
                try:
                    await asyncio.wait_for(
                        client.queue.put(frame), timeout=_CLIENT_OUT_WAIT_SECONDS
                    )
                except TimeoutError:
                    self._mark_client_overflowed(client)
                    return
                if client.overflowed:
                    return
                client.pending.popleft()
        except asyncio.CancelledError:
            return
        finally:
            client.flush_task = None

    def _ensure_client_flush(self, client: _ClientOut) -> None:
        task = client.flush_task
        if task is not None and not task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:  # pragma: no cover - only called on the loop
            return
        client.flush_task = loop.create_task(self._flush_client_pending(client))

    def _offer_frame(
        self,
        client: _ClientOut,
        frame: dict[str, Any] | None,
        raw_size: int,
        seq: int | None,
    ) -> None:
        """Offer one frame to one client without blocking the caller (R19).

        A client whose queue is full gets the frame in its ordered per-client
        pending list and its own flush task; the pump moves on to the next
        client in the same loop turn. A client already overflowed has the raw
        bytes and chunk sequence counted, never queued.
        """

        if client.overflowed:
            self._record_client_drop(client, raw_size, seq)
            return
        if client.pending or client.queue.full():
            if len(client.pending) >= _CLIENT_OUT_PENDING_MAX:
                client.pending.append((frame, raw_size, seq))
                self._mark_client_overflowed(client)
                return
            client.pending.append((frame, raw_size, seq))
            self._ensure_client_flush(client)
            return
        try:
            client.queue.put_nowait(frame)
        except asyncio.QueueFull:  # pragma: no cover - guarded by queue.full()
            client.pending.append((frame, raw_size, seq))
            self._ensure_client_flush(client)

    @staticmethod
    def _raw_output_size(frame: Mapping[str, Any]) -> int:
        data_b64 = frame.get("data_b64")
        if not isinstance(data_b64, str) or not data_b64:
            return 0
        try:
            return len(base64.b64decode(data_b64))
        except ValueError:
            return 0

    @staticmethod
    def _overflow_notice(client: _ClientOut) -> dict[str, Any]:
        notice: dict[str, Any] = {
            "type": "overflow",
            "dropped_bytes": client.dropped_bytes,
        }
        if client.dropped_from_seq is not None and client.dropped_to_seq is not None:
            notice["from_seq"] = client.dropped_from_seq
            notice["to_seq"] = client.dropped_to_seq
        return notice

    def _broadcast_frame(self, frame: dict[str, Any]) -> None:
        """Control frames (exited, gap, ...): never block, ordered per client."""

        for client in list(self._clients):
            if client.overflowed:
                continue
            self._offer_frame(client, frame, 0, None)

    async def _broadcast_output(
        self,
        frame: dict[str, Any],
        *,
        raw_size: int | None = None,
        seq: int | None = None,
    ) -> None:
        """One PTY output frame to every client, each independently (R19).

        Frames are offered without waiting: a client that is behind is handled
        by its own flush task and overflow state alone, while every healthy
        client receives the frame in this same loop turn. ``raw_size`` is the
        raw chunk length used for exact loss accounting; base64/JSON transport
        length is never counted.
        """

        if raw_size is None:
            raw_size = self._raw_output_size(frame)
        if seq is None:
            frame_seq = frame.get("seq")
            seq = (
                frame_seq
                if isinstance(frame_seq, int) and not isinstance(frame_seq, bool)
                else None
            )
        for client in list(self._clients):
            self._offer_frame(client, frame, raw_size, seq)

    def _finish_all_clients(self) -> None:
        for client in list(self._clients):
            if client.overflowed:
                continue
            self._offer_frame(client, None, 0, None)

    async def _drain_client_out(
        self, out: _ClientOut, writer: asyncio.StreamWriter
    ) -> None:
        """Write this client's frames in order, then any explicit overflow notice.

        R19: frames already in the queue are delivered before the notice (the
        same rule ``PtySubscribers.stream`` follows); the notice carries only
        the raw bytes and chunk range that never reached the queue.
        """

        async def _write_notice() -> None:
            notice = self._overflow_notice(out)
            with contextlib.suppress(OSError, ConnectionError):
                writer.write((json.dumps(notice) + "\n").encode("utf-8"))
                await writer.drain()

        while True:
            if out.overflowed and out.queue.empty():
                await _write_notice()
                writer.close()
                return
            frame = await out.queue.get()
            if frame is None:
                if out.overflowed:
                    await _write_notice()
                    # PR558-C2: close the connection as the loop-top overflow
                    # exit does. The overflow sentinel fit the queue when the
                    # client was marked (a pending-bound overflow with room), so
                    # this is the exit that is taken; without the close the
                    # sidecar kept the socket and its read loop open.
                    writer.close()
                return
            writer.write((json.dumps(frame) + "\n").encode("utf-8"))
            await writer.drain()

    def _on_pty_exit(self, rc: int) -> None:
        self._running = False
        self._returncode = int(rc)
        if rc_runtime_path().is_file():
            with contextlib.suppress(OSError):
                remove_rc_runtime_entry(self._session_id)
        self._broadcast_frame({"type": "exited", "returncode": int(rc)})
        loop = asyncio.get_running_loop()
        loop.call_later(0.35, self._stop_event.set)

    async def _pump_pty(self) -> None:
        # R19: the pump follows one sequence cursor. A re-subscribe after its
        # own bounded queue overflowed resumes strictly after the last chunk it
        # broadcast: retained chunks are replayed in order with no duplicate,
        # and any emitted range no longer retained is reported as an explicit
        # gap (never silently replayed or dropped).
        cursor: int | None = self._pump_cursor
        while self._running:
            try:
                async for event in self._pty.subscribe_sequenced(after_seq=cursor):
                    if isinstance(event, PtySequenceGap):
                        self._note_pump_gap(event.from_seq, event.to_seq)
                        self._broadcast_frame(
                            {
                                "type": "gap",
                                "from_seq": event.from_seq,
                                "to_seq": event.to_seq,
                            }
                        )
                        continue
                    seq, chunk = event
                    if not chunk:
                        continue
                    cursor = seq
                    self._pump_cursor = seq
                    self._append_scrollback(seq, chunk)
                    await self._broadcast_output(
                        {
                            "type": "output",
                            "seq": seq,
                            "data_b64": base64.b64encode(chunk).decode("ascii"),
                        },
                        raw_size=len(chunk),
                        seq=seq,
                    )
            except PtySubscriberOverflow as exc:
                # The pump's own bounded subscription lost the tail; counted and
                # logged, then re-subscribed after the cursor (the replay resumes
                # at the correct retained offset and reports any true gap).
                self._pump_overflows += 1
                self._pump_overflow_bytes += exc.dropped_bytes
                logger.warning("sidecar PTY pump lost output: {}", exc)
                continue
            return

    async def start(self) -> int:
        self._running = True
        await self._pty.spawn(
            self._argv,
            cwd=self._cwd,
            env=self._env,
            cols=self._cols,
            rows=self._rows,
            on_exit=self._on_pty_exit,
        )
        self._pump_task = asyncio.create_task(self._pump_pty())
        await asyncio.sleep(0)
        self._server = await asyncio.start_server(
            self._handle_client,
            "127.0.0.1",
            0,
            limit=_TCP_STREAM_LIMIT,
        )
        sockets = self._server.sockets
        if not sockets:
            raise RuntimeError("Sidecar failed to bind loopback TCP socket")
        self._port = int(sockets[0].getsockname()[1])

        if self._register_runtime:
            upsert_rc_runtime_entry(
                {
                    "session_id": self._session_id,
                    "harness": self._harness,
                    "cwd": self._cwd,
                    "title": self._title,
                    "permission_mode": self._permission_mode,
                    "model": self._model,
                    "driver_tier": self._driver_tier,
                    "pid": self._pty.pid,
                    "sidecar_pid": os.getpid(),
                    "host": "127.0.0.1",
                    "port": self._port,
                    "secret": self._secret,
                    "started_at": time.time(),
                    "origin": self._origin,
                }
            )
        return self._port

    def _verify_auth(self, msg: Any) -> bool:
        if not isinstance(msg, dict) or msg.get("type") != "auth":
            return False
        provided = msg.get("secret")
        if not isinstance(provided, str) or not provided:
            return False
        return hmac.compare_digest(provided, self._secret)

    @staticmethod
    def _frame_seq(value: Any) -> int | None:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        return None

    def _hello_payload(
        self, resume_after_seq: int | None
    ) -> tuple[dict[str, Any], bytes]:
        """The retained scrollback suffix and its exact sequence metadata (R19).

        A client that resumes after ``resume_after_seq`` receives only the
        retained chunks *newer* than it (no duplicate replay); when emitted
        chunks between the cursor and the retained window are gone, that lost
        range is listed explicitly in ``gaps`` and ``truncated`` is set.
        """

        entries = list(self._scrollback_buf)
        next_live = 1 if self._pump_cursor is None else self._pump_cursor + 1
        resume_gap: tuple[int, int] | None = None
        if resume_after_seq is None:
            suffix = entries
            truncated = bool(entries) and entries[0][0] > 1
        else:
            suffix = [(seq, chunk) for seq, chunk in entries if seq > resume_after_seq]
            available_from = suffix[0][0] if suffix else next_live
            if resume_after_seq + 1 < available_from:
                resume_gap = (resume_after_seq + 1, available_from)
            truncated = resume_gap is not None
        seq_from = suffix[0][0] if suffix else next_live
        seq_to = suffix[-1][0] + 1 if suffix else next_live
        gaps: list[tuple[int, int]] = []
        if resume_gap is not None:
            gaps.append(resume_gap)
        for gap_from, gap_to in self._pump_gaps:
            clipped_from = max(gap_from, seq_from)
            clipped_to = min(gap_to, next_live)
            if clipped_from < clipped_to:
                gaps.append((clipped_from, clipped_to))
        merged: list[tuple[int, int]] = []
        for gap_from, gap_to in sorted(gaps):
            if merged and gap_from <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], gap_to))
            else:
                merged.append((gap_from, gap_to))
        header = {
            "seq_from": seq_from,
            "seq_to": seq_to,
            "next_seq": next_live,
            "truncated": truncated,
            "gaps": [{"from_seq": a, "to_seq": b} for a, b in merged],
        }
        initial_bytes = b"".join(chunk for _seq, chunk in suffix)
        return header, initial_bytes

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        out = _ClientOut()
        writer_task: asyncio.Task[None] | None = None
        try:
            try:
                raw_auth = await asyncio.wait_for(
                    reader.readline(), timeout=_AUTH_TIMEOUT_SECONDS
                )
            except TimeoutError, asyncio.LimitOverrunError:
                return
            if not raw_auth:
                return
            try:
                auth_msg = json.loads(raw_auth.decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                return

            if not self._verify_auth(auth_msg):
                writer.write(b'{"type":"error","error":"unauthorized"}\n')
                with contextlib.suppress(OSError):
                    await writer.drain()
                return

            resume_after_seq = (
                self._frame_seq(auth_msg.get("resume_after_seq"))
                if isinstance(auth_msg, dict)
                else None
            )
            # Snapshot the retained suffix and register the client in one loop
            # turn (no await between): every chunk before this point is in the
            # hello replay, every chunk after it is offered to the client.
            hello_meta, initial_bytes = self._hello_payload(resume_after_seq)
            self._clients.add(out)
            hello: dict[str, Any] = {
                "type": "hello",
                "session_id": self._session_id,
                "pid": self._pty.pid,
                "sidecar_pid": os.getpid(),
                "running": self._running,
                "returncode": self._returncode,
                "scrollback_b64": base64.b64encode(initial_bytes).decode("ascii"),
                **hello_meta,
            }
            writer.write((json.dumps(hello) + "\n").encode("utf-8"))
            await writer.drain()

            writer_task = asyncio.create_task(self._drain_client_out(out, writer))

            while True:
                line = await reader.readline()
                if not line:
                    break
                try:
                    cmd = json.loads(line.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    continue
                if not isinstance(cmd, dict):
                    continue
                ctype = str(cmd.get("type") or "")
                if ctype == "stdin":
                    raw_b64 = cmd.get("data_b64")
                    if isinstance(raw_b64, str) and raw_b64:
                        with contextlib.suppress(ValueError):
                            data = base64.b64decode(raw_b64)
                            await self._pty.write(data)
                elif ctype == "resize":
                    cols = int(cmd.get("cols") or 120)
                    rows = int(cmd.get("rows") or 36)
                    await self._pty.resize(cols, rows)
                elif ctype == "signal":
                    sig_name = str(cmd.get("sig") or "SIGINT")
                    await self._pty.send_signal(sig_name)
                elif ctype == "ping":
                    with contextlib.suppress(asyncio.QueueFull):
                        out.queue.put_nowait({"type": "pong"})
                elif ctype == "detach":
                    writer.write(b'{"type":"detached"}\n')
                    with contextlib.suppress(OSError):
                        await writer.drain()
                    break
                elif ctype == "stop":
                    if not self._stopping and self._stop_task is None:
                        self._stop_task = asyncio.create_task(self.stop())
                    break
        except ConnectionError, OSError, asyncio.CancelledError:
            pass
        finally:
            self._clients.discard(out)
            with contextlib.suppress(asyncio.QueueFull):
                out.queue.put_nowait(None)
            if writer_task is not None:
                writer_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await writer_task
            flush_task = out.flush_task
            if flush_task is not None and not flush_task.done():
                flush_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await flush_task
            out.pending.clear()
            writer.close()
            with contextlib.suppress(OSError, Exception):
                await writer.wait_closed()

    async def wait_until_stopped(self) -> None:
        await self._stop_event.wait()

    async def stop(self) -> None:
        if self._stopping:
            return
        self._stopping = True
        self._running = False
        if rc_runtime_path().is_file():
            with contextlib.suppress(OSError):
                remove_rc_runtime_entry(self._session_id)
        with contextlib.suppress(Exception):
            await self._pty.close()
        if self._returncode is None:
            self._returncode = (
                self._pty.exit_code if self._pty.exit_code is not None else 0
            )
        self._broadcast_frame({"type": "exited", "returncode": self._returncode})
        await asyncio.sleep(0.05)
        self._finish_all_clients()
        if self._pump_task is not None:
            self._pump_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._pump_task
        if self._server is not None:
            self._server.close()
            with contextlib.suppress(TimeoutError, Exception):
                await asyncio.wait_for(self._server.wait_closed(), timeout=0.5)
        self._stop_event.set()


# --------------------------------------------------------- Sidecar Client --


class SidecarPtyClient:
    """Async client proxy matching ``PtySession`` over authenticated loopback TCP."""

    is_detached: bool = True

    def __init__(
        self,
        *,
        session_id: str,
        host: str,
        port: int,
        secret: str,
        pid: int | None,
        sidecar_pid: int | None,
        on_exit: Callable[[int], None] | None = None,
    ) -> None:
        self._session_id = session_id
        self._host = host
        self._port = port
        self._secret = secret
        self._pid = pid
        self._sidecar_pid = sidecar_pid
        self._on_exit = on_exit

        self._loop: asyncio.AbstractEventLoop | None = None
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._read_task: asyncio.Task[None] | None = None
        self._exit_code: int | None = None
        self._closed = False
        self._detached_by_us = False
        self._scrollback: deque[bytes] = deque()
        self._scrollback_bytes = 0
        #: F-MEM-4: bounded per-viewer queues; see PtySubscribers. Every byte
        #: an explicit sidecar ``overflow`` frame reported as undelivered.
        self._subscribers = PtySubscribers()
        self._overflowed_bytes = 0
        #: R19: the exact half-open chunk range an overflow frame reported (or
        #: a resume cursor missed in hello). A terminal state of the client.
        self._overflowed_from_seq: int | None = None
        self._overflowed_to_seq: int | None = None
        #: PR558-C1: pump gaps reported by ``gap`` frames, as half-open
        #: sequence ranges. Lost-range notes for the viewers attached then,
        #: never a terminal overflow of the client.
        self._gap_ranges: list[tuple[int, int]] = []
        #: R19: last chunk sequence appended to the scrollback (None until a
        #: sequence-aware sidecar says otherwise; old frames carry no seq).
        self._last_seq: int | None = None
        #: Retained-history metadata from the sidecar's hello frame.
        self._history_from_seq: int | None = None
        self._history_truncated = False
        self._lock = threading.Lock()
        self._write_lock = asyncio.Lock()

    @property
    def pid(self) -> int | None:
        return self._pid

    @property
    def sidecar_pid(self) -> int | None:
        return self._sidecar_pid

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._port

    @property
    def secret(self) -> str:
        return self._secret

    @property
    def exit_code(self) -> int | None:
        return self._exit_code

    @property
    def last_seq(self) -> int | None:
        """Highest chunk sequence appended so far (None for an old sidecar)."""

        return self._last_seq

    @property
    def history_from_seq(self) -> int | None:
        """First chunk sequence the connection's retained history covers."""

        return self._history_from_seq

    @property
    def history_truncated(self) -> bool:
        """Whether output earlier than the retained window was unavailable."""

        return self._history_truncated

    def scrollback_bytes(self) -> bytes:
        with self._lock:
            return b"".join(self._scrollback)

    def _mark_overflow_range(
        self,
        from_seq: int | None,
        to_seq: int | None,
        dropped_bytes: int = 0,
    ) -> None:
        """Record a terminal overflow of this connection and mark its viewers.

        A genuine ``overflow`` frame (the sidecar's own per-client queue
        overflowed and it closes the connection), or the range a
        ``resume_after_seq`` cursor missed in hello, lands here: every later
        subscription is told about it. A pump ``gap`` frame is a lost-range
        note for the viewers attached at the time and goes through
        ``_mark_gap_range`` instead (PR558-C1).
        """

        if from_seq is not None and (
            self._overflowed_from_seq is None or from_seq < self._overflowed_from_seq
        ):
            self._overflowed_from_seq = from_seq
        if to_seq is not None and (
            self._overflowed_to_seq is None or to_seq > self._overflowed_to_seq
        ):
            self._overflowed_to_seq = to_seq
        self._subscribers.mark_overflowed(
            dropped_bytes, from_seq=from_seq, to_seq=to_seq
        )

    def _mark_gap_range(
        self,
        from_seq: int | None,
        to_seq: int | None,
    ) -> None:
        """Report a pump gap to the viewers attached right now (PR558-C1).

        A ``gap`` frame -- or a live output whose sequence jumped past chunks
        this connection never got -- names chunks lost in the stream. It is
        not a terminal state of the client: the viewers attached at this
        moment end with ``PtySubscriberOverflow`` carrying the exact lost
        range and reconnect, while a later subscription replays the retained
        scrollback and continues with live output -- no duplicate, no endless
        overflow.
        """

        self._subscribers.mark_overflowed(0, from_seq=from_seq, to_seq=to_seq)

    def _note_gap_range(self, from_seq: int, to_seq: int) -> None:
        """Record a gap frame's range and tell the viewers attached now."""

        with self._lock:
            self._gap_ranges.append((from_seq, to_seq))
        self._mark_gap_range(from_seq, to_seq)

    def _gap_already_reported(self, from_seq: int, to_seq: int) -> bool:
        """Whether a gap frame already named this whole lost range."""

        with self._lock:
            return any(
                start <= from_seq and to_seq <= end for start, end in self._gap_ranges
            )

    def _append_scrollback(self, chunk: bytes, seq: int | None = None) -> None:
        if not chunk:
            return
        gap: tuple[int, int] | None = None
        reported = False
        with self._lock:
            if seq is not None and self._last_seq is not None:
                if seq <= self._last_seq:
                    # R19: a duplicate of an already-retained chunk (replay
                    # overlap) is dropped by sequence, never shown twice.
                    return
                if seq > self._last_seq + 1:
                    gap = (self._last_seq + 1, seq)
                    # PR558-C1: the live jump a gap frame already reported is
                    # the same lost range, not a new one (its own live tail
                    # continues after the gap): skip that delta's report.
                    reported = any(
                        start <= gap[0] and gap[1] <= end
                        for start, end in self._gap_ranges
                    )
            self._scrollback.append(chunk)
            self._scrollback_bytes += len(chunk)
            while self._scrollback_bytes > _SCROLLBACK_MAX_BYTES and self._scrollback:
                dropped = self._scrollback.popleft()
                self._scrollback_bytes -= len(dropped)
            if seq is not None:
                self._last_seq = seq
        if gap is not None:
            if reported:
                # The range was named by a gap frame: the viewers attached
                # then already have it (their stream ends with the gap); this
                # chunk itself is live for whoever attached since.
                self._subscribers.offer_to_healthy(chunk, seq)
            else:
                # A live sequence jump: the range the server skipped is
                # reported to the viewers attached now; a later subscription
                # replays the retained scrollback and continues live.
                self._mark_gap_range(gap[0], gap[1])
        else:
            self._subscribers.offer(chunk, seq)

    def _finish_subscribers(self) -> None:
        self._subscribers.finish()

    async def subscribe(self) -> AsyncGenerator[bytes]:
        with self._lock:
            initial = b"".join(self._scrollback)
            already_closed = self._closed
            sub = None if already_closed else self._subscribers.register()
        stream = self._subscribers.stream(sub) if sub is not None else None
        try:
            if initial:
                yield initial
            if (
                self._overflowed_bytes
                or self._overflowed_from_seq is not None
                or self._overflowed_to_seq is not None
            ):
                raise PtySubscriberOverflow(
                    self._overflowed_bytes,
                    from_seq=self._overflowed_from_seq,
                    to_seq=self._overflowed_to_seq,
                )
            if already_closed or sub is None or stream is None:
                return
            async for item in stream:
                yield item
        finally:
            # R14: closing at the first replay must discard the subscriber now.
            if stream is not None:
                with contextlib.suppress(Exception):
                    await stream.aclose()
            if sub is not None:
                self._subscribers.discard(sub)

    @classmethod
    async def connect(
        cls,
        *,
        session_id: str,
        host: str,
        port: int,
        secret: str,
        sidecar_pid: int | None = None,
        on_exit: Callable[[int], None] | None = None,
        timeout: float = 5.0,
        resume_after_seq: int | None = None,
    ) -> SidecarPtyClient:
        """Connect to a sidecar; ``resume_after_seq`` resumes after a cursor.

        A reconnecting client that names the last chunk sequence it received
        gets only the retained chunks newer than it in ``hello`` (no duplicate
        replay); when that range is no longer retained, ``hello`` reports the
        exact lost range and the client marks it as an overflow/gap.
        """

        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, int(port), limit=_TCP_STREAM_LIMIT),
            timeout=timeout,
        )
        try:
            auth_frame: dict[str, Any] = {"type": "auth", "secret": secret}
            if resume_after_seq is not None:
                auth_frame["resume_after_seq"] = int(resume_after_seq)
            writer.write((json.dumps(auth_frame) + "\n").encode("utf-8"))
            await writer.drain()
            raw_hello = await asyncio.wait_for(reader.readline(), timeout=timeout)
            if not raw_hello:
                raise ConnectionError("Sidecar closed connection before hello")
            hello = json.loads(raw_hello.decode("utf-8", errors="replace"))
            if not isinstance(hello, dict) or hello.get("type") != "hello":
                detail = (
                    hello.get("error") if isinstance(hello, dict) else "invalid hello"
                )
                raise PermissionError(f"Sidecar authentication failed: {detail}")
        except BaseException:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
            raise

        client = cls(
            session_id=session_id,
            host=host,
            port=int(port),
            secret=secret,
            pid=hello.get("pid"),
            sidecar_pid=hello.get("sidecar_pid") or sidecar_pid,
            on_exit=on_exit,
        )
        client._loop = asyncio.get_running_loop()
        client._reader = reader
        client._writer = writer
        raw_scrollback = hello.get("scrollback_b64")
        if isinstance(raw_scrollback, str) and raw_scrollback:
            with contextlib.suppress(ValueError):
                client._append_scrollback(base64.b64decode(raw_scrollback))
        hello_from = SidecarServer._frame_seq(hello.get("seq_from"))
        hello_to = SidecarServer._frame_seq(hello.get("seq_to"))
        hello_next = SidecarServer._frame_seq(hello.get("next_seq"))
        client._history_from_seq = hello_from
        client._history_truncated = bool(hello.get("truncated"))
        if hello_to is not None:
            client._last_seq = hello_to - 1
        elif hello_next is not None:
            client._last_seq = hello_next - 1
        gaps = hello.get("gaps")
        if isinstance(gaps, list):
            # PR558-C1: hello's gaps carry two kinds. With resume_after_seq the
            # range between the cursor this client asked to resume from and
            # the retained window is lost history the resumer must be told
            # about: it stays the terminal lost range (the R19 resume
            # contract). A fresh connection (no cursor) has no such claim: it
            # starts from the retained scrollback, and gaps inside it (pump
            # gaps) are chunks that were already gone before this viewer
            # existed -- they do not set the client's terminal overflow, so a
            # fresh viewer streams replay and live output.
            resumed = resume_after_seq is not None
            for item in gaps:
                if not isinstance(item, dict):
                    continue
                gap_from = SidecarServer._frame_seq(item.get("from_seq"))
                gap_to = SidecarServer._frame_seq(item.get("to_seq"))
                if (
                    gap_from is not None
                    and gap_to is not None
                    and gap_from < gap_to
                    and resumed
                ):
                    client._mark_overflow_range(gap_from, gap_to, 0)
        if hello.get("running") is False:
            client._closed = True
            client._exit_code = hello.get("returncode")
        else:
            client._read_task = asyncio.create_task(client._read_loop())
        return client

    @classmethod
    async def spawn(
        cls,
        *,
        session_id: str,
        harness: str,
        cwd: str,
        title: str,
        permission_mode: str,
        argv: Sequence[str],
        env: Mapping[str, str],
        cols: int = 120,
        rows: int = 36,
        model: str = "",
        driver_tier: str = "tier_3_pty",
        origin: str = "rc_server",
        on_exit: Callable[[int], None] | None = None,
    ) -> SidecarPtyClient:
        secret = secrets.token_hex(32)
        config_dir = str(rc_runtime_path().parent)
        fd_cfg, cfg_path_str = tempfile.mkstemp(
            prefix=f".rc-sidecar-{session_id}-",
            suffix=".json",
        )
        os.close(fd_cfg)
        cfg_path = Path(cfg_path_str)
        fd_ready, ready_path_str = tempfile.mkstemp(
            prefix=f".rc-ready-{session_id}-",
            suffix=".json",
        )
        os.close(fd_ready)
        ready_path = Path(ready_path_str)
        ready_path.unlink(missing_ok=True)

        cfg_payload = {
            "session_id": session_id,
            "harness": harness,
            "cwd": cwd,
            "title": title,
            "permission_mode": permission_mode,
            "model": model,
            "driver_tier": driver_tier,
            "origin": origin,
            "argv": list(argv),
            "env": dict(env),
            "cols": int(cols),
            "rows": int(rows),
            "secret": secret,
            "ready_file": str(ready_path),
            "unlink_config": True,
            "register_runtime": True,
            "mcc_config_dir": config_dir,
        }
        _atomic_write_text(cfg_path, json.dumps(cfg_payload), private=True)

        spawn_env = dict(os.environ)
        spawn_env[CONFIG_DIR_ENV] = config_dir

        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "env": spawn_env,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = int(
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
                | getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
            )
        else:
            popen_kwargs["start_new_session"] = True
            popen_kwargs["close_fds"] = True

        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "my_claude_code.runtime.remote.sidecar",
                "--config-file",
                str(cfg_path),
            ],
            **popen_kwargs,
        )

        try:
            ready = await _wait_for_ready_file(
                ready_path, proc, timeout=_READY_TIMEOUT_SECONDS
            )
        except BaseException:
            cfg_path.unlink(missing_ok=True)
            ready_path.unlink(missing_ok=True)
            if proc.poll() is None:
                kill_pid_tree_best_effort(proc.pid)
            raise
        finally:
            ready_path.unlink(missing_ok=True)

        sidecar_pid = int(ready.get("sidecar_pid") or proc.pid)
        port = int(ready["port"])
        return await cls.connect(
            session_id=session_id,
            host="127.0.0.1",
            port=port,
            secret=secret,
            sidecar_pid=sidecar_pid,
            on_exit=on_exit,
        )

    async def _read_loop(self) -> None:
        reader = self._reader
        if reader is None:
            return
        saw_exit = False
        try:
            while True:
                line = await reader.readline()
                if not line:
                    break
                try:
                    frame = json.loads(line.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    continue
                if not isinstance(frame, dict):
                    continue
                ftype = str(frame.get("type") or "")
                if ftype == "output":
                    raw_b64 = frame.get("data_b64")
                    if isinstance(raw_b64, str) and raw_b64:
                        with contextlib.suppress(ValueError):
                            self._append_scrollback(
                                base64.b64decode(raw_b64),
                                seq=SidecarServer._frame_seq(frame.get("seq")),
                            )
                elif ftype == "overflow":
                    # F-MEM-4: the sidecar's per-client queue overflowed while
                    # this client was not reading; the gap is explicit, never
                    # a silent end. Every live viewer's stream ends with
                    # PtySubscriberOverflow (the sidecar closes after this frame).
                    # R19: frames already queued were delivered first; the
                    # notice carries raw bytes and the lost sequence range.
                    dropped = max(0, int(frame.get("dropped_bytes") or 0))
                    gap_from = SidecarServer._frame_seq(frame.get("from_seq"))
                    gap_to = SidecarServer._frame_seq(frame.get("to_seq"))
                    self._overflowed_bytes += dropped
                    self._mark_overflow_range(gap_from, gap_to, dropped)
                elif ftype == "gap":
                    # R19: the sidecar pump could not replay a range of chunks
                    # from its retained scrollback; report it explicitly.
                    # PR558-C1: a lost-range note for the viewers attached now,
                    # not a terminal overflow of the client: a later
                    # subscription replays and continues live.
                    gap_from = SidecarServer._frame_seq(frame.get("from_seq"))
                    gap_to = SidecarServer._frame_seq(frame.get("to_seq"))
                    if (
                        gap_from is not None
                        and gap_to is not None
                        and gap_from < gap_to
                    ):
                        self._note_gap_range(gap_from, gap_to)
                elif ftype == "exited":
                    saw_exit = True
                    rc = int(frame.get("returncode") or 0)
                    self._exit_code = rc
                    self._closed = True
                    self._finish_subscribers()
                    if self._on_exit is not None:
                        self._on_exit(rc)
                    break
        except ConnectionError, OSError, asyncio.CancelledError:
            pass
        finally:
            if not self._detached_by_us and not saw_exit and not self._closed:
                self._closed = True
                self._finish_subscribers()
                if not is_pid_alive(self._sidecar_pid):
                    self._exit_code = -1
                    if self._on_exit is not None:
                        self._on_exit(-1)

    def _loop_matches(self) -> bool:
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            return False
        return (
            self._loop is not None
            and not self._loop.is_closed()
            and self._loop is running
        )

    async def _send_oneshot_frame(self, frame: dict[str, Any]) -> None:
        if not self._host or not self._port or not self._secret:
            return
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(
                self._host, int(self._port), limit=_TCP_STREAM_LIMIT
            ),
            timeout=1.0,
        )
        try:
            auth_bytes = (
                json.dumps({"type": "auth", "secret": self._secret}) + "\n"
            ).encode("utf-8")
            writer.write(auth_bytes)
            await writer.drain()
            await asyncio.wait_for(reader.readline(), timeout=1.0)
            writer.write((json.dumps(frame) + "\n").encode("utf-8"))
            await writer.drain()
        finally:
            writer.close()
            with contextlib.suppress(OSError, Exception):
                await writer.wait_closed()

    async def _send_frame(self, frame: dict[str, Any]) -> None:
        if self._closed or self._detached_by_us:
            return
        if not self._loop_matches():
            with contextlib.suppress(OSError, ConnectionError, TimeoutError):
                await self._send_oneshot_frame(frame)
            return
        writer = self._writer
        if writer is None:
            return
        data = (json.dumps(frame) + "\n").encode("utf-8")
        async with self._write_lock:
            if self._writer is None or self._closed or self._detached_by_us:
                return
            writer.write(data)
            with contextlib.suppress(OSError, ConnectionError):
                await writer.drain()

    async def write(self, data: bytes) -> None:
        if not data or self._closed:
            return
        await self._send_frame(
            {"type": "stdin", "data_b64": base64.b64encode(data).decode("ascii")}
        )

    async def resize(self, cols: int, rows: int) -> None:
        if self._closed:
            return
        await self._send_frame({"type": "resize", "cols": int(cols), "rows": int(rows)})

    async def send_signal(self, sig_name: str = "SIGINT") -> None:
        if self._closed:
            return
        await self._send_frame({"type": "signal", "sig": sig_name})

    async def detach(self) -> None:
        """Close the control socket WITHOUT stopping the sidecar or child process."""

        if self._detached_by_us:
            return
        self._detached_by_us = True
        same_loop = self._loop_matches()
        writer = self._writer if same_loop else None
        if writer is not None:
            with contextlib.suppress(OSError, ConnectionError, TimeoutError):
                writer.write(b'{"type":"detach"}\n')
                await asyncio.wait_for(writer.drain(), timeout=0.5)
        if same_loop and self._read_task is not None:
            self._read_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._read_task
        self._finish_subscribers()
        if writer is not None:
            writer.close()
            with contextlib.suppress(OSError, TimeoutError, Exception):
                await asyncio.wait_for(writer.wait_closed(), timeout=0.5)
        self._writer = None
        self._reader = None
        self._read_task = None

    async def close(self) -> None:
        """Explicitly stop the sidecar and child process."""

        same_loop = self._loop_matches()
        if not self._closed:
            with contextlib.suppress(OSError, ConnectionError, TimeoutError):
                await asyncio.wait_for(self._send_frame({"type": "stop"}), timeout=1.0)
        self._closed = True
        if same_loop and self._read_task is not None:
            try:
                await asyncio.wait_for(self._read_task, timeout=2.5)
            except TimeoutError, asyncio.CancelledError, Exception:
                self._read_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await self._read_task
        self._finish_subscribers()
        writer = self._writer if same_loop else None
        if writer is not None:
            writer.close()
            with contextlib.suppress(OSError, TimeoutError, Exception):
                await asyncio.wait_for(writer.wait_closed(), timeout=0.5)
        self._writer = None
        self._reader = None
        self._read_task = None
        with contextlib.suppress(OSError):
            remove_rc_runtime_entry(self._session_id)
        deadline = time.monotonic() + 0.8
        while is_pid_alive(self._sidecar_pid) and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        if is_pid_alive(self._pid):
            await asyncio.to_thread(kill_pid_tree_best_effort, int(self._pid or 0))
        if is_pid_alive(self._sidecar_pid):
            await asyncio.to_thread(
                kill_pid_tree_best_effort, int(self._sidecar_pid or 0)
            )


async def _wait_for_ready_file(
    ready_path: Path, proc: subprocess.Popen[Any], *, timeout: float
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if ready_path.is_file():
            with contextlib.suppress(OSError, json.JSONDecodeError):
                text = ready_path.read_text(encoding="utf-8").strip()
                if text:
                    data = json.loads(text)
                    if isinstance(data, dict) and data.get("port"):
                        return data
        if proc.poll() is not None:
            raise RuntimeError(
                f"Detached sidecar exited prematurely with code {proc.returncode}"
            )
        await asyncio.sleep(0.025)
    raise TimeoutError("Timed out waiting for detached sidecar ready signal")


# --------------------------------------------------------- CLI Entrypoint --


def _load_sidecar_config(args: argparse.Namespace) -> dict[str, Any]:
    if args.config_file:
        cfg_path = Path(args.config_file)
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        if data.get("unlink_config"):
            with contextlib.suppress(OSError):
                cfg_path.unlink()
        if not isinstance(data, dict):
            raise ValueError("Sidecar config must be a JSON object")
        return data

    if args.config_stdin:
        raw = sys.stdin.read()
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("Sidecar stdin config must be a JSON object")
        return data

    if not args.secret_file:
        raise ValueError("--config-file, --config-stdin, or --secret-file is required")
    secret_path = Path(args.secret_file)
    secret = secret_path.read_text(encoding="utf-8").strip()
    if args.unlink_secret:
        with contextlib.suppress(OSError):
            secret_path.unlink()
    if not secret:
        raise ValueError("Sidecar secret file is empty")
    argv = list(args.command or [])
    if argv and argv[0] == "--":
        argv = argv[1:]
    if not argv:
        raise ValueError("Child command argv is required")
    return {
        "session_id": args.session_id,
        "harness": args.harness,
        "cwd": args.cwd,
        "title": args.title or f"{args.harness} — {Path(args.cwd).name}",
        "permission_mode": args.permission_mode,
        "cols": args.cols,
        "rows": args.rows,
        "secret": secret,
        "ready_file": args.ready_file or "",
        "register_runtime": True,
        "argv": argv,
    }


async def _run_sidecar(cfg: dict[str, Any]) -> int:
    if cfg.get("mcc_config_dir"):
        os.environ[CONFIG_DIR_ENV] = str(cfg["mcc_config_dir"])

    server = SidecarServer(
        session_id=str(cfg["session_id"]),
        harness=str(cfg.get("harness") or "terminal"),
        cwd=str(cfg["cwd"]),
        title=str(cfg.get("title") or cfg["session_id"]),
        permission_mode=str(cfg.get("permission_mode") or "ask"),
        argv=list(cfg["argv"]),
        env=cfg.get("env"),
        secret=str(cfg["secret"]),
        cols=int(cfg.get("cols") or 120),
        rows=int(cfg.get("rows") or 36),
        model=str(cfg.get("model") or ""),
        driver_tier=str(cfg.get("driver_tier") or "tier_3_pty"),
        origin=str(cfg.get("origin") or "rc_server"),
        register_runtime=bool(cfg.get("register_runtime", True)),
    )
    port = await server.start()
    ready_payload = {
        "port": port,
        "pid": server.child_pid,
        "sidecar_pid": os.getpid(),
    }
    ready_file = str(cfg.get("ready_file") or "").strip()
    if ready_file:
        _atomic_write_text(
            Path(ready_file), json.dumps(ready_payload) + "\n", private=True
        )
    else:
        sys.stdout.write(json.dumps(ready_payload) + "\n")
        sys.stdout.flush()

    loop = asyncio.get_running_loop()
    for sig_name in ("SIGTERM", "SIGINT"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            with contextlib.suppress(NotImplementedError, ValueError, RuntimeError):
                loop.add_signal_handler(sig, lambda: asyncio.create_task(server.stop()))

    await server.wait_until_stopped()
    await server.stop()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="my_claude_code.runtime.remote.sidecar",
        description="Detached Remote Control PTY sidecar worker.",
    )
    parser.add_argument("--config-file", default="")
    parser.add_argument("--config-stdin", action="store_true")
    parser.add_argument("--secret-file", default="")
    parser.add_argument("--unlink-secret", action="store_true")
    parser.add_argument("--ready-file", default="")
    parser.add_argument("--session-id", default="")
    parser.add_argument("--harness", default="terminal")
    parser.add_argument("--cwd", default=os.getcwd())
    parser.add_argument("--title", default="")
    parser.add_argument("--permission-mode", default="ask")
    parser.add_argument("--cols", type=int, default=120)
    parser.add_argument("--rows", type=int, default=36)
    parser.add_argument("command", nargs=argparse.REMAINDER)

    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg = _load_sidecar_config(args)
    return asyncio.run(_run_sidecar(cfg))


if __name__ == "__main__":
    raise SystemExit(main())
