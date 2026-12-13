"""Take the configured port back before binding it.

The rule this implements is the user's, and it is deliberately blunt: *when the
server starts, whatever is holding its port stops holding it.* Before 6.59.0 a
held port was a diagnosis and an exit -- the supervisor named the holder and
raised ``SystemExit(1)`` -- which is the correct instinct for a shared machine
and the wrong one for this program. The commonest holder by far is MCC's own
previous generation: a server that overran its drain, a duplicate the desktop
shell spawned into a start it could not see, or a child the update helper left
behind. Refusing to start because of one of those is refusing to recover.

Three policies, on ``SERVER_PORT_TAKEOVER``:

``always`` (default)
    Kill whoever holds the port. A holder that is *not* MCC gets one loud
    WARNING naming its image and pid before it is stopped -- the user asked for
    "force kill anything on the port", and the least this can do is say what it
    killed and leave that sentence in the log.
``mcc-only``
    Kill only a holder this module can positively identify as MCC. Anything
    else is left alone and the start fails with the old diagnosis. This is the
    setting for a machine where port 8082 might legitimately belong to someone
    else.
``never``
    6.58.4's behaviour exactly: wait a bounded moment for the port to free, and
    fail with the diagnosis if it does not.

**Identification is by process, not by HTTP.** A starting MCC answers 503, a
draining one answers 503 with a different marker, and one wedged before its
listener answers nothing at all -- so asking the port what it is cannot
distinguish MCC from a stranger, and asking it was how the desktop window came
to tell the user that MCC's own python.exe "is not the MCC server". The image
name and command line answer it without a request.
"""

import platform
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from my_claude_code.core import win32_process
from my_claude_code.core.mcc_processes import (
    MCC_COMMAND_SUBSTRINGS,
    MCC_IMAGE_NAMES,
    process_is_alive,
    stop_process,
)

from .port_diagnostics import PortOwner, diagnose_port_owner, wait_for_port_free

#: The platform this module's Windows branch is built for. A module attribute
#: so a test can pin it, exactly as ``core.mcc_processes`` does with its own.
_WINDOWS = platform.system() == "Windows"

# The two name lists this module matches on live in ``core.mcc_processes``, so
# there is exactly one place that says what an MCC process is called. They stay
# broad -- every command in the family, launchers included -- because the
# question asked here is narrow: *the process holding the port I am configured
# to bind* is, if it is ours at all, a server. ``core.mcc_processes`` answers
# the opposite-shaped question ("sweep the machine for servers") and must be
# far stricter; see its module docstring for why a substring test is fatal
# there and free here.

#: How long to wait for a killed holder to actually release the socket. A
#: terminated process on Windows can hold a listening socket for a beat after
#: the handle count drops, and binding into that beat is a bind failure with a
#: misleading message.
RELEASE_WAIT_SECONDS = 8.0

#: Seconds between the polite stop and the forced one.
TERMINATE_GRACE_SECONDS = 3.0


@dataclass(frozen=True, slots=True)
class ProcessIdentity:
    """What a pid is, as far as the operating system will say."""

    pid: int
    image: str | None
    command: str | None
    #: Whether ``command`` is the answer to a read (including "read and
    #: empty") rather than the absence of one. ``True`` by default, mirroring
    #: W1's ``NativeProcess.command_unreadable = False``: every constructor
    #: that predates this field passed a command it had read. ``False`` when
    #: the process exists and the command line could not be read -- a class-60
    #: refusal, a handle this process may not open, or a pid the OS did not
    #: describe at all -- which is "cannot tell", not "not ours".
    command_readable: bool = True

    @property
    def is_mcc(self) -> bool:
        """Whether this process is one of ours.

        False for "cannot tell": a process this module cannot identify is
        treated as a stranger, so ``mcc-only`` never kills something it merely
        failed to read. ``command_readable`` deliberately plays no part here
        (W5): "unknown" changes the *kind* the window is told, never this
        conservative stop decision.
        """

        image = (self.image or "").lower()
        stem = Path(image).stem
        if stem.startswith(MCC_IMAGE_NAMES):
            return True
        command = (self.command or "").lower()
        return any(needle in command for needle in MCC_COMMAND_SUBSTRINGS)

    def describe(self) -> str:
        name = self.image or "an unidentified process"
        return f"{name} (pid {self.pid})"


@dataclass(frozen=True, slots=True)
class TakeoverOutcome:
    """What the takeover did, for the caller to log and the tests to assert."""

    #: True when the port is free to bind now.
    free: bool
    #: The holder found, if any.
    identity: ProcessIdentity | None
    #: What happened, one of ``free``/``killed``/``refused``/``failed``.
    action: str

    def describe(self) -> str:
        if self.identity is None:
            return "the port was already free"
        return f"{self.action} {self.identity.describe()}"


def _posix_identity(pid: int) -> ProcessIdentity:
    command = None
    image = None
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        command_readable = True
    except OSError:
        # No ``/proc`` entry, no permission, or not Linux at all: the process
        # may exist, but its command line was not read.
        raw = b""
        command_readable = False
    if raw:
        command = raw.replace(b"\0", b" ").decode("utf-8", errors="replace").strip()
    try:
        image = Path(f"/proc/{pid}/comm").read_text(encoding="utf-8").strip() or None
    except OSError:
        image = None
    return ProcessIdentity(
        pid=pid,
        image=image,
        command=command,
        command_readable=command_readable,
    )


def identify_process(pid: int, *, timeout: float = 5.0) -> ProcessIdentity:
    """Best-effort image name and command line for ``pid``. Read-only.

    On Windows one ``OpenProcess`` handle answers both questions
    (``core.win32_process.process_identity``, 8.86.26): ``tasklist`` plus a
    five-second PowerShell CIM query became one class-60 read, so the old
    "only ask for the command line when the image is a bare interpreter"
    escalation is gone -- it existed to avoid a second spawn, and the native
    read costs microseconds. ``timeout`` stays in the signature for the
    callers; nothing on the Windows path has a subprocess to bound.

    Q7: there is no WMI fallback. A pid that cannot be opened keeps the image
    name its Toolhelp row carries (the name ``tasklist`` printed) with no
    command; a pid that is not on the machine at all gets neither. Both are
    reported as ``command_readable=False``. Every decision still reads that as
    "not ours" (the conservative rule); what W5 adds is the *reported kind*,
    ``unknown``, so the window no longer calls such a holder a stranger.
    """

    if not _WINDOWS:
        return _posix_identity(pid)
    native = (
        win32_process.process_identity(pid) if win32_process._NATIVE_AVAILABLE else None
    )
    if native is None:
        return ProcessIdentity(
            pid=pid, image=None, command=None, command_readable=False
        )
    return ProcessIdentity(
        pid=pid,
        image=native.image,
        command=native.command,
        command_readable=_command_line_was_read(native),
    )


def _command_line_was_read(native: win32_process.NativeProcess) -> bool:
    """Whether W1's record says the command line was actually read.

    ``NativeProcess.command_unreadable`` is true only when a handle was opened
    and the read failed, so its complement is not "readable": W1's
    ``process_identity`` also returns a record for a pid it could not open at
    all -- an elevated server, ``System`` -- with the Toolhelp image, no
    command, and ``command_unreadable=False`` ("there was no read to fail").

    The two records are told apart by the shape W1 gives them: the opened path
    sets ``parent_pid=None`` and fills at least one enrichment field; the
    could-not-open path fills ``parent_pid`` from the Toolhelp row and leaves
    every opened-only field ``None``. A read that returned nothing (including
    an empty string) is readable; a read that never happened is not.
    """

    if native.command_unreadable:
        return False
    if native.command is not None:
        return True
    return (
        native.parent_pid is None
        or native.executable is not None
        or native.started_at is not None
    )


def identity_for_owner(
    owner: PortOwner | None, *, timeout: float = 5.0
) -> ProcessIdentity | None:
    """Turn a listener's pid into what that process actually is.

    Split from :func:`identify_port_holder` so a caller that has already asked
    who holds the port -- ``cli.desktop`` does, for its conflict message -- can
    identify it without a second ``netstat``.
    """

    if owner is None or owner.pid is None:
        return None
    identity = identify_process(owner.pid, timeout=timeout)
    if identity.image is None and owner.name:
        # The listener's own rung named the image. That is still not a read of
        # the command line, so the readability fact travels with it unchanged.
        identity = ProcessIdentity(
            pid=owner.pid,
            image=owner.name,
            command=identity.command,
            command_readable=identity.command_readable,
        )
    return identity


def identify_port_holder(
    host: str, port: int, *, timeout: float = 5.0
) -> ProcessIdentity | None:
    """Who holds ``host:port`` right now, by process. Never signals anyone."""

    return identity_for_owner(
        diagnose_port_owner(host, port, timeout=timeout), timeout=timeout
    )


def _kill(pid: int) -> bool:
    """Stop ``pid``, politely first. Returns whether the signal was delivered.

    The ask-wait-terminate escalation itself lives in ``core.mcc_processes``,
    which is also what the stale-server sweep uses: one implementation of
    "stop exactly this pid", so a change to the escalation cannot apply to one
    caller and not the other.
    """

    return stop_process(pid, grace=TERMINATE_GRACE_SECONDS)


def _alive(pid: int) -> bool:
    return process_is_alive(pid)


def take_port(
    host: str,
    port: int,
    policy: str,
    *,
    wait_seconds: float = RELEASE_WAIT_SECONDS,
) -> TakeoverOutcome:
    """Make ``host:port`` bindable under ``policy``. Returns what it did.

    Never raises: a takeover that cannot happen is an outcome the supervisor
    reports, not an exception it has to catch on the one path where a clear
    message matters most.
    """

    identity = identify_port_holder(host, port)
    if identity is None:
        # Either nothing holds it (a race with a stopping generation) or the
        # holder could not be identified. Both are "wait and see"; a takeover
        # with no pid to take it from has nothing to do.
        free = wait_for_port_free(host, port, timeout=wait_seconds)
        return TakeoverOutcome(
            free=free, identity=None, action="free" if free else "failed"
        )

    if policy == "never":
        logger.error(
            "Port {port} is held by {who} and SERVER_PORT_TAKEOVER=never, so "
            "nothing was stopped.",
            port=port,
            who=identity.describe(),
        )
        return TakeoverOutcome(free=False, identity=identity, action="refused")

    if policy == "mcc-only" and not identity.is_mcc:
        logger.error(
            "Port {port} is held by {who}, which is not My Claude Code, and "
            "SERVER_PORT_TAKEOVER=mcc-only. Nothing was stopped.",
            port=port,
            who=identity.describe(),
        )
        return TakeoverOutcome(free=False, identity=identity, action="refused")

    if identity.is_mcc:
        logger.warning(
            "Port {port} is held by a previous My Claude Code process, {who}. "
            "Stopping it and taking the port.",
            port=port,
            who=identity.describe(),
        )
    else:
        # The loud one. Killing a stranger's process is the user's explicit
        # instruction, and a line in the log naming what was killed is the
        # least this owes them.
        logger.warning(
            "SERVER_PORT_TAKEOVER=always: stopping {who}, which is NOT My "
            "Claude Code but is holding port {port}. Set "
            "SERVER_PORT_TAKEOVER=mcc-only to stop only My Claude Code's own "
            "processes, or never to stop nothing.",
            who=identity.describe(),
            port=port,
        )

    _kill(identity.pid)
    free = wait_for_port_free(host, port, timeout=wait_seconds)
    if not free:
        logger.error(
            "Stopped {who} but port {port} is still not bindable.",
            who=identity.describe(),
            port=port,
        )
    return TakeoverOutcome(
        free=free, identity=identity, action="stopped" if free else "failed"
    )
