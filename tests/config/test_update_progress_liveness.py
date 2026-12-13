"""The update gate's liveness oracle: kernel answers equal the parser it replaced.

8.86.27 replaces the Windows arm of ``config.update_progress._pid_is_running``
-- ``tasklist /FI "PID eq N"`` with a 10 s bound, run on the readiness path's
event loop -- with ``OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION)`` +
``GetExitCodeProcess`` through ``ctypes``. ``config`` is a leaf (it may import
nothing first-party), so the primitive is a duplicate of ``core.win32_process``
rather than an import of it.

The update gate's whole safety argument is that the two answers are the SAME
(``helper_is_alive``/``lock_owner_is_alive`` read ``False`` as "the helper is
gone", which is what licenses a second installer). So the reference here is a
frozen copy of the exact parser that was deleted, run live beside the new
helper: every live, dead, absent and unopenable pid must answer identically,
and any difference fails this module.
"""

import os
import subprocess
import sys

import pytest

from my_claude_code.config import update_progress


def _reference_pid_is_running(pid: int) -> bool | None:
    """The exact Windows arm of ``_pid_is_running`` on v8.86.26, frozen."""

    if pid <= 0:
        return False
    try:
        completed = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=0x08000000,  # CREATE_NO_WINDOW
            check=False,
        )
    except OSError, subprocess.SubprocessError:
        return None
    if completed.returncode != 0:
        return None
    # tasklist answers a filter that matched nothing with a sentence on
    # stdout ("INFO: No tasks are running...") rather than a non-zero status.
    return f'"{pid}"' in completed.stdout


def _live_pids(limit: int = 25) -> list[int]:
    """Pids ``tasklist`` just listed -- live by construction (one spawn).

    A tasklist that cannot run, exits non-zero or returns no parseable rows
    is an environment without the reference, so the comparison skips: there
    is nothing to compare against, and that is not a regression.
    """

    try:
        completed = subprocess.run(
            ["tasklist", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        pytest.skip(f"tasklist could not be run here: {exc}")
    if completed.returncode != 0:
        pytest.skip(f"tasklist exited with status {completed.returncode} here")
    pids: list[int] = []
    for line in completed.stdout.splitlines():
        parts = line.split('",')
        if len(parts) < 2:
            continue
        try:
            pids.append(int(parts[1].strip('"')))
        except ValueError:
            continue
        if len(pids) >= limit:
            break
    if not pids:
        pytest.skip("tasklist returned no parseable table here")
    if len(pids) < 20:
        pytest.skip(f"tasklist listed only {len(pids)} pids here")
    return pids


def _dead_pids(count: int = 3) -> list[int]:
    """Pids of children that have exited and been reaped (never running now)."""

    pids: list[int] = []
    for _ in range(count):
        child = subprocess.Popen(["cmd", "/c", "exit", "0"])
        child.wait()
        pids.append(child.pid)
    return pids


def _absent_pids(count: int = 2) -> list[int]:
    """Pids that are not on the machine at all."""

    taken = set(_live_pids(limit=10_000))
    pids: list[int] = []
    candidate = 4_000_000
    while len(pids) < count:
        if candidate not in taken:
            pids.append(candidate)
        candidate += 4
    return pids


@pytest.mark.skipif(os.name != "nt", reason="the Windows tasklist parser only")
@pytest.mark.local_serial
def test_live_pids_answer_exactly_as_the_tasklist_parser_did() -> None:
    """>= 20 live pids: every one must agree, or the update gate changed."""

    differences = []
    checked = 0
    for pid in _live_pids():
        old = _reference_pid_is_running(pid)
        if old is None:
            pytest.skip(f"the tasklist reference could not answer for pid {pid} here")
        new = update_progress._pid_is_running(pid)
        checked += 1
        if old == new:
            continue
        # A pid that exited between the two readings is churn, not a mapping
        # difference: ask the reference again, against the same instant the
        # kernel answered for. A real difference is still there; a process
        # that has gone answers ``False`` both ways.
        if _reference_pid_is_running(pid) == new:
            continue
        differences.append((pid, old, new))
    assert checked >= 20
    assert differences == []


@pytest.mark.skipif(os.name != "nt", reason="the Windows tasklist parser only")
@pytest.mark.local_serial
def test_dead_absent_and_unopenable_pids_answer_exactly_as_before() -> None:
    """A dead pid, a never-used pid and an unopenable one, side by side."""

    cases = [(pid, "dead") for pid in _dead_pids()]
    cases += [(pid, "absent") for pid in _absent_pids()]
    # pid 4 (System) exists and cannot be opened: tasklist still listed it, so
    # the old answer was True (ERROR_ACCESS_DENIED maps to "alive").
    cases += [(4, "open denied")]
    # The callers' own guard, ahead of the platform arm on both sides.
    cases += [(0, "zero"), (-1, "negative")]

    differences = []
    for pid, kind in cases:
        old = _reference_pid_is_running(pid)
        if old is None:
            pytest.skip(f"the tasklist reference could not answer for pid {pid} here")
        new = update_progress._pid_is_running(pid)
        if old == new:
            continue
        # Same churn rule as the live set: a pid reused or released between
        # the two readings must agree with the reference when asked again.
        if _reference_pid_is_running(pid) == new:
            continue
        differences.append((pid, kind, old, new))
    assert differences == []


@pytest.mark.skipif(os.name != "nt", reason="the kernel arm is Windows-only")
def test_an_unopenable_process_is_alive_and_a_dead_pid_is_not() -> None:
    """The two mappings the gate depends on, stated once without tasklist."""

    assert update_progress._pid_is_running(4) is True
    assert update_progress._pid_is_running(os.getpid()) is True
    assert update_progress._pid_is_running(0) is False
    assert update_progress._pid_is_running(-1) is False


@pytest.mark.skipif(os.name != "nt", reason="the kernel arm is Windows-only")
def test_the_helper_spawns_nothing(monkeypatch) -> None:
    """Zero spawns: the readiness path's 10 s tasklist cannot run any more."""

    def refuse(*args, **kwargs):
        raise AssertionError("_pid_is_running must not create a process")

    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)

    assert update_progress._pid_is_running(os.getpid()) is True
    assert update_progress._pid_is_running(0) is False
    assert update_progress._pid_is_running(-1) is False
    # pid 4 is unopenable here, which is a kernel answer too, not an exception.
    assert update_progress._pid_is_running(4) is True


class _FakeKernel32:
    """The three calls ``_windows_pid_is_running`` makes, answered by a table."""

    def __init__(self, opens, exit_codes, reads=True) -> None:
        self.opens = opens
        self.exit_codes = exit_codes
        self.reads = reads
        self.closed: list[int] = []
        self.OpenProcess = self._open
        self.GetExitCodeProcess = self._exit_code
        self.CloseHandle = self._close

    def _open(self, access, inherit, pid):
        return self.opens.get(pid, 0)

    def _exit_code(self, handle, code_pointer):
        if not self.reads:
            return 0
        code_pointer._obj.value = self.exit_codes.get(handle, 0)
        return 1

    def _close(self, handle):
        self.closed.append(handle)


def _fake_kernel(monkeypatch, kernel) -> None:
    monkeypatch.setattr(update_progress, "_KERNEL32", kernel)


def _last_error(monkeypatch, value: int) -> None:
    """``ctypes.get_last_error`` is Windows-only; the arm under test is too."""

    monkeypatch.setattr(
        update_progress.ctypes, "get_last_error", lambda: value, raising=False
    )


def test_the_mapping_of_open_process_failures(monkeypatch) -> None:
    """87 -> dead, 5 -> alive, anything else -> cannot tell (the old answers)."""

    kernel = _FakeKernel32(opens={}, exit_codes={})
    _fake_kernel(monkeypatch, kernel)

    _last_error(monkeypatch, 87)
    assert update_progress._windows_pid_is_running(1234) is False

    _last_error(monkeypatch, 5)
    assert update_progress._windows_pid_is_running(1234) is True

    _last_error(monkeypatch, 0)
    assert update_progress._windows_pid_is_running(1234) is None


def test_the_mapping_of_exit_codes(monkeypatch) -> None:
    """STILL_ACTIVE -> True, an exit code -> False, a failed read -> None."""

    kernel = _FakeKernel32(opens={100: 7, 200: 8}, exit_codes={7: 259, 8: 0})
    _fake_kernel(monkeypatch, kernel)

    assert update_progress._windows_pid_is_running(100) is True
    assert update_progress._windows_pid_is_running(200) is False
    assert kernel.closed == [7, 8]

    unreadable = _FakeKernel32(opens={300: 9}, exit_codes={}, reads=False)
    _fake_kernel(monkeypatch, unreadable)
    assert update_progress._windows_pid_is_running(300) is None
    # Every opened handle is closed, whatever the answer.
    assert unreadable.closed == [9]


def test_no_kernel32_answers_cannot_tell(monkeypatch) -> None:
    """The old arm answered ``None`` when tasklist could not be started."""

    monkeypatch.setattr(update_progress, "_KERNEL32", None)
    assert update_progress._windows_pid_is_running(1234) is None


def test_the_gate_reads_the_same_three_answers(monkeypatch) -> None:
    """The decision-level use: unknown is alive, and only ``False`` is gone."""

    monkeypatch.setattr(update_progress, "_pid_is_running", lambda pid: True)
    assert update_progress.helper_is_alive({"stage": "installing", "helper_pid": 10})
    monkeypatch.setattr(update_progress, "_pid_is_running", lambda pid: None)
    assert update_progress.helper_is_alive({"stage": "installing", "helper_pid": 10})
    monkeypatch.setattr(update_progress, "_pid_is_running", lambda pid: False)
    assert not update_progress.helper_is_alive(
        {"stage": "installing", "helper_pid": 10}
    )


def _completed(
    stdout: str = "", returncode: int = 0
) -> subprocess.CompletedProcess[str]:
    """A stand-in answer for the reference command the proof switches off."""

    return subprocess.CompletedProcess(["reference"], returncode, stdout, "")


@pytest.mark.parametrize("failure", ["raises", "non_zero", "empty", "unparseable"])
def test_the_live_pid_reference_guard_skips_an_unavailable_tasklist(
    monkeypatch, failure
) -> None:
    """A tasklist that cannot answer must skip, not fail the equality test."""

    def run(command, *args, **kwargs):
        if failure == "raises":
            raise FileNotFoundError(2, "No such file or directory", command[0])
        if failure == "non_zero":
            return _completed(returncode=1)
        if failure == "empty":
            return _completed()
        return _completed("not a process table\n")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(pytest.skip.Exception):
        _live_pids()


def test_the_live_answer_guard_skips_when_tasklist_stops(monkeypatch) -> None:
    """A reference that stops answering mid-run is not a mapping difference."""

    module = sys.modules[__name__]
    monkeypatch.setattr(module, "_live_pids", lambda limit=25: [os.getpid()])
    monkeypatch.setattr(module, "_reference_pid_is_running", lambda pid: None)
    with pytest.raises(pytest.skip.Exception):
        test_live_pids_answer_exactly_as_the_tasklist_parser_did()


def test_the_dead_and_absent_guard_skips_when_tasklist_stops(monkeypatch) -> None:
    """The same guard covers the dead/absent/unopenable comparison."""

    module = sys.modules[__name__]
    monkeypatch.setattr(module, "_dead_pids", lambda count=3: [1234])
    monkeypatch.setattr(module, "_absent_pids", lambda count=2: [2345])
    monkeypatch.setattr(module, "_reference_pid_is_running", lambda pid: None)
    with pytest.raises(pytest.skip.Exception):
        test_dead_absent_and_unopenable_pids_answer_exactly_as_before()
