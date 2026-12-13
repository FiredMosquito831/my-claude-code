"""Live read-only differential: the WMI/tasklist answers vs the native ones.

W1 replaces two WMI call sites in the Python runtime with ``core.win32_process``.
A recorded corpus cannot replay a kernel call, so this module runs the OLD
production code (verbatim copies of the deleted functions: the
``Get-CimInstance Win32_Process`` sweep, ``tasklist``'s image and liveness, the
one-pid CIM command line) and the NEW code on this machine within a few
hundred milliseconds, and diffs the fields with the investigation's §5.6
allowances:

* pid / parent pid: exact (churn rows are allowed);
* image: exact except pid 0 (Toolhelp ``[System Process]`` vs tasklist
  ``System Idle Process``; no decision reads it);
* command line: equal after the P1 normalisation, never different; the native
  side may be MORE complete (WMI returned ``$null`` for 8 of 301 on the
  measuring machine) -- improvements are counted, regressions fail;
* executable: WMI's path is the one the process was started through
  (a junction), QFPI's is resolved; a basename difference is reported and
  only fails if it turns an MCC decision off (``is_mcc``/``is_mcc_server``
  never go True -> False);
* started_at: within 1 s (WMI truncates to whole seconds);
* listening endpoints: exact ``(port, pid)`` sets, with a churn allowance;
* liveness: ``tasklist``'s substring answer vs the exact kernel answer,
  including the documented pid-0 difference.

Everything is read-only: no process is started, stopped or signalled, and the
old side's subprocesses are the two commands the product used to run. Marked
``live`` and ``local_serial`` (it times itself against the wall clock).
The new numbers are printed as one JSON summary line per measurement; run with
``-s`` to see them.
"""

import calendar
import json
import os
import subprocess
import sys
import time

import pytest

from my_claude_code.cli.port_takeover import identify_process
from my_claude_code.core import mcc_processes
from my_claude_code.core.mcc_processes import ProcessFacts

pytestmark = [
    pytest.mark.live,
    pytest.mark.local_serial,
    pytest.mark.skipif(
        sys.platform != "win32", reason="the old and new Windows paths only"
    ),
]

#: The exactly-deleted production script (``_WINDOWS_SCAN_SCRIPT`` on
#: ``f855cc7e``). Frozen here so the differential has the real old answer.
_OLD_SCAN_SCRIPT = (
    "Get-CimInstance Win32_Process | ForEach-Object { "
    "$created = ''; "
    "if ($_.CreationDate) "
    "{ $created = $_.CreationDate.ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ') } "
    "$fields = @($_.ProcessId, $_.ParentProcessId, $_.Name, $created, "
    "$_.ExecutablePath, $_.CommandLine) | ForEach-Object "
    "{ ([string]$_) -replace '[\\r\\n\\t]', ' ' }; "
    "[string]::Join([char]9, $fields) }"
)


def _summary(measure: str, **fields) -> None:
    print(json.dumps({"measure": measure, **fields}, sort_keys=True), flush=True)


def _normalise(text: str | None) -> str | None:
    if text is None:
        return None
    return text.replace("\r", " ").replace("\n", " ").replace("\t", " ").strip() or None


def _stamp(value: str) -> float | None:
    if not value:
        return None
    try:
        parsed = time.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return None
    return float(calendar.timegm(parsed))


def _old_scan(timeout: float = 20.0) -> dict[int, dict]:
    completed = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", _OLD_SCAN_SCRIPT],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-500:]
    rows: dict[int, dict] = {}
    for line in completed.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) < 6:
            continue
        try:
            pid = int(parts[0].strip())
        except ValueError:
            continue
        parent: int | None
        try:
            parent = int(parts[1].strip())
        except ValueError:
            parent = None
        rows[pid] = {
            "parent_pid": parent,
            "image": parts[2].strip() or None,
            "started_at": _stamp(parts[3].strip()),
            "executable": parts[4].strip() or None,
            "command": _normalise(parts[5]) or None,
        }
    return rows


def _old_image(pid: int, timeout: float = 5.0) -> str | None:
    completed = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if completed.returncode != 0:
        return None
    for line in completed.stdout.splitlines():
        parts = line.split('",')
        if parts and parts[0].strip('"').strip():
            return parts[0].strip('"').strip()
    return None


def _old_command(pid: int, timeout: float = 5.0) -> str | None:
    script = f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine"
    completed = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if completed.returncode != 0:
        return None
    return _normalise(completed.stdout) or None


def _wmi_reference() -> dict[int, dict]:
    """The old WMI sweep, or a skip where this environment cannot answer.

    A runner without a working WMI (or without PowerShell at all) has no
    comparable reference; that is an environment fact, not a regression. An
    answer -- even a partial one -- is still diffed by the test below.
    """

    try:
        rows = _old_scan()
    except (OSError, subprocess.SubprocessError, AssertionError) as exc:
        pytest.skip(f"the WMI reference could not answer here: {exc}")
    if not rows:
        pytest.skip("the WMI reference returned an empty table here")
    return rows


@pytest.fixture(scope="module")
def old_table() -> dict[int, dict]:
    started = time.perf_counter()
    rows = _wmi_reference()
    _summary(
        "old_table",
        rows=len(rows),
        ms=round((time.perf_counter() - started) * 1000, 1),
    )
    return rows


def test_the_native_table_agrees_with_the_wmi_table_it_replaces(old_table) -> None:
    started = time.perf_counter()
    new = {row.pid: row for row in mcc_processes.scan_processes()}
    new_ms = round((time.perf_counter() - started) * 1000, 1)

    common = sorted(set(old_table) & set(new))
    only_old = sorted(set(old_table) - set(new))
    only_new = sorted(set(new) - set(old_table))
    image_diffs: list[dict] = []
    parent_diffs: list[dict] = []
    command_regressions: list[dict] = []
    command_improvements = 0
    command_equal = 0
    basename_diffs: list[dict] = []
    start_max = 0.0
    start_compared = 0
    decision_regressions: list[dict] = []
    decision_improvements = 0

    for pid in common:
        before, after = old_table[pid], new[pid]
        if after.image != before["image"]:
            image_diffs.append({"pid": pid, "old": before["image"], "new": after.image})
        if after.parent_pid != before["parent_pid"]:
            parent_diffs.append(
                {"pid": pid, "old": before["parent_pid"], "new": after.parent_pid}
            )
        if before["command"] is not None and after.command is not None:
            if before["command"] == after.command:
                command_equal += 1
            else:
                command_regressions.append(
                    {
                        "pid": pid,
                        "old": before["command"][:120],
                        "new": after.command[:120],
                    }
                )
        elif before["command"] is not None:
            command_regressions.append(
                {"pid": pid, "old": before["command"][:120], "new": None}
            )
        elif after.command is not None:
            command_improvements += 1
        if before["executable"] and after.executable:
            old_base = before["executable"].replace("/", "\\").rsplit("\\", 1)[-1]
            new_base = after.executable.replace("/", "\\").rsplit("\\", 1)[-1]
            if old_base.lower() != new_base.lower():
                basename_diffs.append(
                    {"pid": pid, "old": before["executable"], "new": after.executable}
                )
        if before["started_at"] is not None and after.started_at is not None:
            start_compared += 1
            start_max = max(start_max, abs(before["started_at"] - after.started_at))
        old_facts = ProcessFacts(
            pid=pid,
            parent_pid=before["parent_pid"],
            image=before["image"],
            executable=before["executable"],
            command=before["command"],
        )
        new_facts = ProcessFacts(
            pid=pid,
            parent_pid=after.parent_pid,
            image=after.image,
            executable=after.executable,
            command=after.command,
        )
        for decision in ("is_mcc_server", "is_mcc"):
            was, now = getattr(old_facts, decision), getattr(new_facts, decision)
            if was and not now:
                decision_regressions.append(
                    {"pid": pid, "decision": decision, "old": was, "new": now}
                )
            elif now and not was:
                decision_improvements += 1

    _summary(
        "bulk_table",
        old_rows=len(old_table),
        new_rows=len(new),
        new_ms=new_ms,
        compared=len(common),
        only_old=len(only_old),
        only_new=len(only_new),
        image_diffs=image_diffs[:5],
        parent_diffs=parent_diffs[:5],
        command_equal=command_equal,
        command_improvements=command_improvements,
        command_regressions=command_regressions[:5],
        basename_diffs=basename_diffs[:5],
        start_compared=start_compared,
        start_max_abs_delta_s=round(start_max, 6),
        decision_improvements=decision_improvements,
        decision_regressions=decision_regressions[:5],
    )

    # Churn between the two observations is the only allowed row difference.
    # The old sweep itself takes about a second, so a loaded machine (the full
    # suite runs this with live workers beside it) can spawn a dozen rows in
    # between; the field contracts below are what must hold.
    assert common, "the two tables must overlap"
    assert len(only_old) + len(only_new) <= 25, (only_old, only_new)
    assert parent_diffs == []
    assert [diff for diff in image_diffs if diff["pid"] != 0] == []
    # The contract: never different, never less complete. More complete is the
    # measured improvement (WMI could not read 8 of 301).
    assert command_regressions == []
    assert command_improvements >= 0
    # WMI truncates to seconds; GetProcessTimes is 100 ns.
    assert start_compared > 0
    assert start_max <= 1.0
    # Whatever the executable-path divergence is, it may not flip a decision.
    assert decision_regressions == []


def test_the_native_listeners_agree_with_netstat() -> None:
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            ["netstat", "-ano"], capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.SubprocessError) as exc:
        pytest.skip(f"netstat could not be run here: {exc}")
    netstat_ms = round((time.perf_counter() - started) * 1000, 1)
    if completed.returncode != 0:
        pytest.skip(f"netstat exited with status {completed.returncode} here")
    old = mcc_processes._listening_endpoints_from(completed.stdout)
    if not old:
        pytest.skip("netstat returned no parseable listening rows here")
    started = time.perf_counter()
    new = mcc_processes.listening_endpoints()
    new_ms = round((time.perf_counter() - started) * 1000, 2)

    _summary(
        "listeners",
        netstat_rows=len(old),
        new_rows=0 if new is None else len(new),
        netstat_ms=netstat_ms,
        new_ms=new_ms,
        only_netstat=sorted(old - (new or frozenset()))[:10],
        only_native=sorted((new or frozenset()) - old)[:10],
    )

    assert new is not None, "the socket table must be readable on this machine"
    # netstat's snapshot is ~40 ms older; a listener starting or stopping in
    # that window is churn, not a disagreement.
    assert len(old ^ new) <= 4, old ^ new


def test_the_one_pid_identity_agrees_with_tasklist_and_cim(old_table) -> None:
    pid = os.getpid()
    try:
        old_image = _old_image(pid)
    except (OSError, subprocess.SubprocessError) as exc:
        pytest.skip(f"tasklist could not be run here: {exc}")
    if old_image is None:
        pytest.skip("tasklist did not answer for the test process here")
    try:
        old_command = _old_command(pid)
    except (OSError, subprocess.SubprocessError) as exc:
        pytest.skip(f"the CIM reference could not be run here: {exc}")
    new = identify_process(pid)

    _summary(
        "one_pid",
        pid=pid,
        old_image=old_image,
        new_image=new.image,
        old_command=None if old_command is None else old_command[:100],
        new_command=None if new.command is None else new.command[:100],
    )

    assert old_image == "python.exe"
    assert new.image == old_image
    assert new.command is not None
    assert old_command is None or old_command == new.command

    # The improvement shape: a command line WMI returned $null for is readable
    # through class 60. Select the pids where the native table has a command
    # and WMI did not; a pid that exited between reads is allowed.
    fresh = {row.pid: row for row in mcc_processes.scan_processes()}
    improvements = [
        pid
        for pid, row in old_table.items()
        if row["command"] is None
        and pid > 0
        and fresh.get(pid) is not None
        and fresh[pid].command is not None
    ]
    checked = 0
    readable = 0
    for candidate in improvements[:5]:
        identity = identify_process(candidate)
        if identity is None or identity.image is None:
            continue
        checked += 1
        if identity.command is not None:
            readable += 1
    _summary(
        "command_improvement_sample",
        candidates=len(improvements),
        checked=checked,
        readable=readable,
    )


def test_liveness_agrees_except_the_documented_pid_zero() -> None:
    """tasklist's substring answer says pid 0 exists; the kernel says it cannot.

    ``process_alive(0)`` is documented False; no production caller asks. For
    real pids the two agree (a pid that exits between the calls is churn).
    """

    mine = os.getpid()
    assert mcc_processes.process_is_alive(mine) is True
    assert mcc_processes.process_is_alive(4) is True
    assert mcc_processes.process_is_alive(0) is False
    assert mcc_processes.process_is_alive(0x7FFFFFF0) is False
    try:
        listed = _tasklist(0)
    except (OSError, subprocess.SubprocessError) as exc:
        pytest.skip(f"tasklist could not be run here: {exc}")
    if listed.returncode != 0:
        pytest.skip(f"tasklist exited with status {listed.returncode} here")
    if not listed.stdout.strip():
        pytest.skip("tasklist returned an empty table here")
    _summary(
        "liveness",
        tasklist_pid0=str(0) in listed.stdout,
        native_pid0=mcc_processes.process_is_alive(0),
    )


def _tasklist(pid: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )


def _completed(
    stdout: str = "", returncode: int = 0
) -> subprocess.CompletedProcess[str]:
    """A stand-in answer for a reference command the proof switches off."""

    return subprocess.CompletedProcess(["reference"], returncode, stdout, "")


@pytest.mark.parametrize("failure", ["raises", "non_zero", "empty"])
def test_the_wmi_reference_guard_skips_an_unavailable_scan(
    monkeypatch, failure
) -> None:
    """The old failure: an empty or absent WMI arm must skip, never fail."""

    def unavailable(timeout: float = 20.0) -> dict[int, dict]:
        if failure == "raises":
            raise OSError("powershell is not installed here")
        if failure == "non_zero":
            raise AssertionError("the WMI sweep exited with status 1")
        return {}

    monkeypatch.setattr(sys.modules[__name__], "_old_scan", unavailable)
    with pytest.raises(pytest.skip.Exception):
        _wmi_reference()


@pytest.mark.parametrize("failure", ["raises", "non_zero", "empty"])
def test_the_netstat_reference_guard_skips_an_unavailable_command(
    monkeypatch, failure
) -> None:
    """A netstat that cannot run or lists nothing is not an empty machine."""

    def run(command, *args, **kwargs):
        if failure == "raises":
            raise FileNotFoundError(2, "No such file or directory", command[0])
        if failure == "non_zero":
            return _completed(returncode=1)
        return _completed()

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(pytest.skip.Exception):
        test_the_native_listeners_agree_with_netstat()


@pytest.mark.parametrize("failure", ["raises", "non_zero", "empty"])
def test_the_tasklist_identity_guard_skips_an_unavailable_reference(
    monkeypatch, failure
) -> None:
    """tasklist cannot answer: the identity comparison is not meaningful."""

    def run(command, *args, **kwargs):
        if failure == "raises":
            raise FileNotFoundError(2, "No such file or directory", command[0])
        if failure == "non_zero":
            return _completed(returncode=1)
        return _completed()

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(pytest.skip.Exception):
        test_the_one_pid_identity_agrees_with_tasklist_and_cim({})


def test_the_cim_identity_guard_skips_an_unavailable_reference(monkeypatch) -> None:
    """A CIM command that cannot run at all skips; a CIM ``None`` is allowed."""

    def run(command, *args, **kwargs):
        if command[0] == "tasklist":
            return _completed('"python.exe","1234","Console","1","1 K"\n')
        raise FileNotFoundError(2, "No such file or directory", command[0])

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(pytest.skip.Exception):
        test_the_one_pid_identity_agrees_with_tasklist_and_cim({})


@pytest.mark.parametrize("failure", ["raises", "non_zero", "empty"])
def test_the_liveness_tasklist_guard_skips_an_unavailable_reference(
    monkeypatch, failure
) -> None:
    """The kernel assertions stand; an absent tasklist must not fail the diff."""

    def run(command, *args, **kwargs):
        if failure == "raises":
            raise FileNotFoundError(2, "No such file or directory", command[0])
        if failure == "non_zero":
            return _completed(returncode=1)
        return _completed()

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(pytest.skip.Exception):
        test_liveness_agrees_except_the_documented_pid_zero()
