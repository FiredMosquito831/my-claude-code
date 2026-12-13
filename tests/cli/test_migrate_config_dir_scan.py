"""The migration's holder scan: the kernel table, not ``tasklist``.

``mcc-migrate`` explains a refused rename by naming the MCC processes that are
probably holding files in the legacy home. Until 8.86.27 that list came from a
``tasklist /FO CSV /NH`` child with a 10 s bound, run on the first start of the
server; it now reads ``core.win32_process.process_table`` (one Toolhelp
snapshot, ~45 ms, no child).

The list a user is told to close is unchanged: the same image prefixes, the
same ``image (PID n)`` rendering, the same empty message when the table cannot
be read. These tests pin the spawn-freedom, the failure answer and the live
equality with a frozen copy of the ``tasklist`` scan it replaced.
"""

import subprocess
import sys

import pytest

from my_claude_code.cli import migrate_config_dir
from my_claude_code.core import win32_process


def _reference_tasklist_scan() -> list[str]:
    """The exact Windows scan on v8.86.26, frozen here for the differential.

    ``tasklist`` that cannot run, exits non-zero or prints no parseable rows
    is an environment without the reference, so the differential skips. An
    empty *filtered* list is different: no MCC process running is a real
    answer and is compared as one.
    """

    try:
        completed = subprocess.run(
            ["tasklist", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        pytest.skip(f"tasklist could not be run here: {exc}")
    if completed.returncode != 0:
        pytest.skip(f"tasklist exited with status {completed.returncode} here")
    hints: list[str] = []
    parsed_rows = 0
    for line in completed.stdout.splitlines():
        if not line.strip():
            continue
        parts = line.split('",')
        if len(parts) < 2:
            continue
        parsed_rows += 1
        image = parts[0].strip('"').lower()
        pid = parts[1].strip('"').strip()
        if image.startswith(migrate_config_dir._MCC_PROCESS_PREFIXES):
            hints.append(f"{image} (PID {pid})")
    if not parsed_rows:
        pytest.skip("tasklist returned no parseable table here")
    return hints


def test_the_scan_is_a_kernel_read_not_a_child(monkeypatch) -> None:
    """Zero spawns: the whole point of the replacement."""

    def refuse(*args, **kwargs):
        raise AssertionError("the migration scan must not create a process")

    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)

    hints = migrate_config_dir._running_mcc_processes_windows()

    assert isinstance(hints, list)


def test_the_scan_keeps_the_same_failure_answer(monkeypatch) -> None:
    """A table that cannot be read is said out loud, exactly as before."""

    monkeypatch.setattr(win32_process, "process_table", lambda: None)

    assert migrate_config_dir._running_mcc_processes_windows() == [
        "(could not list processes: the process table could not be read)"
    ]


def test_the_scan_matches_the_same_prefixes(monkeypatch) -> None:
    """``my-claude-code`` and ``free-claude-code`` images count; so does case."""

    table = [
        win32_process.NativeProcess(pid=11, image="My-Claude-Code.exe"),
        win32_process.NativeProcess(pid=12, image="free-claude-code.exe"),
        win32_process.NativeProcess(pid=13, image=None),
        win32_process.NativeProcess(pid=14, image="python.exe"),
    ]
    monkeypatch.setattr(win32_process, "process_table", lambda: table)

    assert migrate_config_dir._running_mcc_processes_windows() == [
        "my-claude-code.exe (PID 11)",
        "free-claude-code.exe (PID 12)",
    ]


@pytest.mark.skipif(sys.platform != "win32", reason="tasklist is the old Windows scan")
@pytest.mark.local_serial
def test_the_live_scan_equals_the_tasklist_scan_it_replaced() -> None:
    """Same image names and pids for the same instant, field by field."""

    old = _reference_tasklist_scan()
    new = migrate_config_dir._running_mcc_processes_windows()

    assert sorted(new) == sorted(old)


def _completed(
    stdout: str = "", returncode: int = 0
) -> subprocess.CompletedProcess[str]:
    """A stand-in answer for the reference command the proof switches off."""

    return subprocess.CompletedProcess(["reference"], returncode, stdout, "")


@pytest.mark.parametrize("failure", ["raises", "non_zero", "empty", "unparseable"])
def test_the_tasklist_reference_guard_skips_an_unavailable_scan(
    monkeypatch, failure
) -> None:
    """A tasklist that cannot answer must skip, not fail the live equality."""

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
        _reference_tasklist_scan()


def test_an_empty_filtered_list_is_an_answer_not_a_skip(monkeypatch) -> None:
    """No MCC process running is a legitimate empty list; it is compared."""

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: _completed('"python.exe","1234","Console","1","1 K"\n'),
    )
    assert _reference_tasklist_scan() == []
