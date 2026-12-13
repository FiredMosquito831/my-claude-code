"""Every decision the process facts drive is the value it was before W1 (8.86.26).

W1 replaces the two WMI call sites in the Python runtime -- the bulk process
table (``core.mcc_processes.scan_processes``) and the one-pid command line
(``cli.port_takeover.identify_process``) -- with a stdlib-ctypes module. The
process *facts* may now be more complete (a command line WMI returned ``$null``
for is readable; an executable path is the resolved one), but for the SAME
inputs every decision they feed must be the value it was before the change:
``ProcessFacts.is_mcc`` / ``is_mcc_server``, ``classify_outage``,
``classify_port_holder`` and ``dead_message``.

``process_fact_decision_equality_baseline.json`` was written by THIS module on
the code before the change (``fork/main`` = the commit named in the file), with
``MCC_PROCESS_FACT_BASELINE_WRITE`` set to the baseline's path. The corpus
includes the WMI-stall shape the change exists to fix -- an established
``python.exe`` whose command line could not be read -- because W1 makes that
shape rarer, not because it changes what it means.

**W5 (8.87.0)** extends the corpus with the fact W1 left to it: a process whose
command line was NOT read. The rows whose line is genuinely unreadable carry
``command_readable: False`` and pin the new answer -- holder kind ``unknown``,
``identified: false``, ``holder_is_mcc: None`` -- while every readable row is
byte-identical to the W1 baseline above. The conservative half is unchanged:
``is_mcc``/``is_mcc_server`` still say false for an unreadable process, so a
``mcc-only`` takeover still refuses to stop it.

To refresh: copy this file to a base checkout and run it there with
``MCC_PROCESS_FACT_BASELINE_WRITE=<path to the baseline>``.
"""

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from my_claude_code.cli import desktop as desktop_module
from my_claude_code.cli import port_takeover
from my_claude_code.cli.desktop import (
    PortHolder,
    ServerPresence,
    ServerState,
    classify_port_holder,
)
from my_claude_code.cli.port_diagnostics import PortOwner
from my_claude_code.cli.port_takeover import ProcessIdentity
from my_claude_code.config.settings import Settings
from my_claude_code.core.mcc_processes import ProcessFacts
from my_claude_code.core.server_watch import (
    PortFacts,
    classify_outage,
    dead_message,
)

BASELINE = Path(__file__).with_name("process_fact_decision_equality_baseline.json")
WRITE_ENV = "MCC_PROCESS_FACT_BASELINE_WRITE"

_TOOL_PYTHON = r"C:\Users\x\AppData\Roaming\uv\tools\my-claude-code\Scripts\python.exe"
_MANAGED_PYTHON = (
    r"C:\Users\x\AppData\Roaming\uv\python"
    r"\cpython-3.14.0-windows-x86_64-none\python.exe"
)
_MCC_SERVER = r"C:\Users\x\.local\bin\mcc-server.exe"
_LAUNCHER = r"C:\Users\x\.local\bin\mcc-claude.exe"

#: One row per shape the classifier has to answer for. The names are stable
#: because they key the baseline; the values are the process facts, verbatim
#: shapes from the recorded machine and from the tests that already pin them.
CASES: dict[str, dict[str, Any]] = {
    # The WMI-stall shape: the image was named, the command line was not read.
    # W1 reads the command natively; W5 is what to say when it still cannot.
    "wmi_stall_python": {
        "pid": 4242,
        "parent_pid": 10,
        "image": "python.exe",
        "executable": None,
        "command": None,
        "command_readable": False,
    },
    # The same stall with the full path already known (W1's table always has
    # the image; WMI could fail before returning the path).
    "wmi_stall_with_path": {
        "pid": 4243,
        "parent_pid": 10,
        "image": "python.exe",
        "executable": _TOOL_PYTHON,
        "command": None,
        "command_readable": False,
    },
    # W5's new shape, stated explicitly: a process that exists, is named by
    # the OS, and whose command line could not be read (handle denial or a
    # class-60 refusal). This is "cannot tell", not "not ours".
    "command_unreadable_python": {
        "pid": 4247,
        "parent_pid": 10,
        "image": "python.exe",
        "executable": _TOOL_PYTHON,
        "command": None,
        "command_readable": False,
    },
    "server_trampoline": {
        "pid": 6764,
        "parent_pid": 47740,
        "image": "mcc-server.exe",
        "executable": _MCC_SERVER,
        "command": '"mcc-server"',
    },
    "server_tool_python_child": {
        "pid": 36856,
        "parent_pid": 6764,
        "image": "python.exe",
        "executable": _TOOL_PYTHON,
        "command": f'"{_TOOL_PYTHON}" "{_MCC_SERVER}"',
    },
    "server_managed_python_child": {
        "pid": 63484,
        "parent_pid": 36856,
        "image": "python.exe",
        "executable": _MANAGED_PYTHON,
        "command": f'"{_TOOL_PYTHON}" "{_MCC_SERVER}"',
    },
    "server_module_entrypoint": {
        "pid": 5001,
        "parent_pid": 1,
        "image": "python.exe",
        "executable": _TOOL_PYTHON,
        "command": f'"{_TOOL_PYTHON}" -m my_claude_code.cli.entrypoints serve',
    },
    "launcher_in_the_uv_directory": {
        "pid": 59780,
        "parent_pid": 47740,
        "image": "python.exe",
        "executable": _TOOL_PYTHON,
        "command": f'"{_TOOL_PYTHON}" "{_LAUNCHER}"',
    },
    "launcher_trampoline": {
        "pid": 59781,
        "parent_pid": 59780,
        "image": "mcc-claude.exe",
        "executable": _LAUNCHER,
        "command": '"mcc-claude"',
    },
    "desktop_shell": {
        "pid": 1234,
        "parent_pid": 1,
        "image": "mcc-desktop.exe",
        "executable": r"C:\Users\x\.local\bin\mcc-desktop.exe",
        "command": '"mcc-desktop"',
    },
    "foreign_node": {
        "pid": 777,
        "parent_pid": 1,
        "image": "node.exe",
        "executable": r"C:\Program Files\nodejs\node.exe",
        "command": '"node" server.js',
    },
    "foreign_http_server": {
        "pid": 778,
        "parent_pid": 1,
        "image": "python.exe",
        "executable": r"C:\Python314\python.exe",
        "command": "python -m http.server 8082",
    },
    "foreign_claude": {
        "pid": 779,
        "parent_pid": 1,
        "image": "claude.exe",
        "executable": r"C:\Users\x\.local\bin\claude.exe",
        "command": '"claude"',
    },
    "nothing_readable": {
        "pid": 4244,
        "parent_pid": None,
        "image": None,
        "executable": None,
        "command": None,
        "command_readable": False,
    },
    "empty_command": {
        "pid": 4245,
        "parent_pid": 10,
        "image": "python.exe",
        "executable": _TOOL_PYTHON,
        "command": "",
    },
    # pid 0 is the one measured image-name difference (Toolhelp's
    # ``[System Process]`` vs tasklist's ``System Idle Process``); no decision
    # reads it.
    "pid_zero": {
        "pid": 0,
        "parent_pid": 0,
        "image": "[System Process]",
        "executable": None,
        "command": None,
        "command_readable": False,
    },
    # A resolved path where the command line names a junction (the measured
    # 13-path divergence in the investigation): basenames are equal.
    "junction_resolved_path": {
        "pid": 4246,
        "parent_pid": 10,
        "image": "python.exe",
        "executable": (
            r"C:\Users\x\AppData\Roaming\uv\python"
            r"\cpython-3.13.17-windows-x86_64-none\python.exe"
        ),
        "command": (
            r'"C:\Users\x\AppData\Roaming\uv\python'
            r'\cpython-3.13-windows-x86_64-none\python.exe" '
            f'"{_MCC_SERVER}"'
        ),
    },
    "posix_server": {
        "pid": 800,
        "parent_pid": 1,
        "image": "mcc-server",
        "executable": "/home/x/.local/bin/mcc-server",
        "command": "/home/x/.local/bin/mcc-server",
    },
    "posix_module": {
        "pid": 801,
        "parent_pid": 1,
        "image": "python3",
        "executable": "/usr/bin/python3",
        "command": "/usr/bin/python3 -m my_claude_code.cli.entrypoints",
    },
    "fcc_server": {
        "pid": 802,
        "parent_pid": 1,
        "image": "fcc-server.exe",
        "executable": r"C:\x\fcc-server.exe",
        "command": '"fcc-server"',
    },
    "my_claude_code_image": {
        "pid": 803,
        "parent_pid": 1,
        "image": "my-claude-code.exe",
        "executable": r"C:\x\my-claude-code.exe",
        "command": '"my-claude-code"',
    },
    "pythonw_no_command": {
        "pid": 804,
        "parent_pid": 1,
        "image": "pythonw.exe",
        "executable": _MANAGED_PYTHON,
        "command": None,
    },
}

#: The holder states ``classify_port_holder`` can be asked about.
STATES: tuple[ServerPresence, ...] = (
    "healthy",
    "starting",
    "draining",
    "free",
    "foreign",
    "mcc-stale",
)

#: The outage observations one held/known process can produce.
SCENARIOS = (
    "held_slow",
    "held_other",
    "free_alive",
    "free_dead",
    "free_unknown",
    "updating",
)


@dataclass(frozen=True, slots=True)
class _Observation:
    port_free: bool
    known_pid: int | None
    known_alive: bool | None
    updating: bool


def _observation(case: dict[str, Any], scenario: str) -> _Observation:
    pid = int(case["pid"])
    if scenario == "held_slow":
        return _Observation(False, pid, None, False)
    if scenario == "held_other":
        return _Observation(False, 999_999, None, False)
    if scenario == "free_alive":
        return _Observation(True, pid, True, False)
    if scenario == "free_dead":
        return _Observation(True, pid, False, False)
    if scenario == "free_unknown":
        return _Observation(True, None, None, False)
    if scenario == "updating":
        return _Observation(False, pid, None, True)
    raise AssertionError(scenario)


def _facts(case: dict[str, Any]) -> ProcessFacts:
    return ProcessFacts(
        pid=int(case["pid"]),
        parent_pid=case["parent_pid"],
        image=case["image"],
        executable=case["executable"],
        command=case["command"],
    )


def _holder(case: dict[str, Any], state: ServerPresence) -> dict[str, Any]:
    holder: PortHolder = classify_port_holder(_settings(), ServerState(state))
    return {
        "kind": holder.kind,
        "pid": holder.pid,
        "image": holder.image,
        "identified": holder.identified,
    }


def _settings() -> Settings:
    return Settings.model_construct(host="127.0.0.1", port=8082)


def _decisions(monkeypatch) -> dict[str, Any]:
    """Every decision, for every corpus row, with the OS answers faked.

    The fakes are the facts of the row: one pid holding the port, its image
    and its command. No kernel call, no subprocess, no clock.
    """

    monkeypatch.setattr(desktop_module, "active_update", lambda: None)
    answers: dict[str, Any] = {}
    for name, case in CASES.items():
        facts = _facts(case)
        row: dict[str, Any] = {
            "is_mcc": facts.is_mcc,
            "is_mcc_server": facts.is_mcc_server,
            "holder": {},
            "outage": {},
        }
        monkeypatch.setattr(
            port_takeover,
            "identity_for_owner",
            lambda *_a, case=case, **_k: ProcessIdentity(
                pid=int(case["pid"]),
                image=case["image"],
                command=case["command"],
                command_readable=case.get("command_readable", True),
            ),
        )
        monkeypatch.setattr(
            desktop_module,
            "diagnose_port_owner",
            lambda *_a, case=case, **_k: PortOwner(
                pid=int(case["pid"]), name=None, command=None
            ),
        )
        monkeypatch.setattr(
            desktop_module, "probe_port_available", lambda *_a, **_k: False
        )
        for state in STATES:
            row["holder"][state] = _holder(case, state)

        for scenario in SCENARIOS:
            observation = _observation(case, scenario)
            monkeypatch.setattr(
                desktop_module,
                "probe_port_available",
                lambda *_a, free=observation.port_free, **_k: free,
            )
            monkeypatch.setattr(
                desktop_module,
                "process_is_alive",
                lambda _pid, alive=observation.known_alive: (
                    True if alive is None else alive
                ),
            )
            monkeypatch.setattr(
                desktop_module,
                "active_update",
                lambda updating=observation.updating: object() if updating else None,
            )
            outage: PortFacts = desktop_module.DesktopController._outage_facts(
                _settings(), observation.known_pid
            )
            verdict = classify_outage(outage)
            row["outage"][scenario] = {
                "port_free": outage.port_free,
                "holder_pid": outage.holder_pid,
                "holder_is_mcc": outage.holder_is_mcc,
                "holder_image": outage.holder_image,
                "known_pid": outage.known_pid,
                "known_alive": outage.known_alive,
                "updating": outage.updating,
                "verdict": str(verdict),
                "message": dead_message(verdict, outage, port=8082, since=None),
            }
        answers[name] = row
    return answers


def _base_commit() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
        cwd=Path(__file__).parent,
    )
    return completed.stdout.strip()


def test_write_the_baseline_on_the_base_tree(monkeypatch) -> None:
    target = os.environ.get(WRITE_ENV)
    if not target:
        pytest.skip(f"set {WRITE_ENV} on a base checkout to (re)write the baseline")
    commit = _base_commit()
    answers = _decisions(monkeypatch)
    monkeypatch.undo()
    document = {
        "base_commit": commit,
        "cases": answers,
    }
    Path(target).write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _baseline() -> dict[str, Any]:
    return json.loads(BASELINE.read_text(encoding="utf-8"))


def test_the_baseline_covers_the_whole_corpus() -> None:
    baseline = _baseline()
    assert set(baseline["cases"]) == set(CASES)
    assert set(baseline["cases"]) >= {"wmi_stall_python"}
    assert len(baseline["base_commit"]) == 40
    # It pins real answers on both sides of the decision, not only None.
    assert sum(row["is_mcc"] for row in baseline["cases"].values()) >= 5
    assert sum(row["is_mcc_server"] for row in baseline["cases"].values()) >= 5
    assert baseline["cases"]["wmi_stall_python"]["is_mcc"] is False
    assert baseline["cases"]["foreign_node"]["is_mcc"] is False


def test_every_decision_is_unchanged(monkeypatch) -> None:
    if os.environ.get(WRITE_ENV):
        pytest.skip("writing the baseline, not checking it")
    answers = _decisions(monkeypatch)
    expected = _baseline()["cases"]
    differing = [
        (name, field, expected[name][field], answers[name][field])
        for name in CASES
        for field in ("is_mcc", "is_mcc_server", "holder", "outage")
        if expected[name][field] != answers[name][field]
    ]
    assert differing == []
