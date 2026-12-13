"""Contract tests replay recorded worlds; they must never read this machine.

``cli.port_diagnostics`` gained a native rung ahead of ``ss``/``netstat`` on
Windows in 8.86.27 (``core.win32_process.listening_endpoints``). The
recorded-answer contract -- ``test_port_owner_equality.py`` -- replays typed
command outputs through ``subprocess.run`` and pins ``PortOwner`` exactly as
the code before 7.111.3 answered it, and that file is not to be touched by the
change. A native rung that read the developer's real kernel tables would leave
the fake world, so it is stood down here, once, for every contract in this
directory: the seam the WMI-elimination investigation requires (§5.7) and the
same module-level ``_NATIVE_AVAILABLE`` flag W1's callers read.

Nothing else changes: with the rung stood down, ``_ladder()`` is byte-identical
to the pre-8.86.27 list, which is exactly what the baseline replayed.
"""

import pytest

from my_claude_code.core import win32_process


@pytest.fixture(autouse=True)
def _native_tables_stand_down(monkeypatch):
    """Answer from recorded output only, on every platform this machine is."""

    monkeypatch.setattr(win32_process, "_NATIVE_AVAILABLE", False)
