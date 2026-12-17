"""8.87.3: the installer's process table is a compiled Toolhelp32 class, not WMI.

scripts/install.ps1 read the Windows process table three times through
``Get-CimInstance Win32_Process`` (with a ``Get-WmiObject`` fallback in two of
them), none bounded by a timeout. WMI is a provider service: this machine's
WMI-Activity log recorded 175 cancelled Win32_Process enumerations in two
hours, the exact query MCC sends, and a stalled provider stalls the start gate
and the stop-tree walk in the window where the user is watching an update.

``Get-MccProcessTable`` ports the paused rust-migration branch's Add-Type
Toolhelp32 class verbatim (``be5220da``). Its records carry the same five
fields the three functions read -- ProcessId, ParentProcessId, Name,
ExecutablePath, CreationDate -- and every line AFTER the table read in
Test-AnswerIsFromStartedServer, Get-StartedProcessTree and Get-McmHolders is
unchanged. The equality proofs here replay the recorded 2026-12-06 process
table (tests/fixtures/wmi_process_table_2026-12-06.tsv, a five-field
projection of the spec's captured table with the command-line column dropped
and the home directory replaced) plus synthetic corner rows through the old
record shape and the new assembly, and pin the three functions' decisions.

The test harness's own ``Get-CimInstance`` query in
test_installer_start_gate.py is left in place (spec Q9: it is a test, not the
product).
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
INSTALL_PS1 = REPO_ROOT / "scripts" / "install.ps1"
TABLE_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "wmi_process_table_2026-12-06.tsv"

pytestmark = pytest.mark.local_serial

windows_only = pytest.mark.skipif(
    os.name != "nt", reason="the PowerShell installer and Add-Type are Windows facts"
)


def _ps_text() -> str:
    return INSTALL_PS1.read_text(encoding="utf-8").replace("\r\n", "\n")


def _powershells() -> list[tuple[str, str]]:
    found = []
    for name, executable in (("ps51", "powershell"), ("pwsh7", "pwsh")):
        resolved = shutil.which(executable)
        if resolved:
            found.append((name, resolved))
    return found


def _run_ps(
    executable: str, args: list[str], timeout: int
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [executable, "-NoProfile", "-NonInteractive", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _strip_ps_comments(text: str) -> str:
    stripped = re.sub(r"<#.*?#>", "", text, flags=re.S)
    return "\n".join(
        line for line in stripped.splitlines() if not line.lstrip().startswith("#")
    )


# --------------------------------------------------------------- static


def test_install_ps1_is_wmi_free_and_keeps_its_encoding() -> None:
    raw = INSTALL_PS1.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "install.ps1 must stay BOM-free"
    assert raw.startswith(b"param("), "install.ps1 must still open with param("

    text = raw.decode("utf-8")
    assert "Get-CimInstance" not in text, "WMI must not come back to the installer"
    assert "Get-WmiObject" not in text, "the WMI fallback must not come back"
    assert "function Get-MccProcessTable {" in text
    assert "MccNativeProcessSnapshot" in text
    assert "ListProcesses()" in text

    # Win32_Process may only survive inside comments (the history note).
    assert "Win32_Process" not in _strip_ps_comments(text)

    # The file is ASCII except for ONE pre-existing U+2014 in a comment on
    # line 1463 (present at fe262474, outside this change's scope). The added
    # class block must be pure ASCII.
    non_ascii = [(idx, ch) for idx, ch in enumerate(text) if ord(ch) > 0x7F]
    assert {ch for _, ch in non_ascii} == {"\u2014"}
    lines = text.splitlines()
    for idx, _ch in non_ascii:
        line_no = text.count("\n", 0, idx) + 1
        assert lines[line_no - 1].lstrip().startswith("#"), (
            f"non-ASCII punctuation outside a comment at line {line_no}"
        )
    start = text.index("function Get-MccProcessTable {")
    end = text.index("\nfunction Test-AnswerIsFromStartedServer {")
    class_block = text[start:end]
    assert class_block.isascii(), "the Get-MccProcessTable block must be ASCII-only"


# --------------------------------------------------------------- parse gate


def test_install_ps1_parses_on_powershell_5_1_and_7_and_in_file_form(
    tmp_path: Path,
) -> None:
    shells = _powershells()
    if not shells:
        pytest.skip("no PowerShell executable on this machine")

    text = _ps_text()
    # The -File form the installer documents: same file, returning before any
    # action (PowerShell parses the whole file before executing the return).
    anchor = "    [object[]] $RemainingArgs = @()\n)\n\n# My Claude Code installer"
    assert text.count(anchor) == 1
    probe = tmp_path / "file_parse_probe.ps1"
    probe.write_text(
        text.replace(
            anchor,
            "    [object[]] $RemainingArgs = @()\n)\nreturn\n\n# My Claude Code installer",
        ),
        encoding="utf-8",
        newline="\n",
    )
    parse_script = tmp_path / "parse.ps1"
    parse_script.write_text(
        "param([string]$Path)\n"
        "$tokens = $null; $errors = $null\n"
        "$null = [System.Management.Automation.Language.Parser]::ParseFile("
        "$Path, [ref]$tokens, [ref]$errors)\n"
        "if ($errors -and $errors.Count -gt 0) {\n"
        "  $errors | ForEach-Object { Write-Output $_.Message }; exit 1\n"
        "}\n"
        "Write-Output 'PARSED_OK'\n",
        encoding="utf-8",
        newline="\n",
    )
    for name, exe in shells:
        parsed = _run_ps(
            exe,
            [
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(parse_script),
                "-Path",
                str(INSTALL_PS1),
            ],
            timeout=60,
        )
        assert parsed.returncode == 0, f"{name}: {parsed.stdout}{parsed.stderr}"
        assert "PARSED_OK" in parsed.stdout, f"{name}: {parsed.stdout}{parsed.stderr}"

        file_form = _run_ps(
            exe, ["-ExecutionPolicy", "Bypass", "-File", str(probe)], timeout=60
        )
        assert file_form.returncode == 0, (
            f"{name}: {file_form.stdout}{file_form.stderr}"
        )


# --------------------------------------------------------------- live, read-only


@windows_only
def test_the_class_compiles_and_answers_the_five_fields_live() -> None:
    """The branch's live test (@be5220da tests/rust/test_pr_r9_mcp_parity.py):
    compiles the class under both PowerShell editions, reads the real process
    table (read-only -- nothing is started or stopped) and checks the six
    decisions plus the exact five fields."""
    shells = _powershells()
    if not shells:
        pytest.skip("no PowerShell executable on this machine")
    lit = str(INSTALL_PS1).replace("'", "''")
    command = (
        "Set-StrictMode -Version Latest; $ErrorActionPreference = 'Stop'; "
        f"$src = [IO.File]::ReadAllText('{lit}'); "
        "$fn = { param($n) $s = $src.IndexOf('function ' + $n + ' {'); $d = 0; "
        "if ($s -lt 0) { throw ('missing ' + $n) }; "
        "for ($i = $s; $i -lt $src.Length; $i++) { "
        "if ($src[$i] -eq '{') { $d++ } elseif ($src[$i] -eq '}') { $d--; "
        "if ($d -eq 0) { return $src.Substring($s, $i - $s + 1) } } } }; "
        "foreach ($n in @('Get-MccProcessTable','Test-AnswerIsFromStartedServer',"
        "'Get-StartedProcessStartTime','Get-StartedProcessTree','Get-McmHolders')) { "
        "Invoke-Expression (& $fn $n) }; "
        "$tbl = @(Get-MccProcessTable); "
        "$self = $tbl | Where-Object { $_.ProcessId -eq $PID } | Select-Object -First 1; "
        "$fields = ($self.PSObject.Properties.Name -join ','); "
        "$ansSelf = Test-AnswerIsFromStartedServer -AnswerPid $PID -StartedPid $PID; "
        "$ansParent = Test-AnswerIsFromStartedServer -AnswerPid $PID "
        "-StartedPid ([int]$self.ParentProcessId); "
        "$ansMissing = Test-AnswerIsFromStartedServer -AnswerPid 999999 -StartedPid $PID; "
        "$tree = @(Get-StartedProcessTree -Child "
        "([pscustomobject]@{ Id = $PID; StartTime = $self.CreationDate })); "
        "$holders = @(Get-McmHolders -Roots @('Z:\\__nonexistent_mcc_root__')); "
        "Write-Output ('FIELDS=' + $fields + ' EXE=' + [bool]$self.ExecutablePath + "
        "' CREATED=' + ($null -ne $self.CreationDate) + ' SELF=' + $ansSelf + "
        "' PARENT=' + $ansParent + ' MISSING=' + $ansMissing + "
        "' TREE=' + ($tree.Count -ge 1) + ' HOLDERS=' + $holders.Count)"
    )
    for name, exe in shells:
        proc = _run_ps(exe, ["-Command", command], timeout=120)
        assert proc.returncode == 0, f"{name}: {proc.stdout}{proc.stderr}"
        assert (
            "FIELDS=ProcessId,ParentProcessId,Name,ExecutablePath,CreationDate"
            in proc.stdout
        ), f"{name}: {proc.stdout}{proc.stderr}"
        assert (
            "EXE=True CREATED=True SELF=0 PARENT=0 MISSING=2 TREE=True HOLDERS=0"
            in proc.stdout
        ), f"{name}: {proc.stdout}{proc.stderr}"


# --------------------------------------------------------------- field assembly + decisions

_REPLAY_HARNESS = r"""
param([string]$InstallPath, [string]$FixturePath)
$ErrorActionPreference = 'Stop'
$script:fail = 0
function W([string]$m) { [Console]::Out.WriteLine($m) }
function Expect([bool]$cond, [string]$m) {
    if ($cond) { W ("PASS " + $m) } else { $script:fail++; W ("FAIL " + $m) }
}
function Extract([string]$src, [string]$name) {
    $s = $src.IndexOf('function ' + $name + ' {')
    if ($s -lt 0) { throw "missing function $name" }
    $d = 0
    for ($i = $s; $i -lt $src.Length; $i++) {
        if ($src[$i] -eq '{') { $d++ }
        elseif ($src[$i] -eq '}') { $d--; if ($d -eq 0) { return $src.Substring($s, $i - $s + 1) } }
    }
    throw "unclosed $name"
}
$src = [IO.File]::ReadAllText($InstallPath) -replace "`r`n", "`n"
$newTable = Extract $src 'Get-MccProcessTable'
$callLine = '    $entries = [MccNativeProcessSnapshot]::ListProcesses()'
if (-not $newTable.Contains($callLine)) { throw 'ListProcesses call line not found' }
# Only the ListProcesses() line is replaced so the assembly tail runs on fixture entries.
$fixtureTable = $newTable.Replace($callLine, '    $entries = $global:NativeEntries')
$decisionNames = @('Test-AnswerIsFromStartedServer', 'Get-StartedProcessStartTime', 'Get-StartedProcessTree', 'Get-McmHolders')
Invoke-Expression (@($fixtureTable) + ($decisionNames | ForEach-Object { Extract $src $_ }) -join "`n`n")

function Utc([string]$s) {
    return [datetime]::Parse($s, [Globalization.CultureInfo]::InvariantCulture,
        ([Globalization.DateTimeStyles]::AdjustToUniversal -bor [Globalization.DateTimeStyles]::AssumeUniversal))
}
$model = New-Object System.Collections.ArrayList
foreach ($line in [IO.File]::ReadAllLines($FixturePath)) {
    $line = $line.TrimEnd("`r")
    if (-not $line) { continue }
    $c = $line.Split("`t")
    $utc = $null
    if ($c[3]) { $utc = Utc $c[3] }
    $exe = $null
    if ($c[4]) { $exe = $c[4] }
    $null = $model.Add([pscustomobject]@{ Pid=[int]$c[0]; ParentPid=[int]$c[1]; Name=[string]$c[2]; CreatedUtc=$utc; Exe=$exe; Openable=[bool]$exe })
}
$fixtureRows = $model.Count
# Synthetic corners: duplicate names, cycles, depth-32 cap, pid-reuse floor,
# protected (Created null) rows, parent<=4, self-parent, pid 0, no match.
$corners = @(
    [pscustomobject]@{ Pid=100; ParentPid=50;  Name='cmd.exe';    CreatedUtc=(Utc '2026-12-06T13:30:00Z'); Exe='C:\Users\demo\AppData\Local\uv\tools\my-claude-code\Scripts\cmd.exe'; Openable=$true },
    [pscustomobject]@{ Pid=50;  ParentPid=10;  Name='python.exe'; CreatedUtc=(Utc '2026-12-06T13:29:59Z'); Exe='C:\Users\demo\AppData\Local\uv\tools\my-claude-code\Scripts\python.exe'; Openable=$true },
    [pscustomobject]@{ Pid=10;  ParentPid=1;   Name='explorer.exe'; CreatedUtc=(Utc '2026-12-06T13:00:00Z'); Exe='C:\Windows\explorer.exe'; Openable=$true },
    [pscustomobject]@{ Pid=101; ParentPid=4;   Name='svchost.exe'; CreatedUtc=(Utc '2026-12-06T13:31:00Z'); Exe='C:\Windows\System32\svchost.exe'; Openable=$true },
    [pscustomobject]@{ Pid=102; ParentPid=102; Name='weird.exe';   CreatedUtc=(Utc '2026-12-06T13:31:01Z'); Exe='C:\tmp\weird.exe'; Openable=$true },
    [pscustomobject]@{ Pid=103; ParentPid=104; Name='cyc-a.exe';   CreatedUtc=(Utc '2026-12-06T13:31:02Z'); Exe='C:\tmp\cyc-a.exe'; Openable=$true },
    [pscustomobject]@{ Pid=104; ParentPid=103; Name='cyc-b.exe';   CreatedUtc=(Utc '2026-12-06T13:31:02Z'); Exe='C:\tmp\cyc-b.exe'; Openable=$true },
    [pscustomobject]@{ Pid=110; ParentPid=10;  Name='python.exe'; CreatedUtc=(Utc '2026-12-06T13:32:00Z'); Exe='C:\Users\demo\AppData\Local\uv\tools\my-claude-code\Scripts\python.exe'; Openable=$true },
    [pscustomobject]@{ Pid=111; ParentPid=10;  Name='python.exe'; CreatedUtc=(Utc '2026-12-06T13:32:01Z'); Exe='C:\Users\demo\AppData\Local\uv\tools\my-claude-code\Scripts\claude.exe'; Openable=$true },
    [pscustomobject]@{ Pid=112; ParentPid=10;  Name='python.exe'; CreatedUtc=(Utc '2026-12-06T13:32:02Z'); Exe='C:\Users\demo\AppData\Local\uv\tools\my-claude-code\Scripts\mcc-server.exe'; Openable=$true },
    [pscustomobject]@{ Pid=113; ParentPid=10;  Name='python.exe'; CreatedUtc=(Utc '2026-12-06T13:32:03Z'); Exe='C:\Users\demo\AppData\Local\uv\tools\my-claude-code\Scripts\fcc-server.exe'; Openable=$true },
    [pscustomobject]@{ Pid=120; ParentPid=10;  Name='elevated.exe'; CreatedUtc=(Utc '2026-12-06T13:33:00Z'); Exe=$null; Openable=$false },
    [pscustomobject]@{ Pid=0;   ParentPid=0;   Name='System Idle Process'; CreatedUtc=(Utc '2026-12-06T13:00:00Z'); Exe=$null; Openable=$false },
    [pscustomobject]@{ Pid=130; ParentPid=10;  Name='cmd.exe';    CreatedUtc=(Utc '2026-12-06T14:00:00Z'); Exe='C:\Users\demo\AppData\Local\uv\tools\my-claude-code\Scripts\cmd.exe'; Openable=$true },
    [pscustomobject]@{ Pid=131; ParentPid=130; Name='python.exe'; CreatedUtc=(Utc '2026-12-06T13:59:58Z'); Exe='C:\Users\demo\AppData\Local\uv\tools\my-claude-code\Scripts\python.exe'; Openable=$true },
    [pscustomobject]@{ Pid=132; ParentPid=130; Name='python.exe'; CreatedUtc=(Utc '2026-12-06T13:59:59.5Z'); Exe='C:\Users\demo\AppData\Local\uv\tools\my-claude-code\Scripts\python.exe'; Openable=$true },
    [pscustomobject]@{ Pid=133; ParentPid=130; Name='cmd.exe';    CreatedUtc=(Utc '2026-12-06T14:00:01Z'); Exe='C:\Users\demo\AppData\Local\uv\tools\my-claude-code\Scripts\cmd.exe'; Openable=$true },
    [pscustomobject]@{ Pid=134; ParentPid=130; Name='protected.exe'; CreatedUtc=(Utc '2026-12-06T13:50:00Z'); Exe=$null; Openable=$false },
    [pscustomobject]@{ Pid=306; ParentPid=1; Name='cap-root.exe'; CreatedUtc=(Utc '2026-12-06T12:10:00Z'); Exe='C:\tmp\cap-root.exe'; Openable=$true }
)
for ($p = 307; $p -le 340; $p++) {
    $corners += [pscustomobject]@{ Pid=$p; ParentPid=($p-1); Name='cap.exe'; CreatedUtc=(Utc '2026-12-06T12:10:01Z'); Exe='C:\tmp\cap.exe'; Openable=$true }
}
$model = @($model) + @($corners)
$all = $model
$openable = @($model | Where-Object { $_.Openable })
$byId = @{}; foreach ($r in $all) { $byId[[int]$r.Pid] = $r }

function ConvertTo-OldRecords($m) {
    $out = New-Object System.Collections.ArrayList
    foreach ($r in $m) {
        $created = $null
        if ($null -ne $r.CreatedUtc) { $created = [datetime]::SpecifyKind($r.CreatedUtc, [DateTimeKind]::Utc).ToLocalTime() }
        $null = $out.Add([pscustomobject]@{ ProcessId=[int]$r.Pid; ParentProcessId=[int]$r.ParentPid; Name=[string]$r.Name; ExecutablePath=$r.Exe; CreationDate=$created })
    }
    return $out.ToArray()
}
function ConvertTo-NativeEntries($m) {
    $out = New-Object System.Collections.ArrayList
    foreach ($r in $m) {
        $ft = [long]0; $exe = $null
        if (($r.Pid -ne 0) -and $r.Openable) {
            $exe = $r.Exe
            if ($null -ne $r.CreatedUtc) { $ft = $r.CreatedUtc.ToFileTimeUtc() }
        }
        $null = $out.Add([pscustomobject]@{ ProcessId=[int]$r.Pid; ParentProcessId=[int]$r.ParentPid; Name=[string]$r.Name; ExecutablePath=$exe; CreationFileTimeUtc=$ft })
    }
    return $out.ToArray()
}

# --- record-level equality: old WMI shape vs the new assembly tail ---
$global:NativeEntries = @(ConvertTo-NativeEntries $model)
$newRecs = @(Get-MccProcessTable)
$oldRecs = @(ConvertTo-OldRecords $model)
Expect ($newRecs.Count -eq $oldRecs.Count) ("record count new=$($newRecs.Count) old=$($oldRecs.Count)")
$same = 0; $declared = 0; $unexpected = 0
for ($i = 0; $i -lt $oldRecs.Count; $i++) {
    $o = $oldRecs[$i]; $n = $newRecs[$i]; $r = $model[$i]
    $core = ($o.ProcessId -eq $n.ProcessId) -and ($o.ParentProcessId -eq $n.ParentProcessId) -and ($o.Name -ceq $n.Name) -and (([string]$o.ExecutablePath) -ceq ([string]$n.ExecutablePath))
    $oFt = if ($null -ne $o.CreationDate) { $o.CreationDate.ToFileTimeUtc() } else { $null }
    $nFt = if ($null -ne $n.CreationDate) { $n.CreationDate.ToFileTimeUtc() } else { $null }
    if ($core -and (($null -eq $oFt -and $null -eq $nFt) -or ($null -ne $oFt -and $null -ne $nFt -and $oFt -eq $nFt))) { $same++ }
    elseif ($core -and $null -ne $oFt -and $null -eq $nFt -and (-not $r.Openable)) { $declared++ }
    else { $unexpected++; W ("RECORD_DIFF pid=$($r.Pid)") }
}
W ("records: fixture_rows=$fixtureRows total=$($model.Count) openable=$($openable.Count) identical=$same declared_protected=$declared unexpected=$unexpected")
Expect ($unexpected -eq 0) ("records: no unexpected differences")
Expect ($same -eq $openable.Count) ("records: identical for every openable row ($same of $($openable.Count))")
Expect ($declared -eq (@($model | Where-Object { -not $_.Openable }).Count)) ("records: declared difference on every unopenable row")

# --- decision battery on OPENABLE rows: old record shape vs new assembly ---
# (unopenable rows are exercised by the declared-narrowing pins below)
function Get-Queries($m, [switch]$OpenOnly) {
    $rows = if ($OpenOnly) { @($m | Where-Object { $_.Openable }) } else { @($m) }
    $pidSet = @{}; foreach ($r in $rows) { $pidSet[[int]$r.Pid] = $true }
    $pc = @{}; foreach ($r in $rows) { $pp = [int]$r.ParentPid; if (-not $pc.ContainsKey($pp)) { $pc[$pp] = 0 }; $pc[$pp]++ }
    $started = @($pc.Keys | Where-Object { $pidSet.ContainsKey([int]$_) -and $pc[$_] -ge 1 } | Sort-Object | Select-Object -First 16)
    $s1 = New-Object System.Collections.ArrayList
    foreach ($s in $started) { foreach ($r in $rows) { $null = $s1.Add(@([int]$r.Pid, [int]$s)) } }
    foreach ($a in @(100, 50, 10, 101, 102, 103, 104, 306, 340, 999999, 0, 132)) {
        foreach ($s in @(100, 50, 10, 102, 306, 130, 999999)) { $null = $s1.Add(@($a, $s)) }
    }
    $s2 = New-Object System.Collections.ArrayList
    foreach ($id in @($started | Select-Object -First 12) + @(100, 130, 306, 103, 102)) {
        $r = $byId[[int]$id]; if (-not $r -or ($OpenOnly -and -not $r.Openable)) { continue }
        $ft = if ($null -ne $r.CreatedUtc) { $r.CreatedUtc.ToFileTimeUtc() } else { [long]0 }
        foreach ($st in @(0, $ft, ($ft - 20000000), ($ft + 20000000))) { $null = $s2.Add(@([int]$id, [long]$st, 0)) }
        $null = $s2.Add(@([int]$id, [long]$ft, 132))
    }
    $dirs = @($rows | Where-Object { $_.Exe } | ForEach-Object { [IO.Path]::GetDirectoryName($_.Exe) } | Sort-Object -Unique | Select-Object -First 12)
    $s3 = New-Object System.Collections.ArrayList
    foreach ($d in $dirs) {
        $null = $s3.Add(@(@($d), ''))
        $null = $s3.Add(@(@($d + '\'), ''))
    }
    if ($dirs.Count -gt 0) {
        $null = $s3.Add(@(@($dirs[0].ToUpperInvariant()), ''))
        $null = $s3.Add(@(@($dirs), $dirs[0]))
        $null = $s3.Add(@(@($dirs), ''))
    }
    $null = $s3.Add(@(@('Z:\__nonexistent_mcc_root__'), ''))
    return @{ s1 = $s1.ToArray(); s2 = $s2.ToArray(); s3 = $s3.ToArray() }
}
function Run-Battery($q) {
    $o1 = foreach ($p in $q.s1) { "$($p[0]),$($p[1])=$(Test-AnswerIsFromStartedServer -AnswerPid $p[0] -StartedPid $p[1])" }
    $o2 = foreach ($p in $q.s2) {
        $m = @(Get-StartedProcessTree -Child ([pscustomobject]@{ Id = $p[0]; StartTime = [long]$p[1] }) -ServerPid $p[2])
        "$($p[0]),$($p[1]),$($p[2])=" + (($m | ForEach-Object { "$($_.Id)|$($_.Depth)|$($_.Created)|$($_.Path)" } | Sort-Object) -join ';')
    }
    $o3 = foreach ($p in $q.s3) {
        $h = @(Get-McmHolders -Roots ([string[]]$p[0]) -ToolRoot ([string]$p[1]))
        $roots = ([string[]]$p[0]) -join ','
        "$roots|tool=$($p[1])=" + (($h | ForEach-Object { "$($_.ProcessId)|$($_.Name)|$($_.Path)|$($_.Started)" } | Sort-Object) -join ';')
    }
    return @{ s1 = $o1; s2 = $o2; s3 = $o3 }
}
$qOpen = Get-Queries $openable
# Scenario A: the OLD record shape (WMI-style five fields) fed to the real decision bodies.
function Get-MccProcessTable { return $global:OldRecords }
$global:OldRecords = @(ConvertTo-OldRecords $openable)
$oldOut = Run-Battery $qOpen
# Scenario B: the NEW assembly tail (fixtureTable, already loaded) over the same rows.
Invoke-Expression $fixtureTable
$global:NativeEntries = @(ConvertTo-NativeEntries $openable)
$newOut = Run-Battery $qOpen
$d1 = 0; for ($i = 0; $i -lt $oldOut.s1.Count; $i++) { if ($oldOut.s1[$i] -cne $newOut.s1[$i]) { $d1++; W ("S1_DIFF " + $oldOut.s1[$i] + " vs " + $newOut.s1[$i]) } }
$d2 = 0; for ($i = 0; $i -lt $oldOut.s2.Count; $i++) { if ($oldOut.s2[$i] -cne $newOut.s2[$i]) { $d2++; W ("S2_DIFF " + $oldOut.s2[$i] + " vs " + $newOut.s2[$i]) } }
$d3 = 0; for ($i = 0; $i -lt $oldOut.s3.Count; $i++) { if ($oldOut.s3[$i] -cne $newOut.s3[$i]) { $d3++; W ("S3_DIFF " + $oldOut.s3[$i] + " vs " + $newOut.s3[$i]) } }
Expect ($d1 -eq 0) ("S1 old-shape vs new-assembly identical over $($qOpen.s1.Count) pairs")
Expect ($d2 -eq 0) ("S2 old-shape vs new-assembly identical over $($qOpen.s2.Count) queries")
Expect ($d3 -eq 0) ("S3 old-shape vs new-assembly identical over $($qOpen.s3.Count) queries")
W ("s3_holder_lines=" + @($newOut.s3 | Where-Object { $_ -match '\|mcc-|fcc-|my-claude-code\|' }).Count)

# --- declared narrowing pins (unopenable rows: Created null on the new side) ---
function Get-MccProcessTable { return $global:OldRecords }
$global:OldRecords = @(ConvertTo-OldRecords $model)
$tOld = @(Get-StartedProcessTree -Child ([pscustomobject]@{ Id = 130; StartTime = ([datetime]::SpecifyKind((Utc '2026-12-06T14:00:00Z'), [DateTimeKind]::Utc).ToFileTimeUtc()) }))
$oldIds = @($tOld | ForEach-Object { $_.Id } | Sort-Object) -join ','
$o120 = @(Test-AnswerIsFromStartedServer -AnswerPid 120 -StartedPid 120)
$o130 = @(Test-AnswerIsFromStartedServer -AnswerPid 130 -StartedPid 10)
Invoke-Expression $fixtureTable
$global:NativeEntries = @(ConvertTo-NativeEntries $model)
$tNew = @(Get-StartedProcessTree -Child ([pscustomobject]@{ Id = 130; StartTime = ([datetime]::SpecifyKind((Utc '2026-12-06T14:00:00Z'), [DateTimeKind]::Utc).ToFileTimeUtc()) }))
$newIds = @($tNew | ForEach-Object { $_.Id } | Sort-Object) -join ','
$n120 = @(Test-AnswerIsFromStartedServer -AnswerPid 120 -StartedPid 120)
$n130 = @(Test-AnswerIsFromStartedServer -AnswerPid 130 -StartedPid 10)
W ("pins tree130 old=[$oldIds] new=[$newIds]")
W ("pins S1 120/120 old=$($o120[0]) new=$($n120[0]) 130/10 old=$($o130[0]) new=$($n130[0])")
# old: 131 dropped by the 1 s floor, 134 (Created 13:50) dropped; new: 134 Created=0 kept.
Expect ($oldIds -eq '130,132,133') ("declared: old drops 131 (2 s before start) and protected 134; got $oldIds")
Expect ($newIds -eq '130,132,133,134') ("declared: new keeps protected 134 (Created=0 skips floor); got $newIds")
Expect ($o120[0] -eq $n120[0] -and $o130[0] -eq $n130[0]) "declared: S1 decisions on these rows unchanged"
# pid-reuse correctness for openable rows: 131 dropped on both sides (covered by openable battery).
W ("SUMMARY fail=$($script:fail)")
if ($script:fail -gt 0) { exit 1 }
"""


@windows_only
def test_field_assembly_and_decisions_replay_the_recorded_table(tmp_path: Path) -> None:
    shells = _powershells()
    if not shells:
        pytest.skip("no PowerShell executable on this machine")
    assert TABLE_FIXTURE.is_file()
    harness = tmp_path / "wmi_replay.ps1"
    harness.write_text(_REPLAY_HARNESS, encoding="utf-8", newline="\n")
    # One edition is enough for the harness (the parse gate above covers both);
    # prefer PowerShell 7, then 5.1.
    exe = dict(shells).get("pwsh7") or shells[0][1]
    proc = _run_ps(
        exe,
        [
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(harness),
            "-InstallPath",
            str(INSTALL_PS1),
            "-FixturePath",
            str(TABLE_FIXTURE),
        ],
        timeout=240,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "FAIL " not in proc.stdout, proc.stdout
    assert "records: fixture_rows=424 total=" in proc.stdout, proc.stdout
    assert "unexpected=0" in proc.stdout, proc.stdout
    assert "SUMMARY fail=0" in proc.stdout, proc.stdout
    assert "S1 old-shape vs new-assembly identical over" in proc.stdout
    assert "S2 old-shape vs new-assembly identical over" in proc.stdout
    assert "S3 old-shape vs new-assembly identical over" in proc.stdout
    assert "pins tree130 old=[130,132,133] new=[130,132,133,134]" in proc.stdout, (
        proc.stdout
    )
