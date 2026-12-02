param(
    [string[]] $Action = @(),
    [switch] $Sync,
    [switch] $Install,
    [switch] $Start,
    [switch] $Stop,
    [switch] $Status,
    [string] $SourceConfigDir = (Join-Path $env:USERPROFILE ".mcc"),
    [string] $TestRoot = "D:\mcc-rust-test",
    [int] $Port = 8083,
    [switch] $OpenBrowser,
    [switch] $LaunchDesktop,
    [string] $DesktopBinary = "",
    [int] $HealthTimeoutSeconds = 90,
    [bool] $RustDataPlane = $true,
    [switch] $DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ValidActions = @("Sync", "Install", "Start", "Stop", "Status")
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$HelperScript = Join-Path $PSScriptRoot "rust_test_env_helper.py"
$CargoManifest = Join-Path $RepoRoot "rust\Cargo.toml"

$DataDir = Join-Path $TestRoot "data"
$AppDir = Join-Path $TestRoot "app"
$VenvDir = Join-Path $AppDir ".venv"
$VenvScripts = Join-Path $VenvDir "Scripts"
$VenvPython = Join-Path $VenvScripts "python.exe"
$ServerExe = Join-Path $VenvScripts "mcc-server.exe"
$DesktopCommandExe = Join-Path $VenvScripts "mcc-desktop.exe"
$BinDir = Join-Path $TestRoot "bin"
$IsWinHost = ($env:OS -eq "Windows_NT") -or ([System.Environment]::OSVersion.Platform -eq "Win32NT")
# On Windows uv venvs create Scripts\pythonw.exe as a console-subsystem shim,
# so uv's GUI trampoline (mcc-desktop.exe) opens visible Windows Terminal tabs
# and hits ConPTY pipe errors (0x800700e8) under MyClaudeCode.exe. Invoking
# python.exe directly lets CreateProcess(CREATE_NO_WINDOW) suppress windows.
$DesktopCommandSpec = if ($IsWinHost) { "$VenvPython -m my_claude_code.cli.desktop_entrypoint" } else { $DesktopCommandExe }
$RustCliName = if ($IsWinHost) { "mcc-cli.exe" } else { "mcc-cli" }
$RustCliBin = Join-Path $BinDir $RustCliName
$RustProxyName = if ($IsWinHost) { "mcc-proxy.exe" } else { "mcc-proxy" }
$RustProxyBin = Join-Path $BinDir $RustProxyName
$AdminStaticDir = Join-Path $RepoRoot "src\my_claude_code\api\admin_static"
$SnapshotFile = Join-Path $DataDir "runtime_snapshot.json"
$UseRustDataPlane = $RustDataPlane
if (-not $PSBoundParameters.ContainsKey("RustDataPlane")) {
    $envDataPlane = [Environment]::GetEnvironmentVariable("MCC_RUST_DATA_PLANE", "Process")
    if ($envDataPlane -and ($envDataPlane.Trim().ToLowerInvariant() -in @("0", "false", "no", "off"))) {
        $UseRustDataPlane = $false
    }
}
$WebView2Dir = Join-Path $TestRoot "webview2"
$ShellDataDir = Join-Path $TestRoot "shell-data"
$LogsDir = Join-Path $DataDir "logs"
$PidFile = Join-Path $DataDir "rust-test-server.pid"
$MetaFile = Join-Path $DataDir "rust-test-server.meta.json"
$OutLog = Join-Path $LogsDir "rust-test-server.out.log"
$ErrLog = Join-Path $LogsDir "rust-test-server.err.log"

$ProxyRunnerPorts = "42000-42999"
$HealthUrl = "http://127.0.0.1:${Port}/health"
$AdminUrl = "http://127.0.0.1:${Port}/admin"

function Format-CommandArgument {
    param([string] $Value)

    if ($Value -match '^[A-Za-z0-9_./:\\@%+=,\[\]-]+$') {
        return $Value
    }
    return "'" + ($Value -replace "'", "''") + "'"
}

function Format-CommandLine {
    param(
        [string] $FilePath,
        [string[]] $Arguments = @()
    )

    $parts = @($FilePath) + $Arguments
    return ($parts | ForEach-Object { Format-CommandArgument ([string] $_) }) -join " "
}

function Invoke-StepCommand {
    param(
        [string] $FilePath,
        [string[]] $Arguments = @()
    )

    $rendered = Format-CommandLine -FilePath $FilePath -Arguments $Arguments
    Write-Host "+ $rendered"
    if ($DryRun) {
        return
    }
    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $rendered"
    }
}

function Resolve-Actions {
    $selected = [System.Collections.Generic.List[string]]::new()
    foreach ($item in $Action) {
        foreach ($token in ($item -split ",")) {
            $trimmed = $token.Trim()
            if (-not $trimmed) { continue }
            $matched = $ValidActions | Where-Object { $_ -ieq $trimmed } | Select-Object -First 1
            if (-not $matched) {
                throw "Unknown action '$trimmed'. Expected one of: $($ValidActions -join ', ')"
            }
            if (-not $selected.Contains($matched)) {
                $selected.Add($matched)
            }
        }
    }
    if ($Stop -and -not $selected.Contains("Stop")) { $selected.Add("Stop") }
    if ($Sync -and -not $selected.Contains("Sync")) { $selected.Add("Sync") }
    if ($Install -and -not $selected.Contains("Install")) { $selected.Add("Install") }
    if ($Start -and -not $selected.Contains("Start")) { $selected.Add("Start") }
    if ($Status -and -not $selected.Contains("Status")) { $selected.Add("Status") }

    if ($selected.Count -eq 0) {
        $selected.Add("Status")
    }
    return ,$selected.ToArray()
}

function Resolve-PythonInvocation {
    if (Test-Path -LiteralPath $VenvPython) {
        return @{ FilePath = $VenvPython; PrefixArgs = @() }
    }
    $repoVenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (Test-Path -LiteralPath $repoVenvPython) {
        return @{ FilePath = $repoVenvPython; PrefixArgs = @() }
    }
    if (Get-Command python -ErrorAction SilentlyContinue) {
        return @{ FilePath = "python"; PrefixArgs = @() }
    }
    if (Get-Command py -ErrorAction SilentlyContinue) {
        return @{ FilePath = "py"; PrefixArgs = @("-3") }
    }
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        return @{ FilePath = "uv"; PrefixArgs = @("run", "--no-sync", "python") }
    }
    if ($DryRun) {
        return @{ FilePath = "python"; PrefixArgs = @() }
    }
    throw "No Python interpreter found (checked venv, python, py, uv)."
}

function Read-RecordedPid {
    if (-not (Test-Path -LiteralPath $PidFile)) {
        return $null
    }
    $raw = (Get-Content -LiteralPath $PidFile -Raw -ErrorAction SilentlyContinue)
    if (-not $raw) {
        return $null
    }
    $parsed = 0
    if ([int]::TryParse($raw.Trim(), [ref]$parsed) -and $parsed -gt 0) {
        return $parsed
    }
    return $null
}

function Test-ProcessRunning {
    param([int] $ProcessId)
    return $null -ne (Get-Process -Id $ProcessId -ErrorAction SilentlyContinue)
}

function Invoke-WithEnv {
    param(
        [hashtable] $Overrides,
        [scriptblock] $Body
    )

    $previous = @{}
    foreach ($key in $Overrides.Keys) {
        $existing = [Environment]::GetEnvironmentVariable($key, "Process")
        $previous[$key] = $existing
        [Environment]::SetEnvironmentVariable($key, [string] $Overrides[$key], "Process")
    }
    try {
        & $Body
    }
    finally {
        foreach ($key in $Overrides.Keys) {
            [Environment]::SetEnvironmentVariable($key, $previous[$key], "Process")
        }
    }
}

function Resolve-DesktopBinaryPath {
    if ($DesktopBinary) {
        return $DesktopBinary
    }
    $candidates = @(
        (Join-Path $RepoRoot "desktop-shell\src-tauri\target\release\MyClaudeCode.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\My Claude Code\MyClaudeCode.exe"),
        (Join-Path $env:USERPROFILE ".local\bin\MyClaudeCode.exe")
    )
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate) {
            return $candidate
        }
    }
    return $candidates[0]
}

function Invoke-SyncAction {
    Write-Host "==> Sync: $SourceConfigDir -> $DataDir (PORT=$Port, PROXY_RUNNER_PORTS=$ProxyRunnerPorts)"
    $python = Resolve-PythonInvocation
    $args = @()
    $args += $python.PrefixArgs
    $args += @(
        $HelperScript,
        "sync",
        "--source", $SourceConfigDir,
        "--dest", $DataDir,
        "--port", "$Port",
        "--proxy-runner-ports", $ProxyRunnerPorts
    )
    Invoke-StepCommand -FilePath $python.FilePath -Arguments $args
}

function Invoke-InstallAction {
    Write-Host "==> Install: $RepoRoot -> $VenvDir & $BinDir"
    if (-not $DryRun) {
        New-Item -ItemType Directory -Force -Path $AppDir | Out-Null
        New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
    }
    Invoke-StepCommand -FilePath "uv" -Arguments @("venv", "--allow-existing", $VenvDir)
    Invoke-StepCommand -FilePath "uv" -Arguments @("pip", "install", "--python", $VenvPython, "-e", $RepoRoot)
    Invoke-StepCommand -FilePath "cargo" -Arguments @("build", "--release", "--manifest-path", $CargoManifest, "--locked")

    $rustReleaseDir = Join-Path $RepoRoot "rust\target\release"
    if ($DryRun) {
        Write-Host "+ copy built release artifacts from $rustReleaseDir -> $BinDir"
        return
    }
    if (Test-Path -LiteralPath $rustReleaseDir) {
        Get-ChildItem -LiteralPath $rustReleaseDir -File | Where-Object {
            $_.Extension -in @(".exe", ".dll", ".rlib") -or $_.Name -in @("mcc-cli", "mcc-proxy")
        } | ForEach-Object {
            Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $BinDir $_.Name) -Force
        }
    }
}

function Invoke-StopAction {
    $recordedPid = Read-RecordedPid
    if ($DryRun) {
        Write-Host "+ stop recorded PID from $PidFile (never touches :8082)"
        return
    }
    if ($null -eq $recordedPid) {
        Write-Host "==> Stop: no recorded PID in $PidFile (nothing to stop)."
        return
    }
    Write-Host "==> Stop: stopping isolated PID $recordedPid recorded in $PidFile"
    if (Test-ProcessRunning -ProcessId $recordedPid) {
        if (($env:OS -eq "Windows_NT") -or ([System.Environment]::OSVersion.Platform -eq "Win32NT")) {
            & taskkill /PID $recordedPid /T /F | Out-Null
        }
        else {
            Stop-Process -Id $recordedPid -Force -ErrorAction SilentlyContinue
        }
        $deadline = (Get-Date).AddSeconds(10)
        while ((Get-Date) -lt $deadline -and (Test-ProcessRunning -ProcessId $recordedPid)) {
            Start-Sleep -Milliseconds 150
        }
    }
    Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $MetaFile -Force -ErrorAction SilentlyContinue
}

function Invoke-StartAction {
    if ($UseRustDataPlane) {
        $targetExe = $RustProxyBin
        $targetArgs = @(
            "--host", "127.0.0.1",
            "--port", "$Port",
            "--snapshot", $SnapshotFile,
            "--static-dir", $AdminStaticDir,
            "--spawn-backend", $ServerExe,
            "--",
            "--no-port-takeover"
        )
        $serverEnv = @{
            "MCC_CONFIG_DIR" = $DataDir
            "PORT" = "$Port"
            "MCC_RUST_CLI_BIN" = $RustCliBin
            "MCC_RUST_PROXY_BIN" = $RustProxyBin
            "MCC_RUST_DATA_PLANE" = "1"
            "MCC_RUNTIME_SNAPSHOT_PATH" = $SnapshotFile
            "MCC_OAUTH_SHARED_WRITE_BACK" = "0"
            "ANTHROPIC_OAUTH_WRITE_BACK" = "0"
            "CHATGPT_OAUTH_WRITE_BACK" = "0"
        }
        Write-Host "==> Start (Rust data plane): $(Format-CommandLine -FilePath $targetExe -Arguments $targetArgs)"
    }
    else {
        $targetExe = $ServerExe
        $targetArgs = @("--no-port-takeover")
        $serverEnv = @{
            "MCC_CONFIG_DIR" = $DataDir
            "PORT" = "$Port"
            "MCC_RUST_CLI_BIN" = $RustCliBin
            "MCC_RUST_DATA_PLANE" = "0"
            "MCC_OAUTH_SHARED_WRITE_BACK" = "0"
            "ANTHROPIC_OAUTH_WRITE_BACK" = "0"
            "CHATGPT_OAUTH_WRITE_BACK" = "0"
        }
        Write-Host "==> Start (Python only): $ServerExe --no-port-takeover (MCC_CONFIG_DIR=$DataDir, PORT=$Port)"
    }

    if ($DryRun) {
        Write-Host "+ env MCC_CONFIG_DIR=$(Format-CommandArgument $DataDir) PORT=$Port MCC_RUST_CLI_BIN=$(Format-CommandArgument $RustCliBin) MCC_RUST_DATA_PLANE=$($serverEnv['MCC_RUST_DATA_PLANE']) $(Format-CommandLine -FilePath $targetExe -Arguments $targetArgs)"
        Write-Host "+ poll $HealthUrl (timeout=${HealthTimeoutSeconds}s)"
        if ($OpenBrowser) {
            Write-Host "+ open browser $AdminUrl"
        }
        if ($LaunchDesktop) {
            $desktopExe = Resolve-DesktopBinaryPath
            Write-Host "+ launch desktop $(Format-CommandArgument $desktopExe) (MCC_SHELL_SEPARATE_INSTANCE=1, MCC_CONFIG_DIR=$(Format-CommandArgument $DataDir), MCC_RUST_CLI_BIN=$(Format-CommandArgument $RustCliBin), MCC_SHELL_DESKTOP_COMMAND=$(Format-CommandArgument $DesktopCommandSpec), MCC_SHELL_SERVER_COMMAND=$(Format-CommandArgument $ServerExe), WEBVIEW2_USER_DATA_FOLDER=$(Format-CommandArgument $WebView2Dir))"
        }
        return
    }

    if (-not (Test-Path -LiteralPath $ServerExe)) {
        throw "Isolated server executable not found at '$ServerExe'. Run with -Action Install first."
    }
    if ($UseRustDataPlane -and (-not (Test-Path -LiteralPath $RustProxyBin))) {
        throw "Rust gateway executable not found at '$RustProxyBin'. Run with -Action Install first."
    }

    $existingPid = Read-RecordedPid
    if ($null -ne $existingPid -and (Test-ProcessRunning -ProcessId $existingPid)) {
        throw "Isolated server already running with PID $existingPid ($PidFile). Run -Action Stop first."
    }

    New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null
    $proc = $null
    Invoke-WithEnv -Overrides $serverEnv -Body {
        $script:startedProc = Start-Process `
            -FilePath $targetExe `
            -ArgumentList $targetArgs `
            -WorkingDirectory $DataDir `
            -RedirectStandardOutput $OutLog `
            -RedirectStandardError $ErrLog `
            -WindowStyle Hidden `
            -PassThru
    }
    $proc = $script:startedProc
    if ($null -eq $proc -or $proc.Id -le 0) {
        throw "Failed to launch isolated server process '$targetExe'."
    }

    Set-Content -LiteralPath $PidFile -Value ([string] $proc.Id) -Encoding ascii -NoNewline
    $meta = @{
        pid = $proc.Id
        port = $Port
        config_dir = $DataDir
        health_url = $HealthUrl
        rust_data_plane = $UseRustDataPlane
        started_at = (Get-Date).ToUniversalTime().ToString("o")
    } | ConvertTo-Json
    Set-Content -LiteralPath $MetaFile -Value $meta -Encoding utf8

    $deadline = (Get-Date).AddSeconds($HealthTimeoutSeconds)
    $healthy = $false
    while ((Get-Date) -lt $deadline) {
        if (-not (Test-ProcessRunning -ProcessId $proc.Id)) {
            $errTail = if (Test-Path -LiteralPath $ErrLog) { (Get-Content -LiteralPath $ErrLog -Tail 30) -join "`n" } else { "" }
            Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
            throw "Isolated server (PID $($proc.Id)) exited before becoming healthy.`n$errTail"
        }
        try {
            $resp = Invoke-WebRequest -Uri $HealthUrl -TimeoutSec 2 -UseBasicParsing
            if ($resp.StatusCode -eq 200) {
                $healthy = $true
                break
            }
        }
        catch {
            Start-Sleep -Milliseconds 250
        }
    }

    if (-not $healthy) {
        Invoke-StopAction
        $errTail = if (Test-Path -LiteralPath $ErrLog) { (Get-Content -LiteralPath $ErrLog -Tail 30) -join "`n" } else { "" }
        throw "Timed out waiting ${HealthTimeoutSeconds}s for $HealthUrl.`n$errTail"
    }

    Write-Host "Isolated server healthy on $HealthUrl (PID $($proc.Id))."

    if ($OpenBrowser) {
        Start-Process $AdminUrl | Out-Null
    }

    if ($LaunchDesktop) {
        $desktopExe = Resolve-DesktopBinaryPath
        if (-not (Test-Path -LiteralPath $desktopExe)) {
            throw "MyClaudeCode desktop binary not found at '$desktopExe'."
        }
        New-Item -ItemType Directory -Force -Path $WebView2Dir | Out-Null
        New-Item -ItemType Directory -Force -Path $ShellDataDir | Out-Null
        $desktopEnv = @{
            "MCC_SHELL_SEPARATE_INSTANCE" = "1"
            "MCC_CONFIG_DIR" = $DataDir
            "MCC_RUST_CLI_BIN" = $RustCliBin
            "MCC_SHELL_DESKTOP_COMMAND" = $DesktopCommandSpec
            "MCC_SHELL_SERVER_COMMAND" = $ServerExe
            "WEBVIEW2_USER_DATA_FOLDER" = $WebView2Dir
            "MCC_SHELL_DATA_DIR" = $ShellDataDir
        }
        Invoke-WithEnv -Overrides $desktopEnv -Body {
            Start-Process -FilePath $desktopExe -WorkingDirectory $TestRoot | Out-Null
        }
    }
}

function Invoke-StatusAction {
    $recordedPid = Read-RecordedPid
    $running = ($null -ne $recordedPid) -and (Test-ProcessRunning -ProcessId $recordedPid)
    $healthy = $false
    if ($running) {
        try {
            $resp = Invoke-WebRequest -Uri $HealthUrl -TimeoutSec 2 -UseBasicParsing
            $healthy = ($resp.StatusCode -eq 200)
        }
        catch {
            $healthy = $false
        }
    }
    $report = [ordered]@{
        test_root = $TestRoot
        data_dir = $DataDir
        port = $Port
        pid_file = $PidFile
        recorded_pid = $recordedPid
        running = $running
        healthy = $healthy
        health_url = $HealthUrl
    }
    Write-Output ($report | ConvertTo-Json)
}

$actionsToRun = Resolve-Actions
foreach ($step in $actionsToRun) {
    switch ($step) {
        "Stop" { Invoke-StopAction }
        "Sync" { Invoke-SyncAction }
        "Install" { Invoke-InstallAction }
        "Start" { Invoke-StartAction }
        "Status" { Invoke-StatusAction }
    }
}
