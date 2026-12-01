$ErrorActionPreference = "Continue"
$projDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$venvPy = Join-Path $projDir ".venv\Scripts\python.exe"
$vbox = "C:\Program Files\Oracle\VirtualBox\VBoxManage.exe"
$qnxIp = if ($env:QNX_HOST) { $env:QNX_HOST } else { "192.168.56.102" }
$logDir = Join-Path $projDir "logs"
$pidFile = Join-Path $logDir "uvicorn.pid"
$logOut = Join-Path $logDir "uvicorn_out.log"
$logErr = Join-Path $logDir "uvicorn_err.log"

if (-not (Test-Path $venvPy)) {
    Write-Host "Virtual environment Python not found: $venvPy" -ForegroundColor Red
    exit 1
}
New-Item -ItemType Directory -Path $logDir -Force | Out-Null

function Test-TcpPort([string]$TargetHost, [int]$Port, [int]$TimeoutMs = 300) {
    $tcp = New-Object System.Net.Sockets.TcpClient
    try {
        $iar = $tcp.BeginConnect($TargetHost, $Port, $null, $null)
        if ($iar.AsyncWaitHandle.WaitOne($TimeoutMs, $false)) {
            $tcp.EndConnect($iar)
            return $true
        }
    } catch {} finally { $tcp.Close() }
    return $false
}

function Test-IsProjectBackend($ProcInfo) {
    if (-not $ProcInfo) { return $false }
    $ownsVenv = ($ProcInfo.ExecutablePath -eq $venvPy) -or ($ProcInfo.CommandLine -match [regex]::Escape($projDir))
    return $ownsVenv -and ($ProcInfo.CommandLine -match "uvicorn") -and ($ProcInfo.CommandLine -match "backend\.app:app")
}

function Stop-ProjectBackend {
    if (Test-Path $pidFile) {
        $rawPid = (Get-Content $pidFile -Raw -ErrorAction SilentlyContinue)
        if ($rawPid -match '^\s*(\d+)\s*$') {
            $pidNum = [int]$matches[1]
            $procInfo = Get-CimInstance Win32_Process -Filter "ProcessId = $pidNum" -ErrorAction SilentlyContinue
            if (Test-IsProjectBackend $procInfo) {
                Stop-Process -Id $pidNum -Force -ErrorAction SilentlyContinue
            }
        }
        Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
    }

    Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        Test-IsProjectBackend $_
    } | ForEach-Object {
        Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
    }
}

Write-Host "[1/4] Checking VirtualBox QNX OS 8.0 VM ('qnx-sentinel')..."
if (-not (Test-Path $vbox)) {
    Write-Host "VirtualBox VBoxManage not found: $vbox" -ForegroundColor Red
    exit 1
}
$running = (& $vbox list runningvms 2>$null) -join "`n"
if ($running -notmatch "qnx-sentinel") {
    & $vbox startvm "qnx-sentinel" --type headless
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Failed to start VirtualBox VM 'qnx-sentinel'." -ForegroundColor Red
        exit 1
    }
}

$sshReady = $false
for ($i = 0; $i -lt 30; $i++) {
    if (Test-TcpPort $qnxIp 22 400) {
        $sshProbe = (& ssh -o BatchMode=yes -o ConnectTimeout=3 qnx-sentinel "echo READY" 2>$null) -join ""
        if ($LASTEXITCODE -eq 0 -and $sshProbe -match "READY") {
            $sshReady = $true
            break
        }
    }
    Start-Sleep -Seconds 2
}
if (-not $sshReady) {
    Write-Host "QNX VM SSH ($qnxIp`:22 / alias qnx-sentinel) did not become ready in time." -ForegroundColor Red
    exit 1
}

Write-Host "[2/4] Starting native QNX C/C++ safety core (/data/home/root/sentinel_qnx)..."
$binCheck = (& ssh -o BatchMode=yes -o ConnectTimeout=5 qnx-sentinel "test -x /data/home/root/sentinel_qnx && echo OK" 2>$null) -join ""
if ($binCheck -notmatch "OK") {
    Write-Host "Native binary /data/home/root/sentinel_qnx is missing or not executable on QNX VM." -ForegroundColor Red
    exit 1
}
& ssh -o BatchMode=yes -o ConnectTimeout=5 qnx-sentinel "slay -s KILL sentinel_qnx 2>/dev/null || true" | Out-Null
Start-Process -FilePath "ssh" -ArgumentList "-o", "BatchMode=yes", "qnx-sentinel", "/data/home/root/sentinel_qnx >/tmp/sentinel.log 2>&1" -WindowStyle Minimized

$qnxPortsReady = $false
for ($i = 0; $i -lt 20; $i++) {
    if ((Test-TcpPort $qnxIp 9100 300) -and (Test-TcpPort $qnxIp 9101 300)) {
        $qnxPortsReady = $true
        break
    }
    Start-Sleep -Milliseconds 400
}
if (-not $qnxPortsReady) {
    Write-Host "QNX sentinel_qnx TCP ports (:9100/:9101) did not open in time." -ForegroundColor Red
    exit 1
}

Write-Host "[3/4] Starting FastAPI + ML + SQLite Backend (http://127.0.0.1:8000)..."
Stop-ProjectBackend
Start-Sleep -Milliseconds 400
Remove-Item $logOut, $logErr -Force -ErrorAction SilentlyContinue

$backendProc = Start-Process -FilePath $venvPy `
    -ArgumentList "-m", "uvicorn", "backend.app:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $projDir `
    -RedirectStandardOutput $logOut `
    -RedirectStandardError $logErr `
    -WindowStyle Hidden `
    -PassThru

[System.IO.File]::WriteAllText($pidFile, "$($backendProc.Id)", (New-Object System.Text.UTF8Encoding($false)))

for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Milliseconds 500
    if ($backendProc.HasExited) {
        Write-Host "FastAPI backend exited early with code $($backendProc.ExitCode)." -ForegroundColor Red
        if (Test-Path $logErr) { Get-Content $logErr -Tail 30 }
        Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
        exit 1
    }
    if (Test-TcpPort "127.0.0.1" 8000 300) {
        try {
            $health = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/health" -TimeoutSec 3
            if ($health.status -eq "ok") {
                Write-Host "[4/4] System LIVE (PID $($backendProc.Id))! Opening http://127.0.0.1:8000" -ForegroundColor Green
                Start-Process "http://127.0.0.1:8000"
                exit 0
            }
        } catch {}
    }
}

Write-Host "Timed out waiting for FastAPI on port 8000. Recent stderr:" -ForegroundColor Yellow
if (Test-Path $logErr) { Get-Content $logErr -Tail 30 }
exit 1
