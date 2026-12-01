$ErrorActionPreference = "Continue"
$projDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$venvPy = Join-Path $projDir ".venv\Scripts\python.exe"
$pidFile = Join-Path $projDir "logs\uvicorn.pid"
$qnxIp = if ($env:QNX_HOST) { $env:QNX_HOST } else { "192.168.56.102" }

function Test-IsProjectBackend($ProcInfo) {
    if (-not $ProcInfo) { return $false }
    $ownsVenv = ($ProcInfo.ExecutablePath -eq $venvPy) -or ($ProcInfo.CommandLine -match [regex]::Escape($projDir))
    return $ownsVenv -and ($ProcInfo.CommandLine -match "uvicorn") -and ($ProcInfo.CommandLine -match "backend\.app:app")
}

Write-Host "Stopping QNX Sentinel AI services..."

$healthOk = $false
try {
    $health = Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:8000/api/health" -TimeoutSec 2
    if ($health.status -eq "ok" -and $health.qnx_core.ingest_port -eq 9101) {
        $healthOk = $true
    }
} catch {}

if ($healthOk) {
    try { Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/simulator/stop" -TimeoutSec 2 | Out-Null } catch {}
}

$stoppedPids = @()
if (Test-Path $pidFile) {
    $rawPid = (Get-Content $pidFile -Raw -ErrorAction SilentlyContinue)
    if ($rawPid -match '^\s*(\d+)\s*$') {
        $pidNum = [int]$matches[1]
        $procInfo = Get-CimInstance Win32_Process -Filter "ProcessId = $pidNum" -ErrorAction SilentlyContinue
        if (Test-IsProjectBackend $procInfo) {
            Stop-Process -Id $pidNum -Force -ErrorAction SilentlyContinue
            $stoppedPids += $pidNum
        }
    }
    Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
}

Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
    Test-IsProjectBackend $_
} | ForEach-Object {
    Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
    if ($stoppedPids -notcontains $_.ProcessId) {
        $stoppedPids += $_.ProcessId
    }
}

$tcp = New-Object System.Net.Sockets.TcpClient
$sshReachable = $false
try {
    $iar = $tcp.BeginConnect($qnxIp, 22, $null, $null)
    if ($iar.AsyncWaitHandle.WaitOne(400, $false)) {
        $tcp.EndConnect($iar)
        $sshReachable = $true
    }
} catch {} finally { $tcp.Close() }

if ($sshReachable) {
    & ssh -o BatchMode=yes -o ConnectTimeout=3 qnx-sentinel "slay -s KILL sentinel_qnx 2>/dev/null || true" | Out-Null
} else {
    Write-Host "QNX VM SSH ($qnxIp`:22) not reachable; skipped remote sentinel_qnx stop." -ForegroundColor Yellow
}

if ($stoppedPids.Count -gt 0) {
    Write-Host "Stopped QNX Sentinel AI backend PID(s): $($stoppedPids -join ', ')"
} else {
    Write-Host "No running project FastAPI backend found."
}
