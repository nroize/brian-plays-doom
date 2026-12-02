<#
.SYNOPSIS
  Graceful GPU yield helper for shared AMD workstations.
  Triggers clean <5-second checkpoint save and VRAM release on any active DOOM-SPAUN run.
#>
param(
    [string]$YieldFile = "yield_gpu.flag",
    [int]$TimeoutSeconds = 30
)

$RepoRoot = Split-Path -Parent $PSScriptRoot
$Sentinel = Join-Path $RepoRoot $YieldFile

Write-Host "Creating GPU yield sentinel: $Sentinel" -ForegroundColor Yellow
New-Item -ItemType File -Force -Path $Sentinel | Out-Null
Write-Host "Waiting for DOOM-SPAUN to finish current DOOM tic, save checkpoint, and release GPU VRAM..." -ForegroundColor Cyan

$sw = [System.Diagnostics.Stopwatch]::StartNew()
while ($sw.Elapsed.TotalSeconds -lt $TimeoutSeconds) {
    $procs = Get-Process -ErrorAction SilentlyContinue | Where-Object {
        $_.ProcessName -match "doom-spaun" -or
        ($_.ProcessName -match "python" -and $_.CommandLine -match "doom_spaun")
    }
    if (-not $procs) {
        Write-Host "`nGPU is now FREE! (yield completed in $([math]::Round($sw.Elapsed.TotalSeconds, 1))s)" -ForegroundColor Green
        Remove-Item -Force -ErrorAction SilentlyContinue $Sentinel
        exit 0
    }
    Start-Sleep -Milliseconds 500
}

Write-Warning "Timed out waiting after ${TimeoutSeconds}s; sentinel left in place at $Sentinel."
