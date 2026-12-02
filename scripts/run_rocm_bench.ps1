<#
.SYNOPSIS
  AMD ROCm/HIP Benchmark: verifies CPU vs GPU parity, 33.8M real-time throughput,
  and 1.071B-neuron pure-f32 VRAM / bandwidth / NVMe checkpoint save-load speed.
#>
param(
    [int]$FlexFrames = 5,
    [int]$Ticks = 29,
    [string]$YieldFile = "yield_gpu.flag",
    [switch]$SkipFlex
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$Exe = Join-Path $RepoRoot "target\release\doom-spaun.exe"
$Dll = Join-Path $RepoRoot "target\release\nef_rocm_kernels.dll"
if (-not (Test-Path $Exe)) { Write-Error "Run .\scripts\setup_windows.ps1 first!" }
$env:DOOM_SPAUN_ROCM_LIB = $Dll

New-Item -ItemType Directory -Force -Path "checkpoints" | Out-Null

Write-Host "`n=== [1/3] CPU vs AMD GPU Kernel Parity ===" -ForegroundColor Cyan
& $Exe parity
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n=== [2/3] Real-Time Scale Benchmark (~33.8M LIF neurons, target ~35 FPS) ===" -ForegroundColor Cyan
& $Exe bench --scale realtime --backend rocm --frames 15 --ticks 28 --yield-on-file $YieldFile
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (-not $SkipFlex) {
    Write-Host "`n=== [3/3] 1.071B LIF Neurons on AMD ROCm/HIP (Pure f32, ~23.2 GB VRAM) ===" -ForegroundColor Yellow
    & $Exe bench --scale flex --backend rocm --frames $FlexFrames --ticks $Ticks `
        --yield-on-file $YieldFile `
        --checkpoint "checkpoints\bench_flex.dscheckpoint"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
