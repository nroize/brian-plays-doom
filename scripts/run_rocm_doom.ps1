<#
.SYNOPSIS
  Runs DOOM-SPAUN on AMD ROCm/HIP: optional offline Visual Cortex CNN training,
  closed-loop ViZDoom gameplay with graceful yield guard & checkpointing, and
  4-panel 35 FPS HD MP4 dashboard recording.
#>
param(
    [ValidateSet("tiny", "dev", "realtime", "flex")]
    [string]$Scale = "realtime",
    [string]$Scenario = "my_way_home",
    [string]$Wad = "",
    [int]$Frames = 700,
    [int]$Ticks = 29,
    [double]$MaxMinutes = 60,
    [string]$YieldFile = "yield_gpu.flag",
    [string]$VisionWeights = "",
    [string]$OutVideo = "",
    [switch]$TrainVision,
    [switch]$Resume,
    [switch]$Visible
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$Py = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { Write-Error "Run .\scripts\setup_windows.ps1 first!" }

$Dll = Join-Path $RepoRoot "target\release\nef_rocm_kernels.dll"
if (Test-Path $Dll) { $env:DOOM_SPAUN_ROCM_LIB = $Dll }

New-Item -ItemType Directory -Force -Path "outputs", "checkpoints" | Out-Null

if (-not $VisionWeights) {
    $VisionWeights = "outputs\vision_$Scale.dsweights"
}
if (-not $OutVideo) {
    $OutVideo = "outputs\doom_spaun_${Scale}_${Scenario}.mp4"
}
$CkptPath = "checkpoints\doom_spaun_${Scale}_${Scenario}.dscheckpoint"

if (Test-Path $YieldFile) {
    Write-Warning "Removing stale yield sentinel file: $YieldFile"
    Remove-Item -Force $YieldFile
}

if ($TrainVision) {
    Write-Host "`n=== Offline 18-ch Dual-Stream Visual Cortex CNN Training ($Scale, DSWGT003) ===" -ForegroundColor Cyan
    $TrainScenarios = "$Scenario,my_way_home,deadly_corridor,defend_the_center,freedoom1_e1m1,freedoom2_map01"
    & $Py -m doom_spaun.vision_train `
        --scale $Scale `
        --scenario $TrainScenarios `
        --samples 3000 `
        --epochs 24 `
        --out $VisionWeights
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$runArgs = @(
    "-m", "doom_spaun.runner",
    "--scale", $Scale,
    "--backend", "rocm",
    "--scenario", $Scenario,
    "--frames", "$Frames",
    "--ticks", "$Ticks",
    "--max-minutes", "$MaxMinutes",
    "--yield-on-file", $YieldFile,
    "--save-checkpoint", $CkptPath,
    "--checkpoint-every", "100",
    "--record-video", $OutVideo,
    "--log-jsonl", "outputs\telemetry_${Scale}_${Scenario}.jsonl"
)
if ($Wad) { $runArgs += @("--wad", $Wad) }
if (Test-Path $VisionWeights) { $runArgs += @("--vision-weights", $VisionWeights) }
if ($Resume -and (Test-Path $CkptPath)) { $runArgs += @("--resume-checkpoint", $CkptPath) }
if ($Visible) { $runArgs += "--visible" }

Write-Host "`n=== Launching DOOM-SPAUN ($Scale | $Scenario | $Frames frames) ===" -ForegroundColor Yellow
Write-Host "Graceful pause trigger: run .\scripts\yield_gpu.ps1 (or create $YieldFile) to checkpoint & free VRAM cleanly." -ForegroundColor DarkGray
& $Py @runArgs
