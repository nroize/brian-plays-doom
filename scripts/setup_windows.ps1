<#
.SYNOPSIS
  One-shot setup script for DOOM-SPAUN on Windows with AMD ROCm / HIP GPUs.

.DESCRIPTION
  1. Auto-detects AMD HIP SDK (HIP_PATH / C:\Program Files\AMD\ROCm\*) & Visual Studio MSVC x64.
  2. Auto-detects the local AMD GPU offload architecture (or accepts `-GpuArch gfxXXXX`).
  3. Compiles crates/nef-rocm/kernels/runtime_api.hip -> target\release\nef_rocm_kernels.dll
     (auto-detecting rocFFT or falling back to the built-in pure-HIP radix-2 FFT).
  4. Builds the standalone Rust CLI (`target\release\doom-spaun.exe`).
  5. Creates Python 3.12 `.venv` via `uv`, installs ViZDoom + Python deps, builds PyO3 wheel.
  6. Runs `doom-spaun.exe info` and `doom-spaun.exe parity` on your AMD GPU!
#>
param(
    [string]$GpuArch = "",
    [switch]$NoRocFft,
    [switch]$InstallPyTorchRocm,
    [switch]$SkipPython
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "=== DOOM-SPAUN Windows + AMD ROCm/HIP Setup ===" -ForegroundColor Cyan

# ----------------------------------------------------------------------------
# 1. Locate AMD HIP SDK & detect GPU architecture
# ----------------------------------------------------------------------------
function Find-HipPath {
    if ($env:HIP_PATH -and (Test-Path $env:HIP_PATH)) { return $env:HIP_PATH }
    if ($env:ROCM_PATH -and (Test-Path $env:ROCM_PATH)) { return $env:ROCM_PATH }
    $rocmBase = "C:\Program Files\AMD\ROCm"
    if (Test-Path $rocmBase) {
        $latest = Get-ChildItem -Directory $rocmBase | Sort-Object Name -Descending | Select-Object -First 1
        if ($latest) { return $latest.FullName }
    }
    if (Test-Path "C:\Program Files\AMD\HIP") { return "C:\Program Files\AMD\HIP" }
    return $null
}

function Detect-GpuArch([string]$HipRoot) {
    if ($env:DOOM_SPAUN_GPU_ARCH) { return $env:DOOM_SPAUN_GPU_ARCH }
    $hipInfo = Join-Path $HipRoot "bin\hipInfo.exe"
    if (Test-Path $hipInfo) {
        try {
            $out = & $hipInfo 2>$null | Out-String
            if ($out -match "gcnArchName:\s*(gfx[0-9a-fA-F]+)") {
                return $matches[1]
            }
        } catch {}
    }
    return "gfx1100"
}

$HipPath = Find-HipPath
if (-not $HipPath) {
    Write-Error @"
AMD HIP SDK not found!
Install the AMD HIP SDK for Windows and ensure HIP_PATH is set
(typically C:\Program Files\AMD\ROCm\<version>), then re-run this script.
"@
}
$HipPath = $HipPath.TrimEnd('\', '/')
$env:HIP_PATH = $HipPath
$env:PATH = "$HipPath\bin;$env:PATH"

if (-not $GpuArch) {
    $GpuArch = Detect-GpuArch $HipPath
}
$env:DOOM_SPAUN_GPU_ARCH = $GpuArch
Write-Host "[1/6] Found AMD HIP SDK: $HipPath (GPU target=$GpuArch)" -ForegroundColor Green

# ----------------------------------------------------------------------------
# 2. Ensure Visual Studio x64 MSVC toolchain is loaded (needed by hipcc & Rust)
# ----------------------------------------------------------------------------
if (-not (Get-Command link.exe -ErrorAction SilentlyContinue)) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($vsPath) {
            $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $vcvars) {
                Write-Host "[2/6] Importing Visual Studio x64 MSVC environment from $vsPath..." -ForegroundColor Yellow
                $envDump = cmd /c "`"$vcvars`" >nul 2>&1 && set"
                foreach ($line in $envDump) {
                    if ($line -match "^([^=]+)=(.*)$") {
                        [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
                    }
                }
            }
        }
    }
}
Write-Host "[2/6] MSVC / Rust toolchain ready." -ForegroundColor Green

# ----------------------------------------------------------------------------
# 3. Compile HIP kernels -> target\release\nef_rocm_kernels.dll
# ----------------------------------------------------------------------------
$hipcc = Join-Path $HipPath "bin\hipcc.bin.exe"
if (-not (Test-Path $hipcc)) { $hipcc = Join-Path $HipPath "bin\hipcc.exe" }
if (-not (Test-Path $hipcc)) { $hipcc = Join-Path $HipPath "bin\hipcc.bat" }
if (-not (Test-Path $hipcc)) { $hipcc = "hipcc" }

$hasRocFft = $false
if (-not $NoRocFft) {
    $rocfftLib = Join-Path $HipPath "lib\rocfft.lib"
    $rocfftInc1 = Join-Path $HipPath "include\rocfft\rocfft.h"
    $rocfftInc2 = Join-Path $HipPath "include\rocfft.h"
    if ((Test-Path $rocfftLib) -and ((Test-Path $rocfftInc1) -or (Test-Path $rocfftInc2))) {
        $hasRocFft = $true
    }
}

$ReleaseDir = Join-Path $RepoRoot "target\release"
New-Item -ItemType Directory -Force -Path $ReleaseDir | Out-Null
$OutDll = Join-Path $ReleaseDir "nef_rocm_kernels.dll"
$KernelsDir = Join-Path $RepoRoot "crates\nef-rocm\kernels"

$HipPathForFlags = $HipPath
if ($HipPath -match "\s") {
    $shortCand = (cmd /c "for %I in (`"$HipPath`") do @echo %~sI").Trim()
    if ($shortCand -and (Test-Path $shortCand)) { $HipPathForFlags = $shortCand }
}

$hipArgs = @(
    "--offload-arch=$GpuArch",
    "-O3",
    "-std=c++17",
    "-shared",
    "-DNEF_BUILD_DLL",
    "-I$KernelsDir",
    "-I$HipPathForFlags\include",
    "-L$HipPathForFlags\lib"
)
if ($hasRocFft) {
    $hipArgs += "-DNEF_HAVE_ROCFFT"
}
$hipArgs += (Join-Path $KernelsDir "runtime_api.hip")
$hipArgs += @("-o", $OutDll)
if ($hasRocFft) {
    $hipArgs += (Join-Path $HipPathForFlags "lib\rocfft.lib")
}

Write-Host "[3/6] Compiling HIP kernels ($GpuArch, rocFFT=$hasRocFft) -> $OutDll ..." -ForegroundColor Cyan
& $hipcc @hipArgs
if ($LASTEXITCODE -ne 0) {
    Write-Error "hipcc failed! If rocFFT headers caused an issue, retry with: .\scripts\setup_windows.ps1 -NoRocFft"
}
Copy-Item -Force $OutDll (Join-Path $RepoRoot "nef_rocm_kernels.dll")
Write-Host "[3/6] Built nef_rocm_kernels.dll successfully!" -ForegroundColor Green

# ----------------------------------------------------------------------------
# 4. Build standalone Rust CLI (`doom-spaun.exe`)
# ----------------------------------------------------------------------------
Write-Host "[4/6] Building Rust workspace (release)..." -ForegroundColor Cyan
$env:DOOM_SPAUN_SKIP_HIP_BUILD = "1"
cargo build --release --bin doom-spaun
if ($LASTEXITCODE -ne 0) { Write-Error "cargo build failed" }

# ----------------------------------------------------------------------------
# 5. Python 3.12 virtualenv + ViZDoom + PyO3 extension (`maturin`)
# ----------------------------------------------------------------------------
if (-not $SkipPython) {
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        Write-Warning "uv not found on PATH. Install via: irm https://astral.sh/uv/install.ps1 | iex"
    } else {
        Write-Host "[5/6] Setting up Python 3.12 .venv + ViZDoom + PyO3 bridge..." -ForegroundColor Cyan
        uv venv --python 3.12 .venv
        $PyBin = Join-Path $RepoRoot ".venv\Scripts\python.exe"
        uv pip install --python $PyBin maturin numpy scipy pillow matplotlib imageio-ffmpeg pytest vizdoom

        if ($InstallPyTorchRocm) {
            Write-Host "Installing PyTorch for Windows ROCm (falling back to CPU wheel if unavailable)..." -ForegroundColor Yellow
            try {
                uv pip install --python $PyBin `
                    "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl" `
                    torchvision
            } catch {
                Write-Warning "AMD ROCm wheel URL unreachable; installing standard PyTorch instead."
                uv pip install --python $PyBin torch
            }
        } else {
            uv pip install --python $PyBin torch
        }

        $env:VIRTUAL_ENV = Join-Path $RepoRoot ".venv"
        & (Join-Path $RepoRoot ".venv\Scripts\maturin.exe") develop --release
        if ($LASTEXITCODE -ne 0) { Write-Error "maturin develop failed" }
        Write-Host "[5/6] Built & installed doom_spaun_rs PyO3 extension!" -ForegroundColor Green
    }
}

# ----------------------------------------------------------------------------
# 6. Verify GPU detection & CPU vs GPU numerical parity
# ----------------------------------------------------------------------------
Write-Host "[6/6] Running AMD GPU hardware probe & 6-kernel CPU vs GPU parity suite..." -ForegroundColor Cyan
$env:DOOM_SPAUN_ROCM_LIB = $OutDll
& (Join-Path $ReleaseDir "doom-spaun.exe") info --scale all
& (Join-Path $ReleaseDir "doom-spaun.exe") parity
if ($LASTEXITCODE -ne 0) { Write-Error "GPU parity check failed!" }

Write-Host "`nALL DONE! DOOM-SPAUN is ready on this AMD machine." -ForegroundColor Green
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "  1. Run benchmarks:           .\scripts\run_rocm_bench.ps1"
Write-Host "  2. Run 33.8M real-time DOOM: .\scripts\run_rocm_doom.ps1 -Scale realtime -Scenario my_way_home -TrainVision"
Write-Host "  3. Record 1.07B flex video:  .\scripts\run_rocm_doom.ps1 -Scale flex -Scenario my_way_home -Frames 2100"
