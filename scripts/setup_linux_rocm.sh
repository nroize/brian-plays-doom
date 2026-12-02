#!/usr/bin/env bash
# One-shot setup script for DOOM-SPAUN on Linux & Windows WSL2 with AMD ROCm / HIP.
#
# Usage:
#   ./scripts/setup_linux_rocm.sh [--gpu-arch gfx1100] [--no-rocfft] [--skip-python]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

GPU_ARCH="${DOOM_SPAUN_GPU_ARCH:-}"
NO_ROCFFT=0
SKIP_PYTHON=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu-arch) GPU_ARCH="$2"; shift 2 ;;
        --no-rocfft) NO_ROCFFT=1; shift ;;
        --skip-python) SKIP_PYTHON=1; shift ;;
        *) echo "Unknown flag: $1" >&2; exit 2 ;;
    esac
done

echo "=== DOOM-SPAUN Linux / WSL2 + AMD ROCm Setup ==="

# ----------------------------------------------------------------------------
# 1. Detect WSL2 vs Native Linux & locate ROCm
# ----------------------------------------------------------------------------
IS_WSL=0
if grep -qi microsoft /proc/version 2>/dev/null || [[ -e /dev/dxg ]]; then
    IS_WSL=1
    echo "[1/6] Detected WSL2 environment (/dev/dxg present: $([[ -e /dev/dxg ]] && echo yes || echo NO))"
    if [[ "$REPO_ROOT" == /mnt/* ]]; then
        echo "WARNING: Repo is on Windows mount ($REPO_ROOT). For fast NVMe checkpointing & builds, clone inside the WSL ext4 filesystem (e.g. ~/brian-plays-doom)."
    fi
else
    echo "[1/6] Detected native Linux environment"
fi

ROCM_ROOT="${ROCM_PATH:-${HIP_PATH:-/opt/rocm}}"
if [[ ! -d "$ROCM_ROOT" ]]; then
    echo "ERROR: ROCm directory not found at $ROCM_ROOT (set ROCM_PATH or install AMD ROCm / ROCDXG)." >&2
    exit 1
fi
export ROCM_PATH="$ROCM_ROOT"
export HIP_PATH="$ROCM_ROOT"
export PATH="$ROCM_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_ROOT/lib:${LD_LIBRARY_PATH:-}"

HIPCC="$ROCM_ROOT/bin/hipcc"
if [[ ! -x "$HIPCC" ]]; then
    HIPCC="$(command -v hipcc || true)"
fi
if [[ -z "$HIPCC" ]]; then
    echo "ERROR: hipcc not found in $ROCM_ROOT/bin or PATH." >&2
    exit 1
fi

# Auto-detect GPU target arch (explicit --offload-arch is required in WSL2)
if [[ -z "$GPU_ARCH" ]]; then
    if command -v rocminfo >/dev/null 2>&1; then
        GPU_ARCH="$(rocminfo 2>/dev/null | grep -oE 'gfx[0-9a-fA-F]{3,4}' | head -n 1 || true)"
    fi
fi
if [[ -z "$GPU_ARCH" ]]; then
    GPU_ARCH="gfx1100"
    echo "Note: Could not auto-detect GPU arch; defaulting to --offload-arch=$GPU_ARCH (override with --gpu-arch gfxXXXX)."
fi
export DOOM_SPAUN_GPU_ARCH="$GPU_ARCH"
echo "[1/6] Using ROCm: $ROCM_ROOT | hipcc: $HIPCC | target: $GPU_ARCH"

# ----------------------------------------------------------------------------
# 2. Check optional rocFFT availability
# ----------------------------------------------------------------------------
HAS_ROCFFT=0
if [[ "$NO_ROCFFT" -eq 0 ]]; then
    if [[ -f "$ROCM_ROOT/lib/librocfft.so" ]] && { [[ -f "$ROCM_ROOT/include/rocfft/rocfft.h" ]] || [[ -f "$ROCM_ROOT/include/rocfft.h" ]]; }; then
        HAS_ROCFFT=1
    fi
fi

# ----------------------------------------------------------------------------
# 3. Compile HIP kernels -> target/release/libnef_rocm_kernels.so
# ----------------------------------------------------------------------------
RELEASE_DIR="$REPO_ROOT/target/release"
mkdir -p "$RELEASE_DIR"
OUT_SO="$RELEASE_DIR/libnef_rocm_kernels.so"
KERNELS_DIR="$REPO_ROOT/crates/nef-rocm/kernels"

HIP_FLAGS=(
    "--offload-arch=$GPU_ARCH"
    -O3
    -std=c++17
    -shared
    -fPIC
    "-I$KERNELS_DIR"
    "-I$ROCM_ROOT/include"
    "-L$ROCM_ROOT/lib"
    "-Wl,-rpath,$ROCM_ROOT/lib"
)
if [[ "$HAS_ROCFFT" -eq 1 ]]; then
    HIP_FLAGS+=(-DNEF_HAVE_ROCFFT)
fi

HIP_LIBS=()
if [[ "$HAS_ROCFFT" -eq 1 ]]; then
    HIP_LIBS+=(-lrocfft)
fi

echo "[2/6] Compiling HIP kernels ($GPU_ARCH, rocFFT=$HAS_ROCFFT) -> $OUT_SO ..."
"$HIPCC" "${HIP_FLAGS[@]}" "$KERNELS_DIR/runtime_api.hip" -o "$OUT_SO" "${HIP_LIBS[@]}"
cp -f "$OUT_SO" "$REPO_ROOT/libnef_rocm_kernels.so"
echo "[2/6] Built libnef_rocm_kernels.so successfully!"

# ----------------------------------------------------------------------------
# 4. Build standalone Rust CLI (`doom-spaun`)
# ----------------------------------------------------------------------------
echo "[3/6] Building Rust workspace (release)..."
DOOM_SPAUN_SKIP_HIP_BUILD=1 cargo build --release --bin doom-spaun

# ----------------------------------------------------------------------------
# 5. Python 3.12 virtualenv + ViZDoom + PyO3 bridge (`maturin`)
# ----------------------------------------------------------------------------
if [[ "$SKIP_PYTHON" -eq 0 ]]; then
    if ! command -v uv >/dev/null 2>&1; then
        echo "WARNING: uv not found. Install via: curl -LsSf https://astral.sh/uv/install.sh | sh"
    else
        echo "[4/6] Setting up Python 3.12 .venv + ViZDoom + PyO3 extension..."
        uv venv --python 3.12 .venv
        uv pip install --python .venv/bin/python maturin numpy scipy pillow matplotlib imageio-ffmpeg pytest vizdoom torch
        echo "[5/6] Building PyO3 extension (doom_spaun_rs)..."
        DOOM_SPAUN_SKIP_HIP_BUILD=1 VIRTUAL_ENV="$REPO_ROOT/.venv" .venv/bin/maturin develop --release
    fi
fi

# ----------------------------------------------------------------------------
# 6. Hardware probe & 6-kernel CPU vs GPU parity check
# ----------------------------------------------------------------------------
echo "[6/6] Running AMD GPU probe & 6-kernel CPU vs GPU parity suite..."
export DOOM_SPAUN_ROCM_LIB="$OUT_SO"
"$RELEASE_DIR/doom-spaun" info --scale all
"$RELEASE_DIR/doom-spaun" parity

echo ""
echo "ALL DONE! DOOM-SPAUN is ready on $([[ "$IS_WSL" -eq 1 ]] && echo 'WSL2' || echo 'Linux') + AMD ROCm."
echo "Next steps:"
echo "  1. Run benchmarks:           ./scripts/run_rocm_bench.sh"
echo "  2. Run 33.8M real-time DOOM: ./scripts/run_rocm_doom.sh --scale realtime --scenario my_way_home --train-vision"
echo "  3. Record 1.07B flex video:  ./scripts/run_rocm_doom.sh --scale flex --scenario my_way_home --frames 2100"
