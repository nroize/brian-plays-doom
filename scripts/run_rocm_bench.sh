#!/usr/bin/env bash
# AMD ROCm/HIP Benchmark for Linux & WSL2:
#   1. CPU vs GPU 6-kernel + Cholesky solver parity
#   2. ~33.8M realtime scale benchmark
#   3. 1.071B pure-f32 benchmark + NVMe checkpoint speed (pass --skip-flex on <32 GB GPUs)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

FLEX_FRAMES=5
TICKS=29
YIELD_FILE="yield_gpu.flag"
SKIP_FLEX=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --flex-frames) FLEX_FRAMES="$2"; shift 2 ;;
        --ticks) TICKS="$2"; shift 2 ;;
        --yield-file) YIELD_FILE="$2"; shift 2 ;;
        --skip-flex) SKIP_FLEX=1; shift ;;
        *) echo "Unknown flag: $1" >&2; exit 2 ;;
    esac
done

ROCM_ROOT="${ROCM_PATH:-${HIP_PATH:-/opt/rocm}}"
export LD_LIBRARY_PATH="$ROCM_ROOT/lib:${LD_LIBRARY_PATH:-}"
export DOOM_SPAUN_ROCM_LIB="$REPO_ROOT/target/release/libnef_rocm_kernels.so"
BIN="$REPO_ROOT/target/release/doom-spaun"

if [[ ! -x "$BIN" ]]; then
    echo "ERROR: Run ./scripts/setup_linux_rocm.sh first!" >&2
    exit 1
fi

mkdir -p checkpoints

echo ""
echo "=== [1/3] CPU vs AMD GPU Kernel Parity ==="
"$BIN" parity

echo ""
echo "=== [2/3] Real-Time Scale Benchmark (~33.8M LIF neurons, target ~35 FPS) ==="
"$BIN" bench --scale realtime --backend rocm --frames 15 --ticks 28 --yield-on-file "$YIELD_FILE"

if [[ "$SKIP_FLEX" -eq 0 ]]; then
    echo ""
    echo "=== [3/3] 1.071B LIF Neurons on AMD ROCm/HIP (Pure f32, ~23.2 GB VRAM) ==="
    "$BIN" bench --scale flex --backend rocm --frames "$FLEX_FRAMES" --ticks "$TICKS" \
        --yield-on-file "$YIELD_FILE" \
        --checkpoint "checkpoints/bench_flex.dscheckpoint"
fi
