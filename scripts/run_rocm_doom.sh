#!/usr/bin/env bash
# Runs DOOM-SPAUN on Linux / WSL2 + AMD ROCm: optional offline Visual Cortex CNN training,
# closed-loop ViZDoom gameplay with graceful yield guard & checkpointing, and 4-panel HD MP4.
#
# Note: vision training and spiking simulation run in separate Python processes so PyTorch's
# bundled ROCm runtime never conflicts with `libnef_rocm_kernels.so` in WSL2.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

SCALE="realtime"
SCENARIO="my_way_home"
WAD=""
FRAMES=700
TICKS=29
MAX_MINUTES=60
YIELD_FILE="yield_gpu.flag"
VISION_WEIGHTS=""
OUT_VIDEO=""
TRAIN_VISION=0
RESUME=0
VISIBLE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --scale) SCALE="$2"; shift 2 ;;
        --scenario) SCENARIO="$2"; shift 2 ;;
        --wad) WAD="$2"; shift 2 ;;
        --frames) FRAMES="$2"; shift 2 ;;
        --ticks) TICKS="$2"; shift 2 ;;
        --max-minutes) MAX_MINUTES="$2"; shift 2 ;;
        --yield-file) YIELD_FILE="$2"; shift 2 ;;
        --vision-weights) VISION_WEIGHTS="$2"; shift 2 ;;
        --out-video) OUT_VIDEO="$2"; shift 2 ;;
        --train-vision) TRAIN_VISION=1; shift ;;
        --resume) RESUME=1; shift ;;
        --visible) VISIBLE=1; shift ;;
        *) echo "Unknown flag: $1" >&2; exit 2 ;;
    esac
done

PY="$REPO_ROOT/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
    echo "ERROR: Run ./scripts/setup_linux_rocm.sh first!" >&2
    exit 1
fi

ROCM_ROOT="${ROCM_PATH:-${HIP_PATH:-/opt/rocm}}"
export LD_LIBRARY_PATH="$ROCM_ROOT/lib:${LD_LIBRARY_PATH:-}"
if [[ -f "$REPO_ROOT/target/release/libnef_rocm_kernels.so" ]]; then
    export DOOM_SPAUN_ROCM_LIB="$REPO_ROOT/target/release/libnef_rocm_kernels.so"
fi

mkdir -p outputs checkpoints

[[ -z "$VISION_WEIGHTS" ]] && VISION_WEIGHTS="outputs/vision_${SCALE}.dsweights"
[[ -z "$OUT_VIDEO" ]] && OUT_VIDEO="outputs/doom_spaun_${SCALE}_${SCENARIO}.mp4"
CKPT="checkpoints/doom_spaun_${SCALE}_${SCENARIO}.dscheckpoint"

rm -f "$YIELD_FILE"

if [[ "$TRAIN_VISION" -eq 1 ]]; then
    echo ""
    echo "=== Offline 18-ch Dual-Stream Visual Cortex CNN Training ($SCALE, DSWGT003) ==="
    TRAIN_SCENARIOS="${SCENARIO},my_way_home,deadly_corridor,defend_the_center,freedoom1_e1m1,freedoom2_map01"
    "$PY" -m doom_spaun.vision_train \
        --scale "$SCALE" \
        --scenario "$TRAIN_SCENARIOS" \
        --samples 3000 \
        --epochs 24 \
        --out "$VISION_WEIGHTS"
fi

ARGS=(
    -m doom_spaun.runner
    --scale "$SCALE"
    --backend rocm
    --scenario "$SCENARIO"
    --frames "$FRAMES"
    --ticks "$TICKS"
    --max-minutes "$MAX_MINUTES"
    --yield-on-file "$YIELD_FILE"
    --save-checkpoint "$CKPT"
    --checkpoint-every 100
    --record-video "$OUT_VIDEO"
    --log-jsonl "outputs/telemetry_${SCALE}_${SCENARIO}.jsonl"
)
[[ -n "$WAD" ]] && ARGS+=(--wad "$WAD")
[[ -f "$VISION_WEIGHTS" ]] && ARGS+=(--vision-weights "$VISION_WEIGHTS")
[[ "$RESUME" -eq 1 && -f "$CKPT" ]] && ARGS+=(--resume-checkpoint "$CKPT")
[[ "$VISIBLE" -eq 1 ]] && ARGS+=(--visible)

echo ""
echo "=== Launching DOOM-SPAUN ($SCALE | $SCENARIO | $FRAMES frames) ==="
echo "Graceful pause trigger: run ./scripts/yield_gpu.sh (or touch $YIELD_FILE) to checkpoint & free VRAM cleanly."
"$PY" "${ARGS[@]}"
