#!/usr/bin/env bash
# Graceful GPU yield helper for shared Linux / WSL2 AMD workstations.
# Triggers a clean checkpoint save and VRAM release on any active DOOM-SPAUN run.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
YIELD_FILE="${1:-yield_gpu.flag}"
TIMEOUT_SECS="${2:-30}"
SENTINEL="$REPO_ROOT/$YIELD_FILE"

echo "Creating GPU yield sentinel: $SENTINEL"
touch "$SENTINEL"
echo "Waiting for DOOM-SPAUN to finish current DOOM tic, save checkpoint, and release GPU VRAM..."

elapsed=0
while (( elapsed < TIMEOUT_SECS * 2 )); do
    if ! pgrep -f "doom-spaun|doom_spaun\.runner" >/dev/null 2>&1; then
        echo "GPU is now FREE! (yield completed in ~$((elapsed / 2))s)"
        rm -f "$SENTINEL"
        exit 0
    fi
    sleep 0.5
    elapsed=$((elapsed + 1))
done

echo "WARNING: Timed out waiting after ${TIMEOUT_SECS}s; sentinel left at $SENTINEL." >&2
exit 1
