# Linux & Windows WSL2 (Ubuntu 24.04) + AMD ROCm Runbook

Running **DOOM-SPAUN** inside **WSL2 (Ubuntu 24.04)** on Windows — or on native Linux — is the smoothest path for AMD ROCm GPUs:
- **Rock-solid `ViZDoom`** (Linux is ViZDoom's primary tier-1 platform; no Windows build quirks).
- **Zero MSVC / Visual Studio setup** — standard Linux `hipcc`, `rocFFT`, `rustc`, `maturin`, and `ffmpeg`.
- **Near-zero WSL2 virtualization overhead** — all 28–29 inner `dt = 1 ms` spiking ticks run completely device-resident on the GPU via AMD's `ROCDXG` (`/dev/dxg`) stack, crossing the host boundary only once per 35 Hz DOOM frame.
- **No PyTorch/HIP library conflicts** — offline CNN training (`vision_train.py`) and spiking simulation (`runner.py`) execute in separate processes, avoiding WSL2 `libhsa-runtime64.so` collisions.

---

## 1. Prerequisites

### On Windows (WSL2)
1. Install the latest **AMD Adrenalin / PRO Windows driver** with WSL ROCm (`ROCDXG`) support.
2. Update WSL2 and install **Ubuntu 24.04 LTS**:
   ```powershell
   wsl --update
   wsl --install -d Ubuntu-24.04
   ```
3. Inside Ubuntu 24.04, follow AMD's official "ROCm on WSL" guide to install ROCm + `librocdxg` (`/opt/rocm` + `/dev/dxg` passthrough). Verify with:
   ```bash
   ls -l /dev/dxg
   /opt/rocm/bin/hipcc --version
   ```

### Inside Ubuntu 24.04 (Both WSL2 and Native Linux)
Install system packages, Rust, and `uv`:
```bash
sudo apt update && sudo apt install -y build-essential git curl ffmpeg libopenal1 libsdl2-2.0-0
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"
```

> [!IMPORTANT]
> **In WSL2, always clone inside the Linux ext4 filesystem** (e.g. `~/brian-plays-doom`), **not** under `/mnt/c/...`! Checkpointing 11.4 GB of mutable state at 1.07B neurons takes ~2–4s on ext4 NVMe vs 10× slower across the Windows 9P mount.

---

## 2. Clone & One-Shot Setup

```bash
cd ~
git clone https://github.com/nroize/brian-plays-doom.git
cd brian-plays-doom

# Auto-detects GPU architecture (or pass --gpu-arch gfxXXXX explicitly)
./scripts/setup_linux_rocm.sh
```

What `setup_linux_rocm.sh` does:
1. Detects WSL2 (`/dev/dxg`) or native Linux, locates `/opt/rocm`, and detects your AMD GPU architecture (explicit `--offload-arch` is always passed, as required in WSL2).
2. Compiles `crates/nef-rocm/kernels/runtime_api.hip` into `target/release/libnef_rocm_kernels.so` (auto-linking `librocfft.so` if installed, or using the built-in pure-HIP radix-2 FFT fallback).
3. Builds `target/release/doom-spaun`.
4. Creates `.venv` (Python 3.12 via `uv`), installs `vizdoom`, `torch`, `numpy`, `scipy`, `pillow`, `matplotlib`, and compiles the `doom_spaun.doom_spaun_rs` PyO3 wheel.
5. Runs `doom-spaun info` and `doom-spaun parity` to confirm `<1e-4` CPU vs GPU parity across all 6 kernels and the GPU Cholesky solver.

---

## 3. Run Benchmarks & DOOM

```bash
# 1. Benchmark CPU vs GPU parity, 33.8M real-time, and 1.071B flex (add --skip-flex on <32 GB GPUs)
./scripts/run_rocm_bench.sh

# 2. Train offline Visual Cortex CNN & run interactive 33.8M DOOM
./scripts/run_rocm_doom.sh --scale realtime --scenario my_way_home --train-vision --frames 700

# 3. Run 1.071B neurons & record 4-panel 35 FPS HD MP4 dashboard video
./scripts/run_rocm_doom.sh --scale flex --scenario my_way_home --frames 2100 --max-minutes 60
```

To gracefully checkpoint and release GPU VRAM at any time (in <5 seconds):
```bash
./scripts/yield_gpu.sh
```

To resume right where a paused run left off:
```bash
./scripts/run_rocm_doom.sh --scale flex --scenario my_way_home --resume --frames 2100
```

---

## 4. WSL2 Notes & Troubleshooting

| Symptom | Fix |
| :--- | :--- |
| `hipcc` fails to auto-detect target GPU in WSL2 | Pass `--gpu-arch gfxXXXX` (e.g. `--gpu-arch gfx1100`) to `./scripts/setup_linux_rocm.sh`. |
| `rocm-smi` / `rocprof` doesn't work in WSL2 | Expected in WSL2; DOOM-SPAUN reports live VRAM (`hipMemGetInfo`), spike throughput, and step latency directly in its CLI & 4-panel dashboard telemetry without needing `rocm-smi`. |
| Want to copy rendered MP4s out to Windows | `cp outputs/*.mp4 /mnt/c/Users/<YourUser>/Desktop/` (while keeping checkpoints on Linux ext4). |
| `rocFFT` header/link mismatch | Re-run with `./scripts/setup_linux_rocm.sh --no-rocfft` to use the built-in pure-HIP radix-2 FFT. |
