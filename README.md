# brian-plays-doom (DOOM-SPAUN)

A **>1-billion-neuron spiking cognitive architecture** built on a lean **Rust + AMD ROCm/HIP & Apple Silicon Metal slab runtime** that plays **DOOM** with a live spiking **Hippocampal Spatial Semantic Pointer (SSP) cognitive map**, recurrent **Prefrontal Cortex** working memory, biological **Basal Ganglia / Thalamus** action selection, and online **`Voja` + `PES` synaptic plasticity**.

Designed for **AMD ROCm/HIP machines** (Windows & Linux/WSL2, RDNA & CDNA) up to **1.071B neurons**, with a native **Apple Silicon Metal GPU backend** (35+ FPS at `1.33M` neurons and full `33.8M`-neuron execution on macOS) and a multi-threaded **Rayon CPU backend** for development and exact parity testing on any OS.

---

## Highlights

- **Scale from `119k` to `1.071B` LIF neurons with one config (`ScaleConfig`):**
  - Pure `f32` throughout — fits **1.071 billion spiking LIF neurons** in **~23.2 GB VRAM** (~1.4× cat brain, ~160× Spaun 2.0) without quantization drift.
  - Factored 1-D `EnsembleArray` slabs + $O(D \log D)$ FFT circular convolution (`rocFFT` or built-in pure-HIP radix-2 fallback) avoid dense $D \times D$ DFT matrices at $D = 65{,}536$.
- **Exact Nengo NEF / SPA Math:**
  - Verified against reference Python [Nengo](https://github.com/nengo/nengo) to machine-epsilon tolerances: sub-timestep LIF spike interpolation, ZOH `Lowpass`, `LstsqL2` Cholesky decoder solving, FFT circular convolution, in-place `PES` & `Voja`, and the Gurney–Prescott–Redgrave / Stewart–Choo–Eliasmith Basal Ganglia + Thalamus WTA circuit.
- **Minimal GPU Dependencies & Zero-Sync Inner Loop (AMD ROCm & Apple Metal):**
  - Zero `MIOpen` and zero `rocSOLVER` dependencies — ships with 16×16 4-channel-blocked shared-memory tiled Spiking Conv2D kernels, a streamed GPU-batched Cholesky solver, device-driven sparse decoding, and device-side Basal Ganglia routing so all 28–29 inner `dt = 1 ms` brain ticks per DOOM frame execute with **zero** host-device sync stalls.
  - Native **Apple Silicon Metal** backend (`crates/nef-metal`) batches an entire DOOM frame into one `MTLCommandBuffer` over unified memory (`MTLResourceStorageModeShared`).
- **Offline LIF-Calibrated Visual Cortex Training (`DSWGT002`):**
  - Trains a 6-layer dual-stream (Ventral RGB + Dorsal RGB/motion) CNN in PyTorch (`cuda`/ROCm, `mps`, or `cpu`) using offline ViZDoom depth & label supervision across multiple scenarios, then applies 99.5th-percentile rate matching and analytical LIF-rate readout calibration while keeping live DOOM evaluation **100% pure RGB**.
- **Fast Lossless Pause / Resume Checkpointing:**
  - Static NEF weights regenerate deterministically from seed; `memmap2` checkpoints store only mutable state (voltages, refractory timers, recurrent cognitive maps, and live `PES`/`Voja` plastic weights) and support graceful GPU release via `Ctrl+C`, `--max-minutes`, or `--yield-on-file`.
- **Live 4-Panel 35 FPS HD Dashboard Video:**
  - Renders DOOM viewport, live spiking 2-D Hippocampal SSP cognitive map (walls, medkits, enemies, visited trail), Basal Ganglia action utilities + `PES` plasticity sparkline, and real-time spike/hardware telemetry.

---

## Brain Architecture & Scale Presets

```mermaid
flowchart LR
    DOOM["DOOM Engine (320x200, 35 Hz)"] --> VC["Visual Cortex<br/>Dual-Stream Spiking Conv2D"]
    VC --> HIPP["Hippocampus & Entorhinal Cortex<br/>D-dim SSP Map + 2-D Voja/PES Place Cells"]
    VC --> PFC["Prefrontal Cortex<br/>D-dim Working Memory & Goal Binding"]
    HIPP <--> PFC
    PFC --> BG["Basal Ganglia & Thalamus<br/>StrD1/D2/STN/GPi/GPe + WTA + PES RL"]
    HIPP --> BG
    BG --> MC["Cerebellum & Motor Cortex<br/>Aim/Strafe + Online PES Adaptation"]
    MC --> DOOM
```

| Preset | Total LIF Neurons | SSP Dim $D$ | Neural VRAM (`f32`) | Est. Total VRAM | Mutable Ckpt | Recommended Hardware |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `tiny` | `119,488` | `64` | `~3 MB` | `0.27 GB` | `~1.4 MB` | Any CPU or Apple Silicon Metal (80+ FPS) |
| `dev` | `1,329,728` | `512` | `~24 MB` | `0.29 GB` | `~15 MB` | Apple Silicon Metal (~35 FPS live) or multi-core CPU |
| `realtime` | `33,837,152` | `4,096` | `0.70 GB` | `0.99 GB` | `0.39 GB` | AMD ROCm/HIP GPU (~35 FPS) or Apple Silicon Metal |
| `flex` | **`1,071,440,640`** | **`65,536`** | **`22.39 GB`** | **`23.19 GB`** | **`11.40 GB`** | High-VRAM AMD ROCm/HIP GPU ($\ge 32\text{ GB}$) |

### Region Breakdown at `flex` (`1,071,440,640` LIF neurons)
| Brain Region | Architecture | Plasticity | LIF Neurons | VRAM (`f32`) |
| :--- | :--- | :--- | ---: | ---: |
| **Visual Cortex (V1–IT)** | Dual-stream weight-shared Spiking Conv2D (`320×200`) | Offline CNN $\to$ rate-matched LIF | `100,352,000` | `0.84 GB` |
| **Hippocampus — SSP Map** | 8× $D=65{,}536$ 1-D `EnsembleArray` + `Product` + FFT | NEF-compiled | `419,430,400` | `8.44 GB` |
| **Hippocampus — Place Cells** | 4-scale 2-D spatial place fields | Live `Voja` + `PES` | `100,000,000` | `3.61 GB` |
| **Prefrontal Cortex (PFC)** | 6× $D=65{,}536$ recurrent WM + rule binding | NEF-compiled | `251,658,240` | `5.06 GB` |
| **Basal Ganglia & Thalamus** | 8-action `StrD1`/`StrD2`/`STN`/`GPi`/`GPe` + Thalamus WTA | Live reward `PES` | `100,000,000` | `2.17 GB` |
| **Cerebellum & Motor Cortex** | 5-channel continuous motor control & error compensation | Live error `PES` | `100,000,000` | `2.25 GB` |

---

## Quickstart: Linux & Windows WSL2 (Recommended for AMD ROCm)

Running inside **WSL2 (Ubuntu 24.04)** or **native Linux** gives tier-1 `ViZDoom` support, zero Visual Studio/MSVC setup, and full AMD ROCm (`hipcc` + `rocFFT` via `ROCDXG`). See [docs/LINUX_WSL_ROCM_RUNBOOK.md](docs/LINUX_WSL_ROCM_RUNBOOK.md).

```bash
# In WSL2, clone inside the Linux filesystem (~/brian-plays-doom, not /mnt/c)
git clone https://github.com/nroize/brian-plays-doom.git
cd brian-plays-doom

# 1. One-shot setup: compiles HIP kernels -> libnef_rocm_kernels.so, builds Rust CLI,
#    creates Python 3.12 .venv with ViZDoom + PyO3 extension, and runs GPU parity checks
./scripts/setup_linux_rocm.sh

# 2. Benchmark CPU vs GPU parity, 33.8M real-time scale, and 1.071B scale
./scripts/run_rocm_bench.sh

# 3. Train offline Visual Cortex CNN & run interactive 33.8M DOOM-SPAUN
./scripts/run_rocm_doom.sh --scale realtime --scenario my_way_home --train-vision --frames 700

# 4. Run 1.071B neurons & record the 4-panel 35 FPS HD dashboard video
./scripts/run_rocm_doom.sh --scale flex --scenario my_way_home --frames 2100 --max-minutes 60

# Gracefully checkpoint & free GPU VRAM at any time:
./scripts/yield_gpu.sh
```

Pass `--gpu-arch <gfxXXXX>` (e.g. `--gpu-arch gfx1100`, `gfx1201`, `gfx942`) to override the auto-detected AMD GPU target.

---

## Quickstart: Native Windows (AMD HIP SDK)

Full native Windows setup details live in [docs/WINDOWS_ROCM_RUNBOOK.md](docs/WINDOWS_ROCM_RUNBOOK.md).

```powershell
git clone https://github.com/nroize/brian-plays-doom.git
cd brian-plays-doom

# 1. One-shot setup: compiles HIP kernels -> nef_rocm_kernels.dll, builds Rust CLI,
#    creates Python 3.12 .venv with ViZDoom + PyO3 extension, and runs GPU parity checks
.\scripts\setup_windows.ps1

# 2. Benchmark CPU vs GPU parity, 33.8M real-time scale, and 1.071B scale
.\scripts\run_rocm_bench.ps1

# 3. Train offline Visual Cortex CNN & run interactive 33.8M DOOM-SPAUN
.\scripts\run_rocm_doom.ps1 -Scale realtime -Scenario my_way_home -TrainVision -Frames 700

# 4. Run 1.071B neurons & record the 4-panel 35 FPS HD dashboard video
.\scripts\run_rocm_doom.ps1 -Scale flex -Scenario my_way_home -Frames 2100 -MaxMinutes 60

# Gracefully checkpoint & free GPU VRAM at any time:
.\scripts\yield_gpu.ps1
```

Pass `-GpuArch <gfxXXXX>` (e.g. `-GpuArch gfx1100`, `gfx1201`, `gfx942`) to `setup_windows.ps1` if you want to override the auto-detected AMD GPU target architecture.

---

## Quickstart: macOS (Apple Silicon Metal) & CPU Dev

On macOS, `--backend auto` automatically selects the native **Apple Silicon Metal** GPU backend (`nef-metal`), delivering ~35 FPS live at `1.33M` neurons (`dev`) and full `33.8M`-neuron (`realtime`) execution in unified memory.

```bash
# 1. Run Rust tests (includes real Metal GPU parity + CPU<->Metal checkpoint transfer)
cargo test
cargo run --release --bin doom-spaun -- info
cargo run --release --bin doom-spaun -- parity --backend metal
cargo run --release --bin doom-spaun -- bench --scale dev --backend metal --profile

# Optional (macOS): also syntax-check all AMD __global__ HIP kernels & CPU-sim parity
./scripts/test_hip_kernels_mac.sh
DOOM_SPAUN_ROCM_LIB=target/hip-cpusim/libnef_rocm_kernels_cpusim.dylib \
  cargo run --release --bin doom-spaun -- parity --backend rocm

# 2. Python environment + PyO3 bridge + ViZDoom
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python maturin numpy scipy pillow matplotlib torch vizdoom
VIRTUAL_ENV="$PWD/.venv" .venv/bin/maturin develop --release

# 3. Train offline multi-scenario spiking Visual Cortex weights (DSWGT002, pure RGB at runtime)
.venv/bin/python -m doom_spaun.vision_train --scale dev \
  --scenario my_way_home,deadly_corridor,defend_the_center,health_gathering \
  --samples 2800 --epochs 32 --out outputs/vision_dev.dsweights

# 4. Run multi-scenario closed-loop evaluation suite on Metal (or ROCm/CPU)
.venv/bin/python -m doom_spaun.eval_suite --scale dev --backend auto \
  --vision-weights outputs/vision_dev.dsweights \
  --scenarios my_way_home,deadly_corridor,defend_the_center --episodes 5

# 5. Record a 4-panel 1280x720 35 FPS HD dashboard video
.venv/bin/python -m doom_spaun.runner --scale dev --backend auto --scenario defend_the_center \
  --vision-weights outputs/vision_dev.dsweights --frames 300 --ticks 20 \
  --record-video outputs/demo.mp4
```

To run the automated numerical parity suite against upstream Python `nengo`:
```bash
uv pip install --python .venv/bin/python nengo
.venv/bin/python -m doom_spaun.nengo_parity
```

---

## Repository Layout

```text
brian-plays-doom/
├── crates/
│   ├── nef-core/       # Slab specs, LIF/Lowpass math, SSP algebra, deterministic RNG, ComputeBackend trait
│   ├── nef-cpu/        # Multi-threaded Rayon CPU backend + exact Nengo LstsqL2 Cholesky solver
│   ├── nef-metal/      # Native Apple Silicon Metal GPU backend (shaders/nef_kernels.metal + Obj-C++ bridge)
│   ├── nef-rocm/       # 6 HIP kernels + GPU LDS Cholesky solver (kernels/*.hip) + dynamic FFI loader
│   ├── brain-model/    # 5-region DOOM-SPAUN architecture + memmap2 checkpointing + YieldGuard
│   ├── doom-cli/       # Standalone Rust CLI (`info`, `parity`, `bench`, `gridworld`)
│   └── py-bridge/      # Coarse 35 Hz PyO3 bridge (`doom_spaun.doom_spaun_rs`)
├── python/doom_spaun/
│   ├── doom_env.py         # ViZDoom wrapper (scenarios & custom WADs) + synthetic 3D raycaster arena
│   ├── vision_train.py     # Offline PyTorch (ROCm/MPS/CPU) dual-stream CNN trainer & DSWGT002 exporter
│   ├── eval_suite.py       # Multi-scenario closed-loop gameplay + Hippocampal SSP map accuracy benchmark
│   ├── runner.py           # Closed-loop DOOM runner with checkpointing & graceful yield guard
│   ├── render_dashboard.py # 4-panel 1280x720 35 FPS HD MP4 dashboard renderer
│   └── nengo_parity.py     # Automated numerical parity verification against Python `nengo`
├── scripts/
│   ├── setup_linux_rocm.sh     # One-shot Linux / WSL2 + AMD ROCm build & Python setup
│   ├── run_rocm_bench.sh       # Linux / WSL2 GPU parity + realtime + 1.07B benchmark
│   ├── run_rocm_doom.sh        # Linux / WSL2 offline CNN + ViZDoom + 4-panel MP4
│   ├── yield_gpu.sh            # Linux / WSL2 graceful GPU yield (<5s checkpoint & exit)
│   ├── setup_windows.ps1       # One-shot native Windows + AMD HIP SDK build & Python setup
│   ├── run_rocm_bench.ps1      # Native Windows GPU parity + realtime + 1.07B benchmark
│   ├── run_rocm_doom.ps1       # Native Windows offline CNN + ViZDoom + 4-panel MP4
│   ├── yield_gpu.ps1           # Native Windows graceful GPU yield (<5s checkpoint & exit)
│   └── test_hip_kernels_mac.sh # Host clang++ GPU-kernel syntax verifier & CPU-sim parity build
├── tests/
│   └── test_python_pipeline.py # End-to-end PyO3, Nengo parity, checkpoint, and dashboard tests
└── docs/
    ├── ARCHITECTURE.md
    ├── LINUX_WSL_ROCM_RUNBOOK.md
    └── WINDOWS_ROCM_RUNBOOK.md
```

## License

MIT — see [LICENSE](LICENSE).
