# brian-plays-doom (DOOM-SPAUN)

A **>1-billion-neuron biologically pure spiking cognitive architecture** built on a lean **Rust + AMD ROCm/HIP & Apple Silicon Metal slab runtime** that plays **DOOM** (both ViZDoom scenarios and full multi-room Freedoom `E1M1` / `MAP01` levels) with a live spiking **Hippocampal Spatial Semantic Pointer (SSP) cognitive map**, recurrent **Prefrontal Cortex** symbolic working memory, **3-factor spiking Striatal TD($\lambda$) Actor-Critic** + **Gurney–Prescott–Redgrave Basal Ganglia / Thalamus** action selection, and online **`Voja` + `PES` synaptic plasticity** — with **zero backpropagation in the policy or online RL loop**.

Designed for **AMD ROCm/HIP machines** (Windows & Linux/WSL2, RDNA & CDNA) up to **1.071B neurons**, with a native **Apple Silicon Metal GPU backend** (33–38 FPS at `1.36M` neurons and full `35.1M`-neuron execution on macOS) and a multi-threaded **Rayon CPU backend** for development and exact parity testing on any OS.

---

## Highlights

- **Scale from `123k` to `1.071B` LIF neurons with one config (`ScaleConfig`):**
  - Pure `f32` throughout — fits **1.071 billion spiking LIF neurons** in **~23.3 GB VRAM** (~1.4× cat brain, ~160× Spaun 2.0) without quantization drift.
  - Factored 1-D `EnsembleArray` slabs + $O(D \log D)$ FFT circular convolution (`rocFFT` or built-in pure-HIP radix-2 fallback) avoid dense $D \times D$ DFT matrices at $D = 65{,}536$.
- **Biologically Pure 3-Factor Spiking TD($\lambda$) Actor-Critic (Zero Backprop in RL):**
  - **Spiking Striatal Value Critic (`bg_value_critic`):** 2-D LIF ensembles with `pre_tau = 1.8 s` biological synaptic eligibility traces encode 8 conjunctive cortical state pairs to decode $V(\mathbf{s}_t)$ and compute live **VTA Dopamine TD($\lambda$) prediction error** $\delta_t = r_{\text{bio}} + \gamma V(\mathbf{s}_t) - V(\mathbf{s}_{t-1})$.
  - **Spiking Cortico-Striatal Actor (`bg_action_actor_td`):** 2-D LIF ensembles (`pre_tau = 1.5 s` eligibility traces) gated by per-action striatal eligibility traces learn zero-mean advantage-centered $Q_{\text{TD}}(\mathbf{s}_t, a)$ online across delayed multi-second rewards, feeding the exact Gurney–Prescott–Redgrave Basal Ganglia (`StrD1`/`StrD2`/`STN`/`GPi`/`GPe`) + Thalamus WTA over **10 macro-actions** (`+ INTERACT_USE` with edge-triggered DOOM `USE` pulsing, `+ NAVIGATE_GOAL`).
- **SPAUN Symbolic Subgoals & Multi-Range SSP Spatial Planning:**
  - **Prefrontal Cortex (6 Semantic Pointer goals):** `GOAL_EXPLORE`, `GOAL_SEEK_MEDKIT`, `GOAL_ENGAGE`, `GOAL_RETREAT`, `GOAL_INTERACT`, and `GOAL_UNLOCK_DOOR` superposed in recurrent spiking working memory.
  - **Hippocampus SSP Landmark Binding & Frontier Navigation:** Superposes `WALL`, `DOOR`, `LOCKED_DOOR`, `MEDKIT`, `KEY`, `EXIT`, `ENEMY`, and `VISITED` tags bound via FFT circular convolution (`TAG ⊛ S(x,y)`), performs top-down PFC-gated SSP unbinding (e.g. remember a locked door, find a keycard, unbind `LOCKED_DOOR^-1` to navigate back), and runs 7-direction two-radius (`140u` + `320u`) frontier exploration for 200-sector DOOM maps.
- **Exact Nengo NEF / SPA Math:**
  - Verified against reference Python [Nengo](https://github.com/nengo/nengo) to machine-epsilon tolerances: sub-timestep LIF spike interpolation, ZOH `Lowpass`, `LstsqL2` Cholesky decoder solving, FFT circular convolution, in-place `PES` & `Voja`, and the Gurney–Prescott–Redgrave / Stewart–Choo–Eliasmith Basal Ganglia + Thalamus WTA circuit.
- **Minimal GPU Dependencies & Zero-Sync Inner Loop (AMD ROCm & Apple Metal):**
  - Zero `MIOpen` and zero `rocSOLVER` dependencies — ships with 16×16 4-channel-blocked shared-memory tiled Spiking Conv2D kernels, a streamed GPU-batched Cholesky solver, device-driven sparse decoding, and device-side Basal Ganglia routing so all 28–29 inner `dt = 1 ms` brain ticks per DOOM frame execute with **zero** host-device sync stalls.
  - Native **Apple Silicon Metal** backend (`crates/nef-metal`) batches an entire DOOM frame into one `MTLCommandBuffer` over unified memory (`MTLResourceStorageModeShared`).
- **18-Channel Offline LIF-Calibrated Visual Cortex (`DSWGT003`):**
  - Trains a 6-layer dual-stream (Ventral RGB + Dorsal RGB/motion) CNN in PyTorch (`cuda`/ROCm, `mps`, or `cpu`) across scenarios and full Freedoom WADs (`freedoom1_e1m1`, `freedoom2_map01`) using offline ViZDoom depth, label, and WAD linedef door/switch/exit supervision (`[enemy, medkit/armor, ammo/key, door/switch, exit, wall] × [L, C, R]`), then applies 99.5th-percentile rate matching + analytical LIF-rate readout calibration. Live DOOM evaluation remains **100% pure RGB** (zero depth/label/WAD inputs at runtime).
- **Fast Lossless Pause / Resume Checkpointing & 4-Panel 35 FPS HD Dashboard Video:**
  - `memmap2` checkpoints store only mutable state and support graceful GPU release via `Ctrl+C`, `--max-minutes`, or `--yield-on-file`.
  - Streams 1280×720 35 FPS MP4 dashboards showing the DOOM viewport, live spiking 2-D Hippocampal SSP map, 10-action Basal Ganglia WTA + VTA Dopamine TD($\lambda$) sparkline, and real-time spike/PFC/hardware telemetry.

---

## Brain Architecture & Scale Presets

```mermaid
flowchart LR
    DOOM["DOOM Engine (320x200, 35 Hz, Pure RGB)"] --> VC["Visual Cortex<br/>Dual-Stream Spiking Conv2D (18-ch)"]
    VC --> HIPP["Hippocampus & Entorhinal Cortex<br/>D-dim SSP Map (Walls/Doors/Keys/Exit) + 2-D Voja/PES Place Cells"]
    VC --> PFC["Prefrontal Cortex<br/>D-dim Working Memory & 6 SPAUN Subgoals"]
    HIPP <--> PFC
    PFC --> BG["Basal Ganglia & Striatal TD(lambda)<br/>3-Factor Critic V(s) + Actor Q(s,a) + 10-Action WTA"]
    HIPP --> BG
    BG --> MC["Cerebellum & Motor Cortex<br/>Aim/Strafe/USE + Online PES Adaptation"]
    MC --> DOOM
```

| Preset | Total LIF Neurons | SSP Dim $D$ | Neural VRAM (`f32`) | Est. Total VRAM | Mutable Ckpt | Recommended Hardware |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `tiny` | `123,072` | `64` | `~3 MB` | `0.27 GB` | `~1.5 MB` | Any CPU or Apple Silicon Metal (80+ FPS) |
| `dev` | `1,364,928` | `512` | `~25 MB` | `0.29 GB` | `~16 MB` | Apple Silicon Metal (~35 FPS live) or multi-core CPU |
| `realtime` | `35,117,152` | `4,096` | `0.73 GB` | `1.02 GB` | `0.40 GB` | AMD ROCm/HIP GPU (~35 FPS) or Apple Silicon Metal |
| `flex` | **`1,071,440,640`** | **`65,536`** | **`22.47 GB`** | **`23.27 GB`** | **`11.40 GB`** | High-VRAM AMD ROCm/HIP GPU ($\ge 32\text{ GB}$) |

### Region Breakdown at `flex` (`1,071,440,640` LIF neurons)
| Brain Region | Architecture | Plasticity | LIF Neurons | VRAM (`f32`) |
| :--- | :--- | :--- | ---: | ---: |
| **Visual Cortex (V1–IT)** | Dual-stream weight-shared Spiking Conv2D (`320×200`, 18-ch) | Offline CNN $\to$ rate-matched LIF | `100,352,000` | `0.84 GB` |
| **Hippocampus — SSP Map** | 8× $D=65{,}536$ 1-D `EnsembleArray` + `Product` + FFT | NEF-compiled (PFC-gated unbinding) | `419,430,400` | `8.44 GB` |
| **Hippocampus — Place Cells** | 4-scale periodic 2-D spatial place fields | Live `Voja` + `PES` | `100,000,000` | `3.61 GB` |
| **Prefrontal Cortex (PFC)** | 6× $D=65{,}536$ recurrent WM + 6 SPAUN subgoals | NEF-compiled | `251,658,240` | `5.06 GB` |
| **Basal Ganglia & Striatal TD($\lambda$)** | 10-action `StrD1`/`StrD2`/`STN`/`GPi`/`GPe` + Thalamus + 2-D Critic & Actor | Live 3-factor TD($\lambda$) `PES` (1.5–1.8s traces) | `100,000,000` | `2.25 GB` |
| **Cerebellum & Motor Cortex** | 5-channel continuous motor control + edge-triggered `USE` | Live error `PES` | `100,000,000` | `2.25 GB` |

---

## Quickstart: Native Windows (AMD HIP SDK)

Full native Windows setup details live in [docs/WINDOWS_ROCM_RUNBOOK.md](docs/WINDOWS_ROCM_RUNBOOK.md).

```powershell
git clone https://github.com/nroize/brian-plays-doom.git
cd brian-plays-doom

# 1. One-shot setup: compiles HIP kernels -> nef_rocm_kernels.dll, builds Rust CLI,
#    creates Python 3.12 .venv with ViZDoom + PyO3 extension, and runs GPU parity checks
.\scripts\setup_windows.ps1

# 2. Benchmark CPU vs GPU parity, 35.1M real-time scale, and 1.071B scale
.\scripts\run_rocm_bench.ps1

# 3. Train offline 18-ch Visual Cortex CNN (DSWGT003) & run 35.1M DOOM-SPAUN on Freedoom E1M1
.\scripts\run_rocm_doom.ps1 -Scale realtime -Scenario freedoom1_e1m1 -TrainVision -Frames 1400

# 4. Run 1.071B neurons & record the 4-panel 35 FPS HD dashboard video
.\scripts\run_rocm_doom.ps1 -Scale flex -Scenario freedoom1_e1m1 -Frames 2100 -MaxMinutes 60

# Gracefully checkpoint & free GPU VRAM at any time:
.\scripts\yield_gpu.ps1
```

Pass `-GpuArch <gfxXXXX>` (e.g. `-GpuArch gfx1100`, `gfx1201`, `gfx942`) to `setup_windows.ps1` if you want to override the auto-detected AMD GPU target architecture.

---

## Quickstart: Linux & Windows WSL2 (AMD ROCm)

See [docs/LINUX_WSL_ROCM_RUNBOOK.md](docs/LINUX_WSL_ROCM_RUNBOOK.md) for Linux & WSL2 details.

```bash
git clone https://github.com/nroize/brian-plays-doom.git
cd brian-plays-doom

./scripts/setup_linux_rocm.sh
./scripts/run_rocm_bench.sh
./scripts/run_rocm_doom.sh --scale realtime --scenario freedoom1_e1m1 --train-vision --frames 1400
./scripts/run_rocm_doom.sh --scale flex --scenario freedoom1_e1m1 --frames 2100 --max-minutes 60
./scripts/yield_gpu.sh
```

---

## Quickstart: macOS (Apple Silicon Metal) & CPU Dev

On macOS, `--backend auto` automatically selects the native **Apple Silicon Metal** GPU backend (`nef-metal`), delivering ~35 FPS live at `1.36M` neurons (`dev`) and full `35.1M`-neuron (`realtime`) execution in unified memory.

```bash
# 1. Run Rust tests (includes real Metal GPU parity, TD(lambda) learning & CPU<->Metal checkpoint transfer)
cargo test --workspace --exclude py-bridge
cargo run --release --bin doom-spaun -- info
cargo run --release --bin doom-spaun -- parity --backend metal
cargo run --release --bin doom-spaun -- bench --scale dev --backend metal --profile

# Optional (macOS): also syntax-check all AMD __global__ HIP kernels & CPU-sim parity
./scripts/test_hip_kernels_mac.sh
DOOM_SPAUN_ROCM_LIB=target/hip-cpusim/libnef_rocm_kernels_cpusim.dylib \
  cargo run --release --bin doom-spaun -- parity --backend rocm

# 2. Python environment + PyO3 bridge + ViZDoom
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python maturin numpy scipy pillow matplotlib imageio-ffmpeg torch vizdoom
VIRTUAL_ENV="$PWD/.venv" .venv/bin/maturin develop --release

# 3. Train offline 18-ch spiking Visual Cortex weights (DSWGT003, pure RGB at runtime)
.venv/bin/python -m doom_spaun.vision_train --scale dev \
  --scenario my_way_home,deadly_corridor,defend_the_center,freedoom1_e1m1,freedoom2_map01 \
  --samples 2500 --epochs 24 --out outputs/vision_dev_v3.dsweights

# 4. Run multi-scenario & full-level closed-loop evaluation suite on Metal (or ROCm/CPU)
.venv/bin/python -m doom_spaun.eval_suite --scale dev --backend auto \
  --vision-weights outputs/vision_dev_v3.dsweights \
  --scenarios my_way_home,deadly_corridor,defend_the_center,freedoom1_e1m1,freedoom2_map01 --episodes 3

# 5. Record a 4-panel 1280x720 35 FPS HD dashboard video on Freedoom E1M1
.venv/bin/python -m doom_spaun.runner --scale dev --backend auto --scenario freedoom1_e1m1 \
  --vision-weights outputs/vision_dev_v3.dsweights --frames 600 --ticks 20 \
  --record-video outputs/demo_e1m1.mp4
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
│   ├── brain-model/    # 5-region DOOM-SPAUN v2 architecture + 3-factor TD(lambda) + memmap2 checkpointing
│   ├── doom-cli/       # Standalone Rust CLI (`info`, `parity`, `bench`, `gridworld`)
│   └── py-bridge/      # Coarse 35 Hz PyO3 bridge (`doom_spaun.doom_spaun_rs`)
├── python/doom_spaun/
│   ├── doom_env.py         # ViZDoom wrapper (scenarios, Freedoom E1M1/MAP01, custom WADs) + synthetic 3D arena
│   ├── wad_teacher.py      # Offline DOOM WAD linedef door/switch/exit teacher (strictly for offline CNN training)
│   ├── vision_train.py     # Offline PyTorch (ROCm/MPS/CPU) 18-ch dual-stream CNN trainer & DSWGT003 exporter
│   ├── eval_suite.py       # Multi-scenario & full-level gameplay + Hippocampal SSP map + TD(lambda) benchmark
│   ├── runner.py           # Closed-loop DOOM runner with checkpointing & graceful yield guard
│   ├── render_dashboard.py # 4-panel 1280x720 35 FPS HD MP4 dashboard renderer (10 BG actions + VTA TD)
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
│   └── test_python_pipeline.py # End-to-end PyO3, Nengo parity, WAD teacher, DSWGT003, checkpoint & dashboard tests
└── docs/
    ├── ARCHITECTURE.md
    ├── LINUX_WSL_ROCM_RUNBOOK.md
    └── WINDOWS_ROCM_RUNBOOK.md
```

## License

MIT — see [LICENSE](LICENSE).
