# Windows + AMD ROCm / HIP Runbook

This guide gets **DOOM-SPAUN** running on a Windows 10/11 machine with an **AMD ROCm/HIP-capable GPU** (RDNA / CDNA), from interactive **33.8M-neuron** real-time runs (`~1 GB` VRAM) up to the full **1.071B-neuron** pure-`f32` configuration (`~23.2 GB` VRAM).

---

## 1. Prerequisites

1. **AMD Adrenalin / PRO Graphics Driver + AMD HIP SDK for Windows**
   - Install the AMD HIP SDK for Windows so `HIP_PATH` points to `C:\Program Files\AMD\ROCm\<version>\` (or `C:\Program Files\AMD\HIP`) and `%HIP_PATH%\bin` is on `PATH`.
   - Verify in PowerShell: `hipcc --version`
2. **Visual Studio 2022 Build Tools** (Desktop development with C++ — provides MSVC x64 `link.exe`, required by Rust `x86_64-pc-windows-msvc` and `hipcc`).
3. **Rust toolchain (`rustup`, `x86_64-pc-windows-msvc`)**: https://rustup.rs
4. **`uv` (Python environment & package manager)**:
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
5. **FFmpeg** (optional, for 4-panel HD MP4 video encoding; without it, PNG keyframes are saved instead):
   ```powershell
   winget install Gyan.FFmpeg
   ```

> [!NOTE]
> **No MIOpen and no rocSOLVER are required.** DOOM-SPAUN uses custom fused `.hip` Spiking Conv2D kernels and a custom GPU-batched LDS Cholesky solver. If `rocfft.lib` is present in `%HIP_PATH%\lib`, `setup_windows.ps1` links `rocFFT` automatically; otherwise it falls back cleanly to the built-in pure-HIP radix-2 FFT kernel.

---

## 2. Clone & One-Shot Setup

```powershell
git clone https://github.com/nroize/brian-plays-doom.git
cd brian-plays-doom
.\scripts\setup_windows.ps1
```

What `setup_windows.ps1` does:
1. Locates your AMD HIP SDK (`$env:HIP_PATH` or `C:\Program Files\AMD\ROCm\*`), auto-detects your GPU architecture (override anytime with `-GpuArch gfxXXXX`), and imports the Visual Studio x64 MSVC environment.
2. Compiles `crates/nef-rocm/kernels/runtime_api.hip` into `target\release\nef_rocm_kernels.dll`.
3. Builds the standalone Rust CLI (`target\release\doom-spaun.exe`).
4. Creates `.venv` (Python 3.12 via `uv`), installs `vizdoom`, `numpy`, `scipy`, `pillow`, `matplotlib`, `torch`, and `maturin`, and builds the `doom_spaun.doom_spaun_rs` PyO3 extension.
5. Runs `doom-spaun.exe info` and `doom-spaun.exe parity` on your AMD GPU to confirm `<1e-4` CPU vs GPU parity across all 6 kernels and the GPU Cholesky solver.

### Optional: Native Windows ROCm PyTorch
Offline Visual Cortex CNN training (`vision_train.py`) is compact enough to train in under a minute on CPU, or you can pass `-InstallPyTorchRocm` to `setup_windows.ps1` to install AMD's Windows ROCm PyTorch wheel into `.venv`.

---

## 3. Benchmark Throughput, VRAM & Checkpointing

```powershell
.\scripts\run_rocm_bench.ps1
```

This runs:
1. CPU vs GPU 6-kernel + Cholesky solver numerical parity (`doom-spaun.exe parity`)
2. `realtime` (~33.8M neurons, `<1.5 GB` VRAM)
3. `flex` (**1.071B neurons**, `~23.2 GB` pure-`f32` VRAM — pass `-SkipFlex` if your GPU has `<32 GB` VRAM)

---

## 4. Train Vision & Play DOOM

```powershell
# My Way Home (maze exploration — highlights the live spiking Hippocampal SSP cognitive map)
.\scripts\run_rocm_doom.ps1 -Scale realtime -Scenario my_way_home -TrainVision -Frames 700

# Deadly Corridor (combat + aiming + online PES RL adaptation)
.\scripts\run_rocm_doom.ps1 -Scale realtime -Scenario deadly_corridor -Frames 700
```

Pass `-Visible` to watch the live DOOM window, or `-Wad C:\path\to\DOOM1.WAD` to run on classic **E1M1**.

---

## 5. Run the 1.071B-Neuron Scale & Record 4-Panel Video

```powershell
.\scripts\run_rocm_doom.ps1 `
    -Scale flex `
    -Scenario my_way_home `
    -Frames 2100 `
    -MaxMinutes 60 `
    -OutVideo outputs\doom_spaun_1B.mp4
```

To pause and free GPU VRAM cleanly at any time (in <5 seconds on PCIe Gen4 NVMe):
```powershell
.\scripts\yield_gpu.ps1
```

To resume right where a paused run left off (100% lossless Hippocampal map, PFC working memory, LIF voltages, and live `PES`/`Voja` weights):
```powershell
.\scripts\run_rocm_doom.ps1 -Scale flex -Scenario my_way_home -Resume -Frames 2100
```

---

## 6. Troubleshooting

| Symptom | Fix |
| :--- | :--- |
| `hipcc` fails with `cannot find link.exe` or MSVC errors | Run from **x64 Native Tools Command Prompt for VS 2022** or let `setup_windows.ps1` import `vcvars64.bat`. |
| `STATUS_DLL_NOT_FOUND` loading `nef_rocm_kernels.dll` | Ensure `%HIP_PATH%\bin` is in `PATH` (`amdhip64*.dll`, `rocfft.dll`). |
| `hipcc` fails on `rocfft.h` | Pass `-NoRocFft` to `setup_windows.ps1` to use the built-in pure-HIP radix-2 FFT. |
| Wrong GPU architecture target | Pass `-GpuArch gfxXXXX` (e.g., `gfx1100`, `gfx1101`, `gfx1201`, `gfx1030`) to `setup_windows.ps1`. |
| `vizdoom` wheel missing | Ensure `.venv` uses Python 3.12 (`uv venv --python 3.12 .venv`). |
