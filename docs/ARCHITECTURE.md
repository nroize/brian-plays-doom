# DOOM-SPAUN Technical Architecture

## 1. Design Principles (3-Tier Optimization Cut-Line)

Vanilla Nengo cannot boot a 1-billion-neuron SPA model because creating 10M `Ensemble` objects instantiates ~80M Python objects (>50–100 GB host RAM), defaults to `f64`, retains build artifacts in `BuiltEnsemble`, and materializes 17.2 GB dense $D \times D$ DFT matrices at $D = 65{,}536$.

DOOM-SPAUN solves this cleanly in ~4,000 LOC of Rust + HIP/Metal without rewriting general Nengo:

1. **Slab-level SoA Representation (`LifSlab`):** An entire `EnsembleArray` of 65,536 1-D ensembles (with `groups_per_logical` parallel sub-populations) is **one** struct (`n_logical_dims`, `groups_per_logical`, `neurons_per_ens <= 128`, `ens_dim ∈ {1, 2}`). Each 1-D SSP / PFC sub-ensemble scales its representational radius as `4.5 / sqrt(D)` (exact Nengo SPA subdimension scaling) so every LIF neuron operates at peak SNR from $D = 64$ up to $D = 65{,}536$.
2. **Streamed GPU-Batched Cholesky Solver (`nef_solver.hip` / `nef_kernels.metal`):** Each sub-ensemble has `n <= 112` (Metal 32 KB threadgroup limit) / `n <= 128` (AMD 64 KB LDS limit) neurons; its packed lower-triangle Gram matrix fits directly in on-chip shared memory so `eval_points`, `activities`, and `G` are never materialized in global VRAM.
3. **Zero-Sync Batched Inner Loop (`begin_frame` / `flush_frame`):** All 28–29 inner `dt = 1 ms` spiking ticks per DOOM frame execute asynchronously with **zero** host-device synchronization — `sparse_decode_auto` reads `*active_count` on-device, Basal Ganglia Gurney–Prescott–Redgrave routing runs on-device (`kernel_bg_prepare_*`), and spike counts & `PES` deltas accumulate on-device until one coarse 35 Hz readout. On Apple Silicon Metal (`nef-metal`), the entire frame executes inside a single `MTLCommandBuffer` + `MTLComputeCommandEncoder`.
4. **Pure `f32` Throughout:** At 1.071B neurons, total VRAM is **~23.3 GB**, fitting cleanly on high-VRAM AMD GPUs while avoiding `f16`/`bf16` sub-timestep spike-interpolation precision drift.
5. **Fused `Encode + LIF` + Wave/SIMD-Ballot 1-bit Bitpacking (`lif_slab.hip` / `nef_kernels.metal`):** Computes `J = bias + dot(scaled_encoders, x)` in registers, runs exact Nengo sub-timestep LIF (`nengo/neurons.py#L667-L700`), packs 32 spikes/word via `__ballot` / `simd_ballot`, compacts `active_ids` with 1 wave-aggregated `atomicAdd` per 32 neurons, and updates `pre_filtered` (continuous-time synaptic eligibility trace!) in the same pass for plastic slabs.
6. **Sparse `Decode` with Bitmask Overflow Fallback:** Reads only the ~5–10% firing columns of `decoders` via `active_ids` (using shared-memory block reduction when `output_vec_len <= 64`, covering BG nuclei=10, Critic=8, Actor TD=40, Motor=5, Place=8), falling back cleanly to bitmask scan if an initial burst exceeds `active_cap`.
7. **FFT Circular Convolution (`circconv.hip` / `nef_kernels.metal`):** $O(D \log D)$ binding & unbinding for $D = 65{,}536$ via `rocFFT` (with automatic pure-HIP / MSL radix-2 Cooley-Tukey fallback), eliminating 17.2 GB dense DFT matrices. Superposes `WALL`, `DOOR`, `LOCKED_DOOR`, `MEDKIT`, `KEY`, `EXIT`, `ENEMY`, and `VISITED` tags with PFC-gated top-down unbinding and 7-direction multi-range (`140u` + `320u`) frontier planning.
8. **Biologically Pure 3-Factor Spiking TD($\lambda$) Actor-Critic (`basal_ganglia.rs`):** Reuses the existing `pre_filtered` buffer as a continuous-time synaptic eligibility trace (`pre_tau = 1.8 s` for `bg_value_critic`, `pre_tau = 1.5 s` for `bg_action_actor_td`) modulated by live VTA Dopamine TD prediction error $\delta_t = r_{\text{bio}} + \gamma V(\mathbf{s}_t) - V(\mathbf{s}_{t-1})$ and per-action striatal eligibility traces — zero backpropagation in the RL loop, zero extra GPU kernels, and scale-invariant learning rate across `tiny` $\to$ `flex` (1.071B).
9. **16×16 4-Channel-Blocked Tiled Spiking Conv2D (`spiking_conv2d.hip` / `nef_kernels.metal`):** Cooperatively caches input patches in shared memory across 4 output channels per block (`4×` less global memory traffic & barriers), then drives `pop_per_channel` population-coded LIF neurons (`100.35M` visual cortex neurons in `0.84 GB` VRAM, zero MIOpen dependency). Offline training (`vision_train.py`) exports `DSWGT003` 18-channel rate-matched conv weights plus an analytical LIF-rate calibrated linear semantic readout head (`[enemy, medkit/armor, ammo/key, door/switch, exit, wall] × [L, C, R]`), while live evaluation remains 100% pure RGB.

## 2. Exact Mathematical Parity with Reference Nengo

| Primitive | Reference File in `nengo` | Implementation |
| :--- | :--- | :--- |
| `LIF.gain_bias` & `LIFRate.step` | `nengo/neurons.py#L575-L622` | `nef-core/src/lif.rs`, `kernels/hip_compat.h` |
| `LIF.step` (sub-timestep `t_spike`) | `nengo/neurons.py#L667-L700` | `nef-core/src/lif.rs`, `kernels/lif_slab.hip` |
| `Lowpass(tau)` ZOH (`a=exp(-dt/tau)`) | `nengo/synapses.py#L229-L385` | `nef-core/src/synapse.rs`, `kernels/lif_slab.hip` |
| `LstsqL2(reg)` + `Cholesky` (`m * sigma^2`) | `nengo/solvers.py#L219-L236`, `least_squares_solvers.py#L64-L95` | `nef-cpu/src/solver.rs`, `kernels/nef_solver.hip` |
| `circconv(a, b, invert_a, invert_b)` | `nengo/networks/circularconvolution.py#L12-L20` | `nef-core/src/ssp.rs`, `kernels/circconv.hip` |
| `SimPES` (`-lr * dt / n * error * pre_f`) | `nengo/builder/learning_rules.py#L91-L101` | `nef-cpu/src/lib.rs`, `kernels/lif_slab.hip` |
| `SimVoja` (`lr * dt * sig * post_f * (s*pre - enc)`) | `nengo/builder/learning_rules.py#L420-L433` | `nef-cpu/src/lib.rs`, `kernels/lif_slab.hip` |
| `BasalGanglia` + `Thalamus` (Gurney 2001) | `nengo/networks/actionselection.py#L18-L350` | `brain-model/src/basal_ganglia.rs` |

## 3. Lossless <5s Pause / Resume Checkpointing

Because `DeterministicRng` (`SplitMix64` + `Xoshiro256++`) is identical across macOS ARM64, Windows x86_64, and HIP GPU device code, static NEF weights regenerate deterministically from `ScaleConfig::seed`. Checkpoints (`DSCKPT01` via `memmap2`) store **only mutable state**:
- LIF `voltage` and `refractory_time` across all slabs and conv layers
- `pre_filtered` traces, plastic `PES` decoders, and plastic `Voja` scaled encoders
- Recurrent decoded cognitive memories (`walls_mem`, `items_mem`, `enemies_mem`, `visited_mem`, `pfc.*_wm`, `bg.syn.*`, `motor.syn.*`, `vc.prev_rgb`)

At 1.071B neurons, total mutable checkpoint size is **11.40 GB** (~2–4 seconds on PCIe Gen4 NVMe).
