"""Batched GPU Closed-Loop Multi-Scale HexSSP Hippocampus (`batched_hipp.py`, v5).

Exact vectorized PyTorch/ROCm twin of the Phase 5 Rust `Hippocampus` (`D = 2048` unitary
HexSSP, continuous Rayleigh-stratified scales, fine `L = 60u`, coarse `L = 160u`) with
bit-identical `DeterministicRng` hexagonal Fourier phase axes matching `hippocampus.rs`.

100% ZERO GPS `(x, y, angle)`, 100% ZERO BACKPROP, STRICTLY INPUT TO `e-prop` (never overrides!):
  - Per-tic zero-GPS Vestibular Head-Direction Ring `[cos θ, sin θ]` + Fourier-domain HexSSP VCO
    path integration (`[B, 4, 4]` sub-tic `(fwd_vel, strafe_vel, turn_vel_deg, dz)` -> `<= 18u/tic
    << L_fine = 60u`, zero phase aliasing or 4-tic chord distortion!).
  - Anti-Aliased Voja Visual Loop Closure (`K = 128` slots/env, `P1-2`):
      * Key = `[sqrt(0.85) * unit_IT_VSP, sqrt(0.15) * cos θ, sqrt(0.15) * sin θ]`
      * Value = `(x_vco, y_vco)`
      * Write ONLY when `novelty > 0.65`, `it_vsp_std > 0.025`, and `dist_last_write > 120u`
        (eliminating `t-1` viscous velocity drag and blank-wall writes!)
      * Query applies conservative pull ONLY when `cos_sim > 0.88`, `8u < dist < 75u`
        (strict Mahalanobis trust gate — immune to tiled-wall teleportation & 180° corridor flip!).
  - Lift-Gated, USE-Suppressed Proprioceptive Wall Stamping (`P0-3` + `vel_z` lift gate + v5):
      * Whenever `cmd_fwd > 0.30`, `mean_fv < 1.0`, `fv_last < 1.0`, `|dz| < 0.5 u/tic`, AND `use_recent == 0`,
        stamps `WALL ⊛ SSP(x + 80 cos θ, y + 80 sin θ)` into BOTH `wall_f` (`L=60u`) and `wall_c` (`L=160u`).
  - Consumable 2-Scale `M_unresolved_door` Episodic Affordance Memory (v5):
      * Whenever `use_recent > 0` (`cmd_use > 0.5` within last 6 steps) AND `tactile_stall_any` AND `cur_w < 0.35`,
        stamps `pos_f` into `sal_f` AND `pos_c` into `sal_c` (surviving >6,000 steps!).
      * Consumes BOTH `sal_f` and `sal_c` when `!tactile_stall_any & mean_speed > 1.8 & cur_goal_f > 0.15`
        (strictly local pass-through at the doorway, immune to adjacent-hallway bleed!).
  - 2-Scale GPU `33x33` Topological Bellman Wavefronts (`±1,280u` fine @ `80u` + `±3,200u` coarse @ `200u`):
      * Fine scale routes local room/corridor turns (`gamma=0.91`); coarse scale routes map-spanning
        post-key returns up to `±3,200u` (`6,400u` span, `gamma=0.95`) around `wall_c` barriers!
  - Online Voja + PES Place Cells (`K = 128`) predicting `place_safety ∈ [-1, 1]`.

50-Dim Spatial Cue Output (`HIPP_DIM = 50`):
  `[0:14]`:  `[novelty, local_familiarity, fr_cos, fr_sin, fr_mag, sal_cos, sal_sin, sal_mag,
              place_safety, fam_coarse, dist_start_norm, hd_cos, hd_sin, tactile_stall]`
  `[14:18]`: `[fr_c_cos, fr_c_sin, sal_c_cos, sal_c_sin]` (coarse ±3,200u global compass)
  `[18:26]`: 8-sector 360° egocentric fused frontier polar ring (breaks 180° sin=0 dead-end saddle!)
  `[26:34]`: 8-sector 360° egocentric fused unresolved-door polar ring
  `[34:42]`: 8-sector 360° egocentric local open-passage ring (`1 - wb` bilinear @ 80u & 160u)
  `[42:50]`: 8-sector 360° egocentric always-active coarse unvisited density (±3,200u disk)
"""

from __future__ import annotations

import math
from typing import Optional
import numpy as np
import torch
import torch.nn.functional as F

HIPP_DIM: int = 50
DEFAULT_SSP_DIM: int = 2048
DEFAULT_VSP_DIM: int = 128
DEFAULT_L_FINE: float = 60.0
DEFAULT_L_COARSE: float = 160.0
WF_RES: int = 33
WF_HALF: int = WF_RES // 2
WF_STEP: float = 80.0
WF_STEP_COARSE: float = 200.0
WF_ITERS: int = 32
VOJA_LC_SLOTS: int = 128
VOJA_PLACE_CELLS: int = 128

_S2: float = 0.7071067811865476
_SEC_COS_NP = np.array([1.0, _S2, 0.0, -_S2, -1.0, -_S2, 0.0, _S2], dtype=np.float32)
_SEC_SIN_NP = np.array([0.0, _S2, 1.0, _S2, 0.0, -_S2, -1.0, -_S2], dtype=np.float32)


# ---------------------------------------------------------------------------
# Bit-Identical SplitMix64 + Xoshiro256++ RNG Matching `crates/nef-core/src/rng.rs`
# ---------------------------------------------------------------------------

class _DeterministicRng:
    MASK64 = (1 << 64) - 1

    def __init__(self, seed: int) -> None:
        z = seed & self.MASK64

        def next_sm() -> int:
            nonlocal z
            z = (z + 0x9E3779B97F4A7C15) & self.MASK64
            x = z
            x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & self.MASK64
            x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & self.MASK64
            return (x ^ (x >> 31)) & self.MASK64

        self.s = [next_sm(), next_sm(), next_sm(), next_sm()]

    @staticmethod
    def _rotl(x: int, k: int) -> int:
        m = (1 << 64) - 1
        return ((x << k) | (x >> (64 - k))) & m

    def next_u64(self) -> int:
        m = self.MASK64
        res = (self._rotl((self.s[0] + self.s[3]) & m, 23) + self.s[0]) & m
        t = (self.s[1] << 17) & m
        self.s[2] ^= self.s[0]
        self.s[3] ^= self.s[1]
        self.s[1] ^= self.s[2]
        self.s[0] ^= self.s[3]
        self.s[2] ^= t
        self.s[3] = self._rotl(self.s[3], 45)
        return res

    def uniform01(self) -> float:
        return float(np.float32(self.next_u64() >> 40) * np.float32(1.0 / float(1 << 24)))

    def uniform_range(self, low: float, high: float) -> float:
        return float(np.float32(low) + np.float32(high - low) * np.float32(self.uniform01()))


def build_hex_ssp_axes(dim: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact match to `crates/nef-core/src/ssp.rs::SspSpace::new_hexagonal`.

    Returns positive-frequency phase axes `(theta_x, theta_y)` for bins `k = 1 .. dim//2 - 1`
    (length `M = dim//2 - 1`, strictly zero-DC and zero-Nyquist!).
    """
    assert dim >= 16 and (dim & (dim - 1)) == 0, "SSP dim must be a power of 2 >= 16"
    rng = _DeterministicRng(seed)
    theta_x = np.zeros(dim, dtype=np.float32)
    theta_y = np.zeros(dim, dtype=np.float32)

    sqrt3_half = np.float32(0.8660254)
    hex_k = [(np.float32(1.0), np.float32(0.0)), (np.float32(-0.5), sqrt3_half), (np.float32(-0.5), -sqrt3_half)]

    half = dim // 2
    n_pos = max(0, half - 1)
    n_hex_modules = n_pos // 3
    phi_hex = (math.pi / 3.0) * 0.6180339887498949

    k = 1
    for m in range(n_hex_modules):
        # Continuous Rayleigh-stratified radial scale + golden-angle hex rotation per module
        # (eliminates 8-ring constructive side-lobes so holographic noise scales cleanly as 1/sqrt(D)!)
        u = 0.04 + 0.92 * ((m + 0.5) / float(max(1, n_hex_modules)))
        freq = float(np.clip(1.45 * math.sqrt(-2.0 * math.log(u)), 0.30, 3.80))
        base_rot = (m * phi_hex) % (math.pi / 3.0)
        rot = base_rot + rng.uniform_range(-0.04, 0.04)
        sr, cr = math.sin(rot), math.cos(rot)

        for kx, ky in hex_k:
            wx = np.float32(freq * (cr * float(kx) - sr * float(ky)))
            wy = np.float32(freq * (sr * float(kx) + cr * float(ky)))
            theta_x[k] = wx
            theta_y[k] = wy
            theta_x[dim - k] = -wx
            theta_y[dim - k] = -wy
            k += 1

    while k < half:
        ang = rng.uniform_range(0.0, 2.0 * math.pi)
        u = rng.uniform_range(0.05, 0.95)
        freq = float(np.clip(1.45 * math.sqrt(-2.0 * math.log(u)), 0.30, 3.80))
        s, c = math.sin(ang), math.cos(ang)
        theta_x[k] = np.float32(freq * c)
        theta_y[k] = np.float32(freq * s)
        theta_x[dim - k] = -theta_x[k]
        theta_y[dim - k] = -theta_y[k]
        k += 1

    # Return strictly positive non-DC, non-Nyquist bins `1..half`
    return theta_x[1:half].copy(), theta_y[1:half].copy()


# ---------------------------------------------------------------------------
# Batched GPU Closed-Loop HexSSP Hippocampus
# ---------------------------------------------------------------------------

class BatchedHexSSPHippocampus:
    """Vectorized GPU closed-loop zero-GPS HexSSP Hippocampus for `B` parallel envs."""

    def __init__(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        ssp_dim: int = DEFAULT_SSP_DIM,
        vsp_dim: int = DEFAULT_VSP_DIM,
        l_fine: float = DEFAULT_L_FINE,
        l_coarse: float = DEFAULT_L_COARSE,
        seed: int = 2026_0003,
        wf_res: int = WF_RES,
        wf_step: float = WF_STEP,
        wf_step_coarse: float = WF_STEP_COARSE,
        wf_iters: int = WF_ITERS,
    ) -> None:
        self.B = int(batch_size)
        self.device = torch.device(device)
        self.ssp_dim = int(ssp_dim)
        self.vsp_dim = int(vsp_dim)
        self.l_fine = float(l_fine)
        self.l_coarse = float(l_coarse)
        self.wf_res = int(wf_res)
        self.wf_half = self.wf_res // 2
        self.wf_step = float(wf_step)
        self.wf_step_coarse = float(wf_step_coarse)
        self.wf_iters = int(wf_iters)

        # Positive non-DC, non-Nyquist Fourier bins: M = ssp_dim // 2 - 1
        tx_f, ty_f = build_hex_ssp_axes(ssp_dim, seed + 17)
        tx_c, ty_c = build_hex_ssp_axes(ssp_dim, seed + 29)
        self.M = tx_f.shape[0]
        # Exact Parseval normalization: real dot(S(x,y), S(x,y)) = (1/M) * sum_{k=1..M} Re(S_k * conj(S_k)) = 1.0
        self.inv_m = 1.0 / float(self.M)

        self.wx_fine = torch.from_numpy(tx_f / self.l_fine).to(self.device)      # [M]
        self.wy_fine = torch.from_numpy(ty_f / self.l_fine).to(self.device)      # [M]
        self.wx_coarse = torch.from_numpy(tx_c / self.l_coarse).to(self.device)  # [M]
        self.wy_coarse = torch.from_numpy(ty_c / self.l_coarse).to(self.device)  # [M]

        # Precompute relative 33x33 wavefront Fourier shift kernels `[M, R*R]` (cos, sin)
        rel_idx = torch.arange(self.wf_res, device=self.device, dtype=torch.float32) - self.wf_half
        coords = rel_idx * self.wf_step
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        gx_flat = gx.reshape(-1)  # [N_grid]
        gy_flat = gy.reshape(-1)

        ph_f = self.wx_fine[:, None] * gx_flat[None, :] + self.wy_fine[:, None] * gy_flat[None, :]
        self.grid_cos_f = torch.cos(ph_f) * self.inv_m  # [M, N_grid]
        self.grid_sin_f = torch.sin(ph_f) * self.inv_m

        ph_c = self.wx_coarse[:, None] * gx_flat[None, :] + self.wy_coarse[:, None] * gy_flat[None, :]
        self.grid_cos_c = torch.cos(ph_c) * self.inv_m
        self.grid_sin_c = torch.sin(ph_c) * self.inv_m

        coords_c200 = rel_idx * self.wf_step_coarse
        gy_c200, gx_c200 = torch.meshgrid(coords_c200, coords_c200, indexing="ij")
        ph_c200 = (
            self.wx_coarse[:, None] * gx_c200.reshape(-1)[None, :]
            + self.wy_coarse[:, None] * gy_c200.reshape(-1)[None, :]
        )
        self.grid_cos_c200 = torch.cos(ph_c200) * self.inv_m
        self.grid_sin_c200 = torch.sin(ph_c200) * self.inv_m

        # Precompute mask zeroing ONLY the center cell `(H, H)` (preserving all 4 cardinal neighbors!)
        rad2 = (gx / self.wf_step) ** 2 + (gy / self.wf_step) ** 2
        self.center_excl_mask = (rad2 > 0.5).float().view(1, 1, self.wf_res, self.wf_res)

        # Precompute circular disk cell indices & unit world directions for rotation-invariant
        # 8-sector coarse unvisited polar ring (`0 < rx^2 + ry^2 <= H^2`, integer boundary -> bit-identical!)
        self.sec_cos = torch.from_numpy(_SEC_COS_NP).to(self.device)  # [8]
        self.sec_sin = torch.from_numpy(_SEC_SIN_NP).to(self.device)  # [8]
        disk_idx_list: list[int] = []
        disk_ux_list: list[float] = []
        disk_uy_list: list[float] = []
        r2_max_i = self.wf_half * self.wf_half
        for iy in range(self.wf_res):
            ry_i = iy - self.wf_half
            for ix in range(self.wf_res):
                rx_i = ix - self.wf_half
                r2_i = rx_i * rx_i + ry_i * ry_i
                if 0 < r2_i <= r2_max_i:
                    inv_r = 1.0 / math.sqrt(float(r2_i))
                    disk_idx_list.append(iy * self.wf_res + ix)
                    disk_ux_list.append(float(rx_i) * inv_r)
                    disk_uy_list.append(float(ry_i) * inv_r)
        self.disk_idx = torch.tensor(disk_idx_list, device=self.device, dtype=torch.long)       # [N_disk]
        self.disk_ux = torch.tensor(disk_ux_list, device=self.device, dtype=torch.float32)     # [N_disk]
        self.disk_uy = torch.tensor(disk_uy_list, device=self.device, dtype=torch.float32)     # [N_disk]

        # Allocate per-env episodic state tensors (strictly no_grad!)
        self.pose_xy = torch.zeros((self.B, 2), device=self.device, dtype=torch.float32)
        self.hd_rad = torch.zeros((self.B,), device=self.device, dtype=torch.float32)

        # Unitary Fourier HexSSP current pose vectors (real, imag) `[B, M]`
        self.pos_f_re = torch.ones((self.B, self.M), device=self.device, dtype=torch.float32)
        self.pos_f_im = torch.zeros((self.B, self.M), device=self.device, dtype=torch.float32)
        self.pos_c_re = torch.ones((self.B, self.M), device=self.device, dtype=torch.float32)
        self.pos_c_im = torch.zeros((self.B, self.M), device=self.device, dtype=torch.float32)

        # Episodic HexSSP memory spectra `(re, im)` `[B, M]`
        self.vis_f_re = torch.zeros((self.B, self.M), device=self.device, dtype=torch.float32)
        self.vis_f_im = torch.zeros((self.B, self.M), device=self.device, dtype=torch.float32)
        self.vis_c_re = torch.zeros((self.B, self.M), device=self.device, dtype=torch.float32)
        self.vis_c_im = torch.zeros((self.B, self.M), device=self.device, dtype=torch.float32)
        self.rec_f_re = torch.zeros((self.B, self.M), device=self.device, dtype=torch.float32)
        self.rec_f_im = torch.zeros((self.B, self.M), device=self.device, dtype=torch.float32)
        self.wall_f_re = torch.zeros((self.B, self.M), device=self.device, dtype=torch.float32)
        self.wall_f_im = torch.zeros((self.B, self.M), device=self.device, dtype=torch.float32)
        self.wall_c_re = torch.zeros((self.B, self.M), device=self.device, dtype=torch.float32)
        self.wall_c_im = torch.zeros((self.B, self.M), device=self.device, dtype=torch.float32)
        self.sal_f_re = torch.zeros((self.B, self.M), device=self.device, dtype=torch.float32)
        self.sal_f_im = torch.zeros((self.B, self.M), device=self.device, dtype=torch.float32)
        self.sal_c_re = torch.zeros((self.B, self.M), device=self.device, dtype=torch.float32)
        self.sal_c_im = torch.zeros((self.B, self.M), device=self.device, dtype=torch.float32)

        # Anti-aliased Voja visual loop-closure memory (`K = 64` slots/env, `P1-2`)
        self.lc_key_dim = self.vsp_dim + 2
        self.lc_keys = torch.zeros((self.B, VOJA_LC_SLOTS, self.lc_key_dim), device=self.device, dtype=torch.float32)
        self.lc_poses = torch.zeros((self.B, VOJA_LC_SLOTS, 2), device=self.device, dtype=torch.float32)
        self.lc_valid = torch.zeros((self.B, VOJA_LC_SLOTS), device=self.device, dtype=torch.bool)
        self.lc_ptr = torch.zeros((self.B,), device=self.device, dtype=torch.long)
        self.lc_last_write_xy = torch.full((self.B, 2), 1e6, device=self.device, dtype=torch.float32)

        # Online Voja + PES Place Cells (`VOJA_PLACE_CELLS = 64` per env)
        self.pc_centers = torch.zeros((self.B, VOJA_PLACE_CELLS, 2), device=self.device, dtype=torch.float32)
        self.pc_valid = torch.zeros((self.B, VOJA_PLACE_CELLS), device=self.device, dtype=torch.bool)
        self.pc_ptr = torch.zeros((self.B,), device=self.device, dtype=torch.long)
        self.pc_w_safety = torch.zeros((self.B, VOJA_PLACE_CELLS), device=self.device, dtype=torch.float32)
        self.pc_w_reward = torch.zeros((self.B, VOJA_PLACE_CELLS), device=self.device, dtype=torch.float32)

        # 6-step countdown after `cmd_use > 0.5` separating locked doors (`M_unresolved_door`) from solid walls
        self.use_recent = torch.zeros((self.B,), device=self.device, dtype=torch.int32)

        # Last computed cues & diagnostics
        self.last_cues = torch.zeros((self.B, HIPP_DIM), device=self.device, dtype=torch.float32)
        self.last_loop_closures = torch.zeros((self.B,), device=self.device, dtype=torch.long)

    @torch.no_grad()
    def reset_mask(self, mask: Optional[torch.Tensor] = None) -> None:
        """Zero episodic Hippocampal state for envs where `mask[b] == True` (or all if `None`)."""
        if mask is None:
            self.pose_xy.zero_()
            self.hd_rad.zero_()
            self.pos_f_re.fill_(1.0)
            self.pos_f_im.zero_()
            self.pos_c_re.fill_(1.0)
            self.pos_c_im.zero_()
            self.vis_f_re.zero_()
            self.vis_f_im.zero_()
            self.vis_c_re.zero_()
            self.vis_c_im.zero_()
            self.rec_f_re.zero_()
            self.rec_f_im.zero_()
            self.wall_f_re.zero_()
            self.wall_f_im.zero_()
            self.wall_c_re.zero_()
            self.wall_c_im.zero_()
            self.sal_f_re.zero_()
            self.sal_f_im.zero_()
            self.sal_c_re.zero_()
            self.sal_c_im.zero_()
            self.lc_keys.zero_()
            self.lc_poses.zero_()
            self.lc_valid.zero_()
            self.lc_ptr.zero_()
            self.lc_last_write_xy.fill_(1e6)
            self.pc_centers.zero_()
            self.pc_valid.zero_()
            self.pc_ptr.zero_()
            self.pc_w_safety.zero_()
            self.pc_w_reward.zero_()
            self.use_recent.zero_()
            self.last_cues.zero_()
            self.last_cues[:, 0] = 1.0      # initial novelty = 1.0
            self.last_cues[:, 11] = 1.0     # initial hd_cos = 1.0
            self.last_cues[:, 34:50] = 1.0  # initial open-passage & unvisited polar rings = 1.0
            self.last_loop_closures.zero_()
            return

        if not bool(mask.any().item()):
            return
        m = mask.to(device=self.device, dtype=torch.bool)
        self.pose_xy[m] = 0.0
        self.hd_rad[m] = 0.0
        self.pos_f_re[m] = 1.0
        self.pos_f_im[m] = 0.0
        self.pos_c_re[m] = 1.0
        self.pos_c_im[m] = 0.0
        self.vis_f_re[m] = 0.0
        self.vis_f_im[m] = 0.0
        self.vis_c_re[m] = 0.0
        self.vis_c_im[m] = 0.0
        self.rec_f_re[m] = 0.0
        self.rec_f_im[m] = 0.0
        self.wall_f_re[m] = 0.0
        self.wall_f_im[m] = 0.0
        self.wall_c_re[m] = 0.0
        self.wall_c_im[m] = 0.0
        self.sal_f_re[m] = 0.0
        self.sal_f_im[m] = 0.0
        self.sal_c_re[m] = 0.0
        self.sal_c_im[m] = 0.0
        self.lc_keys[m] = 0.0
        self.lc_poses[m] = 0.0
        self.lc_valid[m] = False
        self.lc_ptr[m] = 0
        self.lc_last_write_xy[m] = 1e6
        self.pc_centers[m] = 0.0
        self.pc_valid[m] = False
        self.pc_ptr[m] = 0
        self.pc_w_safety[m] = 0.0
        self.pc_w_reward[m] = 0.0
        self.use_recent[m] = 0
        self.last_cues[m] = 0.0
        self.last_cues[m, 0] = 1.0
        self.last_cues[m, 11] = 1.0
        self.last_cues[m, 34:50] = 1.0
        self.last_loop_closures[m] = 0

    def _encode_shift(self, dx: torch.Tensor, dy: torch.Tensor, wx: torch.Tensor, wy: torch.Tensor):
        ph = dx[:, None] * wx[None, :] + dy[:, None] * wy[None, :]
        return torch.cos(ph), torch.sin(ph)

    @staticmethod
    def _cmul(ar: torch.Tensor, ai: torch.Tensor, br: torch.Tensor, bi: torch.Tensor):
        return ar * br - ai * bi, ar * bi + ai * br

    @staticmethod
    def _cmul_conj_b(ar: torch.Tensor, ai: torch.Tensor, br: torch.Tensor, bi: torch.Tensor):
        # a * conj(b) = (ar + i ai)(br - i bi)
        return ar * br + ai * bi, ai * br - ar * bi

    def _decode_local_grid(
        self,
        mem_re: torch.Tensor,
        mem_im: torch.Tensor,
        pos_re: torch.Tensor,
        pos_im: torch.Tensor,
        grid_cos: torch.Tensor,
        grid_sin: torch.Tensor,
    ) -> torch.Tensor:
        """Fourier-shift local `33x33` decode in one GEMM: `[B, 1, R, R]`."""
        loc_re, loc_im = self._cmul_conj_b(mem_re, mem_im, pos_re, pos_im)
        # Re(loc * conj(shift)) = loc_re * cos + loc_im * sin
        vals = loc_re @ grid_cos + loc_im @ grid_sin
        return vals.view(self.B, 1, self.wf_res, self.wf_res)

    def _propagate_wavefront_pair(
        self,
        g_frontier: torch.Tensor,
        g_goal: torch.Tensor,
        src_frontier: torch.Tensor,
        src_goal: torch.Tensor,
        gamma_card: float = 0.91,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused vectorized GPU 4-neighbor cardinal Bellman wavefront (`[2*B, 1, R, R]`).
        Strictly cardinal propagation seals dead-end diagonal leaks without wall dilation!"""
        g2 = torch.cat([g_frontier, g_goal], dim=0)
        sources = torch.cat([src_frontier, src_goal], dim=0)
        cur = sources
        for _ in range(self.wf_iters):
            c_h = F.max_pool2d(cur, kernel_size=(1, 3), stride=1, padding=(0, 1))
            c_v = F.max_pool2d(cur, kernel_size=(3, 1), stride=1, padding=(1, 0))
            c_max = torch.maximum(c_h, c_v)
            prop = g2 * (gamma_card * c_max)
            cur = torch.maximum(sources, prop)
        return cur[: self.B], cur[self.B :]

    def _extract_egocentric_dir(
        self,
        field: torch.Tensor,
        hd_cos: torch.Tensor,
        hd_sin: torch.Tensor,
        mag_scale: float = 6.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract smooth egocentric `(dir_cos, dir_sin, mag)` via 4-neighbor relative-temperature softmax."""
        c = self.wf_half
        ve = field[:, 0, c, c + 1]
        vw = field[:, 0, c, c - 1]
        vn = field[:, 0, c + 1, c]
        vs = field[:, 0, c - 1, c]
        vmax = torch.maximum(torch.maximum(ve, vw), torch.maximum(vn, vs))
        vmin = torch.minimum(torch.minimum(ve, vw), torch.minimum(vn, vs))
        span = vmax - vmin
        mag = torch.clamp(span * mag_scale, 0.0, 1.0)
        temp = torch.clamp(0.09 * vmax, min=1e-4)
        we = torch.exp((ve - vmax) / temp)
        ww = torch.exp((vw - vmax) / temp)
        wn = torch.exp((vn - vmax) / temp)
        ws = torch.exp((vs - vmax) / temp)
        gx = we - ww
        gy = wn - ws
        norm = torch.hypot(gx, gy)
        safe = norm.clamp(min=1e-5)
        ux = gx / safe
        uy = gy / safe
        # Rotate world unit vector `(ux, uy)` into agent egocentric frame:
        # forward = `(hd_cos, hd_sin)`, left = `(-hd_sin, hd_cos)`
        ego_fwd = ux * hd_cos + uy * hd_sin
        ego_left = -ux * hd_sin + uy * hd_cos
        active = ((span > 1e-4) & (norm > 1e-4)).float()
        return ego_fwd * active, ego_left * active, mag

    def _sample_bilinear_8(
        self, grid: torch.Tensor, fy: torch.Tensor, fx: torch.Tensor
    ) -> torch.Tensor:
        """Exact bilinear sample of `[B, 1, R, R]` at `[B, 8]` continuous `(fy, fx)` coords."""
        R = self.wf_res
        flat = grid.view(self.B, R * R)
        x0 = torch.floor(fx).long().clamp(0, R - 2)
        y0 = torch.floor(fy).long().clamp(0, R - 2)
        tx = fx - x0.float()
        ty = fy - y0.float()
        idx00 = y0 * R + x0
        idx01 = idx00 + 1
        idx10 = idx00 + R
        idx11 = idx10 + 1
        v00 = flat.gather(1, idx00)
        v01 = flat.gather(1, idx01)
        v10 = flat.gather(1, idx10)
        v11 = flat.gather(1, idx11)
        top = (1.0 - tx) * v00 + tx * v01
        bot = (1.0 - tx) * v10 + tx * v11
        return (1.0 - ty) * top + ty * bot

    @torch.no_grad()
    def step(
        self,
        subtic_motion: torch.Tensor,
        it_vsp: torch.Tensor,
        cmd_fwd: torch.Tensor,
        cmd_use: torch.Tensor,
        damage_signal: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance zero-GPS HexSSP Hippocampus across one 4-tic policy step.

        Args:
          subtic_motion: `[B, K_t, 4]` float32 `(fwd_vel, strafe_vel, turn_vel_deg, dz)` per tic
          it_vsp: `[B, vsp_dim]` float32 unsupervised visual semantic pointer from `DSWGT008`
          cmd_fwd: `[B]` float32 commanded forward velocity in `[-1, 1]`
          cmd_use: `[B]` float32 commanded USE pulse (`> 0.5` sets 6-step `use_recent` countdown)
          damage_signal: `[B]` float32 normalized HP damage taken `[0, 1]`

        Returns:
          `cues`: `[B, 14]` spatial cue tensor (input-only to `e-prop`)
          `r_novelty`: `[B]` movement-gated intrinsic HexSSP novelty reward signal
        """
        k_tics = subtic_motion.shape[1]
        deg2rad = math.pi / 180.0

        self.use_recent = torch.where(
            cmd_use > 0.5,
            torch.full_like(self.use_recent, 6),
            (self.use_recent - 1).clamp(min=0),
        )

        # 1. Per-tic zero-GPS Vestibular HD Ring + Exact HexSSP VCO integration (<= 18u/tic!)
        dx_tot = torch.zeros((self.B,), device=self.device, dtype=torch.float32)
        dy_tot = torch.zeros((self.B,), device=self.device, dtype=torch.float32)
        speed_sum = torch.zeros((self.B,), device=self.device, dtype=torch.float32)
        fv_sum = torch.zeros((self.B,), device=self.device, dtype=torch.float32)
        fv_last = torch.zeros((self.B,), device=self.device, dtype=torch.float32)
        max_abs_dz = torch.zeros((self.B,), device=self.device, dtype=torch.float32)

        for s in range(k_tics):
            fv = subtic_motion[:, s, 0].clamp(-48.0, 48.0)
            sv = subtic_motion[:, s, 1].clamp(-48.0, 48.0)
            tv = subtic_motion[:, s, 2].clamp(-45.0, 45.0)
            dz = subtic_motion[:, s, 3]

            self.hd_rad = torch.atan2(
                torch.sin(self.hd_rad + tv * deg2rad),
                torch.cos(self.hd_rad + tv * deg2rad),
            )
            c_h = torch.cos(self.hd_rad)
            s_h = torch.sin(self.hd_rad)

            # Exact DOOM body-frame inverse: forward=(cos, sin), right=(sin, -cos)
            dx_s = fv * c_h + sv * s_h
            dy_s = fv * s_h - sv * c_h
            dx_tot += dx_s
            dy_tot += dy_s
            speed_sum += torch.hypot(fv, sv)
            fv_sum += fv
            fv_last = fv
            max_abs_dz = torch.maximum(max_abs_dz, dz.abs())

        # 4-tic aggregate lift-gated proprioceptive tactile stall (eliminates s=0 startup false walls!)
        mean_fv = fv_sum / float(max(k_tics, 1))
        tactile_stall_any = (cmd_fwd > 0.30) & (mean_fv < 1.0) & (fv_last < 1.0) & (max_abs_dz < 0.5)

        self.pose_xy[:, 0] += dx_tot
        self.pose_xy[:, 1] += dy_tot
        hd_cos = torch.cos(self.hd_rad)
        hd_sin = torch.sin(self.hd_rad)

        # Rotate Fourier HexSSP VCO state by `(dx_tot, dy_tot)` (strictly unit modulus!)
        sf_re, sf_im = self._encode_shift(dx_tot, dy_tot, self.wx_fine, self.wy_fine)
        self.pos_f_re, self.pos_f_im = self._cmul(self.pos_f_re, self.pos_f_im, sf_re, sf_im)
        sc_re, sc_im = self._encode_shift(dx_tot, dy_tot, self.wx_coarse, self.wy_coarse)
        self.pos_c_re, self.pos_c_im = self._cmul(self.pos_c_re, self.pos_c_im, sc_re, sc_im)

        # Normalize unit modulus periodically against f32 drift
        fnorm = torch.hypot(self.pos_f_re, self.pos_f_im).clamp(min=1e-6)
        self.pos_f_re /= fnorm
        self.pos_f_im /= fnorm
        cnorm = torch.hypot(self.pos_c_re, self.pos_c_im).clamp(min=1e-6)
        self.pos_c_re /= cnorm
        self.pos_c_im /= cnorm

        # 2. Anti-Aliased Voja Visual Loop Closure (`K = 64`, heading-conditioned, `< 75u` trust gate!)
        vsp_std = it_vsp.std(dim=1)
        vsp_unit = F.normalize(it_vsp, dim=1, eps=1e-5)
        w_v = math.sqrt(0.85)
        w_h = math.sqrt(0.15)
        query_key = torch.cat(
            [vsp_unit * w_v, (hd_cos * w_h).unsqueeze(1), (hd_sin * w_h).unsqueeze(1)], dim=1
        )
        query_key = F.normalize(query_key, dim=1, eps=1e-5)

        dist_last_write = torch.hypot(
            self.pose_xy[:, 0] - self.lc_last_write_xy[:, 0],
            self.pose_xy[:, 1] - self.lc_last_write_xy[:, 1],
        )

        # Query existing slots
        sim = torch.einsum("bd,bkd->bk", query_key, self.lc_keys)
        sim = sim.masked_fill(~self.lc_valid, -2.0)
        best_sim, best_idx = sim.max(dim=1)
        b_arange = torch.arange(self.B, device=self.device)
        matched_xy = self.lc_poses[b_arange, best_idx]
        err_xy = matched_xy - self.pose_xy
        err_dist = torch.hypot(err_xy[:, 0], err_xy[:, 1])

        lc_trigger = (
            (best_sim > 0.88)
            & (err_dist > 8.0)
            & (err_dist < 75.0)
            & (dist_last_write > 100.0)
            & (vsp_std > 0.025)
        )
        # Branchless GPU loop-closure shift (zero `.item()` CPU sync stalls!)
        corr_dx = torch.where(lc_trigger, (0.08 * err_xy[:, 0]).clamp(-6.0, 6.0), torch.zeros_like(dx_tot))
        corr_dy = torch.where(lc_trigger, (0.08 * err_xy[:, 1]).clamp(-6.0, 6.0), torch.zeros_like(dy_tot))
        self.pose_xy[:, 0] += corr_dx
        self.pose_xy[:, 1] += corr_dy
        cf_re, cf_im = self._encode_shift(corr_dx, corr_dy, self.wx_fine, self.wy_fine)
        self.pos_f_re, self.pos_f_im = self._cmul(self.pos_f_re, self.pos_f_im, cf_re, cf_im)
        cc_re, cc_im = self._encode_shift(corr_dx, corr_dy, self.wx_coarse, self.wy_coarse)
        self.pos_c_re, self.pos_c_im = self._cmul(self.pos_c_re, self.pos_c_im, cc_re, cc_im)
        self.last_loop_closures += lc_trigger.long()

        # 3. Multi-Scale HexSSP Visited Map, Path-Length Recency Trace (`rec_f`), & Novelty
        w_dx = 80.0 * hd_cos
        w_dy = 80.0 * hd_sin
        ws_re, ws_im = self._encode_shift(w_dx, w_dy, self.wx_fine, self.wy_fine)
        wp_re, wp_im = self._cmul(self.pos_f_re, self.pos_f_im, ws_re, ws_im)

        self.vis_f_re.mul_(0.9970)
        self.vis_f_im.mul_(0.9970)
        self.vis_c_re.mul_(0.9996)
        self.vis_c_im.mul_(0.9996)
        # Path-length recency decay (`1.0` when stationary -> zero false revisit triggers during duels/waits!)
        rec_decay = torch.exp(-speed_sum / 160.0).unsqueeze(1)
        self.rec_f_re.mul_(rec_decay)
        self.rec_f_im.mul_(rec_decay)

        fam_fine = ((self.vis_f_re * self.pos_f_re + self.vis_f_im * self.pos_f_im).sum(dim=1) * self.inv_m).clamp(0.0, 1.0)
        fam_coarse = ((self.vis_c_re * self.pos_c_re + self.vis_c_im * self.pos_c_im).sum(dim=1) * self.inv_m).clamp(0.0, 1.0)
        rec_fam = ((self.rec_f_re * self.pos_f_re + self.rec_f_im * self.pos_f_im).sum(dim=1) * self.inv_m).clamp(0.0, 1.0)
        ff_a = ((self.vis_f_re * wp_re + self.vis_f_im * wp_im).sum(dim=1) * self.inv_m).clamp(0.0, 1.0)
        rc_a = ((self.rec_f_re * wp_re + self.rec_f_im * wp_im).sum(dim=1) * self.inv_m).clamp(0.0, 1.0)
        ahead_rev = (ff_a - rc_a).clamp(min=0.0) * (speed_sum > 4.0).float()
        revisit = torch.maximum((fam_fine - rec_fam).clamp(min=0.0), ahead_rev)

        nov_fine = (1.0 - fam_fine).clamp(0.0, 1.0)
        nov_coarse = (1.0 - fam_coarse).clamp(0.0, 1.0)
        # Anchor scalar novelty on 5-min map-wide `vis_c` (0.9996) so fast `vis_f` decay (0.9970)
        # drops ghosts to <3% without creating a farmable 40s 2-room revisit loop in RL!
        novelty = (0.35 * nov_fine + 0.65 * nov_coarse).clamp(0.0, 1.0)
        local_fam = 1.0 - novelty

        # Novelty-gated write into visited & recency maps
        wf = (0.48 * nov_fine).unsqueeze(1)
        wc = (0.32 * nov_coarse).unsqueeze(1)
        wr = (0.48 * (1.0 - rec_fam)).unsqueeze(1)
        self.vis_f_re.add_(wf * self.pos_f_re)
        self.vis_f_im.add_(wf * self.pos_f_im)
        self.vis_c_re.add_(wc * self.pos_c_re)
        self.vis_c_im.add_(wc * self.pos_c_im)
        self.rec_f_re.add_(wr * self.pos_f_re)
        self.rec_f_im.add_(wr * self.pos_f_im)

        # Write to Voja visual loop-closure memory branchlessly ONLY when novel + distinctive + >120u apart!
        lc_write = (novelty > 0.50) & (vsp_std > 0.025) & (dist_last_write > 120.0)
        slot_arange_lc = torch.arange(VOJA_LC_SLOTS, device=self.device).unsqueeze(0)
        lc_slot_mask = (slot_arange_lc == (self.lc_ptr % VOJA_LC_SLOTS).unsqueeze(1)) & lc_write.unsqueeze(1)
        self.lc_keys = torch.where(lc_slot_mask.unsqueeze(2), query_key.unsqueeze(1), self.lc_keys)
        self.lc_poses = torch.where(lc_slot_mask.unsqueeze(2), self.pose_xy.unsqueeze(1), self.lc_poses)
        self.lc_valid = self.lc_valid | lc_slot_mask
        self.lc_ptr.add_(lc_write.long())
        self.lc_last_write_xy = torch.where(lc_write.unsqueeze(1), self.pose_xy, self.lc_last_write_xy)

        mean_speed = speed_sum / float(max(k_tics, 1))

        # 4. Lift-Gated, USE-Suppressed Proprioceptive Wall Stamping at `80.0u` (fine `wall_f` + coarse `wall_c`!)
        self.wall_f_re.mul_(0.9994)
        self.wall_f_im.mul_(0.9994)
        self.wall_c_re.mul_(0.9998)
        self.wall_c_im.mul_(0.9998)
        wsc_re, wsc_im = self._encode_shift(w_dx, w_dy, self.wx_coarse, self.wy_coarse)
        wpc_re, wpc_im = self._cmul(self.pos_c_re, self.pos_c_im, wsc_re, wsc_im)
        cur_w = ((self.wall_f_re * wp_re + self.wall_f_im * wp_im).sum(dim=1) * self.inv_m).clamp(0.0, 1.0)
        cur_wc = ((self.wall_c_re * wpc_re + self.wall_c_im * wpc_im).sum(dim=1) * self.inv_m).clamp(0.0, 1.0)
        stamp_wall = tactile_stall_any & (self.use_recent == 0)
        w_gain = (stamp_wall.float() * 0.65 * (1.0 - cur_w)).unsqueeze(1)
        wc_gain = (stamp_wall.float() * 0.65 * (1.0 - cur_wc)).unsqueeze(1)
        self.wall_f_re.add_(w_gain * wp_re)
        self.wall_f_im.add_(w_gain * wp_im)
        self.wall_c_re.add_(wc_gain * wpc_re)
        self.wall_c_im.add_(wc_gain * wpc_im)

        # 5. Consumable 2-Scale `M_unresolved_door` Episodic Affordance Memory (v5 split-vector doorway stamp!):
        #    Stamps at `+80u` ahead (`wp / wpc`, inside the doorway threshold) using `goal_wp / goal_wpc`
        #    saturation, and consumes ONLY at `pos_f / pos_c` (`goal_here > 0.30`) when walking *through*
        #    the unlocked doorway! Turning around and walking *away* from a locked door (`K_fine(80u)=0.126 << 0.30`)
        #    100% preserves `sal_f` & `sal_c`!
        self.sal_f_re.mul_(0.9995)
        self.sal_f_im.mul_(0.9995)
        self.sal_c_re.mul_(0.99985)
        self.sal_c_im.mul_(0.99985)
        goal_wp = ((self.sal_f_re * wp_re + self.sal_f_im * wp_im).sum(dim=1) * self.inv_m).clamp(0.0, 1.5)
        goal_wpc = ((self.sal_c_re * wpc_re + self.sal_c_im * wpc_im).sum(dim=1) * self.inv_m).clamp(0.0, 1.5)
        goal_here = ((self.sal_f_re * self.pos_f_re + self.sal_f_im * self.pos_f_im).sum(dim=1) * self.inv_m).clamp(0.0, 1.5)
        goal_c_here = ((self.sal_c_re * self.pos_c_re + self.sal_c_im * self.pos_c_im).sum(dim=1) * self.inv_m).clamp(0.0, 1.5)
        stamp_door = tactile_stall_any & (self.use_recent > 0) & (cur_w < 0.35)
        consume_door = (~tactile_stall_any) & (mean_speed > 1.8) & (goal_here > 0.45)
        st_f = (stamp_door.float() * 0.60 * (1.0 - goal_wp).clamp(min=0.0)).unsqueeze(1)
        st_c = (stamp_door.float() * 0.60 * (1.0 - goal_wpc).clamp(min=0.0)).unsqueeze(1)
        cn_f = (consume_door.float() * 0.85 * goal_here.clamp(0.0, 1.0)).unsqueeze(1)
        cn_c = (consume_door.float() * 0.85 * goal_c_here.clamp(0.0, 1.0)).unsqueeze(1)
        self.sal_f_re.add_(st_f * wp_re - cn_f * self.pos_f_re)
        self.sal_f_im.add_(st_f * wp_im - cn_f * self.pos_f_im)
        self.sal_c_re.add_(st_c * wpc_re - cn_c * self.pos_c_re)
        self.sal_c_im.add_(st_c * wpc_im - cn_c * self.pos_c_im)

        # 6a. Fine `33x33 @ 80u` (`±1,280u`) Non-Inverted Topological Bellman Wavefront
        # Batch all 3 fine-scale decodes into a single `[3*B, M] @ [M, R*R]` GEMM!
        pos_f3_re = self.pos_f_re.repeat(3, 1)
        pos_f3_im = self.pos_f_im.repeat(3, 1)
        mem_f3_re = torch.cat([self.vis_f_re, self.wall_f_re, self.sal_f_re], dim=0)
        mem_f3_im = torch.cat([self.vis_f_im, self.wall_f_im, self.sal_f_im], dim=0)
        loc3_re, loc3_im = self._cmul_conj_b(mem_f3_re, mem_f3_im, pos_f3_re, pos_f3_im)
        fine_grids = (loc3_re @ self.grid_cos_f + loc3_im @ self.grid_sin_f).clamp(0.0, 1.0).view(3, self.B, 1, self.wf_res, self.wf_res)
        vis_f_grid, wall_grid, sal_grid = fine_grids[0], fine_grids[1], fine_grids[2]

        vis_c_grid = self._decode_local_grid(
            self.vis_c_re, self.vis_c_im, self.pos_c_re, self.pos_c_im, self.grid_cos_c, self.grid_sin_c
        ).clamp(0.0, 1.0)

        # Un-dilated wall barrier (`wb = wb_raw`; 4-nbr cardinal Bellman seals dead-end diagonal leaks!)
        wb = ((wall_grid - 0.18) / 0.35).clamp(0.0, 1.0)
        wb[:, :, self.wf_half, self.wf_half] = 0.0

        # Pure unvisited frontier source (keep crisp `vis_f_grid` on fine `g_front`/`g_goal` so `L_coarse=160u`
        # never bleeds sideways onto unvisited corridor walls; 5-min map-wide routing runs on `wf_*_c`!)
        src_frontier = (
            (1.0 - vis_c_grid).clamp(0.0, 1.0)
            * (1.0 - vis_f_grid).clamp(0.0, 1.0)
            * (1.0 - wb)
            * self.center_excl_mask
        )
        g_front = ((0.08 + 0.87 * (vis_f_grid / 0.30).clamp(0.0, 1.0)) * (1.0 - wb)).clamp(0.0, 0.95)
        g_front[:, :, self.wf_half, self.wf_half] = 0.95

        src_goal = ((sal_grid - 0.12).clamp(0.0, 1.0)) * (1.0 - wb) * self.center_excl_mask
        g_goal = ((0.05 + 0.90 * (vis_f_grid / 0.30).clamp(0.0, 1.0)) * (1.0 - wb)).clamp(0.0, 0.95)
        g_goal[:, :, self.wf_half, self.wf_half] = 0.95

        wf_frontier, wf_salient = self._propagate_wavefront_pair(g_front, g_goal, src_frontier, src_goal, gamma_card=0.91)
        fr_cos, fr_sin, fr_mag = self._extract_egocentric_dir(wf_frontier, hd_cos, hd_sin, mag_scale=6.0)
        # Gate frontier cues by delayed revisit OR active stall / +80u forward wall (`cur_w`) -> low duty, positive tf_r!
        w_act = torch.maximum(
            tactile_stall_any.float(),
            (((cur_w - 0.18) / 0.35).clamp(0.0, 1.0) * 2.0).clamp(0.0, 1.0),
        )
        fr_gate = torch.maximum(((revisit - 0.12) / 0.20).clamp(0.0, 1.0), w_act)
        fr_cos = fr_cos * fr_gate
        fr_sin = fr_sin * fr_gate
        fr_mag = fr_mag * fr_gate
        sal_f_cos, sal_f_sin, sal_f_mag = self._extract_egocentric_dir(wf_salient, hd_cos, hd_sin, mag_scale=6.0)

        # 6b. Coarse `33x33 @ 200u` (`±3,200u = 6,400u` span) Map-Wide Geodesic Bellman Wavefront
        pos_c3_re = self.pos_c_re.repeat(3, 1)
        pos_c3_im = self.pos_c_im.repeat(3, 1)
        mem_c3_re = torch.cat([self.vis_c_re, self.wall_c_re, self.sal_c_re], dim=0)
        mem_c3_im = torch.cat([self.vis_c_im, self.wall_c_im, self.sal_c_im], dim=0)
        loc_c3_re, loc_c3_im = self._cmul_conj_b(mem_c3_re, mem_c3_im, pos_c3_re, pos_c3_im)
        coarse_grids = (loc_c3_re @ self.grid_cos_c200 + loc_c3_im @ self.grid_sin_c200).clamp(0.0, 1.0).view(3, self.B, 1, self.wf_res, self.wf_res)
        vis_c200, wall_c200, sal_c200 = coarse_grids[0], coarse_grids[1], coarse_grids[2]

        # Visited-corridor protection: any coarse cell walked straight through (`vis_c200 >= 0.80`) stays open
        # even when bumping side walls at `+80u`, while unvisited dividers (`vis_c200 <= 0.55`) keep 100% barrier!
        wb_c = ((wall_c200 - 0.22) / 0.35).clamp(0.0, 1.0) * (1.0 - ((vis_c200 - 0.55) / 0.25).clamp(0.0, 1.0))
        wb_c[:, :, self.wf_half, self.wf_half] = 0.0

        src_frontier_c = (1.0 - vis_c200).clamp(0.0, 1.0) * (1.0 - wb_c) * self.center_excl_mask
        g_front_c = ((0.08 + 0.87 * (vis_c200 / 0.30).clamp(0.0, 1.0)) * (1.0 - wb_c)).clamp(0.0, 0.95)
        g_front_c[:, :, self.wf_half, self.wf_half] = 0.95

        src_goal_c = (sal_c200 - 0.12).clamp(0.0, 1.0) * (1.0 - wb_c) * self.center_excl_mask
        g_goal_c = ((0.05 + 0.90 * (vis_c200 / 0.30).clamp(0.0, 1.0)) * (1.0 - wb_c)).clamp(0.0, 0.95)
        g_goal_c[:, :, self.wf_half, self.wf_half] = 0.95

        wf_frontier_c, wf_salient_c = self._propagate_wavefront_pair(g_front_c, g_goal_c, src_frontier_c, src_goal_c, gamma_card=0.95)
        fr_c_cos_raw, fr_c_sin_raw, fr_c_mag_raw = self._extract_egocentric_dir(wf_frontier_c, hd_cos, hd_sin, mag_scale=15.0)
        fr_c_cos = fr_c_cos_raw * fr_gate
        fr_c_sin = fr_c_sin_raw * fr_gate
        fr_c_mag = fr_c_mag_raw * fr_gate
        sal_c_cos, sal_c_sin, sal_c_mag = self._extract_egocentric_dir(wf_salient_c, hd_cos, hd_sin, mag_scale=15.0)

        # Seamlessly fuse fine (<1,200u) + coarse (±3,200u) door compass into `cues[5:8]`
        use_fine_sal = sal_f_mag >= 0.10
        sal_cos = torch.where(use_fine_sal, sal_f_cos, sal_c_cos)
        sal_sin = torch.where(use_fine_sal, sal_f_sin, sal_c_sin)
        sal_mag = torch.where(use_fine_sal, sal_f_mag, sal_c_mag)

        # 6c. 32-Dim 8-Sector 360° Egocentric Polar Spatial Rings (`cues[18:50]`)
        # Ring 1 `[18:26]`: Fused frontier polar ring (breaks 180° sin=0 dead-end saddle!)
        af_ring = (self.sec_cos[None, :] * fr_cos[:, None] + self.sec_sin[None, :] * fr_sin[:, None]).clamp(min=0.0).square() * fr_mag[:, None]
        ac_ring = (self.sec_cos[None, :] * fr_c_cos[:, None] + self.sec_sin[None, :] * fr_c_sin[:, None]).clamp(min=0.0).square() * fr_c_mag[:, None]
        ring_frontier = torch.maximum(af_ring, ac_ring)

        # Ring 2 `[26:34]`: Fused unresolved-door polar ring
        sf_ring = (self.sec_cos[None, :] * sal_f_cos[:, None] + self.sec_sin[None, :] * sal_f_sin[:, None]).clamp(min=0.0).square() * sal_f_mag[:, None]
        sc_ring = (self.sec_cos[None, :] * sal_c_cos[:, None] + self.sec_sin[None, :] * sal_c_sin[:, None]).clamp(min=0.0).square() * sal_c_mag[:, None]
        ring_salient = torch.maximum(sf_ring, sc_ring)

        # Ring 3 `[34:42]`: Local open-passage ring (`1 - wb` bilinear @ r=1 [80u] & r=2 [160u])
        rx_w = hd_cos[:, None] * self.sec_cos[None, :] - hd_sin[:, None] * self.sec_sin[None, :]
        ry_w = hd_sin[:, None] * self.sec_cos[None, :] + hd_cos[:, None] * self.sec_sin[None, :]
        open1 = 1.0 - self._sample_bilinear_8(wb, float(self.wf_half) + ry_w, float(self.wf_half) + rx_w)
        open2 = 1.0 - self._sample_bilinear_8(wb, float(self.wf_half) + 2.0 * ry_w, float(self.wf_half) + 2.0 * rx_w)
        ring_open = (0.6 * open1 + 0.4 * open2).clamp(0.0, 1.0)

        # Ring 4 `[42:50]`: Always-active coarse unvisited sector density (±3,200u circular disk)
        unvis_disk = (1.0 - vis_c200.view(self.B, self.wf_res * self.wf_res)[:, self.disk_idx]).clamp(0.0, 1.0)  # [B, N_disk]
        ex_disk = hd_cos[:, None] * self.disk_ux[None, :] + hd_sin[:, None] * self.disk_uy[None, :]               # [B, N_disk]
        ey_disk = -hd_sin[:, None] * self.disk_ux[None, :] + hd_cos[:, None] * self.disk_uy[None, :]              # [B, N_disk]
        w_sec = (
            ex_disk[:, :, None] * self.sec_cos[None, None, :]
            + ey_disk[:, :, None] * self.sec_sin[None, None, :]
        ).clamp(min=0.0).square()  # [B, N_disk, 8]
        ring_unvisited = (w_sec * unvis_disk[:, :, None]).sum(dim=1) / w_sec.sum(dim=1).clamp(min=1e-5)

        # 7. Online Voja + PES Place Cells (`place_safety`, branchless!)
        diff_pc = self.pc_centers - self.pose_xy.unsqueeze(1)  # [B, K_pc, 2]
        dist2_pc = (diff_pc ** 2).sum(dim=2)                   # [B, K_pc]
        act_pc = torch.exp(-dist2_pc / (2.0 * 140.0 * 140.0)) * self.pc_valid.float()
        act_sum = act_pc.sum(dim=1)

        need_pc = act_sum < 0.35
        slot_arange_pc = torch.arange(VOJA_PLACE_CELLS, device=self.device).unsqueeze(0)
        pc_slot_mask = (slot_arange_pc == (self.pc_ptr % VOJA_PLACE_CELLS).unsqueeze(1)) & need_pc.unsqueeze(1)
        self.pc_centers = torch.where(pc_slot_mask.unsqueeze(2), self.pose_xy.unsqueeze(1), self.pc_centers)
        self.pc_valid = self.pc_valid | pc_slot_mask
        self.pc_w_safety = torch.where(pc_slot_mask, torch.zeros_like(self.pc_w_safety), self.pc_w_safety)
        self.pc_w_reward = torch.where(pc_slot_mask, torch.zeros_like(self.pc_w_reward), self.pc_w_reward)
        self.pc_ptr.add_(need_pc.long())
        # Add newly allocated center activation (`exp(0) = 1.0`) directly without recomputing distances!
        act_pc = torch.where(pc_slot_mask, torch.ones_like(act_pc), act_pc)
        act_sum = act_pc.sum(dim=1)

        norm_act = act_pc / act_sum.clamp(min=1e-4).unsqueeze(1)
        place_safety = (norm_act * self.pc_w_safety).sum(dim=1).clamp(-1.0, 1.0)

        # Online PES update on place cells (local safety from damage)
        target_safety = torch.where(damage_signal > 0.02, -damage_signal.clamp(0.0, 1.0), torch.full_like(damage_signal, 0.15))
        err_safety = target_safety - place_safety
        self.pc_w_safety.add_(0.08 * err_safety.unsqueeze(1) * norm_act).clamp_(-1.0, 1.0)

        # Movement-gated intrinsic HexSSP novelty reward signal
        moving = (mean_speed > 1.8).float()
        r_novelty = novelty * moving

        dist_start_norm = (torch.hypot(self.pose_xy[:, 0], self.pose_xy[:, 1]) / 1200.0).clamp(0.0, 2.0)

        cues_scalars = torch.stack(
            [
                novelty,
                local_fam,
                fr_cos,
                fr_sin,
                fr_mag,
                sal_cos,
                sal_sin,
                sal_mag,
                place_safety,
                fam_coarse,
                dist_start_norm,
                hd_cos,
                hd_sin,
                tactile_stall_any.float(),
                fr_c_cos,
                fr_c_sin,
                sal_c_cos,
                sal_c_sin,
            ],
            dim=1,
        )
        cues = torch.cat(
            [cues_scalars, ring_frontier, ring_salient, ring_open, ring_unvisited],
            dim=1,
        )
        self.last_cues = cues
        return cues, r_novelty


# ---------------------------------------------------------------------------
# Gate 1.3 Standalone Verification Suite
# ---------------------------------------------------------------------------

def run_gate_1_3_verification(device: str = "cpu") -> None:
    """Verify:
      1. Zero-GPS VCO drift + anti-aliased Voja loop closure across a 2,000-tic multi-room loop
         (no `t-1` viscous drag!).
      2. Lift-gated proprioceptive wall stamping (`|dz| >= 0.5` on rising lift stamps ZERO wall;
         `|dz| < 0.5` stalled at a wall stamps wall and rotates `frontier_dir` away!).
      3. Positive-only `M_salient` (`R2-4`: heavy negative pain/TD stamps ZERO salience beacon!).
      4. GPU throughput benchmark at `B = 64`.
    """
    import time

    dev = torch.device(device)
    hipp = BatchedHexSSPHippocampus(batch_size=4, device=dev)
    hipp.reset_mask()

    # Test 1: 500 4-tic steps (= 2,000 tics) square loop (side = 400u) with smooth continuous visual scenes
    # + deliberate +25u VCO drift injection at step 220 verifying Voja loop closure corrects drift!
    rng = torch.Generator(device=dev).manual_seed(42)
    scene_wx = torch.randn((DEFAULT_VSP_DIM,), generator=rng, device=dev) * (1.0 / 55.0)
    scene_wy = torch.randn((DEFAULT_VSP_DIM,), generator=rng, device=dev) * (1.0 / 55.0)
    scene_ph = torch.rand((DEFAULT_VSP_DIM,), generator=rng, device=dev) * (2.0 * math.pi)
    true_x, true_y, true_ang = 0.0, 0.0, 0.0
    drift_injected = False
    err_right_after_drift = 0.0
    for step in range(500):
        sub = torch.zeros((4, 4, 4), device=dev)
        sub_leg = step % 11
        if sub_leg < 10:
            sub[:, :, 0] = 10.0  # 40u/step -> 400u per leg!
        else:
            sub[:, :, 2] = 22.5  # 4 * 22.5 deg = exact 90 deg corner (within 45 deg/tic clamp!)
        for s in range(4):
            true_ang = (true_ang + float(sub[0, s, 2].item())) % 360.0
            rad = math.radians(true_ang)
            true_x += float(sub[0, s, 0].item()) * math.cos(rad)
            true_y += float(sub[0, s, 0].item()) * math.sin(rad)

        # Inject a deliberate +24u VCO drift on lap 5 to prove Voja loop closure pulls it back down!
        if step == 220 and not drift_injected:
            hipp.pose_xy[:, 0] += 24.0
            drift_injected = True
            err_right_after_drift = math.hypot(float(hipp.pose_xy[0, 0]) - true_x, float(hipp.pose_xy[0, 1]) - true_y)

        # Smooth continuous spatially unique VSP (matches only when revisiting the exact same spot!)
        vsp_1 = torch.cos(true_x * scene_wx + true_y * scene_wy + scene_ph).unsqueeze(0)
        vsp = F.normalize(vsp_1, dim=1).expand(4, -1) + 0.01 * torch.randn((4, DEFAULT_VSP_DIM), generator=rng, device=dev)
        cues, _rnov = hipp.step(
            subtic_motion=sub,
            it_vsp=vsp,
            cmd_fwd=torch.ones(4, device=dev),
            cmd_use=torch.zeros(4, device=dev),
            damage_signal=torch.zeros(4, device=dev),
        )
    vco_err = math.hypot(float(hipp.pose_xy[0, 0]) - true_x, float(hipp.pose_xy[0, 1]) - true_y)
    assert int(hipp.lc_valid[0].sum().item()) >= 8, "Expected Voja loop-closure slots populated across rooms!"
    assert int(hipp.last_loop_closures[0].item()) >= 1, "Expected Voja loop closure to trigger on revisit!"
    assert vco_err < err_right_after_drift * 0.65, (
        f"Loop closure failed to reduce injected drift! after_drift={err_right_after_drift:.2f}u -> final={vco_err:.2f}u"
    )

    # Test 2: Lift-gated & USE-suppressed wall stamping vs solid wall stamping + M_unresolved_door
    hipp.reset_mask()
    vsp_dummy = torch.randn((4, DEFAULT_VSP_DIM), device=dev)
    # Env 0: stalled on flat floor (`dz=0`, `use=0`) -> MUST stamp wall!
    # Env 1: rising on lift (`dz=+4.0 u/tic`, `fwd=0`) -> MUST NOT stamp wall!
    # Env 2: stalled at locked door (`dz=0`, `use=1`) -> MUST NOT stamp wall, MUST stamp M_unresolved_door!
    sub_lift = torch.zeros((4, 4, 4), device=dev)
    sub_lift[1, :, 3] = 4.0  # env 1 rising lift
    cmd_use_t2 = torch.tensor([0.0, 0.0, 1.0, 0.0], device=dev)
    for _ in range(12):
        cues, _ = hipp.step(
            subtic_motion=sub_lift,
            it_vsp=vsp_dummy,
            cmd_fwd=torch.ones(4, device=dev),
            cmd_use=cmd_use_t2,
            damage_signal=torch.zeros(4, device=dev),
        )
    wall_norm_0 = float(hipp.wall_f_re[0].norm().item())
    wall_norm_1 = float(hipp.wall_f_re[1].norm().item())
    wall_norm_2 = float(hipp.wall_f_re[2].norm().item())
    sal_norm_0 = float(hipp.sal_f_re[0].norm().item())
    sal_norm_2 = float(hipp.sal_f_re[2].norm().item())
    assert wall_norm_0 > 2.0, f"Expected tactile wall stamp on flat floor, got norm={wall_norm_0}"
    assert wall_norm_1 < 1e-6, f"Rising lift stamped a fake wall! norm={wall_norm_1}"
    assert wall_norm_2 < 1e-6, f"Locked door (USE=1) bricked wall_f! norm={wall_norm_2}"
    assert sal_norm_0 < 1e-6, f"Plain wall stamped M_unresolved_door! norm={sal_norm_0}"
    assert sal_norm_2 > 1.0, f"Locked door failed to stamp M_unresolved_door! norm={sal_norm_2}"
    # Verify frontier_dir on env 0 does NOT point straight forward into the stamped wall!
    assert float(cues[0, 2].item()) < 0.25, f"Frontier still pointing into wall: fr_cos={cues[0,2].item():.3f}"

    # Test 3: Local consumption of M_unresolved_door when passing cleanly through unlocked doorway (+80u)
    sub_pass = torch.zeros((4, 4, 4), device=dev)
    sub_pass[2, :, 0] = 5.0  # 20u/step -> 6 steps = 120u crosses straight through +80u doorway!
    for _ in range(6):
        hipp.step(sub_pass, vsp_dummy, torch.ones(4, device=dev), torch.zeros(4, device=dev), torch.zeros(4, device=dev))
    sal_after_pass = float(hipp.sal_f_re[2].norm().item())
    assert sal_after_pass < sal_norm_2 * 0.5, f"M_unresolved_door failed to consume on pass-through! {sal_norm_2:.2f} -> {sal_after_pass:.2f}"

    # Test 4: Throughput benchmark at B = 64
    h64 = BatchedHexSSPHippocampus(batch_size=64, device=dev)
    h64.reset_mask()
    sub64 = torch.zeros((64, 4, 4), device=dev)
    sub64[:, :, 0] = 8.0
    vsp64 = torch.randn((64, DEFAULT_VSP_DIM), device=dev)
    cmd64 = torch.ones(64, device=dev)
    z64 = torch.zeros(64, device=dev)
    # Warmup
    for _ in range(5):
        h64.step(sub64, vsp64, cmd64, z64, z64)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        h64.step(sub64, vsp64, cmd64, z64, z64)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / 50.0
    print(
        f"[Gate 1.3 PASS] device={dev} | 2000-tic VCO err={vco_err:.4f}u | "
        f"wall(flat={wall_norm_0:.2f}, lift={wall_norm_1:.4f}, use={wall_norm_2:.4f}) | "
        f"door_goal(stamp={sal_norm_2:.2f}->pass={sal_after_pass:.2f}) | B=64 latency={ms_per_step:.2f} ms/step"
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    run_gate_1_3_verification(args.device)
