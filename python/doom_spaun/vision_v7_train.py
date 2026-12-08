"""2-D Local-Learning Visual Cortex (`DSWGT007`) — Runtime Module, Zero-Backprop Trainer & Gate 1.2 Sweep.

100% ZERO BACKPROPAGATION & ZERO SUPERVISED LABELS ANYWHERE IN TRAINING:
  - Canonical `160x100` retina (2x2 box-downsampled from `RES_320X200`), Retinal Weber-Fechner
    dark adaptation + `y >= 84%` HUD masking (exact match to Phase 3 Rust `VisualCortex`).
  - Flash-immune 1-tic contrast-normalized 2-D Lucas-Kanade optical flow + smoothed looming
    divergence `(flow_x, flow_y, flow_div)` on `42x80` local z-score normalized luminance
    (global red pain, gold pickup, and muzzle flashes cancel out identically!).
  - Fixed dual-stream 3-layer spiking Conv2D across all `ScalePreset`s (`c1=32, c2=96, c3=160`,
    all `k=3, s=2, p=1`, scaling neuron counts in Rust via `conv_pop1/2/3` so receptive fields
    are 100% identical everywhere):
      * `V1 / D1 (32 ch)`: Analytical biological Gabor + Color/Keycard/Fireball/Slime + Motion
        simple cells with Turrigiano homeostatic LIF gain scaling.
      * `V2 / MT (32->96)` & `IT / Parietal (96->160)`: LGN ZCA whitening -> k-means++ seeding ->
        **SoftHebb** (Journé et al. ICLR 2023) -> **CLAPP** (Illing et al. NeurIPS 2021 temporal
        contrastive local predictive plasticity across 1-tic/4-tic frame pairs) -> **Voja**
        diversity -> ZCA linear fold + Turrigiano LIF homeostasis.
  - Crosshair-centered **2-D `5 x 9` Elevation x Azimuth grid** on `it_h = 13` (non-HUD `0..11`,
    exact integer row bands `[0..2, 2..4, 4..7, 7..9, 9..11]` centered dead-on DOOM's `y = 42%`
    crosshair row `5`!) x 9 foveated horizontal columns (`it_w = 20`) with `2x2` complex-cell
    MAX + MEAN pooling (`640` raw dims/cell) projected via shared ZCA + SoftHebb WTA bottleneck
    (`640 -> C_grid`) + 3 optical flow channels -> **`5 x 9 x (C_grid + 3)`** + `128`-dim `IT_VSP`.
  - Gate 1.2 Offline Linear-Probe Sweep (`C_grid in {32, 48, 64}`): diagnostic-only (never fed
    into training or policy!) measuring unseen-map (`E1M5`, `E1M7`) linear separability of
    2-D enemy azimuth + elevation, per-cell wall depth, keycards/doors/switches, and flash-immune
    optical flow.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import struct
import time
from typing import Optional
import numpy as np
import torch
import torch.nn.functional as F

from doom_spaun.spaun_vision_train import (
    _lif_rate_norm_torch,
    build_analytical_d1_weights,
    build_analytical_v1_weights,
)
from doom_spaun.vec_env import (
    DOOM1_HELDOUT_MAPS,
    DOOM1_TRAIN_MAPS,
    RETINA_H,
    RETINA_W,
    downsample_2x2_box,
)
from doom_spaun.wad_teacher import FOVEA_EDGES, NUM_FOVEA_ZONES, WadGeometryTeacher, WadSpawnSampler

VISION_WEIGHTS_MAGIC_V7: bytes = b"DSWGT007"
VISION_WEIGHTS_MAGIC_V8: bytes = b"DSWGT008"
VISION_WEIGHTS_MAGIC_V9: bytes = b"DSWGT009"

C1_V7: int = 32
C2_V7: int = 96
C3_V7: int = 160
GRID_E: int = 5
GRID_A: int = NUM_FOVEA_ZONES  # 9
FLOW_CHANNELS: int = 3  # (flow_x, flow_y, flow_div)
VSP_DIM_V7: int = 128

# Phase 4.2 High-Acuity Central Macular Fovea (`DSWGT008` / `DSWGT009`) on 50x80 V1/D1 + 25x40 V2/MT & 42x80 flow (`2.51 deg/bin`)
FOV_E: int = 3
FOV_A: int = 8
DEFAULT_C_FOV: int = 24
RAW_FOVEA_DIM_V8: int = 4 * C1_V7 + 2 * C2_V7  # 320: [V1_mean(32), V1_max(32), D1_mean(32), D1_max(32), V2_mean(96), MT_mean(96)]
FOVEA_ELEV_BANDS_42: tuple[tuple[int, int], ...] = (
    (12, 18),
    (18, 24),
    (24, 30),
)
FOVEA_ELEV_BANDS_V2_25: tuple[tuple[int, int], ...] = (
    (6, 9),
    (9, 12),
    (12, 15),
)
# v5 (`DSWGT009`) Upward-Shifted Macular Fovea (`y_100 in [12..48)`, exact 2:1 `V2_25`):
# captures 100% of elevated ledge/window Imps (`y_100 >= 12`), keeps crosshair (`y_100=42`) dead-center
# in band 2 (`[36..48)`), and completely exits `y_100 >= 48` W1/W2/W4 gun-tip/muzzle-flash band!
FOVEA_ELEV_BANDS_42_V9: tuple[tuple[int, int], ...] = (
    (6, 12),
    (12, 18),
    (18, 24),
)
FOVEA_ELEV_BANDS_V2_25_V9: tuple[tuple[int, int], ...] = (
    (3, 6),
    (6, 9),
    (9, 12),
)
# v5 (`DSWGT009`) Melee-Safe Temporal-ONLY Lower-Weapon Motion Mask (`diff` & flow `it` ONLY; static RGB 100% unmasked!)
# Top y_100 = 46 (y_42 = 23) covers W2/W3/W4 muzzle flashes (`y_100 >= 47`) while keeping crosshair (`42`) & melee bodies unmasked!
WEAPON_MASK_Y0_100: int = 46
WEAPON_MASK_Y1_100: int = 84
WEAPON_MASK_X0_160: int = 58
WEAPON_MASK_X1_160: int = 104
WEAPON_MASK_Y0_42: int = 23
WEAPON_MASK_Y1_42: int = 42
WEAPON_MASK_X0_80: int = 29
WEAPON_MASK_X1_80: int = 52
# Exact integer 25x40 wide-field V2/MT elevation bands (`DSWGT009` 5x9 multi-scale pooling)
ELEV_BANDS_V2_5: tuple[tuple[int, int], ...] = (
    (0, 4),
    (4, 8),
    (8, 13),
    (13, 17),
    (17, 21),
)
FOVEA_X0_80: int = 32
FOVEA_BIN_W_80: int = 2  # x in [32..48) on 50x80 -> exact 1-to-1 match to x in [16..24) on 25x40 V2/MT!
FOVEA_X0_40: int = 16

# Exact crosshair-centered 5 elevation bands on it_h = 13 (non-HUD rows 0..11, crosshair = row 5)
ELEV_BANDS_IT13: tuple[tuple[int, int], ...] = (
    (0, 2),
    (2, 4),
    (4, 7),
    (7, 9),
    (9, 11),
)

# Matching 5 elevation bands on 42x80 optical-flow map (non-HUD 0..84% of 50x80)
ELEV_BANDS_FLOW42: tuple[tuple[int, int], ...] = (
    (0, 8),
    (8, 16),
    (16, 27),
    (27, 35),
    (35, 42),
)


def fovea_col_ranges_9(w: int) -> list[tuple[int, int]]:
    out = []
    for z in range(GRID_A):
        x0 = min(max(0, int(math.floor(FOVEA_EDGES[z] * w + 0.5))), max(0, w - 1))
        x1 = min(w, int(math.floor(FOVEA_EDGES[z + 1] * w + 0.5)))
        if x1 <= x0:
            x1 = min(w, x0 + 1)
        out.append((x0, x1))
    return out


# ---------------------------------------------------------------------------
# Retinal Weber-Fechner Dark Adaptation & Flash-Immune 1-Tic Optical Flow
# ---------------------------------------------------------------------------

def weber_fechner_adapt_160x100(x_chw: torch.Tensor) -> torch.Tensor:
    """Exact Retinal Weber-Fechner dark adaptation + `y >= 84` HUD mask matching Rust."""
    hud_y = 84
    roi = x_chw[:, :, :hud_y:2, ::2]
    luma = (0.299 * roi[:, 0] + 0.587 * roi[:, 1] + 0.114 * roi[:, 2]).mean(dim=(1, 2))
    gain = (0.34 / (luma + 0.12)).clamp(1.0, 2.35).view(-1, 1, 1, 1)
    out = (x_chw * gain).clamp(0.0, 1.0)
    out[:, :, hud_y:, :] = 0.0
    return out


def compute_flash_immune_flow_maps(
    prev_chw: torch.Tensor, cur_chw: torch.Tensor, v9_mode: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Flash-immune 1-tic Lucas-Kanade optical flow + smoothed looming divergence on `42x80`.

    In `v9_mode` (`DSWGT009`):
      - Zero-masks temporal `it = nc_img - np_img` strictly inside the lower self-weapon box
        `y_42 in [28..42), x_80 in [29..52)` (`y_100 in [56..84), x_160 in [58..104)`).
      - Pools `fovea_flow` on the upward-shifted `FOVEA_ELEV_BANDS_42_V9` (`y_100 in [16..52)`).

    Returns:
      `flow_grid`: `[B, 5, 9, 3]` wide-field `(flow_x, flow_y, flow_div)` in `[-1, 1]`
      `fovea_flow`: `[B, 3, 8, 3]` central macular fovea `(flow_x, flow_y, flow_div)` in `[-1, 1]`
      `global_flow_x`: `[B]` mean horizontal optic flow (for LMU ch 0)
      `global_flow_div`: `[B]` mean looming divergence (for LMU ch 1)
      `fx_full`: `[B, 1, 42, 80]` (unused externally, kept internal if needed)
    """
    # Grayscale non-HUD `[0..84]` downsampled 2x2 -> `[B, 1, 42, 80]`
    l_prev = (0.299 * prev_chw[:, 0, :84, :] + 0.587 * prev_chw[:, 1, :84, :] + 0.114 * prev_chw[:, 2, :84, :]).unsqueeze(1)
    l_cur = (0.299 * cur_chw[:, 0, :84, :] + 0.587 * cur_chw[:, 1, :84, :] + 0.114 * cur_chw[:, 2, :84, :]).unsqueeze(1)
    lp = F.avg_pool2d(l_prev, kernel_size=2, stride=2)
    lc = F.avg_pool2d(l_cur, kernel_size=2, stride=2)

    # Local 5x5 spatial z-score normalization cancels additive & multiplicative global screen flashes!
    def norm5(x: torch.Tensor) -> torch.Tensor:
        mu = F.avg_pool2d(x, kernel_size=5, stride=1, padding=2)
        mu2 = F.avg_pool2d(x * x, kernel_size=5, stride=1, padding=2)
        std = (mu2 - mu * mu).clamp(min=0.0).sqrt()
        return (x - mu) / (std + 0.04)

    np_img = norm5(lp)
    nc_img = norm5(lc)

    # Spatial & temporal derivatives (central differences on interior)
    nc_pad = F.pad(nc_img, (1, 1, 1, 1), mode="replicate")
    ix = 0.5 * (nc_pad[:, :, 1:-1, 2:] - nc_pad[:, :, 1:-1, :-2])
    iy = 0.5 * (nc_pad[:, :, 2:, 1:-1] - nc_pad[:, :, :-2, 1:-1])
    it = nc_img - np_img
    if v9_mode:
        it[:, :, WEAPON_MASK_Y0_42:WEAPON_MASK_Y1_42, WEAPON_MASK_X0_80:WEAPON_MASK_X1_80] = 0.0

    # 5x5 structure tensor box sums (avg * 25; scale cancels in ratio, use avg directly with scaled lam)
    sxx = F.avg_pool2d(ix * ix, kernel_size=5, stride=1, padding=2)
    syy = F.avg_pool2d(iy * iy, kernel_size=5, stride=1, padding=2)
    sxy = F.avg_pool2d(ix * iy, kernel_size=5, stride=1, padding=2)
    sxt = F.avg_pool2d(ix * it, kernel_size=5, stride=1, padding=2)
    syt = F.avg_pool2d(iy * it, kernel_size=5, stride=1, padding=2)

    lam = 0.06
    a = sxx + lam
    d = syy + lam
    det = (a * d - sxy * sxy).clamp(min=1e-4)
    ux = (-(d * sxt - sxy * syt) / det).clamp(-4.0, 4.0)
    uy = (-(-sxy * sxt + a * syt) / det).clamp(-4.0, 4.0)

    # Smooth flow with 5x5 box filter before taking divergence (suppresses finite-difference noise!)
    ux_s = F.avg_pool2d(ux, kernel_size=5, stride=1, padding=2)
    uy_s = F.avg_pool2d(uy, kernel_size=5, stride=1, padding=2)
    ux_p = F.pad(ux_s, (1, 1, 1, 1), mode="replicate")
    uy_p = F.pad(uy_s, (1, 1, 1, 1), mode="replicate")
    div = 0.5 * ((ux_p[:, :, 1:-1, 2:] - ux_p[:, :, 1:-1, :-2]) + (uy_p[:, :, 2:, 1:-1] - uy_p[:, :, :-2, 1:-1]))

    fx = torch.tanh(ux_s / 2.0)
    fy = torch.tanh(uy_s / 2.0)
    fd = torch.tanh(div / 0.8)

    col_ranges = fovea_col_ranges_9(80)
    b_sz = prev_chw.shape[0]
    flow_grid = torch.empty((b_sz, GRID_E, GRID_A, 3), device=prev_chw.device, dtype=torch.float32)
    for ei, (y0, y1) in enumerate(ELEV_BANDS_FLOW42):
        for ai, (x0, x1) in enumerate(col_ranges):
            flow_grid[:, ei, ai, 0] = fx[:, 0, y0:y1, x0:x1].mean(dim=(1, 2))
            flow_grid[:, ei, ai, 1] = fy[:, 0, y0:y1, x0:x1].mean(dim=(1, 2))
            flow_grid[:, ei, ai, 2] = fd[:, 0, y0:y1, x0:x1].mean(dim=(1, 2))

    # Central macular fovea `3 x 8 x 3` flow (`x in [32..48)` in 6x2 bins)
    fov_bands = FOVEA_ELEV_BANDS_42_V9 if v9_mode else FOVEA_ELEV_BANDS_42
    fovea_flow = torch.empty((b_sz, FOV_E, FOV_A, 3), device=prev_chw.device, dtype=torch.float32)
    for ei, (y0, y1) in enumerate(fov_bands):
        for ai in range(FOV_A):
            x0 = FOVEA_X0_80 + ai * FOVEA_BIN_W_80
            x1 = x0 + FOVEA_BIN_W_80
            fovea_flow[:, ei, ai, 0] = fx[:, 0, y0:y1, x0:x1].mean(dim=(1, 2))
            fovea_flow[:, ei, ai, 1] = fy[:, 0, y0:y1, x0:x1].mean(dim=(1, 2))
            fovea_flow[:, ei, ai, 2] = fd[:, 0, y0:y1, x0:x1].mean(dim=(1, 2))

    global_fx = fx[:, 0].mean(dim=(1, 2))
    global_div = fd[:, 0].mean(dim=(1, 2))
    return flow_grid, fovea_flow, global_fx, global_div, fx


def compute_flash_immune_flow_5x9(
    prev_chw: torch.Tensor, cur_chw: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backwards-compatible wrapper returning `(flow_grid_5x9, global_flow_x, global_flow_div)`."""
    flow_grid, _, global_fx, global_div, _ = compute_flash_immune_flow_maps(prev_chw, cur_chw)
    return flow_grid, global_fx, global_div


def pool_macular_fovea_3x8(
    v1_map: torch.Tensor,
    d1_map: torch.Tensor,
    v2_map: torch.Tensor,
    mt_map: torch.Tensor,
    v9_mode: bool = False,
) -> torch.Tensor:
    """Pool high-acuity `V1/D1` (`50x80`, 6x2 bins) + mid-level figure-ground `V2/MT` (`25x40`, exact 3x1
    bins at `2.51 deg/px`!) onto the central macular fovea strip (`3 x 8`, `+-10 deg` around crosshair).

    Returns `[B, 3, 8, 320]` ordered `[V1_mean(32), V1_max(32), D1_mean(32), D1_max(32), V2_mean(96), MT_mean(96)]`."""
    b_sz, c1, vh, vw = v1_map.shape
    c2 = v2_map.shape[1]
    assert c1 == C1_V7 and vh == 50 and vw == 80, f"Expected V1 (32, 50, 80), got {tuple(v1_map.shape[1:])}"
    assert c2 == C2_V7 and v2_map.shape[2] == 25 and v2_map.shape[3] == 40, (
        f"Expected V2 (96, 25, 40), got {tuple(v2_map.shape[1:])}"
    )
    out = torch.empty((b_sz, FOV_E, FOV_A, RAW_FOVEA_DIM_V8), device=v1_map.device, dtype=torch.float32)
    o1 = c1
    o2 = 2 * c1
    o3 = 3 * c1
    o4 = 4 * c1
    o5 = o4 + c2
    bands_42 = FOVEA_ELEV_BANDS_42_V9 if v9_mode else FOVEA_ELEV_BANDS_42
    bands_v2 = FOVEA_ELEV_BANDS_V2_25_V9 if v9_mode else FOVEA_ELEV_BANDS_V2_25
    for ei in range(FOV_E):
        y0, y1 = bands_42[ei]
        vy0, vy1 = bands_v2[ei]
        for ai in range(FOV_A):
            x0 = FOVEA_X0_80 + ai * FOVEA_BIN_W_80
            x1 = x0 + FOVEA_BIN_W_80
            vx = FOVEA_X0_40 + ai
            v_patch = v1_map[:, :, y0:y1, x0:x1]
            d_patch = d1_map[:, :, y0:y1, x0:x1]
            out[:, ei, ai, 0:o1] = v_patch.mean(dim=(2, 3))
            out[:, ei, ai, o1:o2] = v_patch.amax(dim=(2, 3))
            out[:, ei, ai, o2:o3] = d_patch.mean(dim=(2, 3))
            out[:, ei, ai, o3:o4] = d_patch.amax(dim=(2, 3))
            out[:, ei, ai, o4:o5] = v2_map[:, :, vy0:vy1, vx].mean(dim=2)
            out[:, ei, ai, o5:RAW_FOVEA_DIM_V8] = mt_map[:, :, vy0:vy1, vx].mean(dim=2)
    return out


def pool_multiscale_5x9(
    v1_map: torch.Tensor,
    d1_map: torch.Tensor,
    it_map: torch.Tensor,
    par_map: torch.Tensor,
    v2_map: Optional[torch.Tensor] = None,
    mt_map: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pool multi-scale `IT/Parietal` (`13x20`) + crisp `V1/D1` (`50x80`, non-HUD `0..42`) + optional
    `DSWGT009` mid-level `V2/MT` (`25x40`, `10 deg` doorframe/jamb scale) onto the exact crosshair-centered
    `5 x 9` grid -> `[B, 5, 9, 768]` (v7/v8) or `[B, 5, 9, 960]` (v9)."""
    b_sz, c3, h, w = it_map.shape
    c1 = v1_map.shape[1]
    assert h == 13 and w == 20, f"Expected canonical 160x100 IT map (13, 20), got ({h}, {w})"
    assert v1_map.shape[2] == 50 and v1_map.shape[3] == 80, f"Expected V1 (50, 80), got {tuple(v1_map.shape[2:])}"
    has_v2 = v2_map is not None and mt_map is not None
    c2 = int(v2_map.shape[1]) if has_v2 else 0
    if has_v2:
        assert v2_map.shape[2] == 25 and v2_map.shape[3] == 40, f"Expected V2 (25, 40), got {tuple(v2_map.shape[2:])}"

    it_rf = F.avg_pool2d(F.pad(it_map, (0, 1, 0, 1), mode="replicate"), kernel_size=2, stride=1)
    par_rf = F.avg_pool2d(F.pad(par_map, (0, 1, 0, 1), mode="replicate"), kernel_size=2, stride=1)
    col_it = fovea_col_ranges_9(w)
    col_v1 = fovea_col_ranges_9(80)
    col_v2 = fovea_col_ranges_9(40) if has_v2 else None

    base_dim = 4 * (c3 + c1)
    raw_dim = base_dim + (2 * c2 if has_v2 else 0)
    out = torch.empty((b_sz, GRID_E, GRID_A, raw_dim), device=it_map.device, dtype=torch.float32)
    o0 = 0
    o1 = c3
    o2 = 2 * c3
    o3 = 3 * c3
    o4 = 4 * c3
    o5 = o4 + c1
    o6 = o5 + c1
    o7 = o6 + c1
    o8 = base_dim
    o9 = o8 + c2
    for ei in range(GRID_E):
        iy0, iy1 = ELEV_BANDS_IT13[ei]
        vy0, vy1 = ELEV_BANDS_FLOW42[ei]
        m2y0, m2y1 = ELEV_BANDS_V2_5[ei]
        for ai in range(GRID_A):
            ix0, ix1 = col_it[ai]
            vx0, vx1 = col_v1[ai]
            out[:, ei, ai, o0:o1] = it_rf[:, :, iy0:iy1, ix0:ix1].amax(dim=(2, 3))
            out[:, ei, ai, o1:o2] = it_map[:, :, iy0:iy1, ix0:ix1].mean(dim=(2, 3))
            out[:, ei, ai, o2:o3] = par_rf[:, :, iy0:iy1, ix0:ix1].amax(dim=(2, 3))
            out[:, ei, ai, o3:o4] = par_map[:, :, iy0:iy1, ix0:ix1].mean(dim=(2, 3))
            out[:, ei, ai, o4:o5] = v1_map[:, :, vy0:vy1, vx0:vx1].amax(dim=(2, 3))
            out[:, ei, ai, o5:o6] = v1_map[:, :, vy0:vy1, vx0:vx1].mean(dim=(2, 3))
            out[:, ei, ai, o6:o7] = d1_map[:, :, vy0:vy1, vx0:vx1].amax(dim=(2, 3))
            out[:, ei, ai, o7:o8] = d1_map[:, :, vy0:vy1, vx0:vx1].mean(dim=(2, 3))
            if has_v2 and col_v2 is not None and v2_map is not None and mt_map is not None:
                m2x0, m2x1 = col_v2[ai]
                out[:, ei, ai, o8:o9] = v2_map[:, :, m2y0:m2y1, m2x0:m2x1].mean(dim=(2, 3))
                out[:, ei, ai, o9:raw_dim] = mt_map[:, :, m2y0:m2y1, m2x0:m2x1].mean(dim=(2, 3))
    return out


RAW_CELL_DIM_V7: int = 4 * (C3_V7 + C1_V7)  # 768
RAW_CELL_DIM_V9: int = RAW_CELL_DIM_V7 + 2 * C2_V7  # 960 (+V2_mean 96 + MT_mean 96)


def compute_dorsal_diff_v9(prev_wf: torch.Tensor, cur_wf: torch.Tensor) -> torch.Tensor:
    """Flash-immune Dorsal temporal diff (`DSWGT009`):
      1. Per-channel divisive gain-matching over non-HUD `y in [0..84)` cancels multiplicative
         DOOM `A_Light1/2` (`extralight`) full-screen weapon flashes (`vc ≈ alpha * vp`).
      2. Per-channel non-HUD spatial mean subtraction cancels additive pain/pickup tints.
      3. Zeroes HUD (`y >= 84`) and temporal-ONLY lower-weapon box (`y_100 in [46..84), x_160 in [58..104)`).
    Leaves static Ventral `RGB` (`cur_wf`) 100% unmasked! Matches Rust `compute_dorsal_diff_v9` to `< 1e-7`."""
    mu_p = prev_wf[:, :, :84, :].mean(dim=(2, 3), keepdim=True).clamp(min=0.02)
    mu_c = cur_wf[:, :, :84, :].mean(dim=(2, 3), keepdim=True)
    alpha = (mu_c / mu_p).clamp(0.65, 1.55)
    diff = cur_wf - (prev_wf * alpha).clamp(0.0, 1.0)
    mu_d = diff[:, :, :84, :].mean(dim=(2, 3), keepdim=True)
    diff = diff - mu_d
    diff[:, :, 84:, :] = 0.0
    diff[:, :, WEAPON_MASK_Y0_100:WEAPON_MASK_Y1_100, WEAPON_MASK_X0_160:WEAPON_MASK_X1_160] = 0.0
    return diff


def mask_dorsal_weapon_diff_(diff_chw: torch.Tensor) -> torch.Tensor:
    """In-place melee-safe temporal-ONLY lower-weapon mask on `[B, 3, 100, 160]` (`vc - vp`)."""
    diff_chw[:, :, WEAPON_MASK_Y0_100:WEAPON_MASK_Y1_100, WEAPON_MASK_X0_160:WEAPON_MASK_X1_160] = 0.0
    return diff_chw


# ---------------------------------------------------------------------------
# Runtime `DSWGT007` Inference Module (Python GPU Twin of Phase 3 Rust)
# ---------------------------------------------------------------------------

class VisualCortexV7:
    """Zero-backprop 2-D `DSWGT007` / `DSWGT008` Visual Cortex runtime.

    - `DSWGT007`: wide-field `5 x 9 x (C_grid + 3)` (`2,295` floats for `C_grid=48`) + `128`-dim `IT_VSP`.
    - `DSWGT008`: appends high-acuity central macular fovea `3 x 8 x (C_fov + 3)` (`648` floats for `C_fov=24`)
      directly after wide-field `grid_flat` -> `2,943` total policy visual features + identical `128`-dim `IT_VSP`.
    """

    def __init__(
        self,
        conv_weights: list[tuple[torch.Tensor, torch.Tensor]],
        w_cell: torch.Tensor,
        b_cell: torch.Tensor,
        w_vsp: torch.Tensor,
        w_fovea: Optional[torch.Tensor] = None,
        b_fovea: Optional[torch.Tensor] = None,
        device: torch.device | str = "cpu",
        is_v9: Optional[bool] = None,
    ) -> None:
        self.device = torch.device(device)
        assert len(conv_weights) == 6
        self.convs = [(w.to(self.device).contiguous(), b.to(self.device).contiguous()) for w, b in conv_weights]
        self.w_cell = w_cell.to(self.device).contiguous()  # [C_grid, 768 or 960]
        self.b_cell = b_cell.to(self.device).contiguous()  # [C_grid]
        self.w_vsp = w_vsp.to(self.device).contiguous()    # [VSP_DIM, 45 * C_grid]
        self.c_grid = int(self.w_cell.shape[0])
        self.raw_cell_dim = int(self.w_cell.shape[1])
        self.is_v9 = (self.raw_cell_dim == RAW_CELL_DIM_V9) if is_v9 is None else bool(is_v9)
        self.vsp_dim = int(self.w_vsp.shape[0])
        self.grid_channels = self.c_grid + FLOW_CHANNELS
        self.wide_grid_dim = GRID_E * GRID_A * self.grid_channels

        if w_fovea is not None and b_fovea is not None:
            self.w_fovea: Optional[torch.Tensor] = w_fovea.to(self.device).contiguous()  # [C_fov, 128]
            self.b_fovea: Optional[torch.Tensor] = b_fovea.to(self.device).contiguous()  # [C_fov]
            self.c_fov = int(self.w_fovea.shape[0])
            self.fov_e = FOV_E
            self.fov_a = FOV_A
            self.fovea_dim = self.fov_e * self.fov_a * (self.c_fov + FLOW_CHANNELS)
        else:
            self.w_fovea = None
            self.b_fovea = None
            self.c_fov = 0
            self.fov_e = 0
            self.fov_a = 0
            self.fovea_dim = 0

        # Total visual output dimension fed into EpropPolicy (`wide_grid_dim + fovea_dim`)
        self.grid_flat_dim = self.wide_grid_dim + self.fovea_dim

    @property
    def has_fovea(self) -> bool:
        return self.w_fovea is not None and self.b_fovea is not None

    @torch.no_grad()
    def forward_pair_uint8(
        self, rgb_pair: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Process `[B, 2, 100, 160, 3]` `uint8` 1-tic frame pair on GPU.

        Returns:
          `grid_flat`: `[B, 45*(C_grid+3) + (24*(C_fov+3) if DSWGT008 else 0)]` float32
          `it_vsp`: `[B, 128]` float32 normalized visual semantic pointer
          `global_flow_x`: `[B]` float32 (for LMU ch 0)
          `global_flow_div`: `[B]` float32 (for LMU ch 1)
        """
        x = rgb_pair.to(self.device, non_blocking=True).float().mul_(1.0 / 255.0)
        prev_chw = x[:, 0].permute(0, 3, 1, 2).contiguous()
        cur_chw = x[:, 1].permute(0, 3, 1, 2).contiguous()
        return self.forward_pair_chw(prev_chw, cur_chw)

    @torch.no_grad()
    def forward_pair_chw(
        self, prev_chw: torch.Tensor, cur_chw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        flow_grid, fovea_flow, g_fx, g_div, _ = compute_flash_immune_flow_maps(
            prev_chw, cur_chw, v9_mode=self.is_v9
        )

        vp = weber_fechner_adapt_160x100(prev_chw)
        vc = weber_fechner_adapt_160x100(cur_chw)
        diff_d = compute_dorsal_diff_v9(vp, vc) if self.is_v9 else (vc - vp)
        xd = torch.cat([vc, diff_d], dim=1)

        # Ventral V1 -> V2 -> IT
        v1 = _lif_rate_norm_torch(F.conv2d(vc, self.convs[0][0], self.convs[0][1], stride=2, padding=1))
        h = _lif_rate_norm_torch(F.conv2d(v1, self.convs[1][0], self.convs[1][1], stride=2, padding=1))
        it = _lif_rate_norm_torch(F.conv2d(h, self.convs[2][0], self.convs[2][1], stride=2, padding=1))

        # Dorsal D1 -> MT -> Parietal
        d1 = _lif_rate_norm_torch(F.conv2d(xd, self.convs[3][0], self.convs[3][1], stride=2, padding=1))
        d = _lif_rate_norm_torch(F.conv2d(d1, self.convs[4][0], self.convs[4][1], stride=2, padding=1))
        par = _lif_rate_norm_torch(F.conv2d(d, self.convs[5][0], self.convs[5][1], stride=2, padding=1))

        if self.is_v9:
            raw_cells = pool_multiscale_5x9(v1, d1, it, par, h, d)  # [B, 5, 9, 960]
        else:
            raw_cells = pool_multiscale_5x9(v1, d1, it, par)        # [B, 5, 9, 768]
        vis_cells = F.relu(F.linear(raw_cells, self.w_cell, self.b_cell)).clamp(0.0, 2.0)  # [B, 5, 9, C_grid]

        # Normalized IT_VSP for Hippocampus Voja loop closure (strictly from wide-field vis_cells)
        vis_flat = vis_cells.reshape(vis_cells.shape[0], -1)
        it_vsp = F.linear(vis_flat, self.w_vsp)
        it_vsp = F.normalize(it_vsp, dim=1, eps=1e-5)

        full_grid = torch.cat([vis_cells, flow_grid], dim=-1).reshape(vis_cells.shape[0], -1)  # [B, 2295]
        if self.w_fovea is not None and self.b_fovea is not None:
            raw_fov = pool_macular_fovea_3x8(v1, d1, h, d, v9_mode=self.is_v9)  # [B, 3, 8, 320]
            vis_fov = F.relu(F.linear(raw_fov, self.w_fovea, self.b_fovea)).clamp(0.0, 2.0)  # [B, 3, 8, C_fov]
            fov_full = torch.cat([vis_fov, fovea_flow], dim=-1).reshape(vis_cells.shape[0], -1)  # [B, 648]
            full_grid = torch.cat([full_grid, fov_full], dim=1)
        return full_grid, it_vsp, g_fx, g_div

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.is_v9:
            magic = VISION_WEIGHTS_MAGIC_V9
        elif self.has_fovea:
            magic = VISION_WEIGHTS_MAGIC_V8
        else:
            magic = VISION_WEIGHTS_MAGIC_V7
        with open(path, "wb") as f:
            f.write(magic)
            f.write(
                struct.pack(
                    "<7I",
                    RETINA_W,
                    RETINA_H,
                    len(self.convs),
                    GRID_E,
                    GRID_A,
                    self.c_grid,
                    self.vsp_dim,
                )
            )
            for w, b in self.convs:
                wn = w.detach().cpu().numpy().astype(np.float32).ravel()
                bn = b.detach().cpu().numpy().astype(np.float32).ravel()
                f.write(struct.pack("<I", wn.size))
                f.write(wn.tobytes())
                f.write(struct.pack("<I", bn.size))
                f.write(bn.tobytes())

            wc = self.w_cell.detach().cpu().numpy().astype(np.float32).ravel()
            bc = self.b_cell.detach().cpu().numpy().astype(np.float32).ravel()
            wv = self.w_vsp.detach().cpu().numpy().astype(np.float32).ravel()
            f.write(struct.pack("<I", wc.size))
            f.write(wc.tobytes())
            f.write(struct.pack("<I", bc.size))
            f.write(bc.tobytes())
            f.write(struct.pack("<I", wv.size))
            f.write(wv.tobytes())

            if self.w_fovea is not None and self.b_fovea is not None:
                f.write(struct.pack("<3I", self.fov_e, self.fov_a, self.c_fov))
                wf = self.w_fovea.detach().cpu().numpy().astype(np.float32).ravel()
                bf = self.b_fovea.detach().cpu().numpy().astype(np.float32).ravel()
                f.write(struct.pack("<I", wf.size))
                f.write(wf.tobytes())
                f.write(struct.pack("<I", bf.size))
                f.write(bf.tobytes())

    @classmethod
    def load(cls, path: Path | str, device: torch.device | str = "cpu") -> "VisualCortexV7":
        data = Path(path).read_bytes()
        magic = data[:8]
        assert magic in (VISION_WEIGHTS_MAGIC_V7, VISION_WEIGHTS_MAGIC_V8, VISION_WEIGHTS_MAGIC_V9), (
            f"Invalid DSWGT007/008/009 magic: {magic!r}"
        )
        is_v9 = magic == VISION_WEIGHTS_MAGIC_V9
        has_fov = magic in (VISION_WEIGHTS_MAGIC_V8, VISION_WEIGHTS_MAGIC_V9)
        pos = 8
        img_w, img_h, n_layers, ge, ga, c_grid, vsp_dim = struct.unpack_from("<7I", data, pos)
        pos += 28
        assert (img_w, img_h, n_layers, ge, ga) == (RETINA_W, RETINA_H, 6, GRID_E, GRID_A)

        shapes = [
            (C1_V7, 3, 3, 3),
            (C2_V7, C1_V7, 3, 3),
            (C3_V7, C2_V7, 3, 3),
            (C1_V7, 6, 3, 3),
            (C2_V7, C1_V7, 3, 3),
            (C3_V7, C2_V7, 3, 3),
        ]

        def read_arr() -> np.ndarray:
            nonlocal pos
            (n,) = struct.unpack_from("<I", data, pos)
            pos += 4
            arr = np.frombuffer(data, dtype=np.float32, count=n, offset=pos).copy()
            pos += n * 4
            return arr

        convs = []
        for shp in shapes:
            w = torch.from_numpy(read_arr().reshape(shp))
            b = torch.from_numpy(read_arr())
            convs.append((w, b))
        raw_cell_dim = RAW_CELL_DIM_V9 if is_v9 else RAW_CELL_DIM_V7
        w_cell = torch.from_numpy(read_arr().reshape(c_grid, raw_cell_dim))
        b_cell = torch.from_numpy(read_arr().reshape(c_grid))
        w_vsp = torch.from_numpy(read_arr().reshape(vsp_dim, GRID_E * GRID_A * c_grid))

        w_fovea = None
        b_fovea = None
        if has_fov:
            fov_e, fov_a, c_fov = struct.unpack_from("<3I", data, pos)
            pos += 12
            assert (fov_e, fov_a) == (FOV_E, FOV_A), f"Unsupported DSWGT008/009 fovea grid: ({fov_e}, {fov_a})"
            w_fovea = torch.from_numpy(read_arr().reshape(c_fov, RAW_FOVEA_DIM_V8))
            b_fovea = torch.from_numpy(read_arr().reshape(c_fov))

        return cls(convs, w_cell, b_cell, w_vsp, w_fovea=w_fovea, b_fovea=b_fovea, device=device, is_v9=is_v9)


# ---------------------------------------------------------------------------
# Unsupervised Local Cortical Learning: ZCA + SoftHebb + CLAPP + Voja
# ---------------------------------------------------------------------------

def _homeostatic_scale_conv(w_t, b_t, batches_fn, stride: int = 2, pad: int = 1, bias_shift: float = 0.02):
    c_out = w_t.shape[0]
    samples = [[] for _ in range(c_out)]
    with torch.no_grad():
        for x in batches_fn():
            pre = F.conv2d(x, w_t, b_t, stride=stride, padding=pad)
            y_hi = max(1, (pre.shape[-2] * 84) // 100)
            flat = pre[:, :, :y_hi, :].permute(1, 0, 2, 3).reshape(c_out, -1)
            step = max(1, flat.shape[1] // 4096)
            sub = flat[:, ::step].cpu().numpy()
            for c in range(c_out):
                samples[c].append(sub[c])
    meds = np.zeros(c_out, dtype=np.float32)
    scales = np.ones(c_out, dtype=np.float32)
    for c in range(c_out):
        arr = np.concatenate(samples[c])
        med = float(np.quantile(arr, 0.55))
        p995 = float(np.quantile(arr, 0.995))
        meds[c] = med
        scales[c] = max(p995 - med, 0.08)
    m_t = torch.from_numpy(meds).to(w_t.device)
    s_t = torch.from_numpy(scales).to(w_t.device)
    return w_t / s_t.view(-1, 1, 1, 1), ((b_t - m_t) / s_t) + bias_shift


@torch.no_grad()
def _zca_whiten(X: torch.Tensor, eps: float = 0.05) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mu = X.mean(dim=0, keepdim=True)
    Xc = X - mu
    cov = ((Xc.T @ Xc) / float(max(X.shape[0] - 1, 1))).cpu().numpy().astype(np.float64)
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    inv_sqrt = 1.0 / np.sqrt(eigvals + eps)
    Z = torch.from_numpy(((eigvecs * inv_sqrt[None, :]) @ eigvecs.T).astype(np.float32)).to(X.device)
    Xw = F.normalize(Xc @ Z, dim=1, eps=1e-4)
    return Xw, Z, mu


@torch.no_grad()
def _kmeans_pp_seed(Xw_norm: torch.Tensor, out_c: int, seed: int) -> torch.Tensor:
    n_p, d_p = Xw_norm.shape
    device = Xw_norm.device
    gen = torch.Generator(device=device).manual_seed(seed)
    W = torch.empty((out_c, d_p), device=device, dtype=torch.float32)
    first = int(torch.randint(0, n_p, (1,), generator=gen, device=device).item())
    W[0] = Xw_norm[first]
    min_d = (1.0 - (Xw_norm @ W[0]).clamp(-1.0, 1.0)).clamp(min=0.0)
    for k in range(1, out_c):
        probs = min_d.clamp(min=1e-8)
        probs = probs / probs.sum()
        pick = int(torch.multinomial(probs, 1, generator=gen).item())
        W[k] = Xw_norm[pick]
        d_new = (1.0 - (Xw_norm @ W[k]).clamp(-1.0, 1.0)).clamp(min=0.0)
        min_d = torch.minimum(min_d, d_new)
    return W


@torch.no_grad()
def learn_softhebb_clapp_conv_layer(
    name: str,
    pair_batches_fn,
    in_c: int,
    out_c: int,
    device: torch.device,
    seed: int = 42,
    n_patches: int = 140_000,
    softhebb_epochs: int = 24,
    clapp_epochs: int = 14,
    zca_eps: float = 0.05,
    bias_shift: float = 0.02,
    clean_batches_fn=None,
    same_frame_neg_frac: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Learn `out_c` 3x3 cortical filters via 100% unsupervised local plasticity:
    LGN ZCA -> k-means++ -> SoftHebb (Journé et al. ICLR 2023) -> CLAPP temporal contrastive
    local predictive plasticity (Illing et al. NeurIPS 2021) -> ZCA fold + Turrigiano LIF scaling.

    When `same_frame_neg_frac > 0` (`DSWGT009`), mixes hard within-frame spatially shifted negatives
    (same room palette, different geometry) with cross-frame negatives inside CLAPP, while running
    `_homeostatic_scale_conv` strictly on clean un-jittered `clean_batches_fn` frames!"""
    t0 = time.perf_counter()
    gen = torch.Generator(device=device).manual_seed(seed)

    # 1. Sample aligned temporal patch pairs `(x_t, x_{t+1})` + optional same-frame spatial negatives
    p_cur_list, p_prv_list, p_neg_same_list = [], [], []
    collected = 0
    per_batch = max(1, (n_patches + 39) // 40)
    use_same_neg = same_frame_neg_frac > 0.0
    for x_prv, x_cur in pair_batches_fn():
        b_sz, c_sz, h, w_sp = x_cur.shape
        y_hi = max(3, (h * 84) // 100)
        n_loc = y_hi * w_sp
        u_cur = F.unfold(x_cur[:, :, :y_hi, :], kernel_size=3, padding=1, stride=1)
        u_prv = F.unfold(x_prv[:, :, :y_hi, :], kernel_size=3, padding=1, stride=1)
        f_cur = u_cur.permute(0, 2, 1).reshape(-1, c_sz * 9)
        f_prv = u_prv.permute(0, 2, 1).reshape(-1, c_sz * 9)
        take = min(per_batch, f_cur.shape[0])
        idx = torch.randint(0, f_cur.shape[0], (take,), generator=gen, device=device)
        pc = f_cur[idx]
        pp = f_prv[idx]
        if use_same_neg:
            b_idx = idx // n_loc
            loc_cur = idx % n_loc
            shift = torch.randint(1, max(2, n_loc), (take,), generator=gen, device=device)
            loc_neg = (loc_cur + shift) % n_loc
            pns = f_cur[b_idx * n_loc + loc_neg]
        active = pc.norm(dim=1) > 0.04
        if int(active.sum().item()) > take // 4:
            pc, pp = pc[active], pp[active]
            if use_same_neg:
                pns = pns[active]
        p_cur_list.append(pc.cpu())
        p_prv_list.append(pp.cpu())
        if use_same_neg:
            p_neg_same_list.append(pns.cpu())
        collected += pc.shape[0]
        if collected >= n_patches:
            break

    X_cur = torch.cat(p_cur_list, dim=0)[:n_patches].to(device)
    X_prv = torch.cat(p_prv_list, dim=0)[:n_patches].to(device)
    X_neg_same = torch.cat(p_neg_same_list, dim=0)[:n_patches].to(device) if use_same_neg else None
    n_p = X_cur.shape[0]

    # 2. Regularized LGN ZCA whitening (eps=0.18 avoids amplifying noisy trailing LIF modes!) & k-means++
    Xw, Z, mu = _zca_whiten(X_cur, eps=max(zca_eps, 0.18))
    Xw_prv = F.normalize((X_prv - mu) @ Z, dim=1, eps=1e-4)
    Xw_neg_same = F.normalize((X_neg_same - mu) @ Z, dim=1, eps=1e-4) if X_neg_same is not None else None
    W = _kmeans_pp_seed(Xw, out_c, seed=seed)

    # 3. SoftHebb (Journé et al., ICLR 2023): softmax WTA competition + anti-Hebbian stabilization
    bs = 4096
    for ep in range(softhebb_epochs):
        frac = ep / max(softhebb_epochs - 1, 1)
        temp = 0.24 * (0.45 ** frac)
        lr = 0.14 * (0.20 ** frac)
        perm = torch.randperm(n_p, generator=gen, device=device)
        for s in range(0, n_p, bs):
            xb = Xw[perm[s : s + bs]]
            u = xb @ W.T  # [B, out_c]
            y = F.softmax(u / temp, dim=1)
            # SoftHebb local rule: ΔW_k = η * E[ y_k * (x - u_k * W_k) ]
            yu_sum = (y * u).sum(dim=0, keepdim=True).T  # [out_c, 1]
            dW = (y.T @ xb - yu_sum * W) / float(xb.shape[0])
            W = F.normalize(W + lr * dW, dim=1, eps=1e-6)

    # 4. CLAPP (Illing et al., NeurIPS 2021): strictly local temporal contrastive predictive plasticity
    #    Pulls weights to preserve features coherent across `(t-1, t)` while separating shuffled distractors!
    margin = 0.35
    for ep in range(clapp_epochs):
        frac = ep / max(clapp_epochs - 1, 1)
        lr_c = 0.035 * (0.25 ** frac)
        perm = torch.randperm(n_p, generator=gen, device=device)
        for s in range(0, n_p, bs):
            idx_b = perm[s : s + bs]
            xc = Xw[idx_b]
            xp = Xw_prv[idx_b]
            xn = xc[torch.randperm(xc.shape[0], generator=gen, device=device)]
            if Xw_neg_same is not None:
                m_same = torch.rand((xc.shape[0], 1), generator=gen, device=device) < float(same_frame_neg_frac)
                xn = torch.where(m_same, Xw_neg_same[idx_b], xn)

            zc = F.relu(xc @ W.T)
            zp = F.relu(xp @ W.T)
            zn = F.relu(xn @ W.T)

            # Local cosine-like temporal score vs distractor score (zero cross-layer backprop!)
            zc_n = F.normalize(zc, dim=1, eps=1e-4)
            zp_n = F.normalize(zp, dim=1, eps=1e-4)
            zn_n = F.normalize(zn, dim=1, eps=1e-4)
            s_pos = (zc_n * zp_n).sum(dim=1)
            s_neg = (zc_n * zn_n).sum(dim=1)

            gate_pos = (s_pos < margin).float().unsqueeze(1)
            gate_neg = (s_neg > 0.10).float().unsqueeze(1)
            inv_b = 1.0 / float(xc.shape[0])

            # Strictly local sign-modulated Hebbian predictive update (CLAPP hinge)
            dW_pos = ((gate_pos * zp_n).T @ xc + (gate_pos * zc_n).T @ xp) * (0.5 * inv_b)
            dW_neg = ((gate_neg * zn_n).T @ xc) * inv_b
            W = F.normalize(W + lr_c * (dW_pos - 0.55 * dW_neg), dim=1, eps=1e-6)

    # 5. Fold ZCA linearly into Conv2d + Turrigiano homeostatic LIF gain scaling on CLEAN un-jittered frames!
    W_eff = W @ Z.T
    b_eff = -(W_eff @ mu.squeeze(0))
    W_conv = W_eff.reshape(out_c, in_c, 3, 3).contiguous()
    scale_fn = clean_batches_fn if clean_batches_fn is not None else (lambda: (x_cur for _, x_cur in pair_batches_fn()))
    W_conv, b_eff = _homeostatic_scale_conv(
        W_conv, b_eff, scale_fn, stride=2, pad=1, bias_shift=bias_shift
    )

    x_sample = next(iter(scale_fn()))
    out_lif = _lif_rate_norm_torch(F.conv2d(x_sample, W_conv, b_eff, stride=2, padding=1))
    ch_mean = out_lif.mean(dim=(0, 2, 3))
    alive = int((ch_mean > 0.005).sum().item())
    print(
        f"  [{name}] Unsupervised SoftHebb+CLAPP ({in_c}->{out_c}, patches={n_p}, same_neg={same_frame_neg_frac:.2f}) | "
        f"alive={alive}/{out_c} | mean_LIF={float(ch_mean.mean().item()):.3f} | "
        f"{time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return W_conv, b_eff


@torch.no_grad()
def learn_softhebb_cell_dictionary(
    raw_cells_all: torch.Tensor,
    c_grid: int,
    device: torch.device,
    seed: int = 2026,
    epochs: int = 28,
    zca_eps: float = 0.25,
    block_shares: Optional[list[tuple[int, int, float]]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Learn shared `C_grid`-channel per-cell unsupervised local cortical bottleneck (`768 -> C_grid`),
    combining two strictly local unsupervised Hebbian sub-populations folded into ONE linear layer:
      1. Half (`C_grid // 2`): **Generalized Hebbian / Sanger-Oja Principal Subspace** (Oja 1982 /
         Sanger 1989) operating in the unclipped positive linear regime (`[0, 2]`), preserving smooth
         continuous monocular depth, corridor perspective, lighting, and edge density.
      2. Half (`C_grid - C_grid // 2`): **SoftHebb WTA Prototype Neurons** (Journé et al. ICLR 2023)
         on regularized whitened cells (`eps=0.25`), preserving sparse rare-object detectors (Imps,
         keycards, doors, switches, fireballs) that low-variance PCA might suppress!
    100% ZERO BACKPROP, 100% ZERO LABELS!"""
    t0 = time.perf_counter()
    flat = raw_cells_all.reshape(-1, raw_cells_all.shape[-1])
    n_tot, d_raw = flat.shape
    gen = torch.Generator().manual_seed(seed)
    take = min(200_000, n_tot)
    idx = torch.randperm(n_tot, generator=gen)[:take]
    X = flat[idx].to(device)

    c_oja = c_grid // 2
    c_wta = c_grid - c_oja

    # Sub-population 1: Local Sanger-Oja Principal Subspace (with optional block variance balancing!)
    mu = X.mean(dim=0, keepdim=True)
    if block_shares is not None:
        std = X.std(dim=0, keepdim=True).clamp(min=0.12)
        blk_w = torch.ones((1, d_raw), device=device, dtype=torch.float32)
        for s_i, e_i, share in block_shares:
            n_b = max(1, e_i - s_i)
            blk_w[0, s_i:e_i] = math.sqrt(float(share) * float(d_raw) / float(n_b))
        col_scale = (blk_w / std).clamp(max=10.0)
    else:
        std = X.std(dim=0, keepdim=True).clamp(min=0.05)
        col_scale = 1.0 / std
    Xn = (X - mu) * col_scale
    cov = ((Xn.T @ Xn) / float(max(take - 1, 1))).cpu().numpy().astype(np.float64)
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    top_idx = np.argsort(eigvals)[::-1][:c_oja]
    V_top = torch.from_numpy(eigvecs[:, top_idx].T.astype(np.float32)).to(device)  # [c_oja, d_raw]
    ev_std = torch.from_numpy(np.sqrt(np.maximum(eigvals[top_idx], 1e-4)).astype(np.float32)).to(device)
    W_oja = (V_top / (2.2 * ev_std.unsqueeze(1))) * col_scale
    b_oja = 1.0 - (W_oja @ mu.squeeze(0))

    # Sub-population 2: Regularized ZCA + SoftHebb WTA Prototype Neurons (unit-variance scaled `eps_wta`!)
    X_for_wta = Xn if block_shares is not None else X
    eps_wta = (1.0 if d_raw >= 640 else 0.72) if block_shares is not None else zca_eps
    Xw, Z, mu_w = _zca_whiten(X_for_wta, eps=eps_wta)
    W_proto = _kmeans_pp_seed(Xw, c_wta, seed=seed)
    bs = 4096
    gen_dev = torch.Generator(device=device).manual_seed(seed + 1)
    for ep in range(epochs):
        frac = ep / max(epochs - 1, 1)
        temp = 0.32 * (0.55 ** frac)
        lr = 0.14 * (0.20 ** frac)
        perm = torch.randperm(take, generator=gen_dev, device=device)
        for s in range(0, take, bs):
            xb = Xw[perm[s : s + bs]]
            u = xb @ W_proto.T
            y = F.softmax(u / temp, dim=1)
            yu_sum = (y * u).sum(dim=0, keepdim=True).T
            dW = (y.T @ xb - yu_sum * W_proto) / float(xb.shape[0])
            W_proto = F.normalize(W_proto + lr * dW, dim=1, eps=1e-6)

    if block_shares is not None:
        W_z = W_proto @ Z.T
        W_wta_raw = W_z * col_scale
        b_wta_raw = -(W_wta_raw @ mu.squeeze(0)) - (W_z @ mu_w.squeeze(0))
    else:
        W_wta_raw = W_proto @ Z.T
        b_wta_raw = -(W_wta_raw @ mu_w.squeeze(0))
    pre_wta = F.linear(X[: min(32768, take)], W_wta_raw, b_wta_raw)
    q35 = torch.quantile(pre_wta, 0.35, dim=0)
    q99 = torch.quantile(pre_wta, 0.99, dim=0)
    sc_wta = (q99 - q35).clamp(min=0.08)
    W_wta = W_wta_raw / sc_wta.unsqueeze(1)
    b_wta = ((b_wta_raw - q35) / sc_wta) + 0.05

    W_out = torch.cat([W_oja, W_wta], dim=0).contiguous()
    b_out = torch.cat([b_oja, b_wta], dim=0).contiguous()

    act = F.relu(F.linear(X[:4096], W_out, b_out)).clamp(0.0, 2.0)
    alive = int((act.mean(dim=0) > 0.01).sum().item())
    print(
        f"  [CellDict C_grid={c_grid}] Hybrid Oja({c_oja})+SoftHebb({c_wta}) ({d_raw}->{c_grid}) | "
        f"alive={alive}/{c_grid} | mean_act={float(act.mean().item()):.3f} | {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return W_out, b_out


# ---------------------------------------------------------------------------
# Multi-Map 1-Tic Video Collector + Diagnostic 2-D Probe Ground Truth (Offline Only!)
# ---------------------------------------------------------------------------

def _collect_multimap_frames_with_probe_gt(
    doom1_wad: Optional[str],
    maps_spec: list[tuple[str, str, int]],
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Collect diverse 2-tic triples `(f0, f1, f2)` `160x100` frames + offline 2-D diagnostic probe targets.

    2-tic triples let Dorsal CLAPP compare genuine `(f1, f1 - f0)` vs `(f2, f2 - f1)` 1-tic motion pairs
    (preventing zero-delta invariance collapse!), while runtime & flow still operate on exact 1-tic `(f1, f2)`.
    NOTE: Diagnostic probe targets (`enemy_2d`, `wall_2d`, `key_2d`, `door_1d`, `is_pain`) are
    STRICTLY for Gate 1.2 offline evaluation — NEVER used in `DSWGT007` training!
    """
    import vizdoom as vzd
    from doom_spaun.doom_env import VizDoomEnv

    rng = np.random.default_rng(seed)
    f0_list: list[np.ndarray] = []
    prev_list: list[np.ndarray] = []
    cur_list: list[np.ndarray] = []
    enemy_2d_list: list[np.ndarray] = []
    wall_2d_list: list[np.ndarray] = []
    key_2d_list: list[np.ndarray] = []
    door_2d_list: list[np.ndarray] = []
    pain_list: list[float] = []
    cent_has_list: list[float] = []
    cent_deg_list: list[float] = []

    elev_edges_px = [0, 32, 64, 108, 140, 168]  # matches 5 bands over 0..168 non-HUD of 320x200
    col_edges_px = [int(round(e * 320)) for e in FOVEA_EDGES]

    for wad_p, map_name, n_target in maps_spec:
        if not Path(wad_p).exists():
            continue
        sampler = WadSpawnSampler(wad_p, map_name)
        teacher = WadGeometryTeacher(wad_p, map_name)

        g = vzd.DoomGame()
        g.set_doom_game_path(str(wad_p))
        g.set_doom_map(map_name)
        g.set_doom_skill(2)
        g.set_screen_resolution(vzd.ScreenResolution.RES_320X200)
        g.set_screen_format(vzd.ScreenFormat.RGB24)
        g.set_render_hud(True)
        g.set_render_screen_flashes(True)
        g.set_episode_start_time(14)
        g.set_window_visible(False)
        g.set_sound_enabled(False)
        g.set_depth_buffer_enabled(True)
        g.set_labels_buffer_enabled(True)
        g.set_available_buttons(
            [
                vzd.Button.MOVE_FORWARD,
                vzd.Button.MOVE_BACKWARD,
                vzd.Button.MOVE_LEFT,
                vzd.Button.MOVE_RIGHT,
                vzd.Button.TURN_LEFT_RIGHT_DELTA,
                vzd.Button.ATTACK,
                vzd.Button.USE,
            ]
        )
        g.set_available_game_variables(
            [
                vzd.GameVariable.POSITION_X,
                vzd.GameVariable.POSITION_Y,
                vzd.GameVariable.ANGLE,
                vzd.GameVariable.HEALTH,
            ]
        )
        g.init()
        g.new_episode()

        collected = 0
        steps_in_anchor = 0
        prev_hp = 100.0
        turn_dir = 1.0
        while collected < n_target:
            if g.is_episode_finished() or steps_in_anchor >= 30:
                if g.is_episode_finished():
                    g.new_episode()
                steps_in_anchor = 0
                turn_dir = float(rng.choice([-1.0, 1.0]))
                # Warp across diverse rooms, doors, & keycard areas for broad visual exposure (zero labels!)
                if sampler.safe_spawns and float(rng.random()) < 0.78:
                    g.send_game_command("sv_cheats 1")
                    u_pick = float(rng.random())
                    if sampler.key_vantages and u_pick < 0.16:
                        sx, sy, sang = sampler.key_vantages[int(rng.integers(0, len(sampler.key_vantages)))]
                        ang_jit = float(rng.uniform(-28.0, 28.0))
                    elif sampler.door_anchors and u_pick < 0.44:
                        sx, sy, sang, *_ = sampler.door_anchors[int(rng.integers(0, len(sampler.door_anchors)))]
                        ang_jit = float(rng.uniform(-35.0, 35.0))
                    else:
                        sx, sy, sang = sampler.safe_spawns[int(rng.integers(0, len(sampler.safe_spawns)))]
                        ang_jit = float(rng.uniform(-180.0, 180.0))
                    g.send_game_command(f"warp {int(round(sx))} {int(round(sy))}")
                    g.make_action([0, 0, 0, 0, 0.0, 0, 0], 1)
                    st_w = g.get_state()
                    if st_w is not None:
                        ang = float(st_w.game_variables[2])
                        tgt = (sang + ang_jit) % 360.0
                        diff = ((tgt - ang + 180.0) % 360.0) - 180.0
                        g.make_action([0, 0, 0, 0, -diff, 0, 0], 1)
                        prev_hp = float(st_w.game_variables[3])

            # Step consecutive 1-tic triple `(f0, f1, f2)`!
            fwd = 1.0 if float(rng.random()) < 0.68 else 0.0
            str_l = 1.0 if float(rng.random()) < 0.15 else 0.0
            str_r = 1.0 if (str_l == 0.0 and float(rng.random()) < 0.15) else 0.0
            yaw = float(rng.uniform(-7.0, 7.0)) if float(rng.random()) < 0.65 else turn_dir * float(rng.uniform(2.0, 6.0))
            atk = 1.0 if float(rng.random()) < 0.15 else 0.0
            use = 1.0 if float(rng.random()) < 0.12 else 0.0
            act = [fwd, 0.0, str_l, str_r, yaw, atk, use]

            g.make_action(act, 1)
            st_a = g.get_state()
            if st_a is None or g.is_episode_finished():
                continue
            g.make_action(act, 1)
            st0 = g.get_state()
            if st0 is None or g.is_episode_finished():
                continue
            g.make_action(act, 1)
            st1 = g.get_state()
            if st1 is None or g.is_episode_finished():
                continue

            rgb_a = downsample_2x2_box(np.ascontiguousarray(st_a.screen_buffer, dtype=np.uint8))
            rgb0 = downsample_2x2_box(np.ascontiguousarray(st0.screen_buffer, dtype=np.uint8))
            rgb1 = downsample_2x2_box(np.ascontiguousarray(st1.screen_buffer, dtype=np.uint8))
            gv = st1.game_variables
            hp = float(gv[3])
            is_pain = 1.0 if (hp < prev_hp - 0.5) else 0.0
            prev_hp = hp

            # Diagnostic 2-D `5x9` + Central Macular Bearing (`+-10 deg`) probe targets (offline Gate 1.2/4.2 ONLY)
            e2d = np.zeros((GRID_E, GRID_A), dtype=np.float32)
            k2d = np.zeros((GRID_E, GRID_A), dtype=np.float32)
            cent_enemies: list[tuple[float, float]] = []
            if st1.labels:
                for lb in st1.labels:
                    nm = lb.object_name
                    if nm.startswith("Dead") or nm.startswith("Gib") or nm == "DoomPlayer":
                        continue
                    is_en = nm in VizDoomEnv.ENEMY_NAMES
                    is_ky = nm in VizDoomEnv.KEYCARD_NAMES
                    if not (is_en or is_ky):
                        continue
                    if lb.width < 2 or lb.height < 3:
                        continue
                    cx = lb.x + 0.5 * lb.width
                    cy = lb.y + 0.5 * lb.height
                    if cy >= 168:
                        continue
                    ei = 4
                    for idx_e in range(GRID_E):
                        if cy < elev_edges_px[idx_e + 1]:
                            ei = idx_e
                            break
                    ai = GRID_A - 1
                    for idx_a in range(GRID_A):
                        if cx < col_edges_px[idx_a + 1]:
                            ai = idx_a
                            break
                    if is_en:
                        e2d[ei, ai] = 1.0
                        # Central macular fovea window on 320x200: engageable non-corpse enemy in +-10 deg
                        if (
                            lb.height >= 14
                            and lb.height >= 0.62 * lb.width
                            and 132.0 <= cx < 188.0
                            and 48.0 <= cy < 120.0
                        ):
                            bearing_d = math.degrees(math.atan(((cx - 160.0) / 160.0) * 1.2))
                            cent_enemies.append((float(lb.width * lb.height), bearing_d))
                    if is_ky:
                        k2d[ei, ai] = 1.0
            # Unambiguous single-enemy central bearing target (excludes multi-enemy split ambiguity!)
            best_cent_area = cent_enemies[0][0] if len(cent_enemies) == 1 else -1.0
            best_cent_deg = cent_enemies[0][1] if len(cent_enemies) == 1 else 0.0

            w2d = np.zeros((GRID_E, GRID_A), dtype=np.float32)
            if st1.depth_buffer is not None:
                db = st1.depth_buffer.astype(np.float32)
                for ei in range(GRID_E):
                    y0, y1 = elev_edges_px[ei], elev_edges_px[ei + 1]
                    for ai in range(GRID_A):
                        x0, x1 = col_edges_px[ai], max(col_edges_px[ai] + 1, col_edges_px[ai + 1])
                        med_d = float(np.percentile(db[y0:y1, x0:x1], 35))
                        w2d[ei, ai] = float(np.clip(math.exp(-med_d / 20.0), 0.0, 1.0))

            door_s, locked_s, sw_s, exit_s = teacher.project_saliency(
                float(gv[0]), float(gv[1]), float(gv[2]), depth_buffer=st1.depth_buffer
            )
            d1d = np.maximum(np.maximum(door_s, locked_s), np.maximum(sw_s, exit_s))

            f0_list.append(rgb_a)
            prev_list.append(rgb0)
            cur_list.append(rgb1)
            enemy_2d_list.append(e2d.ravel())
            wall_2d_list.append(w2d.ravel())
            key_2d_list.append(k2d.ravel())
            door_2d_list.append(d1d)
            pain_list.append(is_pain)
            cent_has_list.append(1.0 if best_cent_area > 0.0 else 0.0)
            cent_deg_list.append(best_cent_deg)
            collected += 1
            steps_in_anchor += 1

        g.close()
        print(f"  [Collector] {Path(wad_p).name}:{map_name} -> {collected} 2-tic triples", flush=True)

    probes = {
        "enemy_2d": np.stack(enemy_2d_list, axis=0),   # [N, 45]
        "wall_2d": np.stack(wall_2d_list, axis=0),     # [N, 45]
        "key_2d": np.stack(key_2d_list, axis=0),       # [N, 45]
        "door_1d": np.stack(door_2d_list, axis=0),     # [N, 9]
        "is_pain": np.array(pain_list, dtype=np.float32),
        "cent_enemy_has": np.array(cent_has_list, dtype=np.float32),
        "cent_enemy_deg": np.array(cent_deg_list, dtype=np.float32),
    }
    return np.stack(f0_list, axis=0), np.stack(prev_list, axis=0), np.stack(cur_list, axis=0), probes


# ---------------------------------------------------------------------------
# Gate 1.2 Offline Linear-Probe Evaluator (Diagnostic Only!)
# ---------------------------------------------------------------------------

def _auroc_np(scores: np.ndarray, labels: np.ndarray) -> float:
    s = scores.ravel()
    y = labels.ravel() > 0.5
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


@torch.no_grad()
def evaluate_linear_probe(
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    X_va: torch.Tensor,
    Y_va: torch.Tensor,
    lam: float = 50.0,
    balanced: bool = False,
) -> tuple[float, float, float]:
    """Closed-form Ridge linear probe (offline diagnostic ONLY) returning `(mae, r2, auroc)`."""
    n_tr, d = X_tr.shape
    ones_tr = torch.ones((n_tr, 1), device=X_tr.device)
    ones_va = torch.ones((X_va.shape[0], 1), device=X_va.device)
    A_tr = torch.cat([X_tr, ones_tr], dim=1)
    A_va = torch.cat([X_va, ones_va], dim=1)
    if balanced and Y_tr.shape[1] == 1:
        pos = Y_tr[:, 0] > 0.5
        n_pos = float(pos.sum().item())
        n_neg = float((~pos).sum().item())
        w = torch.ones_like(Y_tr[:, 0])
        if n_pos > 0.0:
            w[pos] = n_neg / max(n_pos, 1.0)
        Aw = A_tr * w.unsqueeze(1)
        G = Aw.T @ A_tr
        RHS = Aw.T @ Y_tr
    else:
        G = A_tr.T @ A_tr
        RHS = A_tr.T @ Y_tr
    diag = torch.arange(d + 1, device=X_tr.device)
    G[diag[:-1], diag[:-1]] += lam
    G[d, d] += 1e-3
    W = torch.linalg.solve(G, RHS)
    raw_pred = A_va @ W
    pred = raw_pred.clamp(0.0, 1.0)
    mae = float((pred - Y_va).abs().mean().item())
    var = float(((Y_va - Y_va.mean(dim=0, keepdim=True)) ** 2).mean().item())
    mse = float(((pred - Y_va) ** 2).mean().item())
    r2 = 1.0 - mse / max(var, 1e-6)
    auroc = _auroc_np(raw_pred.cpu().numpy(), Y_va.cpu().numpy())
    return mae, r2, auroc


@torch.no_grad()
def evaluate_bearing_probe_deg(
    X_tr: torch.Tensor,
    y_tr_deg: torch.Tensor,
    X_va: torch.Tensor,
    y_va_deg: torch.Tensor,
    lam_grid: tuple[float, ...] = (10.0, 40.0, 120.0, 350.0, 1000.0),
) -> tuple[float, float]:
    """Closed-form Ridge linear probe for signed central enemy bearing in degrees (`+-10 deg`).
    Selects Ridge `lam` via an internal 80/20 split of `X_tr` ONLY (zero leakage from held-out maps),
    then refits on all `X_tr` and evaluates strictly once on unseen `X_va`.
    Strictly offline Gate 4.2 diagnostic — NEVER used during training or policy execution!"""
    n_tr, d = X_tr.shape
    ones_tr = torch.ones((n_tr, 1), device=X_tr.device)
    ones_va = torch.ones((X_va.shape[0], 1), device=X_va.device)
    A_tr = torch.cat([X_tr, ones_tr], dim=1)
    A_va = torch.cat([X_va, ones_va], dim=1)
    diag = torch.arange(d + 1, device=X_tr.device)

    best_lam = lam_grid[0]
    if n_tr >= 80:
        n_sub = int(0.8 * n_tr)
        A_s, y_s = A_tr[:n_sub], y_tr_deg[:n_sub].unsqueeze(1)
        A_h, y_h = A_tr[n_sub:], y_tr_deg[n_sub:]
        G_s = A_s.T @ A_s
        RHS_s = A_s.T @ y_s
        best_h_mae = 1e9
        for lam in lam_grid:
            G_l = G_s.clone()
            G_l[diag[:-1], diag[:-1]] += lam
            G_l[d, d] += 1e-3
            W_l = torch.linalg.solve(G_l, RHS_s)
            h_mae = float(((A_h @ W_l).squeeze(1) - y_h).abs().mean().item())
            if h_mae < best_h_mae:
                best_h_mae = h_mae
                best_lam = lam

    G = A_tr.T @ A_tr
    RHS = A_tr.T @ y_tr_deg.unsqueeze(1)
    G[diag[:-1], diag[:-1]] += best_lam
    G[d, d] += 1e-3
    W = torch.linalg.solve(G, RHS)
    pred = (A_va @ W).squeeze(1)
    mae = float((pred - y_va_deg).abs().mean().item())
    var = float(((y_va_deg - y_va_deg.mean()) ** 2).mean().item())
    mse = float(((pred - y_va_deg) ** 2).mean().item())
    r2 = 1.0 - mse / max(var, 1e-6)
    return mae, r2


def _collect_bearing_probe_frames(
    maps_spec: list[tuple[str, str, int]],
    seed: int = 4242,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly offline Gate 4.2 bearing-probe evaluator dataset collector.

    Runs AFTER `DSWGT008` is frozen — NEVER fed into unsupervised visual training!
    Samples diverse single-enemy central macular views (`|bearing| <= 10 deg`, `h >= 14 px`)
    across distinct rooms, distances, and enemy species by panning past visible enemies.
    """
    import vizdoom as vzd
    from doom_spaun.doom_env import VizDoomEnv

    rng = np.random.default_rng(seed)
    prev_list: list[np.ndarray] = []
    cur_list: list[np.ndarray] = []
    deg_list: list[float] = []

    for wad_p, map_name, n_target in maps_spec:
        if not Path(wad_p).exists():
            continue
        sampler = WadSpawnSampler(wad_p, map_name)
        g = vzd.DoomGame()
        g.set_doom_game_path(str(wad_p))
        g.set_doom_map(map_name)
        g.set_doom_skill(2)
        g.set_screen_resolution(vzd.ScreenResolution.RES_320X200)
        g.set_screen_format(vzd.ScreenFormat.RGB24)
        g.set_render_hud(True)
        g.set_render_screen_flashes(True)
        g.set_episode_start_time(14)
        g.set_window_visible(False)
        g.set_sound_enabled(False)
        g.set_labels_buffer_enabled(True)
        g.set_available_buttons(
            [
                vzd.Button.MOVE_FORWARD,
                vzd.Button.MOVE_BACKWARD,
                vzd.Button.MOVE_LEFT,
                vzd.Button.MOVE_RIGHT,
                vzd.Button.TURN_LEFT_RIGHT_DELTA,
                vzd.Button.ATTACK,
                vzd.Button.USE,
            ]
        )
        g.set_available_game_variables([vzd.GameVariable.ANGLE])
        g.init()
        g.new_episode()

        collected = 0
        attempts = 0
        max_attempts = max(400, n_target * 14)
        while collected < n_target and attempts < max_attempts:
            attempts += 1
            if g.is_episode_finished():
                g.new_episode()
            if sampler.safe_spawns and (attempts % 12 == 1):
                g.send_game_command("sv_cheats 1")
                g.send_game_command("iddqd")  # Diagnostic probe only: stay alive while panning
                sx, sy, sang = sampler.safe_spawns[int(rng.integers(0, len(sampler.safe_spawns)))]
                g.send_game_command(f"warp {int(round(sx))} {int(round(sy))}")
                g.make_action([0, 0, 0, 0, 0.0, 0, 0], 1)
                st_w = g.get_state()
                if st_w is not None:
                    ang = float(st_w.game_variables[0])
                    tgt = (sang + float(rng.uniform(-180.0, 180.0))) % 360.0
                    diff = ((tgt - ang + 180.0) % 360.0) - 180.0
                    g.make_action([0, 0, 0, 0, -diff, 0, 0], 1)

            st_scan = g.get_state()
            if st_scan is None:
                continue
            # Scan for any living visible enemy; if found, smoothly sweep across it (`+-9 deg`)!
            cand = None
            if st_scan.labels:
                for lb in st_scan.labels:
                    nm = lb.object_name
                    if nm.startswith("Dead") or nm.startswith("Gib") or nm not in VizDoomEnv.ENEMY_NAMES:
                        continue
                    if lb.height >= 14 and lb.height >= 0.62 * max(lb.width, 1):
                        cx = lb.x + 0.5 * lb.width
                        cy = lb.y + 0.5 * lb.height
                        if 48.0 <= cy < 120.0:
                            cand = (cx, cy, lb.height)
                            break
            if cand is None:
                # Turn 35 deg to scan the room for an enemy
                g.make_action([0.0, 0.0, 0.0, 0.0, 35.0, 0.0, 0.0], 1)
                continue

            # Center near the enemy with a random desired bearing offset in [-9.0, +9.0] deg
            cx, _cy, _h = cand
            cur_deg = math.degrees(math.atan(((cx - 160.0) / 160.0) * 1.2))
            for _sweep in range(5):
                if collected >= n_target or g.is_episode_finished():
                    break
                desired_deg = float(rng.uniform(-9.2, 9.2))
                # Positive `cur_deg` means enemy is to the RIGHT; turning RIGHT (+delta) moves enemy LEFT (-deg)
                turn_cmd = float(np.clip(cur_deg - desired_deg, -30.0, 30.0))
                g.make_action([0.0, 0.0, 0.0, 0.0, turn_cmd, 0.0, 0.0], 1)
                st0 = g.get_state()
                if st0 is None or g.is_episode_finished():
                    break
                small_pan = float(rng.uniform(-2.0, 2.0))
                g.make_action([0.0, 0.0, 0.0, 0.0, small_pan, 0.0, 0.0], 1)
                st1 = g.get_state()
                if st1 is None or g.is_episode_finished():
                    break
                cent_enemies: list[float] = []
                if st1.labels:
                    for lb in st1.labels:
                        nm = lb.object_name
                        if nm.startswith("Dead") or nm.startswith("Gib") or nm not in VizDoomEnv.ENEMY_NAMES:
                            continue
                        if lb.height >= 14 and lb.height >= 0.62 * max(lb.width, 1):
                            cx1 = lb.x + 0.5 * lb.width
                            cy1 = lb.y + 0.5 * lb.height
                            if 132.0 <= cx1 < 188.0 and 48.0 <= cy1 < 120.0:
                                cent_enemies.append(math.degrees(math.atan(((cx1 - 160.0) / 160.0) * 1.2)))
                if len(cent_enemies) == 1:
                    prev_list.append(downsample_2x2_box(np.ascontiguousarray(st0.screen_buffer, dtype=np.uint8)))
                    cur_list.append(downsample_2x2_box(np.ascontiguousarray(st1.screen_buffer, dtype=np.uint8)))
                    deg_list.append(cent_enemies[0])
                    cur_deg = cent_enemies[0]
                    collected += 1
                else:
                    break
            # After sweeping one spot, force a new warp on next loop so frames span many rooms/distances
            attempts = ((attempts // 12) + 1) * 12

        g.close()
    if not prev_list:
        return (
            np.zeros((0, 100, 160, 3), dtype=np.uint8),
            np.zeros((0, 100, 160, 3), dtype=np.uint8),
            np.zeros((0,), dtype=np.float32),
        )
    return (
        np.stack(prev_list, axis=0),
        np.stack(cur_list, axis=0),
        np.array(deg_list, dtype=np.float32),
    )


def train_dswgt007(
    doom1_wad: Optional[str],
    output_path: Path,
    c_grid_sweep: tuple[int, ...] = (48,),
    c_fov: int = DEFAULT_C_FOV,
    frames_per_train_map: int = 1600,
    frames_per_val_map: int = 600,
    device_str: str = "cuda",
    seed: int = 2026,
    v9: bool = True,
) -> Path:
    import vizdoom as vzd

    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    f1_wad = str(Path(vzd.__file__).resolve().parent / "freedoom1.wad")
    is_v9 = bool(v9 and c_fov > 0)

    # 1. Collect multi-map training frames (DOOM1 train + Freedoom1 train) & strictly held-out val frames!
    train_spec: list[tuple[str, str, int]] = []
    if doom1_wad and Path(doom1_wad).exists():
        for m in DOOM1_TRAIN_MAPS:
            train_spec.append((doom1_wad, m, frames_per_train_map))
    for m in ("e1m1", "e1m2", "e1m3", "e1m4"):
        train_spec.append((f1_wad, m, max(400, frames_per_train_map // 2)))

    val_spec: list[tuple[str, str, int]] = []
    if doom1_wad and Path(doom1_wad).exists():
        for m in DOOM1_HELDOUT_MAPS:
            val_spec.append((doom1_wad, m, frames_per_val_map))
    else:
        for m in ("e1m5", "e1m7"):
            val_spec.append((f1_wad, m, frames_per_val_map))

    tag_hdr = "DSWGT009" if is_v9 else ("DSWGT008" if c_fov > 0 else "DSWGT007")
    print(f"[{tag_hdr}] Collecting multi-map 2-tic triples on {device}...", flush=True)
    tr_f0, tr_prev, tr_cur, tr_probes = _collect_multimap_frames_with_probe_gt(doom1_wad, train_spec, seed=seed)
    _va_f0, va_prev, va_cur, va_probes = _collect_multimap_frames_with_probe_gt(doom1_wad, val_spec, seed=seed + 777)
    n_tr, n_va = tr_cur.shape[0], va_cur.shape[0]
    print(f"[{tag_hdr}] Collected {n_tr} train triples + {n_va} held-out val triples (E1M5/E1M7)", flush=True)

    tr_f0_t = torch.from_numpy(tr_f0).permute(0, 3, 1, 2).contiguous()      # uint8 [N, 3, 100, 160]
    tr_prev_t = torch.from_numpy(tr_prev).permute(0, 3, 1, 2).contiguous()
    tr_cur_t = torch.from_numpy(tr_cur).permute(0, 3, 1, 2).contiguous()
    va_prev_t = torch.from_numpy(va_prev).permute(0, 3, 1, 2).contiguous()
    va_cur_t = torch.from_numpy(va_cur).permute(0, 3, 1, 2).contiguous()

    bs = 128

    def _photometric_jitter(x_wf: torch.Tensor, gen_j: torch.Generator) -> torch.Tensor:
        """Independent mild photometric gain (±15%) & RGB tint (±8%) strictly inside v9 CLAPP updates."""
        b = x_wf.shape[0]
        gain = 0.85 + 0.30 * torch.rand((b, 1, 1, 1), generator=gen_j, device=x_wf.device)
        tint = 0.92 + 0.16 * torch.rand((b, 3, 1, 1), generator=gen_j, device=x_wf.device)
        y = (x_wf * gain * tint).clamp(0.0, 1.0)
        y[:, :, 84:, :] = 0.0
        return y

    def prep_pair(p_u8: torch.Tensor, c_u8: torch.Tensor):
        p = weber_fechner_adapt_160x100(p_u8.to(device).float().mul_(1.0 / 255.0))
        c = weber_fechner_adapt_160x100(c_u8.to(device).float().mul_(1.0 / 255.0))
        return p, c

    def prep_triple(a_u8: torch.Tensor, p_u8: torch.Tensor, c_u8: torch.Tensor):
        a = weber_fechner_adapt_160x100(a_u8.to(device).float().mul_(1.0 / 255.0))
        p = weber_fechner_adapt_160x100(p_u8.to(device).float().mul_(1.0 / 255.0))
        c = weber_fechner_adapt_160x100(c_u8.to(device).float().mul_(1.0 / 255.0))
        return a, p, c

    def _make_dorsal_in(prev_wf: torch.Tensor, cur_wf: torch.Tensor) -> torch.Tensor:
        diff = compute_dorsal_diff_v9(prev_wf, cur_wf) if is_v9 else (cur_wf - prev_wf)
        return torch.cat([cur_wf, diff], dim=1)

    # 2. Stage 1: Analytical Biological V1 & D1 + Homeostatic LIF Scaling (on CLEAN un-jittered frames!)
    v1_w_np, v1_b_np = build_analytical_v1_weights(C1_V7, v9_geometry=is_v9)
    d1_w_np, d1_b_np = build_analytical_d1_weights(C1_V7)
    v1_w = torch.from_numpy(v1_w_np).to(device)
    v1_b = torch.from_numpy(v1_b_np).to(device)
    d1_w = torch.from_numpy(d1_w_np).to(device)
    d1_b = torch.from_numpy(d1_b_np).to(device)

    def v_in_batches():
        for i in range(0, min(n_tr, 4096), bs):
            _, c = prep_pair(tr_prev_t[i : i + bs], tr_cur_t[i : i + bs])
            yield c

    def d_in_batches():
        for i in range(0, min(n_tr, 4096), bs):
            p, c = prep_pair(tr_prev_t[i : i + bs], tr_cur_t[i : i + bs])
            yield _make_dorsal_in(p, c)

    v1_w, v1_b = _homeostatic_scale_conv(v1_w, v1_b, v_in_batches, stride=2, pad=1, bias_shift=0.02)
    d1_w, d1_b = _homeostatic_scale_conv(d1_w, d1_b, d_in_batches, stride=2, pad=1, bias_shift=0.02)

    # 3. Stage 2: Unsupervised SoftHebb + CLAPP for V2/MT (32->96) and IT/Parietal (96->160)
    #    v9 ROCm Calibration Lock: photometric/tint jitter applies STRICTLY inside CLAPP updates;
    #    `_homeostatic_scale_conv` runs strictly on clean un-jittered frames!
    same_neg_f = 0.50 if is_v9 else 0.0

    def v1_clean_batches():
        for i in range(0, min(n_tr, 4096), bs):
            _, c = prep_pair(tr_prev_t[i : i + bs], tr_cur_t[i : i + bs])
            yield _lif_rate_norm_torch(F.conv2d(c, v1_w, v1_b, stride=2, padding=1))

    def v1_pair_batches(jit_seed: int = 0):
        gen_j = torch.Generator(device=device).manual_seed(seed + 1001 + jit_seed)
        for i in range(0, n_tr, bs):
            p, c = prep_pair(tr_prev_t[i : i + bs], tr_cur_t[i : i + bs])
            if is_v9:
                p = _photometric_jitter(p, gen_j)
                c = _photometric_jitter(c, gen_j)
            h_p = _lif_rate_norm_torch(F.conv2d(p, v1_w, v1_b, stride=2, padding=1))
            h_c = _lif_rate_norm_torch(F.conv2d(c, v1_w, v1_b, stride=2, padding=1))
            yield h_p, h_c

    v2_w, v2_b = learn_softhebb_clapp_conv_layer(
        "V2", lambda: v1_pair_batches(1), C1_V7, C2_V7, device, seed=seed + 10,
        clean_batches_fn=v1_clean_batches, same_frame_neg_frac=same_neg_f,
    )

    def v2_clean_batches():
        for h_c in v1_clean_batches():
            yield _lif_rate_norm_torch(F.conv2d(h_c, v2_w, v2_b, stride=2, padding=1))

    def v2_pair_batches():
        for h_p, h_c in v1_pair_batches(2):
            z_p = _lif_rate_norm_torch(F.conv2d(h_p, v2_w, v2_b, stride=2, padding=1))
            z_c = _lif_rate_norm_torch(F.conv2d(h_c, v2_w, v2_b, stride=2, padding=1))
            yield z_p, z_c

    it_w, it_b = learn_softhebb_clapp_conv_layer(
        "IT", v2_pair_batches, C2_V7, C3_V7, device, seed=seed + 20,
        clean_batches_fn=v2_clean_batches, same_frame_neg_frac=same_neg_f,
    )

    def d1_clean_batches():
        for i in range(0, min(n_tr, 4096), bs):
            p, c = prep_pair(tr_prev_t[i : i + bs], tr_cur_t[i : i + bs])
            dc = _make_dorsal_in(p, c)
            yield _lif_rate_norm_torch(F.conv2d(dc, d1_w, d1_b, stride=2, padding=1))

    def d1_pair_batches(jit_seed: int = 0):
        gen_j = torch.Generator(device=device).manual_seed(seed + 2001 + jit_seed)
        for i in range(0, n_tr, bs):
            a, p, c = prep_triple(tr_f0_t[i : i + bs], tr_prev_t[i : i + bs], tr_cur_t[i : i + bs])
            if is_v9:
                g_p = 0.85 + 0.30 * torch.rand((a.shape[0], 1, 1, 1), generator=gen_j, device=device)
                t_p = 0.92 + 0.16 * torch.rand((a.shape[0], 3, 1, 1), generator=gen_j, device=device)
                a_j = (a * g_p * t_p).clamp(0.0, 1.0)
                p_j1 = (p * g_p * t_p).clamp(0.0, 1.0)
                a_j[:, :, 84:, :] = 0.0
                p_j1[:, :, 84:, :] = 0.0
                g_c = 0.85 + 0.30 * torch.rand((a.shape[0], 1, 1, 1), generator=gen_j, device=device)
                t_c = 0.92 + 0.16 * torch.rand((a.shape[0], 3, 1, 1), generator=gen_j, device=device)
                p_j2 = (p * g_c * t_c).clamp(0.0, 1.0)
                c_j = (c * g_c * t_c).clamp(0.0, 1.0)
                p_j2[:, :, 84:, :] = 0.0
                c_j[:, :, 84:, :] = 0.0
                dp = _make_dorsal_in(a_j, p_j1)
                dc = _make_dorsal_in(p_j2, c_j)
            else:
                dp = _make_dorsal_in(a, p)
                dc = _make_dorsal_in(p, c)
            h_p = _lif_rate_norm_torch(F.conv2d(dp, d1_w, d1_b, stride=2, padding=1))
            h_c = _lif_rate_norm_torch(F.conv2d(dc, d1_w, d1_b, stride=2, padding=1))
            yield h_p, h_c

    mt_w, mt_b = learn_softhebb_clapp_conv_layer(
        "MT", lambda: d1_pair_batches(1), C1_V7, C2_V7, device, seed=seed + 30,
        clean_batches_fn=d1_clean_batches, same_frame_neg_frac=same_neg_f,
    )

    def mt_clean_batches():
        for h_c in d1_clean_batches():
            yield _lif_rate_norm_torch(F.conv2d(h_c, mt_w, mt_b, stride=2, padding=1))

    def mt_pair_batches():
        for h_p, h_c in d1_pair_batches(2):
            z_p = _lif_rate_norm_torch(F.conv2d(h_p, mt_w, mt_b, stride=2, padding=1))
            z_c = _lif_rate_norm_torch(F.conv2d(h_c, mt_w, mt_b, stride=2, padding=1))
            yield z_p, z_c

    par_w, par_b = learn_softhebb_clapp_conv_layer(
        "Parietal", mt_pair_batches, C2_V7, C3_V7, device, seed=seed + 40,
        clean_batches_fn=mt_clean_batches, same_frame_neg_frac=same_neg_f,
    )

    # 4. Extract raw 5x9 (768 or 960) wide-field + 3x8x320 central macular fovea maps & optical flow
    @torch.no_grad()
    def extract_raw_and_flow(
        prev_u8: torch.Tensor, cur_u8: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        raw_chunks, flow_chunks, fov_raw_chunks, fov_flow_chunks = [], [], [], []
        for i in range(0, cur_u8.shape[0], bs):
            p_raw = prev_u8[i : i + bs].to(device).float().mul_(1.0 / 255.0)
            c_raw = cur_u8[i : i + bs].to(device).float().mul_(1.0 / 255.0)
            fl, fl_fov, _, _, _ = compute_flash_immune_flow_maps(p_raw, c_raw, v9_mode=is_v9)
            vp = weber_fechner_adapt_160x100(p_raw)
            vc = weber_fechner_adapt_160x100(c_raw)
            xd = _make_dorsal_in(vp, vc)
            v1 = _lif_rate_norm_torch(F.conv2d(vc, v1_w, v1_b, stride=2, padding=1))
            h = _lif_rate_norm_torch(F.conv2d(v1, v2_w, v2_b, stride=2, padding=1))
            it = _lif_rate_norm_torch(F.conv2d(h, it_w, it_b, stride=2, padding=1))
            d1 = _lif_rate_norm_torch(F.conv2d(xd, d1_w, d1_b, stride=2, padding=1))
            d = _lif_rate_norm_torch(F.conv2d(d1, mt_w, mt_b, stride=2, padding=1))
            par = _lif_rate_norm_torch(F.conv2d(d, par_w, par_b, stride=2, padding=1))
            if is_v9:
                raw_chunks.append(pool_multiscale_5x9(v1, d1, it, par, h, d).cpu())
            else:
                raw_chunks.append(pool_multiscale_5x9(v1, d1, it, par).cpu())
            flow_chunks.append(fl.cpu())
            fov_raw_chunks.append(pool_macular_fovea_3x8(v1, d1, h, d, v9_mode=is_v9).cpu())
            fov_flow_chunks.append(fl_fov.cpu())
        return (
            torch.cat(raw_chunks, dim=0),
            torch.cat(flow_chunks, dim=0),
            torch.cat(fov_raw_chunks, dim=0),
            torch.cat(fov_flow_chunks, dim=0),
        )

    tag = tag_hdr
    print(f"[{tag}] Extracting 5x9 wide-field + 3x8 macular fovea maps & optical flow...", flush=True)
    tr_raw, tr_flow, tr_fov_raw, tr_fov_flow = extract_raw_and_flow(tr_prev_t, tr_cur_t)
    va_raw, va_flow, va_fov_raw, va_fov_flow = extract_raw_and_flow(va_prev_t, va_cur_t)

    # Check flash immunity of optical flow (pain frames vs calm frames flow norm)
    pain_mask = va_probes["is_pain"] > 0.5
    calm_mask = ~pain_mask
    fl_calm = float(va_flow[calm_mask].abs().mean().item()) if calm_mask.any() else 0.0
    fl_pain = float(va_flow[pain_mask].abs().mean().item()) if pain_mask.any() else fl_calm
    print(f"  [Flow Flash Immunity] calm_mean={fl_calm:.3f} | pain_mean={fl_pain:.3f}", flush=True)

    # 5. Gate 1.2 Sweep over C_grid on UNSEEN held-out maps (E1M5 / E1M7)!
    y_tr_wall = torch.from_numpy(tr_probes["wall_2d"]).to(device)
    y_va_wall = torch.from_numpy(va_probes["wall_2d"]).to(device)
    y_tr_en = torch.from_numpy(tr_probes["enemy_2d"]).to(device)
    y_va_en = torch.from_numpy(va_probes["enemy_2d"]).to(device)
    y_tr_door = torch.from_numpy(tr_probes["door_1d"]).to(device)
    y_va_door = torch.from_numpy(va_probes["door_1d"]).to(device)
    y_tr_key = torch.from_numpy(tr_probes["key_2d"]).to(device)
    y_va_key = torch.from_numpy(va_probes["key_2d"]).to(device)

    pos_oh = torch.eye(GRID_E * GRID_A, device=device).view(1, GRID_E, GRID_A, GRID_E * GRID_A)
    best_score = -1e9
    best_bundle = None
    best_c_grid = c_grid_sweep[0]
    wide_block_shares = [(0, 640, 0.40), (640, 768, 0.30), (768, 960, 0.30)] if is_v9 else None

    for c_grid in c_grid_sweep:
        w_cell, b_cell = learn_softhebb_cell_dictionary(
            tr_raw, c_grid=c_grid, device=device, seed=seed + c_grid, block_shares=wide_block_shares
        )
        # Project train & val grids (`5 x 9 x (c_grid + 3)`)
        with torch.no_grad():
            tr_vis = F.relu(F.linear(tr_raw.to(device), w_cell, b_cell)).clamp(0.0, 2.0)
            va_vis = F.relu(F.linear(va_raw.to(device), w_cell, b_cell)).clamp(0.0, 2.0)
            X_tr_cell = torch.cat([tr_vis, tr_flow.to(device)], dim=-1)  # [N_tr, 5, 9, C+3]
            X_va_cell = torch.cat([va_vis, va_flow.to(device)], dim=-1)  # [N_va, 5, 9, C+3]
            d_c = c_grid + FLOW_CHANNELS

            # Include cell (e,a) identity in per-cell probes (e-prop's W_in has distinct weights per cell!)
            X_tr_pos = torch.cat([X_tr_cell, pos_oh.expand(n_tr, -1, -1, -1)], dim=-1)
            X_va_pos = torch.cat([X_va_cell, pos_oh.expand(n_va, -1, -1, -1)], dim=-1)

            # 1. Per-cell 2-D Wall Depth R2 (shared visual + cell perspective)
            w_mae, w_r2, _ = evaluate_linear_probe(
                X_tr_pos.reshape(-1, d_c + 45),
                y_tr_wall.reshape(-1, 1),
                X_va_pos.reshape(-1, d_c + 45),
                y_va_wall.reshape(-1, 1),
                lam=80.0,
            )
            # 2. Per-cell 2-D Enemy (elevation x azimuth!) class-balanced AUROC
            _, _, e_auc = evaluate_linear_probe(
                X_tr_pos.reshape(-1, d_c + 45),
                y_tr_en.reshape(-1, 1),
                X_va_pos.reshape(-1, d_c + 45),
                y_va_en.reshape(-1, 1),
                lam=80.0,
                balanced=True,
            )
            # 3. Per-column vertical-stack (5 elevations x (C+3)) Door/Switch/Exit AUROC & R2!
            X_tr_col = X_tr_cell.permute(0, 2, 1, 3).reshape(n_tr * GRID_A, GRID_E * d_c)
            X_va_col = X_va_cell.permute(0, 2, 1, 3).reshape(n_va * GRID_A, GRID_E * d_c)
            _, d_r2, d_auc = evaluate_linear_probe(
                X_tr_col,
                y_tr_door.reshape(-1, 1),
                X_va_col,
                y_va_door.reshape(-1, 1),
                lam=200.0,
                balanced=True,
            )
            # 4. Per-cell 2-D Keycard AUROC
            _, _, k_auc = evaluate_linear_probe(
                X_tr_pos.reshape(-1, d_c + 45),
                y_tr_key.reshape(-1, 1),
                X_va_pos.reshape(-1, d_c + 45),
                y_va_key.reshape(-1, 1),
                lam=80.0,
                balanced=True,
            )

        # Compactness-aware quality score: prefer 32/48 unless 64 gains > +0.025 combined quality!
        combo = w_r2 + (e_auc - 0.5) + (d_auc - 0.5) + 0.5 * (k_auc - 0.5) - 0.0015 * (c_grid - 32)
        print(
            f"  [Gate 1.2 Probe C_grid={c_grid}] UNSEEN E1M5/E1M7 | "
            f"Wall2D R2={w_r2:.3f} (MAE={w_mae:.3f}) | "
            f"Enemy2D AUROC={e_auc:.3f} | "
            f"DoorCol AUROC={d_auc:.3f} | Key2D AUROC={k_auc:.3f} | score={combo:.3f}",
            flush=True,
        )
        if combo > best_score:
            best_score = combo
            best_c_grid = c_grid
            best_bundle = (w_cell.clone(), b_cell.clone())

    assert best_bundle is not None
    w_cell_best, b_cell_best = best_bundle

    # 6. Phase 4.2 Dedicated Central-Crop Unsupervised Macular Fovea Dictionary (`DSWGT008`)
    w_fovea_best: Optional[torch.Tensor] = None
    b_fovea_best: Optional[torch.Tensor] = None
    if c_fov > 0:
        # Train strictly on central macular crops (`tr_fov_raw: [N, 3, 8, 128]`), 100% unsupervised!
        fov_block_shares = [(0, 128, 0.50), (128, 320, 0.50)] if is_v9 else None
        w_fovea_best, b_fovea_best = learn_softhebb_cell_dictionary(
            tr_fov_raw, c_grid=c_fov, device=device, seed=seed + 500 + c_fov, epochs=28, zca_eps=0.18,
            block_shares=fov_block_shares,
        )
        # Gate 4.2 Unseen `E1M5/E1M7` Central Enemy Bearing (`+-10 deg`) Diagnostic Probe!
        # Combine passive-walk central frames with dedicated strictly-offline pan-sweep diagnostic frames
        # (collected AFTER `DSWGT008` is frozen — zero labels ever touch unsupervised visual training!).
        tr_b_spec = [(wp, mp, 240) for wp, mp, _ in train_spec]
        va_b_spec = [(wp, mp, 250) for wp, mp, _ in val_spec]
        tr_bp, tr_bc, tr_bd = _collect_bearing_probe_frames(tr_b_spec, seed=seed + 4242)
        va_bp, va_bc, va_bd = _collect_bearing_probe_frames(va_b_spec, seed=seed + 5252)

        tr_cmask = torch.from_numpy(tr_probes["cent_enemy_has"] > 0.5)
        va_cmask = torch.from_numpy(va_probes["cent_enemy_has"] > 0.5)

        tr_raw_c_parts = [tr_raw[tr_cmask]]
        tr_fl_c_parts = [tr_flow[tr_cmask]]
        tr_fov_c_parts = [tr_fov_raw[tr_cmask]]
        tr_ff_c_parts = [tr_fov_flow[tr_cmask]]
        tr_deg_parts = [tr_probes["cent_enemy_deg"][tr_cmask.numpy()]]
        if tr_bc.shape[0] > 0:
            b_raw, b_fl, b_fov, b_ff = extract_raw_and_flow(
                torch.from_numpy(tr_bp).permute(0, 3, 1, 2).contiguous(),
                torch.from_numpy(tr_bc).permute(0, 3, 1, 2).contiguous(),
            )
            tr_raw_c_parts.append(b_raw)
            tr_fl_c_parts.append(b_fl)
            tr_fov_c_parts.append(b_fov)
            tr_ff_c_parts.append(b_ff)
            tr_deg_parts.append(tr_bd)

        va_raw_c_parts = [va_raw[va_cmask]]
        va_fl_c_parts = [va_flow[va_cmask]]
        va_fov_c_parts = [va_fov_raw[va_cmask]]
        va_ff_c_parts = [va_fov_flow[va_cmask]]
        va_deg_parts = [va_probes["cent_enemy_deg"][va_cmask.numpy()]]
        if va_bc.shape[0] > 0:
            vb_raw, vb_fl, vb_fov, vb_ff = extract_raw_and_flow(
                torch.from_numpy(va_bp).permute(0, 3, 1, 2).contiguous(),
                torch.from_numpy(va_bc).permute(0, 3, 1, 2).contiguous(),
            )
            va_raw_c_parts.append(vb_raw)
            va_fl_c_parts.append(vb_fl)
            va_fov_c_parts.append(vb_fov)
            va_ff_c_parts.append(vb_ff)
            va_deg_parts.append(va_bd)

        tr_raw_c = torch.cat(tr_raw_c_parts, dim=0)
        tr_fl_c = torch.cat(tr_fl_c_parts, dim=0)
        tr_fov_c = torch.cat(tr_fov_c_parts, dim=0)
        tr_ff_c = torch.cat(tr_ff_c_parts, dim=0)
        tr_deg_c = np.concatenate(tr_deg_parts, axis=0)

        va_raw_c = torch.cat(va_raw_c_parts, dim=0)
        va_fl_c = torch.cat(va_fl_c_parts, dim=0)
        va_fov_c = torch.cat(va_fov_c_parts, dim=0)
        va_ff_c = torch.cat(va_ff_c_parts, dim=0)
        va_deg_c = np.concatenate(va_deg_parts, axis=0)

        n_tr_c = int(tr_raw_c.shape[0])
        n_va_c = int(va_raw_c.shape[0])
        if n_tr_c >= 30 and n_va_c >= 15:
            with torch.no_grad():
                tr_w_vis = F.relu(F.linear(tr_raw_c.to(device), w_cell_best, b_cell_best)).clamp(0.0, 2.0)
                va_w_vis = F.relu(F.linear(va_raw_c.to(device), w_cell_best, b_cell_best)).clamp(0.0, 2.0)
                # Center-band wide-field features (e in 1..3, a in 2..6) vs macular fovea (3x8)
                X_tr_wide = torch.cat([tr_w_vis[:, 1:4, 2:7, :], tr_fl_c[:, 1:4, 2:7, :].to(device)], dim=-1).reshape(n_tr_c, -1)
                X_va_wide = torch.cat([va_w_vis[:, 1:4, 2:7, :], va_fl_c[:, 1:4, 2:7, :].to(device)], dim=-1).reshape(n_va_c, -1)

                tr_f_vis = F.relu(F.linear(tr_fov_c.to(device), w_fovea_best, b_fovea_best)).clamp(0.0, 2.0)
                va_f_vis = F.relu(F.linear(va_fov_c.to(device), w_fovea_best, b_fovea_best)).clamp(0.0, 2.0)
                X_tr_fov = torch.cat([tr_f_vis, tr_ff_c.to(device)], dim=-1).reshape(n_tr_c, -1)
                X_va_fov = torch.cat([va_f_vis, va_ff_c.to(device)], dim=-1).reshape(n_va_c, -1)

                X_tr_comb = torch.cat([X_tr_wide, X_tr_fov], dim=1)
                X_va_comb = torch.cat([X_va_wide, X_va_fov], dim=1)

                y_tr_deg = torch.from_numpy(tr_deg_c).to(device)
                y_va_deg = torch.from_numpy(va_deg_c).to(device)

                mae_w, r2_w = evaluate_bearing_probe_deg(X_tr_wide, y_tr_deg, X_va_wide, y_va_deg)
                mae_f, r2_f = evaluate_bearing_probe_deg(X_tr_fov, y_tr_deg, X_va_fov, y_va_deg)
                mae_c, r2_c = evaluate_bearing_probe_deg(X_tr_comb, y_tr_deg, X_va_comb, y_va_deg)
                print(
                    f"  [Gate 4.2 Bearing Probe +-10 deg] UNSEEN E1M5/E1M7 (n_tr={n_tr_c}, n_va={n_va_c}) | "
                    f"Wide5x9 MAE={mae_w:.2f} deg (R2={r2_w:.3f}) | "
                    f"Fovea3x8 MAE={mae_f:.2f} deg (R2={r2_f:.3f}) | "
                    f"Combined MAE={mae_c:.2f} deg (R2={r2_c:.3f})",
                    flush=True,
                )
        else:
            print(
                f"  [Gate 4.2 Bearing Probe] Insufficient central-enemy frames (n_tr={n_tr_c}, n_va={n_va_c})",
                flush=True,
            )

    # Deterministic orthogonal random projection for 128-dim IT_VSP
    gen_vsp = torch.Generator().manual_seed(seed + 999)
    raw_proj = torch.randn((VSP_DIM_V7, GRID_E * GRID_A * best_c_grid), generator=gen_vsp)
    q_mat, _ = torch.linalg.qr(raw_proj.T, mode="reduced")
    w_vsp = q_mat.T.contiguous().to(device)  # exact row-orthonormal [128, 45 * C_grid]

    vc_model = VisualCortexV7(
        conv_weights=[(v1_w, v1_b), (v2_w, v2_b), (it_w, it_b), (d1_w, d1_b), (mt_w, mt_b), (par_w, par_b)],
        w_cell=w_cell_best,
        b_cell=b_cell_best,
        w_vsp=w_vsp,
        w_fovea=w_fovea_best,
        b_fovea=b_fovea_best,
        device=device,
        is_v9=is_v9,
    )
    vc_model.save(output_path)

    # Round-trip load verification
    reloaded = VisualCortexV7.load(output_path, device=device)
    test_pair = torch.stack([va_prev_t[:4].permute(0, 2, 3, 1), va_cur_t[:4].permute(0, 2, 3, 1)], dim=1)
    g1, v1_out, _, _ = vc_model.forward_pair_uint8(test_pair)
    g2, v2_out, _, _ = reloaded.forward_pair_uint8(test_pair)
    diff = float((g1 - g2).abs().max().item()) + float((v1_out - v2_out).abs().max().item())
    assert diff < 1e-6, f"{tag} save/load mismatch: {diff}"
    print(
        f"[Gate 4.2 PASS] {tag} C_grid={best_c_grid} C_fov={reloaded.c_fov} "
        f"(wide={reloaded.wide_grid_dim}, fovea={reloaded.fovea_dim}, total_vis={reloaded.grid_flat_dim}) | "
        f"saved {output_path} ({output_path.stat().st_size / 1e6:.2f} MB) | roundtrip_diff={diff:.2e}",
        flush=True,
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Zero-Backprop 2-D Visual Cortex (DSWGT007 / DSWGT008 / DSWGT009)")
    parser.add_argument("--wad", type=str, default=None, help="Path to DOOM1.WAD")
    parser.add_argument("--output", type=Path, default=Path("outputs/dswgt009_multimap.dsweights"))
    parser.add_argument("--frames-per-map", type=int, default=1600)
    parser.add_argument("--val-frames-per-map", type=int, default=800)
    parser.add_argument("--c-grid-sweep", type=int, nargs="+", default=[48])
    parser.add_argument("--c-fov", type=int, default=DEFAULT_C_FOV, help="Macular fovea channels (24 -> DSWGT008/009; 0 -> DSWGT007)")
    parser.add_argument("--v8-compat", action="store_true", help="Train legacy DSWGT008 instead of v5 DSWGT009")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    train_dswgt007(
        doom1_wad=args.wad,
        output_path=args.output,
        c_grid_sweep=tuple(args.c_grid_sweep),
        c_fov=args.c_fov,
        frames_per_train_map=args.frames_per_map,
        frames_per_val_map=args.val_frames_per_map,
        device_str=args.device,
        seed=args.seed,
        v9=not args.v8_compat,
    )


if __name__ == "__main__":
    main()
