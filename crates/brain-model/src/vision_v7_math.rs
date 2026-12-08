//! Exact Rust Math Twin of `DSWGT007` 2-D Local-Learning Visual Cortex (`python/doom_spaun/vision_v7_train.py`).
//!
//! Provides `< 1e-5` numerical parity with Python training across:
//!   1. Exact integer rounded 2x2 box downsample (`320x200 -> 160x100`)
//!   2. Flash-immune retinal center-surround `STBAR` keybox RGB diffs (`9` floats, pre-HUD-mask)
//!   3. Retinal Weber-Fechner dark adaptation + `y >= 84` HUD mask
//!   4. Flash-immune 1-tic contrast-normalized Lucas-Kanade optical flow + smoothed looming `flow_div`
//!      pooled onto crosshair-centered `5 x 9 x 3` + global `(flow_x, flow_div)`
//!   5. Multi-scale `V1/D1 (50x80)` + `IT/Parietal (13x20)` complex-cell `5 x 9 x 768` pooling,
//!      projected via `DSWGT007` `(w_cell, b_cell, w_vsp)` into `5 x 9 x (C_grid + 3)` + `128`-dim `IT_VSP`.

use nef_core::{NefError, Result};
use std::path::Path;

pub const VISION_WEIGHTS_MAGIC_V7: &[u8; 8] = b"DSWGT007";
pub const VISION_WEIGHTS_MAGIC_V8: &[u8; 8] = b"DSWGT008";
pub const VISION_WEIGHTS_MAGIC_V9: &[u8; 8] = b"DSWGT009";

pub const RETINA_W: usize = 160;
pub const RETINA_H: usize = 100;
pub const C1_V7: usize = 32;
pub const C2_V7: usize = 96;
pub const C3_V7: usize = 160;
pub const GRID_E: usize = 5;
pub const GRID_A: usize = 9;
pub const FLOW_CHANNELS: usize = 3;
pub const VSP_DIM_V7: usize = 128;
pub const RAW_CELL_DIM_V7: usize = 4 * (C3_V7 + C1_V7); // 768
pub const RAW_CELL_DIM_V9: usize = RAW_CELL_DIM_V7 + 2 * C2_V7; // 960 (+V2_mean 96 + MT_mean 96)

// Phase 4.2 High-Acuity Central Macular Fovea (`DSWGT008` / `DSWGT009`) on 50x80 V1/D1 + 25x40 V2/MT & 42x80 flow (`2.51 deg/bin`)
pub const FOV_E: usize = 3;
pub const FOV_A: usize = 8;
pub const DEFAULT_C_FOV: usize = 24;
pub const RAW_FOVEA_DIM_V8: usize = 4 * C1_V7 + 2 * C2_V7; // 320: [V1_mean(32), V1_max(32), D1_mean(32), D1_max(32), V2_mean(96), MT_mean(96)]
pub const FOVEA_ELEV_BANDS_42: [(usize, usize); FOV_E] = [(12, 18), (18, 24), (24, 30)];
pub const FOVEA_ELEV_BANDS_V2_25: [(usize, usize); FOV_E] = [(6, 9), (9, 12), (12, 15)];
// v5 (`DSWGT009`) Upward-Shifted Macular Fovea (`y_100 in [12..48)`, exact 2:1 `V2_25`, crosshair `42` centered in band 2!)
pub const FOVEA_ELEV_BANDS_42_V9: [(usize, usize); FOV_E] = [(6, 12), (12, 18), (18, 24)];
pub const FOVEA_ELEV_BANDS_V2_25_V9: [(usize, usize); FOV_E] = [(3, 6), (6, 9), (9, 12)];
// v5 (`DSWGT009`) Melee-Safe Temporal-ONLY Lower-Weapon Motion Mask (`diff` & flow `it` ONLY; static RGB 100% unmasked!)
pub const WEAPON_MASK_Y0_100: usize = 46;
pub const WEAPON_MASK_Y1_100: usize = 84;
pub const WEAPON_MASK_X0_160: usize = 58;
pub const WEAPON_MASK_X1_160: usize = 104;
pub const WEAPON_MASK_Y0_42: usize = 23;
pub const WEAPON_MASK_Y1_42: usize = 42;
pub const WEAPON_MASK_X0_80: usize = 29;
pub const WEAPON_MASK_X1_80: usize = 52;
// Exact integer 25x40 wide-field V2/MT elevation bands (`DSWGT009` 5x9 multi-scale pooling)
pub const ELEV_BANDS_V2_5: [(usize, usize); GRID_E] = [(0, 4), (4, 8), (8, 13), (13, 17), (17, 21)];
pub const FOVEA_X0_80: usize = 32;
pub const FOVEA_BIN_W_80: usize = 2;
pub const FOVEA_X0_40: usize = 16;

pub const FOVEA_EDGES_9: [f32; GRID_A + 1] = [
    0.00, 0.14, 0.27, 0.38, 0.455, 0.545, 0.62, 0.73, 0.86, 1.00,
];

/// Exact crosshair-centered 5 elevation bands on `it_h = 13` (non-HUD `0..11`, crosshair = row `5`).
pub const ELEV_BANDS_IT13: [(usize, usize); GRID_E] = [(0, 2), (2, 4), (4, 7), (7, 9), (9, 11)];

/// Matching 5 elevation bands on `42x80` optical-flow & `50x80` V1/D1 non-HUD (`0..42`) maps.
pub const ELEV_BANDS_FLOW42: [(usize, usize); GRID_E] =
    [(0, 8), (8, 16), (16, 27), (27, 35), (35, 42)];

/// Exact integer column slices matching Python `fovea_col_ranges_9(w)`.
pub fn fovea_col_ranges_9(w: usize) -> [(usize, usize); GRID_A] {
    let mut out = [(0usize, 1usize); GRID_A];
    let wf = w as f32;
    for z in 0..GRID_A {
        let mut x0 = ((FOVEA_EDGES_9[z] * wf + 0.5).floor() as isize).max(0) as usize;
        if w > 0 && x0 >= w {
            x0 = w - 1;
        }
        let mut x1 = ((FOVEA_EDGES_9[z + 1] * wf + 0.5).floor() as isize).max(0) as usize;
        if x1 > w {
            x1 = w;
        }
        if x1 <= x0 {
            x1 = (x0 + 1).min(w);
        }
        out[z] = (x0, x1);
    }
    out
}

/// Exact integer rounded 2x2 box downsample `320x200 -> 160x100` (or nearest-scaled fallback for other sizes),
/// matching `python/doom_spaun/vec_env.py::downsample_2x2_box`.
pub fn downsample_to_retina_160x100(rgb: &[u8], src_w: usize, src_h: usize, dst: &mut [u8]) {
    debug_assert_eq!(dst.len(), RETINA_H * RETINA_W * 3);
    if src_w == 320 && src_h == 200 {
        for y in 0..RETINA_H {
            let y0 = (2 * y) * 320;
            let y1 = (2 * y + 1) * 320;
            for x in 0..RETINA_W {
                let p00 = (y0 + 2 * x) * 3;
                let p01 = p00 + 3;
                let p10 = (y1 + 2 * x) * 3;
                let p11 = p10 + 3;
                let out = (y * RETINA_W + x) * 3;
                for c in 0..3 {
                    let s = rgb[p00 + c] as u16
                        + rgb[p01 + c] as u16
                        + rgb[p10 + c] as u16
                        + rgb[p11 + c] as u16
                        + 2;
                    dst[out + c] = (s >> 2) as u8;
                }
            }
        }
    } else if src_w == RETINA_W && src_h == RETINA_H {
        dst.copy_from_slice(rgb);
    } else {
        for y in 0..RETINA_H {
            let sy = (y * src_h) / RETINA_H;
            for x in 0..RETINA_W {
                let sx = (x * src_w) / RETINA_W;
                let s_off = (sy * src_w + sx) * 3;
                let d_off = (y * RETINA_W + x) * 3;
                dst[d_off..d_off + 3].copy_from_slice(&rgb[s_off..s_off + 3]);
            }
        }
    }
}

/// Extract 9 flash-immune center-surround `STBAR` keybox differential RGB scalars (`keybox - bezel`)
/// from full `320x200` RGB BEFORE HUD masking, matching `vec_env.py::extract_stbar_key_patches`.
pub fn extract_stbar_key_patches(rgb: &[u8], src_w: usize, src_h: usize) -> [f32; 9] {
    if src_w < 250 || src_h < 196 || rgb.len() < src_w * src_h * 3 {
        return [0.0; 9];
    }
    let scale_x = |x: usize| (x * src_w) / 320;
    let scale_y = |y: usize| (y * src_h) / 200;

    let mean_box = |x0: usize, x1: usize, y0: usize, y1: usize| -> [f32; 3] {
        let sx0 = scale_x(x0);
        let sx1 = scale_x(x1).max(sx0 + 1).min(src_w);
        let sy0 = scale_y(y0);
        let sy1 = scale_y(y1).max(sy0 + 1).min(src_h);
        let mut sum = [0.0_f32; 3];
        let mut cnt = 0.0_f32;
        for y in sy0..sy1 {
            for x in sx0..sx1 {
                let off = (y * src_w + x) * 3;
                sum[0] += rgb[off] as f32;
                sum[1] += rgb[off + 1] as f32;
                sum[2] += rgb[off + 2] as f32;
                cnt += 1.0;
            }
        }
        let inv = 1.0 / (cnt.max(1.0) * 255.0);
        [sum[0] * inv, sum[1] * inv, sum[2] * inv]
    };

    let bezel = mean_box(235, 238, 171, 196);
    let boxes = [(171, 176), (181, 186), (191, 196)];
    let mut out = [0.0_f32; 9];
    for (k, &(y0, y1)) in boxes.iter().enumerate() {
        let kb = mean_box(239, 246, y0, y1);
        for c in 0..3 {
            out[k * 3 + c] = (kb[c] - bezel[c]).clamp(-1.0, 1.0);
        }
    }
    out
}

/// Convert `160x100x3` HWC `u8` frame into Weber-Fechner dark-adapted CHW `f32` (`3 * 100 * 160`)
/// with `y >= 84` HUD zero-masked, returning `mean_luma`. Exact match to `weber_fechner_adapt_160x100`.
pub fn weber_fechner_adapt_160x100(rgb160: &[u8], out_chw: &mut [f32]) -> f32 {
    const HW: usize = RETINA_H * RETINA_W;
    const HUD_Y: usize = 84;
    debug_assert_eq!(rgb160.len(), HW * 3);
    debug_assert_eq!(out_chw.len(), 3 * HW);

    let mut luma_sum = 0.0_f32;
    let mut cnt = 0u32;
    for y in (0..HUD_Y).step_by(2) {
        for x in (0..RETINA_W).step_by(2) {
            let off = (y * RETINA_W + x) * 3;
            let r = rgb160[off] as f32 * (1.0 / 255.0);
            let g = rgb160[off + 1] as f32 * (1.0 / 255.0);
            let b = rgb160[off + 2] as f32 * (1.0 / 255.0);
            luma_sum += 0.299 * r + 0.587 * g + 0.114 * b;
            cnt += 1;
        }
    }
    let mean_luma = luma_sum / (cnt.max(1) as f32);
    let gain = (0.34 / (mean_luma + 0.12)).clamp(1.0, 2.35);
    let scale = gain * (1.0 / 255.0);

    for y in 0..HUD_Y {
        for x in 0..RETINA_W {
            let p = y * RETINA_W + x;
            let off = p * 3;
            out_chw[p] = (rgb160[off] as f32 * scale).clamp(0.0, 1.0);
            out_chw[HW + p] = (rgb160[off + 1] as f32 * scale).clamp(0.0, 1.0);
            out_chw[2 * HW + p] = (rgb160[off + 2] as f32 * scale).clamp(0.0, 1.0);
        }
    }
    for y in HUD_Y..RETINA_H {
        let row = y * RETINA_W;
        out_chw[row..row + RETINA_W].fill(0.0);
        out_chw[HW + row..HW + row + RETINA_W].fill(0.0);
        out_chw[2 * HW + row..2 * HW + row + RETINA_W].fill(0.0);
    }
    mean_luma
}

/// 5x5 box-average filter with zero-padding matching `F.avg_pool2d(x, 5, stride=1, padding=2)` (divisor = 25).
fn avg_pool_5x5_zero(src: &[f32], h: usize, w: usize, dst: &mut [f32]) {
    for y in 0..h {
        let y0 = y.saturating_sub(2);
        let y1 = (y + 3).min(h);
        for x in 0..w {
            let x0 = x.saturating_sub(2);
            let x1 = (x + 3).min(w);
            let mut sum = 0.0_f32;
            for yy in y0..y1 {
                let row = yy * w;
                for xx in x0..x1 {
                    sum += src[row + xx];
                }
            }
            dst[y * w + x] = sum * (1.0 / 25.0);
        }
    }
}

/// Flash-immune Dorsal temporal diff (`DSWGT009`):
///   1. Per-channel divisive gain-matching over non-HUD `y in [0..84)` cancels multiplicative
///      DOOM `A_Light1/2` (`extralight`) full-screen flashes (`vc ≈ alpha * vp`).
///   2. Per-channel non-HUD spatial mean subtraction cancels additive pain/pickup tints.
///   3. Zeroes HUD (`y >= 84`) and temporal-ONLY lower-weapon box (`y_100 in [46..84), x_160 in [58..104)`).
/// Exact match to Python `compute_dorsal_diff_v9` (`< 1e-7` parity).
pub fn compute_dorsal_diff_v9(prev_chw: &[f32], cur_chw: &[f32], diff_chw: &mut [f32]) {
    const HW: usize = RETINA_H * RETINA_W;
    const HUD_Y: usize = 84;
    const NH_PX: usize = HUD_Y * RETINA_W;
    const INV_NH: f32 = 1.0 / (NH_PX as f32);
    debug_assert_eq!(prev_chw.len(), 3 * HW);
    debug_assert_eq!(cur_chw.len(), 3 * HW);
    debug_assert_eq!(diff_chw.len(), 3 * HW);
    for c in 0..3 {
        let base = c * HW;
        let mut sum_p = 0.0_f32;
        let mut sum_c = 0.0_f32;
        for i in 0..NH_PX {
            sum_p += prev_chw[base + i];
            sum_c += cur_chw[base + i];
        }
        let mu_p = (sum_p * INV_NH).max(0.02);
        let mu_c = sum_c * INV_NH;
        let alpha = (mu_c / mu_p).clamp(0.65, 1.55);

        let mut sum_d = 0.0_f32;
        for i in 0..NH_PX {
            let d = cur_chw[base + i] - (prev_chw[base + i] * alpha).clamp(0.0, 1.0);
            diff_chw[base + i] = d;
            sum_d += d;
        }
        let mu_d = sum_d * INV_NH;
        for i in 0..NH_PX {
            diff_chw[base + i] -= mu_d;
        }
        diff_chw[base + NH_PX..base + HW].fill(0.0);
        for y in WEAPON_MASK_Y0_100..WEAPON_MASK_Y1_100 {
            let row = base + y * RETINA_W;
            diff_chw[row + WEAPON_MASK_X0_160..row + WEAPON_MASK_X1_160].fill(0.0);
        }
    }
}

/// Melee-safe temporal-ONLY lower-weapon motion mask on CHW `f32` diff slice (`3 * 100 * 160`, `vc - vp`).
/// Leaves static Ventral `RGB` (`vc`) 100% unmasked!
pub fn mask_dorsal_weapon_diff(diff_chw: &mut [f32]) {
    const HW: usize = RETINA_H * RETINA_W;
    debug_assert_eq!(diff_chw.len(), 3 * HW);
    for c in 0..3 {
        let base = c * HW;
        for y in WEAPON_MASK_Y0_100..WEAPON_MASK_Y1_100 {
            let row = base + y * RETINA_W;
            diff_chw[row + WEAPON_MASK_X0_160..row + WEAPON_MASK_X1_160].fill(0.0);
        }
    }
}

/// Exact Rust twin of `compute_flash_immune_flow_maps` (`python/doom_spaun/vision_v7_train.py`).
/// Takes raw (unadapted!) 1-tic `160x100x3` `u8` frames `(prev_rgb160, cur_rgb160)` and returns:
///   `(flow_grid [5 * 9 * 3], fovea_flow [3 * 8 * 3], global_flow_x, global_flow_div)`.
pub fn compute_flash_immune_flow_all(
    prev_rgb160: &[u8],
    cur_rgb160: &[u8],
) -> (
    [f32; GRID_E * GRID_A * FLOW_CHANNELS],
    [f32; FOV_E * FOV_A * FLOW_CHANNELS],
    f32,
    f32,
) {
    compute_flash_immune_flow_all_v(prev_rgb160, cur_rgb160, false)
}

/// Version-aware optical flow (`v9_mode = true` enables temporal-only lower-weapon `it` masking and
/// upward-shifted `DSWGT009` `FOVEA_ELEV_BANDS_42_V9`).
pub fn compute_flash_immune_flow_all_v(
    prev_rgb160: &[u8],
    cur_rgb160: &[u8],
    v9_mode: bool,
) -> (
    [f32; GRID_E * GRID_A * FLOW_CHANNELS],
    [f32; FOV_E * FOV_A * FLOW_CHANNELS],
    f32,
    f32,
) {
    const FH: usize = 42;
    const FW: usize = 80;
    const N: usize = FH * FW;

    let mut lp = [0.0_f32; N];
    let mut lc = [0.0_f32; N];
    let inv_4_255 = 1.0 / (4.0 * 255.0);
    for y in 0..FH {
        let ry0 = (2 * y) * RETINA_W;
        let ry1 = (2 * y + 1) * RETINA_W;
        for x in 0..FW {
            let mut sp = 0.0_f32;
            let mut sc = 0.0_f32;
            for &(row_base, dx) in &[(ry0, 2 * x), (ry0, 2 * x + 1), (ry1, 2 * x), (ry1, 2 * x + 1)]
            {
                let off = (row_base + dx) * 3;
                sp += 0.299 * prev_rgb160[off] as f32
                    + 0.587 * prev_rgb160[off + 1] as f32
                    + 0.114 * prev_rgb160[off + 2] as f32;
                sc += 0.299 * cur_rgb160[off] as f32
                    + 0.587 * cur_rgb160[off + 1] as f32
                    + 0.114 * cur_rgb160[off + 2] as f32;
            }
            lp[y * FW + x] = sp * inv_4_255;
            lc[y * FW + x] = sc * inv_4_255;
        }
    }

    let norm5 = |img: &[f32; N]| -> [f32; N] {
        let mut mu = [0.0_f32; N];
        let mut sq = [0.0_f32; N];
        let mut mu2 = [0.0_f32; N];
        for i in 0..N {
            sq[i] = img[i] * img[i];
        }
        avg_pool_5x5_zero(img, FH, FW, &mut mu);
        avg_pool_5x5_zero(&sq, FH, FW, &mut mu2);
        let mut out = [0.0_f32; N];
        for i in 0..N {
            let std = (mu2[i] - mu[i] * mu[i]).max(0.0).sqrt();
            out[i] = (img[i] - mu[i]) / (std + 0.04);
        }
        out
    };

    let np_img = norm5(&lp);
    let nc_img = norm5(&lc);

    let mut ixix = [0.0_f32; N];
    let mut iyiy = [0.0_f32; N];
    let mut ixiy = [0.0_f32; N];
    let mut ixit = [0.0_f32; N];
    let mut iyit = [0.0_f32; N];
    for y in 0..FH {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(FH - 1);
        for x in 0..FW {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(FW - 1);
            let idx = y * FW + x;
            let ix = 0.5 * (nc_img[y * FW + xp] - nc_img[y * FW + xm]);
            let iy = 0.5 * (nc_img[yp * FW + x] - nc_img[ym * FW + x]);
            let mut it = nc_img[idx] - np_img[idx];
            if v9_mode
                && (WEAPON_MASK_Y0_42..WEAPON_MASK_Y1_42).contains(&y)
                && (WEAPON_MASK_X0_80..WEAPON_MASK_X1_80).contains(&x)
            {
                it = 0.0;
            }
            ixix[idx] = ix * ix;
            iyiy[idx] = iy * iy;
            ixiy[idx] = ix * iy;
            ixit[idx] = ix * it;
            iyit[idx] = iy * it;
        }
    }

    let mut sxx = [0.0_f32; N];
    let mut syy = [0.0_f32; N];
    let mut sxy = [0.0_f32; N];
    let mut sxt = [0.0_f32; N];
    let mut syt = [0.0_f32; N];
    avg_pool_5x5_zero(&ixix, FH, FW, &mut sxx);
    avg_pool_5x5_zero(&iyiy, FH, FW, &mut syy);
    avg_pool_5x5_zero(&ixiy, FH, FW, &mut sxy);
    avg_pool_5x5_zero(&ixit, FH, FW, &mut sxt);
    avg_pool_5x5_zero(&iyit, FH, FW, &mut syt);

    let mut ux = [0.0_f32; N];
    let mut uy = [0.0_f32; N];
    const LAM: f32 = 0.06;
    for i in 0..N {
        let a = sxx[i] + LAM;
        let d = syy[i] + LAM;
        let det = (a * d - sxy[i] * sxy[i]).max(1e-4);
        ux[i] = (-(d * sxt[i] - sxy[i] * syt[i]) / det).clamp(-4.0, 4.0);
        uy[i] = (-(-sxy[i] * sxt[i] + a * syt[i]) / det).clamp(-4.0, 4.0);
    }

    let mut ux_s = [0.0_f32; N];
    let mut uy_s = [0.0_f32; N];
    avg_pool_5x5_zero(&ux, FH, FW, &mut ux_s);
    avg_pool_5x5_zero(&uy, FH, FW, &mut uy_s);

    let mut fx = [0.0_f32; N];
    let mut fy = [0.0_f32; N];
    let mut fd = [0.0_f32; N];
    let mut g_fx_sum = 0.0_f32;
    let mut g_fd_sum = 0.0_f32;
    for y in 0..FH {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(FH - 1);
        for x in 0..FW {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(FW - 1);
            let idx = y * FW + x;
            let div = 0.5
                * ((ux_s[y * FW + xp] - ux_s[y * FW + xm])
                    + (uy_s[yp * FW + x] - uy_s[ym * FW + x]));
            let v_fx = (ux_s[idx] * 0.5).tanh();
            let v_fy = (uy_s[idx] * 0.5).tanh();
            let v_fd = (div / 0.8).tanh();
            fx[idx] = v_fx;
            fy[idx] = v_fy;
            fd[idx] = v_fd;
            g_fx_sum += v_fx;
            g_fd_sum += v_fd;
        }
    }

    let col_ranges = fovea_col_ranges_9(FW);
    let mut flow_grid = [0.0_f32; GRID_E * GRID_A * FLOW_CHANNELS];
    for (ei, &(y0, y1)) in ELEV_BANDS_FLOW42.iter().enumerate() {
        for (ai, &(x0, x1)) in col_ranges.iter().enumerate() {
            let mut sx = 0.0_f32;
            let mut sy = 0.0_f32;
            let mut sd = 0.0_f32;
            let cnt = ((y1 - y0) * (x1 - x0)).max(1) as f32;
            for y in y0..y1 {
                let row = y * FW;
                for x in x0..x1 {
                    let idx = row + x;
                    sx += fx[idx];
                    sy += fy[idx];
                    sd += fd[idx];
                }
            }
            let base = (ei * GRID_A + ai) * FLOW_CHANNELS;
            flow_grid[base] = sx / cnt;
            flow_grid[base + 1] = sy / cnt;
            flow_grid[base + 2] = sd / cnt;
        }
    }

    // Central macular fovea `3 x 8 x 3` flow (`x in [32..48)` in 6x2 bins)
    let fov_bands = if v9_mode {
        FOVEA_ELEV_BANDS_42_V9
    } else {
        FOVEA_ELEV_BANDS_42
    };
    let mut fovea_flow = [0.0_f32; FOV_E * FOV_A * FLOW_CHANNELS];
    for (ei, &(y0, y1)) in fov_bands.iter().enumerate() {
        for ai in 0..FOV_A {
            let x0 = FOVEA_X0_80 + ai * FOVEA_BIN_W_80;
            let x1 = x0 + FOVEA_BIN_W_80;
            let mut sx = 0.0_f32;
            let mut sy = 0.0_f32;
            let mut sd = 0.0_f32;
            let cnt = ((y1 - y0) * (x1 - x0)).max(1) as f32;
            for y in y0..y1 {
                let row = y * FW;
                for x in x0..x1 {
                    let idx = row + x;
                    sx += fx[idx];
                    sy += fy[idx];
                    sd += fd[idx];
                }
            }
            let base = (ei * FOV_A + ai) * FLOW_CHANNELS;
            fovea_flow[base] = sx / cnt;
            fovea_flow[base + 1] = sy / cnt;
            fovea_flow[base + 2] = sd / cnt;
        }
    }

    (
        flow_grid,
        fovea_flow,
        g_fx_sum / (N as f32),
        g_fd_sum / (N as f32),
    )
}

/// Backwards-compatible wrapper returning `(flow_grid_5x9, global_flow_x, global_flow_div)`.
pub fn compute_flash_immune_flow_5x9(
    prev_rgb160: &[u8],
    cur_rgb160: &[u8],
) -> ([f32; GRID_E * GRID_A * FLOW_CHANNELS], f32, f32) {
    let (fg, _, gfx, gfd) = compute_flash_immune_flow_all(prev_rgb160, cur_rgb160);
    (fg, gfx, gfd)
}

/// Exact analytical Nengo LIF rate curve (`tau_rc=0.02, tau_ref=0.002, max_rate=200, intercept=0.015`)
/// normalized by `200 Hz`, matching `_lif_rate_norm_torch` for exact parity testing.
#[inline]
pub fn lif_rate_norm_scalar(x: f32) -> f32 {
    const TAU_RC: f32 = 0.02;
    const TAU_REF: f32 = 0.002;
    const MR: f32 = 200.0;
    const IC: f32 = 0.015;
    let x_thr = 1.0 / (1.0 - ((TAU_REF - 1.0 / MR) / TAU_RC).exp());
    let gain = (1.0 - x_thr) / (IC - 1.0);
    let bias = 1.0 - gain * IC;
    let j = bias + gain * x - 1.0;
    if j > 1e-6 {
        (1.0 / (TAU_REF + TAU_RC * (1.0 / j).ln_1p())) / MR
    } else {
        0.0
    }
}

/// Loaded `DSWGT007` / `DSWGT008` / `DSWGT009` projection weights & metadata (convolutions are uploaded directly to `ComputeBackend`).
#[derive(Clone, Debug)]
pub struct Dswgt007Bundle {
    pub conv_weights: Vec<(Vec<f32>, Vec<f32>)>, // 6 layers: V1, V2, IT, D1, MT, Parietal
    pub c_grid: usize,
    pub vsp_dim: usize,
    pub is_v9: bool,
    pub w_cell: Vec<f32>, // [c_grid * (RAW_CELL_DIM_V9 if is_v9 else RAW_CELL_DIM_V7)]
    pub b_cell: Vec<f32>, // [c_grid]
    pub w_vsp: Vec<f32>,  // [vsp_dim * (45 * c_grid)]
    // Optional `DSWGT008`/`DSWGT009` central macular fovea (`fov_e=3, fov_a=8, c_fov=24`, empty for `DSWGT007`)
    pub fov_e: usize,
    pub fov_a: usize,
    pub c_fov: usize,
    pub w_fovea: Vec<f32>, // [c_fov * RAW_FOVEA_DIM_V8]
    pub b_fovea: Vec<f32>, // [c_fov]
}

impl Dswgt007Bundle {
    pub fn is_v9(&self) -> bool {
        self.is_v9
    }

    pub fn raw_cell_dim(&self) -> usize {
        if self.is_v9 {
            RAW_CELL_DIM_V9
        } else {
            RAW_CELL_DIM_V7
        }
    }

    pub fn has_fovea(&self) -> bool {
        self.c_fov > 0 && !self.w_fovea.is_empty()
    }

    pub fn fovea_dim(&self) -> usize {
        if self.has_fovea() {
            self.fov_e * self.fov_a * (self.c_fov + FLOW_CHANNELS)
        } else {
            0
        }
    }

    pub fn policy_vis_dim(&self) -> usize {
        GRID_E * GRID_A * (self.c_grid + FLOW_CHANNELS) + self.fovea_dim()
    }

    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        if data.len() < 8 + 28 {
            return Err(NefError::Serialization(
                "Truncated DSWGT007/008 header".into(),
            ));
        }
        let (has_fov, is_v9) = match &data[0..8] {
            m if m == VISION_WEIGHTS_MAGIC_V7 => (false, false),
            m if m == VISION_WEIGHTS_MAGIC_V8 => (true, false),
            m if m == VISION_WEIGHTS_MAGIC_V9 => (true, true),
            _ => {
                return Err(NefError::Serialization(
                    "Invalid DSWGT007/008/009 magic".into(),
                ))
            }
        };
        let mut pos = 8usize;
        let read_u32 = |buf: &[u8], p: &mut usize| -> Result<u32> {
            if *p + 4 > buf.len() {
                return Err(NefError::Serialization("EOF reading DSWGT007 u32".into()));
            }
            let v = u32::from_le_bytes(buf[*p..*p + 4].try_into().unwrap());
            *p += 4;
            Ok(v)
        };
        let read_vec = |buf: &[u8], p: &mut usize| -> Result<Vec<f32>> {
            let n = read_u32(buf, p)? as usize;
            let nbytes = n * 4;
            if *p + nbytes > buf.len() {
                return Err(NefError::Serialization("EOF reading DSWGT007 f32 array".into()));
            }
            let mut out = Vec::with_capacity(n);
            for chunk in buf[*p..*p + nbytes].chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            *p += nbytes;
            Ok(out)
        };

        let img_w = read_u32(data, &mut pos)? as usize;
        let img_h = read_u32(data, &mut pos)? as usize;
        let n_layers = read_u32(data, &mut pos)? as usize;
        let ge = read_u32(data, &mut pos)? as usize;
        let ga = read_u32(data, &mut pos)? as usize;
        let c_grid = read_u32(data, &mut pos)? as usize;
        let vsp_dim = read_u32(data, &mut pos)? as usize;

        if (img_w, img_h, n_layers, ge, ga) != (RETINA_W, RETINA_H, 6, GRID_E, GRID_A) {
            return Err(NefError::Serialization(format!(
                "Unsupported DSWGT007 shape: ({img_w}x{img_h}, layers={n_layers}, grid={ge}x{ga})"
            )));
        }

        let mut conv_weights = Vec::with_capacity(6);
        for _ in 0..6 {
            let w = read_vec(data, &mut pos)?;
            let b = read_vec(data, &mut pos)?;
            conv_weights.push((w, b));
        }
        let w_cell = read_vec(data, &mut pos)?;
        let b_cell = read_vec(data, &mut pos)?;
        let w_vsp = read_vec(data, &mut pos)?;

        let raw_cell_dim = if is_v9 {
            RAW_CELL_DIM_V9
        } else {
            RAW_CELL_DIM_V7
        };
        if w_cell.len() != c_grid * raw_cell_dim || b_cell.len() != c_grid {
            return Err(NefError::DimensionMismatch {
                expected: c_grid * raw_cell_dim,
                got: w_cell.len(),
            });
        }
        if w_vsp.len() != vsp_dim * GRID_E * GRID_A * c_grid {
            return Err(NefError::DimensionMismatch {
                expected: vsp_dim * GRID_E * GRID_A * c_grid,
                got: w_vsp.len(),
            });
        }

        let (fov_e, fov_a, c_fov, w_fovea, b_fovea) = if has_fov {
            let fe = read_u32(data, &mut pos)? as usize;
            let fa = read_u32(data, &mut pos)? as usize;
            let cf = read_u32(data, &mut pos)? as usize;
            if (fe, fa) != (FOV_E, FOV_A) {
                return Err(NefError::Serialization(format!(
                    "Unsupported DSWGT008/009 fovea grid: ({fe}x{fa})"
                )));
            }
            let wf = read_vec(data, &mut pos)?;
            let bf = read_vec(data, &mut pos)?;
            if wf.len() != cf * RAW_FOVEA_DIM_V8 || bf.len() != cf {
                return Err(NefError::DimensionMismatch {
                    expected: cf * RAW_FOVEA_DIM_V8,
                    got: wf.len(),
                });
            }
            (fe, fa, cf, wf, bf)
        } else {
            (0, 0, 0, Vec::new(), Vec::new())
        };

        Ok(Self {
            conv_weights,
            c_grid,
            vsp_dim,
            is_v9,
            w_cell,
            b_cell,
            w_vsp,
            fov_e,
            fov_a,
            c_fov,
            w_fovea,
            b_fovea,
        })
    }

    /// Pool multi-scale `V1/D1` (`32x50x80`) + `IT/Parietal` (`160x13x20`) onto `5 x 9 x 768`,
    /// apply `(w_cell, b_cell)` + `ReLU().clamp(0, 2)`, concatenate `flow_grid`, append optional
    /// `DSWGT008` central macular fovea `3 x 8 x (c_fov + 3)`, and project `IT_VSP` (`128`).
    /// Exact match to `VisualCortexV7::forward_pair_chw`!
    pub fn project_grid_and_vsp(
        &self,
        v1_chw: &[f32],
        d1_chw: &[f32],
        v2_chw: &[f32],
        mt_chw: &[f32],
        it_chw: &[f32],
        par_chw: &[f32],
        flow_grid: &[f32; GRID_E * GRID_A * FLOW_CHANNELS],
        fovea_flow: &[f32; FOV_E * FOV_A * FLOW_CHANNELS],
    ) -> (Vec<f32>, Vec<f32>) {
        const IH: usize = 13;
        const IW: usize = 20;
        const IHW: usize = IH * IW;
        const VH: usize = 50;
        const VW: usize = 80;
        const VHW: usize = VH * VW;

        // 2x2 replicate-padded avg_pool2d on IT and Parietal (`it_rf`, `par_rf`)
        let mut it_rf = vec![0.0_f32; C3_V7 * IHW];
        let mut par_rf = vec![0.0_f32; C3_V7 * IHW];
        for c in 0..C3_V7 {
            let base = c * IHW;
            for y in 0..IH {
                let y1 = (y + 1).min(IH - 1);
                for x in 0..IW {
                    let x1 = (x + 1).min(IW - 1);
                    let p00 = base + y * IW + x;
                    let p01 = base + y * IW + x1;
                    let p10 = base + y1 * IW + x;
                    let p11 = base + y1 * IW + x1;
                    it_rf[p00] = 0.25 * (it_chw[p00] + it_chw[p01] + it_chw[p10] + it_chw[p11]);
                    par_rf[p00] =
                        0.25 * (par_chw[p00] + par_chw[p01] + par_chw[p10] + par_chw[p11]);
                }
            }
        }

        let col_it = fovea_col_ranges_9(IW);
        let col_v1 = fovea_col_ranges_9(VW);
        const V2H: usize = 25;
        const V2W: usize = 40;
        const V2HW: usize = V2H * V2W;
        let col_v2 = fovea_col_ranges_9(V2W);
        let c_grid = self.c_grid;
        let raw_dim = self.raw_cell_dim();
        let out_ch = c_grid + FLOW_CHANNELS;
        let mut full_grid = vec![0.0_f32; GRID_E * GRID_A * out_ch];
        let mut vis_flat = vec![0.0_f32; GRID_E * GRID_A * c_grid];
        let mut raw = [0.0_f32; RAW_CELL_DIM_V9];

        for ei in 0..GRID_E {
            let (iy0, iy1) = ELEV_BANDS_IT13[ei];
            let (vy0, vy1) = ELEV_BANDS_FLOW42[ei];
            let (m2y0, m2y1) = ELEV_BANDS_V2_5[ei];
            for ai in 0..GRID_A {
                let (ix0, ix1) = col_it[ai];
                let (vx0, vx1) = col_v1[ai];
                let icnt = ((iy1 - iy0) * (ix1 - ix0)).max(1) as f32;
                let vcnt = ((vy1 - vy0) * (vx1 - vx0)).max(1) as f32;

                // IT max/mean & Parietal max/mean (0..640)
                for c in 0..C3_V7 {
                    let base = c * IHW;
                    let mut imax = f32::NEG_INFINITY;
                    let mut isum = 0.0_f32;
                    let mut pmax = f32::NEG_INFINITY;
                    let mut psum = 0.0_f32;
                    for y in iy0..iy1 {
                        let rb = base + y * IW;
                        for x in ix0..ix1 {
                            let idx = rb + x;
                            let iv = it_rf[idx];
                            if iv > imax {
                                imax = iv;
                            }
                            isum += it_chw[idx];
                            let pv = par_rf[idx];
                            if pv > pmax {
                                pmax = pv;
                            }
                            psum += par_chw[idx];
                        }
                    }
                    raw[c] = imax;
                    raw[C3_V7 + c] = isum / icnt;
                    raw[2 * C3_V7 + c] = pmax;
                    raw[3 * C3_V7 + c] = psum / icnt;
                }

                // V1 max/mean & D1 max/mean (640..768)
                let o4 = 4 * C3_V7;
                for c in 0..C1_V7 {
                    let base = c * VHW;
                    let mut vmax = f32::NEG_INFINITY;
                    let mut vsum = 0.0_f32;
                    let mut dmax = f32::NEG_INFINITY;
                    let mut dsum = 0.0_f32;
                    for y in vy0..vy1 {
                        let rb = base + y * VW;
                        for x in vx0..vx1 {
                            let idx = rb + x;
                            let vv = v1_chw[idx];
                            if vv > vmax {
                                vmax = vv;
                            }
                            vsum += vv;
                            let dv = d1_chw[idx];
                            if dv > dmax {
                                dmax = dv;
                            }
                            dsum += dv;
                        }
                    }
                    raw[o4 + c] = vmax;
                    raw[o4 + C1_V7 + c] = vsum / vcnt;
                    raw[o4 + 2 * C1_V7 + c] = dmax;
                    raw[o4 + 3 * C1_V7 + c] = dsum / vcnt;
                }

                // v5 (`DSWGT009`): Mid-level V2_mean(96) & MT_mean(96) (768..960)
                if self.is_v9 {
                    let (m2x0, m2x1) = col_v2[ai];
                    let m2cnt = ((m2y1 - m2y0) * (m2x1 - m2x0)).max(1) as f32;
                    let o8 = RAW_CELL_DIM_V7;
                    let o9 = o8 + C2_V7;
                    for c in 0..C2_V7 {
                        let base = c * V2HW;
                        let mut v2sum = 0.0_f32;
                        let mut mtsum = 0.0_f32;
                        for y in m2y0..m2y1 {
                            let rb = base + y * V2W;
                            for x in m2x0..m2x1 {
                                let idx = rb + x;
                                v2sum += v2_chw[idx];
                                mtsum += mt_chw[idx];
                            }
                        }
                        raw[o8 + c] = v2sum / m2cnt;
                        raw[o9 + c] = mtsum / m2cnt;
                    }
                }

                let cell_idx = ei * GRID_A + ai;
                let vf_off = cell_idx * c_grid;
                let fg_off = cell_idx * out_ch;
                for k in 0..c_grid {
                    let w_row = &self.w_cell[k * raw_dim..(k + 1) * raw_dim];
                    let mut acc = self.b_cell[k];
                    for d in 0..raw_dim {
                        acc += w_row[d] * raw[d];
                    }
                    let val = acc.clamp(0.0, 2.0);
                    vis_flat[vf_off + k] = val;
                    full_grid[fg_off + k] = val;
                }
                let fl_off = cell_idx * FLOW_CHANNELS;
                full_grid[fg_off + c_grid] = flow_grid[fl_off];
                full_grid[fg_off + c_grid + 1] = flow_grid[fl_off + 1];
                full_grid[fg_off + c_grid + 2] = flow_grid[fl_off + 2];
            }
        }

        // Normalized `IT_VSP` (`[vsp_dim]`)
        let vflat_len = vis_flat.len();
        let mut it_vsp = vec![0.0_f32; self.vsp_dim];
        let mut norm_sq = 0.0_f32;
        for d in 0..self.vsp_dim {
            let row = &self.w_vsp[d * vflat_len..(d + 1) * vflat_len];
            let mut acc = 0.0_f32;
            for i in 0..vflat_len {
                acc += row[i] * vis_flat[i];
            }
            it_vsp[d] = acc;
            norm_sq += acc * acc;
        }
        let inv_n = 1.0 / norm_sq.sqrt().max(1e-5);
        for v in &mut it_vsp {
            *v *= inv_n;
        }

        // Optional Phase 4.2 `DSWGT008` / v5 `DSWGT009` Central Macular Fovea (`3 x 8 x (c_fov + 3)`)
        if self.has_fovea() {
            let fov_ch = self.c_fov + FLOW_CHANNELS;
            full_grid.reserve(self.fov_e * self.fov_a * fov_ch);
            let mut raw_fov = [0.0_f32; RAW_FOVEA_DIM_V8];
            let bands_42 = if self.is_v9 {
                FOVEA_ELEV_BANDS_42_V9
            } else {
                FOVEA_ELEV_BANDS_42
            };
            let bands_v2 = if self.is_v9 {
                FOVEA_ELEV_BANDS_V2_25_V9
            } else {
                FOVEA_ELEV_BANDS_V2_25
            };
            for ei in 0..FOV_E {
                let (y0, y1) = bands_42[ei];
                let (vy0, vy1) = bands_v2[ei];
                let v2_cnt = (vy1 - vy0).max(1) as f32;
                for ai in 0..FOV_A {
                    let x0 = FOVEA_X0_80 + ai * FOVEA_BIN_W_80;
                    let x1 = x0 + FOVEA_BIN_W_80;
                    let vx = FOVEA_X0_40 + ai;
                    let cnt = ((y1 - y0) * (x1 - x0)).max(1) as f32;
                    for c in 0..C1_V7 {
                        let base = c * VHW;
                        let mut vsum = 0.0_f32;
                        let mut vmax = f32::NEG_INFINITY;
                        let mut dsum = 0.0_f32;
                        let mut dmax = f32::NEG_INFINITY;
                        for y in y0..y1 {
                            let rb = base + y * VW;
                            for x in x0..x1 {
                                let idx = rb + x;
                                let vv = v1_chw[idx];
                                vsum += vv;
                                if vv > vmax {
                                    vmax = vv;
                                }
                                let dv = d1_chw[idx];
                                dsum += dv;
                                if dv > dmax {
                                    dmax = dv;
                                }
                            }
                        }
                        raw_fov[c] = vsum / cnt;
                        raw_fov[C1_V7 + c] = vmax;
                        raw_fov[2 * C1_V7 + c] = dsum / cnt;
                        raw_fov[3 * C1_V7 + c] = dmax;
                    }
                    let o4 = 4 * C1_V7;
                    let o5 = o4 + C2_V7;
                    for c in 0..C2_V7 {
                        let base = c * V2HW;
                        let mut v2sum = 0.0_f32;
                        let mut mtsum = 0.0_f32;
                        for y in vy0..vy1 {
                            let idx = base + y * V2W + vx;
                            v2sum += v2_chw[idx];
                            mtsum += mt_chw[idx];
                        }
                        raw_fov[o4 + c] = v2sum / v2_cnt;
                        raw_fov[o5 + c] = mtsum / v2_cnt;
                    }
                    for k in 0..self.c_fov {
                        let w_row =
                            &self.w_fovea[k * RAW_FOVEA_DIM_V8..(k + 1) * RAW_FOVEA_DIM_V8];
                        let mut acc = self.b_fovea[k];
                        for d in 0..RAW_FOVEA_DIM_V8 {
                            acc += w_row[d] * raw_fov[d];
                        }
                        full_grid.push(acc.clamp(0.0, 2.0));
                    }
                    let fl_off = (ei * FOV_A + ai) * FLOW_CHANNELS;
                    full_grid.push(fovea_flow[fl_off]);
                    full_grid.push(fovea_flow[fl_off + 1]);
                    full_grid.push(fovea_flow[fl_off + 2]);
                }
            }
        }

        (full_grid, it_vsp)
    }

    /// Exact analytical 2-D `DSWGT007`/`DSWGT008` forward pass (`_lif_rate_norm_torch` + `conv2d` stride 2 pad 1
    /// + `project_grid_and_vsp`) on a 1-tic raw `160x100x3` `u8` pair `(prev_rgb160, cur_rgb160)`.
    /// Used for `< 1e-5` Python-vs-Rust numerical parity verification (`Gate 3.1` / `Gate 4.2`).
    pub fn forward_analytical_pair(
        &self,
        prev_rgb160: &[u8],
        cur_rgb160: &[u8],
    ) -> (Vec<f32>, Vec<f32>, f32, f32) {
        let (flow_grid, fovea_flow, g_fx, g_div) =
            compute_flash_immune_flow_all_v(prev_rgb160, cur_rgb160, self.is_v9);
        const CH3: usize = 3 * RETINA_H * RETINA_W;
        let mut vp = vec![0.0_f32; CH3];
        let mut vc = vec![0.0_f32; CH3];
        let _ = weber_fechner_adapt_160x100(prev_rgb160, &mut vp);
        let _ = weber_fechner_adapt_160x100(cur_rgb160, &mut vc);
        let mut xd = vec![0.0_f32; 2 * CH3];
        xd[0..CH3].copy_from_slice(&vc);
        if self.is_v9 {
            compute_dorsal_diff_v9(&vp, &vc, &mut xd[CH3..]);
        } else {
            for i in 0..CH3 {
                xd[CH3 + i] = vc[i] - vp[i];
            }
        }

        let conv3x3_s2_p1_lif = |inp: &[f32],
                                 in_c: usize,
                                 in_h: usize,
                                 in_w: usize,
                                 out_c: usize,
                                 w: &[f32],
                                 b: &[f32]|
         -> (Vec<f32>, usize, usize) {
            let out_h = in_h.div_ceil(2);
            let out_w = in_w.div_ceil(2);
            let mut out = vec![0.0_f32; out_c * out_h * out_w];
            for co in 0..out_c {
                let w_co = co * in_c * 9;
                let o_co = co * out_h * out_w;
                let bias = b[co];
                for oy in 0..out_h {
                    let iy0 = (oy * 2) as isize - 1;
                    for ox in 0..out_w {
                        let ix0 = (ox * 2) as isize - 1;
                        let mut acc = bias;
                        for ci in 0..in_c {
                            let in_ci = ci * in_h * in_w;
                            let w_ci = w_co + ci * 9;
                            for ky in 0..3usize {
                                let iy = iy0 + ky as isize;
                                if iy < 0 || iy >= in_h as isize {
                                    continue;
                                }
                                let in_row = in_ci + (iy as usize) * in_w;
                                let w_row = w_ci + ky * 3;
                                for kx in 0..3usize {
                                    let ix = ix0 + kx as isize;
                                    if ix < 0 || ix >= in_w as isize {
                                        continue;
                                    }
                                    acc += inp[in_row + ix as usize] * w[w_row + kx];
                                }
                            }
                        }
                        out[o_co + oy * out_w + ox] = lif_rate_norm_scalar(acc);
                    }
                }
            }
            (out, out_h, out_w)
        };

        let (v1, h1, w1) = conv3x3_s2_p1_lif(
            &vc,
            3,
            RETINA_H,
            RETINA_W,
            C1_V7,
            &self.conv_weights[0].0,
            &self.conv_weights[0].1,
        );
        let (v2, h2, w2) = conv3x3_s2_p1_lif(
            &v1,
            C1_V7,
            h1,
            w1,
            C2_V7,
            &self.conv_weights[1].0,
            &self.conv_weights[1].1,
        );
        let (it, _, _) = conv3x3_s2_p1_lif(
            &v2,
            C2_V7,
            h2,
            w2,
            C3_V7,
            &self.conv_weights[2].0,
            &self.conv_weights[2].1,
        );

        let (d1, dh1, dw1) = conv3x3_s2_p1_lif(
            &xd,
            6,
            RETINA_H,
            RETINA_W,
            C1_V7,
            &self.conv_weights[3].0,
            &self.conv_weights[3].1,
        );
        let (mt, dh2, dw2) = conv3x3_s2_p1_lif(
            &d1,
            C1_V7,
            dh1,
            dw1,
            C2_V7,
            &self.conv_weights[4].0,
            &self.conv_weights[4].1,
        );
        let (par, _, _) = conv3x3_s2_p1_lif(
            &mt,
            C2_V7,
            dh2,
            dw2,
            C3_V7,
            &self.conv_weights[5].0,
            &self.conv_weights[5].1,
        );

        let (grid_flat, it_vsp) =
            self.project_grid_and_vsp(&v1, &d1, &v2, &mt, &it, &par, &flow_grid, &fovea_flow);
        (grid_flat, it_vsp, g_fx, g_div)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flow_is_flash_immune_and_zero_on_static_frame() {
        let mut f1 = vec![0u8; RETINA_H * RETINA_W * 3];
        let mut f2 = vec![0u8; RETINA_H * RETINA_W * 3];
        for y in 0..RETINA_H {
            for x in 0..RETINA_W {
                let v = (((x * 7 + y * 13) % 120) + 40) as u8;
                let off = (y * RETINA_W + x) * 3;
                f1[off] = v;
                f1[off + 1] = v;
                f1[off + 2] = v;
                // Simulate massive global red pain flash (+80 R, *0.7 G/B) with ZERO motion!
                f2[off] = v.saturating_add(80);
                f2[off + 1] = ((v as f32) * 0.7) as u8;
                f2[off + 2] = ((v as f32) * 0.7) as u8;
            }
        }
        let (grid, gfx, gdiv) = compute_flash_immune_flow_5x9(&f1, &f2);
        assert!(gfx.abs() < 0.02, "Pain flash leaked into flow_x: {gfx}");
        assert!(gdiv.abs() < 0.02, "Pain flash leaked into flow_div: {gdiv}");
        assert!(grid.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
    }

    #[test]
    fn stbar_key_patches_cancel_global_flash() {
        let mut img = vec![100u8; 320 * 200 * 3];
        // Paint bright blue keycard in box 0 (x=239..246, y=171..176)
        for y in 171..176 {
            for x in 239..246 {
                let off = (y * 320 + x) * 3;
                img[off] = 40;
                img[off + 1] = 80;
                img[off + 2] = 240;
            }
        }
        let calm = extract_stbar_key_patches(&img, 320, 200);
        // Apply uniform additive red pain flash (+50 R) everywhere
        let mut flashed = img.clone();
        for p in (0..flashed.len()).step_by(3) {
            flashed[p] = flashed[p].saturating_add(50);
        }
        let pain = extract_stbar_key_patches(&flashed, 320, 200);
        for i in 0..9 {
            assert!((calm[i] - pain[i]).abs() < 1e-5, "Key patch flash leak at {i}");
        }
        assert!(calm[2] > 0.45, "Blue keycard delta should be strong: {}", calm[2]);
    }
}
