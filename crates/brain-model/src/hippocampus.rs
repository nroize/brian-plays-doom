//! Zero-GPS Multi-Scale HexSSP Hippocampus (`hippocampus.rs`).
//!
//! 100% biologically pure spatial cognition — ZERO GPS `(x, y, angle)`, ZERO semantic door/lock/sill
//! heuristics, and strictly input-only to `EpropPolicy` (never overrides motor commands!):
//!   - Exact Rust twin of `python/doom_spaun/batched_hipp.py` (`HexSspCore`, `< 1e-5` parity!):
//!       * Per-tic zero-GPS Vestibular Head-Direction Ring `[cos θ, sin θ]` + Fourier HexSSP VCO
//!         path integration (`L_fine = 60u`, `L_coarse = 220u`, `<= 18u/tic`)
//!       * Anti-aliased Voja `[sqrt(0.85) * unit_IT_VSP, sqrt(0.15) * (cos θ, sin θ)]` visual loop
//!         closure (`K = 64` slots, `nov > 0.65`, `std > 0.025`, `> 120u` spacing, `cos > 0.88` &
//!         `8u < dist < 75u` trust gate)
//!       * Lift-gated, USE-suppressed proprioceptive wall stamping at `80u` (`cmd_fwd > 0.35 && obs_fwd < 1.5 && |dz| < 0.5 && use_recent == 0`)
//!       * Consumable `M_unresolved_door` episodic affordance memory (`use_recent > 0 && tactile_stall`, consumed on clean pass-through)
//!       * `33x33` non-inverted topological Bellman wavefront (`WF_ITERS = 32`, 3x3 dilated wall halo, visited-boundary frontier weighting)
//!       * Online `K = 64` Voja + PES place cells predicting `place_safety` (`cues[9] = fam_coarse`)
//!   - Spiking `ComputeBackend` slabs (`hipp_ssp_slabs`, `hd_slab`, `place_slab`) stepping in lockstep
//!     at `dt = 1 ms` across `tiny` / `dev` / `realtime` / `flex` (1.07B) scales.

use crate::config::{ScaleConfig, NUM_PLACE_SCALES};
use nef_core::{ComputeBackend, DeterministicRng, Result, SlabMutableState, Vocabulary};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f32::consts::PI;

pub const HIPP_CUE_DIM: usize = 50;
pub const HEX_SSP_CORE_DIM: usize = 2048;
pub const HEX_VSP_DIM: usize = 128;
pub const WF_RES: usize = 33;
pub const WF_HALF: usize = WF_RES / 2;
pub const WF_STEP: f32 = 80.0;
pub const WF_STEP_COARSE: f32 = 200.0;
pub const WF_ITERS: usize = 32;
pub const VOJA_LC_SLOTS: usize = 128;
pub const VOJA_PLACE_CELLS: usize = 128;

const S2: f32 = std::f32::consts::FRAC_1_SQRT_2;
const SEC_COS: [f32; 8] = [1.0, S2, 0.0, -S2, -1.0, -S2, 0.0, S2];
const SEC_SIN: [f32; 8] = [0.0, S2, 1.0, S2, 0.0, -S2, -1.0, -S2];

/// 50-dim spatial cue output matching `batched_hipp.py` (v5) 1-to-1 (strictly input to `e-prop`!).
#[derive(Clone, Copy, Debug)]
pub struct HippocampusCues {
    pub novelty: f32,
    pub local_familiarity: f32,
    pub frontier_cos: f32,
    pub frontier_sin: f32,
    pub frontier_mag: f32,
    pub salient_cos: f32,
    pub salient_sin: f32,
    pub salient_mag: f32,
    pub place_safety: f32,
    pub fam_coarse: f32,
    pub dist_start_norm: f32,
    pub hd_cos: f32,
    pub hd_sin: f32,
    pub tactile_stall: f32,
    // `[14..18]` coarse ±3,200u global compass scalars
    pub fr_c_cos: f32,
    pub fr_c_sin: f32,
    pub sal_c_cos: f32,
    pub sal_c_sin: f32,
    // `[18..50]` 4 x 8-sector 360-deg egocentric polar spatial rings
    pub ring_frontier: [f32; 8],
    pub ring_salient: [f32; 8],
    pub ring_open: [f32; 8],
    pub ring_unvisited: [f32; 8],
}

impl Default for HippocampusCues {
    fn default() -> Self {
        Self {
            novelty: 1.0,
            local_familiarity: 0.0,
            frontier_cos: 0.0,
            frontier_sin: 0.0,
            frontier_mag: 0.0,
            salient_cos: 0.0,
            salient_sin: 0.0,
            salient_mag: 0.0,
            place_safety: 0.0,
            fam_coarse: 0.0,
            dist_start_norm: 0.0,
            hd_cos: 1.0,
            hd_sin: 0.0,
            tactile_stall: 0.0,
            fr_c_cos: 0.0,
            fr_c_sin: 0.0,
            sal_c_cos: 0.0,
            sal_c_sin: 0.0,
            ring_frontier: [0.0; 8],
            ring_salient: [0.0; 8],
            ring_open: [1.0; 8],
            ring_unvisited: [1.0; 8],
        }
    }
}

impl HippocampusCues {
    pub fn as_array(&self) -> [f32; HIPP_CUE_DIM] {
        let mut out = [0.0_f32; HIPP_CUE_DIM];
        out[0] = self.novelty;
        out[1] = self.local_familiarity;
        out[2] = self.frontier_cos;
        out[3] = self.frontier_sin;
        out[4] = self.frontier_mag;
        out[5] = self.salient_cos;
        out[6] = self.salient_sin;
        out[7] = self.salient_mag;
        out[8] = self.place_safety;
        out[9] = self.fam_coarse;
        out[10] = self.dist_start_norm;
        out[11] = self.hd_cos;
        out[12] = self.hd_sin;
        out[13] = self.tactile_stall;
        out[14] = self.fr_c_cos;
        out[15] = self.fr_c_sin;
        out[16] = self.sal_c_cos;
        out[17] = self.sal_c_sin;
        out[18..26].copy_from_slice(&self.ring_frontier);
        out[26..34].copy_from_slice(&self.ring_salient);
        out[34..42].copy_from_slice(&self.ring_open);
        out[42..50].copy_from_slice(&self.ring_unvisited);
        out
    }

    pub fn from_slice(c: &[f32]) -> Self {
        let mut out = Self::default();
        if c.len() >= 14 {
            out.novelty = c[0];
            out.local_familiarity = c[1];
            out.frontier_cos = c[2];
            out.frontier_sin = c[3];
            out.frontier_mag = c[4];
            out.salient_cos = c[5];
            out.salient_sin = c[6];
            out.salient_mag = c[7];
            out.place_safety = c[8];
            out.fam_coarse = c[9];
            out.dist_start_norm = c[10];
            out.hd_cos = c[11];
            out.hd_sin = c[12];
            out.tactile_stall = c[13];
        }
        if c.len() >= HIPP_CUE_DIM {
            out.fr_c_cos = c[14];
            out.fr_c_sin = c[15];
            out.sal_c_cos = c[16];
            out.sal_c_sin = c[17];
            out.ring_frontier.copy_from_slice(&c[18..26]);
            out.ring_salient.copy_from_slice(&c[26..34]);
            out.ring_open.copy_from_slice(&c[34..42]);
            out.ring_unvisited.copy_from_slice(&c[42..50]);
        }
        out
    }
}

/// 4-channel 2-D Hippocampal HexSSP cognitive map decoded directly from HexSSP spectra
/// in the brain's own zero-GPS cognitive frame (for dashboard visualization & evaluation).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HippocampalMapSnapshot {
    pub grid_res: usize,
    pub bounds: (f32, f32, f32, f32),
    pub agent_x: f32,
    pub agent_y: f32,
    pub agent_angle_rad: f32,
    pub walls: Vec<f32>,
    pub items: Vec<f32>,
    pub enemies: Vec<f32>,
    pub visited: Vec<f32>,
}

/// Build bit-identical positive non-DC, non-Nyquist HexSSP Fourier phase axes `(theta_x, theta_y)`
/// matching `batched_hipp.py::build_hex_ssp_axes` & `nef_core::ssp::SspSpace::new_hexagonal`.
pub fn build_hex_ssp_axes(dim: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    assert!(dim >= 16 && dim.is_power_of_two(), "SSP dim must be a power of 2 >= 16");
    let mut rng = DeterministicRng::from_seed(seed);
    let mut theta_x = vec![0.0_f32; dim];
    let mut theta_y = vec![0.0_f32; dim];

    const SQRT3_HALF: f32 = 0.8660254;
    const HEX_K: [(f32, f32); 3] = [(1.0, 0.0), (-0.5, SQRT3_HALF), (-0.5, -SQRT3_HALF)];

    let half = dim / 2;
    let n_pos = half.saturating_sub(1);
    let n_hex_modules = n_pos / 3;
    let phi_hex = (std::f64::consts::PI / 3.0) * 0.6180339887498949_f64;

    let mut k = 1usize;
    for m in 0..n_hex_modules {
        // Continuous Rayleigh-stratified radial scale + golden-angle hex rotation per module
        let u = 0.04_f64 + 0.92_f64 * ((m as f64 + 0.5) / (n_hex_modules.max(1) as f64));
        let freq = (1.45_f64 * (-2.0_f64 * u.ln()).sqrt()).clamp(0.30, 3.80);
        let base_rot = (m as f64 * phi_hex) % (std::f64::consts::PI / 3.0);
        let rot = base_rot + rng.uniform_range(-0.04, 0.04) as f64;
        let (sr, cr) = rot.sin_cos();

        for &(kx, ky) in &HEX_K {
            let wx = (freq * (cr * kx as f64 - sr * ky as f64)) as f32;
            let wy = (freq * (sr * kx as f64 + cr * ky as f64)) as f32;
            theta_x[k] = wx;
            theta_y[k] = wy;
            theta_x[dim - k] = -wx;
            theta_y[dim - k] = -wy;
            k += 1;
        }
    }

    while k < half {
        let ang = rng.uniform_range(0.0, 2.0 * PI) as f64;
        let u = rng.uniform_range(0.05, 0.95) as f64;
        let freq = (1.45_f64 * (-2.0_f64 * u.ln()).sqrt()).clamp(0.30, 3.80);
        let (s, c) = ang.sin_cos();
        theta_x[k] = (freq * c) as f32;
        theta_y[k] = (freq * s) as f32;
        theta_x[dim - k] = -theta_x[k];
        theta_y[dim - k] = -theta_y[k];
        k += 1;
    }

    (theta_x[1..half].to_vec(), theta_y[1..half].to_vec())
}

/// Bit-exact Rust twin of `python/doom_spaun/batched_hipp.py::BatchedHexSSPHippocampus` (`B = 1`).
#[derive(Clone, Debug)]
pub struct HexSspCore {
    pub m_bins: usize,
    pub vsp_dim: usize,
    pub inv_m: f32,
    wx_fine: Vec<f32>,
    wy_fine: Vec<f32>,
    wx_coarse: Vec<f32>,
    wy_coarse: Vec<f32>,

    // Precomputed relative 33x33 Fourier shift kernels `[M * WF_RES * WF_RES]` (m-major)
    grid_cos_f: Vec<f32>,
    grid_sin_f: Vec<f32>,
    grid_cos_c: Vec<f32>,
    grid_sin_c: Vec<f32>,
    grid_cos_c200: Vec<f32>,
    grid_sin_c200: Vec<f32>,
    center_excl_mask: Vec<f32>,
    disk_idx: Vec<usize>,
    disk_ux: Vec<f32>,
    disk_uy: Vec<f32>,

    // Zero-GPS internal cognitive pose
    pub pose_x: f32,
    pub pose_y: f32,
    pub hd_rad: f32,

    // Unitary HexSSP pose spectra
    pos_f_re: Vec<f32>,
    pos_f_im: Vec<f32>,
    pos_c_re: Vec<f32>,
    pos_c_im: Vec<f32>,

    // Episodic HexSSP memory spectra
    vis_f_re: Vec<f32>,
    vis_f_im: Vec<f32>,
    vis_c_re: Vec<f32>,
    vis_c_im: Vec<f32>,
    rec_f_re: Vec<f32>,
    rec_f_im: Vec<f32>,
    wall_f_re: Vec<f32>,
    wall_f_im: Vec<f32>,
    wall_c_re: Vec<f32>,
    wall_c_im: Vec<f32>,
    sal_f_re: Vec<f32>,
    sal_f_im: Vec<f32>,
    sal_c_re: Vec<f32>,
    sal_c_im: Vec<f32>,

    // Anti-aliased Voja visual loop-closure table (K = 64 slots)
    lc_key_dim: usize,
    lc_keys: Vec<f32>, // [VOJA_LC_SLOTS * lc_key_dim]
    lc_poses: [[f32; 2]; VOJA_LC_SLOTS],
    lc_valid: [bool; VOJA_LC_SLOTS],
    lc_ptr: usize,
    lc_last_write_xy: [f32; 2],

    // Online Voja + PES Place Cells (K = 64)
    pc_centers: [[f32; 2]; VOJA_PLACE_CELLS],
    pc_valid: [bool; VOJA_PLACE_CELLS],
    pc_ptr: usize,
    pc_w_safety: [f32; VOJA_PLACE_CELLS],
    pc_w_reward: [f32; VOJA_PLACE_CELLS],

    use_recent: u8,

    pub last_cues: HippocampusCues,
    pub last_r_novelty: f32,
    pub loop_closures: u64,
}

impl HexSspCore {
    pub fn new(ssp_dim: usize, vsp_dim: usize, l_fine: f32, l_coarse: f32, seed: u64) -> Self {
        let (tx_f, ty_f) = build_hex_ssp_axes(ssp_dim, seed + 17);
        let (tx_c, ty_c) = build_hex_ssp_axes(ssp_dim, seed + 29);
        let m_bins = tx_f.len();
        let inv_m = 1.0 / (m_bins as f32);

        let wx_fine: Vec<f32> = tx_f.iter().map(|&v| v / l_fine).collect();
        let wy_fine: Vec<f32> = ty_f.iter().map(|&v| v / l_fine).collect();
        let wx_coarse: Vec<f32> = tx_c.iter().map(|&v| v / l_coarse).collect();
        let wy_coarse: Vec<f32> = ty_c.iter().map(|&v| v / l_coarse).collect();

        let n_grid = WF_RES * WF_RES;
        let mut grid_cos_f = vec![0.0_f32; m_bins * n_grid];
        let mut grid_sin_f = vec![0.0_f32; m_bins * n_grid];
        let mut grid_cos_c = vec![0.0_f32; m_bins * n_grid];
        let mut grid_sin_c = vec![0.0_f32; m_bins * n_grid];
        let mut grid_cos_c200 = vec![0.0_f32; m_bins * n_grid];
        let mut grid_sin_c200 = vec![0.0_f32; m_bins * n_grid];
        let mut center_excl_mask = vec![0.0_f32; n_grid];
        let mut disk_idx = Vec::with_capacity(n_grid);
        let mut disk_ux = Vec::with_capacity(n_grid);
        let mut disk_uy = Vec::with_capacity(n_grid);
        let r2_max_i = (WF_HALF * WF_HALF) as i32;

        for iy in 0..WF_RES {
            let ry_i = iy as i32 - WF_HALF as i32;
            let ry = ry_i as f32;
            let gy = ry * WF_STEP;
            let gy200 = ry * WF_STEP_COARSE;
            for ix in 0..WF_RES {
                let rx_i = ix as i32 - WF_HALF as i32;
                let rx = rx_i as f32;
                let gx = rx * WF_STEP;
                let gx200 = rx * WF_STEP_COARSE;
                let g_idx = iy * WF_RES + ix;
                center_excl_mask[g_idx] = if rx * rx + ry * ry > 0.5 { 1.0 } else { 0.0 };
                let r2_i = rx_i * rx_i + ry_i * ry_i;
                if r2_i > 0 && r2_i <= r2_max_i {
                    let inv_r = 1.0 / (r2_i as f32).sqrt();
                    disk_idx.push(g_idx);
                    disk_ux.push(rx * inv_r);
                    disk_uy.push(ry * inv_r);
                }
                for m in 0..m_bins {
                    let ph_f = wx_fine[m] * gx + wy_fine[m] * gy;
                    grid_cos_f[m * n_grid + g_idx] = ph_f.cos() * inv_m;
                    grid_sin_f[m * n_grid + g_idx] = ph_f.sin() * inv_m;
                    let ph_c = wx_coarse[m] * gx + wy_coarse[m] * gy;
                    grid_cos_c[m * n_grid + g_idx] = ph_c.cos() * inv_m;
                    grid_sin_c[m * n_grid + g_idx] = ph_c.sin() * inv_m;
                    let ph_c200 = wx_coarse[m] * gx200 + wy_coarse[m] * gy200;
                    grid_cos_c200[m * n_grid + g_idx] = ph_c200.cos() * inv_m;
                    grid_sin_c200[m * n_grid + g_idx] = ph_c200.sin() * inv_m;
                }
            }
        }

        let lc_key_dim = vsp_dim + 2;
        Self {
            m_bins,
            vsp_dim,
            inv_m,
            wx_fine,
            wy_fine,
            wx_coarse,
            wy_coarse,
            grid_cos_f,
            grid_sin_f,
            grid_cos_c,
            grid_sin_c,
            grid_cos_c200,
            grid_sin_c200,
            center_excl_mask,
            disk_idx,
            disk_ux,
            disk_uy,
            pose_x: 0.0,
            pose_y: 0.0,
            hd_rad: 0.0,
            pos_f_re: vec![1.0; m_bins],
            pos_f_im: vec![0.0; m_bins],
            pos_c_re: vec![1.0; m_bins],
            pos_c_im: vec![0.0; m_bins],
            vis_f_re: vec![0.0; m_bins],
            vis_f_im: vec![0.0; m_bins],
            vis_c_re: vec![0.0; m_bins],
            vis_c_im: vec![0.0; m_bins],
            rec_f_re: vec![0.0; m_bins],
            rec_f_im: vec![0.0; m_bins],
            wall_f_re: vec![0.0; m_bins],
            wall_f_im: vec![0.0; m_bins],
            wall_c_re: vec![0.0; m_bins],
            wall_c_im: vec![0.0; m_bins],
            sal_f_re: vec![0.0; m_bins],
            sal_f_im: vec![0.0; m_bins],
            sal_c_re: vec![0.0; m_bins],
            sal_c_im: vec![0.0; m_bins],
            lc_key_dim,
            lc_keys: vec![0.0; VOJA_LC_SLOTS * lc_key_dim],
            lc_poses: [[0.0; 2]; VOJA_LC_SLOTS],
            lc_valid: [false; VOJA_LC_SLOTS],
            lc_ptr: 0,
            lc_last_write_xy: [1e6, 1e6],
            pc_centers: [[0.0; 2]; VOJA_PLACE_CELLS],
            pc_valid: [false; VOJA_PLACE_CELLS],
            pc_ptr: 0,
            pc_w_safety: [0.0; VOJA_PLACE_CELLS],
            pc_w_reward: [0.0; VOJA_PLACE_CELLS],
            use_recent: 0,
            last_cues: HippocampusCues::default(),
            last_r_novelty: 0.0,
            loop_closures: 0,
        }
    }

    pub fn reset(&mut self) {
        self.pose_x = 0.0;
        self.pose_y = 0.0;
        self.hd_rad = 0.0;
        self.pos_f_re.fill(1.0);
        self.pos_f_im.fill(0.0);
        self.pos_c_re.fill(1.0);
        self.pos_c_im.fill(0.0);
        self.vis_f_re.fill(0.0);
        self.vis_f_im.fill(0.0);
        self.vis_c_re.fill(0.0);
        self.vis_c_im.fill(0.0);
        self.rec_f_re.fill(0.0);
        self.rec_f_im.fill(0.0);
        self.wall_f_re.fill(0.0);
        self.wall_f_im.fill(0.0);
        self.wall_c_re.fill(0.0);
        self.wall_c_im.fill(0.0);
        self.sal_f_re.fill(0.0);
        self.sal_f_im.fill(0.0);
        self.sal_c_re.fill(0.0);
        self.sal_c_im.fill(0.0);
        self.lc_keys.fill(0.0);
        self.lc_poses = [[0.0; 2]; VOJA_LC_SLOTS];
        self.lc_valid = [false; VOJA_LC_SLOTS];
        self.lc_ptr = 0;
        self.lc_last_write_xy = [1e6, 1e6];
        self.pc_centers = [[0.0; 2]; VOJA_PLACE_CELLS];
        self.pc_valid = [false; VOJA_PLACE_CELLS];
        self.pc_ptr = 0;
        self.pc_w_safety = [0.0; VOJA_PLACE_CELLS];
        self.pc_w_reward = [0.0; VOJA_PLACE_CELLS];
        self.use_recent = 0;
        self.last_cues = HippocampusCues::default();
        self.last_r_novelty = 0.0;
        self.loop_closures = 0;
    }

    fn shift_pos(&mut self, dx: f32, dy: f32) {
        for m in 0..self.m_bins {
            let ph_f = dx * self.wx_fine[m] + dy * self.wy_fine[m];
            let (sf_i, sf_r) = ph_f.sin_cos();
            let nr = self.pos_f_re[m] * sf_r - self.pos_f_im[m] * sf_i;
            let ni = self.pos_f_re[m] * sf_i + self.pos_f_im[m] * sf_r;
            self.pos_f_re[m] = nr;
            self.pos_f_im[m] = ni;

            let ph_c = dx * self.wx_coarse[m] + dy * self.wy_coarse[m];
            let (sc_i, sc_r) = ph_c.sin_cos();
            let cr = self.pos_c_re[m] * sc_r - self.pos_c_im[m] * sc_i;
            let ci = self.pos_c_re[m] * sc_i + self.pos_c_im[m] * sc_r;
            self.pos_c_re[m] = cr;
            self.pos_c_im[m] = ci;
        }
    }

    fn decode_local_grid(
        m_bins: usize,
        mem_re: &[f32],
        mem_im: &[f32],
        pos_re: &[f32],
        pos_im: &[f32],
        grid_cos: &[f32],
        grid_sin: &[f32],
    ) -> Vec<f32> {
        let n_grid = WF_RES * WF_RES;
        let mut out = vec![0.0_f32; n_grid];
        for m in 0..m_bins {
            let lr = mem_re[m] * pos_re[m] + mem_im[m] * pos_im[m];
            let li = mem_im[m] * pos_re[m] - mem_re[m] * pos_im[m];
            let row_c = &grid_cos[m * n_grid..(m + 1) * n_grid];
            let row_s = &grid_sin[m * n_grid..(m + 1) * n_grid];
            for g in 0..n_grid {
                out[g] += lr * row_c[g] + li * row_s[g];
            }
        }
        for v in &mut out {
            *v = v.clamp(0.0, 1.0);
        }
        out
    }

    fn decode_local_grid_triple(
        m_bins: usize,
        m0_re: &[f32],
        m0_im: &[f32],
        m1_re: &[f32],
        m1_im: &[f32],
        m2_re: &[f32],
        m2_im: &[f32],
        pos_re: &[f32],
        pos_im: &[f32],
        grid_cos: &[f32],
        grid_sin: &[f32],
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let n_grid = WF_RES * WF_RES;
        let mut o0 = vec![0.0_f32; n_grid];
        let mut o1 = vec![0.0_f32; n_grid];
        let mut o2 = vec![0.0_f32; n_grid];
        for m in 0..m_bins {
            let pr = pos_re[m];
            let pi = pos_im[m];
            let l0r = m0_re[m] * pr + m0_im[m] * pi;
            let l0i = m0_im[m] * pr - m0_re[m] * pi;
            let l1r = m1_re[m] * pr + m1_im[m] * pi;
            let l1i = m1_im[m] * pr - m1_re[m] * pi;
            let l2r = m2_re[m] * pr + m2_im[m] * pi;
            let l2i = m2_im[m] * pr - m2_re[m] * pi;
            let row_c = &grid_cos[m * n_grid..(m + 1) * n_grid];
            let row_s = &grid_sin[m * n_grid..(m + 1) * n_grid];
            for g in 0..n_grid {
                let c = row_c[g];
                let s = row_s[g];
                o0[g] += l0r * c + l0i * s;
                o1[g] += l1r * c + l1i * s;
                o2[g] += l2r * c + l2i * s;
            }
        }
        for g in 0..n_grid {
            o0[g] = o0[g].clamp(0.0, 1.0);
            o1[g] = o1[g].clamp(0.0, 1.0);
            o2[g] = o2[g].clamp(0.0, 1.0);
        }
        (o0, o1, o2)
    }

    fn propagate_wavefront(g: &[f32], sources: &[f32], gamma_card: f32) -> Vec<f32> {
        let n = WF_RES * WF_RES;
        let mut cur = sources.to_vec();
        let mut next = vec![0.0_f32; n];

        for _ in 0..WF_ITERS {
            for iy in 0..WF_RES {
                let ym = iy.saturating_sub(1);
                let yp = (iy + 1).min(WF_RES - 1);
                for ix in 0..WF_RES {
                    let xm = ix.saturating_sub(1);
                    let xp = (ix + 1).min(WF_RES - 1);
                    let idx = iy * WF_RES + ix;
                    let c_max = cur[idx]
                        .max(cur[iy * WF_RES + xm])
                        .max(cur[iy * WF_RES + xp])
                        .max(cur[ym * WF_RES + ix])
                        .max(cur[yp * WF_RES + ix]);
                    let prop = g[idx] * (gamma_card * c_max);
                    next[idx] = sources[idx].max(prop);
                }
            }
            std::mem::swap(&mut cur, &mut next);
        }
        cur
    }

    fn extract_egocentric_dir(
        field: &[f32],
        hd_cos: f32,
        hd_sin: f32,
        mag_scale: f32,
    ) -> (f32, f32, f32) {
        let c = WF_HALF;
        let at = |y: usize, x: usize| field[y * WF_RES + x];
        let ve = at(c, c + 1);
        let vw = at(c, c - 1);
        let vn = at(c + 1, c);
        let vs = at(c - 1, c);
        let vmax = ve.max(vw).max(vn.max(vs));
        let vmin = ve.min(vw).min(vn.min(vs));
        let span = vmax - vmin;
        let mag = (span * mag_scale).clamp(0.0, 1.0);
        let temp = (0.09 * vmax).max(1e-4);
        let we = ((ve - vmax) / temp).exp();
        let ww = ((vw - vmax) / temp).exp();
        let wn = ((vn - vmax) / temp).exp();
        let ws = ((vs - vmax) / temp).exp();
        let gx = we - ww;
        let gy = wn - ws;
        let norm = gx.hypot(gy);
        if span <= 1e-4 || norm <= 1e-4 {
            return (0.0, 0.0, mag);
        }
        let ux = gx / norm;
        let uy = gy / norm;
        let ego_fwd = ux * hd_cos + uy * hd_sin;
        let ego_left = -ux * hd_sin + uy * hd_cos;
        (ego_fwd, ego_left, mag)
    }

    #[inline]
    fn sample_bilinear(grid: &[f32], fy: f32, fx: f32) -> f32 {
        let x0 = (fx.floor() as isize).clamp(0, (WF_RES - 2) as isize) as usize;
        let y0 = (fy.floor() as isize).clamp(0, (WF_RES - 2) as isize) as usize;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let idx00 = y0 * WF_RES + x0;
        let top = (1.0 - tx) * grid[idx00] + tx * grid[idx00 + 1];
        let bot = (1.0 - tx) * grid[idx00 + WF_RES] + tx * grid[idx00 + WF_RES + 1];
        (1.0 - ty) * top + ty * bot
    }

    /// Advance zero-GPS HexSSP Hippocampus across a 4-tic (or `k_tics`) self-motion sequence.
    /// Matches `python/doom_spaun/batched_hipp.py::BatchedHexSSPHippocampus::step` to `< 1e-5`!
    pub fn step(
        &mut self,
        subtic_motion: &[[f32; 4]],
        it_vsp: &[f32],
        cmd_fwd: f32,
        cmd_use: f32,
        damage_signal: f32,
    ) -> (HippocampusCues, f32) {
        let deg2rad = PI / 180.0;
        if cmd_use > 0.5 {
            self.use_recent = 6;
        } else {
            self.use_recent = self.use_recent.saturating_sub(1);
        }
        let mut dx_tot = 0.0_f32;
        let mut dy_tot = 0.0_f32;
        let mut speed_sum = 0.0_f32;
        let mut fv_sum = 0.0_f32;
        let mut fv_last = 0.0_f32;
        let mut max_abs_dz = 0.0_f32;

        for &[fv_raw, sv_raw, tv_raw, dz] in subtic_motion {
            let fv = fv_raw.clamp(-48.0, 48.0);
            let sv = sv_raw.clamp(-48.0, 48.0);
            let tv = tv_raw.clamp(-45.0, 45.0);

            let new_hd = self.hd_rad + tv * deg2rad;
            self.hd_rad = new_hd.sin().atan2(new_hd.cos());
            let (s_h, c_h) = self.hd_rad.sin_cos();

            dx_tot += fv * c_h + sv * s_h;
            dy_tot += fv * s_h - sv * c_h;
            speed_sum += fv.hypot(sv);
            fv_sum += fv;
            fv_last = fv;
            max_abs_dz = max_abs_dz.max(dz.abs());
        }
        let mean_fv = fv_sum / (subtic_motion.len().max(1) as f32);
        let tactile_stall_any = cmd_fwd > 0.30 && mean_fv < 1.0 && fv_last < 1.0 && max_abs_dz < 0.5;

        self.pose_x += dx_tot;
        self.pose_y += dy_tot;
        let (hd_sin, hd_cos) = self.hd_rad.sin_cos();

        self.shift_pos(dx_tot, dy_tot);
        for m in 0..self.m_bins {
            let fnm = self.pos_f_re[m].hypot(self.pos_f_im[m]).max(1e-6);
            self.pos_f_re[m] /= fnm;
            self.pos_f_im[m] /= fnm;
            let cnm = self.pos_c_re[m].hypot(self.pos_c_im[m]).max(1e-6);
            self.pos_c_re[m] /= cnm;
            self.pos_c_im[m] /= cnm;
        }

        // 2. Anti-aliased Voja Visual Loop Closure (`K = 64` slots, `< 75u` trust gate!)
        let vlen = self.vsp_dim.min(it_vsp.len());
        let mut vsp_mean = 0.0_f32;
        for &v in &it_vsp[..vlen] {
            vsp_mean += v;
        }
        vsp_mean /= self.vsp_dim.max(1) as f32;
        let mut vsp_var = 0.0_f32;
        let mut vsp_sq = 0.0_f32;
        for i in 0..self.vsp_dim {
            let v = if i < vlen { it_vsp[i] } else { 0.0 };
            let d = v - vsp_mean;
            vsp_var += d * d;
            vsp_sq += v * v;
        }
        // PyTorch `std(dim=1)` uses Bessel's correction (N - 1)
        let vsp_std = (vsp_var / (self.vsp_dim.saturating_sub(1).max(1) as f32)).sqrt();
        let inv_vsp_n = 1.0 / vsp_sq.sqrt().max(1e-5);

        let w_v = 0.85_f32.sqrt();
        let w_h = 0.15_f32.sqrt();
        let mut query_key = vec![0.0_f32; self.lc_key_dim];
        let mut qk_sq = 0.0_f32;
        for i in 0..self.vsp_dim {
            let v = if i < vlen { it_vsp[i] } else { 0.0 };
            let q = (v * inv_vsp_n) * w_v;
            query_key[i] = q;
            qk_sq += q * q;
        }
        query_key[self.vsp_dim] = hd_cos * w_h;
        query_key[self.vsp_dim + 1] = hd_sin * w_h;
        qk_sq += query_key[self.vsp_dim].powi(2) + query_key[self.vsp_dim + 1].powi(2);
        let inv_qk = 1.0 / qk_sq.sqrt().max(1e-5);
        for q in &mut query_key {
            *q *= inv_qk;
        }

        let dist_last_write =
            (self.pose_x - self.lc_last_write_xy[0]).hypot(self.pose_y - self.lc_last_write_xy[1]);

        let mut best_sim = -2.0_f32;
        let mut best_idx = 0usize;
        for k in 0..VOJA_LC_SLOTS {
            if !self.lc_valid[k] {
                continue;
            }
            let row = &self.lc_keys[k * self.lc_key_dim..(k + 1) * self.lc_key_dim];
            let mut s = 0.0_f32;
            for d in 0..self.lc_key_dim {
                s += query_key[d] * row[d];
            }
            if s > best_sim {
                best_sim = s;
                best_idx = k;
            }
        }
        let err_x = self.lc_poses[best_idx][0] - self.pose_x;
        let err_y = self.lc_poses[best_idx][1] - self.pose_y;
        let err_dist = err_x.hypot(err_y);
        if best_sim > 0.88
            && err_dist > 8.0
            && err_dist < 75.0
            && dist_last_write > 100.0
            && vsp_std > 0.025
        {
            let cdx = (0.08 * err_x).clamp(-6.0, 6.0);
            let cdy = (0.08 * err_y).clamp(-6.0, 6.0);
            self.pose_x += cdx;
            self.pose_y += cdy;
            self.shift_pos(cdx, cdy);
            self.loop_closures += 1;
        }

        // 3. Multi-scale HexSSP Visited Map, Path-Length Recency Trace (`rec_f`), & Novelty
        let w_dx = 80.0 * hd_cos;
        let w_dy = 80.0 * hd_sin;
        let mut wp_re = vec![0.0_f32; self.m_bins];
        let mut wp_im = vec![0.0_f32; self.m_bins];
        let rec_decay = (-speed_sum / 160.0).exp();
        let mut fam_f_sum = 0.0_f32;
        let mut fam_c_sum = 0.0_f32;
        let mut rec_f_sum = 0.0_f32;
        let mut ff_a_sum = 0.0_f32;
        let mut rc_a_sum = 0.0_f32;
        for m in 0..self.m_bins {
            let ph = w_dx * self.wx_fine[m] + w_dy * self.wy_fine[m];
            let (si, sr) = ph.sin_cos();
            let wr = self.pos_f_re[m] * sr - self.pos_f_im[m] * si;
            let wi = self.pos_f_re[m] * si + self.pos_f_im[m] * sr;
            wp_re[m] = wr;
            wp_im[m] = wi;

            self.vis_f_re[m] *= 0.9970;
            self.vis_f_im[m] *= 0.9970;
            self.vis_c_re[m] *= 0.9996;
            self.vis_c_im[m] *= 0.9996;
            self.rec_f_re[m] *= rec_decay;
            self.rec_f_im[m] *= rec_decay;

            fam_f_sum += self.vis_f_re[m] * self.pos_f_re[m] + self.vis_f_im[m] * self.pos_f_im[m];
            fam_c_sum += self.vis_c_re[m] * self.pos_c_re[m] + self.vis_c_im[m] * self.pos_c_im[m];
            rec_f_sum += self.rec_f_re[m] * self.pos_f_re[m] + self.rec_f_im[m] * self.pos_f_im[m];
            ff_a_sum += self.vis_f_re[m] * wr + self.vis_f_im[m] * wi;
            rc_a_sum += self.rec_f_re[m] * wr + self.rec_f_im[m] * wi;
        }
        let fam_fine = (fam_f_sum * self.inv_m).clamp(0.0, 1.0);
        let fam_coarse = (fam_c_sum * self.inv_m).clamp(0.0, 1.0);
        let rec_fam = (rec_f_sum * self.inv_m).clamp(0.0, 1.0);
        let ff_a = (ff_a_sum * self.inv_m).clamp(0.0, 1.0);
        let rc_a = (rc_a_sum * self.inv_m).clamp(0.0, 1.0);
        let ahead_rev = if speed_sum > 4.0 {
            (ff_a - rc_a).max(0.0)
        } else {
            0.0
        };
        let revisit = (fam_fine - rec_fam).max(0.0).max(ahead_rev);

        let nov_fine = (1.0 - fam_fine).clamp(0.0, 1.0);
        let nov_coarse = (1.0 - fam_coarse).clamp(0.0, 1.0);
        let novelty = (0.35 * nov_fine + 0.65 * nov_coarse).clamp(0.0, 1.0);
        let local_fam = 1.0 - novelty;

        let wf = 0.48 * nov_fine;
        let wc = 0.32 * nov_coarse;
        let wr_g = 0.48 * (1.0 - rec_fam);
        for m in 0..self.m_bins {
            self.vis_f_re[m] += wf * self.pos_f_re[m];
            self.vis_f_im[m] += wf * self.pos_f_im[m];
            self.vis_c_re[m] += wc * self.pos_c_re[m];
            self.vis_c_im[m] += wc * self.pos_c_im[m];
            self.rec_f_re[m] += wr_g * self.pos_f_re[m];
            self.rec_f_im[m] += wr_g * self.pos_f_im[m];
        }

        if novelty > 0.50 && vsp_std > 0.025 && dist_last_write > 120.0 {
            let slot = self.lc_ptr % VOJA_LC_SLOTS;
            self.lc_keys[slot * self.lc_key_dim..(slot + 1) * self.lc_key_dim]
                .copy_from_slice(&query_key);
            self.lc_poses[slot] = [self.pose_x, self.pose_y];
            self.lc_valid[slot] = true;
            self.lc_ptr += 1;
            self.lc_last_write_xy = [self.pose_x, self.pose_y];
        }

        let mean_speed = speed_sum / (subtic_motion.len().max(1) as f32);

        // 4. Lift-gated, USE-suppressed proprioceptive wall stamping at `80.0u` (fine `wall_f` + coarse `wall_c`!)
        let mut wpc_re = vec![0.0_f32; self.m_bins];
        let mut wpc_im = vec![0.0_f32; self.m_bins];
        let mut cur_w_sum = 0.0_f32;
        let mut cur_wc_sum = 0.0_f32;
        for m in 0..self.m_bins {
            let ph_c = w_dx * self.wx_coarse[m] + w_dy * self.wy_coarse[m];
            let (sci, scr) = ph_c.sin_cos();
            let wcr = self.pos_c_re[m] * scr - self.pos_c_im[m] * sci;
            let wci = self.pos_c_re[m] * sci + self.pos_c_im[m] * scr;
            wpc_re[m] = wcr;
            wpc_im[m] = wci;

            self.wall_f_re[m] *= 0.9994;
            self.wall_f_im[m] *= 0.9994;
            self.wall_c_re[m] *= 0.9998;
            self.wall_c_im[m] *= 0.9998;
            cur_w_sum += self.wall_f_re[m] * wp_re[m] + self.wall_f_im[m] * wp_im[m];
            cur_wc_sum += self.wall_c_re[m] * wcr + self.wall_c_im[m] * wci;
        }
        let cur_w = (cur_w_sum * self.inv_m).clamp(0.0, 1.0);
        let cur_wc = (cur_wc_sum * self.inv_m).clamp(0.0, 1.0);
        if tactile_stall_any && self.use_recent == 0 {
            let w_gain = 0.65 * (1.0 - cur_w);
            let wc_gain = 0.65 * (1.0 - cur_wc);
            for m in 0..self.m_bins {
                self.wall_f_re[m] += w_gain * wp_re[m];
                self.wall_f_im[m] += w_gain * wp_im[m];
                self.wall_c_re[m] += wc_gain * wpc_re[m];
                self.wall_c_im[m] += wc_gain * wpc_im[m];
            }
        }

        // 5. Consumable 2-scale `M_unresolved_door` episodic affordance memory (v5 split-vector `+80u` doorway stamp!)
        let mut goal_wp_sum = 0.0_f32;
        let mut goal_wpc_sum = 0.0_f32;
        let mut goal_here_sum = 0.0_f32;
        let mut goal_c_here_sum = 0.0_f32;
        for m in 0..self.m_bins {
            self.sal_f_re[m] *= 0.9995;
            self.sal_f_im[m] *= 0.9995;
            self.sal_c_re[m] *= 0.99985;
            self.sal_c_im[m] *= 0.99985;
            goal_wp_sum += self.sal_f_re[m] * wp_re[m] + self.sal_f_im[m] * wp_im[m];
            goal_wpc_sum += self.sal_c_re[m] * wpc_re[m] + self.sal_c_im[m] * wpc_im[m];
            goal_here_sum += self.sal_f_re[m] * self.pos_f_re[m] + self.sal_f_im[m] * self.pos_f_im[m];
            goal_c_here_sum +=
                self.sal_c_re[m] * self.pos_c_re[m] + self.sal_c_im[m] * self.pos_c_im[m];
        }
        let goal_wp = (goal_wp_sum * self.inv_m).clamp(0.0, 1.5);
        let goal_wpc = (goal_wpc_sum * self.inv_m).clamp(0.0, 1.5);
        let goal_here = (goal_here_sum * self.inv_m).clamp(0.0, 1.5);
        let goal_c_here = (goal_c_here_sum * self.inv_m).clamp(0.0, 1.5);
        let stamp_door = tactile_stall_any && self.use_recent > 0 && cur_w < 0.35;
        let consume_door = !tactile_stall_any && mean_speed > 1.8 && goal_here > 0.45;
        let st_f = if stamp_door {
            0.60 * (1.0 - goal_wp).max(0.0)
        } else {
            0.0
        };
        let st_c = if stamp_door {
            0.60 * (1.0 - goal_wpc).max(0.0)
        } else {
            0.0
        };
        let cn_f = if consume_door {
            0.85 * goal_here.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let cn_c = if consume_door {
            0.85 * goal_c_here.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if st_f != 0.0 || cn_f != 0.0 {
            for m in 0..self.m_bins {
                self.sal_f_re[m] += st_f * wp_re[m] - cn_f * self.pos_f_re[m];
                self.sal_f_im[m] += st_f * wp_im[m] - cn_f * self.pos_f_im[m];
            }
        }
        if st_c != 0.0 || cn_c != 0.0 {
            for m in 0..self.m_bins {
                self.sal_c_re[m] += st_c * wpc_re[m] - cn_c * self.pos_c_re[m];
                self.sal_c_im[m] += st_c * wpc_im[m] - cn_c * self.pos_c_im[m];
            }
        }

        // 6a. Fine `33x33 @ 80u` (`±1,280u`) non-inverted topological local Bellman wavefront
        let (vis_f_grid, wall_grid, sal_grid) = Self::decode_local_grid_triple(
            self.m_bins,
            &self.vis_f_re,
            &self.vis_f_im,
            &self.wall_f_re,
            &self.wall_f_im,
            &self.sal_f_re,
            &self.sal_f_im,
            &self.pos_f_re,
            &self.pos_f_im,
            &self.grid_cos_f,
            &self.grid_sin_f,
        );
        let vis_c_grid = Self::decode_local_grid(
            self.m_bins,
            &self.vis_c_re,
            &self.vis_c_im,
            &self.pos_c_re,
            &self.pos_c_im,
            &self.grid_cos_c,
            &self.grid_sin_c,
        );

        let n_grid = WF_RES * WF_RES;
        let center_idx = WF_HALF * WF_RES + WF_HALF;
        let mut wb_grid = vec![0.0_f32; n_grid];
        let mut g_front = vec![0.0_f32; n_grid];
        let mut g_goal = vec![0.0_f32; n_grid];
        let mut src_frontier = vec![0.0_f32; n_grid];
        let mut src_goal = vec![0.0_f32; n_grid];
        for i in 0..n_grid {
            let wb = if i == center_idx {
                0.0
            } else {
                ((wall_grid[i] - 0.18) / 0.35).clamp(0.0, 1.0)
            };
            wb_grid[i] = wb;
            src_frontier[i] = (1.0 - vis_c_grid[i]).clamp(0.0, 1.0)
                * (1.0 - vis_f_grid[i]).clamp(0.0, 1.0)
                * (1.0 - wb)
                * self.center_excl_mask[i];
            g_front[i] = ((0.08 + 0.87 * (vis_f_grid[i] / 0.30).clamp(0.0, 1.0)) * (1.0 - wb))
                .clamp(0.0, 0.95);
            src_goal[i] = (sal_grid[i] - 0.12).clamp(0.0, 1.0)
                * (1.0 - wb)
                * self.center_excl_mask[i];
            g_goal[i] = ((0.05 + 0.90 * (vis_f_grid[i] / 0.30).clamp(0.0, 1.0)) * (1.0 - wb))
                .clamp(0.0, 0.95);
        }
        g_front[center_idx] = 0.95;
        g_goal[center_idx] = 0.95;

        let w_act = (if tactile_stall_any { 1.0_f32 } else { 0.0_f32 })
            .max((((cur_w - 0.18) / 0.35).clamp(0.0, 1.0) * 2.0).clamp(0.0, 1.0));
        let fr_gate = ((revisit - 0.12) / 0.20).clamp(0.0, 1.0).max(w_act);

        let wf_frontier = Self::propagate_wavefront(&g_front, &src_frontier, 0.91);
        let wf_salient = Self::propagate_wavefront(&g_goal, &src_goal, 0.91);
        let (fr_cos_raw, fr_sin_raw, fr_mag_raw) =
            Self::extract_egocentric_dir(&wf_frontier, hd_cos, hd_sin, 6.0);
        let (fr_cos, fr_sin, fr_mag) = (
            fr_cos_raw * fr_gate,
            fr_sin_raw * fr_gate,
            fr_mag_raw * fr_gate,
        );
        let (sal_f_cos, sal_f_sin, sal_f_mag) =
            Self::extract_egocentric_dir(&wf_salient, hd_cos, hd_sin, 6.0);

        // 6b. Coarse `33x33 @ 200u` (`±3,200u = 6,400u` span) map-wide geodesic Bellman wavefront
        let (vis_c200, wall_c200, sal_c200) = Self::decode_local_grid_triple(
            self.m_bins,
            &self.vis_c_re,
            &self.vis_c_im,
            &self.wall_c_re,
            &self.wall_c_im,
            &self.sal_c_re,
            &self.sal_c_im,
            &self.pos_c_re,
            &self.pos_c_im,
            &self.grid_cos_c200,
            &self.grid_sin_c200,
        );
        let mut g_front_c = vec![0.0_f32; n_grid];
        let mut g_goal_c = vec![0.0_f32; n_grid];
        let mut src_frontier_c = vec![0.0_f32; n_grid];
        let mut src_goal_c = vec![0.0_f32; n_grid];
        for i in 0..n_grid {
            let wb_c = if i == center_idx {
                0.0
            } else {
                ((wall_c200[i] - 0.22) / 0.35).clamp(0.0, 1.0)
                    * (1.0 - ((vis_c200[i] - 0.55) / 0.25).clamp(0.0, 1.0))
            };
            src_frontier_c[i] =
                (1.0 - vis_c200[i]).clamp(0.0, 1.0) * (1.0 - wb_c) * self.center_excl_mask[i];
            g_front_c[i] = ((0.08 + 0.87 * (vis_c200[i] / 0.30).clamp(0.0, 1.0)) * (1.0 - wb_c))
                .clamp(0.0, 0.95);
            src_goal_c[i] =
                (sal_c200[i] - 0.12).clamp(0.0, 1.0) * (1.0 - wb_c) * self.center_excl_mask[i];
            g_goal_c[i] = ((0.05 + 0.90 * (vis_c200[i] / 0.30).clamp(0.0, 1.0)) * (1.0 - wb_c))
                .clamp(0.0, 0.95);
        }
        g_front_c[center_idx] = 0.95;
        g_goal_c[center_idx] = 0.95;

        let wf_frontier_c = Self::propagate_wavefront(&g_front_c, &src_frontier_c, 0.95);
        let wf_salient_c = Self::propagate_wavefront(&g_goal_c, &src_goal_c, 0.95);
        let (fr_c_cos_raw, fr_c_sin_raw, fr_c_mag_raw) =
            Self::extract_egocentric_dir(&wf_frontier_c, hd_cos, hd_sin, 15.0);
        let (fr_c_cos, fr_c_sin, fr_c_mag) = (
            fr_c_cos_raw * fr_gate,
            fr_c_sin_raw * fr_gate,
            fr_c_mag_raw * fr_gate,
        );
        let (sal_c_cos, sal_c_sin, sal_c_mag) =
            Self::extract_egocentric_dir(&wf_salient_c, hd_cos, hd_sin, 15.0);

        let (sal_cos, sal_sin, sal_mag) = if sal_f_mag >= 0.10 {
            (sal_f_cos, sal_f_sin, sal_f_mag)
        } else {
            (sal_c_cos, sal_c_sin, sal_c_mag)
        };

        // 6c. 32-dim 8-sector 360-deg egocentric polar spatial rings (`cues[18..50]`)
        let mut ring_frontier = [0.0_f32; 8];
        let mut ring_salient = [0.0_f32; 8];
        let mut ring_open = [0.0_f32; 8];
        let mut ring_unvisited = [0.0_f32; 8];
        let half_f = WF_HALF as f32;
        for k in 0..8 {
            let sc = SEC_COS[k];
            let ss = SEC_SIN[k];
            let af = (sc * fr_cos + ss * fr_sin).max(0.0);
            let ac = (sc * fr_c_cos + ss * fr_c_sin).max(0.0);
            ring_frontier[k] = (af * af * fr_mag).max(ac * ac * fr_c_mag);

            let sf = (sc * sal_f_cos + ss * sal_f_sin).max(0.0);
            let sc_v = (sc * sal_c_cos + ss * sal_c_sin).max(0.0);
            ring_salient[k] = (sf * sf * sal_f_mag).max(sc_v * sc_v * sal_c_mag);

            let rx_w = hd_cos * sc - hd_sin * ss;
            let ry_w = hd_sin * sc + hd_cos * ss;
            let open1 = 1.0 - Self::sample_bilinear(&wb_grid, half_f + ry_w, half_f + rx_w);
            let open2 =
                1.0 - Self::sample_bilinear(&wb_grid, half_f + 2.0 * ry_w, half_f + 2.0 * rx_w);
            ring_open[k] = (0.6 * open1 + 0.4 * open2).clamp(0.0, 1.0);
        }

        let mut u_num = [0.0_f32; 8];
        let mut u_den = [0.0_f32; 8];
        for i in 0..self.disk_idx.len() {
            let unvis = (1.0 - vis_c200[self.disk_idx[i]]).clamp(0.0, 1.0);
            let ux = self.disk_ux[i];
            let uy = self.disk_uy[i];
            let ex = hd_cos * ux + hd_sin * uy;
            let ey = -hd_sin * ux + hd_cos * uy;
            for k in 0..8 {
                let d = (ex * SEC_COS[k] + ey * SEC_SIN[k]).max(0.0);
                let w = d * d;
                u_num[k] += w * unvis;
                u_den[k] += w;
            }
        }
        for k in 0..8 {
            ring_unvisited[k] = u_num[k] / u_den[k].max(1e-5);
        }

        // 7. Online Voja + PES Place Cells (`place_safety`)
        let mut act_pc = [0.0_f32; VOJA_PLACE_CELLS];
        let mut act_sum = 0.0_f32;
        const INV_2S2: f32 = 1.0 / (2.0 * 140.0 * 140.0);
        for k in 0..VOJA_PLACE_CELLS {
            if self.pc_valid[k] {
                let dx = self.pc_centers[k][0] - self.pose_x;
                let dy = self.pc_centers[k][1] - self.pose_y;
                let a = (-(dx * dx + dy * dy) * INV_2S2).exp();
                act_pc[k] = a;
                act_sum += a;
            }
        }
        if act_sum < 0.35 {
            let slot = self.pc_ptr % VOJA_PLACE_CELLS;
            act_sum -= act_pc[slot];
            self.pc_centers[slot] = [self.pose_x, self.pose_y];
            self.pc_valid[slot] = true;
            self.pc_w_safety[slot] = 0.0;
            self.pc_w_reward[slot] = 0.0;
            act_pc[slot] = 1.0;
            act_sum += 1.0;
            self.pc_ptr += 1;
        }
        let inv_act = 1.0 / act_sum.max(1e-4);
        let mut place_safety = 0.0_f32;
        for k in 0..VOJA_PLACE_CELLS {
            let na = act_pc[k] * inv_act;
            place_safety += na * self.pc_w_safety[k];
        }
        place_safety = place_safety.clamp(-1.0, 1.0);

        let target_safety = if damage_signal > 0.02 {
            -damage_signal.clamp(0.0, 1.0)
        } else {
            0.15
        };
        let err_safety = target_safety - place_safety;
        for k in 0..VOJA_PLACE_CELLS {
            let na = act_pc[k] * inv_act;
            self.pc_w_safety[k] = (self.pc_w_safety[k] + 0.08 * err_safety * na).clamp(-1.0, 1.0);
        }

        let r_novelty = if mean_speed > 1.8 { novelty } else { 0.0 };
        let dist_start_norm = (self.pose_x.hypot(self.pose_y) / 1200.0).clamp(0.0, 2.0);

        let cues = HippocampusCues {
            novelty,
            local_familiarity: local_fam,
            frontier_cos: fr_cos,
            frontier_sin: fr_sin,
            frontier_mag: fr_mag,
            salient_cos: sal_cos,
            salient_sin: sal_sin,
            salient_mag: sal_mag,
            place_safety,
            fam_coarse,
            dist_start_norm,
            hd_cos,
            hd_sin,
            tactile_stall: if tactile_stall_any { 1.0 } else { 0.0 },
            fr_c_cos,
            fr_c_sin,
            sal_c_cos,
            sal_c_sin,
            ring_frontier,
            ring_salient,
            ring_open,
            ring_unvisited,
        };
        self.last_cues = cues;
        self.last_r_novelty = r_novelty;
        (cues, r_novelty)
    }

    /// Decode a 4-channel `(walls, salient_items, danger_places, visited)` cognitive map snapshot
    /// in the brain's own zero-GPS coordinate frame for visualization & evaluation.
    pub fn query_map_snapshot(
        &self,
        grid_res: usize,
        default_bounds: (f32, f32, f32, f32),
    ) -> HippocampalMapSnapshot {
        let half_span = ((default_bounds.1 - default_bounds.0) * 0.5).max(800.0);
        let bounds = (
            self.pose_x - half_span,
            self.pose_x + half_span,
            self.pose_y - half_span,
            self.pose_y + half_span,
        );
        let n = grid_res * grid_res;
        let mut walls = vec![0.0_f32; n];
        let mut items = vec![0.0_f32; n];
        let mut enemies = vec![0.0_f32; n];
        let mut visited = vec![0.0_f32; n];
        let denom = (grid_res.saturating_sub(1).max(1)) as f32;

        for iy in 0..grid_res {
            let wy = bounds.2 + (iy as f32 / denom) * (bounds.3 - bounds.2);
            for ix in 0..grid_res {
                let wx = bounds.0 + (ix as f32 / denom) * (bounds.1 - bounds.0);
                let idx = iy * grid_res + ix;

                let mut v_acc = 0.0_f32;
                let mut w_acc = 0.0_f32;
                let mut s_acc = 0.0_f32;
                for m in 0..self.m_bins {
                    let ph = wx * self.wx_fine[m] + wy * self.wy_fine[m];
                    let (si, sr) = ph.sin_cos();
                    v_acc += self.vis_f_re[m] * sr + self.vis_f_im[m] * si;
                    w_acc += self.wall_f_re[m] * sr + self.wall_f_im[m] * si;
                    s_acc += self.sal_f_re[m] * sr + self.sal_f_im[m] * si;
                }
                visited[idx] = (v_acc * self.inv_m).clamp(0.0, 1.0);
                walls[idx] = (w_acc * self.inv_m).clamp(0.0, 1.0);
                items[idx] = (s_acc * self.inv_m).clamp(0.0, 1.0);

                // Decode negative-safety place cells into the danger/enemy heatmap channel
                let mut d_val = 0.0_f32;
                for k in 0..VOJA_PLACE_CELLS {
                    if self.pc_valid[k] && self.pc_w_safety[k] < -0.05 {
                        let dx = self.pc_centers[k][0] - wx;
                        let dy = self.pc_centers[k][1] - wy;
                        let a = (-(dx * dx + dy * dy) / (2.0 * 140.0 * 140.0)).exp();
                        d_val += a * (-self.pc_w_safety[k]);
                    }
                }
                enemies[idx] = d_val.clamp(0.0, 1.0);
            }
        }

        HippocampalMapSnapshot {
            grid_res,
            bounds,
            agent_x: self.pose_x,
            agent_y: self.pose_y,
            agent_angle_rad: self.hd_rad,
            walls,
            items,
            enemies,
            visited,
        }
    }
}

/// Full Spiking Hippocampus wrapping `ComputeBackend` slabs + exact `HexSspCore`.
pub struct Hippocampus<B: ComputeBackend> {
    pub ssp_dim: usize,
    pub map_bounds: (f32, f32, f32, f32),
    pub slabs: Vec<B::SlabHandle>,
    pub hd_slab: B::SlabHandle,
    pub place_slab: B::SlabHandle,
    pub core: HexSspCore,

    pub pos_filt: B::VecBuf,
    pub query_filt: B::VecBuf,

    ssp_inputs: Vec<B::VecBuf>,
    ssp_outputs: Vec<B::VecBuf>,
    hd_in: B::VecBuf,
    hd_out: B::VecBuf,
    place_in: B::VecBuf,
    place_out: B::VecBuf,
    place_err: B::VecBuf,

    pub last_x: f32,
    pub last_y: f32,
    pub last_angle_rad: f32,
    pub last_pes_delta: f32,
}

impl<B: ComputeBackend> Hippocampus<B> {
    pub fn new(backend: &B, cfg: &ScaleConfig, _vocab: &mut Vocabulary) -> Result<Self> {
        let ssp_specs = cfg.hippocampus_ssp_specs();
        let mut slabs = Vec::with_capacity(ssp_specs.len());
        let mut ssp_inputs = Vec::with_capacity(ssp_specs.len());
        let mut ssp_outputs = Vec::with_capacity(ssp_specs.len());
        for spec in &ssp_specs {
            slabs.push(backend.create_slab(spec)?);
            ssp_inputs.push(backend.alloc_vec(spec.n_logical_dims)?);
            ssp_outputs.push(backend.alloc_vec(spec.n_logical_dims)?);
        }
        let hd_spec = cfg.head_dir_spec();
        let hd_slab = backend.create_slab(&hd_spec)?;
        let place_spec = cfg.place_cell_spec();
        let place_slab = backend.create_slab(&place_spec)?;

        // Match `train_eprop.py` seed convention (`seed = 2026 + 3` for HexSSP axes when default)
        let core = HexSspCore::new(
            HEX_SSP_CORE_DIM,
            HEX_VSP_DIM,
            cfg.ssp_length_scale,
            cfg.ssp_coarse_length_scale,
            cfg.seed,
        );

        Ok(Self {
            ssp_dim: cfg.ssp_dim,
            map_bounds: cfg.map_bounds,
            slabs,
            hd_slab,
            place_slab,
            core,
            pos_filt: backend.alloc_vec(cfg.ssp_dim)?,
            query_filt: backend.alloc_vec(cfg.ssp_dim)?,
            ssp_inputs,
            ssp_outputs,
            hd_in: backend.alloc_vec(2)?,
            hd_out: backend.alloc_vec(2)?,
            place_in: backend.alloc_vec(NUM_PLACE_SCALES * 2)?,
            place_out: backend.alloc_vec(NUM_PLACE_SCALES * 2)?,
            place_err: backend.alloc_vec(NUM_PLACE_SCALES * 2)?,
            last_x: 0.0,
            last_y: 0.0,
            last_angle_rad: 0.0,
            last_pes_delta: 0.0,
        })
    }

    pub fn reset_episode_memories(&mut self, backend: &B) -> Result<()> {
        self.core.reset();
        self.last_x = 0.0;
        self.last_y = 0.0;
        self.last_angle_rad = 0.0;
        self.last_pes_delta = 0.0;
        backend.zero_vec(&mut self.pos_filt)?;
        backend.zero_vec(&mut self.query_filt)?;
        for v in &mut self.ssp_inputs {
            backend.zero_vec(v)?;
        }
        backend.upload_vec(&mut self.hd_in, &[1.0, 0.0])?;
        backend.zero_vec(&mut self.place_in)?;
        Ok(())
    }

    /// Advance exact 4-tic zero-GPS HexSSP cognitive map and upload neural drives to backend slabs.
    pub fn step_decision_4tic(
        &mut self,
        backend: &B,
        subtic_motion: &[[f32; 4]],
        it_vsp: &[f32],
        cmd_fwd: f32,
        cmd_use: f32,
        damage_signal: f32,
    ) -> Result<(HippocampusCues, f32)> {
        let (cues, r_nov) = self.core.step(
            subtic_motion,
            it_vsp,
            cmd_fwd,
            cmd_use,
            damage_signal,
        );
        self.last_x = self.core.pose_x;
        self.last_y = self.core.pose_y;
        self.last_angle_rad = self.core.hd_rad;

        // Upload live HexSSP pose & vestibular HD ring into spiking backend slabs
        backend.upload_vec(&mut self.hd_in, &[cues.hd_cos, cues.hd_sin])?;

        let mut p_in = [0.0_f32; NUM_PLACE_SCALES * 2];
        let scales = [240.0_f32, 600.0, 1200.0, 2400.0];
        for (i, &sc) in scales.iter().enumerate() {
            p_in[2 * i] = (self.core.pose_x / sc).clamp(-1.0, 1.0);
            p_in[2 * i + 1] = (self.core.pose_y / sc).clamp(-1.0, 1.0);
        }
        backend.upload_vec(&mut self.place_in, &p_in)?;

        // Project HexSSP pose spectrum into backend `ssp_inputs[0]` (pos) & `ssp_inputs[4]` (visited)
        let d = self.ssp_dim;
        let mut pos_host = vec![0.0_f32; d];
        let mut vis_host = vec![0.0_f32; d];
        let m = self.core.m_bins;
        let inv_sqrt = 1.0 / (d as f32).sqrt();
        for i in 0..d {
            let bin = i % m;
            pos_host[i] = (if i < m {
                self.core.pos_f_re[bin]
            } else {
                self.core.pos_f_im[bin]
            }) * inv_sqrt;
            vis_host[i] = (if i < m {
                self.core.vis_f_re[bin]
            } else {
                self.core.vis_f_im[bin]
            }) * inv_sqrt;
        }
        backend.upload_vec(&mut self.ssp_inputs[0], &pos_host)?;
        backend.upload_vec(&mut self.ssp_inputs[4], &vis_host)?;
        backend.upload_vec(&mut self.pos_filt, &pos_host)?;
        backend.upload_vec(&mut self.query_filt, &vis_host)?;

        Ok((cues, r_nov))
    }

    /// Execute one `dt = 1 ms` spiking step across all Hippocampal backend slabs (zero host sync).
    pub fn step_tick(&mut self, backend: &B, dt: f32) -> Result<()> {
        for (slab, (inp, out)) in self
            .slabs
            .iter_mut()
            .zip(self.ssp_inputs.iter().zip(self.ssp_outputs.iter_mut()))
        {
            backend.encode_lif_and_decode(slab, inp, out, dt)?;
        }
        backend.encode_lif_and_decode(&mut self.hd_slab, &self.hd_in, &mut self.hd_out, dt)?;
        backend.encode_lif_and_decode(
            &mut self.place_slab,
            &self.place_in,
            &mut self.place_out,
            dt,
        )?;
        Ok(())
    }

    pub fn take_frame_telemetry(&mut self, backend: &B) -> Result<u64> {
        let mut spikes = 0u64;
        for slab in &mut self.slabs {
            spikes += backend.take_slab_spikes(slab)?;
        }
        spikes += backend.take_slab_spikes(&mut self.hd_slab)?;
        spikes += backend.take_slab_spikes(&mut self.place_slab)?;
        self.last_pes_delta = backend.take_slab_pes_delta(&mut self.place_slab)?;
        let _ = &self.place_err;
        Ok(spikes)
    }

    pub fn readout_cues(&self) -> HippocampusCues {
        self.core.last_cues
    }

    pub fn query_map_snapshot(
        &mut self,
        _backend: &B,
        grid_res: usize,
    ) -> Result<HippocampalMapSnapshot> {
        Ok(self.core.query_map_snapshot(grid_res, self.map_bounds))
    }

    pub fn dump_state(
        &self,
        backend: &B,
    ) -> Result<(Vec<SlabMutableState>, SlabMutableState, SlabMutableState)> {
        let ssp_states = self
            .slabs
            .iter()
            .map(|s| backend.dump_slab_state(s))
            .collect::<Result<Vec<_>>>()?;
        let hd_state = backend.dump_slab_state(&self.hd_slab)?;
        let place_state = backend.dump_slab_state(&self.place_slab)?;
        Ok((ssp_states, hd_state, place_state))
    }

    pub fn load_state(
        &mut self,
        backend: &B,
        ssp_states: &[SlabMutableState],
        hd_state: &SlabMutableState,
        place_state: &SlabMutableState,
    ) -> Result<()> {
        for (slab, st) in self.slabs.iter_mut().zip(ssp_states.iter()) {
            backend.load_slab_state(slab, st)?;
        }
        backend.load_slab_state(&mut self.hd_slab, hd_state)?;
        backend.load_slab_state(&mut self.place_slab, place_state)?;
        Ok(())
    }

    pub fn dump_memories(&self, _backend: &B) -> Result<HashMap<String, Vec<f32>>> {
        let mut m = HashMap::new();
        m.insert(
            "hipp.core.pose".into(),
            vec![
                self.core.pose_x,
                self.core.pose_y,
                self.core.hd_rad,
                self.core.lc_ptr as f32,
                self.core.pc_ptr as f32,
                self.core.lc_last_write_xy[0],
                self.core.lc_last_write_xy[1],
                self.core.use_recent as f32,
            ],
        );
        m.insert("hipp.core.pos_f_re".into(), self.core.pos_f_re.clone());
        m.insert("hipp.core.pos_f_im".into(), self.core.pos_f_im.clone());
        m.insert("hipp.core.pos_c_re".into(), self.core.pos_c_re.clone());
        m.insert("hipp.core.pos_c_im".into(), self.core.pos_c_im.clone());
        m.insert("hipp.core.vis_f_re".into(), self.core.vis_f_re.clone());
        m.insert("hipp.core.vis_f_im".into(), self.core.vis_f_im.clone());
        m.insert("hipp.core.vis_c_re".into(), self.core.vis_c_re.clone());
        m.insert("hipp.core.vis_c_im".into(), self.core.vis_c_im.clone());
        m.insert("hipp.core.rec_f_re".into(), self.core.rec_f_re.clone());
        m.insert("hipp.core.rec_f_im".into(), self.core.rec_f_im.clone());
        m.insert("hipp.core.wall_f_re".into(), self.core.wall_f_re.clone());
        m.insert("hipp.core.wall_f_im".into(), self.core.wall_f_im.clone());
        m.insert("hipp.core.wall_c_re".into(), self.core.wall_c_re.clone());
        m.insert("hipp.core.wall_c_im".into(), self.core.wall_c_im.clone());
        m.insert("hipp.core.sal_f_re".into(), self.core.sal_f_re.clone());
        m.insert("hipp.core.sal_f_im".into(), self.core.sal_f_im.clone());
        m.insert("hipp.core.sal_c_re".into(), self.core.sal_c_re.clone());
        m.insert("hipp.core.sal_c_im".into(), self.core.sal_c_im.clone());
        m.insert("hipp.core.lc_keys".into(), self.core.lc_keys.clone());
        m.insert(
            "hipp.core.lc_poses".into(),
            self.core.lc_poses.iter().flat_map(|p| *p).collect(),
        );
        m.insert(
            "hipp.core.lc_valid".into(),
            self.core
                .lc_valid
                .iter()
                .map(|&b| if b { 1.0 } else { 0.0 })
                .collect(),
        );
        m.insert(
            "hipp.core.pc_centers".into(),
            self.core.pc_centers.iter().flat_map(|p| *p).collect(),
        );
        m.insert(
            "hipp.core.pc_valid".into(),
            self.core
                .pc_valid
                .iter()
                .map(|&b| if b { 1.0 } else { 0.0 })
                .collect(),
        );
        m.insert("hipp.core.pc_w_safety".into(), self.core.pc_w_safety.to_vec());
        m.insert("hipp.core.pc_w_reward".into(), self.core.pc_w_reward.to_vec());
        m.insert("hipp.core.last_cues".into(), self.core.last_cues.as_array().to_vec());
        Ok(m)
    }

    pub fn load_memories(&mut self, _backend: &B, map: &HashMap<String, Vec<f32>>) -> Result<()> {
        if let Some(p) = map.get("hipp.core.pose") {
            if p.len() >= 7 {
                self.core.pose_x = p[0];
                self.core.pose_y = p[1];
                self.core.hd_rad = p[2];
                self.core.lc_ptr = p[3].max(0.0) as usize;
                self.core.pc_ptr = p[4].max(0.0) as usize;
                self.core.lc_last_write_xy = [p[5], p[6]];
                if p.len() >= 8 {
                    self.core.use_recent = p[7].max(0.0).round() as u8;
                }
                self.last_x = self.core.pose_x;
                self.last_y = self.core.pose_y;
                self.last_angle_rad = self.core.hd_rad;
            }
        }
        let cp = |key: &str, dst: &mut [f32]| {
            if let Some(v) = map.get(key) {
                if v.len() == dst.len() {
                    dst.copy_from_slice(v);
                }
            }
        };
        cp("hipp.core.pos_f_re", &mut self.core.pos_f_re);
        cp("hipp.core.pos_f_im", &mut self.core.pos_f_im);
        cp("hipp.core.pos_c_re", &mut self.core.pos_c_re);
        cp("hipp.core.pos_c_im", &mut self.core.pos_c_im);
        cp("hipp.core.vis_f_re", &mut self.core.vis_f_re);
        cp("hipp.core.vis_f_im", &mut self.core.vis_f_im);
        cp("hipp.core.vis_c_re", &mut self.core.vis_c_re);
        cp("hipp.core.vis_c_im", &mut self.core.vis_c_im);
        cp("hipp.core.rec_f_re", &mut self.core.rec_f_re);
        cp("hipp.core.rec_f_im", &mut self.core.rec_f_im);
        cp("hipp.core.wall_f_re", &mut self.core.wall_f_re);
        cp("hipp.core.wall_f_im", &mut self.core.wall_f_im);
        cp("hipp.core.wall_c_re", &mut self.core.wall_c_re);
        cp("hipp.core.wall_c_im", &mut self.core.wall_c_im);
        cp("hipp.core.sal_f_re", &mut self.core.sal_f_re);
        cp("hipp.core.sal_f_im", &mut self.core.sal_f_im);
        cp("hipp.core.sal_c_re", &mut self.core.sal_c_re);
        cp("hipp.core.sal_c_im", &mut self.core.sal_c_im);
        cp("hipp.core.lc_keys", &mut self.core.lc_keys);
        if let Some(v) = map.get("hipp.core.lc_poses") {
            for (k, ch) in v.chunks_exact(2).take(VOJA_LC_SLOTS).enumerate() {
                self.core.lc_poses[k] = [ch[0], ch[1]];
            }
        }
        if let Some(v) = map.get("hipp.core.lc_valid") {
            for (k, &f) in v.iter().take(VOJA_LC_SLOTS).enumerate() {
                self.core.lc_valid[k] = f > 0.5;
            }
        }
        if let Some(v) = map.get("hipp.core.pc_centers") {
            for (k, ch) in v.chunks_exact(2).take(VOJA_PLACE_CELLS).enumerate() {
                self.core.pc_centers[k] = [ch[0], ch[1]];
            }
        }
        if let Some(v) = map.get("hipp.core.pc_valid") {
            for (k, &f) in v.iter().take(VOJA_PLACE_CELLS).enumerate() {
                self.core.pc_valid[k] = f > 0.5;
            }
        }
        cp("hipp.core.pc_w_safety", &mut self.core.pc_w_safety);
        cp("hipp.core.pc_w_reward", &mut self.core.pc_w_reward);
        if let Some(c) = map.get("hipp.core.last_cues") {
            if c.len() >= 14 {
                self.core.last_cues = HippocampusCues::from_slice(c);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_ssp_core_five_topology_and_unresolved_door() {
        let mut h = HexSspCore::new(HEX_SSP_CORE_DIM, HEX_VSP_DIM, 60.0, 160.0, 2026);
        let vsp = vec![0.1_f32; 128];

        // 1. Lift-gate & USE-suppressed wall stamping + M_unresolved_door consumption
        let lift_motion = [[0.0, 0.0, 0.0, 2.0]; 4];
        let (c_lift, _) = h.step(&lift_motion, &vsp, 0.8, 0.0, 0.0);
        assert_eq!(c_lift.tactile_stall, 0.0);
        assert!(h.wall_f_re.iter().all(|&v| v == 0.0));

        // Locked door bump (`USE=1` + stalled) must NOT brick wall_f, MUST stamp M_unresolved_door!
        let flat_stall = [[0.0, 0.0, 0.0, 0.0]; 4];
        let (c_door, _) = h.step(&flat_stall, &vsp, 0.8, 1.0, 0.0);
        assert_eq!(c_door.tactile_stall, 1.0);
        assert!(h.wall_f_re.iter().all(|&v| v == 0.0));
        let sal_before = h.sal_f_re.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(sal_before > 1.0);

        // Passing cleanly through (+80u doorway) after unlocking consumes M_unresolved_door!
        let pass_motion = [[5.0, 0.0, 0.0, 0.0]; 4];
        for _ in 0..6 {
            let _ = h.step(&pass_motion, &vsp, 0.8, 0.0, 0.0);
        }
        let sal_after = h.sal_f_re.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(sal_after < sal_before * 0.5, "sal_before={sal_before}, sal_after={sal_after}");

        // 2. T1: Fresh straight 800u corridor -> revisit+wall gate stays 0.0 (zero smooth-turn velocity lag!)
        h.reset();
        let fwd_motion = [[8.0, 0.0, 0.0, 0.0]; 4];
        let mut max_mag = 0.0_f32;
        for step in 0..25 {
            let (c, _) = h.step(&fwd_motion, &vsp, 0.8, 0.0, 0.0);
            if step >= 2 {
                max_mag = max_mag.max(c.frontier_mag);
            }
        }
        assert!(max_mag < 1e-4, "T1 fresh corridor leaked ungated frontier: max_mag={max_mag}");

        // 3. T2a: 1-wall front bump (USE=0) -> turns away from wall (`fr_cos < 0.05`)!
        for _ in 0..5 {
            let _ = h.step(&flat_stall, &vsp, 0.8, 0.0, 0.0);
        }
        assert!(
            h.last_cues.frontier_cos < 0.05,
            "T2a 1-wall bump failed to turn away: fr_cos={}",
            h.last_cues.frontier_cos
        );
        // 3b. T2b: 3-wall dead end (also stamp N and S walls) -> crisp 180-deg U-turn (`fr_cos < -0.90`)!
        let turn_90 = [[0.0, 0.0, 22.5, 0.0]; 4];
        let turn_neg90 = [[0.0, 0.0, -22.5, 0.0]; 4];
        let _ = h.step(&turn_90, &vsp, 0.0, 0.0, 0.0);
        for _ in 0..5 {
            let _ = h.step(&flat_stall, &vsp, 0.8, 0.0, 0.0);
        }
        let _ = h.step(&turn_neg90, &vsp, 0.0, 0.0, 0.0);
        let _ = h.step(&turn_neg90, &vsp, 0.0, 0.0, 0.0);
        for _ in 0..5 {
            let _ = h.step(&flat_stall, &vsp, 0.8, 0.0, 0.0);
        }
        let _ = h.step(&turn_90, &vsp, 0.0, 0.0, 0.0);
        assert!(
            h.last_cues.frontier_cos < -0.90,
            "T2b 3-wall dead-end U-turn failed: fr_cos={}",
            h.last_cues.frontier_cos
        );

        // 4. T3: Turn 180 deg and walk out of dead-end -> frontier_cos > +0.80!
        let _ = h.step(&turn_90, &vsp, 0.0, 0.0, 0.0);
        let _ = h.step(&turn_90, &vsp, 0.0, 0.0, 0.0);
        let mut exit_min_cos = 1.0_f32;
        for _ in 0..10 {
            let (c, _) = h.step(&fwd_motion, &vsp, 0.8, 0.0, 0.0);
            exit_min_cos = exit_min_cos.min(c.frontier_cos);
        }
        assert!(exit_min_cos > 0.80, "T3 dead-end exit failed: min_cos={exit_min_cos}");
    }
}
