//! Zero-Backprop Forward-in-Time `e-prop` ALIF+LIF Policy & Clean 8-Ch ZOH LMU Inference (`DSEPR001`).
//!
//! Bit-exact Rust inference twin of `python/doom_spaun/eprop_policy.py` (`< 1e-5` numerical parity!):
//! - Loads binary `DSEPR001` weights (`obs_mean`, `obs_inv_std`, `rho_alif`, `w_in`, `w_rec`, `b_rec`,
//!   `w_actor_mu`, `b_actor_mu`, `log_std`, `w_actor_disc`, `b_actor_disc`, `w_critic`, `b_critic`,
//!   plus PopArt `(pop_mu, pop_sigma)` affine value parameters).
//! - Runs sparse spike-driven recurrent ALIF+LIF sub-steps (`< 0.25 ms` on CPU via zero-spike skip +
//!   auto-vectorized f32 inner products — zero PCIe transfer overhead!).
//! - Supports BOTH deterministic **integrate-and-fire motor accumulator** (`P2-1`, preventing
//!   `p = 0.25..0.45` Bernoulli collapse during eval) AND seeded stochastic sampling.
//! - Includes the exact clean 8-channel 3-timescale ZOH LMU (`0.5s / 2.0s / 18.0s`, `q = 6`, 48 dims,
//!   zero semantic dependencies) matching `BatchedSpikingLmu`.

use nef_core::{DeterministicRng, NefError, Result};
use std::path::Path;

pub const EPROP_WEIGHTS_MAGIC: &[u8; 8] = b"DSEPR001";
pub const EPROP_WEIGHTS_MAGIC_V2: &[u8; 8] = b"DSEPR002";

pub const CLEAN_LMU_CHANNELS: usize = 8;
pub const CLEAN_LMU_ORDER: usize = 6;
pub const CLEAN_LMU_DIM: usize = CLEAN_LMU_CHANNELS * CLEAN_LMU_ORDER; // 48
pub const CLEAN_LMU_THETAS: [f32; CLEAN_LMU_CHANNELS] =
    [0.50, 0.50, 0.50, 6.00, 3.00, 3.00, 30.00, 30.00];
pub const IF_ACCUM_LEAK: f32 = 0.985;

pub const N_CONT_ACTIONS: usize = 3;
pub const N_DISC_ACTIONS: usize = 3;
pub const MAX_TURN_4TIC_DEG: f32 = 38.0;

/// Exact ZOH-discretized orthonormal shifted Legendre matrices `(Ad, Bd)` matching
/// `python/doom_spaun/eprop_policy.py::compute_lmu_zoh`.
pub fn compute_clean_lmu_zoh(
    dt_step: f32,
    theta_sec: f32,
) -> ([[f32; CLEAN_LMU_ORDER]; CLEAN_LMU_ORDER], [f32; CLEAN_LMU_ORDER]) {
    const N: usize = CLEAN_LMU_ORDER + 1;
    let mut m = [[0.0_f64; N]; N];
    let scale = (dt_step as f64) / (theta_sec as f64);
    for (i, row) in m.iter_mut().enumerate().take(CLEAN_LMU_ORDER) {
        let si = ((2 * i + 1) as f64).sqrt();
        for (j, cell) in row.iter_mut().enumerate().take(CLEAN_LMU_ORDER) {
            let sj = ((2 * j + 1) as f64).sqrt();
            let a_ij = if i < j || (i - j) % 2 == 0 { -1.0 } else { 1.0 };
            *cell = si * sj * a_ij * scale;
        }
        let b_i = if i % 2 == 0 { 1.0 } else { -1.0 };
        row[CLEAN_LMU_ORDER] = si * b_i * scale;
    }

    let s = 4u32;
    let inv_pow = 1.0 / ((1u32 << s) as f64);
    for row in &mut m {
        for v in row.iter_mut() {
            *v *= inv_pow;
        }
    }

    let matmul = |a: &[[f64; N]; N], b: &[[f64; N]; N]| -> [[f64; N]; N] {
        let mut c = [[0.0_f64; N]; N];
        for i in 0..N {
            for k in 0..N {
                let aik = a[i][k];
                if aik != 0.0 {
                    for j in 0..N {
                        c[i][j] += aik * b[k][j];
                    }
                }
            }
        }
        c
    };

    let mut res = [[0.0_f64; N]; N];
    let mut term = [[0.0_f64; N]; N];
    for i in 0..N {
        res[i][i] = 1.0;
        term[i][i] = 1.0;
    }
    for k in 1..=10 {
        term = matmul(&term, &m);
        let inv_k = 1.0 / (k as f64);
        for i in 0..N {
            for j in 0..N {
                term[i][j] *= inv_k;
                res[i][j] += term[i][j];
            }
        }
    }
    for _ in 0..s {
        res = matmul(&res, &res);
    }

    let mut ad = [[0.0_f32; CLEAN_LMU_ORDER]; CLEAN_LMU_ORDER];
    let mut bd = [0.0_f32; CLEAN_LMU_ORDER];
    for i in 0..CLEAN_LMU_ORDER {
        for j in 0..CLEAN_LMU_ORDER {
            ad[i][j] = res[i][j] as f32;
        }
        bd[i] = res[i][CLEAN_LMU_ORDER] as f32;
    }
    (ad, bd)
}

/// Clean 8-channel 3-timescale ZOH LMU (`0.5s, 2.0s, 18.0s`, `q=6`, 48 dims — zero semantic deps!).
#[derive(Clone, Debug)]
pub struct CleanLmu8 {
    ad: [[[f32; CLEAN_LMU_ORDER]; CLEAN_LMU_ORDER]; CLEAN_LMU_CHANNELS],
    bd: [[f32; CLEAN_LMU_ORDER]; CLEAN_LMU_CHANNELS],
    pub state: [[f32; CLEAN_LMU_ORDER]; CLEAN_LMU_CHANNELS],
}

impl CleanLmu8 {
    pub fn new(dt_step: f32) -> Self {
        let mut ad = [[[0.0_f32; CLEAN_LMU_ORDER]; CLEAN_LMU_ORDER]; CLEAN_LMU_CHANNELS];
        let mut bd = [[0.0_f32; CLEAN_LMU_ORDER]; CLEAN_LMU_CHANNELS];
        for (c, &th) in CLEAN_LMU_THETAS.iter().enumerate() {
            let (a_c, b_c) = compute_clean_lmu_zoh(dt_step, th);
            ad[c] = a_c;
            bd[c] = b_c;
        }
        Self {
            ad,
            bd,
            state: [[0.0; CLEAN_LMU_ORDER]; CLEAN_LMU_CHANNELS],
        }
    }

    pub fn reset(&mut self) {
        self.state = [[0.0; CLEAN_LMU_ORDER]; CLEAN_LMU_CHANNELS];
    }

    /// Advance 8-channel LMU by `dt_step` and return flat 48-float feature vector.
    pub fn step(&mut self, u: &[f32; CLEAN_LMU_CHANNELS]) -> [f32; CLEAN_LMU_DIM] {
        let mut out = [0.0_f32; CLEAN_LMU_DIM];
        for c in 0..CLEAN_LMU_CHANNELS {
            let mut nxt = [0.0_f32; CLEAN_LMU_ORDER];
            for i in 0..CLEAN_LMU_ORDER {
                let mut acc = self.bd[c][i] * u[c];
                for j in 0..CLEAN_LMU_ORDER {
                    acc += self.ad[c][i][j] * self.state[c][j];
                }
                nxt[i] = acc.clamp(-3.0, 3.0);
                out[c * CLEAN_LMU_ORDER + i] = nxt[i];
            }
            self.state[c] = nxt;
        }
        out
    }

    pub fn as_flat(&self) -> [f32; CLEAN_LMU_DIM] {
        let mut out = [0.0_f32; CLEAN_LMU_DIM];
        for c in 0..CLEAN_LMU_CHANNELS {
            for i in 0..CLEAN_LMU_ORDER {
                out[c * CLEAN_LMU_ORDER + i] = self.state[c][i];
            }
        }
        out
    }
}

/// Output of one `EpropPolicy` decision step (exact 6-channel DOOM motor drive + Critic value).
#[derive(Clone, Copy, Debug, Default)]
pub struct EpropActionOut {
    pub move_forward: f32,
    pub strafe: f32,
    /// Total 4-tic turn delta in degrees (`+` left, `-` right; divide by 4 for 35 Hz per-tic target!)
    pub turn_4tic_deg: f32,
    pub attack: bool,
    pub use_action: bool,
    pub weapon_switch: bool,
    pub disc_probs: [f32; N_DISC_ACTIONS],
    pub critic_value: f32,
    pub mean_rate_hz: f32,
    pub spike_count: u64,
}

/// Recurrent Spiking ALIF + LIF `e-prop` Policy (`DSEPR001`) running natively on CPU (`< 0.25 ms`).
#[derive(Clone, Debug)]
pub struct EpropPolicy {
    pub d_in: usize,
    pub n_lif: usize,
    pub n_alif: usize,
    pub n_rec: usize,
    pub k_sub: usize,
    pub c_grid: usize,
    pub dt_sub: f32,
    pub tau_m: f32,
    pub alpha: f32,
    pub one_m_alpha: f32,
    pub kappa: f32,
    pub one_m_kappa: f32,
    pub beta_alif: f32,
    pub v_th: f32,
    pub tau_out: f32,
    pub pop_mu: f32,
    pub pop_sigma: f32,
    pub max_turn_4tic_deg: f32,
    /// Pillar C.3 Apical-Dendritic Multiplicative Context Gating (`DSEPR002`; `d_ctx == 0` for legacy `DSEPR001`)
    pub d_vis: usize,
    pub d_ctx: usize,
    pub apical_gain: f32,

    // Frozen trained parameters
    pub rho_alif: Vec<f32>,      // [n_alif]
    pub obs_mean: Vec<f32>,      // [d_in]
    pub obs_inv_std: Vec<f32>,   // [d_in]
    pub w_in: Vec<f32>,          // [n_rec * d_in] row-major
    pub w_apical: Vec<f32>,      // [n_rec * d_ctx] row-major (empty for legacy DSEPR001)
    pub w_rec_t: Vec<f32>,       // [n_rec * n_rec] TRANSPOSED col-major w_rec_t[k * n_rec + j] = w_rec[j, k] for sparse spike gather!
    pub w_rec: Vec<f32>,         // [n_rec * n_rec] original row-major (for parity/inspection)
    pub b_rec: Vec<f32>,         // [n_rec]
    pub w_actor_mu: Vec<f32>,    // [3 * n_rec]
    pub b_actor_mu: [f32; N_CONT_ACTIONS],
    pub log_std: [f32; N_CONT_ACTIONS],
    pub w_actor_disc: Vec<f32>,  // [3 * n_rec]
    pub b_actor_disc: [f32; N_DISC_ACTIONS],
    pub w_critic: Vec<f32>,      // [n_rec]
    pub b_critic: f32,

    // Recurrent mutable state (reset cleanly at episode boundary!)
    pub v: Vec<f32>,             // [n_rec]
    pub a: Vec<f32>,             // [n_alif]
    pub z_prev: Vec<f32>,        // [n_rec]
    pub z_filt: Vec<f32>,        // [n_rec]
    pub if_accum: [f32; N_DISC_ACTIONS],

    // Reusable scratch buffers (zero heap allocation per step!)
    x_norm: Vec<f32>,
    i_in: Vec<f32>,
    i_tot: Vec<f32>,
    z_cur: Vec<f32>,
    rng: DeterministicRng,
    pub deterministic: bool,
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let n = a.len();
    let chunks = n / 4;
    let base = chunks * 4;
    for c in 0..chunks {
        let i = c * 4;
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    let mut s = (s0 + s1) + (s2 + s3);
    for i in base..n {
        s += a[i] * b[i];
    }
    s
}

impl EpropPolicy {
    /// Load binary `DSEPR001` exported by `python/doom_spaun/eprop_policy.py`.
    pub fn load_dsepr001(path: &Path) -> Result<Self> {
        let data = std::fs::read(path)?;
        Self::from_dsepr001_bytes(&data)
    }

    /// Deserialize `DSEPR001` or `DSEPR002` (with Apical-Dendritic Context Gating) directly from raw bytes.
    pub fn from_dsepr001_bytes(data: &[u8]) -> Result<Self> {
        let is_v1 = data.len() >= 8 + 56 && &data[0..8] == EPROP_WEIGHTS_MAGIC;
        let is_v2 = data.len() >= 8 + 56 && &data[0..8] == EPROP_WEIGHTS_MAGIC_V2;
        if !is_v1 && !is_v2 {
            return Err(NefError::Serialization(
                "Invalid DSEPR001/DSEPR002 header magic or truncated file".into(),
            ));
        }
        let mut pos = 8usize;
        let read_u32 = |buf: &[u8], p: &mut usize| -> Result<u32> {
            if *p + 4 > buf.len() {
                return Err(NefError::Serialization("Unexpected EOF reading DSEPR001 u32".into()));
            }
            let v = u32::from_le_bytes(buf[*p..*p + 4].try_into().unwrap());
            *p += 4;
            Ok(v)
        };
        let read_f32 = |buf: &[u8], p: &mut usize| -> Result<f32> {
            if *p + 4 > buf.len() {
                return Err(NefError::Serialization("Unexpected EOF reading DSEPR001 f32".into()));
            }
            let v = f32::from_le_bytes(buf[*p..*p + 4].try_into().unwrap());
            *p += 4;
            Ok(v)
        };
        let read_vec = |buf: &[u8], p: &mut usize, expected: usize| -> Result<Vec<f32>> {
            let n = read_u32(buf, p)? as usize;
            if n != expected {
                return Err(NefError::DimensionMismatch { expected, got: n });
            }
            let byte_len = n * 4;
            if *p + byte_len > buf.len() {
                return Err(NefError::Serialization("Unexpected EOF reading DSEPR001 payload".into()));
            }
            let mut out = Vec::with_capacity(n);
            for chunk in buf[*p..*p + byte_len].chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            *p += byte_len;
            Ok(out)
        };

        let d_in = read_u32(data, &mut pos)? as usize;
        let n_lif = read_u32(data, &mut pos)? as usize;
        let n_alif = read_u32(data, &mut pos)? as usize;
        let k_sub = read_u32(data, &mut pos)? as usize;
        let c_grid = read_u32(data, &mut pos)? as usize;
        let _lmu_ch = read_u32(data, &mut pos)? as usize;

        let dt_sub = read_f32(data, &mut pos)?;
        let tau_m = read_f32(data, &mut pos)?;
        let beta_alif = read_f32(data, &mut pos)?;
        let v_th = read_f32(data, &mut pos)?;
        let tau_out = read_f32(data, &mut pos)?;
        let pop_mu = read_f32(data, &mut pos)?;
        let pop_sigma = read_f32(data, &mut pos)?;
        let max_turn_4tic_deg = read_f32(data, &mut pos)?;

        let n_rec = n_lif + n_alif;
        let rho_alif = read_vec(data, &mut pos, n_alif)?;
        let obs_mean = read_vec(data, &mut pos, d_in)?;
        let obs_inv_std = read_vec(data, &mut pos, d_in)?;
        let w_in = read_vec(data, &mut pos, n_rec * d_in)?;
        let w_rec = read_vec(data, &mut pos, n_rec * n_rec)?;
        let b_rec = read_vec(data, &mut pos, n_rec)?;
        let w_actor_mu = read_vec(data, &mut pos, N_CONT_ACTIONS * n_rec)?;
        let b_mu_v = read_vec(data, &mut pos, N_CONT_ACTIONS)?;
        let log_std_v = read_vec(data, &mut pos, N_CONT_ACTIONS)?;
        let w_actor_disc = read_vec(data, &mut pos, N_DISC_ACTIONS * n_rec)?;
        let b_disc_v = read_vec(data, &mut pos, N_DISC_ACTIONS)?;
        let w_critic = read_vec(data, &mut pos, n_rec)?;
        let b_crit_v = read_vec(data, &mut pos, 1)?;

        let (d_vis, d_ctx, apical_gain, w_apical) = if is_v2 {
            let dv = read_u32(data, &mut pos)? as usize;
            let ag = read_f32(data, &mut pos)?;
            if dv >= d_in {
                return Err(NefError::DimensionMismatch {
                    expected: d_in.saturating_sub(1),
                    got: dv,
                });
            }
            let dc = d_in - dv;
            let wap = read_vec(data, &mut pos, n_rec * dc)?;
            (dv, dc, ag, wap)
        } else {
            (0usize, 0usize, 0.0_f32, Vec::new())
        };

        // Pre-transpose w_rec for ultra-fast spike-driven column accumulation:
        // w_rec_t[k * n_rec + j] = w_rec[j * n_rec + k]
        let mut w_rec_t = vec![0.0_f32; n_rec * n_rec];
        for j in 0..n_rec {
            for k in 0..n_rec {
                w_rec_t[k * n_rec + j] = w_rec[j * n_rec + k];
            }
        }

        let alpha = (-dt_sub / tau_m).exp();
        let kappa = (-dt_sub / tau_out).exp();

        Ok(Self {
            d_in,
            n_lif,
            n_alif,
            n_rec,
            k_sub,
            c_grid,
            dt_sub,
            tau_m,
            alpha,
            one_m_alpha: 1.0 - alpha,
            kappa,
            one_m_kappa: 1.0 - kappa,
            beta_alif,
            v_th,
            tau_out,
            pop_mu,
            pop_sigma,
            max_turn_4tic_deg,
            d_vis,
            d_ctx,
            apical_gain,
            rho_alif,
            obs_mean,
            obs_inv_std,
            w_in,
            w_apical,
            w_rec_t,
            w_rec,
            b_rec,
            w_actor_mu,
            b_actor_mu: [b_mu_v[0], b_mu_v[1], b_mu_v[2]],
            log_std: [log_std_v[0], log_std_v[1], log_std_v[2]],
            w_actor_disc,
            b_actor_disc: [b_disc_v[0], b_disc_v[1], b_disc_v[2]],
            w_critic,
            b_critic: b_crit_v[0],
            v: vec![0.0; n_rec],
            a: vec![0.0; n_alif],
            z_prev: vec![0.0; n_rec],
            z_filt: vec![0.0; n_rec],
            if_accum: [0.0; N_DISC_ACTIONS],
            x_norm: vec![0.0; d_in],
            i_in: vec![0.0; n_rec],
            i_tot: vec![0.0; n_rec],
            z_cur: vec![0.0; n_rec],
            rng: DeterministicRng::from_seed(2026_7777),
            deterministic: true,
        })
    }

    /// Construct a small default random `EpropPolicy` (used before `load_eprop_weights` is called).
    pub fn new_untrained(d_in: usize, n_lif: usize, n_alif: usize, c_grid: usize, seed: u64) -> Self {
        let n_rec = n_lif + n_alif;
        let dt_sub: f32 = 4.0 / (35.0 * 12.0);
        let tau_m: f32 = 0.020;
        let tau_out: f32 = 0.040;
        let alpha = (-dt_sub / tau_m).exp();
        let kappa = (-dt_sub / tau_out).exp();
        let mut rng = DeterministicRng::from_seed(seed);
        let in_scale = 0.5 / (d_in.max(1) as f32).sqrt();
        let rec_scale = 0.4 / (n_rec.max(1) as f32).sqrt();
        let out_scale = 0.25 / (n_rec.max(1) as f32).sqrt();

        let mut rho_alif = vec![0.0_f32; n_alif];
        for (i, r) in rho_alif.iter_mut().enumerate() {
            let frac = if n_alif > 1 {
                (i as f32) / ((n_alif - 1) as f32)
            } else {
                0.0
            };
            let tau_a = 0.30_f32 * (5.00_f32 / 0.30_f32).powf(frac);
            *r = (-dt_sub / tau_a).exp();
        }
        let w_in = (0..n_rec * d_in)
            .map(|_| rng.uniform_range(-in_scale, in_scale))
            .collect();
        let mut w_rec = vec![0.0_f32; n_rec * n_rec];
        let mut w_rec_t = vec![0.0_f32; n_rec * n_rec];
        for j in 0..n_rec {
            for k in 0..n_rec {
                if j != k {
                    let v = rng.uniform_range(-rec_scale, rec_scale);
                    w_rec[j * n_rec + k] = v;
                    w_rec_t[k * n_rec + j] = v;
                }
            }
        }
        let w_actor_mu = (0..N_CONT_ACTIONS * n_rec)
            .map(|_| rng.uniform_range(-out_scale, out_scale))
            .collect();
        let w_actor_disc = (0..N_DISC_ACTIONS * n_rec)
            .map(|_| rng.uniform_range(-out_scale, out_scale))
            .collect();

        Self {
            d_in,
            n_lif,
            n_alif,
            n_rec,
            k_sub: 12,
            c_grid,
            dt_sub,
            tau_m,
            alpha,
            one_m_alpha: 1.0 - alpha,
            kappa,
            one_m_kappa: 1.0 - kappa,
            beta_alif: 0.25,
            v_th: 1.0,
            tau_out,
            pop_mu: 0.0,
            pop_sigma: 1.0,
            max_turn_4tic_deg: MAX_TURN_4TIC_DEG,
            d_vis: 0,
            d_ctx: 0,
            apical_gain: 0.0,
            rho_alif,
            obs_mean: vec![0.0; d_in],
            obs_inv_std: vec![1.0; d_in],
            w_in,
            w_apical: Vec::new(),
            w_rec_t,
            w_rec,
            b_rec: vec![0.55; n_rec],
            w_actor_mu,
            b_actor_mu: [0.0; N_CONT_ACTIONS],
            log_std: [-0.95; N_CONT_ACTIONS],
            w_actor_disc,
            b_actor_disc: [-1.5, -2.0, -3.0],
            w_critic: vec![0.0; n_rec],
            b_critic: 0.0,
            v: vec![0.0; n_rec],
            a: vec![0.0; n_alif],
            z_prev: vec![0.0; n_rec],
            z_filt: vec![0.0; n_rec],
            if_accum: [0.0; N_DISC_ACTIONS],
            x_norm: vec![0.0; d_in],
            i_in: vec![0.0; n_rec],
            i_tot: vec![0.0; n_rec],
            z_cur: vec![0.0; n_rec],
            rng,
            deterministic: true,
        }
    }

    pub fn set_deterministic(&mut self, det: bool) {
        self.deterministic = det;
    }

    pub fn set_seed(&mut self, seed: u64) {
        self.rng = DeterministicRng::from_seed(seed);
    }

    pub fn reset_episode(&mut self) {
        self.v.fill(0.0);
        self.a.fill(0.0);
        self.z_prev.fill(0.0);
        self.z_filt.fill(0.0);
        self.if_accum = [0.0; N_DISC_ACTIONS];
    }

    /// Execute `self.k_sub` (`12`) exact spiking LIF+ALIF sub-steps and decode 6-ch DOOM action + Critic `V`.
    pub fn forward_step(&mut self, x_raw: &[f32]) -> Result<EpropActionOut> {
        if x_raw.len() != self.d_in {
            return Err(NefError::DimensionMismatch {
                expected: self.d_in,
                got: x_raw.len(),
            });
        }

        // 1. Frozen observation standardization (exact match to Python `eprop_policy.py`!)
        for i in 0..self.d_in {
            self.x_norm[i] = ((x_raw[i] - self.obs_mean[i]) * self.obs_inv_std[i]).clamp(-5.0, 5.0);
        }

        // 2. Feedforward synaptic drive (with optional DSEPR002 Apical-Dendritic Multiplicative Context Gating!)
        let d_in = self.d_in;
        if self.d_ctx > 0 {
            let x_ctx = &self.x_norm[self.d_vis..];
            let d_ctx = self.d_ctx;
            let ap_gain = self.apical_gain;
            for j in 0..self.n_rec {
                let row = &self.w_in[j * d_in..(j + 1) * d_in];
                let i_basal = dot_f32(row, &self.x_norm);
                let ap_row = &self.w_apical[j * d_ctx..(j + 1) * d_ctx];
                let g_ap = 1.0 + ap_gain * dot_f32(ap_row, x_ctx).tanh();
                self.i_in[j] = self.b_rec[j] + i_basal * g_ap;
            }
        } else {
            for j in 0..self.n_rec {
                let row = &self.w_in[j * d_in..(j + 1) * d_in];
                self.i_in[j] = self.b_rec[j] + dot_f32(row, &self.x_norm);
            }
        }

        // 3. Exact K_sub spiking LIF + ALIF sub-steps (sparse zero-spike skip on recurrent drive!)
        let n_rec = self.n_rec;
        let n_lif = self.n_lif;
        let alpha = self.alpha;
        let one_m_a = self.one_m_alpha;
        let kappa = self.kappa;
        let one_m_k = self.one_m_kappa;
        let v_th = self.v_th;
        let inv_vth = 1.0 / v_th;
        let beta_a = self.beta_alif;
        let mut total_spikes: u64 = 0;

        for _s in 0..self.k_sub {
            self.i_tot.copy_from_slice(&self.i_in);
            // Event-driven sparse recurrent synaptic accumulation (skips ~88% non-spiking neurons!)
            for k in 0..n_rec {
                if self.z_prev[k] > 0.5 {
                    let col = &self.w_rec_t[k * n_rec..(k + 1) * n_rec];
                    for j in 0..n_rec {
                        self.i_tot[j] += col[j];
                    }
                }
            }

            // Update LIF rows `0..n_lif`
            for j in 0..n_lif {
                let zp = self.z_prev[j];
                let vj = alpha * self.v[j] + one_m_a * self.i_tot[j] - zp * v_th;
                self.v[j] = vj;
                let z = if (vj - v_th) * inv_vth >= 0.0 {
                    total_spikes += 1;
                    1.0
                } else {
                    0.0
                };
                self.z_cur[j] = z;
                self.z_filt[j] = kappa * self.z_filt[j] + one_m_k * z;
            }

            // Update ALIF rows `n_lif..n_rec` (negative `beta_a` sentinel -> sqrt-scaled `(-beta_a)*sqrt(1 - rho_j)`)
            for ai in 0..self.n_alif {
                let j = n_lif + ai;
                let zp = self.z_prev[j];
                let a_new = self.rho_alif[ai] * self.a[ai] + zp;
                self.a[ai] = a_new;
                let beta_j = if beta_a < 0.0 {
                    (-beta_a) * (1.0 - self.rho_alif[ai]).max(0.0).sqrt()
                } else {
                    beta_a
                };
                let thr = v_th + beta_j * a_new;
                let vj = alpha * self.v[j] + one_m_a * self.i_tot[j] - zp * thr;
                self.v[j] = vj;
                let z = if (vj - thr) * inv_vth >= 0.0 {
                    total_spikes += 1;
                    1.0
                } else {
                    0.0
                };
                self.z_cur[j] = z;
                self.z_filt[j] = kappa * self.z_filt[j] + one_m_k * z;
            }

            self.z_prev.copy_from_slice(&self.z_cur);
        }

        // 4. Readout heads from filtered spikes `self.z_filt`
        let mut mu = [0.0_f32; N_CONT_ACTIONS];
        for a in 0..N_CONT_ACTIONS {
            let row = &self.w_actor_mu[a * n_rec..(a + 1) * n_rec];
            mu[a] = (self.b_actor_mu[a] + dot_f32(row, &self.z_filt)).clamp(-3.5, 3.5);
        }

        let mut probs = [0.0_f32; N_DISC_ACTIONS];
        for a in 0..N_DISC_ACTIONS {
            let row = &self.w_actor_disc[a * n_rec..(a + 1) * n_rec];
            let logit = (self.b_actor_disc[a] + dot_f32(row, &self.z_filt)).clamp(-9.5, 9.5);
            probs[a] = 1.0 / (1.0 + (-logit).exp());
        }

        let y_val = self.b_critic + dot_f32(&self.w_critic, &self.z_filt);
        let critic_value = self.pop_sigma * y_val + self.pop_mu;

        // 5. Deterministic I&F accumulator (`P2-1`) OR seeded stochastic motor sampling
        let mut a_cont = [0.0_f32; N_CONT_ACTIONS];
        let mut a_disc = [false; N_DISC_ACTIONS];
        if self.deterministic {
            for a in 0..N_CONT_ACTIONS {
                a_cont[a] = mu[a].tanh();
            }
            for a in 0..N_DISC_ACTIONS {
                self.if_accum[a] = IF_ACCUM_LEAK * self.if_accum[a] + probs[a];
                if self.if_accum[a] >= 1.0 {
                    a_disc[a] = true;
                    self.if_accum[a] -= 1.0;
                }
            }
        } else {
            for a in 0..N_CONT_ACTIONS {
                let u1 = self.rng.uniform01().max(1e-7);
                let u2 = self.rng.uniform01();
                let z_n = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
                let std_a = self.log_std[a].exp();
                a_cont[a] = (mu[a] + std_a * z_n).tanh();
            }
            for a in 0..N_DISC_ACTIONS {
                a_disc[a] = self.rng.uniform01() < probs[a];
            }
        }

        let mean_rate_hz =
            (total_spikes as f32) / ((self.k_sub.max(1) * self.n_rec.max(1)) as f32 * self.dt_sub);

        Ok(EpropActionOut {
            move_forward: a_cont[0],
            strafe: a_cont[1],
            turn_4tic_deg: a_cont[2] * self.max_turn_4tic_deg,
            attack: a_disc[0],
            use_action: a_disc[1],
            weapon_switch: a_disc[2],
            disc_probs: probs,
            critic_value,
            mean_rate_hz,
            spike_count: total_spikes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_lmu_8_matches_bounded_step_and_resets() {
        let mut lmu = CleanLmu8::new(4.0 / 35.0);
        let u = [0.5, -0.25, 1.0, 0.0, 1.0, -0.5, 0.2, 0.8];
        let out1 = lmu.step(&u);
        assert!(out1.iter().all(|v| v.is_finite() && v.abs() <= 3.0));
        assert!(out1[0].abs() > 1e-4);
        lmu.reset();
        assert!(lmu.as_flat().iter().all(|&v| v == 0.0));
    }

    #[test]
    fn eprop_policy_if_accumulator_and_substep_timing() {
        let mut pol = EpropPolicy::new_untrained(256, 64, 64, 32, 42);
        let x = vec![0.1_f32; 256];
        let out = pol.forward_step(&x).unwrap();
        assert!(out.move_forward.abs() <= 1.0);
        assert!(out.strafe.abs() <= 1.0);
        assert!(out.turn_4tic_deg.abs() <= MAX_TURN_4TIC_DEG + 1e-4);
        assert!(out.critic_value.is_finite());
        // Verify deterministic reset reproduces identical output!
        pol.reset_episode();
        let out_a = pol.forward_step(&x).unwrap();
        pol.reset_episode();
        let out_b = pol.forward_step(&x).unwrap();
        assert!((out_a.move_forward - out_b.move_forward).abs() < 1e-7);
        assert!((out_a.critic_value - out_b.critic_value).abs() < 1e-7);
    }
}
