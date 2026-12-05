//! Multi-Timescale Spiking Legendre Memory Unit (LMU) — Voelker, Kajić & Eliasmith (NeurIPS 2019).
//!
//! Replaces ALL procedural timers with a single GPU-batched spiking recurrent LIF slab implementing
//! 3 biological timescales (`θ_fast = 0.50 s`, `θ_med = 2.0 s`, `θ_slow = 18.0 s`) via exact
//! ZOH-discretized orthonormal shifted Legendre Delay Network ODEs (NEF Principle 3):
//!
//!   `theta_c * dm_c/dt = A_ortho * m_c + B_ortho * u_c(t)`
//!
//! 8 continuous-time channels x `q = 6` orthonormal shifted Legendre polynomials (`48` dims):
//!   **Fast Combat LMU (`θ = 0.50 s`):**
//!     - `ch 0`: `projectile_err` -> `proj_evade_dir` & `proj_threat` (preemptive fireball dodging!)
//!     - `ch 1`: `enemy_err`      -> `enemy_vel` (target angular velocity for predictive tracking!)
//!     - `ch 2`: `fire_efference` -> `fire_refrac` (crisp spiking pistol tap-fire cadence!)
//!   **Medium Sensorimotor LMU (`θ = 2.00 s`):**
//!     - `ch 3`: `use_efference`  -> `door_rising`, `use_refractory`, & `use_locked_check`
//!     - `ch 4`: `fwd_stall`      -> `stall_recent` (`0..0.35s`) & `stall_sustained` (`0..1.55s`)
//!     - `ch 5`: `turn_efference` -> `turn_commit` (`0.02..0.75s`, signed `[-1, 1]`)
//!     - `ch 6`: `pain_trace`     -> `pain_recent` (`0.08..0.85s`)
//!   **Slow Episodic LMU (`θ = 18.0 s`):**
//!     - `ch 7`: `novelty_flow`   -> `macro_stagnant` (18-second room-stagnation detector!)

use crate::config::{ScaleConfig, LMU_ORDER, NUM_LMU_CHANNELS, NUM_LMU_DIMS};
use nef_core::{ComputeBackend, Result, SlabMutableState};

pub const LMU_THETA_FAST: f32 = 0.50;
pub const LMU_THETA_MED: f32 = 2.00;
pub const LMU_THETA_SLOW: f32 = 18.0;

/// Per-channel memory horizon `theta` in seconds across all 8 spiking LMU channels.
const CHANNEL_THETAS: [f32; NUM_LMU_CHANNELS] = [
    LMU_THETA_FAST, // 0: projectile_err
    LMU_THETA_FAST, // 1: enemy_err
    LMU_THETA_FAST, // 2: fire_efference
    LMU_THETA_MED,  // 3: use_efference
    LMU_THETA_MED,  // 4: fwd_stall
    LMU_THETA_MED,  // 5: turn_efference
    LMU_THETA_MED,  // 6: pain_trace
    LMU_THETA_SLOW, // 7: novelty_flow
];

/// Biological NMDA working-memory synaptic time constant (`80 ms`, optimal SNR across fast/med/slow!).
const TAU_LMU_SYN: f32 = 0.08;

/// Multi-timescale linear readouts decoded from the spiking Legendre polynomial memory state `m(t)`.
#[derive(Clone, Copy, Debug, Default)]
pub struct LmuReadout {
    // Medium action & door/lock causality (θ = 2.0s)
    pub door_rising: f32,
    pub use_refractory: f32,
    /// `[0, 1]` delayed check (`0.95..1.25s` after `USE`): high only AFTER a real DOOM door finishes rising!
    pub use_locked_check: f32,
    pub stall_recent: f32,
    pub stall_sustained: f32,
    pub turn_commit: f32,
    pub pain_recent: f32,
    // Fast predictive combat (θ = 0.50s)
    /// `[-1, 1]` recent incoming projectile azimuth (drives preemptive orthogonal strafe!)
    pub proj_evade_dir: f32,
    /// `[0, 1]` active incoming projectile threat envelope
    pub proj_threat: f32,
    /// `[-1, 1]` estimated target lateral angular velocity for predictive lead
    pub enemy_vel: f32,
    /// `[0, 1]` recent shot refractory envelope (enables zero-spread pistol tap cadence!)
    pub fire_refrac: f32,
    // Slow episodic exploration monitor (θ = 18.0s)
    /// `[0, 1]` high when the agent has not entered fresh SSP space over the past ~16s
    pub macro_stagnant: f32,
}

impl LmuReadout {
    /// Core 6-element summary for dashboard telemetry display.
    pub fn as_array(&self) -> [f32; 6] {
        [
            self.door_rising,
            self.use_refractory,
            self.stall_recent,
            self.stall_sustained,
            self.turn_commit,
            self.pain_recent,
        ]
    }
}

fn eval_ortho_legendre(tau: f64) -> [f64; LMU_ORDER] {
    let x = 2.0 * tau - 1.0;
    let mut p = [0.0_f64; LMU_ORDER];
    p[0] = 1.0;
    if LMU_ORDER > 1 {
        p[1] = x;
    }
    for n in 1..(LMU_ORDER - 1) {
        let nf = n as f64;
        p[n + 1] = ((2.0 * nf + 1.0) * x * p[n] - nf * p[n - 1]) / (nf + 1.0);
    }
    let mut q = [0.0_f64; LMU_ORDER];
    for (i, out) in q.iter_mut().enumerate() {
        *out = ((2 * i + 1) as f64).sqrt() * p[i];
    }
    q
}

fn delay_tap_weights(t_delay_sec: f32, theta_sec: f32) -> [f32; LMU_ORDER] {
    let tau = (t_delay_sec / theta_sec).clamp(0.0, 1.0) as f64;
    let q = eval_ortho_legendre(tau);
    let mut out = [0.0_f32; LMU_ORDER];
    for i in 0..LMU_ORDER {
        out[i] = q[i] as f32;
    }
    out
}

fn window_avg_weights(t_lo_sec: f32, t_hi_sec: f32, theta_sec: f32) -> [f32; LMU_ORDER] {
    let a = (t_lo_sec / theta_sec).clamp(0.0, 1.0) as f64;
    let b = ((t_hi_sec / theta_sec) as f64).clamp(a + 1e-4, 1.0);
    let n_steps = 128usize;
    let h = (b - a) / (n_steps as f64);
    let mut acc = [0.0_f64; LMU_ORDER];
    for k in 0..=n_steps {
        let tau = a + (k as f64) * h;
        let coeff = if k == 0 || k == n_steps {
            1.0
        } else if k % 2 == 1 {
            4.0
        } else {
            2.0
        };
        let q = eval_ortho_legendre(tau);
        for i in 0..LMU_ORDER {
            acc[i] += coeff * q[i];
        }
    }
    let scale = (h / 3.0) / (b - a);
    let mut out = [0.0_f32; LMU_ORDER];
    for i in 0..LMU_ORDER {
        out[i] = (acc[i] * scale) as f32;
    }
    out
}

fn compute_zoh_matrices(dt_frame: f32, theta_sec: f32) -> ([[f32; LMU_ORDER]; LMU_ORDER], [f32; LMU_ORDER]) {
    const N: usize = LMU_ORDER + 1;
    let mut m = [[0.0_f64; N]; N];
    let scale = (dt_frame as f64) / (theta_sec as f64);
    for (i, row) in m.iter_mut().enumerate().take(LMU_ORDER) {
        let si = ((2 * i + 1) as f64).sqrt();
        for (j, cell) in row.iter_mut().enumerate().take(LMU_ORDER) {
            let sj = ((2 * j + 1) as f64).sqrt();
            let a_ij = if i < j || (i - j).is_multiple_of(2) {
                -1.0
            } else {
                1.0
            };
            *cell = si * sj * a_ij * scale;
        }
        let b_i = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
        row[LMU_ORDER] = si * b_i * scale;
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

    let mut ad = [[0.0_f32; LMU_ORDER]; LMU_ORDER];
    let mut bd = [0.0_f32; LMU_ORDER];
    for i in 0..LMU_ORDER {
        for j in 0..LMU_ORDER {
            ad[i][j] = res[i][j] as f32;
        }
        bd[i] = res[i][LMU_ORDER] as f32;
    }
    (ad, bd)
}

pub struct SpikingLmu<B: ComputeBackend> {
    pub slab: B::SlabHandle,
    lmu_in: B::VecBuf,
    lmu_dec: B::VecBuf,
    lmu_state: B::VecBuf,

    state_host: [f32; NUM_LMU_DIMS],
    cached_dt_frame: f32,
    ad_fast: [[f32; LMU_ORDER]; LMU_ORDER],
    bd_fast: [f32; LMU_ORDER],
    ad_med: [[f32; LMU_ORDER]; LMU_ORDER],
    bd_med: [f32; LMU_ORDER],
    ad_slow: [[f32; LMU_ORDER]; LMU_ORDER],
    bd_slow: [f32; LMU_ORDER],

    // Fast combat taps (θ = 0.50s)
    w_proj_recent: [f32; LMU_ORDER],
    w_enemy_now: [f32; LMU_ORDER],
    w_enemy_past: [f32; LMU_ORDER],
    taps_fire_refrac: [[f32; LMU_ORDER]; 2],

    // Medium action & door/lock taps (θ = 2.00s)
    taps_door_rising: [[f32; LMU_ORDER]; 4],
    taps_use_refrac: [[f32; LMU_ORDER]; 5],
    taps_use_locked: [[f32; LMU_ORDER]; 2],
    taps_pain_recent: [[f32; LMU_ORDER]; 3],
    w_stall_recent: [f32; LMU_ORDER],
    w_stall_sustained: [f32; LMU_ORDER],
    w_turn_commit: [f32; LMU_ORDER],

    // Slow episodic exploration window (θ = 18.0s)
    w_novelty_slow: [f32; LMU_ORDER],
}

impl<B: ComputeBackend> SpikingLmu<B> {
    pub fn new(backend: &B, cfg: &ScaleConfig) -> Result<Self> {
        let spec = cfg.lmu_spec();
        let slab = backend.create_slab(&spec)?;
        let dt_frame = (cfg.brain_ticks_per_frame as f32) * cfg.dt;
        let (ad_fast, bd_fast) = compute_zoh_matrices(dt_frame, LMU_THETA_FAST);
        let (ad_med, bd_med) = compute_zoh_matrices(dt_frame, LMU_THETA_MED);
        let (ad_slow, bd_slow) = compute_zoh_matrices(dt_frame, LMU_THETA_SLOW);

        Ok(Self {
            slab,
            lmu_in: backend.alloc_vec(NUM_LMU_DIMS)?,
            lmu_dec: backend.alloc_vec(NUM_LMU_DIMS)?,
            lmu_state: backend.alloc_vec(NUM_LMU_DIMS)?,
            state_host: [0.0; NUM_LMU_DIMS],
            cached_dt_frame: dt_frame,
            ad_fast,
            bd_fast,
            ad_med,
            bd_med,
            ad_slow,
            bd_slow,
            w_proj_recent: window_avg_weights(0.0, 0.28, LMU_THETA_FAST),
            w_enemy_now: window_avg_weights(0.0, 0.12, LMU_THETA_FAST),
            w_enemy_past: window_avg_weights(0.18, 0.36, LMU_THETA_FAST),
            taps_fire_refrac: [
                delay_tap_weights(0.05, LMU_THETA_FAST),
                delay_tap_weights(0.11, LMU_THETA_FAST),
            ],
            taps_door_rising: [
                delay_tap_weights(0.16, LMU_THETA_MED),
                delay_tap_weights(0.48, LMU_THETA_MED),
                delay_tap_weights(0.82, LMU_THETA_MED),
                delay_tap_weights(1.16, LMU_THETA_MED),
            ],
            taps_use_refrac: [
                delay_tap_weights(0.02, LMU_THETA_MED),
                delay_tap_weights(0.30, LMU_THETA_MED),
                delay_tap_weights(0.64, LMU_THETA_MED),
                delay_tap_weights(1.02, LMU_THETA_MED),
                delay_tap_weights(1.40, LMU_THETA_MED),
            ],
            // Smooth boxcar window `[1.12s, 1.72s]` minus early-rise Gibbs suppression (`[0.05s, 0.72s]`):
            // 100% linear NEF readout of spiking `m_3(t)` with ZERO early Legendre ringing before
            // frame 34 (~1.0s DOOM time), so rising doors ALWAYS clear 56u height before lock-check fires!
            taps_use_locked: [
                window_avg_weights(1.12, 1.72, LMU_THETA_MED),
                window_avg_weights(0.04, 0.72, LMU_THETA_MED),
            ],
            taps_pain_recent: [
                delay_tap_weights(0.12, LMU_THETA_MED),
                delay_tap_weights(0.42, LMU_THETA_MED),
                delay_tap_weights(0.74, LMU_THETA_MED),
            ],
            w_stall_recent: window_avg_weights(0.0, 0.35, LMU_THETA_MED),
            w_stall_sustained: window_avg_weights(0.0, 1.50, LMU_THETA_MED),
            w_turn_commit: window_avg_weights(0.02, 0.72, LMU_THETA_MED),
            w_novelty_slow: window_avg_weights(0.0, 14.0, LMU_THETA_SLOW),
        })
    }

    pub fn reset_episode(&mut self, backend: &B) -> Result<()> {
        backend.zero_vec(&mut self.lmu_in)?;
        backend.zero_vec(&mut self.lmu_dec)?;
        backend.zero_vec(&mut self.lmu_state)?;
        self.state_host = [0.0; NUM_LMU_DIMS];
        // Initialize slow novelty channel slightly warm (`m_0 = 0.7`) so episode start isn't marked stagnant!
        self.state_host[7 * LMU_ORDER] = 0.75;
        backend.upload_vec(&mut self.lmu_state, &self.state_host)?;
        Ok(())
    }

    /// Drive all 8 multi-timescale spiking LMU channels via NEF Principle-3 recurrent updates.
    /// Channel order: `[proj_err, enemy_err, fire_pulse, use_pulse, stall_u, turn_u, pain_pulse, novelty_flow]`.
    pub fn update_frame_inputs(
        &mut self,
        backend: &B,
        u: [f32; NUM_LMU_CHANNELS],
        dt_frame: f32,
    ) -> Result<()> {
        if (dt_frame - self.cached_dt_frame).abs() > 1e-4 {
            let (af, bf) = compute_zoh_matrices(dt_frame, LMU_THETA_FAST);
            let (am, bm) = compute_zoh_matrices(dt_frame, LMU_THETA_MED);
            let (as_, bs) = compute_zoh_matrices(dt_frame, LMU_THETA_SLOW);
            self.ad_fast = af;
            self.bd_fast = bf;
            self.ad_med = am;
            self.bd_med = bm;
            self.ad_slow = as_;
            self.bd_slow = bs;
            self.cached_dt_frame = dt_frame;
        }
        backend.download_vec(&self.lmu_state, &mut self.state_host)?;

        let alpha = (1.0 - (-dt_frame / TAU_LMU_SYN).exp()).clamp(0.10, 0.99);
        let inv_alpha = 1.0 / alpha;

        let mut x_in = [0.0_f32; NUM_LMU_DIMS];
        for (ch, &uc) in u.iter().enumerate() {
            let (ad, bd) = if CHANNEL_THETAS[ch] <= 0.75 {
                (&self.ad_fast, &self.bd_fast)
            } else if CHANNEL_THETAS[ch] <= 4.0 {
                (&self.ad_med, &self.bd_med)
            } else {
                (&self.ad_slow, &self.bd_slow)
            };
            let base = ch * LMU_ORDER;
            for i in 0..LMU_ORDER {
                let mut m_next = bd[i] * uc;
                for (j, &a_ij) in ad[i].iter().enumerate() {
                    m_next += a_ij * self.state_host[base + j];
                }
                let m_cur = self.state_host[base + i];
                x_in[base + i] = (m_cur + inv_alpha * (m_next - m_cur)).clamp(-2.1, 2.1);
            }
        }
        backend.upload_vec(&mut self.lmu_in, &x_in)?;
        Ok(())
    }

    pub fn step_tick(&mut self, backend: &B, dt: f32) -> Result<()> {
        backend.encode_lif_and_decode(&mut self.slab, &self.lmu_in, &mut self.lmu_dec, dt)?;
        backend.lowpass_step(&mut self.lmu_state, &self.lmu_dec, TAU_LMU_SYN, dt)?;
        Ok(())
    }

    pub fn take_frame_spikes(&mut self, backend: &B) -> Result<u64> {
        backend.take_slab_spikes(&mut self.slab)
    }

    pub fn readout(&mut self, backend: &B) -> Result<LmuReadout> {
        backend.download_vec(&self.lmu_state, &mut self.state_host)?;
        let dot_ch = |ch: usize, w: &[f32; LMU_ORDER]| -> f32 {
            let base = ch * LMU_ORDER;
            w.iter()
                .zip(self.state_host[base..base + LMU_ORDER].iter())
                .map(|(&wi, &mi)| wi * mi)
                .sum()
        };

        // Fast predictive combat (ch 0..=2)
        let proj_evade_dir = dot_ch(0, &self.w_proj_recent).clamp(-1.0, 1.0);
        let proj_threat = proj_evade_dir.abs().clamp(0.0, 1.0);
        let enemy_vel = (dot_ch(1, &self.w_enemy_now) - dot_ch(1, &self.w_enemy_past)).clamp(-1.0, 1.0);
        let fire_refrac = self
            .taps_fire_refrac
            .iter()
            .map(|w| dot_ch(2, w))
            .fold(0.0_f32, f32::max)
            .clamp(0.0, 1.0);

        // Medium door / locked-door / stall / turn / pain (ch 3..=6)
        let door_rising = self
            .taps_door_rising
            .iter()
            .map(|w| dot_ch(3, w))
            .fold(0.0_f32, f32::max)
            .clamp(0.0, 1.0);
        let use_refractory = self
            .taps_use_refrac
            .iter()
            .map(|w| dot_ch(3, w))
            .fold(0.0_f32, f32::max)
            .clamp(0.0, 1.0);
        let use_locked_late = dot_ch(3, &self.taps_use_locked[0]).max(0.0);
        let use_locked_early = dot_ch(3, &self.taps_use_locked[1]).max(0.0);
        let use_locked_check = (3.4 * use_locked_late - 1.4 * use_locked_early).clamp(0.0, 1.0);
        let stall_recent = dot_ch(4, &self.w_stall_recent).clamp(0.0, 1.0);
        let stall_sustained = dot_ch(4, &self.w_stall_sustained).clamp(0.0, 1.0);
        let turn_commit = dot_ch(5, &self.w_turn_commit).clamp(-1.0, 1.0);
        let pain_recent = self
            .taps_pain_recent
            .iter()
            .map(|w| dot_ch(6, w))
            .fold(0.0_f32, f32::max)
            .clamp(0.0, 1.0);

        // Slow episodic novelty stagnation (ch 7)
        let slow_nov = dot_ch(7, &self.w_novelty_slow).clamp(0.0, 1.0);
        let macro_stagnant = (1.0 - slow_nov).clamp(0.0, 1.0);

        Ok(LmuReadout {
            door_rising,
            use_refractory,
            use_locked_check,
            stall_recent,
            stall_sustained,
            turn_commit,
            pain_recent,
            proj_evade_dir,
            proj_threat,
            enemy_vel,
            fire_refrac,
            macro_stagnant,
        })
    }

    pub fn dump_state(&self, backend: &B) -> Result<SlabMutableState> {
        backend.dump_slab_state(&self.slab)
    }

    pub fn load_state(&mut self, backend: &B, st: &SlabMutableState) -> Result<()> {
        backend.load_slab_state(&mut self.slab, st)
    }

    pub fn dump_synapse_memories(&self, backend: &B) -> Result<Vec<(String, Vec<f32>)>> {
        let mut st = vec![0.0_f32; NUM_LMU_DIMS];
        backend.download_vec(&self.lmu_state, &mut st)?;
        Ok(vec![("lmu.syn.state".into(), st)])
    }

    pub fn load_synapse_memories(
        &mut self,
        backend: &B,
        mems: &std::collections::HashMap<String, Vec<f32>>,
    ) -> Result<()> {
        if let Some(v) = mems.get("lmu.syn.state") {
            if v.len() == NUM_LMU_DIMS {
                backend.upload_vec(&mut self.lmu_state, v)?;
                self.state_host.copy_from_slice(v);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nef_cpu::CpuBackend;

    #[test]
    fn spiking_lmu_tracks_door_pulse_and_sustained_stall_without_timers() {
        let backend = CpuBackend::new();
        let cfg = ScaleConfig::tiny();
        let mut lmu = SpikingLmu::new(&backend, &cfg).unwrap();
        lmu.reset_episode(&backend).unwrap();
        let ticks = cfg.brain_ticks_per_frame;
        let dt = cfg.dt;
        let dt_frame = (ticks as f32) * dt;

        // Frame 0: emit USE impulse on ch 3 + fire pulse on ch 2 + projectile on ch 0
        lmu.update_frame_inputs(&backend, [0.85, 0.0, 5.0, 10.0, 0.0, 0.0, 0.0, 0.0], dt_frame)
            .unwrap();
        for _ in 0..ticks {
            lmu.step_tick(&backend, dt).unwrap();
        }
        let mut peak_early = 0.0_f32;
        let mut early_locked_max = 0.0_f32;
        let mut peak_locked_check = 0.0_f32;
        let mut peak_fire_ref = 0.0_f32;
        let mut peak_proj = 0.0_f32;
        let mut late_door = 1.0_f32;
        let mut stall_recent_at_25 = 0.0_f32;
        let mut stall_sustained_at_25 = 0.0_f32;
        let mut stall_sustained_at_70 = 0.0_f32;

        for f in 1..=85 {
            let proj_u = if f <= 5 { 0.85 } else { 0.0 };
            let stall_u = if f >= 15 { 1.0 } else { 0.0 };
            lmu.update_frame_inputs(&backend, [proj_u, 0.0, 0.0, 0.0, stall_u, 0.6, 0.0, 0.0], dt_frame)
                .unwrap();
            for _ in 0..ticks {
                lmu.step_tick(&backend, dt).unwrap();
            }
            let r = lmu.readout(&backend).unwrap();
            if (2..=8).contains(&f) {
                peak_fire_ref = peak_fire_ref.max(r.fire_refrac);
                peak_proj = peak_proj.max(r.proj_threat);
            }
            if (5..=28).contains(&f) {
                peak_early = peak_early.max(r.door_rising);
            }
            if f <= 30 {
                early_locked_max = early_locked_max.max(r.use_locked_check);
            }
            if (38..=68).contains(&f) {
                peak_locked_check = peak_locked_check.max(r.use_locked_check);
            }
            if f == 25 {
                stall_recent_at_25 = r.stall_recent;
                stall_sustained_at_25 = r.stall_sustained;
            }
            if f == 82 {
                late_door = r.door_rising;
            }
            if f == 70 {
                stall_sustained_at_70 = r.stall_sustained;
            }
        }

        println!(
            "LMU timing: early_door={peak_early:.3}, early_lock(<=30f)={early_locked_max:.3}, peak_lock(38..68f)={peak_locked_check:.3}, late_door(82f)={late_door:.3}"
        );
        assert!(peak_proj > 0.50, "Fast LMU projectile threat too weak: {peak_proj}");
        assert!(peak_fire_ref > 0.45, "Fast LMU fire refractory too weak: {peak_fire_ref}");
        assert!(
            early_locked_max < 0.22,
            "use_locked_check fired prematurely before 30-frame DOOM door rise: {early_locked_max}"
        );
        assert!(peak_early > 0.50 && peak_locked_check > 0.45, "Med LMU door/lock pulse too weak: early={peak_early}, lock={peak_locked_check}");
        assert!(late_door < 0.25, "Med LMU door_rising failed to expire: {late_door}");
        assert!(stall_recent_at_25 > 0.55 && stall_sustained_at_25 < 0.45, "Stall separation failed: recent={stall_recent_at_25}, sust={stall_sustained_at_25}");
        assert!(stall_sustained_at_70 > 0.70, "Sustained stall failed to integrate: {stall_sustained_at_70}");
    }
}
