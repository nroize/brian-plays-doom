//! Complete `brian-plays-doom` v3 Zero-Backprop `e-prop` Spiking Cognitive Architecture (`DoomSpaunBrain<B>`).
//!
//! 100% HARNESS-FREE & ZERO-BACKPROPAGATION:
//!   1. **Visual Cortex (`DSWGT007`)**: Canonical `160x100` retina (2x2 box downsample from `320x200`),
//!      pre-HUD-mask flash-immune center-surround `STBAR` keybox RGBs (9 floats), Weber-Fechner
//!      dark adaptation (`y >= 84` HUD masked), 1-tic flash-immune contrast-normalized optical flow
//!      + looming `flow_div` (`5x9x3`), 6 spiking LIF conv layers on `ComputeBackend`, crosshair-centered
//!      multi-scale `5x9x(C_grid + 3)` grid + `128`-dim unit `IT_VSP`.
//!   2. **Zero-GPS HexSSP Hippocampus (`HexSspCore` + slabs)**: Per-tic vestibular HD ring + Fourier
//!      HexSSP VCO (`L_fine = 60u`, `L_coarse = 220u`), anti-aliased Voja visual loop closure,
//!      lift-gated proprioceptive wall stamping (`|dz| < 0.5 u/tic`), positive-only `M_salient`,
//!      `33x33` local Bellman wavefront (`frontier_dir`, `salient_mem_dir`), and Voja+PES place cells.
//!      Strictly INPUT-ONLY to `EpropPolicy` (never overrides!).
//!   3. **Clean 8-Channel 3-Timescale Spiking LMU (`0.5s / 2.0s / 18.0s`, `q = 6`, 48 dims)**:
//!      Zero semantic dependencies.
//!   4. **Zero-Backprop Spiking `e-prop` ALIF+LIF Policy (`DSEPR001`)**: Full autonomous control over
//!      all 6 DOOM effectors (`fwd, strafe, turn, attack, use, weapon_switch`) stepped at exact 4-tic
//!      decision boundaries (`frame_in_ep % 4 == 0`, `K_sub = 12` ALIF+LIF sub-steps, deterministic
//!      integrate-and-fire accumulator or seeded stochastic sampling).
//!   5. **Direct Neuromuscular Motor Cortex & Optional Cerebellar PES**: Exact `vec_env.py`-matched
//!      `smooth_cmd` inertia, strictly pulsing `use_action` & `weapon_switch` ONLY on `frame % 4 == 0`,
//!      with `cereb_pes_gain = 0.0` default (`±10%` only in explicit A/B ablation).

pub mod basal_ganglia;
pub mod checkpoint;
pub mod config;
pub mod eprop_policy;
pub mod hippocampus;
pub mod lmu;
pub mod motor_cortex;
pub mod pfc;
pub mod vision_v7_math;
pub mod visual_cortex;
pub mod yield_guard;

use basal_ganglia::{BasalGangliaThalamus, BgDecision};
use checkpoint::{
    load_snapshot_mmap, save_snapshot_mmap, BrainMutableSnapshot, CheckpointBaseMeta,
};
pub use config::{BrainBudget, ScaleConfig, ScalePreset, ACTION_NAMES, NUM_ACTIONS};
use eprop_policy::{EpropActionOut, EpropPolicy, CLEAN_LMU_DIM};
use hippocampus::Hippocampus;
pub use hippocampus::{HippocampalMapSnapshot, HippocampusCues, HIPP_CUE_DIM};
use lmu::{LmuReadout, SpikingLmu};
pub use motor_cortex::MotorCmd;
use motor_cortex::{MotorCerebellum, MAX_TURN_DEG};
use nef_core::{ComputeBackend, DeviceMemInfo, NefError, Result, Vocabulary};
use pfc::{PfcGoalState, PrefrontalCortex, NUM_PFC_GOALS};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;
use visual_cortex::{VisualCortex, VisualOutput, DEFAULT_C_GRID};

pub const EGO_DIM: usize = 30;
pub const N_TOTAL_ACTIONS: usize = 6;
pub const DECISION_STRIDE: usize = 4;

/// Frame-level sensory/odometry/interoception metadata supplied by DOOM once per frame (35 Hz).
/// Note: `x`, `y`, and `angle_deg` are NEVER fed into the brain (100% zero-GPS!); only egocentric
/// self-motion `(forward_vel, strafe_vel, turn_vel_deg, vel_z)` and interoception enter neural processing.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct FrameMeta {
    pub x: f32,
    pub y: f32,
    pub angle_deg: f32,
    pub health: f32,
    pub ammo: f32,
    pub kills: u32,
    pub reward_delta: f32,
    pub forward_vel: f32,
    #[serde(default)]
    pub strafe_vel: f32,
    pub turn_vel_deg: f32,
    #[serde(default)]
    pub vel_z: f32,
    #[serde(default)]
    pub armor: f32,
    #[serde(default)]
    pub items: u32,
    /// Currently selected DOOM weapon slot (`1..=7`; 0 if unknown).
    #[serde(default)]
    pub selected_weapon: u8,
    /// Four distinct DOOM inventory ammo pools `[AMMO2(bullets), AMMO3(shells), AMMO5(rockets), AMMO6(cells)]`.
    #[serde(default)]
    pub ammo_pools: [f32; 4],
}

/// Live telemetry snapshot returned after every DOOM frame for dashboard & logging.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BrainTelemetry {
    pub backend_name: String,
    pub device_name: String,
    pub scale_preset: String,
    pub total_neurons: u64,
    pub total_frames: u64,
    pub total_ticks: u64,
    pub last_frame_spikes: u64,
    pub spikes_per_sim_sec: f64,
    pub last_frame_wall_ms: f64,
    pub ms_per_brain_tick: f64,
    pub bg_utilities: [f32; NUM_ACTIONS],
    pub bg_thalamus: [f32; NUM_ACTIONS],
    pub selected_action: usize,
    pub selected_action_name: String,
    pub bg_pes_delta: f32,
    pub vta_dopamine_td: f32,
    pub critic_value: f32,
    pub place_pes_delta: f32,
    pub cereb_pes_delta: f32,
    pub pfc_goals: [f32; NUM_PFC_GOALS],
    pub vis_features: [f32; 30],
    #[serde(default)]
    pub motor_cmd: [f32; 6],
    #[serde(default)]
    pub lmu_state: [f32; 6],
    #[serde(default)]
    pub key_mask: u8,
    #[serde(default)]
    pub slam_pose: [f32; 3],
    #[serde(default)]
    pub ca3_nodes: usize,
    #[serde(default)]
    pub eprop_rate_hz: f32,
    #[serde(default)]
    pub eprop_disc_probs: [f32; 3],
    pub vram_info: DeviceMemInfo,
    pub estimated_vram_bytes: u64,
}

pub struct DoomSpaunBrain<B: ComputeBackend> {
    pub backend: B,
    pub config: ScaleConfig,
    pub budget: BrainBudget,

    pub visual: VisualCortex<B>,
    pub hippocampus: Hippocampus<B>,
    pub pfc: PrefrontalCortex<B>,
    pub lmu: SpikingLmu<B>,
    pub basal_ganglia: BasalGangliaThalamus<B>,
    pub motor: MotorCerebellum<B>,
    pub eprop: EpropPolicy,

    pub total_frames: u64,
    pub total_ticks: u64,
    pub total_spikes: u64,

    // Exact 4-tic policy boundary state matching `vec_env.py` + `train_eprop.py`
    frame_in_ep: u64,
    subtic_motion_buf: [[f32; 4]; DECISION_STRIDE],
    rew_4tic_acc: f32,
    decision_prev_hp: f32,
    decision_prev_armor: f32,
    decision_prev_kills: u32,
    decision_prev_items: u32,
    decision_prev_ammo_ego: [f32; 4],
    decision_seen_key_bits: u8,
    eprop_loaded: bool,
    prev_act_eprop: [f32; N_TOTAL_ACTIONS],
    prev_rew_eprop: f32,
    prev_td_eprop: f32,
    held_eprop_out: EpropActionOut,

    last_vis: VisualOutput,
    last_hipp: HippocampusCues,
    last_pfc: PfcGoalState,
    last_lmu: LmuReadout,
    last_bg: BgDecision,
    last_cmd: MotorCmd,
    obs_buf: Vec<f32>,
    pub last_telemetry: BrainTelemetry,
}

pub fn policy_input_dim(vis_dim: usize) -> usize {
    vis_dim + CLEAN_LMU_DIM + HIPP_CUE_DIM + EGO_DIM + N_TOTAL_ACTIONS + 1
}

/// Unified pure zero-GPS interoceptive valence `r_intero` (`R3-2`), computed bit-for-bit
/// identically in Python (`vec_env.py::compute_r_intero`) and live Rust (`DoomSpaunBrain`).
/// Uses ONLY `ego_30` deltas + flash-immune `STBAR` keybox chroma (ZERO GPS, ZERO `st.objects`, ZERO `HITCOUNT`!).
pub fn compute_r_intero(
    ego: &[f32; EGO_DIM],
    prev_ammo_ego: &mut [f32; 4],
    seen_key_bits: &mut u8,
    is_first_step: bool,
) -> f32 {
    let cur_ammo = [ego[10], ego[11], ego[12], ego[13]];
    let mut cur_keys = 0u8;
    for k in 0..3 {
        let r = ego[21 + k * 3];
        let g = ego[21 + k * 3 + 1];
        let b = ego[21 + k * 3 + 2];
        if (r * r + g * g + b * b).sqrt() > 0.18 {
            cur_keys |= 1 << k;
        }
    }
    if is_first_step {
        *prev_ammo_ego = cur_ammo;
        *seen_key_bits = cur_keys;
        return 0.0;
    }
    let d_hp = ego[6] * 25.0;
    let d_armor = ego[7] * 25.0;
    let d_kills = ego[8];
    let d_items = ego[9];
    let ammo_gain = 1.0 * (cur_ammo[0] - prev_ammo_ego[0]).max(0.0)
        + 2.0 * (cur_ammo[1] - prev_ammo_ego[1]).max(0.0)
        + 6.0 * (cur_ammo[2] - prev_ammo_ego[2]).max(0.0)
        + 3.0 * (cur_ammo[3] - prev_ammo_ego[3]).max(0.0);
    let new_keys = (cur_keys & !*seen_key_bits).count_ones() as f32;
    *prev_ammo_ego = cur_ammo;
    *seen_key_bits |= cur_keys;
    1.5 * d_kills
        + 0.25 * d_items
        + 0.02 * d_hp.max(0.0)
        - 0.04 * (-d_hp).max(0.0)
        + 0.02 * d_armor.max(0.0)
        + ammo_gain
        + 3.0 * new_keys
}

impl<B: ComputeBackend> DoomSpaunBrain<B> {
    /// Construct and compile the full v3 harness-free `e-prop` spiking brain on `backend`.
    pub fn new(backend: B, config: ScaleConfig) -> Result<Self> {
        let budget = config.budget();
        let mut vocab = Vocabulary::new(config.ssp_dim, config.seed + 900);

        let visual = VisualCortex::new(&backend, &config)?;
        let hippocampus = Hippocampus::new(&backend, &config, &mut vocab)?;
        let pfc = PrefrontalCortex::new(&backend, &config, &mut vocab)?;
        let lmu = SpikingLmu::new(&backend, &config)?;
        let basal_ganglia = BasalGangliaThalamus::new(&backend, &config)?;
        let motor = MotorCerebellum::new(&backend, &config)?;

        let d_in = policy_input_dim(visual.policy_vis_dim());
        let eprop = EpropPolicy::new_untrained(d_in, 384, 384, DEFAULT_C_GRID, config.seed);

        let init_tel = BrainTelemetry {
            backend_name: backend.name().to_string(),
            device_name: backend.device_name(),
            scale_preset: config.preset.name().to_string(),
            total_neurons: budget.total_neurons,
            total_frames: 0,
            total_ticks: 0,
            last_frame_spikes: 0,
            spikes_per_sim_sec: 0.0,
            last_frame_wall_ms: 0.0,
            ms_per_brain_tick: 0.0,
            bg_utilities: [0.0; NUM_ACTIONS],
            bg_thalamus: [0.0; NUM_ACTIONS],
            selected_action: 0,
            selected_action_name: ACTION_NAMES[0].to_string(),
            bg_pes_delta: 0.0,
            vta_dopamine_td: 0.0,
            critic_value: 0.0,
            place_pes_delta: 0.0,
            cereb_pes_delta: 0.0,
            pfc_goals: [0.0; NUM_PFC_GOALS],
            vis_features: [0.0; 30],
            motor_cmd: [0.0; 6],
            lmu_state: [0.0; 6],
            key_mask: 0,
            slam_pose: [0.0; 3],
            ca3_nodes: 0,
            eprop_rate_hz: 0.0,
            eprop_disc_probs: [0.0; 3],
            vram_info: backend.mem_info(),
            estimated_vram_bytes: budget.estimated_total_vram_bytes,
        };

        Ok(Self {
            backend,
            config,
            budget,
            visual,
            hippocampus,
            pfc,
            lmu,
            basal_ganglia,
            motor,
            eprop,
            total_frames: 0,
            total_ticks: 0,
            total_spikes: 0,
            frame_in_ep: 0,
            subtic_motion_buf: [[0.0; 4]; DECISION_STRIDE],
            rew_4tic_acc: 0.0,
            decision_prev_hp: 100.0,
            decision_prev_armor: 0.0,
            decision_prev_kills: 0,
            decision_prev_items: 0,
            decision_prev_ammo_ego: [0.0; 4],
            decision_seen_key_bits: 0,
            eprop_loaded: false,
            prev_act_eprop: [0.0; N_TOTAL_ACTIONS],
            prev_rew_eprop: 0.0,
            prev_td_eprop: 0.0,
            held_eprop_out: EpropActionOut::default(),
            last_vis: VisualOutput::default(),
            last_hipp: HippocampusCues::default(),
            last_pfc: PfcGoalState::default(),
            last_lmu: LmuReadout::default(),
            last_bg: BgDecision::default(),
            last_cmd: MotorCmd::default(),
            obs_buf: Vec::with_capacity(d_in),
            last_telemetry: init_tel,
        })
    }

    /// Load zero-backprop `DSWGT007` / `DSWGT008` Visual Cortex weights and upload to `ComputeBackend`.
    pub fn load_vision_weights(&mut self, path: &Path) -> Result<()> {
        self.visual.load_weights(&self.backend, path)?;
        let c_grid = self.visual.c_grid();
        let expected_d_in = policy_input_dim(self.visual.policy_vis_dim());
        if self.eprop_loaded && self.eprop.d_in != expected_d_in {
            return Err(NefError::DimensionMismatch {
                expected: expected_d_in,
                got: self.eprop.d_in,
            });
        }
        if self.eprop.d_in != expected_d_in {
            self.eprop =
                EpropPolicy::new_untrained(expected_d_in, 384, 384, c_grid, self.config.seed);
        }
        self.obs_buf = Vec::with_capacity(expected_d_in);
        Ok(())
    }

    /// Load trained zero-backprop `DSEPR001` `e-prop` ALIF+LIF policy weights.
    /// Strictly validates `eprop.d_in == visual.policy_vis_dim() + 99` (`R3-5`) when vision weights are loaded!
    pub fn load_eprop_weights(&mut self, path: &Path) -> Result<()> {
        let mut loaded = EpropPolicy::load_dsepr001(path)?;
        if self.visual.dswgt007.is_some() {
            let expected_d_in = policy_input_dim(self.visual.policy_vis_dim());
            if loaded.d_in != expected_d_in {
                return Err(NefError::DimensionMismatch {
                    expected: expected_d_in,
                    got: loaded.d_in,
                });
            }
        }
        loaded.reset_episode();
        self.obs_buf = Vec::with_capacity(loaded.d_in);
        self.eprop = loaded;
        self.eprop_loaded = true;
        Ok(())
    }

    /// Toggle deterministic I&F accumulator (`true`) vs seeded stochastic policy readout (`false`).
    pub fn set_deterministic(&mut self, det: bool) {
        self.eprop.set_deterministic(det);
    }

    /// Set bounded Cerebellar PES motor smoothing gain (`0.0` default for exact parity; up to `0.10` for A/B).
    pub fn set_cereb_pes_gain(&mut self, gain: f32) {
        self.motor.cereb_pes_gain = gain.clamp(0.0, 0.10);
    }

    /// Reset transient episodic states (Hippocampus, LMU, ALIF+LIF traces, Visual 1-tic buffer, smooth_cmd).
    pub fn reset_episode(&mut self) -> Result<()> {
        self.visual.reset_episode();
        self.hippocampus.reset_episode_memories(&self.backend)?;
        self.pfc.reset_working_memory(&self.backend)?;
        self.lmu.reset_memory(&self.backend)?;
        self.basal_ganglia.reset_episode_synapses(&self.backend)?;
        self.motor.reset_episode_synapses(&self.backend)?;
        self.eprop.reset_episode();

        self.frame_in_ep = 0;
        self.subtic_motion_buf = [[0.0; 4]; DECISION_STRIDE];
        self.rew_4tic_acc = 0.0;
        self.decision_prev_hp = 100.0;
        self.decision_prev_armor = 0.0;
        self.decision_prev_kills = 0;
        self.decision_prev_items = 0;
        self.decision_prev_ammo_ego = [0.0; 4];
        self.decision_seen_key_bits = 0;
        self.prev_act_eprop = [0.0; N_TOTAL_ACTIONS];
        self.prev_rew_eprop = 0.0;
        self.prev_td_eprop = 0.0;
        self.held_eprop_out = EpropActionOut::default();
        self.last_vis = VisualOutput::default();
        self.last_hipp = HippocampusCues::default();
        self.last_pfc = PfcGoalState::default();
        self.last_lmu = LmuReadout::default();
        self.last_bg = BgDecision::default();
        self.last_cmd = MotorCmd::default();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_ego_30(
        subtic_motion: &[[f32; 4]; DECISION_STRIDE],
        meta: &FrameMeta,
        d_hp: f32,
        d_armor: f32,
        d_kills: f32,
        d_items: f32,
        key_patches: &[f32; 9],
    ) -> [f32; EGO_DIM] {
        let mut ego = [0.0_f32; EGO_DIM];
        let mut fwd_s = 0.0_f32;
        let mut str_s = 0.0_f32;
        let mut trn_s = 0.0_f32;
        let mut dz_s = 0.0_f32;
        for m in subtic_motion {
            fwd_s += m[0];
            str_s += m[1];
            trn_s += m[2];
            dz_s += m[3];
        }
        let inv4 = 1.0 / (DECISION_STRIDE as f32);
        ego[0] = ((fwd_s * inv4) / 16.0).clamp(-1.5, 1.5);
        ego[1] = ((str_s * inv4) / 16.0).clamp(-1.5, 1.5);
        ego[2] = ((trn_s * inv4) / MAX_TURN_DEG).clamp(-1.5, 1.5);
        ego[3] = (dz_s / 24.0).clamp(-1.0, 1.0);
        ego[4] = (meta.health / 100.0).clamp(0.0, 2.0);
        ego[5] = (meta.armor / 100.0).clamp(0.0, 2.0);
        ego[6] = (d_hp / 25.0).clamp(-2.0, 2.0);
        ego[7] = (d_armor / 25.0).clamp(-2.0, 2.0);
        ego[8] = d_kills.clamp(0.0, 4.0);
        ego[9] = d_items.clamp(0.0, 4.0);

        // Four distinct ammo pools; fallback to scalar `meta.ammo` in bullets if pools not supplied
        let pools_nonzero = meta.ammo_pools.iter().any(|&v| v > 0.0);
        let pools = if pools_nonzero {
            meta.ammo_pools
        } else {
            [meta.ammo, 0.0, 0.0, 0.0]
        };
        ego[10] = (pools[0] / 200.0).clamp(0.0, 2.0);
        ego[11] = (pools[1] / 50.0).clamp(0.0, 2.0);
        ego[12] = (pools[2] / 50.0).clamp(0.0, 2.0);
        ego[13] = (pools[3] / 300.0).clamp(0.0, 2.0);

        // 7-bit one-hot selected weapon (slots 1..=7; default to Pistol slot 2 if unset)
        let wpn = if (1..=7).contains(&meta.selected_weapon) {
            meta.selected_weapon as usize
        } else {
            2usize
        };
        ego[14 + (wpn - 1)] = 1.0;
        ego[21..30].copy_from_slice(key_patches);
        ego
    }

    /// Execute one 35 Hz DOOM frame (`n_brain_ticks` inner `dt = 1 ms` spiking ticks) and return
    /// the continuous + discrete motor command. ZERO GPS `(x, y, angle_deg)` is ever read!
    pub fn step_frame(
        &mut self,
        n_brain_ticks: u32,
        rgb_frame: &[u8],
        src_w: usize,
        src_h: usize,
        meta: FrameMeta,
    ) -> Result<MotorCmd> {
        let t0 = Instant::now();
        let ticks = n_brain_ticks.max(1);
        let dt = self.config.dt;

        let is_first_frame = self.frame_in_ep == 0;
        let is_decision_boundary = self.frame_in_ep % (DECISION_STRIDE as u64) == 0;

        // Accumulate 1-tic vestibular self-motion & reward from the preceding tic (except frame 0)
        if !is_first_frame {
            let slot = ((self.frame_in_ep - 1) % (DECISION_STRIDE as u64)) as usize;
            self.subtic_motion_buf[slot] = [
                meta.forward_vel,
                meta.strafe_vel,
                meta.turn_vel_deg,
                meta.vel_z,
            ];
            self.rew_4tic_acc += meta.reward_delta;
        } else {
            self.subtic_motion_buf = [[0.0; 4]; DECISION_STRIDE];
            self.rew_4tic_acc = 0.0;
            self.decision_prev_hp = meta.health;
            self.decision_prev_armor = meta.armor;
            self.decision_prev_kills = meta.kills;
            self.decision_prev_items = meta.items;
        }

        // 1. Upload canonical 160x100 RGB & 1-tic Dorsal pair to spiking Visual Cortex
        self.visual
            .ingest_frame(&self.backend, rgb_frame, src_w, src_h)?;

        // 2. Run Visual Cortex spiking conv2d ticks on `ComputeBackend`:
        //    Full 3-layer `tau_syn=5ms` settling (`>= 60` ticks) on 4-tic decision frames (when `ticks >= 16`)
        //    and lightweight `ticks.min(4)` on intermediate frames -> ~15 FPS + 5x lower spiking error!
        let vis_ticks = if is_decision_boundary {
            if ticks >= 16 { ticks.max(60) } else { ticks }
        } else {
            ticks.min(4)
        };
        self.backend.begin_frame()?;
        let vis_res = (|| -> Result<()> {
            for _ in 0..vis_ticks {
                self.visual.step_tick(&self.backend, dt)?;
            }
            Ok(())
        })();
        let vis_flush = self.backend.flush_frame();
        vis_res?;
        vis_flush?;

        // 3. Exact 4-tic Policy Decision Boundary (`frame_in_ep % 4 == 0`, matching `vec_env.py`!)
        let mut eprop_spikes = 0u64;
        if is_decision_boundary {
            let vis_out = self.visual.readout(&self.backend)?;
            let (d_hp, d_armor, d_kills, d_items) = if is_first_frame {
                (0.0, 0.0, 0.0, 0.0)
            } else {
                (
                    meta.health - self.decision_prev_hp,
                    meta.armor - self.decision_prev_armor,
                    meta.kills.saturating_sub(self.decision_prev_kills) as f32,
                    meta.items.saturating_sub(self.decision_prev_items) as f32,
                )
            };
            self.decision_prev_hp = meta.health;
            self.decision_prev_armor = meta.armor;
            self.decision_prev_kills = meta.kills;
            self.decision_prev_items = meta.items;

            let ego = Self::build_ego_30(
                &self.subtic_motion_buf,
                &meta,
                d_hp,
                d_armor,
                d_kills,
                d_items,
                &vis_out.stbar_key_patches,
            );

            // Snapshot linear `prev_ammo` BEFORE `compute_r_intero` overwrites `decision_prev_ammo_ego`!
            let prev_ammo_snap = self.decision_prev_ammo_ego;
            let ammo_spent = if is_first_frame {
                0.0
            } else {
                (70.0 * (prev_ammo_snap[0] - ego[10]).max(0.0)
                    + 25.0 * (prev_ammo_snap[1] - ego[11]).max(0.0)
                    + 50.0 * (prev_ammo_snap[2] - ego[12]).max(0.0)
                    + 30.0 * (prev_ammo_snap[3] - ego[13]).max(0.0))
                .clamp(0.0, 2.0)
            };

            // Unified zero-GPS interoceptive valence `r_intero` (`R3-2`), bit-for-bit identical to Python!
            let r_intero = compute_r_intero(
                &ego,
                &mut self.decision_prev_ammo_ego,
                &mut self.decision_seen_key_bits,
                is_first_frame,
            );
            self.rew_4tic_acc = 0.0;

            // Step zero-GPS HexSSP Hippocampus on frames 4, 8, 12, ... (stay at origin on frame 0!)
            let (cues, r_nov_raw) = if is_first_frame {
                (self.hippocampus.readout_cues(), 0.0)
            } else {
                let dmg = (-ego[6]).clamp(0.0, 2.0);
                self.hippocampus.step_decision_4tic(
                    &self.backend,
                    &self.subtic_motion_buf,
                    &vis_out.it_vsp,
                    self.prev_act_eprop[0],
                    self.prev_act_eprop[4],
                    dmg,
                )?
            };

            let prev_rew_for_obs = if is_first_frame { 0.0 } else { r_intero };

            // Advance clean 8-channel 3-timescale LMU (`v5` Anti-Latch: ch3 = 6.0s linear `ammo_spent`!)
            let pain = (-ego[6]).clamp(0.0, 2.0);
            let mut key_chroma_sum = 0.0_f32;
            for k in 0..3 {
                let r = ego[21 + k * 3];
                let g = ego[21 + k * 3 + 1];
                let b = ego[21 + k * 3 + 2];
                key_chroma_sum += (r * r + g * g + b * b).sqrt();
            }
            let key_chroma_sum = key_chroma_sum.clamp(0.0, 2.0);
            let use_pulse = self.prev_act_eprop[4];
            let u_lmu = [
                vis_out.global_flow_x,
                vis_out.global_flow_div,
                cues.tactile_stall,
                ammo_spent,
                pain,
                r_nov_raw,
                use_pulse,
                key_chroma_sum,
            ];
            let lmu_feat = self.lmu.step_decision(&self.backend, u_lmu)?;

            // Assemble exact `[D_in]` observation vector matching `train_eprop.py::_assemble_policy_obs`
            // Pillar A: zero-mask autoregressive & post-kill shortcuts (`ego[0:3]`, `ego[8:10]`, `prev_act`, `prev_rew`)
            // v5: apply `sqrt()` ammo compression strictly on `ego_masked[10..14]` (keeping `ego` 100% linear!)
            let mut ego_masked = ego;
            ego_masked[0] = 0.0;
            ego_masked[1] = 0.0;
            ego_masked[2] = 0.0;
            ego_masked[8] = 0.0;
            ego_masked[9] = 0.0;
            for v in &mut ego_masked[10..14] {
                *v = v.max(0.0).sqrt();
            }
            self.obs_buf.clear();
            self.obs_buf.extend_from_slice(&vis_out.grid_flat);
            self.obs_buf.extend_from_slice(&lmu_feat);
            self.obs_buf.extend_from_slice(&cues.as_array());
            self.obs_buf.extend_from_slice(&ego_masked);
            self.obs_buf.extend_from_slice(&[0.0_f32; N_TOTAL_ACTIONS]);
            self.obs_buf.push(0.0_f32);

            // Step spiking ALIF+LIF `EpropPolicy` (`K_sub = 12` sub-steps!)
            let prev_v = self.held_eprop_out.critic_value;
            let eprop_out = self.eprop.forward_step(&self.obs_buf)?;
            eprop_spikes = eprop_out.spike_count;
            self.prev_td_eprop = if is_first_frame {
                0.0
            } else {
                prev_rew_for_obs + 0.992 * eprop_out.critic_value - prev_v
            };

            self.held_eprop_out = eprop_out;
            self.prev_act_eprop = [
                eprop_out.move_forward,
                eprop_out.strafe,
                eprop_out.turn_4tic_deg,
                if eprop_out.attack { 1.0 } else { 0.0 },
                if eprop_out.use_action { 1.0 } else { 0.0 },
                if eprop_out.weapon_switch { 1.0 } else { 0.0 },
            ];
            self.prev_rew_eprop = prev_rew_for_obs;
            self.last_hipp = cues;
            self.last_lmu = self.lmu.readout();
            self.last_vis = vis_out;
        }

        // 4. Drive remaining spiking `ComputeBackend` regions cleanly from live neural state
        self.pfc.update_frame_inputs(
            &self.backend,
            &self.last_vis.it_vsp,
            &self.last_hipp,
            &self.held_eprop_out,
            &self.hippocampus.pos_filt,
            &self.hippocampus.query_filt,
        )?;
        self.basal_ganglia.update_from_eprop(
            &self.backend,
            &self.held_eprop_out,
            meta.reward_delta,
        )?;
        self.motor.update_from_eprop(
            &self.backend,
            &self.held_eprop_out,
            meta.forward_vel,
            meta.turn_vel_deg,
            is_decision_boundary,
        )?;

        self.backend.begin_frame()?;
        let step_res = (|| -> Result<()> {
            for _ in 0..ticks {
                self.hippocampus.step_tick(&self.backend, dt)?;
                self.pfc.step_tick(&self.backend, dt)?;
                self.lmu.step_tick(&self.backend, dt)?;
                self.basal_ganglia.step_tick(&self.backend, dt)?;
                self.motor.step_tick(&self.backend, dt)?;
            }
            Ok(())
        })();
        let step_flush = self.backend.flush_frame();
        step_res?;
        step_flush?;

        // 5. Collect spikes & emit exact neuromuscular 35 Hz command (rising-edge pulses ONLY on frame % 4 == 0!)
        let mut frame_spikes = eprop_spikes;
        frame_spikes += self.visual.take_frame_spikes(&self.backend)?;
        frame_spikes += self.hippocampus.take_frame_telemetry(&self.backend)?;
        frame_spikes += self.pfc.take_frame_spikes(&self.backend)?;
        frame_spikes += self.lmu.take_frame_spikes(&self.backend)?;
        frame_spikes += self.basal_ganglia.take_frame_telemetry(&self.backend)?;
        frame_spikes += self.motor.take_frame_telemetry(&self.backend)?;

        self.last_pfc = self.pfc.readout_goals();
        self.last_bg = self.basal_ganglia.readout_decision();
        let cmd = self.motor.compute_cmd(
            &self.backend,
            &self.held_eprop_out,
            is_decision_boundary,
            self.last_bg.selected_action,
        )?;
        self.last_cmd = cmd;

        self.frame_in_ep += 1;
        self.total_frames += 1;
        self.total_ticks += ticks as u64;
        self.total_spikes += frame_spikes;

        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let sim_sec = (ticks as f64) * (dt as f64);

        // Telemetry-only key presence flag inferred strictly from flash-immune STBAR patch chroma
        let mut key_bits = 0u8;
        for k in 0..3 {
            let r = self.last_vis.stbar_key_patches[k * 3];
            let g = self.last_vis.stbar_key_patches[k * 3 + 1];
            let b = self.last_vis.stbar_key_patches[k * 3 + 2];
            if (r * r + g * g + b * b).sqrt() > 0.18 {
                key_bits |= 1 << k;
            }
        }

        self.last_telemetry = BrainTelemetry {
            backend_name: self.backend.name().to_string(),
            device_name: self.backend.device_name(),
            scale_preset: self.config.preset.name().to_string(),
            total_neurons: self.budget.total_neurons,
            total_frames: self.total_frames,
            total_ticks: self.total_ticks,
            last_frame_spikes: frame_spikes,
            spikes_per_sim_sec: (frame_spikes as f64) / sim_sec.max(1e-9),
            last_frame_wall_ms: wall_ms,
            ms_per_brain_tick: wall_ms / (ticks as f64),
            bg_utilities: self.last_bg.action_utilities,
            bg_thalamus: self.last_bg.thalamus_gates,
            selected_action: self.last_bg.selected_action,
            selected_action_name: ACTION_NAMES[self.last_bg.selected_action].to_string(),
            bg_pes_delta: self.last_bg.pes_delta,
            vta_dopamine_td: self.last_bg.vta_dopamine_td,
            critic_value: self.held_eprop_out.critic_value,
            place_pes_delta: self.hippocampus.last_pes_delta,
            cereb_pes_delta: self.motor.last_pes_delta,
            pfc_goals: self.last_pfc.as_array(),
            vis_features: self.last_vis.to_compact_30(),
            motor_cmd: [
                cmd.move_forward,
                cmd.strafe,
                cmd.turn_delta_deg,
                if cmd.attack { 1.0 } else { 0.0 },
                if cmd.use_action { 1.0 } else { 0.0 },
                if cmd.weapon_switch { 1.0 } else { 0.0 },
            ],
            lmu_state: self.last_lmu.as_array(),
            key_mask: key_bits,
            slam_pose: [
                self.hippocampus.last_x,
                self.hippocampus.last_y,
                self.hippocampus.last_angle_rad.to_degrees(),
            ],
            ca3_nodes: 0,
            eprop_rate_hz: self.held_eprop_out.mean_rate_hz,
            eprop_disc_probs: self.held_eprop_out.disc_probs,
            vram_info: self.backend.mem_info(),
            estimated_vram_bytes: self.budget.estimated_total_vram_bytes,
        };

        Ok(cmd)
    }

    pub fn query_hippocampal_map(&mut self, grid_res: usize) -> Result<HippocampalMapSnapshot> {
        self.hippocampus.query_map_snapshot(&self.backend, grid_res)
    }

    /// Save mutable brain state to NVMe via `memmap2` (`DSCKPT03`).
    pub fn save_checkpoint(&self, path: &Path) -> Result<u64> {
        let (hipp_ssp_states, hipp_hd_state, place_state) =
            self.hippocampus.dump_state(&self.backend)?;
        let (cereb_state, motor_state) = self.motor.dump_state(&self.backend)?;
        let mut synapse_memories: HashMap<String, Vec<f32>> = HashMap::new();
        for (k, v) in self.hippocampus.dump_memories(&self.backend)? {
            synapse_memories.insert(k, v);
        }
        for (k, v) in self.pfc.dump_memories(&self.backend)? {
            synapse_memories.insert(k, v);
        }
        synapse_memories.insert("vc.prev_rgb".into(), self.visual.dump_prev_rgb_f32());
        synapse_memories.insert("lmu.clean_state".into(), self.lmu.dump_memory_vec());
        synapse_memories.insert("eprop.v".into(), self.eprop.v.clone());
        synapse_memories.insert("eprop.a".into(), self.eprop.a.clone());
        synapse_memories.insert("eprop.z_prev".into(), self.eprop.z_prev.clone());
        synapse_memories.insert("eprop.z_filt".into(), self.eprop.z_filt.clone());
        synapse_memories.insert("eprop.if_accum".into(), self.eprop.if_accum.to_vec());
        synapse_memories.insert(
            "brain.v3_state".into(),
            vec![
                self.frame_in_ep as f32,
                self.rew_4tic_acc,
                self.decision_prev_hp,
                self.decision_prev_armor,
                self.decision_prev_kills as f32,
                self.decision_prev_items as f32,
                self.prev_rew_eprop,
                self.prev_td_eprop,
                self.motor.smooth_cmd[0],
                self.motor.smooth_cmd[1],
                self.motor.smooth_cmd[2],
                self.motor.cereb_pes_gain,
                self.held_eprop_out.move_forward,
                self.held_eprop_out.strafe,
                self.held_eprop_out.turn_4tic_deg,
                if self.held_eprop_out.attack { 1.0 } else { 0.0 },
                if self.held_eprop_out.use_action { 1.0 } else { 0.0 },
                if self.held_eprop_out.weapon_switch { 1.0 } else { 0.0 },
                self.held_eprop_out.critic_value,
                self.held_eprop_out.mean_rate_hz,
                self.held_eprop_out.disc_probs[0],
                self.held_eprop_out.disc_probs[1],
                self.held_eprop_out.disc_probs[2],
            ],
        );
        synapse_memories.insert("brain.prev_act".into(), self.prev_act_eprop.to_vec());
        synapse_memories.insert(
            "brain.subtic_buf".into(),
            self.subtic_motion_buf.iter().flat_map(|r| *r).collect(),
        );

        let snap = BrainMutableSnapshot {
            header_base: CheckpointBaseMeta {
                config: self.config.clone(),
                total_frames: self.total_frames,
                total_ticks: self.total_ticks,
                total_spikes: self.total_spikes,
                agent_x: self.hippocampus.last_x,
                agent_y: self.hippocampus.last_y,
                agent_angle_rad: self.hippocampus.last_angle_rad,
            },
            conv_states: self.visual.dump_state(&self.backend)?,
            hipp_ssp_states,
            hipp_hd_state,
            place_state,
            pfc_states: self.pfc.dump_state(&self.backend)?,
            lmu_state: self.lmu.dump_state(&self.backend)?,
            bg_states: self.basal_ganglia.dump_state(&self.backend)?,
            cereb_state,
            motor_state,
            synapse_memories,
        };
        save_snapshot_mmap(path, &snap)
    }

    /// Restore mutable brain state from a `DSCKPT03` checkpoint file.
    pub fn load_checkpoint(&mut self, path: &Path) -> Result<()> {
        let snap = load_snapshot_mmap(path)?;
        self.visual.load_state(&self.backend, &snap.conv_states)?;
        if let Some(prev) = snap.synapse_memories.get("vc.prev_rgb") {
            self.visual.load_prev_rgb_f32(prev);
        }
        self.hippocampus.load_state(
            &self.backend,
            &snap.hipp_ssp_states,
            &snap.hipp_hd_state,
            &snap.place_state,
        )?;
        self.hippocampus
            .load_memories(&self.backend, &snap.synapse_memories)?;
        self.pfc.load_state(&self.backend, &snap.pfc_states)?;
        self.pfc
            .load_memories(&self.backend, &snap.synapse_memories)?;
        self.lmu.load_state(&self.backend, &snap.lmu_state)?;
        if let Some(v) = snap.synapse_memories.get("lmu.clean_state") {
            self.lmu.load_memory_vec(v);
        }
        self.basal_ganglia
            .load_state(&self.backend, &snap.bg_states)?;
        self.motor
            .load_state(&self.backend, &snap.cereb_state, &snap.motor_state)?;

        let cp = |key: &str, dst: &mut [f32]| {
            if let Some(v) = snap.synapse_memories.get(key) {
                if v.len() == dst.len() {
                    dst.copy_from_slice(v);
                }
            }
        };
        cp("eprop.v", &mut self.eprop.v);
        cp("eprop.a", &mut self.eprop.a);
        cp("eprop.z_prev", &mut self.eprop.z_prev);
        cp("eprop.z_filt", &mut self.eprop.z_filt);
        cp("eprop.if_accum", &mut self.eprop.if_accum);
        cp("brain.prev_act", &mut self.prev_act_eprop);
        if let Some(v) = snap.synapse_memories.get("brain.subtic_buf") {
            for (i, ch) in v.chunks_exact(4).take(DECISION_STRIDE).enumerate() {
                self.subtic_motion_buf[i] = [ch[0], ch[1], ch[2], ch[3]];
            }
        }
        if let Some(v) = snap.synapse_memories.get("brain.v3_state") {
            if v.len() >= 20 {
                self.frame_in_ep = v[0].max(0.0).round() as u64;
                self.rew_4tic_acc = v[1];
                self.decision_prev_hp = v[2];
                self.decision_prev_armor = v[3];
                self.decision_prev_kills = v[4].max(0.0).round() as u32;
                self.decision_prev_items = v[5].max(0.0).round() as u32;
                self.prev_rew_eprop = v[6];
                self.prev_td_eprop = v[7];
                self.motor.smooth_cmd = [v[8], v[9], v[10]];
                self.motor.cereb_pes_gain = v[11];
                self.held_eprop_out.move_forward = v[12];
                self.held_eprop_out.strafe = v[13];
                self.held_eprop_out.turn_4tic_deg = v[14];
                self.held_eprop_out.attack = v[15] > 0.5;
                self.held_eprop_out.use_action = v[16] > 0.5;
                self.held_eprop_out.weapon_switch = v[17] > 0.5;
                self.held_eprop_out.critic_value = v[18];
                self.held_eprop_out.mean_rate_hz = v[19];
                if v.len() >= 23 {
                    self.held_eprop_out.disc_probs = [v[20], v[21], v[22]];
                }
            }
        }

        self.total_frames = snap.header_base.total_frames;
        self.total_ticks = snap.header_base.total_ticks;
        self.total_spikes = snap.header_base.total_spikes;
        self.hippocampus.last_x = snap.header_base.agent_x;
        self.hippocampus.last_y = snap.header_base.agent_y;
        self.hippocampus.last_angle_rad = snap.header_base.agent_angle_rad;
        Ok(())
    }

    pub fn telemetry(&self) -> &BrainTelemetry {
        &self.last_telemetry
    }

    pub fn profile_regions(&mut self, ticks: u32) -> Result<[(&'static str, f64); 6]> {
        let ticks = ticks.max(1);
        let dt = self.config.dt;
        let inv = 1.0 / (ticks as f64);

        let mut measure = |f: &mut dyn FnMut(&mut Self) -> Result<()>| -> Result<f64> {
            self.backend.synchronize()?;
            let t0 = Instant::now();
            self.backend.begin_frame()?;
            for _ in 0..ticks {
                f(self)?;
            }
            self.backend.flush_frame()?;
            Ok(t0.elapsed().as_secs_f64() * 1000.0 * inv)
        };

        let t_vis = measure(&mut |s| s.visual.step_tick(&s.backend, dt))?;
        let t_hipp = measure(&mut |s| s.hippocampus.step_tick(&s.backend, dt))?;
        let t_pfc = measure(&mut |s| s.pfc.step_tick(&s.backend, dt))?;
        let t_lmu = measure(&mut |s| s.lmu.step_tick(&s.backend, dt))?;
        let t_bg = measure(&mut |s| s.basal_ganglia.step_tick(&s.backend, dt))?;
        let t_mot = measure(&mut |s| s.motor.step_tick(&s.backend, dt))?;

        let _ = self.visual.take_frame_spikes(&self.backend)?;
        let _ = self.hippocampus.take_frame_telemetry(&self.backend)?;
        let _ = self.pfc.take_frame_spikes(&self.backend)?;
        let _ = self.lmu.take_frame_spikes(&self.backend)?;
        let _ = self.basal_ganglia.take_frame_telemetry(&self.backend)?;
        let _ = self.motor.take_frame_telemetry(&self.backend)?;

        Ok([
            ("Visual Cortex (DSWGT007 LIF)", t_vis),
            ("Hippocampus (HexSSP-SLAM+Place)", t_hipp),
            ("Prefrontal Cortex (WM)", t_pfc),
            ("Spiking LMU (Clean 8-ch)", t_lmu),
            ("Basal Ganglia & Thalamus", t_bg),
            ("Cerebellum & Motor", t_mot),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nef_cpu::CpuBackend;

    #[test]
    fn full_tiny_brain_step_map_and_checkpoint_roundtrip() {
        let mut brain = DoomSpaunBrain::new(CpuBackend::new(), ScaleConfig::tiny()).unwrap();
        let w = 320usize;
        let h = 200usize;
        let mut rgb = vec![30u8; w * h * 3];
        for y in 40..120 {
            for x in 100..220 {
                let off = (y * w + x) * 3;
                rgb[off] = 40;
                rgb[off + 1] = 240;
                rgb[off + 2] = 50;
            }
        }

        let meta = FrameMeta {
            x: 150.0,
            y: -100.0,
            angle_deg: 0.0,
            health: 75.0,
            ammo: 20.0,
            kills: 0,
            reward_delta: 0.5,
            forward_vel: 5.0,
            strafe_vel: 0.0,
            turn_vel_deg: 0.0,
            vel_z: 0.0,
            armor: 10.0,
            items: 1,
            selected_weapon: 2,
            ammo_pools: [20.0, 8.0, 0.0, 0.0],
        };
        let mut last_cmd = MotorCmd::default();
        for f in 0..8u32 {
            let mut m = meta;
            m.items = 1 + (f / 4);
            last_cmd = brain.step_frame(6, &rgb, w, h, m).unwrap();
        }
        assert!(brain.telemetry().last_frame_spikes > 0);
        assert!(last_cmd.selected_action < NUM_ACTIONS);
        assert!(brain.telemetry().critic_value.is_finite());

        // After 8 frames (>= 2 decision strides), HexSSP visited map must be populated!
        let map = brain.query_hippocampal_map(17).unwrap();
        assert_eq!(map.items.len(), 17 * 17);
        let max_vis = map.visited.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(max_vis > 0.01, "max_vis={max_vis}");

        let ckpt = std::env::temp_dir().join("doom_spaun_v3_test_roundtrip.dscheckpoint");
        let saved_bytes = brain.save_checkpoint(&ckpt).unwrap();
        assert!(saved_bytes > 10_000);

        let mut brain2 = DoomSpaunBrain::new(CpuBackend::new(), ScaleConfig::tiny()).unwrap();
        brain2.load_checkpoint(&ckpt).unwrap();
        assert_eq!(brain2.total_frames, brain.total_frames);
        assert_eq!(brain2.total_ticks, brain.total_ticks);

        let cmd1 = brain.step_frame(4, &rgb, w, h, meta).unwrap();
        let cmd2 = brain2.step_frame(4, &rgb, w, h, meta).unwrap();
        assert!((cmd1.move_forward - cmd2.move_forward).abs() < 1e-4);
        assert!((cmd1.turn_delta_deg - cmd2.turn_delta_deg).abs() < 1e-4);
        let _ = std::fs::remove_file(&ckpt);
    }

    #[test]
    fn edge_buttons_pulse_strictly_on_4tic_boundary() {
        let mut brain = DoomSpaunBrain::new(CpuBackend::new(), ScaleConfig::tiny()).unwrap();
        // Force use & weapon_switch logits high + pre-bias I&F accumulator so deterministic I&F fires at every decision boundary
        brain.eprop.b_actor_disc = [6.0, 6.0, 6.0];
        brain.eprop.if_accum = [0.5, 0.5, 0.5];
        let rgb = vec![40u8; 160 * 100 * 3];
        let meta = FrameMeta {
            health: 100.0,
            selected_weapon: 2,
            ..Default::default()
        };
        let mut pulses = Vec::new();
        for _ in 0..8 {
            let cmd = brain.step_frame(2, &rgb, 160, 100, meta).unwrap();
            pulses.push((cmd.use_action, cmd.weapon_switch));
        }
        // Must pulse on frames 0 and 4 ONLY, never on 1, 2, 3, 5, 6, 7!
        assert_eq!(
            pulses,
            vec![
                (true, true),
                (false, false),
                (false, false),
                (false, false),
                (true, true),
                (false, false),
                (false, false),
                (false, false),
            ]
        );
    }
}
