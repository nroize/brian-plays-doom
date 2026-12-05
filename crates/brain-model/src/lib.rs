//! Complete Pure SPAUN v2 / CNRG Spiking Cognitive Architecture (`DoomSpaunBrain<B>`).
//!
//! 100% biologically pure SPAUN loop — ZERO backpropagation, ZERO GPS `(x, y, θ)` inside the brain,
//! ZERO imperative CPU node graphs, ZERO procedural `u32` countdown timers, ZERO HUD pixel scraping!
//!
//! Connects 6 spiking brain regions over a single generic `ComputeBackend`:
//!   1. **Visual Cortex** (Retinal Weber-Fechner dark adaptation -> Analytical LGN/V1 Gabor +
//!      Color/Keycard/Fireball/Motion-Opponent -> Unsupervised ZCA + Competitive Hebbian (Voja) +
//!      Local Predictive Coding / CD-1 RBM `V2/MT -> IT/Parietal` -> Exact NEF `LstsqL2` 9-col x 10-class readout)
//!   2. **Multi-Scale HexSSP Hippocampus (`SSP-SLAM`)** (Zero-GPS Vestibular Head-Direction Ring Attractor +
//!      Spiking HexSSP VCO Path Integration + Unitary Cleanup + Visual Landmark Loop Closure +
//!      `33x33` 2-D SSP Wavefront Potential-Field Navigation + 2-D Voja/PES Place Cells)
//!   3. **Prefrontal Cortex** (`D`-dim Recurrent Semantic Pointer Working Memory, `IT_VSP`, 8 Symbolic Goals & `WM_HAS_KEY`)
//!   4. **3-Timescale Spiking LMU** (8-ch x `q=6` continuous-time LIF temporal memory at `0.5s`, `2.0s`, `18.0s`)
//!   5. **Hierarchical Basal Ganglia & Thalamus** (8 SPA Strategic Options + 3-Factor Striatal TD(lambda)
//!      Actor-Critic + Exact Gurney-Prescott-Redgrave BG nuclei + Thalamus WTA)
//!   6. **Cerebellum & Parallel Continuous Motor Cortex** (6 spiking channels: fwd, strafe, turn, fire, use, weapon)

pub mod basal_ganglia;
pub mod checkpoint;
pub mod config;
pub mod hippocampus;
pub mod lmu;
pub mod motor_cortex;
pub mod pfc;
pub mod visual_cortex;
pub mod yield_guard;

use basal_ganglia::{BasalGangliaThalamus, BgDecision, ACT_COMBAT_ENGAGE};
use checkpoint::{
    load_snapshot_mmap, save_snapshot_mmap, BrainMutableSnapshot, CheckpointBaseMeta,
};
pub use config::{BrainBudget, ScaleConfig, ScalePreset, ACTION_NAMES, NUM_ACTIONS};
use hippocampus::Hippocampus;
pub use hippocampus::{HippQueryMode, HippocampalMapSnapshot, HippocampusCues};
use lmu::{LmuReadout, SpikingLmu};
pub use motor_cortex::MotorCmd;
use motor_cortex::MotorCerebellum;
use nef_core::{ComputeBackend, DeviceMemInfo, Result, Vocabulary};
use pfc::{PfcGoalState, PrefrontalCortex, NUM_PFC_GOALS};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::Instant;
use visual_cortex::{VisualCortex, VisualFeatures};

/// Frame-level sensory/odometry/reward metadata supplied by DOOM once per frame (35 Hz).
/// Note: `x`, `y`, and `angle_deg` are NEVER fed into the brain (100% zero-GPS `SSP-SLAM`!);
/// only egocentric self-motion `(forward_vel, strafe_vel, turn_vel_deg)` and homeostatic interoception
/// `(health, armor, ammo, kills, items)` enter neural processing.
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
    pub armor: f32,
    #[serde(default)]
    pub items: u32,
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
    pub pfc_goals: [f32; NUM_PFC_GOALS], // [explore, seek_med, engage, retreat, interact, exit, seek_key, unlock]
    pub vis_features: [f32; 30],         // Compact 30-ch foveated semantic percept summary
    #[serde(default)]
    pub motor_cmd: [f32; 6], // [fwd, strafe, turn_delta_deg, attack, use, weapon_switch]
    #[serde(default)]
    pub lmu_state: [f32; 6], // [door_rising, use_refractory, stall_recent, stall_sustained, turn_commit, pain_recent]
    #[serde(default)]
    pub key_mask: u8, // 1 if spiking PFC `WM_HAS_KEY` attractor is latched
    #[serde(default)]
    pub slam_pose: [f32; 3], // Brain's internal zero-GPS SSP-SLAM pose [x, y, angle_deg]
    #[serde(default)]
    pub ca3_nodes: usize, // Strictly 0 (100% continuous spiking HexSSP wavefront!)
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

    pub total_frames: u64,
    pub total_ticks: u64,
    pub total_spikes: u64,

    // Pure single-frame sensory-differencing state (ZERO countdown timers!)
    prev_health: f32,
    prev_armor: f32,
    prev_ammo: f32,
    prev_kills: u32,
    prev_items: u32,
    prev_wall_center: f32,
    last_cmd: MotorCmd,

    last_vis: VisualFeatures,
    last_hipp: HippocampusCues,
    last_pfc: PfcGoalState,
    last_lmu: LmuReadout,
    last_bg: BgDecision,
    pub last_telemetry: BrainTelemetry,
}

impl<B: ComputeBackend> DoomSpaunBrain<B> {
    /// Construct and compile the full pure-SPAUN v2 spiking brain on `backend`.
    pub fn new(backend: B, config: ScaleConfig) -> Result<Self> {
        let budget = config.budget();
        let mut vocab = Vocabulary::new(config.ssp_dim, config.seed + 900);

        let visual = VisualCortex::new(&backend, &config)?;
        let hippocampus = Hippocampus::new(&backend, &config, &mut vocab)?;
        let pfc = PrefrontalCortex::new(&backend, &config, &mut vocab)?;
        let lmu = SpikingLmu::new(&backend, &config)?;
        let basal_ganglia = BasalGangliaThalamus::new(&backend, &config)?;
        let motor = MotorCerebellum::new(&backend, &config)?;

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
            total_frames: 0,
            total_ticks: 0,
            total_spikes: 0,
            prev_health: 100.0,
            prev_armor: 0.0,
            prev_ammo: 0.0,
            prev_kills: 0,
            prev_items: 0,
            prev_wall_center: 0.0,
            last_cmd: MotorCmd::default(),
            last_vis: VisualFeatures::default(),
            last_hipp: HippocampusCues::default(),
            last_pfc: PfcGoalState::default(),
            last_lmu: LmuReadout::default(),
            last_bg: BgDecision {
                action_utilities: [0.0; NUM_ACTIONS],
                thalamus_gates: [0.0; NUM_ACTIONS],
                selected_action: 0,
                pes_delta: 0.0,
                vta_dopamine_td: 0.0,
                critic_value: 0.0,
            },
            last_telemetry: init_tel,
        })
    }

    /// Load offline-trained zero-backprop SPAUN occipital weights (`.dsweights`) into Visual Cortex.
    pub fn load_vision_weights(&mut self, path: &Path) -> Result<()> {
        self.visual.load_weights(&self.backend, path)
    }

    /// Reset transient episodic cognitive map, working memory & LMU state between DOOM episodes
    /// while preserving online-learned TD(lambda) Critic/Actor PES decoders and Voja encoders!
    pub fn reset_episode(&mut self) -> Result<()> {
        self.hippocampus.reset_episodic_map(&self.backend)?;
        self.pfc.reset_working_memory(&self.backend)?;
        self.lmu.reset_episode(&self.backend)?;
        self.basal_ganglia.reset_episode_synapses(&self.backend)?;
        self.motor.reset_episode_synapses(&self.backend)?;
        self.prev_health = 100.0;
        self.prev_armor = 0.0;
        self.prev_ammo = 0.0;
        self.prev_kills = 0;
        self.prev_items = 0;
        self.prev_wall_center = 0.0;
        self.last_cmd = MotorCmd::default();
        self.last_vis = VisualFeatures::default();
        self.last_hipp = HippocampusCues::default();
        self.last_pfc = PfcGoalState::default();
        self.last_lmu = LmuReadout::default();
        Ok(())
    }

    /// Step the entire pure-SPAUN v2 spiking brain for one DOOM frame (`n_brain_ticks` x `dt = 1 ms`).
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
        let dt_frame = (ticks as f32) * dt;

        // 1. Biological homeostatic sensory deltas (pure single-frame derivatives!)
        let health_norm = (meta.health / 100.0).clamp(0.0, 1.0);
        let ammo_norm = (meta.ammo / 50.0).clamp(0.0, 1.0);
        let damage_signal = ((self.prev_health - meta.health).max(0.0) / 25.0).clamp(0.0, 1.0);
        let health_gain = ((meta.health - self.prev_health).max(0.0) / 25.0).clamp(0.0, 1.0);
        let armor_gain = ((meta.armor - self.prev_armor).max(0.0) / 25.0).clamp(0.0, 1.0);
        let ammo_gain = if self.total_frames > 0 {
            ((meta.ammo - self.prev_ammo).max(0.0) / 15.0).clamp(0.0, 0.5)
        } else {
            0.0
        };
        let kills_gain = meta.kills.saturating_sub(self.prev_kills) as f32;
        let items_gain = meta.items.saturating_sub(self.prev_items) as f32;

        let door_opened_bonus = if self.last_lmu.door_rising > 0.20
            && (self.prev_wall_center - self.last_vis.wall_center()) > 0.16
        {
            0.55
        } else {
            0.0
        };
        let forward_explore_bonus = if meta.forward_vel > 2.5 && self.last_vis.wall_center() < 0.45 {
            0.05 * self.last_hipp.novelty
        } else {
            0.0
        };
        let stall_penalty = if self.last_lmu.stall_recent > 0.40 && self.last_lmu.door_rising < 0.20 {
            0.06
        } else {
            0.0
        };

        let bio_reward = (meta.reward_delta.clamp(-1.0, 2.0)
            + 1.25 * kills_gain
            + 0.70 * health_gain
            + 0.55 * armor_gain
            + 0.45 * items_gain
            + 0.30 * ammo_gain
            + door_opened_bonus
            + forward_explore_bonus
            - 0.85 * damage_signal
            - stall_penalty)
            .clamp(-1.5, 2.5);

        self.prev_health = meta.health;
        self.prev_armor = meta.armor;
        self.prev_ammo = meta.ammo;
        self.prev_kills = meta.kills;
        self.prev_items = meta.items;
        self.prev_wall_center = self.last_vis.wall_center();

        // Spiking LMU post-USE causality check (`t >= 0.95s`, AFTER any normal DOOM door has opened!):
        //   - If a high-confidence keyed `locked_door` is still blocking us -> `locked_door_event` (bind LOCKED_DOOR + SEEK_KEY)!
        //   - Else if a non-opening decorative wall panel didn't budge -> `false_door_wall_event` (stamp TAG_WALL & pivot away)!
        let door_fovea_closed = self.last_vis.wall[3]
            .min(self.last_vis.wall[4])
            .min(self.last_vis.wall[5])
            > 0.58
            || (self.last_vis.wall_center() > 0.68
                && self.last_vis.wall[3].min(self.last_vis.wall[5]) > 0.58);
        let use_failed_wall = self.last_lmu.use_locked_check > 0.22
            && door_fovea_closed
            && self.last_vis.wall_center() > 0.70
            && meta.forward_vel < 2.2
            && self.last_vis.exit_any() < 0.25
            && self.last_vis.enemy_inner() < 0.34
            && self.last_bg.selected_action != ACT_COMBAT_ENGAGE;
        let has_key_now = self.last_pfc.holds_key();
        let locked_wm_active = self.last_pfc.recent_locked_seen > 0.30;
        let flat_shut_door = self.last_vis.wall[2..=6].iter().all(|&w| w > 0.76);
        let locked_door_event = use_failed_wall
            && if has_key_now {
                // Only reject an acquired key on a 100% flat shut locked door (`wall[2..=6]` ALL `> 0.76`)
                // confirmed locked on approach (`locked_wm_active` or `locked_door_any > 0.34`) —
                // NEVER wipe a genuine keycard on a side door-jamb graze where the open doorway is visible!
                flat_shut_door && (locked_wm_active || self.last_vis.locked_door_any() > 0.34)
            } else {
                (self.last_vis.locked_door_fovea() > 0.38
                    && self.last_vis.locked_door_fovea() >= self.last_vis.door_fovea() * 0.90)
                    || locked_wm_active
            };
        // Tactile barrier / waist-high window-sill contact (NO `wall_center > 0.20` gate so wide
        // open windows overlooking distant courtyards immediately stamp a 3-ray `TAG_WALL` seal!):
        let tactile_barrier_contact = self.motor.last_desired_fwd() > 0.45
            && meta.forward_vel < 1.2
            && self.last_lmu.stall_recent > 0.26
            && self.last_lmu.door_rising < 0.20
            && self.last_pfc.interact < 0.20
            && self.last_bg.selected_action != ACT_COMBAT_ENGAGE
            && self.last_vis.door_fovea() < 0.28
            && self.last_vis.locked_door_fovea() < 0.28
            && self.last_vis.switch_fovea() < 0.28
            && self.last_vis.exit_fovea() < 0.24;
        // Sustained tactile ram against a waist-high window overlooking a distant door/courtyard:
        // when `stall_sustained > 0.55` with `!door_rising` & zero progress, stamp BOTH `TAG_WALL`
        // AND `TAG_NON_DOOR` so the open window NEVER hijacks `INTERACT_DOOR`!
        let window_sill_door_stall = self.motor.last_desired_fwd() > 0.45
            && meta.forward_vel < 1.0
            && self.last_lmu.stall_sustained > 0.55
            && self.last_lmu.door_rising < 0.15
            && self.last_lmu.use_refractory < 0.15
            && self.last_bg.selected_action != ACT_COMBAT_ENGAGE
            && self.last_vis.exit_fovea() < 0.24;
        let false_door_wall_event =
            (use_failed_wall && !locked_door_event) || tactile_barrier_contact || window_sill_door_stall;
        // Drift-immune causal unlock confirmation (100% pure spiking VSP + LMU, ZERO GPS!):
        // When carrying a key (`has_key_now`) after pressing USE on a visually confirmed locked door
        // (`locked_wm_active`), stepping cleanly through the open doorway (`wall_center < 0.48`)
        // confirms unlock so Hippocampus globally unbinds `TAG_LOCKED_DOOR` even after 10k-frame drift!
        let locked_door_unlocked_event = has_key_now
            && locked_wm_active
            && (self.last_lmu.door_rising > 0.02 || self.last_lmu.use_refractory > 0.04)
            && !use_failed_wall
            && meta.forward_vel > 2.2
            && self.last_vis.wall_center() < 0.48;

        // 2. Drive all 8 continuous 3-timescale Spiking LMU channels purely from sensory & efference copies!
        //    Fast (0.50 s): [0: proj_err, 1: enemy_err, 2: fire_pulse]
        //    Med  (2.00 s): [3: use_pulse, 4: fwd_stall, 5: turn_eff, 6: pain_pulse]
        //    Slow (18.0 s): [7: novelty_flow]
        let proj_u = if self.last_vis.projectile_any() > 0.18 {
            let p_err = self.last_vis.projectile_aim_err();
            let p_str = self.last_vis.projectile_any();
            let sgn = if p_err >= 0.0 { 1.0_f32 } else { -1.0_f32 };
            (p_err * p_str + 0.38 * p_str * sgn).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let enemy_u = if self.last_vis.enemy_any() > 0.20 {
            self.last_vis.enemy_aim_err().clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let fire_impulse = if self.last_cmd.attack { 3.0 } else { 0.0 };
        let use_impulse = if self.last_cmd.use_action {
            if self.last_vis.exit_any() > 0.35 {
                2.0
            } else {
                8.0
            }
        } else {
            0.0
        };
        let desired_fwd = self.motor.last_desired_fwd().max(0.0);
        let obs_fwd_norm = (meta.forward_vel.max(0.0) / 8.0).clamp(0.0, 1.0);
        let speed_mag = meta.forward_vel.hypot(meta.strafe_vel);
        let door_genuinely_rising =
            self.last_lmu.door_rising > 0.24 && self.last_lmu.use_locked_check < 0.22;
        let fwd_stall_drive = if !door_genuinely_rising
            && self.last_bg.selected_action != ACT_COMBAT_ENGAGE
        {
            if desired_fwd > 0.45 || (desired_fwd > 0.24 && self.last_vis.wall_center() > 0.65) {
                (desired_fwd - obs_fwd_norm).clamp(0.0, 1.0)
            } else if self.last_vis.wall_center() > 0.72
                && speed_mag < 0.8
                && meta.turn_vel_deg.abs() < 4.0
            {
                0.55
            } else {
                0.0
            }
        } else if self.last_bg.selected_action == ACT_COMBAT_ENGAGE
            && speed_mag < 1.5
            && kills_gain == 0.0
            && self.last_lmu.pain_recent < 0.12
            && self.last_vis.wall_center() > 0.48
        {
            // Immobile next to a wall/window/pillar firing with zero kills & zero incoming pain:
            // let spiking LMU `stall_sustained` ramp over ~2.4s to break phantom/occluded ammo burn!
            0.52
        } else {
            0.0
        };
        let turn_eff = (self.last_cmd.turn_delta_deg / 9.5).clamp(-1.0, 1.0);
        let pain_impulse = if damage_signal > 0.015 {
            (5.0 + 4.0 * damage_signal).clamp(0.0, 9.0)
        } else {
            0.0
        };
        let novelty_flow = if speed_mag > 1.2 {
            self.last_hipp.novelty.clamp(0.0, 1.0)
        } else {
            0.0
        };

        // 3. Upload sensory frame & update all cortical inputs (35 Hz) — ZERO GPS `(x, y, angle)`!
        self.visual.ingest_frame(&self.backend, rgb_frame, src_w, src_h)?;
        self.lmu.update_frame_inputs(
            &self.backend,
            [
                proj_u,
                enemy_u,
                fire_impulse,
                use_impulse,
                fwd_stall_drive,
                turn_eff,
                pain_impulse,
                novelty_flow,
            ],
            dt_frame,
        )?;

        let query_mode = self.last_pfc.select_hipp_query();
        self.hippocampus.update_frame_inputs(
            &self.backend,
            meta.forward_vel,
            meta.strafe_vel,
            meta.turn_vel_deg,
            dt_frame,
            &self.last_vis,
            damage_signal,
            bio_reward,
            query_mode,
            locked_door_event,
            false_door_wall_event,
            locked_door_unlocked_event,
        )?;
        self.pfc.update_frame_inputs(
            &self.backend,
            health_norm,
            ammo_norm,
            meta.forward_vel,
            meta.turn_vel_deg,
            &self.last_vis,
            &self.last_hipp,
            &self.last_lmu,
            locked_door_event,
            &self.hippocampus.pos_filt,
            &self.hippocampus.query_filt,
        )?;
        self.basal_ganglia.update_frame_inputs(
            &self.backend,
            &self.last_vis,
            &self.last_hipp,
            &self.last_pfc,
            &self.last_lmu,
            bio_reward,
            damage_signal,
            health_norm,
            ammo_norm,
        )?;
        self.motor.update_frame_inputs(
            &self.backend,
            &self.last_bg,
            &self.last_vis,
            &self.last_hipp,
            &self.last_pfc,
            &self.last_lmu,
            meta.forward_vel,
            meta.turn_vel_deg,
            ammo_norm,
            true,
        )?;

        // 4. Two-phase backend-resident spiking loop (`dt = 1 ms`, zero host sync inside ticks!)
        let half_ticks = (ticks / 2).max(1);
        let rem_ticks = ticks.saturating_sub(half_ticks);

        self.backend.begin_frame()?;
        let phase_a_res = (|| -> Result<()> {
            for _ in 0..half_ticks {
                self.visual.step_tick(&self.backend, dt)?;
                self.hippocampus.step_tick(&self.backend, dt)?;
                self.pfc.step_tick(&self.backend, dt)?;
                self.lmu.step_tick(&self.backend, dt)?;
                self.basal_ganglia.step_tick(&self.backend, dt)?;
                self.motor.step_tick(&self.backend, dt)?;
            }
            Ok(())
        })();
        let flush_a_res = self.backend.flush_frame();
        phase_a_res?;
        flush_a_res?;

        let mid_bg = self.basal_ganglia.readout_decision(&self.backend)?;
        let mid_lmu = self.lmu.readout(&self.backend)?;
        let active_motor_action = mid_bg.selected_action;
        if rem_ticks > 0 {
            self.motor.update_frame_inputs(
                &self.backend,
                &mid_bg,
                &self.last_vis,
                &self.last_hipp,
                &self.last_pfc,
                &mid_lmu,
                meta.forward_vel,
                meta.turn_vel_deg,
                ammo_norm,
                false,
            )?;
            self.backend.begin_frame()?;
            let phase_b_res = (|| -> Result<()> {
                for _ in 0..rem_ticks {
                    self.visual.step_tick(&self.backend, dt)?;
                    self.hippocampus.step_tick(&self.backend, dt)?;
                    self.pfc.step_tick(&self.backend, dt)?;
                    self.lmu.step_tick(&self.backend, dt)?;
                    self.basal_ganglia.step_tick(&self.backend, dt)?;
                    self.motor.step_tick(&self.backend, dt)?;
                }
                Ok(())
            })();
            let flush_b_res = self.backend.flush_frame();
            phase_b_res?;
            flush_b_res?;
        }

        // 5. Coarse 35 Hz cortical readouts & telemetry
        let mut frame_spikes = 0u64;
        frame_spikes += self.visual.take_frame_spikes(&self.backend)?;
        frame_spikes += self.hippocampus.take_frame_telemetry(&self.backend)?;
        frame_spikes += self.pfc.take_frame_spikes(&self.backend)?;
        frame_spikes += self.lmu.take_frame_spikes(&self.backend)?;
        frame_spikes += self.basal_ganglia.take_frame_telemetry(&self.backend)?;
        frame_spikes += self.motor.take_frame_telemetry(&self.backend)?;

        let raw_vis = self.visual.readout_features(&self.backend)?;
        self.last_vis = if self.last_vis.brightness > 0.0 {
            VisualFeatures::blend_nmda(&self.last_vis, &raw_vis)
        } else {
            raw_vis
        };
        self.last_hipp = self.hippocampus.readout_cues(&self.backend)?;
        self.last_pfc = self.pfc.readout_goals(&self.backend)?;
        self.last_lmu = self.lmu.readout(&self.backend)?;
        self.last_bg = self.basal_ganglia.readout_decision(&self.backend)?;
        let cmd = self
            .motor
            .readout_cmd(&self.backend, active_motor_action)?;
        self.last_cmd = cmd;

        self.total_frames += 1;
        self.total_ticks += ticks as u64;
        self.total_spikes += frame_spikes;

        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let sim_sec = (ticks as f64) * (dt as f64);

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
            critic_value: self.last_bg.critic_value,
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
            key_mask: if self.last_pfc.holds_key() { 1 } else { 0 },
            slam_pose: [
                self.hippocampus.last_x,
                self.hippocampus.last_y,
                self.hippocampus.last_angle_rad.to_degrees(),
            ],
            ca3_nodes: 0,
            vram_info: self.backend.mem_info(),
            estimated_vram_bytes: self.budget.estimated_total_vram_bytes,
        };

        Ok(cmd)
    }

    /// Decode the live 4-channel 2-D Hippocampal HexSSP cognitive map directly from spikes.
    pub fn query_hippocampal_map(&mut self, grid_res: usize) -> Result<HippocampalMapSnapshot> {
        self.hippocampus.query_map_snapshot(&self.backend, grid_res)
    }

    /// Save mutable brain state to NVMe via `memmap2`.
    pub fn save_checkpoint(&self, path: &Path) -> Result<u64> {
        let (hipp_ssp_states, hipp_hd_state, place_state) =
            self.hippocampus.dump_state(&self.backend)?;
        let (cereb_state, motor_state) = self.motor.dump_state(&self.backend)?;
        let mut synapse_memories = std::collections::HashMap::new();
        for (k, v) in self.hippocampus.dump_synapse_memories(&self.backend)? {
            synapse_memories.insert(k, v);
        }
        for (k, v) in self.pfc.dump_synapse_memories(&self.backend)? {
            synapse_memories.insert(k, v);
        }
        for (k, v) in self.lmu.dump_synapse_memories(&self.backend)? {
            synapse_memories.insert(k, v);
        }
        for (k, v) in self.basal_ganglia.dump_synapse_memories(&self.backend)? {
            synapse_memories.insert(k, v);
        }
        for (k, v) in self.motor.dump_synapse_memories(&self.backend)? {
            synapse_memories.insert(k, v);
        }
        synapse_memories.insert("vc.prev_rgb".into(), self.visual.dump_prev_rgb());
        synapse_memories.insert("brain.last_vis".into(), self.last_vis.to_full_vec());
        synapse_memories.insert("brain.last_hipp".into(), self.last_hipp.as_array().to_vec());
        synapse_memories.insert("brain.last_pfc".into(), self.last_pfc.as_full_array().to_vec());
        synapse_memories.insert(
            "brain.last_lmu".into(),
            vec![
                self.last_lmu.door_rising,
                self.last_lmu.use_refractory,
                self.last_lmu.use_locked_check,
                self.last_lmu.stall_recent,
                self.last_lmu.stall_sustained,
                self.last_lmu.turn_commit,
                self.last_lmu.pain_recent,
                self.last_lmu.proj_evade_dir,
                self.last_lmu.proj_threat,
                self.last_lmu.enemy_vel,
                self.last_lmu.fire_refrac,
                self.last_lmu.macro_stagnant,
            ],
        );

        let mut bg_meta = Vec::with_capacity(NUM_ACTIONS * 2 + 13);
        bg_meta.extend_from_slice(&self.last_bg.action_utilities);
        bg_meta.extend_from_slice(&self.last_bg.thalamus_gates);
        bg_meta.push(self.last_bg.selected_action as f32);
        bg_meta.push(self.prev_health);
        bg_meta.push(self.prev_armor);
        bg_meta.push(self.prev_ammo);
        bg_meta.push(self.prev_kills as f32);
        bg_meta.push(self.prev_items as f32);
        bg_meta.push(self.prev_wall_center);
        bg_meta.push(self.last_cmd.move_forward);
        bg_meta.push(self.last_cmd.strafe);
        bg_meta.push(self.last_cmd.turn_delta_deg);
        bg_meta.push(if self.last_cmd.attack { 1.0 } else { 0.0 });
        bg_meta.push(if self.last_cmd.use_action { 1.0 } else { 0.0 });
        bg_meta.push(if self.last_cmd.weapon_switch { 1.0 } else { 0.0 });
        synapse_memories.insert("brain.last_bg_health".into(), bg_meta);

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

    /// Restore mutable brain state from a `memmap2` checkpoint file.
    pub fn load_checkpoint(&mut self, path: &Path) -> Result<()> {
        let snap = load_snapshot_mmap(path)?;
        self.visual.load_state(&self.backend, &snap.conv_states)?;
        if let Some(prev) = snap.synapse_memories.get("vc.prev_rgb") {
            self.visual.load_prev_rgb(prev);
        }
        self.hippocampus.load_state(
            &self.backend,
            &snap.hipp_ssp_states,
            &snap.hipp_hd_state,
            &snap.place_state,
        )?;
        self.hippocampus
            .load_synapse_memories(&self.backend, &snap.synapse_memories)?;
        self.pfc.load_state(&self.backend, &snap.pfc_states)?;
        self.pfc
            .load_synapse_memories(&self.backend, &snap.synapse_memories)?;
        self.lmu.load_state(&self.backend, &snap.lmu_state)?;
        self.lmu
            .load_synapse_memories(&self.backend, &snap.synapse_memories)?;
        self.basal_ganglia
            .load_state(&self.backend, &snap.bg_states)?;
        self.basal_ganglia
            .load_synapse_memories(&self.backend, &snap.synapse_memories)?;
        self.motor
            .load_state(&self.backend, &snap.cereb_state, &snap.motor_state)?;
        self.motor
            .load_synapse_memories(&self.backend, &snap.synapse_memories)?;

        if let Some(v) = snap.synapse_memories.get("brain.last_vis") {
            if let Some(vis) = VisualFeatures::from_full_slice(v) {
                self.last_vis = vis;
            }
        }
        if let Some(v) = snap.synapse_memories.get("brain.last_hipp") {
            if let Some(h) = HippocampusCues::from_slice(v) {
                self.last_hipp = h;
            }
        }
        if let Some(v) = snap.synapse_memories.get("brain.last_pfc") {
            if let Some(p) = PfcGoalState::from_slice(v) {
                self.last_pfc = p;
            }
        }
        if let Some(v) = snap.synapse_memories.get("brain.last_lmu") {
            if v.len() >= 12 {
                self.last_lmu = LmuReadout {
                    door_rising: v[0],
                    use_refractory: v[1],
                    use_locked_check: v[2],
                    stall_recent: v[3],
                    stall_sustained: v[4],
                    turn_commit: v[5],
                    pain_recent: v[6],
                    proj_evade_dir: v[7],
                    proj_threat: v[8],
                    enemy_vel: v[9],
                    fire_refrac: v[10],
                    macro_stagnant: v[11],
                };
            }
        }
        if let Some(v) = snap.synapse_memories.get("brain.last_bg_health") {
            if v.len() >= NUM_ACTIONS * 2 + 12 {
                self.last_bg.action_utilities.copy_from_slice(&v[0..NUM_ACTIONS]);
                self.last_bg
                    .thalamus_gates
                    .copy_from_slice(&v[NUM_ACTIONS..NUM_ACTIONS * 2]);
                self.last_bg.selected_action = v[NUM_ACTIONS * 2] as usize;
                self.prev_health = v[NUM_ACTIONS * 2 + 1];
                self.prev_armor = v[NUM_ACTIONS * 2 + 2];
                self.prev_ammo = v[NUM_ACTIONS * 2 + 3];
                self.prev_kills = v[NUM_ACTIONS * 2 + 4].max(0.0) as u32;
                self.prev_items = v[NUM_ACTIONS * 2 + 5].max(0.0) as u32;
                self.prev_wall_center = v[NUM_ACTIONS * 2 + 6];
                self.last_cmd = MotorCmd {
                    move_forward: v[NUM_ACTIONS * 2 + 7],
                    strafe: v[NUM_ACTIONS * 2 + 8],
                    turn_delta_deg: v[NUM_ACTIONS * 2 + 9],
                    attack: v[NUM_ACTIONS * 2 + 10] > 0.5,
                    use_action: v[NUM_ACTIONS * 2 + 11] > 0.5,
                    weapon_switch: v.len() >= NUM_ACTIONS * 2 + 13 && v[NUM_ACTIONS * 2 + 12] > 0.5,
                    selected_action: self.last_bg.selected_action,
                };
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

    /// Profile per-region wall time (ms per 1 ms brain tick) averaged over `ticks` steps.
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
            ("Visual Cortex (Conv2D+LIF)", t_vis),
            ("Hippocampus (HexSSP-SLAM+Place)", t_hipp),
            ("Prefrontal Cortex (WM)", t_pfc),
            ("Spiking LMU (3-Scale Temporal)", t_lmu),
            ("Basal Ganglia & Striatal TD", t_bg),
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
        let w = 64usize;
        let h = 40usize;
        let mut rgb = vec![30u8; w * h * 3];
        for y in 12..28 {
            for x in 24..40 {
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
            health: 45.0,
            ammo: 20.0,
            kills: 0,
            reward_delta: 0.5,
            forward_vel: 5.0,
            strafe_vel: 0.0,
            turn_vel_deg: 0.0,
            armor: 10.0,
            items: 1,
        };
        let mut last_cmd = MotorCmd::default();
        for _ in 0..8 {
            last_cmd = brain.step_frame(10, &rgb, w, h, meta).unwrap();
        }
        assert!(brain.telemetry().last_frame_spikes > 0);
        assert!(last_cmd.selected_action < NUM_ACTIONS);
        assert!(brain.telemetry().bg_pes_delta > 0.0, "3-factor TD(lambda) PES must update!");
        assert!(brain.telemetry().critic_value.is_finite());

        let map = brain.query_hippocampal_map(17).unwrap();
        assert_eq!(map.items.len(), 17 * 17);
        let max_item = map.items.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let max_vis = map.visited.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(max_item > 0.01 && max_vis > 0.01, "max_item={max_item}, max_vis={max_vis}");

        let ckpt = std::env::temp_dir().join("doom_spaun_test_roundtrip.dscheckpoint");
        let saved_bytes = brain.save_checkpoint(&ckpt).unwrap();
        assert!(saved_bytes > 10_000);

        let mut brain2 = DoomSpaunBrain::new(CpuBackend::new(), ScaleConfig::tiny()).unwrap();
        brain2.load_checkpoint(&ckpt).unwrap();
        assert_eq!(brain2.total_frames, brain.total_frames);
        assert_eq!(brain2.total_ticks, brain.total_ticks);

        let cmd1 = brain.step_frame(5, &rgb, w, h, meta).unwrap();
        let cmd2 = brain2.step_frame(5, &rgb, w, h, meta).unwrap();
        assert_eq!(cmd1.selected_action, cmd2.selected_action);
        assert!((cmd1.move_forward - cmd2.move_forward).abs() < 1e-4);
        assert!((cmd1.turn_delta_deg - cmd2.turn_delta_deg).abs() < 1e-4);
        let _ = std::fs::remove_file(&ckpt);
    }

    #[test]
    fn spiking_td_lambda_critic_and_actor_learn_from_delayed_reward() {
        let mut brain = DoomSpaunBrain::new(CpuBackend::new(), ScaleConfig::tiny()).unwrap();
        let w = 64usize;
        let h = 40usize;
        let rgb = vec![60u8; w * h * 3];

        let mut meta = FrameMeta {
            x: 0.0,
            y: 0.0,
            angle_deg: 0.0,
            health: 100.0,
            ammo: 30.0,
            kills: 0,
            reward_delta: 0.0,
            forward_vel: 6.0,
            strafe_vel: 0.0,
            turn_vel_deg: 0.0,
            armor: 0.0,
            items: 0,
        };

        for _ in 0..10 {
            brain.step_frame(12, &rgb, w, h, meta).unwrap();
        }
        let v_before = brain.telemetry().critic_value;

        // Deliver delayed positive rewards -> VTA Dopamine TD > 0 should raise spiking Critic V(s)!
        meta.reward_delta = 1.0;
        for _ in 10..45 {
            brain.step_frame(16, &rgb, w, h, meta).unwrap();
        }
        let v_after = brain.telemetry().critic_value;
        assert!(
            v_after > v_before + 0.02,
            "Spiking Striatal TD(lambda) critic failed to increase value after positive reward: before={v_before}, after={v_after}"
        );
    }
}
