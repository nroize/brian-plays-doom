//! Complete DOOM-SPAUN v2 Spiking Cognitive Architecture (`DoomSpaunBrain<B>`).
//!
//! Connects all 5 brain regions over a single generic `ComputeBackend`:
//!   Visual Cortex (Spiking Dual-Stream CNN -> 18 DOOM-level semantic channels)
//!   -> Hippocampus (High-D SSP Map + FFT Circular Convolution + PFC-gated unbinding + 2D Voja/PES Place Cells)
//!   -> Prefrontal Cortex (D-dim Recurrent Working Memory + 6 SPAUN Subgoals + Episodic Key-Door Binding)
//!   -> Basal Ganglia & Thalamus (3-Factor Spiking TD(lambda) Critic & Actor + Exact Gurney-Prescott-Redgrave WTA)
//!   -> Cerebellum & Motor Cortex (Online Error PES + Continuous DOOM Motor Output + Edge-Triggered USE)

pub mod basal_ganglia;
pub mod checkpoint;
pub mod config;
pub mod hippocampus;
pub mod motor_cortex;
pub mod pfc;
pub mod visual_cortex;
pub mod yield_guard;

use basal_ganglia::{BasalGangliaThalamus, BgDecision};
use checkpoint::{
    load_snapshot_mmap, save_snapshot_mmap, BrainMutableSnapshot, CheckpointBaseMeta,
};
pub use config::{BrainBudget, ScaleConfig, ScalePreset, ACTION_NAMES, NUM_ACTIONS};
use hippocampus::Hippocampus;
pub use hippocampus::{HippQueryMode, HippocampalMapSnapshot, HippocampusCues};
pub use motor_cortex::MotorCmd;
use motor_cortex::MotorCerebellum;
use nef_core::{ComputeBackend, DeviceMemInfo, Result, Vocabulary};
use pfc::{PfcGoalState, PrefrontalCortex};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::Instant;
use visual_cortex::{VisualCortex, VisualFeatures, NUM_VISUAL_SEMANTIC_CHANNELS};

/// Frame-level sensory/odometry/reward metadata supplied by DOOM once per frame (35 Hz).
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
    pub pfc_goals: [f32; 6], // [explore, seek_medkit, engage, retreat, interact, unlock_door]
    pub vis_features: [f32; NUM_VISUAL_SEMANTIC_CHANNELS], // 30-ch foveated semantic percepts
    #[serde(default)]
    pub motor_cmd: [f32; 5], // [fwd, strafe, turn_delta_deg, attack, use]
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
    pub basal_ganglia: BasalGangliaThalamus<B>,
    pub motor: MotorCerebellum<B>,

    pub total_frames: u64,
    pub total_ticks: u64,
    pub total_spikes: u64,
    prev_health: f32,
    prev_armor: f32,
    prev_ammo: f32,
    prev_kills: u32,
    prev_items: u32,
    prev_wall_center: f32,
    stall_counter: f32,
    turn_bias_sign: f32,
    interact_stall_frames: u32,
    locked_door_remembered: bool,
    key_acquired_for_lock: bool,
    locked_door_cooldown: u32,
    exit_seen_cooldown: u32,
    last_vis: VisualFeatures,
    last_hipp: HippocampusCues,
    last_pfc: PfcGoalState,
    last_bg: BgDecision,
    pub last_telemetry: BrainTelemetry,
}

impl<B: ComputeBackend> DoomSpaunBrain<B> {
    /// Construct and compile the full DOOM-SPAUN spiking brain on `backend`.
    pub fn new(backend: B, config: ScaleConfig) -> Result<Self> {
        let budget = config.budget();
        let mut vocab = Vocabulary::new(config.ssp_dim, config.seed + 900);

        let visual = VisualCortex::new(&backend, &config)?;
        let hippocampus = Hippocampus::new(&backend, &config, &mut vocab)?;
        let pfc = PrefrontalCortex::new(&backend, &config, &mut vocab)?;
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
            pfc_goals: [0.0; 6],
            vis_features: [0.0; NUM_VISUAL_SEMANTIC_CHANNELS],
            motor_cmd: [0.0; 5],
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
            stall_counter: 0.0,
            turn_bias_sign: 1.0,
            interact_stall_frames: 0,
            locked_door_remembered: false,
            key_acquired_for_lock: false,
            locked_door_cooldown: 0,
            exit_seen_cooldown: 0,
            last_vis: VisualFeatures::default(),
            last_hipp: HippocampusCues::default(),
            last_pfc: PfcGoalState::default(),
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

    /// Load offline-trained PyTorch CNN weights (`.dsweights`) into the Visual Cortex.
    pub fn load_vision_weights(&mut self, path: &Path) -> Result<()> {
        self.visual.load_weights(&self.backend, path)
    }

    /// Reset transient episodic cognitive map & working memory between DOOM episodes
    /// while preserving online-learned TD(lambda) Critic/Actor PES decoders and Voja encoders!
    pub fn reset_episode(&mut self) -> Result<()> {
        self.hippocampus.reset_episodic_map(&self.backend)?;
        self.pfc.reset_working_memory(&self.backend)?;
        self.basal_ganglia.reset_episode_synapses(&self.backend)?;
        self.motor.reset_episode_synapses(&self.backend)?;
        self.prev_health = 100.0;
        self.prev_armor = 0.0;
        self.prev_ammo = 0.0;
        self.prev_kills = 0;
        self.prev_items = 0;
        self.prev_wall_center = 0.0;
        self.stall_counter = 0.0;
        self.interact_stall_frames = 0;
        self.locked_door_remembered = false;
        self.key_acquired_for_lock = false;
        self.locked_door_cooldown = 0;
        self.exit_seen_cooldown = 0;
        self.last_vis = VisualFeatures::default();
        self.last_hipp = HippocampusCues::default();
        self.last_pfc = PfcGoalState::default();
        Ok(())
    }

    /// Step the entire spiking brain for one DOOM frame (`n_brain_ticks` × `dt = 1 ms`).
    ///
    /// This is the coarse 35 Hz boundary exposed to Python (`PyO3`) or native Rust runners:
    /// all 28-29 inner `dt = 1 ms` steps stay backend-resident.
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

        // Track door-opening progress (INTERACT_USE succeeded and path opened!)
        let cur_wall_center = self.last_vis.wall_center();
        let door_opened_bonus = if self.last_bg.selected_action == 8
            && self.prev_wall_center > 0.52
            && cur_wall_center < self.prev_wall_center - 0.16
        {
            if self.locked_door_remembered && self.key_acquired_for_lock {
                // Successfully unlocked the remembered locked door!
                self.locked_door_remembered = false;
                self.key_acquired_for_lock = false;
            }
            0.30
        } else {
            0.0
        };

        // Episodic keycard/progression pickup latch for locked-door subgoal!
        if self.locked_door_remembered && items_gain > 0.0 {
            self.key_acquired_for_lock = true;
            self.locked_door_cooldown = 0;
        }

        // Update tracked physiological baselines
        self.prev_health = meta.health;
        self.prev_armor = meta.armor;
        self.prev_ammo = meta.ammo;
        self.prev_kills = meta.kills;
        self.prev_items = meta.items;
        self.prev_wall_center = cur_wall_center;
        let angle_rad = meta.angle_deg.to_radians();

        // 1. Ingest RGB frame once per DOOM tic (35 Hz)
        self.visual.ingest_frame(&self.backend, rgb_frame, src_w, src_h)?;

        // Proprioceptive wall-collision / stall & locked-door detector
        let moving_fwd_action = matches!(self.last_bg.selected_action, 0 | 6 | 8 | 9);
        if self.total_frames > 1 && moving_fwd_action && meta.forward_vel.abs() < 1.2 {
            self.stall_counter = (self.stall_counter + 0.35).min(1.0);
        } else {
            self.stall_counter = (self.stall_counter - 0.15).max(0.0);
            if self.stall_counter == 0.0 && (self.total_frames.is_multiple_of(35)) {
                self.turn_bias_sign = -self.turn_bias_sign;
            }
        }

        // Locked-door detection: pressing INTERACT_USE against a door that stays blocked ->
        // bind `LOCKED_DOOR ⊛ S(x,y)` in Hippocampus and go search for a keycard!
        let mut record_locked_door_ahead = false;
        if self.last_bg.selected_action == 8
            && cur_wall_center > 0.45
            && meta.forward_vel.abs() < 1.2
        {
            self.interact_stall_frames = self.interact_stall_frames.saturating_add(1);
            // Allow ~0.7s (24 frames) for standard DOOM sliding doors to rise open before marking locked!
            if self.interact_stall_frames == 24 && !self.key_acquired_for_lock {
                record_locked_door_ahead = true;
                self.locked_door_remembered = true;
                self.locked_door_cooldown = 90;
            }
        } else {
            self.interact_stall_frames = 0;
        }
        self.locked_door_cooldown = self.locked_door_cooldown.saturating_sub(1);

        let exit_visible = self.last_vis.exit_any();
        if exit_visible > 0.30 {
            self.exit_seen_cooldown = 180;
        } else {
            self.exit_seen_cooldown = self.exit_seen_cooldown.saturating_sub(1);
        }

        let mut eff_vis = self.last_vis;
        if self.stall_counter > 0.2 {
            eff_vis.wall[2] = eff_vis.wall[2].max(self.stall_counter);
            if self.turn_bias_sign > 0.0 {
                eff_vis.wall[3] = eff_vis.wall[3].max(0.75 * self.stall_counter);
                eff_vis.wall[4] = eff_vis.wall[4].max(0.75 * self.stall_counter);
            } else {
                eff_vis.wall[0] = eff_vis.wall[0].max(0.75 * self.stall_counter);
                eff_vis.wall[1] = eff_vis.wall[1].max(0.75 * self.stall_counter);
            }
        }

        // Smooth biological reward compression handles both sparse [0..1] (my_way_home)
        // and large distance-scaled [-100..+100] (deadly_corridor) rewards without saturating TD(lambda)!
        let env_rew_norm = if meta.reward_delta.abs() > 2.0 {
            (meta.reward_delta * 0.025).tanh()
        } else {
            meta.reward_delta.clamp(-1.0, 1.0)
        };
        let novelty_bonus = if meta.forward_vel.abs() > 2.0 {
            0.045 * self.last_hipp.novelty
        } else {
            0.0
        };
        let bio_reward = (env_rew_norm
            + 0.45 * kills_gain.min(2.0)
            + 0.30 * (health_gain + armor_gain).min(1.5)
            + 0.25 * items_gain.min(2.0)
            + 0.12 * ammo_gain
            + door_opened_bonus
            + novelty_bonus
            - 0.30 * damage_signal
            - 0.08 * self.stall_counter)
            .clamp(-1.5, 1.5);

        let query_mode = self.last_pfc.select_hipp_query(
            self.locked_door_remembered,
            self.key_acquired_for_lock,
            self.exit_seen_cooldown > 0,
        );
        let locked_door_suppress = if self.locked_door_cooldown > 0 { 0.85 } else { 0.0 };
        let has_landmark_memory = (self.locked_door_remembered && self.key_acquired_for_lock)
            || self.exit_seen_cooldown > 0;

        // 2. Update cognitive region frame inputs using previous frame's cortical readouts
        self.hippocampus.update_frame_inputs(
            &self.backend,
            meta.x,
            meta.y,
            angle_rad,
            &eff_vis,
            bio_reward,
            damage_signal,
            query_mode,
            record_locked_door_ahead,
        )?;
        self.pfc.update_frame_inputs(
            &self.backend,
            health_norm,
            ammo_norm,
            &eff_vis,
            &self.last_hipp,
            self.locked_door_remembered,
            self.key_acquired_for_lock,
            self.hippocampus.pos_buffer(),
            self.hippocampus.query_buffer(),
        )?;
        self.basal_ganglia.update_frame_inputs(
            &self.backend,
            &eff_vis,
            &self.last_hipp,
            &self.last_pfc,
            bio_reward,
            damage_signal,
            health_norm,
            ammo_norm,
            self.turn_bias_sign,
            self.stall_counter,
            locked_door_suppress,
            has_landmark_memory,
        )?;
        self.motor.update_frame_inputs(
            &self.backend,
            &self.last_bg,
            &eff_vis,
            &self.last_hipp,
            meta.forward_vel,
            meta.turn_vel_deg,
            self.stall_counter,
            true,
        )?;

        // 3. Biologically realistic two-phase cortico-striatal-thalamo-cortical frame integration:
        //    Phase A (~10-14 ms): Visual Cortex, Hippocampus, PFC, and Basal Ganglia WTA settle.
        //    Mid-frame thalamic gate (~40-byte readout): immediately relays the newly settled BG
        //    action to Motor Cortex & Cerebellum (eliminating the 1-frame action-motor lag!).
        //    Phase B (~10-15 ms): Motor Cortex & Cerebellum execute the current frame's action!
        let half_ticks = (ticks / 2).max(1);
        let rem_ticks = ticks.saturating_sub(half_ticks);

        self.backend.begin_frame()?;
        let phase_a_res = (|| -> Result<()> {
            for _ in 0..half_ticks {
                self.visual.step_tick(&self.backend, dt)?;
                self.hippocampus.step_tick(&self.backend, dt)?;
                self.pfc.step_tick(&self.backend, dt)?;
                self.basal_ganglia.step_tick(&self.backend, dt)?;
                self.motor.step_tick(&self.backend, dt)?;
            }
            Ok(())
        })();
        let flush_a_res = self.backend.flush_frame();
        phase_a_res?;
        flush_a_res?;

        // Mid-frame thalamic action relay -> Motor Cortex executes THIS frame's selected action!
        let mid_bg = self.basal_ganglia.readout_decision(&self.backend)?;
        let active_motor_action = mid_bg.selected_action;
        if rem_ticks > 0 {
            self.motor.update_frame_inputs(
                &self.backend,
                &mid_bg,
                &eff_vis,
                &self.last_hipp,
                meta.forward_vel,
                meta.turn_vel_deg,
                self.stall_counter,
                false,
            )?;
            self.backend.begin_frame()?;
            let phase_b_res = (|| -> Result<()> {
                for _ in 0..rem_ticks {
                    self.visual.step_tick(&self.backend, dt)?;
                    self.hippocampus.step_tick(&self.backend, dt)?;
                    self.pfc.step_tick(&self.backend, dt)?;
                    self.basal_ganglia.step_tick(&self.backend, dt)?;
                    self.motor.step_tick(&self.backend, dt)?;
                }
                Ok(())
            })();
            let flush_b_res = self.backend.flush_frame();
            phase_b_res?;
            flush_b_res?;
        }

        // 4. Coarse 35 Hz telemetry & cortical readouts (single sync point per DOOM frame)
        let mut frame_spikes = 0u64;
        frame_spikes += self.visual.take_frame_spikes(&self.backend)?;
        frame_spikes += self.hippocampus.take_frame_telemetry(&self.backend)?;
        frame_spikes += self.pfc.take_frame_spikes(&self.backend)?;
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
        self.last_bg = self.basal_ganglia.readout_decision(&self.backend)?;
        let cmd = self
            .motor
            .readout_cmd(&self.backend, active_motor_action)?;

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
            vis_features: self.last_vis.semantic_array(),
            motor_cmd: [
                cmd.move_forward,
                cmd.strafe,
                cmd.turn_delta_deg,
                if cmd.attack { 1.0 } else { 0.0 },
                if cmd.use_action { 1.0 } else { 0.0 },
            ],
            vram_info: self.backend.mem_info(),
            estimated_vram_bytes: self.budget.estimated_total_vram_bytes,
        };

        Ok(cmd)
    }

    /// Decode the live 4-channel 2-D Hippocampal SSP cognitive map directly from spikes.
    pub fn query_hippocampal_map(&mut self, grid_res: usize) -> Result<HippocampalMapSnapshot> {
        self.hippocampus.query_map_snapshot(&self.backend, grid_res)
    }

    /// Save mutable brain state to NVMe via `memmap2` (<5s at 1.07B neurons on Gen4 NVMe).
    pub fn save_checkpoint(&self, path: &Path) -> Result<u64> {
        let (hipp_ssp_states, place_state) = self.hippocampus.dump_state(&self.backend)?;
        let (cereb_state, motor_state) = self.motor.dump_state(&self.backend)?;
        let mut synapse_memories = std::collections::HashMap::new();
        for (k, v) in self.hippocampus.dump_synapse_memories(&self.backend)? {
            synapse_memories.insert(k, v);
        }
        for (k, v) in self.pfc.dump_synapse_memories(&self.backend)? {
            synapse_memories.insert(k, v);
        }
        for (k, v) in self.basal_ganglia.dump_synapse_memories(&self.backend)? {
            synapse_memories.insert(k, v);
        }
        for (k, v) in self.motor.dump_synapse_memories(&self.backend)? {
            synapse_memories.insert(k, v);
        }
        synapse_memories.insert("vc.prev_rgb".into(), self.visual.dump_prev_rgb());
        synapse_memories.insert("brain.last_vis".into(), self.last_vis.as_array().to_vec());
        synapse_memories.insert("brain.last_hipp".into(), self.last_hipp.as_array().to_vec());
        synapse_memories.insert("brain.last_pfc".into(), self.last_pfc.as_array().to_vec());

        let mut bg_meta = Vec::with_capacity(NUM_ACTIONS * 2 + 12);
        bg_meta.extend_from_slice(&self.last_bg.action_utilities);
        bg_meta.extend_from_slice(&self.last_bg.thalamus_gates);
        bg_meta.push(self.last_bg.selected_action as f32);
        bg_meta.push(self.prev_health);
        bg_meta.push(self.stall_counter);
        bg_meta.push(self.turn_bias_sign);
        bg_meta.push(self.prev_armor);
        bg_meta.push(self.prev_ammo);
        bg_meta.push(self.prev_kills as f32);
        bg_meta.push(self.prev_items as f32);
        bg_meta.push(self.prev_wall_center);
        bg_meta.push(if self.locked_door_remembered { 1.0 } else { 0.0 });
        bg_meta.push(if self.key_acquired_for_lock { 1.0 } else { 0.0 });
        bg_meta.push(self.locked_door_cooldown as f32);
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
            place_state,
            pfc_states: self.pfc.dump_state(&self.backend)?,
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
        self.hippocampus
            .load_state(&self.backend, &snap.hipp_ssp_states, &snap.place_state)?;
        self.hippocampus
            .load_synapse_memories(&self.backend, &snap.synapse_memories)?;
        self.pfc.load_state(&self.backend, &snap.pfc_states)?;
        self.pfc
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
            if let Some(vis) = VisualFeatures::from_array(v) {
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
        if let Some(v) = snap.synapse_memories.get("brain.last_bg_health") {
            if v.len() >= NUM_ACTIONS * 2 + 2 {
                self.last_bg.action_utilities.copy_from_slice(&v[0..NUM_ACTIONS]);
                self.last_bg
                    .thalamus_gates
                    .copy_from_slice(&v[NUM_ACTIONS..NUM_ACTIONS * 2]);
                self.last_bg.selected_action = v[NUM_ACTIONS * 2] as usize;
                self.prev_health = v[NUM_ACTIONS * 2 + 1];
                if v.len() >= NUM_ACTIONS * 2 + 4 {
                    self.stall_counter = v[NUM_ACTIONS * 2 + 2];
                    self.turn_bias_sign = v[NUM_ACTIONS * 2 + 3];
                }
                if v.len() >= NUM_ACTIONS * 2 + 12 {
                    self.prev_armor = v[NUM_ACTIONS * 2 + 4];
                    self.prev_ammo = v[NUM_ACTIONS * 2 + 5];
                    self.prev_kills = v[NUM_ACTIONS * 2 + 6].max(0.0) as u32;
                    self.prev_items = v[NUM_ACTIONS * 2 + 7].max(0.0) as u32;
                    self.prev_wall_center = v[NUM_ACTIONS * 2 + 8];
                    self.locked_door_remembered = v[NUM_ACTIONS * 2 + 9] > 0.5;
                    self.key_acquired_for_lock = v[NUM_ACTIONS * 2 + 10] > 0.5;
                    self.locked_door_cooldown = v[NUM_ACTIONS * 2 + 11].max(0.0) as u32;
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

    /// Profile per-region wall time (ms per 1 ms brain tick) averaged over `ticks` steps.
    /// Returns `[(region_name, ms_per_tick)]`.
    pub fn profile_regions(&mut self, ticks: u32) -> Result<[(&'static str, f64); 5]> {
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
        let t_bg = measure(&mut |s| s.basal_ganglia.step_tick(&s.backend, dt))?;
        let t_mot = measure(&mut |s| s.motor.step_tick(&s.backend, dt))?;

        // Drain accumulated counters so telemetry stays clean
        let _ = self.visual.take_frame_spikes(&self.backend)?;
        let _ = self.hippocampus.take_frame_telemetry(&self.backend)?;
        let _ = self.pfc.take_frame_spikes(&self.backend)?;
        let _ = self.basal_ganglia.take_frame_telemetry(&self.backend)?;
        let _ = self.motor.take_frame_telemetry(&self.backend)?;

        Ok([
            ("Visual Cortex (Conv2D+LIF)", t_vis),
            ("Hippocampus (SSP+Place)", t_hipp),
            ("Prefrontal Cortex (WM)", t_pfc),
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
        // Synthetic frame with bright green medkit in center!
        let mut rgb = vec![30u8; w * h * 3];
        for y in 12..28 {
            for x in 24..40 {
                let off = (y * w + x) * 3;
                rgb[off] = 40;
                rgb[off + 1] = 240;
                rgb[off + 2] = 50;
            }
        }

        // Run 8 DOOM frames while standing at (150, -100) facing east (0 deg)
        let meta = FrameMeta {
            x: 150.0,
            y: -100.0,
            angle_deg: 0.0,
            health: 45.0,
            ammo: 20.0,
            kills: 0,
            reward_delta: 0.5,
            forward_vel: 5.0,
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

        // Query 2D Hippocampal SSP map and verify it decodes finite non-zero map structure
        let map = brain.query_hippocampal_map(17).unwrap();
        assert_eq!(map.items.len(), 17 * 17);
        let max_item = map.items.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let max_vis = map.visited.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(max_item > 0.01 && max_vis > 0.01, "max_item={max_item}, max_vis={max_vis}");

        // Save and reload checkpoint into a fresh brain instance and verify identical next step!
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
            turn_vel_deg: 0.0,
            armor: 0.0,
            items: 0,
        };

        // Prime eligibility traces over 10 frames with zero reward
        for i in 0..10 {
            meta.x = (i as f32) * 12.0;
            brain.step_frame(12, &rgb, w, h, meta).unwrap();
        }
        let v_before = brain.telemetry().critic_value;

        // Deliver delayed positive rewards -> VTA Dopamine TD > 0 should raise spiking Critic V(s)!
        meta.reward_delta = 1.0;
        for i in 10..45 {
            meta.x = (i as f32) * 12.0;
            brain.step_frame(16, &rgb, w, h, meta).unwrap();
        }
        let v_after = brain.telemetry().critic_value;
        assert!(
            v_after > v_before + 0.02,
            "Spiking Striatal TD(lambda) Critic failed to learn: before={v_before}, after={v_after}"
        );
    }
}
