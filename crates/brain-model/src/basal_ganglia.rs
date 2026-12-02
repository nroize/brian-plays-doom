//! Spiking Basal Ganglia & Thalamus Action Selection + Live Reward-Modulated PES RL.
//!
//! Implements the exact Gurney-Prescott-Redgrave (2001) / Stewart-Choo-Eliasmith (2010)
//! spiking Basal Ganglia circuit (`StrD1`, `StrD2`, `STN`, `GPi`, `GPe` with 2 ms AMPA
//! and 8 ms GABA synapses) + mutually-inhibitory Thalamus WTA gate (`nengo/networks/actionselection.py`).

use crate::config::{ScaleConfig, NUM_ACTIONS};
use crate::hippocampus::HippocampusCues;
use crate::pfc::PfcGoalState;
use crate::visual_cortex::VisualFeatures;
use nef_core::{ComputeBackend, Result, SlabMutableState};

// Exact Gurney, Prescott & Redgrave (2001) / Nengo BasalGanglia synaptic time constants
const TAU_AMPA: f32 = 0.002;
const TAU_GABA: f32 = 0.008;
const TAU_THAL: f32 = 0.005;

#[derive(Clone, Copy, Debug)]
pub struct BgDecision {
    pub action_utilities: [f32; NUM_ACTIONS],
    pub thalamus_gates: [f32; NUM_ACTIONS],
    pub selected_action: usize,
    pub pes_delta: f32,
}

pub struct BasalGangliaThalamus<B: ComputeBackend> {
    // 0: action_utility_pes, 1: strD1, 2: strD2, 3: stn, 4: gpi, 5: gpe, 6: thalamus
    pub slabs: Vec<B::SlabHandle>,
    pes_lr: f32,

    // Device buffers (all tiny: length NUM_ACTIONS = 8)
    raw_util_in: B::VecBuf,
    util_dec: B::VecBuf,
    util_filt: B::VecBuf,
    pes_error: B::VecBuf,

    str_d1_in: B::VecBuf,
    str_d1_dec: B::VecBuf,
    str_d1_gaba: B::VecBuf,

    str_d2_in: B::VecBuf,
    str_d2_dec: B::VecBuf,
    str_d2_gaba: B::VecBuf,

    stn_in: B::VecBuf,
    stn_dec: B::VecBuf,
    stn_ampa: B::VecBuf,

    gpi_in: B::VecBuf,
    gpi_dec: B::VecBuf,

    gpe_in: B::VecBuf,
    gpe_dec: B::VecBuf,
    gpe_gaba: B::VecBuf,

    thal_in: B::VecBuf,
    thal_dec: B::VecBuf,
    thal_filt: B::VecBuf,

    last_selected: usize,
    last_utilities: [f32; NUM_ACTIONS],
    last_thal: [f32; NUM_ACTIONS],
    reward_baseline: f32,
    scan_phase: u32,
    pub last_pes_delta: f32,
}

impl<B: ComputeBackend> BasalGangliaThalamus<B> {
    pub fn new(backend: &B, cfg: &ScaleConfig) -> Result<Self> {
        let specs = cfg.basal_ganglia_specs();
        let pes_lr = match specs[0].plastic {
            nef_core::PlasticMode::Pes { learning_rate, .. } => learning_rate,
            _ => 8e-4,
        };
        let mut slabs = Vec::with_capacity(specs.len());
        for spec in &specs {
            slabs.push(backend.create_slab(spec)?);
        }

        let a = || backend.alloc_vec(NUM_ACTIONS);
        Ok(Self {
            slabs,
            pes_lr,
            raw_util_in: a()?,
            util_dec: a()?,
            util_filt: a()?,
            pes_error: a()?,
            str_d1_in: a()?,
            str_d1_dec: a()?,
            str_d1_gaba: a()?,
            str_d2_in: a()?,
            str_d2_dec: a()?,
            str_d2_gaba: a()?,
            stn_in: a()?,
            stn_dec: a()?,
            stn_ampa: a()?,
            gpi_in: a()?,
            gpi_dec: a()?,
            gpe_in: a()?,
            gpe_dec: a()?,
            gpe_gaba: a()?,
            thal_in: a()?,
            thal_dec: a()?,
            thal_filt: a()?,
            last_selected: 0,
            last_utilities: [0.0; NUM_ACTIONS],
            last_thal: [0.0; NUM_ACTIONS],
            reward_baseline: 0.0,
            scan_phase: 0,
            last_pes_delta: 0.0,
        })
    }

    /// Reset transient synaptic buffers between episodes while preserving learned PES decoders.
    pub fn reset_episode_synapses(&mut self, backend: &B) -> Result<()> {
        backend.zero_vec(&mut self.util_filt)?;
        backend.zero_vec(&mut self.str_d1_gaba)?;
        backend.zero_vec(&mut self.str_d2_gaba)?;
        backend.zero_vec(&mut self.stn_ampa)?;
        backend.zero_vec(&mut self.gpe_gaba)?;
        backend.zero_vec(&mut self.thal_filt)?;
        self.reward_baseline = 0.0;
        self.scan_phase = 0;
        self.last_selected = 0;
        Ok(())
    }

    /// Compute action utility inputs from PFC + Hippocampus + Vision and compute
    /// homeostatic advantage-centered PES error for the plastic `bg_action_utility_pes` slab.
    #[allow(clippy::too_many_arguments)]
    pub fn update_frame_inputs(
        &mut self,
        backend: &B,
        vis: &VisualFeatures,
        hipp: &HippocampusCues,
        pfc: &PfcGoalState,
        reward_delta: f32,
        health_norm: f32,
        ammo_norm: f32,
        turn_bias_sign: f32,
        stall_level: f32,
    ) -> Result<()> {
        let wall_blocked = vis.wall_center;
        let open_left = (1.0 - vis.wall_left).max(0.0);
        let open_right = (1.0 - vis.wall_right).max(0.0);
        let enemy_any = vis.enemy_center.max(vis.enemy_left).max(vis.enemy_right);
        let med_any = vis.medkit_center.max(vis.medkit_left).max(vis.medkit_right);
        let has_ammo = if ammo_norm > 0.02 { 1.0_f32 } else { 0.0_f32 };

        // Doorways & hallways sit around wall_center = 0.35..0.54; true close walls are >= 0.56
        let wall_turn_drive = ((wall_blocked - 0.54).max(0.0) / 0.46).min(1.0).max(stall_level);
        // Require stronger medkit/vest confidence so textured walls don't falsely trigger SEEK_MEDKIT
        let med_thresh = if health_norm < 0.70 { 0.36 } else { 0.54 };
        let med_eff = ((med_any - med_thresh).max(0.0) / (1.0 - med_thresh)).min(1.0);
        // Calibrated enemy sensitivity: real ViZDoom enemy detections ramp strongly over [0.10, 0.45]
        let enemy_c_eff = ((vis.enemy_center - 0.10).max(0.0) / 0.35).min(1.0);
        let enemy_l_eff = ((vis.enemy_left - 0.10).max(0.0) / 0.35).min(1.0);
        let enemy_r_eff = ((vis.enemy_right - 0.10).max(0.0) / 0.35).min(1.0);
        let enemy_eff = enemy_c_eff.max(enemy_l_eff).max(enemy_r_eff);

        self.scan_phase = self.scan_phase.wrapping_add(1);
        // In wide-open armed arenas with no visible enemy, periodically sweep view to acquire targets 360°
        let open_arena_scan = has_ammo > 0.5
            && enemy_eff < 0.08
            && wall_blocked < 0.28
            && (self.scan_phase % 32) < 14;
        let scan_boost = if open_arena_scan { 0.62 } else { 0.0 };

        let mut u = [0.20_f32; NUM_ACTIONS];

        let combat_suppress = (1.0 - 0.82 * enemy_eff * has_ammo).max(0.12);
        let wall_suppress = (1.0 - 0.88 * wall_turn_drive).max(0.10);
        let item_suppress = (1.0 - 0.65 * med_eff).max(0.20);
        let scan_suppress = if open_arena_scan { 0.45 } else { 1.0 };

        // 0: EXPLORE_FWD (cruises cleanly through doorways & corridors; yields to walls, enemies, scans, and vests)
        let fwd_base = 0.66 + 0.18 * (1.0 - wall_blocked) + 0.12 * pfc.explore.max(0.0) + 0.10 * hipp.novelty;
        u[0] = fwd_base * wall_suppress * combat_suppress * item_suppress * scan_suppress;

        // Hysteresis + Basal Ganglia turn-commitment momentum prevents left/right ping-pong in dead-end corners!
        let commit_l = if self.last_selected == 1 && wall_turn_drive > 0.10 {
            0.34
        } else if turn_bias_sign > 0.0 {
            0.16 * wall_turn_drive
        } else {
            0.0
        };
        let commit_r = if self.last_selected == 2 && wall_turn_drive > 0.10 {
            0.34
        } else if turn_bias_sign <= 0.0 {
            0.16 * wall_turn_drive
        } else {
            0.0
        };

        // Peripheral enemy aiming drive (turns decisively toward side enemies before firing)
        let aim_left = (enemy_l_eff - 0.70 * enemy_c_eff).max(0.0);
        let aim_right = (enemy_r_eff - 0.70 * enemy_c_eff).max(0.0);

        // 1: TURN_LEFT
        u[1] = 0.22
            + 0.86 * wall_turn_drive * (0.35 + 0.65 * open_left)
            + commit_l
            + (if turn_bias_sign > 0.0 { scan_boost } else { 0.0 })
            + 0.24 * hipp.explore_turn_hint.max(0.0)
            + 1.05 * aim_left * has_ammo
            + 0.38 * (vis.medkit_left - vis.medkit_right).max(0.0) * med_eff;

        // 2: TURN_RIGHT
        u[2] = 0.22
            + 0.86 * wall_turn_drive * (0.35 + 0.65 * open_right)
            + commit_r
            + (if turn_bias_sign <= 0.0 { scan_boost } else { 0.0 })
            + 0.24 * (-hipp.explore_turn_hint).max(0.0)
            + 1.05 * aim_right * has_ammo
            + 0.38 * (vis.medkit_right - vis.medkit_left).max(0.0) * med_eff;

        // 3: STRAFE_LEFT
        u[3] = 0.18 + 0.24 * enemy_eff * open_left * (1.0 - enemy_c_eff) + 0.15 * vis.motion_right;
        // 4: STRAFE_RIGHT
        u[4] = 0.18 + 0.24 * enemy_eff * open_right * (1.0 - enemy_c_eff) + 0.15 * vis.motion_left;

        // 5: ENGAGE_FIRE (wins decisively whenever an enemy is in center view and ammo > 0!)
        let fire_drive = enemy_c_eff.max(0.55 * enemy_eff);
        u[5] = 0.20 + (1.16 * fire_drive + 0.22 * pfc.engage.max(0.0)) * has_ammo;

        // 6: SEEK_MEDKIT (pursues green armor vests & medkits decisively once clearly sighted!)
        let med_urgency = 1.0 + 0.45 * (1.0 - health_norm);
        u[6] = 0.18
            + (1.05 * med_eff + 0.28 * hipp.medkit_memory_strength + 0.20 * pfc.seek_medkit.max(0.0))
                * med_urgency;

        // 7: RETREAT_DODGE
        u[7] = 0.16
            + 0.45 * pfc.retreat.max(0.0)
            + 0.25 * (-hipp.place_safety).max(0.0)
            + 0.45 * (1.0 - health_norm) * enemy_any * (1.0 - 0.5 * has_ammo);

        for val in &mut u {
            *val = val.clamp(0.15, 1.38);
        }
        backend.upload_vec(&mut self.raw_util_in, &u)?;

        // Homeostatic advantage-centered PES error (prevents runaway single-action saturation!):
        // - Selected action target = raw_u + 0.32 * advantage (bounded in [0.15, 1.38])
        // - Unselected actions gently regularize back toward raw_u (synaptic homeostasis)
        let r_clipped = reward_delta.clamp(-1.0, 1.0);
        let adv = (r_clipped - self.reward_baseline - 0.35 * stall_level).clamp(-0.8, 0.8);
        self.reward_baseline = 0.96 * self.reward_baseline + 0.04 * r_clipped;

        let mut cur_u = [0.0_f32; NUM_ACTIONS];
        backend.download_vec(&self.util_filt, &mut cur_u)?;
        let mut err = [0.0_f32; NUM_ACTIONS];
        for i in 0..NUM_ACTIONS {
            if i == self.last_selected {
                let target_i = (u[i] + 0.32 * adv).clamp(0.15, 1.38);
                err[i] = (cur_u[i] - target_i).clamp(-0.6, 0.6);
            } else {
                err[i] = (0.20 * (cur_u[i] - u[i])).clamp(-0.3, 0.3);
            }
        }
        backend.upload_vec(&mut self.pes_error, &err)?;
        Ok(())
    }

    /// Execute one `dt = 1 ms` spiking step through PES utility -> BG nuclei -> Thalamus WTA.
    /// Completely device-resident with ZERO host-device synchronization!
    pub fn step_tick(&mut self, backend: &B, dt: f32) -> Result<()> {
        // 0: Plastic action-utility slab + online reward PES
        backend.encode_lif_and_decode(
            &mut self.slabs[0],
            &self.raw_util_in,
            &mut self.util_dec,
            dt,
        )?;
        backend.lowpass_step(&mut self.util_filt, &self.util_dec, 0.01, dt)?;
        backend.pes_update_inplace(&mut self.slabs[0], &self.pes_error, self.pes_lr, dt)?;

        // Device-side Gurney-Prescott-Redgrave matrix routing (zero host sync!)
        backend.bg_prepare_nuclei_inputs(
            &self.util_filt,
            &self.str_d1_gaba,
            &self.str_d2_gaba,
            &self.stn_ampa,
            &self.gpe_gaba,
            &mut self.str_d1_in,
            &mut self.str_d2_in,
            &mut self.stn_in,
            &mut self.gpi_in,
            &mut self.gpe_in,
        )?;

        // Step the 5 Basal Ganglia nuclei
        backend.encode_lif_and_decode(&mut self.slabs[1], &self.str_d1_in, &mut self.str_d1_dec, dt)?;
        backend.lowpass_step(&mut self.str_d1_gaba, &self.str_d1_dec, TAU_GABA, dt)?;

        backend.encode_lif_and_decode(&mut self.slabs[2], &self.str_d2_in, &mut self.str_d2_dec, dt)?;
        backend.lowpass_step(&mut self.str_d2_gaba, &self.str_d2_dec, TAU_GABA, dt)?;

        backend.encode_lif_and_decode(&mut self.slabs[3], &self.stn_in, &mut self.stn_dec, dt)?;
        backend.lowpass_step(&mut self.stn_ampa, &self.stn_dec, TAU_AMPA, dt)?;

        backend.encode_lif_and_decode(&mut self.slabs[4], &self.gpi_in, &mut self.gpi_dec, dt)?;

        backend.encode_lif_and_decode(&mut self.slabs[5], &self.gpe_in, &mut self.gpe_dec, dt)?;
        backend.lowpass_step(&mut self.gpe_gaba, &self.gpe_dec, TAU_GABA, dt)?;

        // Device-side Thalamus mutually-inhibitory WTA input routing
        backend.bg_prepare_thalamus_input(&self.gpi_dec, &self.thal_filt, &mut self.thal_in)?;

        backend.encode_lif_and_decode(&mut self.slabs[6], &self.thal_in, &mut self.thal_dec, dt)?;
        backend.lowpass_step(&mut self.thal_filt, &self.thal_dec, TAU_THAL, dt)?;

        Ok(())
    }

    /// Collect and reset spikes and PES telemetry across all 7 BG/Thalamus slabs once per DOOM frame.
    pub fn take_frame_telemetry(&mut self, backend: &B) -> Result<u64> {
        let mut spikes = 0u64;
        for slab in &mut self.slabs {
            spikes += backend.take_slab_spikes(slab)?;
        }
        self.last_pes_delta = backend.take_slab_pes_delta(&mut self.slabs[0])?;
        Ok(spikes)
    }

    /// Read out the selected winning action and utilities once per DOOM frame.
    pub fn readout_decision(&mut self, backend: &B) -> Result<BgDecision> {
        backend.download_vec(&self.thal_filt, &mut self.last_thal)?;
        backend.download_vec(&self.util_filt, &mut self.last_utilities)?;

        // Combine Thalamus WTA output with smoothed utility tie-breaker
        let mut best_idx = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for i in 0..NUM_ACTIONS {
            let score = self.last_thal[i] + 0.15 * self.last_utilities[i];
            if score > best_score {
                best_score = score;
                best_idx = i;
            }
        }
        self.last_selected = best_idx;

        Ok(BgDecision {
            action_utilities: self.last_utilities,
            thalamus_gates: self.last_thal,
            selected_action: best_idx,
            pes_delta: self.last_pes_delta,
        })
    }

    pub fn dump_state(&self, backend: &B) -> Result<Vec<SlabMutableState>> {
        self.slabs
            .iter()
            .map(|s| backend.dump_slab_state(s))
            .collect()
    }

    pub fn load_state(&mut self, backend: &B, states: &[SlabMutableState]) -> Result<()> {
        for (slab, st) in self.slabs.iter_mut().zip(states.iter()) {
            backend.load_slab_state(slab, st)?;
        }
        Ok(())
    }

    pub fn dump_synapse_memories(&self, backend: &B) -> Result<Vec<(String, Vec<f32>)>> {
        let mut out = Vec::with_capacity(6);
        for (name, buf) in [
            ("bg.syn.util", &self.util_filt),
            ("bg.syn.d1", &self.str_d1_gaba),
            ("bg.syn.d2", &self.str_d2_gaba),
            ("bg.syn.stn", &self.stn_ampa),
            ("bg.syn.gpe", &self.gpe_gaba),
            ("bg.syn.thal", &self.thal_filt),
        ] {
            let mut v = vec![0.0_f32; backend.vec_len(buf)];
            backend.download_vec(buf, &mut v)?;
            out.push((name.to_string(), v));
        }
        out.push((
            "bg.reward_baseline".to_string(),
            vec![self.reward_baseline, self.scan_phase as f32],
        ));
        Ok(out)
    }

    pub fn load_synapse_memories(
        &mut self,
        backend: &B,
        mems: &std::collections::HashMap<String, Vec<f32>>,
    ) -> Result<()> {
        if let Some(v) = mems.get("bg.reward_baseline") {
            if let Some(&b) = v.first() {
                self.reward_baseline = b;
            }
            if let Some(&p) = v.get(1) {
                self.scan_phase = p.max(0.0) as u32;
            }
        }
        if let Some(v) = mems.get("bg.syn.util") {
            backend.upload_vec(&mut self.util_filt, v)?;
        }
        if let Some(v) = mems.get("bg.syn.d1") {
            backend.upload_vec(&mut self.str_d1_gaba, v)?;
        }
        if let Some(v) = mems.get("bg.syn.d2") {
            backend.upload_vec(&mut self.str_d2_gaba, v)?;
        }
        if let Some(v) = mems.get("bg.syn.stn") {
            backend.upload_vec(&mut self.stn_ampa, v)?;
        }
        if let Some(v) = mems.get("bg.syn.gpe") {
            backend.upload_vec(&mut self.gpe_gaba, v)?;
        }
        if let Some(v) = mems.get("bg.syn.thal") {
            backend.upload_vec(&mut self.thal_filt, v)?;
        }
        Ok(())
    }
}
