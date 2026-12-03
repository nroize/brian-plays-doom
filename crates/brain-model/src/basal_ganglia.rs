//! Spiking Basal Ganglia, Thalamus & Biologically Pure 3-Factor TD(lambda) Actor-Critic.
//!
//! Combines:
//! 1. **Spiking Striatal TD(lambda) Value Critic** (`bg_value_critic`, `ens_dim = 2`, `pre_tau = 1.8 s`
//!    eligibility trace) estimating `V(s_t)` from 8 conjunctive cortical state pairs and computing
//!    live VTA Dopamine TD prediction error `delta_t = r_bio + gamma * V(s_t) - V(s_{t-1})`.
//! 2. **Spiking Cortico-Striatal 3-Factor TD(lambda) Actor** (`bg_action_actor_td`, `ens_dim = 2`,
//!    `pre_tau = 1.5 s` eligibility trace + per-action striatal eligibility trace `action_trace[a]`)
//!    learning state-dependent action values `Q_TD(s_t, a)` online with zero backpropagation!
//! 3. **Exact Gurney-Prescott-Redgrave (2001) / Stewart-Choo-Eliasmith (2010)** spiking Basal Ganglia
//!    circuit (`StrD1`, `StrD2`, `STN`, `GPi`, `GPe` with 2 ms AMPA and 8 ms GABA synapses) +
//!    mutually-inhibitory Thalamus WTA gate over 10 macro-actions.

use crate::config::{
    ScaleConfig, ACTOR_PAIRS_PER_ACTION, NUM_ACTIONS, NUM_ACTOR_TD_DIMS, NUM_CRITIC_PAIRS,
};
use crate::hippocampus::HippocampusCues;
use crate::pfc::PfcGoalState;
use crate::visual_cortex::VisualFeatures;
use nef_core::{ComputeBackend, Result, SlabMutableState};

// Exact Gurney, Prescott & Redgrave (2001) / Nengo BasalGanglia synaptic time constants
const TAU_AMPA: f32 = 0.002;
const TAU_GABA: f32 = 0.008;
const TAU_THAL: f32 = 0.005;
const TD_GAMMA: f32 = 0.985;

#[derive(Clone, Copy, Debug)]
pub struct BgDecision {
    pub action_utilities: [f32; NUM_ACTIONS],
    pub thalamus_gates: [f32; NUM_ACTIONS],
    pub selected_action: usize,
    pub pes_delta: f32,
    pub vta_dopamine_td: f32,
    pub critic_value: f32,
}

pub struct BasalGangliaThalamus<B: ComputeBackend> {
    // 0: action_utility_pes
    // 1: strD1, 2: strD2, 3: stn, 4: gpi, 5: gpe, 6: thalamus
    // 7: bg_value_critic (2-D Striatal TD(lambda) Value Critic)
    // 8: bg_action_actor_td (2-D Cortico-Striatal TD(lambda) State-Action Actor)
    pub slabs: Vec<B::SlabHandle>,
    pes_lr: f32,
    critic_lr: f32,
    actor_lr: f32,

    // Device buffers (length NUM_ACTIONS = 10)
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

    // 3-Factor Spiking Striatal TD(lambda) Critic buffers (`in = 16`, `out/err = 8`)
    critic_in: B::VecBuf,
    critic_dec: B::VecBuf,
    critic_filt: B::VecBuf,
    critic_err: B::VecBuf,

    // 3-Factor Spiking Cortico-Striatal TD(lambda) Actor buffers (`in = 80`, `out/err = 40`)
    actor_in: B::VecBuf,
    actor_dec: B::VecBuf,
    actor_filt: B::VecBuf,
    actor_err: B::VecBuf,

    // Live TD(lambda) state
    last_selected: usize,
    last_utilities: [f32; NUM_ACTIONS],
    last_thal: [f32; NUM_ACTIONS],
    action_trace: [f32; NUM_ACTIONS],
    prev_value: f32,
    last_value: f32,
    last_td_error: f32,
    reward_baseline: f32,
    scan_phase: u32,
    pub last_pes_delta: f32,
}

impl<B: ComputeBackend> BasalGangliaThalamus<B> {
    pub fn new(backend: &B, cfg: &ScaleConfig) -> Result<Self> {
        let specs = cfg.basal_ganglia_specs();
        let pes_lr = match specs[0].plastic {
            nef_core::PlasticMode::Pes { learning_rate, .. } => learning_rate,
            _ => 2.5e-4,
        };
        let critic_lr = match specs[7].plastic {
            nef_core::PlasticMode::Pes { learning_rate, .. } => learning_rate,
            _ => 4.0e-5,
        };
        let actor_lr = match specs[8].plastic {
            nef_core::PlasticMode::Pes { learning_rate, .. } => learning_rate,
            _ => 3.0e-5,
        };
        let mut slabs = Vec::with_capacity(specs.len());
        for spec in &specs {
            slabs.push(backend.create_slab(spec)?);
        }

        let a = || backend.alloc_vec(NUM_ACTIONS);
        Ok(Self {
            slabs,
            pes_lr,
            critic_lr,
            actor_lr,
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
            critic_in: backend.alloc_vec(NUM_CRITIC_PAIRS * 2)?,
            critic_dec: backend.alloc_vec(NUM_CRITIC_PAIRS)?,
            critic_filt: backend.alloc_vec(NUM_CRITIC_PAIRS)?,
            critic_err: backend.alloc_vec(NUM_CRITIC_PAIRS)?,
            actor_in: backend.alloc_vec(NUM_ACTOR_TD_DIMS * 2)?,
            actor_dec: backend.alloc_vec(NUM_ACTOR_TD_DIMS)?,
            actor_filt: backend.alloc_vec(NUM_ACTOR_TD_DIMS)?,
            actor_err: backend.alloc_vec(NUM_ACTOR_TD_DIMS)?,
            last_selected: 0,
            last_utilities: [0.0; NUM_ACTIONS],
            last_thal: [0.0; NUM_ACTIONS],
            action_trace: [0.0; NUM_ACTIONS],
            prev_value: 0.0,
            last_value: 0.0,
            last_td_error: 0.0,
            reward_baseline: 0.0,
            scan_phase: 0,
            last_pes_delta: 0.0,
        })
    }

    /// Reset transient synaptic & eligibility buffers between episodes while preserving
    /// all online-learned Critic, Actor, and Utility PES decoders!
    pub fn reset_episode_synapses(&mut self, backend: &B) -> Result<()> {
        backend.zero_vec(&mut self.util_filt)?;
        backend.zero_vec(&mut self.str_d1_gaba)?;
        backend.zero_vec(&mut self.str_d2_gaba)?;
        backend.zero_vec(&mut self.stn_ampa)?;
        backend.zero_vec(&mut self.gpe_gaba)?;
        backend.zero_vec(&mut self.thal_filt)?;
        backend.zero_vec(&mut self.critic_filt)?;
        backend.zero_vec(&mut self.actor_filt)?;
        self.action_trace = [0.0; NUM_ACTIONS];
        self.prev_value = 0.0;
        self.last_value = 0.0;
        self.last_td_error = 0.0;
        self.reward_baseline = 0.0;
        self.scan_phase = 0;
        self.last_selected = 0;
        Ok(())
    }

    /// Compute Striatal TD(lambda) Value Critic & 3-Factor Actor updates plus 10-action cortical
    /// utilities driven by Vision + Hippocampus + PFC + learned spiking `Q_TD(s, a)`.
    #[allow(clippy::too_many_arguments)]
    pub fn update_frame_inputs(
        &mut self,
        backend: &B,
        vis: &VisualFeatures,
        hipp: &HippocampusCues,
        pfc: &PfcGoalState,
        bio_reward: f32,
        damage_signal: f32,
        health_norm: f32,
        ammo_norm: f32,
        turn_bias_sign: f32,
        stall_level: f32,
        locked_door_suppress: f32,
        has_landmark_memory: bool,
    ) -> Result<()> {
        let wall_blocked = vis.wall_center();
        let open_left = (1.0 - vis.wall_left()).max(0.0);
        let open_right = (1.0 - vis.wall_right()).max(0.0);
        let enemy_any = vis.enemy_any();
        let med_any = vis.medkit_any();
        let ammo_key_any = vis.ammo_key_any();
        let door_any = vis.door_any();
        let exit_any = vis.exit_any();
        let has_ammo = if ammo_norm > 0.02 { 1.0_f32 } else { 0.0_f32 };

        // -------------------------------------------------------------------
        // 1. Spiking Striatal TD(lambda) Value Critic V(s_t) & VTA Dopamine delta_t
        // -------------------------------------------------------------------
        let mut critic_cur = [0.0_f32; NUM_CRITIC_PAIRS];
        backend.download_vec(&self.critic_filt, &mut critic_cur)?;
        let v_now = (critic_cur.iter().sum::<f32>() / (NUM_CRITIC_PAIRS as f32)).clamp(-2.0, 2.0);
        let td_error = (bio_reward + TD_GAMMA * v_now - self.prev_value).clamp(-1.5, 1.5);
        self.last_value = v_now;
        self.last_td_error = td_error;
        self.prev_value = v_now;

        // 8 conjunctive 2-D cortical state pairs for Striatal Value Critic (bounded in [-1, 1])
        let c_in: [f32; NUM_CRITIC_PAIRS * 2] = [
            enemy_any * 2.0 - 1.0,
            ammo_norm * 2.0 - 1.0,
            health_norm * 2.0 - 1.0,
            med_any * 2.0 - 1.0,
            wall_blocked * 2.0 - 1.0,
            stall_level * 2.0 - 1.0,
            door_any * 2.0 - 1.0,
            exit_any * 2.0 - 1.0,
            hipp.novelty * 2.0 - 1.0,
            hipp.place_reward.clamp(-1.0, 1.0),
            hipp.goal_memory_strength * 2.0 - 1.0,
            ammo_key_any * 2.0 - 1.0,
            (pfc.engage - pfc.retreat).clamp(-1.0, 1.0),
            (pfc.interact + pfc.unlock_door - pfc.explore).clamp(-1.0, 1.0),
            hipp.place_safety.clamp(-1.0, 1.0),
            damage_signal * 2.0 - 1.0,
        ];
        backend.upload_vec(&mut self.critic_in, &c_in)?;

        // PES sign convention: delta_d = -lr * err * pre_filtered => err = -td_error gives +td_error * e_i(t)!
        let mut c_err = [0.0_f32; NUM_CRITIC_PAIRS];
        for k in 0..NUM_CRITIC_PAIRS {
            c_err[k] = (-td_error + 0.08 * critic_cur[k]).clamp(-1.5, 1.5);
        }
        backend.upload_vec(&mut self.critic_err, &c_err)?;

        // -------------------------------------------------------------------
        // 2. Spiking Cortico-Striatal 3-Factor TD(lambda) State-Action Actor Q_TD(s, a)
        // -------------------------------------------------------------------
        for a in 0..NUM_ACTIONS {
            self.action_trace[a] *= 0.93;
        }
        if self.last_selected < NUM_ACTIONS {
            self.action_trace[self.last_selected] = (self.action_trace[self.last_selected] + 1.0).min(2.0);
        }

        let mut actor_cur = [0.0_f32; NUM_ACTOR_TD_DIMS];
        backend.download_vec(&self.actor_filt, &mut actor_cur)?;
        let mut q_td = [0.0_f32; NUM_ACTIONS];
        for (a, q_slot) in q_td.iter_mut().enumerate() {
            let base = a * ACTOR_PAIRS_PER_ACTION;
            let mean_q = (actor_cur[base]
                + actor_cur[base + 1]
                + actor_cur[base + 2]
                + actor_cur[base + 3])
                * 0.25;
            *q_slot = mean_q;
        }
        // Zero-mean advantage centering across actions prevents runaway single-action saturation!
        let q_mean = q_td.iter().sum::<f32>() / (NUM_ACTIONS as f32);
        for q_slot in &mut q_td {
            *q_slot = (*q_slot - q_mean).clamp(-0.22, 0.24);
        }

        let open_bias = (open_left - open_right).clamp(-1.0, 1.0);
        let goal_drive = (pfc.interact + pfc.unlock_door + hipp.goal_memory_strength).clamp(0.0, 1.0);
        let shared_pairs: [(f32, f32); ACTOR_PAIRS_PER_ACTION] = [
            (enemy_any * 2.0 - 1.0, ammo_norm * 2.0 - 1.0),
            (wall_blocked * 2.0 - 1.0, open_bias),
            (door_any.max(exit_any) * 2.0 - 1.0, med_any.max(ammo_key_any) * 2.0 - 1.0),
            (hipp.novelty * 2.0 - 1.0, goal_drive * 2.0 - 1.0),
        ];
        let mut a_in = [0.0_f32; NUM_ACTOR_TD_DIMS * 2];
        let mut a_err = [0.0_f32; NUM_ACTOR_TD_DIMS];
        for (a, &trace_a) in self.action_trace.iter().enumerate() {
            for (p, &(x0, x1)) in shared_pairs.iter().enumerate() {
                let d_idx = a * ACTOR_PAIRS_PER_ACTION + p;
                a_in[d_idx * 2] = x0;
                a_in[d_idx * 2 + 1] = x1;
                // 3-factor rule: pre-trace (1.5s) * action_trace[a] * VTA dopamine delta_t + homeostasis
                a_err[d_idx] = (-td_error * trace_a + 0.06 * actor_cur[d_idx]).clamp(-1.0, 1.0);
            }
        }
        backend.upload_vec(&mut self.actor_in, &a_in)?;
        backend.upload_vec(&mut self.actor_err, &a_err)?;

        // -------------------------------------------------------------------
        // 3. Innate SPAUN Cortical Utilities + Foveated Aiming + Learned Q_TD(s, a)
        // -------------------------------------------------------------------
        // 5-column foveated wall clearance: doorways sit around wall_center <= 0.52; real close walls >= 0.56
        let wall_turn_drive = ((wall_blocked - 0.55).max(0.0) / 0.45)
            .min(1.0)
            .max(stall_level);

        // Calibrated thresholds for DSWGT004 (background medkit/key ~0.01-0.03 vs true pickups 0.22-0.85!)
        let med_thresh = if health_norm < 0.70 { 0.18 } else { 0.22 };
        let med_eff = ((med_any - med_thresh).max(0.0) / (1.0 - med_thresh)).min(1.0);
        let key_eff = ((ammo_key_any - 0.24).max(0.0) / 0.76).min(1.0);
        let pickup_eff = med_eff.max(0.90 * key_eff);

        // Foveated 5-column enemy detection:
        //   - ANY visible enemy (> 0.22) drives ENGAGE_FIRE directly! Inside ENGAGE_FIRE, Superior
        //     Colliculus WTA snaps ±16°/frame straight onto the strongest enemy with ZERO action-switch lag,
        //     holds fire until fovea-locked, then fires while dodge-strafing!
        let enemy_fovea_eff = ((vis.enemy_fovea() - 0.19).max(0.0) / 0.48).min(1.0);
        let enemy_near_l = ((vis.enemy[1] - 0.22).max(0.0) / 0.48).min(1.0);
        let enemy_near_r = ((vis.enemy[3] - 0.22).max(0.0) / 0.48).min(1.0);
        let enemy_far_l = ((vis.enemy[0] - 0.24).max(0.0) / 0.48).min(1.0);
        let enemy_far_r = ((vis.enemy[4] - 0.24).max(0.0) / 0.48).min(1.0);
        let enemy_cone_eff = enemy_fovea_eff
            .max(0.92 * enemy_near_l)
            .max(0.92 * enemy_near_r)
            .max(0.84 * enemy_far_l)
            .max(0.84 * enemy_far_r);
        let enemy_eff = enemy_cone_eff;

        // Physical doors/switches ONLY when reasonably close (wall_blocked > 0.25) so open hallways never stall!
        let door_close_gate = if wall_blocked > 0.25 || vis.door_fovea() > 0.40 { 1.0 } else { 0.30 };
        let door_eff = ((door_any - 0.26).max(0.0) / 0.64).min(1.0)
            * door_close_gate
            * (1.0 - locked_door_suppress);
        let exit_eff = ((exit_any - 0.22).max(0.0) / 0.68).min(1.0);
        let interact_eff = exit_eff.max(0.92 * door_eff);

        self.scan_phase = self.scan_phase.wrapping_add(1);
        // ONLY sweep 360° in truly open circular arenas (like defend_the_center) where ALL 5 columns
        // are far from walls (< 0.18) — never interrupt hallway navigation in E1M1/MAP01!
        let wall_max_all = vis.wall.iter().copied().fold(0.0_f32, f32::max);
        let open_arena_scan = has_ammo > 0.5
            && enemy_eff < 0.08
            && wall_max_all < 0.18
            && interact_eff < 0.15
            && (self.scan_phase % 32) < 18;
        let scan_boost = if open_arena_scan { 0.72 } else { 0.0 };

        let mut u = [0.18_f32; NUM_ACTIONS];

        let combat_suppress = (1.0 - 0.90 * enemy_eff * has_ammo).max(0.06);
        let wall_suppress = (1.0 - 0.92 * wall_turn_drive).max(0.08);
        let item_suppress = (1.0 - 0.68 * pickup_eff).max(0.18);
        let interact_suppress = (1.0 - 0.68 * interact_eff).max(0.18);
        let scan_suppress = if open_arena_scan { 0.38 } else { 1.0 };

        // 0: EXPLORE_FWD (threads open doorways smoothly via 5-col gap-seeking; yields to Hippocampal
        //    frontier turns whenever the spiking SSP visited map detects a revisited room!)
        let in_revisited_area = hipp.novelty < 0.45;
        let open_corridor_bonus = if wall_blocked < 0.42 && stall_level < 0.15 {
            if in_revisited_area { 0.08 } else { 0.22 }
        } else {
            0.0
        };
        let fwd_base = 0.70
            + open_corridor_bonus
            + 0.20 * (1.0 - wall_blocked)
            + 0.12 * pfc.explore.max(0.0)
            + 0.16 * hipp.novelty;
        u[0] = fwd_base * wall_suppress * combat_suppress * item_suppress * interact_suppress * scan_suppress;

        // Strong turn commitment hysteresis while escaping dead-ends/walls prevents left/right ping-pong!
        let commit_l = if self.last_selected == 1 && (wall_turn_drive > 0.06 || wall_blocked > 0.44) {
            0.46
        } else if turn_bias_sign > 0.0 {
            0.16 * wall_turn_drive
        } else {
            0.0
        };
        let commit_r = if self.last_selected == 2 && (wall_turn_drive > 0.06 || wall_blocked > 0.44) {
            0.46
        } else if turn_bias_sign <= 0.0 {
            0.16 * wall_turn_drive
        } else {
            0.0
        };

        // In novel corridors cruise straight; in revisited rooms gently bias toward the unvisited SSP frontier!
        let frontier_turn_scale = if in_revisited_area {
            0.26
        } else if wall_blocked < 0.40 && stall_level < 0.15 {
            0.14
        } else {
            0.28
        };

        // Suppress wall-avoidance turning when approaching an unlocked door or exit switch so
        // INTERACT_USE presses USE, waits cleanly while the sliding door rises, and walks through!
        let door_turn_suppress = (1.0 - 0.72 * interact_eff).max(0.25);

        // 1: TURN_LEFT
        u[1] = 0.20
            + 0.94 * wall_turn_drive * door_turn_suppress * (0.30 + 0.70 * open_left)
            + commit_l * door_turn_suppress
            + (if turn_bias_sign > 0.0 { scan_boost } else { 0.0 })
            + frontier_turn_scale * hipp.explore_turn_hint.max(0.0)
            + 0.35 * vis.medkit_aim_err().max(0.0) * med_eff;

        // 2: TURN_RIGHT
        u[2] = 0.20
            + 0.94 * wall_turn_drive * door_turn_suppress * (0.30 + 0.70 * open_right)
            + commit_r * door_turn_suppress
            + (if turn_bias_sign <= 0.0 { scan_boost } else { 0.0 })
            + frontier_turn_scale * (-hipp.explore_turn_hint).max(0.0)
            + 0.35 * (-vis.medkit_aim_err()).max(0.0) * med_eff;

        // 3: STRAFE_LEFT (used sparingly when enemy is flanking without ammo)
        u[3] = 0.16 + 0.20 * enemy_eff * open_left * (1.0 - has_ammo) + 0.12 * vis.motion_right;
        // 4: STRAFE_RIGHT
        u[4] = 0.16 + 0.20 * enemy_eff * open_right * (1.0 - has_ammo) + 0.12 * vis.motion_left;

        // 5: ENGAGE_FIRE (wins immediately for ANY detected enemy & ammo > 0; Superior Colliculus WTA
        //    snaps ±16°/frame straight onto the strongest enemy and fires ONLY when fovea-locked!)
        u[5] = 0.18 + (1.28 * enemy_cone_eff + 0.16 * pfc.engage.max(0.0) * enemy_eff) * has_ammo;

        // 6: SEEK_MEDKIT (pursues medkits, armor vests, keycards & ammo pickups; yields cleanly if blocked by a window/pillar!)
        let med_urgency = 1.0 + 0.45 * (1.0 - health_norm);
        let pickup_stall_suppress = (1.0 - 0.85 * stall_level).max(0.10);
        u[6] = 0.18
            + (1.05 * pickup_eff + 0.20 * hipp.medkit_memory_strength + 0.16 * pfc.seek_medkit.max(0.0))
                * med_urgency
                * combat_suppress
                * pickup_stall_suppress;

        // 7: RETREAT_DODGE
        u[7] = 0.16
            + 0.45 * pfc.retreat.max(0.0)
            + 0.25 * (-hipp.place_safety).max(0.0)
            + 0.48 * (1.0 - health_norm) * enemy_eff * (1.0 - 0.6 * has_ammo);

        // 8: INTERACT_USE (approach & activate real physical doors, switches, and exit buttons!)
        let close_wall_door_bonus =
            if wall_blocked > 0.60 && stall_level > 0.40 && locked_door_suppress < 0.2 && door_any > 0.22 {
                0.35
            } else {
                0.0
            };
        u[8] = 0.16
            + (1.35 * exit_eff + 1.15 * door_eff + 0.18 * pfc.interact.max(0.0) + close_wall_door_bonus)
                * combat_suppress;

        // 9: NAVIGATE_GOAL (only engages when a real episode landmark was memorized & unbound above noise!)
        let nav_goal_drive = if has_landmark_memory
            && hipp.goal_memory_strength > 0.30
            && interact_eff < 0.35
        {
            (0.84 * hipp.goal_memory_strength + 0.42 * pfc.unlock_door.max(0.0))
                * combat_suppress
                * wall_suppress
        } else {
            0.0
        };
        u[9] = 0.16 + nav_goal_drive;

        // Strong Striatal action commitment hysteresis prevents erratic frame-to-frame thrashing!
        if self.last_selected < NUM_ACTIONS && u[self.last_selected] > 0.34 {
            u[self.last_selected] += 0.16;
        }
        // Hold combat focus cleanly while an enemy remains in sight so we don't drop lock mid-gunfight
        if self.last_selected == 5 && enemy_any > 0.16 && has_ammo > 0.5 {
            u[5] += 0.22;
        }

        // Add zero-mean advantage-centered spiking Q_TD(s, a) onto cortical utilities!
        for (a, u_slot) in u.iter_mut().enumerate() {
            let td_bonus = if a == 5 {
                q_td[a] * has_ammo * (if enemy_cone_eff > 0.08 { 1.0 } else { 0.0 })
            } else if a == 9 && !has_landmark_memory {
                0.0
            } else {
                q_td[a]
            };
            *u_slot = (*u_slot + td_bonus).clamp(0.15, 1.42);
        }
        backend.upload_vec(&mut self.raw_util_in, &u)?;

        // Homeostatic advantage-centered PES error for `bg_action_utility_pes`
        // driven directly by live VTA Dopamine TD error `td_error`!
        let adv = (td_error - 0.25 * stall_level).clamp(-0.8, 0.8);
        self.reward_baseline = 0.96 * self.reward_baseline + 0.04 * bio_reward.clamp(-1.0, 1.0);

        let mut cur_u = [0.0_f32; NUM_ACTIONS];
        backend.download_vec(&self.util_filt, &mut cur_u)?;
        let mut err = [0.0_f32; NUM_ACTIONS];
        for i in 0..NUM_ACTIONS {
            if i == self.last_selected {
                let target_i = (u[i] + 0.30 * adv).clamp(0.15, 1.42);
                err[i] = (cur_u[i] - target_i).clamp(-0.6, 0.6);
            } else {
                err[i] = (0.20 * (cur_u[i] - u[i])).clamp(-0.3, 0.3);
            }
        }
        backend.upload_vec(&mut self.pes_error, &err)?;
        Ok(())
    }

    /// Execute one `dt = 1 ms` spiking step through Striatal TD(lambda) Critic & Actor
    /// -> PES utility -> Gurney-Prescott-Redgrave BG nuclei -> Thalamus WTA (zero host sync!).
    pub fn step_tick(&mut self, backend: &B, dt: f32) -> Result<()> {
        // 7: Striatal 2-D TD(lambda) Value Critic + 1.8 s eligibility-trace PES update
        backend.encode_lif_and_decode(&mut self.slabs[7], &self.critic_in, &mut self.critic_dec, dt)?;
        backend.lowpass_step(&mut self.critic_filt, &self.critic_dec, 0.02, dt)?;
        backend.pes_update_inplace(&mut self.slabs[7], &self.critic_err, self.critic_lr, dt)?;

        // 8: Cortico-Striatal 2-D 3-Factor TD(lambda) Actor + 1.5 s eligibility-trace PES update
        backend.encode_lif_and_decode(&mut self.slabs[8], &self.actor_in, &mut self.actor_dec, dt)?;
        backend.lowpass_step(&mut self.actor_filt, &self.actor_dec, 0.02, dt)?;
        backend.pes_update_inplace(&mut self.slabs[8], &self.actor_err, self.actor_lr, dt)?;

        // 0: Plastic action-utility slab + online dopamine PES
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

    /// Collect and reset spikes and PES telemetry across all 9 BG/Striatal/Thalamus slabs once per DOOM frame.
    pub fn take_frame_telemetry(&mut self, backend: &B) -> Result<u64> {
        let mut spikes = 0u64;
        for slab in &mut self.slabs {
            spikes += backend.take_slab_spikes(slab)?;
        }
        let d_util = backend.take_slab_pes_delta(&mut self.slabs[0])?;
        let d_critic = backend.take_slab_pes_delta(&mut self.slabs[7])?;
        let d_actor = backend.take_slab_pes_delta(&mut self.slabs[8])?;
        self.last_pes_delta = d_util + d_critic + d_actor;
        Ok(spikes)
    }

    /// Read out the selected winning action, utilities, and VTA Dopamine TD telemetry once per frame.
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
            vta_dopamine_td: self.last_td_error,
            critic_value: self.last_value,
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
        let mut out = Vec::with_capacity(10);
        for (name, buf) in [
            ("bg.syn.util", &self.util_filt),
            ("bg.syn.d1", &self.str_d1_gaba),
            ("bg.syn.d2", &self.str_d2_gaba),
            ("bg.syn.stn", &self.stn_ampa),
            ("bg.syn.gpe", &self.gpe_gaba),
            ("bg.syn.thal", &self.thal_filt),
            ("bg.syn.critic", &self.critic_filt),
            ("bg.syn.actor", &self.actor_filt),
        ] {
            let mut v = vec![0.0_f32; backend.vec_len(buf)];
            backend.download_vec(buf, &mut v)?;
            out.push((name.to_string(), v));
        }
        let mut td_state = Vec::with_capacity(NUM_ACTIONS + 5);
        td_state.push(self.reward_baseline);
        td_state.push(self.scan_phase as f32);
        td_state.push(self.prev_value);
        td_state.push(self.last_value);
        td_state.push(self.last_td_error);
        td_state.extend_from_slice(&self.action_trace);
        out.push(("bg.td_state".to_string(), td_state));
        Ok(out)
    }

    pub fn load_synapse_memories(
        &mut self,
        backend: &B,
        mems: &std::collections::HashMap<String, Vec<f32>>,
    ) -> Result<()> {
        if let Some(v) = mems.get("bg.td_state") {
            if v.len() >= 5 {
                self.reward_baseline = v[0];
                self.scan_phase = v[1].max(0.0) as u32;
                self.prev_value = v[2];
                self.last_value = v[3];
                self.last_td_error = v[4];
                if v.len() >= 5 + NUM_ACTIONS {
                    self.action_trace.copy_from_slice(&v[5..5 + NUM_ACTIONS]);
                }
            }
        } else if let Some(v) = mems.get("bg.reward_baseline") {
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
        if let Some(v) = mems.get("bg.syn.critic") {
            backend.upload_vec(&mut self.critic_filt, v)?;
        }
        if let Some(v) = mems.get("bg.syn.actor") {
            backend.upload_vec(&mut self.actor_filt, v)?;
        }
        Ok(())
    }
}
