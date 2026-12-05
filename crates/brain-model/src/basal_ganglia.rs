//! Hierarchical Spiking Basal Ganglia, Thalamus & 3-Factor TD(lambda) Actor-Critic.
//!
//! 100% pure SPAUN v2 hierarchical option selection — ZERO primitive turn/strafe thrashing and
//! ZERO procedural timers! Basal Ganglia selects among **8 strategic SPA options**:
//!   0: `NAV_EXPLORE`     — 2-D HexSSP Wavefront frontier exploration + 9-col Dorsal gap steering
//!   1: `NAV_GOAL`        — 2-D HexSSP Wavefront routing to remembered EXIT / LOCKED_DOOR / KEYCARD / MEDKIT
//!   2: `COMBAT_ENGAGE`   — Parallel aim-lead + crisp LMU tap-fire + preemptive fireball strafing
//!   3: `COMBAT_EVADE`    — Low-HP / out-of-ammo / heavy-barrage tactical retreat & cover dodge
//!   4: `INTERACT_DOOR`   — Non-reversing contact USE on passable doors, switches, lifts & unlocked key-doors
//!   5: `INTERACT_EXIT`   — Priority direct alignment & one-shot USE activation on EXIT switches
//!   6: `SEEK_PICKUP`     — Priority pickup pursuit (KEYCARD > low-HP MEDKIT > WEAPON/AMMO)
//!   7: `UNHOOK_RECOVER`  — Corner-snag reverse-pivot & unseen-damage orienting (driven by Spiking LMU!)
//!
//! Combines:
//! 1. **10-Pair Spiking Striatal TD(lambda) Value Critic** (`pre_tau = 1.8 s`) + VTA Dopamine `delta_t`.
//! 2. **40-Dim Spiking Cortico-Striatal 3-Factor TD(lambda) Actor** (`8 options × 5 pairs`, `pre_tau = 1.5 s`).
//! 3. **Clean SPAUN Cortical Production Rules** over 9-col IT/Parietal percepts, 8 PFC Semantic Pointer
//!    goals + `WM_HAS_KEY`, 2-D HexSSP Wavefront cues, and 3-timescale Spiking LMU traces.
//! 4. **Exact Gurney-Prescott-Redgrave (2001) / Stewart-Choo-Eliasmith (2010)** spiking BG nuclei + Thalamus WTA.

use crate::config::{
    ScaleConfig, ACTOR_PAIRS_PER_ACTION, NUM_ACTIONS, NUM_ACTOR_TD_DIMS, NUM_CRITIC_PAIRS,
};
use crate::hippocampus::HippocampusCues;
use crate::lmu::LmuReadout;
use crate::pfc::PfcGoalState;
use crate::visual_cortex::VisualFeatures;
use nef_core::{ComputeBackend, Result, SlabMutableState};

const TAU_AMPA: f32 = 0.002;
const TAU_GABA: f32 = 0.008;
const TAU_THAL: f32 = 0.005;
const TD_GAMMA: f32 = 0.985;

pub const ACT_NAV_EXPLORE: usize = 0;
pub const ACT_NAV_GOAL: usize = 1;
pub const ACT_COMBAT_ENGAGE: usize = 2;
pub const ACT_COMBAT_EVADE: usize = 3;
pub const ACT_INTERACT_DOOR: usize = 4;
pub const ACT_INTERACT_EXIT: usize = 5;
pub const ACT_SEEK_PICKUP: usize = 6;
pub const ACT_UNHOOK_RECOVER: usize = 7;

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
    // 7: bg_value_critic (10-pair 2-D Striatal TD(lambda) Value Critic)
    // 8: bg_action_actor_td (40-dim 2-D Cortico-Striatal TD(lambda) Option Actor)
    pub slabs: Vec<B::SlabHandle>,
    pes_lr: f32,
    critic_lr: f32,
    actor_lr: f32,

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

    critic_in: B::VecBuf,
    critic_dec: B::VecBuf,
    critic_filt: B::VecBuf,
    critic_err: B::VecBuf,

    actor_in: B::VecBuf,
    actor_dec: B::VecBuf,
    actor_filt: B::VecBuf,
    actor_err: B::VecBuf,

    last_selected: usize,
    last_utilities: [f32; NUM_ACTIONS],
    last_thal: [f32; NUM_ACTIONS],
    action_trace: [f32; NUM_ACTIONS],
    prev_value: f32,
    last_value: f32,
    last_td_error: f32,
    reward_baseline: f32,
    pub last_pes_delta: f32,
}

impl<B: ComputeBackend> BasalGangliaThalamus<B> {
    pub fn new(backend: &B, cfg: &ScaleConfig) -> Result<Self> {
        let specs = cfg.basal_ganglia_specs();
        let pes_lr = match specs[0].plastic {
            nef_core::PlasticMode::Pes { learning_rate, .. } => learning_rate,
            _ => 8.0e-5,
        };
        let critic_lr = match specs[7].plastic {
            nef_core::PlasticMode::Pes { learning_rate, .. } => learning_rate,
            _ => 4.0e-5,
        };
        let actor_lr = match specs[8].plastic {
            nef_core::PlasticMode::Pes { learning_rate, .. } => learning_rate,
            _ => 5.0e-5,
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
            last_selected: ACT_NAV_EXPLORE,
            last_utilities: [0.0; NUM_ACTIONS],
            last_thal: [0.0; NUM_ACTIONS],
            action_trace: [0.0; NUM_ACTIONS],
            prev_value: 0.0,
            last_value: 0.0,
            last_td_error: 0.0,
            reward_baseline: 0.0,
            last_pes_delta: 0.0,
        })
    }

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
        self.last_selected = ACT_NAV_EXPLORE;
        Ok(())
    }

    /// Evaluate hierarchical SPAUN strategic option utilities + 3-factor Striatal TD(lambda) updates!
    #[allow(clippy::too_many_arguments)]
    pub fn update_frame_inputs(
        &mut self,
        backend: &B,
        vis: &VisualFeatures,
        hipp: &HippocampusCues,
        pfc: &PfcGoalState,
        lmu: &LmuReadout,
        bio_reward: f32,
        damage_signal: f32,
        health_norm: f32,
        ammo_norm: f32,
    ) -> Result<()> {
        let has_key = pfc.holds_key();
        let wall_blocked = vis.wall_center();
        let open_left = (1.0 - vis.wall_left()).max(0.0);
        let open_right = (1.0 - vis.wall_right()).max(0.0);
        let enemy_any = vis.enemy_any();
        let proj_any = vis.projectile_any().max(lmu.proj_threat);
        let med_any = vis.medkit_any();
        let ammo_any = vis.ammo_weapon_any();
        let key_any = if has_key { 0.0 } else { vis.keycard_any() };
        let door_any = vis.interact_door_any(has_key);
        let locked_seen = vis.locked_door_any();
        let switch_any = vis.switch_any();
        let exit_any = vis.exit_any();
        let has_ammo = if ammo_norm > 0.02 { 1.0_f32 } else { 0.0_f32 };

        let stall_level = lmu.stall_recent.max(lmu.stall_sustained);
        let door_rising = lmu.door_rising > 0.24;

        // -------------------------------------------------------------------
        // 1. 10-Pair Spiking Striatal TD(lambda) Value Critic V(s_t) & VTA Dopamine delta_t
        // -------------------------------------------------------------------
        let mut critic_cur = [0.0_f32; NUM_CRITIC_PAIRS];
        backend.download_vec(&self.critic_filt, &mut critic_cur)?;
        let v_now = (critic_cur.iter().sum::<f32>() / (NUM_CRITIC_PAIRS as f32)).clamp(-2.0, 2.0);
        let td_error = (bio_reward + TD_GAMMA * v_now - self.prev_value).clamp(-1.5, 1.5);
        self.last_value = v_now;
        self.last_td_error = td_error;
        self.prev_value = v_now;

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
            key_any.max(ammo_any) * 2.0 - 1.0,
            proj_any * 2.0 - 1.0,
            lmu.pain_recent * 2.0 - 1.0,
            (pfc.engage - pfc.retreat).clamp(-1.0, 1.0),
            (pfc.unlock_door - pfc.seek_key).clamp(-1.0, 1.0),
            hipp.place_safety.clamp(-1.0, 1.0),
            damage_signal * 2.0 - 1.0,
            lmu.macro_stagnant * 2.0 - 1.0,
            if has_key { 1.0 } else { -1.0 },
        ];
        backend.upload_vec(&mut self.critic_in, &c_in)?;

        let mut c_err = [0.0_f32; NUM_CRITIC_PAIRS];
        for k in 0..NUM_CRITIC_PAIRS {
            c_err[k] = (-td_error + 0.08 * critic_cur[k]).clamp(-1.5, 1.5);
        }
        backend.upload_vec(&mut self.critic_err, &c_err)?;

        // -------------------------------------------------------------------
        // 2. Spiking Cortico-Striatal 3-Factor TD(lambda) Option Actor Q_TD(s, opt)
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
        let inv_p = 1.0 / (ACTOR_PAIRS_PER_ACTION as f32);
        for (a, q_slot) in q_td.iter_mut().enumerate() {
            let base = a * ACTOR_PAIRS_PER_ACTION;
            let sum: f32 = actor_cur[base..base + ACTOR_PAIRS_PER_ACTION].iter().sum();
            *q_slot = sum * inv_p;
        }
        let q_mean = q_td.iter().sum::<f32>() / (NUM_ACTIONS as f32);
        for q_slot in &mut q_td {
            *q_slot = (*q_slot - q_mean).clamp(-0.22, 0.24);
        }

        let open_bias = (open_left - open_right).clamp(-1.0, 1.0);
        let goal_drive = (pfc.exit_goal + pfc.unlock_door + hipp.goal_memory_strength).clamp(0.0, 1.0);
        let shared_pairs: [(f32, f32); ACTOR_PAIRS_PER_ACTION] = [
            (enemy_any * 2.0 - 1.0, ammo_norm * 2.0 - 1.0),
            (wall_blocked * 2.0 - 1.0, open_bias),
            (door_any.max(exit_any) * 2.0 - 1.0, key_any.max(med_any).max(ammo_any) * 2.0 - 1.0),
            (hipp.novelty * 2.0 - 1.0, goal_drive * 2.0 - 1.0),
            (proj_any * 2.0 - 1.0, stall_level * 2.0 - 1.0),
        ];
        let mut a_in = [0.0_f32; NUM_ACTOR_TD_DIMS * 2];
        let mut a_err = [0.0_f32; NUM_ACTOR_TD_DIMS];
        for (a, &trace_a) in self.action_trace.iter().enumerate() {
            for (p, &(x0, x1)) in shared_pairs.iter().enumerate() {
                let d_idx = a * ACTOR_PAIRS_PER_ACTION + p;
                a_in[d_idx * 2] = x0;
                a_in[d_idx * 2 + 1] = x1;
                a_err[d_idx] = (-td_error * trace_a + 0.06 * actor_cur[d_idx]).clamp(-1.0, 1.0);
            }
        }
        backend.upload_vec(&mut self.actor_in, &a_in)?;
        backend.upload_vec(&mut self.actor_err, &a_err)?;

        // -------------------------------------------------------------------
        // 3. Hierarchical SPA Option Utilities (9-col IT/Par + 2-D HexSSP + PFC + 3-Scale LMU)
        // -------------------------------------------------------------------
        // Figure-ground flat-wall, window-sill, & corollary-discharge muzzle-flash suppression:
        // prevents close muzzle-flash self-triggering AND emptying 50 bullets into concrete window sills!
        let nose_on_flat_wall = vis.nose_on_flat_wall();
        let wide_fovea_wall = vis.wall[3].min(vis.wall[5]) > 0.72;
        let sill_blocked = (wall_blocked > 0.84 && wide_fovea_wall && vis.enemy_fovea() < 0.72 && lmu.pain_recent < 0.15)
            || (wall_blocked > 0.92 && wide_fovea_wall && lmu.pain_recent < 0.20);
        let muzzle_flash_wall = lmu.fire_refrac > 0.35 && wall_blocked > 0.68 && lmu.pain_recent < 0.15;
        let fig_ground_gate = if nose_on_flat_wall {
            0.14
        } else if sill_blocked {
            0.22
        } else if muzzle_flash_wall {
            0.40
        } else {
            1.0
        };

        // Biological Locus Coeruleus (LC-NE) nociceptive threat arousal:
        // ONLY when actively taking gunfire on dry ground (`pain_recent > 0.18 && place_safety > -0.22`),
        // lower cortical enemy thresholds so dim/dark attackers are immediately engaged — never trigger
        // from radioactive nukage floor ticks (`place_safety <= -0.22`) or in empty halls!
        let pain_arousal = lmu.pain_recent > 0.18 && hipp.place_safety > -0.22;
        let en_shift = if pain_arousal { 0.06 } else { 0.0 };
        let en_div = if pain_arousal { 0.18 } else { 0.28 };
        let enemy_fovea_eff = ((vis.enemy_fovea() - (0.26 - en_shift)).max(0.0) / en_div).min(1.0);
        let enemy_inner_eff = ((vis.enemy_inner() - (0.28 - en_shift)).max(0.0) / en_div).min(1.0);
        let enemy_periph_eff = ((enemy_any - (0.30 - en_shift)).max(0.0) / en_div).min(1.0);
        let enemy_eff = enemy_fovea_eff
            .max(0.95 * enemy_inner_eff)
            .max(0.88 * enemy_periph_eff)
            * fig_ground_gate;

        // Pickup urgency: KEYCARD (when !has_key) > urgent MEDKIT > WEAPON/AMMO
        // Figure-ground wall/sill & macro-stagnation gate for floor pickups (medkits/ammo):
        // floor items are never embedded inside a flat wall (`wall_blocked > 0.78`), and if slow
        // spiking LMU `macro_stagnant` rises while chasing a wall/window-occluded pickup, yield
        // cleanly to `NAV_EXPLORE` / `NAV_GOAL` instead of sliding up and down the wall!
        let key_eff = ((key_any - 0.22).max(0.0) / 0.24).min(1.0);
        let pickup_wall_gate = if nose_on_flat_wall || (wall_blocked > 0.78 && wide_fovea_wall) {
            0.16
        } else if wall_blocked > 0.76 {
            0.38
        } else {
            1.0
        };
        let pickup_stagnant_gate = if key_eff < 0.20 && lmu.macro_stagnant > 0.42 {
            (1.0 - 1.45 * (lmu.macro_stagnant - 0.35)).clamp(0.15, 1.0)
        } else {
            1.0
        };
        let floor_pickup_gate = pickup_wall_gate * pickup_stagnant_gate;
        let med_eff = (if health_norm < 0.75 {
            ((med_any - 0.26).max(0.0) / 0.36).min(1.0)
        } else {
            ((med_any - 0.46).max(0.0) / 0.45).min(1.0)
        }) * floor_pickup_gate;
        let ammo_thresh = if ammo_norm < 0.30 { 0.26 } else { 0.34 };
        let ammo_eff = ((ammo_any - ammo_thresh).max(0.0) / 0.38).min(1.0) * floor_pickup_gate;
        let pickup_eff = (1.35 * key_eff)
            .max(1.02 * med_eff)
            .max(0.96 * ammo_eff)
            .min(1.30);

        // Door / Switch / Locked-Door / Exit salience calibrated to 9-col DSWGT006 SNR!
        // Only hold `door_rising` while the door is genuinely opening (release cleanly if still
        // nose-blocked at `use_locked_check` so a solid wall can NEVER trap `INTERACT_DOOR`!).
        let unlocking_now = has_key && locked_seen > 0.22 && hipp.door_beyond_novelty > 0.38;
        let backtracking_goal = (has_key
            && pfc.unlock_door > 0.22
            && hipp.locked_door_known > 0.5
            && hipp.goal_memory_strength > 0.18)
            || (pfc.exit_goal > 0.22 && hipp.goal_memory_strength > 0.24);
        let non_door_gate = (1.0 - 1.35 * hipp.non_door_ahead).clamp(0.0, 1.0);
        // Once the current room/wing is already explored (`novelty < 0.32`), allow opening visited
        // exit doors to leave the wing (especially when carrying a keycard, stagnating, or when the
        // 2-D HexSSP wavefront points straight through the doorway!), while STILL suppressing return
        // doors immediately upon entering a brand-new unexplored wing (`novelty >= 0.32`)!
        let leaving_explored_wing = hipp.novelty < 0.32
            && (has_key
                || lmu.macro_stagnant > 0.32
                || (hipp.nav_strength > 0.14 && hipp.explore_turn_hint.abs() < 0.35));
        let return_door_gate = (if unlocking_now
            || backtracking_goal
            || leaving_explored_wing
            || switch_any > vis.door_any()
        {
            1.0
        } else {
            (0.18 + 0.82 * hipp.door_beyond_novelty).clamp(0.18, 1.0)
        }) * non_door_gate;
        let door_thresh = if unlocking_now { 0.22 } else { 0.27 };
        let raw_door_eff = ((door_any - door_thresh).max(0.0) / 0.16).min(1.0) * return_door_gate;
        let exit_eff = ((exit_any - 0.26).max(0.0) / 0.26).min(1.0);
        // Only classify as blocked AFTER `use_locked_check` (`0.95..1.25s`, past normal door rise!),
        // and ONLY on a genuinely closed flat door/wall (`wall[3..=5]` solidly blocked, no doorway
        // enemy & not actively in `COMBAT_ENGAGE` — never spin 180° out of an open doorway mid-fight!).
        let door_fovea_closed = vis.wall[3].min(vis.wall[4]).min(vis.wall[5]) > 0.62
            || (wall_blocked > 0.72 && vis.wall[3].min(vis.wall[5]) > 0.60);
        let door_still_blocked = lmu.use_locked_check > 0.22
            && door_fovea_closed
            && wall_blocked > 0.70
            && exit_eff < 0.15
            && vis.enemy_inner() < 0.34
            && self.last_selected != ACT_COMBAT_ENGAGE;
        // PFC working-memory nose-contact bridge: up close (`wall_blocked > 0.66`), a wide metal DOOM
        // door fills the FOV so visual edge cues dip (`0.10..0.18`); keep `door_eff` high so
        // `interact_suppress` holds `NAV_EXPLORE` back until `USE` fires on contact!
        let pfc_nose_bridge = !door_still_blocked
            && !door_rising
            && lmu.use_refractory < 0.14
            && key_eff < 0.15
            && pfc.interact > 0.34
            && wall_blocked > 0.66
            && (door_any > 0.08 || self.last_selected == ACT_INTERACT_DOOR);
        let door_eff = if door_still_blocked {
            0.0
        } else if door_rising {
            1.0
        } else if pfc_nose_bridge {
            raw_door_eff.max(0.85 * return_door_gate)
        } else {
            raw_door_eff
        };
        let interact_eff = exit_eff.max(0.95 * door_eff);

        // Spiking LMU Nociceptive Orienting (unseen gunfire behind/beside us: immediately outbid
        // NAV_EXPLORE to whip 180° and fight back instead of walking calmly while shot in the back!)
        let damage_orient = if lmu.pain_recent > 0.22 && enemy_eff < 0.22 && hipp.place_safety > -0.35 {
            ((lmu.pain_recent - 0.18) * 3.2).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Acute corner snag / unhook trigger (driven purely by Spiking LMU stall & dead-end;
        // release immediately once we've rotated clear into an open corridor so stale stall echoes
        // never reverse us back out of a newly entered room!)
        let still_obstructed = lmu.stall_recent > 0.24 || wall_blocked > 0.50;
        let snag_drive = if lmu.stall_sustained > 0.44 && still_obstructed {
            ((lmu.stall_sustained - 0.35) * 1.6).clamp(0.0, 1.0)
        } else if lmu.stall_recent > 0.46 && wall_blocked > 0.56 {
            ((lmu.stall_recent - 0.36) * 1.4).clamp(0.0, 0.90)
        } else {
            0.0
        };

        // Active PFC + 2-D HexSSP Wavefront Goal Routing (remembered EXIT, LOCKED_DOOR w/ key, or KEYCARD!)
        let goal_exit_active = pfc.exit_goal > 0.22 && hipp.goal_memory_strength > 0.24;
        let goal_unlock_active = has_key
            && pfc.unlock_door > 0.22
            && hipp.locked_door_known > 0.5
            && hipp.goal_memory_strength > 0.20;
        let goal_key_active = !has_key && pfc.seek_key > 0.24 && hipp.goal_memory_strength > 0.26;
        let goal_active = (goal_exit_active || goal_unlock_active || goal_key_active)
            && interact_eff < 0.34
            && key_eff < 0.25;

        let combat_suppress = (1.0 - 0.92 * enemy_eff * has_ammo).max(0.06);
        let interact_suppress = (1.0 - 0.80 * interact_eff).max(0.10);
        let pickup_suppress = (1.0 - 0.72 * pickup_eff.min(1.0)).max(0.14);
        let snag_suppress = (1.0 - 0.86 * snag_drive.max(0.85 * damage_orient)).max(0.10);
        let goal_stagnant_gate = if !unlocking_now && exit_eff < 0.15 && lmu.macro_stagnant > 0.50 {
            (1.0 - 1.95 * (lmu.macro_stagnant - 0.46)).clamp(0.10, 1.0)
        } else {
            1.0
        };
        let goal_suppress = if goal_active {
            (1.0 - 0.62 * goal_stagnant_gate).clamp(0.38, 1.0)
        } else {
            1.0
        };

        let mut u = [0.16_f32; NUM_ACTIONS];

        // 0: NAV_EXPLORE (smooth continuous HexSSP wavefront exploration + immediate TAG_HAZARD dry-ground escape!)
        let hazard_escape_bonus = if hipp.place_safety < -0.24 && vis.enemy_fovea() < 0.56 {
            0.52 * ((-hipp.place_safety - 0.20) / 0.65).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let explore_base = 0.68
            + 0.14 * hipp.novelty
            + 0.09 * hipp.nav_strength
            + 0.08 * pfc.explore.max(0.0)
            + 0.09 * lmu.macro_stagnant;
        u[ACT_NAV_EXPLORE] = explore_base
            * combat_suppress
            * interact_suppress
            * pickup_suppress
            * snag_suppress
            * goal_suppress
            + hazard_escape_bonus * snag_suppress;

        // 1: NAV_GOAL (2-D HexSSP Wavefront backtracking to EXIT / LOCKED_DOOR / KEYCARD!)
        let goal_base = if goal_active {
            let pfc_w = if goal_exit_active {
                0.45 * pfc.exit_goal.max(0.0)
            } else if goal_unlock_active {
                0.52 * pfc.unlock_door.max(0.0)
            } else {
                0.38 * pfc.seek_key.max(0.0)
            };
            (0.86 * hipp.goal_memory_strength + pfc_w + 0.24)
                * combat_suppress
                * snag_suppress
                * goal_stagnant_gate
                * (1.0 - 0.65 * key_eff).max(0.25)
        } else {
            0.0
        };
        u[ACT_NAV_GOAL] = 0.16 + goal_base;

        // 2: COMBAT_ENGAGE (parallel shooting + velocity-lead + preemptive fireball strafing!)
        let low_hp_retreat_gate = if health_norm < 0.18 && proj_any > 0.35 {
            0.55
        } else {
            1.0
        };
        // Yield to UNHOOK_RECOVER if immobile next to a wall/window shooting unproductively for >1.5s
        let combat_snag_gate = if snag_drive > 0.45 && lmu.pain_recent < 0.12 && wall_blocked > 0.44 {
            0.25
        } else {
            1.0
        };
        // Evacuate burning radioactive nukage pits immediately on `TAG_HAZARD` (`place_safety < -0.24`)
        // instead of standing still in slime trading shots with distant ledge enemies!
        let hazard_combat_gate = if hipp.place_safety < -0.24 && vis.enemy_fovea() < 0.60 {
            0.22
        } else {
            1.0
        };
        let pain_combat_bonus = if pain_arousal && enemy_eff > 0.12 {
            0.22
        } else {
            0.0
        };
        u[ACT_COMBAT_ENGAGE] = 0.16
            + (1.32 * enemy_eff + pain_combat_bonus + 0.18 * pfc.engage.max(0.0) * enemy_eff)
                * has_ammo
                * low_hp_retreat_gate
                * combat_snag_gate
                * hazard_combat_gate;

        // 3: COMBAT_EVADE (tactical backpedal ONLY under visible enemy/projectile combat threat!
        // Never backpedal blindly on nukage/environmental floor pain — let TAG_HAZARD wavefront route out!)
        let combat_threat = enemy_eff > 0.18 || proj_any > 0.22;
        let dry_under_fire = if lmu.pain_recent > 0.25 || health_norm < 0.35 {
            1.0
        } else {
            0.0
        };
        let evade_door_gate = if lmu.pain_recent < 0.18 && proj_any < 0.25 {
            interact_suppress
        } else {
            1.0
        };
        let evade_drive = if combat_threat {
            (0.50 * pfc.retreat.max(0.0)
                + 0.30 * (-hipp.place_safety).max(0.0) * lmu.pain_recent.max(0.25)
                + 0.85 * enemy_eff * (1.0 - has_ammo) * dry_under_fire
                + 0.65 * (1.0 - health_norm) * proj_any * if health_norm < 0.35 { 1.0 } else { 0.25 })
                * evade_door_gate
        } else {
            0.0
        };
        u[ACT_COMBAT_EVADE] = 0.16 + evade_drive;

        // 4: INTERACT_DOOR (unlocked doors, switches/lifts, & locked doors once WM_HAS_KEY is latched!)
        let close_wall_door_bonus = if !door_still_blocked
            && ((wall_blocked > 0.62 && (vis.door_fovea() > 0.24 || door_any > 0.28))
                || (wall_blocked > 0.46 && door_any > 0.28))
        {
            let gain = if wall_blocked > 0.62 { 0.62 } else { 0.46 };
            gain * return_door_gate
        } else if !door_still_blocked
            && lmu.use_refractory < 0.14
            && key_eff < 0.15
            && pfc.interact > 0.34
            && wall_blocked > 0.66
            && (door_any > 0.08 || self.last_selected == ACT_INTERACT_DOOR)
        {
            // PFC working-memory bridge across the final 150ms nose-contact step: up close (`< 55u`),
            // a wide metal DOOM door fills the FOV so visual edge cues dip (`0.10..0.18`); hold
            // `INTERACT_DOOR` through contact so `USE` fires cleanly instead of bailing to `NAV_EXPLORE`!
            0.68 * return_door_gate
        } else {
            0.0
        };
        // If an enemy is standing point-blank inside the open doorway (`enemy_fovea > 0.42`),
        // immediately yield to `COMBAT_ENGAGE` to clear the doorway instead of face-tanking them!
        let doorway_enemy_blocking = vis.enemy_fovea() > 0.42 && has_ammo > 0.5;
        let door_combat_gate = if doorway_enemy_blocking {
            combat_suppress
        } else if door_rising
            && !(lmu.pain_recent > 0.25 && enemy_eff > 0.30)
            && !(lmu.pain_recent > 0.32 && wall_blocked > 0.65)
        {
            combat_suppress.max(0.86)
        } else if (door_eff > 0.72 && enemy_eff < 0.70)
            || (door_eff > 0.48 && wall_blocked > 0.40 && enemy_eff < 0.65)
            || (unlocking_now && enemy_eff < 0.65)
        {
            combat_suppress.max(0.70)
        } else {
            combat_suppress
        };
        let door_stepthrough_bonus = if door_rising && !door_still_blocked && wall_blocked < 0.65 && lmu.pain_recent < 0.22 {
            0.34
        } else {
            0.0
        };
        let pfc_interact_term = if door_still_blocked {
            0.0
        } else {
            0.18 * pfc.interact.max(0.0)
        };
        let exit_override_gate = (1.0 - 0.88 * exit_eff).max(0.10);
        // Never let a decorative wall panel next to a sighted keycard distract us before pickup!
        let key_door_gate = if !has_key && !door_rising && key_eff > 0.18 {
            (1.0 - 0.80 * key_eff).max(0.15)
        } else {
            1.0
        };
        let interact_snag_gate = if !door_rising && lmu.stall_sustained > 0.48 {
            0.20
        } else {
            1.0
        };
        u[ACT_INTERACT_DOOR] = 0.16
            + (1.22 * door_eff + pfc_interact_term + close_wall_door_bonus + door_stepthrough_bonus)
                * door_combat_gate
                * exit_override_gate
                * key_door_gate
                * interact_snag_gate;

        // 5: INTERACT_EXIT (highest interaction priority — press the EXIT switch!)
        u[ACT_INTERACT_EXIT] = 0.16 + 1.52 * exit_eff * (1.0 - 0.18 * enemy_eff * has_ammo);

        // 6: SEEK_PICKUP (KEYCARD > low-HP MEDKIT > SHOTGUN/CHAINGUN/AMMO)
        let med_urgency = 1.0 + 0.45 * (1.0 - health_norm);
        let pickup_combat_gate = if !has_key && key_eff > 0.22 {
            combat_suppress.max(0.75)
        } else {
            combat_suppress
        };
        let pickup_stall_gate = (1.0 - 0.85 * snag_drive).max(0.10);
        let key_priority_bonus = if !has_key && key_eff > 0.15 {
            0.35 * key_eff
        } else {
            0.0
        };
        u[ACT_SEEK_PICKUP] = 0.16
            + (1.05 * pickup_eff
                + key_priority_bonus
                + (0.18 * hipp.medkit_memory_strength + 0.16 * pfc.seek_medkit.max(0.0))
                    * floor_pickup_gate)
                * med_urgency
                * pickup_combat_gate
                * pickup_stall_gate
                * exit_override_gate;

        // 7: UNHOOK_RECOVER (sustained corner snag, non-opening wall/locked-door escape, or unseen-damage 180° orient!)
        let door_snag_suppress = if door_still_blocked {
            1.0
        } else if door_rising || (interact_eff > 0.26 && wall_blocked > 0.44 && lmu.stall_sustained < 0.42) {
            0.08
        } else {
            1.0
        };
        let blocked_door_escape = if door_still_blocked { 0.96 } else { 0.0 };
        u[ACT_UNHOOK_RECOVER] = 0.16
            + (1.15 * snag_drive * door_snag_suppress
                + blocked_door_escape
                + 1.08 * damage_orient * combat_suppress);

        // Striatal option commitment hysteresis (smooth strategic persistence; yield immediately
        // from NAV_EXPLORE when a clear unexplored door or active threat appears!)
        if self.last_selected < NUM_ACTIONS && u[self.last_selected] > 0.34 {
            let hyst = if self.last_selected == ACT_NAV_EXPLORE {
                0.15 * interact_suppress * combat_suppress
            } else if self.last_selected == ACT_COMBAT_ENGAGE {
                0.15 * combat_snag_gate
            } else {
                0.15
            };
            u[self.last_selected] += hyst;
        }
        let combat_hold_thresh = if lmu.pain_recent > 0.16 { 0.16 } else { 0.20 };
        if self.last_selected == ACT_COMBAT_ENGAGE
            && enemy_any > combat_hold_thresh
            && has_ammo > 0.5
            && !nose_on_flat_wall
            && combat_snag_gate > 0.5
        {
            u[ACT_COMBAT_ENGAGE] += 0.26;
        }
        if self.last_selected == ACT_INTERACT_DOOR
            && !door_still_blocked
            && door_eff > 0.14
            && combat_suppress > 0.5
        {
            u[ACT_INTERACT_DOOR] += 0.24;
        }
        if self.last_selected == ACT_INTERACT_EXIT && exit_eff > 0.14 {
            u[ACT_INTERACT_EXIT] += 0.28;
        }

        // Add zero-mean advantage-centered spiking Q_TD(s, opt) onto cortical option utilities!
        for (a, u_slot) in u.iter_mut().enumerate() {
            let td_bonus = if a == ACT_COMBAT_ENGAGE {
                q_td[a] * has_ammo * if enemy_eff > 0.08 { 1.0 } else { 0.0 }
            } else if a == ACT_NAV_EXPLORE {
                q_td[a] * interact_suppress * combat_suppress
            } else if (a == ACT_NAV_GOAL && !goal_active) || (a == ACT_INTERACT_EXIT && exit_eff < 0.08) {
                0.0
            } else {
                q_td[a]
            };
            *u_slot = (*u_slot + td_bonus).clamp(0.15, 1.42);
        }
        backend.upload_vec(&mut self.raw_util_in, &u)?;

        // Homeostatic advantage-centered PES error driven by VTA Dopamine TD error `td_error`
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

    pub fn step_tick(&mut self, backend: &B, dt: f32) -> Result<()> {
        backend.encode_lif_and_decode(&mut self.slabs[7], &self.critic_in, &mut self.critic_dec, dt)?;
        backend.lowpass_step(&mut self.critic_filt, &self.critic_dec, 0.02, dt)?;
        backend.pes_update_inplace(&mut self.slabs[7], &self.critic_err, self.critic_lr, dt)?;

        backend.encode_lif_and_decode(&mut self.slabs[8], &self.actor_in, &mut self.actor_dec, dt)?;
        backend.lowpass_step(&mut self.actor_filt, &self.actor_dec, 0.02, dt)?;
        backend.pes_update_inplace(&mut self.slabs[8], &self.actor_err, self.actor_lr, dt)?;

        backend.encode_lif_and_decode(&mut self.slabs[0], &self.raw_util_in, &mut self.util_dec, dt)?;
        backend.lowpass_step(&mut self.util_filt, &self.util_dec, 0.01, dt)?;
        backend.pes_update_inplace(&mut self.slabs[0], &self.pes_error, self.pes_lr, dt)?;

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

        backend.encode_lif_and_decode(&mut self.slabs[1], &self.str_d1_in, &mut self.str_d1_dec, dt)?;
        backend.lowpass_step(&mut self.str_d1_gaba, &self.str_d1_dec, TAU_GABA, dt)?;

        backend.encode_lif_and_decode(&mut self.slabs[2], &self.str_d2_in, &mut self.str_d2_dec, dt)?;
        backend.lowpass_step(&mut self.str_d2_gaba, &self.str_d2_dec, TAU_GABA, dt)?;

        backend.encode_lif_and_decode(&mut self.slabs[3], &self.stn_in, &mut self.stn_dec, dt)?;
        backend.lowpass_step(&mut self.stn_ampa, &self.stn_dec, TAU_AMPA, dt)?;

        backend.encode_lif_and_decode(&mut self.slabs[4], &self.gpi_in, &mut self.gpi_dec, dt)?;

        backend.encode_lif_and_decode(&mut self.slabs[5], &self.gpe_in, &mut self.gpe_dec, dt)?;
        backend.lowpass_step(&mut self.gpe_gaba, &self.gpe_dec, TAU_GABA, dt)?;

        backend.bg_prepare_thalamus_input(&self.gpi_dec, &self.thal_filt, &mut self.thal_in)?;
        backend.encode_lif_and_decode(&mut self.slabs[6], &self.thal_in, &mut self.thal_dec, dt)?;
        backend.lowpass_step(&mut self.thal_filt, &self.thal_dec, TAU_THAL, dt)?;
        Ok(())
    }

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

    pub fn readout_decision(&mut self, backend: &B) -> Result<BgDecision> {
        backend.download_vec(&self.thal_filt, &mut self.last_thal)?;
        backend.download_vec(&self.util_filt, &mut self.last_utilities)?;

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
        let mut out = Vec::with_capacity(9);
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
        let mut td_state = Vec::with_capacity(NUM_ACTIONS + 4);
        td_state.push(self.reward_baseline);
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
            if v.len() >= 4 {
                self.reward_baseline = v[0];
                self.prev_value = v[1];
                self.last_value = v[2];
                self.last_td_error = v[3];
                if v.len() >= 4 + NUM_ACTIONS {
                    self.action_trace.copy_from_slice(&v[4..4 + NUM_ACTIONS]);
                }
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
