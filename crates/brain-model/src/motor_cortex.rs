//! Cerebellum (stall-gated online PES motor-error compensator) & Spiking Parallel Continuous Motor Cortex.
//!
//! 100% pure SPAUN v2 motor control — ZERO procedural `u32` countdown timers!
//! Executes 6 continuous spiking motor channels (`fwd, strafe, turn, attack, use, weapon_switch`)
//! in parallel for the winning Basal Ganglia strategic option (`0..8`):
//! - **Preemptive Fireball Strafing**: Fast LMU (`ch 0`) + 9-col projectile detector drives immediate
//!   orthogonal lateral dodge away from incoming Imp/Baron fireballs while keeping aim on target!
//! - **Predictive Target-Velocity Lead & Crisp LMU Tap-Fire**: Fast LMU (`ch 1, ch 2`) tracks lateral
//!   monster angular velocity and fires accurate low-spread bursts when locked inside the ±4° fovea!
//! - **Smooth Wavefront Cornering**: `NAV_EXPLORE` & `NAV_GOAL` turn corners & escape dead ends smoothly
//!   from 2-D HexSSP Wavefronts + 9-col Dorsal depth without Basal Ganglia flipping primitive actions!
//! - **Non-Reversing Door / Switch / One-Shot EXIT `USE`**: driven strictly by Medium LMU (`ch 3`).

use crate::basal_ganglia::{
    BgDecision, ACT_COMBAT_ENGAGE, ACT_COMBAT_EVADE, ACT_INTERACT_DOOR, ACT_INTERACT_EXIT,
    ACT_NAV_EXPLORE, ACT_NAV_GOAL, ACT_SEEK_PICKUP, ACT_UNHOOK_RECOVER,
};
use crate::config::{ScaleConfig, NUM_MOTOR_CHANNELS};
use crate::hippocampus::HippocampusCues;
use crate::lmu::LmuReadout;
use crate::pfc::PfcGoalState;
use crate::visual_cortex::VisualFeatures;
use nef_core::{ComputeBackend, Result, SlabMutableState};
use serde::{Deserialize, Serialize};

/// Continuous + discrete DOOM motor command decoded from the spiking Motor Cortex.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct MotorCmd {
    /// Forward/backward velocity in `[-1.0, 1.0]`
    pub move_forward: f32,
    /// Strafe right/left in `[-1.0, 1.0]` (`+` right, `-` left)
    pub strafe: f32,
    /// Turn delta in degrees (`+` = turn left, `-` = turn right)
    pub turn_delta_deg: f32,
    /// Fire weapon trigger
    pub attack: bool,
    /// Use / open door / press switch trigger
    pub use_action: bool,
    /// Optional weapon switch trigger (cycles to Shotgun / Chaingun when out of current ammo or upgraded)
    #[serde(default)]
    pub weapon_switch: bool,
    /// Winning Basal Ganglia strategic option index (`0..8`)
    pub selected_action: usize,
}

const MAX_TURN_DEG: f32 = 9.5;
const MAX_TURN_ACCEL_DEG: f32 = 4.2;

pub struct MotorCerebellum<B: ComputeBackend> {
    pub cerebellum: B::SlabHandle,
    pub motor_cortex: B::SlabHandle,
    cereb_lr: f32,

    desired_in: B::VecBuf,
    cereb_dec: B::VecBuf,
    cereb_filt: B::VecBuf,
    cereb_err: B::VecBuf,

    motor_in: B::VecBuf,
    motor_dec: B::VecBuf,
    motor_filt: B::VecBuf,

    prev_desired: [f32; NUM_MOTOR_CHANNELS],
    /// Smooth neuromuscular effector state `[fwd, strafe, turn_deg]` (models skeletal-muscle inertia!)
    smooth_cmd: [f32; 3],
    pub last_pes_delta: f32,
}

impl<B: ComputeBackend> MotorCerebellum<B> {
    pub fn new(backend: &B, cfg: &ScaleConfig) -> Result<Self> {
        let (cereb_spec, motor_spec) = cfg.motor_specs();
        let cereb_lr = match cereb_spec.plastic {
            nef_core::PlasticMode::Pes { learning_rate, .. } => learning_rate,
            _ => 2.0e-5,
        };
        let cerebellum = backend.create_slab(&cereb_spec)?;
        let motor_cortex = backend.create_slab(&motor_spec)?;

        let a = || backend.alloc_vec(NUM_MOTOR_CHANNELS);
        Ok(Self {
            cerebellum,
            motor_cortex,
            cereb_lr,
            desired_in: a()?,
            cereb_dec: a()?,
            cereb_filt: a()?,
            cereb_err: a()?,
            motor_in: a()?,
            motor_dec: a()?,
            motor_filt: a()?,
            prev_desired: [0.0; NUM_MOTOR_CHANNELS],
            smooth_cmd: [0.0; 3],
            last_pes_delta: 0.0,
        })
    }

    pub fn reset_episode_synapses(&mut self, backend: &B) -> Result<()> {
        backend.zero_vec(&mut self.cereb_filt)?;
        backend.zero_vec(&mut self.motor_filt)?;
        self.prev_desired = [0.0; NUM_MOTOR_CHANNELS];
        self.smooth_cmd = [0.0; 3];
        Ok(())
    }

    /// Compute orthogonal preemptive strafe (`+` right, `-` left) to dodge incoming fireballs
    /// or enemy fire into the wider open corridor side!
    #[inline]
    fn compute_evasion_strafe(vis: &VisualFeatures, lmu: &LmuReadout) -> f32 {
        let open_l = (1.0 - vis.wall_left()).max(0.0);
        let open_r = (1.0 - vis.wall_right()).max(0.0);
        if open_l.max(open_r) < 0.30 {
            return 0.0;
        }
        let proj_active = vis.projectile_any() > 0.22 || lmu.proj_threat > 0.22;
        if proj_active {
            // Projectile azimuth: `+` means projectile is on the left -> dodge RIGHT (`+`), and vice versa!
            let p_err = if vis.projectile_any() > 0.22 {
                vis.projectile_aim_err()
            } else {
                lmu.proj_evade_dir
            };
            let want_right = if p_err.abs() > 0.06 {
                p_err >= 0.0
            } else {
                open_r >= open_l
            };
            if want_right && open_r > 0.34 {
                0.86
            } else if !want_right && open_l > 0.34 {
                -0.86
            } else if open_r > open_l {
                0.78
            } else {
                -0.78
            }
        } else {
            // Against hitscan troopers (no dodgeable fireball), keep stance steady for fast lethal aim!
            0.0
        }
    }

    /// Translate Basal Ganglia strategic option + 9-col Visual / HexSSP Wavefront / PFC / 3-Scale LMU
    /// cues into 6 continuous spiking motor channels + stall-gated Cerebellar PES error.
    #[allow(clippy::too_many_arguments)]
    pub fn update_frame_inputs(
        &mut self,
        backend: &B,
        bg: &BgDecision,
        vis: &VisualFeatures,
        hipp: &HippocampusCues,
        pfc: &PfcGoalState,
        lmu: &LmuReadout,
        obs_forward_vel: f32,
        obs_turn_vel_deg: f32,
        ammo_norm: f32,
        advance_phase: bool,
    ) -> Result<()> {
        // Channel mapping: [0: fwd, 1: strafe, 2: turn (+left/-right), 3: attack, 4: use, 5: weapon_switch]
        let has_key = pfc.holds_key();
        let door_rising = lmu.door_rising > 0.24;
        // Strictly require `ACT_INTERACT_EXIT` to relax USE refractory — never let an overhead
        // `EXIT` sign above Door 4 bypass `!door_rising` and double-tap a rising door shut!
        let is_exit_opt = bg.selected_action == ACT_INTERACT_EXIT;
        let wall_c = vis.wall_center();
        let open_l = (1.0 - vis.wall_left()).max(0.0);
        let open_r = (1.0 - vis.wall_right()).max(0.0);
        // Inside familiar rooms, prioritize 2-D HexSSP Wavefront steering for SIDE corridors
        // (`frontier_behind < 0.25`) so wide visited rooms never pull pivots away from narrow exits.
        // At dead-ends (`frontier_behind >= 0.25` or stalled), hold monotonic `lmu.turn_commit` first
        // so the ±180° wavefront branch cut can NEVER cause left/right windshield-wiper oscillation!
        let wf_wants_left = hipp.explore_turn_hint > 0.0;
        let wf_side_clear = if wf_wants_left {
            vis.wall_left() < 0.66
        } else {
            vis.wall_right() < 0.66
        };
        let dead_end_turn = hipp.frontier_behind > 0.25 || lmu.stall_recent > 0.24;
        let wf_pivot_active = !dead_end_turn
            && hipp.novelty < 0.60
            && hipp.nav_strength > 0.16
            && hipp.explore_turn_hint.abs() > 0.22
            && wf_side_clear;
        let prefer_left = if dead_end_turn && lmu.turn_commit.abs() > 0.08 {
            lmu.turn_commit > 0.0
        } else if wf_pivot_active {
            wf_wants_left
        } else if !dead_end_turn
            && ((open_l - open_r).abs() > 0.22
                || ((open_l - open_r).abs() > 0.15 && lmu.turn_commit.abs() < 0.45))
        {
            open_l > open_r
        } else if lmu.turn_commit.abs() > 0.14 {
            lmu.turn_commit > 0.0
        } else if !dead_end_turn && hipp.explore_turn_hint.abs() > 0.22 {
            hipp.explore_turn_hint > 0.0
        } else {
            open_l >= open_r
        };
        let pivot_sign = if prefer_left { 1.0_f32 } else { -1.0_f32 };

        // Non-reversing contact-gated USE driven purely by Spiking LMU refractory trace!
        let use_ready = if is_exit_opt {
            lmu.use_refractory < 0.42
        } else {
            !door_rising && lmu.use_refractory < 0.14
        };
        let interact_aim_err = if is_exit_opt {
            vis.exit_aim_err()
        } else {
            vis.interact_door_aim_err(has_key)
        };
        // Up close (`< 48u`), a 128u-wide DOOM door fills the FOV so door-frame edges sit in
        // inner columns `col[3]/col[5]` (`door_fovea()`) and `pfc.interact` retains the door
        // across the final 150ms nose-contact step!
        let door_in_fovea = vis.door_fovea() > 0.24
            || vis.switch_fovea() > 0.32
            || (has_key && vis.locked_door_fovea() > 0.28)
            || (bg.selected_action == ACT_INTERACT_DOOR && pfc.interact > 0.18 && wall_c > 0.72);
        let aligned_with_door = if is_exit_opt {
            interact_aim_err.abs() < 0.26 && vis.exit_fovea() > 0.24
        } else {
            (interact_aim_err.abs() < 0.26 && door_in_fovea)
                || (bg.selected_action == ACT_INTERACT_DOOR
                    && pfc.interact > 0.18
                    && interact_aim_err.abs() < 0.32
                    && wall_c > 0.72
                    && vis.interact_door_any(has_key) > 0.16)
                || (bg.selected_action == ACT_INTERACT_DOOR
                    && pfc.interact > 0.34
                    && wall_c > 0.78
                    && vis.interact_door_any(has_key) > 0.08
                    && (interact_aim_err.abs() < 0.38 || (wall_c > 0.86 && obs_forward_vel < 1.8)))
        };
        // Calibrated to ViZDoom depth `exp(-med_d/20)` vs DOOM's `64u` USERANGE:
        //   ~100u away -> wall_c ≈ 0.70 (too far!), ~60u -> wall_c ≈ 0.75, touching -> obs_fwd < 2.0!
        // Never waste USE while sliding rapidly parallel/oblique along a wall (`|wall[2]-wall[6]| > 0.26`
        // with `obs_fwd > 1.8`), where DOOM's 64u forward ray falls short of the door linedef!
        let steady_aim = obs_turn_vel_deg.abs() < 4.5;
        let wall_oblique = (vis.wall[2] - vis.wall[6]).abs();
        let not_glancing = wall_oblique < 0.26 || obs_forward_vel < 1.8;
        let at_door_contact = aligned_with_door
            && steady_aim
            && not_glancing
            && (wall_c > 0.82
                || (bg.selected_action == ACT_INTERACT_DOOR && pfc.interact > 0.34 && wall_c > 0.77)
                || (wall_c > 0.66 && obs_forward_vel < 2.0)
                || (wall_c > 0.72 && lmu.stall_recent > 0.25));
        let within_use_reach = if is_exit_opt {
            aligned_with_door
                && obs_turn_vel_deg.abs() < 5.0
                && (wall_c > 0.70
                    || (wall_c > 0.50 && obs_forward_vel < 2.0)
                    || (wall_c > 0.60 && lmu.stall_recent > 0.25))
        } else {
            at_door_contact
        };
        let want_use = match bg.selected_action {
            ACT_INTERACT_DOOR => {
                use_ready
                    && within_use_reach
                    && (vis.interact_door_any(has_key) > 0.24
                        || (pfc.interact > 0.18 && wall_c > 0.72 && vis.interact_door_any(has_key) > 0.16)
                        || (pfc.interact > 0.34 && wall_c > 0.78 && vis.interact_door_any(has_key) > 0.08))
            }
            ACT_INTERACT_EXIT => use_ready && within_use_reach && vis.exit_any() > 0.25,
            ACT_NAV_EXPLORE | ACT_NAV_GOAL => {
                let steady_heading = obs_turn_vel_deg.abs() < 3.5;
                let close_door_range = wall_c > 0.82 || (wall_c > 0.70 && obs_forward_vel < 1.8);
                let close_exit_range = wall_c > 0.70 || (wall_c > 0.48 && obs_forward_vel < 2.2);
                !door_rising
                    && steady_heading
                    && lmu.use_refractory < 0.14
                    && ((close_door_range
                        && hipp.non_door_ahead < 0.40
                        && vis.interact_door_aim_err(has_key).abs() < 0.24
                        && (vis.door_fovea() > 0.35
                            || vis.switch_fovea() > 0.38
                            || (has_key && vis.locked_door_any() > 0.28)))
                        || (close_exit_range
                            && vis.exit_aim_err().abs() < 0.25
                            && vis.exit_fovea() > 0.32))
            }
            _ => false,
        };
        let use_trigger = if want_use { 0.98 } else { 0.0 };

        let mut d = [0.0_f32; NUM_MOTOR_CHANNELS];
        match bg.selected_action {
            ACT_NAV_EXPLORE => {
                // Smooth HexSSP Wavefront + 9-col Dorsal gap exploration with seamless cornering!
                // Inside already-explored rooms (`novelty < 0.55`), trust the 2-D HexSSP frontier
                // wavefront strongly so it pulls us out of familiar wings & up narrow unvisited corridors!
                let (gap_w, wf_w) = if hipp.novelty < 0.55 {
                    (0.35, 0.90)
                } else {
                    (0.55, 0.52)
                };
                let mut h_steer = if hipp.frontier_behind > 0.25 {
                    pivot_sign * hipp.explore_turn_hint.abs()
                } else {
                    hipp.explore_turn_hint
                };
                if h_steer < 0.0 && vis.wall_right() > 0.66 {
                    let atten = ((0.80 - vis.wall_right()) / 0.14).clamp(0.0, 1.0);
                    h_steer *= atten;
                } else if h_steer > 0.0 && vis.wall_left() > 0.66 {
                    let atten = ((0.80 - vis.wall_left()) / 0.14).clamp(0.0, 1.0);
                    h_steer *= atten;
                }
                // High-priority saccadic portal capture: when holding a keycard and spotting a locked
                // door (or spotting an unmapped locked door, keycard, or EXIT), let the target saccade
                // dominate steering instead of letting `h_steer` or wall-avoidance drag eyes away!
                let urgent_portal: Option<f32> = if vis.exit_any() > 0.24 {
                    Some(0.95 * vis.exit_aim_err())
                } else if !has_key && vis.keycard_any() > 0.22 {
                    Some(0.90 * vis.keycard_aim_err())
                } else if has_key && vis.locked_door_any() > 0.22 && hipp.door_beyond_novelty > 0.38 {
                    Some(1.00 * vis.locked_door_aim_err())
                } else if !has_key && hipp.locked_door_known < 0.5 && vis.locked_door_any() > 0.26 {
                    Some(0.92 * vis.locked_door_aim_err())
                } else {
                    None
                };
                if wall_c > 0.64
                    || (wall_c > 0.48 && lmu.stall_recent > 0.34)
                    || (hipp.frontier_behind > 0.45 && (wall_c > 0.44 || lmu.stall_recent > 0.28) && urgent_portal.is_none())
                {
                    // Dead-end, waist-high window sill contact, or sharp 90° corner: pivot monotonically!
                    // Once rotation opens a clear corridor (`wall_c <= 0.48`), exit immediately instead of spinning!
                    d[0] = if wall_c > 0.64 || (wall_c > 0.50 && lmu.stall_recent > 0.36) {
                        0.0
                    } else {
                        0.28
                    };
                    d[2] = 0.88 * pivot_sign;
                } else if let Some(p_steer) = urgent_portal {
                    let raw = p_steer + 0.16 * vis.gap_steer_hint();
                    d[0] = if wall_c > 0.46 { 0.52 } else { 0.86 };
                    d[2] = if raw.abs() < 0.05 {
                        0.0
                    } else {
                        raw.clamp(-0.92, 0.92)
                    };
                } else if wall_c > 0.46 {
                    // Approaching angled wall: smooth curving turn while maintaining flow
                    // Inside familiar rooms, let 2-D HexSSP Wavefront lead into narrow exit corridors!
                    let raw = if hipp.novelty < 0.55 && hipp.nav_strength > 0.16 {
                        0.42 * vis.gap_steer_hint() + 0.85 * h_steer
                    } else {
                        0.72 * vis.gap_steer_hint() + 0.50 * h_steer
                    };
                    d[0] = 0.56;
                    d[2] = if raw.abs() < 0.14 {
                        0.68 * pivot_sign
                    } else {
                        raw.clamp(-0.88, 0.88)
                    };
                } else {
                    // Open corridor cruise + peripheral portal foveation (turn eyes smoothly toward
                    // unexplored doors spotted in peripheral columns so they enter the fovea!)
                    let portal_foveate = if vis.interact_door_any(has_key) > 0.25
                        && hipp.door_beyond_novelty > 0.60
                        && hipp.non_door_ahead < 0.35
                    {
                        0.65 * vis.interact_door_aim_err(has_key)
                    } else {
                        0.0
                    };
                    let raw = gap_w * vis.gap_steer_hint() + wf_w * h_steer + portal_foveate;
                    // Proportional turn-speed coupling: keep full sprint (`0.92`) on straight halls
                    // while tightening sharp turning radius by 3x (`0.30` throttle) so narrow 64u
                    // doorways are aligned on the first pass instead of wide donut orbits!
                    let turn_throttle = (1.0 - 0.65 * raw.abs().min(1.0)).max(0.32);
                    d[0] = 0.92 * turn_throttle;
                    d[2] = if raw.abs() < 0.06 {
                        0.0
                    } else {
                        raw.clamp(-0.84, 0.84)
                    };
                }
                // Preemptive fireball sidestep even while exploring!
                if vis.projectile_any() > 0.22 || lmu.proj_threat > 0.22 {
                    d[1] = Self::compute_evasion_strafe(vis, lmu);
                }
                d[4] = use_trigger;
            }
            ACT_NAV_GOAL => {
                // Follow 2-D HexSSP Wavefront path around walls to remembered EXIT / LOCKED_DOOR / KEYCARD!
                // Hold monotonic LMU `turn_commit` during sharp U-turns so ±180° never oscillates.
                // NEVER spin away from our goal portal when staring directly at a sighted EXIT or keyed LOCKED_DOOR!
                let goal_portal_visible = (has_key && vis.locked_door_any() > 0.20) || vis.exit_any() > 0.20;
                if goal_portal_visible {
                    let aim = if vis.exit_any() > 0.20 {
                        vis.exit_aim_err()
                    } else {
                        vis.locked_door_aim_err()
                    };
                    d[0] = if aim.abs() > 0.26 { 0.18 } else if wall_c > 0.78 { 0.48 } else { 0.86 };
                    let raw = 1.30 * aim;
                    d[2] = if raw.abs() < 0.06 { 0.0 } else { raw.clamp(-0.90, 0.90) };
                } else if wall_c > 0.64 || (wall_c > 0.36 && lmu.stall_recent > 0.26) {
                    d[0] = 0.0;
                    d[2] = 0.88 * pivot_sign;
                } else if hipp.goal_turn_hint.abs() > 0.62 {
                    let g_sign = if lmu.turn_commit.abs() > 0.14 {
                        lmu.turn_commit.signum()
                    } else {
                        hipp.goal_turn_hint.signum()
                    };
                    d[0] = if wall_c < 0.42 { 0.28 } else { 0.0 };
                    d[2] = g_sign * 0.88;
                } else {
                    let door_foveate = if vis.interact_door_any(has_key) > 0.25
                        && hipp.non_door_ahead < 0.35
                        && hipp.goal_turn_hint.abs() < 0.45
                    {
                        0.45 * vis.interact_door_aim_err(has_key)
                    } else {
                        0.0
                    };
                    let raw = 0.95 * hipp.goal_turn_hint + 0.40 * vis.gap_steer_hint() + door_foveate;
                    let turn_throttle = (1.0 - 0.65 * raw.abs().min(1.0)).max(0.32);
                    d[0] = (if wall_c < 0.62 { 0.90 } else { 0.36 }) * turn_throttle;
                    d[2] = if raw.abs() < 0.06 {
                        0.0
                    } else {
                        raw.clamp(-0.86, 0.86)
                    };
                }
                if vis.projectile_any() > 0.22 || lmu.proj_threat > 0.22 {
                    d[1] = Self::compute_evasion_strafe(vis, lmu);
                }
                d[4] = use_trigger;
            }
            ACT_COMBAT_ENGAGE => {
                // Parallel Combat: fast foveal snap + velocity-lead + pinpoint LMU tap-fire + active dodge!
                let base_err = vis.enemy_aim_err();
                let lead_err = (base_err + 0.28 * lmu.enemy_vel).clamp(-1.0, 1.0);
                let aim_settled = obs_turn_vel_deg.abs() < 5.5;
                let locked = if lmu.pain_recent > 0.16 {
                    (vis.enemy_fovea() > 0.16 && base_err.abs() < 0.28)
                        || (vis.enemy_inner() > 0.20 && base_err.abs() < 0.22)
                } else {
                    (vis.enemy_fovea() > 0.18 && base_err.abs() < 0.26)
                        || (vis.enemy_inner() > 0.24 && base_err.abs() < 0.20)
                };

                // Tactical distance control: hold steady firing stance at mid-range (never charge blindly
                // past troopers, into nukage pits, or into barrels!), backpedal from melee close threats!
                let wide_fovea_wall = vis.wall[3].min(vis.wall[5]) > 0.72;
                let pillar_blocked = (wall_c > 0.88 && wide_fovea_wall && vis.enemy_fovea() < 0.65)
                    || (wall_c > 0.93 && wide_fovea_wall && lmu.pain_recent < 0.20);
                d[0] = if vis.enemy_fovea() > 0.58 {
                    -0.48
                } else if hipp.place_safety < -0.18 {
                    // Never stand still inside a burning radioactive nukage pit while fighting!
                    if wall_c < 0.52 { 0.72 } else { -0.58 }
                } else if vis.enemy_any() < 0.34 && wall_c < 0.34 && hipp.place_safety > -0.15 {
                    0.24
                } else {
                    0.0
                };
                // Preemptive orthogonal fireball strafe, pillar clear-strafe, & active under-fire dodge
                // toward open space so Imp fireballs & hitscan bursts miss while keeping crosshair locked!
                let ev_strafe = Self::compute_evasion_strafe(vis, lmu);
                d[1] = if ev_strafe.abs() > 0.10 {
                    ev_strafe
                } else if pillar_blocked {
                    if open_l >= open_r { -0.82 } else { 0.82 }
                } else if lmu.pain_recent > 0.14 && hipp.place_safety > -0.18 && open_l.max(open_r) > 0.35 {
                    if open_l >= open_r { -0.56 } else { 0.56 }
                } else {
                    0.0
                };
                d[2] = if locked {
                    (0.95 * lead_err).clamp(-0.55, 0.55)
                } else {
                    (1.45 * lead_err).clamp(-0.95, 0.95)
                };
                // Crisp LMU corollary-discharge tap-fire: ONLY fire when aim is settled (`< 5.5 deg/f`)
                // on target (never waste shots mid-whip!), with faster sustained cycle when dead-center locked!
                let fire_gate = if vis.enemy_fovea() > 0.22 { 0.68 } else { 0.56 };
                d[3] = if locked && aim_settled && !pillar_blocked && lmu.fire_refrac < fire_gate {
                    1.0
                } else {
                    0.0
                };
                // Trigger weapon switch if current weapon runs dry while engaging
                if ammo_norm <= 0.02 {
                    d[5] = 0.95;
                }
            }
            ACT_COMBAT_EVADE => {
                // Tactical evasion: backpedal + strong orthogonal dodge into open cover!
                d[0] = -0.76;
                let ev_strafe = Self::compute_evasion_strafe(vis, lmu);
                d[1] = if ev_strafe.abs() > 0.1 {
                    ev_strafe
                } else if open_l > open_r {
                    -0.78
                } else {
                    0.78
                };
                d[2] = if vis.enemy_any() > 0.20 {
                    (0.65 * vis.enemy_aim_err()).clamp(-0.65, 0.65)
                } else {
                    0.55 * hipp.explore_turn_hint
                };
                if ammo_norm <= 0.02 {
                    d[5] = 0.95;
                }
            }
            ACT_INTERACT_DOOR => {
                // Align cleanly onto unlocked door / switch / unlocked key-door, press ONE non-reversing USE,
                // then hold steady entry heading through initial door rise (~0.35s) before centering through the gap!
                let aim_err = vis.interact_door_aim_err(has_key);
                // Hold strictly steady entry heading through initial door rise AND as long as the
                // closed metal door panel is still physically rising in front of our nose (`wall_c >= 0.72`
                // before `use_locked_check` at t=0.95s) so side door-frames never steer us onto a jamb!
                let initial_door_rise = door_rising
                    && (lmu.use_refractory > 0.44 || (wall_c >= 0.72 && lmu.use_locked_check < 0.22));
                let raw_steer = if initial_door_rise {
                    // First ~350ms right after pressing USE: the door is still physically rising in front of us!
                    // Hold steady entry heading so adjacent open hallways (`gap_steer_hint`) or red skullposts
                    // NEVER steer us past the rising doorway or slide us onto a doorjamb before it opens!
                    if wall_c < 0.48 && vis.door_fovea().max(vis.locked_door_fovea()) < 0.16 {
                        (0.60 * vis.gap_steer_hint()).clamp(-0.45, 0.45)
                    } else if wall_c < 0.72 && has_key && vis.locked_door_any() > 0.24 {
                        // Oblique-angle unlock from ~70u back: gently square onto the rising keyed doorway
                        (0.28 * vis.locked_door_aim_err()).clamp(-0.24, 0.24)
                    } else if wall_c < 0.72 && vis.locked_door_any() < 0.35 && vis.door_any() > 0.22 {
                        (0.45 * vis.door_aim_err()).clamp(-0.32, 0.32)
                    } else {
                        // Nose-contact (`wall_c >= 0.72`) during initial rise: hold strictly dead-straight!
                        0.0
                    }
                } else if door_rising {
                    // Door has had ~0.40s to clear player height: now center briskly through the dark opening!
                    if wall_c < 0.65 {
                        (0.85 * vis.gap_steer_hint()).clamp(-0.65, 0.65)
                    } else if has_key && vis.locked_door_any() > 0.22 {
                        // On a rising keyed locked door, peripheral skullposts stay bright on the
                        // doorjambs — center into the opening optical gap instead of steering into a post!
                        (0.38 * vis.gap_steer_hint()).clamp(-0.36, 0.36)
                    } else if vis.locked_door_any() < 0.35 && vis.door_any() > 0.22 {
                        (0.75 * vis.door_aim_err()).clamp(-0.55, 0.55)
                    } else {
                        (0.20 * vis.gap_steer_hint()).clamp(-0.22, 0.22)
                    }
                } else if wall_c > 0.70 && wall_oblique > 0.24 && aim_err.abs() < 0.18 {
                    // Close oblique glance along a door wall: square perpendicular into the steeper
                    // wall side so DOOM's 64u forward USE ray hits the door linedef cleanly!
                    0.52 * (vis.wall[2] - vis.wall[6]).signum()
                } else {
                    1.35 * aim_err
                };
                // Gently sidestep off a narrow 64u doorjamb ONLY after initial door rise (`!initial_door_rise`),
                // so we never strafe off a centered doorway during the first ~0.35s while it is still rising!
                if door_rising && !initial_door_rise && obs_forward_vel < 1.5 {
                    let inner_open_l = 1.0 - vis.wall[2].min(vis.wall[3]);
                    let inner_open_r = 1.0 - vis.wall[5].min(vis.wall[6]);
                    if (inner_open_l - inner_open_r).abs() > 0.06 {
                        d[1] = if inner_open_l > inner_open_r { -0.78 } else { 0.78 };
                    }
                }
                d[0] = if !door_rising && aim_err.abs() > 0.24 {
                    0.12
                } else if !door_rising && wall_c > 0.70 && wall_oblique > 0.24 {
                    0.22
                } else if !door_rising && wall_c > 0.74 {
                    0.52
                } else {
                    0.88
                };
                d[2] = if raw_steer.abs() < 0.07 {
                    0.0
                } else {
                    raw_steer.clamp(-0.90, 0.90)
                };
                d[4] = use_trigger;
            }
            ACT_INTERACT_EXIT => {
                // Direct EXIT-switch alignment & one-shot USE press (never steered off by gap_steer_hint!)
                let aim_err = vis.exit_aim_err();
                d[0] = if aim_err.abs() > 0.26 { 0.14 } else { 0.86 };
                let raw_steer = 1.28 * aim_err;
                d[2] = if raw_steer.abs() < 0.06 {
                    0.0
                } else {
                    raw_steer.clamp(-0.90, 0.90)
                };
                d[4] = use_trigger;
            }
            ACT_SEEK_PICKUP => {
                // Priority: KEYCARD (when !has_key) > urgent MEDKIT (when wounded) > WEAPON/AMMO > memorized medkit wavefront!
                let chasing_key = !has_key && vis.keycard_any() > 0.20;
                let vis_err = if chasing_key {
                    vis.keycard_aim_err()
                } else if (pfc.seek_medkit > 0.22 && vis.medkit_any() > 0.26)
                    || (vis.medkit_any() >= vis.ammo_weapon_any() && vis.medkit_any() > 0.22)
                {
                    vis.medkit_aim_err()
                } else if vis.ammo_weapon_any() > 0.22 {
                    vis.ammo_weapon_aim_err()
                } else {
                    vis.medkit_aim_err()
                };
                d[0] = if chasing_key && vis_err.abs() > 0.26 {
                    0.34
                } else if wall_c < 0.65 {
                    0.92
                } else {
                    0.28
                };
                let vis_steer = if chasing_key { 1.45 * vis_err } else { 1.18 * vis_err };
                d[2] = if vis_steer.abs() > 0.04 {
                    vis_steer.clamp(-0.88, 0.88)
                } else {
                    hipp.medkit_turn_hint.clamp(-0.88, 0.88)
                };
            }
            ACT_UNHOOK_RECOVER => {
                // Corner-snag reverse-pivot OR unseen-damage crisp monotonic 180° orienting!
                if lmu.pain_recent > 0.20 && lmu.stall_sustained < 0.45 {
                    // If an attacker is already spotted peripherally, snap straight toward them;
                    // otherwise hold strictly monotonic LMU `turn_commit` so open_l/open_r never
                    // flips our 180° whip-around mid-spin!
                    let orient_sign = if vis.enemy_any() > 0.16 && vis.enemy_aim_err().abs() > 0.04 {
                        vis.enemy_aim_err().signum()
                    } else if lmu.turn_commit.abs() > 0.08 {
                        lmu.turn_commit.signum()
                    } else {
                        pivot_sign
                    };
                    d[0] = 0.0;
                    d[2] = 0.96 * orient_sign;
                } else {
                    d[0] = if lmu.stall_sustained > 0.46 { -0.58 } else { -0.25 };
                    d[1] = if open_r > open_l { 0.45 } else { -0.45 };
                    d[2] = 0.90 * pivot_sign;
                }
            }
            _ => {}
        }

        if advance_phase {
            // Stall-gated, homeostatically damped Cerebellar motor-tracking PES error
            let mut cereb_cur = [0.0_f32; NUM_MOTOR_CHANNELS];
            backend.download_vec(&self.cereb_filt, &mut cereb_cur)?;

            let obs_fwd_norm = (obs_forward_vel / 14.0).clamp(-1.0, 1.0);
            let obs_turn_norm = (obs_turn_vel_deg / MAX_TURN_DEG).clamp(-1.0, 1.0);
            let mut err = [0.0_f32; NUM_MOTOR_CHANNELS];
            if lmu.stall_recent < 0.22 {
                err[0] = (obs_fwd_norm - self.prev_desired[0] + 0.25 * cereb_cur[0]).clamp(-0.8, 0.8);
                err[2] = (obs_turn_norm - self.prev_desired[2] + 0.25 * cereb_cur[2]).clamp(-0.8, 0.8);
            } else {
                for ch in 0..NUM_MOTOR_CHANNELS {
                    err[ch] = (0.40 * cereb_cur[ch]).clamp(-0.8, 0.8);
                }
            }
            backend.upload_vec(&mut self.cereb_err, &err)?;
        }

        self.prev_desired = d;
        backend.upload_vec(&mut self.desired_in, &d)?;
        Ok(())
    }

    pub fn step_tick(&mut self, backend: &B, dt: f32) -> Result<()> {
        backend.encode_lif_and_decode(&mut self.cerebellum, &self.desired_in, &mut self.cereb_dec, dt)?;
        backend.lowpass_step(&mut self.cereb_filt, &self.cereb_dec, 0.015, dt)?;
        backend.pes_update_inplace(&mut self.cerebellum, &self.cereb_err, self.cereb_lr, dt)?;

        // Motor cortex input = desired_in + 0.18 * cerebellar_correction
        backend.axpby_vec(&mut self.motor_in, 1.0, &self.desired_in, 0.0)?;
        backend.axpby_vec(&mut self.motor_in, 0.18, &self.cereb_filt, 1.0)?;

        backend.encode_lif_and_decode(&mut self.motor_cortex, &self.motor_in, &mut self.motor_dec, dt)?;
        backend.lowpass_step(&mut self.motor_filt, &self.motor_dec, 0.014, dt)?;
        Ok(())
    }

    pub fn take_frame_telemetry(&mut self, backend: &B) -> Result<u64> {
        let s1 = backend.take_slab_spikes(&mut self.cerebellum)?;
        let s2 = backend.take_slab_spikes(&mut self.motor_cortex)?;
        self.last_pes_delta = backend.take_slab_pes_delta(&mut self.cerebellum)?;
        Ok(s1 + s2)
    }

    pub fn readout_cmd(&mut self, backend: &B, selected_action: usize) -> Result<MotorCmd> {
        let mut m = [0.0_f32; NUM_MOTOR_CHANNELS];
        backend.download_vec(&self.motor_filt, &mut m)?;
        let raw_fwd = m[0].clamp(-1.0, 1.0);
        let raw_strf = m[1].clamp(-1.0, 1.0);
        let raw_turn = (m[2].clamp(-1.0, 1.0)) * MAX_TURN_DEG;

        // Neuromuscular effector inertia & bounded angular acceleration
        self.smooth_cmd[0] = 0.50 * self.smooth_cmd[0] + 0.50 * raw_fwd;
        self.smooth_cmd[1] = 0.45 * self.smooth_cmd[1] + 0.55 * raw_strf;
        let filtered_turn = 0.48 * self.smooth_cmd[2] + 0.52 * raw_turn;
        let turn_step = (filtered_turn - self.smooth_cmd[2]).clamp(-MAX_TURN_ACCEL_DEG, MAX_TURN_ACCEL_DEG);
        self.smooth_cmd[2] = (self.smooth_cmd[2] + turn_step).clamp(-MAX_TURN_DEG, MAX_TURN_DEG);
        let clean_turn = if self.smooth_cmd[2].abs() < 0.30 && raw_turn.abs() < 0.30 {
            0.0
        } else {
            self.smooth_cmd[2]
        };

        Ok(MotorCmd {
            move_forward: self.smooth_cmd[0],
            strafe: self.smooth_cmd[1],
            turn_delta_deg: clean_turn,
            attack: m[3] > 0.45,
            use_action: m[4] > 0.45,
            weapon_switch: m[5] > 0.45,
            selected_action,
        })
    }

    pub fn last_desired_fwd(&self) -> f32 {
        self.prev_desired[0]
    }

    pub fn dump_state(&self, backend: &B) -> Result<(SlabMutableState, SlabMutableState)> {
        Ok((
            backend.dump_slab_state(&self.cerebellum)?,
            backend.dump_slab_state(&self.motor_cortex)?,
        ))
    }

    pub fn load_state(
        &mut self,
        backend: &B,
        cereb: &SlabMutableState,
        motor: &SlabMutableState,
    ) -> Result<()> {
        backend.load_slab_state(&mut self.cerebellum, cereb)?;
        backend.load_slab_state(&mut self.motor_cortex, motor)?;
        Ok(())
    }

    pub fn dump_synapse_memories(&self, backend: &B) -> Result<Vec<(String, Vec<f32>)>> {
        let mut out = Vec::with_capacity(4);
        let mut cf = vec![0.0_f32; backend.vec_len(&self.cereb_filt)];
        backend.download_vec(&self.cereb_filt, &mut cf)?;
        out.push(("motor.syn.cereb".into(), cf));
        let mut mf = vec![0.0_f32; backend.vec_len(&self.motor_filt)];
        backend.download_vec(&self.motor_filt, &mut mf)?;
        out.push(("motor.syn.cortex".into(), mf));
        out.push(("motor.prev_desired".into(), self.prev_desired.to_vec()));
        out.push(("motor.smooth_cmd".into(), self.smooth_cmd.to_vec()));
        Ok(out)
    }

    pub fn load_synapse_memories(
        &mut self,
        backend: &B,
        mems: &std::collections::HashMap<String, Vec<f32>>,
    ) -> Result<()> {
        if let Some(v) = mems.get("motor.syn.cereb") {
            backend.upload_vec(&mut self.cereb_filt, v)?;
        }
        if let Some(v) = mems.get("motor.syn.cortex") {
            backend.upload_vec(&mut self.motor_filt, v)?;
        }
        if let Some(v) = mems.get("motor.prev_desired") {
            if v.len() == self.prev_desired.len() {
                self.prev_desired.copy_from_slice(v);
            }
        }
        if let Some(v) = mems.get("motor.smooth_cmd") {
            if v.len() == self.smooth_cmd.len() {
                self.smooth_cmd.copy_from_slice(v);
            }
        }
        Ok(())
    }
}
