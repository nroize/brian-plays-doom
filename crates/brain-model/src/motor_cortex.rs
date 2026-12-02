//! Cerebellum (stall-gated online PES motor-error compensator) & Motor Cortex (spiking continuous DOOM controls).
//!
//! Features:
//! - Foveated continuous oculomotor/head yaw (`±16°/frame`) for sub-degree crosshair servoing
//! - Crosshair-locked firing (only pulls trigger when target is locked inside the `±6°` fovea!)
//! - 5-column doorway/gap-seeking corridor steering
//! - Stall-gated, homeostatically damped Cerebellum PES so wall collisions NEVER jam forward thrust!

use crate::basal_ganglia::BgDecision;
use crate::config::{ScaleConfig, NUM_MOTOR_CHANNELS};
use crate::hippocampus::HippocampusCues;
use crate::visual_cortex::VisualFeatures;
use nef_core::{ComputeBackend, Result, SlabMutableState};
use serde::{Deserialize, Serialize};

/// Continuous + discrete DOOM motor command decoded from the spiking Motor Cortex.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct MotorCmd {
    /// Forward/backward velocity in `[-1.0, 1.0]`
    pub move_forward: f32,
    /// Strafe right/left in `[-1.0, 1.0]`
    pub strafe: f32,
    /// Turn delta in degrees (`+` = turn left, `-` = turn right)
    pub turn_delta_deg: f32,
    /// Fire weapon trigger
    pub attack: bool,
    /// Use / open door trigger
    pub use_action: bool,
    /// Winning Basal Ganglia macro-action index (`0..10`)
    pub selected_action: usize,
}

const MAX_TURN_DEG: f32 = 9.5;
const MAX_TURN_ACCEL_DEG: f32 = 4.0;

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
    use_pulse_phase: u32,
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
            use_pulse_phase: 0,
            last_pes_delta: 0.0,
        })
    }

    pub fn reset_episode_synapses(&mut self, backend: &B) -> Result<()> {
        backend.zero_vec(&mut self.cereb_filt)?;
        backend.zero_vec(&mut self.motor_filt)?;
        self.prev_desired = [0.0; NUM_MOTOR_CHANNELS];
        self.smooth_cmd = [0.0; 3];
        self.use_pulse_phase = 0;
        Ok(())
    }

    /// Translate Basal Ganglia WTA action + 5-column foveated visual/hippocampal cues into
    /// desired continuous motor targets & stall-gated Cerebellar motor-tracking PES error.
    #[allow(clippy::too_many_arguments)]
    pub fn update_frame_inputs(
        &mut self,
        backend: &B,
        bg: &BgDecision,
        vis: &VisualFeatures,
        hipp: &HippocampusCues,
        obs_forward_vel: f32,
        obs_turn_vel_deg: f32,
        stall_level: f32,
        advance_phase: bool,
    ) -> Result<()> {
        // Channel mapping: [0: fwd, 1: strafe, 2: turn (+left/-right), 3: attack, 4: use]
        if advance_phase {
            self.use_pulse_phase = self.use_pulse_phase.wrapping_add(1);
        }
        // DOOM's BT_USE is edge-triggered: pulsing ON/OFF ensures doors, switches & exits trigger cleanly!
        let use_pulse = if (self.use_pulse_phase % 4) < 2 { 1.0 } else { 0.0 };

        let mut d = [0.0_f32; NUM_MOTOR_CHANNELS];
        match bg.selected_action {
            0 => {
                // EXPLORE_FWD: cruise forward smoothly down corridors; deadzone eliminates hallway wobble!
                let frontier_w = if hipp.novelty < 0.45 { 0.48 } else { 0.24 };
                let raw_steer = 0.62 * vis.gap_steer_hint() + frontier_w * hipp.explore_turn_hint;
                d[0] = 0.92;
                d[2] = if raw_steer.abs() < 0.08 {
                    0.0
                } else {
                    raw_steer.clamp(-0.70, 0.70)
                };
                d[4] = if vis.wall_center() > 0.56 || vis.door_fovea() > 0.38 {
                    0.90 * use_pulse
                } else {
                    0.0
                };
            }
            1 => {
                // TURN_LEFT: decisive in-place pivot left (NEVER jams into wall!)
                d[0] = if vis.wall_center() > 0.42 || stall_level > 0.20 { 0.0 } else { 0.25 };
                d[2] = 0.88;
            }
            2 => {
                // TURN_RIGHT: decisive in-place pivot right
                d[0] = if vis.wall_center() > 0.42 || stall_level > 0.20 { 0.0 } else { 0.25 };
                d[2] = -0.88;
            }
            3 => {
                // STRAFE_LEFT
                d[0] = 0.15;
                d[1] = -0.88;
                d[2] = (1.15 * vis.enemy_aim_err()).clamp(-0.80, 0.80);
            }
            4 => {
                // STRAFE_RIGHT
                d[0] = 0.15;
                d[1] = 0.88;
                d[2] = (1.15 * vis.enemy_aim_err()).clamp(-0.80, 0.80);
            }
            5 => {
                // ENGAGE_FIRE: Rostral Superior Colliculus fixation lock + smooth saccadic acquisition!
                let aim_err = vis.enemy_aim_err();
                // NEVER fire blindly into empty space between flanking enemies — require true fovea lock!
                let locked = vis.enemy_fovea() > 0.20;
                // Hold steady while locking onto target; advance gently once locked on target
                d[0] = if locked && vis.wall_center() < 0.44 && vis.enemy_fovea() < 0.68 {
                    0.46
                } else {
                    0.0
                };
                // Deliberate, smooth lateral dodge-strafing (0.8s cadence) while locked on target!
                let open_l = 1.0 - vis.wall_left();
                let open_r = 1.0 - vis.wall_right();
                let dodge_dir = if ((self.use_pulse_phase / 28) & 1) == 0 { 1.0 } else { -1.0 };
                if locked && open_l.max(open_r) > 0.35 {
                    d[1] = if dodge_dir > 0.0 && open_r > 0.35 {
                        0.68
                    } else if open_l > 0.35 {
                        -0.68
                    } else {
                        0.0
                    };
                }
                // Rock-steady crosshair hold when locked; smooth controlled slew when acquiring!
                d[2] = if locked {
                    (0.70 * aim_err).clamp(-0.35, 0.35)
                } else {
                    (1.00 * aim_err).clamp(-0.92, 0.92)
                };
                // ONLY pull the trigger when target is actually on the ±6° crosshair fovea!
                d[3] = if locked { 1.0 } else { 0.0 };
            }
            6 => {
                // SEEK_MEDKIT / ARMOR / KEYCARD: steer directly onto sighted or memorized pickup!
                d[0] = if vis.wall_center() < 0.62 { 0.92 } else { 0.20 };
                let med_err = vis.medkit_aim_err();
                let key_err = vis.ammo_key_aim_err();
                let vis_steer = 1.15 * (if vis.medkit_any() >= vis.ammo_key_any() { med_err } else { key_err });
                d[2] = if vis_steer.abs() > 0.04 {
                    vis_steer.clamp(-0.88, 0.88)
                } else {
                    hipp.medkit_turn_hint.clamp(-0.88, 0.88)
                };
            }
            7 => {
                // RETREAT_DODGE
                d[0] = -0.78;
                d[1] = if vis.wall_left() < vis.wall_right() { -0.65 } else { 0.65 };
                d[2] = if vis.enemy_aim_err() > 0.0 { -0.50 } else { 0.50 };
            }
            8 => {
                // INTERACT_USE: steer straight onto physical door/switch/exit, close distance, and pulse USE!
                let steer = if vis.exit_any() > 0.28 {
                    1.25 * vis.exit_aim_err()
                } else {
                    1.25 * vis.door_aim_err()
                };
                d[0] = if vis.wall_center() < 0.72 { 0.82 } else { 0.15 };
                d[2] = steer.clamp(-0.85, 0.85);
                d[4] = 0.95 * use_pulse;
            }
            9 => {
                // NAVIGATE_GOAL: follow PFC-gated Hippocampus SSP unbinding toward locked door / exit / key!
                d[0] = if vis.wall_center() < 0.58 { 0.88 } else { 0.15 };
                d[2] = (1.10 * hipp.goal_turn_hint + 0.40 * vis.gap_steer_hint()).clamp(-0.90, 0.90);
                d[4] = if vis.wall_center() > 0.58 { 0.90 * use_pulse } else { 0.0 };
            }
            _ => {}
        }

        if advance_phase {
            // Stall-gated, homeostatically damped Cerebellar motor-tracking PES error:
            // NEVER integrate forward tracking error during wall collision (prevents jamming into walls!)
            let mut cereb_cur = [0.0_f32; NUM_MOTOR_CHANNELS];
            backend.download_vec(&self.cereb_filt, &mut cereb_cur)?;

            let obs_fwd_norm = (obs_forward_vel / 14.0).clamp(-1.0, 1.0);
            let obs_turn_norm = (obs_turn_vel_deg / MAX_TURN_DEG).clamp(-1.0, 1.0);
            let mut err = [0.0_f32; NUM_MOTOR_CHANNELS];
            if stall_level < 0.15 {
                err[0] = (obs_fwd_norm - self.prev_desired[0] + 0.25 * cereb_cur[0]).clamp(-0.8, 0.8);
                err[2] = (obs_turn_norm - self.prev_desired[2] + 0.25 * cereb_cur[2]).clamp(-0.8, 0.8);
            } else {
                // While stalled against a wall, gently decay cerebellar bias back to 0!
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
        // Cerebellum adaptive forward/error compensation + live PES update
        backend.encode_lif_and_decode(
            &mut self.cerebellum,
            &self.desired_in,
            &mut self.cereb_dec,
            dt,
        )?;
        backend.lowpass_step(&mut self.cereb_filt, &self.cereb_dec, 0.015, dt)?;
        backend.pes_update_inplace(
            &mut self.cerebellum,
            &self.cereb_err,
            self.cereb_lr,
            dt,
        )?;

        // Motor cortex input = desired_in + 0.18 * cerebellar_correction (assistive, never overrides turn!)
        backend.axpby_vec(&mut self.motor_in, 1.0, &self.desired_in, 0.0)?;
        backend.axpby_vec(&mut self.motor_in, 0.18, &self.cereb_filt, 1.0)?;

        backend.encode_lif_and_decode(
            &mut self.motor_cortex,
            &self.motor_in,
            &mut self.motor_dec,
            dt,
        )?;
        backend.lowpass_step(&mut self.motor_filt, &self.motor_dec, 0.014, dt)?;
        Ok(())
    }

    /// Collect and reset spikes and Cerebellar PES delta once per DOOM frame.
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

        // Neuromuscular effector inertia & bounded angular acceleration:
        // prevents single-frame camera whiplash while keeping aiming & triggers crisp!
        self.smooth_cmd[0] = 0.52 * self.smooth_cmd[0] + 0.48 * raw_fwd;
        self.smooth_cmd[1] = 0.52 * self.smooth_cmd[1] + 0.48 * raw_strf;
        let filtered_turn = 0.50 * self.smooth_cmd[2] + 0.50 * raw_turn;
        let turn_step = (filtered_turn - self.smooth_cmd[2]).clamp(-MAX_TURN_ACCEL_DEG, MAX_TURN_ACCEL_DEG);
        self.smooth_cmd[2] = (self.smooth_cmd[2] + turn_step).clamp(-MAX_TURN_DEG, MAX_TURN_DEG);
        let clean_turn = if self.smooth_cmd[2].abs() < 0.35 && raw_turn.abs() < 0.35 {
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
            selected_action,
        })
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
        let mut out = Vec::with_capacity(3);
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
