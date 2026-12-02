//! Cerebellum (online PES motor-error compensator) & Motor Cortex (spiking continuous DOOM controls).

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
    use_pulse_phase: u32,
    pub last_pes_delta: f32,
}

impl<B: ComputeBackend> MotorCerebellum<B> {
    pub fn new(backend: &B, cfg: &ScaleConfig) -> Result<Self> {
        let (cereb_spec, motor_spec) = cfg.motor_specs();
        let cereb_lr = match cereb_spec.plastic {
            nef_core::PlasticMode::Pes { learning_rate, .. } => learning_rate,
            _ => 5e-4,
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
            use_pulse_phase: 0,
            last_pes_delta: 0.0,
        })
    }

    /// Translate Basal Ganglia WTA action + visual/hippocampal aiming cues into desired motor
    /// targets and compute cerebellar sensory-motor prediction error from observed odometry.
    pub fn update_frame_inputs(
        &mut self,
        backend: &B,
        bg: &BgDecision,
        vis: &VisualFeatures,
        hipp: &HippocampusCues,
        obs_forward_vel: f32,
        obs_turn_vel_deg: f32,
    ) -> Result<()> {
        // Channel mapping: [0: fwd, 1: strafe, 2: turn (+left/-right), 3: attack, 4: use]
        self.use_pulse_phase = self.use_pulse_phase.wrapping_add(1);
        // DOOM's BT_USE is edge-triggered: pulsing ON/OFF ensures doors, switches & exits always fire!
        let use_pulse = if (self.use_pulse_phase % 4) < 2 { 1.0 } else { 0.0 };

        let mut d = [0.0_f32; NUM_MOTOR_CHANNELS];
        match bg.selected_action {
            0 => {
                // EXPLORE_FWD: cruise forward while smoothly steering toward open doorways & novel regions
                d[0] = 0.90;
                d[2] = (0.65 * (vis.wall_right - vis.wall_left) + 0.35 * hipp.explore_turn_hint)
                    .clamp(-0.75, 0.75);
                d[4] = if vis.wall_center > 0.56 || vis.door_switch_center > 0.25 {
                    0.90 * use_pulse
                } else {
                    0.0
                };
            }
            1 => {
                // TURN_LEFT: decisive pivot left (slow forward crawl only if path is somewhat open)
                d[0] = if vis.wall_center > 0.45 { 0.0 } else { 0.25 };
                d[2] = 0.92;
            }
            2 => {
                // TURN_RIGHT: decisive pivot right
                d[0] = if vis.wall_center > 0.45 { 0.0 } else { 0.25 };
                d[2] = -0.92;
            }
            3 => {
                // STRAFE_LEFT
                d[0] = 0.20;
                d[1] = -0.85;
                d[2] = (1.1 * (vis.enemy_left - vis.enemy_right)).clamp(-0.7, 0.7);
            }
            4 => {
                // STRAFE_RIGHT
                d[0] = 0.20;
                d[1] = 0.85;
                d[2] = (1.1 * (vis.enemy_left - vis.enemy_right)).clamp(-0.7, 0.7);
            }
            5 => {
                // ENGAGE_FIRE: push briskly down open corridors while tracking target & firing continuously!
                d[0] = if vis.wall_center < 0.56 { 0.72 } else { 0.0 };
                d[2] = (1.55 * (vis.enemy_left - vis.enemy_right)).clamp(-0.90, 0.90);
                d[3] = 1.0;
            }
            6 => {
                // SEEK_MEDKIT / ARMOR / KEYCARD: drive directly toward sighted or memorized pickup!
                d[0] = 0.92;
                let med_steer = vis.medkit_left - vis.medkit_right;
                let key_steer = vis.ammo_key_left - vis.ammo_key_right;
                let vis_steer = 1.25 * (if med_steer.abs() >= key_steer.abs() { med_steer } else { key_steer });
                d[2] = if vis_steer.abs() > 0.05 {
                    vis_steer.clamp(-0.85, 0.85)
                } else {
                    hipp.medkit_turn_hint.clamp(-0.85, 0.85)
                };
            }
            7 => {
                // RETREAT_DODGE
                d[0] = -0.75;
                d[1] = if vis.wall_left < vis.wall_right { -0.6 } else { 0.6 };
                d[2] = if vis.enemy_left > vis.enemy_right { -0.5 } else { 0.5 };
            }
            8 => {
                // INTERACT_USE: steer directly onto door/switch/exit, close distance, and pulse USE!
                let exit_any = vis.exit_goal_left.max(vis.exit_goal_center).max(vis.exit_goal_right);
                let steer = if exit_any > 0.22 {
                    1.35 * (vis.exit_goal_left - vis.exit_goal_right)
                } else {
                    1.35 * (vis.door_switch_left - vis.door_switch_right)
                };
                d[0] = 0.82;
                d[2] = steer.clamp(-0.85, 0.85);
                d[4] = 0.95 * use_pulse;
            }
            9 => {
                // NAVIGATE_GOAL: follow PFC-gated Hippocampus SSP unbinding toward locked door / exit / key!
                d[0] = if vis.wall_center < 0.62 { 0.88 } else { 0.20 };
                d[2] = (1.15 * hipp.goal_turn_hint + 0.35 * (vis.wall_right - vis.wall_left))
                    .clamp(-0.90, 0.90);
                d[4] = if vis.wall_center > 0.65 { 0.90 * use_pulse } else { 0.0 };
            }
            _ => {}
        }

        // Compute cerebellar motor tracking error (observed velocity vs desired)
        let obs_fwd_norm = (obs_forward_vel / 12.0).clamp(-1.0, 1.0);
        let obs_turn_norm = (obs_turn_vel_deg / 12.0).clamp(-1.0, 1.0);
        let mut err = [0.0_f32; NUM_MOTOR_CHANNELS];
        err[0] = (obs_fwd_norm - self.prev_desired[0]).clamp(-1.0, 1.0);
        err[2] = (obs_turn_norm - self.prev_desired[2]).clamp(-1.0, 1.0);

        self.prev_desired = d;
        backend.upload_vec(&mut self.desired_in, &d)?;
        backend.upload_vec(&mut self.cereb_err, &err)?;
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

        // Motor cortex input = desired_in + 0.35 * cerebellar_correction
        backend.axpby_vec(&mut self.motor_in, 1.0, &self.desired_in, 0.0)?;
        backend.axpby_vec(&mut self.motor_in, 0.35, &self.cereb_filt, 1.0)?;

        backend.encode_lif_and_decode(
            &mut self.motor_cortex,
            &self.motor_in,
            &mut self.motor_dec,
            dt,
        )?;
        backend.lowpass_step(&mut self.motor_filt, &self.motor_dec, 0.01, dt)?;
        Ok(())
    }

    /// Collect and reset spikes and Cerebellar PES delta once per DOOM frame.
    pub fn take_frame_telemetry(&mut self, backend: &B) -> Result<u64> {
        let s1 = backend.take_slab_spikes(&mut self.cerebellum)?;
        let s2 = backend.take_slab_spikes(&mut self.motor_cortex)?;
        self.last_pes_delta = backend.take_slab_pes_delta(&mut self.cerebellum)?;
        Ok(s1 + s2)
    }

    pub fn readout_cmd(&self, backend: &B, selected_action: usize) -> Result<MotorCmd> {
        let mut m = [0.0_f32; NUM_MOTOR_CHANNELS];
        backend.download_vec(&self.motor_filt, &mut m)?;
        Ok(MotorCmd {
            move_forward: m[0].clamp(-1.0, 1.0),
            strafe: m[1].clamp(-1.0, 1.0),
            turn_delta_deg: (m[2].clamp(-1.0, 1.0)) * 12.0,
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
        Ok(())
    }
}
