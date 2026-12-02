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
    /// Winning Basal Ganglia macro-action index (`0..8`)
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
        let mut d = [0.0_f32; NUM_MOTOR_CHANNELS];
        match bg.selected_action {
            0 => {
                // EXPLORE_FWD
                d[0] = 0.85;
                d[2] = (0.35 * (vis.wall_right - vis.wall_left) + 0.30 * hipp.explore_turn_hint)
                    .clamp(-0.6, 0.6);
                d[4] = if vis.wall_center > 0.72 { 0.8 } else { 0.0 };
            }
            1 => {
                // TURN_LEFT
                d[0] = 0.25;
                d[2] = 0.80;
            }
            2 => {
                // TURN_RIGHT
                d[0] = 0.25;
                d[2] = -0.80;
            }
            3 => {
                // STRAFE_LEFT
                d[0] = 0.20;
                d[1] = -0.85;
                d[2] = (vis.enemy_left - vis.enemy_right).clamp(-0.5, 0.5);
            }
            4 => {
                // STRAFE_RIGHT
                d[0] = 0.20;
                d[1] = 0.85;
                d[2] = (vis.enemy_left - vis.enemy_right).clamp(-0.5, 0.5);
            }
            5 => {
                // ENGAGE_FIRE
                d[0] = 0.15;
                d[2] = (vis.enemy_left - vis.enemy_right).clamp(-0.7, 0.7);
                d[3] = 0.95;
            }
            6 => {
                // SEEK_MEDKIT
                d[0] = 0.80;
                let vis_steer = vis.medkit_left - vis.medkit_right;
                d[2] = if vis_steer.abs() > 0.05 {
                    vis_steer.clamp(-0.8, 0.8)
                } else {
                    hipp.medkit_turn_hint.clamp(-0.8, 0.8)
                };
            }
            7 => {
                // RETREAT_DODGE
                d[0] = -0.75;
                d[1] = if vis.wall_left < vis.wall_right { -0.6 } else { 0.6 };
                d[2] = if vis.enemy_left > vis.enemy_right { -0.5 } else { 0.5 };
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

    pub fn step_tick(&mut self, backend: &B, dt: f32) -> Result<u64> {
        let mut spikes = 0u64;

        // Cerebellum adaptive forward/error compensation + live PES update
        spikes += backend.encode_lif_and_decode(
            &mut self.cerebellum,
            &self.desired_in,
            &mut self.cereb_dec,
            dt,
        )?;
        backend.lowpass_step(&mut self.cereb_filt, &self.cereb_dec, 0.015, dt)?;
        self.last_pes_delta = backend.pes_update_inplace(
            &mut self.cerebellum,
            &self.cereb_err,
            self.cereb_lr,
            dt,
        )?;

        // Motor cortex input = desired_in + 0.35 * cerebellar_correction
        backend.axpby_vec(&mut self.motor_in, 1.0, &self.desired_in, 0.0)?;
        backend.axpby_vec(&mut self.motor_in, 0.35, &self.cereb_filt, 1.0)?;

        spikes += backend.encode_lif_and_decode(
            &mut self.motor_cortex,
            &self.motor_in,
            &mut self.motor_dec,
            dt,
        )?;
        backend.lowpass_step(&mut self.motor_filt, &self.motor_dec, 0.01, dt)?;
        Ok(spikes)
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
