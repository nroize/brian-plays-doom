//! Direct `EpropPolicy` Neuromuscular Motor Cortex & Optional Cerebellar PES (`motor_cortex.rs`).
//!
//! 100% HARNESS-FREE (`Phase 3.2`):
//!   - The entire ~500-line legacy 8-option `match bg.selected_action` controller has been deleted.
//!   - Executes ONLY direct 6-channel `EpropPolicy` continuous/discrete commands:
//!       `[fwd, strafe, turn_4tic_deg / 4.0, attack, use_pulse_subtic0, weapon_switch_pulse_subtic0]`
//!   - Applies the exact `smooth_cmd` neuromuscular EMA filter matching `python/doom_spaun/vec_env.py`
//!     bit-for-bit (`0.50/0.50` fwd, `0.45/0.55` strafe, `0.48/0.52` turn, `MAX_TURN_ACCEL_DEG = 4.2`,
//!     `MAX_TURN_DEG = 9.5`, deadzone `0.30`).
//!   - Optional Cerebellar PES motor smoothing defaults to `cereb_pes_gain = 0.0` in primary parity
//!     eval (enable `±10%` via `cereb_pes_gain = 0.10` strictly in explicit A/B ablation, `R2-5`).

use crate::config::{ScaleConfig, NUM_MOTOR_CHANNELS};
use crate::eprop_policy::EpropActionOut;
use nef_core::{ComputeBackend, Result, SlabMutableState};
use serde::{Deserialize, Serialize};

/// Continuous + discrete DOOM motor command emitted at 35 Hz.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct MotorCmd {
    /// Forward/backward velocity in `[-1.0, 1.0]`
    pub move_forward: f32,
    /// Strafe right/left in `[-1.0, 1.0]` (`+` right, `-` left)
    pub strafe: f32,
    /// Per-tic turn delta in degrees (`+` = turn left, `-` = turn right)
    pub turn_delta_deg: f32,
    /// Fire weapon trigger
    pub attack: bool,
    /// Rising-edge USE trigger (pulsed strictly on `frame % 4 == 0`!)
    pub use_action: bool,
    /// Rising-edge weapon switch trigger (pulsed strictly on `frame % 4 == 0`!)
    #[serde(default)]
    pub weapon_switch: bool,
    /// Telemetry-only action channel index (no control semantics)
    pub selected_action: usize,
}

pub const MAX_TURN_DEG: f32 = 9.5;
pub const MAX_TURN_ACCEL_DEG: f32 = 4.2;

pub struct MotorCerebellum<B: ComputeBackend> {
    pub cerebellum: B::SlabHandle,
    pub motor_cortex: B::SlabHandle,
    cereb_lr: f32,

    desired_in: B::VecBuf,
    cereb_dec: B::VecBuf,
    cereb_err: B::VecBuf,
    motor_in: B::VecBuf,
    motor_dec: B::VecBuf,

    /// Neuromuscular inertia state `[smooth_fwd, smooth_str, smooth_turn]` (exact match to `vec_env.py`!)
    pub smooth_cmd: [f32; 3],
    /// Bounded Cerebellar PES blend gain (`0.0` default for exact parity; `0.10` for A/B ablation).
    pub cereb_pes_gain: f32,
    pub last_pes_delta: f32,
    last_desired_fwd: f32,
    last_desired_turn: f32,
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
            cereb_err: a()?,
            motor_in: a()?,
            motor_dec: a()?,
            smooth_cmd: [0.0; 3],
            cereb_pes_gain: 0.0,
            last_pes_delta: 0.0,
            last_desired_fwd: 0.0,
            last_desired_turn: 0.0,
        })
    }

    pub fn reset_episode_synapses(&mut self, backend: &B) -> Result<()> {
        backend.zero_vec(&mut self.desired_in)?;
        backend.zero_vec(&mut self.cereb_dec)?;
        backend.zero_vec(&mut self.cereb_err)?;
        backend.zero_vec(&mut self.motor_in)?;
        backend.zero_vec(&mut self.motor_dec)?;
        self.smooth_cmd = [0.0; 3];
        self.last_pes_delta = 0.0;
        self.last_desired_fwd = 0.0;
        self.last_desired_turn = 0.0;
        Ok(())
    }

    /// Upload direct 6-channel `EpropPolicy` motor command into spiking Cerebellum & Motor Cortex slabs.
    pub fn update_from_eprop(
        &mut self,
        backend: &B,
        eprop: &EpropActionOut,
        obs_forward_vel: f32,
        obs_turn_vel_deg: f32,
        pulse_edge_buttons: bool,
    ) -> Result<()> {
        let raw_fwd = eprop.move_forward.clamp(-1.0, 1.0);
        let raw_str = eprop.strafe.clamp(-1.0, 1.0);
        let target_turn_tic = (eprop.turn_4tic_deg / 4.0).clamp(-MAX_TURN_DEG, MAX_TURN_DEG);
        let desired = [
            raw_fwd,
            raw_str,
            target_turn_tic / MAX_TURN_DEG,
            if eprop.attack { 1.0 } else { 0.0 },
            if pulse_edge_buttons && eprop.use_action { 1.0 } else { 0.0 },
            if pulse_edge_buttons && eprop.weapon_switch { 1.0 } else { 0.0 },
        ];
        backend.upload_vec(&mut self.desired_in, &desired)?;
        backend.upload_vec(&mut self.motor_in, &desired)?;

        // Online Cerebellar PES error (only active when `cereb_pes_gain > 0.0`)
        let err = if self.cereb_pes_gain > 0.0 {
            let fwd_err = (obs_forward_vel / 12.0).clamp(-1.0, 1.0) - self.last_desired_fwd;
            let turn_err = (obs_turn_vel_deg / MAX_TURN_DEG).clamp(-1.0, 1.0) - self.last_desired_turn;
            [fwd_err, 0.0, turn_err, 0.0, 0.0, 0.0]
        } else {
            [0.0; NUM_MOTOR_CHANNELS]
        };
        backend.upload_vec(&mut self.cereb_err, &err)?;
        self.last_desired_fwd = raw_fwd;
        self.last_desired_turn = target_turn_tic / MAX_TURN_DEG;
        Ok(())
    }

    pub fn step_tick(&mut self, backend: &B, dt: f32) -> Result<()> {
        backend.encode_lif_and_decode(&mut self.cerebellum, &self.desired_in, &mut self.cereb_dec, dt)?;
        if self.cereb_pes_gain > 0.0 {
            backend.pes_update_inplace(&mut self.cerebellum, &self.cereb_err, self.cereb_lr, dt)?;
        }
        backend.encode_lif_and_decode(&mut self.motor_cortex, &self.motor_in, &mut self.motor_dec, dt)?;
        Ok(())
    }

    pub fn take_frame_telemetry(&mut self, backend: &B) -> Result<u64> {
        let mut spikes = 0u64;
        spikes += backend.take_slab_spikes(&mut self.cerebellum)?;
        spikes += backend.take_slab_spikes(&mut self.motor_cortex)?;
        self.last_pes_delta = backend.take_slab_pes_delta(&mut self.cerebellum)?;
        Ok(spikes)
    }

    /// Compute the exact 35 Hz DOOM motor command with `vec_env.py`-matched neuromuscular inertia
    /// and optional bounded Cerebellar PES (`±10%` only when `cereb_pes_gain > 0.0`).
    pub fn compute_cmd(
        &mut self,
        backend: &B,
        eprop: &EpropActionOut,
        pulse_edge_buttons: bool,
        selected_action: usize,
    ) -> Result<MotorCmd> {
        let mut raw_fwd = eprop.move_forward.clamp(-1.0, 1.0);
        let mut raw_str = eprop.strafe.clamp(-1.0, 1.0);
        let mut target_turn_tic = (eprop.turn_4tic_deg / 4.0).clamp(-MAX_TURN_DEG, MAX_TURN_DEG);

        if self.cereb_pes_gain > 0.0 {
            let mut c_out = [0.0_f32; NUM_MOTOR_CHANNELS];
            backend.download_vec(&self.cereb_dec, &mut c_out)?;
            let g = self.cereb_pes_gain.clamp(0.0, 0.10);
            raw_fwd = (raw_fwd + (c_out[0] * g).clamp(-0.10, 0.10)).clamp(-1.0, 1.0);
            raw_str = (raw_str + (c_out[1] * g).clamp(-0.10, 0.10)).clamp(-1.0, 1.0);
            target_turn_tic = (target_turn_tic + (c_out[2] * MAX_TURN_DEG * g).clamp(-0.95, 0.95))
                .clamp(-MAX_TURN_DEG, MAX_TURN_DEG);
        }

        // Exact `vec_env.py:648-655` neuromuscular EMA inertia!
        self.smooth_cmd[0] = 0.50 * self.smooth_cmd[0] + 0.50 * raw_fwd;
        self.smooth_cmd[1] = 0.45 * self.smooth_cmd[1] + 0.55 * raw_str;
        let filt_turn = 0.48 * self.smooth_cmd[2] + 0.52 * target_turn_tic;
        let t_step = (filt_turn - self.smooth_cmd[2]).clamp(-MAX_TURN_ACCEL_DEG, MAX_TURN_ACCEL_DEG);
        self.smooth_cmd[2] = (self.smooth_cmd[2] + t_step).clamp(-MAX_TURN_DEG, MAX_TURN_DEG);
        let clean_turn = if self.smooth_cmd[2].abs() < 0.30 && target_turn_tic.abs() < 0.30 {
            0.0
        } else {
            self.smooth_cmd[2]
        };

        Ok(MotorCmd {
            move_forward: self.smooth_cmd[0],
            strafe: self.smooth_cmd[1],
            turn_delta_deg: clean_turn,
            attack: eprop.attack,
            use_action: pulse_edge_buttons && eprop.use_action,
            weapon_switch: pulse_edge_buttons && eprop.weapon_switch,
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
        cereb_state: &SlabMutableState,
        motor_state: &SlabMutableState,
    ) -> Result<()> {
        backend.load_slab_state(&mut self.cerebellum, cereb_state)?;
        backend.load_slab_state(&mut self.motor_cortex, motor_state)?;
        Ok(())
    }
}
