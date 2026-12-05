//! Spiking Basal Ganglia & Thalamus (`basal_ganglia.rs`) — Harness-Free v3 Substrate.
//!
//! The entire legacy 8-option production-rule & suppression-gate tree (`fig_ground_gate`,
//! `sill_blocked`, `muzzle_flash_wall`, `pickup_wall_gate`, `return_door_gate`, `pfc_nose_bridge`,
//! `combat_suppress`, `interact_suppress`, `snag_suppress`, `hazard_combat_gate`) has been
//! permanently deleted (`Phase 3.2`).
//!
//! All 6 motor effectors are controlled exclusively by the spiking `EpropPolicy` ALIF+LIF actor.
//! These `ComputeBackend` slabs maintain the spiking Gurney-Prescott-Redgrave / Striatal
//! substrate driven directly by `EpropPolicy`'s live action/critic signals & VTA dopamine TD.

use crate::config::{ScaleConfig, NUM_ACTIONS, NUM_ACTOR_TD_DIMS, NUM_CRITIC_PAIRS};
use crate::eprop_policy::{EpropActionOut, MAX_TURN_4TIC_DEG};
use nef_core::{ComputeBackend, Result, SlabMutableState};

#[derive(Clone, Copy, Debug, Default)]
pub struct BgDecision {
    pub action_utilities: [f32; NUM_ACTIONS],
    pub thalamus_gates: [f32; NUM_ACTIONS],
    pub selected_action: usize,
    pub pes_delta: f32,
    pub vta_dopamine_td: f32,
    pub critic_value: f32,
}

pub struct BasalGangliaThalamus<B: ComputeBackend> {
    pub slabs: Vec<B::SlabHandle>,
    util_in: B::VecBuf,
    util_out: B::VecBuf,
    nuc_out: B::VecBuf,
    critic_in: B::VecBuf,
    critic_out: B::VecBuf,
    actor_in: B::VecBuf,
    actor_out: B::VecBuf,

    prev_critic_value: f32,
    last_decision: BgDecision,
}

impl<B: ComputeBackend> BasalGangliaThalamus<B> {
    pub fn new(backend: &B, cfg: &ScaleConfig) -> Result<Self> {
        let specs = cfg.basal_ganglia_specs();
        let mut slabs = Vec::with_capacity(specs.len());
        for spec in &specs {
            slabs.push(backend.create_slab(spec)?);
        }
        Ok(Self {
            slabs,
            util_in: backend.alloc_vec(NUM_ACTIONS)?,
            util_out: backend.alloc_vec(NUM_ACTIONS)?,
            nuc_out: backend.alloc_vec(NUM_ACTIONS)?,
            critic_in: backend.alloc_vec(NUM_CRITIC_PAIRS * 2)?,
            critic_out: backend.alloc_vec(NUM_CRITIC_PAIRS)?,
            actor_in: backend.alloc_vec(NUM_ACTOR_TD_DIMS * 2)?,
            actor_out: backend.alloc_vec(NUM_ACTOR_TD_DIMS)?,
            prev_critic_value: 0.0,
            last_decision: BgDecision::default(),
        })
    }

    pub fn reset_episode_synapses(&mut self, backend: &B) -> Result<()> {
        backend.zero_vec(&mut self.util_in)?;
        backend.zero_vec(&mut self.util_out)?;
        backend.zero_vec(&mut self.nuc_out)?;
        backend.zero_vec(&mut self.critic_in)?;
        backend.zero_vec(&mut self.actor_in)?;
        self.prev_critic_value = 0.0;
        self.last_decision = BgDecision::default();
        Ok(())
    }

    /// Mirror `EpropPolicy`'s continuous/discrete effector drives & PopArt value into the spiking
    /// Basal Ganglia / Thalamus substrate (ZERO hardcoded override rules!).
    pub fn update_from_eprop(
        &mut self,
        backend: &B,
        eprop_out: &EpropActionOut,
        reward_delta: f32,
    ) -> Result<()> {
        let v_now = eprop_out.critic_value;
        let td = (reward_delta + 0.992 * v_now - self.prev_critic_value).clamp(-10.0, 10.0);
        self.prev_critic_value = v_now;

        let turn_n = (eprop_out.turn_4tic_deg / MAX_TURN_4TIC_DEG).clamp(-1.0, 1.0);
        let utils: [f32; NUM_ACTIONS] = [
            eprop_out.move_forward.max(0.0),
            (-eprop_out.move_forward).max(0.0),
            eprop_out.disc_probs[0],
            eprop_out.strafe.abs().clamp(0.0, 1.0),
            eprop_out.disc_probs[1],
            eprop_out.disc_probs[2],
            turn_n.max(0.0),
            (-turn_n).max(0.0),
        ];
        backend.upload_vec(&mut self.util_in, &utils)?;

        let mut c_in = [0.0_f32; NUM_CRITIC_PAIRS * 2];
        for i in 0..NUM_CRITIC_PAIRS {
            c_in[2 * i] = utils[i % NUM_ACTIONS];
            c_in[2 * i + 1] = (v_now * 0.1).tanh();
        }
        backend.upload_vec(&mut self.critic_in, &c_in)?;

        let mut a_in = [0.0_f32; NUM_ACTOR_TD_DIMS * 2];
        for i in 0..NUM_ACTOR_TD_DIMS {
            a_in[2 * i] = utils[i % NUM_ACTIONS];
            a_in[2 * i + 1] = (td * 0.2).tanh();
        }
        backend.upload_vec(&mut self.actor_in, &a_in)?;

        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &u) in utils.iter().enumerate() {
            if u > best_val {
                best_val = u;
                best_idx = i;
            }
        }
        let mut thal = [0.0_f32; NUM_ACTIONS];
        thal[best_idx] = 1.0;

        self.last_decision = BgDecision {
            action_utilities: utils,
            thalamus_gates: thal,
            selected_action: best_idx,
            pes_delta: 0.0,
            vta_dopamine_td: td,
            critic_value: v_now,
        };
        Ok(())
    }

    pub fn step_tick(&mut self, backend: &B, dt: f32) -> Result<()> {
        backend.encode_lif_and_decode(&mut self.slabs[0], &self.util_in, &mut self.util_out, dt)?;
        for s in 1..=6 {
            backend.encode_lif_and_decode(&mut self.slabs[s], &self.util_out, &mut self.nuc_out, dt)?;
        }
        backend.encode_lif_and_decode(&mut self.slabs[7], &self.critic_in, &mut self.critic_out, dt)?;
        backend.encode_lif_and_decode(&mut self.slabs[8], &self.actor_in, &mut self.actor_out, dt)?;
        Ok(())
    }

    pub fn take_frame_telemetry(&mut self, backend: &B) -> Result<u64> {
        let mut spikes = 0u64;
        for slab in &mut self.slabs {
            spikes += backend.take_slab_spikes(slab)?;
        }
        self.last_decision.pes_delta = backend.take_slab_pes_delta(&mut self.slabs[0])?;
        Ok(spikes)
    }

    pub fn readout_decision(&self) -> BgDecision {
        self.last_decision
    }

    pub fn dump_state(&self, backend: &B) -> Result<Vec<SlabMutableState>> {
        self.slabs.iter().map(|s| backend.dump_slab_state(s)).collect()
    }

    pub fn load_state(&mut self, backend: &B, states: &[SlabMutableState]) -> Result<()> {
        for (slab, st) in self.slabs.iter_mut().zip(states.iter()) {
            backend.load_slab_state(slab, st)?;
        }
        Ok(())
    }
}
