//! Clean 8-Channel 3-Timescale Spiking Legendre Memory Unit (`lmu.rs`).
//!
//! Zero semantic dependencies & zero autoregressive action leakage (`v5` Anti-Latch):
//!   Fast (`0.50 s`): `[0: global_flow_x, 1: global_flow_div, 2: lift_gated_fwd_stall]`
//!   Med  (`6s/3s`):  `[3: ammo_spent (6.0s), 4: pain_delta (3.0s), 5: novelty_rate (3.0s)]`
//!   Slow (`30.0 s`): `[6: efference_use_slow, 7: key_chroma_sum]`
//!
//! Combines exact `CleanLmu8` ZOH Legendre state (matching `python/doom_spaun/eprop_policy.py`
//! to `< 1e-5`) with the GPU/CPU `ComputeBackend` spiking LIF LMU slab.

use crate::config::{ScaleConfig, NUM_LMU_CHANNELS, NUM_LMU_DIMS};
use crate::eprop_policy::CleanLmu8;
use nef_core::{ComputeBackend, Result, SlabMutableState};

#[derive(Clone, Copy, Debug, Default)]
pub struct LmuReadout {
    pub flow_x_mem: f32,
    pub flow_div_mem: f32,
    pub use_mem: f32,
    pub stall_mem: f32,
    pub turn_mem: f32,
    pub pain_mem: f32,
}

impl LmuReadout {
    pub fn as_array(&self) -> [f32; 6] {
        [
            self.flow_x_mem,
            self.flow_div_mem,
            self.use_mem,
            self.stall_mem,
            self.turn_mem,
            self.pain_mem,
        ]
    }
}

pub struct SpikingLmu<B: ComputeBackend> {
    pub slab: B::SlabHandle,
    pub clean: CleanLmu8,
    m_in: B::VecBuf,
    m_out: B::VecBuf,
    last_flat: [f32; NUM_LMU_DIMS],
}

impl<B: ComputeBackend> SpikingLmu<B> {
    pub fn new(backend: &B, cfg: &ScaleConfig) -> Result<Self> {
        let spec = cfg.lmu_spec();
        let slab = backend.create_slab(&spec)?;
        // 4-tic policy decision period (`4 / 35 s`) matching `BatchedSpikingLmu` in Python!
        let clean = CleanLmu8::new(4.0 / 35.0);
        Ok(Self {
            slab,
            clean,
            m_in: backend.alloc_vec(NUM_LMU_DIMS)?,
            m_out: backend.alloc_vec(NUM_LMU_DIMS)?,
            last_flat: [0.0; NUM_LMU_DIMS],
        })
    }

    pub fn reset_memory(&mut self, backend: &B) -> Result<()> {
        self.clean.reset();
        self.last_flat = [0.0; NUM_LMU_DIMS];
        backend.zero_vec(&mut self.m_in)?;
        backend.zero_vec(&mut self.m_out)?;
        Ok(())
    }

    /// Advance exact 8-channel clean ZOH LMU at a 4-tic decision boundary and upload to spiking slab.
    pub fn step_decision(&mut self, backend: &B, u: [f32; NUM_LMU_CHANNELS]) -> Result<[f32; NUM_LMU_DIMS]> {
        let flat = self.clean.step(&u);
        self.last_flat = flat;
        backend.upload_vec(&mut self.m_in, &flat)?;
        Ok(flat)
    }

    pub fn step_tick(&mut self, backend: &B, dt: f32) -> Result<()> {
        backend.encode_lif_and_decode(&mut self.slab, &self.m_in, &mut self.m_out, dt)
    }

    pub fn take_frame_spikes(&mut self, backend: &B) -> Result<u64> {
        backend.take_slab_spikes(&mut self.slab)
    }

    pub fn readout(&self) -> LmuReadout {
        // Order-0 Legendre component (`m[c][0]`) is the exact window average over `[t - theta_c, t]`!
        LmuReadout {
            flow_x_mem: self.clean.state[0][0],
            flow_div_mem: self.clean.state[1][0],
            use_mem: self.clean.state[6][0],
            stall_mem: self.clean.state[2][0],
            turn_mem: self.clean.state[3][0],
            pain_mem: self.clean.state[4][0],
        }
    }

    pub fn dump_state(&self, backend: &B) -> Result<SlabMutableState> {
        backend.dump_slab_state(&self.slab)
    }

    pub fn load_state(&mut self, backend: &B, st: &SlabMutableState) -> Result<()> {
        backend.load_slab_state(&mut self.slab, st)
    }

    pub fn dump_memory_vec(&self) -> Vec<f32> {
        self.clean.as_flat().to_vec()
    }

    pub fn load_memory_vec(&mut self, data: &[f32]) {
        if data.len() == NUM_LMU_DIMS {
            for c in 0..NUM_LMU_CHANNELS {
                for i in 0..6 {
                    self.clean.state[c][i] = data[c * 6 + i];
                }
            }
            self.last_flat.copy_from_slice(data);
        }
    }
}
