//! Spiking Prefrontal Cortex (`pfc.rs`) — Harness-Free v3 Substrate.
//!
//! All legacy keycard latches (`walked_over_key`, `flashed_on_key`, `brightness_jump`) and
//! `select_hipp_query` rule cascades have been permanently deleted (`Phase 3.2`).
//! Maintains D-dimensional recurrent spiking Semantic Pointer working memory on `ComputeBackend`
//! driven purely by `IT_VSP`, Hippocampal HexSSP pose, and `EpropPolicy` neural activity.

use crate::config::ScaleConfig;
use crate::eprop_policy::EpropActionOut;
use crate::hippocampus::HippocampusCues;
use nef_core::{ComputeBackend, Result, SlabMutableState, Vocabulary};
use std::collections::HashMap;

pub const NUM_PFC_GOALS: usize = 8;

/// Telemetry summary of PFC working memory state (display-only, ZERO behavioral control rules!).
#[derive(Clone, Copy, Debug, Default)]
pub struct PfcGoalState {
    pub values: [f32; NUM_PFC_GOALS],
}

impl PfcGoalState {
    pub fn as_array(&self) -> [f32; NUM_PFC_GOALS] {
        self.values
    }
}

pub struct PrefrontalCortex<B: ComputeBackend> {
    pub ssp_dim: usize,
    pub slabs: Vec<B::SlabHandle>,
    inputs: Vec<B::VecBuf>,
    outputs: Vec<B::VecBuf>,
    last_state: PfcGoalState,
}

impl<B: ComputeBackend> PrefrontalCortex<B> {
    pub fn new(backend: &B, cfg: &ScaleConfig, _vocab: &mut Vocabulary) -> Result<Self> {
        let specs = cfg.pfc_specs();
        let mut slabs = Vec::with_capacity(specs.len());
        let mut inputs = Vec::with_capacity(specs.len());
        let mut outputs = Vec::with_capacity(specs.len());
        for spec in &specs {
            slabs.push(backend.create_slab(spec)?);
            inputs.push(backend.alloc_vec(cfg.ssp_dim)?);
            outputs.push(backend.alloc_vec(cfg.ssp_dim)?);
        }
        Ok(Self {
            ssp_dim: cfg.ssp_dim,
            slabs,
            inputs,
            outputs,
            last_state: PfcGoalState::default(),
        })
    }

    pub fn reset_working_memory(&mut self, backend: &B) -> Result<()> {
        for v in &mut self.inputs {
            backend.zero_vec(v)?;
        }
        for v in &mut self.outputs {
            backend.zero_vec(v)?;
        }
        self.last_state = PfcGoalState::default();
        Ok(())
    }

    /// Drive spiking PFC working-memory slabs strictly from `IT_VSP`, HexSSP cues, and `EpropPolicy`.
    pub fn update_frame_inputs(
        &mut self,
        backend: &B,
        it_vsp: &[f32],
        hipp: &HippocampusCues,
        eprop_out: &EpropActionOut,
        hipp_pos: &B::VecBuf,
        hipp_query: &B::VecBuf,
    ) -> Result<()> {
        let d = self.ssp_dim;
        let mut vis_vec = vec![0.0_f32; d];
        if !it_vsp.is_empty() {
            let scale = 1.0 / (d as f32 / it_vsp.len() as f32).sqrt().max(1.0);
            for i in 0..d {
                vis_vec[i] = it_vsp[i % it_vsp.len()] * scale;
            }
        }
        backend.upload_vec(&mut self.inputs[1], &vis_vec)?;
        backend.axpby_vec(&mut self.inputs[2], 1.0, hipp_pos, 0.0)?;
        backend.axpby_vec(&mut self.inputs[0], 1.0, hipp_query, 0.0)?;

        // Telemetry-only summary reflecting live e-prop continuous/discrete drive & spatial cues
        self.last_state.values = [
            hipp.novelty,
            hipp.frontier_mag,
            eprop_out.disc_probs[0], // attack probability
            eprop_out.disc_probs[1], // use probability
            eprop_out.disc_probs[2], // weapon switch probability
            hipp.salient_mag,
            eprop_out.move_forward.clamp(-1.0, 1.0),
            (eprop_out.mean_rate_hz / 25.0).clamp(0.0, 1.0),
        ];
        Ok(())
    }

    pub fn step_tick(&mut self, backend: &B, dt: f32) -> Result<()> {
        for (slab, (inp, out)) in self
            .slabs
            .iter_mut()
            .zip(self.inputs.iter().zip(self.outputs.iter_mut()))
        {
            backend.encode_lif_and_decode(slab, inp, out, dt)?;
        }
        Ok(())
    }

    pub fn take_frame_spikes(&mut self, backend: &B) -> Result<u64> {
        let mut spikes = 0u64;
        for slab in &mut self.slabs {
            spikes += backend.take_slab_spikes(slab)?;
        }
        Ok(spikes)
    }

    pub fn readout_goals(&self) -> PfcGoalState {
        self.last_state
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

    pub fn dump_memories(&self, _backend: &B) -> Result<HashMap<String, Vec<f32>>> {
        let mut m = HashMap::new();
        m.insert("pfc.last_state".into(), self.last_state.values.to_vec());
        Ok(m)
    }

    pub fn load_memories(&mut self, _backend: &B, map: &HashMap<String, Vec<f32>>) -> Result<()> {
        if let Some(v) = map.get("pfc.last_state") {
            if v.len() == NUM_PFC_GOALS {
                self.last_state.values.copy_from_slice(v);
            }
        }
        Ok(())
    }
}
