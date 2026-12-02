//! Spiking Basal Ganglia & Thalamus Action Selection + Live Reward-Modulated PES RL.
//!
//! Implements the exact Gurney-Prescott-Redgrave (2001) / Stewart-Choo-Eliasmith (2010)
//! spiking Basal Ganglia circuit (`StrD1`, `StrD2`, `STN`, `GPi`, `GPe` with 2 ms AMPA
//! and 8 ms GABA synapses) + mutually-inhibitory Thalamus WTA gate (`nengo/networks/actionselection.py`).

use crate::config::{ScaleConfig, NUM_ACTIONS};
use crate::hippocampus::HippocampusCues;
use crate::pfc::PfcGoalState;
use crate::visual_cortex::VisualFeatures;
use nef_core::{ComputeBackend, Result, SlabMutableState};

// Exact Gurney, Prescott & Redgrave (2001) / Nengo BasalGanglia connection weights
const BG_WS: f32 = 1.0;
const BG_WT: f32 = 1.0;
const BG_WM: f32 = 1.0;
const BG_WG: f32 = 1.0;
const BG_WP: f32 = 0.9;
const BG_WE: f32 = 0.3;
const BG_LE: f32 = 0.2;
const BG_LG: f32 = 0.2;
const BG_OUTPUT_WEIGHT: f32 = -3.0;
const TAU_AMPA: f32 = 0.002;
const TAU_GABA: f32 = 0.008;
const TAU_THAL: f32 = 0.005;

#[derive(Clone, Copy, Debug)]
pub struct BgDecision {
    pub action_utilities: [f32; NUM_ACTIONS],
    pub thalamus_gates: [f32; NUM_ACTIONS],
    pub selected_action: usize,
    pub pes_delta: f32,
}

pub struct BasalGangliaThalamus<B: ComputeBackend> {
    // 0: action_utility_pes, 1: strD1, 2: strD2, 3: stn, 4: gpi, 5: gpe, 6: thalamus
    pub slabs: Vec<B::SlabHandle>,
    pes_lr: f32,

    // Device buffers (all tiny: length NUM_ACTIONS = 8)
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

    last_selected: usize,
    last_utilities: [f32; NUM_ACTIONS],
    last_thal: [f32; NUM_ACTIONS],
    pub last_pes_delta: f32,
}

impl<B: ComputeBackend> BasalGangliaThalamus<B> {
    pub fn new(backend: &B, cfg: &ScaleConfig) -> Result<Self> {
        let specs = cfg.basal_ganglia_specs();
        let pes_lr = match specs[0].plastic {
            nef_core::PlasticMode::Pes { learning_rate, .. } => learning_rate,
            _ => 8e-4,
        };
        let mut slabs = Vec::with_capacity(specs.len());
        for spec in &specs {
            slabs.push(backend.create_slab(spec)?);
        }

        let a = || backend.alloc_vec(NUM_ACTIONS);
        Ok(Self {
            slabs,
            pes_lr,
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
            last_selected: 0,
            last_utilities: [0.0; NUM_ACTIONS],
            last_thal: [0.0; NUM_ACTIONS],
            last_pes_delta: 0.0,
        })
    }

    /// Compute action utility inputs from PFC + Hippocampus + Vision and compute
    /// online TD-like reward-prediction error for the plastic `bg_action_utility_pes` slab.
    pub fn update_frame_inputs(
        &mut self,
        backend: &B,
        vis: &VisualFeatures,
        hipp: &HippocampusCues,
        pfc: &PfcGoalState,
        reward_delta: f32,
        health_norm: f32,
    ) -> Result<()> {
        let wall_blocked = vis.wall_center;
        let open_left = (1.0 - vis.wall_left).max(0.0);
        let open_right = (1.0 - vis.wall_right).max(0.0);
        let enemy_any = vis.enemy_center.max(vis.enemy_left).max(vis.enemy_right);
        let med_any = vis.medkit_center.max(vis.medkit_left).max(vis.medkit_right);

        // Baseline utilities in [0.25, 1.35] (optimal Basal Ganglia operating regime!)
        let mut u = [0.35_f32; NUM_ACTIONS];

        // 0: EXPLORE_FWD (strongly suppressed when blocked by a wall directly ahead)
        let fwd_base = 0.60 + 0.35 * (1.0 - wall_blocked) + 0.25 * pfc.explore + 0.20 * hipp.novelty;
        u[0] = fwd_base * (1.0 - 0.68 * wall_blocked);
        // 1: TURN_LEFT
        u[1] = 0.35
            + 0.75 * wall_blocked * open_left.max(0.25)
            + 0.30 * hipp.explore_turn_hint.max(0.0)
            + 0.35 * vis.enemy_left
            + 0.35 * vis.medkit_left;
        // 2: TURN_RIGHT
        u[2] = 0.35
            + 0.75 * wall_blocked * open_right.max(0.25)
            + 0.30 * (-hipp.explore_turn_hint).max(0.0)
            + 0.35 * vis.enemy_right
            + 0.35 * vis.medkit_right;
        // 3: STRAFE_LEFT
        u[3] = 0.28 + 0.35 * enemy_any * open_left + 0.25 * vis.motion_right;
        // 4: STRAFE_RIGHT
        u[4] = 0.28 + 0.35 * enemy_any * open_right + 0.25 * vis.motion_left;
        // 5: ENGAGE_FIRE
        u[5] = 0.25 + 0.85 * vis.enemy_center + 0.35 * pfc.engage;
        // 6: SEEK_MEDKIT
        u[6] = 0.25
            + (0.75 * med_any + 0.45 * hipp.medkit_memory_strength + 0.35 * pfc.seek_medkit)
                * (1.2 - 0.7 * health_norm);
        // 7: RETREAT_DODGE
        u[7] = 0.22
            + 0.55 * pfc.retreat
            + 0.35 * (-hipp.place_safety).max(0.0)
            + 0.35 * (1.0 - health_norm) * enemy_any;

        for val in &mut u {
            *val = val.clamp(0.15, 1.40);
        }
        backend.upload_vec(&mut self.raw_util_in, &u)?;

        // Online reward-modulated PES error on the previously selected action:
        // Positive reward -> negative PES error (increases utility of selected action!)
        // Negative reward -> positive PES error (suppresses utility of selected action!)
        let mut err = [0.0_f32; NUM_ACTIONS];
        let td_target = (reward_delta + 0.15 * hipp.novelty + 0.2 * hipp.place_reward).clamp(-1.0, 1.0);
        err[self.last_selected] = -td_target;
        backend.upload_vec(&mut self.pes_error, &err)?;
        Ok(())
    }

    /// Execute one `dt = 1 ms` spiking step through PES utility -> BG nuclei -> Thalamus WTA.
    pub fn step_tick(&mut self, backend: &B, dt: f32) -> Result<u64> {
        let mut spikes = 0u64;

        // 0: Plastic action-utility slab + online reward PES
        spikes += backend.encode_lif_and_decode(
            &mut self.slabs[0],
            &self.raw_util_in,
            &mut self.util_dec,
            dt,
        )?;
        backend.lowpass_step(&mut self.util_filt, &self.util_dec, 0.01, dt)?;
        self.last_pes_delta =
            backend.pes_update_inplace(&mut self.slabs[0], &self.pes_error, self.pes_lr, dt)?;

        // Read tiny 8-element filtered signals to route exact Gurney-Prescott-Redgrave matrix connections
        // (8 floats = 32 bytes — negligible overhead even on GPU!)
        let mut util = [0.0_f32; NUM_ACTIONS];
        let mut d1_g = [0.0_f32; NUM_ACTIONS];
        let mut d2_g = [0.0_f32; NUM_ACTIONS];
        let mut stn_a = [0.0_f32; NUM_ACTIONS];
        let mut gpe_g = [0.0_f32; NUM_ACTIONS];
        let mut thal_cur = [0.0_f32; NUM_ACTIONS];

        backend.download_vec(&self.util_filt, &mut util)?;
        backend.download_vec(&self.str_d1_gaba, &mut d1_g)?;
        backend.download_vec(&self.str_d2_gaba, &mut d2_g)?;
        backend.download_vec(&self.stn_ampa, &mut stn_a)?;
        backend.download_vec(&self.gpe_gaba, &mut gpe_g)?;
        backend.download_vec(&self.thal_filt, &mut thal_cur)?;

        let stn_sum: f32 = stn_a.iter().sum();
        let thal_sum: f32 = thal_cur.iter().sum();

        let mut str_d1_in = [0.0_f32; NUM_ACTIONS];
        let mut str_d2_in = [0.0_f32; NUM_ACTIONS];
        let mut stn_in = [0.0_f32; NUM_ACTIONS];
        let mut gpi_in = [0.0_f32; NUM_ACTIONS];
        let mut gpe_in = [0.0_f32; NUM_ACTIONS];

        for i in 0..NUM_ACTIONS {
            let ui = util[i].clamp(0.0, 1.5);
            str_d1_in[i] = BG_WS * (1.0 + BG_LG) * ui;
            str_d2_in[i] = BG_WS * (1.0 - BG_LE) * ui;
            stn_in[i] = BG_WT * ui - BG_WG * gpe_g[i];
            gpi_in[i] = -BG_WM * d1_g[i] + BG_WP * stn_sum - BG_WE * gpe_g[i];
            gpe_in[i] = -BG_WM * d2_g[i] + BG_WP * stn_sum;
        }

        backend.upload_vec(&mut self.str_d1_in, &str_d1_in)?;
        backend.upload_vec(&mut self.str_d2_in, &str_d2_in)?;
        backend.upload_vec(&mut self.stn_in, &stn_in)?;
        backend.upload_vec(&mut self.gpi_in, &gpi_in)?;
        backend.upload_vec(&mut self.gpe_in, &gpe_in)?;

        // Step the 5 Basal Ganglia nuclei
        spikes += backend.encode_lif_and_decode(&mut self.slabs[1], &self.str_d1_in, &mut self.str_d1_dec, dt)?;
        backend.lowpass_step(&mut self.str_d1_gaba, &self.str_d1_dec, TAU_GABA, dt)?;

        spikes += backend.encode_lif_and_decode(&mut self.slabs[2], &self.str_d2_in, &mut self.str_d2_dec, dt)?;
        backend.lowpass_step(&mut self.str_d2_gaba, &self.str_d2_dec, TAU_GABA, dt)?;

        spikes += backend.encode_lif_and_decode(&mut self.slabs[3], &self.stn_in, &mut self.stn_dec, dt)?;
        backend.lowpass_step(&mut self.stn_ampa, &self.stn_dec, TAU_AMPA, dt)?;

        spikes += backend.encode_lif_and_decode(&mut self.slabs[4], &self.gpi_in, &mut self.gpi_dec, dt)?;

        spikes += backend.encode_lif_and_decode(&mut self.slabs[5], &self.gpe_in, &mut self.gpe_dec, dt)?;
        backend.lowpass_step(&mut self.gpe_gaba, &self.gpe_dec, TAU_GABA, dt)?;

        // Thalamus input = 1.0 (tonic bias) + output_weight * GPi - mutual_inhib * sum_{j!=i} thal[j]
        let mut gpi_out = [0.0_f32; NUM_ACTIONS];
        backend.download_vec(&self.gpi_dec, &mut gpi_out)?;
        let mut thal_in = [0.0_f32; NUM_ACTIONS];
        for i in 0..NUM_ACTIONS {
            let inhib_others = thal_sum - thal_cur[i];
            thal_in[i] = (1.0 + BG_OUTPUT_WEIGHT * gpi_out[i] - inhib_others).clamp(-2.0, 1.5);
        }
        backend.upload_vec(&mut self.thal_in, &thal_in)?;

        spikes += backend.encode_lif_and_decode(&mut self.slabs[6], &self.thal_in, &mut self.thal_dec, dt)?;
        backend.lowpass_step(&mut self.thal_filt, &self.thal_dec, TAU_THAL, dt)?;

        self.last_utilities = util;
        Ok(spikes)
    }

    /// Read out the selected winning action and utilities once per DOOM frame.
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
        let mut out = Vec::with_capacity(6);
        for (name, buf) in [
            ("bg.syn.util", &self.util_filt),
            ("bg.syn.d1", &self.str_d1_gaba),
            ("bg.syn.d2", &self.str_d2_gaba),
            ("bg.syn.stn", &self.stn_ampa),
            ("bg.syn.gpe", &self.gpe_gaba),
            ("bg.syn.thal", &self.thal_filt),
        ] {
            let mut v = vec![0.0_f32; backend.vec_len(buf)];
            backend.download_vec(buf, &mut v)?;
            out.push((name.to_string(), v));
        }
        Ok(out)
    }

    pub fn load_synapse_memories(
        &mut self,
        backend: &B,
        mems: &std::collections::HashMap<String, Vec<f32>>,
    ) -> Result<()> {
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
        Ok(())
    }
}
