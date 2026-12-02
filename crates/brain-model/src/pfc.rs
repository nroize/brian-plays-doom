//! Prefrontal Cortex (PFC): D-dimensional recurrent working memory & SPAUN tactical goal binding.
//!
//! Maintains persistent cognitive subgoals (`EXPLORE`, `SEEK_MEDKIT`, `ENGAGE`, `RETREAT`,
//! `INTERACT`, `UNLOCK_DOOR`) across DOOM frames using spiking recurrent integrators and
//! FFT Semantic Pointer rule binding, and selects top-down Hippocampal SSP unbinding queries.

use crate::config::ScaleConfig;
use crate::hippocampus::{HippQueryMode, HippocampusCues};
use crate::visual_cortex::VisualFeatures;
use nef_core::{ComputeBackend, Result, SlabMutableState, Vocabulary};

#[derive(Clone, Copy, Debug, Default)]
pub struct PfcGoalState {
    pub explore: f32,
    pub seek_medkit: f32,
    pub engage: f32,
    pub retreat: f32,
    pub interact: f32,
    pub unlock_door: f32,
}

impl PfcGoalState {
    pub fn as_array(&self) -> [f32; 6] {
        [
            self.explore,
            self.seek_medkit,
            self.engage,
            self.retreat,
            self.interact,
            self.unlock_door,
        ]
    }

    pub fn from_slice(v: &[f32]) -> Option<Self> {
        if v.len() >= 6 {
            Some(Self {
                explore: v[0],
                seek_medkit: v[1],
                engage: v[2],
                retreat: v[3],
                interact: v[4],
                unlock_door: v[5],
            })
        } else if v.len() == 4 {
            Some(Self {
                explore: v[0],
                seek_medkit: v[1],
                engage: v[2],
                retreat: v[3],
                interact: 0.0,
                unlock_door: 0.0,
            })
        } else {
            None
        }
    }

    /// Choose the top-down Hippocampal SSP landmark query tag from current PFC goals & episodic state.
    pub fn select_hipp_query(
        &self,
        has_locked_door: bool,
        has_key_for_lock: bool,
        exit_seen_recently: bool,
    ) -> HippQueryMode {
        if has_locked_door && has_key_for_lock {
            HippQueryMode::LockedDoor
        } else if exit_seen_recently {
            HippQueryMode::Exit
        } else if self.seek_medkit > self.interact.max(0.25) {
            HippQueryMode::Medkit
        } else if has_locked_door {
            HippQueryMode::Key
        } else if self.interact > 0.25 {
            HippQueryMode::Door
        } else {
            HippQueryMode::Medkit
        }
    }
}

pub struct PrefrontalCortex<B: ComputeBackend> {
    pub ssp_dim: usize,
    // 6 slabs: goal, visual_wm, spatial_target, rule_state, bind_sq1, bind_sq2
    pub slabs: Vec<B::SlabHandle>,
    pub fft_plan: B::FftPlan,

    // 6 SPAUN goal Semantic Pointer vectors (device & host for fast cleanup)
    sp_explore: B::VecBuf,
    sp_seek_medkit: B::VecBuf,
    sp_engage: B::VecBuf,
    sp_retreat: B::VecBuf,
    sp_interact: B::VecBuf,
    sp_unlock_door: B::VecBuf,

    sp_explore_h: Vec<f32>,
    sp_seek_medkit_h: Vec<f32>,
    sp_engage_h: Vec<f32>,
    sp_retreat_h: Vec<f32>,
    sp_interact_h: Vec<f32>,
    sp_unlock_door_h: Vec<f32>,

    // Recurrent working-memory buffers
    goal_in: B::VecBuf,
    goal_dec: B::VecBuf,
    goal_wm: B::VecBuf,

    vis_in: B::VecBuf,
    vis_dec: B::VecBuf,
    vis_wm: B::VecBuf,

    target_in: B::VecBuf,
    target_dec: B::VecBuf,
    target_wm: B::VecBuf,

    rule_in: B::VecBuf,
    rule_dec: B::VecBuf,
    rule_wm: B::VecBuf,

    sq1_in: B::VecBuf,
    sq2_in: B::VecBuf,
    sq1_out: B::VecBuf,
    sq2_out: B::VecBuf,

    host_scratch: Vec<f32>,
}

impl<B: ComputeBackend> PrefrontalCortex<B> {
    pub fn new(backend: &B, cfg: &ScaleConfig, vocab: &mut Vocabulary) -> Result<Self> {
        let specs = cfg.pfc_specs();
        let mut slabs = Vec::with_capacity(specs.len());
        for spec in &specs {
            slabs.push(backend.create_slab(spec)?);
        }
        let fft_plan = backend.create_fft_plan(cfg.ssp_dim)?;

        let sp_explore_h = vocab.add("GOAL_EXPLORE").to_vec();
        let sp_seek_medkit_h = vocab.add("GOAL_SEEK_MEDKIT").to_vec();
        let sp_engage_h = vocab.add("GOAL_ENGAGE").to_vec();
        let sp_retreat_h = vocab.add("GOAL_RETREAT").to_vec();
        let sp_interact_h = vocab.add("GOAL_INTERACT").to_vec();
        let sp_unlock_door_h = vocab.add("GOAL_UNLOCK_DOOR").to_vec();

        let upload = |h: &[f32]| -> Result<B::VecBuf> {
            let mut v = backend.alloc_vec(cfg.ssp_dim)?;
            backend.upload_vec(&mut v, h)?;
            Ok(v)
        };

        let d = cfg.ssp_dim;
        Ok(Self {
            ssp_dim: d,
            slabs,
            fft_plan,
            sp_explore: upload(&sp_explore_h)?,
            sp_seek_medkit: upload(&sp_seek_medkit_h)?,
            sp_engage: upload(&sp_engage_h)?,
            sp_retreat: upload(&sp_retreat_h)?,
            sp_interact: upload(&sp_interact_h)?,
            sp_unlock_door: upload(&sp_unlock_door_h)?,
            sp_explore_h,
            sp_seek_medkit_h,
            sp_engage_h,
            sp_retreat_h,
            sp_interact_h,
            sp_unlock_door_h,
            goal_in: backend.alloc_vec(d)?,
            goal_dec: backend.alloc_vec(d)?,
            goal_wm: backend.alloc_vec(d)?,
            vis_in: backend.alloc_vec(d)?,
            vis_dec: backend.alloc_vec(d)?,
            vis_wm: backend.alloc_vec(d)?,
            target_in: backend.alloc_vec(d)?,
            target_dec: backend.alloc_vec(d)?,
            target_wm: backend.alloc_vec(d)?,
            rule_in: backend.alloc_vec(d)?,
            rule_dec: backend.alloc_vec(d)?,
            rule_wm: backend.alloc_vec(d)?,
            sq1_in: backend.alloc_vec(d)?,
            sq2_in: backend.alloc_vec(d)?,
            sq1_out: backend.alloc_vec(d)?,
            sq2_out: backend.alloc_vec(d)?,
            host_scratch: vec![0.0; d],
        })
    }

    pub fn reset_working_memory(&mut self, backend: &B) -> Result<()> {
        backend.zero_vec(&mut self.goal_wm)?;
        backend.zero_vec(&mut self.vis_wm)?;
        backend.zero_vec(&mut self.target_wm)?;
        backend.zero_vec(&mut self.rule_wm)?;
        Ok(())
    }

    /// Update PFC working memory inputs once per DOOM frame from vision, health/ammo,
    /// episodic key-door state, and hippocampus.
    #[allow(clippy::too_many_arguments)]
    pub fn update_frame_inputs(
        &mut self,
        backend: &B,
        health_norm: f32,
        ammo_norm: f32,
        vis: &VisualFeatures,
        hipp_cues: &HippocampusCues,
        has_locked_door: bool,
        has_key_for_lock: bool,
        hipp_pos: &B::VecBuf,
        hipp_query: &B::VecBuf,
    ) -> Result<()> {
        let enemy_sal = vis.enemy_center.max(vis.enemy_left).max(vis.enemy_right);
        let med_sal = vis.medkit_center.max(vis.medkit_left).max(vis.medkit_right);
        let door_sal = vis
            .door_switch_center
            .max(vis.door_switch_left)
            .max(vis.door_switch_right);
        let exit_sal = vis
            .exit_goal_center
            .max(vis.exit_goal_left)
            .max(vis.exit_goal_right);
        let key_sal = vis
            .ammo_key_center
            .max(vis.ammo_key_left)
            .max(vis.ammo_key_right);

        // Compute tactical drive weights (blended into recurrent spiking working memory)
        let w_retreat = if health_norm < 0.30 && enemy_sal > 0.15 {
            0.55
        } else if hipp_cues.place_safety < -0.35 && health_norm < 0.45 {
            0.35
        } else {
            0.0
        };
        let w_seek_med = if health_norm < 0.65 && (med_sal > 0.12 || hipp_cues.medkit_memory_strength > 0.15) {
            0.50 * (1.0 - health_norm)
        } else if med_sal > 0.28 || key_sal > 0.28 {
            0.34
        } else {
            0.0
        };
        let w_engage = if enemy_sal > 0.15 && ammo_norm > 0.05 && health_norm >= 0.25 {
            0.58 * enemy_sal
        } else {
            0.0
        };
        let w_interact = if exit_sal > 0.22 {
            0.65 * exit_sal
        } else if door_sal > 0.28 && enemy_sal < 0.30 {
            0.48 * door_sal
        } else {
            0.0
        };
        let w_unlock = if has_locked_door && has_key_for_lock {
            0.62
        } else {
            0.0
        };
        let w_explore = (0.35 * (1.0 - enemy_sal) + 0.22 * hipp_cues.novelty).max(0.10);

        // Recurrent working memory: goal_in = 0.82 * goal_wm + drive
        backend.axpby_vec(&mut self.goal_in, 0.82, &self.goal_wm, 0.0)?;
        backend.axpby_vec(&mut self.goal_in, w_explore * 0.28, &self.sp_explore, 1.0)?;
        backend.axpby_vec(&mut self.goal_in, w_seek_med * 0.42, &self.sp_seek_medkit, 1.0)?;
        backend.axpby_vec(&mut self.goal_in, w_engage * 0.45, &self.sp_engage, 1.0)?;
        backend.axpby_vec(&mut self.goal_in, w_retreat * 0.45, &self.sp_retreat, 1.0)?;
        backend.axpby_vec(&mut self.goal_in, w_interact * 0.46, &self.sp_interact, 1.0)?;
        backend.axpby_vec(&mut self.goal_in, w_unlock * 0.48, &self.sp_unlock_door, 1.0)?;

        // Visual WM integrates current percept tags + recurrent feedback
        backend.axpby_vec(&mut self.vis_in, 0.75, &self.vis_wm, 0.0)?;
        backend.axpby_vec(&mut self.vis_in, 0.22 * enemy_sal, &self.sp_engage, 1.0)?;
        backend.axpby_vec(&mut self.vis_in, 0.20 * med_sal.max(key_sal), &self.sp_seek_medkit, 1.0)?;
        backend.axpby_vec(&mut self.vis_in, 0.24 * door_sal.max(exit_sal), &self.sp_interact, 1.0)?;

        // Spatial target WM holds Hippocampal PFC-gated unbound landmark SSP
        backend.axpby_vec(&mut self.target_in, 0.80, &self.target_wm, 0.0)?;
        backend.axpby_vec(&mut self.target_in, 0.25, hipp_query, 1.0)?;

        // Bind current goal with current spatial position (`GOAL ⊛ POS`) via FFT into rule_state
        backend.circconv(&self.fft_plan, &self.goal_wm, hipp_pos, &mut self.rule_in, false, false)?;
        backend.axpby_vec(&mut self.rule_in, 0.70, &self.rule_wm, 0.30)?;

        // Spiking Product inputs for PFC rule binding
        backend.axpby_vec(&mut self.sq1_in, 0.5, &self.goal_wm, 0.0)?;
        backend.axpby_vec(&mut self.sq1_in, 0.5, &self.vis_wm, 1.0)?;
        backend.axpby_vec(&mut self.sq2_in, 0.5, &self.goal_wm, 0.0)?;
        backend.axpby_vec(&mut self.sq2_in, -0.5, &self.vis_wm, 1.0)?;

        Ok(())
    }

    pub fn step_tick(&mut self, backend: &B, dt: f32) -> Result<()> {
        backend.encode_lif_and_decode(&mut self.slabs[0], &self.goal_in, &mut self.goal_dec, dt)?;
        backend.lowpass_step(&mut self.goal_wm, &self.goal_dec, 0.03, dt)?;

        backend.encode_lif_and_decode(&mut self.slabs[1], &self.vis_in, &mut self.vis_dec, dt)?;
        backend.lowpass_step(&mut self.vis_wm, &self.vis_dec, 0.025, dt)?;

        backend.encode_lif_and_decode(&mut self.slabs[2], &self.target_in, &mut self.target_dec, dt)?;
        backend.lowpass_step(&mut self.target_wm, &self.target_dec, 0.03, dt)?;

        backend.encode_lif_and_decode(&mut self.slabs[3], &self.rule_in, &mut self.rule_dec, dt)?;
        backend.lowpass_step(&mut self.rule_wm, &self.rule_dec, 0.03, dt)?;

        backend.encode_lif_and_decode(&mut self.slabs[4], &self.sq1_in, &mut self.sq1_out, dt)?;
        backend.encode_lif_and_decode(&mut self.slabs[5], &self.sq2_in, &mut self.sq2_out, dt)?;
        Ok(())
    }

    /// Collect and reset spikes accumulated across all 6 PFC slabs once per DOOM frame.
    pub fn take_frame_spikes(&mut self, backend: &B) -> Result<u64> {
        let mut spikes = 0u64;
        for slab in &mut self.slabs {
            spikes += backend.take_slab_spikes(slab)?;
        }
        Ok(spikes)
    }

    /// Cleanup current spiking PFC goal vector against all 6 SPAUN tactical goal semantic pointers.
    pub fn readout_goals(&mut self, backend: &B) -> Result<PfcGoalState> {
        backend.download_vec(&self.goal_wm, &mut self.host_scratch)?;
        Ok(PfcGoalState {
            explore: nef_core::ssp::dot(&self.host_scratch, &self.sp_explore_h).clamp(-1.0, 1.5),
            seek_medkit: nef_core::ssp::dot(&self.host_scratch, &self.sp_seek_medkit_h).clamp(-1.0, 1.5),
            engage: nef_core::ssp::dot(&self.host_scratch, &self.sp_engage_h).clamp(-1.0, 1.5),
            retreat: nef_core::ssp::dot(&self.host_scratch, &self.sp_retreat_h).clamp(-1.0, 1.5),
            interact: nef_core::ssp::dot(&self.host_scratch, &self.sp_interact_h).clamp(-1.0, 1.5),
            unlock_door: nef_core::ssp::dot(&self.host_scratch, &self.sp_unlock_door_h).clamp(-1.0, 1.5),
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
        let mut out = Vec::with_capacity(4);
        for (name, buf) in [
            ("pfc.wm.goal", &self.goal_wm),
            ("pfc.wm.vis", &self.vis_wm),
            ("pfc.wm.target", &self.target_wm),
            ("pfc.wm.rule", &self.rule_wm),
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
        if let Some(v) = mems.get("pfc.wm.goal") {
            backend.upload_vec(&mut self.goal_wm, v)?;
        }
        if let Some(v) = mems.get("pfc.wm.vis") {
            backend.upload_vec(&mut self.vis_wm, v)?;
        }
        if let Some(v) = mems.get("pfc.wm.target") {
            backend.upload_vec(&mut self.target_wm, v)?;
        }
        if let Some(v) = mems.get("pfc.wm.rule") {
            backend.upload_vec(&mut self.rule_wm, v)?;
        }
        Ok(())
    }
}
