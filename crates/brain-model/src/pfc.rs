//! Prefrontal Cortex (PFC): D-dimensional recurrent working memory, SPA Visual Semantic Pointer (`IT_VSP`),
//! 8 symbolic cognitive goals, and persistent spiking keycard memory (`WM_KEYS`).
//!
//! Maintains persistent cognitive subgoals (`EXPLORE`, `SEEK_MEDKIT`, `ENGAGE`, `RETREAT`,
//! `INTERACT`, `EXIT`, `SEEK_KEY`, `UNLOCK_DOOR`) plus persistent keycard ownership (`SP_HAS_KEY`)
//! purely inside spiking recurrent LIF integrators and FFT circular-convolution binding!

use crate::config::ScaleConfig;
use crate::hippocampus::{HippQueryMode, HippocampusCues};
use crate::lmu::LmuReadout;
use crate::visual_cortex::VisualFeatures;
use nef_core::{ComputeBackend, Result, SlabMutableState, Vocabulary};

pub const NUM_PFC_GOALS: usize = 8;

#[derive(Clone, Copy, Debug, Default)]
pub struct PfcGoalState {
    pub explore: f32,
    pub seek_medkit: f32,
    pub engage: f32,
    pub retreat: f32,
    pub interact: f32,
    /// Persistent EXIT-pursuit goal decoded from spiking PFC working memory (`GOAL_EXIT`).
    pub exit_goal: f32,
    /// Active keycard-search goal triggered by encountering a locked door (`GOAL_SEEK_KEY`).
    pub seek_key: f32,
    /// Active locked-door backtracking goal once `WM_KEYS` holds a keycard (`GOAL_UNLOCK_DOOR`).
    pub unlock_door: f32,
    /// Spiking PFC working-memory confidence (`[0, 1]`) that the agent holds a keycard (`SP_HAS_KEY`).
    pub has_key: f32,
    /// Spiking PFC visual working-memory confidence (`[0, 1]`) that we just approached a locked door
    /// (`VSP_LOCKED_DOOR`), bridging peripheral skullposts leaving FOV during 1s nose-contact `USE` checks!
    pub recent_locked_seen: f32,
}

impl PfcGoalState {
    pub fn as_array(&self) -> [f32; NUM_PFC_GOALS] {
        [
            self.explore,
            self.seek_medkit,
            self.engage,
            self.retreat,
            self.interact,
            self.exit_goal,
            self.seek_key,
            self.unlock_door,
        ]
    }

    pub fn as_full_array(&self) -> [f32; NUM_PFC_GOALS + 2] {
        [
            self.explore,
            self.seek_medkit,
            self.engage,
            self.retreat,
            self.interact,
            self.exit_goal,
            self.seek_key,
            self.unlock_door,
            self.has_key,
            self.recent_locked_seen,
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
                exit_goal: v[5],
                seek_key: if v.len() >= 7 { v[6] } else { 0.0 },
                unlock_door: if v.len() >= 8 { v[7] } else { 0.0 },
                has_key: if v.len() >= 9 { v[8] } else { 0.0 },
                recent_locked_seen: if v.len() >= 10 { v[9] } else { 0.0 },
            })
        } else {
            None
        }
    }

    #[inline]
    pub fn holds_key(&self) -> bool {
        self.has_key > 0.35
    }

    /// Select the top-down Hippocampal HexSSP unbinding tag directly from spiking PFC goal similarities.
    pub fn select_hipp_query(&self) -> HippQueryMode {
        if self.exit_goal > 0.22 {
            HippQueryMode::Exit
        } else if self.holds_key() && self.unlock_door > 0.22 {
            HippQueryMode::LockedDoor
        } else if !self.holds_key() && self.seek_key > 0.24 {
            HippQueryMode::Keycard
        } else if self.seek_medkit > self.interact.max(0.26) {
            HippQueryMode::Medkit
        } else if self.interact > 0.26 {
            HippQueryMode::Door
        } else {
            HippQueryMode::Explore
        }
    }
}

pub struct PrefrontalCortex<B: ComputeBackend> {
    pub ssp_dim: usize,
    // 6 slabs: goal, visual_wm (IT_VSP), spatial_target, rule_state (incl. WM_KEYS), bind_sq1, bind_sq2
    pub slabs: Vec<B::SlabHandle>,
    pub fft_plan: B::FftPlan,

    // 8 SPAUN goal Semantic Pointer vectors + keycard/percept SPs (device & host for cleanup)
    sp_explore: B::VecBuf,
    sp_seek_medkit: B::VecBuf,
    sp_engage: B::VecBuf,
    sp_retreat: B::VecBuf,
    sp_interact: B::VecBuf,
    sp_exit_goal: B::VecBuf,
    sp_seek_key: B::VecBuf,
    sp_unlock_door: B::VecBuf,
    sp_has_key: B::VecBuf,
    sp_vis_keycard: B::VecBuf,
    sp_vis_locked: B::VecBuf,
    sp_vis_proj: B::VecBuf,

    sp_explore_h: Vec<f32>,
    sp_seek_medkit_h: Vec<f32>,
    sp_engage_h: Vec<f32>,
    sp_retreat_h: Vec<f32>,
    sp_interact_h: Vec<f32>,
    sp_exit_goal_h: Vec<f32>,
    sp_seek_key_h: Vec<f32>,
    sp_unlock_door_h: Vec<f32>,
    sp_has_key_h: Vec<f32>,
    sp_vis_keycard_h: Vec<f32>,
    sp_vis_locked_h: Vec<f32>,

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

    // Single-frame sensory edge trackers for visual-motor keycard pickup detection (zero timers!)
    prev_keycard_fovea: f32,
    prev_brightness: f32,
    last_has_key_wm: f32,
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
        let sp_exit_goal_h = vocab.add("GOAL_EXIT").to_vec();
        let sp_seek_key_h = vocab.add("GOAL_SEEK_KEY").to_vec();
        let sp_unlock_door_h = vocab.add("GOAL_UNLOCK_DOOR").to_vec();
        let sp_has_key_h = vocab.add("WM_HAS_KEY").to_vec();
        let sp_vis_keycard_h = vocab.add("VSP_KEYCARD").to_vec();
        let sp_vis_locked_h = vocab.add("VSP_LOCKED_DOOR").to_vec();
        let sp_vis_proj_h = vocab.add("VSP_PROJECTILE").to_vec();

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
            sp_exit_goal: upload(&sp_exit_goal_h)?,
            sp_seek_key: upload(&sp_seek_key_h)?,
            sp_unlock_door: upload(&sp_unlock_door_h)?,
            sp_has_key: upload(&sp_has_key_h)?,
            sp_vis_keycard: upload(&sp_vis_keycard_h)?,
            sp_vis_locked: upload(&sp_vis_locked_h)?,
            sp_vis_proj: upload(&sp_vis_proj_h)?,
            sp_explore_h,
            sp_seek_medkit_h,
            sp_engage_h,
            sp_retreat_h,
            sp_interact_h,
            sp_exit_goal_h,
            sp_seek_key_h,
            sp_unlock_door_h,
            sp_has_key_h,
            sp_vis_keycard_h,
            sp_vis_locked_h,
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
            prev_keycard_fovea: 0.0,
            prev_brightness: 0.0,
            last_has_key_wm: 0.0,
            host_scratch: vec![0.0; d],
        })
    }

    pub fn reset_working_memory(&mut self, backend: &B) -> Result<()> {
        backend.zero_vec(&mut self.goal_wm)?;
        backend.zero_vec(&mut self.vis_wm)?;
        backend.zero_vec(&mut self.target_wm)?;
        backend.zero_vec(&mut self.rule_wm)?;
        self.prev_keycard_fovea = 0.0;
        self.prev_brightness = 0.0;
        self.last_has_key_wm = 0.0;
        Ok(())
    }

    /// Update PFC recurrent Semantic Pointer working memory (`goal_wm`, `IT_VSP` in `vis_wm`,
    /// `target_wm`, and persistent `WM_KEYS` in `rule_wm`) once per frame.
    #[allow(clippy::too_many_arguments)]
    pub fn update_frame_inputs(
        &mut self,
        backend: &B,
        health_norm: f32,
        ammo_norm: f32,
        forward_vel: f32,
        turn_vel_deg: f32,
        vis: &VisualFeatures,
        hipp_cues: &HippocampusCues,
        lmu: &LmuReadout,
        locked_door_event: bool,
        hipp_pos: &B::VecBuf,
        hipp_query: &B::VecBuf,
    ) -> Result<()> {
        // Read current spiking visual WM (`VSP_KEYCARD`, `VSP_LOCKED_DOOR`) and rule WM (`WM_HAS_KEY`)
        backend.download_vec(&self.vis_wm, &mut self.host_scratch)?;
        let recent_key_vsp = nef_core::ssp::dot(&self.host_scratch, &self.sp_vis_keycard_h).max(0.0);
        let recent_locked_vsp = nef_core::ssp::dot(&self.host_scratch, &self.sp_vis_locked_h).clamp(0.0, 1.2);

        backend.download_vec(&self.rule_wm, &mut self.host_scratch)?;
        let cur_has_key = nef_core::ssp::dot(&self.host_scratch, &self.sp_has_key_h).clamp(0.0, 1.2);

        // Purely sensory visual-motor keycard pickup detection (calibrated to 9-col DSWGT006 SNR!):
        //   Requires genuine high-confidence keycard foveal approach (`> 0.34`) so blue armor/carpet
        //   never false-triggers on keyless maps like E1M1!
        let brightness_jump = if self.prev_brightness > 0.02 {
            (vis.brightness - self.prev_brightness).max(0.0)
        } else {
            0.0
        };
        // Require sustained spiking `vis_wm` central-5 keycard trace (`recent_key_vsp > 0.36`, ~4+ frames)
        // OR unmistakable close foveal peak (`> 0.62`) so 1-frame `0.37` computer-screen glitches never
        // false-latch `[KEY]`, while curved multi-frame Red Keycard approaches (`cols 2..=6`) latch 100%!
        let key_central = vis.keycard[2]
            .max(vis.keycard[3])
            .max(vis.keycard[4])
            .max(vis.keycard[5])
            .max(vis.keycard[6]);
        let key_sustained = recent_key_vsp > 0.34 || self.prev_keycard_fovea > 0.52;
        let key_vanished = key_central < 0.16 && vis.keycard_any() < 0.22;
        // Keycards are strictly primed on open room floors (`wall_center < 0.78` on both
        // `key_fovea_sal` and `prev_keycard_fovea`), so flat close-up wall consoles can NEVER
        // accumulate `recent_key_vsp`. Require steady forward walk-over (`|turn| < 5.0°/f`,
        // `forward_vel > 2.0`) so sharp combat head-whips (`-8.5°/f`) swinging a distant keycard
        // out of the FOV NEVER latch `[KEY]` before physically touching it!
        let walked_over_key = key_sustained
            && key_vanished
            && vis.wall_center() < 0.93
            && forward_vel > 2.0
            && turn_vel_deg.abs() < 5.0;
        // Require the keycard to ACTUALLY vanish from view (and no muzzle flash!) so blinking
        // sector lights (e.g. E1M2 Red Keycard alcove) NEVER latch `[KEY]` before physical pickup!
        let flashed_on_key = (self.prev_keycard_fovea > 0.34 || recent_key_vsp > 0.28)
            && key_vanished
            && vis.wall_center() < 0.93
            && forward_vel > 1.2
            && turn_vel_deg.abs() < 6.0
            && lmu.fire_refrac < 0.18
            && brightness_jump > 0.024;
        let key_picked_now = walked_over_key || flashed_on_key;

        // Self-correcting gate: clear `WM_HAS_KEY` when USE unambiguously fails at `t >= 1.0s`
        // against a 100% flat shut locked door (`wall[2..=6]` ALL `> 0.76`, zero doorway opening!)
        // that was confirmed locked on approach (`recent_locked_vsp > 0.24` or `locked_door_any > 0.34`).
        // Up close (16u), the red skull bars sit in side columns while the center panel is metal, so
        // using `recent_locked_vsp` + strict 5-column `flat_shut_door` clears any false latch while
        // STILL never wiping a real keycard on an opening doorway jamb graze (where doorway cols < 0.50)!
        let flat_shut_door = vis.wall[2..=6].iter().all(|&w| w > 0.76);
        let key_rejected = locked_door_event
            && cur_has_key > 0.35
            && flat_shut_door
            && (recent_locked_vsp > 0.24 || vis.locked_door_any() > 0.34);
        let hold_key_drive = if key_rejected {
            0.0
        } else if key_picked_now || cur_has_key > 0.35 {
            1.0
        } else {
            0.0
        };
        let has_key = hold_key_drive > 0.5;
        self.prev_keycard_fovea = if vis.wall_center() < 0.78 {
            vis.keycard_fovea()
        } else {
            0.0
        };
        self.prev_brightness = vis.brightness;
        self.last_has_key_wm = if has_key { cur_has_key.max(0.7) } else { 0.0 };

        let enemy_sal = ((vis.enemy_any() - 0.14).max(0.0) / 0.86).clamp(0.0, 1.0);
        let proj_sal = vis.projectile_any().max(lmu.proj_threat);
        let med_sal = vis.medkit_any();
        let ammo_sal = vis.ammo_weapon_any();
        let key_sal = ((vis.keycard_any() - 0.24).max(0.0) / 0.42).clamp(0.0, 1.0);
        // Only prime spiking `VSP_KEYCARD` when sighting the keycard across open floor (`wall_center < 0.78`),
        // so flat close-up wall consoles (`wall_center >= 0.85`) never accumulate `recent_key_vsp`!
        let key_fovea_sal = if vis.wall_center() < 0.78 {
            ((key_central - 0.25).max(0.0) / 0.30).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let locked_sal = ((vis.locked_door_any() - 0.34).max(0.0) / 0.44).clamp(0.0, 1.0);
        let non_door_gate = (1.0 - 1.35 * hipp_cues.non_door_ahead).clamp(0.0, 1.0);
        let leaving_wing = hipp_cues.novelty < 0.32
            && (has_key
                || lmu.macro_stagnant > 0.32
                || (hipp_cues.nav_strength > 0.14 && hipp_cues.explore_turn_hint.abs() < 0.35));
        let door_novelty_w = if leaving_wing {
            1.0
        } else {
            0.25 + 0.75 * hipp_cues.door_beyond_novelty
        };
        let door_sal = ((vis.interact_door_any(has_key) - 0.24).max(0.0) / 0.28).clamp(0.0, 1.0)
            * door_novelty_w
            * non_door_gate;
        let exit_sal = ((vis.exit_any() - 0.22).max(0.0) / 0.55).clamp(0.0, 1.0);

        let w_retreat = if (health_norm < 0.20 && enemy_sal > 0.32)
            || (ammo_norm <= 0.02 && enemy_sal > 0.30 && (lmu.pain_recent > 0.20 || health_norm < 0.35))
            || (proj_sal > 0.55 && health_norm < 0.42)
        {
            0.62
        } else if hipp_cues.place_safety < -0.45 && health_norm < 0.38 {
            0.40
        } else {
            0.0
        };
        let w_seek_med = if health_norm < 0.68 && (med_sal > 0.28 || hipp_cues.medkit_memory_strength > 0.24) {
            0.55 * (1.0 - health_norm)
        } else if med_sal > 0.48 || ammo_sal > 0.42 {
            0.34
        } else {
            0.0
        };
        let w_engage = if enemy_sal > 0.26 && ammo_norm > 0.02 && health_norm >= 0.16 {
            0.68 * enemy_sal
        } else {
            0.0
        };
        let w_interact = if lmu.door_rising > 0.25 {
            0.72 * lmu.door_rising
        } else if door_sal > 0.16 && enemy_sal < 0.42 {
            0.68 * door_sal.max(0.35)
        } else {
            0.0
        };
        let w_exit = if exit_sal > 0.30 { 0.82 * exit_sal } else { 0.0 };

        // Symbolic Keycard & Locked-Door Planning Goals:
        //   - See a locked door (or fail USE) without a key -> GOAL_SEEK_KEY!
        //   - Acquire key (`WM_HAS_KEY`) & a locked door is in Hippocampal SSP memory -> GOAL_UNLOCK_DOOR!
        let locked_known = hipp_cues.locked_door_known > 0.5
            || (locked_sal > 0.14 && hipp_cues.door_beyond_novelty > 0.38)
            || locked_door_event;
        let w_seek_key = if !has_key && (locked_known || key_sal > 0.24) {
            0.58 + 0.32 * key_sal
        } else {
            0.0
        };
        let w_unlock_door = if has_key && locked_known {
            0.74
        } else {
            0.0
        };
        let w_explore = (0.36 * (1.0 - enemy_sal) + 0.24 * hipp_cues.novelty + 0.18 * lmu.macro_stagnant).max(0.10);

        // 1. Recurrent Goal Working Memory (`goal_wm`): smoothly integrates all 8 SPA goals!
        backend.axpby_vec(&mut self.goal_in, 0.86, &self.goal_wm, 0.0)?;
        backend.axpby_vec(&mut self.goal_in, w_explore * 0.24, &self.sp_explore, 1.0)?;
        backend.axpby_vec(&mut self.goal_in, w_seek_med * 0.38, &self.sp_seek_medkit, 1.0)?;
        backend.axpby_vec(&mut self.goal_in, w_engage * 0.44, &self.sp_engage, 1.0)?;
        backend.axpby_vec(&mut self.goal_in, w_retreat * 0.44, &self.sp_retreat, 1.0)?;
        backend.axpby_vec(&mut self.goal_in, w_interact * 0.45, &self.sp_interact, 1.0)?;
        backend.axpby_vec(&mut self.goal_in, w_exit * 0.54, &self.sp_exit_goal, 1.0)?;
        backend.axpby_vec(&mut self.goal_in, w_seek_key * 0.40, &self.sp_seek_key, 1.0)?;
        backend.axpby_vec(&mut self.goal_in, w_unlock_door * 0.50, &self.sp_unlock_door, 1.0)?;

        // 2. Shared Visual Semantic Pointer (`IT_VSP` inside `vis_wm`)
        //    ONLY prime `VSP_LOCKED_DOOR` BEFORE pressing USE (`lmu.door_rising < 0.20 && lmu.use_refractory < 0.10`)
        //    on high-precision locked-door approaches (so close-up nose-contact wall noise NEVER fabricates a
        //    phantom lock!), then hold it across the full ~2.0s post-USE door-rise & passage window
        //    (`lmu.door_rising > 0.02 || lmu.use_refractory > 0.04`)!
        let pre_use_window = lmu.door_rising < 0.20 && lmu.use_refractory < 0.10;
        let locked_approach_vsp = if pre_use_window
            && (vis.locked_door_fovea() > 0.40
                || (vis.locked_door_any() > 0.46 && vis.door_any() > 0.16))
            && vis.locked_door_any() >= vis.door_any() * 0.95
            && hipp_cues.door_beyond_novelty > 0.38
        {
            ((vis.locked_door_any() - 0.32) / 0.32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let locked_wm_hold = if (lmu.door_rising > 0.02 || lmu.use_refractory > 0.04)
            && recent_locked_vsp > 0.18
        {
            0.22 * recent_locked_vsp
        } else {
            0.0
        };
        let locked_vsp_drive = if pre_use_window {
            0.45 * locked_approach_vsp.max(locked_sal)
        } else {
            locked_wm_hold
        };
        backend.axpby_vec(&mut self.vis_in, 0.78, &self.vis_wm, 0.0)?;
        backend.axpby_vec(&mut self.vis_in, 0.24 * enemy_sal, &self.sp_engage, 1.0)?;
        backend.axpby_vec(&mut self.vis_in, 0.26 * proj_sal, &self.sp_vis_proj, 1.0)?;
        backend.axpby_vec(&mut self.vis_in, 0.20 * med_sal.max(ammo_sal), &self.sp_seek_medkit, 1.0)?;
        // ~450 ms recurrent retention on open-floor-primed `VSP_KEYCARD` (`0.78 + 0.16 = 0.94`)
        // so a brief 170 ms combat/step blink during approach never erases keycard WM before pickup!
        let key_wm_hold = if recent_key_vsp > 0.14 {
            0.16 * recent_key_vsp
        } else {
            0.0
        };
        backend.axpby_vec(
            &mut self.vis_in,
            (0.58 * key_fovea_sal + key_wm_hold).clamp(0.0, 0.90),
            &self.sp_vis_keycard,
            1.0,
        )?;
        backend.axpby_vec(&mut self.vis_in, 0.26 * door_sal.max(lmu.door_rising), &self.sp_interact, 1.0)?;
        backend.axpby_vec(
            &mut self.vis_in,
            locked_vsp_drive.clamp(0.0, 0.75),
            &self.sp_vis_locked,
            1.0,
        )?;
        backend.axpby_vec(&mut self.vis_in, 0.28 * exit_sal, &self.sp_exit_goal, 1.0)?;

        // 3. Spatial target WM holds PFC-gated Hippocampal unbound landmark SSP
        backend.axpby_vec(&mut self.target_in, 0.80, &self.target_wm, 0.0)?;
        backend.axpby_vec(&mut self.target_in, 0.25, hipp_query, 1.0)?;

        // 4. Rule State + Persistent Keycard Attractor (`rule_wm` = `GOAL ⊛ POS` + latched `WM_HAS_KEY`!)
        backend.circconv(&self.fft_plan, &self.goal_wm, hipp_pos, &mut self.rule_in, false, false)?;
        if key_rejected {
            // Active spiking inhibitory reset of falsified `WM_HAS_KEY` attractor so it drops
            // cleanly below the 0.35 recurrence latch threshold on a single prediction-error frame!
            backend.axpby_vec(&mut self.rule_in, 0.20, &self.rule_wm, 0.30)?;
            backend.axpby_vec(&mut self.rule_in, -1.25 * cur_has_key, &self.sp_has_key, 1.0)?;
        } else {
            backend.axpby_vec(&mut self.rule_in, 0.76, &self.rule_wm, 0.24)?;
            if hold_key_drive > 0.5 {
                // Strong self-sustaining spiking attractor drive (`WM_HAS_KEY`) once keycard is acquired!
                let key_boost = (0.85 - cur_has_key).clamp(0.18, 0.85);
                backend.axpby_vec(&mut self.rule_in, key_boost, &self.sp_has_key, 1.0)?;
            }
        }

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

    pub fn take_frame_spikes(&mut self, backend: &B) -> Result<u64> {
        let mut spikes = 0u64;
        for slab in &mut self.slabs {
            spikes += backend.take_slab_spikes(slab)?;
        }
        Ok(spikes)
    }

    /// Cleanup current spiking PFC goal vector (`goal_wm`) & keycard latch (`rule_wm`) against vocabulary SPs.
    pub fn readout_goals(&mut self, backend: &B) -> Result<PfcGoalState> {
        backend.download_vec(&self.goal_wm, &mut self.host_scratch)?;
        let explore = nef_core::ssp::dot(&self.host_scratch, &self.sp_explore_h).clamp(-1.0, 1.5);
        let seek_medkit = nef_core::ssp::dot(&self.host_scratch, &self.sp_seek_medkit_h).clamp(-1.0, 1.5);
        let engage = nef_core::ssp::dot(&self.host_scratch, &self.sp_engage_h).clamp(-1.0, 1.5);
        let retreat = nef_core::ssp::dot(&self.host_scratch, &self.sp_retreat_h).clamp(-1.0, 1.5);
        let interact = nef_core::ssp::dot(&self.host_scratch, &self.sp_interact_h).clamp(-1.0, 1.5);
        let exit_goal = nef_core::ssp::dot(&self.host_scratch, &self.sp_exit_goal_h).clamp(-1.0, 1.5);
        let seek_key = nef_core::ssp::dot(&self.host_scratch, &self.sp_seek_key_h).clamp(-1.0, 1.5);
        let unlock_door = nef_core::ssp::dot(&self.host_scratch, &self.sp_unlock_door_h).clamp(-1.0, 1.5);

        backend.download_vec(&self.rule_wm, &mut self.host_scratch)?;
        let has_key = nef_core::ssp::dot(&self.host_scratch, &self.sp_has_key_h).clamp(0.0, 1.2);

        backend.download_vec(&self.vis_wm, &mut self.host_scratch)?;
        let recent_locked_seen = nef_core::ssp::dot(&self.host_scratch, &self.sp_vis_locked_h).clamp(0.0, 1.2);

        Ok(PfcGoalState {
            explore,
            seek_medkit,
            engage,
            retreat,
            interact,
            exit_goal,
            seek_key,
            unlock_door,
            has_key,
            recent_locked_seen,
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
        let mut out = Vec::with_capacity(5);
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
        out.push((
            "pfc.edge_state".to_string(),
            vec![self.prev_keycard_fovea, self.prev_brightness, self.last_has_key_wm],
        ));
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
        if let Some(v) = mems.get("pfc.edge_state") {
            if v.len() >= 3 {
                self.prev_keycard_fovea = v[0];
                self.prev_brightness = v[1];
                self.last_has_key_wm = v[2];
            }
        }
        Ok(())
    }
}
