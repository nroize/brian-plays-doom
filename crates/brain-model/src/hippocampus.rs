//! Spiking Hippocampus & Entorhinal Cortex:
//! - High-D Spatial Semantic Pointer (`SSP`, up to `D = 65,536`) cognitive map for
//!   walls, doors, locked doors, medkits/keys/exits, enemies, and visited exploration trail
//! - FFT circular convolution binding/unbinding (`Kernel 4`) + NEF spiking `Product` slabs
//! - Top-down PFC-gated SSP query unbinding (`LOCKED_DOOR^-1`, `EXIT^-1`, `KEY^-1`, `MEDKIT^-1`, `DOOR^-1`)
//! - Multi-range (140u + 320u) 7-direction SSP frontier navigation for large multi-room DOOM levels
//! - Multi-scale 2-D Place-Cell Map with live online `Voja` + `PES` plasticity (`Kernel 5`)

use crate::config::{ScaleConfig, NUM_PLACE_SCALES};
use crate::visual_cortex::VisualFeatures;
use nef_core::{ComputeBackend, Result, SlabMutableState, SspSpace, Vocabulary};
use serde::{Deserialize, Serialize};

/// Top-down PFC-selected landmark tag to unbind from the spiking Hippocampal SSP memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum HippQueryMode {
    #[default]
    Medkit,
    Door,
    LockedDoor,
    Key,
    Exit,
}

/// 4-channel decoded 2-D Hippocampal SSP cognitive map heatmap (`grid_res x grid_res` each).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HippocampalMapSnapshot {
    pub grid_res: usize,
    pub bounds: (f32, f32, f32, f32),
    pub agent_x: f32,
    pub agent_y: f32,
    pub agent_angle_rad: f32,
    pub walls: Vec<f32>,
    pub items: Vec<f32>,
    pub enemies: Vec<f32>,
    pub visited: Vec<f32>,
}

/// Egocentric navigation signals read out from the spiking Hippocampus for PFC & Basal Ganglia.
#[derive(Clone, Copy, Debug, Default)]
pub struct HippocampusCues {
    /// Predicted local safety (negative = danger) from live 2-D Voja+PES place cells
    pub place_safety: f32,
    /// Predicted local reward value from live 2-D Voja+PES place cells
    pub place_reward: f32,
    /// Exploration novelty of current position (1.0 = unvisited, 0.0 = heavily visited)
    pub novelty: f32,
    /// Relative turn angle `[-1, 1]` toward strongest memorized medkit in the SSP map
    pub medkit_turn_hint: f32,
    /// Strength `[0, 1]` of memorized medkit signal
    pub medkit_memory_strength: f32,
    /// Relative turn angle `[-1, 1]` toward the least-visited open multi-range frontier
    pub explore_turn_hint: f32,
    /// Relative turn angle `[-1, 1]` toward the PFC-queried spatial landmark (locked door / exit / key / door)
    pub goal_turn_hint: f32,
    /// Strength `[0, 1]` of the PFC-queried spatial landmark in SSP memory
    pub goal_memory_strength: f32,
}

impl HippocampusCues {
    pub fn as_array(&self) -> [f32; 8] {
        [
            self.place_safety,
            self.place_reward,
            self.novelty,
            self.medkit_turn_hint,
            self.medkit_memory_strength,
            self.explore_turn_hint,
            self.goal_turn_hint,
            self.goal_memory_strength,
        ]
    }

    pub fn from_slice(v: &[f32]) -> Option<Self> {
        if v.len() >= 8 {
            Some(Self {
                place_safety: v[0],
                place_reward: v[1],
                novelty: v[2],
                medkit_turn_hint: v[3],
                medkit_memory_strength: v[4],
                explore_turn_hint: v[5],
                goal_turn_hint: v[6],
                goal_memory_strength: v[7],
            })
        } else if v.len() == 6 {
            Some(Self {
                place_safety: v[0],
                place_reward: v[1],
                novelty: v[2],
                medkit_turn_hint: v[3],
                medkit_memory_strength: v[4],
                explore_turn_hint: v[5],
                goal_turn_hint: 0.0,
                goal_memory_strength: 0.0,
            })
        } else {
            None
        }
    }
}

pub struct Hippocampus<B: ComputeBackend> {
    pub ssp_dim: usize,
    pub map_bounds: (f32, f32, f32, f32),
    pub ssp: SspSpace,

    // 8 SSP slabs (pos, map_walls, map_items, map_enemies, map_visited, bind_sq1, bind_sq2, query_out)
    pub ssp_slabs: Vec<B::SlabHandle>,
    // 1 multi-scale 2-D Voja+PES place-cell slab (100M neurons at flex scale)
    pub place_cells: B::SlabHandle,
    pub fft_plan: B::FftPlan,

    // Semantic pointer tags on device (superposed cleanly in existing SSP memory slabs -> 0 extra VRAM)
    tag_wall: B::VecBuf,
    tag_item: B::VecBuf,
    tag_enemy: B::VecBuf,
    tag_visited: B::VecBuf,
    tag_door: B::VecBuf,
    tag_locked_door: B::VecBuf,
    tag_key: B::VecBuf,
    tag_exit: B::VecBuf,

    // Host copies of tags for fast heatmap & frontier unbinding
    tag_wall_h: Vec<f32>,
    tag_item_h: Vec<f32>,
    tag_enemy_h: Vec<f32>,
    tag_visited_h: Vec<f32>,

    // Device state vectors (length D)
    pos_in: B::VecBuf,
    pos_decoded: B::VecBuf,
    pos_filt: B::VecBuf,

    walls_in: B::VecBuf,
    walls_decoded: B::VecBuf,
    walls_mem: B::VecBuf,

    items_in: B::VecBuf,
    items_decoded: B::VecBuf,
    items_mem: B::VecBuf,

    enemies_in: B::VecBuf,
    enemies_decoded: B::VecBuf,
    enemies_mem: B::VecBuf,

    visited_in: B::VecBuf,
    visited_decoded: B::VecBuf,
    visited_mem: B::VecBuf,

    // Spiking Product (sq1, sq2) + FFT bind/unbind scratch vectors
    bind_a: B::VecBuf,
    bind_sq1_in: B::VecBuf,
    bind_sq2_in: B::VecBuf,
    bind_sq1_out: B::VecBuf,
    bind_sq2_out: B::VecBuf,
    bind_out: B::VecBuf,
    query_in: B::VecBuf,
    query_decoded: B::VecBuf,
    query_filt: B::VecBuf,

    // 2-D place-cell device vectors (`NUM_PLACE_SCALES * 2`)
    place_in: B::VecBuf,
    place_decoded: B::VecBuf,
    place_filt: B::VecBuf,
    place_err: B::VecBuf,

    // Last agent pose, dynamic map viewport origin & active query mode
    pub last_x: f32,
    pub last_y: f32,
    pub last_angle_rad: f32,
    pub last_pes_delta: f32,
    last_query_mode: HippQueryMode,
    bounds_initialized: bool,
    origin_x: f32,
    origin_y: f32,
    host_scratch_d: Vec<f32>,
    host_scratch_wall: Vec<f32>,
    place_voja_lr: f32,
    place_pes_lr: f32,
}

impl<B: ComputeBackend> Hippocampus<B> {
    pub fn new(backend: &B, cfg: &ScaleConfig, vocab: &mut Vocabulary) -> Result<Self> {
        let ssp = SspSpace::new(cfg.ssp_dim, cfg.ssp_length_scale, cfg.seed + 250);
        let ssp_specs = cfg.hippocampus_ssp_specs();
        let mut ssp_slabs = Vec::with_capacity(ssp_specs.len());
        for spec in &ssp_specs {
            ssp_slabs.push(backend.create_slab(spec)?);
        }

        let place_spec = cfg.place_cell_spec();
        let (place_voja_lr, place_pes_lr) = match place_spec.plastic {
            nef_core::PlasticMode::VojaPes {
                voja_lr, pes_lr, ..
            } => (voja_lr, pes_lr),
            _ => (2e-3, 5e-4),
        };
        let place_cells = backend.create_slab(&place_spec)?;
        let fft_plan = backend.create_fft_plan(cfg.ssp_dim)?;

        let tag_wall_h = vocab.add("WALL").to_vec();
        let tag_item_h = vocab.add("MEDKIT").to_vec();
        let tag_enemy_h = vocab.add("ENEMY").to_vec();
        let tag_visited_h = vocab.add("VISITED").to_vec();
        let tag_door_h = vocab.add("DOOR").to_vec();
        let tag_locked_door_h = vocab.add("LOCKED_DOOR").to_vec();
        let tag_key_h = vocab.add("KEY").to_vec();
        let tag_exit_h = vocab.add("EXIT").to_vec();

        let make_tag = |h: &[f32]| -> Result<B::VecBuf> {
            let mut v = backend.alloc_vec(cfg.ssp_dim)?;
            backend.upload_vec(&mut v, h)?;
            Ok(v)
        };

        let d = cfg.ssp_dim;
        let p_len = NUM_PLACE_SCALES * 2;
        Ok(Self {
            ssp_dim: d,
            map_bounds: cfg.map_bounds,
            ssp,
            ssp_slabs,
            place_cells,
            fft_plan,
            tag_wall: make_tag(&tag_wall_h)?,
            tag_item: make_tag(&tag_item_h)?,
            tag_enemy: make_tag(&tag_enemy_h)?,
            tag_visited: make_tag(&tag_visited_h)?,
            tag_door: make_tag(&tag_door_h)?,
            tag_locked_door: make_tag(&tag_locked_door_h)?,
            tag_key: make_tag(&tag_key_h)?,
            tag_exit: make_tag(&tag_exit_h)?,
            tag_wall_h,
            tag_item_h,
            tag_enemy_h,
            tag_visited_h,
            pos_in: backend.alloc_vec(d)?,
            pos_decoded: backend.alloc_vec(d)?,
            pos_filt: backend.alloc_vec(d)?,
            walls_in: backend.alloc_vec(d)?,
            walls_decoded: backend.alloc_vec(d)?,
            walls_mem: backend.alloc_vec(d)?,
            items_in: backend.alloc_vec(d)?,
            items_decoded: backend.alloc_vec(d)?,
            items_mem: backend.alloc_vec(d)?,
            enemies_in: backend.alloc_vec(d)?,
            enemies_decoded: backend.alloc_vec(d)?,
            enemies_mem: backend.alloc_vec(d)?,
            visited_in: backend.alloc_vec(d)?,
            visited_decoded: backend.alloc_vec(d)?,
            visited_mem: backend.alloc_vec(d)?,
            bind_a: backend.alloc_vec(d)?,
            bind_sq1_in: backend.alloc_vec(d)?,
            bind_sq2_in: backend.alloc_vec(d)?,
            bind_sq1_out: backend.alloc_vec(d)?,
            bind_sq2_out: backend.alloc_vec(d)?,
            bind_out: backend.alloc_vec(d)?,
            query_in: backend.alloc_vec(d)?,
            query_decoded: backend.alloc_vec(d)?,
            query_filt: backend.alloc_vec(d)?,
            place_in: backend.alloc_vec(p_len)?,
            place_decoded: backend.alloc_vec(p_len)?,
            place_filt: backend.alloc_vec(p_len)?,
            place_err: backend.alloc_vec(p_len)?,
            last_x: 0.0,
            last_y: 0.0,
            last_angle_rad: 0.0,
            last_pes_delta: 0.0,
            last_query_mode: HippQueryMode::Medkit,
            bounds_initialized: false,
            origin_x: 0.0,
            origin_y: 0.0,
            host_scratch_d: vec![0.0; d],
            host_scratch_wall: vec![0.0; d],
            place_voja_lr,
            place_pes_lr,
        })
    }

    /// Clear transient episodic SSP map buffers for a new episode while preserving
    /// online-learned Voja encoders and PES decoders in the 2-D place cells!
    pub fn reset_episodic_map(&mut self, backend: &B) -> Result<()> {
        self.bounds_initialized = false;
        self.last_query_mode = HippQueryMode::Medkit;
        backend.zero_vec(&mut self.pos_filt)?;
        backend.zero_vec(&mut self.walls_mem)?;
        backend.zero_vec(&mut self.items_mem)?;
        backend.zero_vec(&mut self.enemies_mem)?;
        backend.zero_vec(&mut self.visited_mem)?;
        backend.zero_vec(&mut self.query_filt)?;
        Ok(())
    }

    /// Encode current agent pose + detected visual landmarks into device SSP & 2D place inputs
    /// (called once per DOOM frame at 35 Hz).
    #[allow(clippy::too_many_arguments)]
    pub fn update_frame_inputs(
        &mut self,
        backend: &B,
        x: f32,
        y: f32,
        angle_rad: f32,
        vis: &VisualFeatures,
        reward_signal: f32,
        damage_signal: f32,
        query_mode: HippQueryMode,
        record_locked_door_ahead: bool,
    ) -> Result<()> {
        // Auto-center SSP map viewport on first frame (or large teleport/episode jump),
        // and smoothly expand square bounds if the agent walks near an edge!
        if !self.bounds_initialized || (x - self.last_x).hypot(y - self.last_y) > 400.0 {
            self.bounds_initialized = true;
            self.origin_x = x;
            self.origin_y = y;
            self.map_bounds = (x - 700.0, x + 700.0, y - 700.0, y + 700.0);
        } else {
            let (mut x_min, mut x_max, mut y_min, mut y_max) = self.map_bounds;
            let margin = 240.0_f32;
            let mut changed = false;
            if x - margin < x_min {
                x_min = x - margin;
                changed = true;
            }
            if x + margin > x_max {
                x_max = x + margin;
                changed = true;
            }
            if y - margin < y_min {
                y_min = y - margin;
                changed = true;
            }
            if y + margin > y_max {
                y_max = y + margin;
                changed = true;
            }
            if changed {
                let cx = 0.5 * (x_min + x_max);
                let cy = 0.5 * (y_min + y_max);
                let half = 0.5 * (x_max - x_min).max(y_max - y_min).max(1400.0);
                self.map_bounds = (cx - half, cx + half, cy - half, cy + half);
            }
        }

        self.last_x = x;
        self.last_y = y;
        self.last_angle_rad = angle_rad;
        self.last_query_mode = query_mode;

        // 1. Upload agent position SSP S(x, y)
        let pos_vec = self.ssp.encode(x, y);
        backend.upload_vec(&mut self.pos_in, &pos_vec)?;

        // 2. Bind VISITED ⊛ S(x, y) via FFT circular convolution on device
        backend.circconv(&self.fft_plan, &self.tag_visited, &self.pos_in, &mut self.bind_out, false, false)?;
        // Long-horizon leaky write into visited_in (0.996 retention handles multi-minute DOOM levels)
        backend.axpby_vec(&mut self.visited_in, 0.996, &self.visited_mem, 0.0)?;
        backend.axpby_vec(&mut self.visited_in, 0.12, &self.bind_out, 1.0)?;

        // 3. Project visually detected walls, doors, locked doors, medkits, keys, exits, and enemies
        let (sin_a, cos_a) = angle_rad.sin_cos();
        let look_dist = 95.0_f32;
        let wx = x + cos_a * look_dist;
        let wy = y + sin_a * look_dist;

        // Walls + Doors + Locked Doors memory slab (`walls_in` / `walls_mem`)
        backend.axpby_vec(&mut self.walls_in, 0.995, &self.walls_mem, 0.0)?;
        let wall_strength = vis.wall_center.max(0.5 * (vis.wall_left + vis.wall_right));
        if wall_strength > 0.38 {
            let wall_ssp = self.ssp.encode(wx, wy);
            backend.upload_vec(&mut self.bind_a, &wall_ssp)?;
            backend.circconv(&self.fft_plan, &self.tag_wall, &self.bind_a, &mut self.bind_out, false, false)?;
            backend.axpby_vec(&mut self.walls_in, 0.15 * wall_strength, &self.bind_out, 1.0)?;
        }
        let door_strength = vis
            .door_switch_center
            .max(vis.door_switch_left)
            .max(vis.door_switch_right);
        if door_strength > 0.28 {
            let side_offset = (vis.door_switch_right - vis.door_switch_left) * 0.45;
            let (ds, dc) = (angle_rad - side_offset).sin_cos();
            let dx = x + dc * 125.0;
            let dy = y + ds * 125.0;
            let door_ssp = self.ssp.encode(dx, dy);
            backend.upload_vec(&mut self.bind_a, &door_ssp)?;
            backend.circconv(&self.fft_plan, &self.tag_door, &self.bind_a, &mut self.bind_out, false, false)?;
            backend.axpby_vec(&mut self.walls_in, 0.22 * door_strength, &self.bind_out, 1.0)?;
        }
        if record_locked_door_ahead {
            let lock_ssp = self.ssp.encode(wx, wy);
            backend.upload_vec(&mut self.bind_a, &lock_ssp)?;
            backend.circconv(&self.fft_plan, &self.tag_locked_door, &self.bind_a, &mut self.bind_out, false, false)?;
            backend.axpby_vec(&mut self.walls_in, 0.45, &self.bind_out, 1.0)?;
        }

        // Items memory slab (`items_in` / `items_mem`): superposes MEDKIT, KEY, and EXIT!
        backend.axpby_vec(&mut self.items_in, 0.997, &self.items_mem, 0.0)?;
        let med_strength = vis.medkit_center.max(vis.medkit_left).max(vis.medkit_right);
        if med_strength > 0.20 {
            let side_offset = (vis.medkit_right - vis.medkit_left) * 0.45;
            let (ms, mc) = (angle_rad - side_offset).sin_cos();
            let mx = x + mc * 130.0;
            let my = y + ms * 130.0;
            let med_ssp = self.ssp.encode(mx, my);
            backend.upload_vec(&mut self.bind_a, &med_ssp)?;
            backend.circconv(&self.fft_plan, &self.tag_item, &self.bind_a, &mut self.bind_out, false, false)?;
            backend.axpby_vec(&mut self.items_in, 0.25 * med_strength, &self.bind_out, 1.0)?;
        }
        let key_strength = vis.ammo_key_center.max(vis.ammo_key_left).max(vis.ammo_key_right);
        if key_strength > 0.25 {
            let side_offset = (vis.ammo_key_right - vis.ammo_key_left) * 0.45;
            let (ks, kc) = (angle_rad - side_offset).sin_cos();
            let kx = x + kc * 130.0;
            let ky = y + ks * 130.0;
            let key_ssp = self.ssp.encode(kx, ky);
            backend.upload_vec(&mut self.bind_a, &key_ssp)?;
            backend.circconv(&self.fft_plan, &self.tag_key, &self.bind_a, &mut self.bind_out, false, false)?;
            backend.axpby_vec(&mut self.items_in, 0.26 * key_strength, &self.bind_out, 1.0)?;
        }
        let exit_strength = vis.exit_goal_center.max(vis.exit_goal_left).max(vis.exit_goal_right);
        if exit_strength > 0.24 {
            let side_offset = (vis.exit_goal_right - vis.exit_goal_left) * 0.45;
            let (exs, exc) = (angle_rad - side_offset).sin_cos();
            let ex = x + exc * 140.0;
            let ey = y + exs * 140.0;
            let exit_ssp = self.ssp.encode(ex, ey);
            backend.upload_vec(&mut self.bind_a, &exit_ssp)?;
            backend.circconv(&self.fft_plan, &self.tag_exit, &self.bind_a, &mut self.bind_out, false, false)?;
            backend.axpby_vec(&mut self.items_in, 0.35 * exit_strength, &self.bind_out, 1.0)?;
        }

        // Enemy sighting memory write (faster decay since enemies move)
        backend.axpby_vec(&mut self.enemies_in, 0.96, &self.enemies_mem, 0.0)?;
        let enemy_strength = vis.enemy_center.max(vis.enemy_left).max(vis.enemy_right);
        if enemy_strength > 0.18 {
            let side_offset = (vis.enemy_right - vis.enemy_left) * 0.45;
            let (es, ec) = (angle_rad - side_offset).sin_cos();
            let ex = x + ec * 150.0;
            let ey = y + es * 150.0;
            let enemy_ssp = self.ssp.encode(ex, ey);
            backend.upload_vec(&mut self.bind_a, &enemy_ssp)?;
            backend.circconv(&self.fft_plan, &self.tag_enemy, &self.bind_a, &mut self.bind_out, false, false)?;
            backend.axpby_vec(&mut self.enemies_in, 0.30 * enemy_strength, &self.bind_out, 1.0)?;
        }

        // 4. Prepare NEF spiking Product inputs for active spatial binding (`0.5*(a+b)` and `0.5*(a-b)`)
        backend.axpby_vec(&mut self.bind_sq1_in, 0.5, &self.pos_filt, 0.0)?;
        backend.axpby_vec(&mut self.bind_sq1_in, 0.5, &self.tag_visited, 1.0)?;
        backend.axpby_vec(&mut self.bind_sq2_in, 0.5, &self.pos_filt, 0.0)?;
        backend.axpby_vec(&mut self.bind_sq2_in, -0.5, &self.tag_visited, 1.0)?;

        // 5. Top-down PFC-gated SSP unbinding via FFT into `query_in`!
        match query_mode {
            HippQueryMode::Medkit => {
                backend.circconv(&self.fft_plan, &self.items_mem, &self.tag_item, &mut self.query_in, false, true)?;
            }
            HippQueryMode::Key => {
                backend.circconv(&self.fft_plan, &self.items_mem, &self.tag_key, &mut self.query_in, false, true)?;
            }
            HippQueryMode::Exit => {
                backend.circconv(&self.fft_plan, &self.items_mem, &self.tag_exit, &mut self.query_in, false, true)?;
            }
            HippQueryMode::Door => {
                backend.circconv(&self.fft_plan, &self.walls_mem, &self.tag_door, &mut self.query_in, false, true)?;
            }
            HippQueryMode::LockedDoor => {
                backend.circconv(&self.fft_plan, &self.walls_mem, &self.tag_locked_door, &mut self.query_in, false, true)?;
            }
        }

        // 6. Multi-scale periodic entorhinal grid/place coordinates (tiles cleanly across 3000+ unit levels!)
        let nx = (x - self.origin_x) / 1200.0;
        let ny = (y - self.origin_y) / 1200.0;
        let scales = [0.5_f32, 1.0, 2.0, 4.0];
        let mut p_in = [0.0_f32; NUM_PLACE_SCALES * 2];
        for (s_idx, &sc) in scales.iter().enumerate() {
            let px = (nx * sc * std::f32::consts::FRAC_PI_2).sin() * 0.707;
            let py = (ny * sc * std::f32::consts::FRAC_PI_2).sin() * 0.707;
            p_in[s_idx * 2] = px;
            p_in[s_idx * 2 + 1] = py;
        }
        backend.upload_vec(&mut self.place_in, &p_in)?;

        // Compute PES error for 2-D place cells: target = [safety_target, reward_target]
        let mut p_cur = [0.0_f32; NUM_PLACE_SCALES * 2];
        backend.download_vec(&self.place_filt, &mut p_cur)?;
        let safety_target = (-damage_signal - 0.5 * enemy_strength + 0.1).clamp(-1.0, 1.0);
        let reward_target = (reward_signal + 0.5 * med_strength + 0.4 * exit_strength).clamp(-1.0, 1.0);
        let mut p_err = [0.0_f32; NUM_PLACE_SCALES * 2];
        for s_idx in 0..NUM_PLACE_SCALES {
            p_err[s_idx * 2] = p_cur[s_idx * 2] - safety_target;
            p_err[s_idx * 2 + 1] = p_cur[s_idx * 2 + 1] - reward_target;
        }
        backend.upload_vec(&mut self.place_err, &p_err)?;

        Ok(())
    }

    /// Execute one `dt = 1 ms` spiking step across ALL Hippocampal SSP slabs + 2-D Voja/PES place cells (zero host sync).
    pub fn step_tick(&mut self, backend: &B, dt: f32) -> Result<()> {
        // 0: pos_ssp
        backend.encode_lif_and_decode(&mut self.ssp_slabs[0], &self.pos_in, &mut self.pos_decoded, dt)?;
        backend.lowpass_step(&mut self.pos_filt, &self.pos_decoded, 0.015, dt)?;

        // 1: map_walls (recurrent integrator: walls + doors + locked doors)
        backend.encode_lif_and_decode(&mut self.ssp_slabs[1], &self.walls_in, &mut self.walls_decoded, dt)?;
        backend.lowpass_step(&mut self.walls_mem, &self.walls_decoded, 0.04, dt)?;

        // 2: map_items (recurrent integrator: medkits + keys + exit)
        backend.encode_lif_and_decode(&mut self.ssp_slabs[2], &self.items_in, &mut self.items_decoded, dt)?;
        backend.lowpass_step(&mut self.items_mem, &self.items_decoded, 0.04, dt)?;

        // 3: map_enemies
        backend.encode_lif_and_decode(&mut self.ssp_slabs[3], &self.enemies_in, &mut self.enemies_decoded, dt)?;
        backend.lowpass_step(&mut self.enemies_mem, &self.enemies_decoded, 0.03, dt)?;

        // 4: map_visited
        backend.encode_lif_and_decode(&mut self.ssp_slabs[4], &self.visited_in, &mut self.visited_decoded, dt)?;
        backend.lowpass_step(&mut self.visited_mem, &self.visited_decoded, 0.04, dt)?;

        // 5 & 6: NEF spiking Product (`bind_sq1`, `bind_sq2`)
        backend.encode_lif_and_decode(&mut self.ssp_slabs[5], &self.bind_sq1_in, &mut self.bind_sq1_out, dt)?;
        backend.encode_lif_and_decode(&mut self.ssp_slabs[6], &self.bind_sq2_in, &mut self.bind_sq2_out, dt)?;

        // 7: query_out (PFC-gated unbound spatial landmark!)
        backend.encode_lif_and_decode(&mut self.ssp_slabs[7], &self.query_in, &mut self.query_decoded, dt)?;
        backend.lowpass_step(&mut self.query_filt, &self.query_decoded, 0.015, dt)?;

        // 2-D Place Cells + live Voja encoder adaptation + live PES value learning
        backend.encode_lif_and_decode(&mut self.place_cells, &self.place_in, &mut self.place_decoded, dt)?;
        backend.lowpass_step(&mut self.place_filt, &self.place_decoded, 0.02, dt)?;
        backend.voja_update_inplace(&mut self.place_cells, &self.place_in, 1.0, self.place_voja_lr, dt)?;
        backend.pes_update_inplace(&mut self.place_cells, &self.place_err, self.place_pes_lr, dt)?;

        Ok(())
    }

    /// Collect and reset accumulated spikes and PES weight-delta telemetry once per DOOM frame.
    pub fn take_frame_telemetry(&mut self, backend: &B) -> Result<u64> {
        let mut spikes = 0u64;
        for slab in &mut self.ssp_slabs {
            spikes += backend.take_slab_spikes(slab)?;
        }
        spikes += backend.take_slab_spikes(&mut self.place_cells)?;
        self.last_pes_delta = backend.take_slab_pes_delta(&mut self.place_cells)?;
        Ok(spikes)
    }

    /// Reference to device-resident current position SSP buffer (fed into PFC).
    pub fn pos_buffer(&self) -> &B::VecBuf {
        &self.pos_filt
    }

    /// Reference to device-resident PFC-gated unbound landmark target SSP (fed into PFC).
    pub fn query_buffer(&self) -> &B::VecBuf {
        &self.query_filt
    }

    /// Read out compact egocentric multi-range frontier & landmark navigation cues (35 Hz).
    pub fn readout_cues(&mut self, backend: &B) -> Result<HippocampusCues> {
        let mut p_cur = [0.0_f32; NUM_PLACE_SCALES * 2];
        backend.download_vec(&self.place_filt, &mut p_cur)?;
        let mut safety = 0.0_f32;
        let mut reward = 0.0_f32;
        for s in 0..NUM_PLACE_SCALES {
            safety += p_cur[s * 2];
            reward += p_cur[s * 2 + 1];
        }
        safety /= NUM_PLACE_SCALES as f32;
        reward /= NUM_PLACE_SCALES as f32;

        // 1. Multi-range (140u room-scale + 320u corridor-scale) 7-direction SSP frontier navigation!
        backend.download_vec(&self.visited_mem, &mut self.host_scratch_d)?;
        let unbound_vis = self.ssp.unbind(&self.host_scratch_d, &self.tag_visited_h);
        backend.download_vec(&self.walls_mem, &mut self.host_scratch_wall)?;
        let unbound_wall = self.ssp.unbind(&self.host_scratch_wall, &self.tag_wall_h);

        let cur_ssp = self.ssp.encode(self.last_x, self.last_y);
        let cur_visit = nef_core::ssp::dot(&unbound_vis, &cur_ssp).clamp(0.0, 1.0);
        let novelty = (1.0 - cur_visit).clamp(0.0, 1.0);

        // 7 egocentric bearings: [-135°, -90°, -45°, 0°, +45°, +90°, +135°] (+ = left, - = right)
        let bearings: [f32; 7] = [-2.356, -1.571, -0.785, 0.0, 0.785, 1.571, 2.356];
        let mut best_frontier_score = f32::NEG_INFINITY;
        let mut best_frontier_bearing = 0.0_f32;
        let mut left_novelty = 0.0_f32;
        let mut right_novelty = 0.0_f32;

        for &rel_ang in &bearings {
            let ang = self.last_angle_rad + rel_ang;
            let (sa, ca) = ang.sin_cos();
            let near_ssp = self.ssp.encode(self.last_x + ca * 140.0, self.last_y + sa * 140.0);
            let far_ssp = self.ssp.encode(self.last_x + ca * 320.0, self.last_y + sa * 320.0);

            let v_near = nef_core::ssp::dot(&unbound_vis, &near_ssp).clamp(0.0, 1.5);
            let v_far = nef_core::ssp::dot(&unbound_vis, &far_ssp).clamp(0.0, 1.5);
            let w_near = nef_core::ssp::dot(&unbound_wall, &near_ssp).clamp(0.0, 1.5);

            // High score = unvisited near + unvisited far + unobstructed by remembered wall
            let frontier_score = (1.0 - 0.55 * v_near - 0.45 * v_far) - 0.55 * w_near;
            if rel_ang > 0.1 {
                left_novelty += frontier_score;
            } else if rel_ang < -0.1 {
                right_novelty += frontier_score;
            }
            if frontier_score > best_frontier_score {
                best_frontier_score = frontier_score;
                best_frontier_bearing = rel_ang;
            }
        }
        let contrast_hint = ((left_novelty - right_novelty) * 0.65).clamp(-1.0, 1.0);
        let peak_hint = (best_frontier_bearing / 1.571).clamp(-1.0, 1.0);
        let explore_turn_hint = (0.55 * peak_hint + 0.45 * contrast_hint).clamp(-1.0, 1.0);

        // 2. Multi-range 7-direction readout of PFC-gated `query_filt` landmark SSP!
        backend.download_vec(&self.query_filt, &mut self.host_scratch_d)?;
        let mut best_goal_val = 0.0_f32;
        let mut best_goal_bearing = 0.0_f32;
        for &rel_ang in &bearings {
            let ang = self.last_angle_rad + rel_ang;
            let (sa, ca) = ang.sin_cos();
            let q_near = nef_core::ssp::dot(
                &self.host_scratch_d,
                &self.ssp.encode(self.last_x + ca * 130.0, self.last_y + sa * 130.0),
            );
            let q_far = nef_core::ssp::dot(
                &self.host_scratch_d,
                &self.ssp.encode(self.last_x + ca * 290.0, self.last_y + sa * 290.0),
            );
            let q = q_near.max(0.85 * q_far);
            if q > best_goal_val {
                best_goal_val = q;
                best_goal_bearing = rel_ang;
            }
        }
        let goal_memory_strength = best_goal_val.clamp(0.0, 1.0);
        let goal_turn_hint = if goal_memory_strength > 0.08 {
            (best_goal_bearing / 1.571).clamp(-1.0, 1.0)
        } else {
            0.0
        };

        // Preserve medkit-specific readout cleanly when query mode is Medkit
        let (medkit_turn_hint, medkit_memory_strength) =
            if self.last_query_mode == HippQueryMode::Medkit {
                (goal_turn_hint, goal_memory_strength)
            } else {
                (0.0, 0.0)
            };

        Ok(HippocampusCues {
            place_safety: safety.clamp(-1.0, 1.0),
            place_reward: reward.clamp(-1.0, 1.0),
            novelty,
            medkit_turn_hint,
            medkit_memory_strength,
            explore_turn_hint,
            goal_turn_hint,
            goal_memory_strength,
        })
    }

    /// Decode the live 4-channel 2-D Hippocampal SSP cognitive map directly from spiking activity!
    pub fn query_map_snapshot(
        &mut self,
        backend: &B,
        grid_res: usize,
    ) -> Result<HippocampalMapSnapshot> {
        let mut decode_channel = |buf: &B::VecBuf, tag: &[f32]| -> Result<Vec<f32>> {
            backend.download_vec(buf, &mut self.host_scratch_d)?;
            let unbound = self.ssp.unbind(&self.host_scratch_d, tag);
            Ok(self.ssp.decode_heatmap(&unbound, self.map_bounds, grid_res))
        };

        let walls = decode_channel(&self.walls_mem, &self.tag_wall_h)?;
        let items = decode_channel(&self.items_mem, &self.tag_item_h)?;
        let enemies = decode_channel(&self.enemies_mem, &self.tag_enemy_h)?;
        let visited = decode_channel(&self.visited_mem, &self.tag_visited_h)?;

        Ok(HippocampalMapSnapshot {
            grid_res,
            bounds: self.map_bounds,
            agent_x: self.last_x,
            agent_y: self.last_y,
            agent_angle_rad: self.last_angle_rad,
            walls,
            items,
            enemies,
            visited,
        })
    }

    pub fn dump_state(&self, backend: &B) -> Result<(Vec<SlabMutableState>, SlabMutableState)> {
        let mut ssp_states = Vec::with_capacity(self.ssp_slabs.len());
        for s in &self.ssp_slabs {
            ssp_states.push(backend.dump_slab_state(s)?);
        }
        let place_state = backend.dump_slab_state(&self.place_cells)?;
        Ok((ssp_states, place_state))
    }

    pub fn load_state(
        &mut self,
        backend: &B,
        ssp_states: &[SlabMutableState],
        place_state: &SlabMutableState,
    ) -> Result<()> {
        for (slab, st) in self.ssp_slabs.iter_mut().zip(ssp_states.iter()) {
            backend.load_slab_state(slab, st)?;
        }
        backend.load_slab_state(&mut self.place_cells, place_state)?;
        Ok(())
    }

    pub fn dump_synapse_memories(&self, backend: &B) -> Result<Vec<(String, Vec<f32>)>> {
        let mut out = Vec::with_capacity(7);
        let pairs: [(&str, &B::VecBuf); 6] = [
            ("hipp.mem.pos_filt", &self.pos_filt),
            ("hipp.mem.walls", &self.walls_mem),
            ("hipp.mem.items", &self.items_mem),
            ("hipp.mem.enemies", &self.enemies_mem),
            ("hipp.mem.visited", &self.visited_mem),
            ("hipp.mem.place_filt", &self.place_filt),
        ];
        for (name, buf) in pairs {
            let mut v = vec![0.0_f32; backend.vec_len(buf)];
            backend.download_vec(buf, &mut v)?;
            out.push((name.to_string(), v));
        }
        out.push((
            "hipp.bounds_origin".to_string(),
            vec![
                if self.bounds_initialized { 1.0 } else { 0.0 },
                self.origin_x,
                self.origin_y,
                self.map_bounds.0,
                self.map_bounds.1,
                self.map_bounds.2,
                self.map_bounds.3,
            ],
        ));
        Ok(out)
    }

    pub fn load_synapse_memories(
        &mut self,
        backend: &B,
        mems: &std::collections::HashMap<String, Vec<f32>>,
    ) -> Result<()> {
        if let Some(v) = mems.get("hipp.bounds_origin") {
            if v.len() == 7 {
                self.bounds_initialized = v[0] > 0.5;
                self.origin_x = v[1];
                self.origin_y = v[2];
                self.map_bounds = (v[3], v[4], v[5], v[6]);
            }
        }
        if let Some(v) = mems.get("hipp.mem.pos_filt") {
            backend.upload_vec(&mut self.pos_filt, v)?;
        }
        if let Some(v) = mems.get("hipp.mem.walls") {
            backend.upload_vec(&mut self.walls_mem, v)?;
        }
        if let Some(v) = mems.get("hipp.mem.items") {
            backend.upload_vec(&mut self.items_mem, v)?;
        }
        if let Some(v) = mems.get("hipp.mem.enemies") {
            backend.upload_vec(&mut self.enemies_mem, v)?;
        }
        if let Some(v) = mems.get("hipp.mem.visited") {
            backend.upload_vec(&mut self.visited_mem, v)?;
        }
        if let Some(v) = mems.get("hipp.mem.place_filt") {
            backend.upload_vec(&mut self.place_filt, v)?;
        }
        Ok(())
    }
}
