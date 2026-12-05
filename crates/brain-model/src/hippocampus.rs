//! Spiking Multi-Scale HexSSP Hippocampus: Zero-GPS `SSP-SLAM` + 2-D Wavefront Potential-Field Navigation
//! + 2-D Voja/PES Place Cells.
//!
//! 100% pure SPAUN / CNRG spatial cognition — ZERO GPS `(x, y, θ)` inside the brain, ZERO imperative
//! CPU node graphs, and ZERO hand-coded waypoint lists!
//!
//! - **Spiking Vestibular Head-Direction Ring Attractor (`hd_slab`)**: 2-D `[cos θ, sin θ]` continuous
//!   spiking attractor integrating vestibular angular velocity `turn_vel_deg` (zero compass input!).
//! - **Spiking HexSSP VCO Path Integration (`SSP-SLAM`, Dumont et al. 2023)**: multi-scale Hexagonal SSPs
//!   (`fine = 60u`, `coarse = 220u`, Komer & Eliasmith 2020) shifted via FFT circular convolution
//!   `pos ⊛ S_hex(dx, dy)` from egocentric self-motion `(forward_vel, strafe_vel)`, stabilized on the
//!   unitary Fourier sub-torus (`project_unitary_in_place`) with visual landmark loop closure!
//! - **Novelty-Gated Episodic HexSSP Memory** inside recurrent LIF integrator slabs (`TAU = 250 ms`):
//!   - `map_visited`: `VISITED_FINE ⊛ S_fine + VISITED_COARSE ⊛ S_coarse`
//!   - `map_walls`:   `WALL ⊛ S_fine(x_w, y_w) + HAZARD ⊛ S_fine(x, y)` (9-column Dorsal depth, excluding portals!)
//!   - `map_items`:   `MEDKIT / DOOR / LOCKED_DOOR / SWITCH / KEYCARD / EXIT ⊛ S_fine`
//!   - `map_enemies`: `ENEMY ⊛ S_fine`
//! - **2-D SSP Wavefront Potential-Field Navigation (`33×33` neural sheet @ `80u` = `2,560u × 2,560u`)**:
//!   batch-decodes wall conductivity, explored frontier, and PFC-queried goal fields via Parseval FFT
//!   and propagates a local-neighbor Bellman wavefront that routes cleanly around U-shaped walls and
//!   across multi-room keycard backtracking loops (`1,500u+`) with zero CPU graphs!

use crate::config::{ScaleConfig, NUM_PLACE_SCALES};
use crate::visual_cortex::{VisualFeatures, FOVEA_COL_ANGLES_DEG_9};
use nef_core::ssp::{dot, SspSpectrum};
use nef_core::{ComputeBackend, Result, SlabMutableState, SspSpace, Vocabulary};
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};

/// Long-persistence biological NMDA/CaMKII recurrent synaptic time constant (`250 ms`) for
/// Hippocampal HexSSP cognitive map integrators (`map_visited`, `map_walls`, `map_items`).
const TAU_HIPP_MEM: f32 = 0.25;
/// Per-frame NEF Principle-3 recurrent write gain (`~1 / (1 - exp(-dt_frame / TAU_HIPP_MEM))`).
const MEM_WRITE_GAIN: f32 = 8.0;
/// Fast AMPA vestibular head-direction ring attractor synaptic time constant (`15 ms`) — smooth
/// spike filtering with norm-matched NEF Principle-3 drive for zero turn over/under-rotation!
const TAU_HD_RING: f32 = 0.015;
/// Fast AMPA VCO position SSP slab synaptic time constant (`15 ms`) with norm-matched NEF Principle-3 drive!
const TAU_POS_VCO: f32 = 0.015;

/// 2-D neural wavefront sheet parameters (`33×33` @ `80u` = `2,560u × 2,560u` centered on agent).
const WF_RES: usize = 33;
const WF_HALF: usize = WF_RES / 2;
const WF_STEP: f32 = 80.0;
const WF_ITERS: usize = 28;

/// Top-down PFC query mode selecting which semantic landmark is unbound from spiking Hippocampal memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum HippQueryMode {
    #[default]
    Explore,
    Medkit,
    Door,
    LockedDoor,
    Switch,
    Keycard,
    Exit,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HippocampusCues {
    /// Local + macro novelty in `[0, 1]` (`1.0` = unvisited wing, `0.0` = well-explored room).
    pub novelty: f32,
    /// 2-D SSP Wavefront exploration steering hint in `[-1, 1]` (`+` left, `-` right).
    pub explore_turn_hint: f32,
    /// `[0, 1]` strength indicating the open exploration frontier lies strongly behind the agent.
    pub frontier_behind: f32,
    /// `[0, 1]` novelty of the space `165u..280u` beyond a visually sighted door (suppresses return doors!).
    pub door_beyond_novelty: f32,
    /// Unbound episodic medkit wavefront direction in `[-1, 1]` and confidence in `[0, 1]`.
    pub medkit_turn_hint: f32,
    pub medkit_memory_strength: f32,
    /// PFC-gated episodic landmark wavefront direction (EXIT / LOCKED_DOOR / KEYCARD / SWITCH / DOOR).
    pub goal_turn_hint: f32,
    pub goal_memory_strength: f32,
    /// Online 2-D Voja+PES place-cell predicted safety (`[-1, 1]`) and reward (`[-1, 1]`).
    pub place_safety: f32,
    pub place_reward: f32,
    /// Current spiking HexSSP familiarity of the local room (`[0, 1]`).
    pub local_familiarity: f32,
    /// `[0, 1]` strength of wavefront-decoded unexplored frontier gradient (`0` if fully explored).
    pub nav_strength: f32,
    /// `[0, 1]` confidence that a mapped `LOCKED_DOOR` exists in episodic HexSSP memory!
    pub locked_door_known: f32,
    /// `[0, 1]` confidence from `TAG_NON_DOOR` HexSSP memory that the visually sighted wall/switch
    /// ahead has already been causally tested with `USE` and does not open (breaks false-door loops!).
    pub non_door_ahead: f32,
}

impl HippocampusCues {
    pub fn as_array(&self) -> [f32; 14] {
        [
            self.novelty,
            self.explore_turn_hint,
            self.frontier_behind,
            self.door_beyond_novelty,
            self.medkit_turn_hint,
            self.medkit_memory_strength,
            self.goal_turn_hint,
            self.goal_memory_strength,
            self.place_safety,
            self.place_reward,
            self.local_familiarity,
            self.nav_strength,
            self.locked_door_known,
            self.non_door_ahead,
        ]
    }

    pub fn from_slice(v: &[f32]) -> Option<Self> {
        if v.len() >= 11 {
            Some(Self {
                novelty: v[0],
                explore_turn_hint: v[1],
                frontier_behind: v[2],
                door_beyond_novelty: v[3],
                medkit_turn_hint: v[4],
                medkit_memory_strength: v[5],
                goal_turn_hint: v[6],
                goal_memory_strength: v[7],
                place_safety: v[8],
                place_reward: v[9],
                local_familiarity: v[10],
                nav_strength: if v.len() >= 12 { v[11] } else { 0.0 },
                locked_door_known: if v.len() >= 13 { v[12] } else { 0.0 },
                non_door_ahead: if v.len() >= 14 { v[13] } else { 0.0 },
            })
        } else {
            None
        }
    }
}

/// 4-channel 2-D Hippocampal HexSSP cognitive map decoded directly from spiking memory vectors
/// in the brain's own zero-GPS `SSP-SLAM` cognitive frame!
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

#[inline]
fn wrap_pi(a: f32) -> f32 {
    (a + PI).rem_euclid(TAU) - PI
}

/// Propagate a 2-D Bellman wavefront over an `R x R` neural sheet with wall conductivity `g in [0, 1]`
/// and positive source potential `sources in [0, 1]`. Strictly zero CPU graphs — purely local 8-neighbor
/// neural relaxation (`V(x) = max(S(x), gamma * G(x) * max_{n} w_n V(n))`).
fn propagate_wavefront(g: &[f32], sources: &[f32], res: usize, iters: usize) -> Vec<f32> {
    let n = res * res;
    let mut cur = sources.to_vec();
    let mut next = vec![0.0_f32; n];
    const GAMMA_CARD: f32 = 0.91;
    const GAMMA_DIAG: f32 = 0.875;

    for _ in 0..iters {
        for iy in 0..res {
            let y0 = iy.saturating_sub(1);
            let y1 = (iy + 1).min(res - 1);
            for ix in 0..res {
                let idx = iy * res + ix;
                let g_c = g[idx];
                let mut best = sources[idx];
                if g_c > 0.02 {
                    let x0 = ix.saturating_sub(1);
                    let x1 = (ix + 1).min(res - 1);
                    // Cardinal 4-neighbors
                    let c_max = cur[iy * res + x0]
                        .max(cur[iy * res + x1])
                        .max(cur[y0 * res + ix])
                        .max(cur[y1 * res + ix]);
                    // Diagonal 4-neighbors
                    let d_max = cur[y0 * res + x0]
                        .max(cur[y0 * res + x1])
                        .max(cur[y1 * res + x0])
                        .max(cur[y1 * res + x1]);
                    let prop = g_c * (GAMMA_CARD * c_max).max(GAMMA_DIAG * d_max);
                    if prop > best {
                        best = prop;
                    }
                }
                next[idx] = best;
            }
        }
        std::mem::swap(&mut cur, &mut next);
    }
    cur
}

/// Fine-wall-gated 2-D Bellman wavefront over a coarse neural sheet: each cardinal transition
/// `(ix, iy) <-> (ix+1, iy)` (`pass_e`) and `(ix, iy) <-> (ix, iy+1)` (`pass_n`) is gated by
/// fine-scale HexSSP walked-corridor continuity so thin `16u..160u` partition walls between adjacent
/// walked rooms can NEVER be tunneled through!
fn propagate_wavefront_edges(
    g: &[f32],
    pass_e: &[bool],
    pass_n: &[bool],
    sources: &[f32],
    res: usize,
    iters: usize,
) -> Vec<f32> {
    let n = res * res;
    let mut cur = sources.to_vec();
    let mut next = vec![0.0_f32; n];
    const GAMMA_CARD: f32 = 0.91;
    const GAMMA_DIAG: f32 = 0.875;

    for _ in 0..iters {
        for iy in 0..res {
            for ix in 0..res {
                let idx = iy * res + ix;
                let g_c = g[idx];
                let mut best = sources[idx];
                if g_c > 0.02 {
                    let mut c_max = 0.0_f32;
                    let can_w = ix > 0 && pass_e[idx - 1];
                    let can_e = ix + 1 < res && pass_e[idx];
                    let can_s = iy > 0 && pass_n[idx - res];
                    let can_n = iy + 1 < res && pass_n[idx];
                    if can_w {
                        c_max = c_max.max(cur[idx - 1]);
                    }
                    if can_e {
                        c_max = c_max.max(cur[idx + 1]);
                    }
                    if can_s {
                        c_max = c_max.max(cur[idx - res]);
                    }
                    if can_n {
                        c_max = c_max.max(cur[idx + res]);
                    }
                    // Diagonal transitions require at least one unblocked 2-step cardinal L-path
                    let mut d_max = 0.0_f32;
                    if ix > 0 && iy > 0 && ((can_w && pass_n[idx - 1 - res]) || (can_s && pass_e[idx - res - 1])) {
                        d_max = d_max.max(cur[idx - res - 1]);
                    }
                    if ix + 1 < res && iy > 0 && ((can_e && pass_n[idx + 1 - res]) || (can_s && pass_e[idx - res])) {
                        d_max = d_max.max(cur[idx - res + 1]);
                    }
                    if ix > 0 && iy + 1 < res && ((can_w && pass_n[idx - 1]) || (can_n && pass_e[idx + res - 1])) {
                        d_max = d_max.max(cur[idx + res - 1]);
                    }
                    if ix + 1 < res && iy + 1 < res && ((can_e && pass_n[idx + 1]) || (can_n && pass_e[idx + res])) {
                        d_max = d_max.max(cur[idx + res + 1]);
                    }
                    let prop = g_c * (GAMMA_CARD * c_max).max(GAMMA_DIAG * d_max);
                    if prop > best {
                        best = prop;
                    }
                }
                next[idx] = best;
            }
        }
        std::mem::swap(&mut cur, &mut next);
    }
    cur
}

/// Bilinear lookup of a 2-D sheet `v` at fractional grid coordinates `(fx, fy)`.
#[inline]
fn sample_sheet_bilinear(v: &[f32], res: usize, fx: f32, fy: f32) -> f32 {
    let max_c = (res - 1) as f32;
    let cx = fx.clamp(0.0, max_c);
    let cy = fy.clamp(0.0, max_c);
    let ix0 = (cx.floor() as usize).min(res - 1);
    let iy0 = (cy.floor() as usize).min(res - 1);
    let ix1 = (ix0 + 1).min(res - 1);
    let iy1 = (iy0 + 1).min(res - 1);
    let tx = cx - (ix0 as f32);
    let ty = cy - (iy0 as f32);
    let v00 = v[iy0 * res + ix0];
    let v10 = v[iy0 * res + ix1];
    let v01 = v[iy1 * res + ix0];
    let v11 = v[iy1 * res + ix1];
    let top = v00 + tx * (v10 - v00);
    let bot = v01 + tx * (v11 - v01);
    top + ty * (bot - top)
}

/// Extract egocentric steering hint (`[-1, 1]`), behind-frontier strength (`[0, 1]`),
/// and peak local gradient strength (`[0, 1]`) from a centered 2-D neural wavefront `v`.
fn extract_wavefront_steering(
    v: &[f32],
    g: &[f32],
    res: usize,
    agent_ang_rad: f32,
    vis: &VisualFeatures,
) -> (f32, f32, f32) {
    extract_wavefront_steering_inner(v, g, None, res, agent_ang_rad, vis)
}

fn extract_wavefront_steering_edges(
    v: &[f32],
    g: &[f32],
    pass_e: &[bool],
    pass_n: &[bool],
    res: usize,
    agent_ang_rad: f32,
    vis: &VisualFeatures,
) -> (f32, f32, f32) {
    extract_wavefront_steering_inner(v, g, Some((pass_e, pass_n)), res, agent_ang_rad, vis)
}

fn extract_wavefront_steering_inner(
    v: &[f32],
    g: &[f32],
    edges: Option<(&[bool], &[bool])>,
    res: usize,
    agent_ang_rad: f32,
    vis: &VisualFeatures,
) -> (f32, f32, f32) {
    let ic = res / 2;
    let c = ic as f32;
    let c_idx = ic * res + ic;
    let any_center_edge = edges.is_some_and(|(pe, pn)| {
        pe[c_idx - 1] || pe[c_idx] || pn[c_idx - res] || pn[c_idx]
    });
    let mut best_rel = 0.0_f32;
    let mut best_score = f32::NEG_INFINITY;
    let mut fwd_score = 0.0_f32;
    let mut max_val = 0.0_f32;

    const N_DIRS: usize = 16;
    let mut dir_vals = [0.0_f32; N_DIRS];
    let mut dir_rels = [0.0_f32; N_DIRS];
    for di in 0..N_DIRS {
        let rel = wrap_pi((di as f32) * (TAU / N_DIRS as f32));
        let w_ang = agent_ang_rad + rel;
        let (s, cs) = w_ang.sin_cos();

        let v1 = sample_sheet_bilinear(v, res, c + 1.0 * cs, c + 1.0 * s);
        let v2 = sample_sheet_bilinear(v, res, c + 1.85 * cs, c + 1.85 * s);
        let g1 = sample_sheet_bilinear(g, res, c + 0.85 * cs, c + 0.85 * s);

        let edge_pass = if let Some((pe, pn)) = edges {
            if !any_center_edge {
                1.0
            } else {
                let can_w = pe[c_idx - 1];
                let can_e = pe[c_idx];
                let can_s = pn[c_idx - res];
                let can_n = pn[c_idx];
                let open = if cs.abs() >= 0.85 {
                    if cs > 0.0 { can_e } else { can_w }
                } else if s.abs() >= 0.85 {
                    if s > 0.0 { can_n } else { can_s }
                } else if cs > 0.0 && s > 0.0 {
                    (can_e && pn[c_idx + 1]) || (can_n && pe[c_idx + res])
                } else if cs > 0.0 {
                    (can_e && pn[c_idx + 1 - res]) || (can_s && pe[c_idx - res])
                } else if s > 0.0 {
                    (can_w && pn[c_idx - 1]) || (can_n && pe[c_idx + res - 1])
                } else {
                    (can_w && pn[c_idx - 1 - res]) || (can_s && pe[c_idx - res - 1])
                };
                if open { 1.0 } else { 0.01 }
            }
        } else {
            1.0
        };

        // Gently attenuate headings pointing directly into a close live wall inside ±42° FOV
        let deg = rel.to_degrees();
        let vis_pass = if deg.abs() <= 42.0 {
            let mut best_col = 4usize;
            let mut best_d = f32::INFINITY;
            for (ci, &col_deg) in FOVEA_COL_ANGLES_DEG_9.iter().enumerate() {
                let d = (deg - col_deg).abs();
                if d < best_d {
                    best_d = d;
                    best_col = ci;
                }
            }
            let is_portal = vis.door[best_col] > 0.24
                || vis.locked_door[best_col] > 0.24
                || vis.switch[best_col] > 0.24
                || vis.exit_goal[best_col] > 0.24;
            if is_portal {
                1.0
            } else {
                (1.0 - 0.85 * ((vis.wall[best_col] - 0.45) / 0.50).clamp(0.0, 1.0)).clamp(0.10, 1.0)
            }
        } else {
            1.0
        };

        let val = (0.62 * v1 + 0.38 * v2) * (0.20 + 0.80 * g1) * vis_pass * edge_pass;
        dir_vals[di] = val;
        dir_rels[di] = rel;
        max_val = max_val.max(val);
    }

    if max_val < 1e-4 {
        return (0.0, 0.0, 0.0);
    }
    // Scale the mild forward tie-breaker proportionally to `max_val` (2%) so distant
    // multi-room wavefront gradients (`max_val ~ 0.005..0.05`) are NEVER swamped!
    let fwd_tie = 0.02 * max_val;
    for di in 0..N_DIRS {
        let rel = dir_rels[di];
        let score = dir_vals[di] + fwd_tie * rel.cos();
        if di == 0 {
            fwd_score = score;
        }
        if score > best_score {
            best_score = score;
            best_rel = rel;
        }
    }
    let advantage = (best_score - fwd_score).max(0.0);
    let rel_adv = advantage / max_val.max(1e-4);
    let turn_hint = if rel_adv < 0.045 && best_rel.abs() < 0.45 {
        (best_rel.sin() * 0.45).clamp(-0.30, 0.30)
    } else if best_rel.abs() > 1.40 {
        let sign = if best_rel.abs() > 2.95 {
            1.0
        } else {
            best_rel.signum()
        };
        (sign * (0.60 + 1.4 * rel_adv).min(1.0)).clamp(-1.0, 1.0)
    } else {
        (best_rel.sin() * (0.82 + 1.5 * rel_adv)).clamp(-1.0, 1.0)
    };
    let behind = if best_rel.abs() > 1.65 && rel_adv > 0.10 {
        ((rel_adv - 0.08) * 3.0).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let strength = (max_val / 0.35).clamp(0.0, 1.0);
    (turn_hint, behind, strength)
}

pub struct Hippocampus<B: ComputeBackend> {
    pub ssp_dim: usize,
    pub ssp_fine: SspSpace,
    pub ssp_coarse: SspSpace,
    pub ssp_elem_radius: f32,
    pub map_bounds: (f32, f32, f32, f32),
    explored_bounds: Option<(f32, f32, f32, f32)>,

    // 8 SSP LIF slabs:
    //   0: pos_ssp, 1: map_walls, 2: map_items, 3: map_enemies,
    //   4: map_visited, 5: bind_sq1, 6: bind_sq2, 7: query_out
    pub ssp_slabs: Vec<B::SlabHandle>,
    // Spiking 2-D Vestibular Head-Direction Ring Attractor `[cos θ, sin θ]`
    pub hd_slab: B::SlabHandle,
    pub place_slab: B::SlabHandle,
    pub fft_plan: B::FftPlan,

    // Semantic pointer tags (host + device for binding & unbinding)
    tag_wall_h: Vec<f32>,
    tag_non_door_h: Vec<f32>,
    tag_hazard_h: Vec<f32>,
    tag_medkit_h: Vec<f32>,
    tag_door_h: Vec<f32>,
    tag_locked_door_h: Vec<f32>,
    tag_locked_door_c_h: Vec<f32>,
    tag_switch_h: Vec<f32>,
    tag_keycard_h: Vec<f32>,
    tag_exit_h: Vec<f32>,
    tag_exit_c_h: Vec<f32>,
    tag_enemy_h: Vec<f32>,
    tag_vis_fine_h: Vec<f32>,
    tag_vis_coarse_h: Vec<f32>,

    tag_wall: B::VecBuf,
    tag_non_door: B::VecBuf,
    tag_hazard: B::VecBuf,
    tag_medkit: B::VecBuf,
    tag_door: B::VecBuf,
    tag_locked_door: B::VecBuf,
    tag_locked_door_c: B::VecBuf,
    tag_switch: B::VecBuf,
    tag_keycard: B::VecBuf,
    tag_exit: B::VecBuf,
    tag_exit_c: B::VecBuf,
    tag_enemy: B::VecBuf,
    tag_vis_fine: B::VecBuf,
    tag_vis_coarse: B::VecBuf,

    // Device state vectors (length D)
    pub pos_in: B::VecBuf,
    pub pos_dec: B::VecBuf,
    pub pos_filt: B::VecBuf,

    walls_in: B::VecBuf,
    walls_dec: B::VecBuf,
    walls_mem: B::VecBuf,

    items_in: B::VecBuf,
    items_dec: B::VecBuf,
    items_mem: B::VecBuf,

    enemies_in: B::VecBuf,
    enemies_dec: B::VecBuf,
    enemies_mem: B::VecBuf,

    visited_in: B::VecBuf,
    visited_dec: B::VecBuf,
    visited_mem: B::VecBuf,

    sq1_in: B::VecBuf,
    sq2_in: B::VecBuf,
    sq1_out: B::VecBuf,
    sq2_out: B::VecBuf,

    query_in: B::VecBuf,
    pub query_dec: B::VecBuf,
    pub query_filt: B::VecBuf,

    tmp_a: B::VecBuf,
    tmp_b: B::VecBuf,
    tmp_c: B::VecBuf,

    // Spiking 2-D Vestibular Head-Direction Ring buffers (`[cos θ, sin θ]`)
    hd_in: B::VecBuf,
    hd_dec: B::VecBuf,
    hd_filt: B::VecBuf,

    // 2D Place-cell buffers (4 scales * 2D in, 4 * 2D out/err)
    place_in: B::VecBuf,
    place_dec: B::VecBuf,
    place_filt: B::VecBuf,
    place_err: B::VecBuf,
    voja_lr: f32,
    pes_lr: f32,

    // Internal zero-GPS SSP-SLAM decoded cognitive pose (NOT external GPS!)
    pub last_x: f32,
    pub last_y: f32,
    pub last_angle_rad: f32,
    pub last_pes_delta: f32,
    // Biological Cerebellar VOR / Proprioceptive-VCO synaptic gain calibration (Ito 1982):
    // self-calibrates out spiking LIF step-response overshoot & tonic bias using pure 1-frame
    // vestibular/efference prediction error (ZERO GPS, ZERO CPU pose accumulator!).
    hd_vor_gain: f32,
    hd_vor_bias: f32,
    prev_hd_ring_ang: f32,
    prev_hd_dtheta: f32,
    has_prev_hd: bool,
    pos_vco_gain: f32,
    prev_pos_dec: (f32, f32),
    prev_pos_cmd: (f32, f32),
    has_prev_pos: bool,
    last_query_mode: HippQueryMode,
    last_vis_snapshot: VisualFeatures,
    has_locked_door_written: bool,
    locked_door_causal: bool,
    wavefront_frame_counter: u32,
    cached_cues: HippocampusCues,

    host_pos: Vec<f32>,
    host_visited: Vec<f32>,
    host_walls: Vec<f32>,
    host_items: Vec<f32>,
    host_enemies: Vec<f32>,
    host_query: Vec<f32>,
    cached_vis_f_u: Vec<f32>,
    cached_vis_c_u: Vec<f32>,
    cached_wall_u: Vec<f32>,
    cached_non_door_u: Vec<f32>,
}

impl<B: ComputeBackend> Hippocampus<B> {
    pub fn new(backend: &B, cfg: &ScaleConfig, vocab: &mut Vocabulary) -> Result<Self> {
        let ssp_fine = SspSpace::new_hexagonal(cfg.ssp_dim, cfg.ssp_length_scale, cfg.seed + 777);
        let ssp_coarse =
            SspSpace::new_hexagonal(cfg.ssp_dim, cfg.ssp_coarse_length_scale, cfg.seed + 833);
        let fft_plan = backend.create_fft_plan(cfg.ssp_dim)?;

        let ssp_specs = cfg.hippocampus_ssp_specs();
        let mut ssp_slabs = Vec::with_capacity(ssp_specs.len());
        for spec in &ssp_specs {
            ssp_slabs.push(backend.create_slab(spec)?);
        }
        let hd_slab = backend.create_slab(&cfg.head_dir_spec())?;

        let place_spec = cfg.place_cell_spec();
        let (voja_lr, pes_lr) = match place_spec.plastic {
            nef_core::PlasticMode::VojaPes { voja_lr, pes_lr, .. } => (voja_lr, pes_lr),
            _ => (2e-3, 5e-4),
        };
        let place_slab = backend.create_slab(&place_spec)?;

        let tag_wall_h = vocab.add("WALL").to_vec();
        let tag_hazard_h = vocab.add("HAZARD").to_vec();
        let tag_medkit_h = vocab.add("MEDKIT").to_vec();
        let tag_door_h = vocab.add("DOOR").to_vec();
        let tag_locked_door_h = vocab.add("LOCKED_DOOR").to_vec();
        let tag_locked_door_c_h = vocab.add("LOCKED_DOOR_COARSE").to_vec();
        let tag_switch_h = vocab.add("SWITCH").to_vec();
        let tag_keycard_h = vocab.add("KEYCARD").to_vec();
        let tag_exit_h = vocab.add("EXIT").to_vec();
        let tag_exit_c_h = vocab.add("EXIT_COARSE").to_vec();
        let tag_enemy_h = vocab.add("ENEMY").to_vec();
        let tag_vis_fine_h = vocab.add("VISITED_FINE").to_vec();
        let tag_vis_coarse_h = vocab.add("VISITED_COARSE").to_vec();
        let tag_non_door_h = vocab.add("NON_DOOR").to_vec();

        let upload = |h: &[f32]| -> Result<B::VecBuf> {
            let mut v = backend.alloc_vec(cfg.ssp_dim)?;
            backend.upload_vec(&mut v, h)?;
            Ok(v)
        };
        let d = cfg.ssp_dim;
        let origin_ssp = ssp_fine.encode(0.0, 0.0);
        let mut pos_filt = backend.alloc_vec(d)?;
        backend.upload_vec(&mut pos_filt, &origin_ssp)?;
        let mut hd_filt = backend.alloc_vec(2)?;
        backend.upload_vec(&mut hd_filt, &[1.0_f32, 0.0_f32])?;

        Ok(Self {
            ssp_dim: d,
            ssp_fine,
            ssp_coarse,
            ssp_elem_radius: cfg.ssp_element_radius(),
            map_bounds: cfg.map_bounds,
            explored_bounds: None,
            ssp_slabs,
            hd_slab,
            place_slab,
            fft_plan,
            tag_wall: upload(&tag_wall_h)?,
            tag_non_door: upload(&tag_non_door_h)?,
            tag_hazard: upload(&tag_hazard_h)?,
            tag_medkit: upload(&tag_medkit_h)?,
            tag_door: upload(&tag_door_h)?,
            tag_locked_door: upload(&tag_locked_door_h)?,
            tag_locked_door_c: upload(&tag_locked_door_c_h)?,
            tag_switch: upload(&tag_switch_h)?,
            tag_keycard: upload(&tag_keycard_h)?,
            tag_exit: upload(&tag_exit_h)?,
            tag_exit_c: upload(&tag_exit_c_h)?,
            tag_enemy: upload(&tag_enemy_h)?,
            tag_vis_fine: upload(&tag_vis_fine_h)?,
            tag_vis_coarse: upload(&tag_vis_coarse_h)?,
            tag_wall_h,
            tag_non_door_h,
            tag_hazard_h,
            tag_medkit_h,
            tag_door_h,
            tag_locked_door_h,
            tag_locked_door_c_h,
            tag_switch_h,
            tag_keycard_h,
            tag_exit_h,
            tag_exit_c_h,
            tag_enemy_h,
            tag_vis_fine_h,
            tag_vis_coarse_h,
            pos_in: backend.alloc_vec(d)?,
            pos_dec: backend.alloc_vec(d)?,
            pos_filt,
            walls_in: backend.alloc_vec(d)?,
            walls_dec: backend.alloc_vec(d)?,
            walls_mem: backend.alloc_vec(d)?,
            items_in: backend.alloc_vec(d)?,
            items_dec: backend.alloc_vec(d)?,
            items_mem: backend.alloc_vec(d)?,
            enemies_in: backend.alloc_vec(d)?,
            enemies_dec: backend.alloc_vec(d)?,
            enemies_mem: backend.alloc_vec(d)?,
            visited_in: backend.alloc_vec(d)?,
            visited_dec: backend.alloc_vec(d)?,
            visited_mem: backend.alloc_vec(d)?,
            sq1_in: backend.alloc_vec(d)?,
            sq2_in: backend.alloc_vec(d)?,
            sq1_out: backend.alloc_vec(d)?,
            sq2_out: backend.alloc_vec(d)?,
            query_in: backend.alloc_vec(d)?,
            query_dec: backend.alloc_vec(d)?,
            query_filt: backend.alloc_vec(d)?,
            tmp_a: backend.alloc_vec(d)?,
            tmp_b: backend.alloc_vec(d)?,
            tmp_c: backend.alloc_vec(d)?,
            hd_in: backend.alloc_vec(2)?,
            hd_dec: backend.alloc_vec(2)?,
            hd_filt,
            place_in: backend.alloc_vec(NUM_PLACE_SCALES * 2)?,
            place_dec: backend.alloc_vec(NUM_PLACE_SCALES * 2)?,
            place_filt: backend.alloc_vec(NUM_PLACE_SCALES * 2)?,
            place_err: backend.alloc_vec(NUM_PLACE_SCALES * 2)?,
            voja_lr,
            pes_lr,
            last_x: 0.0,
            last_y: 0.0,
            last_angle_rad: 0.0,
            last_pes_delta: 0.0,
            hd_vor_gain: 1.0,
            hd_vor_bias: 0.0,
            prev_hd_ring_ang: 0.0,
            prev_hd_dtheta: 0.0,
            has_prev_hd: false,
            pos_vco_gain: 1.0,
            prev_pos_dec: (0.0, 0.0),
            prev_pos_cmd: (0.0, 0.0),
            has_prev_pos: false,
            last_query_mode: HippQueryMode::Explore,
            last_vis_snapshot: VisualFeatures::default(),
            has_locked_door_written: false,
            locked_door_causal: false,
            wavefront_frame_counter: 0,
            cached_cues: HippocampusCues::default(),
            host_pos: origin_ssp,
            host_visited: vec![0.0; d],
            host_walls: vec![0.0; d],
            host_items: vec![0.0; d],
            host_enemies: vec![0.0; d],
            host_query: vec![0.0; d],
            cached_vis_f_u: vec![0.0; d],
            cached_vis_c_u: vec![0.0; d],
            cached_wall_u: vec![0.0; d],
            cached_non_door_u: vec![0.0; d],
        })
    }

    /// Clear transient episodic HexSSP map traces and re-anchor zero-GPS `SSP-SLAM` pose to `(0, 0, 0)`
    /// between episodes while preserving online-learned 2-D Voja+PES place-cell representations!
    pub fn reset_episodic_map(&mut self, backend: &B) -> Result<()> {
        let origin_ssp = self.ssp_fine.encode(0.0, 0.0);
        backend.upload_vec(&mut self.pos_filt, &origin_ssp)?;
        backend.upload_vec(&mut self.hd_filt, &[1.0_f32, 0.0_f32])?;
        backend.zero_vec(&mut self.walls_mem)?;
        backend.zero_vec(&mut self.items_mem)?;
        backend.zero_vec(&mut self.enemies_mem)?;
        backend.zero_vec(&mut self.visited_mem)?;
        backend.zero_vec(&mut self.query_filt)?;
        backend.zero_vec(&mut self.place_filt)?;
        self.explored_bounds = None;
        self.last_x = 0.0;
        self.last_y = 0.0;
        self.last_angle_rad = 0.0;
        // Preserve learned Cerebellar VOR/VCO gains across episodes; only clear 1-frame state!
        self.has_prev_hd = false;
        self.has_prev_pos = false;
        self.has_locked_door_written = false;
        self.locked_door_causal = false;
        self.wavefront_frame_counter = 0;
        self.cached_cues = HippocampusCues::default();
        self.host_pos = origin_ssp;
        self.host_visited.fill(0.0);
        self.host_walls.fill(0.0);
        self.host_items.fill(0.0);
        self.host_enemies.fill(0.0);
        self.host_query.fill(0.0);
        self.cached_vis_f_u.fill(0.0);
        self.cached_vis_c_u.fill(0.0);
        self.cached_wall_u.fill(0.0);
        self.cached_non_door_u.fill(0.0);
        Ok(())
    }

    /// Update zero-GPS `SSP-SLAM` (Vestibular HD ring + Spiking HexSSP VCO path integration +
    /// visual landmark loop closure), multi-scale HexSSP cognitive map, and 2-D Voja/PES place cells.
    #[allow(clippy::too_many_arguments)]
    pub fn update_frame_inputs(
        &mut self,
        backend: &B,
        forward_vel: f32,
        strafe_vel: f32,
        turn_vel_deg: f32,
        dt_frame: f32,
        vis: &VisualFeatures,
        damage_signal: f32,
        reward_signal: f32,
        query_mode: HippQueryMode,
        locked_door_event: bool,
        false_door_wall_event: bool,
        locked_door_unlocked_event: bool,
    ) -> Result<()> {
        self.last_query_mode = query_mode;
        self.last_vis_snapshot = *vis;

        // -------------------------------------------------------------------
        // 1. Spiking Vestibular Head-Direction Ring Attractor (`hd_slab`, ZERO compass!)
        // -------------------------------------------------------------------
        let mut hd_cur = [1.0_f32, 0.0_f32];
        backend.download_vec(&self.hd_filt, &mut hd_cur)?;
        let hd_norm = hd_cur[0].hypot(hd_cur[1]);
        let (c_prev, s_prev) = if hd_norm > 0.15 {
            (hd_cur[0] / hd_norm, hd_cur[1] / hd_norm)
        } else {
            (self.last_angle_rad.cos(), self.last_angle_rad.sin())
        };
        let cur_hd_ang = s_prev.atan2(c_prev);
        // Biological Cerebellar VOR Gain & Tonic Bias Calibration (Ito 1982):
        // compares 1-frame actual spiking HD ring rotation `da_actual` against vestibular
        // input `prev_hd_dtheta` to self-calibrate out LIF step-response overshoot & static bias!
        if self.has_prev_hd && hd_norm > 0.15 {
            let da_actual = wrap_pi(cur_hd_ang - self.prev_hd_ring_ang);
            let err_rad = wrap_pi(self.prev_hd_dtheta - da_actual);
            if self.prev_hd_dtheta.abs() > 0.015 && da_actual.signum() == self.prev_hd_dtheta.signum() {
                let gain_err = (err_rad / self.prev_hd_dtheta).clamp(-0.20, 0.20);
                self.hd_vor_gain = (self.hd_vor_gain + 0.05 * gain_err).clamp(0.88, 1.08);
            } else if self.prev_hd_dtheta.abs() < 0.012 && da_actual.abs() < 0.025 {
                self.hd_vor_bias = (self.hd_vor_bias + 0.03 * err_rad).clamp(-0.003, 0.003);
            }
        }
        let d_theta = turn_vel_deg.clamp(-45.0, 45.0).to_radians();
        self.prev_hd_ring_ang = cur_hd_ang;
        self.prev_hd_dtheta = d_theta;
        self.has_prev_hd = true;

        let d_theta_cal = d_theta * self.hd_vor_gain + self.hd_vor_bias;
        let (sd_cal, cd_cal) = d_theta_cal.sin_cos();
        let c_cal = c_prev * cd_cal - s_prev * sd_cal;
        let s_cal = s_prev * cd_cal + c_prev * sd_cal;
        let (sd, cd) = d_theta.sin_cos();
        let c_next = c_prev * cd - s_prev * sd;
        let s_next = s_prev * cd + c_prev * sd;

        // Norm-matched NEF Principle-3 feedforward drive: tangentially advances along the exact
        // current radius `r_cur` (zero `1/R` radial-shrinkage over-rotation!) while gently
        // attracting the ring radius back to `1.0`!
        let dt_f = dt_frame.max(0.004);
        let alpha_hd = (1.0 - (-dt_f / TAU_HD_RING).exp()).clamp(0.25, 0.99);
        let inv_hd = 1.0 / alpha_hd;
        let r_cur = hd_norm.clamp(0.70, 1.15);
        let hd_drive = [
            (hd_cur[0] + inv_hd * (r_cur * c_cal - hd_cur[0]) + (1.0 - r_cur) * c_cal).clamp(-1.32, 1.32),
            (hd_cur[1] + inv_hd * (r_cur * s_cal - hd_cur[1]) + (1.0 - r_cur) * s_cal).clamp(-1.32, 1.32),
        ];
        backend.upload_vec(&mut self.hd_in, &hd_drive)?;
        let ang_rad = s_next.atan2(c_next);
        self.last_angle_rad = ang_rad;

        // -------------------------------------------------------------------
        // 2. Spiking HexSSP VCO Path Integration + Visual Loop Closure (`SSP-SLAM`, ZERO GPS!)
        // -------------------------------------------------------------------
        // Exact inverse of body-frame `(forward_vel, strafe_vel)` projected on current heading `ang_rad`
        // (DOOM right vector = `(sin θ, -cos θ)`): zero mid-angle turn distortion!
        let fv = forward_vel.clamp(-64.0, 64.0);
        let sv = strafe_vel.clamp(-64.0, 64.0);
        let mut dx = fv * c_next + sv * s_next;
        let mut dy = fv * s_next - sv * c_next;

        // Decode previous continuous cognitive pose directly from spiking `pos_filt` LIF slab!
        backend.download_vec(&self.pos_filt, &mut self.host_pos)?;
        let pos_spec = self.ssp_fine.prepare_spectrum(&self.host_pos);
        let (dec_x, dec_y, dec_sim) =
            self.ssp_fine.decode_pose_near(&pos_spec, self.last_x, self.last_y, 32.0);
        let dec_valid = dec_sim > 0.35 && (dec_x - self.last_x).hypot(dec_y - self.last_y) < 75.0;
        let (base_x, base_y) = if dec_valid {
            (dec_x, dec_y)
        } else {
            (self.last_x, self.last_y)
        };
        // Biological Cerebellar Proprioceptive-VCO Gain Calibration: removes spiking `pos_slab`
        // step-response velocity stretch (+1.5..+2.0%) so zero-GPS distances stay 1.000x exact!
        if self.has_prev_pos && dec_valid {
            let (pcx, pcy) = self.prev_pos_cmd;
            let cmd_d = pcx.hypot(pcy);
            if cmd_d > 3.0 {
                let act_proj = ((base_x - self.prev_pos_dec.0) * pcx
                    + (base_y - self.prev_pos_dec.1) * pcy)
                    / cmd_d;
                if act_proj > 1.0 {
                    let ratio_err = ((cmd_d - act_proj) / cmd_d).clamp(-0.20, 0.20);
                    self.pos_vco_gain = (self.pos_vco_gain + 0.04 * ratio_err).clamp(0.88, 1.08);
                }
            }
        }
        self.prev_pos_dec = (base_x, base_y);
        self.prev_pos_cmd = (dx, dy);
        self.has_prev_pos = dec_valid;

        // Visual Landmark Loop Closure (`SSP-SLAM`): conservative correction ONLY on unique,
        // high-confidence episodic landmarks (`EXIT` / `LOCKED_DOOR`) so repeated doors never warp the map!
        let pred_x = base_x + dx;
        let pred_y = base_y + dy;
        let mut lc_dx = 0.0_f32;
        let mut lc_dy = 0.0_f32;
        let lc_candidate: Option<(&[f32], f32, f32)> = if vis.exit_any() > 0.56 {
            Some((&self.tag_exit_h, vis.exit_aim_err(), 110.0))
        } else if vis.locked_door_any() > 0.55 {
            Some((&self.tag_locked_door_h, vis.locked_door_aim_err(), 110.0))
        } else {
            None
        };
        if let Some((tag_h, aim_err, est_dist)) = lc_candidate {
            let l_bearing = ang_rad + aim_err * (PI / 4.0);
            let lx_obs = pred_x + est_dist * l_bearing.cos();
            let ly_obs = pred_y + est_dist * l_bearing.sin();
            let mem_field = self.ssp_fine.unbind(&self.host_items, tag_h);
            let mem_spec = self.ssp_fine.prepare_spectrum(&mem_field);
            let (lx_mem, ly_mem, mem_sim) =
                self.ssp_fine.decode_pose_near(&mem_spec, lx_obs, ly_obs, 70.0);
            let err_x = lx_mem - lx_obs;
            let err_y = ly_mem - ly_obs;
            let err_d = err_x.hypot(err_y);
            if mem_sim > 0.28 && err_d > 8.0 && err_d < 70.0 {
                lc_dx = (0.06 * err_x).clamp(-6.0, 6.0);
                lc_dy = (0.06 * err_y).clamp(-6.0, 6.0);
            }
        }
        dx += lc_dx;
        dy += lc_dy;

        // Grid-cell attractor manifold projection + unitary Fourier cleanup before VCO shift
        let mut pos_clean = self.host_pos.clone();
        self.ssp_fine.project_unitary_in_place(&mut pos_clean);
        let coh_base = self.ssp_fine.encode(base_x, base_y);
        for (p, &c) in pos_clean.iter_mut().zip(coh_base.iter()) {
            *p = 0.72 * *p + 0.28 * c;
        }
        self.ssp_fine.project_unitary_in_place(&mut pos_clean);

        // VCO shift via backend FFT circular convolution (`pos_next = pos_clean ⊛ S_fine(dx_cal, dy_cal)`)
        let shift_ssp = self
            .ssp_fine
            .encode(dx * self.pos_vco_gain, dy * self.pos_vco_gain);
        backend.upload_vec(&mut self.tmp_b, &pos_clean)?;
        backend.upload_vec(&mut self.tmp_c, &shift_ssp)?;
        backend.circconv(&self.fft_plan, &self.tmp_b, &self.tmp_c, &mut self.tmp_a, false, false)?;

        // Norm-matched NEF Principle-3 VCO feedforward drive (`TAU_POS_VCO = 15 ms`):
        // advances phase cleanly along the current unitary hypersphere radius without overshoot!
        let mut pos_target = vec![0.0_f32; self.ssp_dim];
        backend.download_vec(&self.tmp_a, &mut pos_target)?;
        let alpha_pos = (1.0 - (-dt_f / TAU_POS_VCO).exp()).clamp(0.25, 0.99);
        let inv_pos = 1.0 / alpha_pos;
        let cur_norm = self.host_pos.iter().map(|v| v * v).sum::<f32>().sqrt().clamp(0.70, 1.15);
        let r_lim = self.ssp_elem_radius * 0.96;
        let mut pos_drive = vec![0.0_f32; self.ssp_dim];
        for i in 0..self.ssp_dim {
            let t_scaled = cur_norm * pos_target[i];
            let rad_pull = (1.0 - cur_norm) * pos_target[i];
            pos_drive[i] = (self.host_pos[i] + inv_pos * (t_scaled - self.host_pos[i]) + rad_pull)
                .clamp(-r_lim, r_lim);
        }
        backend.upload_vec(&mut self.pos_in, &pos_drive)?;

        let x = base_x + dx;
        let y = base_y + dy;
        self.last_x = x;
        self.last_y = y;

        // Dynamic explored bounds in the brain's internal SSP-SLAM frame
        self.explored_bounds = Some(match self.explored_bounds {
            None => (x - 420.0, x + 420.0, y - 420.0, y + 420.0),
            Some((x0, x1, y0, y1)) => (
                x0.min(x - 360.0),
                x1.max(x + 360.0),
                y0.min(y - 360.0),
                y1.max(y + 360.0),
            ),
        });

        // -------------------------------------------------------------------
        // 3. Multi-Scale HexSSP Visited Map (`fine = 60u`, `coarse = 220u`)
        //    Long-persistence NEF Principle-3 integrator (`rec_gain = 0.9990`, ~300s tau!)
        //    with strict novelty gating so rooms visited once stay familiar across full levels!
        // -------------------------------------------------------------------
        let pos_coarse_h = self.ssp_coarse.encode(x, y);
        let raw_fine_here = dot(&self.cached_vis_f_u, &pos_target).max(0.0);
        let raw_coarse_here = dot(&self.cached_vis_c_u, &pos_coarse_h).max(0.0);
        let write_fine = (0.16 * (0.40 - raw_fine_here).max(0.0) * MEM_WRITE_GAIN).clamp(0.0, 0.50);
        let write_coarse = (0.13 * (0.38 - raw_coarse_here).max(0.0) * MEM_WRITE_GAIN).clamp(0.0, 0.40);

        backend.axpby_vec(&mut self.visited_in, 0.99985, &self.visited_mem, 0.0)?;
        if write_fine > 1e-4 {
            // Bind `TAG_VIS_FINE ⊛ pos_shifted` (`tmp_a` still holds `pos_shifted`!)
            backend.circconv(&self.fft_plan, &self.tag_vis_fine, &self.tmp_a, &mut self.tmp_b, false, false)?;
            backend.axpby_vec(&mut self.visited_in, write_fine, &self.tmp_b, 1.0)?;
        }
        if write_coarse > 1e-4 {
            backend.upload_vec(&mut self.tmp_b, &pos_coarse_h)?;
            backend.circconv(&self.fft_plan, &self.tag_vis_coarse, &self.tmp_b, &mut self.tmp_c, false, false)?;
            backend.axpby_vec(&mut self.visited_in, write_coarse, &self.tmp_c, 1.0)?;
        }

        // -------------------------------------------------------------------
        // 4. 9-Column Walls & Environmental Hazards -> `map_walls` (fine `L=60u`, excluding portals!)
        // -------------------------------------------------------------------
        backend.axpby_vec(&mut self.walls_in, 0.9995, &self.walls_mem, 0.0)?;
        let mut wall_sum_ssp: Option<Vec<f32>> = None;
        let mut accum_wall = |wx: f32, wy: f32, fine_gain: f32| {
            let w_ssp = self.ssp_fine.encode(wx, wy);
            let raw_w = dot(&self.cached_wall_u, &w_ssp).max(0.0);
            let gain = (fine_gain * (0.38 - raw_w).max(0.0) * MEM_WRITE_GAIN).clamp(0.0, 0.50);
            if gain > 1e-4 {
                match &mut wall_sum_ssp {
                    None => {
                        wall_sum_ssp = Some(w_ssp.into_iter().map(|v| v * gain).collect());
                    }
                    Some(acc) => {
                        for (a, v) in acc.iter_mut().zip(w_ssp.iter()) {
                            *a += v * gain;
                        }
                    }
                }
            }
        };
        for (col, &col_deg) in FOVEA_COL_ANGLES_DEG_9.iter().enumerate() {
            let w_val = vis.wall[col];
            let is_portal = vis.door[col] > 0.28
                || vis.locked_door[col] > 0.30
                || vis.switch[col] > 0.30
                || vis.exit_goal[col] > 0.28;
            if w_val > 0.60 && !is_portal {
                let w_ang = ang_rad + col_deg.to_radians();
                let dist = (120.0 - 65.0 * w_val).clamp(48.0, 82.0);
                let wx = x + dist * w_ang.cos();
                let wy = y + dist * w_ang.sin();
                accum_wall(wx, wy, 0.16 * w_val);
            }
        }
        let mut erase_deco_door = false;
        let mut non_door_sum_ssp: Option<Vec<f32>> = None;
        if false_door_wall_event {
            // Non-opening decorative door panel, already-pressed wall switch, OR waist-high window-sill:
            //   - Window sill / solid wall (`solid_wall_sill`): stamp a 110u-wide 3-ray TAG_WALL barrier
            //     so the wavefront routes around the sill instead of sliding sideways along it!
            //   - Confirmed solid non-opening false-door panel OR already-pressed wall switch (`confirmed_deco_door`):
            //     stamp TAG_WALL + bind pure HexSSP `TAG_NON_DOOR` into `walls_in` (ZERO corruption of
            //     `map_visited` so rooms behind walls & remote-door switches stay 100% novel!) + erase stale TAG_DOOR!
            let fovea_wall_solid = vis.wall[3].min(vis.wall[4]).min(vis.wall[5]) > 0.66
                || (vis.wall_center() > 0.74 && vis.wall[3].max(vis.wall[5]) > 0.80);
            let solid_wall_sill = vis.door_any() < 0.26
                && vis.locked_door_any() < 0.24
                && vis.switch_any() < 0.28;
            let confirmed_deco_door = !solid_wall_sill && fovea_wall_solid;
            let window_door_sill = !solid_wall_sill && !fovea_wall_solid;
            let cx = x + 60.0 * ang_rad.cos();
            let cy = y + 60.0 * ang_rad.sin();
            let center_n_ssp = self.ssp_fine.encode(cx, cy);
            let prior_non_door = dot(&self.cached_non_door_u, &center_n_ssp).max(0.0);
            // Only erase TAG_DOOR / stamp TAG_WALL on a solid door-like surface AFTER 2nd strike
            // (`prior_non_door > 0.14`) so a single off-center jamb graze NEVER plugs a real doorway
            // with `TAG_WALL` (while waist-high windows & plain wall sills still seal immediately)!
            let repeat_deco_door = confirmed_deco_door && prior_non_door > 0.14;
            erase_deco_door = repeat_deco_door || window_door_sill;
            let rays: &[f32] = if solid_wall_sill || window_door_sill {
                &[-0.45_f32, 0.0_f32, 0.45_f32]
            } else if repeat_deco_door {
                &[0.0_f32]
            } else {
                &[]
            };
            let wall_write_gain = if solid_wall_sill || window_door_sill {
                0.62
            } else {
                0.34
            };
            for &ang_off in rays {
                let b_ang = ang_rad + ang_off;
                let wx = x + 60.0 * b_ang.cos();
                let wy = y + 60.0 * b_ang.sin();
                // Never wall over an already-walked open doorway if we graze its side jamb!
                if dot(&self.cached_vis_f_u, &self.ssp_fine.encode(wx, wy)) < 0.16 {
                    accum_wall(wx, wy, wall_write_gain);
                }
            }
            if confirmed_deco_door || window_door_sill {
                // Tight single point `[0.0]` on solid walls/switches (so grazing a real door's jamb
                // NEVER seals the adjacent real doorway 44u away!), wider span only on wide open
                // waist-high windows (`window_door_sill`); gradual 2-strike habituation (`clamp 0.38`)
                // + walked-doorway protection (`raw_vis < 0.14`) eliminates 1-shot real-door bricking!
                let tangents: &[f32] = if window_door_sill {
                    &[-48.0_f32, 0.0_f32, 48.0_f32]
                } else {
                    &[0.0_f32]
                };
                let tx = -ang_rad.sin();
                let ty = ang_rad.cos();
                for &t_off in tangents {
                    let nx = cx + t_off * tx;
                    let ny = cy + t_off * ty;
                    let n_ssp = self.ssp_fine.encode(nx, ny);
                    if dot(&self.cached_vis_f_u, &n_ssp) > 0.14 {
                        continue;
                    }
                    let raw_n = dot(&self.cached_non_door_u, &n_ssp).max(0.0);
                    let n_gain = if window_door_sill {
                        (0.45 * (0.44 - raw_n).max(0.0) * MEM_WRITE_GAIN).clamp(0.0, 1.20)
                    } else {
                        (0.14 * (0.44 - raw_n).max(0.0) * MEM_WRITE_GAIN).clamp(0.0, 0.38)
                    };
                    if n_gain > 1e-4 {
                        match &mut non_door_sum_ssp {
                            None => {
                                non_door_sum_ssp = Some(n_ssp.into_iter().map(|v| v * n_gain).collect());
                            }
                            Some(acc) => {
                                for (a, v) in acc.iter_mut().zip(n_ssp.iter()) {
                                    *a += v * n_gain;
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(acc) = wall_sum_ssp {
            backend.upload_vec(&mut self.tmp_b, &acc)?;
            backend.circconv(&self.fft_plan, &self.tag_wall, &self.tmp_b, &mut self.tmp_c, false, false)?;
            backend.axpby_vec(&mut self.walls_in, 1.0, &self.tmp_c, 1.0)?;
        }
        if let Some(acc) = non_door_sum_ssp {
            backend.upload_vec(&mut self.tmp_b, &acc)?;
            backend.circconv(&self.fft_plan, &self.tag_non_door, &self.tmp_b, &mut self.tmp_c, false, false)?;
            backend.axpby_vec(&mut self.walls_in, 1.0, &self.tmp_c, 1.0)?;
        }
        let env_slime_tick = (damage_signal > 0.04
            && vis.enemy_any() < 0.20
            && vis.projectile_any() < 0.20)
            || (damage_signal > 0.04
                && damage_signal <= 0.24
                && vis.enemy_fovea() < 0.48
                && vis.projectile_any() < 0.20);
        if env_slime_tick {
            // Environmental damage (radioactive nukage/slime floor!) -> bind HAZARD @ current pos_ssp
            // AND slightly ahead (`+56u`) scaled by `MEM_WRITE_GAIN` (`TAU_HIPP_MEM = 250 ms`) so
            // even a single `-4/-5 HP` slime tick (`damage_signal = 0.16..0.20` = `4..5 / 25.0`)
            // immediately blocks walking deeper into the pit & triggers `TAG_HAZARD` evacuation!
            // Catches 2–6 HP nukage floor ticks even when distant ledge enemies are in view,
            // while never stamping fake slime on close combat or heavy `>6 HP` gunfire/fireball hits!
            let haz_gain = (1.60 * damage_signal.max(0.25) * MEM_WRITE_GAIN).clamp(0.0, 2.80);
            backend.circconv(&self.fft_plan, &self.tag_hazard, &self.tmp_a, &mut self.tmp_b, false, false)?;
            backend.axpby_vec(&mut self.walls_in, haz_gain, &self.tmp_b, 1.0)?;
            let hx_a = x + 56.0 * ang_rad.cos();
            let hy_a = y + 56.0 * ang_rad.sin();
            let h_ahead = self.ssp_fine.encode(hx_a, hy_a);
            backend.upload_vec(&mut self.tmp_b, &h_ahead)?;
            backend.circconv(&self.fft_plan, &self.tag_hazard, &self.tmp_b, &mut self.tmp_c, false, false)?;
            backend.axpby_vec(&mut self.walls_in, 0.65 * haz_gain, &self.tmp_c, 1.0)?;
        }

        // -------------------------------------------------------------------
        // 5. Novelty-Gated Episodic Landmarks -> `map_items` (6 semantic classes + coarse long-range!)
        //    Matched long-persistence retention (`0.99985`, same as `map_visited`!) preserves
        //    `TAG_LOCKED_DOOR` / `TAG_EXIT` across 5,000+ frame keycard hunts without fading below `0.20`!
        // -------------------------------------------------------------------
        backend.axpby_vec(&mut self.items_in, 0.99985, &self.items_mem, 0.0)?;
        let project = |aim_err: f32, dist: f32| -> (f32, f32) {
            let bearing = ang_rad + aim_err * (PI / 4.0);
            (x + dist * bearing.cos(), y + dist * bearing.sin())
        };
        if vis.medkit_any() > 0.34 {
            let (mx, my) = project(vis.medkit_aim_err(), 110.0);
            let l_ssp = self.ssp_fine.encode(mx, my);
            let unbound = self.ssp_fine.unbind(&self.host_items, &self.tag_medkit_h);
            let raw = dot(&unbound, &l_ssp).max(0.0);
            let gain = (0.14 * (0.38 - raw).max(0.0) * vis.medkit_any() * MEM_WRITE_GAIN).clamp(0.0, 0.36);
            if gain > 1e-4 {
                backend.upload_vec(&mut self.tmp_b, &l_ssp)?;
                backend.circconv(&self.fft_plan, &self.tag_medkit, &self.tmp_b, &mut self.tmp_c, false, false)?;
                backend.axpby_vec(&mut self.items_in, gain, &self.tmp_c, 1.0)?;
            }
        }
        if vis.door_any() > 0.34 && !erase_deco_door {
            let (dx_l, dy_l) = project(vis.door_aim_err(), 110.0);
            let l_ssp = self.ssp_fine.encode(dx_l, dy_l);
            let unbound = self.ssp_fine.unbind(&self.host_items, &self.tag_door_h);
            let raw = dot(&unbound, &l_ssp).max(0.0);
            let gain = (0.12 * (0.36 - raw).max(0.0) * vis.door_any() * MEM_WRITE_GAIN).clamp(0.0, 0.30);
            if gain > 1e-4 {
                backend.upload_vec(&mut self.tmp_b, &l_ssp)?;
                backend.circconv(&self.fft_plan, &self.tag_door, &self.tmp_b, &mut self.tmp_c, false, false)?;
                backend.axpby_vec(&mut self.items_in, gain, &self.tmp_c, 1.0)?;
            }
        }
        if erase_deco_door {
            // Negatively unbind false decorative door panels from `TAG_DOOR` so they never override `TAG_WALL`!
            let unbound_d = self.ssp_fine.unbind(&self.host_items, &self.tag_door_h);
            for &d_dist in &[70.0_f32, 110.0_f32] {
                let fx = x + d_dist * ang_rad.cos();
                let fy = y + d_dist * ang_rad.sin();
                let d_ssp = self.ssp_fine.encode(fx, fy);
                let raw_d = dot(&unbound_d, &d_ssp).max(0.0);
                if raw_d > 0.08 {
                    let e_gain = (0.90 * raw_d * MEM_WRITE_GAIN).clamp(0.0, 1.20);
                    backend.upload_vec(&mut self.tmp_b, &d_ssp)?;
                    backend.circconv(&self.fft_plan, &self.tag_door, &self.tmp_b, &mut self.tmp_c, false, false)?;
                    backend.axpby_vec(&mut self.items_in, -e_gain, &self.tmp_c, 1.0)?;
                }
            }
        }
        // Automatic Falsification & Post-Unlock Self-Erasure of `TAG_LOCKED_DOOR`:
        //   1. If we backtrack WITH a keycard (`query_mode == LockedDoor`), press `USE` on a memorized
        //      `TAG_LOCKED_DOOR`, and `false_door_wall_event` proves it is actually a solid non-door wall
        //      (not a real locked door!), immediately erase `TAG_LOCKED_DOOR` so `NAV_GOAL` never loops!
        //   2. If we physically walk straight through a purely visual `TAG_LOCKED_DOOR` WITHOUT a key, erase it!
        //   3. If we are backtracking WITH the key (`query_mode == LockedDoor`) and physically walk PAST
        //      the memorized locked-door into FRESH UNVISITED ground beyond it (`raw_vis_ahead < 0.15`),
        //      negatively unbind it so `NAV_EXPLORE` takes over seamlessly inside the newly unlocked wing!
        let mut just_unlocked_passed = false;
        // 0. Drift-immune causal unlock confirmation (pure VSA global projection subtraction, ZERO GPS!):
        //    When carrying a key (`query_mode == LockedDoor` / `locked_door_unlocked_event`), after pressing
        //    USE on a visually recognized locked door and stepping through the now-open doorway into fresh
        //    unvisited ground (`raw_vis_ahead < 0.18`), unbind `TAG_LOCKED_DOOR` (fine + coarse) directly
        //    from `items_mem` to erase its stored peak regardless of 10k-frame path-integration drift!
        if self.has_locked_door_written && locked_door_unlocked_event {
            let ax = x + 110.0 * ang_rad.cos();
            let ay = y + 110.0 * ang_rad.sin();
            let raw_vis_ahead = dot(&self.cached_vis_f_u, &self.ssp_fine.encode(ax, ay)).max(0.0);
            if raw_vis_ahead < 0.18 {
                let unbound_lk = self.ssp_fine.unbind(&self.host_items, &self.tag_locked_door_h);
                let unbound_lk_c = self.ssp_coarse.unbind(&self.host_items, &self.tag_locked_door_c_h);
                let clear_gain = (0.35 * MEM_WRITE_GAIN).clamp(0.0, 3.2);
                backend.upload_vec(&mut self.tmp_b, &unbound_lk)?;
                backend.circconv(&self.fft_plan, &self.tag_locked_door, &self.tmp_b, &mut self.tmp_c, false, false)?;
                backend.axpby_vec(&mut self.items_in, -clear_gain, &self.tmp_c, 1.0)?;
                backend.upload_vec(&mut self.tmp_b, &unbound_lk_c)?;
                backend.circconv(&self.fft_plan, &self.tag_locked_door_c, &self.tmp_b, &mut self.tmp_c, false, false)?;
                backend.axpby_vec(&mut self.items_in, -clear_gain, &self.tmp_c, 1.0)?;
                self.has_locked_door_written = false;
                self.locked_door_causal = false;
                just_unlocked_passed = true;
            }
        }
        if !just_unlocked_passed
            && self.has_locked_door_written
            && false_door_wall_event
            && query_mode == HippQueryMode::LockedDoor
        {
            let unbound_lk = self.ssp_fine.unbind(&self.host_items, &self.tag_locked_door_h);
            let wx = x + 64.0 * ang_rad.cos();
            let wy = y + 64.0 * ang_rad.sin();
            let ahead_lk_ssp = self.ssp_fine.encode(wx, wy);
            let raw_here = dot(&unbound_lk, &pos_target).max(0.0);
            let raw_ahead = dot(&unbound_lk, &ahead_lk_ssp).max(0.0);
            let raw_peak = raw_here.max(raw_ahead);
            if raw_peak > 0.14 {
                let erase_gain = (1.35 * raw_peak * MEM_WRITE_GAIN).clamp(0.0, 2.40);
                let target_f = if raw_ahead >= raw_here { &ahead_lk_ssp } else { &pos_target };
                let target_c = if raw_ahead >= raw_here {
                    self.ssp_coarse.encode(wx, wy)
                } else {
                    pos_coarse_h.clone()
                };
                backend.upload_vec(&mut self.tmp_b, target_f)?;
                backend.circconv(&self.fft_plan, &self.tag_locked_door, &self.tmp_b, &mut self.tmp_c, false, false)?;
                backend.axpby_vec(&mut self.items_in, -erase_gain, &self.tmp_c, 1.0)?;
                backend.upload_vec(&mut self.tmp_b, &target_c)?;
                backend.circconv(&self.fft_plan, &self.tag_locked_door_c, &self.tmp_b, &mut self.tmp_c, false, false)?;
                backend.axpby_vec(&mut self.items_in, -erase_gain, &self.tmp_c, 1.0)?;
                self.has_locked_door_written = false;
                self.locked_door_causal = false;
                just_unlocked_passed = true;
            }
        }
        if !just_unlocked_passed
            && self.has_locked_door_written
            && fv > 2.5
            && vis.locked_door_any() < 0.28
            && vis.wall_center() < 0.48
        {
            let unbound_lk = self.ssp_fine.unbind(&self.host_items, &self.tag_locked_door_h);
            let unbound_lk_c = self.ssp_coarse.unbind(&self.host_items, &self.tag_locked_door_c_h);
            let raw_here = dot(&unbound_lk, &pos_target).max(0.0);
            let raw_c_here = dot(&unbound_lk_c, &pos_coarse_h).max(0.0);
            let ax = x + 110.0 * ang_rad.cos();
            let ay = y + 110.0 * ang_rad.sin();
            let ahead_ssp = self.ssp_fine.encode(ax, ay);
            let raw_vis_ahead = dot(&self.cached_vis_f_u, &ahead_ssp).max(0.0);
            let should_erase = if query_mode == HippQueryMode::LockedDoor {
                // Multi-scale fine+coarse HexSSP resonance (`raw_here > 0.28 && raw_c_here > 0.24`)
                // rejects distant fine hexagonal sidelobes (~0.18..0.22) so cross-map backtracking
                // NEVER prematurely erases `TAG_LOCKED_DOOR` before physically passing through it!
                raw_here > 0.28 && raw_c_here > 0.24 && raw_vis_ahead < 0.15
            } else {
                // Only falsify purely visual (non-causal) locked-door sightings if we physically walk
                // dead-center through them into unvisited ground beyond — never erase a causally confirmed
                // locked door when turning away to search for the keycard!
                !self.locked_door_causal && raw_here > 0.28 && raw_c_here > 0.24 && raw_vis_ahead < 0.15
            };
            if should_erase {
                let erase_gain = (1.15 * raw_here * MEM_WRITE_GAIN).clamp(0.0, 1.90);
                backend.circconv(&self.fft_plan, &self.tag_locked_door, &self.tmp_a, &mut self.tmp_c, false, false)?;
                backend.axpby_vec(&mut self.items_in, -erase_gain, &self.tmp_c, 1.0)?;
                backend.upload_vec(&mut self.tmp_b, &pos_coarse_h)?;
                backend.circconv(&self.fft_plan, &self.tag_locked_door_c, &self.tmp_b, &mut self.tmp_c, false, false)?;
                backend.axpby_vec(&mut self.items_in, -erase_gain, &self.tmp_c, 1.0)?;
                self.has_locked_door_written = false;
                self.locked_door_causal = false;
                just_unlocked_passed = true;
            }
        }
        // Bind `TAG_LOCKED_DOOR` ONLY on unmistakable high-SNR foveal locked-door sightings (`> 0.56`,
        // clearly dominating regular `door_fovea`) whose far side is ACTUALLY UNVISITED (`!locked_beyond_visited`),
        // OR causally confirmed `locked_door_event` (USE failed to open the door at t >= 0.95s) — never
        // re-write `TAG_LOCKED_DOOR` when glancing back at the back side of an already-unlocked door!
        let locked_beyond_visited = if vis.locked_door_fovea() > 0.38 {
            let l_ang = ang_rad + vis.locked_door_aim_err() * (PI / 4.0);
            let bx1 = x + 220.0 * l_ang.cos();
            let by1 = y + 220.0 * l_ang.sin();
            let bx2 = x + 320.0 * l_ang.cos();
            let by2 = y + 320.0 * l_ang.sin();
            let b1 = dot(&self.cached_vis_f_u, &self.ssp_fine.encode(bx1, by1)).max(0.0);
            let b2 = dot(&self.cached_vis_c_u, &self.ssp_coarse.encode(bx2, by2)).max(0.0);
            b1 > 0.16 || b2 > 0.20
        } else {
            false
        };
        let locked_sight = vis.locked_door_fovea() > 0.56
            && vis.locked_door_fovea() >= vis.door_fovea() * 1.05
            && vis.exit_any() < 0.25
            && !locked_beyond_visited;
        if !just_unlocked_passed && (locked_sight || locked_door_event) {
            let aim = if vis.locked_door_any() > 0.26 {
                vis.locked_door_aim_err()
            } else {
                vis.door_aim_err()
            };
            let dist = if locked_door_event { 64.0 } else { 110.0 };
            let sal = if locked_door_event {
                1.0
            } else {
                vis.locked_door_any().max(0.65)
            };
            let (lx, ly) = project(aim, dist);
            let l_ssp = self.ssp_fine.encode(lx, ly);
            let unbound = self.ssp_fine.unbind(&self.host_items, &self.tag_locked_door_h);
            let raw = dot(&unbound, &l_ssp).max(0.0);
            // High one-shot episodic write gain (`clamp 3.6`, `alpha ~ 0.09 -> +0.33/frame`) so even a
            // single confirmed sighting or causal `locked_door_event` exceeds wavefront readout thresholds!
            let gain = (0.85 * (0.48 - raw).max(0.0) * sal * MEM_WRITE_GAIN).clamp(0.0, 3.6);
            if gain > 1e-4 {
                backend.upload_vec(&mut self.tmp_b, &l_ssp)?;
                backend.circconv(&self.fft_plan, &self.tag_locked_door, &self.tmp_b, &mut self.tmp_c, false, false)?;
                backend.axpby_vec(&mut self.items_in, gain, &self.tmp_c, 1.0)?;
            }
            // Also bind coarse `L=220u` HexSSP for long-range (`±3,200u`) cross-map backtracking!
            let lc_ssp = self.ssp_coarse.encode(lx, ly);
            let unbound_c = self.ssp_coarse.unbind(&self.host_items, &self.tag_locked_door_c_h);
            let raw_c = dot(&unbound_c, &lc_ssp).max(0.0);
            let gain_c = (0.85 * (0.48 - raw_c).max(0.0) * sal * MEM_WRITE_GAIN).clamp(0.0, 3.6);
            if gain_c > 1e-4 {
                backend.upload_vec(&mut self.tmp_b, &lc_ssp)?;
                backend.circconv(&self.fft_plan, &self.tag_locked_door_c, &self.tmp_b, &mut self.tmp_c, false, false)?;
                backend.axpby_vec(&mut self.items_in, gain_c, &self.tmp_c, 1.0)?;
            }
            if locked_door_event || gain_c > 0.30 || raw_c > 0.14 || raw > 0.14 {
                self.has_locked_door_written = true;
            }
            if locked_door_event {
                self.locked_door_causal = true;
            }
        }
        if vis.switch_any() > 0.34 {
            let (sx, sy) = project(vis.switch_aim_err(), 105.0);
            let l_ssp = self.ssp_fine.encode(sx, sy);
            let unbound = self.ssp_fine.unbind(&self.host_items, &self.tag_switch_h);
            let raw = dot(&unbound, &l_ssp).max(0.0);
            let gain = (0.14 * (0.38 - raw).max(0.0) * vis.switch_any() * MEM_WRITE_GAIN).clamp(0.0, 0.34);
            if gain > 1e-4 {
                backend.upload_vec(&mut self.tmp_b, &l_ssp)?;
                backend.circconv(&self.fft_plan, &self.tag_switch, &self.tmp_b, &mut self.tmp_c, false, false)?;
                backend.axpby_vec(&mut self.items_in, gain, &self.tmp_c, 1.0)?;
            }
        }
        if vis.keycard_any() > 0.32 {
            let (kx, ky) = project(vis.keycard_aim_err(), 115.0);
            let l_ssp = self.ssp_fine.encode(kx, ky);
            let unbound = self.ssp_fine.unbind(&self.host_items, &self.tag_keycard_h);
            let raw = dot(&unbound, &l_ssp).max(0.0);
            let gain = (0.20 * (0.42 - raw).max(0.0) * vis.keycard_any() * MEM_WRITE_GAIN).clamp(0.0, 0.46);
            if gain > 1e-4 {
                backend.upload_vec(&mut self.tmp_b, &l_ssp)?;
                backend.circconv(&self.fft_plan, &self.tag_keycard, &self.tmp_b, &mut self.tmp_c, false, false)?;
                backend.axpby_vec(&mut self.items_in, gain, &self.tmp_c, 1.0)?;
            }
        }
        if vis.exit_any() > 0.36 && vis.enemy_any() < 0.40 {
            let (ex, ey) = project(vis.exit_aim_err(), 115.0);
            let l_ssp = self.ssp_fine.encode(ex, ey);
            let unbound = self.ssp_fine.unbind(&self.host_items, &self.tag_exit_h);
            let raw = dot(&unbound, &l_ssp).max(0.0);
            let gain = (0.20 * (0.44 - raw).max(0.0) * vis.exit_any() * MEM_WRITE_GAIN).clamp(0.0, 0.48);
            if gain > 1e-4 {
                backend.upload_vec(&mut self.tmp_b, &l_ssp)?;
                backend.circconv(&self.fft_plan, &self.tag_exit, &self.tmp_b, &mut self.tmp_c, false, false)?;
                backend.axpby_vec(&mut self.items_in, gain, &self.tmp_c, 1.0)?;
            }
            let ec_ssp = self.ssp_coarse.encode(ex, ey);
            let unbound_c = self.ssp_coarse.unbind(&self.host_items, &self.tag_exit_c_h);
            let raw_c = dot(&unbound_c, &ec_ssp).max(0.0);
            let gain_c = (0.20 * (0.44 - raw_c).max(0.0) * vis.exit_any() * MEM_WRITE_GAIN).clamp(0.0, 0.48);
            if gain_c > 1e-4 {
                backend.upload_vec(&mut self.tmp_b, &ec_ssp)?;
                backend.circconv(&self.fft_plan, &self.tag_exit_c, &self.tmp_b, &mut self.tmp_c, false, false)?;
                backend.axpby_vec(&mut self.items_in, gain_c, &self.tmp_c, 1.0)?;
            }
        }

        // -------------------------------------------------------------------
        // 6. Sighted Enemies -> `map_enemies`
        // -------------------------------------------------------------------
        backend.axpby_vec(&mut self.enemies_in, 0.992, &self.enemies_mem, 0.0)?;
        if vis.enemy_any() > 0.35 {
            let (ex, ey) = project(vis.enemy_aim_err(), 160.0);
            let e_ssp = self.ssp_fine.encode(ex, ey);
            backend.upload_vec(&mut self.tmp_b, &e_ssp)?;
            backend.circconv(&self.fft_plan, &self.tag_enemy, &self.tmp_b, &mut self.tmp_c, false, false)?;
            backend.axpby_vec(&mut self.enemies_in, 0.18 * vis.enemy_any(), &self.tmp_c, 1.0)?;
        }

        // -------------------------------------------------------------------
        // 7. PFC-Gated SSP Unbinding (`map_items ⊛ TAG^{-1}` -> `query_in`)
        // -------------------------------------------------------------------
        let query_tag = match query_mode {
            HippQueryMode::Explore | HippQueryMode::Door => &self.tag_door,
            HippQueryMode::Medkit => &self.tag_medkit,
            HippQueryMode::LockedDoor => &self.tag_locked_door,
            HippQueryMode::Switch => &self.tag_switch,
            HippQueryMode::Keycard => &self.tag_keycard,
            HippQueryMode::Exit => &self.tag_exit,
        };
        backend.circconv(&self.fft_plan, &self.items_mem, query_tag, &mut self.query_in, false, true)?;

        // Spiking Product inputs for neural circular-convolution binding activity
        backend.axpby_vec(&mut self.sq1_in, 0.5, &self.pos_filt, 0.0)?;
        backend.axpby_vec(&mut self.sq1_in, 0.5, &self.tag_vis_fine, 1.0)?;
        backend.axpby_vec(&mut self.sq2_in, 0.5, &self.pos_filt, 0.0)?;
        backend.axpby_vec(&mut self.sq2_in, -0.5, &self.tag_vis_fine, 1.0)?;

        // -------------------------------------------------------------------
        // 8. 2-D Spiking Voja + PES Place Cells (driven by internal SSP-SLAM pose `(x, y)`!)
        // -------------------------------------------------------------------
        let scales = [140.0_f32, 320.0, 680.0, 1400.0];
        let mut p_in = [0.0_f32; NUM_PLACE_SCALES * 2];
        for (i, &sc) in scales.iter().enumerate() {
            p_in[i * 2] = (x / sc).sin();
            p_in[i * 2 + 1] = (y / sc).sin();
        }
        backend.upload_vec(&mut self.place_in, &p_in)?;

        let mut p_cur = [0.0_f32; NUM_PLACE_SCALES * 2];
        backend.download_vec(&self.place_filt, &mut p_cur)?;
        let safety_target = if damage_signal > 0.05 {
            -damage_signal.clamp(0.0, 1.0)
        } else {
            0.12
        };
        let reward_target = reward_signal.clamp(-1.0, 1.0);
        let mut p_err = [0.0_f32; NUM_PLACE_SCALES * 2];
        for i in 0..NUM_PLACE_SCALES {
            p_err[i * 2] = (p_cur[i * 2] - safety_target).clamp(-1.0, 1.0);
            p_err[i * 2 + 1] = (p_cur[i * 2 + 1] - reward_target).clamp(-1.0, 1.0);
        }
        backend.upload_vec(&mut self.place_err, &p_err)?;
        Ok(())
    }

    /// Execute one `dt = 1 ms` spiking tick across all 8 SSP slabs + Vestibular HD Ring + 2-D Place Cells.
    pub fn step_tick(&mut self, backend: &B, dt: f32) -> Result<()> {
        backend.encode_lif_and_decode(&mut self.hd_slab, &self.hd_in, &mut self.hd_dec, dt)?;
        backend.lowpass_step(&mut self.hd_filt, &self.hd_dec, TAU_HD_RING, dt)?;

        backend.encode_lif_and_decode(&mut self.ssp_slabs[0], &self.pos_in, &mut self.pos_dec, dt)?;
        backend.lowpass_step(&mut self.pos_filt, &self.pos_dec, TAU_POS_VCO, dt)?;

        backend.encode_lif_and_decode(&mut self.ssp_slabs[1], &self.walls_in, &mut self.walls_dec, dt)?;
        backend.lowpass_step(&mut self.walls_mem, &self.walls_dec, TAU_HIPP_MEM, dt)?;

        backend.encode_lif_and_decode(&mut self.ssp_slabs[2], &self.items_in, &mut self.items_dec, dt)?;
        backend.lowpass_step(&mut self.items_mem, &self.items_dec, TAU_HIPP_MEM, dt)?;

        backend.encode_lif_and_decode(&mut self.ssp_slabs[3], &self.enemies_in, &mut self.enemies_dec, dt)?;
        backend.lowpass_step(&mut self.enemies_mem, &self.enemies_dec, 0.05, dt)?;

        backend.encode_lif_and_decode(&mut self.ssp_slabs[4], &self.visited_in, &mut self.visited_dec, dt)?;
        backend.lowpass_step(&mut self.visited_mem, &self.visited_dec, TAU_HIPP_MEM, dt)?;

        backend.encode_lif_and_decode(&mut self.ssp_slabs[5], &self.sq1_in, &mut self.sq1_out, dt)?;
        backend.encode_lif_and_decode(&mut self.ssp_slabs[6], &self.sq2_in, &mut self.sq2_out, dt)?;

        backend.encode_lif_and_decode(&mut self.ssp_slabs[7], &self.query_in, &mut self.query_dec, dt)?;
        backend.lowpass_step(&mut self.query_filt, &self.query_dec, 0.02, dt)?;

        backend.encode_lif_and_decode(&mut self.place_slab, &self.place_in, &mut self.place_dec, dt)?;
        backend.lowpass_step(&mut self.place_filt, &self.place_dec, 0.02, dt)?;
        backend.voja_update_inplace(&mut self.place_slab, &self.place_in, 1.0, self.voja_lr, dt)?;
        backend.pes_update_inplace(&mut self.place_slab, &self.place_err, self.pes_lr, dt)?;
        Ok(())
    }

    pub fn take_frame_telemetry(&mut self, backend: &B) -> Result<u64> {
        let mut spikes = 0u64;
        for slab in &mut self.ssp_slabs {
            spikes += backend.take_slab_spikes(slab)?;
        }
        spikes += backend.take_slab_spikes(&mut self.hd_slab)?;
        spikes += backend.take_slab_spikes(&mut self.place_slab)?;
        self.last_pes_delta = backend.take_slab_pes_delta(&mut self.place_slab)?;
        Ok(spikes)
    }

    /// Pure-HexSSP Parseval readout + 2-D SSP Wavefront Potential-Field Navigation (`33×33` @ `80u`).
    pub fn readout_cues(&mut self, backend: &B) -> Result<HippocampusCues> {
        backend.download_vec(&self.visited_mem, &mut self.host_visited)?;
        backend.download_vec(&self.walls_mem, &mut self.host_walls)?;
        backend.download_vec(&self.items_mem, &mut self.host_items)?;
        backend.download_vec(&self.query_filt, &mut self.host_query)?;

        let mut p_cur = [0.0_f32; NUM_PLACE_SCALES * 2];
        backend.download_vec(&self.place_filt, &mut p_cur)?;
        let mut safety_sum = 0.0_f32;
        let mut reward_sum = 0.0_f32;
        for i in 0..NUM_PLACE_SCALES {
            safety_sum += p_cur[i * 2];
            reward_sum += p_cur[i * 2 + 1];
        }
        let raw_place_safety = (safety_sum / (NUM_PLACE_SCALES as f32)).clamp(-1.0, 1.0);
        let place_reward = (reward_sum / (NUM_PLACE_SCALES as f32)).clamp(-1.0, 1.0);

        // Unbind spatial fields once per frame and cache for next frame's novelty-gated writes!
        self.cached_vis_f_u = self.ssp_fine.unbind(&self.host_visited, &self.tag_vis_fine_h);
        self.cached_vis_c_u = self.ssp_coarse.unbind(&self.host_visited, &self.tag_vis_coarse_h);
        self.cached_wall_u = self.ssp_fine.unbind(&self.host_walls, &self.tag_wall_h);
        self.cached_non_door_u = self.ssp_fine.unbind(&self.host_walls, &self.tag_non_door_h);
        let hazard_u = self.ssp_fine.unbind(&self.host_walls, &self.tag_hazard_h);

        let spec_vis_f = self.ssp_fine.prepare_spectrum(&self.cached_vis_f_u);
        let spec_vis_c = self.ssp_coarse.prepare_spectrum(&self.cached_vis_c_u);
        let spec_haz_here = self.ssp_fine.prepare_spectrum(&hazard_u);

        let x = self.last_x;
        let y = self.last_y;
        let ang = self.last_angle_rad;
        const NORM_SSP: f32 = 1.0 / 0.32;

        // Combine slow online 2-D Voja+PES place safety with fast 1-tick episodic `TAG_HAZARD` HexSSP
        // readout at `(x, y)` so stepping into radioactive nukage triggers immediate dry-ground evacuation!
        let haz_here = (self.ssp_fine.dot_spectrum_fast(&spec_haz_here, x, y, 512) * NORM_SSP).clamp(0.0, 1.0);
        let haz_penalty = ((haz_here - 0.16).max(0.0) / 0.28).clamp(0.0, 1.0);
        let place_safety = (raw_place_safety - 0.85 * haz_penalty).clamp(-1.0, 1.0);

        // 1. Multi-scale familiarity & novelty at current SSP-SLAM pose
        let fam_f_here = (self.ssp_fine.dot_spectrum_fast(&spec_vis_f, x, y, 512) * NORM_SSP).clamp(0.0, 1.0);
        let fam_c_here = (self.ssp_coarse.dot_spectrum_fast(&spec_vis_c, x, y, 512) * NORM_SSP).clamp(0.0, 1.0);
        let local_familiarity = (0.65 * fam_f_here + 0.35 * fam_c_here).clamp(0.0, 1.0);
        let novelty = (1.0 - local_familiarity).clamp(0.0, 1.0);

        // 2. Single-dot-product return-door & causal non-door suppression!
        //    - `door_beyond_novelty`: probes `180u..360u` beyond sighted door (suppresses return doors!).
        //    - `non_door_ahead`: probes `TAG_NON_DOOR` at `60u..165u` along door/switch ray (suppresses
        //      causally falsified decorative walls & already-pressed switches without touching `map_visited`!).
        let vis = &self.last_vis_snapshot;
        let door_beyond_novelty = if vis.door_any() > 0.22 || vis.locked_door_any() > 0.20 {
            let aim = if vis.locked_door_any() > vis.door_any() {
                vis.locked_door_aim_err()
            } else {
                vis.door_aim_err()
            };
            let door_ang = ang + aim * (PI / 4.0);
            let bx1 = x + 180.0 * door_ang.cos();
            let by1 = y + 180.0 * door_ang.sin();
            let bx2 = x + 260.0 * door_ang.cos();
            let by2 = y + 260.0 * door_ang.sin();
            let bx3 = x + 360.0 * door_ang.cos();
            let by3 = y + 360.0 * door_ang.sin();
            let f1 = (self.ssp_fine.dot_spectrum_fast(&spec_vis_f, bx1, by1, 512) * NORM_SSP).clamp(0.0, 1.0);
            let f2 = (self.ssp_fine.dot_spectrum_fast(&spec_vis_f, bx2, by2, 512) * NORM_SSP).clamp(0.0, 1.0);
            let c3 = (self.ssp_coarse.dot_spectrum_fast(&spec_vis_c, bx3, by3, 512) * NORM_SSP).clamp(0.0, 1.0);
            let beyond_fam = (0.50 * f1 + 0.30 * f2 + 0.20 * c3).clamp(0.0, 1.0);
            (1.0 - beyond_fam).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let non_door_ahead = if vis.door_any() > 0.20 || vis.switch_any() > 0.22 || vis.locked_door_any() > 0.20 {
            let spec_nd = self.ssp_fine.prepare_spectrum(&self.cached_non_door_u);
            let aim = if vis.locked_door_any() >= vis.door_any().max(vis.switch_any()) {
                vis.locked_door_aim_err()
            } else if vis.switch_any() > vis.door_any() {
                vis.switch_aim_err()
            } else {
                vis.door_aim_err()
            };
            let d_ang = ang + aim * (PI / 4.0);
            let mut max_nd = 0.0_f32;
            for &dist in &[60.0_f32, 110.0_f32, 165.0_f32] {
                let nx = x + dist * d_ang.cos();
                let ny = y + dist * d_ang.sin();
                let v = (self.ssp_fine.dot_spectrum_fast(&spec_nd, nx, ny, 512) * NORM_SSP).clamp(0.0, 1.0);
                if v > max_nd {
                    max_nd = v;
                }
            }
            // Reject HexSSP noise floor (< 0.26) so untested doors stay cleanly at 0.0!
            ((max_nd - 0.26).max(0.0) / 0.45).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // 3. 2-D SSP Wavefront Potential-Field Navigation (`33×33` @ `80u` = `2,560u × 2,560u`)
        //    Refreshes every 4th frame (~9 Hz — 4x faster than DOOM walking speed!) with 256 modes!
        let run_wavefront = self.wavefront_frame_counter.is_multiple_of(4) || self.cached_cues.nav_strength == 0.0;
        self.wavefront_frame_counter = self.wavefront_frame_counter.wrapping_add(1);

        let (explore_turn_hint, frontier_behind, nav_strength, goal_turn_raw, goal_str_raw) =
            if run_wavefront {
                let door_vec = self.ssp_fine.unbind(&self.host_items, &self.tag_door_h);
                let spec_wall = self.ssp_fine.prepare_spectrum(&self.cached_wall_u);
                let spec_door = self.ssp_fine.prepare_spectrum(&door_vec);
                let spec_q = self.ssp_fine.prepare_spectrum(&self.host_query);
                self.compute_wavefront_navigation(
                    x,
                    y,
                    ang,
                    &spec_vis_f,
                    &spec_vis_c,
                    &spec_wall,
                    &spec_haz_here,
                    &spec_door,
                    &spec_q,
                )
            } else {
                (
                    self.cached_cues.explore_turn_hint,
                    self.cached_cues.frontier_behind,
                    self.cached_cues.nav_strength,
                    if self.last_query_mode == HippQueryMode::Medkit {
                        self.cached_cues.medkit_turn_hint
                    } else {
                        self.cached_cues.goal_turn_hint
                    },
                    if self.last_query_mode == HippQueryMode::Medkit {
                        self.cached_cues.medkit_memory_strength
                    } else {
                        self.cached_cues.goal_memory_strength
                    },
                )
            };

        // `has_locked_door_written` persists across the episode until confirmed post-unlock pass-through
        // (`just_unlocked_passed`) or episode reset, immune to 200u coarse grid-phase aliasing dips!
        let locked_door_known = if self.has_locked_door_written { 1.0 } else { 0.0 };

        let (medkit_turn_hint, medkit_memory_strength, goal_turn_hint, goal_memory_strength) =
            match self.last_query_mode {
                HippQueryMode::Explore => (0.0, 0.0, explore_turn_hint, nav_strength),
                HippQueryMode::Medkit => (goal_turn_raw, goal_str_raw, 0.0, 0.0),
                HippQueryMode::Door
                | HippQueryMode::LockedDoor
                | HippQueryMode::Switch
                | HippQueryMode::Keycard
                | HippQueryMode::Exit => (0.0, 0.0, goal_turn_raw, goal_str_raw),
            };

        let cues = HippocampusCues {
            novelty,
            explore_turn_hint,
            frontier_behind,
            door_beyond_novelty,
            medkit_turn_hint,
            medkit_memory_strength,
            goal_turn_hint,
            goal_memory_strength,
            place_safety,
            place_reward,
            local_familiarity,
            nav_strength,
            locked_door_known,
            non_door_ahead,
        };
        self.cached_cues = cues;
        Ok(cues)
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_wavefront_navigation(
        &self,
        x: f32,
        y: f32,
        ang: f32,
        spec_vis_f: &SspSpectrum,
        spec_vis_c: &SspSpectrum,
        spec_wall: &SspSpectrum,
        spec_haz: &SspSpectrum,
        spec_door: &SspSpectrum,
        spec_q: &SspSpectrum,
    ) -> (f32, f32, f32, f32, f32) {
        const NORM_SSP: f32 = 1.0 / 0.32;
        let half_span = (WF_HALF as f32) * WF_STEP;
        let bounds = (x - half_span, x + half_span, y - half_span, y + half_span);

        // Batch-decode fine & coarse HexSSP fields sharing one trig table (`< 0.2 ms`!)
        let sealed_locked =
            self.has_locked_door_written && self.last_query_mode != HippQueryMode::LockedDoor;
        let lk_vec_opt = if sealed_locked {
            Some(self.ssp_fine.unbind(&self.host_items, &self.tag_locked_door_h))
        } else {
            None
        };
        let lk_c_vec_opt = if sealed_locked {
            Some(self.ssp_coarse.unbind(&self.host_items, &self.tag_locked_door_c_h))
        } else {
            None
        };
        let spec_lk_opt = lk_vec_opt
            .as_ref()
            .map(|v| self.ssp_fine.prepare_spectrum(v));
        let spec_lk_c_opt = lk_c_vec_opt
            .as_ref()
            .map(|v| self.ssp_coarse.prepare_spectrum(v));
        let mut fine_specs: Vec<&SspSpectrum> = vec![spec_vis_f, spec_wall, spec_haz, spec_door, spec_q];
        if let Some(ref slk) = spec_lk_opt {
            fine_specs.push(slk);
        }
        let fine_maps = self
            .ssp_fine
            .decode_heatmaps_batch(&fine_specs, bounds, WF_RES, 256);
        let coarse_maps = if let Some(ref slkc) = spec_lk_c_opt {
            self.ssp_coarse
                .decode_heatmaps_batch(&[spec_vis_c, slkc], bounds, WF_RES, 192)
        } else {
            self.ssp_coarse
                .decode_heatmaps_batch(&[spec_vis_c], bounds, WF_RES, 192)
        };

        let vf = &fine_maps[0];
        let wm = &fine_maps[1];
        let hm = &fine_maps[2];
        let dm = &fine_maps[3];
        let qm = &fine_maps[4];
        let lkm_opt = if sealed_locked { Some(&fine_maps[5]) } else { None };
        let vc = &coarse_maps[0];
        let lk_cm_opt = if sealed_locked { Some(&coarse_maps[1]) } else { None };

        let n = WF_RES * WF_RES;
        let mut g = vec![1.0_f32; n];
        let mut explored = vec![false; n];
        let mut any_explored = false;

        for idx in 0..n {
            let vis_f = (vf[idx] * NORM_SSP).clamp(0.0, 1.0);
            let wall_v = (wm[idx] * NORM_SSP).clamp(0.0, 1.0);
            let haz_v = (hm[idx] * NORM_SSP).clamp(0.0, 1.0);
            let lk_v = lkm_opt.map(|m| m[idx]).unwrap_or(0.0);
            let lk_cv = lk_cm_opt.map(|m| m[idx]).unwrap_or(0.0);

            // While searching for a keycard (`sealed_locked`), treat the memorized locked door
            // (both fine `L=60u` and coarse `L=220u` span covering the full 128u doorway + skullposts!)
            // as an IMPASSABLE sealed barrier in `s_explore` so the unexplored wing behind it NEVER
            // drags the agent back to the locked door over and over before acquiring the key!
            if lk_v > 0.12 || lk_cv > 0.22 {
                g[idx] = 0.02;
                continue;
            }

            // Calibrated `L=60u` wall occupancy (`onset=0.42, width=0.38`): keeps narrow 96u corridors
            // (side-wall halo ~0.48 -> g≈0.85) WIDE OPEN while sealing solid walls (wall_v>=0.75 -> g<0.18)!
            let wall_occ = ((wall_v - 0.42) / 0.38).clamp(0.0, 1.0);
            let haz_occ = ((haz_v - 0.24) / 0.42).clamp(0.0, 1.0);
            let mut pass_w = (1.0 - 0.96 * wall_occ).clamp(0.02, 1.0);
            // Any dry cell we literally walked through or identified as an unblocked door portal is passable,
            // while burning radioactive nukage/hazard cells & confirmed solid walls (`wall_v >= 0.58`) STAY blocked!
            if vis_f > 0.25 {
                pass_w = pass_w.max(0.86);
            }
            if (dm[idx] * NORM_SSP) > 0.28 && wall_v < 0.64 {
                pass_w = pass_w.max(0.84);
            }
            // Radioactive nukage/hazard cells are walkable-but-costly (`g ≈ 0.54`):
            // from dry ground this penalizes crossing nukage by >3x, while from INSIDE a pit
            // the Bellman gradient still propagates strongly (`+100%/cell`) straight to dry ground!
            g[idx] = (pass_w * (1.0 - 0.46 * haz_occ)).clamp(0.02, 1.0);

            // Strictly fine-scale passable explored footprint (`vis_f > 0.28 && g >= 0.52 && wall_v < 0.52`):
            // NEVER let `L=220u` coarse visited spillover jump across outer map walls and seed fake
            // unreachable "void frontiers" 160u..240u outside solid walls!
            if vis_f > 0.28 && g[idx] >= 0.52 && wall_v < 0.52 {
                explored[idx] = true;
                any_explored = true;
            }
        }
        // Live Dorsal free-space carving: open visual rays (`vis.wall[col] < 0.32`) keep narrow
        // archways & corridors (`64u..96u`) conductive so adjacent jamb `TAG_WALL` blur never seals them,
        // without erasing confirmed tactile walls / waist-high window sills (`wall_v >= 0.48`) or sealed locked doors!
        let vis_now = &self.last_vis_snapshot;
        let inv_step = 1.0 / WF_STEP;
        for (col, &col_deg) in FOVEA_COL_ANGLES_DEG_9.iter().enumerate() {
            if vis_now.wall[col] < 0.32 {
                let r_ang = ang + col_deg.to_radians();
                let (sr, cr) = r_ang.sin_cos();
                for &dist in &[80.0_f32, 160.0_f32] {
                    let gx = (WF_HALF as f32 + dist * cr * inv_step).round() as isize;
                    let gy = (WF_HALF as f32 + dist * sr * inv_step).round() as isize;
                    if gx >= 0 && gx < WF_RES as isize && gy >= 0 && gy < WF_RES as isize {
                        let c_idx = (gy as usize) * WF_RES + (gx as usize);
                        let haz_v = (hm[c_idx] * NORM_SSP).clamp(0.0, 1.0);
                        let wall_v = (wm[c_idx] * NORM_SSP).clamp(0.0, 1.0);
                        let lk_v = lkm_opt.map(|m| m[c_idx]).unwrap_or(0.0);
                        let lk_cv = lk_cm_opt.map(|m| m[c_idx]).unwrap_or(0.0);
                        if haz_v < 0.28 && wall_v < 0.60 && lk_v <= 0.12 && lk_cv <= 0.22 {
                            g[c_idx] = g[c_idx].max(0.80);
                        }
                    }
                }
            }
        }
        // Agent's own center cell is always traversable
        g[WF_HALF * WF_RES + WF_HALF] = 1.0;

        // Build Exploration Frontier sources (`S_explore`):
        // Unvisited passable (`g >= 0.48`, keeping 96u corridors open while blocking solid walls!) cells bordering explored space
        let mut s_explore = vec![0.0_f32; n];
        let mut has_frontier = false;
        for iy in 0..WF_RES {
            let y0 = iy.saturating_sub(1);
            let y1 = (iy + 1).min(WF_RES - 1);
            for ix in 0..WF_RES {
                let idx = iy * WF_RES + ix;
                let haz_v = (hm[idx] * NORM_SSP).clamp(0.0, 1.0);
                let wall_v = (wm[idx] * NORM_SSP).clamp(0.0, 1.0);
                let lk_v = lkm_opt.map(|m| m[idx]).unwrap_or(0.0);
                let lk_cv = lk_cm_opt.map(|m| m[idx]).unwrap_or(0.0);
                if g[idx] < 0.48 || haz_v > 0.26 || wall_v > 0.56 || lk_v > 0.12 || lk_cv > 0.22 {
                    continue;
                }
                let vis_f = (vf[idx] * NORM_SSP).clamp(0.0, 1.0);
                let vis_c = (vc[idx] * NORM_SSP).clamp(0.0, 1.0);
                let nov = (1.0 - (0.68 * vis_f + 0.32 * vis_c)).clamp(0.0, 1.0);
                if nov < 0.45 {
                    continue;
                }
                let mut adj_explored = !any_explored;
                if !adj_explored {
                    let x0 = ix.saturating_sub(1);
                    let x1 = (ix + 1).min(WF_RES - 1);
                    'nb: for ny in y0..=y1 {
                        for nx in x0..=x1 {
                            if explored[ny * WF_RES + nx] {
                                // Block diagonal corner-cutting through solid outer walls into map void!
                                let diag_ok = nx == ix
                                    || ny == iy
                                    || g[iy * WF_RES + nx] >= 0.48
                                    || g[ny * WF_RES + ix] >= 0.48;
                                if diag_ok {
                                    adj_explored = true;
                                    break 'nb;
                                }
                            }
                        }
                    }
                }
                if adj_explored {
                    // Strong boost on unvisited mapped doorways (excluding confirmed walls!)
                    let door_bonus = if wall_v < 0.52 {
                        ((dm[idx] * NORM_SSP - 0.26).max(0.0) * 0.60).clamp(0.0, 0.45)
                    } else {
                        0.0
                    };
                    let src = (0.72 * nov + door_bonus).clamp(0.0, 1.0);
                    s_explore[idx] = src;
                    if src > 0.20 {
                        has_frontier = true;
                    }
                }
            }
        }

        let (mut exp_turn, mut exp_behind, mut exp_str) = if has_frontier {
            let v_explore = propagate_wavefront(&g, &s_explore, WF_RES, WF_ITERS);
            extract_wavefront_steering(&v_explore, &g, WF_RES, ang, &self.last_vis_snapshot)
        } else {
            (0.0, 0.0, 0.0)
        };

        // Multi-Scale `±3,200u` Coarse HexSSP Exploration Fallback:
        // Run BEFORE any unbordered void fallback! When the local `±1,280u` wing is enclosed/explored
        // (`!has_frontier || exp_str < 0.16`), propagate across the `33×33 @ 200u` (`6,400u × 6,400u`)
        // coarse HexSSP sheet through walked corridors out to unexplored wings across the map!
        let mut used_coarse_explore = false;
        if any_explored && (!has_frontier || exp_str < 0.16) {
            const WF_COARSE_STEP: f32 = 200.0;
            const WF_COARSE_ITERS: usize = 30;
            let c_half_span = (WF_HALF as f32) * WF_COARSE_STEP;
            let c_bounds = (x - c_half_span, x + c_half_span, y - c_half_span, y + c_half_span);
            let c_maps = if let Some(ref slkc) = spec_lk_c_opt {
                self.ssp_coarse
                    .decode_heatmaps_batch(&[spec_vis_c, slkc], c_bounds, WF_RES, 384)
            } else {
                self.ssp_coarse
                    .decode_heatmaps_batch(&[spec_vis_c], c_bounds, WF_RES, 384)
            };
            let vcm = &c_maps[0];
            let lkcm_opt = if sealed_locked { Some(&c_maps[1]) } else { None };
            let mut exp_c = vec![false; n];
            let mut g_c = vec![0.02_f32; n];
            for idx in 0..n {
                let lk_cv = lkcm_opt.map(|m| m[idx]).unwrap_or(0.0);
                if lk_cv > 0.18 {
                    continue;
                }
                let vis_cv = (vcm[idx] * NORM_SSP).clamp(0.0, 1.0);
                if vis_cv > 0.38 {
                    exp_c[idx] = true;
                    g_c[idx] = 0.95;
                }
            }
            g_c[WF_HALF * WF_RES + WF_HALF] = 1.0;
            let mut s_exp_c = vec![0.0_f32; n];
            let mut has_c_front = false;
            for iy in 1..(WF_RES - 1) {
                for ix in 1..(WF_RES - 1) {
                    let idx = iy * WF_RES + ix;
                    if exp_c[idx] || lkcm_opt.map(|m| m[idx]).unwrap_or(0.0) > 0.18 {
                        continue;
                    }
                    let cx = c_bounds.0 + (ix as f32) * WF_COARSE_STEP;
                    let cy = c_bounds.2 + (iy as f32) * WF_COARSE_STEP;
                    let end_fw = (self.ssp_fine.dot_spectrum_fast(spec_wall, cx, cy, 256) * NORM_SSP)
                        .clamp(0.0, 1.0);
                    if end_fw >= 0.56 {
                        continue;
                    }
                    let mut reachable_from_nb = false;
                    'nbc: for ny in (iy - 1)..=(iy + 1) {
                        for nx in (ix - 1)..=(ix + 1) {
                            if !exp_c[ny * WF_RES + nx] {
                                continue;
                            }
                            let mx = 0.5 * (c_bounds.0 + (nx as f32) * WF_COARSE_STEP + cx);
                            let my = 0.5 * (c_bounds.2 + (ny as f32) * WF_COARSE_STEP + cy);
                            let mid_fw = (self.ssp_fine.dot_spectrum_fast(spec_wall, mx, my, 256)
                                * NORM_SSP)
                                .clamp(0.0, 1.0);
                            let mid_lk = spec_lk_opt
                                .as_ref()
                                .map(|slk| self.ssp_fine.dot_spectrum_fast(slk, mx, my, 256))
                                .unwrap_or(0.0);
                            if mid_fw < 0.72 && mid_lk <= 0.14 {
                                reachable_from_nb = true;
                                break 'nbc;
                            }
                        }
                    }
                    if reachable_from_nb {
                        let vis_cv = (vcm[idx] * NORM_SSP).clamp(0.0, 1.0);
                        s_exp_c[idx] = (1.0 - vis_cv).clamp(0.0, 1.0);
                        g_c[idx] = 0.80;
                        if s_exp_c[idx] > 0.25 {
                            has_c_front = true;
                        }
                    }
                }
            }
            if has_c_front {
                let v_exp_c = propagate_wavefront(&g_c, &s_exp_c, WF_RES, WF_COARSE_ITERS);
                let (ct, cb, cs) =
                    extract_wavefront_steering(&v_exp_c, &g_c, WF_RES, ang, &self.last_vis_snapshot);
                if cs > exp_str {
                    exp_turn = ct;
                    exp_behind = cb;
                    exp_str = cs;
                    used_coarse_explore = true;
                }
            }
        }
        // Last-resort local fallback ONLY if BOTH fine adjacent frontiers AND coarse cross-map frontiers are empty
        if !has_frontier && !used_coarse_explore {
            for iy in 2..=(WF_RES - 3) {
                for ix in 2..=(WF_RES - 3) {
                    let idx = iy * WF_RES + ix;
                    let haz_v = (hm[idx] * NORM_SSP).clamp(0.0, 1.0);
                    let wall_v = (wm[idx] * NORM_SSP).clamp(0.0, 1.0);
                    let lk_v = lkm_opt.map(|m| m[idx]).unwrap_or(0.0);
                    let lk_cv = lk_cm_opt.map(|m| m[idx]).unwrap_or(0.0);
                    if g[idx] > 0.48 && haz_v < 0.26 && wall_v < 0.54 && lk_v <= 0.12 && lk_cv <= 0.22 {
                        let nov = (1.0 - (vf[idx] * NORM_SSP).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                        if nov > 0.30 {
                            s_explore[idx] = 0.65 * nov;
                        }
                    }
                }
            }
            let v_explore = propagate_wavefront(&g, &s_explore, WF_RES, WF_ITERS);
            (exp_turn, exp_behind, exp_str) =
                extract_wavefront_steering(&v_explore, &g, WF_RES, ang, &self.last_vis_snapshot);
        }

        // Build PFC-Gated Episodic Goal Wavefront (`S_goal`) when querying a specific landmark!
        let (goal_turn, goal_str) = if self.last_query_mode == HippQueryMode::Explore {
            (exp_turn, exp_str)
        } else {
            let mut s_goal = vec![0.0_f32; n];
            let mut g_goal = vec![0.04_f32; n];
            let mut max_q = 0.0_f32;
            let peak_qv = qm.iter().copied().fold(0.0_f32, f32::max);
            let qf_thresh = (0.72 * peak_qv).max(0.22);
            for idx in 0..n {
                let vis_f = (vf[idx] * NORM_SSP).clamp(0.0, 1.0);
                let wall_v = (wm[idx] * NORM_SSP).clamp(0.0, 1.0);
                // Goal backtracking on the fine 80u grid retraces STRICTLY fine-scale WALKED corridors
                // (`vis_f > 0.22`) — NEVER let `L=220u` coarse visited spillover tunnel through unwalked rock walls!
                if vis_f > 0.22 && wall_v < 0.62 {
                    g_goal[idx] = g[idx].max(0.88);
                } else if (dm[idx] * NORM_SSP) > 0.28 && wall_v < 0.56 {
                    g_goal[idx] = 0.80;
                } else if wall_v > 0.48 {
                    g_goal[idx] = 0.02;
                }
                let qv = qm[idx];
                // Peak-relative threshold (`max(0.72 * peak_qv, 0.22)`) isolates ONLY the true landmark
                // peak and rejects hexagonal sidelobes & 256-mode subsampling noise!
                if qv > qf_thresh {
                    let src = ((qv - qf_thresh) / (peak_qv - qf_thresh).max(0.12)).clamp(0.0, 1.0);
                    s_goal[idx] = src;
                    g_goal[idx] = g_goal[idx].max(0.88);
                    max_q = max_q.max(src);
                }
            }
            g_goal[WF_HALF * WF_RES + WF_HALF] = 1.0;
            let fine_res = if max_q > 0.14 {
                let v_goal = propagate_wavefront(&g_goal, &s_goal, WF_RES, WF_ITERS + 8);
                let (gt, _gb, gs) =
                    extract_wavefront_steering(&v_goal, &g_goal, WF_RES, ang, &self.last_vis_snapshot);
                let combined_str = (gs * 1.35).max(0.55 * max_q).clamp(0.0, 1.0);
                Some((gt, combined_str, gs))
            } else {
                None
            };

            // For long-range goals (`LockedDoor`, `Exit`), ALWAYS consult the multi-scale coarse
            // `33×33 @ 200u` (`±3,200u` = `6,400u × 6,400u`) HexSSP wavefront whenever the fine grid
            // has no strong local peak (`peak_qv < 0.30` or `gs < 0.25`) so 1,800u+ cross-map
            // backtracking NEVER gets hijacked by a weak fine-grid noise sidelobe!
            let need_coarse = matches!(self.last_query_mode, HippQueryMode::LockedDoor | HippQueryMode::Exit)
                && match fine_res {
                    None => true,
                    Some((_, _, gs)) => peak_qv < 0.30 || gs < 0.25,
                };
            if need_coarse {
                const WF_COARSE_STEP: f32 = 160.0;
                const WF_COARSE_ITERS: usize = 36;
                let c_half_span = (WF_HALF as f32) * WF_COARSE_STEP;
                let c_bounds = (x - c_half_span, x + c_half_span, y - c_half_span, y + c_half_span);
                let c_tag_h = if self.last_query_mode == HippQueryMode::LockedDoor {
                    &self.tag_locked_door_c_h
                } else {
                    &self.tag_exit_c_h
                };
                let qc_vec = self.ssp_coarse.unbind(&self.host_items, c_tag_h);
                let spec_qc = self.ssp_coarse.prepare_spectrum(&qc_vec);
                let c_maps = self.ssp_coarse.decode_heatmaps_batch(
                    &[&spec_qc, spec_vis_c],
                    c_bounds,
                    WF_RES,
                    384,
                );
                let qcm = &c_maps[0];
                let vcm = &c_maps[1];
                let peak_qcv = qcm.iter().copied().fold(0.0_f32, f32::max);
                let qc_thresh = (0.72 * peak_qcv).max(0.20);
                let mut s_goal_c = vec![0.0_f32; n];
                let mut g_c = vec![0.02_f32; n];
                let mut max_qc = 0.0_f32;
                for idx in 0..n {
                    // STRICT walked-corridor conduction (`vcm > 0.23`, unwalked rock = `0.02`)
                    if vcm[idx] > 0.23 {
                        g_c[idx] = 0.95;
                    }
                    let qv = qcm[idx];
                    // Peak-relative coarse threshold (`max(0.72 * peak_qcv, 0.20)`) isolates ONLY the
                    // true landmark peak and rejects ~0.18 hexagonal grid sidelobes!
                    if qv > qc_thresh {
                        let src = ((qv - qc_thresh) / (peak_qcv - qc_thresh).max(0.10)).clamp(0.0, 1.0);
                        s_goal_c[idx] = src;
                        g_c[idx] = g_c[idx].max(0.88);
                        max_qc = max_qc.max(src);
                    }
                }
                g_c[WF_HALF * WF_RES + WF_HALF] = 1.0;

                // Fine-HexSSP wall-and-breadcrumb edge gating across adjacent walkable `160u` coarse cells:
                // blocks tunneling across thin `16u..160u` partition walls between two walked rooms (e.g.
                // back-to-back wings separated by a solid wall) while keeping offset doorways (`±45u`) open!
                let mut pass_e = vec![false; n];
                let mut pass_n = vec![false; n];
                let edge_open = |x0: f32, y0: f32, x1: f32, y1: f32, px: f32, py: f32, touches_goal: bool| -> bool {
                    const LANES: [f32; 3] = [0.0, -45.0, 45.0];
                    if touches_goal {
                        let mx = 0.5 * (x0 + x1);
                        let my = 0.5 * (y0 + y1);
                        return LANES.iter().any(|&off| {
                            let sx = mx + off * px;
                            let sy = my + off * py;
                            let wf = (self.ssp_fine.dot_spectrum_fast(spec_wall, sx, sy, 256) * NORM_SSP)
                                .clamp(0.0, 1.0);
                            wf <= 0.54
                        });
                    }
                    const TS: [f32; 3] = [0.25, 0.50, 0.75];
                    LANES.iter().any(|&off| {
                        TS.iter().all(|&t| {
                            let sx = x0 + t * (x1 - x0) + off * px;
                            let sy = y0 + t * (y1 - y0) + off * py;
                            let vf_v = (self.ssp_fine.dot_spectrum_fast(spec_vis_f, sx, sy, 256) * NORM_SSP)
                                .clamp(0.0, 1.0);
                            if vf_v < 0.14 {
                                return false;
                            }
                            let wf_v = (self.ssp_fine.dot_spectrum_fast(spec_wall, sx, sy, 256) * NORM_SSP)
                                .clamp(0.0, 1.0);
                            wf_v <= 0.52 || vf_v >= 0.24
                        })
                    })
                };
                for iy in 0..WF_RES {
                    let cy0 = c_bounds.2 + (iy as f32) * WF_COARSE_STEP;
                    for ix in 0..WF_RES {
                        let idx = iy * WF_RES + ix;
                        if g_c[idx] <= 0.50 {
                            continue;
                        }
                        let cx0 = c_bounds.0 + (ix as f32) * WF_COARSE_STEP;
                        if ix + 1 < WF_RES && g_c[idx + 1] > 0.50 {
                            let touches_goal = s_goal_c[idx] > 0.05 || s_goal_c[idx + 1] > 0.05;
                            pass_e[idx] = edge_open(cx0, cy0, cx0 + WF_COARSE_STEP, cy0, 0.0, 1.0, touches_goal);
                        }
                        if iy + 1 < WF_RES && g_c[idx + WF_RES] > 0.50 {
                            let touches_goal = s_goal_c[idx] > 0.05 || s_goal_c[idx + WF_RES] > 0.05;
                            pass_n[idx] = edge_open(cx0, cy0, cx0, cy0 + WF_COARSE_STEP, 1.0, 0.0, touches_goal);
                        }
                    }
                }
                if max_qc > 0.08 {
                    let v_goal_c =
                        propagate_wavefront_edges(&g_c, &pass_e, &pass_n, &s_goal_c, WF_RES, WF_COARSE_ITERS);
                    let (gt, _gb, gs) = extract_wavefront_steering_edges(
                        &v_goal_c,
                        &g_c,
                        &pass_e,
                        &pass_n,
                        WF_RES,
                        ang,
                        &self.last_vis_snapshot,
                    );
                    let combined_str = (gs * 1.45).max(0.55 * max_qc).clamp(0.0, 1.0);
                    (gt, combined_str)
                } else if let Some((gt, cs, _)) = fine_res {
                    (gt, cs)
                } else {
                    (0.0, 0.0)
                }
            } else if let Some((gt, cs, _)) = fine_res {
                (gt, cs)
            } else {
                (0.0, 0.0)
            }
        };

        (exp_turn, exp_behind, exp_str, goal_turn, goal_str)
    }

    /// Decode live 4-channel 2-D Hippocampal HexSSP cognitive map directly from spikes for visualization.
    pub fn query_map_snapshot(&mut self, backend: &B, grid_res: usize) -> Result<HippocampalMapSnapshot> {
        let res = grid_res.clamp(8, 128);
        backend.download_vec(&self.walls_mem, &mut self.host_walls)?;
        backend.download_vec(&self.items_mem, &mut self.host_items)?;
        backend.download_vec(&self.enemies_mem, &mut self.host_enemies)?;
        backend.download_vec(&self.visited_mem, &mut self.host_visited)?;

        let bounds = self.explored_bounds.unwrap_or(self.map_bounds);
        let walls_u = self.ssp_fine.unbind(&self.host_walls, &self.tag_wall_h);
        // Combine keycards, medkits, locked doors & exits in the items visualization channel!
        let mut items_u = self.ssp_fine.unbind(&self.host_items, &self.tag_medkit_h);
        let locked_u = self.ssp_fine.unbind(&self.host_items, &self.tag_locked_door_h);
        let key_u = self.ssp_fine.unbind(&self.host_items, &self.tag_keycard_h);
        let exit_u = self.ssp_fine.unbind(&self.host_items, &self.tag_exit_h);
        for i in 0..self.ssp_dim {
            items_u[i] += locked_u[i] + key_u[i] + exit_u[i];
        }
        let enemies_u = self.ssp_fine.unbind(&self.host_enemies, &self.tag_enemy_h);
        let visited_u = self.ssp_fine.unbind(&self.host_visited, &self.tag_vis_fine_h);

        let walls = self.ssp_fine.decode_heatmap(&walls_u, bounds, res);
        let items = self.ssp_fine.decode_heatmap(&items_u, bounds, res);
        let enemies = self.ssp_fine.decode_heatmap(&enemies_u, bounds, res);
        let visited = self.ssp_fine.decode_heatmap(&visited_u, bounds, res);

        Ok(HippocampalMapSnapshot {
            grid_res: res,
            bounds,
            agent_x: self.last_x,
            agent_y: self.last_y,
            agent_angle_rad: self.last_angle_rad,
            walls,
            items,
            enemies,
            visited,
        })
    }

    pub fn dump_state(
        &self,
        backend: &B,
    ) -> Result<(Vec<SlabMutableState>, SlabMutableState, SlabMutableState)> {
        let mut ssp_states = Vec::with_capacity(self.ssp_slabs.len());
        for s in &self.ssp_slabs {
            ssp_states.push(backend.dump_slab_state(s)?);
        }
        let hd_state = backend.dump_slab_state(&self.hd_slab)?;
        let place_state = backend.dump_slab_state(&self.place_slab)?;
        Ok((ssp_states, hd_state, place_state))
    }

    pub fn load_state(
        &mut self,
        backend: &B,
        ssp_states: &[SlabMutableState],
        hd_state: &SlabMutableState,
        place_state: &SlabMutableState,
    ) -> Result<()> {
        for (slab, st) in self.ssp_slabs.iter_mut().zip(ssp_states.iter()) {
            backend.load_slab_state(slab, st)?;
        }
        backend.load_slab_state(&mut self.hd_slab, hd_state)?;
        backend.load_slab_state(&mut self.place_slab, place_state)?;
        Ok(())
    }

    pub fn dump_synapse_memories(&self, backend: &B) -> Result<Vec<(String, Vec<f32>)>> {
        let mut out = Vec::with_capacity(9);
        for (name, buf) in [
            ("hipp.mem.pos", &self.pos_filt),
            ("hipp.mem.hd", &self.hd_filt),
            ("hipp.mem.walls", &self.walls_mem),
            ("hipp.mem.items", &self.items_mem),
            ("hipp.mem.enemies", &self.enemies_mem),
            ("hipp.mem.visited", &self.visited_mem),
            ("hipp.mem.query", &self.query_filt),
            ("hipp.mem.place", &self.place_filt),
        ] {
            let mut v = vec![0.0_f32; backend.vec_len(buf)];
            backend.download_vec(buf, &mut v)?;
            out.push((name.to_string(), v));
        }
        out.push((
            "hipp.meta".to_string(),
            vec![
                if self.has_locked_door_written { 1.0 } else { 0.0 },
                self.wavefront_frame_counter as f32,
            ],
        ));
        Ok(out)
    }

    pub fn load_synapse_memories(
        &mut self,
        backend: &B,
        mems: &std::collections::HashMap<String, Vec<f32>>,
    ) -> Result<()> {
        if let Some(v) = mems.get("hipp.mem.pos") {
            backend.upload_vec(&mut self.pos_filt, v)?;
            if v.len() == self.host_pos.len() {
                self.host_pos.copy_from_slice(v);
            }
        }
        if let Some(v) = mems.get("hipp.mem.hd") {
            backend.upload_vec(&mut self.hd_filt, v)?;
        }
        if let Some(v) = mems.get("hipp.mem.walls") {
            backend.upload_vec(&mut self.walls_mem, v)?;
            if v.len() == self.host_walls.len() {
                self.host_walls.copy_from_slice(v);
                self.cached_wall_u = self.ssp_fine.unbind(&self.host_walls, &self.tag_wall_h);
            }
        }
        if let Some(v) = mems.get("hipp.mem.items") {
            backend.upload_vec(&mut self.items_mem, v)?;
            if v.len() == self.host_items.len() {
                self.host_items.copy_from_slice(v);
            }
        }
        if let Some(v) = mems.get("hipp.mem.enemies") {
            backend.upload_vec(&mut self.enemies_mem, v)?;
            if v.len() == self.host_enemies.len() {
                self.host_enemies.copy_from_slice(v);
            }
        }
        if let Some(v) = mems.get("hipp.mem.visited") {
            backend.upload_vec(&mut self.visited_mem, v)?;
            if v.len() == self.host_visited.len() {
                self.host_visited.copy_from_slice(v);
                self.cached_vis_f_u = self.ssp_fine.unbind(&self.host_visited, &self.tag_vis_fine_h);
                self.cached_vis_c_u = self.ssp_coarse.unbind(&self.host_visited, &self.tag_vis_coarse_h);
            }
        }
        if let Some(v) = mems.get("hipp.mem.query") {
            backend.upload_vec(&mut self.query_filt, v)?;
            if v.len() == self.host_query.len() {
                self.host_query.copy_from_slice(v);
            }
        }
        if let Some(v) = mems.get("hipp.mem.place") {
            backend.upload_vec(&mut self.place_filt, v)?;
        }
        if let Some(v) = mems.get("hipp.meta") {
            if v.len() >= 2 {
                self.has_locked_door_written = v[0] > 0.5;
                self.wavefront_frame_counter = v[1].max(0.0) as u32;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nef_cpu::CpuBackend;

    #[test]
    fn spiking_vco_ssp_slam_tracks_trajectory_without_gps() {
        let backend = CpuBackend::new();
        let cfg = ScaleConfig::tiny();
        let mut vocab = Vocabulary::new(cfg.ssp_dim, cfg.seed + 900);
        let mut hipp = Hippocampus::new(&backend, &cfg, &mut vocab).unwrap();
        let vis = VisualFeatures::default();
        let dt_frame = 24.0 * cfg.dt;

        // Walk 240u forward (+X), turn +90° left over 15 frames, walk 240u (+Y): ZERO GPS!
        let mut true_x = 0.0_f32;
        let mut true_y = 0.0_f32;
        let mut true_ang_deg = 0.0_f32;

        for step in 0..55 {
            let (fv, tv) = if step < 20 {
                (12.0_f32, 0.0_f32)
            } else if step < 35 {
                (0.0_f32, 6.0_f32)
            } else {
                (12.0_f32, 0.0_f32)
            };
            let mid = (true_ang_deg + 0.5 * tv).to_radians();
            true_x += fv * mid.cos();
            true_y += fv * mid.sin();
            true_ang_deg += tv;

            hipp.update_frame_inputs(
                &backend,
                fv,
                0.0,
                tv,
                dt_frame,
                &vis,
                0.0,
                0.0,
                HippQueryMode::Explore,
                false,
                false,
                false,
            )
            .unwrap();
            for _ in 0..24 {
                hipp.step_tick(&backend, cfg.dt).unwrap();
            }
            let _ = hipp.readout_cues(&backend).unwrap();
        }

        let pos_err = (hipp.last_x - true_x).hypot(hipp.last_y - true_y);
        let ang_err_deg = wrap_pi(hipp.last_angle_rad - true_ang_deg.to_radians()).to_degrees().abs();
        println!(
            "Zero-GPS SSP-SLAM (55f): true=({true_x:.1}, {true_y:.1}, {true_ang_deg:.1}°) vs est=({:.1}, {:.1}, {:.1}°) | err={pos_err:.1}u, ang_err={ang_err_deg:.2}°",
            hipp.last_x,
            hipp.last_y,
            hipp.last_angle_rad.to_degrees()
        );
        assert!(
            pos_err < 25.0 && ang_err_deg < 2.5,
            "Zero-GPS VCO SSP-SLAM drifted too far: pos_err={pos_err:.1}u, ang_err={ang_err_deg:.2}°"
        );
    }

    #[test]
    fn spiking_vco_ssp_slam_long_horizon_600_frames_multi_turn() {
        let backend = CpuBackend::new();
        let cfg = ScaleConfig::tiny();
        let mut vocab = Vocabulary::new(cfg.ssp_dim, cfg.seed + 901);
        let mut hipp = Hippocampus::new(&backend, &cfg, &mut vocab).unwrap();
        let vis = VisualFeatures::default();
        let dt_frame = 24.0 * cfg.dt;

        // 600-frame DOOM-realistic trajectory: straight corridors, +90°, -180°, +270°, -90° turns,
        // and combat strafing (~3,500u walked, >630° total turning, zero GPS!).
        let mut true_x = 0.0_f32;
        let mut true_y = 0.0_f32;
        let mut true_ang_deg = 0.0_f32;

        for step in 0..600 {
            let (fv, sv, tv) = if step < 80 {
                (10.0, 0.0, 0.0) // 800u straight +X
            } else if step < 95 {
                (3.0, 0.0, 6.0) // +90° left while moving
            } else if step < 195 {
                (10.0, 0.0, 0.0) // 1,000u straight +Y
            } else if step < 220 {
                (2.0, 0.0, -7.2) // -180° right U-turn
            } else if step < 300 {
                (9.0, 2.5, 0.0) // 720u + strafe
            } else if step < 336 {
                (2.0, 0.0, 7.5) // +270° spin
            } else if step < 450 {
                (8.0, -2.0, 0.0) // 912u + left strafe
            } else if step < 465 {
                (0.0, 0.0, -6.0) // -90° turn in place
            } else {
                (8.0, 0.0, 0.0) // 1,080u straight
            };
            true_ang_deg += tv;
            let end_rad = true_ang_deg.to_radians();
            true_x += fv * end_rad.cos() + sv * end_rad.sin();
            true_y += fv * end_rad.sin() - sv * end_rad.cos();

            hipp.update_frame_inputs(
                &backend,
                fv,
                sv,
                tv,
                dt_frame,
                &vis,
                0.0,
                0.0,
                HippQueryMode::Explore,
                false,
                false,
                false,
            )
            .unwrap();
            for _ in 0..24 {
                hipp.step_tick(&backend, cfg.dt).unwrap();
            }
            let _ = hipp.readout_cues(&backend).unwrap();
            if step % 100 == 99 {
                let pe = (hipp.last_x - true_x).hypot(hipp.last_y - true_y);
                let ae = wrap_pi(hipp.last_angle_rad - true_ang_deg.to_radians()).to_degrees();
                println!(
                    "600f step={:3} true=({:7.1},{:7.1},{:6.1}°) est=({:7.1},{:7.1},{:6.1}°) | pos_err={:5.1}u ang_err={:+.2}°",
                    step + 1, true_x, true_y, wrap_pi(true_ang_deg.to_radians()).to_degrees(),
                    hipp.last_x, hipp.last_y, hipp.last_angle_rad.to_degrees(), pe, ae
                );
            }
        }

        let pos_err = (hipp.last_x - true_x).hypot(hipp.last_y - true_y);
        let ang_err_deg = wrap_pi(hipp.last_angle_rad - true_ang_deg.to_radians()).to_degrees().abs();
        assert!(
            pos_err < 60.0 && ang_err_deg < 3.5,
            "600-frame zero-GPS SSP-SLAM drifted too far: pos_err={pos_err:.1}u, ang_err={ang_err_deg:.2}°"
        );
    }

    #[test]
    fn ssp_wavefront_routes_around_u_shaped_wall_without_cpu_graph() {
        // Place agent at center (16, 16) facing +X (0 rad), surrounded by a U-shaped wall on
        // front (+X), top (+Y), and bottom (-Y), with the opening behind (-X), and a goal
        // placed directly on the OTHER side of the front wall at (20, 16)!
        let res = WF_RES;
        let c = WF_HALF;
        let mut g = vec![1.0_f32; res * res];
        let mut s_goal = vec![0.0_f32; res * res];

        // Vertical front wall at ix = c + 2, spanning iy = c-2..=c+2
        for iy in (c - 2)..=(c + 2) {
            g[iy * res + (c + 2)] = 0.02;
        }
        // Horizontal top & bottom walls of the U at iy = c+2 and iy = c-2, ix = c-1..=c+2
        for ix in (c - 1)..=(c + 2) {
            g[(c + 2) * res + ix] = 0.02;
            g[(c - 2) * res + ix] = 0.02;
        }
        // Goal right behind the front wall at (c + 4, c)
        s_goal[c * res + (c + 4)] = 1.0;

        let v = propagate_wavefront(&g, &s_goal, res, WF_ITERS);
        let vis = VisualFeatures::default();
        let (turn_hint, behind, strength) = extract_wavefront_steering(&v, &g, res, 0.0, &vis);
        println!("U-wall wavefront escape: turn_hint={turn_hint:.3}, behind={behind:.3}, strength={strength:.3}");
        assert!(
            behind > 0.5 && turn_hint.abs() > 0.6 && strength > 0.2,
            "Wavefront failed to route backward out of U-shaped trap: turn={turn_hint}, behind={behind}, str={strength}"
        );
    }

    #[test]
    fn spiking_ssp_cognitive_map_persists_across_400_frames() {
        let backend = CpuBackend::new();
        let cfg = ScaleConfig::tiny();
        let mut vocab = Vocabulary::new(cfg.ssp_dim, cfg.seed + 900);
        let mut hipp = Hippocampus::new(&backend, &cfg, &mut vocab).unwrap();
        let vis = VisualFeatures::default();
        let dt_frame = 24.0 * cfg.dt;

        // Spend 25 frames at origin (0, 0) so spiking visited_mem encodes origin
        for _ in 0..25 {
            hipp.update_frame_inputs(&backend, 0.0, 0.0, 0.0, dt_frame, &vis, 0.0, 0.0, HippQueryMode::Explore, false, false, false)
                .unwrap();
            for _ in 0..24 {
                hipp.step_tick(&backend, cfg.dt).unwrap();
            }
            let _ = hipp.readout_cues(&backend).unwrap();
        }
        let u0 = hipp.ssp_fine.unbind(&hipp.host_visited, &hipp.tag_vis_fine_h);
        let sim_start = dot(&u0, &hipp.ssp_fine.encode(0.0, 0.0));

        // Walk away 1,200u over 400 full spiking frames (~10 s, 9,600 LIF ticks!) using pure VCO self-motion!
        for _ in 0..400 {
            hipp.update_frame_inputs(&backend, 3.0, 0.0, 0.0, dt_frame, &vis, 0.0, 0.0, HippQueryMode::Explore, false, false, false)
                .unwrap();
            for _ in 0..24 {
                hipp.step_tick(&backend, cfg.dt).unwrap();
            }
            let _ = hipp.readout_cues(&backend).unwrap();
        }
        let u1 = hipp.ssp_fine.unbind(&hipp.host_visited, &hipp.tag_vis_fine_h);
        let sim_after = dot(&u1, &hipp.ssp_fine.encode(0.0, 0.0));
        let sim_unvisited = dot(&u1, &hipp.ssp_fine.encode(-700.0, -700.0));
        let retention = sim_after / sim_start.max(1e-4);
        println!(
            "Spiking HexSSP 400-frame persistence: start={sim_start:.3}, after={sim_after:.3} (retention={:.1}%), unvisited={sim_unvisited:.3}",
            retention * 100.0
        );
        assert!(
            sim_start > 0.25 && retention > 0.65 && sim_after > sim_unvisited + 0.15,
            "Spiking HexSSP map decayed too fast: start={sim_start}, after={sim_after}, retention={retention}, unvisited={sim_unvisited}"
        );
    }

    #[test]
    fn multi_scale_coarse_ssp_wavefront_backtracks_1900u_along_explored_corridor() {
        let backend = CpuBackend::new();
        let cfg = ScaleConfig::tiny();
        let mut vocab = Vocabulary::new(cfg.ssp_dim, cfg.seed + 900);
        let mut hipp = Hippocampus::new(&backend, &cfg, &mut vocab).unwrap();
        let dt_frame = 24.0 * cfg.dt;

        // 1. Encounter a locked door near origin (0, 0) for 6 frames (zero GPS!)
        let mut vis_locked = VisualFeatures::default();
        vis_locked.locked_door[4] = 0.85;
        for step in 0..6 {
            hipp.update_frame_inputs(
                &backend,
                0.0,
                0.0,
                0.0,
                dt_frame,
                &vis_locked,
                0.0,
                0.0,
                HippQueryMode::Explore,
                step == 3,
                false,
                false,
            )
            .unwrap();
            for _ in 0..24 {
                hipp.step_tick(&backend, cfg.dt).unwrap();
            }
            let _ = hipp.readout_cues(&backend).unwrap();
        }
        assert!(hipp.has_locked_door_written, "Locked door should be written into HexSSP memory");

        // 2. Walk 1,920u east (+X) via pure VCO self-motion (beyond the ±1,280u fine wavefront!)
        let vis_open = VisualFeatures::default();
        for _ in 0..160 {
            hipp.update_frame_inputs(
                &backend,
                12.0,
                0.0,
                0.0,
                dt_frame,
                &vis_open,
                0.0,
                0.0,
                HippQueryMode::Explore,
                false,
                false,
                false,
            )
            .unwrap();
            for _ in 0..24 {
                hipp.step_tick(&backend, cfg.dt).unwrap();
            }
            let _ = hipp.readout_cues(&backend).unwrap();
        }

        // 3. Switch PFC query to `LockedDoor` (as after keycard pickup) — coarse ±3,200u wavefront
        //    must decode the 1,920u-distant locked door and command a U-turn (`|goal_turn_hint| > 0.7`)!
        let mut last_cues = HippocampusCues::default();
        for _ in 0..5 {
            hipp.update_frame_inputs(
                &backend,
                0.0,
                0.0,
                0.0,
                dt_frame,
                &vis_open,
                0.0,
                0.0,
                HippQueryMode::LockedDoor,
                false,
                false,
                false,
            )
            .unwrap();
            for _ in 0..24 {
                hipp.step_tick(&backend, cfg.dt).unwrap();
            }
            last_cues = hipp.readout_cues(&backend).unwrap();
        }
        let qc_vec = hipp.ssp_coarse.unbind(&hipp.host_items, &hipp.tag_locked_door_c_h);
        let qf_vec = hipp.ssp_fine.unbind(&hipp.host_items, &hipp.tag_locked_door_h);
        let sim_c_origin = dot(&qc_vec, &hipp.ssp_coarse.encode(64.0, 0.0));
        let sim_f_origin = dot(&qf_vec, &hipp.ssp_fine.encode(64.0, 0.0));
        let sim_f_here = dot(&qf_vec, &hipp.ssp_fine.encode(hipp.last_x, hipp.last_y));
        let sim_vc_mid = dot(&hipp.cached_vis_c_u, &hipp.ssp_coarse.encode(1000.0, 0.0));
        let sim_vc_here = dot(&hipp.cached_vis_c_u, &hipp.ssp_coarse.encode(hipp.last_x, hipp.last_y));
        println!(
            "Coarse 1,920u HexSSP backtrack: pos=({:.0},{:.0}), known={:.1}, goal_str={:.3}, goal_turn={:.3} | sim_c0={:.3} sim_f0={:.3} sim_fh={:.3} vc_mid={:.3} vc_here={:.3}",
            hipp.last_x, hipp.last_y, last_cues.locked_door_known, last_cues.goal_memory_strength, last_cues.goal_turn_hint,
            sim_c_origin, sim_f_origin, sim_f_here, sim_vc_mid, sim_vc_here
        );
        assert!(
            hipp.last_x > 1650.0
                && last_cues.locked_door_known > 0.5
                && last_cues.goal_memory_strength > 0.22
                && last_cues.goal_turn_hint.abs() > 0.70,
            "Coarse ±3,200u HexSSP wavefront failed 1,920u backtrack: x={}, known={}, str={}, turn={}",
            hipp.last_x,
            last_cues.locked_door_known,
            last_cues.goal_memory_strength,
            last_cues.goal_turn_hint
        );
    }

    #[test]
    fn multi_scale_coarse_ssp_wavefront_exits_dead_end_room_without_wall_tunneling() {
        // Generic U-shaped dead-end room topology (zero map hardcoding!):
        // Locked door at (0, 0) -> walk east to (600, 0) -> north to (600, 480) -> east to (1560, 480)
        // -> south to (1560, 0) -> west into a dead-end room at (1140, 0) facing WEST toward (0, 0)
        // across solid unwalked rock! Coarse wavefront must route EAST (U-turn around the walked wing)
        // instead of tunneling straight west through the solid wall!
        let backend = CpuBackend::new();
        let cfg = ScaleConfig::tiny();
        let mut vocab = Vocabulary::new(cfg.ssp_dim, cfg.seed + 3);
        let mut hipp = Hippocampus::new(&backend, &cfg, &mut vocab).unwrap();
        let dt_frame = 24.0 * cfg.dt;

        let step_move = |h: &mut Hippocampus<CpuBackend>,
                             fwd: f32,
                             turn_deg: f32,
                             vis: &VisualFeatures,
                             qmode: HippQueryMode,
                             lk_ev: bool| {
            h.update_frame_inputs(&backend, fwd, 0.0, turn_deg, dt_frame, vis, 0.0, 0.0, qmode, lk_ev, false, false)
                .unwrap();
            for _ in 0..24 {
                h.step_tick(&backend, cfg.dt).unwrap();
            }
            h.readout_cues(&backend).unwrap()
        };

        // 1. Observe locked door at origin
        let mut vis_ld = VisualFeatures::default();
        vis_ld.locked_door[4] = 0.72;
        for step in 0..8 {
            step_move(&mut hipp, 0.0, 0.0, &vis_ld, HippQueryMode::Explore, step == 3);
        }
        let vis_open = VisualFeatures::default();

        // 2. Walk U-shaped corridor: E 600u -> N 480u -> E 960u -> S 480u -> W 420u (dead-end room!)
        for _ in 0..50 {
            step_move(&mut hipp, 12.0, 0.0, &vis_open, HippQueryMode::Explore, false);
        }
        for _ in 0..9 {
            step_move(&mut hipp, 0.0, 10.0, &vis_open, HippQueryMode::Explore, false);
        }
        for _ in 0..40 {
            step_move(&mut hipp, 12.0, 0.0, &vis_open, HippQueryMode::Explore, false);
        }
        for _ in 0..9 {
            step_move(&mut hipp, 0.0, -10.0, &vis_open, HippQueryMode::Explore, false);
        }
        for _ in 0..80 {
            step_move(&mut hipp, 12.0, 0.0, &vis_open, HippQueryMode::Explore, false);
        }
        for _ in 0..9 {
            step_move(&mut hipp, 0.0, -10.0, &vis_open, HippQueryMode::Explore, false);
        }
        for _ in 0..40 {
            step_move(&mut hipp, 12.0, 0.0, &vis_open, HippQueryMode::Explore, false);
        }
        for _ in 0..9 {
            step_move(&mut hipp, 0.0, -10.0, &vis_open, HippQueryMode::Explore, false);
        }
        for _ in 0..35 {
            step_move(&mut hipp, 12.0, 0.0, &vis_open, HippQueryMode::Explore, false);
        }

        // 3. Now facing WEST into the dead-end wall: query LockedDoor -> must U-turn EAST (`|turn| > 0.65`)!
        let mut last_cues = HippocampusCues::default();
        for _ in 0..5 {
            last_cues = step_move(&mut hipp, 0.0, 0.0, &vis_open, HippQueryMode::LockedDoor, false);
        }
        let qf = hipp.ssp_fine.unbind(&hipp.host_items, &hipp.tag_locked_door_h);
        let qc = hipp.ssp_coarse.unbind(&hipp.host_items, &hipp.tag_locked_door_c_h);
        println!(
            "Dead-end U-turn HexSSP backtrack: pos=({:.0},{:.0}) ang={:.0}deg, known={:.1}, goal_str={:.3}, goal_turn={:.3} | qf(0,0)={:.3} qf(here)={:.3} qc(0,0)={:.3} qc(here)={:.3} vc(900,48)={:.3} vf(900,48)={:.3} vc(1360,48)={:.3}",
            hipp.last_x,
            hipp.last_y,
            hipp.last_angle_rad.to_degrees(),
            last_cues.locked_door_known,
            last_cues.goal_memory_strength,
            last_cues.goal_turn_hint,
            dot(&qf, &hipp.ssp_fine.encode(64.0, 0.0)),
            dot(&qf, &hipp.ssp_fine.encode(hipp.last_x, hipp.last_y)),
            dot(&qc, &hipp.ssp_coarse.encode(64.0, 0.0)),
            dot(&qc, &hipp.ssp_coarse.encode(hipp.last_x, hipp.last_y)),
            dot(&hipp.cached_vis_c_u, &hipp.ssp_coarse.encode(900.0, 48.0)),
            dot(&hipp.cached_vis_f_u, &hipp.ssp_fine.encode(900.0, 48.0)),
            dot(&hipp.cached_vis_c_u, &hipp.ssp_coarse.encode(1360.0, 48.0)),
        );
        assert!(
            last_cues.locked_door_known > 0.5
                && last_cues.goal_memory_strength > 0.20
                && last_cues.goal_turn_hint.abs() > 0.65,
            "Coarse HexSSP wavefront tunneled through dead-end wall! pos=({:.0},{:.0}) str={:.3} turn={:.3}",
            hipp.last_x,
            hipp.last_y,
            last_cues.goal_memory_strength,
            last_cues.goal_turn_hint
        );
    }

    #[test]
    fn spiking_hd_ring_long_horizon_precision() {
        let backend = CpuBackend::new();
        let cfg = ScaleConfig::tiny();
        let mut vocab = Vocabulary::new(cfg.ssp_dim, cfg.seed + 902);
        let mut hipp = Hippocampus::new(&backend, &cfg, &mut vocab).unwrap();
        let vis = VisualFeatures::default();
        let dt_frame = 24.0 * cfg.dt;
        // 10 full CW revolutions (-3600 deg), then 10 full CCW revolutions (+3600 deg),
        // then 480 straight frames (0 deg): total 7200 deg turning + 1440 frames, ZERO compass!
        for _ in 0..480 {
            hipp.update_frame_inputs(&backend, 0.0, 0.0, -7.5, dt_frame, &vis, 0.0, 0.0, HippQueryMode::Explore, false, false, false).unwrap();
            for _ in 0..24 {
                hipp.step_tick(&backend, cfg.dt).unwrap();
            }
        }
        let err_cw = wrap_pi(hipp.last_angle_rad).to_degrees();
        let gain_cw = hipp.hd_vor_gain;
        for _ in 0..480 {
            hipp.update_frame_inputs(&backend, 0.0, 0.0, 7.5, dt_frame, &vis, 0.0, 0.0, HippQueryMode::Explore, false, false, false).unwrap();
            for _ in 0..24 {
                hipp.step_tick(&backend, cfg.dt).unwrap();
            }
        }
        let err_ccw = wrap_pi(hipp.last_angle_rad).to_degrees();
        let gain_ccw = hipp.hd_vor_gain;
        for _ in 0..480 {
            hipp.update_frame_inputs(&backend, 0.0, 0.0, 0.0, dt_frame, &vis, 0.0, 0.0, HippQueryMode::Explore, false, false, false).unwrap();
            for _ in 0..24 {
                hipp.step_tick(&backend, cfg.dt).unwrap();
            }
        }
        let err_zero = wrap_pi(hipp.last_angle_rad).to_degrees();
        println!(
            "Spiking HD Ring VOR precision (1440f, ±3600°): err_cw={err_cw:+.2}° (g={gain_cw:.4}), err_ccw={err_ccw:+.2}° (g={gain_ccw:.4}), err_zero={err_zero:+.2}° (b={:+.5})",
            hipp.hd_vor_bias
        );
        assert!(
            err_cw.abs() < 12.0 && err_ccw.abs() < 12.0 && err_zero.abs() < 12.0,
            "Spiking HD ring drifted excessively over ±3600°: cw={err_cw:.2}°, ccw={err_ccw:.2}°, zero={err_zero:.2}°"
        );
    }

    #[test]
    fn multi_scale_coarse_ssp_wavefront_never_tunnels_thin_160u_wall() {
        // Back-to-back rooms separated by ONLY a thin 160u solid partition wall (e.g., dead-end
        // alcove directly behind a central hub room): locked door at (0,0), walk E to (960,0) with
        // wall ahead, S to (960,-480), E to (1680,-480), N to (1680,0), W into dead-end at (1120,0)
        // facing WEST across the 160u partition wall toward (960,0). Coarse goal wavefront MUST U-turn
        // EAST (`|goal_turn| > 0.65`) back around the walked corridor instead of tunneling west!
        let backend = CpuBackend::new();
        let cfg = ScaleConfig::tiny();
        let mut vocab = Vocabulary::new(cfg.ssp_dim, cfg.seed + 903);
        let mut hipp = Hippocampus::new(&backend, &cfg, &mut vocab).unwrap();
        let dt_frame = 24.0 * cfg.dt;

        let step_move = |h: &mut Hippocampus<CpuBackend>,
                             fwd: f32,
                             turn_deg: f32,
                             vis: &VisualFeatures,
                             qmode: HippQueryMode,
                             lk_ev: bool| {
            h.update_frame_inputs(&backend, fwd, 0.0, turn_deg, dt_frame, vis, 0.0, 0.0, qmode, lk_ev, false, false)
                .unwrap();
            for _ in 0..24 {
                h.step_tick(&backend, cfg.dt).unwrap();
            }
            h.readout_cues(&backend).unwrap()
        };

        let mut vis_ld = VisualFeatures::default();
        vis_ld.locked_door[4] = 0.72;
        for step in 0..8 {
            step_move(&mut hipp, 0.0, 0.0, &vis_ld, HippQueryMode::Explore, step == 3);
        }
        let vis_open = VisualFeatures::default();
        let vis_wall = VisualFeatures {
            wall: [0.85; 9],
            ..Default::default()
        };

        // Walk E 960u -> stamp east wall -> turn S -> walk S 480u -> turn E -> walk E 720u
        // -> turn N -> walk N 480u -> turn W -> walk W 560u to (1120, 0) -> stamp west partition wall!
        for _ in 0..80 {
            step_move(&mut hipp, 12.0, 0.0, &vis_open, HippQueryMode::Explore, false);
        }
        for _ in 0..4 {
            step_move(&mut hipp, 0.0, 0.0, &vis_wall, HippQueryMode::Explore, false);
        }
        for _ in 0..9 {
            step_move(&mut hipp, 0.0, -10.0, &vis_open, HippQueryMode::Explore, false);
        }
        for _ in 0..40 {
            step_move(&mut hipp, 12.0, 0.0, &vis_open, HippQueryMode::Explore, false);
        }
        for _ in 0..9 {
            step_move(&mut hipp, 0.0, 10.0, &vis_open, HippQueryMode::Explore, false);
        }
        for _ in 0..60 {
            step_move(&mut hipp, 12.0, 0.0, &vis_open, HippQueryMode::Explore, false);
        }
        for _ in 0..9 {
            step_move(&mut hipp, 0.0, 10.0, &vis_open, HippQueryMode::Explore, false);
        }
        for _ in 0..40 {
            step_move(&mut hipp, 12.0, 0.0, &vis_open, HippQueryMode::Explore, false);
        }
        for _ in 0..9 {
            step_move(&mut hipp, 0.0, 10.0, &vis_open, HippQueryMode::Explore, false);
        }
        for _ in 0..47 {
            step_move(&mut hipp, 12.0, 0.0, &vis_open, HippQueryMode::Explore, false);
        }
        for _ in 0..4 {
            step_move(&mut hipp, 0.0, 0.0, &vis_wall, HippQueryMode::Explore, false);
        }

        // Now at ~(1120, 0) facing WEST across thin 160u wall toward (960, 0): query LockedDoor!
        let mut last_cues = HippocampusCues::default();
        for _ in 0..5 {
            last_cues = step_move(&mut hipp, 0.0, 0.0, &vis_open, HippQueryMode::LockedDoor, false);
        }
        println!(
            "Thin-160u-wall HexSSP backtrack: pos=({:.0},{:.0}) ang={:.0}deg, known={:.1}, goal_str={:.3}, goal_turn={:.3}",
            hipp.last_x,
            hipp.last_y,
            hipp.last_angle_rad.to_degrees(),
            last_cues.locked_door_known,
            last_cues.goal_memory_strength,
            last_cues.goal_turn_hint,
        );
        assert!(
            last_cues.locked_door_known > 0.5
                && last_cues.goal_memory_strength > 0.20
                && last_cues.goal_turn_hint.abs() > 0.65,
            "Coarse HexSSP wavefront tunneled through thin 160u partition wall! pos=({:.0},{:.0}) str={:.3} turn={:.3}",
            hipp.last_x,
            hipp.last_y,
            last_cues.goal_memory_strength,
            last_cues.goal_turn_hint
        );
    }
}
