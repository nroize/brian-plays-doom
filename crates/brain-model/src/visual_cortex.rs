//! Dual-stream Spiking Visual Cortex (Ventral: enemies/projectiles/medkits/weapons/keycards/doors/locked/switches/exits;
//! Dorsal: walls/depth/motion) with Retinal Weber-Fechner Dark Adaptation & SPA Visual Semantic Pointer projection.
//!
//! Primary format `DSWGT006` (CNRG Pure SPAUN v2 Zero-Backprop Multi-Map Occipital Cortex):
//!   - Biological Retinal Weber-Fechner luminance adaptation (reveals E1M2 dark mazes cleanly!)
//!   - Analytical biological LGN/V1 Gabor + color/keycard/fireball/motion-opponent simple cells (`V1`/`D1`)
//!   - Layer-wise unsupervised ZCA + Competitive Hebbian (Voja) + Local Predictive Coding / CD-1 RBM (`V2`/`MT` -> `IT`/`Parietal`)
//!   - Exact closed-form NEF `LstsqL2` linear decoder over a 3-band x 9-column foveated complex-cell pyramid
//!     (`108 * C3 -> 90`, clamped linear `[0, 1]`, zero backprop!) + shared `D`-dim SPA Visual Semantic Pointer (`IT_VSP`).
//!
//! Backwards-compatible with `DSWGT005`..`DSWGT001`. Live gameplay is 100% pure RGB!

use crate::config::ScaleConfig;
use nef_core::{ComputeBackend, ConvLayerSpec, ConvMutableState, DeterministicRng, NefError, Result};
use std::path::Path;

pub const VISION_WEIGHTS_MAGIC_V1: &[u8; 8] = b"DSWGT001";
pub const VISION_WEIGHTS_MAGIC_V2: &[u8; 8] = b"DSWGT002";
pub const VISION_WEIGHTS_MAGIC_V3: &[u8; 8] = b"DSWGT003";
pub const VISION_WEIGHTS_MAGIC_V4: &[u8; 8] = b"DSWGT004";
pub const VISION_WEIGHTS_MAGIC_V5: &[u8; 8] = b"DSWGT005";
pub const VISION_WEIGHTS_MAGIC_V6: &[u8; 8] = b"DSWGT006";

/// 9 foveated horizontal columns spanning [-45°, +45°] with tight ±4° crosshair fovea at index 4:
/// `[0.00, 0.14, 0.27, 0.38, 0.455, 0.545, 0.62, 0.73, 0.86, 1.00]`.
pub const NUM_FOVEA_ZONES: usize = 9;
pub const FOVEA_CENTER: usize = 4;
pub const NUM_SEMANTIC_CLASSES: usize = 10;
/// 90 learned foveated semantic channels (`10 concepts x 9 foveated columns`).
pub const NUM_VISUAL_SEMANTIC_CHANNELS: usize = NUM_SEMANTIC_CLASSES * NUM_FOVEA_ZONES;

pub const FOVEA_EDGES_9: [f32; NUM_FOVEA_ZONES + 1] = [
    0.00, 0.14, 0.27, 0.38, 0.455, 0.545, 0.62, 0.73, 0.86, 1.00,
];
pub const FOVEA_COL_ANGLES_DEG_9: [f32; NUM_FOVEA_ZONES] = [
    38.0, 26.5, 16.0, 7.5, 0.0, -7.5, -16.0, -26.5, -38.0,
];

/// Compact 9-column x 10-class foveated semantic visual percepts decoded from spiking IT & Parietal.
#[derive(Clone, Copy, Debug, Default)]
pub struct VisualFeatures {
    pub enemy: [f32; NUM_FOVEA_ZONES],
    pub projectile: [f32; NUM_FOVEA_ZONES],
    pub medkit: [f32; NUM_FOVEA_ZONES],
    pub ammo_weapon: [f32; NUM_FOVEA_ZONES],
    pub keycard: [f32; NUM_FOVEA_ZONES],
    pub door: [f32; NUM_FOVEA_ZONES],
    pub locked_door: [f32; NUM_FOVEA_ZONES],
    pub switch: [f32; NUM_FOVEA_ZONES],
    pub exit_goal: [f32; NUM_FOVEA_ZONES],
    pub wall: [f32; NUM_FOVEA_ZONES],
    pub motion_left: f32,
    pub motion_right: f32,
    pub brightness: f32,
}

/// Superior Colliculus Winner-Take-All (WTA) saccadic target selection over 9 foveated columns
/// with Rostral Fixation Inhibition (`+` = turn left, `-` = turn right).
#[inline]
fn foveated_wta_aim_err(v: &[f32; NUM_FOVEA_ZONES]) -> f32 {
    const COL_POS: [f32; NUM_FOVEA_ZONES] = [0.95, 0.72, 0.48, 0.24, 0.0, -0.24, -0.48, -0.72, -0.95];
    let max_v = v.iter().copied().fold(0.0_f32, f32::max);
    if max_v < 0.10 {
        return 0.0;
    }
    // Rostral Superior Colliculus fixation lock: fine-center target once inside ±4° fovea (`v[4]`)
    // AND genuinely dominant (`>= 72%` of max) so we never ignore a stronger adjacent target!
    if v[FOVEA_CENTER] >= 0.20 && v[FOVEA_CENTER] >= 0.72 * max_v {
        let fine = (v[3] + 0.5 * v[2]) - (v[5] + 0.5 * v[6]);
        if fine.abs() < 0.05 {
            return 0.0;
        }
        return (0.34 * fine).clamp(-0.24, 0.24);
    }
    // Fovea empty: WTA selection across peripheral columns (proximity preference toward center)
    let mut best_z = FOVEA_CENTER;
    let mut best_score = -1.0_f32;
    for (z, &val) in v.iter().enumerate() {
        let dist = (z as i32 - FOVEA_CENTER as i32).abs();
        let near_bonus = match dist {
            0 => 0.14,
            1 => 0.11,
            2 => 0.07,
            3 => 0.03,
            _ => 0.0,
        };
        let score = if val > 0.10 { val + near_bonus } else { 0.0 };
        if score > best_score {
            best_score = score;
            best_z = z;
        }
    }
    let gain = (max_v / 0.34).clamp(0.60, 1.0);
    (COL_POS[best_z] * gain).clamp(-1.0, 1.0)
}

#[inline]
fn slice_max(a: &[f32]) -> f32 {
    a.iter().copied().fold(0.0_f32, f32::max)
}

#[inline]
fn slice_mean(a: &[f32]) -> f32 {
    if a.is_empty() {
        0.0
    } else {
        a.iter().sum::<f32>() / (a.len() as f32)
    }
}

impl VisualFeatures {
    #[inline]
    pub fn enemy_left(&self) -> f32 {
        slice_max(&self.enemy[0..4])
    }
    #[inline]
    pub fn enemy_fovea(&self) -> f32 {
        self.enemy[FOVEA_CENTER]
    }
    #[inline]
    pub fn enemy_inner(&self) -> f32 {
        self.enemy[3].max(self.enemy[4]).max(self.enemy[5])
    }
    #[inline]
    pub fn enemy_right(&self) -> f32 {
        slice_max(&self.enemy[5..9])
    }
    #[inline]
    pub fn enemy_any(&self) -> f32 {
        slice_max(&self.enemy)
    }
    #[inline]
    pub fn enemy_aim_err(&self) -> f32 {
        // Superior Colliculus combat target commitment: once an enemy is inside the ±4° center
        // fovea (`enemy[4] >= 0.22 && >= 0.48 * max`), stay locked and finish that target instead
        // of whipsawing back and forth between multiple peripheral attackers!
        let max_v = self.enemy.iter().copied().fold(0.0_f32, f32::max);
        if max_v >= 0.10 && self.enemy[FOVEA_CENTER] >= 0.22 && self.enemy[FOVEA_CENTER] >= 0.48 * max_v {
            let fine = (self.enemy[3] + 0.5 * self.enemy[2]) - (self.enemy[5] + 0.5 * self.enemy[6]);
            if fine.abs() < 0.05 {
                return 0.0;
            }
            return (0.34 * fine).clamp(-0.22, 0.22);
        }
        foveated_wta_aim_err(&self.enemy)
    }

    #[inline]
    pub fn projectile_any(&self) -> f32 {
        slice_max(&self.projectile)
    }
    #[inline]
    pub fn projectile_center(&self) -> f32 {
        self.projectile[3].max(self.projectile[4]).max(self.projectile[5])
    }
    #[inline]
    pub fn projectile_aim_err(&self) -> f32 {
        foveated_wta_aim_err(&self.projectile)
    }

    #[inline]
    pub fn medkit_any(&self) -> f32 {
        slice_max(&self.medkit)
    }
    #[inline]
    pub fn medkit_aim_err(&self) -> f32 {
        foveated_wta_aim_err(&self.medkit)
    }

    #[inline]
    pub fn ammo_weapon_any(&self) -> f32 {
        slice_max(&self.ammo_weapon)
    }
    #[inline]
    pub fn ammo_weapon_aim_err(&self) -> f32 {
        foveated_wta_aim_err(&self.ammo_weapon)
    }

    #[inline]
    pub fn keycard_any(&self) -> f32 {
        slice_max(&self.keycard)
    }
    #[inline]
    pub fn keycard_fovea(&self) -> f32 {
        self.keycard[3].max(self.keycard[4]).max(self.keycard[5])
    }
    #[inline]
    pub fn keycard_aim_err(&self) -> f32 {
        foveated_wta_aim_err(&self.keycard)
    }

    #[inline]
    pub fn door_any(&self) -> f32 {
        slice_max(&self.door)
    }
    #[inline]
    pub fn door_fovea(&self) -> f32 {
        self.door[3].max(self.door[4]).max(self.door[5])
    }
    #[inline]
    pub fn door_aim_err(&self) -> f32 {
        foveated_wta_aim_err(&self.door)
    }

    #[inline]
    pub fn locked_door_any(&self) -> f32 {
        slice_max(&self.locked_door)
    }
    #[inline]
    pub fn locked_door_fovea(&self) -> f32 {
        self.locked_door[3].max(self.locked_door[4]).max(self.locked_door[5])
    }
    #[inline]
    pub fn locked_door_aim_err(&self) -> f32 {
        // Keyed DOOM doors (e.g. 128u wide BIGDOOR + flanking red/blue/yellow skullposts) place
        // symmetric key-frame markers on BOTH left (`0..4`) and right (`5..9`) jambs up close.
        // Use bilateral Superior Colliculus population-vector centering whenever both sides see
        // key markers so the agent locks dead-center onto the door panel instead of WTA-snapping
        // obliquely into a single outer doorjamb corner!
        const COL_POS: [f32; NUM_FOVEA_ZONES] = [0.95, 0.72, 0.48, 0.24, 0.0, -0.24, -0.48, -0.72, -0.95];
        let left_max = slice_max(&self.locked_door[0..4]);
        let right_max = slice_max(&self.locked_door[5..9]);
        if left_max > 0.16 && right_max > 0.16 {
            let mut w_sum = 0.0_f32;
            let mut x_sum = 0.0_f32;
            for (z, &v) in self.locked_door.iter().enumerate() {
                let w = (v - 0.12).max(0.0);
                w_sum += w;
                x_sum += w * COL_POS[z];
            }
            if w_sum > 1e-4 {
                return (x_sum / w_sum).clamp(-1.0, 1.0);
            }
        }
        foveated_wta_aim_err(&self.locked_door)
    }

    #[inline]
    pub fn switch_any(&self) -> f32 {
        slice_max(&self.switch)
    }
    #[inline]
    pub fn switch_fovea(&self) -> f32 {
        self.switch[3].max(self.switch[4]).max(self.switch[5])
    }
    #[inline]
    pub fn switch_aim_err(&self) -> f32 {
        foveated_wta_aim_err(&self.switch)
    }

    /// Combined pressable door/switch saliency (excluding locked doors unless unlocked).
    #[inline]
    pub fn interact_door_any(&self, has_key: bool) -> f32 {
        // Gate peripheral switches slightly higher (`> 0.37`) so decorative side wall panels don't
        // trigger USE, while foveal/real E1M2/E1M3 switches & lifts (`sw_fovea > 0.30` or `> 0.37`) engage reliably!
        let sw = if self.switch_fovea() > 0.30 || self.switch_any() > 0.37 {
            0.94 * self.switch_any()
        } else {
            0.0
        };
        let base = self.door_any().max(sw);
        if has_key {
            let lk = if self.locked_door_any() > 0.24 {
                1.08 * self.locked_door_any()
            } else {
                0.0
            };
            base.max(lk).min(1.0)
        } else {
            base
        }
    }

    #[inline]
    pub fn interact_door_aim_err(&self, has_key: bool) -> f32 {
        let sw = if self.switch_fovea() > 0.30 || self.switch_any() > 0.37 {
            0.94 * self.switch_any()
        } else {
            0.0
        };
        let lk = if has_key && self.locked_door_any() > 0.24 {
            1.08 * self.locked_door_any()
        } else {
            0.0
        };
        if lk >= self.door_any().max(sw) && lk > 0.0 {
            self.locked_door_aim_err()
        } else if sw > self.door_any() {
            self.switch_aim_err()
        } else {
            self.door_aim_err()
        }
    }

    #[inline]
    pub fn exit_any(&self) -> f32 {
        slice_max(&self.exit_goal)
    }
    #[inline]
    pub fn exit_fovea(&self) -> f32 {
        self.exit_goal[3].max(self.exit_goal[4]).max(self.exit_goal[5])
    }
    #[inline]
    pub fn exit_aim_err(&self) -> f32 {
        foveated_wta_aim_err(&self.exit_goal)
    }

    #[inline]
    pub fn wall_left(&self) -> f32 {
        slice_mean(&self.wall[0..3])
    }
    #[inline]
    pub fn wall_center(&self) -> f32 {
        // Center ±11° corridor clearance (cols 3, 4, 5)
        0.25 * self.wall[3] + 0.50 * self.wall[4] + 0.25 * self.wall[5]
    }
    #[inline]
    pub fn wall_right(&self) -> f32 {
        slice_mean(&self.wall[6..9])
    }
    /// Flat nose-on wall check across the 5 central columns (blocks muzzle-flash self-triggering).
    #[inline]
    pub fn nose_on_flat_wall(&self) -> bool {
        self.wall[2]
            .min(self.wall[3])
            .min(self.wall[4])
            .min(self.wall[5])
            .min(self.wall[6])
            > 0.72
    }

    /// 9-column Dorsal optical-depth gap steering hint in `[-1, 1]` (`+` left, `-` right).
    #[inline]
    pub fn gap_steer_hint(&self) -> f32 {
        const STEER_POS: [f32; NUM_FOVEA_ZONES] = [0.88, 0.66, 0.44, 0.22, 0.0, -0.22, -0.44, -0.66, -0.88];
        let mut open = [0.0_f32; NUM_FOVEA_ZONES];
        for (dst, &w_i) in open.iter_mut().zip(self.wall.iter()) {
            *dst = (1.0 - w_i).clamp(0.0, 1.0);
        }
        // Smooth 3-column navigable doorway aperture across all 9 columns
        let mut best_z = FOVEA_CENTER;
        let mut best_score = -1.0_f32;
        for z in 0..NUM_FOVEA_ZONES {
            let l = if z > 0 { open[z - 1] } else { open[z] };
            let r = if z + 1 < NUM_FOVEA_ZONES { open[z + 1] } else { open[z] };
            let center_pref = 0.06 * (1.0 - STEER_POS[z].abs());
            let sc = 0.50 * open[z] + 0.25 * l + 0.25 * r + center_pref;
            if sc > best_score {
                best_score = sc;
                best_z = z;
            }
        }
        if best_z == FOVEA_CENTER && open[FOVEA_CENTER] > 0.45 {
            let side_bal = (open[2] + open[3]) - (open[5] + open[6]);
            return (0.35 * side_bal).clamp(-0.35, 0.35);
        }
        let fwd_open = 0.5 * open[FOVEA_CENTER] + 0.25 * open[3] + 0.25 * open[5];
        let gain = ((best_score - fwd_open).max(0.0) * 2.4 + 0.25).clamp(0.25, 1.0);
        (STEER_POS[best_z] * gain).clamp(-0.92, 0.92)
    }

    /// Compact 30-float summary for backwards-compatible telemetry charts (5 coarse zones x 6 core classes).
    pub fn to_compact_30(&self) -> [f32; 30] {
        let mut out = [0.0_f32; 30];
        let pool5 = |a: &[f32; NUM_FOVEA_ZONES]| -> [f32; 5] {
            [
                a[0].max(a[1]),
                a[2].max(a[3]),
                a[4],
                a[5].max(a[6]),
                a[7].max(a[8]),
            ]
        };
        let mut door_comb = [0.0_f32; NUM_FOVEA_ZONES];
        let mut item_comb = [0.0_f32; NUM_FOVEA_ZONES];
        for i in 0..NUM_FOVEA_ZONES {
            door_comb[i] = self.door[i].max(self.locked_door[i]).max(self.switch[i]);
            item_comb[i] = self.ammo_weapon[i].max(self.keycard[i]);
        }
        out[0..5].copy_from_slice(&pool5(&self.enemy));
        out[5..10].copy_from_slice(&pool5(&self.medkit));
        out[10..15].copy_from_slice(&pool5(&item_comb));
        out[15..20].copy_from_slice(&pool5(&door_comb));
        out[20..25].copy_from_slice(&pool5(&self.exit_goal));
        out[25..30].copy_from_slice(&pool5(&self.wall));
        out
    }

    pub fn to_array_90(&self) -> [f32; NUM_VISUAL_SEMANTIC_CHANNELS] {
        let mut out = [0.0_f32; NUM_VISUAL_SEMANTIC_CHANNELS];
        out[0..9].copy_from_slice(&self.enemy);
        out[9..18].copy_from_slice(&self.projectile);
        out[18..27].copy_from_slice(&self.medkit);
        out[27..36].copy_from_slice(&self.ammo_weapon);
        out[36..45].copy_from_slice(&self.keycard);
        out[45..54].copy_from_slice(&self.door);
        out[54..63].copy_from_slice(&self.locked_door);
        out[63..72].copy_from_slice(&self.switch);
        out[72..81].copy_from_slice(&self.exit_goal);
        out[81..90].copy_from_slice(&self.wall);
        out
    }

    pub fn to_full_vec(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(NUM_VISUAL_SEMANTIC_CHANNELS + 3);
        out.extend_from_slice(&self.to_array_90());
        out.push(self.motion_left);
        out.push(self.motion_right);
        out.push(self.brightness);
        out
    }

    pub fn from_full_slice(v: &[f32]) -> Option<Self> {
        if v.len() < NUM_VISUAL_SEMANTIC_CHANNELS + 3 {
            return None;
        }
        let mut f = Self::default();
        f.enemy.copy_from_slice(&v[0..9]);
        f.projectile.copy_from_slice(&v[9..18]);
        f.medkit.copy_from_slice(&v[18..27]);
        f.ammo_weapon.copy_from_slice(&v[27..36]);
        f.keycard.copy_from_slice(&v[36..45]);
        f.door.copy_from_slice(&v[45..54]);
        f.locked_door.copy_from_slice(&v[54..63]);
        f.switch.copy_from_slice(&v[63..72]);
        f.exit_goal.copy_from_slice(&v[72..81]);
        f.wall.copy_from_slice(&v[81..90]);
        f.motion_left = v[90];
        f.motion_right = v[91];
        f.brightness = v[92];
        Some(f)
    }

    /// NMDA-like temporal smoothing of semantic visual readouts across 35 Hz frames
    /// (fast rise for incoming projectiles/enemies, smooth decay for walls/landmarks).
    pub fn blend_nmda(prev: &Self, cur: &Self) -> Self {
        let blend_arr = |a: &[f32; NUM_FOVEA_ZONES], b: &[f32; NUM_FOVEA_ZONES], alpha_up: f32, alpha_dn: f32| {
            let mut out = [0.0_f32; NUM_FOVEA_ZONES];
            for i in 0..NUM_FOVEA_ZONES {
                let alpha = if b[i] >= a[i] { alpha_up } else { alpha_dn };
                out[i] = a[i] + alpha * (b[i] - a[i]);
            }
            out
        };
        Self {
            enemy: blend_arr(&prev.enemy, &cur.enemy, 0.72, 0.48),
            projectile: blend_arr(&prev.projectile, &cur.projectile, 0.90, 0.55),
            medkit: blend_arr(&prev.medkit, &cur.medkit, 0.68, 0.45),
            ammo_weapon: blend_arr(&prev.ammo_weapon, &cur.ammo_weapon, 0.68, 0.45),
            keycard: blend_arr(&prev.keycard, &cur.keycard, 0.80, 0.40),
            door: blend_arr(&prev.door, &cur.door, 0.68, 0.45),
            locked_door: blend_arr(&prev.locked_door, &cur.locked_door, 0.75, 0.40),
            switch: blend_arr(&prev.switch, &cur.switch, 0.72, 0.45),
            exit_goal: blend_arr(&prev.exit_goal, &cur.exit_goal, 0.75, 0.42),
            wall: blend_arr(&prev.wall, &cur.wall, 0.65, 0.55),
            motion_left: 0.45 * prev.motion_left + 0.55 * cur.motion_left,
            motion_right: 0.45 * prev.motion_right + 0.55 * cur.motion_right,
            brightness: 0.50 * prev.brightness + 0.50 * cur.brightness,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReadoutFormat {
    None,
    V5FiveCol30,
    V6NineCol90,
}

#[inline]
fn fovea_col_ranges_9(w: usize) -> [(usize, usize); NUM_FOVEA_ZONES] {
    let mut out = [(0usize, 1usize); NUM_FOVEA_ZONES];
    for z in 0..NUM_FOVEA_ZONES {
        let x0 = ((FOVEA_EDGES_9[z] * (w as f32)).round() as usize).min(w.saturating_sub(1));
        let mut x1 = ((FOVEA_EDGES_9[z + 1] * (w as f32)).round() as usize).min(w);
        if x1 <= x0 {
            x1 = (x0 + 1).min(w);
        }
        out[z] = (x0, x1);
    }
    out
}

#[inline]
fn fovea_col_ranges_5(w: usize) -> [(usize, usize); 5] {
    const EDGES: [f32; 6] = [0.0, 0.24, 0.43, 0.57, 0.76, 1.0];
    let mut out = [(0usize, 1usize); 5];
    for z in 0..5 {
        let x0 = ((EDGES[z] * (w as f32)).round() as usize).min(w.saturating_sub(1));
        let mut x1 = ((EDGES[z + 1] * (w as f32)).round() as usize).min(w);
        if x1 <= x0 {
            x1 = (x0 + 1).min(w);
        }
        out[z] = (x0, x1);
    }
    out
}

#[inline]
fn upsample_5_to_9(v5: &[f32]) -> [f32; NUM_FOVEA_ZONES] {
    [
        v5[0],
        0.5 * (v5[0] + v5[1]),
        v5[1],
        0.5 * (v5[1] + v5[2]),
        v5[2],
        0.5 * (v5[2] + v5[3]),
        v5[3],
        0.5 * (v5[3] + v5[4]),
        v5[4],
    ]
}

pub struct VisualCortex<B: ComputeBackend> {
    pub specs: Vec<ConvLayerSpec>,
    pub layers: Vec<B::ConvHandle>,
    pub img_w: usize,
    pub img_h: usize,

    ventral_in: B::VecBuf,
    v1_out: B::VecBuf,
    v2_out: B::VecBuf,
    it_out: B::VecBuf,

    dorsal_in: B::VecBuf,
    d1_out: B::VecBuf,
    mt_out: B::VecBuf,
    par_out: B::VecBuf,

    prev_rgb: Vec<f32>,
    cur_rgb: Vec<f32>,
    dorsal_host: Vec<f32>,
    it_host: Vec<f32>,
    par_host: Vec<f32>,

    readout_w: Option<Vec<f32>>,
    readout_b: Option<Vec<f32>>,
    readout_fmt: ReadoutFormat,

    last_rgb_features: VisualFeatures,
}

impl<B: ComputeBackend> VisualCortex<B> {
    pub fn new(backend: &B, cfg: &ScaleConfig) -> Result<Self> {
        let specs = cfg.visual_conv_specs();
        let mut layers = Vec::with_capacity(specs.len());
        for (i, spec) in specs.iter().enumerate() {
            let (w, b) = default_bio_conv_weights(spec, i);
            layers.push(backend.create_conv_layer(spec, &w, &b)?);
        }

        let hw = cfg.img_h * cfg.img_w;
        let ventral_in = backend.alloc_vec(3 * hw)?;
        let v1_out = backend.alloc_vec(specs[0].output_vec_len())?;
        let v2_out = backend.alloc_vec(specs[1].output_vec_len())?;
        let it_out = backend.alloc_vec(specs[2].output_vec_len())?;

        let dorsal_in = backend.alloc_vec(6 * hw)?;
        let d1_out = backend.alloc_vec(specs[3].output_vec_len())?;
        let mt_out = backend.alloc_vec(specs[4].output_vec_len())?;
        let par_out = backend.alloc_vec(specs[5].output_vec_len())?;

        Ok(Self {
            it_host: vec![0.0; specs[2].output_vec_len()],
            par_host: vec![0.0; specs[5].output_vec_len()],
            specs,
            layers,
            img_w: cfg.img_w,
            img_h: cfg.img_h,
            ventral_in,
            v1_out,
            v2_out,
            it_out,
            dorsal_in,
            d1_out,
            mt_out,
            par_out,
            prev_rgb: vec![0.0; 3 * hw],
            cur_rgb: vec![0.0; 3 * hw],
            dorsal_host: vec![0.0; 6 * hw],
            readout_w: None,
            readout_b: None,
            readout_fmt: ReadoutFormat::None,
            last_rgb_features: VisualFeatures::default(),
        })
    }

    /// Load zero-backprop SPAUN occipital weights (`.dsweights`, supporting `DSWGT006` and `DSWGT005`).
    pub fn load_weights(&mut self, backend: &B, path: &Path) -> Result<()> {
        let bytes = std::fs::read(path)?;
        if bytes.len() < 12 {
            return Err(NefError::Serialization("vision weights file too short".into()));
        }
        let magic = &bytes[0..8];
        let fmt = if magic == VISION_WEIGHTS_MAGIC_V6 {
            ReadoutFormat::V6NineCol90
        } else if magic == VISION_WEIGHTS_MAGIC_V5 {
            ReadoutFormat::V5FiveCol30
        } else if magic == VISION_WEIGHTS_MAGIC_V1 {
            ReadoutFormat::None
        } else {
            return Err(NefError::Serialization(format!(
                "unsupported vision weights magic: {:?}",
                String::from_utf8_lossy(magic)
            )));
        };

        let mut cursor = 8usize;
        let read_u32 = |buf: &[u8], pos: &mut usize| -> Result<u32> {
            if *pos + 4 > buf.len() {
                return Err(NefError::Serialization("unexpected EOF reading u32".into()));
            }
            let v = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap());
            *pos += 4;
            Ok(v)
        };
        let read_f32s = |buf: &[u8], pos: &mut usize, count: usize| -> Result<Vec<f32>> {
            let nbytes = count * 4;
            if *pos + nbytes > buf.len() {
                return Err(NefError::Serialization("unexpected EOF reading f32 array".into()));
            }
            let mut out = Vec::with_capacity(count);
            for &chunk in buf[*pos..*pos + nbytes].as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(chunk));
            }
            *pos += nbytes;
            Ok(out)
        };

        let n_layers = read_u32(&bytes, &mut cursor)? as usize;
        if n_layers != self.specs.len() {
            return Err(NefError::DimensionMismatch {
                expected: self.specs.len(),
                got: n_layers,
            });
        }
        for i in 0..n_layers {
            let w_len = read_u32(&bytes, &mut cursor)? as usize;
            let w = read_f32s(&bytes, &mut cursor, w_len)?;
            let b_len = read_u32(&bytes, &mut cursor)? as usize;
            let b = read_f32s(&bytes, &mut cursor, b_len)?;
            self.layers[i] = backend.create_conv_layer(&self.specs[i], &w, &b)?;
        }

        if fmt != ReadoutFormat::None && cursor < bytes.len() {
            let c3 = self.specs[2].out_c_base;
            let (expected_out, expected_in) = match fmt {
                ReadoutFormat::V6NineCol90 => (NUM_VISUAL_SEMANTIC_CHANNELS, 108 * c3),
                ReadoutFormat::V5FiveCol30 => (30, 60 * c3),
                ReadoutFormat::None => (0, 0),
            };
            let rw_len = read_u32(&bytes, &mut cursor)? as usize;
            let rw = read_f32s(&bytes, &mut cursor, rw_len)?;
            let rb_len = read_u32(&bytes, &mut cursor)? as usize;
            let rb = read_f32s(&bytes, &mut cursor, rb_len)?;
            if rw_len != expected_out * expected_in || rb_len != expected_out {
                return Err(NefError::DimensionMismatch {
                    expected: expected_out * expected_in,
                    got: rw_len,
                });
            }
            self.readout_w = Some(rw);
            self.readout_b = Some(rb);
            self.readout_fmt = fmt;
        } else {
            self.readout_w = None;
            self.readout_b = None;
            self.readout_fmt = ReadoutFormat::None;
        }
        Ok(())
    }

    /// Ingest a pure DOOM RGB frame (`rgb_h * rgb_w * 3`), mask bottom 16% status-bar HUD,
    /// apply biological Retinal Weber-Fechner dark-adaptation gain control (revealing dark
    /// mazes cleanly without distorting bright rooms!), and upload to Ventral & Dorsal V1.
    pub fn ingest_frame(
        &mut self,
        backend: &B,
        rgb: &[u8],
        src_w: usize,
        src_h: usize,
    ) -> Result<()> {
        if rgb.len() != src_w * src_h * 3 {
            return Err(NefError::DimensionMismatch {
                expected: src_w * src_h * 3,
                got: rgb.len(),
            });
        }
        let hw = self.img_h * self.img_w;
        let hud_y = (self.img_h * 84) / 100;

        // Pass 1: estimate ambient non-HUD scene luminance for Weber-Fechner retinal adaptation
        let mut luma_sum = 0.0_f32;
        let mut luma_cnt = 0u32;
        for y in (0..hud_y).step_by(2) {
            let sy = (y * src_h) / self.img_h;
            for x in (0..self.img_w).step_by(2) {
                let sx = (x * src_w) / self.img_w;
                let off = (sy * src_w + sx) * 3;
                let l = (0.299 * rgb[off] as f32
                    + 0.587 * rgb[off + 1] as f32
                    + 0.114 * rgb[off + 2] as f32)
                    * (1.0 / 255.0);
                luma_sum += l;
                luma_cnt += 1;
            }
        }
        let mean_luma = luma_sum / (luma_cnt.max(1) as f32);
        // Bright rooms (mean_luma >= 0.22): gain = 1.00; dark E1M2 maze (0.04): gain ~ 2.1x!
        let adapt_gain = if self.readout_fmt == ReadoutFormat::V5FiveCol30 {
            1.0 // Preserve exact input calibration for legacy DSWGT005 weights
        } else {
            (0.34 / (mean_luma + 0.12)).clamp(1.0, 2.35)
        };

        let mut enemy = [0.0_f32; NUM_FOVEA_ZONES];
        let mut medkit = [0.0_f32; NUM_FOVEA_ZONES];
        let mut ammo_weapon = [0.0_f32; NUM_FOVEA_ZONES];
        let mut wall = [0.0_f32; NUM_FOVEA_ZONES];
        let mut motion = [0.0_f32; 2];
        let mut zone_counts = [0.0_f32; NUM_FOVEA_ZONES];

        let y_lo = self.img_h / 5;
        let y_hi = (self.img_h * 78) / 100;

        for y in 0..self.img_h {
            let sy = (y * src_h) / self.img_h;
            let in_hud = y >= hud_y;
            for x in 0..self.img_w {
                let sx = (x * src_w) / self.img_w;
                let s_off = (sy * src_w + sx) * 3;
                let (r, g, b) = if in_hud {
                    (0.0, 0.0, 0.0)
                } else {
                    (
                        (rgb[s_off] as f32 * (1.0 / 255.0) * adapt_gain).min(1.0),
                        (rgb[s_off + 1] as f32 * (1.0 / 255.0) * adapt_gain).min(1.0),
                        (rgb[s_off + 2] as f32 * (1.0 / 255.0) * adapt_gain).min(1.0),
                    )
                };
                let p = y * self.img_w + x;

                let dr = (r - self.prev_rgb[p]).abs();
                let dg = (g - self.prev_rgb[hw + p]).abs();
                let db = (b - self.prev_rgb[2 * hw + p]).abs();

                self.cur_rgb[p] = r;
                self.cur_rgb[hw + p] = g;
                self.cur_rgb[2 * hw + p] = b;

                self.dorsal_host[p] = r;
                self.dorsal_host[hw + p] = g;
                self.dorsal_host[2 * hw + p] = b;
                self.dorsal_host[3 * hw + p] = r - self.prev_rgb[p];
                self.dorsal_host[4 * hw + p] = g - self.prev_rgb[hw + p];
                self.dorsal_host[5 * hw + p] = b - self.prev_rgb[2 * hw + p];

                if y >= y_lo && y < y_hi {
                    let u = x as f32 / (self.img_w.max(1) as f32);
                    let mut zone = NUM_FOVEA_ZONES - 1;
                    for z in 0..NUM_FOVEA_ZONES {
                        if u < FOVEA_EDGES_9[z + 1] {
                            zone = z;
                            break;
                        }
                    }
                    zone_counts[zone] += 1.0;

                    let red_exc = (r - 0.5 * (g + b) - 0.18).max(0.0);
                    enemy[zone] += red_exc;
                    let green_exc = (g - 0.5 * (r + b) - 0.12).max(0.0);
                    let bright_white = if r > 0.78 && g > 0.78 && b > 0.78 { 0.6 } else { 0.0 };
                    medkit[zone] += green_exc + bright_white;
                    let blue_exc = (b - 0.5 * (r + g) - 0.16).max(0.0);
                    ammo_weapon[zone] += blue_exc;
                    let luma = 0.299 * r + 0.587 * g + 0.114 * b;
                    let sat = r.max(g).max(b) - r.min(g).min(b);
                    if luma < 0.32 && sat < 0.22 {
                        wall[zone] += 1.0 - luma * 3.0;
                    }
                    let m_side = if x < self.img_w / 2 { 0 } else { 1 };
                    motion[m_side] += dr + dg + db;
                }
            }
        }

        self.prev_rgb.copy_from_slice(&self.cur_rgb);

        for z in 0..NUM_FOVEA_ZONES {
            let d = zone_counts[z].max(1.0);
            enemy[z] = (enemy[z] / d * 8.0).clamp(0.0, 1.0);
            medkit[z] = (medkit[z] / d * 8.0).clamp(0.0, 1.0);
            ammo_weapon[z] = (ammo_weapon[z] / d * 8.0).clamp(0.0, 1.0);
            wall[z] = (wall[z] / d * 1.8).clamp(0.0, 1.0);
        }

        let half_area = ((y_hi - y_lo) * self.img_w / 2).max(1) as f32;
        self.last_rgb_features = VisualFeatures {
            enemy,
            projectile: [0.0; NUM_FOVEA_ZONES],
            medkit,
            ammo_weapon,
            keycard: [0.0; NUM_FOVEA_ZONES],
            door: [0.0; NUM_FOVEA_ZONES],
            locked_door: [0.0; NUM_FOVEA_ZONES],
            switch: [0.0; NUM_FOVEA_ZONES],
            exit_goal: [0.0; NUM_FOVEA_ZONES],
            wall,
            motion_left: (motion[0] / half_area * 4.0).clamp(0.0, 1.0),
            motion_right: (motion[1] / half_area * 4.0).clamp(0.0, 1.0),
            brightness: mean_luma.clamp(0.0, 1.0),
        };

        backend.upload_vec(&mut self.ventral_in, &self.cur_rgb)?;
        backend.upload_vec(&mut self.dorsal_in, &self.dorsal_host)?;
        Ok(())
    }

    /// Execute one `dt = 1 ms` spiking step across all 6 Visual Cortex layers (zero host sync).
    pub fn step_tick(&mut self, backend: &B, dt: f32) -> Result<()> {
        backend.spiking_conv2d_step(&mut self.layers[0], &self.ventral_in, &mut self.v1_out, dt)?;
        backend.spiking_conv2d_step(&mut self.layers[1], &self.v1_out, &mut self.v2_out, dt)?;
        backend.spiking_conv2d_step(&mut self.layers[2], &self.v2_out, &mut self.it_out, dt)?;

        backend.spiking_conv2d_step(&mut self.layers[3], &self.dorsal_in, &mut self.d1_out, dt)?;
        backend.spiking_conv2d_step(&mut self.layers[4], &self.d1_out, &mut self.mt_out, dt)?;
        backend.spiking_conv2d_step(&mut self.layers[5], &self.mt_out, &mut self.par_out, dt)?;
        Ok(())
    }

    pub fn take_frame_spikes(&mut self, backend: &B) -> Result<u64> {
        let mut spikes = 0u64;
        for layer in &mut self.layers {
            spikes += backend.take_conv_spikes(layer)?;
        }
        Ok(spikes)
    }

    /// Read out spiking IT & Parietal feature maps (35 Hz) into 9-column x 10-class `VisualFeatures`.
    pub fn readout_features(&mut self, backend: &B) -> Result<VisualFeatures> {
        backend.download_vec(&self.it_out, &mut self.it_host)?;
        backend.download_vec(&self.par_out, &mut self.par_host)?;

        let it_spec = &self.specs[2];
        let it_h = it_spec.out_h();
        let it_w = it_spec.out_w();
        let it_c = it_spec.out_c_base;
        let hw = it_h * it_w;

        if let (Some(rw), Some(rb)) = (&self.readout_w, &self.readout_b) {
            let pool_band_cols = |feat_slice: &mut [f32], ranges: &[(usize, usize)], y0: usize, y1: usize| {
                let n_cols = ranges.len();
                for (z, &(x0, x1)) in ranges.iter().enumerate() {
                    let area = ((x1 - x0) * (y1 - y0)).max(1) as f32;
                    let inv_area = 1.0 / area;
                    for c in 0..it_c {
                        let c_off = c * hw;
                        let mut v_sum = 0.0_f32;
                        let mut v_max = 0.0_f32;
                        let mut d_sum = 0.0_f32;
                        let mut d_max = 0.0_f32;
                        for y in y0..y1 {
                            let row = c_off + y * it_w;
                            let y_next = (y + 1).min(it_h - 1);
                            let nrow = c_off + y_next * it_w;
                            for x in x0..x1 {
                                let vv00 = self.it_host[row + x];
                                let dd00 = self.par_host[row + x];
                                v_sum += vv00;
                                d_sum += dd00;
                                let x_next = (x + 1).min(it_w - 1);
                                let v_loc = 0.25
                                    * (vv00
                                        + self.it_host[row + x_next]
                                        + self.it_host[nrow + x]
                                        + self.it_host[nrow + x_next]);
                                let d_loc = 0.25
                                    * (dd00
                                        + self.par_host[row + x_next]
                                        + self.par_host[nrow + x]
                                        + self.par_host[nrow + x_next]);
                                if v_loc > v_max {
                                    v_max = v_loc;
                                }
                                if d_loc > d_max {
                                    d_max = d_loc;
                                }
                            }
                        }
                        feat_slice[z * it_c + c] = v_max;
                        feat_slice[(n_cols + z) * it_c + c] = v_sum * inv_area;
                        feat_slice[(2 * n_cols + z) * it_c + c] = d_max;
                        feat_slice[(3 * n_cols + z) * it_c + c] = d_sum * inv_area;
                    }
                }
            };

            let b0_y0 = (it_h * 8) / 100;
            let b0_y1 = ((it_h * 38) / 100).max(b0_y0 + 1).min(it_h);
            let b1_y0 = (it_h * 32) / 100;
            let b1_y1 = ((it_h * 64) / 100).max(b1_y0 + 1).min(it_h);
            let b2_y0 = (it_h * 56) / 100;
            let b2_y1 = ((it_h * 84) / 100).max(b2_y0 + 1).min(it_h);

            match self.readout_fmt {
                ReadoutFormat::V6NineCol90 => {
                    let ranges = fovea_col_ranges_9(it_w);
                    let band_stride = 36 * it_c; // 9 cols x 4 stats
                    let feat_dim = 3 * band_stride; // 108 * C3
                    let mut feat = vec![0.0_f32; feat_dim];
                    pool_band_cols(&mut feat[0..band_stride], &ranges, b0_y0, b0_y1);
                    pool_band_cols(&mut feat[band_stride..2 * band_stride], &ranges, b1_y0, b1_y1);
                    pool_band_cols(&mut feat[2 * band_stride..feat_dim], &ranges, b2_y0, b2_y1);

                    let mut pred = [0.0_f32; NUM_VISUAL_SEMANTIC_CHANNELS];
                    for (k, p_out) in pred.iter_mut().enumerate() {
                        let row = &rw[k * feat_dim..(k + 1) * feat_dim];
                        let mut val = rb[k];
                        for (w_i, f_i) in row.iter().zip(feat.iter()) {
                            val += w_i * f_i;
                        }
                        *p_out = val.clamp(0.0, 1.0);
                    }
                    let mut f = self.last_rgb_features;
                    f.enemy.copy_from_slice(&pred[0..9]);
                    f.projectile.copy_from_slice(&pred[9..18]);
                    f.medkit.copy_from_slice(&pred[18..27]);
                    f.ammo_weapon.copy_from_slice(&pred[27..36]);
                    f.keycard.copy_from_slice(&pred[36..45]);
                    f.door.copy_from_slice(&pred[45..54]);
                    f.locked_door.copy_from_slice(&pred[54..63]);
                    f.switch.copy_from_slice(&pred[63..72]);
                    f.exit_goal.copy_from_slice(&pred[72..81]);
                    f.wall.copy_from_slice(&pred[81..90]);
                    return Ok(f);
                }
                ReadoutFormat::V5FiveCol30 => {
                    let ranges = fovea_col_ranges_5(it_w);
                    let band_stride = 20 * it_c;
                    let feat_dim = 3 * band_stride; // 60 * C3
                    let mut feat = vec![0.0_f32; feat_dim];
                    pool_band_cols(&mut feat[0..band_stride], &ranges, b0_y0, b0_y1);
                    pool_band_cols(&mut feat[band_stride..2 * band_stride], &ranges, b1_y0, b1_y1);
                    pool_band_cols(&mut feat[2 * band_stride..feat_dim], &ranges, b2_y0, b2_y1);

                    let mut pred = [0.0_f32; 30];
                    for (k, p_out) in pred.iter_mut().enumerate() {
                        let row = &rw[k * feat_dim..(k + 1) * feat_dim];
                        let mut val = rb[k];
                        for (w_i, f_i) in row.iter().zip(feat.iter()) {
                            val += w_i * f_i;
                        }
                        *p_out = val.clamp(0.0, 1.0);
                    }
                    let mut f = self.last_rgb_features;
                    f.enemy = upsample_5_to_9(&pred[0..5]);
                    f.medkit = upsample_5_to_9(&pred[5..10]);
                    f.ammo_weapon = upsample_5_to_9(&pred[10..15]);
                    f.door = upsample_5_to_9(&pred[15..20]);
                    f.exit_goal = upsample_5_to_9(&pred[20..25]);
                    f.wall = upsample_5_to_9(&pred[25..30]);
                    return Ok(f);
                }
                ReadoutFormat::None => {}
            }
        }

        // Untrained fallback: modulate retinal foveated cues by IT/Parietal population activity
        let ranges = fovea_col_ranges_9(it_w);
        let mut it_zones = [0.0_f32; NUM_FOVEA_ZONES];
        let mut par_zones = [0.0_f32; NUM_FOVEA_ZONES];
        for (z, &(x0, x1)) in ranges.iter().enumerate() {
            let area = ((x1 - x0) * it_h * it_c).max(1) as f32;
            let mut v_acc = 0.0_f32;
            let mut d_acc = 0.0_f32;
            for c in 0..it_c {
                let c_off = c * hw;
                for y in 0..it_h {
                    let row = c_off + y * it_w;
                    for x in x0..x1 {
                        v_acc += self.it_host[row + x];
                        d_acc += self.par_host[row + x];
                    }
                }
            }
            it_zones[z] = (v_acc / area).clamp(0.0, 1.0);
            par_zones[z] = (d_acc / area).clamp(0.0, 1.0);
        }

        let mut f = self.last_rgb_features;
        for z in 0..NUM_FOVEA_ZONES {
            let ig = 0.65 + 0.35 * it_zones[z];
            let pg = 0.65 + 0.35 * par_zones[z];
            f.enemy[z] = (f.enemy[z] * ig).clamp(0.0, 1.0);
            f.medkit[z] = (f.medkit[z] * ig).clamp(0.0, 1.0);
            f.ammo_weapon[z] = (f.ammo_weapon[z] * ig).clamp(0.0, 1.0);
            f.wall[z] = (f.wall[z] * pg).clamp(0.0, 1.0);
        }
        Ok(f)
    }

    pub fn dump_state(&self, backend: &B) -> Result<Vec<ConvMutableState>> {
        self.layers.iter().map(|l| backend.dump_conv_state(l)).collect()
    }

    pub fn load_state(&mut self, backend: &B, states: &[ConvMutableState]) -> Result<()> {
        if states.len() != self.layers.len() {
            return Err(NefError::DimensionMismatch {
                expected: self.layers.len(),
                got: states.len(),
            });
        }
        for (layer, st) in self.layers.iter_mut().zip(states.iter()) {
            backend.load_conv_state(layer, st)?;
        }
        Ok(())
    }

    pub fn dump_prev_rgb(&self) -> Vec<f32> {
        self.prev_rgb.clone()
    }

    pub fn load_prev_rgb(&mut self, prev: &[f32]) {
        if prev.len() == self.prev_rgb.len() {
            self.prev_rgb.copy_from_slice(prev);
        }
    }
}

fn default_bio_conv_weights(spec: &ConvLayerSpec, layer_idx: usize) -> (Vec<f32>, Vec<f32>) {
    let mut rng = DeterministicRng::from_seed(spec.seed ^ (layer_idx as u64 * 0x517cc1b7));
    let k = spec.kernel_size;
    let fan_in = (spec.in_c * k * k) as f32;
    let std = (1.5 / fan_in).sqrt();

    let mut w = vec![0.0_f32; spec.weight_len()];
    for c_out in 0..spec.out_c_base {
        for c_in in 0..spec.in_c {
            for ky in 0..k {
                for kx in 0..k {
                    let idx = ((c_out * spec.in_c + c_in) * k + ky) * k + kx;
                    if (layer_idx == 0 || layer_idx == 3) && k == 3 {
                        let dy = ky as f32 - 1.0;
                        let dx = kx as f32 - 1.0;
                        let theta =
                            (c_out as f32) * std::f32::consts::PI / (spec.out_c_base.max(1) as f32);
                        let gabor = (dx * theta.cos() + dy * theta.sin()) * 0.25;
                        let color_w = if (c_out % spec.in_c) == c_in { 0.35 } else { -0.10 };
                        w[idx] = gabor + color_w * 0.15 + rng.standard_normal() * (std * 0.25);
                    } else {
                        w[idx] = rng.standard_normal() * std;
                    }
                }
            }
        }
    }
    let bias = vec![0.08_f32; spec.out_c_base];
    (w, bias)
}
