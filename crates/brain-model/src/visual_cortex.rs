//! Dual-stream Spiking Visual Cortex (Ventral: enemies/medkits/keys/doors/exits; Dorsal: walls/depth/motion).
//!
//! Supports `DSWGT004` (5-column foveated complex-cell MAX+MEAN readout -> 30 semantic channels,
//! cropping the bottom 16% DOOM status-bar HUD!), plus backwards compatibility with `DSWGT003`,
//! `DSWGT002`, and `DSWGT001`. Live gameplay remains 100% pure RGB!

use crate::config::ScaleConfig;
use nef_core::{ComputeBackend, ConvLayerSpec, ConvMutableState, DeterministicRng, NefError, Result};
use std::path::Path;

pub const VISION_WEIGHTS_MAGIC_V1: &[u8; 8] = b"DSWGT001";
pub const VISION_WEIGHTS_MAGIC_V2: &[u8; 8] = b"DSWGT002";
pub const VISION_WEIGHTS_MAGIC_V3: &[u8; 8] = b"DSWGT003";
pub const VISION_WEIGHTS_MAGIC_V4: &[u8; 8] = b"DSWGT004";

/// 5 foveated horizontal columns: `[far_L [0..24%), near_L [24..43%), fovea [43..57%), near_R [57..76%), far_R [76..100%]]`
pub const NUM_FOVEA_ZONES: usize = 5;
/// 30 learned foveated semantic channels in `DSWGT004` (`6 concepts x 5 foveated columns`).
pub const NUM_VISUAL_SEMANTIC_CHANNELS: usize = 6 * NUM_FOVEA_ZONES;

/// Compact foveated semantic visual summary extracted from spiking IT & Parietal populations.
#[derive(Clone, Copy, Debug, Default)]
pub struct VisualFeatures {
    /// 5 foveated columns `[far_L, near_L, fovea (±6° crosshair!), near_R, far_R]`
    pub enemy: [f32; NUM_FOVEA_ZONES],
    pub medkit: [f32; NUM_FOVEA_ZONES],
    pub ammo_key: [f32; NUM_FOVEA_ZONES],
    pub door_switch: [f32; NUM_FOVEA_ZONES],
    pub exit_goal: [f32; NUM_FOVEA_ZONES],
    pub wall: [f32; NUM_FOVEA_ZONES],
    pub motion_left: f32,
    pub motion_right: f32,
    pub brightness: f32,
}

/// Superior Colliculus Winner-Take-All (WTA) saccadic target selection with Rostral Fixation Inhibition.
///
/// Biological properties:
/// 1. **Fixation inhibition:** once a target sits inside the ±6° crosshair fovea (`v[2] >= 0.22`),
///    rostral Superior Colliculus fixation neurons inhibit peripheral saccades so the agent finishes
///    the current target smoothly instead of whipping wildly between flanking enemies!
/// 2. **WTA peripheral acquisition:** when the fovea is empty, locks onto the single strongest column
///    (strongly preferring `near_L`/`near_R` over `far_L`/`far_R`) instead of averaging flanking targets
///    into empty space. (`+` = turn left, `-` = turn right).
#[inline]
fn foveated_wta_aim_err(v: &[f32; NUM_FOVEA_ZONES]) -> f32 {
    const COL_POS: [f32; NUM_FOVEA_ZONES] = [0.92, 0.55, 0.0, -0.55, -0.92];
    let max_v = v.iter().copied().fold(0.0_f32, f32::max);
    if max_v < 0.12 {
        return 0.0;
    }
    // Rostral Superior Colliculus fixation lock: hold rock-steady on foveated target until eliminated!
    if v[2] >= 0.22 {
        let fine = v[1] - v[3];
        if fine.abs() < 0.16 {
            return 0.0;
        }
        return (0.22 * fine).clamp(-0.25, 0.25);
    }
    // Fovea empty: WTA selection across peripheral columns (strong proximity preference for near_L/near_R!)
    let mut best_z = 2usize;
    let mut best_score = -1.0_f32;
    for (z, &val) in v.iter().enumerate() {
        let near_bonus = match z {
            1 | 3 => 0.12,
            2 => 0.14,
            _ => 0.0,
        };
        let score = if val > 0.12 { val + near_bonus } else { 0.0 };
        if score > best_score {
            best_score = score;
            best_z = z;
        }
    }
    let gain = (max_v / 0.45).clamp(0.60, 1.0);
    (COL_POS[best_z] * gain).clamp(-1.0, 1.0)
}

impl VisualFeatures {
    // Convenience coarse helpers for 3-zone consumers (Hippocampus / PFC / BG)
    #[inline]
    pub fn enemy_left(&self) -> f32 {
        self.enemy[0].max(self.enemy[1])
    }
    #[inline]
    pub fn enemy_fovea(&self) -> f32 {
        self.enemy[2]
    }
    #[inline]
    pub fn enemy_right(&self) -> f32 {
        self.enemy[3].max(self.enemy[4])
    }
    #[inline]
    pub fn enemy_any(&self) -> f32 {
        self.enemy.iter().copied().fold(0.0_f32, f32::max)
    }
    /// Superior Colliculus WTA enemy aiming error in `[-1, 1]` (`+` = turn left, `-` = turn right).
    #[inline]
    pub fn enemy_aim_err(&self) -> f32 {
        foveated_wta_aim_err(&self.enemy)
    }

    #[inline]
    pub fn medkit_left(&self) -> f32 {
        self.medkit[0].max(self.medkit[1])
    }
    #[inline]
    pub fn medkit_fovea(&self) -> f32 {
        self.medkit[2]
    }
    #[inline]
    pub fn medkit_right(&self) -> f32 {
        self.medkit[3].max(self.medkit[4])
    }
    #[inline]
    pub fn medkit_any(&self) -> f32 {
        self.medkit.iter().copied().fold(0.0_f32, f32::max)
    }
    #[inline]
    pub fn medkit_aim_err(&self) -> f32 {
        foveated_wta_aim_err(&self.medkit)
    }

    #[inline]
    pub fn ammo_key_left(&self) -> f32 {
        self.ammo_key[0].max(self.ammo_key[1])
    }
    #[inline]
    pub fn ammo_key_right(&self) -> f32 {
        self.ammo_key[3].max(self.ammo_key[4])
    }
    #[inline]
    pub fn ammo_key_any(&self) -> f32 {
        self.ammo_key.iter().copied().fold(0.0_f32, f32::max)
    }
    #[inline]
    pub fn ammo_key_aim_err(&self) -> f32 {
        foveated_wta_aim_err(&self.ammo_key)
    }

    #[inline]
    pub fn door_left(&self) -> f32 {
        self.door_switch[0].max(self.door_switch[1])
    }
    #[inline]
    pub fn door_fovea(&self) -> f32 {
        self.door_switch[2]
    }
    #[inline]
    pub fn door_right(&self) -> f32 {
        self.door_switch[3].max(self.door_switch[4])
    }
    #[inline]
    pub fn door_any(&self) -> f32 {
        self.door_switch.iter().copied().fold(0.0_f32, f32::max)
    }
    #[inline]
    pub fn door_aim_err(&self) -> f32 {
        foveated_wta_aim_err(&self.door_switch)
    }

    #[inline]
    pub fn exit_left(&self) -> f32 {
        self.exit_goal[0].max(self.exit_goal[1])
    }
    #[inline]
    pub fn exit_fovea(&self) -> f32 {
        self.exit_goal[2]
    }
    #[inline]
    pub fn exit_right(&self) -> f32 {
        self.exit_goal[3].max(self.exit_goal[4])
    }
    #[inline]
    pub fn exit_any(&self) -> f32 {
        self.exit_goal.iter().copied().fold(0.0_f32, f32::max)
    }
    #[inline]
    pub fn exit_aim_err(&self) -> f32 {
        foveated_wta_aim_err(&self.exit_goal)
    }

    #[inline]
    pub fn wall_left(&self) -> f32 {
        0.5 * (self.wall[0] + self.wall[1])
    }
    #[inline]
    pub fn wall_center(&self) -> f32 {
        // Front obstacle proximity across the narrow central corridor cone (fovea + inner shoulders)
        self.wall[2].max(0.75 * self.wall[1].min(self.wall[3]))
    }
    #[inline]
    pub fn wall_right(&self) -> f32 {
        0.5 * (self.wall[3] + self.wall[4])
    }
    /// 5-column gap-seeking steering hint in `[-1, 1]` (`+` = steer left toward open gap, `-` = right),
    /// with a quiet straight-corridor deadzone so open hallways stay rock-steady instead of wobbling!
    #[inline]
    pub fn gap_steer_hint(&self) -> f32 {
        let open = [
            (1.0 - self.wall[0]).max(0.0),
            (1.0 - self.wall[1]).max(0.0),
            (1.0 - self.wall[2]).max(0.0),
            (1.0 - self.wall[3]).max(0.0),
            (1.0 - self.wall[4]).max(0.0),
        ];
        let left_open = 0.60 * open[0] + 1.0 * open[1];
        let right_open = 1.0 * open[3] + 0.60 * open[4];
        let raw = (left_open - right_open) * 0.78;
        if raw.abs() < 0.09 {
            0.0
        } else {
            (raw - 0.09 * raw.signum()).clamp(-1.0, 1.0)
        }
    }

    /// Biological NMDA perceptual persistence trace (smooths single-frame spiking jitter while
    /// preserving rapid target onset on enemy channels!).
    #[inline]
    pub fn blend_nmda(prev: &Self, raw: &Self) -> Self {
        let lerp5 = |p: &[f32; NUM_FOVEA_ZONES], r: &[f32; NUM_FOVEA_ZONES], alpha: f32| -> [f32; NUM_FOVEA_ZONES] {
            let mut out = [0.0_f32; NUM_FOVEA_ZONES];
            let keep = 1.0 - alpha;
            for z in 0..NUM_FOVEA_ZONES {
                out[z] = (keep * p[z] + alpha * r[z]).clamp(0.0, 1.0);
            }
            out
        };
        Self {
            enemy: lerp5(&prev.enemy, &raw.enemy, 0.65),
            medkit: lerp5(&prev.medkit, &raw.medkit, 0.50),
            ammo_key: lerp5(&prev.ammo_key, &raw.ammo_key, 0.50),
            door_switch: lerp5(&prev.door_switch, &raw.door_switch, 0.45),
            exit_goal: lerp5(&prev.exit_goal, &raw.exit_goal, 0.45),
            wall: lerp5(&prev.wall, &raw.wall, 0.42),
            motion_left: 0.5 * prev.motion_left + 0.5 * raw.motion_left,
            motion_right: 0.5 * prev.motion_right + 0.5 * raw.motion_right,
            brightness: 0.5 * prev.brightness + 0.5 * raw.brightness,
        }
    }

    pub fn semantic_array(&self) -> [f32; NUM_VISUAL_SEMANTIC_CHANNELS] {
        let mut out = [0.0_f32; NUM_VISUAL_SEMANTIC_CHANNELS];
        out[0..5].copy_from_slice(&self.enemy);
        out[5..10].copy_from_slice(&self.medkit);
        out[10..15].copy_from_slice(&self.ammo_key);
        out[15..20].copy_from_slice(&self.door_switch);
        out[20..25].copy_from_slice(&self.exit_goal);
        out[25..30].copy_from_slice(&self.wall);
        out
    }

    pub fn as_array(&self) -> [f32; NUM_VISUAL_SEMANTIC_CHANNELS + 3] {
        let mut out = [0.0_f32; NUM_VISUAL_SEMANTIC_CHANNELS + 3];
        out[0..30].copy_from_slice(&self.semantic_array());
        out[30] = self.motion_left;
        out[31] = self.motion_right;
        out[32] = self.brightness;
        out
    }

    pub fn from_array(v: &[f32]) -> Option<Self> {
        if v.len() == NUM_VISUAL_SEMANTIC_CHANNELS + 3 {
            let mut f = Self::default();
            f.enemy.copy_from_slice(&v[0..5]);
            f.medkit.copy_from_slice(&v[5..10]);
            f.ammo_key.copy_from_slice(&v[10..15]);
            f.door_switch.copy_from_slice(&v[15..20]);
            f.exit_goal.copy_from_slice(&v[20..25]);
            f.wall.copy_from_slice(&v[25..30]);
            f.motion_left = v[30];
            f.motion_right = v[31];
            f.brightness = v[32];
            Some(f)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReadoutFormat {
    None,
    V2NineMean,        // DSWGT002: 3 zones * 2 streams (mean) -> 9
    V3EighteenMean,    // DSWGT003: 3 zones * 2 streams (mean) -> 18
    V4ThirtyFoveaMax,  // DSWGT004: 5 foveated zones * 2 streams * (max + mean) -> 30 (HUD-cropped!)
}

pub struct VisualCortex<B: ComputeBackend> {
    pub img_w: usize,
    pub img_h: usize,
    pub specs: Vec<ConvLayerSpec>,
    pub layers: Vec<B::ConvHandle>,

    ventral_in: B::VecBuf, // [3 * H * W]
    dorsal_in: B::VecBuf,  // [6 * H * W]
    v1_out: B::VecBuf,
    v2_out: B::VecBuf,
    it_out: B::VecBuf,
    d1_out: B::VecBuf,
    mt_out: B::VecBuf,
    par_out: B::VecBuf,

    prev_rgb: Vec<f32>,
    cur_rgb: Vec<f32>,
    dorsal_host: Vec<f32>,
    it_host: Vec<f32>,
    par_host: Vec<f32>,
    last_rgb_features: VisualFeatures,

    readout_w: Option<Vec<f32>>,
    readout_b: Option<Vec<f32>>,
    readout_fmt: ReadoutFormat,
}

fn fovea_col_ranges(w: usize) -> [(usize, usize); NUM_FOVEA_ZONES] {
    let edges = [0.0_f32, 0.24, 0.43, 0.57, 0.76, 1.0];
    let mut out = [(0usize, 1usize); NUM_FOVEA_ZONES];
    for z in 0..NUM_FOVEA_ZONES {
        let x0 = ((edges[z] * w as f32).round() as usize).min(w.saturating_sub(1));
        let mut x1 = ((edges[z + 1] * w as f32).round() as usize).min(w);
        if x1 <= x0 {
            x1 = (x0 + 1).min(w);
        }
        out[z] = (x0, x1);
    }
    out
}

impl<B: ComputeBackend> VisualCortex<B> {
    pub fn new(backend: &B, cfg: &ScaleConfig) -> Result<Self> {
        let specs = cfg.visual_conv_specs();
        let mut layers = Vec::with_capacity(specs.len());
        for (idx, spec) in specs.iter().enumerate() {
            let (w, b) = default_bio_conv_weights(spec, idx);
            layers.push(backend.create_conv_layer(spec, &w, &b)?);
        }

        let hw = cfg.img_h * cfg.img_w;
        let ventral_in = backend.alloc_vec(3 * hw)?;
        let dorsal_in = backend.alloc_vec(6 * hw)?;
        let v1_out = backend.alloc_vec(specs[0].output_vec_len())?;
        let v2_out = backend.alloc_vec(specs[1].output_vec_len())?;
        let it_out = backend.alloc_vec(specs[2].output_vec_len())?;
        let d1_out = backend.alloc_vec(specs[3].output_vec_len())?;
        let mt_out = backend.alloc_vec(specs[4].output_vec_len())?;
        let par_out = backend.alloc_vec(specs[5].output_vec_len())?;

        Ok(Self {
            img_w: cfg.img_w,
            img_h: cfg.img_h,
            it_host: vec![0.0; specs[2].output_vec_len()],
            par_host: vec![0.0; specs[5].output_vec_len()],
            specs,
            layers,
            ventral_in,
            dorsal_in,
            v1_out,
            v2_out,
            it_out,
            d1_out,
            mt_out,
            par_out,
            prev_rgb: vec![0.0; 3 * hw],
            cur_rgb: vec![0.0; 3 * hw],
            dorsal_host: vec![0.0; 6 * hw],
            last_rgb_features: VisualFeatures::default(),
            readout_w: None,
            readout_b: None,
            readout_fmt: ReadoutFormat::None,
        })
    }

    /// Load offline-trained PyTorch CNN weights exported by `python/doom_spaun/vision_train.py`.
    /// Supports `DSWGT004` (30-ch foveated MAX+MEAN readout), `DSWGT003`, `DSWGT002`, and `DSWGT001`.
    pub fn load_weights(&mut self, backend: &B, path: &Path) -> Result<()> {
        let bytes = std::fs::read(path)?;
        if bytes.len() < 12 {
            return Err(NefError::Serialization(format!(
                "invalid vision weights header in {}",
                path.display()
            )));
        }
        let fmt = if &bytes[0..8] == VISION_WEIGHTS_MAGIC_V4 {
            ReadoutFormat::V4ThirtyFoveaMax
        } else if &bytes[0..8] == VISION_WEIGHTS_MAGIC_V3 {
            ReadoutFormat::V3EighteenMean
        } else if &bytes[0..8] == VISION_WEIGHTS_MAGIC_V2 {
            ReadoutFormat::V2NineMean
        } else if &bytes[0..8] == VISION_WEIGHTS_MAGIC_V1 {
            ReadoutFormat::None
        } else {
            return Err(NefError::Serialization(format!(
                "invalid vision weights header in {}",
                path.display()
            )));
        };

        let mut cursor = 8usize;
        let read_u32 = |buf: &[u8], pos: &mut usize| -> Result<u32> {
            if *pos + 4 > buf.len() {
                return Err(NefError::Serialization("unexpected EOF reading u32".into()));
            }
            let val = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap());
            *pos += 4;
            Ok(val)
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
                ReadoutFormat::V4ThirtyFoveaMax => (NUM_VISUAL_SEMANTIC_CHANNELS, 20 * c3),
                ReadoutFormat::V3EighteenMean => (18, 6 * c3),
                ReadoutFormat::V2NineMean => (9, 6 * c3),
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

    /// Ingest a new DOOM RGB frame (`rgb_h * rgb_w * 3` interleaved `u8` RGB),
    /// masking out the bottom 16% DOOM status-bar HUD before uploading to the spiking retina!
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
        // Crop bottom 16% DOOM status bar HUD (Doomguy face + red HUD digits) so IT never confuses HUD with world!
        let hud_y = (self.img_h * 84) / 100;

        let mut enemy = [0.0_f32; NUM_FOVEA_ZONES];
        let mut medkit = [0.0_f32; NUM_FOVEA_ZONES];
        let mut ammo_key = [0.0_f32; NUM_FOVEA_ZONES];
        let mut wall = [0.0_f32; NUM_FOVEA_ZONES];
        let mut motion = [0.0_f32; 2];
        let mut bright_sum = 0.0_f32;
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
                        rgb[s_off] as f32 * (1.0 / 255.0),
                        rgb[s_off + 1] as f32 * (1.0 / 255.0),
                        rgb[s_off + 2] as f32 * (1.0 / 255.0),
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

                bright_sum += 0.333 * (r + g + b);

                if y >= y_lo && y < y_hi {
                    let u = x as f32 / (self.img_w.max(1) as f32);
                    let zone = if u < 0.24 {
                        0
                    } else if u < 0.43 {
                        1
                    } else if u < 0.57 {
                        2
                    } else if u < 0.76 {
                        3
                    } else {
                        4
                    };
                    zone_counts[zone] += 1.0;

                    let red_exc = (r - 0.5 * (g + b) - 0.18).max(0.0);
                    enemy[zone] += red_exc;

                    let green_exc = (g - 0.5 * (r + b) - 0.12).max(0.0);
                    let bright_white = if r > 0.78 && g > 0.78 && b > 0.78 { 0.6 } else { 0.0 };
                    medkit[zone] += green_exc + bright_white;

                    let blue_exc = (b - 0.5 * (r + g) - 0.16).max(0.0);
                    let yellow_exc = if r > 0.72 && g > 0.66 && b < 0.28 { 0.45 } else { 0.0 };
                    ammo_key[zone] += blue_exc + yellow_exc;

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
            ammo_key[z] = (ammo_key[z] / d * 8.0).clamp(0.0, 1.0);
            wall[z] = (wall[z] / d * 1.8).clamp(0.0, 1.0);
        }
        let half_area = ((y_hi - y_lo) * self.img_w / 2).max(1) as f32;
        self.last_rgb_features = VisualFeatures {
            enemy,
            medkit,
            ammo_key,
            door_switch: [0.0; NUM_FOVEA_ZONES],
            exit_goal: [0.0; NUM_FOVEA_ZONES],
            wall,
            motion_left: (motion[0] / half_area * 4.0).clamp(0.0, 1.0),
            motion_right: (motion[1] / half_area * 4.0).clamp(0.0, 1.0),
            brightness: (bright_sum / hw.max(1) as f32).clamp(0.0, 1.0),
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

    /// Read out spiking IT & Parietal feature maps (35 Hz) into 5-column foveated `VisualFeatures`.
    /// When `DSWGT004` is loaded, extracts complex-cell MAX + MEAN features across the 5 foveated
    /// columns (cropped to the non-HUD horizon `[10%..84%]`) directly from spiking IT & Parietal!
    pub fn readout_features(&mut self, backend: &B) -> Result<VisualFeatures> {
        backend.download_vec(&self.it_out, &mut self.it_host)?;
        backend.download_vec(&self.par_out, &mut self.par_host)?;

        let it_spec = &self.specs[2];
        let it_h = it_spec.out_h();
        let it_w = it_spec.out_w();
        let it_c = it_spec.out_c_base;
        let hw = it_h * it_w;

        if let (Some(rw), Some(rb)) = (&self.readout_w, &self.readout_b) {
            match self.readout_fmt {
                ReadoutFormat::V4ThirtyFoveaMax => {
                    // Exact match to `DualStreamVisionNet.pool_foveated_complex`:
                    // Crop to y in [y0..y1) = [10%..84%] (excludes ceiling sky edge & bottom DOOM HUD)
                    let y0 = (it_h * 10) / 100;
                    let y1 = ((it_h * 84) / 100).max(y0 + 1).min(it_h);
                    let ranges = fovea_col_ranges(it_w);
                    let feat_dim = 20 * it_c; // 5 zones * 2 streams * (max + mean)
                    let mut feat = vec![0.0_f32; feat_dim];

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
                                    // Hubel & Wiesel 2x2 local receptive field average (exact match to PyTorch
                                    // `F.avg_pool2d(F.pad(..., (0,1,0,1), mode="replicate"), 2, 1)`)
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
                            // Order matches Python: [v_max(5*C), v_mean(5*C), d_max(5*C), d_mean(5*C)]
                            feat[z * it_c + c] = v_max;
                            feat[(5 + z) * it_c + c] = v_sum * inv_area;
                            feat[(10 + z) * it_c + c] = d_max;
                            feat[(15 + z) * it_c + c] = d_sum * inv_area;
                        }
                    }

                    let mut pred = [0.0_f32; NUM_VISUAL_SEMANTIC_CHANNELS];
                    for (k, p_out) in pred.iter_mut().enumerate() {
                        let row = &rw[k * feat_dim..(k + 1) * feat_dim];
                        let mut z = rb[k];
                        for (w_i, f_i) in row.iter().zip(feat.iter()) {
                            z += w_i * f_i;
                        }
                        *p_out = 1.0 / (1.0 + (-z.clamp(-16.0, 16.0)).exp());
                    }

                    // 100% pure spiking IT/Parietal semantic readout (zero noisy retinal reflex contamination!)
                    let mut f = self.last_rgb_features;
                    for z in 0..NUM_FOVEA_ZONES {
                        f.enemy[z] = pred[z].clamp(0.0, 1.0);
                        f.medkit[z] = pred[5 + z].clamp(0.0, 1.0);
                        f.ammo_key[z] = pred[10 + z].clamp(0.0, 1.0);
                        f.door_switch[z] = pred[15 + z].clamp(0.0, 1.0);
                        f.exit_goal[z] = pred[20 + z].clamp(0.0, 1.0);
                        f.wall[z] = pred[25 + z].clamp(0.0, 1.0);
                    }
                    return Ok(f);
                }
                ReadoutFormat::V3EighteenMean | ReadoutFormat::V2NineMean => {
                    // Legacy 3-zone compatibility expanded cleanly onto the 5 foveated columns
                    let t1 = (it_w / 3).max(1).min(it_w);
                    let t2 = ((2 * it_w) / 3).max(t1.min(it_w)).min(it_w);
                    let zone_ranges = [(0usize, t1), (t1, t2), (t2, it_w)];
                    let feat_dim = 6 * it_c;
                    let mut feat = vec![0.0_f32; feat_dim];
                    for (z, &(x0, x1)) in zone_ranges.iter().enumerate() {
                        let area = ((x1.saturating_sub(x0)) * it_h).max(1) as f32;
                        let inv_area = 1.0 / area;
                        for c in 0..it_c {
                            let c_off = c * hw;
                            let mut v_sum = 0.0_f32;
                            let mut d_sum = 0.0_f32;
                            for y in 0..it_h {
                                let row = c_off + y * it_w;
                                for x in x0..x1 {
                                    v_sum += self.it_host[row + x];
                                    d_sum += self.par_host[row + x];
                                }
                            }
                            feat[z * it_c + c] = v_sum * inv_area;
                            feat[(3 + z) * it_c + c] = d_sum * inv_area;
                        }
                    }
                    let n_out = if self.readout_fmt == ReadoutFormat::V3EighteenMean { 18 } else { 9 };
                    let mut pred = [0.0_f32; 18];
                    for (k, p_out) in pred.iter_mut().take(n_out).enumerate() {
                        let row = &rw[k * feat_dim..(k + 1) * feat_dim];
                        let mut z = rb[k];
                        for (w_i, f_i) in row.iter().zip(feat.iter()) {
                            z += w_i * f_i;
                        }
                        *p_out = 1.0 / (1.0 + (-z.clamp(-16.0, 16.0)).exp());
                    }
                    let expand3 = |l: f32, c: f32, r: f32| [l, 0.5 * (l + c), c, 0.5 * (c + r), r];
                    let mut f = self.last_rgb_features;
                    f.enemy = expand3(pred[0], pred[1], pred[2]);
                    f.medkit = expand3(pred[3], pred[4], pred[5]);
                    if n_out == 18 {
                        f.ammo_key = expand3(pred[6], pred[7], pred[8]);
                        f.door_switch = expand3(pred[9], pred[10], pred[11]);
                        f.exit_goal = expand3(pred[12], pred[13], pred[14]);
                        f.wall = expand3(pred[15], pred[16], pred[17]);
                    } else {
                        f.wall = expand3(pred[6], pred[7], pred[8]);
                    }
                    return Ok(f);
                }
                ReadoutFormat::None => {}
            }
        }

        // Untrained fallback: modulate retinal foveated cues by IT/Parietal population activity
        let ranges = fovea_col_ranges(it_w);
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
            f.ammo_key[z] = (f.ammo_key[z] * ig).clamp(0.0, 1.0);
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
