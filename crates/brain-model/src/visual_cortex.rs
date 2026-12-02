//! Dual-stream Spiking Visual Cortex (Ventral: enemies/medkits/doors; Dorsal: walls/depth/motion).
//!
//! Supports loading offline PyTorch-trained rate-matched weights (`.dsweights`) and ships
//! with biologically-inspired Gabor + color-opponent default filters so DOOM-SPAUN works
//! out-of-the-box even before offline CNN training.

use crate::config::ScaleConfig;
use nef_core::{ComputeBackend, ConvLayerSpec, ConvMutableState, DeterministicRng, NefError, Result};
use std::path::Path;

pub const VISION_WEIGHTS_MAGIC_V1: &[u8; 8] = b"DSWGT001";
pub const VISION_WEIGHTS_MAGIC_V2: &[u8; 8] = b"DSWGT002";
pub const VISION_WEIGHTS_MAGIC_V3: &[u8; 8] = b"DSWGT003";

/// Number of learned semantic channels in `DSWGT003`:
/// `[enemy(3), medkit(3), ammo_key(3), door_switch(3), exit_goal(3), wall(3)]`.
pub const NUM_VISUAL_SEMANTIC_CHANNELS: usize = 18;

/// Compact semantic visual summary extracted from spiking IT & Parietal feature maps.
#[derive(Clone, Copy, Debug, Default)]
pub struct VisualFeatures {
    pub enemy_left: f32,
    pub enemy_center: f32,
    pub enemy_right: f32,
    pub medkit_left: f32,
    pub medkit_center: f32,
    pub medkit_right: f32,
    pub ammo_key_left: f32,
    pub ammo_key_center: f32,
    pub ammo_key_right: f32,
    pub door_switch_left: f32,
    pub door_switch_center: f32,
    pub door_switch_right: f32,
    pub exit_goal_left: f32,
    pub exit_goal_center: f32,
    pub exit_goal_right: f32,
    pub wall_left: f32,
    pub wall_center: f32,
    pub wall_right: f32,
    pub motion_left: f32,
    pub motion_right: f32,
    pub brightness: f32,
}

impl VisualFeatures {
    pub fn as_array(&self) -> [f32; 21] {
        [
            self.enemy_left,
            self.enemy_center,
            self.enemy_right,
            self.medkit_left,
            self.medkit_center,
            self.medkit_right,
            self.ammo_key_left,
            self.ammo_key_center,
            self.ammo_key_right,
            self.door_switch_left,
            self.door_switch_center,
            self.door_switch_right,
            self.exit_goal_left,
            self.exit_goal_center,
            self.exit_goal_right,
            self.wall_left,
            self.wall_center,
            self.wall_right,
            self.motion_left,
            self.motion_right,
            self.brightness,
        ]
    }

    pub fn semantic_array(&self) -> [f32; NUM_VISUAL_SEMANTIC_CHANNELS] {
        [
            self.enemy_left,
            self.enemy_center,
            self.enemy_right,
            self.medkit_left,
            self.medkit_center,
            self.medkit_right,
            self.ammo_key_left,
            self.ammo_key_center,
            self.ammo_key_right,
            self.door_switch_left,
            self.door_switch_center,
            self.door_switch_right,
            self.exit_goal_left,
            self.exit_goal_center,
            self.exit_goal_right,
            self.wall_left,
            self.wall_center,
            self.wall_right,
        ]
    }

    pub fn from_array(v: &[f32]) -> Option<Self> {
        if v.len() == 21 {
            Some(Self {
                enemy_left: v[0],
                enemy_center: v[1],
                enemy_right: v[2],
                medkit_left: v[3],
                medkit_center: v[4],
                medkit_right: v[5],
                ammo_key_left: v[6],
                ammo_key_center: v[7],
                ammo_key_right: v[8],
                door_switch_left: v[9],
                door_switch_center: v[10],
                door_switch_right: v[11],
                exit_goal_left: v[12],
                exit_goal_center: v[13],
                exit_goal_right: v[14],
                wall_left: v[15],
                wall_center: v[16],
                wall_right: v[17],
                motion_left: v[18],
                motion_right: v[19],
                brightness: v[20],
            })
        } else if v.len() == 12 {
            // Backwards compatibility with v1 checkpoints
            Some(Self {
                enemy_left: v[0],
                enemy_center: v[1],
                enemy_right: v[2],
                medkit_left: v[3],
                medkit_center: v[4],
                medkit_right: v[5],
                wall_left: v[6],
                wall_center: v[7],
                wall_right: v[8],
                motion_left: v[9],
                motion_right: v[10],
                brightness: v[11],
                ..Self::default()
            })
        } else {
            None
        }
    }
}

pub struct VisualCortex<B: ComputeBackend> {
    pub img_w: usize,
    pub img_h: usize,
    pub specs: Vec<ConvLayerSpec>,
    pub layers: Vec<B::ConvHandle>,

    // Device buffers for dual-stream forward propagation
    ventral_in: B::VecBuf,  // [3 * H * W]
    dorsal_in: B::VecBuf,   // [6 * H * W]
    v1_out: B::VecBuf,
    v2_out: B::VecBuf,
    it_out: B::VecBuf,
    d1_out: B::VecBuf,
    mt_out: B::VecBuf,
    par_out: B::VecBuf,

    // Previous RGB frame in CHW f32 [0..1] for dorsal temporal motion difference
    prev_rgb: Vec<f32>,
    cur_rgb: Vec<f32>,
    dorsal_host: Vec<f32>,
    it_host: Vec<f32>,
    par_host: Vec<f32>,
    last_rgb_features: VisualFeatures,

    // Optional offline-trained IT/Parietal -> 9-dim (`DSWGT002`) or 18-dim (`DSWGT003`) linear readout
    // Maps pooled [V_L, V_C, V_R, D_L, D_C, D_R] (6 * out_c3) -> sigmoid(semantic channels)
    readout_w: Option<Vec<f32>>,
    readout_b: Option<Vec<f32>>,
    readout_dims: usize,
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
            readout_dims: 0,
        })
    }

    /// Load offline-trained PyTorch CNN weights exported by `python/doom_spaun/vision_train.py`.
    ///
    /// Binary layout:
    /// - 8-byte magic:
    ///   - `"DSWGT001"` (conv layers only)
    ///   - `"DSWGT002"` (conv + `9 x (6*C3)` linear readout: enemy/medkit/wall)
    ///   - `"DSWGT003"` (conv + `18 x (6*C3)` linear readout: enemy/medkit/ammo_key/door_switch/exit_goal/wall)
    /// - `u32` layer_count (must equal 6)
    /// - For each layer: `u32 w_len`, `f32[w_len]`, `u32 b_len`, `f32[b_len]`
    /// - If `DSWGT002` or `DSWGT003`: `u32 rw_len`, `f32[rw_len]`, `u32 rb_len`, `f32[rb_len]`
    pub fn load_weights(&mut self, backend: &B, path: &Path) -> Result<()> {
        let bytes = std::fs::read(path)?;
        if bytes.len() < 12 {
            return Err(NefError::Serialization(format!(
                "invalid vision weights header in {}",
                path.display()
            )));
        }
        let expected_readout_dims = if &bytes[0..8] == VISION_WEIGHTS_MAGIC_V3 {
            NUM_VISUAL_SEMANTIC_CHANNELS
        } else if &bytes[0..8] == VISION_WEIGHTS_MAGIC_V2 {
            9
        } else if &bytes[0..8] == VISION_WEIGHTS_MAGIC_V1 {
            0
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

        if expected_readout_dims > 0 && cursor < bytes.len() {
            let c3 = self.specs[2].out_c_base;
            let expected_in = 6 * c3;
            let rw_len = read_u32(&bytes, &mut cursor)? as usize;
            let rw = read_f32s(&bytes, &mut cursor, rw_len)?;
            let rb_len = read_u32(&bytes, &mut cursor)? as usize;
            let rb = read_f32s(&bytes, &mut cursor, rb_len)?;
            if rw_len != expected_readout_dims * expected_in || rb_len != expected_readout_dims {
                return Err(NefError::DimensionMismatch {
                    expected: expected_readout_dims * expected_in,
                    got: rw_len,
                });
            }
            self.readout_w = Some(rw);
            self.readout_b = Some(rb);
            self.readout_dims = expected_readout_dims;
        } else {
            self.readout_w = None;
            self.readout_b = None;
            self.readout_dims = 0;
        }
        Ok(())
    }

    /// Ingest a new DOOM RGB frame (`rgb_h * rgb_w * 3` interleaved `u8` RGB),
    /// resizing cleanly via nearest-neighbor to `(self.img_h, self.img_w)` and
    /// uploading once per DOOM frame (35 Hz) to device.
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

        // Also compute color/edge saliency features directly from the retinal frame
        // to complement spiking IT/Parietal population readouts before offline CNN training.
        let mut enemy = [0.0_f32; 3];
        let mut medkit = [0.0_f32; 3];
        let mut ammo_key = [0.0_f32; 3];
        let mut wall = [0.0_f32; 3];
        let mut motion = [0.0_f32; 2];
        let mut bright_sum = 0.0_f32;
        let mut zone_counts = [0.0_f32; 3];

        // Focus vertically on the middle horizon band [20%..80%] (ignores ceiling/HUD bar)
        let y_lo = self.img_h / 5;
        let y_hi = (self.img_h * 4) / 5;

        for y in 0..self.img_h {
            let sy = (y * src_h) / self.img_h;
            for x in 0..self.img_w {
                let sx = (x * src_w) / self.img_w;
                let s_off = (sy * src_w + sx) * 3;
                let r = rgb[s_off] as f32 * (1.0 / 255.0);
                let g = rgb[s_off + 1] as f32 * (1.0 / 255.0);
                let b = rgb[s_off + 2] as f32 * (1.0 / 255.0);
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
                    let zone = (x * 3) / self.img_w;
                    let zone = zone.min(2);
                    zone_counts[zone] += 1.0;

                    // Enemy cue: strong red/orange dominance (imps, demons, fireballs, vest)
                    let red_exc = (r - 0.5 * (g + b) - 0.18).max(0.0);
                    enemy[zone] += red_exc;

                    // Medkit/Goal cue: bright green or crisp white+red cross / armor vest
                    let green_exc = (g - 0.5 * (r + b) - 0.12).max(0.0);
                    let bright_white = if r > 0.78 && g > 0.78 && b > 0.78 {
                        0.6
                    } else {
                        0.0
                    };
                    medkit[zone] += green_exc + bright_white;

                    // Keycard / glowing ammo pickup cue (vivid blue or bright yellow sheen)
                    let blue_exc = (b - 0.5 * (r + g) - 0.16).max(0.0);
                    let yellow_exc = if r > 0.72 && g > 0.66 && b < 0.28 { 0.45 } else { 0.0 };
                    ammo_key[zone] += blue_exc + yellow_exc;

                    // Wall proximity cue: dark muted stone/brick textures at eye level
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

        for z in 0..3 {
            let d = zone_counts[z].max(1.0);
            enemy[z] = (enemy[z] / d * 8.0).clamp(0.0, 1.0);
            medkit[z] = (medkit[z] / d * 8.0).clamp(0.0, 1.0);
            ammo_key[z] = (ammo_key[z] / d * 8.0).clamp(0.0, 1.0);
            wall[z] = (wall[z] / d * 1.8).clamp(0.0, 1.0);
        }
        let half_area = ((y_hi - y_lo) * self.img_w / 2).max(1) as f32;
        self.last_rgb_features = VisualFeatures {
            enemy_left: enemy[0],
            enemy_center: enemy[1],
            enemy_right: enemy[2],
            medkit_left: medkit[0],
            medkit_center: medkit[1],
            medkit_right: medkit[2],
            ammo_key_left: ammo_key[0],
            ammo_key_center: ammo_key[1],
            ammo_key_right: ammo_key[2],
            door_switch_left: 0.0,
            door_switch_center: 0.0,
            door_switch_right: 0.0,
            exit_goal_left: 0.0,
            exit_goal_center: 0.0,
            exit_goal_right: 0.0,
            wall_left: wall[0],
            wall_center: wall[1],
            wall_right: wall[2],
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
        // Ventral stream: RGB -> V1 -> V2 -> IT
        backend.spiking_conv2d_step(&mut self.layers[0], &self.ventral_in, &mut self.v1_out, dt)?;
        backend.spiking_conv2d_step(&mut self.layers[1], &self.v1_out, &mut self.v2_out, dt)?;
        backend.spiking_conv2d_step(&mut self.layers[2], &self.v2_out, &mut self.it_out, dt)?;

        // Dorsal stream: [RGB, dRGB] -> V1 -> MT -> Parietal
        backend.spiking_conv2d_step(&mut self.layers[3], &self.dorsal_in, &mut self.d1_out, dt)?;
        backend.spiking_conv2d_step(&mut self.layers[4], &self.d1_out, &mut self.mt_out, dt)?;
        backend.spiking_conv2d_step(&mut self.layers[5], &self.mt_out, &mut self.par_out, dt)?;
        Ok(())
    }

    /// Collect and reset spikes accumulated across all 6 Visual Cortex layers since the last frame.
    pub fn take_frame_spikes(&mut self, backend: &B) -> Result<u64> {
        let mut spikes = 0u64;
        for layer in &mut self.layers {
            spikes += backend.take_conv_spikes(layer)?;
        }
        Ok(spikes)
    }

    /// Read out spiking IT & Parietal feature maps (called once per DOOM frame at 35 Hz)
    /// into `VisualFeatures`. When offline-trained `DSWGT002`/`DSWGT003` readout weights are
    /// loaded, semantic detections come directly from the spiking IT & Parietal populations!
    pub fn readout_features(&mut self, backend: &B) -> Result<VisualFeatures> {
        backend.download_vec(&self.it_out, &mut self.it_host)?;
        backend.download_vec(&self.par_out, &mut self.par_host)?;

        let it_spec = &self.specs[2];
        let it_h = it_spec.out_h();
        let it_w = it_spec.out_w();
        let it_c = it_spec.out_c_base;
        let hw = it_h * it_w;

        if let (Some(rw), Some(rb)) = (&self.readout_w, &self.readout_b) {
            // Exact L/C/R zone-mean pooling matching `DualStreamVisionNet.forward`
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

            let n_out = self.readout_dims.min(NUM_VISUAL_SEMANTIC_CHANNELS);
            let mut pred = [0.0_f32; NUM_VISUAL_SEMANTIC_CHANNELS];
            for (k, p_out) in pred.iter_mut().take(n_out).enumerate() {
                let row = &rw[k * feat_dim..(k + 1) * feat_dim];
                let mut z = rb[k];
                for (w_i, f_i) in row.iter().zip(feat.iter()) {
                    z += w_i * f_i;
                }
                *p_out = 1.0 / (1.0 + (-z.clamp(-16.0, 16.0)).exp());
            }

            let mut f = self.last_rgb_features;
            if n_out == NUM_VISUAL_SEMANTIC_CHANNELS {
                // `DSWGT003`: full 18-channel spiking IT/Parietal semantic readout
                f.enemy_left = (0.92 * pred[0] + 0.08 * f.enemy_left).clamp(0.0, 1.0);
                f.enemy_center = (0.92 * pred[1] + 0.08 * f.enemy_center).clamp(0.0, 1.0);
                f.enemy_right = (0.92 * pred[2] + 0.08 * f.enemy_right).clamp(0.0, 1.0);
                f.medkit_left = (0.92 * pred[3] + 0.08 * f.medkit_left).clamp(0.0, 1.0);
                f.medkit_center = (0.92 * pred[4] + 0.08 * f.medkit_center).clamp(0.0, 1.0);
                f.medkit_right = (0.92 * pred[5] + 0.08 * f.medkit_right).clamp(0.0, 1.0);
                f.ammo_key_left = (0.92 * pred[6] + 0.08 * f.ammo_key_left).clamp(0.0, 1.0);
                f.ammo_key_center = (0.92 * pred[7] + 0.08 * f.ammo_key_center).clamp(0.0, 1.0);
                f.ammo_key_right = (0.92 * pred[8] + 0.08 * f.ammo_key_right).clamp(0.0, 1.0);
                f.door_switch_left = pred[9].clamp(0.0, 1.0);
                f.door_switch_center = pred[10].clamp(0.0, 1.0);
                f.door_switch_right = pred[11].clamp(0.0, 1.0);
                f.exit_goal_left = pred[12].clamp(0.0, 1.0);
                f.exit_goal_center = pred[13].clamp(0.0, 1.0);
                f.exit_goal_right = pred[14].clamp(0.0, 1.0);
                f.wall_left = pred[15].clamp(0.0, 1.0);
                f.wall_center = pred[16].clamp(0.0, 1.0);
                f.wall_right = pred[17].clamp(0.0, 1.0);
            } else {
                // `DSWGT002`: legacy 9-channel spiking readout
                f.enemy_left = (0.90 * pred[0] + 0.10 * f.enemy_left).clamp(0.0, 1.0);
                f.enemy_center = (0.90 * pred[1] + 0.10 * f.enemy_center).clamp(0.0, 1.0);
                f.enemy_right = (0.90 * pred[2] + 0.10 * f.enemy_right).clamp(0.0, 1.0);
                f.medkit_left = (0.90 * pred[3] + 0.10 * f.medkit_left).clamp(0.0, 1.0);
                f.medkit_center = (0.90 * pred[4] + 0.10 * f.medkit_center).clamp(0.0, 1.0);
                f.medkit_right = (0.90 * pred[5] + 0.10 * f.medkit_right).clamp(0.0, 1.0);
                f.wall_left = pred[6].clamp(0.0, 1.0);
                f.wall_center = pred[7].clamp(0.0, 1.0);
                f.wall_right = pred[8].clamp(0.0, 1.0);
            }
            return Ok(f);
        }

        // Fallback when no offline readout head is loaded: modulate retinal cues by IT/Parietal activity
        let mut it_zones = [0.0_f32; 3];
        let mut par_zones = [0.0_f32; 3];
        let mut counts = [0.0_f32; 3];

        for y in 0..it_h {
            for x in 0..it_w {
                let z = ((x * 3) / it_w.max(1)).min(2);
                counts[z] += 1.0;
                let p = y * it_w + x;
                let mut v_acc = 0.0_f32;
                let mut d_acc = 0.0_f32;
                for c in 0..it_c {
                    v_acc += self.it_host[c * hw + p];
                    d_acc += self.par_host[c * hw + p];
                }
                it_zones[z] += v_acc / (it_c.max(1) as f32);
                par_zones[z] += d_acc / (it_c.max(1) as f32);
            }
        }
        for z in 0..3 {
            let d = counts[z].max(1.0);
            it_zones[z] = (it_zones[z] / d).clamp(0.0, 1.0);
            par_zones[z] = (par_zones[z] / d).clamp(0.0, 1.0);
        }

        let mut f = self.last_rgb_features;
        let it_gain = |z: usize| 0.65 + 0.35 * it_zones[z];
        let par_gain = |z: usize| 0.65 + 0.35 * par_zones[z];
        f.enemy_left = (f.enemy_left * it_gain(0)).clamp(0.0, 1.0);
        f.enemy_center = (f.enemy_center * it_gain(1)).clamp(0.0, 1.0);
        f.enemy_right = (f.enemy_right * it_gain(2)).clamp(0.0, 1.0);
        f.medkit_left = (f.medkit_left * it_gain(0)).clamp(0.0, 1.0);
        f.medkit_center = (f.medkit_center * it_gain(1)).clamp(0.0, 1.0);
        f.medkit_right = (f.medkit_right * it_gain(2)).clamp(0.0, 1.0);
        f.ammo_key_left = (f.ammo_key_left * it_gain(0)).clamp(0.0, 1.0);
        f.ammo_key_center = (f.ammo_key_center * it_gain(1)).clamp(0.0, 1.0);
        f.ammo_key_right = (f.ammo_key_right * it_gain(2)).clamp(0.0, 1.0);
        f.wall_left = (f.wall_left * par_gain(0)).clamp(0.0, 1.0);
        f.wall_center = (f.wall_center * par_gain(1)).clamp(0.0, 1.0);
        f.wall_right = (f.wall_right * par_gain(2)).clamp(0.0, 1.0);
        Ok(f)
    }

    pub fn dump_state(&self, backend: &B) -> Result<Vec<ConvMutableState>> {
        self.layers
            .iter()
            .map(|l| backend.dump_conv_state(l))
            .collect()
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

/// Deterministic biologically-inspired Gabor / color-opponent / edge default conv filters.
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
                    // For V1 layers, mix oriented edge/color-opponent filters with Kaiming init
                    if (layer_idx == 0 || layer_idx == 3) && k == 3 {
                        let dy = ky as f32 - 1.0;
                        let dx = kx as f32 - 1.0;
                        let theta = (c_out as f32) * std::f32::consts::PI / (spec.out_c_base.max(1) as f32);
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
