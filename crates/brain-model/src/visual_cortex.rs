//! Zero-Backprop 2-D Local-Learning Spiking Visual Cortex (`DSWGT007`).
//!
//! Pure biological visual pathway (ZERO backpropagation, ZERO hardcoded aim/door/color heuristics):
//!   - Canonical `160x100` retina (exact integer 2x2 box-downsample from 16:10 `320x200`)
//!   - Pre-HUD-mask flash-immune center-surround `STBAR` keybox patches (`9` differential RGB floats)
//!   - Retinal Weber-Fechner luminance adaptation (`y >= 84` HUD masked)
//!   - Flash-immune 1-tic contrast-normalized Lucas-Kanade optical flow + looming `flow_div` (`5x9x3`)
//!   - 6 real spiking LIF convolutional layers on `ComputeBackend` (`V1->V2->IT` Ventral +
//!     `D1->MT->Parietal` Dorsal) running `DSWGT007` local unsupervised weights
//!   - Crosshair-centered multi-scale `5x9x(C_grid + 3)` visual+flow grid + `128`-dim unit `IT_VSP`

use crate::config::ScaleConfig;
use crate::vision_v7_math::{
    compute_dorsal_diff_v9, compute_flash_immune_flow_all_v, downsample_to_retina_160x100,
    extract_stbar_key_patches, weber_fechner_adapt_160x100, Dswgt007Bundle, C1_V7, C3_V7,
    FLOW_CHANNELS, FOV_A, FOV_E, GRID_A, GRID_E, RETINA_H, RETINA_W, VSP_DIM_V7,
};
use nef_core::{ComputeBackend, ConvLayerSpec, ConvMutableState, DeterministicRng, NefError, Result};
use std::path::Path;

pub const VISION_WEIGHTS_MAGIC_V7: &[u8; 8] = b"DSWGT007";
pub const DEFAULT_C_GRID: usize = 48;

/// Clean 2-D visual output from `VisualCortex` (strictly sensory representation, ZERO control logic).
#[derive(Clone, Debug)]
pub struct VisualOutput {
    /// Flat `5 x 9 x (c_grid + 3)` visual + optical-flow/looming grid feeding `EpropPolicy`.
    pub grid_flat: Vec<f32>,
    /// Number of learned visual channels per `(e, a)` cell (e.g. `48`).
    pub c_grid: usize,
    /// Unit-normalized `128`-dim `IT_VSP` vector feeding Hippocampus Voja visual loop closure.
    pub it_vsp: Vec<f32>,
    /// `5 x 9 x 3` flash-immune 1-tic optical flow `(flow_x, flow_y, flow_div)`.
    pub flow_grid: [f32; GRID_E * GRID_A * FLOW_CHANNELS],
    /// Global mean horizontal optical flow (feeds Clean LMU ch 0).
    pub global_flow_x: f32,
    /// Global mean optical looming divergence (feeds Clean LMU ch 1).
    pub global_flow_div: f32,
    /// 9 flash-immune center-surround `STBAR` keybox RGB diffs extracted pre-HUD-mask.
    pub stbar_key_patches: [f32; 9],
    /// Mean non-HUD scene luminance (strictly telemetry).
    pub brightness: f32,
}

impl Default for VisualOutput {
    fn default() -> Self {
        Self {
            grid_flat: vec![0.0; GRID_E * GRID_A * (DEFAULT_C_GRID + FLOW_CHANNELS)],
            c_grid: DEFAULT_C_GRID,
            it_vsp: vec![0.0; VSP_DIM_V7],
            flow_grid: [0.0; GRID_E * GRID_A * FLOW_CHANNELS],
            global_flow_x: 0.0,
            global_flow_div: 0.0,
            stbar_key_patches: [0.0; 9],
            brightness: 0.0,
        }
    }
}

impl VisualOutput {
    /// Compact 30-element telemetry summary for dashboard compatibility (`[5x3 flow_x, 5x3 flow_div]`
    /// coarse spatial energy + brightness/flow scalars; strictly display-only!).
    pub fn to_compact_30(&self) -> [f32; 30] {
        let mut out = [0.0_f32; 30];
        let stride = self.c_grid + FLOW_CHANNELS;
        // 0..9: mean visual activation across the 9 azimuth columns (crosshair band e=2)
        for ai in 0..GRID_A {
            let base = (2 * GRID_A + ai) * stride;
            let mut s = 0.0_f32;
            for c in 0..self.c_grid {
                if base + c < self.grid_flat.len() {
                    s += self.grid_flat[base + c];
                }
            }
            out[ai] = (s / (self.c_grid.max(1) as f32)).clamp(0.0, 1.0);
        }
        // 9..18: 9-column horizontal optical flow magnitude at crosshair band e=2
        for ai in 0..GRID_A {
            let fl = (2 * GRID_A + ai) * FLOW_CHANNELS;
            out[9 + ai] = self.flow_grid[fl].abs().clamp(0.0, 1.0);
        }
        // 18..27: 9-column optical looming divergence magnitude at crosshair band e=2
        for ai in 0..GRID_A {
            let fl = (2 * GRID_A + ai) * FLOW_CHANNELS;
            out[18 + ai] = self.flow_grid[fl + 2].abs().clamp(0.0, 1.0);
        }
        // 27..30: keycard chroma energy (Blue, Yellow, Red) from flash-immune STBAR patches
        for k in 0..3 {
            let r = self.stbar_key_patches[k * 3];
            let g = self.stbar_key_patches[k * 3 + 1];
            let b = self.stbar_key_patches[k * 3 + 2];
            out[27 + k] = (r * r + g * g + b * b).sqrt().clamp(0.0, 1.0);
        }
        out
    }
}

pub struct VisualCortex<B: ComputeBackend> {
    pub img_w: usize,
    pub img_h: usize,
    pub specs: Vec<ConvLayerSpec>,
    /// 6 spiking conv layers on `ComputeBackend`: [V1, V2, IT, D1, MT, Parietal]
    pub layers: Vec<B::ConvHandle>,

    ventral_in: B::VecBuf,
    v1_out: B::VecBuf,
    v2_out: B::VecBuf,
    it_out: B::VecBuf,

    dorsal_in: B::VecBuf,
    d1_out: B::VecBuf,
    mt_out: B::VecBuf,
    par_out: B::VecBuf,

    // Exact 1-tic raw 160x100 RGB frame pair + adapted CHW host buffers
    has_prev_frame: bool,
    prev_rgb160: Vec<u8>,
    cur_rgb160: Vec<u8>,
    prev_chw: Vec<f32>,
    cur_chw: Vec<f32>,
    dorsal_host: Vec<f32>,

    // Downloaded spiking feature maps for multi-scale 5x9 + 3x8 macular fovea pooling
    v1_host: Vec<f32>,
    v2_host: Vec<f32>,
    d1_host: Vec<f32>,
    mt_host: Vec<f32>,
    it_host: Vec<f32>,
    par_host: Vec<f32>,

    // Latest 1-tic optical flow & flash-immune STBAR key patches
    last_flow_grid: [f32; GRID_E * GRID_A * FLOW_CHANNELS],
    last_fovea_flow: [f32; FOV_E * FOV_A * FLOW_CHANNELS],
    last_global_flow_x: f32,
    last_global_flow_div: f32,
    last_stbar_keys: [f32; 9],
    last_brightness: f32,

    /// Loaded `DSWGT007` projection bundle (`w_cell`, `b_cell`, `w_vsp`), if any.
    pub dswgt007: Option<Dswgt007Bundle>,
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
        let v1_out = backend.alloc_vec(specs[0].output_vec_len())?;
        let v2_out = backend.alloc_vec(specs[1].output_vec_len())?;
        let it_out = backend.alloc_vec(specs[2].output_vec_len())?;

        let dorsal_in = backend.alloc_vec(6 * hw)?;
        let d1_out = backend.alloc_vec(specs[3].output_vec_len())?;
        let mt_out = backend.alloc_vec(specs[4].output_vec_len())?;
        let par_out = backend.alloc_vec(specs[5].output_vec_len())?;

        Ok(Self {
            img_w: cfg.img_w,
            img_h: cfg.img_h,
            v1_host: vec![0.0; specs[0].output_vec_len()],
            v2_host: vec![0.0; specs[1].output_vec_len()],
            d1_host: vec![0.0; specs[3].output_vec_len()],
            mt_host: vec![0.0; specs[4].output_vec_len()],
            it_host: vec![0.0; specs[2].output_vec_len()],
            par_host: vec![0.0; specs[5].output_vec_len()],
            specs,
            layers,
            ventral_in,
            v1_out,
            v2_out,
            it_out,
            dorsal_in,
            d1_out,
            mt_out,
            par_out,
            has_prev_frame: false,
            prev_rgb160: vec![0u8; RETINA_H * RETINA_W * 3],
            cur_rgb160: vec![0u8; RETINA_H * RETINA_W * 3],
            prev_chw: vec![0.0; 3 * RETINA_H * RETINA_W],
            cur_chw: vec![0.0; 3 * RETINA_H * RETINA_W],
            dorsal_host: vec![0.0; 6 * RETINA_H * RETINA_W],
            last_flow_grid: [0.0; GRID_E * GRID_A * FLOW_CHANNELS],
            last_fovea_flow: [0.0; FOV_E * FOV_A * FLOW_CHANNELS],
            last_global_flow_x: 0.0,
            last_global_flow_div: 0.0,
            last_stbar_keys: [0.0; 9],
            last_brightness: 0.0,
            dswgt007: None,
        })
    }

    pub fn c_grid(&self) -> usize {
        self.dswgt007
            .as_ref()
            .map(|b| b.c_grid)
            .unwrap_or(DEFAULT_C_GRID)
    }

    pub fn policy_vis_dim(&self) -> usize {
        self.dswgt007
            .as_ref()
            .map(|b| b.policy_vis_dim())
            .unwrap_or(GRID_E * GRID_A * (DEFAULT_C_GRID + FLOW_CHANNELS))
    }

    /// Clear transient 1-tic temporal frame memory on episode reset.
    pub fn reset_episode(&mut self) {
        self.has_prev_frame = false;
        self.prev_rgb160.fill(0);
        self.cur_rgb160.fill(0);
        self.prev_chw.fill(0.0);
        self.cur_chw.fill(0.0);
        self.dorsal_host.fill(0.0);
        self.last_flow_grid = [0.0; GRID_E * GRID_A * FLOW_CHANNELS];
        self.last_fovea_flow = [0.0; FOV_E * FOV_A * FLOW_CHANNELS];
        self.last_global_flow_x = 0.0;
        self.last_global_flow_div = 0.0;
        self.last_stbar_keys = [0.0; 9];
    }

    /// Load zero-backprop `DSWGT007` weights and upload all 6 conv layers to `ComputeBackend`.
    pub fn load_weights(&mut self, backend: &B, path: &Path) -> Result<()> {
        let bundle = Dswgt007Bundle::load(path)?;
        if bundle.conv_weights.len() != self.layers.len() {
            return Err(NefError::DimensionMismatch {
                expected: self.layers.len(),
                got: bundle.conv_weights.len(),
            });
        }
        for (i, (w, b)) in bundle.conv_weights.iter().enumerate() {
            let expected_w = self.specs[i].weight_len();
            let expected_b = self.specs[i].out_c_base;
            if w.len() != expected_w || b.len() != expected_b {
                return Err(NefError::DimensionMismatch {
                    expected: expected_w,
                    got: w.len(),
                });
            }
            self.layers[i] = backend.create_conv_layer(&self.specs[i], w, b)?;
        }
        self.dswgt007 = Some(bundle);
        Ok(())
    }

    /// Ingest a raw 35 Hz RGB frame (`320x200` canonical or any size):
    ///   1. Extract 9 flash-immune bezel-subtracted `STBAR` keybox RGBs BEFORE HUD mask
    ///   2. Exact integer 2x2 box-downsample to `160x100`
    ///   3. Compute 1-tic contrast-normalized flash-immune optical flow + looming `flow_div`
    ///   4. Weber-Fechner adapt + HUD mask `y >= 84` and upload Ventral `[cur]` & Dorsal `[cur, cur - prev]`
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

        // 1. Pre-HUD-mask flash-immune STBAR key patches
        self.last_stbar_keys = extract_stbar_key_patches(rgb, src_w, src_h);

        // 2. Canonical 160x100 retina
        downsample_to_retina_160x100(rgb, src_w, src_h, &mut self.cur_rgb160);
        if !self.has_prev_frame {
            self.prev_rgb160.copy_from_slice(&self.cur_rgb160);
            self.has_prev_frame = true;
        }

        // 3. Exact 1-tic flash-immune optical flow + smoothed looming divergence (wide + macular fovea)
        let is_v9 = self.dswgt007.as_ref().map(|b| b.is_v9()).unwrap_or(false);
        let (flow_grid, fovea_flow, g_fx, g_div) =
            compute_flash_immune_flow_all_v(&self.prev_rgb160, &self.cur_rgb160, is_v9);
        self.last_flow_grid = flow_grid;
        self.last_fovea_flow = fovea_flow;
        self.last_global_flow_x = g_fx;
        self.last_global_flow_div = g_div;

        // 4. Retinal Weber-Fechner dark adaptation + y >= 84 HUD mask on exact 1-tic pair
        let _prev_luma = weber_fechner_adapt_160x100(&self.prev_rgb160, &mut self.prev_chw);
        self.last_brightness = weber_fechner_adapt_160x100(&self.cur_rgb160, &mut self.cur_chw);

        const CH3: usize = 3 * RETINA_H * RETINA_W;
        self.dorsal_host[0..CH3].copy_from_slice(&self.cur_chw);
        if is_v9 {
            compute_dorsal_diff_v9(&self.prev_chw, &self.cur_chw, &mut self.dorsal_host[CH3..]);
        } else {
            for i in 0..CH3 {
                self.dorsal_host[CH3 + i] = self.cur_chw[i] - self.prev_chw[i];
            }
        }

        // Advance 1-tic frame buffer for the next 35 Hz tic
        self.prev_rgb160.copy_from_slice(&self.cur_rgb160);

        backend.upload_vec(&mut self.ventral_in, &self.cur_chw)?;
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

    /// Read out spiking V1/V2/D1/MT/IT/Parietal maps into wide `5x9` + macular fovea `3x8` + `128`-dim `IT_VSP`.
    pub fn readout(&mut self, backend: &B) -> Result<VisualOutput> {
        backend.download_vec(&self.v1_out, &mut self.v1_host)?;
        backend.download_vec(&self.d1_out, &mut self.d1_host)?;
        backend.download_vec(&self.it_out, &mut self.it_host)?;
        backend.download_vec(&self.par_out, &mut self.par_host)?;

        if let Some(ref bundle) = self.dswgt007 {
            if bundle.has_fovea() || bundle.is_v9() {
                backend.download_vec(&self.v2_out, &mut self.v2_host)?;
                backend.download_vec(&self.mt_out, &mut self.mt_host)?;
            }
            let (grid_flat, it_vsp) = bundle.project_grid_and_vsp(
                &self.v1_host,
                &self.d1_host,
                &self.v2_host,
                &self.mt_host,
                &self.it_host,
                &self.par_host,
                &self.last_flow_grid,
                &self.last_fovea_flow,
            );
            return Ok(VisualOutput {
                grid_flat,
                c_grid: bundle.c_grid,
                it_vsp,
                flow_grid: self.last_flow_grid,
                global_flow_x: self.last_global_flow_x,
                global_flow_div: self.last_global_flow_div,
                stbar_key_patches: self.last_stbar_keys,
                brightness: self.last_brightness,
            });
        }

        // Untrained fallback (used only in standalone unit tests when no DSWGT007 file is loaded):
        // pool spiking IT/Parietal/V1/D1 channel energies onto 5 x 9 x (DEFAULT_C_GRID + 3) cleanly.
        let c_grid = DEFAULT_C_GRID;
        let out_ch = c_grid + FLOW_CHANNELS;
        let mut grid_flat = vec![0.0_f32; GRID_E * GRID_A * out_ch];
        let mut it_vsp = vec![0.0_f32; VSP_DIM_V7];
        const IH: usize = 13;
        const IW: usize = 20;
        const IHW: usize = IH * IW;

        let mut vsp_norm_sq = 0.0_f32;
        for d in 0..VSP_DIM_V7 {
            let c = d % C3_V7;
            let base = c * IHW;
            let mut s = 0.0_f32;
            for i in 0..IHW {
                s += self.it_host[base + i];
            }
            let v = s / (IHW as f32);
            it_vsp[d] = v;
            vsp_norm_sq += v * v;
        }
        let inv_n = 1.0 / vsp_norm_sq.sqrt().max(1e-5);
        for v in &mut it_vsp {
            *v *= inv_n;
        }

        for ei in 0..GRID_E {
            let y0 = (ei * 11) / GRID_E;
            let y1 = (((ei + 1) * 11) / GRID_E).max(y0 + 1).min(IH);
            for ai in 0..GRID_A {
                let x0 = (ai * IW) / GRID_A;
                let x1 = (((ai + 1) * IW) / GRID_A).max(x0 + 1).min(IW);
                let cnt = ((y1 - y0) * (x1 - x0)).max(1) as f32;
                let cell_idx = ei * GRID_A + ai;
                let dst = cell_idx * out_ch;
                for k in 0..c_grid {
                    let c = (k * C3_V7) / c_grid;
                    let base = c * IHW;
                    let mut acc = 0.0_f32;
                    for y in y0..y1 {
                        for x in x0..x1 {
                            acc += 0.5 * (self.it_host[base + y * IW + x] + self.par_host[base + y * IW + x]);
                        }
                    }
                    grid_flat[dst + k] = (acc / cnt).clamp(0.0, 2.0);
                }
                let fl = cell_idx * FLOW_CHANNELS;
                grid_flat[dst + c_grid] = self.last_flow_grid[fl];
                grid_flat[dst + c_grid + 1] = self.last_flow_grid[fl + 1];
                grid_flat[dst + c_grid + 2] = self.last_flow_grid[fl + 2];
            }
        }

        Ok(VisualOutput {
            grid_flat,
            c_grid,
            it_vsp,
            flow_grid: self.last_flow_grid,
            global_flow_x: self.last_global_flow_x,
            global_flow_div: self.last_global_flow_div,
            stbar_key_patches: self.last_stbar_keys,
            brightness: self.last_brightness,
        })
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

    pub fn dump_prev_rgb_f32(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.prev_rgb160.len() + 1);
        out.push(if self.has_prev_frame { 1.0 } else { 0.0 });
        for &b in &self.prev_rgb160 {
            out.push(b as f32);
        }
        out
    }

    pub fn load_prev_rgb_f32(&mut self, data: &[f32]) {
        if data.len() == self.prev_rgb160.len() + 1 {
            self.has_prev_frame = data[0] > 0.5;
            for (dst, &src) in self.prev_rgb160.iter_mut().zip(data[1..].iter()) {
                *dst = src.clamp(0.0, 255.0).round() as u8;
            }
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
    let _ = C1_V7;
    (w, bias)
}
