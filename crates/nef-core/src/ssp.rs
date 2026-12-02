//! Spatial Semantic Pointer (SSP) algebra and Vector Symbolic Architecture (VSA).
//!
//! Uses conjugate-symmetric unitary Fourier phases so fractional powers `X^x * Y^y`
//! are exact, real-valued, norm-preserving, and computable in `O(D log D)` via FFT.

use crate::rng::DeterministicRng;
use rustfft::{num_complex::Complex, FftPlanner};
use std::collections::HashMap;
use std::f32::consts::PI;

/// Reference CPU circular convolution matching `nengo.networks.circularconvolution.circconv`.
pub fn circconv_reference(a: &[f32], b: &[f32], invert_a: bool, invert_b: bool) -> Vec<f32> {
    assert_eq!(a.len(), b.len());
    let d = a.len();
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(d);
    let ifft = planner.plan_fft_inverse(d);

    let mut fa: Vec<Complex<f32>> = a.iter().map(|&v| Complex::new(v, 0.0)).collect();
    let mut fb: Vec<Complex<f32>> = b.iter().map(|&v| Complex::new(v, 0.0)).collect();
    fft.process(&mut fa);
    fft.process(&mut fb);

    let inv_d = 1.0 / (d as f32);
    for i in 0..d {
        let ca = if invert_a { fa[i].conj() } else { fa[i] };
        let cb = if invert_b { fb[i].conj() } else { fb[i] };
        fa[i] = ca * cb;
    }
    ifft.process(&mut fa);
    fa.into_iter().map(|c| c.re * inv_d).collect()
}

/// Generate a random unitary semantic pointer of dimension `d` (unit-magnitude spectrum,
/// real in spatial domain, unit L2 norm).
pub fn random_unitary_sp(d: usize, rng: &mut DeterministicRng) -> Vec<f32> {
    let phases = random_unitary_phases(d, rng);
    unitary_from_phases(&phases)
}

/// Generate conjugate-symmetric Fourier phases in `[-pi, pi)` for a real unitary vector.
pub fn random_unitary_phases(d: usize, rng: &mut DeterministicRng) -> Vec<f32> {
    let mut phases = vec![0.0_f32; d];
    let half = d / 2;
    phases[0] = 0.0;
    for k in 1..half {
        let p = rng.uniform_range(-PI, PI);
        phases[k] = p;
        phases[d - k] = -p;
    }
    if d.is_multiple_of(2) {
        phases[half] = 0.0;
    } else if half > 0 {
        let p = rng.uniform_range(-PI, PI);
        phases[half] = p;
        phases[d - half] = -p;
    }
    phases
}

/// Convert conjugate-symmetric Fourier phases to a real spatial vector via IFFT.
pub fn unitary_from_phases(phases: &[f32]) -> Vec<f32> {
    let d = phases.len();
    let mut planner = FftPlanner::<f32>::new();
    let ifft = planner.plan_fft_inverse(d);
    let mut buf: Vec<Complex<f32>> = phases
        .iter()
        .map(|&p| Complex::new(p.cos(), p.sin()))
        .collect();
    ifft.process(&mut buf);
    let inv_d = 1.0 / (d as f32);
    let mut out: Vec<f32> = buf.into_iter().map(|c| c.re * inv_d).collect();
    // Normalize to exact unit L2 norm (IFFT of unit-modulus spectrum has L2 norm 1/sqrt(D))
    let norm = out.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    for v in &mut out {
        *v /= norm;
    }
    out
}

/// Cosine similarity / dot product of two semantic pointers.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Normalize a vector in-place to unit L2 norm (no-op if near zero).
pub fn normalize_in_place(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-8 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

/// Continuous 2-D Spatial Semantic Pointer encoder/decoder.
///
/// Represents continuous 2-D DOOM coordinates `(x, y)` as
/// `S(x, y) = IFFT(exp(i * (x / length_scale * theta_x + y / length_scale * theta_y)))`.
pub struct SspSpace {
    pub dim: usize,
    pub length_scale: f32,
    pub theta_x: Vec<f32>,
    pub theta_y: Vec<f32>,
    fft: std::sync::Arc<dyn rustfft::Fft<f32>>,
    ifft: std::sync::Arc<dyn rustfft::Fft<f32>>,
}

impl SspSpace {
    pub fn new(dim: usize, length_scale: f32, seed: u64) -> Self {
        assert!(dim >= 16 && dim.is_power_of_two(), "SSP dim must be a power of 2 >= 16");
        let mut rng = DeterministicRng::from_seed(seed);
        let theta_x = random_unitary_phases(dim, &mut rng);
        let theta_y = random_unitary_phases(dim, &mut rng);
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(dim);
        let ifft = planner.plan_fft_inverse(dim);
        Self {
            dim,
            length_scale: length_scale.max(1e-4),
            theta_x,
            theta_y,
            fft,
            ifft,
        }
    }

    /// Encode continuous 2-D coordinates `(x, y)` into a unit-norm `D`-dimensional SSP.
    pub fn encode(&self, x: f32, y: f32) -> Vec<f32> {
        let sx = x / self.length_scale;
        let sy = y / self.length_scale;
        let mut buf = Vec::with_capacity(self.dim);
        for k in 0..self.dim {
            let phase = sx * self.theta_x[k] + sy * self.theta_y[k];
            buf.push(Complex::new(phase.cos(), phase.sin()));
        }
        self.ifft.process(&mut buf);
        // `rustfft` IFFT is unnormalized: `a = IFFT(F) / D` has `|FFT(a)[k]| = 1`
        // and by Parseval's theorem `||a||_2 = 1.0` (exact unitary SSP!).
        let inv_d = 1.0 / (self.dim as f32);
        buf.into_iter().map(|c| c.re * inv_d).collect()
    }

    /// Evaluate the similarity of a spatial SSP memory vector across an `R x R` 2-D grid
    /// spanning `[x_min, x_max] x [y_min, y_max]`.
    ///
    /// Uses Parseval's theorem in the Fourier domain (`dot(m, S(x,y)) = Re(sum M_k * e^{-i phi_k}) / sqrt(D)`)
    /// so querying a 64x64 heatmap even at `D = 65,536` takes only a few milliseconds on CPU!
    pub fn decode_heatmap(
        &self,
        memory_ssp: &[f32],
        bounds: (f32, f32, f32, f32),
        grid_res: usize,
    ) -> Vec<f32> {
        assert_eq!(memory_ssp.len(), self.dim);
        let (x_min, x_max, y_min, y_max) = bounds;

        // Forward FFT of memory vector (once!)
        let mut mem_f: Vec<Complex<f32>> = memory_ssp.iter().map(|&v| Complex::new(v, 0.0)).collect();
        self.fft.process(&mut mem_f);

        // Precompute conjugate frequency components for k = 0..=D/2 (real symmetry halves work!)
        let half = self.dim / 2;
        let inv_d = 1.0 / (self.dim as f32);

        // Precompute x-axis and y-axis complex exponentials for each grid coordinate
        let xs: Vec<f32> = (0..grid_res)
            .map(|ix| {
                let t = if grid_res > 1 {
                    ix as f32 / (grid_res - 1) as f32
                } else {
                    0.5
                };
                (x_min + t * (x_max - x_min)) / self.length_scale
            })
            .collect();
        let ys: Vec<f32> = (0..grid_res)
            .map(|iy| {
                let t = if grid_res > 1 {
                    iy as f32 / (grid_res - 1) as f32
                } else {
                    0.5
                };
                (y_min + t * (y_max - y_min)) / self.length_scale
            })
            .collect();

        // Subsample frequencies when D is huge (>4096) for sub-10ms 35Hz live heatmap rendering,
        // while still using all frequencies for D <= 4096.
        let k_stride = (half / 2048).max(1);
        let weight_correction = k_stride as f32;

        let mut heatmap = vec![0.0_f32; grid_res * grid_res];
        for (iy, &sy) in ys.iter().enumerate() {
            // Combine M_k * exp(-i * sy * theta_y[k]) for this row
            let mut row_re = Vec::with_capacity(half / k_stride + 2);
            let mut row_im = Vec::with_capacity(half / k_stride + 2);
            let mut row_tx = Vec::with_capacity(half / k_stride + 2);

            // DC term (k = 0, weight 1)
            row_re.push(mem_f[0].re);
            row_im.push(0.0);
            row_tx.push(0.0);

            let mut k = 1;
            while k < half {
                let py = sy * self.theta_y[k];
                let (sin_y, cos_y) = py.sin_cos();
                // M_k * exp(-i py)
                let mr = mem_f[k].re;
                let mi = mem_f[k].im;
                let re = (mr * cos_y + mi * sin_y) * 2.0 * weight_correction;
                let im = (mi * cos_y - mr * sin_y) * 2.0 * weight_correction;
                row_re.push(re);
                row_im.push(im);
                row_tx.push(self.theta_x[k]);
                k += k_stride;
            }

            // Nyquist term (k = half, weight 1)
            if self.dim.is_multiple_of(2) {
                row_re.push(mem_f[half].re);
                row_im.push(0.0);
                row_tx.push(0.0);
            }

            for (ix, &sx) in xs.iter().enumerate() {
                let mut acc = 0.0_f32;
                for j in 0..row_re.len() {
                    let px = sx * row_tx[j];
                    let (sin_x, cos_x) = px.sin_cos();
                    acc += row_re[j] * cos_x + row_im[j] * sin_x;
                }
                heatmap[iy * grid_res + ix] = acc * inv_d;
            }
        }
        heatmap
    }

    /// Unbind a semantic tag vector `tag` from a bundled SSP memory `memory` (`memory ⊛ tag^-1`).
    pub fn unbind(&self, memory: &[f32], tag: &[f32]) -> Vec<f32> {
        circconv_reference(memory, tag, false, true)
    }

    /// Bind two semantic pointers (`a ⊛ b`).
    pub fn bind(&self, a: &[f32], b: &[f32]) -> Vec<f32> {
        circconv_reference(a, b, false, false)
    }
}

/// Named vocabulary of deterministic unitary Semantic Pointers.
pub struct Vocabulary {
    pub dim: usize,
    vectors: HashMap<String, Vec<f32>>,
    rng: DeterministicRng,
}

impl Vocabulary {
    pub fn new(dim: usize, seed: u64) -> Self {
        Self {
            dim,
            vectors: HashMap::new(),
            rng: DeterministicRng::from_seed(seed),
        }
    }

    pub fn add(&mut self, name: &str) -> &[f32] {
        if !self.vectors.contains_key(name) {
            let v = random_unitary_sp(self.dim, &mut self.rng);
            self.vectors.insert(name.to_string(), v);
        }
        &self.vectors[name]
    }

    pub fn get(&self, name: &str) -> Option<&[f32]> {
        self.vectors.get(name).map(|v| v.as_slice())
    }

    /// Find the closest vocabulary item by dot product.
    pub fn cleanup(&self, query: &[f32]) -> Option<(&str, f32)> {
        self.vectors
            .iter()
            .map(|(k, v)| (k.as_str(), dot(query, v)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssp_bind_unbind_recovers_location() {
        let ssp = SspSpace::new(256, 1.0, 7);
        let mut vocab = Vocabulary::new(256, 99);
        let medkit = vocab.add("MEDKIT").to_vec();
        let wall = vocab.add("WALL").to_vec();

        let p_med = ssp.encode(2.5, -1.5);
        let p_wall = ssp.encode(-3.0, 2.0);

        // Bundle MEDKIT@(2.5,-1.5) + WALL@(-3.0,2.0)
        let b1 = ssp.bind(&medkit, &p_med);
        let b2 = ssp.bind(&wall, &p_wall);
        let mem: Vec<f32> = b1.iter().zip(b2.iter()).map(|(a, b)| a + b).collect();

        // Query where MEDKIT is
        let queried = ssp.unbind(&mem, &medkit);
        let sim_true = dot(&queried, &p_med);
        let sim_wrong = dot(&queried, &p_wall);
        assert!(
            sim_true > 0.7 && sim_wrong.abs() < 0.25,
            "sim_true={sim_true}, sim_wrong={sim_wrong}"
        );

        // Verify heatmap peaks near (2.5, -1.5)
        let res = 33;
        let hm = ssp.decode_heatmap(&queried, (-4.0, 4.0, -4.0, 4.0), res);
        let (best_idx, _) = hm
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        let best_ix = best_idx % res;
        let best_iy = best_idx / res;
        let est_x = -4.0 + 8.0 * (best_ix as f32) / ((res - 1) as f32);
        let est_y = -4.0 + 8.0 * (best_iy as f32) / ((res - 1) as f32);
        assert!(
            (est_x - 2.5).abs() <= 0.35 && (est_y - (-1.5)).abs() <= 0.35,
            "peak at ({est_x}, {est_y}), expected (2.5, -1.5)"
        );
    }
}
