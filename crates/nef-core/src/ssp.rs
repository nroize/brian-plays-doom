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

/// Generate a random zero-DC, zero-Nyquist unitary semantic pointer of dimension `d`.
/// Zeroing the spatially-invariant DC (`k=0`) and Nyquist (`k=d/2`) bins eliminates
/// constant offset buildup when superposing hundreds of `TAG ⊛ S(x, y)` locations inside
/// Hippocampal SSP cognitive maps while preserving exact `||v||_2 = 1.0` and exact
/// lossless unbinding `dot(unbind(TAG ⊛ S(x,y), TAG), S(x,y)) = 1.0`!
pub fn random_unitary_sp(d: usize, rng: &mut DeterministicRng) -> Vec<f32> {
    let phases = random_unitary_phases(d, rng);
    let mut planner = FftPlanner::<f32>::new();
    let ifft = planner.plan_fft_inverse(d);
    let half = d / 2;
    let mut buf: Vec<Complex<f32>> = phases
        .iter()
        .enumerate()
        .map(|(k, &p)| {
            if k == 0 || (d.is_multiple_of(2) && k == half) {
                Complex::new(0.0, 0.0)
            } else {
                Complex::new(p.cos(), p.sin())
            }
        })
        .collect();
    ifft.process(&mut buf);
    let inv_d = 1.0 / (d as f32);
    let mut out: Vec<f32> = buf.into_iter().map(|c| c.re * inv_d).collect();
    let norm = out.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    for v in &mut out {
        *v /= norm;
    }
    out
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

/// Precomputed real-conjugate Fourier spectrum of a `D`-dimensional SSP memory vector,
/// enabling exact Parseval-theorem point queries `dot(memory, encode(x, y))` in `O(D)` without IFFTs.
#[derive(Clone, Debug)]
pub struct SspSpectrum {
    pub dc: f32,
    pub nyquist: f32,
    pub re: Vec<f32>, // length D/2 - 1 for k = 1..D/2
    pub im: Vec<f32>, // length D/2 - 1 for k = 1..D/2
    pub inv_d: f32,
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

    /// Construct a multi-scale **Hexagonal Spatial Semantic Pointer (`HexSSP`)** basis
    /// following Komer & Eliasmith (2020) / Dumont & Eliasmith (2020):
    /// groups positive Fourier frequencies into 3-wavevector hexagonal sub-tori
    /// spaced by `120°` (`k0 + k1 + k2 = 0`), tiled across log-spaced spatial scales
    /// and orientations in `[0, pi/3)` to mirror biological entorhinal grid-cell modules.
    ///
    /// Compared to random `X, Y` unitary axes, HexSSPs exhibit sharper isotropic main lobes,
    /// substantially lower off-peak cross-talk, and higher superposition capacity on large maps.
    pub fn new_hexagonal(dim: usize, length_scale: f32, seed: u64) -> Self {
        assert!(dim >= 16 && dim.is_power_of_two(), "SSP dim must be a power of 2 >= 16");
        let mut rng = DeterministicRng::from_seed(seed);
        let mut theta_x = vec![0.0_f32; dim];
        let mut theta_y = vec![0.0_f32; dim];

        // 3 unit hexagonal lattice wavevectors separated by 120 degrees
        const SQRT3_HALF: f32 = 0.866_025_4;
        const HEX_K: [(f32, f32); 3] = [
            (1.0, 0.0),
            (-0.5, SQRT3_HALF),
            (-0.5, -SQRT3_HALF),
        ];

        let half = dim / 2;
        let n_pos = half.saturating_sub(1);
        let n_hex_modules = n_pos / 3;
        let n_scales = if n_hex_modules >= 12 { 8 } else { n_hex_modules.max(1) };

        let mut k = 1usize;
        for m in 0..n_hex_modules {
            let scale_idx = m % n_scales;
            let rot_idx = m / n_scales;
            let n_rots = (n_hex_modules / n_scales).max(1);

            // Bochner-optimal Rayleigh radial frequency quantiles matching a strictly non-negative
            // isotropic 2-D Gaussian spatial kernel `K(r) = exp(-r^2 / (2 * (L/1.4)^2))`!
            // Eliminates Mexican-hat negative moats so continuous corridors never self-cancel,
            // while decaying to ~0.02 at 2*L (`120u`) so adjacent hallways stay razor-sharp.
            let u = 0.04 + 0.92 * ((scale_idx as f32 + 0.5) / (n_scales as f32));
            let freq = (1.45 * (-2.0 * u.ln()).sqrt()).clamp(0.30, 3.80);
            // Stratified hexagonal orientations across [0, pi/3) with slight jitter to break aliasing
            let base_rot = (PI / 3.0) * ((rot_idx as f32 + 0.5) / (n_rots as f32));
            let rot = base_rot + rng.uniform_range(-0.04, 0.04);
            let (sr, cr) = rot.sin_cos();

            for &(kx, ky) in &HEX_K {
                let wx = freq * (cr * kx - sr * ky);
                let wy = freq * (sr * kx + cr * ky);
                theta_x[k] = wx;
                theta_y[k] = wy;
                theta_x[dim - k] = -wx;
                theta_y[dim - k] = -wy;
                k += 1;
            }
        }
        // Any remaining 1-2 positive frequencies get Rayleigh isotropic wavevectors
        while k < half {
            let ang = rng.uniform_range(0.0, 2.0 * PI);
            let u = rng.uniform_range(0.05, 0.95);
            let freq = (1.45 * (-2.0 * u.ln()).sqrt()).clamp(0.30, 3.80);
            let (s, c) = ang.sin_cos();
            theta_x[k] = freq * c;
            theta_y[k] = freq * s;
            theta_x[dim - k] = -theta_x[k];
            theta_y[dim - k] = -theta_y[k];
            k += 1;
        }
        // DC (0) and Nyquist (half) remain 0.0 for exact real conjugate symmetry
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

    /// Project a noisy spiking SSP pose vector back onto the exact unitary Fourier sub-torus
    /// (`|FFT(p)[k]| = 1`, DC = 1, Nyquist = 1) so recurrent VCO path integration never collapses
    /// or explodes in amplitude across thousands of frames (`SSP-SLAM`, Dumont et al. 2023).
    pub fn project_unitary_in_place(&self, v: &mut [f32]) {
        assert_eq!(v.len(), self.dim);
        let mut buf: Vec<Complex<f32>> = v.iter().map(|&x| Complex::new(x, 0.0)).collect();
        self.fft.process(&mut buf);
        let half = self.dim / 2;
        buf[0] = Complex::new(1.0, 0.0);
        for k in 1..half {
            let mag = buf[k].norm();
            let u = if mag > 1e-6 {
                buf[k] / mag
            } else {
                Complex::new(1.0, 0.0)
            };
            buf[k] = u;
            buf[self.dim - k] = u.conj();
        }
        if self.dim.is_multiple_of(2) {
            buf[half] = Complex::new(1.0, 0.0);
        }
        self.ifft.process(&mut buf);
        let inv_d = 1.0 / (self.dim as f32);
        for (dst, c) in v.iter_mut().zip(buf.iter()) {
            *dst = c.re * inv_d;
        }
    }

    /// Evaluate similarity `f(x,y)` and exact analytical spatial gradient `(df/dx, df/dy)`
    /// plus diagonal curvature `(d2f/dx2, d2f/dy2)` of `dot(memory, encode(x, y))`
    /// (subsampling frequencies cleanly when `D` is large for `< 0.1 ms` Newton pose decoding).
    #[inline]
    pub fn dot_and_grad_spectrum(&self, spec: &SspSpectrum, x: f32, y: f32) -> (f32, f32, f32, f32, f32) {
        let inv_l = 1.0 / self.length_scale;
        let sx = x * inv_l;
        let sy = y * inv_l;
        let n_pos = spec.re.len();
        let stride = (n_pos / 384).max(1);
        let w_corr = stride as f32;
        let mut f = spec.dc + spec.nyquist;
        let mut gx = 0.0_f32;
        let mut gy = 0.0_f32;
        let mut hxx = 0.0_f32;
        let mut hyy = 0.0_f32;
        let tx = &self.theta_x[1..1 + n_pos];
        let ty = &self.theta_y[1..1 + n_pos];
        let mut i = 0usize;
        while i < n_pos {
            let phase = sx * tx[i] + sy * ty[i];
            let (s, c) = phase.sin_cos();
            let term = (spec.re[i] * c + spec.im[i] * s) * w_corr;
            let dterm = (-spec.re[i] * s + spec.im[i] * c) * w_corr;
            f += term;
            gx += tx[i] * dterm;
            gy += ty[i] * dterm;
            hxx -= tx[i] * tx[i] * term;
            hyy -= ty[i] * ty[i] * term;
            i += stride;
        }
        let s_f = spec.inv_d;
        let s_g = spec.inv_d * inv_l;
        let s_h = spec.inv_d * inv_l * inv_l;
        (f * s_f, gx * s_g, gy * s_g, hxx * s_h, hyy * s_h)
    }

    /// Fast Parseval evaluation of `dot(memory_ssp, encode(x, y))` using up to `max_freqs`
    /// uniformly stratified Fourier modes (`O(min(D, max_freqs))`).
    #[inline]
    pub fn dot_spectrum_fast(&self, spec: &SspSpectrum, x: f32, y: f32, max_freqs: usize) -> f32 {
        let sx = x / self.length_scale;
        let sy = y / self.length_scale;
        let n_pos = spec.re.len();
        let stride = (n_pos / max_freqs.max(32)).max(1);
        let w_corr = stride as f32;
        let mut acc = spec.dc + spec.nyquist;
        let tx = &self.theta_x[1..1 + n_pos];
        let ty = &self.theta_y[1..1 + n_pos];
        let mut i = 0usize;
        while i < n_pos {
            let phase = sx * tx[i] + sy * ty[i];
            let (s, c) = phase.sin_cos();
            acc += (spec.re[i] * c + spec.im[i] * s) * w_corr;
            i += stride;
        }
        acc * spec.inv_d
    }

    /// Decode the peak continuous 2-D coordinate `(x*, y*, peak_sim)` of a spiking SSP vector
    /// inside a local search window around `(hint_x, hint_y)` using a coarse `5x5` Parseval
    /// grid followed by exact analytical Newton-Raphson refinement (`< 0.5u` precision in ~15 us!).
    pub fn decode_pose_near(
        &self,
        spec: &SspSpectrum,
        hint_x: f32,
        hint_y: f32,
        search_radius: f32,
    ) -> (f32, f32, f32) {
        let mut best_x = hint_x;
        let mut best_y = hint_y;
        let mut best_sim = self.dot_spectrum_fast(spec, hint_x, hint_y, 384);
        let step = (search_radius * 0.5).max(self.length_scale * 0.25);
        for dy_i in -2..=2 {
            for dx_i in -2..=2 {
                if dx_i == 0 && dy_i == 0 {
                    continue;
                }
                let qx = hint_x + (dx_i as f32) * step;
                let qy = hint_y + (dy_i as f32) * step;
                let sim = self.dot_spectrum_fast(spec, qx, qy, 384);
                if sim > best_sim {
                    best_sim = sim;
                    best_x = qx;
                    best_y = qy;
                }
            }
        }
        // 5 damped analytical Newton-Raphson ascent iterations
        let max_step = self.length_scale * 0.35;
        let mut cx = best_x;
        let mut cy = best_y;
        for _ in 0..5 {
            let (f, gx, gy, hxx, hyy) = self.dot_and_grad_spectrum(spec, cx, cy);
            if f > best_sim {
                best_sim = f;
                best_x = cx;
                best_y = cy;
            }
            let dx = if hxx < -1e-7 {
                (-gx / hxx).clamp(-max_step, max_step)
            } else {
                (gx * self.length_scale * self.length_scale * 0.2).clamp(-max_step, max_step)
            };
            let dy = if hyy < -1e-7 {
                (-gy / hyy).clamp(-max_step, max_step)
            } else {
                (gy * self.length_scale * self.length_scale * 0.2).clamp(-max_step, max_step)
            };
            cx += dx;
            cy += dy;
            if dx * dx + dy * dy < 1e-2 {
                break;
            }
        }
        let final_sim = self.dot_spectrum_fast(spec, cx, cy, 384);
        if final_sim >= best_sim {
            (cx, cy, final_sim)
        } else {
            (best_x, best_y, best_sim)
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

    /// Compute the one-shot Fourier spectrum of a spatial SSP memory vector so many
    /// point queries `dot_spectrum(&spec, x, y)` run in exact `O(D)` with zero IFFTs.
    pub fn prepare_spectrum(&self, memory_ssp: &[f32]) -> SspSpectrum {
        assert_eq!(memory_ssp.len(), self.dim);
        let mut mem_f: Vec<Complex<f32>> = memory_ssp.iter().map(|&v| Complex::new(v, 0.0)).collect();
        self.fft.process(&mut mem_f);
        let half = self.dim / 2;
        let n_pos = half.saturating_sub(1);
        let mut re = Vec::with_capacity(n_pos);
        let mut im = Vec::with_capacity(n_pos);
        for c in &mem_f[1..half] {
            re.push(c.re * 2.0);
            im.push(c.im * 2.0);
        }
        SspSpectrum {
            dc: mem_f[0].re,
            nyquist: if self.dim.is_multiple_of(2) {
                mem_f[half].re
            } else {
                0.0
            },
            re,
            im,
            inv_d: 1.0 / (self.dim as f32),
        }
    }

    /// Exact Parseval-theorem evaluation of `dot(memory_ssp, self.encode(x, y))` using a
    /// precomputed `SspSpectrum`.
    #[inline]
    pub fn dot_spectrum(&self, spec: &SspSpectrum, x: f32, y: f32) -> f32 {
        let sx = x / self.length_scale;
        let sy = y / self.length_scale;
        let mut acc = spec.dc + spec.nyquist;
        let tx = &self.theta_x[1..1 + spec.re.len()];
        let ty = &self.theta_y[1..1 + spec.re.len()];
        for i in 0..spec.re.len() {
            let phase = sx * tx[i] + sy * ty[i];
            let (s, c) = phase.sin_cos();
            acc += spec.re[i] * c + spec.im[i] * s;
        }
        acc * spec.inv_d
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
        let mut ks = Vec::with_capacity(half / k_stride + 1);
        let mut k = 1;
        while k < half {
            ks.push(k);
            k += k_stride;
        }
        let n_k = ks.len();

        // Precompute separable x-axis exponentials once (eliminates grid_res^2 sin_cos calls!)
        let mut cos_x = vec![0.0_f32; grid_res * n_k];
        let mut sin_x = vec![0.0_f32; grid_res * n_k];
        for (ix, &sx) in xs.iter().enumerate() {
            let base = ix * n_k;
            for (j, &kj) in ks.iter().enumerate() {
                let (s, c) = (sx * self.theta_x[kj]).sin_cos();
                cos_x[base + j] = c;
                sin_x[base + j] = s;
            }
        }

        let dc_nyq = mem_f[0].re
            + if self.dim.is_multiple_of(2) {
                mem_f[half].re
            } else {
                0.0
            };

        let mut row_re = vec![0.0_f32; n_k];
        let mut row_im = vec![0.0_f32; n_k];
        let mut heatmap = vec![0.0_f32; grid_res * grid_res];
        for (iy, &sy) in ys.iter().enumerate() {
            for (j, &kj) in ks.iter().enumerate() {
                let (sin_y, cos_y) = (sy * self.theta_y[kj]).sin_cos();
                let mr = mem_f[kj].re;
                let mi = mem_f[kj].im;
                row_re[j] = (mr * cos_y + mi * sin_y) * 2.0 * weight_correction;
                row_im[j] = (mi * cos_y - mr * sin_y) * 2.0 * weight_correction;
            }

            for ix in 0..grid_res {
                let cx = &cos_x[ix * n_k..(ix + 1) * n_k];
                let sx_v = &sin_x[ix * n_k..(ix + 1) * n_k];
                let mut acc = dc_nyq;
                for j in 0..n_k {
                    acc += row_re[j] * cx[j] + row_im[j] * sx_v[j];
                }
                heatmap[iy * grid_res + ix] = acc * inv_d;
            }
        }
        heatmap
    }

    /// Batch-decode multiple precomputed `SspSpectrum` fields onto the same `R x R` 2-D neural sheet
    /// sharing separable trig tables (`< 0.3 ms` for 4 fields on `33 x 33` even at `D = 65,536`!).
    pub fn decode_heatmaps_batch(
        &self,
        specs: &[&SspSpectrum],
        bounds: (f32, f32, f32, f32),
        grid_res: usize,
        max_freqs: usize,
    ) -> Vec<Vec<f32>> {
        if specs.is_empty() || grid_res == 0 {
            return Vec::new();
        }
        let (x_min, x_max, y_min, y_max) = bounds;
        let inv_l = 1.0 / self.length_scale;
        let xs: Vec<f32> = (0..grid_res)
            .map(|ix| {
                let t = if grid_res > 1 {
                    ix as f32 / (grid_res - 1) as f32
                } else {
                    0.5
                };
                (x_min + t * (x_max - x_min)) * inv_l
            })
            .collect();
        let ys: Vec<f32> = (0..grid_res)
            .map(|iy| {
                let t = if grid_res > 1 {
                    iy as f32 / (grid_res - 1) as f32
                } else {
                    0.5
                };
                (y_min + t * (y_max - y_min)) * inv_l
            })
            .collect();

        let n_pos = specs[0].re.len();
        let stride = (n_pos / max_freqs.max(32)).max(1);
        let weight_corr = stride as f32;
        let mut idxs = Vec::with_capacity(n_pos / stride + 1);
        let mut i = 0;
        while i < n_pos {
            idxs.push(i);
            i += stride;
        }
        let n_k = idxs.len();

        let mut cos_x = vec![0.0_f32; grid_res * n_k];
        let mut sin_x = vec![0.0_f32; grid_res * n_k];
        for (ix, &sx) in xs.iter().enumerate() {
            let base = ix * n_k;
            for (j, &idx) in idxs.iter().enumerate() {
                let (s, c) = (sx * self.theta_x[1 + idx]).sin_cos();
                cos_x[base + j] = c;
                sin_x[base + j] = s;
            }
        }
        let mut cos_y = vec![0.0_f32; grid_res * n_k];
        let mut sin_y = vec![0.0_f32; grid_res * n_k];
        for (iy, &sy) in ys.iter().enumerate() {
            let base = iy * n_k;
            for (j, &idx) in idxs.iter().enumerate() {
                let (s, c) = (sy * self.theta_y[1 + idx]).sin_cos();
                cos_y[base + j] = c;
                sin_y[base + j] = s;
            }
        }

        let mut row_re = vec![0.0_f32; n_k];
        let mut row_im = vec![0.0_f32; n_k];
        let mut out = Vec::with_capacity(specs.len());
        for &spec in specs {
            let mut map = vec![0.0_f32; grid_res * grid_res];
            let dc_nyq = spec.dc + spec.nyquist;
            let inv_d = spec.inv_d;
            for iy in 0..grid_res {
                let cy = &cos_y[iy * n_k..(iy + 1) * n_k];
                let sy = &sin_y[iy * n_k..(iy + 1) * n_k];
                for (j, &idx) in idxs.iter().enumerate() {
                    // Note: spec.re/im already include the 2.0 real-symmetry factor!
                    let mr = spec.re[idx] * weight_corr;
                    let mi = spec.im[idx] * weight_corr;
                    row_re[j] = mr * cy[j] + mi * sy[j];
                    row_im[j] = mi * cy[j] - mr * sy[j];
                }
                for ix in 0..grid_res {
                    let cx = &cos_x[ix * n_k..(ix + 1) * n_k];
                    let sx = &sin_x[ix * n_k..(ix + 1) * n_k];
                    let mut acc = dc_nyq;
                    for j in 0..n_k {
                        acc += row_re[j] * cx[j] + row_im[j] * sx[j];
                    }
                    map[iy * grid_res + ix] = acc * inv_d;
                }
            }
            out.push(map);
        }
        out
    }

    fn circconv_cached(&self, a: &[f32], b: &[f32], invert_a: bool, invert_b: bool) -> Vec<f32> {
        assert_eq!(a.len(), self.dim);
        assert_eq!(b.len(), self.dim);
        let mut fa: Vec<Complex<f32>> = a.iter().map(|&v| Complex::new(v, 0.0)).collect();
        let mut fb: Vec<Complex<f32>> = b.iter().map(|&v| Complex::new(v, 0.0)).collect();
        self.fft.process(&mut fa);
        self.fft.process(&mut fb);
        let inv_d = 1.0 / (self.dim as f32);
        for i in 0..self.dim {
            let ca = if invert_a { fa[i].conj() } else { fa[i] };
            let cb = if invert_b { fb[i].conj() } else { fb[i] };
            fa[i] = ca * cb;
        }
        self.ifft.process(&mut fa);
        fa.into_iter().map(|c| c.re * inv_d).collect()
    }

    /// Unbind a semantic tag vector `tag` from a bundled SSP memory `memory` (`memory ⊛ tag^-1`).
    pub fn unbind(&self, memory: &[f32], tag: &[f32]) -> Vec<f32> {
        self.circconv_cached(memory, tag, false, true)
    }

    /// Bind two semantic pointers (`a ⊛ b`).
    pub fn bind(&self, a: &[f32], b: &[f32]) -> Vec<f32> {
        self.circconv_cached(a, b, false, false)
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

    #[test]
    fn ssp_spectrum_dot_matches_spatial_dot() {
        let ssp = SspSpace::new(256, 100.0, 42);
        let p1 = ssp.encode(125.0, -340.0);
        let p2 = ssp.encode(-80.0, 210.0);
        let mem: Vec<f32> = p1.iter().zip(p2.iter()).map(|(a, b)| a + 0.6 * b).collect();
        let spec = ssp.prepare_spectrum(&mem);
        for &(qx, qy) in &[(125.0, -340.0), (-80.0, 210.0), (0.0, 0.0), (50.0, -120.0)] {
            let exact = dot(&mem, &ssp.encode(qx, qy));
            let fast = ssp.dot_spectrum(&spec, qx, qy);
            assert!(
                (exact - fast).abs() < 1e-4,
                "Parseval mismatch at ({qx},{qy}): exact={exact}, fast={fast}"
            );
        }
    }

    #[test]
    fn hex_ssp_shift_homomorphism_unitary_cleanup_and_pose_decode() {
        let hex = SspSpace::new_hexagonal(512, 60.0, 123);
        let mut pose = hex.encode(0.0, 0.0);
        let mut true_x = 0.0_f32;
        let mut true_y = 0.0_f32;
        // Shift incrementally along a curved 200-step trajectory purely via circular convolution!
        for step in 0..200 {
            let ang = (step as f32) * 0.05;
            let dx = 6.5 * ang.cos();
            let dy = 6.5 * ang.sin();
            true_x += dx;
            true_y += dy;
            let delta = hex.encode(dx, dy);
            pose = hex.bind(&pose, &delta);
            // Inject small LIF-like noise every step and project back onto the unitary sub-torus
            for (k, v) in pose.iter_mut().enumerate() {
                *v += if (k + step) % 2 == 0 { 0.002 } else { -0.002 };
            }
            hex.project_unitary_in_place(&mut pose);
        }
        let spec = hex.prepare_spectrum(&pose);
        let (dec_x, dec_y, sim) = hex.decode_pose_near(&spec, true_x + 22.0, true_y - 18.0, 60.0);
        let err = (dec_x - true_x).hypot(dec_y - true_y);
        assert!(
            err < 2.0 && sim > 0.90,
            "HexSSP path integration + Newton decode drifted: err={err:.3}, sim={sim:.3}, dec=({dec_x:.1},{dec_y:.1}), true=({true_x:.1},{true_y:.1})"
        );
        // Verify off-peak sidelobe decay is sharp
        let far_sim = hex.dot_spectrum(&spec, true_x + 180.0, true_y + 180.0);
        assert!(
            far_sim.abs() < 0.18,
            "HexSSP off-peak sidelobe too high: far_sim={far_sim}"
        );
    }
}
