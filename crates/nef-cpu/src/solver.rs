//! Parallel CPU NEF Cholesky decoder solver matching `nengo.solvers.LstsqL2` + `Cholesky`.
//!
//! Uses deterministic per-ensemble RNG streams and immediately discards `eval_points`,
//! `activities`, and Gram matrices so peak host RAM stays tiny.

use nef_core::{DecoderTarget, DeterministicRng, EncoderInit, SlabSpec};
use rayon::prelude::*;
use std::f32::consts::TAU;

pub struct BuiltSlabParams {
    pub bias: Vec<f32>,
    pub scaled_encoders: Vec<f32>,
    pub decoders: Vec<f32>,
    pub encoder_scale: Option<Vec<f32>>,
    pub init_voltage: Vec<f32>,
}

/// Deterministic stratified evaluation points inside `[-radius, radius]` (1D) or disk (2D).
/// Identical algorithm is mirrored in `nef_solver.hip` for exact CPU/GPU build parity.
pub fn eval_points_1d(m: usize, radius: f32) -> Vec<f32> {
    (0..m)
        .map(|s| {
            let t = (s as f32 + 0.5) / (m as f32);
            (2.0 * t - 1.0) * radius
        })
        .collect()
}

#[allow(clippy::approx_constant)]
pub fn eval_points_2d(m: usize, radius: f32) -> Vec<[f32; 2]> {
    // Vogel / golden-angle Fibonacci disk — matches `nef_solver.hip` bit-for-bit
    let golden_angle = TAU * (1.0 - 1.0 / 1.618_034_f32);
    (0..m)
        .map(|s| {
            let r = radius * ((s as f32 + 0.5) / (m as f32)).sqrt();
            let theta = (s as f32) * golden_angle;
            [r * theta.cos(), r * theta.sin()]
        })
        .collect()
}

/// Solve `LstsqL2` (`(A^T A + m * sigma^2 I) X = A^T Y`) via Cholesky factorization
/// for an `m x n` activity matrix `a` (row-major) and `m x out_dim` target matrix `y`.
/// Returns `[n * out_dim]` row-major decoders.
pub fn cholesky_ridge_solve(
    a: &[f32],
    y: &[f32],
    m: usize,
    n: usize,
    out_dim: usize,
    reg: f32,
) -> Vec<f32> {
    let mut max_a = 0.0_f32;
    for &v in a {
        if v > max_a {
            max_a = v;
        }
    }
    let sigma = reg * max_a;
    let lambda = ((m as f64) * (sigma as f64) * (sigma as f64)).max(1e-6);

    // Form symmetric Gram matrix G = A^T A + lambda I in f64 for high numerical precision
    let mut g = vec![0.0_f64; n * n];
    for s in 0..m {
        let a_row = &a[s * n..(s + 1) * n];
        for i in 0..n {
            let ai = a_row[i] as f64;
            if ai == 0.0 {
                continue;
            }
            let g_row = &mut g[i * n..(i + 1) * n];
            for j in 0..=i {
                g_row[j] += ai * (a_row[j] as f64);
            }
        }
    }
    for i in 0..n {
        g[i * n + i] += lambda;
    }

    // In-place Cholesky factorization G = L * L^T (lower triangle stored in g)
    for i in 0..n {
        for j in 0..=i {
            let mut sum = g[i * n + j];
            for k in 0..j {
                sum -= g[i * n + k] * g[j * n + k];
            }
            if i == j {
                g[i * n + j] = sum.max(1e-12).sqrt();
            } else {
                g[i * n + j] = sum / g[j * n + j];
            }
        }
    }

    // Form RHS B = A^T Y and solve L * L^T * X = B for each output dimension
    let mut dec = vec![0.0_f32; n * out_dim];
    let mut rhs = vec![0.0_f64; n];
    for d in 0..out_dim {
        rhs.fill(0.0);
        for s in 0..m {
            let yd = y[s * out_dim + d] as f64;
            let a_row = &a[s * n..(s + 1) * n];
            for i in 0..n {
                rhs[i] += (a_row[i] as f64) * yd;
            }
        }

        // Forward substitution: L z = rhs
        for i in 0..n {
            let mut sum = rhs[i];
            for k in 0..i {
                sum -= g[i * n + k] * rhs[k];
            }
            rhs[i] = sum / g[i * n + i];
        }

        // Backward substitution: L^T x = z
        for i in (0..n).rev() {
            let mut sum = rhs[i];
            for k in (i + 1)..n {
                sum -= g[k * n + i] * rhs[k];
            }
            rhs[i] = sum / g[i * n + i];
        }

        for i in 0..n {
            dec[i * out_dim + d] = rhs[i] as f32;
        }
    }
    dec
}

/// Build an entire slab in parallel across sub-ensembles.
pub fn build_slab_cpu(spec: &SlabSpec) -> BuiltSlabParams {
    let n_ens = spec.n_ensembles();
    let n_per = spec.neurons_per_ens as usize;
    let ens_dim = spec.ens_dim as usize;
    let out_dim = spec.out_dim as usize;
    let n_total = spec.n_neurons();
    let m = spec.n_eval_points();
    let inv_groups = 1.0_f32 / (spec.groups_per_logical as f32);

    let pts_1d = if ens_dim == 1 {
        eval_points_1d(m, spec.radius)
    } else {
        Vec::new()
    };
    let pts_2d = if ens_dim == 2 {
        eval_points_2d(m, spec.radius)
    } else {
        Vec::new()
    };

    // Precompute target matrix Y (shared across all sub-ensembles in the slab!)
    let mut target_y = vec![0.0_f32; m * out_dim];
    if !matches!(spec.decoder_target, DecoderTarget::Zero) {
        if ens_dim == 1 {
            for s in 0..m {
                let v = spec.decoder_target.eval_1d(pts_1d[s]);
                for d in 0..out_dim {
                    target_y[s * out_dim + d] = v;
                }
            }
        } else {
            for s in 0..m {
                for d in 0..out_dim {
                    target_y[s * out_dim + d] = match spec.decoder_target {
                        DecoderTarget::Identity => pts_2d[s][d % 2],
                        DecoderTarget::Square => pts_2d[s][d % 2] * pts_2d[s][d % 2],
                        DecoderTarget::ThresholdLinear { threshold, slope } => {
                            let x = pts_2d[s][d % 2];
                            if x < threshold {
                                0.0
                            } else {
                                slope * (x - threshold)
                            }
                        }
                        DecoderTarget::Zero => 0.0,
                    };
                }
            }
        }
    }

    let mut bias = vec![0.0_f32; n_total];
    let mut scaled_encoders = vec![0.0_f32; n_total * ens_dim];
    let mut decoders = vec![0.0_f32; n_total * out_dim];
    let mut init_voltage = vec![0.0_f32; n_total];
    let mut encoder_scale = if spec.plastic.has_voja() {
        Some(vec![0.0_f32; n_total])
    } else {
        None
    };

    // Parallelize across sub-ensembles using disjoint mutable slices
    let bias_chunks = bias.par_chunks_mut(n_per);
    let enc_chunks = scaled_encoders.par_chunks_mut(n_per * ens_dim);
    let dec_chunks = decoders.par_chunks_mut(n_per * out_dim);
    let volt_chunks = init_voltage.par_chunks_mut(n_per);

    let need_voja = spec.plastic.has_voja();
    let scale_vec_opt: Vec<Option<Vec<f32>>> = bias_chunks
        .zip(enc_chunks)
        .zip(dec_chunks)
        .zip(volt_chunks)
        .enumerate()
        .map(|(e, (((b_out, enc_out), dec_out), v_out))| {
            let mut rng = DeterministicRng::from_seed(DeterministicRng::split_seed(spec.seed, e as u64));
            let mut local_scales = if need_voja {
                vec![0.0_f32; n_per]
            } else {
                Vec::new()
            };

            for i in 0..n_per {
                let max_rate = rng.uniform_range(spec.max_rates.0, spec.max_rates.1);
                let intercept = rng.uniform_range(spec.intercepts.0, spec.intercepts.1);
                let (gain, b) = spec.lif.gain_bias(max_rate, intercept);
                let scale = gain / spec.radius;
                b_out[i] = b;
                v_out[i] = rng.uniform01();
                if need_voja {
                    local_scales[i] = scale;
                }
                if ens_dim == 1 {
                    let e_dir = match spec.encoder_init {
                        EncoderInit::PositiveOnly => 1.0,
                        EncoderInit::UniformSphere => rng.sign(),
                    };
                    enc_out[i] = e_dir * scale;
                } else {
                    let e_dir = match spec.encoder_init {
                        EncoderInit::PositiveOnly => [1.0, 0.0],
                        EncoderInit::UniformSphere => rng.unit_circle(),
                    };
                    enc_out[i * 2] = e_dir[0] * scale;
                    enc_out[i * 2 + 1] = e_dir[1] * scale;
                }
            }

            if matches!(spec.decoder_target, DecoderTarget::Zero) {
                dec_out.fill(0.0);
            } else {
                // Compute activity matrix A [m x n_per]
                let mut a_mat = vec![0.0_f32; m * n_per];
                if ens_dim == 1 {
                    for s in 0..m {
                        let xs = pts_1d[s];
                        let row = &mut a_mat[s * n_per..(s + 1) * n_per];
                        for i in 0..n_per {
                            let j = enc_out[i] * xs + b_out[i];
                            row[i] = spec.lif.rate_from_current(j);
                        }
                    }
                } else {
                    for s in 0..m {
                        let [xs, ys] = pts_2d[s];
                        let row = &mut a_mat[s * n_per..(s + 1) * n_per];
                        for i in 0..n_per {
                            let j = enc_out[i * 2] * xs + enc_out[i * 2 + 1] * ys + b_out[i];
                            row[i] = spec.lif.rate_from_current(j);
                        }
                    }
                }

                let solved = cholesky_ridge_solve(&a_mat, &target_y, m, n_per, out_dim, spec.reg);
                for k in 0..dec_out.len() {
                    dec_out[k] = solved[k] * inv_groups;
                }
            }

            if need_voja {
                Some(local_scales)
            } else {
                None
            }
        })
        .collect();

    if let Some(ref mut scales_all) = encoder_scale {
        for (e, chunk) in scale_vec_opt.into_iter().enumerate() {
            if let Some(local) = chunk {
                scales_all[e * n_per..(e + 1) * n_per].copy_from_slice(&local);
            }
        }
    }

    assert_eq!(bias.len(), n_ens * n_per);
    BuiltSlabParams {
        bias,
        scaled_encoders,
        decoders,
        encoder_scale,
        init_voltage,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CpuBackend;
    use nef_core::{ComputeBackend, LifParams, PlasticMode};

    #[test]
    fn identity_1d_decoding_accuracy() {
        let backend = CpuBackend::new();
        let spec = SlabSpec {
            name: "test_1d".into(),
            n_logical_dims: 4,
            groups_per_logical: 1,
            neurons_per_ens: 100,
            ens_dim: 1,
            out_dim: 1,
            radius: 1.0,
            max_rates: (200.0, 400.0),
            intercepts: (-1.0, 1.0),
            encoder_init: EncoderInit::UniformSphere,
            decoder_target: DecoderTarget::Identity,
            lif: LifParams::default(),
            plastic: PlasticMode::None,
            reg: 0.1,
            seed: 42,
        };
        let mut slab = backend.create_slab(&spec).unwrap();
        let mut x_in = backend.alloc_vec(4).unwrap();
        let mut x_out = backend.alloc_vec(4).unwrap();
        let mut filt = backend.alloc_vec(4).unwrap();
        let target = [-0.75_f32, -0.2, 0.35, 0.85];
        backend.upload_vec(&mut x_in, &target).unwrap();

        let dt = 0.001;
        for _ in 0..300 {
            backend
                .encode_lif_and_decode(&mut slab, &x_in, &mut x_out, dt)
                .unwrap();
            backend.lowpass_step(&mut filt, &x_out, 0.02, dt).unwrap();
        }
        let mut decoded = [0.0_f32; 4];
        backend.download_vec(&filt, &mut decoded).unwrap();
        for i in 0..4 {
            assert!(
                (decoded[i] - target[i]).abs() < 0.06,
                "dim {i}: decoded {} vs target {}",
                decoded[i],
                target[i]
            );
        }
    }

    #[test]
    fn pes_online_learning_converges() {
        let backend = CpuBackend::new();
        let spec = SlabSpec {
            name: "test_pes".into(),
            n_logical_dims: 1,
            groups_per_logical: 1,
            neurons_per_ens: 100,
            ens_dim: 1,
            out_dim: 1,
            radius: 1.0,
            max_rates: (200.0, 400.0),
            intercepts: (-1.0, 1.0),
            encoder_init: EncoderInit::UniformSphere,
            decoder_target: DecoderTarget::Zero,
            lif: LifParams::default(),
            plastic: PlasticMode::Pes {
                learning_rate: 1e-4,
                pre_tau: 0.005,
            },
            reg: 0.1,
            seed: 77,
        };
        let mut slab = backend.create_slab(&spec).unwrap();
        let mut x_in = backend.alloc_vec(1).unwrap();
        let mut x_out = backend.alloc_vec(1).unwrap();
        let mut filt = backend.alloc_vec(1).unwrap();
        let mut err = backend.alloc_vec(1).unwrap();
        backend.upload_vec(&mut x_in, &[0.6]).unwrap();

        let dt = 0.001;
        let goal = -0.8_f32;
        for _ in 0..1000 {
            backend
                .encode_lif_and_decode(&mut slab, &x_in, &mut x_out, dt)
                .unwrap();
            backend.lowpass_step(&mut filt, &x_out, 0.01, dt).unwrap();
            let mut cur = [0.0_f32];
            backend.download_vec(&filt, &mut cur).unwrap();
            // Nengo PES convention: error = actual - target (decreases output when actual > target)
            backend.upload_vec(&mut err, &[cur[0] - goal]).unwrap();
            backend
                .pes_update_inplace(&mut slab, &err, 2e-4, dt)
                .unwrap();
        }
        let mut final_val = [0.0_f32];
        backend.download_vec(&filt, &mut final_val).unwrap();
        assert!(
            (final_val[0] - goal).abs() < 0.08,
            "PES failed to converge: got {}, goal {}",
            final_val[0],
            goal
        );
    }

    #[test]
    fn voja_rotates_2d_encoders_toward_input() {
        let backend = CpuBackend::new();
        let spec = SlabSpec {
            name: "test_voja".into(),
            n_logical_dims: 1,
            groups_per_logical: 1,
            neurons_per_ens: 64,
            ens_dim: 2,
            out_dim: 2,
            radius: 1.0,
            max_rates: (200.0, 400.0),
            intercepts: (-0.5, 0.5),
            encoder_init: EncoderInit::UniformSphere,
            decoder_target: DecoderTarget::Zero,
            lif: LifParams::default(),
            plastic: PlasticMode::VojaPes {
                voja_lr: 1e-2,
                pes_lr: 1e-4,
                pre_tau: 0.005,
            },
            reg: 0.1,
            seed: 99,
        };
        let mut slab = backend.create_slab(&spec).unwrap();
        let mut x_in = backend.alloc_vec(2).unwrap();
        let target_dir = [0.6_f32, 0.8_f32]; // unit norm
        backend.upload_vec(&mut x_in, &target_dir).unwrap();

        let enc_before = backend.debug_download_encoders(&slab).unwrap();
        let mean_align = |enc: &[f32]| -> f32 {
            let mut sum = 0.0;
            for i in 0..64 {
                let ex = enc[i * 2];
                let ey = enc[i * 2 + 1];
                let norm = (ex * ex + ey * ey).sqrt().max(1e-6);
                sum += (ex * target_dir[0] + ey * target_dir[1]) / norm;
            }
            sum / 64.0
        };
        let before = mean_align(&enc_before);

        let dt = 0.001;
        for _ in 0..800 {
            backend.encode_and_lif_step(&mut slab, &x_in, dt).unwrap();
            backend
                .voja_update_inplace(&mut slab, &x_in, 1.0, 1e-2, dt)
                .unwrap();
        }
        let enc_after = backend.debug_download_encoders(&slab).unwrap();
        let after = mean_align(&enc_after);
        assert!(
            after > before + 0.15,
            "Voja did not align encoders toward target: before={before}, after={after}"
        );
    }
}
