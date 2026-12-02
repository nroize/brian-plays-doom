//! Fast multi-threaded Rayon CPU backend (`CpuBackend`) for Mac development,
//! numerical parity verification against Python Nengo, and small/medium simulations.

pub mod solver;

use nef_core::{
    ComputeBackend, ConvLayerSpec, ConvMutableState, DeterministicRng, DeviceMemInfo,
    LowpassCoeffs, NefError, Result, SlabMutableState, SlabSpec,
};
use rayon::prelude::*;
use rustfft::{num_complex::Complex, Fft, FftPlanner};
use std::sync::Arc;

/// Contiguous pure-f32 CPU slab mirroring the exact SoA layout of `LifSlabGpu`.
pub struct LifSlabCpu {
    pub spec: SlabSpec,
    pub voltage: Vec<f32>,
    pub refractory_time: Vec<f32>,
    pub bias: Vec<f32>,
    /// Layout: `[n_neurons * ens_dim]` (row-major: neuron `i`, dim `d` at `i * ens_dim + d`)
    pub scaled_encoders: Vec<f32>,
    /// Layout: `[n_neurons * out_dim]` (row-major: neuron `i`, dim `d` at `i * out_dim + d`)
    pub decoders: Vec<f32>,
    /// Bitpacked spikes: `ceil(n_neurons / 32)` u32 words (1 bit/neuron)
    pub spikes_bits: Vec<u32>,
    /// Compacted list of spiking neuron IDs for sparse decode
    pub active_ids: Vec<u32>,
    /// Number of active spikes in current step (may exceed `active_ids.len()` on rare burst -> bitscan fallback)
    pub active_count: usize,
    /// Accumulated spike count since last `take_slab_spikes`
    pub frame_spikes: u64,
    /// Accumulated mean |delta| since last `take_slab_pes_delta`
    pub frame_pes_sum: f64,
    pub frame_pes_steps: u32,
    /// Optional lowpass-filtered spike trace for PES / Voja learning
    pub pre_filtered: Option<Vec<f32>>,
    /// Optional `gain / radius` per neuron for exact Nengo Voja encoder scaling
    pub encoder_scale: Option<Vec<f32>>,
}

/// Weight-shared Spiking Conv2D + population-coded LIF layer on CPU.
pub struct ConvLayerCpu {
    pub spec: ConvLayerSpec,
    /// `[out_c_base, in_c, k, k]`
    pub weights: Vec<f32>,
    /// `[out_c_base]`
    pub conv_bias: Vec<f32>,
    /// Per-(base_channel, pop_idx) LIF gain & bias (`[out_c_base * pop_per_channel]`)
    pub pop_gain: Vec<f32>,
    pub pop_bias: Vec<f32>,
    /// Persistent LIF states `[out_h * out_w * out_c_base * pop_per_channel]`
    pub voltage: Vec<f32>,
    pub refractory_time: Vec<f32>,
    pub spikes_bits: Vec<u32>,
    /// Lowpass-filtered population-averaged output `[out_c_base * out_h * out_w]`
    pub lowpass_out: Vec<f32>,
    /// Accumulated spikes since last `take_conv_spikes`
    pub frame_spikes: u64,
}

pub struct CpuVecBuf {
    pub data: Vec<f32>,
}

pub struct CpuFftPlan {
    pub dim: usize,
    pub fft: Arc<dyn Fft<f32>>,
    pub ifft: Arc<dyn Fft<f32>>,
}

#[derive(Clone, Default)]
pub struct CpuBackend;

impl CpuBackend {
    pub fn new() -> Self {
        Self
    }
}

impl ComputeBackend for CpuBackend {
    type SlabHandle = LifSlabCpu;
    type ConvHandle = ConvLayerCpu;
    type VecBuf = CpuVecBuf;
    type FftPlan = CpuFftPlan;

    fn name(&self) -> &'static str {
        "nef-cpu (rayon)"
    }

    fn device_name(&self) -> String {
        format!("CPU ({} rayon threads)", rayon::current_num_threads())
    }

    fn mem_info(&self) -> DeviceMemInfo {
        DeviceMemInfo::default()
    }

    fn create_slab(&self, spec: &SlabSpec) -> Result<Self::SlabHandle> {
        let built = solver::build_slab_cpu(spec);
        let n = spec.n_neurons();
        let active_cap = (n / 4).max(4096).min(n.max(1));
        Ok(LifSlabCpu {
            spec: spec.clone(),
            voltage: built.init_voltage,
            refractory_time: vec![0.0; n],
            bias: built.bias,
            scaled_encoders: built.scaled_encoders,
            decoders: built.decoders,
            spikes_bits: vec![0u32; spec.spike_words()],
            active_ids: Vec::with_capacity(active_cap),
            active_count: 0,
            frame_spikes: 0,
            frame_pes_sum: 0.0,
            frame_pes_steps: 0,
            pre_filtered: if spec.plastic.has_pre_filtered() {
                Some(vec![0.0; n])
            } else {
                None
            },
            encoder_scale: built.encoder_scale,
        })
    }

    fn create_slab_from_params(
        &self,
        spec: &SlabSpec,
        bias: &[f32],
        scaled_encoders: &[f32],
        decoders: &[f32],
        encoder_scale: Option<&[f32]>,
        init_voltage: &[f32],
    ) -> Result<Self::SlabHandle> {
        let n = spec.n_neurons();
        if bias.len() != n {
            return Err(NefError::DimensionMismatch {
                expected: n,
                got: bias.len(),
            });
        }
        if scaled_encoders.len() != n * spec.ens_dim as usize {
            return Err(NefError::DimensionMismatch {
                expected: n * spec.ens_dim as usize,
                got: scaled_encoders.len(),
            });
        }
        if decoders.len() != n * spec.out_dim as usize {
            return Err(NefError::DimensionMismatch {
                expected: n * spec.out_dim as usize,
                got: decoders.len(),
            });
        }
        if init_voltage.len() != n {
            return Err(NefError::DimensionMismatch {
                expected: n,
                got: init_voltage.len(),
            });
        }
        let enc_scale = if spec.plastic.has_voja() {
            match encoder_scale {
                Some(s) => {
                    if s.len() != n {
                        return Err(NefError::DimensionMismatch {
                            expected: n,
                            got: s.len(),
                        });
                    }
                    Some(s.to_vec())
                }
                None => {
                    // Infer scale = ||scaled_encoder||_2
                    let d = spec.ens_dim as usize;
                    let mut scales = Vec::with_capacity(n);
                    for i in 0..n {
                        let mut ss = 0.0_f32;
                        for k in 0..d {
                            let v = scaled_encoders[i * d + k];
                            ss += v * v;
                        }
                        scales.push(ss.sqrt());
                    }
                    Some(scales)
                }
            }
        } else {
            None
        };
        let active_cap = (n / 4).max(4096).min(n.max(1));
        Ok(LifSlabCpu {
            spec: spec.clone(),
            voltage: init_voltage.to_vec(),
            refractory_time: vec![0.0; n],
            bias: bias.to_vec(),
            scaled_encoders: scaled_encoders.to_vec(),
            decoders: decoders.to_vec(),
            spikes_bits: vec![0u32; spec.spike_words()],
            active_ids: Vec::with_capacity(active_cap),
            active_count: 0,
            frame_spikes: 0,
            frame_pes_sum: 0.0,
            frame_pes_steps: 0,
            pre_filtered: if spec.plastic.has_pre_filtered() {
                Some(vec![0.0; n])
            } else {
                None
            },
            encoder_scale: enc_scale,
        })
    }

    fn create_conv_layer(
        &self,
        spec: &ConvLayerSpec,
        weights: &[f32],
        conv_bias: &[f32],
    ) -> Result<Self::ConvHandle> {
        if weights.len() != spec.weight_len() {
            return Err(NefError::DimensionMismatch {
                expected: spec.weight_len(),
                got: weights.len(),
            });
        }
        if conv_bias.len() != spec.out_c_base {
            return Err(NefError::DimensionMismatch {
                expected: spec.out_c_base,
                got: conv_bias.len(),
            });
        }

        // Build diverse population-coding LIF gains/biases per (base_channel, pop)
        // Rate-matched to ReLU(conv): intercept near 0.0..0.05, max_rate ~ 180..220 Hz
        let n_pop = spec.out_c_base * spec.pop_per_channel;
        let mut pop_gain = Vec::with_capacity(n_pop);
        let mut pop_bias = Vec::with_capacity(n_pop);
        let mut rng = DeterministicRng::from_seed(spec.seed);
        for _ in 0..n_pop {
            let max_rate = rng.uniform_range(180.0, 220.0);
            let intercept = rng.uniform_range(-0.02, 0.05);
            let (g, b) = spec.lif.gain_bias(max_rate, intercept);
            pop_gain.push(g);
            pop_bias.push(b);
        }

        let n = spec.n_neurons();
        let mut voltage = Vec::with_capacity(n);
        for _ in 0..n {
            voltage.push(rng.uniform01());
        }

        Ok(ConvLayerCpu {
            spec: spec.clone(),
            weights: weights.to_vec(),
            conv_bias: conv_bias.to_vec(),
            pop_gain,
            pop_bias,
            voltage,
            refractory_time: vec![0.0; n],
            spikes_bits: vec![0u32; spec.spike_words()],
            lowpass_out: vec![0.0; spec.output_vec_len()],
            frame_spikes: 0,
        })
    }

    fn alloc_vec(&self, len: usize) -> Result<Self::VecBuf> {
        Ok(CpuVecBuf {
            data: vec![0.0; len],
        })
    }

    fn vec_len(&self, buf: &Self::VecBuf) -> usize {
        buf.data.len()
    }

    fn upload_vec(&self, buf: &mut Self::VecBuf, host: &[f32]) -> Result<()> {
        if buf.data.len() != host.len() {
            return Err(NefError::DimensionMismatch {
                expected: buf.data.len(),
                got: host.len(),
            });
        }
        buf.data.copy_from_slice(host);
        Ok(())
    }

    fn download_vec(&self, buf: &Self::VecBuf, host: &mut [f32]) -> Result<()> {
        if buf.data.len() != host.len() {
            return Err(NefError::DimensionMismatch {
                expected: buf.data.len(),
                got: host.len(),
            });
        }
        host.copy_from_slice(&buf.data);
        Ok(())
    }

    fn zero_vec(&self, buf: &mut Self::VecBuf) -> Result<()> {
        buf.data.fill(0.0);
        Ok(())
    }

    fn axpby_vec(&self, dst: &mut Self::VecBuf, a: f32, x: &Self::VecBuf, b: f32) -> Result<()> {
        if dst.data.len() != x.data.len() {
            return Err(NefError::DimensionMismatch {
                expected: dst.data.len(),
                got: x.data.len(),
            });
        }
        if dst.data.len() >= 16_384 {
            dst.data
                .par_iter_mut()
                .zip(x.data.par_iter())
                .for_each(|(y, &xv)| *y = a * xv + b * *y);
        } else {
            for (y, &xv) in dst.data.iter_mut().zip(x.data.iter()) {
                *y = a * xv + b * *y;
            }
        }
        Ok(())
    }

    fn fill_vec(&self, dst: &mut Self::VecBuf, val: f32) -> Result<()> {
        dst.data.fill(val);
        Ok(())
    }

    fn add_scalar_vec(&self, dst: &mut Self::VecBuf, val: f32) -> Result<()> {
        for y in &mut dst.data {
            *y += val;
        }
        Ok(())
    }

    fn create_fft_plan(&self, dim: usize) -> Result<Self::FftPlan> {
        let mut planner = FftPlanner::<f32>::new();
        Ok(CpuFftPlan {
            dim,
            fft: planner.plan_fft_forward(dim),
            ifft: planner.plan_fft_inverse(dim),
        })
    }

    /// Kernel 1: Fused `Encode + LIF` step -> bitpacked spikes + compacted `active_ids` + optional `pre_filtered`.
    fn encode_and_lif_step(
        &self,
        slab: &mut Self::SlabHandle,
        x_in: &Self::VecBuf,
        dt: f32,
    ) -> Result<()> {
        let expected_in = slab.spec.input_vec_len();
        if x_in.data.len() != expected_in {
            return Err(NefError::DimensionMismatch {
                expected: expected_in,
                got: x_in.data.len(),
            });
        }

        let n = slab.spec.n_neurons();
        let n_per_ens = slab.spec.neurons_per_ens as usize;
        let n_logical = slab.spec.n_logical_dims;
        let ens_dim = slab.spec.ens_dim as usize;
        let lif = slab.spec.lif;
        let spike_amp = lif.amplitude / dt;
        let lp = LowpassCoeffs::from_tau_dt(slab.spec.plastic.pre_tau(), dt);

        let x = &x_in.data;
        let bias = &slab.bias;
        let enc = &slab.scaled_encoders;
        let voltage = &mut slab.voltage;
        let refrac = &mut slab.refractory_time;
        let bits = &mut slab.spikes_bits;

        let has_pre = slab.pre_filtered.is_some();

        // Process in 32-neuron chunks so each chunk writes its own u32 bitmask word without races
        let total_spikes: u64 = if let Some(ref mut pre_f) = slab.pre_filtered {
            bits.par_iter_mut()
                .zip(voltage.par_chunks_mut(32))
                .zip(refrac.par_chunks_mut(32))
                .zip(pre_f.par_chunks_mut(32))
                .enumerate()
                .map(|(word_idx, (((bit_word, v_chunk), r_chunk), pf_chunk))| {
                    let base = word_idx * 32;
                    let mut mask = 0u32;
                    let mut count = 0u64;
                    for lane in 0..v_chunk.len() {
                        let i = base + lane;
                        let ens = i / n_per_ens;
                        let logical = ens % n_logical;
                        let j = if ens_dim == 1 {
                            bias[i] + enc[i] * x[logical]
                        } else {
                            let e_off = i * 2;
                            let x_off = logical * 2;
                            bias[i] + enc[e_off] * x[x_off] + enc[e_off + 1] * x[x_off + 1]
                        };
                        let spiked = lif.step_scalar(dt, j, &mut v_chunk[lane], &mut r_chunk[lane]);
                        let spike_val = if spiked {
                            mask |= 1u32 << lane;
                            count += 1;
                            spike_amp
                        } else {
                            0.0
                        };
                        if has_pre {
                            pf_chunk[lane] = lp.a * pf_chunk[lane] + lp.b * spike_val;
                        }
                    }
                    *bit_word = mask;
                    count
                })
                .sum()
        } else {
            bits.par_iter_mut()
                .zip(voltage.par_chunks_mut(32))
                .zip(refrac.par_chunks_mut(32))
                .enumerate()
                .map(|(word_idx, ((bit_word, v_chunk), r_chunk))| {
                    let base = word_idx * 32;
                    let mut mask = 0u32;
                    let mut count = 0u64;
                    for lane in 0..v_chunk.len() {
                        let i = base + lane;
                        let ens = i / n_per_ens;
                        let logical = ens % n_logical;
                        let j = if ens_dim == 1 {
                            bias[i] + enc[i] * x[logical]
                        } else {
                            let e_off = i * 2;
                            let x_off = logical * 2;
                            bias[i] + enc[e_off] * x[x_off] + enc[e_off + 1] * x[x_off + 1]
                        };
                        if lif.step_scalar(dt, j, &mut v_chunk[lane], &mut r_chunk[lane]) {
                            mask |= 1u32 << lane;
                            count += 1;
                        }
                    }
                    *bit_word = mask;
                    count
                })
                .sum()
        };

        // Compact active spiking neuron IDs from bitpacked words
        slab.active_ids.clear();
        slab.active_count = total_spikes as usize;
        if total_spikes > 0 && (total_spikes as usize) <= n / 2 + 4096 {
            for (word_idx, &word) in slab.spikes_bits.iter().enumerate() {
                let mut w = word;
                let base = (word_idx * 32) as u32;
                while w != 0 {
                    let tz = w.trailing_zeros();
                    slab.active_ids.push(base + tz);
                    w &= w - 1;
                }
            }
        }
        slab.frame_spikes += total_spikes;
        Ok(())
    }

    fn take_slab_spikes(&self, slab: &mut Self::SlabHandle) -> Result<u64> {
        let s = slab.frame_spikes;
        slab.frame_spikes = 0;
        Ok(s)
    }

    /// Kernel 2: Sparse `Decode` over compacted `active_ids` (or bitmask fallback).
    fn sparse_decode(
        &self,
        slab: &Self::SlabHandle,
        x_out: &mut Self::VecBuf,
        dt: f32,
    ) -> Result<()> {
        let expected_out = slab.spec.output_vec_len();
        if x_out.data.len() != expected_out {
            return Err(NefError::DimensionMismatch {
                expected: expected_out,
                got: x_out.data.len(),
            });
        }
        x_out.data.fill(0.0);
        if slab.active_count == 0 {
            return Ok(());
        }

        let n_per_ens = slab.spec.neurons_per_ens as usize;
        let n_logical = slab.spec.n_logical_dims;
        let out_dim = slab.spec.out_dim as usize;
        let scale = slab.spec.lif.amplitude / dt;
        let dec = &slab.decoders;

        if slab.active_ids.len() == slab.active_count {
            for &id in &slab.active_ids {
                let i = id as usize;
                let ens = i / n_per_ens;
                let logical = ens % n_logical;
                if out_dim == 1 {
                    x_out.data[logical] += dec[i] * scale;
                } else {
                    let d_off = i * out_dim;
                    let o_off = logical * out_dim;
                    for d in 0..out_dim {
                        x_out.data[o_off + d] += dec[d_off + d] * scale;
                    }
                }
            }
        } else {
            // Bitmask fallback if active_ids was bypassed on huge burst
            for (word_idx, &word) in slab.spikes_bits.iter().enumerate() {
                let mut w = word;
                let base = word_idx * 32;
                while w != 0 {
                    let i = base + w.trailing_zeros() as usize;
                    let ens = i / n_per_ens;
                    let logical = ens % n_logical;
                    if out_dim == 1 {
                        x_out.data[logical] += dec[i] * scale;
                    } else {
                        let d_off = i * out_dim;
                        let o_off = logical * out_dim;
                        for d in 0..out_dim {
                            x_out.data[o_off + d] += dec[d_off + d] * scale;
                        }
                    }
                    w &= w - 1;
                }
            }
        }
        Ok(())
    }

    /// Kernel 3: Lowpass synapse step.
    fn lowpass_step(
        &self,
        state: &mut Self::VecBuf,
        input: &Self::VecBuf,
        tau: f32,
        dt: f32,
    ) -> Result<()> {
        if state.data.len() != input.data.len() {
            return Err(NefError::DimensionMismatch {
                expected: state.data.len(),
                got: input.data.len(),
            });
        }
        let c = LowpassCoeffs::from_tau_dt(tau, dt);
        if state.data.len() >= 16_384 {
            state
                .data
                .par_iter_mut()
                .zip(input.data.par_iter())
                .for_each(|(s, &u)| *s = c.a * *s + c.b * u);
        } else {
            for (s, &u) in state.data.iter_mut().zip(input.data.iter()) {
                *s = c.a * *s + c.b * u;
            }
        }
        Ok(())
    }

    /// Kernel 4: FFT circular convolution.
    fn circconv(
        &self,
        plan: &Self::FftPlan,
        a: &Self::VecBuf,
        b: &Self::VecBuf,
        out: &mut Self::VecBuf,
        invert_a: bool,
        invert_b: bool,
    ) -> Result<()> {
        let d = plan.dim;
        if a.data.len() != d || b.data.len() != d || out.data.len() != d {
            return Err(NefError::DimensionMismatch {
                expected: d,
                got: out.data.len(),
            });
        }
        let mut fa: Vec<Complex<f32>> = a.data.iter().map(|&v| Complex::new(v, 0.0)).collect();
        let mut fb: Vec<Complex<f32>> = b.data.iter().map(|&v| Complex::new(v, 0.0)).collect();
        plan.fft.process(&mut fa);
        plan.fft.process(&mut fb);

        let inv_d = 1.0 / (d as f32);
        for (fa_i, &fb_i) in fa.iter_mut().zip(fb.iter()) {
            let ca = if invert_a { fa_i.conj() } else { *fa_i };
            let cb = if invert_b { fb_i.conj() } else { fb_i };
            *fa_i = ca * cb;
        }
        plan.ifft.process(&mut fa);
        for (dst, src) in out.data.iter_mut().zip(fa.iter()) {
            *dst = src.re * inv_d;
        }
        Ok(())
    }

    /// Kernel 5a: In-place PES decoder update (zero delta buffer).
    fn pes_update_inplace(
        &self,
        slab: &mut Self::SlabHandle,
        error: &Self::VecBuf,
        learning_rate: f32,
        dt: f32,
    ) -> Result<()> {
        let expected_err = slab.spec.output_vec_len();
        if error.data.len() != expected_err {
            return Err(NefError::DimensionMismatch {
                expected: expected_err,
                got: error.data.len(),
            });
        }
        let pre_f = slab.pre_filtered.as_ref().ok_or_else(|| {
            NefError::Runtime(format!("slab '{}' is not PES-enabled", slab.spec.name))
        })?;

        // Total presynaptic neurons contributing to each logical output slot
        let n_per_logical =
            (slab.spec.neurons_per_ens as usize * slab.spec.groups_per_logical) as f32;
        let alpha = -learning_rate * dt / n_per_logical;
        let n_per_ens = slab.spec.neurons_per_ens as usize;
        let n_logical = slab.spec.n_logical_dims;
        let out_dim = slab.spec.out_dim as usize;
        let err = &error.data;

        let sum_abs_delta: f64 = slab
            .decoders
            .par_chunks_mut(out_dim)
            .zip(pre_f.par_iter())
            .enumerate()
            .map(|(i, (dec_row, &a_i))| {
                if a_i == 0.0 {
                    return 0.0;
                }
                let ens = i / n_per_ens;
                let logical = ens % n_logical;
                let e_off = logical * out_dim;
                let mut acc = 0.0_f64;
                for d in 0..out_dim {
                    let delta = alpha * err[e_off + d] * a_i;
                    dec_row[d] += delta;
                    acc += (delta as f64).abs();
                }
                acc
            })
            .sum();

        let denom = (slab.decoders.len().max(1)) as f64;
        slab.frame_pes_sum += sum_abs_delta / denom;
        slab.frame_pes_steps += 1;
        Ok(())
    }

    fn take_slab_pes_delta(&self, slab: &mut Self::SlabHandle) -> Result<f32> {
        let avg = if slab.frame_pes_steps > 0 {
            (slab.frame_pes_sum / slab.frame_pes_steps as f64) as f32
        } else {
            0.0
        };
        slab.frame_pes_sum = 0.0;
        slab.frame_pes_steps = 0;
        Ok(avg)
    }

    /// Kernel 5b: In-place Voja encoder rotation (zero delta buffer).
    fn voja_update_inplace(
        &self,
        slab: &mut Self::SlabHandle,
        pre_decoded: &Self::VecBuf,
        learning_signal: f32,
        learning_rate: f32,
        dt: f32,
    ) -> Result<()> {
        let expected_in = slab.spec.input_vec_len();
        if pre_decoded.data.len() != expected_in {
            return Err(NefError::DimensionMismatch {
                expected: expected_in,
                got: pre_decoded.data.len(),
            });
        }
        if learning_signal == 0.0 {
            return Ok(());
        }
        let post_f = slab.pre_filtered.as_ref().ok_or_else(|| {
            NefError::Runtime(format!("slab '{}' has no post_filtered trace", slab.spec.name))
        })?;
        let scales = slab.encoder_scale.as_ref().ok_or_else(|| {
            NefError::Runtime(format!("slab '{}' is not Voja-enabled", slab.spec.name))
        })?;

        let coeff = learning_rate * dt * learning_signal;
        let n_per_ens = slab.spec.neurons_per_ens as usize;
        let n_logical = slab.spec.n_logical_dims;
        let ens_dim = slab.spec.ens_dim as usize;
        let pre = &pre_decoded.data;

        slab.scaled_encoders
            .par_chunks_mut(ens_dim)
            .zip(post_f.par_iter())
            .zip(scales.par_iter())
            .enumerate()
            .for_each(|(i, ((enc_row, &pf), &scale))| {
                if pf == 0.0 {
                    return;
                }
                let ens = i / n_per_ens;
                let logical = ens % n_logical;
                let p_off = logical * ens_dim;
                let step = coeff * pf;
                for d in 0..ens_dim {
                    enc_row[d] += step * (scale * pre[p_off + d] - enc_row[d]);
                }
            });
        Ok(())
    }

    /// Kernel 6: Weight-shared Spiking Conv2D + population-coded LIF + Lowpass readout.
    fn spiking_conv2d_step(
        &self,
        layer: &mut Self::ConvHandle,
        input: &Self::VecBuf,
        output: &mut Self::VecBuf,
        dt: f32,
    ) -> Result<()> {
        let spec = &layer.spec;
        let expected_in = spec.in_c * spec.in_h * spec.in_w;
        let expected_out = spec.output_vec_len();
        if input.data.len() != expected_in {
            return Err(NefError::DimensionMismatch {
                expected: expected_in,
                got: input.data.len(),
            });
        }
        if output.data.len() != expected_out {
            return Err(NefError::DimensionMismatch {
                expected: expected_out,
                got: output.data.len(),
            });
        }

        let out_h = spec.out_h();
        let out_w = spec.out_w();
        let pop = spec.pop_per_channel;
        let k = spec.kernel_size;
        let stride = spec.stride;
        let pad = spec.pad;
        let in_h = spec.in_h;
        let in_w = spec.in_w;
        let in_c = spec.in_c;
        let lif = spec.lif;
        let lp = LowpassCoeffs::from_tau_dt(spec.tau_syn, dt);
        // Scale rate-matched spikes back to [0, ~1] activation range (mean max_rate ≈ 200 Hz)
        let rate_scale = (lif.amplitude / dt) / (200.0 * pop as f32);

        let inp = &input.data;
        let weights = &layer.weights;
        let conv_bias = &layer.conv_bias;
        let pop_gain = &layer.pop_gain;
        let pop_bias = &layer.pop_bias;

        let total_spikes: u64 = layer
            .lowpass_out
            .par_iter_mut()
            .zip(layer.voltage.par_chunks_mut(pop))
            .zip(layer.refractory_time.par_chunks_mut(pop))
            .enumerate()
            .map(|(pix_idx, ((lp_val, v_pop), r_pop))| {
                let c_out = pix_idx / (out_h * out_w);
                let rem = pix_idx % (out_h * out_w);
                let oy = rem / out_w;
                let ox = rem % out_w;

                // 2D spatial convolution for `(c_out, oy, ox)`
                let mut acc = conv_bias[c_out];
                let w_c_off = c_out * in_c * k * k;
                for ci in 0..in_c {
                    let in_c_off = ci * in_h * in_w;
                    let w_ci_off = w_c_off + ci * k * k;
                    for ky in 0..k {
                        let iy = (oy * stride + ky) as isize - pad as isize;
                        if iy < 0 || iy >= in_h as isize {
                            continue;
                        }
                        let in_row = in_c_off + (iy as usize) * in_w;
                        let w_row = w_ci_off + ky * k;
                        for kx in 0..k {
                            let ix = (ox * stride + kx) as isize - pad as isize;
                            if ix < 0 || ix >= in_w as isize {
                                continue;
                            }
                            acc += inp[in_row + ix as usize] * weights[w_row + kx];
                        }
                    }
                }

                // Drive `pop` distinct LIF neurons with this receptive field current
                let p_off = c_out * pop;
                let mut spikes = 0u64;
                for p in 0..pop {
                    let j = pop_bias[p_off + p] + pop_gain[p_off + p] * acc;
                    if lif.step_scalar(dt, j, &mut v_pop[p], &mut r_pop[p]) {
                        spikes += 1;
                    }
                }
                let inst_rate = (spikes as f32) * rate_scale;
                *lp_val = lp.a * *lp_val + lp.b * inst_rate;
                spikes
            })
            .sum();

        output.data.copy_from_slice(&layer.lowpass_out);
        layer.frame_spikes += total_spikes;
        Ok(())
    }

    fn take_conv_spikes(&self, layer: &mut Self::ConvHandle) -> Result<u64> {
        let s = layer.frame_spikes;
        layer.frame_spikes = 0;
        Ok(s)
    }

    fn bg_prepare_nuclei_inputs(
        &self,
        util: &Self::VecBuf,
        str_d1_gaba: &Self::VecBuf,
        str_d2_gaba: &Self::VecBuf,
        stn_ampa: &Self::VecBuf,
        gpe_gaba: &Self::VecBuf,
        str_d1_in: &mut Self::VecBuf,
        str_d2_in: &mut Self::VecBuf,
        stn_in: &mut Self::VecBuf,
        gpi_in: &mut Self::VecBuf,
        gpe_in: &mut Self::VecBuf,
    ) -> Result<()> {
        let k = util.data.len();
        let stn_sum: f32 = stn_ampa.data.iter().sum();
        for i in 0..k {
            let ui = util.data[i].clamp(0.0, 1.5);
            str_d1_in.data[i] = 1.2 * ui;
            str_d2_in.data[i] = 0.8 * ui;
            stn_in.data[i] = ui - gpe_gaba.data[i];
            gpi_in.data[i] = -str_d1_gaba.data[i] + 0.9 * stn_sum - 0.3 * gpe_gaba.data[i];
            gpe_in.data[i] = -str_d2_gaba.data[i] + 0.9 * stn_sum;
        }
        Ok(())
    }

    fn bg_prepare_thalamus_input(
        &self,
        gpi_dec: &Self::VecBuf,
        thal_filt: &Self::VecBuf,
        thal_in: &mut Self::VecBuf,
    ) -> Result<()> {
        let k = gpi_dec.data.len();
        let thal_sum: f32 = thal_filt.data.iter().sum();
        for i in 0..k {
            let inhib_others = thal_sum - thal_filt.data[i];
            thal_in.data[i] = (1.0 - 3.0 * gpi_dec.data[i] - inhib_others).clamp(-2.0, 1.5);
        }
        Ok(())
    }

    fn dump_slab_state(&self, slab: &Self::SlabHandle) -> Result<SlabMutableState> {
        Ok(SlabMutableState {
            voltage: slab.voltage.clone(),
            refractory_time: slab.refractory_time.clone(),
            pre_filtered: slab.pre_filtered.clone(),
            plastic_decoders: if slab.spec.plastic.has_pre_filtered() {
                Some(slab.decoders.clone())
            } else {
                None
            },
            plastic_encoders: if slab.spec.plastic.has_voja() {
                Some(slab.scaled_encoders.clone())
            } else {
                None
            },
        })
    }

    fn load_slab_state(&self, slab: &mut Self::SlabHandle, state: &SlabMutableState) -> Result<()> {
        if state.voltage.len() != slab.voltage.len() {
            return Err(NefError::DimensionMismatch {
                expected: slab.voltage.len(),
                got: state.voltage.len(),
            });
        }
        slab.voltage.copy_from_slice(&state.voltage);
        slab.refractory_time.copy_from_slice(&state.refractory_time);
        if let (Some(dst), Some(src)) = (&mut slab.pre_filtered, &state.pre_filtered) {
            dst.copy_from_slice(src);
        }
        if let Some(src) = &state.plastic_decoders {
            slab.decoders.copy_from_slice(src);
        }
        if let Some(src) = &state.plastic_encoders {
            slab.scaled_encoders.copy_from_slice(src);
        }
        Ok(())
    }

    fn dump_conv_state(&self, layer: &Self::ConvHandle) -> Result<ConvMutableState> {
        Ok(ConvMutableState {
            voltage: layer.voltage.clone(),
            refractory_time: layer.refractory_time.clone(),
            lowpass_out: layer.lowpass_out.clone(),
        })
    }

    fn load_conv_state(
        &self,
        layer: &mut Self::ConvHandle,
        state: &ConvMutableState,
    ) -> Result<()> {
        if state.voltage.len() != layer.voltage.len() {
            return Err(NefError::DimensionMismatch {
                expected: layer.voltage.len(),
                got: state.voltage.len(),
            });
        }
        layer.voltage.copy_from_slice(&state.voltage);
        layer.refractory_time.copy_from_slice(&state.refractory_time);
        layer.lowpass_out.copy_from_slice(&state.lowpass_out);
        Ok(())
    }

    fn debug_download_decoders(&self, slab: &Self::SlabHandle) -> Result<Vec<f32>> {
        Ok(slab.decoders.clone())
    }

    fn debug_download_encoders(&self, slab: &Self::SlabHandle) -> Result<Vec<f32>> {
        Ok(slab.scaled_encoders.clone())
    }

    fn debug_download_lif_state(&self, slab: &Self::SlabHandle) -> Result<(Vec<f32>, Vec<f32>)> {
        Ok((slab.voltage.clone(), slab.refractory_time.clone()))
    }

    fn synchronize(&self) -> Result<()> {
        Ok(())
    }
}
