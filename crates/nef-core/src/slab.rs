//! Slab specifications, VRAM estimators, and checkpoint state structs.

use crate::lif::LifParams;
use serde::{Deserialize, Serialize};

/// Online plasticity mode for a `LifSlab`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum PlasticMode {
    /// Static NEF-compiled encoders & decoders (zero extra per-neuron state).
    None,
    /// Prescribed Error Sensitivity (PES) online decoder learning.
    Pes { learning_rate: f32, pre_tau: f32 },
    /// Vector Oja (Voja) encoder adaptation + PES decoder learning (place cells).
    VojaPes {
        voja_lr: f32,
        pes_lr: f32,
        pre_tau: f32,
    },
}

impl PlasticMode {
    #[inline]
    pub fn has_pre_filtered(&self) -> bool {
        !matches!(self, PlasticMode::None)
    }

    #[inline]
    pub fn has_voja(&self) -> bool {
        matches!(self, PlasticMode::VojaPes { .. })
    }

    #[inline]
    pub fn pre_tau(&self) -> f32 {
        match *self {
            PlasticMode::None => 0.0,
            PlasticMode::Pes { pre_tau, .. } => pre_tau,
            PlasticMode::VojaPes { pre_tau, .. } => pre_tau,
        }
    }
}

/// Target function solved by the NEF L2-regularized Cholesky decoder solver.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum DecoderTarget {
    /// Identity function `f(x) = x` (used for SSP buffers, working memory, motor).
    Identity,
    /// Element-wise square `f(x) = x^2` (used for NEF Product / circular convolution).
    Square,
    /// Piece-wise linear threshold `f(x) = max(0, slope * (x - threshold))` (Basal Ganglia nuclei).
    ThresholdLinear { threshold: f32, slope: f32 },
    /// Zero-initialized decoders (for pure online PES-learned mappings).
    Zero,
}

impl DecoderTarget {
    #[inline]
    pub fn eval_1d(&self, x: f32) -> f32 {
        match *self {
            DecoderTarget::Identity => x,
            DecoderTarget::Square => x * x,
            DecoderTarget::ThresholdLinear { threshold, slope } => {
                if x < threshold {
                    0.0
                } else {
                    slope * (x - threshold)
                }
            }
            DecoderTarget::Zero => 0.0,
        }
    }
}

/// Encoder distribution mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EncoderInit {
    /// Uniform on the unit `ens_dim`-sphere (`{-1, +1}` for 1D, unit circle for 2D).
    UniformSphere,
    /// Strictly positive `+1.0` encoders (Nengo `Choice([[1.0]])`, used in BG & Thalamus).
    PositiveOnly,
}

/// Specification of a contiguous pure-f32 slab of uniform-dimension LIF ensembles.
///
/// Multiple sub-ensembles (`groups_per_logical`) may represent each logical slot
/// in `[0..n_logical_dims)`, keeping every individual Cholesky solve small
/// (`neurons_per_ens <= 128`) while scaling smoothly up to >1B neurons.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SlabSpec {
    pub name: String,
    /// Number of logical ensemble slots (e.g. `D = 65536` for SSP, `8` for BG actions).
    pub n_logical_dims: usize,
    /// Number of independent sub-ensembles averaged per logical slot.
    pub groups_per_logical: usize,
    /// Neurons per sub-ensemble (recommended 50..128 for fast GPU LDS Cholesky).
    pub neurons_per_ens: u32,
    /// Input dimensionality per sub-ensemble (`1` or `2`).
    pub ens_dim: u32,
    /// Decoded output dimensionality per sub-ensemble (`1` or `2`).
    pub out_dim: u32,
    /// Representational radius of each sub-ensemble.
    pub radius: f32,
    /// Uniform range `(low, high)` for neuron max firing rates (Hz).
    pub max_rates: (f32, f32),
    /// Uniform range `(low, high)` for neuron tuning-curve x-intercepts.
    pub intercepts: (f32, f32),
    /// Encoder distribution.
    pub encoder_init: EncoderInit,
    /// Decoded function solved by NEF ridge regression.
    pub decoder_target: DecoderTarget,
    /// LIF neuron parameters (`tau_rc`, `tau_ref`, `min_voltage`, `amplitude`).
    pub lif: LifParams,
    /// Online learning rule configuration.
    pub plastic: PlasticMode,
    /// L2 regularization fraction (matching `nengo.solvers.LstsqL2(reg=0.1)`).
    pub reg: f32,
    /// Deterministic RNG seed for reproducible initialization without storing static weights.
    pub seed: u64,
}

impl SlabSpec {
    #[inline]
    pub fn n_ensembles(&self) -> usize {
        self.n_logical_dims * self.groups_per_logical
    }

    #[inline]
    pub fn n_neurons(&self) -> usize {
        self.n_ensembles() * self.neurons_per_ens as usize
    }

    #[inline]
    pub fn input_vec_len(&self) -> usize {
        self.n_logical_dims * self.ens_dim as usize
    }

    #[inline]
    pub fn output_vec_len(&self) -> usize {
        self.n_logical_dims * self.out_dim as usize
    }

    #[inline]
    pub fn spike_words(&self) -> usize {
        self.n_neurons().div_ceil(32)
    }

    /// Persistent pure-f32 VRAM footprint in bytes (excluding shared `active_ids` scratch).
    pub fn estimated_vram_bytes(&self) -> u64 {
        let n = self.n_neurons() as u64;
        let d_in = self.ens_dim as u64;
        let d_out = self.out_dim as u64;

        let voltage = 4 * n;
        let refractory = 4 * n;
        let bias = 4 * n;
        let encoders = 4 * d_in * n;
        let decoders = 4 * d_out * n;
        let spikes_bits = 4 * (self.spike_words() as u64);
        let pre_filtered = if self.plastic.has_pre_filtered() {
            4 * n
        } else {
            0
        };
        let encoder_scale = if self.plastic.has_voja() { 4 * n } else { 0 };

        voltage
            + refractory
            + bias
            + encoders
            + decoders
            + spikes_bits
            + pre_filtered
            + encoder_scale
    }

    /// Bytes saved to disk in a fast pause/resume checkpoint (mutable state only).
    pub fn checkpoint_mutable_bytes(&self) -> u64 {
        let n = self.n_neurons() as u64;
        let mut bytes = 8 * n; // voltage + refractory_time
        if self.plastic.has_pre_filtered() {
            bytes += 4 * n; // pre_filtered
            bytes += 4 * (self.out_dim as u64) * n; // plastic decoders
        }
        if self.plastic.has_voja() {
            bytes += 4 * (self.ens_dim as u64) * n; // plastic scaled_encoders
        }
        bytes
    }

    /// Number of evaluation points used by the NEF solver per sub-ensemble.
    pub fn n_eval_points(&self) -> usize {
        match self.ens_dim {
            1 => 128,
            2 => 256,
            _ => 256,
        }
    }
}

/// Weight-shared Spiking Conv2D + population-coded LIF layer (Visual Cortex).
///
/// Computes a standard 2D convolution (`in_c -> out_c_base`), then drives
/// `pop_per_channel` distinct LIF neurons per `(out_c_base, y, x)` with diverse
/// `(gain, bias)` tuning curves and averages their lowpass-filtered spikes back
/// into `out_c_base` rate channels.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConvLayerSpec {
    pub name: String,
    pub in_h: usize,
    pub in_w: usize,
    pub in_c: usize,
    pub out_c_base: usize,
    /// Number of distinct LIF neurons population-coding each base feature map pixel.
    pub pop_per_channel: usize,
    pub kernel_size: usize,
    pub stride: usize,
    pub pad: usize,
    pub tau_syn: f32,
    pub lif: LifParams,
    pub seed: u64,
}

impl ConvLayerSpec {
    #[inline]
    pub fn out_h(&self) -> usize {
        (self.in_h + 2 * self.pad - self.kernel_size) / self.stride + 1
    }

    #[inline]
    pub fn out_w(&self) -> usize {
        (self.in_w + 2 * self.pad - self.kernel_size) / self.stride + 1
    }

    #[inline]
    pub fn n_neurons(&self) -> usize {
        self.out_h() * self.out_w() * self.out_c_base * self.pop_per_channel
    }

    #[inline]
    pub fn weight_len(&self) -> usize {
        self.out_c_base * self.in_c * self.kernel_size * self.kernel_size
    }

    #[inline]
    pub fn output_vec_len(&self) -> usize {
        self.out_c_base * self.out_h() * self.out_w()
    }

    #[inline]
    pub fn spike_words(&self) -> usize {
        self.n_neurons().div_ceil(32)
    }

    /// Persistent pure-f32 VRAM footprint in bytes.
    pub fn estimated_vram_bytes(&self) -> u64 {
        let n = self.n_neurons() as u64;
        let out_base = self.output_vec_len() as u64;
        let w = self.weight_len() as u64;
        let pop = (self.out_c_base * self.pop_per_channel) as u64;

        let voltage = 4 * n;
        let refractory = 4 * n;
        let spikes_bits = 4 * (self.spike_words() as u64);
        let lowpass_out = 4 * out_base;
        let weights = 4 * w + 4 * (self.out_c_base as u64);
        let pop_params = 8 * pop; // shared per-(channel, pop) gain & bias

        voltage + refractory + spikes_bits + lowpass_out + weights + pop_params
    }

    pub fn checkpoint_mutable_bytes(&self) -> u64 {
        let n = self.n_neurons() as u64;
        let out_base = self.output_vec_len() as u64;
        8 * n + 4 * out_base
    }
}

/// Host-side mutable state snapshot of a `LifSlab` for fast checkpointing.
#[derive(Clone, Debug, Default)]
pub struct SlabMutableState {
    pub voltage: Vec<f32>,
    pub refractory_time: Vec<f32>,
    pub pre_filtered: Option<Vec<f32>>,
    pub plastic_decoders: Option<Vec<f32>>,
    pub plastic_encoders: Option<Vec<f32>>,
}

/// Host-side mutable state snapshot of a `ConvLayer` for fast checkpointing.
#[derive(Clone, Debug, Default)]
pub struct ConvMutableState {
    pub voltage: Vec<f32>,
    pub refractory_time: Vec<f32>,
    pub lowpass_out: Vec<f32>,
}
