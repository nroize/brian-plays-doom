//! Backend abstraction unifying `nef-cpu` (multi-threaded CPU / parity) and `nef-rocm` (AMD ROCm/HIP GPU).

use crate::slab::{ConvLayerSpec, ConvMutableState, SlabMutableState, SlabSpec};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Error, Debug)]
pub enum NefError {
    #[error("dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch { expected: usize, got: usize },
    #[error("backend unavailable: {0}")]
    BackendUnavailable(String),
    #[error("device/runtime error: {0}")]
    Runtime(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("serialization error: {0}")]
    Serialization(String),
}

pub type Result<T> = std::result::Result<T, NefError>;

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct DeviceMemInfo {
    pub total_bytes: u64,
    pub used_bytes: u64,
    pub free_bytes: u64,
}

/// Uniform compute interface for the 6 core DOOM-SPAUN kernels + device vector ops.
///
/// All simulation state remains backend-resident across `dt = 1 ms` steps; only
/// coarse frame-level inputs/outputs cross the host boundary at 35 Hz.
pub trait ComputeBackend: Send + Sync {
    type SlabHandle: Send + Sync;
    type ConvHandle: Send + Sync;
    type VecBuf: Send + Sync;
    type FftPlan: Send + Sync;

    fn name(&self) -> &'static str;
    fn device_name(&self) -> String;
    fn mem_info(&self) -> DeviceMemInfo;

    /// Build a slab on device (including NEF Cholesky decoder solve) and discard
    /// temporary build artifacts (`eval_points`, `activities`, unscaled encoders).
    fn create_slab(&self, spec: &SlabSpec) -> Result<Self::SlabHandle>;

    /// Build a slab from explicit pre-solved parameters (used for exact parity tests
    /// against Python Nengo and CPU-vs-ROCm verification).
    fn create_slab_from_params(
        &self,
        spec: &SlabSpec,
        bias: &[f32],
        scaled_encoders: &[f32],
        decoders: &[f32],
        encoder_scale: Option<&[f32]>,
        init_voltage: &[f32],
    ) -> Result<Self::SlabHandle>;

    /// Create a weight-shared Spiking Conv2D + population-coded LIF layer.
    fn create_conv_layer(
        &self,
        spec: &ConvLayerSpec,
        weights: &[f32],
        conv_bias: &[f32],
    ) -> Result<Self::ConvHandle>;

    /// Allocate a zeroed backend-resident f32 vector buffer.
    fn alloc_vec(&self, len: usize) -> Result<Self::VecBuf>;
    fn vec_len(&self, buf: &Self::VecBuf) -> usize;
    fn upload_vec(&self, buf: &mut Self::VecBuf, host: &[f32]) -> Result<()>;
    fn download_vec(&self, buf: &Self::VecBuf, host: &mut [f32]) -> Result<()>;
    fn zero_vec(&self, buf: &mut Self::VecBuf) -> Result<()>;

    /// `dst[i] = a * x[i] + b * dst[i]`
    fn axpby_vec(&self, dst: &mut Self::VecBuf, a: f32, x: &Self::VecBuf, b: f32) -> Result<()>;

    /// `dst[i] = c` for all `i`
    fn fill_vec(&self, dst: &mut Self::VecBuf, val: f32) -> Result<()>;

    /// `dst[i] += val` for all `i`
    fn add_scalar_vec(&self, dst: &mut Self::VecBuf, val: f32) -> Result<()>;

    /// Create an FFT plan for `dim`-dimensional circular convolution (power of 2).
    fn create_fft_plan(&self, dim: usize) -> Result<Self::FftPlan>;

    /// Kernel 1: Fused `Encode + LIF` step -> bitpacked spikes + compacted `active_ids`.
    /// Returns the total spike count across the slab for this timestep.
    fn encode_and_lif_step(
        &self,
        slab: &mut Self::SlabHandle,
        x_in: &Self::VecBuf,
        dt: f32,
    ) -> Result<u64>;

    /// Kernel 2: Sparse `Decode` over compacted `active_ids` (with bitmask fallback on overflow).
    fn sparse_decode(
        &self,
        slab: &Self::SlabHandle,
        x_out: &mut Self::VecBuf,
        dt: f32,
    ) -> Result<()>;

    /// Convenience: Kernel 1 followed by Kernel 2.
    fn encode_lif_and_decode(
        &self,
        slab: &mut Self::SlabHandle,
        x_in: &Self::VecBuf,
        x_out: &mut Self::VecBuf,
        dt: f32,
    ) -> Result<u64> {
        let spikes = self.encode_and_lif_step(slab, x_in, dt)?;
        self.sparse_decode(slab, x_out, dt)?;
        Ok(spikes)
    }

    /// Kernel 3: Exponential moving average lowpass synapse (`state = a*state + b*input`).
    fn lowpass_step(
        &self,
        state: &mut Self::VecBuf,
        input: &Self::VecBuf,
        tau: f32,
        dt: f32,
    ) -> Result<()>;

    /// Kernel 4: FFT-accelerated circular convolution `a ⊛ b` (with optional unbinding conjugates).
    fn circconv(
        &self,
        plan: &Self::FftPlan,
        a: &Self::VecBuf,
        b: &Self::VecBuf,
        out: &mut Self::VecBuf,
        invert_a: bool,
        invert_b: bool,
    ) -> Result<()>;

    /// Kernel 5a: In-place PES decoder update using the slab's `pre_filtered` spike trace
    /// (updated during `encode_and_lif_step`) with zero delta buffer.
    /// Applies `decoders += (-lr * dt / n_per_ens) * error * pre_filtered`.
    /// Returns mean absolute decoder update magnitude for telemetry.
    fn pes_update_inplace(
        &self,
        slab: &mut Self::SlabHandle,
        error: &Self::VecBuf,
        learning_rate: f32,
        dt: f32,
    ) -> Result<f32>;

    /// Kernel 5b: In-place Voja encoder rotation using the slab's `pre_filtered` post-activity trace
    /// (updated during `encode_and_lif_step`).
    /// Applies `scaled_encoders += lr * dt * learning_signal * post_f * (scale * pre_decoded - enc)`.
    fn voja_update_inplace(
        &self,
        slab: &mut Self::SlabHandle,
        pre_decoded: &Self::VecBuf,
        learning_signal: f32,
        learning_rate: f32,
        dt: f32,
    ) -> Result<()>;

    /// Kernel 6: Weight-shared Spiking Conv2D + population-coded LIF + Lowpass readout.
    /// Returns total spike count for this conv layer.
    fn spiking_conv2d_step(
        &self,
        layer: &mut Self::ConvHandle,
        input: &Self::VecBuf,
        output: &mut Self::VecBuf,
        dt: f32,
    ) -> Result<u64>;

    /// Extract mutable slab state for fast checkpointing.
    fn dump_slab_state(&self, slab: &Self::SlabHandle) -> Result<SlabMutableState>;
    /// Restore mutable slab state from a checkpoint.
    fn load_slab_state(&self, slab: &mut Self::SlabHandle, state: &SlabMutableState) -> Result<()>;

    /// Extract mutable conv layer state for fast checkpointing.
    fn dump_conv_state(&self, layer: &Self::ConvHandle) -> Result<ConvMutableState>;
    /// Restore mutable conv layer state from a checkpoint.
    fn load_conv_state(&self, layer: &mut Self::ConvHandle, state: &ConvMutableState) -> Result<()>;

    /// Read back slab decoders (primarily for unit tests / parity verification).
    fn debug_download_decoders(&self, slab: &Self::SlabHandle) -> Result<Vec<f32>>;
    /// Read back slab encoders (primarily for unit tests / parity verification).
    fn debug_download_encoders(&self, slab: &Self::SlabHandle) -> Result<Vec<f32>>;
    /// Read back slab voltage & refractory state (primarily for unit tests / parity verification).
    fn debug_download_lif_state(&self, slab: &Self::SlabHandle) -> Result<(Vec<f32>, Vec<f32>)>;

    /// Ensure all asynchronous device work has completed.
    fn synchronize(&self) -> Result<()>;
}
