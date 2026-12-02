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

    /// Begin a batched GPU frame (e.g. open an asynchronous Metal command buffer).
    /// All inner `dt = 1 ms` steps enqueued between `begin_frame` and `flush_frame`
    /// execute asynchronously on device with zero host-device sync stalls.
    fn begin_frame(&self) -> Result<()> {
        Ok(())
    }

    /// Commit and wait for all work enqueued since `begin_frame`.
    fn flush_frame(&self) -> Result<()> {
        self.synchronize()
    }

    /// Kernel 1: Fused `Encode + LIF` step -> bitpacked spikes + compacted `active_ids`.
    /// Accumulates spike count on-device (read once per frame via `take_slab_spikes`).
    fn encode_and_lif_step(
        &self,
        slab: &mut Self::SlabHandle,
        x_in: &Self::VecBuf,
        dt: f32,
    ) -> Result<()>;

    /// Kernel 2: Sparse `Decode` reading `active_count` on-device (with bitmask fallback on overflow).
    fn sparse_decode(
        &self,
        slab: &Self::SlabHandle,
        x_out: &mut Self::VecBuf,
        dt: f32,
    ) -> Result<()>;

    /// Convenience: Kernel 1 followed by Kernel 2 (zero host sync between them).
    fn encode_lif_and_decode(
        &self,
        slab: &mut Self::SlabHandle,
        x_in: &Self::VecBuf,
        x_out: &mut Self::VecBuf,
        dt: f32,
    ) -> Result<()> {
        self.encode_and_lif_step(slab, x_in, dt)?;
        self.sparse_decode(slab, x_out, dt)
    }

    /// Read and reset the accumulated spike count on `slab` since the last call (called at 35 Hz).
    fn take_slab_spikes(&self, slab: &mut Self::SlabHandle) -> Result<u64>;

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
    /// Accumulates update magnitude on-device (read once per frame via `take_slab_pes_delta`).
    fn pes_update_inplace(
        &self,
        slab: &mut Self::SlabHandle,
        error: &Self::VecBuf,
        learning_rate: f32,
        dt: f32,
    ) -> Result<()>;

    /// Read and reset the mean absolute PES decoder delta accumulated on `slab` (called at 35 Hz).
    fn take_slab_pes_delta(&self, slab: &mut Self::SlabHandle) -> Result<f32>;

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
    /// Accumulates spike count on-device (read once per frame via `take_conv_spikes`).
    fn spiking_conv2d_step(
        &self,
        layer: &mut Self::ConvHandle,
        input: &Self::VecBuf,
        output: &mut Self::VecBuf,
        dt: f32,
    ) -> Result<()>;

    /// Read and reset the accumulated spike count on `layer` since the last call (called at 35 Hz).
    fn take_conv_spikes(&self, layer: &mut Self::ConvHandle) -> Result<u64>;

    /// Device-side Basal Ganglia Gurney-Prescott-Redgrave nuclei input routing (zero per-tick sync).
    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<()>;

    /// Device-side Thalamus mutually-inhibitory input computation (zero per-tick sync).
    fn bg_prepare_thalamus_input(
        &self,
        gpi_dec: &Self::VecBuf,
        thal_filt: &Self::VecBuf,
        thal_in: &mut Self::VecBuf,
    ) -> Result<()>;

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
