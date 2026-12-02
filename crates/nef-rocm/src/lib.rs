//! AMD ROCm / HIP GPU Backend (`HipBackend`) for Windows and Linux AMD GPUs,
//! plus CPU-sim verification support via dynamic library loading.

pub mod ffi;

use ffi::{HipApi, NefConvLayerDesc, NefLifSlabDesc, NefSlabBuildParams};
use nef_core::{
    ComputeBackend, ConvLayerSpec, ConvMutableState, DecoderTarget, DeterministicRng,
    DeviceMemInfo, EncoderInit, LowpassCoeffs, NefError, Result, SlabMutableState, SlabSpec,
};
use std::ffi::{c_void, CStr};
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Typed RAII GPU device buffer (automatically calls `hipFree` on Drop).
pub struct DeviceBuf<T> {
    api: Arc<HipApi>,
    ptr: *mut T,
    len: usize,
    _marker: PhantomData<T>,
}

unsafe impl<T: Send> Send for DeviceBuf<T> {}
unsafe impl<T: Sync> Sync for DeviceBuf<T> {}

impl<T> DeviceBuf<T> {
    fn alloc(api: Arc<HipApi>, len: usize) -> Result<Self> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| NefError::Runtime("allocation byte size overflow".into()))?;
        let mut raw: *mut c_void = std::ptr::null_mut();
        let code = unsafe { (api.malloc)(&mut raw, bytes) };
        api.check(code, "hipMalloc")?;
        Ok(Self {
            api,
            ptr: raw as *mut T,
            len,
            _marker: PhantomData,
        })
    }

    fn alloc_zeroed(api: Arc<HipApi>, len: usize) -> Result<Self> {
        let buf = Self::alloc(api, len)?;
        buf.zero()?;
        Ok(buf)
    }

    fn zero(&self) -> Result<()> {
        let bytes = self.len * std::mem::size_of::<T>();
        let code = unsafe { (self.api.memset_zero)(self.ptr as *mut c_void, bytes) };
        self.api.check(code, "hipMemset")
    }

    fn copy_from_slice(&mut self, host: &[T]) -> Result<()> {
        if host.len() != self.len {
            return Err(NefError::DimensionMismatch {
                expected: self.len,
                got: host.len(),
            });
        }
        let bytes = self.len * std::mem::size_of::<T>();
        let code = unsafe {
            (self.api.memcpy_h2d)(self.ptr as *mut c_void, host.as_ptr() as *const c_void, bytes)
        };
        self.api.check(code, "hipMemcpy H2D")
    }

    fn copy_to_slice(&self, host: &mut [T]) -> Result<()> {
        if host.len() != self.len {
            return Err(NefError::DimensionMismatch {
                expected: self.len,
                got: host.len(),
            });
        }
        let bytes = self.len * std::mem::size_of::<T>();
        let code = unsafe {
            (self.api.memcpy_d2h)(
                host.as_mut_ptr() as *mut c_void,
                self.ptr as *const c_void,
                bytes,
            )
        };
        self.api.check(code, "hipMemcpy D2H")
    }

    fn to_vec(&self) -> Result<Vec<T>>
    where
        T: Default + Clone,
    {
        let mut out = vec![T::default(); self.len];
        self.copy_to_slice(&mut out)?;
        Ok(out)
    }

    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<T> Drop for DeviceBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = (self.api.free)(self.ptr as *mut c_void);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Contiguous pure-f32 GPU LIF slab matching the SoA layout.
pub struct LifSlabGpu {
    pub spec: SlabSpec,
    pub active_cap: u32,
    pub frame_pes_steps: u32,

    pub voltage: DeviceBuf<f32>,
    pub refractory_time: DeviceBuf<f32>,
    pub bias: DeviceBuf<f32>,
    pub scaled_encoders: DeviceBuf<f32>,
    pub decoders: DeviceBuf<f32>,
    pub spikes_bits: DeviceBuf<u32>,
    pub active_ids: DeviceBuf<u32>,
    pub active_count: DeviceBuf<u32>,
    pub frame_spikes: DeviceBuf<u64>,
    pub frame_pes_sum: DeviceBuf<f32>,
    pub pre_filtered: Option<DeviceBuf<f32>>,
    pub encoder_scale: Option<DeviceBuf<f32>>,
}

impl LifSlabGpu {
    fn desc(&self) -> NefLifSlabDesc {
        NefLifSlabDesc {
            n_neurons: self.spec.n_neurons() as u64,
            n_ensembles: self.spec.n_ensembles() as u64,
            n_logical_dims: self.spec.n_logical_dims as u64,
            groups_per_logical: self.spec.groups_per_logical as u64,
            neurons_per_ens: self.spec.neurons_per_ens,
            ens_dim: self.spec.ens_dim,
            out_dim: self.spec.out_dim,
            active_cap: self.active_cap,
            tau_rc: self.spec.lif.tau_rc,
            tau_ref: self.spec.lif.tau_ref,
            min_voltage: self.spec.lif.min_voltage,
            amplitude: self.spec.lif.amplitude,
            pre_tau: self.spec.plastic.pre_tau(),
            voltage: self.voltage.ptr,
            refractory_time: self.refractory_time.ptr,
            bias: self.bias.ptr,
            scaled_encoders: self.scaled_encoders.ptr,
            decoders: self.decoders.ptr,
            spikes_bits: self.spikes_bits.ptr,
            active_ids: self.active_ids.ptr,
            active_count: self.active_count.ptr,
            frame_spikes: self.frame_spikes.ptr,
            frame_pes_sum: self.frame_pes_sum.ptr,
            pre_filtered: self
                .pre_filtered
                .as_ref()
                .map_or(std::ptr::null_mut(), |b| b.ptr),
            encoder_scale: self
                .encoder_scale
                .as_ref()
                .map_or(std::ptr::null_mut(), |b| b.ptr),
        }
    }
}

pub struct ConvLayerGpu {
    pub spec: ConvLayerSpec,
    pub weights: DeviceBuf<f32>,
    pub conv_bias: DeviceBuf<f32>,
    pub pop_gain: DeviceBuf<f32>,
    pub pop_bias: DeviceBuf<f32>,
    pub voltage: DeviceBuf<f32>,
    pub refractory_time: DeviceBuf<f32>,
    pub spikes_bits: DeviceBuf<u32>,
    pub lowpass_out: DeviceBuf<f32>,
    pub spike_counter: DeviceBuf<u64>,
}

impl ConvLayerGpu {
    fn desc(&self) -> NefConvLayerDesc {
        NefConvLayerDesc {
            in_h: self.spec.in_h as u32,
            in_w: self.spec.in_w as u32,
            in_c: self.spec.in_c as u32,
            out_h: self.spec.out_h() as u32,
            out_w: self.spec.out_w() as u32,
            out_c_base: self.spec.out_c_base as u32,
            pop_per_channel: self.spec.pop_per_channel as u32,
            kernel_size: self.spec.kernel_size as u32,
            stride: self.spec.stride as u32,
            pad: self.spec.pad as u32,
            tau_syn: self.spec.tau_syn,
            tau_rc: self.spec.lif.tau_rc,
            tau_ref: self.spec.lif.tau_ref,
            min_voltage: self.spec.lif.min_voltage,
            amplitude: self.spec.lif.amplitude,
            weights: self.weights.ptr,
            conv_bias: self.conv_bias.ptr,
            pop_gain: self.pop_gain.ptr,
            pop_bias: self.pop_bias.ptr,
            voltage: self.voltage.ptr,
            refractory_time: self.refractory_time.ptr,
            spikes_bits: self.spikes_bits.ptr,
            lowpass_out: self.lowpass_out.ptr,
            spike_counter: self.spike_counter.ptr,
        }
    }
}

pub struct HipFftPlan {
    api: Arc<HipApi>,
    pub dim: usize,
    raw: *mut c_void,
}

unsafe impl Send for HipFftPlan {}
unsafe impl Sync for HipFftPlan {}

impl Drop for HipFftPlan {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = (self.api.fft_plan_destroy)(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

#[derive(Clone)]
pub struct HipBackend {
    api: Arc<HipApi>,
    device_id: i32,
    dev_name: String,
}

impl HipBackend {
    /// Discover and initialize the ROCm/HIP backend on `device_id` (usually `0`).
    pub fn try_new(device_id: i32) -> Result<Self> {
        let path = discover_kernel_library().ok_or_else(|| {
            NefError::BackendUnavailable(
                "nef_rocm_kernels library not found. Set DOOM_SPAUN_ROCM_LIB or build with AMD HIP SDK (see docs/WINDOWS_ROCM_RUNBOOK.md).".into(),
            )
        })?;
        Self::from_library_path(&path, device_id)
    }

    /// Explicitly load a specific shared kernel library (also used on Mac with CPU-sim `.dylib`).
    pub fn from_library_path(path: &Path, device_id: i32) -> Result<Self> {
        let api = Arc::new(HipApi::load(path)?);
        let code = unsafe { (api.init)(device_id) };
        api.check(code, "nef_hip_init")?;

        let mut name_buf = [0u8; 256];
        let name_code = unsafe {
            (api.device_name)(
                device_id,
                name_buf.as_mut_ptr() as *mut std::ffi::c_char,
                name_buf.len(),
            )
        };
        let dev_name = if name_code == ffi::NEF_OK {
            unsafe { CStr::from_ptr(name_buf.as_ptr() as *const std::ffi::c_char) }
                .to_string_lossy()
                .into_owned()
        } else {
            format!("AMD HIP GPU #{device_id}")
        };

        Ok(Self {
            api,
            device_id,
            dev_name,
        })
    }

    pub fn device_id(&self) -> i32 {
        self.device_id
    }
}

fn discover_kernel_library() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("DOOM_SPAUN_ROCM_LIB") {
        let p = PathBuf::from(explicit);
        if p.exists() {
            return Some(p);
        }
    }
    if let Some(compile_time) = option_env!("NEF_ROCM_LIB_PATH") {
        let p = PathBuf::from(compile_time);
        if p.exists() {
            return Some(p);
        }
    }

    let filenames: &[&str] = if cfg!(target_os = "windows") {
        &["nef_rocm_kernels.dll"]
    } else if cfg!(target_os = "macos") {
        &["libnef_rocm_kernels_cpusim.dylib", "libnef_rocm_kernels.dylib"]
    } else {
        &["libnef_rocm_kernels.so"]
    };

    let mut search_dirs: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            search_dirs.push(parent.to_path_buf());
            if let Some(grand) = parent.parent() {
                search_dirs.push(grand.to_path_buf());
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        search_dirs.push(cwd.clone());
        search_dirs.push(cwd.join("target").join("release"));
        search_dirs.push(cwd.join("target").join("debug"));
    }

    for dir in search_dirs {
        for fname in filenames {
            let cand = dir.join(fname);
            if cand.exists() {
                return Some(cand);
            }
        }
    }
    None
}

fn spec_to_build_params(spec: &SlabSpec) -> NefSlabBuildParams {
    let (decoder_target, target_threshold, target_slope) = match spec.decoder_target {
        DecoderTarget::Identity => (0u32, 0.0, 1.0),
        DecoderTarget::Square => (1u32, 0.0, 1.0),
        DecoderTarget::ThresholdLinear { threshold, slope } => (2u32, threshold, slope),
        DecoderTarget::Zero => (3u32, 0.0, 0.0),
    };
    let encoder_init = match spec.encoder_init {
        EncoderInit::UniformSphere => 0u32,
        EncoderInit::PositiveOnly => 1u32,
    };
    NefSlabBuildParams {
        n_logical_dims: spec.n_logical_dims as u64,
        groups_per_logical: spec.groups_per_logical as u64,
        neurons_per_ens: spec.neurons_per_ens,
        ens_dim: spec.ens_dim,
        out_dim: spec.out_dim,
        encoder_init,
        decoder_target,
        n_eval_points: spec.n_eval_points() as u32,
        has_voja: if spec.plastic.has_voja() { 1 } else { 0 },
        radius: spec.radius,
        max_rate_low: spec.max_rates.0,
        max_rate_high: spec.max_rates.1,
        intercept_low: spec.intercepts.0,
        intercept_high: spec.intercepts.1,
        target_threshold,
        target_slope,
        reg: spec.reg,
        tau_rc: spec.lif.tau_rc,
        tau_ref: spec.lif.tau_ref,
        amplitude: spec.lif.amplitude,
        seed: spec.seed,
    }
}

impl ComputeBackend for HipBackend {
    type SlabHandle = LifSlabGpu;
    type ConvHandle = ConvLayerGpu;
    type VecBuf = DeviceBuf<f32>;
    type FftPlan = HipFftPlan;

    fn name(&self) -> &'static str {
        "nef-rocm (HIP)"
    }

    fn device_name(&self) -> String {
        self.dev_name.clone()
    }

    fn mem_info(&self) -> DeviceMemInfo {
        let mut free = 0u64;
        let mut total = 0u64;
        let code = unsafe { (self.api.mem_info)(&mut free, &mut total) };
        if code == ffi::NEF_OK {
            DeviceMemInfo {
                total_bytes: total,
                free_bytes: free,
                used_bytes: total.saturating_sub(free),
            }
        } else {
            DeviceMemInfo::default()
        }
    }

    fn create_slab(&self, spec: &SlabSpec) -> Result<Self::SlabHandle> {
        let n = spec.n_neurons();
        let active_cap = ((n / 8).max(4096).min(n.max(1)).min(16_000_000)) as u32;

        let mut voltage = DeviceBuf::alloc(self.api.clone(), n)?;
        let refractory_time = DeviceBuf::alloc_zeroed(self.api.clone(), n)?;
        let mut bias = DeviceBuf::alloc(self.api.clone(), n)?;
        let mut scaled_encoders = DeviceBuf::alloc(self.api.clone(), n * spec.ens_dim as usize)?;
        let mut decoders = DeviceBuf::alloc(self.api.clone(), n * spec.out_dim as usize)?;
        let spikes_bits = DeviceBuf::alloc_zeroed(self.api.clone(), spec.spike_words())?;
        let active_ids = DeviceBuf::alloc(self.api.clone(), active_cap as usize)?;
        let active_count = DeviceBuf::alloc_zeroed(self.api.clone(), 1)?;
        let frame_spikes = DeviceBuf::alloc_zeroed(self.api.clone(), 1)?;
        let frame_pes_sum = DeviceBuf::alloc_zeroed(self.api.clone(), 1)?;
        let pre_filtered = if spec.plastic.has_pre_filtered() {
            Some(DeviceBuf::alloc_zeroed(self.api.clone(), n)?)
        } else {
            None
        };
        let mut encoder_scale = if spec.plastic.has_voja() {
            Some(DeviceBuf::alloc(self.api.clone(), n)?)
        } else {
            None
        };

        let params = spec_to_build_params(spec);
        let scale_ptr = encoder_scale
            .as_mut()
            .map_or(std::ptr::null_mut(), |b| b.as_mut_ptr());
        let code = unsafe {
            (self.api.build_slab)(
                &params,
                bias.as_mut_ptr(),
                scaled_encoders.as_mut_ptr(),
                decoders.as_mut_ptr(),
                scale_ptr,
                voltage.as_mut_ptr(),
            )
        };
        self.api.check(code, "nef_hip_build_slab")?;

        Ok(LifSlabGpu {
            spec: spec.clone(),
            active_cap,
            frame_pes_steps: 0,
            voltage,
            refractory_time,
            bias,
            scaled_encoders,
            decoders,
            spikes_bits,
            active_ids,
            active_count,
            frame_spikes,
            frame_pes_sum,
            pre_filtered,
            encoder_scale,
        })
    }

    fn create_slab_from_params(
        &self,
        spec: &SlabSpec,
        bias_h: &[f32],
        scaled_encoders_h: &[f32],
        decoders_h: &[f32],
        encoder_scale_h: Option<&[f32]>,
        init_voltage_h: &[f32],
    ) -> Result<Self::SlabHandle> {
        let n = spec.n_neurons();
        let active_cap = ((n / 8).max(4096).min(n.max(1)).min(16_000_000)) as u32;

        let mut voltage = DeviceBuf::alloc(self.api.clone(), n)?;
        voltage.copy_from_slice(init_voltage_h)?;
        let refractory_time = DeviceBuf::alloc_zeroed(self.api.clone(), n)?;
        let mut bias = DeviceBuf::alloc(self.api.clone(), n)?;
        bias.copy_from_slice(bias_h)?;
        let mut scaled_encoders = DeviceBuf::alloc(self.api.clone(), n * spec.ens_dim as usize)?;
        scaled_encoders.copy_from_slice(scaled_encoders_h)?;
        let mut decoders = DeviceBuf::alloc(self.api.clone(), n * spec.out_dim as usize)?;
        decoders.copy_from_slice(decoders_h)?;
        let spikes_bits = DeviceBuf::alloc_zeroed(self.api.clone(), spec.spike_words())?;
        let active_ids = DeviceBuf::alloc(self.api.clone(), active_cap as usize)?;
        let active_count = DeviceBuf::alloc_zeroed(self.api.clone(), 1)?;
        let frame_spikes = DeviceBuf::alloc_zeroed(self.api.clone(), 1)?;
        let frame_pes_sum = DeviceBuf::alloc_zeroed(self.api.clone(), 1)?;
        let pre_filtered = if spec.plastic.has_pre_filtered() {
            Some(DeviceBuf::alloc_zeroed(self.api.clone(), n)?)
        } else {
            None
        };
        let encoder_scale = if spec.plastic.has_voja() {
            let mut buf = DeviceBuf::alloc(self.api.clone(), n)?;
            if let Some(s) = encoder_scale_h {
                buf.copy_from_slice(s)?;
            } else {
                let d = spec.ens_dim as usize;
                let inferred: Vec<f32> = (0..n)
                    .map(|i| {
                        let mut ss = 0.0_f32;
                        for k in 0..d {
                            let v = scaled_encoders_h[i * d + k];
                            ss += v * v;
                        }
                        ss.sqrt()
                    })
                    .collect();
                buf.copy_from_slice(&inferred)?;
            }
            Some(buf)
        } else {
            None
        };

        Ok(LifSlabGpu {
            spec: spec.clone(),
            active_cap,
            frame_pes_steps: 0,
            voltage,
            refractory_time,
            bias,
            scaled_encoders,
            decoders,
            spikes_bits,
            active_ids,
            active_count,
            frame_spikes,
            frame_pes_sum,
            pre_filtered,
            encoder_scale,
        })
    }

    fn create_conv_layer(
        &self,
        spec: &ConvLayerSpec,
        weights_h: &[f32],
        conv_bias_h: &[f32],
    ) -> Result<Self::ConvHandle> {
        let n_pop = spec.out_c_base * spec.pop_per_channel;
        let mut pop_gain_h = Vec::with_capacity(n_pop);
        let mut pop_bias_h = Vec::with_capacity(n_pop);
        let mut rng = DeterministicRng::from_seed(spec.seed);
        for _ in 0..n_pop {
            let max_rate = rng.uniform_range(180.0, 220.0);
            let intercept = rng.uniform_range(-0.02, 0.05);
            let (g, b) = spec.lif.gain_bias(max_rate, intercept);
            pop_gain_h.push(g);
            pop_bias_h.push(b);
        }

        let n = spec.n_neurons();
        let mut init_v = Vec::with_capacity(n);
        for _ in 0..n {
            init_v.push(rng.uniform01());
        }

        let mut weights = DeviceBuf::alloc(self.api.clone(), weights_h.len())?;
        weights.copy_from_slice(weights_h)?;
        let mut conv_bias = DeviceBuf::alloc(self.api.clone(), conv_bias_h.len())?;
        conv_bias.copy_from_slice(conv_bias_h)?;
        let mut pop_gain = DeviceBuf::alloc(self.api.clone(), n_pop)?;
        pop_gain.copy_from_slice(&pop_gain_h)?;
        let mut pop_bias = DeviceBuf::alloc(self.api.clone(), n_pop)?;
        pop_bias.copy_from_slice(&pop_bias_h)?;
        let mut voltage = DeviceBuf::alloc(self.api.clone(), n)?;
        voltage.copy_from_slice(&init_v)?;
        let refractory_time = DeviceBuf::alloc_zeroed(self.api.clone(), n)?;
        let spikes_bits = DeviceBuf::alloc_zeroed(self.api.clone(), spec.spike_words())?;
        let lowpass_out = DeviceBuf::alloc_zeroed(self.api.clone(), spec.output_vec_len())?;
        let spike_counter = DeviceBuf::alloc_zeroed(self.api.clone(), 1)?;

        Ok(ConvLayerGpu {
            spec: spec.clone(),
            weights,
            conv_bias,
            pop_gain,
            pop_bias,
            voltage,
            refractory_time,
            spikes_bits,
            lowpass_out,
            spike_counter,
        })
    }

    fn alloc_vec(&self, len: usize) -> Result<Self::VecBuf> {
        DeviceBuf::alloc_zeroed(self.api.clone(), len)
    }

    fn vec_len(&self, buf: &Self::VecBuf) -> usize {
        buf.len()
    }

    fn upload_vec(&self, buf: &mut Self::VecBuf, host: &[f32]) -> Result<()> {
        buf.copy_from_slice(host)
    }

    fn download_vec(&self, buf: &Self::VecBuf, host: &mut [f32]) -> Result<()> {
        buf.copy_to_slice(host)
    }

    fn zero_vec(&self, buf: &mut Self::VecBuf) -> Result<()> {
        buf.zero()
    }

    fn axpby_vec(&self, dst: &mut Self::VecBuf, a: f32, x: &Self::VecBuf, b: f32) -> Result<()> {
        if dst.len() != x.len() {
            return Err(NefError::DimensionMismatch {
                expected: dst.len(),
                got: x.len(),
            });
        }
        let code =
            unsafe { (self.api.axpby)(dst.as_mut_ptr(), a, x.as_ptr(), b, dst.len() as u64) };
        self.api.check(code, "nef_hip_axpby")
    }

    fn fill_vec(&self, dst: &mut Self::VecBuf, val: f32) -> Result<()> {
        let code = unsafe { (self.api.fill)(dst.as_mut_ptr(), val, dst.len() as u64) };
        self.api.check(code, "nef_hip_fill")
    }

    fn add_scalar_vec(&self, dst: &mut Self::VecBuf, val: f32) -> Result<()> {
        let code = unsafe { (self.api.add_scalar)(dst.as_mut_ptr(), val, dst.len() as u64) };
        self.api.check(code, "nef_hip_add_scalar")
    }

    fn create_fft_plan(&self, dim: usize) -> Result<Self::FftPlan> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        let code = unsafe { (self.api.fft_plan_create)(dim as u64, &mut raw) };
        self.api.check(code, "nef_hip_fft_plan_create")?;
        Ok(HipFftPlan {
            api: self.api.clone(),
            dim,
            raw,
        })
    }

    fn encode_and_lif_step(
        &self,
        slab: &mut Self::SlabHandle,
        x_in: &Self::VecBuf,
        dt: f32,
    ) -> Result<()> {
        if x_in.len() != slab.spec.input_vec_len() {
            return Err(NefError::DimensionMismatch {
                expected: slab.spec.input_vec_len(),
                got: x_in.len(),
            });
        }
        let desc = slab.desc();
        let code = unsafe { (self.api.encode_and_lif_step)(&desc, x_in.as_ptr(), dt) };
        self.api.check(code, "nef_hip_encode_and_lif_step")
    }

    fn sparse_decode(
        &self,
        slab: &Self::SlabHandle,
        x_out: &mut Self::VecBuf,
        dt: f32,
    ) -> Result<()> {
        if x_out.len() != slab.spec.output_vec_len() {
            return Err(NefError::DimensionMismatch {
                expected: slab.spec.output_vec_len(),
                got: x_out.len(),
            });
        }
        let desc = slab.desc();
        let code = unsafe { (self.api.sparse_decode)(&desc, x_out.as_mut_ptr(), dt) };
        self.api.check(code, "nef_hip_sparse_decode")
    }

    fn take_slab_spikes(&self, slab: &mut Self::SlabHandle) -> Result<u64> {
        let mut h = [0u64; 1];
        slab.frame_spikes.copy_to_slice(&mut h)?;
        slab.frame_spikes.zero()?;
        Ok(h[0])
    }

    fn lowpass_step(
        &self,
        state: &mut Self::VecBuf,
        input: &Self::VecBuf,
        tau: f32,
        dt: f32,
    ) -> Result<()> {
        if state.len() != input.len() {
            return Err(NefError::DimensionMismatch {
                expected: state.len(),
                got: input.len(),
            });
        }
        let c = LowpassCoeffs::from_tau_dt(tau, dt);
        let code = unsafe {
            (self.api.lowpass_step)(
                state.as_mut_ptr(),
                input.as_ptr(),
                c.a,
                c.b,
                state.len() as u64,
            )
        };
        self.api.check(code, "nef_hip_lowpass_step")
    }

    fn circconv(
        &self,
        plan: &Self::FftPlan,
        a: &Self::VecBuf,
        b: &Self::VecBuf,
        out: &mut Self::VecBuf,
        invert_a: bool,
        invert_b: bool,
    ) -> Result<()> {
        if a.len() != plan.dim || b.len() != plan.dim || out.len() != plan.dim {
            return Err(NefError::DimensionMismatch {
                expected: plan.dim,
                got: out.len(),
            });
        }
        let code = unsafe {
            (self.api.circconv)(
                plan.raw,
                a.as_ptr(),
                b.as_ptr(),
                out.as_mut_ptr(),
                if invert_a { 1 } else { 0 },
                if invert_b { 1 } else { 0 },
            )
        };
        self.api.check(code, "nef_hip_circconv")
    }

    fn pes_update_inplace(
        &self,
        slab: &mut Self::SlabHandle,
        error: &Self::VecBuf,
        learning_rate: f32,
        dt: f32,
    ) -> Result<()> {
        if error.len() != slab.spec.output_vec_len() {
            return Err(NefError::DimensionMismatch {
                expected: slab.spec.output_vec_len(),
                got: error.len(),
            });
        }
        let desc = slab.desc();
        let code = unsafe { (self.api.pes_update_inplace)(&desc, error.as_ptr(), learning_rate, dt) };
        self.api.check(code, "nef_hip_pes_update_inplace")?;
        slab.frame_pes_steps += 1;
        Ok(())
    }

    fn take_slab_pes_delta(&self, slab: &mut Self::SlabHandle) -> Result<f32> {
        let mut h = [0.0_f32; 1];
        slab.frame_pes_sum.copy_to_slice(&mut h)?;
        slab.frame_pes_sum.zero()?;
        let steps = slab.frame_pes_steps.max(1) as f32;
        slab.frame_pes_steps = 0;
        let total_dec = (slab.spec.n_neurons() * slab.spec.out_dim as usize).max(1) as f32;
        Ok(h[0] / (total_dec * steps))
    }

    fn voja_update_inplace(
        &self,
        slab: &mut Self::SlabHandle,
        pre_decoded: &Self::VecBuf,
        learning_signal: f32,
        learning_rate: f32,
        dt: f32,
    ) -> Result<()> {
        if pre_decoded.len() != slab.spec.input_vec_len() {
            return Err(NefError::DimensionMismatch {
                expected: slab.spec.input_vec_len(),
                got: pre_decoded.len(),
            });
        }
        let desc = slab.desc();
        let code = unsafe {
            (self.api.voja_update_inplace)(
                &desc,
                pre_decoded.as_ptr(),
                learning_signal,
                learning_rate,
                dt,
            )
        };
        self.api.check(code, "nef_hip_voja_update_inplace")
    }

    fn spiking_conv2d_step(
        &self,
        layer: &mut Self::ConvHandle,
        input: &Self::VecBuf,
        output: &mut Self::VecBuf,
        dt: f32,
    ) -> Result<()> {
        let desc = layer.desc();
        let code =
            unsafe { (self.api.spiking_conv2d_step)(&desc, input.as_ptr(), output.as_mut_ptr(), dt) };
        self.api.check(code, "nef_hip_spiking_conv2d_step")
    }

    fn take_conv_spikes(&self, layer: &mut Self::ConvHandle) -> Result<u64> {
        let mut h = [0u64; 1];
        layer.spike_counter.copy_to_slice(&mut h)?;
        layer.spike_counter.zero()?;
        Ok(h[0])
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
        let code = unsafe {
            (self.api.bg_prepare_nuclei_inputs)(
                util.as_ptr(),
                str_d1_gaba.as_ptr(),
                str_d2_gaba.as_ptr(),
                stn_ampa.as_ptr(),
                gpe_gaba.as_ptr(),
                str_d1_in.as_mut_ptr(),
                str_d2_in.as_mut_ptr(),
                stn_in.as_mut_ptr(),
                gpi_in.as_mut_ptr(),
                gpe_in.as_mut_ptr(),
                util.len() as u32,
            )
        };
        self.api.check(code, "nef_hip_bg_prepare_nuclei_inputs")
    }

    fn bg_prepare_thalamus_input(
        &self,
        gpi_dec: &Self::VecBuf,
        thal_filt: &Self::VecBuf,
        thal_in: &mut Self::VecBuf,
    ) -> Result<()> {
        let code = unsafe {
            (self.api.bg_prepare_thalamus_input)(
                gpi_dec.as_ptr(),
                thal_filt.as_ptr(),
                thal_in.as_mut_ptr(),
                gpi_dec.len() as u32,
            )
        };
        self.api.check(code, "nef_hip_bg_prepare_thalamus_input")
    }

    fn dump_slab_state(&self, slab: &Self::SlabHandle) -> Result<SlabMutableState> {
        Ok(SlabMutableState {
            voltage: slab.voltage.to_vec()?,
            refractory_time: slab.refractory_time.to_vec()?,
            pre_filtered: match &slab.pre_filtered {
                Some(b) => Some(b.to_vec()?),
                None => None,
            },
            plastic_decoders: if slab.spec.plastic.has_pre_filtered() {
                Some(slab.decoders.to_vec()?)
            } else {
                None
            },
            plastic_encoders: if slab.spec.plastic.has_voja() {
                Some(slab.scaled_encoders.to_vec()?)
            } else {
                None
            },
        })
    }

    fn load_slab_state(&self, slab: &mut Self::SlabHandle, state: &SlabMutableState) -> Result<()> {
        slab.voltage.copy_from_slice(&state.voltage)?;
        slab.refractory_time
            .copy_from_slice(&state.refractory_time)?;
        if let (Some(dst), Some(src)) = (&mut slab.pre_filtered, &state.pre_filtered) {
            dst.copy_from_slice(src)?;
        }
        if let Some(src) = &state.plastic_decoders {
            slab.decoders.copy_from_slice(src)?;
        }
        if let Some(src) = &state.plastic_encoders {
            slab.scaled_encoders.copy_from_slice(src)?;
        }
        Ok(())
    }

    fn dump_conv_state(&self, layer: &Self::ConvHandle) -> Result<ConvMutableState> {
        Ok(ConvMutableState {
            voltage: layer.voltage.to_vec()?,
            refractory_time: layer.refractory_time.to_vec()?,
            lowpass_out: layer.lowpass_out.to_vec()?,
        })
    }

    fn load_conv_state(
        &self,
        layer: &mut Self::ConvHandle,
        state: &ConvMutableState,
    ) -> Result<()> {
        layer.voltage.copy_from_slice(&state.voltage)?;
        layer
            .refractory_time
            .copy_from_slice(&state.refractory_time)?;
        layer.lowpass_out.copy_from_slice(&state.lowpass_out)?;
        Ok(())
    }

    fn debug_download_decoders(&self, slab: &Self::SlabHandle) -> Result<Vec<f32>> {
        slab.decoders.to_vec()
    }

    fn debug_download_encoders(&self, slab: &Self::SlabHandle) -> Result<Vec<f32>> {
        slab.scaled_encoders.to_vec()
    }

    fn debug_download_lif_state(&self, slab: &Self::SlabHandle) -> Result<(Vec<f32>, Vec<f32>)> {
        Ok((slab.voltage.to_vec()?, slab.refractory_time.to_vec()?))
    }

    fn synchronize(&self) -> Result<()> {
        let code = unsafe { (self.api.sync)() };
        self.api.check(code, "hipDeviceSynchronize")
    }
}
