//! Native Apple Silicon Metal GPU compute backend (`MetalBackend`) for DOOM-SPAUN.
//!
//! Compiles and executes all 6 NEF spiking kernels + GPU-batched packed-triangle Cholesky
//! slab builder + device-side Basal Ganglia routing directly on Apple Silicon GPUs via
//! unified shared memory (`MTLResourceStorageModeShared`) and single-command-buffer frame
//! batching (`begin_frame` / `flush_frame`).
//!
//! On non-macOS targets (Linux / Windows), `MetalBackend::try_new()` cleanly returns
//! `Err(NefError::BackendUnavailable(...))` with zero platform dependencies.

#[cfg(target_os = "macos")]
mod macos_impl {
    use nef_core::{
        ComputeBackend, ConvLayerSpec, ConvMutableState, DecoderTarget, DeterministicRng,
        DeviceMemInfo, EncoderInit, NefError, Result, SlabMutableState, SlabSpec,
    };
    use std::ffi::{c_char, c_void, CStr, CString};
    use std::ptr;
    use std::sync::Arc;

    const METAL_SHADER_SOURCE: &str = include_str!("../shaders/nef_kernels.metal");

    #[repr(C)]
    struct NefMetalCtx {
        _private: [u8; 0],
    }

    #[repr(C)]
    struct NefMetalBuf {
        _private: [u8; 0],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct NefMetalSlabBuildParams {
        n_logical_dims: u64,
        groups_per_logical: u64,
        neurons_per_ens: u32,
        ens_dim: u32,
        out_dim: u32,
        encoder_init: u32,
        decoder_target: u32,
        n_eval_points: u32,
        radius: f32,
        max_rate_low: f32,
        max_rate_high: f32,
        intercept_low: f32,
        intercept_high: f32,
        tau_rc: f32,
        tau_ref: f32,
        amplitude: f32,
        reg: f32,
        target_threshold: f32,
        target_slope: f32,
        has_encoder_scale: u32,
        seed: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct NefMetalSlabDesc {
        n_neurons: u64,
        n_logical_dims: u64,
        neurons_per_ens: u32,
        ens_dim: u32,
        out_dim: u32,
        active_cap: u32,
        tau_rc: f32,
        tau_ref: f32,
        min_voltage: f32,
        amplitude: f32,
        pre_tau: f32,
        has_pre_filtered: u32,
        bias: *mut NefMetalBuf,
        scaled_encoders: *mut NefMetalBuf,
        decoders: *mut NefMetalBuf,
        voltage: *mut NefMetalBuf,
        refractory_time: *mut NefMetalBuf,
        spikes_bits: *mut NefMetalBuf,
        active_ids: *mut NefMetalBuf,
        active_count: *mut NefMetalBuf,
        frame_spikes: *mut NefMetalBuf,
        frame_pes_sum: *mut NefMetalBuf,
        pre_filtered: *mut NefMetalBuf,
        encoder_scale: *mut NefMetalBuf,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct NefMetalConvDesc {
        in_h: u32,
        in_w: u32,
        in_c: u32,
        out_h: u32,
        out_w: u32,
        out_c_base: u32,
        pop_per_channel: u32,
        kernel_size: u32,
        stride: u32,
        pad: u32,
        tau_syn: f32,
        tau_rc: f32,
        tau_ref: f32,
        min_voltage: f32,
        amplitude: f32,
        weights: *mut NefMetalBuf,
        conv_bias: *mut NefMetalBuf,
        pop_gain: *mut NefMetalBuf,
        pop_bias: *mut NefMetalBuf,
        voltage: *mut NefMetalBuf,
        refractory_time: *mut NefMetalBuf,
        lowpass_out: *mut NefMetalBuf,
        frame_spikes: *mut NefMetalBuf,
    }

    extern "C" {
        fn nef_metal_init(
            shader_source: *const c_char,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> *mut NefMetalCtx;
        fn nef_metal_destroy(ctx: *mut NefMetalCtx);
        fn nef_metal_device_name(ctx: *mut NefMetalCtx, out: *mut c_char, cap: usize);
        fn nef_metal_mem_info(
            ctx: *mut NefMetalCtx,
            total_bytes: *mut u64,
            used_bytes: *mut u64,
            free_bytes: *mut u64,
        );

        fn nef_metal_alloc(ctx: *mut NefMetalCtx, bytes: u64) -> *mut NefMetalBuf;
        fn nef_metal_free(buf: *mut NefMetalBuf);
        fn nef_metal_upload(
            ctx: *mut NefMetalCtx,
            dst: *mut NefMetalBuf,
            src: *const c_void,
            bytes: u64,
        ) -> i32;
        fn nef_metal_download(
            ctx: *mut NefMetalCtx,
            src: *const NefMetalBuf,
            dst: *mut c_void,
            bytes: u64,
        ) -> i32;
        fn nef_metal_zero(ctx: *mut NefMetalCtx, dst: *mut NefMetalBuf, bytes: u64) -> i32;

        fn nef_metal_begin_frame(ctx: *mut NefMetalCtx) -> i32;
        fn nef_metal_flush_frame(ctx: *mut NefMetalCtx) -> i32;
        fn nef_metal_synchronize(ctx: *mut NefMetalCtx) -> i32;

        fn nef_metal_axpby(
            ctx: *mut NefMetalCtx,
            dst: *mut NefMetalBuf,
            a: f32,
            x: *const NefMetalBuf,
            b: f32,
            n: u64,
        ) -> i32;
        fn nef_metal_fill(
            ctx: *mut NefMetalCtx,
            dst: *mut NefMetalBuf,
            val: f32,
            n: u64,
        ) -> i32;
        fn nef_metal_add_scalar(
            ctx: *mut NefMetalCtx,
            dst: *mut NefMetalBuf,
            val: f32,
            n: u64,
        ) -> i32;
        fn nef_metal_lowpass_step(
            ctx: *mut NefMetalCtx,
            state: *mut NefMetalBuf,
            input: *const NefMetalBuf,
            tau: f32,
            dt: f32,
            n: u64,
        ) -> i32;

        fn nef_metal_build_slab(
            ctx: *mut NefMetalCtx,
            params: *const NefMetalSlabBuildParams,
            d_bias: *mut NefMetalBuf,
            d_scaled_encoders: *mut NefMetalBuf,
            d_decoders: *mut NefMetalBuf,
            d_encoder_scale: *mut NefMetalBuf,
            d_init_voltage: *mut NefMetalBuf,
        ) -> i32;

        fn nef_metal_encode_and_lif_step(
            ctx: *mut NefMetalCtx,
            slab: *const NefMetalSlabDesc,
            x_in: *const NefMetalBuf,
            dt: f32,
        ) -> i32;

        fn nef_metal_sparse_decode(
            ctx: *mut NefMetalCtx,
            slab: *const NefMetalSlabDesc,
            x_out: *mut NefMetalBuf,
            dt: f32,
        ) -> i32;

        fn nef_metal_pes_update_inplace(
            ctx: *mut NefMetalCtx,
            slab: *const NefMetalSlabDesc,
            error: *const NefMetalBuf,
            learning_rate: f32,
            dt: f32,
        ) -> i32;

        fn nef_metal_voja_update_inplace(
            ctx: *mut NefMetalCtx,
            slab: *const NefMetalSlabDesc,
            pre_decoded: *const NefMetalBuf,
            learning_signal: f32,
            learning_rate: f32,
            dt: f32,
        ) -> i32;

        fn nef_metal_circconv(
            ctx: *mut NefMetalCtx,
            fa: *mut NefMetalBuf,
            fb: *mut NefMetalBuf,
            dim: u32,
            log2_dim: u32,
            a: *const NefMetalBuf,
            b: *const NefMetalBuf,
            out: *mut NefMetalBuf,
            invert_a: i32,
            invert_b: i32,
        ) -> i32;

        fn nef_metal_spiking_conv2d_step(
            ctx: *mut NefMetalCtx,
            layer: *const NefMetalConvDesc,
            input: *const NefMetalBuf,
            output: *mut NefMetalBuf,
            dt: f32,
        ) -> i32;

        fn nef_metal_bg_prepare_nuclei_inputs(
            ctx: *mut NefMetalCtx,
            util: *const NefMetalBuf,
            str_d1_gaba: *const NefMetalBuf,
            str_d2_gaba: *const NefMetalBuf,
            stn_ampa: *const NefMetalBuf,
            gpe_gaba: *const NefMetalBuf,
            str_d1_in: *mut NefMetalBuf,
            str_d2_in: *mut NefMetalBuf,
            stn_in: *mut NefMetalBuf,
            gpi_in: *mut NefMetalBuf,
            gpe_in: *mut NefMetalBuf,
            n_actions: u32,
        ) -> i32;

        fn nef_metal_bg_prepare_thalamus_input(
            ctx: *mut NefMetalCtx,
            gpi_dec: *const NefMetalBuf,
            thal_filt: *const NefMetalBuf,
            thal_in: *mut NefMetalBuf,
            n_actions: u32,
        ) -> i32;
    }

    struct CtxGuard {
        raw: *mut NefMetalCtx,
        device_name: String,
    }

    unsafe impl Send for CtxGuard {}
    unsafe impl Sync for CtxGuard {}

    impl Drop for CtxGuard {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe { nef_metal_destroy(self.raw) };
            }
        }
    }

    pub struct MetalBuf {
        ctx: Arc<CtxGuard>,
        raw: *mut NefMetalBuf,
        bytes: u64,
    }

    unsafe impl Send for MetalBuf {}
    unsafe impl Sync for MetalBuf {}

    impl MetalBuf {
        fn alloc(ctx: &Arc<CtxGuard>, bytes: u64) -> Result<Self> {
            let raw = unsafe { nef_metal_alloc(ctx.raw, bytes) };
            if raw.is_null() {
                return Err(NefError::Runtime(format!(
                    "Metal buffer allocation failed ({bytes} bytes)"
                )));
            }
            Ok(Self {
                ctx: Arc::clone(ctx),
                raw,
                bytes,
            })
        }

        fn upload_slice<T: Copy>(&self, data: &[T]) -> Result<()> {
            let nbytes = std::mem::size_of_val(data) as u64;
            if nbytes != self.bytes {
                return Err(NefError::DimensionMismatch {
                    expected: self.bytes as usize,
                    got: nbytes as usize,
                });
            }
            let rc = unsafe {
                nef_metal_upload(self.ctx.raw, self.raw, data.as_ptr().cast(), nbytes)
            };
            check_rc(rc, "nef_metal_upload")
        }

        fn download_slice<T: Copy>(&self, out: &mut [T]) -> Result<()> {
            let nbytes = std::mem::size_of_val(out) as u64;
            if nbytes != self.bytes {
                return Err(NefError::DimensionMismatch {
                    expected: self.bytes as usize,
                    got: nbytes as usize,
                });
            }
            let rc = unsafe {
                nef_metal_download(self.ctx.raw, self.raw, out.as_mut_ptr().cast(), nbytes)
            };
            check_rc(rc, "nef_metal_download")
        }

        fn zero(&self) -> Result<()> {
            let rc = unsafe { nef_metal_zero(self.ctx.raw, self.raw, self.bytes) };
            check_rc(rc, "nef_metal_zero")
        }
    }

    impl Drop for MetalBuf {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe { nef_metal_free(self.raw) };
            }
        }
    }

    pub struct MetalVec {
        buf: MetalBuf,
        len: usize,
    }

    pub struct MetalFftPlan {
        dim: usize,
        log2_dim: u32,
        fa: MetalBuf,
        fb: MetalBuf,
    }

    pub struct MetalSlab {
        spec: SlabSpec,
        bias: MetalBuf,
        scaled_encoders: MetalBuf,
        decoders: MetalBuf,
        voltage: MetalBuf,
        refractory_time: MetalBuf,
        spikes_bits: MetalBuf,
        active_ids: MetalBuf,
        active_count: MetalBuf,
        frame_spikes: MetalBuf,
        frame_pes_sum: MetalBuf,
        frame_pes_steps: u64,
        pre_filtered: Option<MetalBuf>,
        encoder_scale: Option<MetalBuf>,
        active_cap: u32,
        pre_tau: f32,
    }

    impl MetalSlab {
        fn desc(&self) -> NefMetalSlabDesc {
            NefMetalSlabDesc {
                n_neurons: self.spec.n_neurons() as u64,
                n_logical_dims: self.spec.n_logical_dims as u64,
                neurons_per_ens: self.spec.neurons_per_ens,
                ens_dim: self.spec.ens_dim,
                out_dim: self.spec.out_dim,
                active_cap: self.active_cap,
                tau_rc: self.spec.lif.tau_rc,
                tau_ref: self.spec.lif.tau_ref,
                min_voltage: self.spec.lif.min_voltage,
                amplitude: self.spec.lif.amplitude,
                pre_tau: self.pre_tau,
                has_pre_filtered: u32::from(self.pre_filtered.is_some()),
                bias: self.bias.raw,
                scaled_encoders: self.scaled_encoders.raw,
                decoders: self.decoders.raw,
                voltage: self.voltage.raw,
                refractory_time: self.refractory_time.raw,
                spikes_bits: self.spikes_bits.raw,
                active_ids: self.active_ids.raw,
                active_count: self.active_count.raw,
                frame_spikes: self.frame_spikes.raw,
                frame_pes_sum: self.frame_pes_sum.raw,
                pre_filtered: self
                    .pre_filtered
                    .as_ref()
                    .map_or(ptr::null_mut(), |b| b.raw),
                encoder_scale: self
                    .encoder_scale
                    .as_ref()
                    .map_or(ptr::null_mut(), |b| b.raw),
            }
        }
    }

    pub struct MetalConvLayer {
        spec: ConvLayerSpec,
        weights: MetalBuf,
        conv_bias: MetalBuf,
        pop_gain: MetalBuf,
        pop_bias: MetalBuf,
        voltage: MetalBuf,
        refractory_time: MetalBuf,
        lowpass_out: MetalBuf,
        frame_spikes: MetalBuf,
    }

    impl MetalConvLayer {
        fn desc(&self) -> NefMetalConvDesc {
            NefMetalConvDesc {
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
                weights: self.weights.raw,
                conv_bias: self.conv_bias.raw,
                pop_gain: self.pop_gain.raw,
                pop_bias: self.pop_bias.raw,
                voltage: self.voltage.raw,
                refractory_time: self.refractory_time.raw,
                lowpass_out: self.lowpass_out.raw,
                frame_spikes: self.frame_spikes.raw,
            }
        }
    }

    #[derive(Clone)]
    pub struct MetalBackend {
        ctx: Arc<CtxGuard>,
    }

    fn check_rc(rc: i32, op: &str) -> Result<()> {
        if rc == 0 {
            Ok(())
        } else {
            Err(NefError::Runtime(format!("{op} failed with code {rc}")))
        }
    }

    impl MetalBackend {
        pub fn try_new() -> Result<Self> {
            let src_c = CString::new(METAL_SHADER_SOURCE)
                .map_err(|e| NefError::Runtime(format!("invalid shader source: {e}")))?;
            let mut err_buf = [0 as c_char; 1024];
            let raw = unsafe {
                nef_metal_init(src_c.as_ptr(), err_buf.as_mut_ptr(), err_buf.len())
            };
            if raw.is_null() {
                let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                return Err(NefError::BackendUnavailable(msg));
            }
            let mut name_buf = [0 as c_char; 256];
            unsafe { nef_metal_device_name(raw, name_buf.as_mut_ptr(), name_buf.len()) };
            let device_name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            Ok(Self {
                ctx: Arc::new(CtxGuard { raw, device_name }),
            })
        }
    }

    impl ComputeBackend for MetalBackend {
        type SlabHandle = MetalSlab;
        type ConvHandle = MetalConvLayer;
        type VecBuf = MetalVec;
        type FftPlan = MetalFftPlan;

        fn name(&self) -> &'static str {
            "nef-metal"
        }

        fn device_name(&self) -> String {
            self.ctx.device_name.clone()
        }

        fn mem_info(&self) -> DeviceMemInfo {
            let mut total = 0u64;
            let mut used = 0u64;
            let mut free = 0u64;
            unsafe { nef_metal_mem_info(self.ctx.raw, &mut total, &mut used, &mut free) };
            DeviceMemInfo {
                total_bytes: total,
                used_bytes: used,
                free_bytes: free,
            }
        }

        fn create_slab(&self, spec: &SlabSpec) -> Result<Self::SlabHandle> {
            let n = spec.n_neurons();
            let enc_len = n * (spec.ens_dim as usize);
            let dec_len = n * (spec.out_dim as usize);
            let active_cap = (n / 4).max(256) as u32;
            let words = n.div_ceil(32);

            let bias = MetalBuf::alloc(&self.ctx, (n * 4) as u64)?;
            let scaled_encoders = MetalBuf::alloc(&self.ctx, (enc_len * 4) as u64)?;
            let decoders = MetalBuf::alloc(&self.ctx, (dec_len * 4) as u64)?;
            let voltage = MetalBuf::alloc(&self.ctx, (n * 4) as u64)?;
            let refractory_time = MetalBuf::alloc(&self.ctx, (n * 4) as u64)?;
            let spikes_bits = MetalBuf::alloc(&self.ctx, (words * 4) as u64)?;
            let active_ids = MetalBuf::alloc(&self.ctx, (active_cap as u64) * 4)?;
            let active_count = MetalBuf::alloc(&self.ctx, 4)?;
            let frame_spikes = MetalBuf::alloc(&self.ctx, 8)?;
            let frame_pes_sum = MetalBuf::alloc(&self.ctx, 4)?;

            let pre_tau = spec.plastic.pre_tau();
            let pre_filtered = if spec.plastic.has_pre_filtered() {
                Some(MetalBuf::alloc(&self.ctx, (n * 4) as u64)?)
            } else {
                None
            };
            let encoder_scale = if spec.plastic.has_voja() {
                Some(MetalBuf::alloc(&self.ctx, (n * 4) as u64)?)
            } else {
                None
            };

            if spec.neurons_per_ens <= 112 {
                let (target_kind, threshold, slope) = match spec.decoder_target {
                    DecoderTarget::Identity => (0u32, 0.0f32, 1.0f32),
                    DecoderTarget::Square => (1u32, 0.0f32, 1.0f32),
                    DecoderTarget::ThresholdLinear { threshold, slope } => (2u32, threshold, slope),
                    DecoderTarget::Zero => (3u32, 0.0f32, 0.0f32),
                };
                let n_eval = if spec.ens_dim == 1 { 64u32 } else { 128u32 };
                let params = NefMetalSlabBuildParams {
                    n_logical_dims: spec.n_logical_dims as u64,
                    groups_per_logical: spec.groups_per_logical as u64,
                    neurons_per_ens: spec.neurons_per_ens,
                    ens_dim: spec.ens_dim,
                    out_dim: spec.out_dim,
                    encoder_init: match spec.encoder_init {
                        EncoderInit::UniformSphere => 0,
                        EncoderInit::PositiveOnly => 1,
                    },
                    decoder_target: target_kind,
                    n_eval_points: n_eval,
                    radius: spec.radius,
                    max_rate_low: spec.max_rates.0,
                    max_rate_high: spec.max_rates.1,
                    intercept_low: spec.intercepts.0,
                    intercept_high: spec.intercepts.1,
                    tau_rc: spec.lif.tau_rc,
                    tau_ref: spec.lif.tau_ref,
                    amplitude: spec.lif.amplitude,
                    reg: spec.reg,
                    target_threshold: threshold,
                    target_slope: slope,
                    has_encoder_scale: u32::from(encoder_scale.is_some()),
                    seed: spec.seed,
                };
                let rc = unsafe {
                    nef_metal_build_slab(
                        self.ctx.raw,
                        &params,
                        bias.raw,
                        scaled_encoders.raw,
                        decoders.raw,
                        encoder_scale
                            .as_ref()
                            .map_or(ptr::null_mut(), |b| b.raw),
                        voltage.raw,
                    )
                };
                check_rc(rc, "nef_metal_build_slab")?;
            } else {
                // Fallback for oversized sub-ensembles (>112 neurons/ens exceeding 32 KB Metal TG limit)
                let built = nef_cpu::solver::build_slab_cpu(spec);
                bias.upload_slice(&built.bias)?;
                scaled_encoders.upload_slice(&built.scaled_encoders)?;
                decoders.upload_slice(&built.decoders)?;
                voltage.upload_slice(&built.init_voltage)?;
                if let (Some(ref dst), Some(ref src)) = (&encoder_scale, &built.encoder_scale) {
                    dst.upload_slice(src)?;
                }
            }

            Ok(MetalSlab {
                spec: spec.clone(),
                bias,
                scaled_encoders,
                decoders,
                voltage,
                refractory_time,
                spikes_bits,
                active_ids,
                active_count,
                frame_spikes,
                frame_pes_sum,
                frame_pes_steps: 0,
                pre_filtered,
                encoder_scale,
                active_cap,
                pre_tau,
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
            let active_cap = (n / 4).max(256) as u32;
            let words = n.div_ceil(32);

            let bias = MetalBuf::alloc(&self.ctx, (n * 4) as u64)?;
            let scaled_encoders = MetalBuf::alloc(&self.ctx, (scaled_encoders_h.len() * 4) as u64)?;
            let decoders = MetalBuf::alloc(&self.ctx, (decoders_h.len() * 4) as u64)?;
            let voltage = MetalBuf::alloc(&self.ctx, (n * 4) as u64)?;
            let refractory_time = MetalBuf::alloc(&self.ctx, (n * 4) as u64)?;
            let spikes_bits = MetalBuf::alloc(&self.ctx, (words * 4) as u64)?;
            let active_ids = MetalBuf::alloc(&self.ctx, (active_cap as u64) * 4)?;
            let active_count = MetalBuf::alloc(&self.ctx, 4)?;
            let frame_spikes = MetalBuf::alloc(&self.ctx, 8)?;
            let frame_pes_sum = MetalBuf::alloc(&self.ctx, 4)?;

            bias.upload_slice(bias_h)?;
            scaled_encoders.upload_slice(scaled_encoders_h)?;
            decoders.upload_slice(decoders_h)?;
            voltage.upload_slice(init_voltage_h)?;

            let pre_tau = spec.plastic.pre_tau();
            let pre_filtered = if spec.plastic.has_pre_filtered() {
                Some(MetalBuf::alloc(&self.ctx, (n * 4) as u64)?)
            } else {
                None
            };
            let encoder_scale = if let Some(s) = encoder_scale_h {
                let b = MetalBuf::alloc(&self.ctx, (s.len() * 4) as u64)?;
                b.upload_slice(s)?;
                Some(b)
            } else if spec.plastic.has_voja() {
                Some(MetalBuf::alloc(&self.ctx, (n * 4) as u64)?)
            } else {
                None
            };

            Ok(MetalSlab {
                spec: spec.clone(),
                bias,
                scaled_encoders,
                decoders,
                voltage,
                refractory_time,
                spikes_bits,
                active_ids,
                active_count,
                frame_spikes,
                frame_pes_sum,
                frame_pes_steps: 0,
                pre_filtered,
                encoder_scale,
                active_cap,
                pre_tau,
            })
        }

        fn create_conv_layer(
            &self,
            spec: &ConvLayerSpec,
            weights_h: &[f32],
            conv_bias_h: &[f32],
        ) -> Result<Self::ConvHandle> {
            if weights_h.len() != spec.weight_len() {
                return Err(NefError::DimensionMismatch {
                    expected: spec.weight_len(),
                    got: weights_h.len(),
                });
            }
            if conv_bias_h.len() != spec.out_c_base {
                return Err(NefError::DimensionMismatch {
                    expected: spec.out_c_base,
                    got: conv_bias_h.len(),
                });
            }

            let pop_len = spec.out_c_base * spec.pop_per_channel;
            let mut pop_gain_h = Vec::with_capacity(pop_len);
            let mut pop_bias_h = Vec::with_capacity(pop_len);
            let mut rng = DeterministicRng::from_seed(spec.seed);
            for _ in 0..pop_len {
                let max_rate = rng.uniform_range(180.0, 220.0);
                let intercept = rng.uniform_range(-0.02, 0.05);
                let (g, b) = spec.lif.gain_bias(max_rate, intercept);
                pop_gain_h.push(g);
                pop_bias_h.push(b);
            }

            let n_neurons = spec.n_neurons();
            let mut init_v = Vec::with_capacity(n_neurons);
            for _ in 0..n_neurons {
                init_v.push(rng.uniform01());
            }

            let weights = MetalBuf::alloc(&self.ctx, (weights_h.len() * 4) as u64)?;
            let conv_bias = MetalBuf::alloc(&self.ctx, (conv_bias_h.len() * 4) as u64)?;
            let pop_gain = MetalBuf::alloc(&self.ctx, (pop_gain_h.len() * 4) as u64)?;
            let pop_bias = MetalBuf::alloc(&self.ctx, (pop_bias_h.len() * 4) as u64)?;
            let voltage = MetalBuf::alloc(&self.ctx, (n_neurons * 4) as u64)?;
            let refractory_time = MetalBuf::alloc(&self.ctx, (n_neurons * 4) as u64)?;
            let lowpass_out = MetalBuf::alloc(&self.ctx, (spec.output_vec_len() * 4) as u64)?;
            let frame_spikes = MetalBuf::alloc(&self.ctx, 8)?;

            weights.upload_slice(weights_h)?;
            conv_bias.upload_slice(conv_bias_h)?;
            pop_gain.upload_slice(&pop_gain_h)?;
            pop_bias.upload_slice(&pop_bias_h)?;
            voltage.upload_slice(&init_v)?;

            Ok(MetalConvLayer {
                spec: spec.clone(),
                weights,
                conv_bias,
                pop_gain,
                pop_bias,
                voltage,
                refractory_time,
                lowpass_out,
                frame_spikes,
            })
        }

        fn alloc_vec(&self, len: usize) -> Result<Self::VecBuf> {
            Ok(MetalVec {
                buf: MetalBuf::alloc(&self.ctx, (len * 4) as u64)?,
                len,
            })
        }

        fn vec_len(&self, buf: &Self::VecBuf) -> usize {
            buf.len
        }

        fn upload_vec(&self, buf: &mut Self::VecBuf, host: &[f32]) -> Result<()> {
            if buf.len != host.len() {
                return Err(NefError::DimensionMismatch {
                    expected: buf.len,
                    got: host.len(),
                });
            }
            buf.buf.upload_slice(host)
        }

        fn download_vec(&self, buf: &Self::VecBuf, host: &mut [f32]) -> Result<()> {
            if buf.len != host.len() {
                return Err(NefError::DimensionMismatch {
                    expected: buf.len,
                    got: host.len(),
                });
            }
            buf.buf.download_slice(host)
        }

        fn zero_vec(&self, buf: &mut Self::VecBuf) -> Result<()> {
            buf.buf.zero()
        }

        fn axpby_vec(&self, dst: &mut Self::VecBuf, a: f32, x: &Self::VecBuf, b: f32) -> Result<()> {
            if dst.len != x.len {
                return Err(NefError::DimensionMismatch {
                    expected: dst.len,
                    got: x.len,
                });
            }
            let rc = unsafe {
                nef_metal_axpby(self.ctx.raw, dst.buf.raw, a, x.buf.raw, b, dst.len as u64)
            };
            check_rc(rc, "nef_metal_axpby")
        }

        fn fill_vec(&self, dst: &mut Self::VecBuf, val: f32) -> Result<()> {
            let rc = unsafe { nef_metal_fill(self.ctx.raw, dst.buf.raw, val, dst.len as u64) };
            check_rc(rc, "nef_metal_fill")
        }

        fn add_scalar_vec(&self, dst: &mut Self::VecBuf, val: f32) -> Result<()> {
            let rc = unsafe {
                nef_metal_add_scalar(self.ctx.raw, dst.buf.raw, val, dst.len as u64)
            };
            check_rc(rc, "nef_metal_add_scalar")
        }

        fn create_fft_plan(&self, dim: usize) -> Result<Self::FftPlan> {
            if dim == 0 || !dim.is_power_of_two() {
                return Err(NefError::Runtime(format!(
                    "FFT dimension must be power of two, got {dim}"
                )));
            }
            let complex_bytes = (dim * 8) as u64;
            Ok(MetalFftPlan {
                dim,
                log2_dim: dim.trailing_zeros(),
                fa: MetalBuf::alloc(&self.ctx, complex_bytes)?,
                fb: MetalBuf::alloc(&self.ctx, complex_bytes)?,
            })
        }

        fn begin_frame(&self) -> Result<()> {
            let rc = unsafe { nef_metal_begin_frame(self.ctx.raw) };
            check_rc(rc, "nef_metal_begin_frame")
        }

        fn flush_frame(&self) -> Result<()> {
            let rc = unsafe { nef_metal_flush_frame(self.ctx.raw) };
            check_rc(rc, "nef_metal_flush_frame")
        }

        fn encode_and_lif_step(
            &self,
            slab: &mut Self::SlabHandle,
            x_in: &Self::VecBuf,
            dt: f32,
        ) -> Result<()> {
            let desc = slab.desc();
            let rc = unsafe {
                nef_metal_encode_and_lif_step(self.ctx.raw, &desc, x_in.buf.raw, dt)
            };
            check_rc(rc, "nef_metal_encode_and_lif_step")
        }

        fn sparse_decode(
            &self,
            slab: &Self::SlabHandle,
            x_out: &mut Self::VecBuf,
            dt: f32,
        ) -> Result<()> {
            let desc = slab.desc();
            let rc = unsafe {
                nef_metal_sparse_decode(self.ctx.raw, &desc, x_out.buf.raw, dt)
            };
            check_rc(rc, "nef_metal_sparse_decode")
        }

        fn take_slab_spikes(&self, slab: &mut Self::SlabHandle) -> Result<u64> {
            let mut pair = [0u32; 2];
            slab.frame_spikes.download_slice(&mut pair)?;
            slab.frame_spikes.zero()?;
            Ok(((pair[1] as u64) << 32) | (pair[0] as u64))
        }

        fn lowpass_step(
            &self,
            state: &mut Self::VecBuf,
            input: &Self::VecBuf,
            tau: f32,
            dt: f32,
        ) -> Result<()> {
            let rc = unsafe {
                nef_metal_lowpass_step(
                    self.ctx.raw,
                    state.buf.raw,
                    input.buf.raw,
                    tau,
                    dt,
                    state.len as u64,
                )
            };
            check_rc(rc, "nef_metal_lowpass_step")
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
            if a.len != plan.dim || b.len != plan.dim || out.len != plan.dim {
                return Err(NefError::DimensionMismatch {
                    expected: plan.dim,
                    got: a.len,
                });
            }
            let rc = unsafe {
                nef_metal_circconv(
                    self.ctx.raw,
                    plan.fa.raw,
                    plan.fb.raw,
                    plan.dim as u32,
                    plan.log2_dim,
                    a.buf.raw,
                    b.buf.raw,
                    out.buf.raw,
                    i32::from(invert_a),
                    i32::from(invert_b),
                )
            };
            check_rc(rc, "nef_metal_circconv")
        }

        fn pes_update_inplace(
            &self,
            slab: &mut Self::SlabHandle,
            error: &Self::VecBuf,
            learning_rate: f32,
            dt: f32,
        ) -> Result<()> {
            let desc = slab.desc();
            let rc = unsafe {
                nef_metal_pes_update_inplace(
                    self.ctx.raw,
                    &desc,
                    error.buf.raw,
                    learning_rate,
                    dt,
                )
            };
            check_rc(rc, "nef_metal_pes_update_inplace")?;
            slab.frame_pes_steps += 1;
            Ok(())
        }

        fn take_slab_pes_delta(&self, slab: &mut Self::SlabHandle) -> Result<f32> {
            let mut sum = [0.0_f32; 1];
            slab.frame_pes_sum.download_slice(&mut sum)?;
            slab.frame_pes_sum.zero()?;
            let steps = slab.frame_pes_steps.max(1) as f32;
            slab.frame_pes_steps = 0;
            let dec_len = (slab.spec.n_neurons() * slab.spec.out_dim as usize).max(1) as f32;
            Ok(sum[0] / (dec_len * steps))
        }

        fn voja_update_inplace(
            &self,
            slab: &mut Self::SlabHandle,
            pre_decoded: &Self::VecBuf,
            learning_signal: f32,
            learning_rate: f32,
            dt: f32,
        ) -> Result<()> {
            let desc = slab.desc();
            let rc = unsafe {
                nef_metal_voja_update_inplace(
                    self.ctx.raw,
                    &desc,
                    pre_decoded.buf.raw,
                    learning_signal,
                    learning_rate,
                    dt,
                )
            };
            check_rc(rc, "nef_metal_voja_update_inplace")
        }

        fn spiking_conv2d_step(
            &self,
            layer: &mut Self::ConvHandle,
            input: &Self::VecBuf,
            output: &mut Self::VecBuf,
            dt: f32,
        ) -> Result<()> {
            let desc = layer.desc();
            let rc = unsafe {
                nef_metal_spiking_conv2d_step(
                    self.ctx.raw,
                    &desc,
                    input.buf.raw,
                    output.buf.raw,
                    dt,
                )
            };
            check_rc(rc, "nef_metal_spiking_conv2d_step")
        }

        fn take_conv_spikes(&self, layer: &mut Self::ConvHandle) -> Result<u64> {
            let mut pair = [0u32; 2];
            layer.frame_spikes.download_slice(&mut pair)?;
            layer.frame_spikes.zero()?;
            Ok(((pair[1] as u64) << 32) | (pair[0] as u64))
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
            let rc = unsafe {
                nef_metal_bg_prepare_nuclei_inputs(
                    self.ctx.raw,
                    util.buf.raw,
                    str_d1_gaba.buf.raw,
                    str_d2_gaba.buf.raw,
                    stn_ampa.buf.raw,
                    gpe_gaba.buf.raw,
                    str_d1_in.buf.raw,
                    str_d2_in.buf.raw,
                    stn_in.buf.raw,
                    gpi_in.buf.raw,
                    gpe_in.buf.raw,
                    util.len as u32,
                )
            };
            check_rc(rc, "nef_metal_bg_prepare_nuclei_inputs")
        }

        fn bg_prepare_thalamus_input(
            &self,
            gpi_dec: &Self::VecBuf,
            thal_filt: &Self::VecBuf,
            thal_in: &mut Self::VecBuf,
        ) -> Result<()> {
            let rc = unsafe {
                nef_metal_bg_prepare_thalamus_input(
                    self.ctx.raw,
                    gpi_dec.buf.raw,
                    thal_filt.buf.raw,
                    thal_in.buf.raw,
                    gpi_dec.len as u32,
                )
            };
            check_rc(rc, "nef_metal_bg_prepare_thalamus_input")
        }

        fn dump_slab_state(&self, slab: &Self::SlabHandle) -> Result<SlabMutableState> {
            let n = slab.spec.n_neurons();
            let mut voltage = vec![0.0_f32; n];
            let mut refractory_time = vec![0.0_f32; n];
            slab.voltage.download_slice(&mut voltage)?;
            slab.refractory_time.download_slice(&mut refractory_time)?;

            let pre_filtered = if let Some(ref pf) = slab.pre_filtered {
                let mut v = vec![0.0_f32; n];
                pf.download_slice(&mut v)?;
                Some(v)
            } else {
                None
            };
            let plastic_decoders = if slab.spec.plastic.has_pre_filtered() {
                let mut v = vec![0.0_f32; n * slab.spec.out_dim as usize];
                slab.decoders.download_slice(&mut v)?;
                Some(v)
            } else {
                None
            };
            let plastic_encoders = if slab.spec.plastic.has_voja() {
                let mut v = vec![0.0_f32; n * slab.spec.ens_dim as usize];
                slab.scaled_encoders.download_slice(&mut v)?;
                Some(v)
            } else {
                None
            };

            Ok(SlabMutableState {
                voltage,
                refractory_time,
                pre_filtered,
                plastic_decoders,
                plastic_encoders,
            })
        }

        fn load_slab_state(
            &self,
            slab: &mut Self::SlabHandle,
            state: &SlabMutableState,
        ) -> Result<()> {
            slab.voltage.upload_slice(&state.voltage)?;
            slab.refractory_time.upload_slice(&state.refractory_time)?;
            if let (Some(ref dst), Some(ref src)) = (&slab.pre_filtered, &state.pre_filtered) {
                dst.upload_slice(src)?;
            }
            if let Some(ref dec) = state.plastic_decoders {
                slab.decoders.upload_slice(dec)?;
            }
            if let Some(ref enc) = state.plastic_encoders {
                slab.scaled_encoders.upload_slice(enc)?;
            }
            Ok(())
        }

        fn dump_conv_state(&self, layer: &Self::ConvHandle) -> Result<ConvMutableState> {
            let n = layer.spec.n_neurons();
            let mut voltage = vec![0.0_f32; n];
            let mut refractory_time = vec![0.0_f32; n];
            let mut lowpass_out = vec![0.0_f32; layer.spec.output_vec_len()];
            layer.voltage.download_slice(&mut voltage)?;
            layer.refractory_time.download_slice(&mut refractory_time)?;
            layer.lowpass_out.download_slice(&mut lowpass_out)?;
            Ok(ConvMutableState {
                voltage,
                refractory_time,
                lowpass_out,
            })
        }

        fn load_conv_state(
            &self,
            layer: &mut Self::ConvHandle,
            state: &ConvMutableState,
        ) -> Result<()> {
            layer.voltage.upload_slice(&state.voltage)?;
            layer.refractory_time.upload_slice(&state.refractory_time)?;
            layer.lowpass_out.upload_slice(&state.lowpass_out)?;
            Ok(())
        }

        fn debug_download_decoders(&self, slab: &Self::SlabHandle) -> Result<Vec<f32>> {
            let mut v = vec![0.0_f32; slab.spec.n_neurons() * slab.spec.out_dim as usize];
            slab.decoders.download_slice(&mut v)?;
            Ok(v)
        }

        fn debug_download_encoders(&self, slab: &Self::SlabHandle) -> Result<Vec<f32>> {
            let mut v = vec![0.0_f32; slab.spec.n_neurons() * slab.spec.ens_dim as usize];
            slab.scaled_encoders.download_slice(&mut v)?;
            Ok(v)
        }

        fn debug_download_lif_state(
            &self,
            slab: &Self::SlabHandle,
        ) -> Result<(Vec<f32>, Vec<f32>)> {
            let n = slab.spec.n_neurons();
            let mut v = vec![0.0_f32; n];
            let mut r = vec![0.0_f32; n];
            slab.voltage.download_slice(&mut v)?;
            slab.refractory_time.download_slice(&mut r)?;
            Ok((v, r))
        }

        fn synchronize(&self) -> Result<()> {
            let rc = unsafe { nef_metal_synchronize(self.ctx.raw) };
            check_rc(rc, "nef_metal_synchronize")
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod stub_impl {
    use nef_core::{
        ComputeBackend, ConvLayerSpec, ConvMutableState, DeviceMemInfo, NefError, Result,
        SlabMutableState, SlabSpec,
    };

    #[derive(Clone, Debug)]
    pub struct MetalBackend;
    pub struct MetalSlab;
    pub struct MetalConvLayer;
    pub struct MetalVec;
    pub struct MetalFftPlan;

    impl MetalBackend {
        pub fn try_new() -> Result<Self> {
            Err(NefError::BackendUnavailable(
                "Apple Metal backend is only available on macOS".into(),
            ))
        }
    }

    impl ComputeBackend for MetalBackend {
        type SlabHandle = MetalSlab;
        type ConvHandle = MetalConvLayer;
        type VecBuf = MetalVec;
        type FftPlan = MetalFftPlan;

        fn name(&self) -> &'static str {
            "nef-metal"
        }
        fn device_name(&self) -> String {
            "Unavailable".into()
        }
        fn mem_info(&self) -> DeviceMemInfo {
            DeviceMemInfo::default()
        }
        fn create_slab(&self, _: &SlabSpec) -> Result<Self::SlabHandle> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn create_slab_from_params(
            &self,
            _: &SlabSpec,
            _: &[f32],
            _: &[f32],
            _: &[f32],
            _: Option<&[f32]>,
            _: &[f32],
        ) -> Result<Self::SlabHandle> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn create_conv_layer(
            &self,
            _: &ConvLayerSpec,
            _: &[f32],
            _: &[f32],
        ) -> Result<Self::ConvHandle> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn alloc_vec(&self, _: usize) -> Result<Self::VecBuf> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn vec_len(&self, _: &Self::VecBuf) -> usize {
            0
        }
        fn upload_vec(&self, _: &mut Self::VecBuf, _: &[f32]) -> Result<()> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn download_vec(&self, _: &Self::VecBuf, _: &mut [f32]) -> Result<()> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn zero_vec(&self, _: &mut Self::VecBuf) -> Result<()> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn axpby_vec(&self, _: &mut Self::VecBuf, _: f32, _: &Self::VecBuf, _: f32) -> Result<()> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn fill_vec(&self, _: &mut Self::VecBuf, _: f32) -> Result<()> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn add_scalar_vec(&self, _: &mut Self::VecBuf, _: f32) -> Result<()> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn create_fft_plan(&self, _: usize) -> Result<Self::FftPlan> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn encode_and_lif_step(&self, _: &mut Self::SlabHandle, _: &Self::VecBuf, _: f32) -> Result<()> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn sparse_decode(&self, _: &Self::SlabHandle, _: &mut Self::VecBuf, _: f32) -> Result<()> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn take_slab_spikes(&self, _: &mut Self::SlabHandle) -> Result<u64> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn lowpass_step(&self, _: &mut Self::VecBuf, _: &Self::VecBuf, _: f32, _: f32) -> Result<()> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn circconv(
            &self,
            _: &Self::FftPlan,
            _: &Self::VecBuf,
            _: &Self::VecBuf,
            _: &mut Self::VecBuf,
            _: bool,
            _: bool,
        ) -> Result<()> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn pes_update_inplace(&self, _: &mut Self::SlabHandle, _: &Self::VecBuf, _: f32, _: f32) -> Result<()> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn take_slab_pes_delta(&self, _: &mut Self::SlabHandle) -> Result<f32> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn voja_update_inplace(
            &self,
            _: &mut Self::SlabHandle,
            _: &Self::VecBuf,
            _: f32,
            _: f32,
            _: f32,
        ) -> Result<()> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn spiking_conv2d_step(
            &self,
            _: &mut Self::ConvHandle,
            _: &Self::VecBuf,
            _: &mut Self::VecBuf,
            _: f32,
        ) -> Result<()> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn take_conv_spikes(&self, _: &mut Self::ConvHandle) -> Result<u64> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn bg_prepare_nuclei_inputs(
            &self,
            _: &Self::VecBuf,
            _: &Self::VecBuf,
            _: &Self::VecBuf,
            _: &Self::VecBuf,
            _: &Self::VecBuf,
            _: &mut Self::VecBuf,
            _: &mut Self::VecBuf,
            _: &mut Self::VecBuf,
            _: &mut Self::VecBuf,
            _: &mut Self::VecBuf,
        ) -> Result<()> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn bg_prepare_thalamus_input(
            &self,
            _: &Self::VecBuf,
            _: &Self::VecBuf,
            _: &mut Self::VecBuf,
        ) -> Result<()> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn dump_slab_state(&self, _: &Self::SlabHandle) -> Result<SlabMutableState> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn load_slab_state(&self, _: &mut Self::SlabHandle, _: &SlabMutableState) -> Result<()> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn dump_conv_state(&self, _: &Self::ConvHandle) -> Result<ConvMutableState> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn load_conv_state(&self, _: &mut Self::ConvHandle, _: &ConvMutableState) -> Result<()> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn debug_download_decoders(&self, _: &Self::SlabHandle) -> Result<Vec<f32>> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn debug_download_encoders(&self, _: &Self::SlabHandle) -> Result<Vec<f32>> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn debug_download_lif_state(&self, _: &Self::SlabHandle) -> Result<(Vec<f32>, Vec<f32>)> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
        fn synchronize(&self) -> Result<()> {
            Err(NefError::BackendUnavailable("Metal unavailable".into()))
        }
    }
}

#[cfg(target_os = "macos")]
pub use macos_impl::{MetalBackend, MetalConvLayer, MetalFftPlan, MetalSlab, MetalVec};

#[cfg(not(target_os = "macos"))]
pub use stub_impl::{MetalBackend, MetalConvLayer, MetalFftPlan, MetalSlab, MetalVec};
