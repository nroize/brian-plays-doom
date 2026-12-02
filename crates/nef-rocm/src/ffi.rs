//! Raw C-ABI bindings matching `crates/nef-rocm/kernels/nef_kernels.h`.

use libloading::Library;
use nef_core::{NefError, Result};
use std::ffi::{c_char, c_void, CStr};
use std::path::Path;

pub const NEF_OK: i32 = 0;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NefLifSlabDesc {
    pub n_neurons: u64,
    pub n_ensembles: u64,
    pub n_logical_dims: u64,
    pub groups_per_logical: u64,
    pub neurons_per_ens: u32,
    pub ens_dim: u32,
    pub out_dim: u32,
    pub active_cap: u32,

    pub tau_rc: f32,
    pub tau_ref: f32,
    pub min_voltage: f32,
    pub amplitude: f32,
    pub pre_tau: f32,

    pub voltage: *mut f32,
    pub refractory_time: *mut f32,
    pub bias: *mut f32,
    pub scaled_encoders: *mut f32,
    pub decoders: *mut f32,
    pub spikes_bits: *mut u32,
    pub active_ids: *mut u32,
    pub active_count: *mut u32,
    pub frame_spikes: *mut u64,
    pub frame_pes_sum: *mut f32,
    pub pre_filtered: *mut f32,
    pub encoder_scale: *mut f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NefSlabBuildParams {
    pub n_logical_dims: u64,
    pub groups_per_logical: u64,
    pub neurons_per_ens: u32,
    pub ens_dim: u32,
    pub out_dim: u32,
    pub encoder_init: u32,
    pub decoder_target: u32,
    pub n_eval_points: u32,
    pub has_voja: u32,

    pub radius: f32,
    pub max_rate_low: f32,
    pub max_rate_high: f32,
    pub intercept_low: f32,
    pub intercept_high: f32,
    pub target_threshold: f32,
    pub target_slope: f32,
    pub reg: f32,
    pub tau_rc: f32,
    pub tau_ref: f32,
    pub amplitude: f32,
    pub seed: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NefConvLayerDesc {
    pub in_h: u32,
    pub in_w: u32,
    pub in_c: u32,
    pub out_h: u32,
    pub out_w: u32,
    pub out_c_base: u32,
    pub pop_per_channel: u32,
    pub kernel_size: u32,
    pub stride: u32,
    pub pad: u32,

    pub tau_syn: f32,
    pub tau_rc: f32,
    pub tau_ref: f32,
    pub min_voltage: f32,
    pub amplitude: f32,

    pub weights: *const f32,
    pub conv_bias: *const f32,
    pub pop_gain: *const f32,
    pub pop_bias: *const f32,

    pub voltage: *mut f32,
    pub refractory_time: *mut f32,
    pub spikes_bits: *mut u32,
    pub lowpass_out: *mut f32,
    pub spike_counter: *mut u64,
}

// Function pointer table loaded from `nef_rocm_kernels.{dll,so,dylib}`
pub struct HipApi {
    _lib: Library,
    pub init: unsafe extern "C" fn(i32) -> i32,
    pub device_name: unsafe extern "C" fn(i32, *mut c_char, usize) -> i32,
    pub mem_info: unsafe extern "C" fn(*mut u64, *mut u64) -> i32,
    pub malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> i32,
    pub free: unsafe extern "C" fn(*mut c_void) -> i32,
    pub memset_zero: unsafe extern "C" fn(*mut c_void, usize) -> i32,
    pub memcpy_h2d: unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> i32,
    pub memcpy_d2h: unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> i32,
    pub sync: unsafe extern "C" fn() -> i32,
    pub last_error: unsafe extern "C" fn() -> *const c_char,

    pub axpby: unsafe extern "C" fn(*mut f32, f32, *const f32, f32, u64) -> i32,
    pub fill: unsafe extern "C" fn(*mut f32, f32, u64) -> i32,
    pub add_scalar: unsafe extern "C" fn(*mut f32, f32, u64) -> i32,
    pub build_slab: unsafe extern "C" fn(
        *const NefSlabBuildParams,
        *mut f32,
        *mut f32,
        *mut f32,
        *mut f32,
        *mut f32,
    ) -> i32,
    pub encode_and_lif_step:
        unsafe extern "C" fn(*const NefLifSlabDesc, *const f32, f32) -> i32,
    pub sparse_decode: unsafe extern "C" fn(*const NefLifSlabDesc, *mut f32, f32) -> i32,
    pub lowpass_step: unsafe extern "C" fn(*mut f32, *const f32, f32, f32, u64) -> i32,
    pub fft_plan_create: unsafe extern "C" fn(u64, *mut *mut c_void) -> i32,
    pub fft_plan_destroy: unsafe extern "C" fn(*mut c_void) -> i32,
    pub circconv:
        unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *mut f32, i32, i32) -> i32,
    pub pes_update_inplace:
        unsafe extern "C" fn(*const NefLifSlabDesc, *const f32, f32, f32) -> i32,
    pub voja_update_inplace:
        unsafe extern "C" fn(*const NefLifSlabDesc, *const f32, f32, f32, f32) -> i32,
    pub spiking_conv2d_step:
        unsafe extern "C" fn(*const NefConvLayerDesc, *const f32, *mut f32, f32) -> i32,
    pub bg_prepare_nuclei_inputs: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        *mut f32,
        *mut f32,
        *mut f32,
        *mut f32,
        u32,
    ) -> i32,
    pub bg_prepare_thalamus_input:
        unsafe extern "C" fn(*const f32, *const f32, *mut f32, u32) -> i32,
}

// SAFETY: All loaded function pointers remain valid as long as `_lib` stays alive inside `Arc<HipApi>`.
unsafe impl Send for HipApi {}
unsafe impl Sync for HipApi {}

impl HipApi {
    pub fn load(path: &Path) -> Result<Self> {
        unsafe {
            let lib = Library::new(path).map_err(|e| {
                NefError::BackendUnavailable(format!("failed to load {}: {e}", path.display()))
            })?;

            macro_rules! load_sym {
                ($name:literal, $ty:ty) => {{
                    let sym: libloading::Symbol<'_, $ty> = lib.get($name).map_err(|e| {
                        NefError::BackendUnavailable(format!(
                            "missing symbol {:?} in {}: {e}",
                            std::str::from_utf8($name).unwrap_or("?"),
                            path.display()
                        ))
                    })?;
                    *sym
                }};
            }

            let init = load_sym!(b"nef_hip_init\0", unsafe extern "C" fn(i32) -> i32);
            let device_name = load_sym!(
                b"nef_hip_device_name\0",
                unsafe extern "C" fn(i32, *mut c_char, usize) -> i32
            );
            let mem_info = load_sym!(
                b"nef_hip_mem_info\0",
                unsafe extern "C" fn(*mut u64, *mut u64) -> i32
            );
            let malloc = load_sym!(
                b"nef_hip_malloc\0",
                unsafe extern "C" fn(*mut *mut c_void, usize) -> i32
            );
            let free = load_sym!(b"nef_hip_free\0", unsafe extern "C" fn(*mut c_void) -> i32);
            let memset_zero = load_sym!(
                b"nef_hip_memset_zero\0",
                unsafe extern "C" fn(*mut c_void, usize) -> i32
            );
            let memcpy_h2d = load_sym!(
                b"nef_hip_memcpy_h2d\0",
                unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> i32
            );
            let memcpy_d2h = load_sym!(
                b"nef_hip_memcpy_d2h\0",
                unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> i32
            );
            let sync = load_sym!(b"nef_hip_sync\0", unsafe extern "C" fn() -> i32);
            let last_error = load_sym!(
                b"nef_hip_last_error\0",
                unsafe extern "C" fn() -> *const c_char
            );
            let axpby = load_sym!(
                b"nef_hip_axpby\0",
                unsafe extern "C" fn(*mut f32, f32, *const f32, f32, u64) -> i32
            );
            let fill = load_sym!(
                b"nef_hip_fill\0",
                unsafe extern "C" fn(*mut f32, f32, u64) -> i32
            );
            let add_scalar = load_sym!(
                b"nef_hip_add_scalar\0",
                unsafe extern "C" fn(*mut f32, f32, u64) -> i32
            );
            let build_slab = load_sym!(
                b"nef_hip_build_slab\0",
                unsafe extern "C" fn(
                    *const NefSlabBuildParams,
                    *mut f32,
                    *mut f32,
                    *mut f32,
                    *mut f32,
                    *mut f32,
                ) -> i32
            );
            let encode_and_lif_step = load_sym!(
                b"nef_hip_encode_and_lif_step\0",
                unsafe extern "C" fn(*const NefLifSlabDesc, *const f32, f32) -> i32
            );
            let sparse_decode = load_sym!(
                b"nef_hip_sparse_decode\0",
                unsafe extern "C" fn(*const NefLifSlabDesc, *mut f32, f32) -> i32
            );
            let lowpass_step = load_sym!(
                b"nef_hip_lowpass_step\0",
                unsafe extern "C" fn(*mut f32, *const f32, f32, f32, u64) -> i32
            );
            let fft_plan_create = load_sym!(
                b"nef_hip_fft_plan_create\0",
                unsafe extern "C" fn(u64, *mut *mut c_void) -> i32
            );
            let fft_plan_destroy = load_sym!(
                b"nef_hip_fft_plan_destroy\0",
                unsafe extern "C" fn(*mut c_void) -> i32
            );
            let circconv = load_sym!(
                b"nef_hip_circconv\0",
                unsafe extern "C" fn(*mut c_void, *const f32, *const f32, *mut f32, i32, i32) -> i32
            );
            let pes_update_inplace = load_sym!(
                b"nef_hip_pes_update_inplace\0",
                unsafe extern "C" fn(*const NefLifSlabDesc, *const f32, f32, f32) -> i32
            );
            let voja_update_inplace = load_sym!(
                b"nef_hip_voja_update_inplace\0",
                unsafe extern "C" fn(*const NefLifSlabDesc, *const f32, f32, f32, f32) -> i32
            );
            let spiking_conv2d_step = load_sym!(
                b"nef_hip_spiking_conv2d_step\0",
                unsafe extern "C" fn(*const NefConvLayerDesc, *const f32, *mut f32, f32) -> i32
            );
            let bg_prepare_nuclei_inputs = load_sym!(
                b"nef_hip_bg_prepare_nuclei_inputs\0",
                unsafe extern "C" fn(
                    *const f32,
                    *const f32,
                    *const f32,
                    *const f32,
                    *const f32,
                    *mut f32,
                    *mut f32,
                    *mut f32,
                    *mut f32,
                    *mut f32,
                    u32,
                ) -> i32
            );
            let bg_prepare_thalamus_input = load_sym!(
                b"nef_hip_bg_prepare_thalamus_input\0",
                unsafe extern "C" fn(*const f32, *const f32, *mut f32, u32) -> i32
            );

            Ok(Self {
                _lib: lib,
                init,
                device_name,
                mem_info,
                malloc,
                free,
                memset_zero,
                memcpy_h2d,
                memcpy_d2h,
                sync,
                last_error,
                axpby,
                fill,
                add_scalar,
                build_slab,
                encode_and_lif_step,
                sparse_decode,
                lowpass_step,
                fft_plan_create,
                fft_plan_destroy,
                circconv,
                pes_update_inplace,
                voja_update_inplace,
                spiking_conv2d_step,
                bg_prepare_nuclei_inputs,
                bg_prepare_thalamus_input,
            })
        }
    }

    pub fn check(&self, code: i32, context: &str) -> Result<()> {
        if code == NEF_OK {
            return Ok(());
        }
        let msg = unsafe {
            let p = (self.last_error)();
            if p.is_null() {
                "unknown error".to_string()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        Err(NefError::Runtime(format!("{context} failed (code={code}): {msg}")))
    }
}
