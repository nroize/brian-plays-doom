#ifndef NEF_KERNELS_H
#define NEF_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__HIP_DEVICE_COMPILE__)
  #define NEF_API
#elif defined(_WIN32) || defined(__CYGWIN__)
  #ifdef NEF_BUILD_DLL
    #define NEF_API __declspec(dllexport)
  #else
    #define NEF_API __declspec(dllimport)
  #endif
#else
  #define NEF_API __attribute__((visibility("default")))
#endif

// Error codes returned by all C-ABI entry points (0 = success)
#define NEF_OK 0
#define NEF_ERR_RUNTIME 1
#define NEF_ERR_INVALID_ARG 2
#define NEF_ERR_OOM 3

typedef struct {
    uint64_t n_neurons;
    uint64_t n_ensembles;
    uint64_t n_logical_dims;
    uint64_t groups_per_logical;
    uint32_t neurons_per_ens;
    uint32_t ens_dim;       // 1 or 2
    uint32_t out_dim;       // 1 or 2
    uint32_t active_cap;    // capacity of active_ids buffer

    float tau_rc;
    float tau_ref;
    float min_voltage;
    float amplitude;
    float pre_tau;          // > 0 when pre_filtered != NULL

    float* voltage;         // [n_neurons]
    float* refractory_time; // [n_neurons]
    float* bias;            // [n_neurons]
    float* scaled_encoders; // [n_neurons * ens_dim]
    float* decoders;        // [n_neurons * out_dim]
    uint32_t* spikes_bits;  // [ceil(n_neurons / 32)]
    uint32_t* active_ids;   // [active_cap]
    uint32_t* active_count; // [1] per-step device counter
    uint64_t* frame_spikes; // [1] accumulated frame spike counter (read once per DOOM frame)
    float* frame_pes_sum;   // [1] accumulated frame |delta| counter (read once per DOOM frame)
    float* pre_filtered;    // optional [n_neurons], NULL if non-plastic
    float* encoder_scale;   // optional [n_neurons], NULL unless Voja
} NefLifSlabDesc;

typedef struct {
    uint64_t n_logical_dims;
    uint64_t groups_per_logical;
    uint32_t neurons_per_ens;
    uint32_t ens_dim;
    uint32_t out_dim;
    uint32_t encoder_init;    // 0 = UniformSphere, 1 = PositiveOnly
    uint32_t decoder_target;  // 0 = Identity, 1 = Square, 2 = ThresholdLinear, 3 = Zero
    uint32_t n_eval_points;
    uint32_t has_voja;

    float radius;
    float max_rate_low;
    float max_rate_high;
    float intercept_low;
    float intercept_high;
    float target_threshold;
    float target_slope;
    float reg;
    float tau_rc;
    float tau_ref;
    float amplitude;
    uint64_t seed;
} NefSlabBuildParams;

typedef struct {
    uint32_t in_h;
    uint32_t in_w;
    uint32_t in_c;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t out_c_base;
    uint32_t pop_per_channel;
    uint32_t kernel_size;
    uint32_t stride;
    uint32_t pad;

    float tau_syn;
    float tau_rc;
    float tau_ref;
    float min_voltage;
    float amplitude;

    const float* weights;   // [out_c_base, in_c, k, k]
    const float* conv_bias; // [out_c_base]
    const float* pop_gain;  // [out_c_base * pop_per_channel]
    const float* pop_bias;  // [out_c_base * pop_per_channel]

    float* voltage;         // [out_c_base * out_h * out_w * pop_per_channel]
    float* refractory_time; // [out_c_base * out_h * out_w * pop_per_channel]
    uint32_t* spikes_bits;  // [ceil(n_neurons / 32)]
    float* lowpass_out;     // [out_c_base * out_h * out_w]
    uint64_t* spike_counter;// [1] device counter
} NefConvLayerDesc;

// --- Device & Memory Management ---
NEF_API int32_t nef_hip_init(int32_t device_id);
NEF_API int32_t nef_hip_device_name(int32_t device_id, char* buf, size_t buf_len);
NEF_API int32_t nef_hip_mem_info(uint64_t* free_bytes, uint64_t* total_bytes);
NEF_API int32_t nef_hip_malloc(void** ptr_out, size_t bytes);
NEF_API int32_t nef_hip_free(void* ptr);
NEF_API int32_t nef_hip_memset_zero(void* ptr, size_t bytes);
NEF_API int32_t nef_hip_memcpy_h2d(void* dst, const void* src, size_t bytes);
NEF_API int32_t nef_hip_memcpy_d2h(void* dst, const void* src, size_t bytes);
NEF_API int32_t nef_hip_sync(void);
NEF_API const char* nef_hip_last_error(void);

// --- Device Vector Primitives ---
NEF_API int32_t nef_hip_axpby(float* dst, float a, const float* x, float b, uint64_t n);
NEF_API int32_t nef_hip_fill(float* dst, float val, uint64_t n);
NEF_API int32_t nef_hip_add_scalar(float* dst, float val, uint64_t n);

// --- GPU Batched NEF Builder + Cholesky Decoder Solver ---
NEF_API int32_t nef_hip_build_slab(
    const NefSlabBuildParams* params,
    float* d_bias,
    float* d_scaled_encoders,
    float* d_decoders,
    float* d_encoder_scale, // may be NULL
    float* d_init_voltage
);

// --- Kernel 1: Fused Encode + LIF + Bitpack + Active Compaction + Optional Pre-Filter (async, zero host sync) ---
NEF_API int32_t nef_hip_encode_and_lif_step(
    const NefLifSlabDesc* slab,
    const float* d_x_in,
    float dt
);

// --- Kernel 2: Auto-Dispatching Sparse Decode reading active_count on device (async, zero host sync) ---
NEF_API int32_t nef_hip_sparse_decode(
    const NefLifSlabDesc* slab,
    float* d_x_out,
    float dt
);

// --- Kernel 3: Lowpass Synapse ---
NEF_API int32_t nef_hip_lowpass_step(
    float* d_state,
    const float* d_input,
    float a,
    float b,
    uint64_t n
);

// --- Kernel 4: FFT Circular Convolution (rocFFT or pure-HIP radix-2 fallback) ---
NEF_API int32_t nef_hip_fft_plan_create(uint64_t dim, void** plan_out);
NEF_API int32_t nef_hip_fft_plan_destroy(void* plan);
NEF_API int32_t nef_hip_circconv(
    void* plan,
    const float* d_a,
    const float* d_b,
    float* d_out,
    int32_t invert_a,
    int32_t invert_b
);

// --- Kernel 5a/5b: In-Place PES & Voja Plasticity (zero delta buffer, async) ---
NEF_API int32_t nef_hip_pes_update_inplace(
    const NefLifSlabDesc* slab,
    const float* d_error,
    float learning_rate,
    float dt
);

NEF_API int32_t nef_hip_voja_update_inplace(
    const NefLifSlabDesc* slab,
    const float* d_pre_decoded,
    float learning_signal,
    float learning_rate,
    float dt
);

// --- Kernel 6: Weight-Shared Spiking Conv2D + Population LIF + Lowpass (async, zero host sync) ---
NEF_API int32_t nef_hip_spiking_conv2d_step(
    const NefConvLayerDesc* layer,
    const float* d_input,
    float* d_output,
    float dt
);

// --- Device-Side Basal Ganglia & Thalamus Matrix Routing (zero per-tick host sync) ---
NEF_API int32_t nef_hip_bg_prepare_nuclei_inputs(
    const float* util,
    const float* str_d1_gaba,
    const float* str_d2_gaba,
    const float* stn_ampa,
    const float* gpe_gaba,
    float* str_d1_in,
    float* str_d2_in,
    float* stn_in,
    float* gpi_in,
    float* gpe_in,
    uint32_t n_actions
);

NEF_API int32_t nef_hip_bg_prepare_thalamus_input(
    const float* gpi_dec,
    const float* thal_filt,
    float* thal_in,
    uint32_t n_actions
);

#ifdef __cplusplus
}
#endif

#endif // NEF_KERNELS_H
