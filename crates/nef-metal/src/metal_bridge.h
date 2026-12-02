#ifndef NEF_METAL_BRIDGE_H
#define NEF_METAL_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NefMetalCtx NefMetalCtx;
typedef struct NefMetalBuf NefMetalBuf;

typedef struct {
    uint64_t n_logical_dims;
    uint64_t groups_per_logical;
    uint32_t neurons_per_ens;
    uint32_t ens_dim;
    uint32_t out_dim;
    uint32_t encoder_init;
    uint32_t decoder_target;
    uint32_t n_eval_points;
    float radius;
    float max_rate_low;
    float max_rate_high;
    float intercept_low;
    float intercept_high;
    float tau_rc;
    float tau_ref;
    float amplitude;
    float reg;
    float target_threshold;
    float target_slope;
    uint32_t has_encoder_scale;
    uint64_t seed;
} NefMetalSlabBuildParams;

typedef struct {
    uint64_t n_neurons;
    uint64_t n_logical_dims;
    uint32_t neurons_per_ens;
    uint32_t ens_dim;
    uint32_t out_dim;
    uint32_t active_cap;
    float tau_rc;
    float tau_ref;
    float min_voltage;
    float amplitude;
    float pre_tau;
    uint32_t has_pre_filtered;
    NefMetalBuf* bias;
    NefMetalBuf* scaled_encoders;
    NefMetalBuf* decoders;
    NefMetalBuf* voltage;
    NefMetalBuf* refractory_time;
    NefMetalBuf* spikes_bits;
    NefMetalBuf* active_ids;
    NefMetalBuf* active_count;
    NefMetalBuf* frame_spikes;
    NefMetalBuf* frame_pes_sum;
    NefMetalBuf* pre_filtered;
    NefMetalBuf* encoder_scale;
} NefMetalSlabDesc;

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
    NefMetalBuf* weights;
    NefMetalBuf* conv_bias;
    NefMetalBuf* pop_gain;
    NefMetalBuf* pop_bias;
    NefMetalBuf* voltage;
    NefMetalBuf* refractory_time;
    NefMetalBuf* lowpass_out;
    NefMetalBuf* frame_spikes;
} NefMetalConvDesc;

NefMetalCtx* nef_metal_init(const char* shader_source, char* err_buf, size_t err_cap);
void nef_metal_destroy(NefMetalCtx* ctx);
void nef_metal_device_name(NefMetalCtx* ctx, char* out, size_t cap);
void nef_metal_mem_info(
    NefMetalCtx* ctx,
    uint64_t* total_bytes,
    uint64_t* used_bytes,
    uint64_t* free_bytes
);

NefMetalBuf* nef_metal_alloc(NefMetalCtx* ctx, uint64_t bytes);
void nef_metal_free(NefMetalBuf* buf);
int32_t nef_metal_upload(NefMetalCtx* ctx, NefMetalBuf* dst, const void* src, uint64_t bytes);
int32_t nef_metal_download(NefMetalCtx* ctx, const NefMetalBuf* src, void* dst, uint64_t bytes);
int32_t nef_metal_zero(NefMetalCtx* ctx, NefMetalBuf* dst, uint64_t bytes);

int32_t nef_metal_begin_frame(NefMetalCtx* ctx);
int32_t nef_metal_flush_frame(NefMetalCtx* ctx);
int32_t nef_metal_synchronize(NefMetalCtx* ctx);

int32_t nef_metal_axpby(
    NefMetalCtx* ctx,
    NefMetalBuf* dst,
    float a,
    const NefMetalBuf* x,
    float b,
    uint64_t n
);
int32_t nef_metal_fill(NefMetalCtx* ctx, NefMetalBuf* dst, float val, uint64_t n);
int32_t nef_metal_add_scalar(NefMetalCtx* ctx, NefMetalBuf* dst, float val, uint64_t n);
int32_t nef_metal_lowpass_step(
    NefMetalCtx* ctx,
    NefMetalBuf* state,
    const NefMetalBuf* input,
    float tau,
    float dt,
    uint64_t n
);

int32_t nef_metal_build_slab(
    NefMetalCtx* ctx,
    const NefMetalSlabBuildParams* params,
    NefMetalBuf* d_bias,
    NefMetalBuf* d_scaled_encoders,
    NefMetalBuf* d_decoders,
    NefMetalBuf* d_encoder_scale,
    NefMetalBuf* d_init_voltage
);

int32_t nef_metal_encode_and_lif_step(
    NefMetalCtx* ctx,
    const NefMetalSlabDesc* slab,
    const NefMetalBuf* x_in,
    float dt
);

int32_t nef_metal_sparse_decode(
    NefMetalCtx* ctx,
    const NefMetalSlabDesc* slab,
    NefMetalBuf* x_out,
    float dt
);

int32_t nef_metal_pes_update_inplace(
    NefMetalCtx* ctx,
    const NefMetalSlabDesc* slab,
    const NefMetalBuf* error,
    float learning_rate,
    float dt
);

int32_t nef_metal_voja_update_inplace(
    NefMetalCtx* ctx,
    const NefMetalSlabDesc* slab,
    const NefMetalBuf* pre_decoded,
    float learning_signal,
    float learning_rate,
    float dt
);

int32_t nef_metal_circconv(
    NefMetalCtx* ctx,
    NefMetalBuf* fa,
    NefMetalBuf* fb,
    uint32_t dim,
    uint32_t log2_dim,
    const NefMetalBuf* a,
    const NefMetalBuf* b,
    NefMetalBuf* out,
    int32_t invert_a,
    int32_t invert_b
);

int32_t nef_metal_spiking_conv2d_step(
    NefMetalCtx* ctx,
    const NefMetalConvDesc* layer,
    const NefMetalBuf* input,
    NefMetalBuf* output,
    float dt
);

int32_t nef_metal_bg_prepare_nuclei_inputs(
    NefMetalCtx* ctx,
    const NefMetalBuf* util,
    const NefMetalBuf* str_d1_gaba,
    const NefMetalBuf* str_d2_gaba,
    const NefMetalBuf* stn_ampa,
    const NefMetalBuf* gpe_gaba,
    NefMetalBuf* str_d1_in,
    NefMetalBuf* str_d2_in,
    NefMetalBuf* stn_in,
    NefMetalBuf* gpi_in,
    NefMetalBuf* gpe_in,
    uint32_t n_actions
);

int32_t nef_metal_bg_prepare_thalamus_input(
    NefMetalCtx* ctx,
    const NefMetalBuf* gpi_dec,
    const NefMetalBuf* thal_filt,
    NefMetalBuf* thal_in,
    uint32_t n_actions
);

#ifdef __cplusplus
}
#endif

#endif // NEF_METAL_BRIDGE_H
