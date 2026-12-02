#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_bridge.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>

struct VecOpParams {
    uint64_t n;
    float a;
    float b;
};

struct SlabStepParams {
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
    float dt;
    float lp_a;
    float lp_b;
    uint32_t has_pre_filtered;
    float scale;
    uint32_t out_len;
};

struct SlabBuildUniforms {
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
    uint64_t ens_offset;
    uint64_t n_ensembles_total;
};

struct FftUniforms {
    uint32_t n;
    uint32_t log2_n;
    uint32_t half_size;
    float sign;
    int32_t invert_a;
    int32_t invert_b;
    float scale;
};

struct ConvStepUniforms {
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
    float tau_rc;
    float tau_ref;
    float min_voltage;
    float dt;
    float lp_a;
    float lp_b;
    float rate_scale;
};

struct NefMetalBuf {
    id<MTLBuffer> buf;
    uint64_t bytes;
};

struct NefMetalCtx {
    std::mutex mu;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLBuffer> dummy_buf;

    // Compiled compute pipelines
    id<MTLComputePipelineState> pso_zero_u32;
    id<MTLComputePipelineState> pso_axpby;
    id<MTLComputePipelineState> pso_fill;
    id<MTLComputePipelineState> pso_add_scalar;
    id<MTLComputePipelineState> pso_lowpass;
    id<MTLComputePipelineState> pso_encode_lif;
    id<MTLComputePipelineState> pso_decode_auto;
    id<MTLComputePipelineState> pso_decode_small;
    id<MTLComputePipelineState> pso_bg_nuclei;
    id<MTLComputePipelineState> pso_bg_thal;
    id<MTLComputePipelineState> pso_pes;
    id<MTLComputePipelineState> pso_voja;
    id<MTLComputePipelineState> pso_fft_r2c;
    id<MTLComputePipelineState> pso_fft_bitrev;
    id<MTLComputePipelineState> pso_fft_stage;
    id<MTLComputePipelineState> pso_fft_mul;
    id<MTLComputePipelineState> pso_fft_c2r;
    id<MTLComputePipelineState> pso_conv2d;
    id<MTLComputePipelineState> pso_conv2d_3x3;
    id<MTLComputePipelineState> pso_build_slab;

    // Active batched command buffer (ONE CB + ONE encoder for an entire 28-tick DOOM frame!)
    id<MTLCommandBuffer> active_cb;
    id<MTLComputeCommandEncoder> active_enc;
    uint32_t dispatch_count;
};

static id<MTLComputePipelineState> make_pipeline(
    id<MTLDevice> dev,
    id<MTLLibrary> lib,
    const char* fn_name,
    char* err_buf,
    size_t err_cap
) {
    NSString* name = [NSString stringWithUTF8String:fn_name];
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        if (err_buf && err_cap > 0) {
            snprintf(err_buf, err_cap, "missing Metal kernel function '%s'", fn_name);
        }
        return nil;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        if (err_buf && err_cap > 0) {
            const char* msg = err ? [[err localizedDescription] UTF8String] : "unknown pipeline error";
            snprintf(err_buf, err_cap, "pipeline '%s' failed: %s", fn_name, msg);
        }
        return nil;
    }
    return pso;
}

static inline int32_t flush_locked(NefMetalCtx* ctx) {
    if (!ctx->active_cb) {
        return 0;
    }
    @autoreleasepool {
        if (ctx->active_enc) {
            [ctx->active_enc endEncoding];
            ctx->active_enc = nil;
        }
        id<MTLCommandBuffer> cb = ctx->active_cb;
        ctx->active_cb = nil;
        ctx->dispatch_count = 0;
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] == MTLCommandBufferStatusError) {
            NSError* err = [cb error];
            if (err) {
                fprintf(stderr, "nef-metal command buffer error: %s\n", [[err localizedDescription] UTF8String]);
            }
            return -2;
        }
    }
    return 0;
}

static inline id<MTLComputeCommandEncoder> ensure_encoder_locked(NefMetalCtx* ctx) {
    // Guard against macOS GPU watchdog on extremely long un-flushed batches
    if (ctx->active_enc && ctx->dispatch_count >= 4096u) {
        flush_locked(ctx);
    }
    if (!ctx->active_cb) {
        ctx->active_cb = [ctx->queue commandBufferWithUnretainedReferences];
        ctx->active_enc = [ctx->active_cb computeCommandEncoder];
        ctx->dispatch_count = 0;
    }
    ctx->dispatch_count += 1;
    return ctx->active_enc;
}

static inline void dispatch_1d_tg(
    id<MTLComputeCommandEncoder> enc,
    uint64_t total_items,
    uint32_t tg_size
) {
    if (total_items == 0) return;
    uint64_t groups = (total_items + tg_size - 1) / tg_size;
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(groups), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
}

extern "C" {

NefMetalCtx* nef_metal_init(const char* shader_source, char* err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            if (err_buf && err_cap > 0) {
                snprintf(err_buf, err_cap, "no Metal GPU device found on this system");
            }
            return nullptr;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            if (err_buf && err_cap > 0) {
                snprintf(err_buf, err_cap, "failed to create Metal command queue");
            }
            return nullptr;
        }

        NSString* src = [NSString stringWithUTF8String:shader_source];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 13.0, *)) {
            opts.languageVersion = MTLLanguageVersion3_0;
        }
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            if (err_buf && err_cap > 0) {
                const char* msg = err ? [[err localizedDescription] UTF8String] : "shader compile error";
                snprintf(err_buf, err_cap, "Metal shader compilation failed: %s", msg);
            }
            return nullptr;
        }

        auto* ctx = new NefMetalCtx();
        ctx->device = dev;
        ctx->queue = queue;
        ctx->dummy_buf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        std::memset([ctx->dummy_buf contents], 0, 64);
        ctx->active_cb = nil;
        ctx->active_enc = nil;
        ctx->dispatch_count = 0;

        #define LOAD_PSO(field, fn) \
            ctx->field = make_pipeline(dev, lib, fn, err_buf, err_cap); \
            if (!ctx->field) { delete ctx; return nullptr; }

        LOAD_PSO(pso_zero_u32, "kernel_zero_u32");
        LOAD_PSO(pso_axpby, "kernel_axpby");
        LOAD_PSO(pso_fill, "kernel_fill");
        LOAD_PSO(pso_add_scalar, "kernel_add_scalar");
        LOAD_PSO(pso_lowpass, "kernel_lowpass_step");
        LOAD_PSO(pso_encode_lif, "kernel_encode_and_lif_step");
        LOAD_PSO(pso_decode_auto, "kernel_sparse_decode_auto");
        LOAD_PSO(pso_decode_small, "kernel_sparse_decode_small_auto");
        LOAD_PSO(pso_bg_nuclei, "kernel_bg_prepare_nuclei_inputs");
        LOAD_PSO(pso_bg_thal, "kernel_bg_prepare_thalamus_input");
        LOAD_PSO(pso_pes, "kernel_pes_update_inplace");
        LOAD_PSO(pso_voja, "kernel_voja_update_inplace");
        LOAD_PSO(pso_fft_r2c, "kernel_real_to_bitrev_complex");
        LOAD_PSO(pso_fft_bitrev, "kernel_bitrev_complex_copy");
        LOAD_PSO(pso_fft_stage, "kernel_fft_stage");
        LOAD_PSO(pso_fft_mul, "kernel_complex_mul_conj");
        LOAD_PSO(pso_fft_c2r, "kernel_complex_to_real_scaled");
        LOAD_PSO(pso_conv2d, "kernel_spiking_conv2d_step");
        LOAD_PSO(pso_conv2d_3x3, "kernel_spiking_conv2d_3x3_tiled");
        LOAD_PSO(pso_build_slab, "kernel_build_slab_batched");

        #undef LOAD_PSO

        return ctx;
    }
}

void nef_metal_destroy(NefMetalCtx* ctx) {
    if (!ctx) return;
    @autoreleasepool {
        {
            std::lock_guard<std::mutex> lock(ctx->mu);
            flush_locked(ctx);
        }
        delete ctx;
    }
}

void nef_metal_device_name(NefMetalCtx* ctx, char* out, size_t cap) {
    if (!out || cap == 0) return;
    if (!ctx) {
        snprintf(out, cap, "Unknown Metal GPU");
        return;
    }
    @autoreleasepool {
        const char* name = [[ctx->device name] UTF8String];
        snprintf(out, cap, "%s", name ? name : "Apple Silicon GPU");
    }
}

void nef_metal_mem_info(
    NefMetalCtx* ctx,
    uint64_t* total_bytes,
    uint64_t* used_bytes,
    uint64_t* free_bytes
) {
    if (!ctx) return;
    uint64_t total = static_cast<uint64_t>([ctx->device recommendedMaxWorkingSetSize]);
    uint64_t used = static_cast<uint64_t>([ctx->device currentAllocatedSize]);
    uint64_t free_b = (total > used) ? (total - used) : 0ull;
    if (total_bytes) *total_bytes = total;
    if (used_bytes) *used_bytes = used;
    if (free_bytes) *free_bytes = free_b;
}

NefMetalBuf* nef_metal_alloc(NefMetalCtx* ctx, uint64_t bytes) {
    if (!ctx) return nullptr;
    @autoreleasepool {
        uint64_t alloc_bytes = (bytes == 0) ? 16ull : bytes;
        id<MTLBuffer> buf = [ctx->device newBufferWithLength:static_cast<NSUInteger>(alloc_bytes)
                                                     options:MTLResourceStorageModeShared];
        if (!buf) return nullptr;
        std::memset([buf contents], 0, static_cast<size_t>(alloc_bytes));
        auto* out = new NefMetalBuf();
        out->buf = buf;
        out->bytes = bytes;
        return out;
    }
}

void nef_metal_free(NefMetalBuf* buf) {
    if (!buf) return;
    @autoreleasepool {
        delete buf;
    }
}

int32_t nef_metal_upload(NefMetalCtx* ctx, NefMetalBuf* dst, const void* src, uint64_t bytes) {
    if (!ctx || !dst || (!src && bytes > 0)) return -1;
    std::lock_guard<std::mutex> lock(ctx->mu);
    int32_t rc = flush_locked(ctx);
    if (rc != 0) return rc;
    if (bytes > 0) {
        std::memcpy([dst->buf contents], src, static_cast<size_t>(bytes));
    }
    return 0;
}

int32_t nef_metal_download(NefMetalCtx* ctx, const NefMetalBuf* src, void* dst, uint64_t bytes) {
    if (!ctx || !src || (!dst && bytes > 0)) return -1;
    std::lock_guard<std::mutex> lock(ctx->mu);
    int32_t rc = flush_locked(ctx);
    if (rc != 0) return rc;
    if (bytes > 0) {
        std::memcpy(dst, [src->buf contents], static_cast<size_t>(bytes));
    }
    return 0;
}

int32_t nef_metal_zero(NefMetalCtx* ctx, NefMetalBuf* dst, uint64_t bytes) {
    if (!ctx || !dst) return -1;
    std::lock_guard<std::mutex> lock(ctx->mu);
    if (ctx->active_enc && (bytes % 4 == 0) && bytes > 0) {
        uint32_t count = static_cast<uint32_t>(bytes / 4);
        id<MTLComputeCommandEncoder> enc = ensure_encoder_locked(ctx);
        [enc setComputePipelineState:ctx->pso_zero_u32];
        [enc setBuffer:dst->buf offset:0 atIndex:0];
        [enc setBytes:&count length:sizeof(count) atIndex:1];
        dispatch_1d_tg(enc, count, 256);
        return 0;
    }
    int32_t rc = flush_locked(ctx);
    if (rc != 0) return rc;
    if (bytes > 0) {
        std::memset([dst->buf contents], 0, static_cast<size_t>(bytes));
    }
    return 0;
}

int32_t nef_metal_begin_frame(NefMetalCtx* ctx) {
    if (!ctx) return -1;
    std::lock_guard<std::mutex> lock(ctx->mu);
    @autoreleasepool {
        if (!ctx->active_cb) {
            ctx->active_cb = [ctx->queue commandBufferWithUnretainedReferences];
            ctx->active_enc = [ctx->active_cb computeCommandEncoder];
            ctx->dispatch_count = 0;
        }
    }
    return 0;
}

int32_t nef_metal_flush_frame(NefMetalCtx* ctx) {
    if (!ctx) return -1;
    std::lock_guard<std::mutex> lock(ctx->mu);
    return flush_locked(ctx);
}

int32_t nef_metal_synchronize(NefMetalCtx* ctx) {
    if (!ctx) return -1;
    std::lock_guard<std::mutex> lock(ctx->mu);
    return flush_locked(ctx);
}

int32_t nef_metal_axpby(
    NefMetalCtx* ctx,
    NefMetalBuf* dst,
    float a,
    const NefMetalBuf* x,
    float b,
    uint64_t n
) {
    if (!ctx || !dst || !x) return -1;
    if (n == 0) return 0;
    std::lock_guard<std::mutex> lock(ctx->mu);
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = ensure_encoder_locked(ctx);
        VecOpParams p{n, a, b};
        [enc setComputePipelineState:ctx->pso_axpby];
        [enc setBuffer:dst->buf offset:0 atIndex:0];
        [enc setBuffer:x->buf offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        dispatch_1d_tg(enc, n, 256);
    }
    return 0;
}

int32_t nef_metal_fill(NefMetalCtx* ctx, NefMetalBuf* dst, float val, uint64_t n) {
    if (!ctx || !dst) return -1;
    if (n == 0) return 0;
    std::lock_guard<std::mutex> lock(ctx->mu);
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = ensure_encoder_locked(ctx);
        VecOpParams p{n, val, 0.0f};
        [enc setComputePipelineState:ctx->pso_fill];
        [enc setBuffer:dst->buf offset:0 atIndex:0];
        [enc setBytes:&p length:sizeof(p) atIndex:1];
        dispatch_1d_tg(enc, n, 256);
    }
    return 0;
}

int32_t nef_metal_add_scalar(NefMetalCtx* ctx, NefMetalBuf* dst, float val, uint64_t n) {
    if (!ctx || !dst) return -1;
    if (n == 0) return 0;
    std::lock_guard<std::mutex> lock(ctx->mu);
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = ensure_encoder_locked(ctx);
        VecOpParams p{n, val, 0.0f};
        [enc setComputePipelineState:ctx->pso_add_scalar];
        [enc setBuffer:dst->buf offset:0 atIndex:0];
        [enc setBytes:&p length:sizeof(p) atIndex:1];
        dispatch_1d_tg(enc, n, 256);
    }
    return 0;
}

int32_t nef_metal_lowpass_step(
    NefMetalCtx* ctx,
    NefMetalBuf* state,
    const NefMetalBuf* input,
    float tau,
    float dt,
    uint64_t n
) {
    if (!ctx || !state || !input) return -1;
    if (n == 0) return 0;
    float a = (tau > 0.0f) ? static_cast<float>(std::exp(-static_cast<double>(dt) / static_cast<double>(tau))) : 0.0f;
    float b = 1.0f - a;
    std::lock_guard<std::mutex> lock(ctx->mu);
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = ensure_encoder_locked(ctx);
        VecOpParams p{n, a, b};
        [enc setComputePipelineState:ctx->pso_lowpass];
        [enc setBuffer:state->buf offset:0 atIndex:0];
        [enc setBuffer:input->buf offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        dispatch_1d_tg(enc, n, 256);
    }
    return 0;
}

int32_t nef_metal_build_slab(
    NefMetalCtx* ctx,
    const NefMetalSlabBuildParams* params,
    NefMetalBuf* d_bias,
    NefMetalBuf* d_scaled_encoders,
    NefMetalBuf* d_decoders,
    NefMetalBuf* d_encoder_scale,
    NefMetalBuf* d_init_voltage
) {
    if (!ctx || !params || params->neurons_per_ens == 0 || params->neurons_per_ens > 112u) {
        return -1;
    }
    uint64_t n_ensembles = params->n_logical_dims * params->groups_per_logical;
    if (n_ensembles == 0) return 0;

    std::lock_guard<std::mutex> lock(ctx->mu);
    int32_t rc = flush_locked(ctx);
    if (rc != 0) return rc;

    const uint64_t max_chunk = 16384ull;
    for (uint64_t offset = 0; offset < n_ensembles; offset += max_chunk) {
        uint64_t count = n_ensembles - offset;
        if (count > max_chunk) count = max_chunk;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            SlabBuildUniforms u{};
            u.n_logical_dims = params->n_logical_dims;
            u.groups_per_logical = params->groups_per_logical;
            u.neurons_per_ens = params->neurons_per_ens;
            u.ens_dim = params->ens_dim;
            u.out_dim = params->out_dim;
            u.encoder_init = params->encoder_init;
            u.decoder_target = params->decoder_target;
            u.n_eval_points = params->n_eval_points;
            u.radius = params->radius;
            u.max_rate_low = params->max_rate_low;
            u.max_rate_high = params->max_rate_high;
            u.intercept_low = params->intercept_low;
            u.intercept_high = params->intercept_high;
            u.tau_rc = params->tau_rc;
            u.tau_ref = params->tau_ref;
            u.amplitude = params->amplitude;
            u.reg = params->reg;
            u.target_threshold = params->target_threshold;
            u.target_slope = params->target_slope;
            u.has_encoder_scale = (d_encoder_scale != nullptr) ? 1u : 0u;
            u.seed = params->seed;
            u.ens_offset = offset;
            u.n_ensembles_total = n_ensembles;

            [enc setComputePipelineState:ctx->pso_build_slab];
            [enc setBuffer:d_bias->buf offset:0 atIndex:0];
            [enc setBuffer:d_scaled_encoders->buf offset:0 atIndex:1];
            [enc setBuffer:d_decoders->buf offset:0 atIndex:2];
            [enc setBuffer:(d_encoder_scale ? d_encoder_scale->buf : ctx->dummy_buf) offset:0 atIndex:3];
            [enc setBuffer:d_init_voltage->buf offset:0 atIndex:4];
            [enc setBytes:&u length:sizeof(u) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(count), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] == MTLCommandBufferStatusError) {
                return -2;
            }
        }
    }
    return 0;
}

int32_t nef_metal_encode_and_lif_step(
    NefMetalCtx* ctx,
    const NefMetalSlabDesc* slab,
    const NefMetalBuf* x_in,
    float dt
) {
    if (!ctx || !slab || !x_in) return -1;
    float lp_a = (slab->pre_tau > 0.0f)
        ? static_cast<float>(std::exp(-static_cast<double>(dt) / static_cast<double>(slab->pre_tau)))
        : 0.0f;
    float lp_b = 1.0f - lp_a;

    std::lock_guard<std::mutex> lock(ctx->mu);
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = ensure_encoder_locked(ctx);

        // Zero active_count (1 u32) inside the same compute encoder (zero blit switches!)
        uint32_t one = 1u;
        [enc setComputePipelineState:ctx->pso_zero_u32];
        [enc setBuffer:slab->active_count->buf offset:0 atIndex:0];
        [enc setBytes:&one length:sizeof(one) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        SlabStepParams p{};
        p.n_neurons = slab->n_neurons;
        p.n_logical_dims = slab->n_logical_dims;
        p.neurons_per_ens = slab->neurons_per_ens;
        p.ens_dim = slab->ens_dim;
        p.out_dim = slab->out_dim;
        p.active_cap = slab->active_cap;
        p.tau_rc = slab->tau_rc;
        p.tau_ref = slab->tau_ref;
        p.min_voltage = slab->min_voltage;
        p.amplitude = slab->amplitude;
        p.dt = dt;
        p.lp_a = lp_a;
        p.lp_b = lp_b;
        p.has_pre_filtered = slab->has_pre_filtered;
        p.scale = 0.0f;
        p.out_len = 0u;

        [enc setComputePipelineState:ctx->pso_encode_lif];
        [enc setBuffer:slab->bias->buf offset:0 atIndex:0];
        [enc setBuffer:slab->scaled_encoders->buf offset:0 atIndex:1];
        [enc setBuffer:slab->voltage->buf offset:0 atIndex:2];
        [enc setBuffer:slab->refractory_time->buf offset:0 atIndex:3];
        [enc setBuffer:slab->spikes_bits->buf offset:0 atIndex:4];
        [enc setBuffer:slab->active_ids->buf offset:0 atIndex:5];
        [enc setBuffer:slab->active_count->buf offset:0 atIndex:6];
        [enc setBuffer:slab->frame_spikes->buf offset:0 atIndex:7];
        [enc setBuffer:(slab->pre_filtered ? slab->pre_filtered->buf : ctx->dummy_buf) offset:0 atIndex:8];
        [enc setBuffer:x_in->buf offset:0 atIndex:9];
        [enc setBytes:&p length:sizeof(p) atIndex:10];
        // Threadgroup size 256 (multiple of 32) so simd_ballot always executes on full 32-lane SIMD groups
        dispatch_1d_tg(enc, slab->n_neurons, 256);
    }
    return 0;
}

int32_t nef_metal_sparse_decode(
    NefMetalCtx* ctx,
    const NefMetalSlabDesc* slab,
    NefMetalBuf* x_out,
    float dt
) {
    if (!ctx || !slab || !x_out) return -1;
    uint64_t out_len = slab->n_logical_dims * slab->out_dim;
    float scale = slab->amplitude / dt;

    std::lock_guard<std::mutex> lock(ctx->mu);
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = ensure_encoder_locked(ctx);

        // Zero x_out inside the active compute encoder
        VecOpParams zp{out_len, 0.0f, 0.0f};
        [enc setComputePipelineState:ctx->pso_fill];
        [enc setBuffer:x_out->buf offset:0 atIndex:0];
        [enc setBytes:&zp length:sizeof(zp) atIndex:1];
        dispatch_1d_tg(enc, out_len, 256);

        SlabStepParams p{};
        p.n_neurons = slab->n_neurons;
        p.n_logical_dims = slab->n_logical_dims;
        p.neurons_per_ens = slab->neurons_per_ens;
        p.ens_dim = slab->ens_dim;
        p.out_dim = slab->out_dim;
        p.active_cap = slab->active_cap;
        p.scale = scale;
        p.out_len = static_cast<uint32_t>(out_len);

        uint32_t threads = 256;
        uint64_t est_active = (slab->n_neurons / 8ull) + 256ull;
        uint64_t blocks = (est_active + threads - 1) / threads;
        if (blocks < 1) blocks = 1;
        if (blocks > 4096) blocks = 4096;

        [enc setComputePipelineState:(out_len <= 64 ? ctx->pso_decode_small : ctx->pso_decode_auto)];
        [enc setBuffer:slab->decoders->buf offset:0 atIndex:0];
        [enc setBuffer:slab->spikes_bits->buf offset:0 atIndex:1];
        [enc setBuffer:slab->active_ids->buf offset:0 atIndex:2];
        [enc setBuffer:slab->active_count->buf offset:0 atIndex:3];
        [enc setBuffer:x_out->buf offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(blocks), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }
    return 0;
}

int32_t nef_metal_pes_update_inplace(
    NefMetalCtx* ctx,
    const NefMetalSlabDesc* slab,
    const NefMetalBuf* error,
    float learning_rate,
    float dt
) {
    if (!ctx || !slab || !error || !slab->pre_filtered) return -1;
    uint64_t n_per_logical = (slab->n_logical_dims > 0) ? (slab->n_neurons / slab->n_logical_dims) : slab->neurons_per_ens;
    float alpha = -learning_rate * dt / static_cast<float>(n_per_logical);
    std::lock_guard<std::mutex> lock(ctx->mu);
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = ensure_encoder_locked(ctx);
        SlabStepParams p{};
        p.n_neurons = slab->n_neurons;
        p.n_logical_dims = slab->n_logical_dims;
        p.neurons_per_ens = slab->neurons_per_ens;
        p.ens_dim = slab->ens_dim;
        p.out_dim = slab->out_dim;
        p.scale = alpha;

        [enc setComputePipelineState:ctx->pso_pes];
        [enc setBuffer:slab->decoders->buf offset:0 atIndex:0];
        [enc setBuffer:slab->pre_filtered->buf offset:0 atIndex:1];
        [enc setBuffer:error->buf offset:0 atIndex:2];
        [enc setBuffer:slab->frame_pes_sum->buf offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        dispatch_1d_tg(enc, slab->n_neurons, 256);
    }
    return 0;
}

int32_t nef_metal_voja_update_inplace(
    NefMetalCtx* ctx,
    const NefMetalSlabDesc* slab,
    const NefMetalBuf* pre_decoded,
    float learning_signal,
    float learning_rate,
    float dt
) {
    if (!ctx || !slab || !pre_decoded || !slab->pre_filtered || !slab->encoder_scale) return -1;
    float coeff = learning_rate * dt * learning_signal;
    if (coeff == 0.0f) return 0;

    std::lock_guard<std::mutex> lock(ctx->mu);
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = ensure_encoder_locked(ctx);
        SlabStepParams p{};
        p.n_neurons = slab->n_neurons;
        p.n_logical_dims = slab->n_logical_dims;
        p.neurons_per_ens = slab->neurons_per_ens;
        p.ens_dim = slab->ens_dim;
        p.out_dim = slab->out_dim;
        p.scale = coeff;

        [enc setComputePipelineState:ctx->pso_voja];
        [enc setBuffer:slab->scaled_encoders->buf offset:0 atIndex:0];
        [enc setBuffer:slab->encoder_scale->buf offset:0 atIndex:1];
        [enc setBuffer:slab->pre_filtered->buf offset:0 atIndex:2];
        [enc setBuffer:pre_decoded->buf offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        dispatch_1d_tg(enc, slab->n_neurons, 256);
    }
    return 0;
}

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
) {
    if (!ctx || !fa || !fb || !a || !b || !out || dim == 0) return -1;
    std::lock_guard<std::mutex> lock(ctx->mu);
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = ensure_encoder_locked(ctx);
        FftUniforms u{};
        u.n = dim;
        u.log2_n = log2_dim;

        // 1. Bit-reverse load a -> fa, b -> fb
        [enc setComputePipelineState:ctx->pso_fft_r2c];
        [enc setBuffer:a->buf offset:0 atIndex:0];
        [enc setBuffer:fa->buf offset:0 atIndex:1];
        [enc setBytes:&u length:sizeof(u) atIndex:2];
        dispatch_1d_tg(enc, dim, 256);

        [enc setBuffer:b->buf offset:0 atIndex:0];
        [enc setBuffer:fb->buf offset:0 atIndex:1];
        [enc setBytes:&u length:sizeof(u) atIndex:2];
        dispatch_1d_tg(enc, dim, 256);

        // 2. Forward FFT stages on fa and fb
        uint32_t half_n = dim >> 1;
        [enc setComputePipelineState:ctx->pso_fft_stage];
        for (uint32_t half_size = 1; half_size < dim; half_size <<= 1) {
            u.half_size = half_size;
            u.sign = -1.0f;
            [enc setBuffer:fa->buf offset:0 atIndex:0];
            [enc setBytes:&u length:sizeof(u) atIndex:1];
            dispatch_1d_tg(enc, half_n, 256);

            [enc setBuffer:fb->buf offset:0 atIndex:0];
            [enc setBytes:&u length:sizeof(u) atIndex:1];
            dispatch_1d_tg(enc, half_n, 256);
        }

        // 3. Pointwise complex multiply (with optional conjugates)
        u.invert_a = invert_a;
        u.invert_b = invert_b;
        u.scale = 1.0f;
        [enc setComputePipelineState:ctx->pso_fft_mul];
        [enc setBuffer:fa->buf offset:0 atIndex:0];
        [enc setBuffer:fb->buf offset:0 atIndex:1];
        [enc setBytes:&u length:sizeof(u) atIndex:2];
        dispatch_1d_tg(enc, dim, 256);

        // 4. Bit-reverse copy fa -> fb, then inverse FFT on fb
        [enc setComputePipelineState:ctx->pso_fft_bitrev];
        [enc setBuffer:fa->buf offset:0 atIndex:0];
        [enc setBuffer:fb->buf offset:0 atIndex:1];
        [enc setBytes:&u length:sizeof(u) atIndex:2];
        dispatch_1d_tg(enc, dim, 256);

        [enc setComputePipelineState:ctx->pso_fft_stage];
        for (uint32_t half_size = 1; half_size < dim; half_size <<= 1) {
            u.half_size = half_size;
            u.sign = 1.0f;
            [enc setBuffer:fb->buf offset:0 atIndex:0];
            [enc setBytes:&u length:sizeof(u) atIndex:1];
            dispatch_1d_tg(enc, half_n, 256);
        }

        // 5. Extract real part scaled by 1/dim
        u.scale = 1.0f / static_cast<float>(dim);
        [enc setComputePipelineState:ctx->pso_fft_c2r];
        [enc setBuffer:fb->buf offset:0 atIndex:0];
        [enc setBuffer:out->buf offset:0 atIndex:1];
        [enc setBytes:&u length:sizeof(u) atIndex:2];
        dispatch_1d_tg(enc, dim, 256);
    }
    return 0;
}

int32_t nef_metal_spiking_conv2d_step(
    NefMetalCtx* ctx,
    const NefMetalConvDesc* layer,
    const NefMetalBuf* input,
    NefMetalBuf* output,
    float dt
) {
    if (!ctx || !layer || !input || !output) return -1;
    float lp_a = (layer->tau_syn > 0.0f)
        ? static_cast<float>(std::exp(-static_cast<double>(dt) / static_cast<double>(layer->tau_syn)))
        : 0.0f;
    float lp_b = 1.0f - lp_a;
    float rate_scale = layer->amplitude / (dt * static_cast<float>(layer->pop_per_channel) * 200.0f);
    uint64_t total_pixels = static_cast<uint64_t>(layer->out_c_base) * layer->out_h * layer->out_w;

    std::lock_guard<std::mutex> lock(ctx->mu);
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = ensure_encoder_locked(ctx);
        ConvStepUniforms u{};
        u.in_h = layer->in_h;
        u.in_w = layer->in_w;
        u.in_c = layer->in_c;
        u.out_h = layer->out_h;
        u.out_w = layer->out_w;
        u.out_c_base = layer->out_c_base;
        u.pop_per_channel = layer->pop_per_channel;
        u.kernel_size = layer->kernel_size;
        u.stride = layer->stride;
        u.pad = layer->pad;
        u.tau_rc = layer->tau_rc;
        u.tau_ref = layer->tau_ref;
        u.min_voltage = layer->min_voltage;
        u.dt = dt;
        u.lp_a = lp_a;
        u.lp_b = lp_b;
        u.rate_scale = rate_scale;

        if (layer->kernel_size == 3u && layer->stride <= 2u) {
            [enc setComputePipelineState:ctx->pso_conv2d_3x3];
            [enc setBuffer:layer->weights->buf offset:0 atIndex:0];
            [enc setBuffer:layer->conv_bias->buf offset:0 atIndex:1];
            [enc setBuffer:layer->pop_gain->buf offset:0 atIndex:2];
            [enc setBuffer:layer->pop_bias->buf offset:0 atIndex:3];
            [enc setBuffer:layer->voltage->buf offset:0 atIndex:4];
            [enc setBuffer:layer->refractory_time->buf offset:0 atIndex:5];
            [enc setBuffer:layer->lowpass_out->buf offset:0 atIndex:6];
            [enc setBuffer:layer->frame_spikes->buf offset:0 atIndex:7];
            [enc setBuffer:input->buf offset:0 atIndex:8];
            [enc setBuffer:output->buf offset:0 atIndex:9];
            [enc setBytes:&u length:sizeof(u) atIndex:10];
            uint32_t gx = (layer->out_w + 15u) / 16u;
            uint32_t gy = (layer->out_h + 15u) / 16u;
            uint32_t gz = (layer->out_c_base + 3u) / 4u;
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        } else {
            [enc setComputePipelineState:ctx->pso_conv2d];
            [enc setBuffer:layer->weights->buf offset:0 atIndex:0];
            [enc setBuffer:layer->conv_bias->buf offset:0 atIndex:1];
            [enc setBuffer:layer->pop_gain->buf offset:0 atIndex:2];
            [enc setBuffer:layer->pop_bias->buf offset:0 atIndex:3];
            [enc setBuffer:layer->voltage->buf offset:0 atIndex:4];
            [enc setBuffer:layer->refractory_time->buf offset:0 atIndex:5];
            [enc setBuffer:layer->lowpass_out->buf offset:0 atIndex:6];
            [enc setBuffer:layer->frame_spikes->buf offset:0 atIndex:7];
            [enc setBuffer:input->buf offset:0 atIndex:8];
            [enc setBuffer:output->buf offset:0 atIndex:9];
            [enc setBytes:&u length:sizeof(u) atIndex:10];
            dispatch_1d_tg(enc, total_pixels, 256);
        }
    }
    return 0;
}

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
) {
    if (!ctx || n_actions == 0) return -1;
    std::lock_guard<std::mutex> lock(ctx->mu);
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = ensure_encoder_locked(ctx);
        [enc setComputePipelineState:ctx->pso_bg_nuclei];
        [enc setBuffer:util->buf offset:0 atIndex:0];
        [enc setBuffer:str_d1_gaba->buf offset:0 atIndex:1];
        [enc setBuffer:str_d2_gaba->buf offset:0 atIndex:2];
        [enc setBuffer:stn_ampa->buf offset:0 atIndex:3];
        [enc setBuffer:gpe_gaba->buf offset:0 atIndex:4];
        [enc setBuffer:str_d1_in->buf offset:0 atIndex:5];
        [enc setBuffer:str_d2_in->buf offset:0 atIndex:6];
        [enc setBuffer:stn_in->buf offset:0 atIndex:7];
        [enc setBuffer:gpi_in->buf offset:0 atIndex:8];
        [enc setBuffer:gpe_in->buf offset:0 atIndex:9];
        [enc setBytes:&n_actions length:sizeof(n_actions) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    return 0;
}

int32_t nef_metal_bg_prepare_thalamus_input(
    NefMetalCtx* ctx,
    const NefMetalBuf* gpi_dec,
    const NefMetalBuf* thal_filt,
    NefMetalBuf* thal_in,
    uint32_t n_actions
) {
    if (!ctx || n_actions == 0) return -1;
    std::lock_guard<std::mutex> lock(ctx->mu);
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = ensure_encoder_locked(ctx);
        [enc setComputePipelineState:ctx->pso_bg_thal];
        [enc setBuffer:gpi_dec->buf offset:0 atIndex:0];
        [enc setBuffer:thal_filt->buf offset:0 atIndex:1];
        [enc setBuffer:thal_in->buf offset:0 atIndex:2];
        [enc setBytes:&n_actions length:sizeof(n_actions) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    return 0;
}

} // extern "C"
