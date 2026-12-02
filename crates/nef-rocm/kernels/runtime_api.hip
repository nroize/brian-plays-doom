// Unity C-ABI entry point exporting all HIP runtime & kernel functions in `nef_kernels.h`.
//
// Compiles cleanly under BOTH:
//   1. `hipcc --offload-arch=gfx1100 -O3 -shared -DNEF_BUILD_DLL runtime_api.hip -o nef_rocm_kernels.dll`
//   2. `clang++ -std=c++17 -O2 -Wall -Wextra -Werror -shared -DNEF_HIP_CPU_SIM runtime_api.hip -o libnef_rocm_kernels_cpusim.dylib`

#include "hip_compat.h"
#include "nef_kernels.h"

#include "circconv.hip"
#include "lif_slab.hip"
#include "nef_solver.hip"
#include "spiking_conv2d.hip"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static thread_local char g_last_error[512] = "ok";

static void set_error(const char* msg) {
    if (msg != nullptr) {
        std::snprintf(g_last_error, sizeof(g_last_error), "%s", msg);
    }
}

#ifndef NEF_HIP_CPU_SIM
#define HIP_CHECK(expr)                                                            \
    do {                                                                           \
        hipError_t _err = (expr);                                                  \
        if (_err != hipSuccess) {                                                  \
            set_error(hipGetErrorString(_err));                                    \
            return (_err == hipErrorMemoryAllocation) ? NEF_ERR_OOM : NEF_ERR_RUNTIME; \
        }                                                                          \
    } while (0)
#endif

extern "C" {

NEF_API const char* nef_hip_last_error(void) {
    return g_last_error;
}

NEF_API int32_t nef_hip_init(int32_t device_id) {
#ifdef NEF_HIP_CPU_SIM
    (void)device_id;
    set_error("ok (CPU-sim)");
    return NEF_OK;
#else
    int count = 0;
    HIP_CHECK(hipGetDeviceCount(&count));
    if (count <= 0 || device_id < 0 || device_id >= count) {
        set_error("No matching AMD HIP GPU device found");
        return NEF_ERR_RUNTIME;
    }
    HIP_CHECK(hipSetDevice(device_id));
    // Warm up context
    HIP_CHECK(hipFree(nullptr));
#ifdef NEF_HAVE_ROCFFT
    if (rocfft_setup() != rocfft_status_success) {
        set_error("rocfft_setup failed");
        return NEF_ERR_RUNTIME;
    }
#endif
    return NEF_OK;
#endif
}

NEF_API int32_t nef_hip_device_name(int32_t device_id, char* buf, size_t buf_len) {
    if (!buf || buf_len == 0) return NEF_ERR_INVALID_ARG;
#ifdef NEF_HIP_CPU_SIM
    (void)device_id;
    std::snprintf(buf, buf_len, "HIP-CPU-SIM (Mac Kernel Verifier)");
    return NEF_OK;
#else
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, device_id));
    std::snprintf(buf, buf_len, "%s (%s)", prop.name, prop.gcnArchName);
    return NEF_OK;
#endif
}

NEF_API int32_t nef_hip_mem_info(uint64_t* free_bytes, uint64_t* total_bytes) {
    if (!free_bytes || !total_bytes) return NEF_ERR_INVALID_ARG;
#ifdef NEF_HIP_CPU_SIM
    *total_bytes = 32ULL * 1024ULL * 1024ULL * 1024ULL;
    *free_bytes = 30ULL * 1024ULL * 1024ULL * 1024ULL;
    return NEF_OK;
#else
    size_t f = 0, t = 0;
    HIP_CHECK(hipMemGetInfo(&f, &t));
    *free_bytes = static_cast<uint64_t>(f);
    *total_bytes = static_cast<uint64_t>(t);
    return NEF_OK;
#endif
}

NEF_API int32_t nef_hip_malloc(void** ptr_out, size_t bytes) {
    if (!ptr_out) return NEF_ERR_INVALID_ARG;
    if (bytes == 0) bytes = 16;
#ifdef NEF_HIP_CPU_SIM
    void* p = std::calloc(1, bytes);
    if (!p) return NEF_ERR_OOM;
    *ptr_out = p;
    return NEF_OK;
#else
    HIP_CHECK(hipMalloc(ptr_out, bytes));
    return NEF_OK;
#endif
}

NEF_API int32_t nef_hip_free(void* ptr) {
    if (!ptr) return NEF_OK;
#ifdef NEF_HIP_CPU_SIM
    std::free(ptr);
    return NEF_OK;
#else
    HIP_CHECK(hipFree(ptr));
    return NEF_OK;
#endif
}

NEF_API int32_t nef_hip_memset_zero(void* ptr, size_t bytes) {
    if (!ptr || bytes == 0) return NEF_OK;
#ifdef NEF_HIP_CPU_SIM
    std::memset(ptr, 0, bytes);
    return NEF_OK;
#else
    HIP_CHECK(hipMemset(ptr, 0, bytes));
    return NEF_OK;
#endif
}

NEF_API int32_t nef_hip_memcpy_h2d(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return NEF_OK;
    if (!dst || !src) return NEF_ERR_INVALID_ARG;
#ifdef NEF_HIP_CPU_SIM
    std::memcpy(dst, src, bytes);
    return NEF_OK;
#else
    HIP_CHECK(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice));
    return NEF_OK;
#endif
}

NEF_API int32_t nef_hip_memcpy_d2h(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return NEF_OK;
    if (!dst || !src) return NEF_ERR_INVALID_ARG;
#ifdef NEF_HIP_CPU_SIM
    std::memcpy(dst, src, bytes);
    return NEF_OK;
#else
    HIP_CHECK(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToHost));
    return NEF_OK;
#endif
}

NEF_API int32_t nef_hip_sync(void) {
#ifdef NEF_HIP_CPU_SIM
    return NEF_OK;
#else
    HIP_CHECK(hipDeviceSynchronize());
    return NEF_OK;
#endif
}

NEF_API int32_t nef_hip_axpby(float* dst, float a, const float* x, float b, uint64_t n) {
    if (n == 0) return NEF_OK;
#ifdef NEF_HIP_CPU_SIM
    for (uint64_t i = 0; i < n; ++i) {
        dst[i] = a * x[i] + b * dst[i];
    }
    return NEF_OK;
#else
    uint32_t threads = 256;
    uint32_t blocks = static_cast<uint32_t>((n + threads - 1) / threads);
    hipLaunchKernelGGL(kernel_axpby, dim3(blocks), dim3(threads), 0, 0, dst, a, x, b, n);
    HIP_CHECK(hipGetLastError());
    return NEF_OK;
#endif
}

NEF_API int32_t nef_hip_fill(float* dst, float val, uint64_t n) {
    if (n == 0) return NEF_OK;
#ifdef NEF_HIP_CPU_SIM
    for (uint64_t i = 0; i < n; ++i) dst[i] = val;
    return NEF_OK;
#else
    uint32_t threads = 256;
    uint32_t blocks = static_cast<uint32_t>((n + threads - 1) / threads);
    hipLaunchKernelGGL(kernel_fill, dim3(blocks), dim3(threads), 0, 0, dst, val, n);
    HIP_CHECK(hipGetLastError());
    return NEF_OK;
#endif
}

NEF_API int32_t nef_hip_add_scalar(float* dst, float val, uint64_t n) {
    if (n == 0) return NEF_OK;
#ifdef NEF_HIP_CPU_SIM
    for (uint64_t i = 0; i < n; ++i) dst[i] += val;
    return NEF_OK;
#else
    uint32_t threads = 256;
    uint32_t blocks = static_cast<uint32_t>((n + threads - 1) / threads);
    hipLaunchKernelGGL(kernel_add_scalar, dim3(blocks), dim3(threads), 0, 0, dst, val, n);
    HIP_CHECK(hipGetLastError());
    return NEF_OK;
#endif
}

NEF_API int32_t nef_hip_build_slab(
    const NefSlabBuildParams* params,
    float* d_bias,
    float* d_scaled_encoders,
    float* d_decoders,
    float* d_encoder_scale,
    float* d_init_voltage
) {
    if (!params || params->neurons_per_ens == 0 || params->neurons_per_ens > NEF_MAX_NEURONS_PER_ENS) {
        set_error("neurons_per_ens must be in [1, 128]");
        return NEF_ERR_INVALID_ARG;
    }
    uint64_t n_ensembles = params->n_logical_dims * params->groups_per_logical;
    if (n_ensembles == 0) return NEF_OK;

#ifdef NEF_HIP_CPU_SIM
    uint32_t n = params->neurons_per_ens;
    std::vector<float> gram((n * (n + 1u)) / 2u);
    std::vector<float> rhs(n * params->out_dim);
    for (uint64_t e = 0; e < n_ensembles; ++e) {
        uint64_t base = e * n;
        build_single_ensemble_serial(
            *params,
            e,
            d_bias + base,
            d_scaled_encoders + base * params->ens_dim,
            d_decoders + base * params->out_dim,
            d_encoder_scale ? (d_encoder_scale + base) : nullptr,
            d_init_voltage + base,
            gram.data(),
            rhs.data()
        );
    }
    return NEF_OK;
#else
    // Stream chunks of up to 65,535 blocks per launch to stay well inside grid limits
    const uint64_t max_chunk = 32768ull;
    for (uint64_t offset = 0; offset < n_ensembles; offset += max_chunk) {
        uint64_t count = n_ensembles - offset;
        if (count > max_chunk) count = max_chunk;
        hipLaunchKernelGGL(
            kernel_build_slab_batched,
            dim3(static_cast<uint32_t>(count)),
            dim3(64),
            0,
            0,
            *params,
            offset,
            n_ensembles,
            d_bias,
            d_scaled_encoders,
            d_decoders,
            d_encoder_scale,
            d_init_voltage
        );
        HIP_CHECK(hipGetLastError());
    }
    HIP_CHECK(hipDeviceSynchronize());
    return NEF_OK;
#endif
}

NEF_API int32_t nef_hip_encode_and_lif_step(
    const NefLifSlabDesc* slab,
    const float* d_x_in,
    float dt
) {
    if (!slab || !d_x_in) return NEF_ERR_INVALID_ARG;
    float lp_a = (slab->pre_tau > 0.0f) ? static_cast<float>(std::exp(-static_cast<double>(dt) / static_cast<double>(slab->pre_tau))) : 0.0f;
    float lp_b = 1.0f - lp_a;

#ifdef NEF_HIP_CPU_SIM
    uint64_t n_words = (slab->n_neurons + 31ull) / 32ull;
    std::memset(slab->spikes_bits, 0, static_cast<size_t>(n_words * sizeof(uint32_t)));
    uint32_t active_cnt = 0;
    float spike_amp = slab->amplitude / dt;

    for (uint64_t i = 0; i < slab->n_neurons; ++i) {
        uint64_t ens = i / slab->neurons_per_ens;
        uint64_t logical = ens % slab->n_logical_dims;
        float j = slab->bias[i];
        if (slab->ens_dim == 1) {
            j += slab->scaled_encoders[i] * d_x_in[logical];
        } else {
            j += slab->scaled_encoders[i * 2] * d_x_in[logical * 2]
               + slab->scaled_encoders[i * 2 + 1] * d_x_in[logical * 2 + 1];
        }
        bool sp = nef_lif_step_scalar(
            dt, j, slab->tau_rc, slab->tau_ref, slab->min_voltage,
            slab->voltage[i], slab->refractory_time[i]
        );
        if (sp) {
            slab->spikes_bits[i >> 5] |= (1u << (i & 31u));
            if (active_cnt < slab->active_cap) {
                slab->active_ids[active_cnt] = static_cast<uint32_t>(i);
            }
            active_cnt += 1u;
        }
        if (slab->pre_filtered != nullptr) {
            slab->pre_filtered[i] = lp_a * slab->pre_filtered[i] + lp_b * (sp ? spike_amp : 0.0f);
        }
    }
    *slab->active_count = active_cnt;
    *slab->frame_spikes += static_cast<uint64_t>(active_cnt);
    return NEF_OK;
#else
    HIP_CHECK(hipMemsetAsync(slab->active_count, 0, sizeof(uint32_t), 0));
    uint32_t threads = 256;
    uint32_t blocks = static_cast<uint32_t>((slab->n_neurons + threads - 1) / threads);
    hipLaunchKernelGGL(
        kernel_encode_and_lif_step,
        dim3(blocks),
        dim3(threads),
        0,
        0,
        *slab,
        d_x_in,
        dt,
        lp_a,
        lp_b
    );
    HIP_CHECK(hipGetLastError());
    return NEF_OK;
#endif
}

NEF_API int32_t nef_hip_sparse_decode(
    const NefLifSlabDesc* slab,
    float* d_x_out,
    float dt
) {
    if (!slab || !d_x_out) return NEF_ERR_INVALID_ARG;
    uint64_t out_len = slab->n_logical_dims * slab->out_dim;
    float scale = slab->amplitude / dt;

#ifdef NEF_HIP_CPU_SIM
    std::memset(d_x_out, 0, static_cast<size_t>(out_len * sizeof(float)));
    uint64_t spike_count = static_cast<uint64_t>(*slab->active_count);
    if (spike_count == 0) return NEF_OK;

    if (spike_count <= slab->active_cap) {
        for (uint64_t k = 0; k < spike_count; ++k) {
            uint64_t i = slab->active_ids[k];
            uint64_t ens = i / slab->neurons_per_ens;
            uint64_t logical = ens % slab->n_logical_dims;
            if (slab->out_dim == 1) {
                d_x_out[logical] += slab->decoders[i] * scale;
            } else {
                for (uint32_t d = 0; d < slab->out_dim; ++d) {
                    d_x_out[logical * slab->out_dim + d] += slab->decoders[i * slab->out_dim + d] * scale;
                }
            }
        }
    } else {
        uint64_t n_words = (slab->n_neurons + 31ull) / 32ull;
        for (uint64_t w_idx = 0; w_idx < n_words; ++w_idx) {
            uint32_t w = slab->spikes_bits[w_idx];
            uint64_t base = w_idx * 32ull;
            while (w != 0u) {
                uint32_t tz = static_cast<uint32_t>(__builtin_ctz(w));
                uint64_t i = base + tz;
                if (i < slab->n_neurons) {
                    uint64_t ens = i / slab->neurons_per_ens;
                    uint64_t logical = ens % slab->n_logical_dims;
                    for (uint32_t d = 0; d < slab->out_dim; ++d) {
                        d_x_out[logical * slab->out_dim + d] += slab->decoders[i * slab->out_dim + d] * scale;
                    }
                }
                w &= (w - 1u);
            }
        }
    }
    return NEF_OK;
#else
    HIP_CHECK(hipMemsetAsync(d_x_out, 0, static_cast<size_t>(out_len * sizeof(float)), 0));
    uint32_t threads = 256;
    uint32_t est_active = static_cast<uint32_t>((slab->n_neurons / 8ull) + 256ull);
    uint32_t blocks = (est_active + threads - 1) / threads;
    if (blocks < 1) blocks = 1;
    if (blocks > 4096) blocks = 4096;
    if (out_len <= 64) {
        if (blocks > 1024) blocks = 1024;
        hipLaunchKernelGGL(
            kernel_sparse_decode_small_auto,
            dim3(blocks),
            dim3(threads),
            0,
            0,
            *slab,
            d_x_out,
            scale,
            static_cast<uint32_t>(out_len)
        );
    } else {
        hipLaunchKernelGGL(
            kernel_sparse_decode_auto,
            dim3(blocks),
            dim3(threads),
            0,
            0,
            *slab,
            d_x_out,
            scale
        );
    }
    HIP_CHECK(hipGetLastError());
    return NEF_OK;
#endif
}

NEF_API int32_t nef_hip_lowpass_step(
    float* d_state,
    const float* d_input,
    float a,
    float b,
    uint64_t n
) {
    if (n == 0) return NEF_OK;
#ifdef NEF_HIP_CPU_SIM
    for (uint64_t i = 0; i < n; ++i) {
        d_state[i] = a * d_state[i] + b * d_input[i];
    }
    return NEF_OK;
#else
    uint32_t threads = 256;
    uint32_t blocks = static_cast<uint32_t>((n + threads - 1) / threads);
    hipLaunchKernelGGL(kernel_lowpass_step, dim3(blocks), dim3(threads), 0, 0, d_state, d_input, a, b, n);
    HIP_CHECK(hipGetLastError());
    return NEF_OK;
#endif
}

NEF_API int32_t nef_hip_fft_plan_create(uint64_t dim, void** plan_out) {
    if (!plan_out || dim < 2 || (dim & (dim - 1)) != 0) {
        set_error("FFT dim must be a power of 2 >= 2");
        return NEF_ERR_INVALID_ARG;
    }
    auto* plan = new NefFftPlanImpl();
    std::memset(plan, 0, sizeof(NefFftPlanImpl));
    plan->dim = dim;
    uint32_t lg = 0;
    uint64_t tmp = dim;
    while (tmp > 1) { tmp >>= 1; ++lg; }
    plan->log2_dim = lg;

    size_t cbytes = static_cast<size_t>(dim * sizeof(NefComplex));
    if (nef_hip_malloc(reinterpret_cast<void**>(&plan->d_fa), cbytes) != NEF_OK ||
        nef_hip_malloc(reinterpret_cast<void**>(&plan->d_fb), cbytes) != NEF_OK) {
        nef_hip_free(plan->d_fa);
        nef_hip_free(plan->d_fb);
        delete plan;
        return NEF_ERR_OOM;
    }

#if !defined(NEF_HIP_CPU_SIM) && defined(NEF_HAVE_ROCFFT)
    size_t length = static_cast<size_t>(dim);
    if (rocfft_plan_create(&plan->plan_r2c, rocfft_placement_notinplace,
            rocfft_transform_type_real_forward, rocfft_precision_single, 1, &length, 1, nullptr) != rocfft_status_success ||
        rocfft_plan_create(&plan->plan_c2r, rocfft_placement_notinplace,
            rocfft_transform_type_real_inverse, rocfft_precision_single, 1, &length, 1, nullptr) != rocfft_status_success) {
        set_error("rocfft_plan_create failed");
        nef_hip_fft_plan_destroy(plan);
        return NEF_ERR_RUNTIME;
    }
    rocfft_execution_info_create(&plan->exec_r2c);
    rocfft_execution_info_create(&plan->exec_c2r);
    size_t wb1 = 0, wb2 = 0;
    rocfft_plan_get_work_buffer_size(plan->plan_r2c, &wb1);
    rocfft_plan_get_work_buffer_size(plan->plan_c2r, &wb2);
    if (wb1 > 0) {
        HIP_CHECK(hipMalloc(&plan->work_r2c, wb1));
        rocfft_execution_info_set_work_buffer(plan->exec_r2c, plan->work_r2c, wb1);
    }
    if (wb2 > 0) {
        HIP_CHECK(hipMalloc(&plan->work_c2r, wb2));
        rocfft_execution_info_set_work_buffer(plan->exec_c2r, plan->work_c2r, wb2);
    }
#endif

    *plan_out = plan;
    return NEF_OK;
}

NEF_API int32_t nef_hip_fft_plan_destroy(void* plan_ptr) {
    if (!plan_ptr) return NEF_OK;
    auto* plan = static_cast<NefFftPlanImpl*>(plan_ptr);
#if !defined(NEF_HIP_CPU_SIM) && defined(NEF_HAVE_ROCFFT)
    if (plan->work_r2c) hipFree(plan->work_r2c);
    if (plan->work_c2r) hipFree(plan->work_c2r);
    if (plan->exec_r2c) rocfft_execution_info_destroy(plan->exec_r2c);
    if (plan->exec_c2r) rocfft_execution_info_destroy(plan->exec_c2r);
    if (plan->plan_r2c) rocfft_plan_destroy(plan->plan_r2c);
    if (plan->plan_c2r) rocfft_plan_destroy(plan->plan_c2r);
#endif
    nef_hip_free(plan->d_fa);
    nef_hip_free(plan->d_fb);
    delete plan;
    return NEF_OK;
}

NEF_API int32_t nef_hip_circconv(
    void* plan_ptr,
    const float* d_a,
    const float* d_b,
    float* d_out,
    int32_t invert_a,
    int32_t invert_b
) {
    if (!plan_ptr || !d_a || !d_b || !d_out) return NEF_ERR_INVALID_ARG;
    auto* plan = static_cast<NefFftPlanImpl*>(plan_ptr);
    uint32_t n = static_cast<uint32_t>(plan->dim);
    float inv_n = 1.0f / static_cast<float>(n);

#ifdef NEF_HIP_CPU_SIM
    for (uint32_t i = 0; i < n; ++i) {
        plan->d_fa[i] = { d_a[i], 0.0f };
        plan->d_fb[i] = { d_b[i], 0.0f };
    }
    cpu_sim_fft_inplace(plan->d_fa, n, plan->log2_dim, -1.0f);
    cpu_sim_fft_inplace(plan->d_fb, n, plan->log2_dim, -1.0f);
    for (uint32_t i = 0; i < n; ++i) {
        float ar = plan->d_fa[i].re;
        float ai = invert_a ? -plan->d_fa[i].im : plan->d_fa[i].im;
        float br = plan->d_fb[i].re;
        float bi = invert_b ? -plan->d_fb[i].im : plan->d_fb[i].im;
        plan->d_fa[i] = { ar * br - ai * bi, ar * bi + ai * br };
    }
    cpu_sim_fft_inplace(plan->d_fa, n, plan->log2_dim, +1.0f);
    for (uint32_t i = 0; i < n; ++i) {
        d_out[i] = plan->d_fa[i].re * inv_n;
    }
    return NEF_OK;
#elif defined(NEF_HAVE_ROCFFT)
    void* in_a[1] = { const_cast<float*>(d_a) };
    void* out_a[1] = { plan->d_fa };
    void* in_b[1] = { const_cast<float*>(d_b) };
    void* out_b[1] = { plan->d_fb };
    if (rocfft_execute(plan->plan_r2c, in_a, out_a, plan->exec_r2c) != rocfft_status_success ||
        rocfft_execute(plan->plan_r2c, in_b, out_b, plan->exec_r2c) != rocfft_status_success) {
        set_error("rocfft forward execute failed");
        return NEF_ERR_RUNTIME;
    }
    uint32_t half_bins = (n / 2u) + 1u;
    uint32_t threads = 256;
    uint32_t blocks = (half_bins + threads - 1) / threads;
    hipLaunchKernelGGL(
        kernel_complex_mul_conj,
        dim3(blocks),
        dim3(threads),
        0,
        0,
        plan->d_fa,
        plan->d_fb,
        half_bins,
        invert_a,
        invert_b,
        inv_n
    );
    HIP_CHECK(hipGetLastError());
    void* in_c[1] = { plan->d_fa };
    void* out_c[1] = { d_out };
    if (rocfft_execute(plan->plan_c2r, in_c, out_c, plan->exec_c2r) != rocfft_status_success) {
        set_error("rocfft inverse execute failed");
        return NEF_ERR_RUNTIME;
    }
    return NEF_OK;
#else
    uint32_t threads = 256;
    uint32_t blocks_n = (n + threads - 1) / threads;
    uint32_t blocks_half = ((n >> 1) + threads - 1) / threads;

    hipLaunchKernelGGL(kernel_real_to_bitrev_complex, dim3(blocks_n), dim3(threads), 0, 0, d_a, plan->d_fa, n, plan->log2_dim);
    hipLaunchKernelGGL(kernel_real_to_bitrev_complex, dim3(blocks_n), dim3(threads), 0, 0, d_b, plan->d_fb, n, plan->log2_dim);
    for (uint32_t hs = 1; hs < n; hs <<= 1) {
        hipLaunchKernelGGL(kernel_fft_stage, dim3(blocks_half), dim3(threads), 0, 0, plan->d_fa, n, hs, -1.0f);
        hipLaunchKernelGGL(kernel_fft_stage, dim3(blocks_half), dim3(threads), 0, 0, plan->d_fb, n, hs, -1.0f);
    }
    hipLaunchKernelGGL(kernel_complex_mul_conj, dim3(blocks_n), dim3(threads), 0, 0, plan->d_fa, plan->d_fb, n, invert_a, invert_b, 1.0f);
    hipLaunchKernelGGL(kernel_bitrev_complex_copy, dim3(blocks_n), dim3(threads), 0, 0, plan->d_fa, plan->d_fb, n, plan->log2_dim);
    for (uint32_t hs = 1; hs < n; hs <<= 1) {
        hipLaunchKernelGGL(kernel_fft_stage, dim3(blocks_half), dim3(threads), 0, 0, plan->d_fb, n, hs, +1.0f);
    }
    hipLaunchKernelGGL(kernel_complex_to_real_scaled, dim3(blocks_n), dim3(threads), 0, 0, plan->d_fb, d_out, n, inv_n);
    HIP_CHECK(hipGetLastError());
    return NEF_OK;
#endif
}

NEF_API int32_t nef_hip_pes_update_inplace(
    const NefLifSlabDesc* slab,
    const float* d_error,
    float learning_rate,
    float dt
) {
    if (!slab || !d_error || !slab->pre_filtered || !slab->frame_pes_sum) return NEF_ERR_INVALID_ARG;
    double n_per_logical = static_cast<double>(slab->neurons_per_ens) * static_cast<double>(slab->groups_per_logical);
    float alpha = static_cast<float>(-static_cast<double>(learning_rate) * static_cast<double>(dt) / n_per_logical);

#ifdef NEF_HIP_CPU_SIM
    double sum_abs = 0.0;
    for (uint64_t i = 0; i < slab->n_neurons; ++i) {
        float a_i = slab->pre_filtered[i];
        if (a_i == 0.0f) continue;
        uint64_t ens = i / slab->neurons_per_ens;
        uint64_t logical = ens % slab->n_logical_dims;
        for (uint32_t d = 0; d < slab->out_dim; ++d) {
            float delta = alpha * d_error[logical * slab->out_dim + d] * a_i;
            slab->decoders[i * slab->out_dim + d] += delta;
            sum_abs += std::fabs(static_cast<double>(delta));
        }
    }
    *slab->frame_pes_sum += static_cast<float>(sum_abs);
    return NEF_OK;
#else
    uint32_t threads = 256;
    uint32_t blocks = static_cast<uint32_t>((slab->n_neurons + threads - 1) / threads);
    if (blocks > 2048u) blocks = 2048u;
    hipLaunchKernelGGL(
        kernel_pes_update_inplace,
        dim3(blocks),
        dim3(threads),
        0,
        0,
        *slab,
        d_error,
        alpha,
        slab->frame_pes_sum
    );
    HIP_CHECK(hipGetLastError());
    return NEF_OK;
#endif
}

NEF_API int32_t nef_hip_voja_update_inplace(
    const NefLifSlabDesc* slab,
    const float* d_pre_decoded,
    float learning_signal,
    float learning_rate,
    float dt
) {
    if (!slab || !d_pre_decoded || !slab->pre_filtered || !slab->encoder_scale) return NEF_ERR_INVALID_ARG;
    if (learning_signal == 0.0f) return NEF_OK;
    float coeff = learning_rate * dt * learning_signal;

#ifdef NEF_HIP_CPU_SIM
    for (uint64_t i = 0; i < slab->n_neurons; ++i) {
        float pf = slab->pre_filtered[i];
        if (pf == 0.0f) continue;
        float scale = slab->encoder_scale[i];
        float step = coeff * pf;
        uint64_t ens = i / slab->neurons_per_ens;
        uint64_t logical = ens % slab->n_logical_dims;
        for (uint32_t d = 0; d < slab->ens_dim; ++d) {
            float e = slab->scaled_encoders[i * slab->ens_dim + d];
            slab->scaled_encoders[i * slab->ens_dim + d] = e + step * (scale * d_pre_decoded[logical * slab->ens_dim + d] - e);
        }
    }
    return NEF_OK;
#else
    uint32_t threads = 256;
    uint32_t blocks = static_cast<uint32_t>((slab->n_neurons + threads - 1) / threads);
    hipLaunchKernelGGL(
        kernel_voja_update_inplace,
        dim3(blocks),
        dim3(threads),
        0,
        0,
        *slab,
        d_pre_decoded,
        coeff
    );
    HIP_CHECK(hipGetLastError());
    return NEF_OK;
#endif
}

NEF_API int32_t nef_hip_spiking_conv2d_step(
    const NefConvLayerDesc* layer,
    const float* d_input,
    float* d_output,
    float dt
) {
    if (!layer || !d_input || !d_output) return NEF_ERR_INVALID_ARG;
    float lp_a = (layer->tau_syn > 0.0f) ? static_cast<float>(std::exp(-static_cast<double>(dt) / static_cast<double>(layer->tau_syn))) : 0.0f;
    float lp_b = 1.0f - lp_a;
    float rate_scale = (layer->amplitude / dt) / (200.0f * static_cast<float>(layer->pop_per_channel));

#ifdef NEF_HIP_CPU_SIM
    uint64_t total_pixels = static_cast<uint64_t>(layer->out_c_base) * layer->out_h * layer->out_w;
    uint64_t total_spikes = 0;
    uint32_t k = layer->kernel_size;
    uint32_t kk = k * k;
    uint32_t hw = layer->out_h * layer->out_w;
    uint32_t pop = layer->pop_per_channel;

    for (uint64_t pix = 0; pix < total_pixels; ++pix) {
        uint32_t c_out = static_cast<uint32_t>(pix / hw);
        uint32_t rem = static_cast<uint32_t>(pix - static_cast<uint64_t>(c_out) * hw);
        uint32_t oy = rem / layer->out_w;
        uint32_t ox = rem - oy * layer->out_w;

        float acc = layer->conv_bias[c_out];
        uint64_t w_c_off = static_cast<uint64_t>(c_out) * layer->in_c * kk;
        for (uint32_t ci = 0; ci < layer->in_c; ++ci) {
            uint64_t in_c_off = static_cast<uint64_t>(ci) * layer->in_h * layer->in_w;
            uint64_t w_ci_off = w_c_off + static_cast<uint64_t>(ci) * kk;
            for (uint32_t ky = 0; ky < k; ++ky) {
                int32_t iy = static_cast<int32_t>(oy * layer->stride + ky) - static_cast<int32_t>(layer->pad);
                if (iy < 0 || iy >= static_cast<int32_t>(layer->in_h)) continue;
                uint64_t in_row = in_c_off + static_cast<uint64_t>(iy) * layer->in_w;
                uint64_t w_row = w_ci_off + static_cast<uint64_t>(ky) * k;
                for (uint32_t kx = 0; kx < k; ++kx) {
                    int32_t ix = static_cast<int32_t>(ox * layer->stride + kx) - static_cast<int32_t>(layer->pad);
                    if (ix < 0 || ix >= static_cast<int32_t>(layer->in_w)) continue;
                    acc += d_input[in_row + static_cast<uint64_t>(ix)] * layer->weights[w_row + kx];
                }
            }
        }

        uint32_t local_spikes = 0;
        uint64_t n_base = pix * pop;
        uint32_t p_off = c_out * pop;
        for (uint32_t p = 0; p < pop; ++p) {
            float j = layer->pop_bias[p_off + p] + layer->pop_gain[p_off + p] * acc;
            if (nef_lif_step_scalar(
                    dt, j, layer->tau_rc, layer->tau_ref, layer->min_voltage,
                    layer->voltage[n_base + p], layer->refractory_time[n_base + p])) {
                local_spikes += 1u;
            }
        }
        total_spikes += local_spikes;
        float lp_val = lp_a * layer->lowpass_out[pix] + lp_b * (static_cast<float>(local_spikes) * rate_scale);
        layer->lowpass_out[pix] = lp_val;
        d_output[pix] = lp_val;
    }
    *layer->spike_counter += total_spikes;
    return NEF_OK;
#else
    if (layer->kernel_size == 3u && layer->stride <= 2u) {
        uint32_t gx = (layer->out_w + 15u) / 16u;
        uint32_t gy = (layer->out_h + 15u) / 16u;
        uint32_t gz = (layer->out_c_base + 3u) / 4u;
        hipLaunchKernelGGL(
            kernel_spiking_conv2d_3x3_tiled,
            dim3(gx, gy, gz),
            dim3(16, 16, 1),
            0,
            0,
            *layer,
            d_input,
            d_output,
            dt,
            lp_a,
            lp_b,
            rate_scale
        );
    } else {
        uint64_t total_pixels = static_cast<uint64_t>(layer->out_c_base) * layer->out_h * layer->out_w;
        uint32_t threads = 256;
        uint32_t blocks = static_cast<uint32_t>((total_pixels + threads - 1) / threads);
        hipLaunchKernelGGL(
            kernel_spiking_conv2d_step,
            dim3(blocks),
            dim3(threads),
            0,
            0,
            *layer,
            d_input,
            d_output,
            dt,
            lp_a,
            lp_b,
            rate_scale
        );
    }
    HIP_CHECK(hipGetLastError());
    return NEF_OK;
#endif
}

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
) {
    if (n_actions == 0) return NEF_OK;
#ifdef NEF_HIP_CPU_SIM
    float stn_sum = 0.0f;
    for (uint32_t k = 0; k < n_actions; ++k) stn_sum += stn_ampa[k];
    for (uint32_t i = 0; i < n_actions; ++i) {
        float ui = util[i];
        if (ui < 0.0f) ui = 0.0f;
        if (ui > 1.5f) ui = 1.5f;
        str_d1_in[i] = 1.2f * ui;
        str_d2_in[i] = 0.8f * ui;
        stn_in[i] = ui - gpe_gaba[i];
        gpi_in[i] = -str_d1_gaba[i] + 0.9f * stn_sum - 0.3f * gpe_gaba[i];
        gpe_in[i] = -str_d2_gaba[i] + 0.9f * stn_sum;
    }
    return NEF_OK;
#else
    hipLaunchKernelGGL(
        kernel_bg_prepare_nuclei_inputs,
        dim3(1),
        dim3(n_actions < 32 ? 32 : n_actions),
        0,
        0,
        util, str_d1_gaba, str_d2_gaba, stn_ampa, gpe_gaba,
        str_d1_in, str_d2_in, stn_in, gpi_in, gpe_in, n_actions
    );
    HIP_CHECK(hipGetLastError());
    return NEF_OK;
#endif
}

NEF_API int32_t nef_hip_bg_prepare_thalamus_input(
    const float* gpi_dec,
    const float* thal_filt,
    float* thal_in,
    uint32_t n_actions
) {
    if (n_actions == 0) return NEF_OK;
#ifdef NEF_HIP_CPU_SIM
    float thal_sum = 0.0f;
    for (uint32_t k = 0; k < n_actions; ++k) thal_sum += thal_filt[k];
    for (uint32_t i = 0; i < n_actions; ++i) {
        float v = 1.0f - 3.0f * gpi_dec[i] - (thal_sum - thal_filt[i]);
        if (v < -2.0f) v = -2.0f;
        if (v > 1.5f) v = 1.5f;
        thal_in[i] = v;
    }
    return NEF_OK;
#else
    hipLaunchKernelGGL(
        kernel_bg_prepare_thalamus_input,
        dim3(1),
        dim3(n_actions < 32 ? 32 : n_actions),
        0,
        0,
        gpi_dec, thal_filt, thal_in, n_actions
    );
    HIP_CHECK(hipGetLastError());
    return NEF_OK;
#endif
}

} // extern "C"
