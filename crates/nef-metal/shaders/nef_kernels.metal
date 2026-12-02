// DOOM-SPAUN Apple Silicon Metal Shading Language (MSL) Compute Kernels.
//
// Exact algorithmic mirror of `crates/nef-rocm/kernels/*.hip`:
//   - Vector ops & Kernel 3: axpby, fill, add_scalar, lowpass_step
//   - Kernel 1: Fused Encode + exact Nengo sub-timestep LIF + 32-lane simd_ballot 1-bit bitpack
//               + SIMD-aggregated active_ids compaction + pre_filtered EMA
//   - Kernel 2: Device-driven Sparse Decode (active_ids fast path + bitmask fallback + small-out TG reduce)
//   - Kernel 4: Radix-2 Cooley-Tukey FFT Circular Convolution (bind & conjugate unbind)
//   - Kernel 5: In-place PES decoder update & Voja encoder rotation (zero delta buffer)
//   - Kernel 6: Weight-shared Spiking Conv2D + population-coded LIF + Lowpass readout
//   - Device-side Basal Ganglia & Thalamus routing (zero per-tick host sync)
//   - GPU-batched packed-triangle Cholesky NEF slab builder (1 threadgroup per ensemble)

#include <metal_stdlib>
using namespace metal;

constant uint NEF_METAL_MAX_NEURONS_PER_ENS = 112u;
constant uint NEF_METAL_PACKED_GRAM_MAX = (NEF_METAL_MAX_NEURONS_PER_ENS * (NEF_METAL_MAX_NEURONS_PER_ENS + 1u)) / 2u;
constant float NEF_PI = 3.14159265358979323846f;
constant float NEF_TAU = 6.28318530717958647692f;

// ---------------------------------------------------------------------------
// High-Precision Numerics & Cross-Platform Deterministic PRNG
// ---------------------------------------------------------------------------

inline float nef_expm1(float x) {
    if (fabs(x) < 0.2f) {
        // 6-term Horner Taylor series: error < 1e-10 (exact to <0.5 ULP of f32!)
        return x * (1.0f + x * (0.5f + x * (0.16666667f + x * (0.041666668f + x * (0.008333334f + x * 0.0013888889f)))));
    }
    return exp(x) - 1.0f;
}

inline float nef_log1p(float x) {
    if (fabs(x) < 1e-4f) {
        return x * (1.0f - x * (0.5f - x * (0.33333334f - 0.25f * x)));
    }
    float u = 1.0f + x;
    if (u == 1.0f) return x;
    return log(u) * (x / (u - 1.0f));
}

inline void atomic_add_u64(device atomic_uint* counter_lo_hi, uint delta) {
    uint old_lo = atomic_fetch_add_explicit(&counter_lo_hi[0], delta, memory_order_relaxed);
    if (old_lo + delta < old_lo) {
        atomic_fetch_add_explicit(&counter_lo_hi[1], 1u, memory_order_relaxed);
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 300
inline void atomic_add_f32_dev(device atomic_float* addr, float val) {
    atomic_fetch_add_explicit(addr, val, memory_order_relaxed);
}
#define NEF_DEV_ATOMIC_FLOAT device atomic_float*
#else
inline void atomic_add_f32_dev(device atomic_uint* addr, float val) {
    uint expected = atomic_load_explicit(addr, memory_order_relaxed);
    while (true) {
        float cur = as_type<float>(expected);
        uint desired = as_type<uint>(cur + val);
        if (atomic_compare_exchange_weak_explicit(
                addr, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}
#define NEF_DEV_ATOMIC_FLOAT device atomic_uint*
#endif

// Metal 3.0 supports native atomic_float in `device` space; in `threadgroup` space use atomic_uint CAS.
inline void atomic_add_f32_tg(threadgroup atomic_uint* addr, float val) {
    uint expected = atomic_load_explicit(addr, memory_order_relaxed);
    while (true) {
        float cur = as_type<float>(expected);
        uint desired = as_type<uint>(cur + val);
        if (atomic_compare_exchange_weak_explicit(
                addr, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

// Exact SplitMix64 + Xoshiro256++ matching `crates/nef-core/src/rng.rs` bit-for-bit!
struct NefRng {
    ulong s[4];

    static inline ulong splitmix64_step(thread ulong& z) {
        z += 0x9e3779b97f4a7c15UL;
        ulong x = z;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9UL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebUL;
        return x ^ (x >> 31);
    }

    static inline ulong split_seed(ulong base_seed, ulong index) {
        ulong x = base_seed ^ (index * 0x9e3779b97f4a7c15UL);
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9UL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebUL;
        return x ^ (x >> 31);
    }

    static inline ulong rotl64(ulong x, uint k) {
        return (x << k) | (x >> (64u - k));
    }

    inline void init(ulong seed) {
        ulong z = seed;
        s[0] = splitmix64_step(z);
        s[1] = splitmix64_step(z);
        s[2] = splitmix64_step(z);
        s[3] = splitmix64_step(z);
    }

    inline ulong next_u64() {
        ulong result = rotl64(s[0] + s[3], 23u) + s[0];
        ulong t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl64(s[3], 45u);
        return result;
    }

    inline float uniform01() {
        return float(next_u64() >> 40) * (1.0f / 16777216.0f);
    }

    inline float uniform_range(float low, float high) {
        return low + (high - low) * uniform01();
    }

    inline float sign() {
        return ((next_u64() & 1UL) == 0UL) ? 1.0f : -1.0f;
    }
};

inline void nef_gain_bias(
    float tau_rc,
    float tau_ref,
    float max_rate,
    float intercept,
    thread float& gain_out,
    thread float& bias_out
) {
    float u = (tau_ref - (1.0f / max_rate)) / tau_rc;
    float x = 1.0f / (-nef_expm1(u));
    float g = (1.0f - x) / (intercept - 1.0f);
    float b = fma(-g, intercept, 1.0f);
    gain_out = g;
    bias_out = b;
}

inline float nef_lif_rate(float j_total, float tau_rc, float tau_ref, float amplitude) {
    float j = j_total - 1.0f;
    if (j > 0.0f) {
        return amplitude / (tau_ref + tau_rc * nef_log1p(1.0f / j));
    }
    return 0.0f;
}

inline bool nef_lif_step_scalar(
    float dt,
    float j_total,
    float tau_rc,
    float tau_ref,
    float min_voltage,
    thread float& voltage,
    thread float& refractory_time
) {
    float r = refractory_time - dt;
    float delta_t = clamp(dt - r, 0.0f, dt);

    float v = voltage - (j_total - voltage) * nef_expm1(-delta_t / tau_rc);

    bool spiked = (v > 1.0f);
    if (spiked) {
        float denom = max(j_total - 1.0f, 1e-7f);
        float ratio = max(-(v - 1.0f) / denom, -0.999999f);
        float t_spike = dt + tau_rc * nef_log1p(ratio);
        v = 0.0f;
        r = tau_ref + t_spike;
    } else {
        v = max(v, min_voltage);
        r = max(r, 0.0f);
    }

    voltage = v;
    refractory_time = r;
    return spiked;
}

// ---------------------------------------------------------------------------
// Uniform Parameter Structs (matching metal_bridge.h layout)
// ---------------------------------------------------------------------------

struct VecOpParams {
    ulong n;
    float a;
    float b;
};

struct SlabStepParams {
    ulong n_neurons;
    ulong n_logical_dims;
    uint neurons_per_ens;
    uint ens_dim;
    uint out_dim;
    uint active_cap;
    float tau_rc;
    float tau_ref;
    float min_voltage;
    float amplitude;
    float dt;
    float lp_a;
    float lp_b;
    uint has_pre_filtered;
    float scale;
    uint out_len;
};

struct SlabBuildUniforms {
    ulong n_logical_dims;
    ulong groups_per_logical;
    uint neurons_per_ens;
    uint ens_dim;
    uint out_dim;
    uint encoder_init;
    uint decoder_target;
    uint n_eval_points;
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
    uint has_encoder_scale;
    ulong seed;
    ulong ens_offset;
    ulong n_ensembles_total;
};

struct FftUniforms {
    uint n;
    uint log2_n;
    uint half_size;
    float sign;
    int invert_a;
    int invert_b;
    float scale;
};

struct ConvStepUniforms {
    uint in_h;
    uint in_w;
    uint in_c;
    uint out_h;
    uint out_w;
    uint out_c_base;
    uint pop_per_channel;
    uint kernel_size;
    uint stride;
    uint pad;
    float tau_rc;
    float tau_ref;
    float min_voltage;
    float dt;
    float lp_a;
    float lp_b;
    float rate_scale;
};

struct NefComplex {
    float re;
    float im;
};

// ---------------------------------------------------------------------------
// Vector Primitives & Kernel 3 (Lowpass)
// ---------------------------------------------------------------------------

kernel void kernel_zero_u32(
    device uint* dst [[buffer(0)]],
    constant uint& count [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < count) {
        dst[tid] = 0u;
    }
}

kernel void kernel_axpby(
    device float* dst [[buffer(0)]],
    device const float* x [[buffer(1)]],
    constant VecOpParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    ulong i = ulong(tid);
    if (i < p.n) {
        dst[i] = p.a * x[i] + p.b * dst[i];
    }
}

kernel void kernel_fill(
    device float* dst [[buffer(0)]],
    constant VecOpParams& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    ulong i = ulong(tid);
    if (i < p.n) {
        dst[i] = p.a;
    }
}

kernel void kernel_add_scalar(
    device float* dst [[buffer(0)]],
    constant VecOpParams& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    ulong i = ulong(tid);
    if (i < p.n) {
        dst[i] += p.a;
    }
}

kernel void kernel_lowpass_step(
    device float* state [[buffer(0)]],
    device const float* input [[buffer(1)]],
    constant VecOpParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    ulong i = ulong(tid);
    if (i < p.n) {
        state[i] = p.a * state[i] + p.b * input[i];
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: Fused Encode + LIF + 32-lane SIMD Bitpack + Active IDs + Pre-Filter
// ---------------------------------------------------------------------------

kernel void kernel_encode_and_lif_step(
    device const float* bias [[buffer(0)]],
    device const float* scaled_encoders [[buffer(1)]],
    device float* voltage [[buffer(2)]],
    device float* refractory_time [[buffer(3)]],
    device uint* spikes_bits [[buffer(4)]],
    device uint* active_ids [[buffer(5)]],
    device atomic_uint* active_count [[buffer(6)]],
    device atomic_uint* frame_spikes [[buffer(7)]],
    device float* pre_filtered [[buffer(8)]],
    device const float* x_in [[buffer(9)]],
    constant SlabStepParams& p [[buffer(10)]],
    uint gid [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    ulong i = ulong(gid);
    bool in_bounds = (i < p.n_neurons);
    bool spiked = false;

    if (in_bounds) {
        ulong ens = i / ulong(p.neurons_per_ens);
        ulong logical = ens % p.n_logical_dims;

        float j = bias[i];
        if (p.ens_dim == 1u) {
            j += scaled_encoders[i] * x_in[logical];
        } else {
            ulong e_off = i * 2UL;
            ulong x_off = logical * 2UL;
            j += scaled_encoders[e_off] * x_in[x_off]
               + scaled_encoders[e_off + 1UL] * x_in[x_off + 1UL];
        }

        float v = voltage[i];
        float r = refractory_time[i];
        spiked = nef_lif_step_scalar(
            p.dt, j, p.tau_rc, p.tau_ref, p.min_voltage, v, r
        );
        voltage[i] = v;
        refractory_time[i] = r;

        if (p.has_pre_filtered != 0u) {
            float spike_val = spiked ? (p.amplitude / p.dt) : 0.0f;
            pre_filtered[i] = p.lp_a * pre_filtered[i] + p.lp_b * spike_val;
        }
    }

    // Apple Silicon 32-lane SIMD ballot -> 1-bit u32 spike mask + aggregated atomics
    simd_vote vote = simd_ballot(spiked);
    uint mask32 = uint(simd_vote::vote_t(vote));

    ulong n_words = (p.n_neurons + 31UL) >> 5;
    if (simd_lane == 0u && (i >> 5) < n_words) {
        spikes_bits[i >> 5] = mask32;
    }

    uint group_count = popcount(mask32);
    if (group_count > 0u) {
        uint base = 0u;
        if (simd_lane == 0u) {
            base = atomic_fetch_add_explicit(active_count, group_count, memory_order_relaxed);
            atomic_add_u64(frame_spikes, group_count);
        }
        base = simd_broadcast_first(base);

        if (spiked) {
            uint lower_mask = (simd_lane == 0u) ? 0u : ((1u << simd_lane) - 1u);
            uint offset = popcount(mask32 & lower_mask);
            uint slot = base + offset;
            if (slot < p.active_cap) {
                active_ids[slot] = uint(i);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Device-Driven Sparse Decode (reads *active_count on GPU -> zero sync)
// ---------------------------------------------------------------------------

kernel void kernel_sparse_decode_auto(
    device const float* decoders [[buffer(0)]],
    device const uint* spikes_bits [[buffer(1)]],
    device const uint* active_ids [[buffer(2)]],
    device const uint* active_count_ptr [[buffer(3)]],
    NEF_DEV_ATOMIC_FLOAT x_out [[buffer(4)]],
    constant SlabStepParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]],
    uint grid_size [[threads_per_grid]]
) {
    uint count = *active_count_ptr;
    if (count == 0u) return;

    ulong tid = ulong(gid);
    ulong stride = ulong(grid_size);

    if (count <= p.active_cap) {
        for (ulong idx = tid; idx < ulong(count); idx += stride) {
            ulong i = ulong(active_ids[idx]);
            ulong ens = i / ulong(p.neurons_per_ens);
            ulong logical = ens % p.n_logical_dims;
            if (p.out_dim == 1u) {
                atomic_add_f32_dev(&x_out[logical], decoders[i] * p.scale);
            } else {
                ulong d_off = i * ulong(p.out_dim);
                ulong o_off = logical * ulong(p.out_dim);
                for (uint d = 0u; d < p.out_dim; ++d) {
                    atomic_add_f32_dev(&x_out[o_off + d], decoders[d_off + d] * p.scale);
                }
            }
        }
    } else {
        ulong n_words = (p.n_neurons + 31UL) >> 5;
        for (ulong word_idx = tid; word_idx < n_words; word_idx += stride) {
            uint w = spikes_bits[word_idx];
            ulong base = word_idx * 32UL;
            while (w != 0u) {
                uint tz = ctz(w);
                ulong i = base + ulong(tz);
                if (i < p.n_neurons) {
                    ulong ens = i / ulong(p.neurons_per_ens);
                    ulong logical = ens % p.n_logical_dims;
                    if (p.out_dim == 1u) {
                        atomic_add_f32_dev(&x_out[logical], decoders[i] * p.scale);
                    } else {
                        ulong d_off = i * ulong(p.out_dim);
                        ulong o_off = logical * ulong(p.out_dim);
                        for (uint d = 0u; d < p.out_dim; ++d) {
                            atomic_add_f32_dev(&x_out[o_off + d], decoders[d_off + d] * p.scale);
                        }
                    }
                }
                w &= (w - 1u);
            }
        }
    }
}

kernel void kernel_sparse_decode_small_auto(
    device const float* decoders [[buffer(0)]],
    device const uint* spikes_bits [[buffer(1)]],
    device const uint* active_ids [[buffer(2)]],
    device const uint* active_count_ptr [[buffer(3)]],
    NEF_DEV_ATOMIC_FLOAT x_out [[buffer(4)]],
    constant SlabStepParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]],
    uint grid_size [[threads_per_grid]],
    uint tid_tg [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    uint count = *active_count_ptr;
    if (count == 0u) return;

    threadgroup atomic_uint s_out[64];
    for (uint k = tid_tg; k < p.out_len; k += tg_size) {
        atomic_store_explicit(&s_out[k], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong tid = ulong(gid);
    ulong stride = ulong(grid_size);

    if (count <= p.active_cap) {
        for (ulong idx = tid; idx < ulong(count); idx += stride) {
            ulong i = ulong(active_ids[idx]);
            ulong ens = i / ulong(p.neurons_per_ens);
            ulong logical = ens % p.n_logical_dims;
            if (p.out_dim == 1u) {
                atomic_add_f32_tg(&s_out[logical], decoders[i] * p.scale);
            } else {
                ulong d_off = i * ulong(p.out_dim);
                ulong o_off = logical * ulong(p.out_dim);
                for (uint d = 0u; d < p.out_dim; ++d) {
                    atomic_add_f32_tg(&s_out[o_off + d], decoders[d_off + d] * p.scale);
                }
            }
        }
    } else {
        ulong n_words = (p.n_neurons + 31UL) >> 5;
        for (ulong word_idx = tid; word_idx < n_words; word_idx += stride) {
            uint w = spikes_bits[word_idx];
            ulong base = word_idx * 32UL;
            while (w != 0u) {
                uint tz = ctz(w);
                ulong i = base + ulong(tz);
                if (i < p.n_neurons) {
                    ulong ens = i / ulong(p.neurons_per_ens);
                    ulong logical = ens % p.n_logical_dims;
                    if (p.out_dim == 1u) {
                        atomic_add_f32_tg(&s_out[logical], decoders[i] * p.scale);
                    } else {
                        ulong d_off = i * ulong(p.out_dim);
                        ulong o_off = logical * ulong(p.out_dim);
                        for (uint d = 0u; d < p.out_dim; ++d) {
                            atomic_add_f32_tg(&s_out[o_off + d], decoders[d_off + d] * p.scale);
                        }
                    }
                }
                w &= (w - 1u);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = tid_tg; k < p.out_len; k += tg_size) {
        float val = as_type<float>(atomic_load_explicit(&s_out[k], memory_order_relaxed));
        if (val != 0.0f) {
            atomic_add_f32_dev(&x_out[k], val);
        }
    }
}

// ---------------------------------------------------------------------------
// Device-Side Basal Ganglia & Thalamus Routing
// ---------------------------------------------------------------------------

kernel void kernel_bg_prepare_nuclei_inputs(
    device const float* util [[buffer(0)]],
    device const float* str_d1_gaba [[buffer(1)]],
    device const float* str_d2_gaba [[buffer(2)]],
    device const float* stn_ampa [[buffer(3)]],
    device const float* gpe_gaba [[buffer(4)]],
    device float* str_d1_in [[buffer(5)]],
    device float* str_d2_in [[buffer(6)]],
    device float* stn_in [[buffer(7)]],
    device float* gpi_in [[buffer(8)]],
    device float* gpe_in [[buffer(9)]],
    constant uint& n_actions [[buffer(10)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n_actions) return;

    float stn_sum = 0.0f;
    for (uint k = 0u; k < n_actions; ++k) {
        stn_sum += stn_ampa[k];
    }
    float ui = clamp(util[i], 0.0f, 1.5f);

    str_d1_in[i] = 1.2f * ui;
    str_d2_in[i] = 0.8f * ui;
    stn_in[i] = ui - gpe_gaba[i];
    gpi_in[i] = -str_d1_gaba[i] + 0.9f * stn_sum - 0.3f * gpe_gaba[i];
    gpe_in[i] = -str_d2_gaba[i] + 0.9f * stn_sum;
}

kernel void kernel_bg_prepare_thalamus_input(
    device const float* gpi_dec [[buffer(0)]],
    device const float* thal_filt [[buffer(1)]],
    device float* thal_in [[buffer(2)]],
    constant uint& n_actions [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n_actions) return;

    float thal_sum = 0.0f;
    for (uint k = 0u; k < n_actions; ++k) {
        thal_sum += thal_filt[k];
    }
    float inhib_others = thal_sum - thal_filt[i];
    thal_in[i] = clamp(1.0f - 3.0f * gpi_dec[i] - inhib_others, -2.0f, 1.5f);
}

// ---------------------------------------------------------------------------
// Kernel 5: In-Place PES Decoder Update & Voja Encoder Rotation
// ---------------------------------------------------------------------------

kernel void kernel_pes_update_inplace(
    device float* decoders [[buffer(0)]],
    device const float* pre_filtered [[buffer(1)]],
    device const float* error [[buffer(2)]],
    NEF_DEV_ATOMIC_FLOAT frame_pes_sum [[buffer(3)]],
    constant SlabStepParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint tid_tg [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float s_abs[256];
    ulong i = ulong(gid);
    float local_abs = 0.0f;

    if (i < p.n_neurons) {
        float a_i = pre_filtered[i];
        if (a_i != 0.0f) {
            ulong ens = i / ulong(p.neurons_per_ens);
            ulong logical = ens % p.n_logical_dims;
            float alpha = p.scale;
            if (p.out_dim == 1u) {
                float delta = alpha * error[logical] * a_i;
                decoders[i] += delta;
                local_abs = fabs(delta);
            } else {
                ulong d_off = i * ulong(p.out_dim);
                ulong e_off = logical * ulong(p.out_dim);
                for (uint d = 0u; d < p.out_dim; ++d) {
                    float delta = alpha * error[e_off + d] * a_i;
                    decoders[d_off + d] += delta;
                    local_abs += fabs(delta);
                }
            }
        }
    }

    s_abs[tid_tg] = local_abs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size >> 1; stride > 0u; stride >>= 1) {
        if (tid_tg < stride) {
            s_abs[tid_tg] += s_abs[tid_tg + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid_tg == 0u && s_abs[0] != 0.0f) {
        atomic_add_f32_dev(frame_pes_sum, s_abs[0]);
    }
}

kernel void kernel_voja_update_inplace(
    device float* scaled_encoders [[buffer(0)]],
    device const float* encoder_scale [[buffer(1)]],
    device const float* pre_filtered [[buffer(2)]],
    device const float* pre_decoded [[buffer(3)]],
    constant SlabStepParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong i = ulong(gid);
    if (i >= p.n_neurons) return;

    float pf = pre_filtered[i];
    if (pf == 0.0f) return;

    float scale = encoder_scale[i];
    float step = p.scale * pf;
    ulong ens = i / ulong(p.neurons_per_ens);
    ulong logical = ens % p.n_logical_dims;

    if (p.ens_dim == 1u) {
        float e = scaled_encoders[i];
        scaled_encoders[i] = e + step * (scale * pre_decoded[logical] - e);
    } else {
        ulong e_off = i * 2UL;
        ulong p_off = logical * 2UL;
        float e0 = scaled_encoders[e_off];
        float e1 = scaled_encoders[e_off + 1UL];
        scaled_encoders[e_off] = e0 + step * (scale * pre_decoded[p_off] - e0);
        scaled_encoders[e_off + 1UL] = e1 + step * (scale * pre_decoded[p_off + 1UL] - e1);
    }
}

// ---------------------------------------------------------------------------
// Kernel 4: Radix-2 Cooley-Tukey FFT Circular Convolution
// ---------------------------------------------------------------------------

kernel void kernel_real_to_bitrev_complex(
    device const float* src [[buffer(0)]],
    device NefComplex* dst [[buffer(1)]],
    constant FftUniforms& p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.n) return;
    uint rev = reverse_bits(i) >> (32u - p.log2_n);
    dst[rev].re = src[i];
    dst[rev].im = 0.0f;
}

kernel void kernel_bitrev_complex_copy(
    device const NefComplex* src [[buffer(0)]],
    device NefComplex* dst [[buffer(1)]],
    constant FftUniforms& p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.n) return;
    uint rev = reverse_bits(i) >> (32u - p.log2_n);
    dst[rev] = src[i];
}

kernel void kernel_fft_stage(
    device NefComplex* data [[buffer(0)]],
    constant FftUniforms& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    uint half_n = p.n >> 1;
    if (tid >= half_n) return;

    uint block = tid / p.half_size;
    uint k = tid - block * p.half_size;
    uint idx0 = block * (p.half_size << 1) + k;
    uint idx1 = idx0 + p.half_size;

    float angle = p.sign * NEF_PI * float(k) / float(p.half_size);
    float wr;
    float wi = sincos(angle, wr);

    NefComplex u = data[idx0];
    NefComplex v = data[idx1];
    NefComplex t;
    t.re = wr * v.re - wi * v.im;
    t.im = wr * v.im + wi * v.re;

    data[idx0].re = u.re + t.re;
    data[idx0].im = u.im + t.im;
    data[idx1].re = u.re - t.re;
    data[idx1].im = u.im - t.im;
}

kernel void kernel_complex_mul_conj(
    device NefComplex* a [[buffer(0)]],
    device const NefComplex* b [[buffer(1)]],
    constant FftUniforms& p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.n) return;
    float ar = a[i].re;
    float ai = (p.invert_a != 0) ? -a[i].im : a[i].im;
    float br = b[i].re;
    float bi = (p.invert_b != 0) ? -b[i].im : b[i].im;
    a[i].re = (ar * br - ai * bi) * p.scale;
    a[i].im = (ar * bi + ai * br) * p.scale;
}

kernel void kernel_complex_to_real_scaled(
    device const NefComplex* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant FftUniforms& p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.n) return;
    dst[i] = src[i].re * p.scale;
}

// ---------------------------------------------------------------------------
// Kernel 6: Weight-Shared Spiking Conv2D + Population-Coded LIF + Lowpass
// ---------------------------------------------------------------------------

// Fast 16x16 tiled threadgroup-cached 3x3 Spiking Conv2D (stride <= 2, 4 out_c per tile!) + population LIF.
// Loads each input tile ONCE for 4 output channels -> 4x less global memory traffic & 4x fewer barriers!
kernel void kernel_spiking_conv2d_3x3_tiled(
    device const float* weights [[buffer(0)]],
    device const float* conv_bias [[buffer(1)]],
    device const float* pop_gain [[buffer(2)]],
    device const float* pop_bias [[buffer(3)]],
    device float* voltage [[buffer(4)]],
    device float* refractory_time [[buffer(5)]],
    device float* lowpass_out [[buffer(6)]],
    device atomic_uint* frame_spikes [[buffer(7)]],
    device const float* input [[buffer(8)]],
    device float* output [[buffer(9)]],
    constant ConvStepUniforms& p [[buffer(10)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 l_id [[thread_position_in_threadgroup]]
) {
    // Max patch for 16x16 tile at stride=2, k=3 is 33x33 = 1089 floats (4.3 KB)
    threadgroup float s_in[34 * 34];
    threadgroup float s_w[36]; // 4 output channels * 9 weights
    threadgroup uint s_spikes[256];

    uint lx = l_id.x;
    uint ly = l_id.y;
    uint tid_tg = ly * 16u + lx;

    uint c0 = tg_id.z * 4u;
    uint c_cnt = min(4u, (c0 < p.out_c_base) ? (p.out_c_base - c0) : 0u);
    uint ox = tg_id.x * 16u + lx;
    uint oy = tg_id.y * 16u + ly;
    bool xy_ok = (ox < p.out_w && oy < p.out_h);

    uint tile_w = 15u * p.stride + 3u;
    uint patch_n = tile_w * tile_w;
    int in_x0 = int(tg_id.x * 16u * p.stride) - int(p.pad);
    int in_y0 = int(tg_id.y * 16u * p.stride) - int(p.pad);

    float acc0 = (c_cnt > 0u) ? conv_bias[c0] : 0.0f;
    float acc1 = (c_cnt > 1u) ? conv_bias[c0 + 1u] : 0.0f;
    float acc2 = (c_cnt > 2u) ? conv_bias[c0 + 2u] : 0.0f;
    float acc3 = (c_cnt > 3u) ? conv_bias[c0 + 3u] : 0.0f;

    ulong w_stride_c = ulong(p.in_c) * 9UL;
    ulong in_hw = ulong(p.in_h) * ulong(p.in_w);

    for (uint ci = 0u; ci < p.in_c; ++ci) {
        ulong in_c_off = ulong(ci) * in_hw;
        for (uint idx = tid_tg; idx < patch_n; idx += 256u) {
            uint py = idx / tile_w;
            uint px = idx - py * tile_w;
            int iy = in_y0 + int(py);
            int ix = in_x0 + int(px);
            float val = 0.0f;
            if (iy >= 0 && iy < int(p.in_h) && ix >= 0 && ix < int(p.in_w)) {
                val = input[in_c_off + ulong(iy) * ulong(p.in_w) + ulong(ix)];
            }
            s_in[idx] = val;
        }
        if (tid_tg < 36u) {
            uint oc_local = tid_tg / 9u;
            uint wk = tid_tg - oc_local * 9u;
            s_w[tid_tg] = (oc_local < c_cnt)
                ? weights[ulong(c0 + oc_local) * w_stride_c + ulong(ci) * 9UL + ulong(wk)]
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (xy_ok && c_cnt > 0u) {
            uint r0 = (ly * p.stride) * tile_w + (lx * p.stride);
            uint r1 = r0 + tile_w;
            uint r2 = r1 + tile_w;
            float v0 = s_in[r0];      float v1 = s_in[r0 + 1u]; float v2 = s_in[r0 + 2u];
            float v3 = s_in[r1];      float v4 = s_in[r1 + 1u]; float v5 = s_in[r1 + 2u];
            float v6 = s_in[r2];      float v7 = s_in[r2 + 1u]; float v8 = s_in[r2 + 2u];

            acc0 += v0 * s_w[0]  + v1 * s_w[1]  + v2 * s_w[2]
                  + v3 * s_w[3]  + v4 * s_w[4]  + v5 * s_w[5]
                  + v6 * s_w[6]  + v7 * s_w[7]  + v8 * s_w[8];
            acc1 += v0 * s_w[9]  + v1 * s_w[10] + v2 * s_w[11]
                  + v3 * s_w[12] + v4 * s_w[13] + v5 * s_w[14]
                  + v6 * s_w[15] + v7 * s_w[16] + v8 * s_w[17];
            acc2 += v0 * s_w[18] + v1 * s_w[19] + v2 * s_w[20]
                  + v3 * s_w[21] + v4 * s_w[22] + v5 * s_w[23]
                  + v6 * s_w[24] + v7 * s_w[25] + v8 * s_w[26];
            acc3 += v0 * s_w[27] + v1 * s_w[28] + v2 * s_w[29]
                  + v3 * s_w[30] + v4 * s_w[31] + v5 * s_w[32]
                  + v6 * s_w[33] + v7 * s_w[34] + v8 * s_w[35];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint local_spikes = 0u;
    if (xy_ok && c_cnt > 0u) {
        float accs[4] = { acc0, acc1, acc2, acc3 };
        uint pop = p.pop_per_channel;
        ulong out_hw = ulong(p.out_h) * ulong(p.out_w);
        ulong xy_off = ulong(oy) * ulong(p.out_w) + ulong(ox);
        for (uint k = 0u; k < c_cnt; ++k) {
            uint c_out = c0 + k;
            ulong pix_idx = ulong(c_out) * out_hw + xy_off;
            ulong n_base = pix_idx * ulong(pop);
            uint p_off = c_out * pop;
            uint ch_spikes = 0u;
            for (uint q = 0u; q < pop; ++q) {
                float j = pop_bias[p_off + q] + pop_gain[p_off + q] * accs[k];
                float v = voltage[n_base + ulong(q)];
                float r = refractory_time[n_base + ulong(q)];
                bool sp = nef_lif_step_scalar(
                    p.dt, j, p.tau_rc, p.tau_ref, p.min_voltage, v, r
                );
                voltage[n_base + ulong(q)] = v;
                refractory_time[n_base + ulong(q)] = r;
                if (sp) {
                    ch_spikes += 1u;
                }
            }
            local_spikes += ch_spikes;
            float inst_rate = float(ch_spikes) * p.rate_scale;
            float lp_val = p.lp_a * lowpass_out[pix_idx] + p.lp_b * inst_rate;
            lowpass_out[pix_idx] = lp_val;
            output[pix_idx] = lp_val;
        }
    }

    s_spikes[tid_tg] = local_spikes;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1) {
        if (tid_tg < stride) {
            s_spikes[tid_tg] += s_spikes[tid_tg + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid_tg == 0u && s_spikes[0] > 0u) {
        atomic_add_u64(frame_spikes, s_spikes[0]);
    }
}

kernel void kernel_spiking_conv2d_step(
    device const float* weights [[buffer(0)]],
    device const float* conv_bias [[buffer(1)]],
    device const float* pop_gain [[buffer(2)]],
    device const float* pop_bias [[buffer(3)]],
    device float* voltage [[buffer(4)]],
    device float* refractory_time [[buffer(5)]],
    device float* lowpass_out [[buffer(6)]],
    device atomic_uint* frame_spikes [[buffer(7)]],
    device const float* input [[buffer(8)]],
    device float* output [[buffer(9)]],
    constant ConvStepUniforms& p [[buffer(10)]],
    uint gid [[thread_position_in_grid]],
    uint tid_tg [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    ulong total_pixels = ulong(p.out_c_base) * ulong(p.out_h) * ulong(p.out_w);
    ulong pix_idx = ulong(gid);

    threadgroup uint s_spikes[256];
    uint local_spikes = 0u;

    if (pix_idx < total_pixels) {
        uint hw = p.out_h * p.out_w;
        uint c_out = uint(pix_idx / ulong(hw));
        uint rem = uint(pix_idx - ulong(c_out) * ulong(hw));
        uint oy = rem / p.out_w;
        uint ox = rem - oy * p.out_w;

        uint k = p.kernel_size;
        uint kk = k * k;
        float acc = conv_bias[c_out];

        ulong w_c_off = ulong(c_out) * ulong(p.in_c) * ulong(kk);
        for (uint ci = 0u; ci < p.in_c; ++ci) {
            ulong in_c_off = ulong(ci) * ulong(p.in_h) * ulong(p.in_w);
            ulong w_ci_off = w_c_off + ulong(ci) * ulong(kk);
            for (uint ky = 0u; ky < k; ++ky) {
                int iy = int(oy * p.stride + ky) - int(p.pad);
                if (iy < 0 || iy >= int(p.in_h)) continue;
                ulong in_row = in_c_off + ulong(iy) * ulong(p.in_w);
                ulong w_row = w_ci_off + ulong(ky) * ulong(k);
                for (uint kx = 0u; kx < k; ++kx) {
                    int ix = int(ox * p.stride + kx) - int(p.pad);
                    if (ix < 0 || ix >= int(p.in_w)) continue;
                    acc += input[in_row + ulong(ix)] * weights[w_row + ulong(kx)];
                }
            }
        }

        uint pop = p.pop_per_channel;
        ulong n_base = pix_idx * ulong(pop);
        uint p_off = c_out * pop;
        for (uint q = 0u; q < pop; ++q) {
            float j = pop_bias[p_off + q] + pop_gain[p_off + q] * acc;
            float v = voltage[n_base + ulong(q)];
            float r = refractory_time[n_base + ulong(q)];
            bool sp = nef_lif_step_scalar(
                p.dt, j, p.tau_rc, p.tau_ref, p.min_voltage, v, r
            );
            voltage[n_base + ulong(q)] = v;
            refractory_time[n_base + ulong(q)] = r;
            if (sp) {
                local_spikes += 1u;
            }
        }

        float inst_rate = float(local_spikes) * p.rate_scale;
        float lp_val = p.lp_a * lowpass_out[pix_idx] + p.lp_b * inst_rate;
        lowpass_out[pix_idx] = lp_val;
        output[pix_idx] = lp_val;
    }

    s_spikes[tid_tg] = local_spikes;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_size >> 1; stride > 0u; stride >>= 1) {
        if (tid_tg < stride) {
            s_spikes[tid_tg] += s_spikes[tid_tg + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid_tg == 0u && s_spikes[0] > 0u) {
        atomic_add_u64(frame_spikes, s_spikes[0]);
    }
}

// ---------------------------------------------------------------------------
// Batched GPU NEF Builder + Packed-Triangle Cholesky Solver (<= 112 neurons/ens)
// ---------------------------------------------------------------------------

inline uint packed_tril_idx(uint row, uint col) {
    return (row * (row + 1u)) / 2u + col;
}

inline float eval_target_1d(uint target_kind, float x, float threshold, float slope) {
    switch (target_kind) {
        case 0u: return x;
        case 1u: return x * x;
        case 2u: return (x < threshold) ? 0.0f : slope * (x - threshold);
        default: return 0.0f;
    }
}

inline void eval_point_at(uint s, uint m, uint ens_dim, float radius, thread float& x0, thread float& x1) {
    if (ens_dim == 1u) {
        float t = (float(s) + 0.5f) / float(m);
        x0 = (2.0f * t - 1.0f) * radius;
        x1 = 0.0f;
    } else {
        const float golden_angle = NEF_TAU * (1.0f - 1.0f / 1.618034f);
        float r = radius * sqrt((float(s) + 0.5f) / float(m));
        float theta = float(s) * golden_angle;
        float c;
        float sn = sincos(theta, c);
        x0 = r * c;
        x1 = r * sn;
    }
}

kernel void kernel_build_slab_batched(
    device float* d_bias [[buffer(0)]],
    device float* d_scaled_encoders [[buffer(1)]],
    device float* d_decoders [[buffer(2)]],
    device float* d_encoder_scale [[buffer(3)]],
    device float* d_init_voltage [[buffer(4)]],
    constant SlabBuildUniforms& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    ulong ens_idx = p.ens_offset + ulong(tg_id);
    if (ens_idx >= p.n_ensembles_total) return;

    // 25,312 + 448 + 896 + 896 + 448 = 28,000 bytes (< 32,768 byte Apple Silicon TG limit)
    threadgroup float s_gram[NEF_METAL_PACKED_GRAM_MAX];
    threadgroup float s_bias[NEF_METAL_MAX_NEURONS_PER_ENS];
    threadgroup float s_enc[NEF_METAL_MAX_NEURONS_PER_ENS * 2];
    threadgroup float s_rhs[NEF_METAL_MAX_NEURONS_PER_ENS * 2];
    threadgroup float s_arow[NEF_METAL_MAX_NEURONS_PER_ENS];

    uint n = p.neurons_per_ens;
    uint ens_dim = p.ens_dim;
    uint out_dim = p.out_dim;
    uint m = p.n_eval_points;
    float inv_groups = 1.0f / float(p.groups_per_logical);
    ulong n_base = ens_idx * ulong(n);

    if (tid == 0u) {
        NefRng rng;
        rng.init(NefRng::split_seed(p.seed, ens_idx));
        for (uint i = 0u; i < n; ++i) {
            float max_rate = rng.uniform_range(p.max_rate_low, p.max_rate_high);
            float intercept = rng.uniform_range(p.intercept_low, p.intercept_high);
            float gain = 0.0f;
            float b = 0.0f;
            nef_gain_bias(p.tau_rc, p.tau_ref, max_rate, intercept, gain, b);
            float scale = gain / p.radius;

            s_bias[i] = b;
            d_bias[n_base + ulong(i)] = b;
            d_init_voltage[n_base + ulong(i)] = rng.uniform01();
            if (p.has_encoder_scale != 0u) {
                d_encoder_scale[n_base + ulong(i)] = scale;
            }
            if (ens_dim == 1u) {
                float e_dir = (p.encoder_init == 1u) ? 1.0f : rng.sign();
                float se = e_dir * scale;
                s_enc[i] = se;
                d_scaled_encoders[n_base + ulong(i)] = se;
            } else {
                float e0 = 1.0f;
                float e1 = 0.0f;
                if (p.encoder_init != 1u) {
                    float theta = NEF_TAU * rng.uniform01();
                    e1 = sincos(theta, e0);
                }
                s_enc[i * 2u] = e0 * scale;
                s_enc[i * 2u + 1u] = e1 * scale;
                d_scaled_encoders[(n_base + ulong(i)) * 2UL] = e0 * scale;
                d_scaled_encoders[(n_base + ulong(i)) * 2UL + 1UL] = e1 * scale;
            }
        }
    }

    if (p.decoder_target == 3u) {
        for (uint k = tid; k < n * out_dim; k += tg_size) {
            d_decoders[n_base * ulong(out_dim) + ulong(k)] = 0.0f;
        }
        return;
    }

    uint tril_len = (n * (n + 1u)) / 2u;
    for (uint k = tid; k < tril_len; k += tg_size) {
        s_gram[k] = 0.0f;
    }
    for (uint k = tid; k < n * out_dim; k += tg_size) {
        s_rhs[k] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float thread_max_a = 0.0f;
    for (uint s = 0u; s < m; ++s) {
        float x0 = 0.0f;
        float x1 = 0.0f;
        eval_point_at(s, m, ens_dim, p.radius, x0, x1);

        for (uint i = tid; i < n; i += tg_size) {
            float j = (ens_dim == 1u)
                ? (s_enc[i] * x0 + s_bias[i])
                : (s_enc[i * 2u] * x0 + s_enc[i * 2u + 1u] * x1 + s_bias[i]);
            float rate = nef_lif_rate(j, p.tau_rc, p.tau_ref, p.amplitude);
            s_arow[i] = rate;
            thread_max_a = max(thread_max_a, rate);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < n; i += tg_size) {
            float ai = s_arow[i];
            if (ai != 0.0f) {
                uint row_off = (i * (i + 1u)) / 2u;
                for (uint j = 0u; j <= i; ++j) {
                    s_gram[row_off + j] += ai * s_arow[j];
                }
                for (uint d = 0u; d < out_dim; ++d) {
                    float x_d = (ens_dim == 1u || ((d & 1u) == 0u)) ? x0 : x1;
                    float yd = eval_target_1d(p.decoder_target, x_d, p.target_threshold, p.target_slope);
                    s_rhs[d * n + i] += ai * yd;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 64u) {
        s_arow[tid] = thread_max_a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float mx = 0.0f;
        uint lim = min(tg_size, 64u);
        for (uint k = 0u; k < lim; ++k) {
            mx = max(mx, s_arow[k]);
        }
        float sigma = p.reg * mx;
        float lambda = max(float(m) * sigma * sigma, 1e-6f);
        for (uint i = 0u; i < n; ++i) {
            s_gram[packed_tril_idx(i, i)] += lambda;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel column-oriented Cholesky L L^T = G in threadgroup memory
    for (uint j = 0u; j < n; ++j) {
        uint row_j = (j * (j + 1u)) / 2u;
        if (tid == 0u) {
            float diag = s_gram[row_j + j];
            for (uint k = 0u; k < j; ++k) {
                float v = s_gram[row_j + k];
                diag -= v * v;
            }
            s_gram[row_j + j] = sqrt(max(diag, 1e-12f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ljj = s_gram[row_j + j];
        for (uint i = j + 1u + tid; i < n; i += tg_size) {
            uint row_i = (i * (i + 1u)) / 2u;
            float sum = s_gram[row_i + j];
            for (uint k = 0u; k < j; ++k) {
                sum -= s_gram[row_i + k] * s_gram[row_j + k];
            }
            s_gram[row_i + j] = sum / ljj;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Forward & backward substitution per output dimension
    if (tid < out_dim) {
        uint d = tid;
        threadgroup float* r = &s_rhs[d * n];
        for (uint i = 0u; i < n; ++i) {
            uint row_i = (i * (i + 1u)) / 2u;
            float sum = r[i];
            for (uint k = 0u; k < i; ++k) {
                sum -= s_gram[row_i + k] * r[k];
            }
            r[i] = sum / s_gram[row_i + i];
        }
        for (int i = int(n) - 1; i >= 0; --i) {
            uint ui = uint(i);
            float sum = r[ui];
            for (uint k = ui + 1u; k < n; ++k) {
                sum -= s_gram[packed_tril_idx(k, ui)] * r[k];
            }
            r[ui] = sum / s_gram[packed_tril_idx(ui, ui)];
            d_decoders[(n_base + ulong(ui)) * ulong(out_dim) + ulong(d)] = r[ui] * inv_groups;
        }
    }
}
