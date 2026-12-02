// Kernels 1, 2, 3, and 5:
//   - Kernel 1: Fused Encode + LIF + 1-bit wave-ballot bitpack + compacted active_ids + pre_filtered
//   - Kernel 2: Sparse Decode (active_ids fast path + bitmask fallback)
//   - Kernel 3: Lowpass Synapse + Vector Ops (axpby, fill, add_scalar)
//   - Kernel 5: In-place PES decoder update & Voja encoder rotation (zero delta buffer)

#include "hip_compat.h"
#include "nef_kernels.h"

#ifndef NEF_HIP_CPU_SIM

// ---------------------------------------------------------------------------
// Device Vector Primitives
// ---------------------------------------------------------------------------

__global__ void kernel_axpby(float* __restrict__ dst, float a, const float* __restrict__ x, float b, uint64_t n) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = a * x[i] + b * dst[i];
    }
}

__global__ void kernel_fill(float* __restrict__ dst, float val, uint64_t n) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = val;
    }
}

__global__ void kernel_add_scalar(float* __restrict__ dst, float val, uint64_t n) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] += val;
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Lowpass Synapse (`state = a * state + b * input`)
// ---------------------------------------------------------------------------

__global__ void kernel_lowpass_step(
    float* __restrict__ state,
    const float* __restrict__ input,
    float a,
    float b,
    uint64_t n
) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        state[i] = a * state[i] + b * input[i];
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: Fused Encode + LIF + Bitpack + Compacted Active IDs + Pre-Filter
// ---------------------------------------------------------------------------

__global__ void kernel_encode_and_lif_step(
    NefLifSlabDesc slab,
    const float* __restrict__ x_in,
    float dt,
    float lp_a,
    float lp_b
) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    bool in_bounds = (i < slab.n_neurons);
    bool spiked = false;

    if (in_bounds) {
        uint64_t ens = i / slab.neurons_per_ens;
        uint64_t logical = ens % slab.n_logical_dims;

        float j = slab.bias[i];
        if (slab.ens_dim == 1) {
            j += slab.scaled_encoders[i] * x_in[logical];
        } else {
            uint64_t e_off = i * 2;
            uint64_t x_off = logical * 2;
            j += slab.scaled_encoders[e_off] * x_in[x_off]
               + slab.scaled_encoders[e_off + 1] * x_in[x_off + 1];
        }

        float v = slab.voltage[i];
        float r = slab.refractory_time[i];
        spiked = nef_lif_step_scalar(
            dt, j, slab.tau_rc, slab.tau_ref, slab.min_voltage, v, r
        );
        slab.voltage[i] = v;
        slab.refractory_time[i] = r;

        if (slab.pre_filtered != nullptr) {
            float spike_val = spiked ? (slab.amplitude / dt) : 0.0f;
            slab.pre_filtered[i] = lp_a * slab.pre_filtered[i] + lp_b * spike_val;
        }
    }

    // Portable wave32 (RDNA) / wave64 (CDNA) 1-bit spike packing
    // Block size is always a multiple of 64 (256), so all lanes of each 32-lane group execute __ballot.
    uint64_t ballot64 = __ballot(spiked);
    uint32_t lane = threadIdx.x & (warpSize - 1);
    uint32_t lane32 = threadIdx.x & 31u;
    uint32_t mask32 = (warpSize == 32)
        ? static_cast<uint32_t>(ballot64 & 0xFFFFFFFFull)
        : static_cast<uint32_t>((lane < 32) ? (ballot64 & 0xFFFFFFFFull) : (ballot64 >> 32));

    // Write 1 u32 word per 32 neurons
    uint64_t n_words = (slab.n_neurons + 31ull) >> 5;
    if (lane32 == 0 && (i >> 5) < n_words) {
        slab.spikes_bits[i >> 5] = mask32;
    }

    // Wave-32 aggregated compaction into active_ids (32x fewer global atomics!)
    uint32_t group_count = __popc(mask32);
    if (group_count > 0) {
        uint32_t base = 0;
        if (lane32 == 0) {
            base = atomicAdd(slab.active_count, group_count);
        }
        // Broadcast `base` across the 32-lane sub-group
        int src_lane = (warpSize == 32) ? 0 : (lane < 32 ? 0 : 32);
        base = __shfl(base, src_lane);

        if (spiked) {
            uint32_t lower_mask = (lane32 == 0) ? 0u : ((1u << lane32) - 1u);
            uint32_t offset = __popc(mask32 & lower_mask);
            uint32_t slot = base + offset;
            if (slot < slab.active_cap) {
                slab.active_ids[slot] = static_cast<uint32_t>(i);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Sparse Decode (active_ids fast path + bitmask overflow fallback)
// ---------------------------------------------------------------------------

__global__ void kernel_sparse_decode_active(
    NefLifSlabDesc slab,
    float* __restrict__ x_out,
    float scale,
    uint32_t count
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    uint64_t i = static_cast<uint64_t>(slab.active_ids[idx]);
    uint64_t ens = i / slab.neurons_per_ens;
    uint64_t logical = ens % slab.n_logical_dims;

    if (slab.out_dim == 1) {
        atomicAdd(&x_out[logical], slab.decoders[i] * scale);
    } else {
        uint64_t d_off = i * slab.out_dim;
        uint64_t o_off = logical * slab.out_dim;
        for (uint32_t d = 0; d < slab.out_dim; ++d) {
            atomicAdd(&x_out[o_off + d], slab.decoders[d_off + d] * scale);
        }
    }
}

// Block-reduced fast path when output vector is small (<= 64 floats, e.g. BG=8, Motor=5, Place=2)
__global__ void kernel_sparse_decode_small_out(
    NefLifSlabDesc slab,
    float* __restrict__ x_out,
    float scale,
    uint32_t count,
    uint32_t out_len
) {
    __shared__ float s_out[64];
    for (uint32_t k = threadIdx.x; k < out_len; k += blockDim.x) {
        s_out[k] = 0.0f;
    }
    __syncthreads();

    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        uint64_t i = static_cast<uint64_t>(slab.active_ids[idx]);
        uint64_t ens = i / slab.neurons_per_ens;
        uint64_t logical = ens % slab.n_logical_dims;
        if (slab.out_dim == 1) {
            atomicAdd(&s_out[logical], slab.decoders[i] * scale);
        } else {
            uint64_t d_off = i * slab.out_dim;
            uint64_t o_off = logical * slab.out_dim;
            for (uint32_t d = 0; d < slab.out_dim; ++d) {
                atomicAdd(&s_out[o_off + d], slab.decoders[d_off + d] * scale);
            }
        }
    }
    __syncthreads();

    for (uint32_t k = threadIdx.x; k < out_len; k += blockDim.x) {
        if (s_out[k] != 0.0f) {
            atomicAdd(&x_out[k], s_out[k]);
        }
    }
}

// Overflow fallback: iterate bitpacked `spikes_bits` if active_count exceeded active_cap
__global__ void kernel_sparse_decode_bitmask(
    NefLifSlabDesc slab,
    float* __restrict__ x_out,
    float scale,
    uint64_t n_words
) {
    uint64_t word_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (word_idx >= n_words) return;

    uint32_t w = slab.spikes_bits[word_idx];
    uint64_t base = word_idx * 32ull;
    while (w != 0u) {
        uint32_t tz = __ffs(static_cast<int>(w)) - 1u;
        uint64_t i = base + tz;
        if (i < slab.n_neurons) {
            uint64_t ens = i / slab.neurons_per_ens;
            uint64_t logical = ens % slab.n_logical_dims;
            if (slab.out_dim == 1) {
                atomicAdd(&x_out[logical], slab.decoders[i] * scale);
            } else {
                uint64_t d_off = i * slab.out_dim;
                uint64_t o_off = logical * slab.out_dim;
                for (uint32_t d = 0; d < slab.out_dim; ++d) {
                    atomicAdd(&x_out[o_off + d], slab.decoders[d_off + d] * scale);
                }
            }
        }
        w &= (w - 1u);
    }
}

// ---------------------------------------------------------------------------
// Kernel 5a: In-place PES Decoder Update (zero delta buffer)
// ---------------------------------------------------------------------------

__global__ void kernel_pes_update_inplace(
    NefLifSlabDesc slab,
    const float* __restrict__ error,
    float alpha,
    float* __restrict__ d_sum_abs_delta
) {
    __shared__ float s_abs[256];
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    float local_abs = 0.0f;

    if (i < slab.n_neurons) {
        float a_i = slab.pre_filtered[i];
        if (a_i != 0.0f) {
            uint64_t ens = i / slab.neurons_per_ens;
            uint64_t logical = ens % slab.n_logical_dims;
            if (slab.out_dim == 1) {
                float delta = alpha * error[logical] * a_i;
                slab.decoders[i] += delta;
                local_abs = fabsf(delta);
            } else {
                uint64_t d_off = i * slab.out_dim;
                uint64_t e_off = logical * slab.out_dim;
                for (uint32_t d = 0; d < slab.out_dim; ++d) {
                    float delta = alpha * error[e_off + d] * a_i;
                    slab.decoders[d_off + d] += delta;
                    local_abs += fabsf(delta);
                }
            }
        }
    }

    s_abs[threadIdx.x] = local_abs;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_abs[threadIdx.x] += s_abs[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0 && s_abs[0] != 0.0f) {
        atomicAdd(d_sum_abs_delta, s_abs[0]);
    }
}

// ---------------------------------------------------------------------------
// Kernel 5b: In-place Voja Encoder Rotation (zero delta buffer)
// ---------------------------------------------------------------------------

__global__ void kernel_voja_update_inplace(
    NefLifSlabDesc slab,
    const float* __restrict__ pre_decoded,
    float coeff
) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= slab.n_neurons) return;

    float pf = slab.pre_filtered[i];
    if (pf == 0.0f) return;

    float scale = slab.encoder_scale[i];
    float step = coeff * pf;
    uint64_t ens = i / slab.neurons_per_ens;
    uint64_t logical = ens % slab.n_logical_dims;

    if (slab.ens_dim == 1) {
        float e = slab.scaled_encoders[i];
        slab.scaled_encoders[i] = e + step * (scale * pre_decoded[logical] - e);
    } else {
        uint64_t e_off = i * 2;
        uint64_t p_off = logical * 2;
        float e0 = slab.scaled_encoders[e_off];
        float e1 = slab.scaled_encoders[e_off + 1];
        slab.scaled_encoders[e_off] = e0 + step * (scale * pre_decoded[p_off] - e0);
        slab.scaled_encoders[e_off + 1] = e1 + step * (scale * pre_decoded[p_off + 1] - e1);
    }
}

#endif // !NEF_HIP_CPU_SIM
