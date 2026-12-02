// Kernel 6: Weight-shared Spiking Conv2D + Population-Coded LIF + Lowpass Readout
//
// Zero MIOpen dependency -> builds cleanly on native Windows & Linux AMD HIP SDKs.
// One thread per `(out_c_base, oy, ox)` computes the shared spatial convolution once in
// registers, then drives `pop_per_channel` distinct LIF neurons and accumulates their
// lowpass-filtered population firing rate.

#include "hip_compat.h"
#include "nef_kernels.h"

#ifndef NEF_HIP_CPU_SIM

// Fast 16x16 LDS-tiled 3x3 Spiking Conv2D (stride <= 2, 4 out_c per tile!) + population-coded LIF.
__global__ void kernel_spiking_conv2d_3x3_tiled(
    NefConvLayerDesc layer,
    const float* __restrict__ input,
    float* __restrict__ output,
    float dt,
    float lp_a,
    float lp_b,
    float rate_scale
) {
    __shared__ float s_in[34 * 34];
    __shared__ float s_w[36];
    __shared__ uint32_t s_spikes[256];

    uint32_t lx = threadIdx.x;
    uint32_t ly = threadIdx.y;
    uint32_t tid_tg = ly * 16u + lx;

    uint32_t c0 = blockIdx.z * 4u;
    uint32_t c_cnt = (c0 < layer.out_c_base) ? (layer.out_c_base - c0) : 0u;
    if (c_cnt > 4u) c_cnt = 4u;
    uint32_t ox = blockIdx.x * 16u + lx;
    uint32_t oy = blockIdx.y * 16u + ly;
    bool xy_ok = (ox < layer.out_w && oy < layer.out_h);

    uint32_t tile_w = 15u * layer.stride + 3u;
    uint32_t patch_n = tile_w * tile_w;
    int32_t in_x0 = static_cast<int32_t>(blockIdx.x * 16u * layer.stride) - static_cast<int32_t>(layer.pad);
    int32_t in_y0 = static_cast<int32_t>(blockIdx.y * 16u * layer.stride) - static_cast<int32_t>(layer.pad);

    float acc0 = (c_cnt > 0u) ? layer.conv_bias[c0] : 0.0f;
    float acc1 = (c_cnt > 1u) ? layer.conv_bias[c0 + 1u] : 0.0f;
    float acc2 = (c_cnt > 2u) ? layer.conv_bias[c0 + 2u] : 0.0f;
    float acc3 = (c_cnt > 3u) ? layer.conv_bias[c0 + 3u] : 0.0f;

    uint64_t w_stride_c = static_cast<uint64_t>(layer.in_c) * 9ull;
    uint64_t in_hw = static_cast<uint64_t>(layer.in_h) * layer.in_w;

    for (uint32_t ci = 0; ci < layer.in_c; ++ci) {
        uint64_t in_c_off = static_cast<uint64_t>(ci) * in_hw;
        for (uint32_t idx = tid_tg; idx < patch_n; idx += 256u) {
            uint32_t py = idx / tile_w;
            uint32_t px = idx - py * tile_w;
            int32_t iy = in_y0 + static_cast<int32_t>(py);
            int32_t ix = in_x0 + static_cast<int32_t>(px);
            float val = 0.0f;
            if (iy >= 0 && iy < static_cast<int32_t>(layer.in_h) &&
                ix >= 0 && ix < static_cast<int32_t>(layer.in_w)) {
                val = input[in_c_off + static_cast<uint64_t>(iy) * layer.in_w + static_cast<uint64_t>(ix)];
            }
            s_in[idx] = val;
        }
        if (tid_tg < 36u) {
            uint32_t oc_local = tid_tg / 9u;
            uint32_t wk = tid_tg - oc_local * 9u;
            s_w[tid_tg] = (oc_local < c_cnt)
                ? layer.weights[static_cast<uint64_t>(c0 + oc_local) * w_stride_c + static_cast<uint64_t>(ci) * 9ull + wk]
                : 0.0f;
        }
        __syncthreads();

        if (xy_ok && c_cnt > 0u) {
            uint32_t r0 = (ly * layer.stride) * tile_w + (lx * layer.stride);
            uint32_t r1 = r0 + tile_w;
            uint32_t r2 = r1 + tile_w;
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
        __syncthreads();
    }

    uint32_t local_spikes = 0u;
    if (xy_ok && c_cnt > 0u) {
        float accs[4] = { acc0, acc1, acc2, acc3 };
        uint32_t pop = layer.pop_per_channel;
        uint64_t out_hw = static_cast<uint64_t>(layer.out_h) * layer.out_w;
        uint64_t xy_off = static_cast<uint64_t>(oy) * layer.out_w + ox;
        for (uint32_t k = 0; k < c_cnt; ++k) {
            uint32_t c_out = c0 + k;
            uint64_t pix_idx = static_cast<uint64_t>(c_out) * out_hw + xy_off;
            uint64_t n_base = pix_idx * pop;
            uint32_t p_off = c_out * pop;
            uint32_t ch_spikes = 0u;
            for (uint32_t p = 0; p < pop; ++p) {
                float j = layer.pop_bias[p_off + p] + layer.pop_gain[p_off + p] * accs[k];
                float v = layer.voltage[n_base + p];
                float r = layer.refractory_time[n_base + p];
                bool sp = nef_lif_step_scalar(
                    dt, j, layer.tau_rc, layer.tau_ref, layer.min_voltage, v, r
                );
                layer.voltage[n_base + p] = v;
                layer.refractory_time[n_base + p] = r;
                if (sp) {
                    ch_spikes += 1u;
                }
            }
            local_spikes += ch_spikes;
            float inst_rate = static_cast<float>(ch_spikes) * rate_scale;
            float lp_val = lp_a * layer.lowpass_out[pix_idx] + lp_b * inst_rate;
            layer.lowpass_out[pix_idx] = lp_val;
            output[pix_idx] = lp_val;
        }
    }

    s_spikes[tid_tg] = local_spikes;
    __syncthreads();
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
        if (tid_tg < stride) {
            s_spikes[tid_tg] += s_spikes[tid_tg + stride];
        }
        __syncthreads();
    }
    if (tid_tg == 0u && s_spikes[0] > 0u) {
        atomicAdd(reinterpret_cast<unsigned long long*>(layer.spike_counter),
                  static_cast<unsigned long long>(s_spikes[0]));
    }
}

__global__ void kernel_spiking_conv2d_step(
    NefConvLayerDesc layer,
    const float* __restrict__ input,
    float* __restrict__ output,
    float dt,
    float lp_a,
    float lp_b,
    float rate_scale
) {
    uint64_t total_pixels = static_cast<uint64_t>(layer.out_c_base) * layer.out_h * layer.out_w;
    uint64_t pix_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    __shared__ uint32_t s_spikes[256];
    uint32_t local_spikes = 0u;

    if (pix_idx < total_pixels) {
        uint32_t hw = layer.out_h * layer.out_w;
        uint32_t c_out = static_cast<uint32_t>(pix_idx / hw);
        uint32_t rem = static_cast<uint32_t>(pix_idx - static_cast<uint64_t>(c_out) * hw);
        uint32_t oy = rem / layer.out_w;
        uint32_t ox = rem - oy * layer.out_w;

        uint32_t k = layer.kernel_size;
        uint32_t kk = k * k;
        float acc = layer.conv_bias[c_out];

        uint64_t w_c_off = static_cast<uint64_t>(c_out) * layer.in_c * kk;
        for (uint32_t ci = 0; ci < layer.in_c; ++ci) {
            uint64_t in_c_off = static_cast<uint64_t>(ci) * layer.in_h * layer.in_w;
            uint64_t w_ci_off = w_c_off + static_cast<uint64_t>(ci) * kk;
            for (uint32_t ky = 0; ky < k; ++ky) {
                int32_t iy = static_cast<int32_t>(oy * layer.stride + ky) - static_cast<int32_t>(layer.pad);
                if (iy < 0 || iy >= static_cast<int32_t>(layer.in_h)) continue;
                uint64_t in_row = in_c_off + static_cast<uint64_t>(iy) * layer.in_w;
                uint64_t w_row = w_ci_off + static_cast<uint64_t>(ky) * k;
                for (uint32_t kx = 0; kx < k; ++kx) {
                    int32_t ix = static_cast<int32_t>(ox * layer.stride + kx) - static_cast<int32_t>(layer.pad);
                    if (ix < 0 || ix >= static_cast<int32_t>(layer.in_w)) continue;
                    acc += input[in_row + static_cast<uint64_t>(ix)] * layer.weights[w_row + kx];
                }
            }
        }

        uint32_t pop = layer.pop_per_channel;
        uint64_t n_base = pix_idx * pop;
        uint32_t p_off = c_out * pop;
        for (uint32_t p = 0; p < pop; ++p) {
            float j = layer.pop_bias[p_off + p] + layer.pop_gain[p_off + p] * acc;
            float v = layer.voltage[n_base + p];
            float r = layer.refractory_time[n_base + p];
            bool sp = nef_lif_step_scalar(
                dt, j, layer.tau_rc, layer.tau_ref, layer.min_voltage, v, r
            );
            layer.voltage[n_base + p] = v;
            layer.refractory_time[n_base + p] = r;
            if (sp) {
                local_spikes += 1u;
            }
        }

        float inst_rate = static_cast<float>(local_spikes) * rate_scale;
        float lp_val = lp_a * layer.lowpass_out[pix_idx] + lp_b * inst_rate;
        layer.lowpass_out[pix_idx] = lp_val;
        output[pix_idx] = lp_val;
    }

    s_spikes[threadIdx.x] = local_spikes;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_spikes[threadIdx.x] += s_spikes[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0 && s_spikes[0] > 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(layer.spike_counter),
                  static_cast<unsigned long long>(s_spikes[0]));
    }
}

#endif // !NEF_HIP_CPU_SIM
