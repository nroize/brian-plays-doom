// Kernel 6: Weight-shared Spiking Conv2D + Population-Coded LIF + Lowpass Readout
//
// Zero MIOpen dependency -> builds cleanly on native Windows & Linux AMD HIP SDKs.
// One thread per `(out_c_base, oy, ox)` computes the shared spatial convolution once in
// registers, then drives `pop_per_channel` distinct LIF neurons and accumulates their
// lowpass-filtered population firing rate.

#include "hip_compat.h"
#include "nef_kernels.h"

#ifndef NEF_HIP_CPU_SIM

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
