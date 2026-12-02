// Kernel 4: FFT Circular Convolution (`a ⊛ b` with optional unbinding conjugates).
//
// - When `NEF_HAVE_ROCFFT` is defined (standard AMD HIP SDK on Windows & Linux), uses
//   batched `rocFFT` R2C -> complex multiply -> C2R in O(D log D) with zero D x D matrices.
// - Otherwise (or under `NEF_HIP_CPU_SIM`), uses our built-in pure-HIP radix-2 Cooley-Tukey
//   FFT kernel supporting any power-of-2 dimension (including D = 65,536) with zero extra deps!

#include "hip_compat.h"
#include "nef_kernels.h"

#include <cmath>
#include <cstdlib>

struct NefComplex {
    float re;
    float im;
};

struct NefFftPlanImpl {
    uint64_t dim;
    uint32_t log2_dim;
    NefComplex* d_fa; // [dim]
    NefComplex* d_fb; // [dim]
#if !defined(NEF_HIP_CPU_SIM) && defined(NEF_HAVE_ROCFFT)
    rocfft_plan plan_r2c;
    rocfft_plan plan_c2r;
    rocfft_execution_info exec_r2c;
    rocfft_execution_info exec_c2r;
    void* work_r2c;
    void* work_c2r;
#endif
};

#ifndef NEF_HIP_CPU_SIM

__global__ void kernel_real_to_bitrev_complex(
    const float* __restrict__ src,
    NefComplex* __restrict__ dst,
    uint32_t n,
    uint32_t log2_n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t rev = __brev(i) >> (32u - log2_n);
    dst[rev].re = src[i];
    dst[rev].im = 0.0f;
}

__global__ void kernel_bitrev_complex_copy(
    const NefComplex* __restrict__ src,
    NefComplex* __restrict__ dst,
    uint32_t n,
    uint32_t log2_n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t rev = __brev(i) >> (32u - log2_n);
    dst[rev] = src[i];
}

__global__ void kernel_fft_stage(
    NefComplex* __restrict__ data,
    uint32_t n,
    uint32_t half_size,
    float sign // -1.0f for forward FFT, +1.0f for inverse FFT
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t half_n = n >> 1;
    if (tid >= half_n) return;

    uint32_t block = tid / half_size;
    uint32_t k = tid - block * half_size;
    uint32_t idx0 = block * (half_size << 1) + k;
    uint32_t idx1 = idx0 + half_size;

    float angle = sign * 3.14159265358979323846f * static_cast<float>(k) / static_cast<float>(half_size);
    float wr, wi;
    sincosf(angle, &wi, &wr);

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

__global__ void kernel_complex_mul_conj(
    NefComplex* __restrict__ a,
    const NefComplex* __restrict__ b,
    uint32_t n,
    int32_t invert_a,
    int32_t invert_b,
    float scale
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float ar = a[i].re;
    float ai = invert_a ? -a[i].im : a[i].im;
    float br = b[i].re;
    float bi = invert_b ? -b[i].im : b[i].im;
    a[i].re = (ar * br - ai * bi) * scale;
    a[i].im = (ar * bi + ai * br) * scale;
}

__global__ void kernel_complex_to_real_scaled(
    const NefComplex* __restrict__ src,
    float* __restrict__ dst,
    uint32_t n,
    float scale
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = src[i].re * scale;
}

#else

// Exact CPU-sim implementation of the identical radix-2 Cooley-Tukey FFT algorithm
static inline uint32_t bit_reverse(uint32_t x, uint32_t log2_n) {
    uint32_t r = 0;
    for (uint32_t b = 0; b < log2_n; ++b) {
        r = (r << 1) | (x & 1u);
        x >>= 1;
    }
    return r;
}

static inline void cpu_sim_fft_inplace(NefComplex* data, uint32_t n, uint32_t log2_n, float sign) {
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t rev = bit_reverse(i, log2_n);
        if (i < rev) {
            NefComplex tmp = data[i];
            data[i] = data[rev];
            data[rev] = tmp;
        }
    }
    for (uint32_t half_size = 1; half_size < n; half_size <<= 1) {
        uint32_t step = half_size << 1;
        for (uint32_t start = 0; start < n; start += step) {
            for (uint32_t k = 0; k < half_size; ++k) {
                float angle = sign * 3.14159265358979323846f * static_cast<float>(k) / static_cast<float>(half_size);
                float wr = cosf(angle);
                float wi = sinf(angle);
                NefComplex u = data[start + k];
                NefComplex v = data[start + k + half_size];
                NefComplex t = { wr * v.re - wi * v.im, wr * v.im + wi * v.re };
                data[start + k] = { u.re + t.re, u.im + t.im };
                data[start + k + half_size] = { u.re - t.re, u.im - t.im };
            }
        }
    }
}

#endif
