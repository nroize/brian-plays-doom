#ifndef NEF_HIP_COMPAT_H
#define NEF_HIP_COMPAT_H

// Portability layer allowing the EXACT same `.hip` kernel C++ source to compile:
//   1. For AMD RDNA / CDNA GPUs via `hipcc`
//   2. On macOS / Linux / Windows CPU via `clang++ -DNEF_HIP_CPU_SIM` for bit-for-bit
//      verification of every kernel's math without requiring a GPU!

#include <cmath>
#include <cstdint>
#include <cstring>

#ifdef NEF_HIP_CPU_SIM
  #define NEF_DEVICE
  #define NEF_HOST_DEVICE
  #define NEF_INLINE inline
#else
  #include <hip/hip_runtime.h>
  #define NEF_DEVICE __device__
  #define NEF_HOST_DEVICE __host__ __device__
  #define NEF_INLINE __forceinline__
#endif

#if !defined(NEF_HIP_CPU_SIM) && defined(NEF_HAVE_ROCFFT)
  #if __has_include(<rocfft/rocfft.h>)
    #include <rocfft/rocfft.h>
  #elif __has_include(<rocfft.h>)
    #include <rocfft.h>
  #else
    #undef NEF_HAVE_ROCFFT
  #endif
#endif

// Exact cross-platform deterministic PRNG (matches `crates/nef-core/src/rng.rs` bit-for-bit!)
struct NefRng {
    uint64_t s[4];

    NEF_HOST_DEVICE static NEF_INLINE uint64_t splitmix64_step(uint64_t& z) {
        z += 0x9e3779b97f4a7c15ULL;
        uint64_t x = z;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    NEF_HOST_DEVICE static NEF_INLINE uint64_t split_seed(uint64_t base_seed, uint64_t index) {
        uint64_t x = base_seed ^ (index * 0x9e3779b97f4a7c15ULL);
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    NEF_HOST_DEVICE static NEF_INLINE uint64_t rotl64(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    NEF_HOST_DEVICE NEF_INLINE void init(uint64_t seed) {
        uint64_t z = seed;
        s[0] = splitmix64_step(z);
        s[1] = splitmix64_step(z);
        s[2] = splitmix64_step(z);
        s[3] = splitmix64_step(z);
    }

    NEF_HOST_DEVICE NEF_INLINE uint64_t next_u64() {
        uint64_t result = rotl64(s[0] + s[3], 23) + s[0];
        uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl64(s[3], 45);
        return result;
    }

    NEF_HOST_DEVICE NEF_INLINE float uniform01() {
        return static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f);
    }

    NEF_HOST_DEVICE NEF_INLINE float uniform_range(float low, float high) {
        return low + (high - low) * uniform01();
    }

    NEF_HOST_DEVICE NEF_INLINE float sign() {
        return ((next_u64() & 1ULL) == 0ULL) ? 1.0f : -1.0f;
    }
};

// Exact Nengo LIF math shared by kernels & CPU-sim verification
NEF_HOST_DEVICE NEF_INLINE void nef_gain_bias(
    float tau_rc,
    float tau_ref,
    float max_rate,
    float intercept,
    float& gain_out,
    float& bias_out
) {
    double trc = static_cast<double>(tau_rc);
    double tref = static_cast<double>(tau_ref);
    double mr = static_cast<double>(max_rate);
    double ic = static_cast<double>(intercept);
    double x = 1.0 / (1.0 - exp((tref - (1.0 / mr)) / trc));
    double g = (1.0 - x) / (ic - 1.0);
    double b = 1.0 - g * ic;
    gain_out = static_cast<float>(g);
    bias_out = static_cast<float>(b);
}

NEF_HOST_DEVICE NEF_INLINE float nef_lif_rate(
    float j_total,
    float tau_rc,
    float tau_ref,
    float amplitude
) {
    float j = j_total - 1.0f;
    if (j > 0.0f) {
        return amplitude / (tau_ref + tau_rc * log1pf(1.0f / j));
    }
    return 0.0f;
}

NEF_HOST_DEVICE NEF_INLINE bool nef_lif_step_scalar(
    float dt,
    float j_total,
    float tau_rc,
    float tau_ref,
    float min_voltage,
    float& voltage,
    float& refractory_time
) {
    float r = refractory_time - dt;
    float delta_t = dt - r;
    if (delta_t < 0.0f) delta_t = 0.0f;
    if (delta_t > dt) delta_t = dt;

    float v = voltage - (j_total - voltage) * expm1f(-delta_t / tau_rc);

    bool spiked = (v > 1.0f);
    if (spiked) {
        float denom = j_total - 1.0f;
        if (denom < 1e-7f) denom = 1e-7f;
        float ratio = -(v - 1.0f) / denom;
        if (ratio < -0.999999f) ratio = -0.999999f;
        float t_spike = dt + tau_rc * log1pf(ratio);
        v = 0.0f;
        r = tau_ref + t_spike;
    } else {
        if (v < min_voltage) v = min_voltage;
        if (r < 0.0f) r = 0.0f;
    }

    voltage = v;
    refractory_time = r;
    return spiked;
}

#endif // NEF_HIP_COMPAT_H
