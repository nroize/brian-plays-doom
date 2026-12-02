// Streamed GPU-Batched NEF Builder & Cholesky Ridge Solver (`LstsqL2` + `Cholesky`).
//
// Zero `rocSOLVER` dependency -> builds cleanly on Windows HIP SDK!
// Matches `crates/nef-cpu/src/solver.rs` deterministically:
//   - Same `SplitMix64`/`Xoshiro256++` per-ensemble RNG streams
//   - Same stratified 1D / Vogel-disk 2D evaluation points
//   - Packed lower-triangle Cholesky `(A^T A + m * sigma^2 I) X = A^T Y` in LDS
//   - Immediately discards `eval_points`, `activities`, and Gram matrices (0 persistent build bloat)

#include "hip_compat.h"
#include "nef_kernels.h"

#include <cmath>

static constexpr uint32_t NEF_MAX_NEURONS_PER_ENS = 128;
static constexpr uint32_t NEF_PACKED_GRAM_MAX = (NEF_MAX_NEURONS_PER_ENS * (NEF_MAX_NEURONS_PER_ENS + 1)) / 2;
static constexpr float NEF_TAU = 6.28318530717958647692f;

NEF_HOST_DEVICE NEF_INLINE uint32_t packed_tril_idx(uint32_t row, uint32_t col) {
    return (row * (row + 1u)) / 2u + col;
}

NEF_HOST_DEVICE NEF_INLINE float eval_target_1d(
    uint32_t target_kind,
    float x,
    float threshold,
    float slope
) {
    switch (target_kind) {
        case 0: return x; // Identity
        case 1: return x * x; // Square
        case 2: return (x < threshold) ? 0.0f : slope * (x - threshold); // ThresholdLinear
        default: return 0.0f; // Zero
    }
}

NEF_HOST_DEVICE NEF_INLINE void eval_point_at(
    uint32_t s,
    uint32_t m,
    uint32_t ens_dim,
    float radius,
    float& x0,
    float& x1
) {
    if (ens_dim == 1) {
        float t = (static_cast<float>(s) + 0.5f) / static_cast<float>(m);
        x0 = (2.0f * t - 1.0f) * radius;
        x1 = 0.0f;
    } else {
        const float golden_angle = NEF_TAU * (1.0f - 1.0f / 1.618034f);
        float r = radius * sqrtf((static_cast<float>(s) + 0.5f) / static_cast<float>(m));
        float theta = static_cast<float>(s) * golden_angle;
        x0 = r * cosf(theta);
        x1 = r * sinf(theta);
    }
}

// Per-ensemble deterministic parameter generation + packed-LDS Cholesky solve.
// Works identically on GPU (1 workgroup per ensemble, 64 threads) and in CPU-sim!
NEF_HOST_DEVICE static inline void build_single_ensemble_serial(
    const NefSlabBuildParams& p,
    uint64_t ens_idx,
    float* bias_out,
    float* enc_out,
    float* dec_out,
    float* scale_out,
    float* init_v_out,
    float* gram_tril, // [n*(n+1)/2]
    float* rhs_buf    // [n * out_dim]
) {
    uint32_t n = p.neurons_per_ens;
    uint32_t ens_dim = p.ens_dim;
    uint32_t out_dim = p.out_dim;
    uint32_t m = p.n_eval_points;
    float inv_groups = 1.0f / static_cast<float>(p.groups_per_logical);

    NefRng rng;
    rng.init(NefRng::split_seed(p.seed, ens_idx));

    for (uint32_t i = 0; i < n; ++i) {
        float max_rate = rng.uniform_range(p.max_rate_low, p.max_rate_high);
        float intercept = rng.uniform_range(p.intercept_low, p.intercept_high);
        float gain = 0.0f;
        float b = 0.0f;
        nef_gain_bias(p.tau_rc, p.tau_ref, max_rate, intercept, gain, b);
        float scale = gain / p.radius;
        bias_out[i] = b;
        init_v_out[i] = rng.uniform01();
        if (scale_out != nullptr) {
            scale_out[i] = scale;
        }
        if (ens_dim == 1) {
            float e_dir = (p.encoder_init == 1u) ? 1.0f : rng.sign();
            enc_out[i] = e_dir * scale;
        } else {
            float e0 = 1.0f;
            float e1 = 0.0f;
            if (p.encoder_init != 1u) {
                float theta = NEF_TAU * rng.uniform01();
                e0 = cosf(theta);
                e1 = sinf(theta);
            }
            enc_out[i * 2] = e0 * scale;
            enc_out[i * 2 + 1] = e1 * scale;
        }
    }

    if (p.decoder_target == 3u) { // Zero
        for (uint32_t k = 0; k < n * out_dim; ++k) {
            dec_out[k] = 0.0f;
        }
        return;
    }

    // Zero packed lower-triangle Gram & RHS
    uint32_t tril_len = (n * (n + 1u)) / 2u;
    for (uint32_t k = 0; k < tril_len; ++k) gram_tril[k] = 0.0f;
    for (uint32_t k = 0; k < n * out_dim; ++k) rhs_buf[k] = 0.0f;

    float max_a = 0.0f;
    float a_row[NEF_MAX_NEURONS_PER_ENS];

    for (uint32_t s = 0; s < m; ++s) {
        float x0 = 0.0f, x1 = 0.0f;
        eval_point_at(s, m, ens_dim, p.radius, x0, x1);

        for (uint32_t i = 0; i < n; ++i) {
            float j = (ens_dim == 1)
                ? (enc_out[i] * x0 + bias_out[i])
                : (enc_out[i * 2] * x0 + enc_out[i * 2 + 1] * x1 + bias_out[i]);
            float rate = nef_lif_rate(j, p.tau_rc, p.tau_ref, p.amplitude);
            a_row[i] = rate;
            if (rate > max_a) max_a = rate;
        }

        // Accumulate lower triangle G += a_row^T * a_row
        for (uint32_t i = 0; i < n; ++i) {
            float ai = a_row[i];
            if (ai == 0.0f) continue;
            uint32_t row_off = (i * (i + 1u)) / 2u;
            for (uint32_t j = 0; j <= i; ++j) {
                gram_tril[row_off + j] += ai * a_row[j];
            }
        }

        // Accumulate RHS B += a_row^T * y
        for (uint32_t d = 0; d < out_dim; ++d) {
            float x_d = (ens_dim == 1 || (d % 2 == 0)) ? x0 : x1;
            float yd = eval_target_1d(p.decoder_target, x_d, p.target_threshold, p.target_slope);
            for (uint32_t i = 0; i < n; ++i) {
                rhs_buf[d * n + i] += a_row[i] * yd;
            }
        }
    }

    float sigma = p.reg * max_a;
    float lambda = static_cast<float>(m) * sigma * sigma;
    if (lambda < 1e-6f) lambda = 1e-6f;
    for (uint32_t i = 0; i < n; ++i) {
        gram_tril[packed_tril_idx(i, i)] += lambda;
    }

    // In-place Cholesky G = L * L^T
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t row_i = (i * (i + 1u)) / 2u;
        for (uint32_t j = 0; j <= i; ++j) {
            uint32_t row_j = (j * (j + 1u)) / 2u;
            float sum = gram_tril[row_i + j];
            for (uint32_t k = 0; k < j; ++k) {
                sum -= gram_tril[row_i + k] * gram_tril[row_j + k];
            }
            if (i == j) {
                gram_tril[row_i + j] = sqrtf(sum > 1e-12f ? sum : 1e-12f);
            } else {
                gram_tril[row_i + j] = sum / gram_tril[row_j + j];
            }
        }
    }

    // Forward & backward substitution for each output dimension
    for (uint32_t d = 0; d < out_dim; ++d) {
        float* r = &rhs_buf[d * n];
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t row_i = (i * (i + 1u)) / 2u;
            float sum = r[i];
            for (uint32_t k = 0; k < i; ++k) {
                sum -= gram_tril[row_i + k] * r[k];
            }
            r[i] = sum / gram_tril[row_i + i];
        }
        for (int32_t i = static_cast<int32_t>(n) - 1; i >= 0; --i) {
            float sum = r[i];
            for (uint32_t k = static_cast<uint32_t>(i) + 1u; k < n; ++k) {
                sum -= gram_tril[packed_tril_idx(k, static_cast<uint32_t>(i))] * r[k];
            }
            r[i] = sum / gram_tril[packed_tril_idx(static_cast<uint32_t>(i), static_cast<uint32_t>(i))];
            dec_out[static_cast<uint32_t>(i) * out_dim + d] = r[i] * inv_groups;
        }
    }
}

#ifndef NEF_HIP_CPU_SIM

// Parallel workgroup kernel: 1 workgroup (64 threads) builds 1 sub-ensemble in LDS!
// For n <= 128: packed lower triangle = 8256 floats (33 KB LDS) -> fits easily in RDNA3 64 KB LDS!
__global__ void kernel_build_slab_batched(
    NefSlabBuildParams p,
    uint64_t ens_offset,
    uint64_t n_ensembles_total,
    float* __restrict__ d_bias,
    float* __restrict__ d_scaled_encoders,
    float* __restrict__ d_decoders,
    float* __restrict__ d_encoder_scale,
    float* __restrict__ d_init_voltage
) {
    uint64_t ens_idx = ens_offset + static_cast<uint64_t>(blockIdx.x);
    if (ens_idx >= n_ensembles_total) return;

    __shared__ float s_gram[NEF_PACKED_GRAM_MAX];
    __shared__ float s_bias[NEF_MAX_NEURONS_PER_ENS];
    __shared__ float s_enc[NEF_MAX_NEURONS_PER_ENS * 2];
    __shared__ float s_rhs[NEF_MAX_NEURONS_PER_ENS * 2];
    __shared__ float s_arow[NEF_MAX_NEURONS_PER_ENS];

    uint32_t tid = threadIdx.x;
    uint32_t n = p.neurons_per_ens;
    uint32_t ens_dim = p.ens_dim;
    uint32_t out_dim = p.out_dim;
    uint32_t m = p.n_eval_points;
    float inv_groups = 1.0f / static_cast<float>(p.groups_per_logical);

    uint64_t n_base = ens_idx * n;

    // Thread 0 generates deterministic RNG sequence matching `nef-cpu` identically
    if (tid == 0) {
        NefRng rng;
        rng.init(NefRng::split_seed(p.seed, ens_idx));
        for (uint32_t i = 0; i < n; ++i) {
            float max_rate = rng.uniform_range(p.max_rate_low, p.max_rate_high);
            float intercept = rng.uniform_range(p.intercept_low, p.intercept_high);
            float gain = 0.0f, b = 0.0f;
            nef_gain_bias(p.tau_rc, p.tau_ref, max_rate, intercept, gain, b);
            float scale = gain / p.radius;

            s_bias[i] = b;
            d_bias[n_base + i] = b;
            d_init_voltage[n_base + i] = rng.uniform01();
            if (d_encoder_scale != nullptr) {
                d_encoder_scale[n_base + i] = scale;
            }
            if (ens_dim == 1) {
                float e_dir = (p.encoder_init == 1u) ? 1.0f : rng.sign();
                float se = e_dir * scale;
                s_enc[i] = se;
                d_scaled_encoders[n_base + i] = se;
            } else {
                float e0 = 1.0f, e1 = 0.0f;
                if (p.encoder_init != 1u) {
                    float theta = NEF_TAU * rng.uniform01();
                    e0 = cosf(theta);
                    e1 = sinf(theta);
                }
                s_enc[i * 2] = e0 * scale;
                s_enc[i * 2 + 1] = e1 * scale;
                d_scaled_encoders[(n_base + i) * 2] = e0 * scale;
                d_scaled_encoders[(n_base + i) * 2 + 1] = e1 * scale;
            }
        }
    }

    if (p.decoder_target == 3u) {
        for (uint32_t k = tid; k < n * out_dim; k += blockDim.x) {
            d_decoders[n_base * out_dim + k] = 0.0f;
        }
        return;
    }

    // Zero packed Gram and RHS in parallel across block threads
    uint32_t tril_len = (n * (n + 1u)) / 2u;
    for (uint32_t k = tid; k < tril_len; k += blockDim.x) {
        s_gram[k] = 0.0f;
    }
    for (uint32_t k = tid; k < n * out_dim; k += blockDim.x) {
        s_rhs[k] = 0.0f;
    }
    __syncthreads();

    // Parallel Gram matrix accumulation: each thread owns a stripe of lower-triangle rows
    float thread_max_a = 0.0f;
    for (uint32_t s = 0; s < m; ++s) {
        float x0 = 0.0f, x1 = 0.0f;
        eval_point_at(s, m, ens_dim, p.radius, x0, x1);

        // Compute activity row A[s, 0..n) in parallel
        for (uint32_t i = tid; i < n; i += blockDim.x) {
            float j = (ens_dim == 1)
                ? (s_enc[i] * x0 + s_bias[i])
                : (s_enc[i * 2] * x0 + s_enc[i * 2 + 1] * x1 + s_bias[i]);
            float rate = nef_lif_rate(j, p.tau_rc, p.tau_ref, p.amplitude);
            s_arow[i] = rate;
            if (rate > thread_max_a) thread_max_a = rate;
        }
        __syncthreads();

        // Accumulate lower-triangle rows & RHS in parallel across rows i
        for (uint32_t i = tid; i < n; i += blockDim.x) {
            float ai = s_arow[i];
            if (ai != 0.0f) {
                uint32_t row_off = (i * (i + 1u)) / 2u;
                for (uint32_t j = 0; j <= i; ++j) {
                    s_gram[row_off + j] += ai * s_arow[j];
                }
                for (uint32_t d = 0; d < out_dim; ++d) {
                    float x_d = (ens_dim == 1 || (d % 2 == 0)) ? x0 : x1;
                    float yd = eval_target_1d(p.decoder_target, x_d, p.target_threshold, p.target_slope);
                    s_rhs[d * n + i] += ai * yd;
                }
            }
        }
        __syncthreads();
    }

    // Reduce max_a across threads via shared memory (reuse s_arow[0..64])
    if (tid < 64) {
        s_arow[tid] = thread_max_a;
    }
    __syncthreads();
    if (tid == 0) {
        float mx = 0.0f;
        uint32_t lim = blockDim.x < 64 ? blockDim.x : 64;
        for (uint32_t k = 0; k < lim; ++k) {
            if (s_arow[k] > mx) mx = s_arow[k];
        }
        float sigma = p.reg * mx;
        float lambda = static_cast<float>(m) * sigma * sigma;
        if (lambda < 1e-6f) lambda = 1e-6f;
        for (uint32_t i = 0; i < n; ++i) {
            s_gram[packed_tril_idx(i, i)] += lambda;
        }
    }
    __syncthreads();

    // Parallel column-oriented Cholesky factorization L L^T = G in LDS
    for (uint32_t j = 0; j < n; ++j) {
        uint32_t row_j = (j * (j + 1u)) / 2u;
        if (tid == 0) {
            float diag = s_gram[row_j + j];
            for (uint32_t k = 0; k < j; ++k) {
                float v = s_gram[row_j + k];
                diag -= v * v;
            }
            s_gram[row_j + j] = sqrtf(diag > 1e-12f ? diag : 1e-12f);
        }
        __syncthreads();

        float ljj = s_gram[row_j + j];
        for (uint32_t i = j + 1u + tid; i < n; i += blockDim.x) {
            uint32_t row_i = (i * (i + 1u)) / 2u;
            float sum = s_gram[row_i + j];
            for (uint32_t k = 0; k < j; ++k) {
                sum -= s_gram[row_i + k] * s_gram[row_j + k];
            }
            s_gram[row_i + j] = sum / ljj;
        }
        __syncthreads();
    }

    // Forward & backward substitution (tiny O(n^2) in LDS by thread 0 per output dim)
    if (tid < out_dim) {
        uint32_t d = tid;
        float* r = &s_rhs[d * n];
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t row_i = (i * (i + 1u)) / 2u;
            float sum = r[i];
            for (uint32_t k = 0; k < i; ++k) {
                sum -= s_gram[row_i + k] * r[k];
            }
            r[i] = sum / s_gram[row_i + i];
        }
        for (int32_t i = static_cast<int32_t>(n) - 1; i >= 0; --i) {
            float sum = r[i];
            for (uint32_t k = static_cast<uint32_t>(i) + 1u; k < n; ++k) {
                sum -= s_gram[packed_tril_idx(k, static_cast<uint32_t>(i))] * r[k];
            }
            r[i] = sum / s_gram[packed_tril_idx(static_cast<uint32_t>(i), static_cast<uint32_t>(i))];
            d_decoders[(n_base + static_cast<uint32_t>(i)) * out_dim + d] = r[i] * inv_groups;
        }
    }
}

#endif // !NEF_HIP_CPU_SIM
