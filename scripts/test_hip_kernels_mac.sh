#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="$ROOT_DIR/target/hip-cpusim"
MOCK_INC="$OUT_DIR/mock_inc"
mkdir -p "$OUT_DIR" "$MOCK_INC/hip" "$MOCK_INC/rocfft"

echo "[1/4] Generating mock hip/hip_runtime.h and rocfft/rocfft.h for GPU-kernel syntax & type checking..."
cat > "$MOCK_INC/rocfft/rocfft.h" <<'EOF'
#pragma once
#include <cstddef>
typedef int rocfft_status;
static constexpr rocfft_status rocfft_status_success = 0;
typedef void* rocfft_plan;
typedef void* rocfft_execution_info;
typedef int rocfft_result_placement;
static constexpr rocfft_result_placement rocfft_placement_notinplace = 1;
typedef int rocfft_transform_type;
static constexpr rocfft_transform_type rocfft_transform_type_real_forward = 2;
static constexpr rocfft_transform_type rocfft_transform_type_real_inverse = 3;
typedef int rocfft_precision;
static constexpr rocfft_precision rocfft_precision_single = 0;
inline rocfft_status rocfft_setup() { return 0; }
inline rocfft_status rocfft_plan_create(rocfft_plan*, rocfft_result_placement, rocfft_transform_type, rocfft_precision, size_t, const size_t*, size_t, const void*) { return 0; }
inline rocfft_status rocfft_plan_destroy(rocfft_plan) { return 0; }
inline rocfft_status rocfft_execution_info_create(rocfft_execution_info*) { return 0; }
inline rocfft_status rocfft_execution_info_destroy(rocfft_execution_info) { return 0; }
inline rocfft_status rocfft_plan_get_work_buffer_size(rocfft_plan, size_t*) { return 0; }
inline rocfft_status rocfft_execution_info_set_work_buffer(rocfft_execution_info, void*, size_t) { return 0; }
inline rocfft_status rocfft_execute(rocfft_plan, void**, void**, rocfft_execution_info) { return 0; }
EOF

cat > "$MOCK_INC/hip/hip_runtime.h" <<'EOF'
#pragma once
#include <cstddef>
#include <cstdint>
#include <cmath>

#define __global__
#define __device__
#define __host__
#define __shared__ static
#define __forceinline__ inline
#define __restrict__ __restrict

struct dim3 {
    uint32_t x, y, z;
    dim3(uint32_t x_ = 1, uint32_t y_ = 1, uint32_t z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct uint3 { uint32_t x, y, z; };
extern uint3 blockIdx, blockDim, threadIdx, gridDim;
static constexpr int warpSize = 32;

inline void __syncthreads() {}
inline uint64_t __ballot(int pred) { return static_cast<uint64_t>(pred != 0); }
inline uint32_t __popc(uint32_t x) { return static_cast<uint32_t>(__builtin_popcount(x)); }
inline uint32_t __brev(uint32_t x) { return x; }
inline int __ffs(int x) { return __builtin_ffs(x); }
inline uint32_t __shfl(uint32_t val, int) { return val; }
inline void sincosf(float a, float* s, float* c) { *s = sinf(a); *c = cosf(a); }

template <typename T> inline T atomicAdd(T* addr, T val) { T old = *addr; *addr += val; return old; }

typedef int hipError_t;
static constexpr hipError_t hipSuccess = 0;
static constexpr hipError_t hipErrorMemoryAllocation = 2;
typedef int hipMemcpyKind;
static constexpr hipMemcpyKind hipMemcpyHostToDevice = 1;
static constexpr hipMemcpyKind hipMemcpyDeviceToHost = 2;

struct hipDeviceProp_t { char name[256]; char gcnArchName[256]; };
inline const char* hipGetErrorString(hipError_t) { return "mock"; }
inline hipError_t hipGetDeviceCount(int*) { return 0; }
inline hipError_t hipSetDevice(int) { return 0; }
inline hipError_t hipGetDeviceProperties(hipDeviceProp_t*, int) { return 0; }
inline hipError_t hipMemGetInfo(size_t*, size_t*) { return 0; }
inline hipError_t hipMalloc(void**, size_t) { return 0; }
template <typename T> inline hipError_t hipMalloc(T** p, size_t s) { return hipMalloc(reinterpret_cast<void**>(p), s); }
inline hipError_t hipFree(void*) { return 0; }
typedef void* hipStream_t;
inline hipError_t hipMemset(void*, int, size_t) { return 0; }
inline hipError_t hipMemsetAsync(void*, int, size_t, hipStream_t = nullptr) { return 0; }
inline hipError_t hipMemcpy(void*, const void*, size_t, hipMemcpyKind) { return 0; }
inline hipError_t hipDeviceSynchronize() { return 0; }
inline hipError_t hipGetLastError() { return 0; }

#define hipLaunchKernelGGL(kernel, grid, block, shmem, stream, ...) \
    do { (void)(grid); (void)(block); (void)(shmem); (void)(stream); kernel(__VA_ARGS__); } while (0)
EOF

echo "[2/4] Type-checking ALL __global__ GPU kernels (pure-HIP FFT path) with clang++ -Wall -Wextra -Werror..."
clang++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror \
    -x c++ \
    -I"$MOCK_INC" \
    -I"$ROOT_DIR/crates/nef-rocm/kernels" \
    "$ROOT_DIR/crates/nef-rocm/kernels/runtime_api.hip"

echo "[3/4] Type-checking ALL __global__ GPU kernels (rocFFT path) with clang++ -Wall -Wextra -Werror..."
clang++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror \
    -DNEF_HAVE_ROCFFT \
    -x c++ \
    -I"$MOCK_INC" \
    -I"$ROOT_DIR/crates/nef-rocm/kernels" \
    "$ROOT_DIR/crates/nef-rocm/kernels/runtime_api.hip"

echo "[4/4] Building CPU-sim shared library for live Rust FFI & numerical parity testing..."
clang++ -std=c++17 -O2 -Wall -Wextra -Werror -shared -fPIC \
    -DNEF_HIP_CPU_SIM \
    -x c++ \
    -I"$ROOT_DIR/crates/nef-rocm/kernels" \
    "$ROOT_DIR/crates/nef-rocm/kernels/runtime_api.hip" \
    -o "$OUT_DIR/libnef_rocm_kernels_cpusim.dylib"

echo "SUCCESS: Both GPU kernel syntax check and CPU-sim shared library built cleanly!"
