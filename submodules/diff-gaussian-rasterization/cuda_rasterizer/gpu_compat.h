#pragma once

#include <cstdint>

#if defined(__HIP__)
#include <hip/hip_runtime.h>
#include <hip/hip_cooperative_groups.h>
#include <hipcub/device/device_radix_sort.hpp>
#include <hipcub/device/device_scan.hpp>

namespace cub = hipcub;
inline constexpr auto cudaDeviceSynchronize = hipDeviceSynchronize;
inline constexpr auto cudaGetErrorString = hipGetErrorString;
inline constexpr auto cudaMemcpy = hipMemcpy;
inline constexpr auto cudaMemset = hipMemset;
inline constexpr auto cudaMemcpyDeviceToHost = hipMemcpyDeviceToHost;
inline constexpr auto cudaSuccess = hipSuccess;

#define DGR_TRAP() __builtin_trap()
#else
#include <cuda.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cooperative_groups.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#define DGR_TRAP() __trap()
#define GLM_FORCE_CUDA
#endif

namespace cg = cooperative_groups;

// Both HIP passes must select the same semantic kernel. Only wave reduction needs the intrinsics.
#if defined(__HIP__) && defined(__HIP_PLATFORM_AMD__) && !defined(DGR_DISABLE_WAVE_REDUCTION)
#  define DGR_SMALL_SEMANTIC_BUFFER
#  if defined(__AMDGCN__) && defined(__has_builtin)
#    if __has_builtin(__builtin_amdgcn_wave_reduce_max_u32) && \
        __has_builtin(__builtin_amdgcn_wave_reduce_fadd_f32) && \
        __has_builtin(__builtin_amdgcn_readfirstlane)
#      define DGR_WAVE_REDUCTION
#    endif
#  endif
#endif

namespace wave
{
#ifdef DGR_WAVE_REDUCTION
constexpr bool enabled = true;

__device__ __forceinline__ int replayLimit(int last, int)
{
	return __builtin_amdgcn_wave_reduce_max_u32(last, 0);
}

__device__ __forceinline__ float sum(float value)
{
	return __builtin_amdgcn_wave_reduce_fadd_f32(value, 0);
}

__device__ __forceinline__ bool isFirst(unsigned rank)
{
	return rank == __builtin_amdgcn_readfirstlane(rank);
}

// The rasterizer writes aligned FP32 gradients in coarse-grained device memory.
__device__ __forceinline__ void atomicAdd(float* dst, float value)
{
	unsafeAtomicAdd(dst, value);
}
#else
// Without wave intrinsics each pixel replays the tile and writes its own gradients.
constexpr bool enabled = false;
using ::atomicAdd;
__device__ __forceinline__ int replayLimit(int, int count) { return count; }
__device__ __forceinline__ float sum(float value) { return value; }
__device__ __forceinline__ bool isFirst(unsigned) { return true; }
#endif
}
