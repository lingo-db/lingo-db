#ifndef LINGODB_RUNTIME_GPU_GPU_RT_COMPAT_H
#define LINGODB_RUNTIME_GPU_GPU_RT_COMPAT_H
//===----------------------------------------------------------------------===//
// CUDA -> HIP source-compatibility shim.
//
// The GPU runtime sources (the *.cu / *.cuh files under runtime/GPU/CUDA) were
// originally written against the CUDA runtime API. On the AMD/ROCm target we
// compile them as HIP. HIP is ~source compatible with CUDA but uses hip*
// spellings, so this header includes the HIP runtime and aliases the (curated)
// set of cuda* symbols actually used in this codebase to their hip* equivalents.
//
// Include this instead of <cuda_runtime.h>. On a real CUDA toolchain it simply
// forwards to <cuda_runtime.h> so the sources still build for NVIDIA.
//===----------------------------------------------------------------------===//

// This repo targets AMD/ROCm, so HIP is the default for every GPU translation
// unit -- both the hipcc device compiles of the *.cu sources and the plain host
// C++ TUs (DeviceRTWrapperCUDA.cpp, ...) that include the device struct headers for
// their definitions. Define LINGODB_GPU_CUDA to build against a real CUDA
// toolkit instead.
#if !defined(LINGODB_GPU_CUDA)
// hip_runtime.h requires a platform to be selected; when this header is pulled
// into a plain host C++ TU (not compiled with hipcc) neither is set yet.
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif
#include <hip/hip_runtime.h>

// ---- types -------------------------------------------------------------
#define cudaError_t hipError_t
#define cudaStream_t hipStream_t
#define cudaEvent_t hipEvent_t
#define cudaMemPool_t hipMemPool_t
#define cudaMemPoolProps hipMemPoolProps

// ---- status / flags / enum values --------------------------------------
#define cudaSuccess hipSuccess
#define cudaErrorMemoryAllocation hipErrorOutOfMemory
#define cudaEventBlockingSync hipEventBlockingSync
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaHostRegisterDefault hipHostRegisterDefault
#define cudaHostRegisterReadOnly hipHostRegisterReadOnly
#define cudaHostAllocMapped hipHostMallocMapped
#define cudaLimitMallocHeapSize hipLimitMallocHeapSize
#define cudaMemAllocationTypePinned hipMemAllocationTypePinned
#define cudaMemHandleTypePosixFileDescriptor hipMemHandleTypePosixFileDescriptor
#define cudaMemLocationTypeDevice hipMemLocationTypeDevice
#define cudaMemPoolAttrReleaseThreshold hipMemPoolAttrReleaseThreshold
#define cudaMemPoolAttrReservedMemCurrent hipMemPoolAttrReservedMemCurrent
#define cudaMemPoolAttrUsedMemCurrent hipMemPoolAttrUsedMemCurrent

// ---- device attribute enum values --------------------------------------
#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrComputeCapabilityMinor hipDeviceAttributeComputeCapabilityMinor
#define cudaDevAttrL2CacheSize hipDeviceAttributeL2CacheSize
#define cudaDevAttrMaxBlocksPerMultiprocessor hipDeviceAttributeMaxBlocksPerMultiProcessor
#define cudaDevAttrMaxSharedMemoryPerBlock hipDeviceAttributeMaxSharedMemoryPerBlock
#define cudaDevAttrMaxThreadsPerMultiProcessor hipDeviceAttributeMaxThreadsPerMultiProcessor
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrWarpSize hipDeviceAttributeWarpSize

// ---- runtime API functions ---------------------------------------------
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDeviceSetLimit hipDeviceSetLimit
#define cudaDeviceSetMemPool hipDeviceSetMemPool
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventRecord hipEventRecord
#define cudaFree hipFree
#define cudaFreeAsync hipFreeAsync
#define cudaGetDevice hipGetDevice
#define cudaGetErrorString hipGetErrorString
#define cudaGetLastError hipGetLastError
// hipHostMalloc is HIP's spelling of cudaHostAlloc (same flags); both have a
// templated C++ overload, so `&p` for a typed p** needs no cast at the call site.
#define cudaHostAlloc hipHostMalloc
#define cudaHostGetDevicePointer hipHostGetDevicePointer
#define cudaHostRegister hipHostRegister
#define cudaLaunchCooperativeKernel hipLaunchCooperativeKernel
#define cudaMalloc hipMalloc
#define cudaMallocAsync hipMallocAsync
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemPoolCreate hipMemPoolCreate
#define cudaMemPoolDestroy hipMemPoolDestroy
#define cudaMemPoolGetAttribute hipMemPoolGetAttribute
#define cudaMemPoolSetAttribute hipMemPoolSetAttribute
#define cudaMemPoolTrimTo hipMemPoolTrimTo
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaStreamCreate hipStreamCreate
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize

// hipGetSymbolAddress needs the HIP_SYMBOL() wrapper around the __device__
// global on AMD, so this one is a function-like macro rather than a rename.
#define cudaGetSymbolAddress(ptr, sym) hipGetSymbolAddress((ptr), HIP_SYMBOL(sym))

// ---- device-side intrinsics --------------------------------------------
// CUDA exposes block-scoped atomic variants (atomicAdd_block, ...). HIP/ROCm
// has no such spelling; map them to the device-scoped atomics, which are a
// strictly stronger ordering (correct, just not block-local-cheap).
#define atomicAdd_block atomicAdd
#define atomicCAS_block atomicCAS
#define atomicExch_block atomicExch
#define atomicOr_block atomicOr
#define atomicAnd_block atomicAnd
// CUDA's __trap() device abort -> compiler builtin trap on AMD.
#ifndef __trap
#define __trap() __builtin_trap()
#endif

// ---- wavefront / warp width --------------------------------------------
// A CDNA wavefront is 64 lanes, so every lane mask is 64 bit and the popcount /
// find-first-set intrinsics must be the `ll` variants. `warpSize` itself is a
// non-constexpr builtin variable in HIP, so anything that needs a COMPILE-TIME
// width (shared-array sizing) has to use LINGODB_WAVE_LANES instead.
#define LINGODB_WAVE_LANES 64
#define LINGODB_FULL_LANE_MASK 0xffffffffffffffffULL

// Ballot over the CURRENTLY ACTIVE lanes -- the wave-uniform gate the try-retry
// loops spin on. HIP's plain __ballot is exactly that (64-bit, active lanes).
#define LINGODB_ACTIVE_BALLOT(pred) ((unsigned long long) __ballot(pred))
// Ballot over EVERY lane of the wave, for code all lanes reach (no early return above it): lanes
// execute in lock-step on AMD, so there the active lanes are all lanes again after a branch rejoins.
#define LINGODB_FULL_BALLOT(pred) ((unsigned long long) __ballot(pred))

#else // LINGODB_GPU_CUDA
#include <cuda_runtime.h>
#define LINGODB_WAVE_LANES 32
#define LINGODB_FULL_LANE_MASK 0xffffffffULL

// CUDA's __ballot (no _sync) is the deprecated pre-Volta intrinsic: it lowers to
// `vote.ballot.b32`, which ptxas REJECTS for sm_70 and above ("Instruction 'vote'
// without '.sync' is not supported"). The Volta+ equivalent of HIP's active-lane
// ballot is __ballot_sync over __activemask().
#define LINGODB_ACTIVE_BALLOT(pred) ((unsigned long long) __ballot_sync(__activemask(), (pred)))
// Ballot over EVERY lane of the warp, for code all lanes reach (no early return above it). NVIDIA
// does not guarantee that lanes have reconverged after a branch, so __activemask() may be a subset
// there; the full mask makes the lanes wait for each other. Needs block sizes that are a multiple
// of the warp width.
#define LINGODB_FULL_BALLOT(pred) ((unsigned long long) __ballot_sync(0xffffffffu, (pred)))
#endif

// ---- device-runtime interface pin --------------------------------------
// Marks the `_mlir_ciface_*` device runtime entry points in RTDeviceFuncsIface.cu.
// Nothing in their own translation unit calls them -- only the JIT-generated
// kernel does, after the MLIR serializer links RTDeviceFuncs.bc into the kernel
// module -- so on AMD they need an `used` pin to survive the per-TU device
// compile. That pin is then dropped again after llvm-link by strip_llvm_used.sh,
// so the serializer's globalDCE keeps only what each query actually calls.
//
// On NVIDIA the pin must NOT be applied. These are external-linkage __device__
// functions, which clang emits regardless, so the pin buys nothing -- but it
// survives into the linked bitcode's `llvm.compiler.used` and makes globalDCE a
// no-op, forcing all ~77 runtime functions through O1 + NVPTX isel + ptxas in
// EVERY gpu.module. Measured on TPC-H Q6 / SF10: 275ms -> 82ms total compile
// time (device serialization 213ms -> 26ms) with the pin gone.
//
// The four device globals the host resolves via cuModuleGetGlobal (bufferSpace,
// globalAllocator, globalBatchId, bloomMasks) are NOT affected: clang pins those
// on its own because they are host-addressable, so they stay in
// llvm.compiler.used on both targets and survive DCE.
#if defined(LINGODB_GPU_CUDA)
#define LINGODB_DEVICE_RT_KEEP
#else
#define LINGODB_DEVICE_RT_KEEP __attribute__((used))
#endif

// ---- device-runtime no-inline barrier -----------------------------------
// Companion to LINGODB_DEVICE_RT_KEEP: both attributes were introduced together
// by the AMD wave64 / CDNA lock-step work for LINGODB_WAVE_SERIAL, and both are
// AMD-only concerns. The CUDA path carried neither for the whole history before
// that commit.
//
// Keeping `noinline` on the NVIDIA path is actively harmful once the runtime is
// DCE'd: `_mlir_ciface_StealBatch` and the mergeThread*/mergeWarp* chain each
// contain a __syncthreads(), and leaving BOTH as non-inlinable calls in a small
// (post-DCE) module makes ptxas at -O>=1 emit code that deadlocks the block
// barrier -- the kernel spins forever at 100% GPU. Verified by isolation: keeping
// noinline on only the StealBatch group, or only the merge group, runs fine;
// keeping it on both hangs; ptxas -O0 hides it. Inlining either side restores a
// barrier structure ptxas handles, which is what NVIDIA always did before.
#if defined(LINGODB_GPU_CUDA)
#define LINGODB_DEVICE_RT_NOINLINE
#else
#define LINGODB_DEVICE_RT_NOINLINE __attribute__((noinline))
#endif

#endif // LINGODB_RUNTIME_GPU_GPU_RT_COMPAT_H
