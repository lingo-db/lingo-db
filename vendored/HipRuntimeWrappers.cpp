//===- HipRuntimeWrappers.cpp - MLIR HIP API wrapper library --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// C wrappers around the HIP runtime/driver API exporting the same mgpu* symbols
// that MLIR's gpu-to-llvm lowering emits calls to. This is the AMD/ROCm port of
// vendored/CudaRuntimeWrappers.cpp: the driver API maps ~1:1 to HIP, so the
// bodies just call hip* equivalents. The lingodb-specific extensions
// (mgpu_set_allocator / mgpu_set_buffer_space / mgpu_set_launch_caps /
// mgpu_set_cooperative, the occupancy auto-sizing and launch-cap clamping in
// mgpuLaunchKernel, and the device-global setup in mgpuModuleLoad) are
// preserved verbatim.
//
//===----------------------------------------------------------------------===//

#include "mlir/ExecutionEngine/CRunnerUtils.h"

#include <stdio.h>

#include <hip/hip_runtime.h>
#include <iostream>
#include <chrono>
#include <map>
#include <tuple>
#include <unordered_map>
#include <mutex>

#define MLIR_HIP_WRAPPERS_EXPORT __attribute__((visibility("default")))

// AMD gfx90a (CDNA2) wavefronts are 64 lanes wide. The runtime device functions
// size their per-warp shared-memory slices for this width, so the host must
// scale the requested per-warp dynamic shared memory by the same factor.
static constexpr int kWarpSize = 64;

#define HIP_REPORT_IF_ERROR(expr)                                              \
  [](hipError_t result) {                                                      \
    if (result == hipSuccess)                                                  \
      return;                                                                  \
    const char *name = hipGetErrorName(result);                               \
    if (!name)                                                                 \
      name = "<unknown>";                                                      \
    fprintf(stderr, "'%s' failed with '%s'\n", #expr, name);                   \
  }(expr)

thread_local static int32_t defaultDevice = 0;

void* allocator = nullptr;
extern "C" MLIR_HIP_WRAPPERS_EXPORT void mgpu_set_allocator(void* alloc) {
   allocator = alloc;
}
void* bufferSpace = nullptr;
extern "C" MLIR_HIP_WRAPPERS_EXPORT void mgpu_set_buffer_space(void* alloc) {
   bufferSpace = alloc;
}
// Device-fixed launch caps. Persistent per-worker local state arrays are sized
// for these caps, so launches must never exceed them (otherwise a worker-id
// would index out of bounds). 0 == "unset, no clamp".
intptr_t launchMaxGrid = 0;
intptr_t launchMaxBlock = 0;
extern "C" MLIR_HIP_WRAPPERS_EXPORT void mgpu_set_launch_caps(intptr_t maxGrid, intptr_t maxBlock) {
   launchMaxGrid = maxGrid;
   launchMaxBlock = maxBlock;
}
// When set, the NEXT kernel launch(es) use the cooperative launch entry point so
// the kernel may call cooperative_groups::this_grid().sync() (used by the
// work-efficient device sort). Set to 1 right before the launch and back to 0
// right after, on the same host thread, so it scopes to exactly that launch.
int g_launchCooperative = 0;
extern "C" MLIR_HIP_WRAPPERS_EXPORT void mgpu_set_cooperative(int on) { g_launchCooperative = on; }

const char* kDebugEnvironmentVariable = "MLIR_HIP_DEBUG";

bool isDebugEnabled() {
   static bool isInitialized = false;
   static bool isEnabled = false;
   if (!isInitialized) {
      isEnabled = getenv(kDebugEnvironmentVariable) != nullptr;
      isInitialized = true;
   }
   return isEnabled;
}

#define debug_print(fmt, ...)                                                  \
  do {                                                                         \
    if (isDebugEnabled())                                                      \
      fprintf(stderr, "%s:%d:%s(): " fmt, "HipRuntimeWrappers.cpp", __LINE__,  \
              __func__, __VA_ARGS__);                                          \
  } while (0)

// Returns default hipDevice_t
static hipDevice_t getDefaultHipDevice() {
   hipDevice_t device;
   HIP_REPORT_IF_ERROR(hipDeviceGet(&device, /*ordinal=*/defaultDevice));
   return device;
}

// Make the primary context of the current default device current for the
// duration of the instance and restore the previous context on destruction.
class ScopedContext {
   public:
   ScopedContext() {
      static hipCtx_t context = [] {
         HIP_REPORT_IF_ERROR(hipInit(/*flags=*/0));
         hipCtx_t ctx;
         HIP_REPORT_IF_ERROR(hipDevicePrimaryCtxRetain(&ctx, getDefaultHipDevice()));
         return ctx;
      }();
      HIP_REPORT_IF_ERROR(hipCtxPushCurrent(context));
   }
   ~ScopedContext() { HIP_REPORT_IF_ERROR(hipCtxPopCurrent(nullptr)); }
};

// (Re)apply the per-launch device-global setup for a (freshly or previously) loaded module.
// This runs on EVERY mgpuModuleLoad call -- including cache hits -- because globalBatchId must
// be zeroed before every launch (HIP does not re-initialize a cached module's __device__ globals
// the way a fresh CUDA module load would). The hipModuleGetGlobal lookups + tiny memcpys are
// ~microseconds, negligible next to the ~ms code-object load they let us cache away.
static void setupModuleGlobals(hipModule_t module) {
   // globalAllocator / bufferSpace are device globals referenced only by some runtime functions.
   // The JIT kernel module DCE-strips every runtime function (and the globals they pull in) a given
   // query does not call, so a query that never touches the bump allocator / per-block scratch will
   // not have these symbols. Initialize them best-effort: absent symbol => nothing uses it.
   hipDeviceptr_t p_allocator;
   size_t bytes = 0;
   if (hipModuleGetGlobal(&p_allocator, &bytes, module, "globalAllocator") == hipSuccess) {
      HIP_REPORT_IF_ERROR(hipMemcpyHtoD(p_allocator, &allocator, bytes));
   } else {
      (void) hipGetLastError(); // best-effort lookup: clear the "symbol not found" so it can't leak
   }
   hipDeviceptr_t p_bufferSpace;
   if (hipModuleGetGlobal(&p_bufferSpace, &bytes, module, "bufferSpace") == hipSuccess) {
      HIP_REPORT_IF_ERROR(hipMemcpyHtoD(p_bufferSpace, &bufferSpace, bytes));
   } else {
      (void) hipGetLastError();
   }
   // Zero the work-stealing batch counter before every launch. On CUDA a module (re)load
   // re-initializes __device__ globals to their static value (globalBatchId = 0); HIP does not,
   // so the merge kernel would otherwise inherit the scan kernel's leftover counter and its
   // StealBatch loop would never terminate. (best-effort: absent in modules without work-stealing).
   hipDeviceptr_t p_batchId;
   size_t batchBytes = 0;
   if (hipModuleGetGlobal(&p_batchId, &batchBytes, module, "globalBatchId") == hipSuccess) {
      int32_t zero = 0;
      HIP_REPORT_IF_ERROR(hipMemcpyHtoD(p_batchId, &zero, batchBytes));
   } else {
      (void) hipGetLastError();
   }
   // NOTE: each best-effort lookup above clears its OWN hipErrorNotFound. This matters because a
   // missing device global is expected (the JIT module DCE-strips unused runtime globals), is not an
   // execution error, but DOES set the HIP last-error. If left sticky it leaks past this query: it
   // was previously masked only because the result-gather alloc path scrubs the last-error, so an
   // empty result (no gather) carried it into the next query's between-query barrier, which then
   // aborted with a bogus "named symbol not found" at an unrelated cudaGetLastError() check.
}

// Cache of loaded modules keyed by the embedded code-object blob pointer (the @GPU_MODULE_N_bin_cst
// global address, stable within a JIT'd query). hipModuleLoadData is a ~16ms fixed driver cost, so
// loading each query's modules up front (mgpuGpuPreloadModules, before the timed execution) and
// returning the cached handle on the in-execution launch keeps that cost off the kernel critical
// path. Entries are released at the next query boundary (mgpuModuleCacheReset).
static std::unordered_map<const void*, hipModule_t> g_moduleCache;
static std::mutex g_moduleCacheMutex;
// The occupancy search of an auto-sized launch (maxPotentialBlockSize) is a pure function of
// (kernel, per-warp shared memory, block limit) but costs up to 16 driver queries: cached, as the
// CUDA wrapper caches cuOccupancyMaxPotentialBlockSize. Function handles die with their module, so
// mgpuModuleCacheReset clears it.
static std::map<std::tuple<const void*, size_t, int>, std::pair<int, int>> g_occCache;
static std::mutex g_occMutex;

extern "C" MLIR_HIP_WRAPPERS_EXPORT hipModule_t
mgpuModuleLoad(void* data, size_t gpuBlobSize) {
   ScopedContext scopedContext;
   hipModule_t module = nullptr;
   {
      std::lock_guard<std::mutex> lock(g_moduleCacheMutex);
      auto it = g_moduleCache.find(data);
      if (it != g_moduleCache.end()) module = it->second;
   }
   if (!module) {
      if (const char* path = getenv("LINGODB_GPU_DUMP_COBJ")) {
         FILE* f = fopen(path, "wb");
         if (f) { fwrite(data, 1, gpuBlobSize, f); fclose(f); fprintf(stderr, "[gpu] dumped %zu-byte code object to %s\n", gpuBlobSize, path); }
      }
      static const bool loadTiming = getenv("LINGODB_GPU_LAUNCH_TIMING") != nullptr;
      std::chrono::high_resolution_clock::time_point t_ld0;
      if (loadTiming) t_ld0 = std::chrono::high_resolution_clock::now();
      HIP_REPORT_IF_ERROR(hipModuleLoadData(&module, data));
      if (loadTiming) {
         auto t_ld1 = std::chrono::high_resolution_clock::now();
         fprintf(stderr, "[module-load] hipModuleLoadData(%zu bytes) = %.1f ms\n", gpuBlobSize,
                 std::chrono::duration_cast<std::chrono::nanoseconds>(t_ld1 - t_ld0).count() / 1.0e6);
      }
      std::lock_guard<std::mutex> lock(g_moduleCacheMutex);
      g_moduleCache[data] = module;
   }
   // Always (re)apply the per-launch globals -- this call may be the actual launch even on a hit.
   setupModuleGlobals(module);
   return module;
}

// Preload (and cache) every code object a query will launch, before the timed execution begins, so
// the in-execution mgpuModuleLoad calls hit the cache. The generated __lingodb_gpu_preload calls
// mgpuModuleLoad on each @GPU_MODULE_N_bin_cst blob -> populates g_moduleCache.

// Release all cached modules. Called at the query boundary (after the device is synced) so a
// long-running session does not accumulate code objects across queries.
extern "C" MLIR_HIP_WRAPPERS_EXPORT void mgpuModuleCacheReset() {
   std::lock_guard<std::mutex> lock(g_moduleCacheMutex);
   for (auto& [data, module] : g_moduleCache) {
      hipModuleUnload(module);
   }
   g_moduleCache.clear();
   std::lock_guard<std::mutex> occLock(g_occMutex);
   g_occCache.clear();
}

extern "C" MLIR_HIP_WRAPPERS_EXPORT hipModule_t mgpuModuleLoadJIT(void* data,
                                                                  int /*optLevel*/) {
   ScopedContext scopedContext;
   hipModule_t module = nullptr;
   HIP_REPORT_IF_ERROR(hipModuleLoadData(&module, data));
   return module;
}

extern "C" MLIR_HIP_WRAPPERS_EXPORT void mgpuModuleUnload(hipModule_t /*module*/) {
   // No-op: modules are owned by g_moduleCache (loaded once per query, reused across the query's
   // launches, released by mgpuModuleCacheReset at the next query boundary). Unloading here would
   // evict a module that a later launch in the same query (or this query's other launch sites)
   // still references, forcing a costly reload back onto the critical path.
}

extern "C" MLIR_HIP_WRAPPERS_EXPORT hipFunction_t
mgpuModuleGetFunction(hipModule_t module, const char* name) {
   hipFunction_t function = nullptr;
   HIP_REPORT_IF_ERROR(hipModuleGetFunction(&function, module, name));
   return function;
}

// The wrapper uses intptr_t instead of HIP's unsigned int to match the type of
// MLIR's index type. This avoids the need for casts in the generated MLIR code.
size_t perWarp = 0;

// Reproduce CUDA's cuOccupancyMaxPotentialBlockSize with the per-block dynamic
// shared memory scaling as a function of block size (perWarp bytes per warp).
// HIP only exposes the fixed-smem occupancy query, so search block sizes and
// pick the one maximizing resident warps, returning the device-wide min grid.
// blockLimit 0: no limit.
static void maxPotentialBlockSize(hipFunction_t function, int blockLimit, int* minGridSize, int* blockSize) {
   int smCount = 0;
   HIP_REPORT_IF_ERROR(hipDeviceGetAttribute(&smCount, hipDeviceAttributeMultiprocessorCount, defaultDevice));
   // Never pick a block larger than the kernel's compiled-in flat-workgroup cap
   // (amdgpu-flat-work-group-size / __launch_bounds__): the AMDGPU ROCDL lowering
   // stamps a MAX_THREADS_PER_BLOCK on every JIT kernel (256 by default), and a
   // launch above it is rejected with hipErrorLaunchFailure -- which the occupancy
   // query below does NOT catch (it happily reports occupancy for an illegal bs).
   int maxThreads = 1024;
   if (hipFuncGetAttribute(&maxThreads, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, function) != hipSuccess || maxThreads <= 0)
      maxThreads = 1024;
   int upper = maxThreads < 1024 ? maxThreads : 1024;
   if (blockLimit > 0 && blockLimit < upper) upper = blockLimit;
   int bestBlock = kWarpSize;
   int bestActiveWarps = 0;
   int bestBlocksPerSM = 1;
   for (int bs = kWarpSize; bs <= upper; bs += kWarpSize) {
      size_t dynSmem = perWarp * (bs / kWarpSize);
      int numBlocks = 0;
      if (hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, function, bs, dynSmem) != hipSuccess)
         continue;
      int activeWarps = numBlocks * (bs / kWarpSize);
      // Prefer the LARGEST block among ties in occupancy (>= keeps the last/largest, since bs ascends).
      // Register-light kernels reach full occupancy (max resident warps) across a whole range of block
      // sizes; occupancy alone can't choose, and the old `>` kept the SMALLEST tied block -> the most
      // resident blocks per CU. For a kernel that serializes on a single global lock (the SimpleState
      // merge) that is pessimal: block count == lock contenders. Fewer, fatter blocks at identical
      // occupancy is strictly better there and neutral for throughput-bound kernels.
      if (activeWarps >= bestActiveWarps) {
         bestActiveWarps = activeWarps;
         bestBlock = bs;
         bestBlocksPerSM = numBlocks > 0 ? numBlocks : 1;
      }
   }
   *blockSize = bestBlock;
   *minGridSize = bestBlocksPerSM * (smCount > 0 ? smCount : 1);
}

// Returns (minGridSize, blockSize) of an auto-sized launch; blockLimit 0: no limit.
static std::pair<int, int> occupancyFor(hipFunction_t function, size_t perWarpSmem, int blockLimit) {
   const auto key = std::make_tuple(static_cast<const void*>(function), perWarpSmem, blockLimit);
   // Held across the search: it reads the global perWarp.
   std::lock_guard<std::mutex> lock(g_occMutex);
   auto it = g_occCache.find(key);
   if (it != g_occCache.end()) return it->second;
   int minGridSize = 0, blockSize = 0;
   perWarp = perWarpSmem;
   maxPotentialBlockSize(function, blockLimit, &minGridSize, &blockSize);
   g_occCache[key] = {minGridSize, blockSize};
   return {minGridSize, blockSize};
}

extern "C" MLIR_HIP_WRAPPERS_EXPORT void
mgpuLaunchKernel(hipFunction_t function, intptr_t gridX, intptr_t gridY,
                 intptr_t gridZ, intptr_t blockX, intptr_t blockY,
                 intptr_t blockZ, int32_t smem, hipStream_t stream, void** params,
                 void** extra, size_t /*paramsCount*/) {
   ScopedContext scopedContext;
   static const bool launchTiming0 = getenv("LINGODB_GPU_LAUNCH_TIMING") != nullptr;
   std::chrono::high_resolution_clock::time_point t_fn0, t_autosize;
   if (launchTiming0) t_fn0 = std::chrono::high_resolution_clock::now();
   const bool wasAutoSized = (gridX == -1 || blockX == -1);
   if (gridX == -1) {
      // A given block (> 0) limits the auto-sized one (a warp-local merge passes one wavefront, to
      // avoid cross-warp __syncthreads/fences).
      const auto [minGridSize, blockSize] = occupancyFor(function, smem, blockX > 0 ? static_cast<int>(blockX) : 0);
      smem = smem * (blockSize / kWarpSize);
      blockX = blockSize;
      gridX = minGridSize;
   } else if (blockX == -1) {
      // Block-only auto-size: keep the caller's grid but let occupancy pick the
      // largest block that fits this kernel's register/LDS footprint.
      const auto [minGridSize, blockSize] = occupancyFor(function, smem, 0);
      (void) minGridSize;
      smem = smem * (blockSize / kWarpSize);
      blockX = blockSize;
   }
   // Clamp to the device-fixed caps the persistent local-state arrays are sized for.
   if (launchMaxGrid > 0 && gridX > launchMaxGrid) {
      gridX = launchMaxGrid;
   }
   if (launchMaxBlock > 0 && blockX > launchMaxBlock) {
      blockX = launchMaxBlock;
   }
   if (smem > 0) {
      // The device limit does not change: query it once, not on every launch.
      static const int32_t maxShmem = [] {
         int32_t v = 0;
         HIP_REPORT_IF_ERROR(hipDeviceGetAttribute(&v, hipDeviceAttributeMaxSharedMemoryPerBlock, defaultDevice));
         return v;
      }();
      if (maxShmem < smem) {
         fprintf(stderr,
                 "Requested shared memory (%d bytes) is larger than maximum allowed "
                 "shared memory (%d bytes) for this device\n",
                 smem, maxShmem);
      }
   }
   debug_print("Launching kernel, grid=%ld,%ld,%ld, "
               "threads: %ld, %ld, %ld, "
               "smem: %d bytes\n",
               gridX, gridY, gridZ, blockX, blockY, blockZ, smem);
   // Per-launch timing diagnostic: split auto-sizing (occupancy queries) from the
   // launch-call latency from the actual GPU execution (immediate stream sync). Gated
   // on LINGODB_GPU_LAUNCH_TIMING; the extra sync only happens in measurement mode.
   const bool launchTiming = launchTiming0;
   std::chrono::high_resolution_clock::time_point t_launch0;
   if (launchTiming) { t_autosize = std::chrono::high_resolution_clock::now(); t_launch0 = t_autosize; }
   hipError_t launchRes;
   if (g_launchCooperative) {
      static const bool coopDebug = getenv("LINGODB_GPU_COOP_DBG") != nullptr;
      if (coopDebug) {
         int nb = -1;
         hipError_t oe = hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&nb, function, blockX, smem);
         int cu = 0; hipDeviceGetAttribute(&cu, hipDeviceAttributeMultiprocessorCount, defaultDevice);
         int shared = -1, nreg = -1, maxt = -1, lmem = -1, cmem = -1;
         hipFuncGetAttribute(&shared, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, function);
         hipFuncGetAttribute(&nreg,   HIP_FUNC_ATTRIBUTE_NUM_REGS, function);
         hipFuncGetAttribute(&maxt,   HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, function);
         hipFuncGetAttribute(&lmem,   HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, function);
         hipFuncGetAttribute(&cmem,   HIP_FUNC_ATTRIBUTE_CONST_SIZE_BYTES, function);
         fprintf(stderr, "[coop-dbg] occ=%s maxActiveBlocksPerCU=%d CUs=%d coopMaxGrid=%d requestedGrid=%ld block=%ld smem=%d | sharedStatic=%d numRegs=%d maxThreads=%d localBytes=%d constBytes=%d\n",
                 hipGetErrorName(oe), nb, cu, nb * cu, gridX, blockX, smem, shared, nreg, maxt, lmem, cmem);
      }
      launchRes = hipModuleLaunchCooperativeKernel(function, gridX, gridY, gridZ, blockX, blockY, blockZ, smem, stream, params);
   } else {
      launchRes = hipModuleLaunchKernel(function, gridX, gridY, gridZ, blockX, blockY, blockZ, smem, stream, params, extra);
   }
   if (launchTiming && launchRes == hipSuccess) {
      auto t_launch1 = std::chrono::high_resolution_clock::now();
      hipStreamSynchronize(stream);
      auto t_sync1 = std::chrono::high_resolution_clock::now();
      static int ktid = 0;
      double autosize_us = std::chrono::duration_cast<std::chrono::nanoseconds>(t_autosize - t_fn0).count() / 1000.0;
      double launch_us = std::chrono::duration_cast<std::chrono::nanoseconds>(t_launch1 - t_launch0).count() / 1000.0;
      double gpu_us = std::chrono::duration_cast<std::chrono::nanoseconds>(t_sync1 - t_launch1).count() / 1000.0;
      fprintf(stderr, "[launch-timing] kern#%d grid=%ld block=%ld smem=%d autosized=%d | autosize=%.1f us  launch_call=%.1f us  gpu_exec=%.1f us\n",
              ktid++, gridX, blockX, smem, (int) wasAutoSized, autosize_us, launch_us, gpu_us);
   }
   static const bool syncEach = getenv("LINGODB_GPU_SYNC_EACH") != nullptr;
   if (launchRes == hipSuccess && syncEach) {
      static int kn = 0;
      fprintf(stderr, "[sync] waiting on kernel #%d (grid=%ld block=%ld)...\n", kn, gridX, blockX);
      hipError_t se = hipStreamSynchronize(stream);
      fprintf(stderr, "[sync] kernel #%d -> %s\n", kn, hipGetErrorString(se));
      kn++;
   }
   if (launchRes != hipSuccess) {
      const char* name = hipGetErrorName(launchRes);
      fprintf(stderr, "FATAL: %s failed with '%s' (grid=%ld,%ld,%ld block=%ld,%ld,%ld smem=%d)\n",
              g_launchCooperative ? "hipModuleLaunchCooperativeKernel" : "hipModuleLaunchKernel",
              name ? name : "<unknown>", gridX, gridY, gridZ, blockX, blockY, blockZ, smem);
      abort();
   }
}

extern "C" MLIR_HIP_WRAPPERS_EXPORT hipStream_t mgpuStreamCreate() {
   ScopedContext scopedContext;
   hipStream_t stream = nullptr;
   HIP_REPORT_IF_ERROR(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
   return stream;
}

extern "C" MLIR_HIP_WRAPPERS_EXPORT void mgpuStreamDestroy(hipStream_t stream) {
   HIP_REPORT_IF_ERROR(hipStreamDestroy(stream));
}

extern "C" MLIR_HIP_WRAPPERS_EXPORT void mgpuStreamSynchronize(hipStream_t stream) {
   HIP_REPORT_IF_ERROR(hipStreamSynchronize(stream));
}

extern "C" MLIR_HIP_WRAPPERS_EXPORT void mgpuStreamWaitEvent(hipStream_t stream,
                                                             hipEvent_t event) {
   HIP_REPORT_IF_ERROR(hipStreamWaitEvent(stream, event, /*flags=*/0));
}

extern "C" MLIR_HIP_WRAPPERS_EXPORT hipEvent_t mgpuEventCreate() {
   ScopedContext scopedContext;
   hipEvent_t event = nullptr;
   HIP_REPORT_IF_ERROR(hipEventCreateWithFlags(&event, hipEventDisableTiming));
   return event;
}

extern "C" MLIR_HIP_WRAPPERS_EXPORT void mgpuEventDestroy(hipEvent_t event) {
   HIP_REPORT_IF_ERROR(hipEventDestroy(event));
}

extern "C" MLIR_HIP_WRAPPERS_EXPORT void mgpuEventSynchronize(hipEvent_t event) {
   HIP_REPORT_IF_ERROR(hipEventSynchronize(event));
}

extern "C" MLIR_HIP_WRAPPERS_EXPORT void mgpuEventRecord(hipEvent_t event,
                                                         hipStream_t stream) {
   HIP_REPORT_IF_ERROR(hipEventRecord(event, stream));
}

extern "C" MLIR_HIP_WRAPPERS_EXPORT void*
mgpuMemAlloc(uint64_t sizeBytes, hipStream_t /*stream*/, bool isHostShared) {
   ScopedContext scopedContext;
   void* ptr = nullptr;
   if (sizeBytes == 0)
      return ptr;
   if (isHostShared) {
      HIP_REPORT_IF_ERROR(hipMallocManaged(&ptr, sizeBytes, hipMemAttachGlobal));
      return ptr;
   }
   HIP_REPORT_IF_ERROR(hipMalloc(&ptr, sizeBytes));
   return ptr;
}

extern "C" MLIR_HIP_WRAPPERS_EXPORT void mgpuMemFree(void* ptr, hipStream_t /*stream*/) {
   HIP_REPORT_IF_ERROR(hipFree(ptr));
}

extern "C" MLIR_HIP_WRAPPERS_EXPORT void
mgpuMemcpy(void* dst, void* src, size_t sizeBytes, hipStream_t stream) {
   HIP_REPORT_IF_ERROR(hipMemcpyAsync(dst, src, sizeBytes, hipMemcpyDefault, stream));
}

extern "C" MLIR_HIP_WRAPPERS_EXPORT void
mgpuMemset32(void* dst, unsigned int value, size_t count, hipStream_t stream) {
   HIP_REPORT_IF_ERROR(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(dst),
                                         value, count, stream));
}

extern "C" MLIR_HIP_WRAPPERS_EXPORT void
mgpuMemset16(void* dst, unsigned short value, size_t count, hipStream_t stream) {
   HIP_REPORT_IF_ERROR(hipMemsetD16Async(reinterpret_cast<hipDeviceptr_t>(dst),
                                         value, count, stream));
}

// Allows to register byte array with the HIP runtime.
extern "C" MLIR_HIP_WRAPPERS_EXPORT void
mgpuMemHostRegister(void* ptr, uint64_t sizeBytes) {
   ScopedContext scopedContext;
   HIP_REPORT_IF_ERROR(hipHostRegister(ptr, sizeBytes, /*flags=*/0));
}

// Registers a memref with the HIP runtime.
extern "C" MLIR_HIP_WRAPPERS_EXPORT void
mgpuMemHostRegisterMemRef(int64_t rank, StridedMemRefType<char, 1>* descriptor,
                          int64_t elementSizeBytes) {
   int64_t* denseStrides = (int64_t*)alloca(rank * sizeof(int64_t));
   int64_t* sizes = descriptor->sizes;
   for (int64_t i = rank - 1, runningStride = 1; i >= 0; i--) {
      denseStrides[i] = runningStride;
      runningStride *= sizes[i];
   }
   uint64_t sizeBytes = sizes[0] * denseStrides[0] * elementSizeBytes;
   int64_t* strides = &sizes[rank];
   (void)strides;
   for (unsigned i = 0; i < rank; ++i)
      assert(strides[i] == denseStrides[i] && "Mismatch in computed dense strides");
   auto* ptr = descriptor->data + descriptor->offset * elementSizeBytes;
   mgpuMemHostRegister(ptr, sizeBytes);
}

extern "C" MLIR_HIP_WRAPPERS_EXPORT void mgpuMemHostUnregister(void* ptr) {
   ScopedContext scopedContext;
   HIP_REPORT_IF_ERROR(hipHostUnregister(ptr));
}

extern "C" MLIR_HIP_WRAPPERS_EXPORT void
mgpuMemHostUnregisterMemRef(int64_t rank, StridedMemRefType<char, 1>* descriptor,
                            int64_t elementSizeBytes) {
   auto* ptr = descriptor->data + descriptor->offset * elementSizeBytes;
   mgpuMemHostUnregister(ptr);
}

extern "C" MLIR_HIP_WRAPPERS_EXPORT void mgpuSetDefaultDevice(int32_t device) {
   defaultDevice = device;
   HIP_REPORT_IF_ERROR(hipSetDevice(device));
}
