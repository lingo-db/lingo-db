#include "lingodb/runtime/GPU/CUDA/BumpAllocator.h"
#include "lingodb/runtime/GPU/CUDA/CudaUtils.cuh"
#include "lingodb/runtime/GPU/CUDA/QueryAlloc.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <mutex>

__device__ BumpAllocator* globalAllocator;
__device__ BumpAllocator& BumpAllocator::get() {
   return *globalAllocator;
}

// An allocation from the device arena for the host: a one-thread kernel bumps the offset the device
// allocations bump. No driver allocation; the arena is rewound between queries, so the result is
// neither tracked (mgpu_track_query_alloc) nor freed.
namespace {
__global__ void bumpAllocKernel(unsigned long long size, void** out) {
   *out = BumpAllocator::get().malloc(size);
}
} // namespace
extern "C" void* mgpu_bump_alloc(unsigned long long size) {
   // The kernel writes the pointer into host-mapped memory: no copy back. One slot for the process,
   // so host threads take turns.
   static std::mutex slotMtx;
   std::lock_guard<std::mutex> guard(slotMtx);
   static void** h_out = [] {
      void** p = nullptr;
      CHECK_CUDA_ERROR(cudaHostAlloc(&p, sizeof(void*), cudaHostAllocMapped));
      return p;
   }();
   static void** d_out = [] {
      void** p = nullptr;
      // Explicit cast: unlike cudaHostAlloc/hipHostMalloc this one has no templated
      // T** overload on HIP, so a void*** would not convert implicitly.
      CHECK_CUDA_ERROR(cudaHostGetDevicePointer(reinterpret_cast<void**>(&p), h_out, 0));
      return p;
   }();
   {
      KernelLaunchTimer _kt("LIB_bumpAlloc", 0);
      bumpAllocKernel<<<1, 1>>>(size, d_out);
   }
   CHECK_CUDA_ERROR(cudaStreamSynchronize(0));
   return *h_out;
}

// A query-scoped allocation: from the arena from 256KB on, where avoiding the driver's page
// materialization pays for the kernel launch (measured), below from the async pool, tracked and
// freed at the end of the query.
extern "C" void* mgpu_query_alloc(unsigned long long size) {
   if (size >= (256ull * 1024)) return mgpu_bump_alloc(size);
   void* p = nullptr;
   CHECK_CUDA_ERROR(cudaMallocAsync(&p, size, 0));
   mgpu_track_query_alloc(p);
   return p;
}

void BumpAllocator::setAllocator(BumpAllocator* allocator) {
   BumpAllocator** ptr;
   cudaGetSymbolAddress((void**) &ptr, globalAllocator);
   cudaMemcpy(ptr, &allocator, sizeof(BumpAllocator*), cudaMemcpyHostToDevice);
}

BumpAllocator* BumpAllocator::create() {
   size_t free_b = 0, total_b = 0;
   CHECK_CUDA_ERROR(cudaMemGetInfo(&free_b, &total_b));
   // A quarter of the device, at most 3/4 of the free memory: sized by the total, so it does not
   // depend on how much of a previous process' memory the driver has reclaimed yet. Large group-bys
   // spill their partitions here (an overflow traps); the rest is for the pinned scanned tables and
   // the pool allocations. TPC-H SF10 peaks at 2.7GB (q21), while its tables take up to 12GB (q9).
   size_t allocatorSize = std::min(total_b >> 2, (free_b >> 2) * 3);
   if (const char* env = std::getenv("LINGODB_BUMP_ARENA_MB")) {
      allocatorSize = std::strtoull(env, nullptr, 10) * 1024ull * 1024ull;
   }
   void* allocationMemory = nullptr;
   CHECK_CUDA_ERROR(cudaMalloc(&allocationMemory, allocatorSize));
   BumpAllocator* gpuAllocator;
   CHECK_CUDA_ERROR(cudaMalloc(&gpuAllocator, sizeof(BumpAllocator)));
   BumpAllocator initializedAllocator(BumpAllocator(allocationMemory, allocatorSize));
   CHECK_CUDA_ERROR(cudaMemcpy(gpuAllocator, &initializedAllocator, sizeof(BumpAllocator), cudaMemcpyHostToDevice));
   if (std::getenv("LINGODB_BUMP_DEBUG")) {
      fprintf(stderr, "[BumpAllocator] arena=%zu MB (free=%zu MB, total=%zu MB)\n",
              allocatorSize >> 20, free_b >> 20, total_b >> 20);
   }
   return gpuAllocator;
}

__global__ static void bumpResetKernel(int verbose) {
   if (verbose) {
      printf("[BumpAllocator] query high-water = %llu MiB of %llu MiB arena\n",
             (unsigned long long) (globalAllocator->getUsedSize() >> 20),
             (unsigned long long) (globalAllocator->getCapacity() >> 20));
   }
   globalAllocator->reset();
}
// Called by the GPU backend before each query: waits for the previous query's kernels and async
// frees (which otherwise race this query), frees its query-scoped allocations and rewinds the
// arena, then syncs again so this query's kernels, on another stream, see the rewind.
extern "C" void mgpu_free_query_allocs();
extern "C" void mgpu_sync_device_between_queries() {
   CHECK_CUDA_ERROR(cudaDeviceSynchronize());
   mgpu_free_query_allocs();
   {
      static const int verbose = std::getenv("LINGODB_BUMP_DEBUG") != nullptr;
      KernelLaunchTimer _kt("LIB_bumpReset", 0);
      bumpResetKernel<<<1, 1>>>(verbose);
   }
   CHECK_CUDA_ERROR(cudaGetLastError());
   CHECK_CUDA_ERROR(cudaDeviceSynchronize());
}
