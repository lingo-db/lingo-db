#ifndef LINGODB_RUNTIME_GPU_CUDA_DEVICEHEAP_CUH
#define LINGODB_RUNTIME_GPU_CUDA_DEVICEHEAP_CUH
#include <cassert>
#include <stdint.h>
#include "BumpAllocator.h"
#if defined(__CUDACC__) || defined(__HIPCC__)
#include "lingodb/runtime/GPU/gpu_rt_compat.h"

namespace cudaRT {
__device__ static void* heapAlloc(uint64_t numBytes) {
   void* result = nullptr;
#ifdef GALLATIN_ENABLED
   result = gallatin::allocators::global_malloc(numBytes);
#else
   result = BumpAllocator::get().malloc(numBytes);
#endif
   return result;
}

__device__ static void freeHeapPtr(void* ptr) {
#ifdef GALLATIN_ENABLED
   gallatin::allocators::global_free(ptr);
#else
   // Bump allocations are released with the arena.
#endif
}
}
#else
namespace cudaRT {
[[maybe_unused]] inline void* heapAlloc(uint64_t numBytes) {
   assert(0 && "You shouldn't call it outside CUDA code!");
   return nullptr;
}
[[maybe_unused]] inline void freeHeapPtr(void* ptr) { assert(0 && "You shouldn't call it outside CUDA code!"); }
}

#endif

#endif //LINGODB_RUNTIME_GPU_CUDA_DEVICEHEAP_CUH
