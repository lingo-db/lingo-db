#ifndef LINGODB_RUNTIME_GPU_CUDA_SORT_CUH
#define LINGODB_RUNTIME_GPU_CUDA_SORT_CUH

#include "lingodb/runtime/GPU/gpu_rt_compat.h"
#include <cstdint>

namespace cudaRT {
// a sorts strictly before b.
using RowCmpFn = bool (*)(uint8_t*, uint8_t*);

// `bytes` bytes, split over `workers` threads, in the widest words both ends are aligned to.
__device__ inline void copyBytes(uint8_t* to, const uint8_t* from, int64_t bytes, int32_t worker = 0, int32_t workers = 1) {
   const uintptr_t alignment = reinterpret_cast<uintptr_t>(to) | reinterpret_cast<uintptr_t>(from);
   int64_t copied = 0;
   if ((alignment & 15) == 0) {
      const int64_t words = bytes >> 4;
      for (int64_t w = worker; w < words; w += workers) reinterpret_cast<uint4*>(to)[w] = reinterpret_cast<const uint4*>(from)[w];
      copied = words << 4;
   } else if ((alignment & 7) == 0) {
      const int64_t words = bytes >> 3;
      for (int64_t w = worker; w < words; w += workers) reinterpret_cast<uint64_t*>(to)[w] = reinterpret_cast<const uint64_t*>(from)[w];
      copied = words << 3;
   } else if ((alignment & 3) == 0) {
      const int64_t words = bytes >> 2;
      for (int64_t w = worker; w < words; w += workers) reinterpret_cast<uint32_t*>(to)[w] = reinterpret_cast<const uint32_t*>(from)[w];
      copied = words << 2;
   }
   for (int64_t b = copied + worker; b < bytes; b += workers) to[b] = from[b];
}
} // namespace cudaRT

// The n rows of `rows` sorted into a buffer of their own (`rows` is left as it is). Every thread of
// a cooperative launch calls it.
extern "C" __device__ uint8_t* sortFlatRowsCoop(uint8_t* rows, int32_t n, int32_t typeSize, cudaRT::RowCmpFn cmpFn);

#endif // LINGODB_RUNTIME_GPU_CUDA_SORT_CUH
