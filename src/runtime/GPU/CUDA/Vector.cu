
#include "lingodb/runtime/GPU/CUDA/Vector.cuh"
#include "lingodb/runtime/GPU/CUDA/DeviceHeap.cuh"

namespace cudaRT {
static __device__ Buffer* allocDescriptors(int32_t n) {
   return reinterpret_cast<Buffer*>(heapAlloc(static_cast<uint64_t>(n) * sizeof(Buffer)));
}

__device__ void Vec::destroy() {
   if (payLoad) {
      freeHeapPtr(payLoad);
      payLoad = nullptr;
   }
   capacity = 0;
   numElems = 0;
}

// One allocation site for the first array and its growth, as in pushBackPublished.
__device__ void Vec::growIfFull() {
   if (payLoad && numElems < capacity) return;
   const int32_t newCapacity = payLoad ? 2 * capacity : capacity;
   Buffer* grown = allocDescriptors(newCapacity);
   for (int32_t i = 0; i < numElems; i++) {
      grown[i] = payLoad[i];
   }
   if (payLoad) freeHeapPtr(payLoad);
   payLoad = grown;
   capacity = newCapacity;
}

__device__ void Vec::push_back(const Buffer& chunk) {
   growIfFull();
   payLoad[numElems] = chunk;
   numElems++;
}

__device__ void Vec::merge(Vec* other) {
   if (!other->payLoad || this == other) return;
   if (payLoad) {
      for (int32_t i = 0; i < other->numElems; i++) {
         push_back(other->payLoad[i]);
      }
   } else {
      payLoad = other->payLoad;
      capacity = other->capacity;
      numElems = other->numElems;
      other->payLoad = nullptr;
   }
}

// Lock-free writers claim elements by CAS on a descriptor's numElements. When the descriptors move,
// each old count is sealed before it is copied, so a claim on the old copy fails and is retried
// on the new one instead of being lost. Chunk capacities stay far below kSealed.
static constexpr int32_t kSealed = 1 << 30;

__device__ void Vec::pushBackPublished(const Buffer& chunk) {
   const int32_t n = numElems;
   // One allocation site for the first array and its growth: each inlined heapAlloc adds
   // registers to every kernel that inserts (a second one cost TPC-H q18 SF10 half its threads per block).
   if (!payLoad || n == capacity) {
      const int32_t newCapacity = payLoad ? 2 * capacity : capacity;
      Buffer* fresh = allocDescriptors(newCapacity);
      for (int32_t i = 0; i < n; i++) {
         fresh[i] = payLoad[i];
         fresh[i].numElements = atomicOr_block(&payLoad[i].numElements, kSealed);
      }
      payLoad = fresh;
      capacity = newCapacity;
   }
   payLoad[n] = chunk;
   __threadfence_block();
   *reinterpret_cast<volatile int32_t*>(&numElems) = n + 1;
}

__device__ void Vec::reserve(int32_t n) {
   payLoad = allocDescriptors(n);
   capacity = n;
   numElems = 0;
}

__device__ bool Vec::appendLockFree(const Vec& src) {
   const int32_t n = src.numElems;
   const int32_t first = atomicAdd(&numElems, n);
   // The reservation covers every source (reserveGlobalBufferOnce); dropping one would silently lose rows.
   if (first + n > capacity) {
      __trap();
      return false;
   }
   for (int32_t i = 0; i < n; i++) {
      payLoad[first + i] = src.payLoad[i];
   }
   return true;
}
}
