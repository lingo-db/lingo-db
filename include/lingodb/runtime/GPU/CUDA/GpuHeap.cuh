#ifndef LINGODB_RUNTIME_GPU_CUDA_GPUHEAP_CUH
#define LINGODB_RUNTIME_GPU_CUDA_GPUHEAP_CUH
#include <stdint.h>
#if defined(__CUDACC__) || defined(__HIPCC__)
#include "lingodb/runtime/GPU/gpu_rt_compat.h"
#include "Locking.cuh"
#endif

namespace cudaRT {

// TopK (ORDER BY + LIMIT K) runs in three steps:
//   1. every warp keeps the best K rows it scans in its own TopKHeap (kernel-local),
//   2. the merge appends every TopKHeap's rows, unordered, to one TopKGather,
//   3. the read-out sorts the gathered rows (sortFlatRowsCoop) and emits the first K.
// Dropping rows only from a full heap, and only its worst one, keeps every row of the global top K.

// The comparator, compiled from the CreateHeapOp comparator region: true if a sorts before b.
using RowCmpFn = bool (*)(uint8_t*, uint8_t*);

// Bounded max-heap in cmpFn order (the CPU runtime/Heap.cpp algorithm): the root is the WORST kept
// row. Rows are appended until K are kept, then heapified once; afterwards a row replaces the root
// only if it sorts before it. Storage is 1-indexed: data[1..currElements].
struct TopKHeap {
   uint32_t typeSize;
   uint32_t maxElements; // K
   uint32_t currElements;
   int32_t lock; // insert's lock, and insertCached's on NVIDIA
   uint8_t* data; // (K + 1) * typeSize
   uint32_t capacity; // == maxElements

#if defined(__CUDACC__) || defined(__HIPCC__)
   __device__ void construct(uint32_t maxElements, uint32_t typeSize);
   __device__ uint8_t* row(uint32_t i) { return &data[static_cast<uint64_t>(i) * typeSize]; }
   __device__ uint8_t* root() { return row(1); }
   __device__ bool before(RowCmpFn cmpFn, uint32_t l, uint32_t r) { return cmpFn(row(l), row(r)); }
   __device__ void swapRows(uint32_t l, uint32_t r) {
      uint8_t* a = row(l);
      uint8_t* b = row(r);
      for (uint32_t i = 0; i < typeSize; i++) {
         uint8_t t = a[i];
         a[i] = b[i];
         b[i] = t;
      }
   }
   // Moves row idx down until no child of it within [1, end] is worse.
   __device__ void siftDown(RowCmpFn cmpFn, uint32_t idx, uint32_t end) {
      while (true) {
         const uint32_t left = idx * 2;
         if (left > end) return;
         const uint32_t right = left + 1;
         const uint32_t worseChild = (right <= end && before(cmpFn, left, right)) ? right : left;
         if (!before(cmpFn, idx, worseChild)) return;
         swapRows(idx, worseChild);
         idx = worseChild;
      }
   }
   __device__ void heapify(RowCmpFn cmpFn) {
      for (uint32_t i = currElements / 2; i > 0; i--) {
         siftDown(cmpFn, i, currElements);
      }
   }
   // The caller serializes inserts into one heap.
   __device__ void insertUnlocked(RowCmpFn cmpFn, uint8_t* candidate) {
      if (currElements < maxElements) {
         memcpy(row(currElements + 1), candidate, typeSize);
         if (++currElements == maxElements) heapify(cmpFn);
         return;
      }
      if (cmpFn(candidate, root())) {
         memcpy(root(), candidate, typeSize);
         siftDown(cmpFn, 1, currElements);
      }
   }
   // Not called: insertCached is the insert.
   __device__ void insert(RowCmpFn cmpFn, uint8_t* candidate) {
      // CDNA: the lanes of a wavefront run in lock-step, so they take turns, or the lock deadlocks.
      LINGODB_WAVE_SERIAL {
         acquireLock(&lock);
         insertUnlocked(cmpFn, candidate);
         relLock(&lock);
      }
   }
   // threshold/haveThreshold: this thread's copy of a past root. The root only gets better, so a row
   // that does not sort before an old root cannot make the top K and is dropped without the lock.
   //
   // The heap is warp-local (ParallelizeGPUPass gives TopK heaps warp locality). On CDNA the lanes
   // take turns, so a block-scope fence per turn is all they need; on NVIDIA LINGODB_WAVE_SERIAL is
   // a no-op and the block lock serializes them.
   __device__ void insertCached(RowCmpFn cmpFn, uint8_t* candidate, uint8_t* threshold, int32_t* haveThreshold) {
      if (*haveThreshold && !cmpFn(candidate, threshold)) return;
      LINGODB_WAVE_SERIAL {
#if !LINGODB_WAVE_SERIAL_SERIALIZES
         acquireLockBlock(&lock);
#endif
         insertUnlocked(cmpFn, candidate);
         if (currElements == maxElements) {
            memcpy(threshold, root(), typeSize);
            *haveThreshold = 1;
         }
#if LINGODB_WAVE_SERIAL_SERIALIZES
         __threadfence_block();
#else
         relLockBlock(&lock);
#endif
      }
   }
   // Not called: the merge gathers instead (TopKGather::append).
   __device__ void mergeInto(RowCmpFn cmpFn, TopKHeap* other) {
      for (uint32_t i = 1; i <= other->currElements; i++) {
         insertUnlocked(cmpFn, other->row(i));
      }
   }
   // Not called: heap-sorts the kept rows in place (CPU Heap::getBuffer).
   __device__ uint32_t sortInto(RowCmpFn cmpFn) {
      if (currElements < maxElements) heapify(cmpFn);
      for (uint32_t i = 0; i < currElements; i++) {
         swapRows(1, currElements - i);
         siftDown(cmpFn, 1, currElements - i - 1);
      }
      return currElements;
   }
#endif
};

// The merge target: an unordered array that every TopKHeap appends its kept rows to. `capacity`
// is sized by the lowering for every heap's K rows, so appends need no bound.
struct TopKGather {
   uint32_t typeSize;
   uint32_t maxElements; // K
   uint32_t count;
   uint32_t capacity;
   uint8_t* rows; // capacity * typeSize, 0-indexed

#if defined(__CUDACC__) || defined(__HIPCC__)
   __device__ void append(TopKHeap* heap);
#endif
};

} // namespace cudaRT

// Host side: allocates an empty TopKGather on the device (DeviceRTWrapperCUDA.cpp).
extern "C" uint8_t* gpuHeapCreateGlobal(uint32_t maxElements, uint32_t typeSize, uint32_t capacity);

#endif // LINGODB_RUNTIME_GPU_CUDA_GPUHEAP_CUH
