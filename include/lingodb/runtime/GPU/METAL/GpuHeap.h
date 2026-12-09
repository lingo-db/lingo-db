#ifndef LINGODB_RUNTIME_GPU_METAL_GPUHEAP_H
#define LINGODB_RUNTIME_GPU_METAL_GPUHEAP_H

#include "lingodb/runtime/GPU/METAL/DefinitionHelper.h"
#include "lingodb/runtime/GPU/METAL/DeviceHeap.h"
#include "lingodb/runtime/GPU/METAL/Sort.h"
#ifdef __METAL_VERSION__
#include "lingodb/runtime/GPU/METAL/DeviceAccess.h"
#endif

namespace metalRT {

// TopK (ORDER BY + LIMIT K) runs in three steps:
//   1. every simdgroup keeps the best K rows it scans in its own TopKHeap (kernel-local),
//   2. the merge appends every TopKHeap's rows, unordered, to one TopKGather,
//   3. the read-out sorts the gathered rows (the row sort of Sort.metal) and emits the first K.
// Dropping rows only from a full heap, and only its worst one, keeps every row of the global top K.

// Bounded max-heap in cmpFn order (as cudaRT::TopKHeap, the CPU runtime/Heap.cpp algorithm): the
// root is the WORST kept row. Rows are appended until K are kept, then heapified once; afterwards
// a row replaces the root only if it sorts before it. Storage is 1-indexed: data[1..currElements].
struct TopKHeap {
   uint32_t typeSize;
   uint32_t maxElements; // K
   uint32_t currElements;
   int32_t lock; // unused on Metal (HeapInsert takes turns); cudaRT's insert lock
   METAL_DEVICE uint8_t* data; // (K + 1) * typeSize
   uint32_t capacity; // == maxElements

#ifdef __METAL_VERSION__
   void construct(METAL_DEVICE DeviceHeap* heap, uint32_t maxElements, uint32_t typeSize) METAL_DEVICE {
      this->typeSize = typeSize;
      this->maxElements = maxElements;
      currElements = 0;
      lock = 0;
      data = reinterpret_cast<METAL_DEVICE uint8_t*>(heapAlloc(heap, static_cast<uint64_t>(maxElements + 1) * typeSize));
      capacity = maxElements;
   }
   METAL_DEVICE uint8_t* row(uint32_t i) METAL_DEVICE { return &data[static_cast<uint64_t>(i) * typeSize]; }
   METAL_DEVICE uint8_t* root() METAL_DEVICE { return row(1); }
   bool before(RowCmpFn cmpFn, uint32_t l, uint32_t r) METAL_DEVICE {
      return cmpFn(reinterpret_cast<METAL_DEVICE int8_t*>(row(l)), reinterpret_cast<METAL_DEVICE int8_t*>(row(r)));
   }
   void swapRows(uint32_t l, uint32_t r) METAL_DEVICE {
      METAL_DEVICE uint8_t* a = row(l);
      METAL_DEVICE uint8_t* b = row(r);
      for (uint32_t i = 0; i < typeSize; i++) {
         uint8_t t = a[i];
         a[i] = b[i];
         b[i] = t;
      }
   }
   // Moves row idx down until no child of it within [1, end] is worse.
   void siftDown(RowCmpFn cmpFn, uint32_t idx, uint32_t end) METAL_DEVICE {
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
   void heapify(RowCmpFn cmpFn) METAL_DEVICE {
      for (uint32_t i = currElements / 2; i > 0; i--) {
         siftDown(cmpFn, i, currElements);
      }
   }
   // The caller serializes inserts into one heap.
   void insertUnlocked(RowCmpFn cmpFn, METAL_DEVICE int8_t* candidate) METAL_DEVICE {
      if (currElements < maxElements) {
         copyBytesWide(row(currElements + 1), reinterpret_cast<METAL_DEVICE uint8_t*>(candidate), typeSize);
         if (++currElements == maxElements) heapify(cmpFn);
         return;
      }
      if (cmpFn(candidate, reinterpret_cast<METAL_DEVICE int8_t*>(root()))) {
         copyBytesWide(root(), reinterpret_cast<METAL_DEVICE uint8_t*>(candidate), typeSize);
         siftDown(cmpFn, 1, currElements);
      }
   }
   // Not called: the merge gathers instead (TopKGather::append).
   void mergeInto(RowCmpFn cmpFn, METAL_DEVICE TopKHeap* other) METAL_DEVICE {
      for (uint32_t i = 1; i <= other->currElements; i++) {
         insertUnlocked(cmpFn, reinterpret_cast<METAL_DEVICE int8_t*>(other->row(i)));
      }
   }
   // Not called: heap-sorts the kept rows in place (CPU Heap::getBuffer).
   uint32_t sortInto(RowCmpFn cmpFn) METAL_DEVICE {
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
   METAL_DEVICE uint8_t* rows; // capacity * typeSize, 0-indexed

#ifdef __METAL_VERSION__
   void append(METAL_DEVICE TopKHeap* heap) METAL_DEVICE;
#endif
};

} // namespace metalRT

#endif // LINGODB_RUNTIME_GPU_METAL_GPUHEAP_H
