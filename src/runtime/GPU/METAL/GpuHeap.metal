#include <metal_stdlib>
#include <metal_atomic>
#include <metal_simdgroup>

#include "lingodb/runtime/GPU/METAL/DeviceAccess.h"
#include "lingodb/runtime/GPU/METAL/GpuHeap.h"
#include "lingodb/runtime/GPU/METAL/Sort.h"

using namespace metal;
using metalRT::copyBytesWide;
using metalRT::RowCmpFn;
using metalRT::TopKGather;
using metalRT::TopKHeap;

namespace metalRT {
void TopKGather::append(device TopKHeap* heap) device {
   const uint32_t n = heap->currElements;
   if (n == 0) return;
   const uint32_t first = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(&count), n, memory_order_relaxed);
   copyBytesWide(&rows[static_cast<uint64_t>(first) * typeSize], heap->row(1), static_cast<uint64_t>(n) * typeSize);
}
} // namespace metalRT

// --- Step 1: the simdgroup-local heaps ---

// mtlHeap is appended by MetalCEmitter.
void _mlir_ciface_HeapConstruct(device int8_t* heapPtr, int32_t maxElements, int32_t typeSize, device int8_t* mtlHeap) {
   reinterpret_cast<device TopKHeap*>(heapPtr)->construct(reinterpret_cast<device metalRT::DeviceHeap*>(mtlHeap),
                                                          static_cast<uint32_t>(maxElements), static_cast<uint32_t>(typeSize));
}

// threshold/haveThreshold: this thread's copy of a past root of the heap. The root only gets better,
// so a row that does not sort before an old root cannot make the top K and is dropped here.
//
// The heap is simdgroup-local (ParallelizeGPUPass gives TopK heaps warp locality), so the remaining
// lanes take turns, one per round, without a lock (cudaRT's lock-step CDNA path): the simdgroup
// barrier publishes each turn's heap writes to the next lane.
void _mlir_ciface_HeapInsert(device int8_t* heapPtr, device int8_t* row, RowCmpFn cmpFn, device int8_t* threshold, device int32_t* haveThreshold) {
   device TopKHeap* heap = reinterpret_cast<device TopKHeap*>(heapPtr);
   bool pending = !*haveThreshold || cmpFn(row, threshold);
   while (simd_any(pending)) {
      if (pending) {
         if (simd_is_first()) {
            heap->insertUnlocked(cmpFn, row);
            if (heap->currElements == heap->maxElements) {
               copyBytesWide(reinterpret_cast<device uint8_t*>(threshold), heap->root(), heap->typeSize);
               *haveThreshold = 1;
            }
            pending = false;
         }
      }
      simdgroup_barrier(mem_flags::mem_device);
   }
}

// Not called: the merge gathers instead (HeapAppendToGlobal).
void _mlir_ciface_HeapMergeIntoLeft(device int8_t* dst, device int8_t* src, RowCmpFn cmpFn) {
   reinterpret_cast<device TopKHeap*>(dst)->mergeInto(cmpFn, reinterpret_cast<device TopKHeap*>(src));
}

// --- Step 2: the gather ---

void _mlir_ciface_HeapAppendToGlobal(device int8_t* gatherPtr, device int8_t* heapPtr) {
   reinterpret_cast<device TopKGather*>(gatherPtr)->append(reinterpret_cast<device TopKHeap*>(heapPtr));
}

// --- Step 3: the read-out ---
// cudaRT sorts the gathered rows with sortFlatRowsCoop, the cooperative row sort starting from an
// already flat array. On Metal its phases are dispatches (see Sort.metal); this one reads the
// gather's rows and writes the sorted tiles to `rows`.
void _mlir_ciface_HeapSortTiles(device int8_t* gatherPtr, device int8_t* rows, metalRT::TileRowCmpFn cmpFn,
                                threadgroup uint8_t* tile, int tgIdx, int numTgs, int tid, int tgSize) {
   device TopKGather* gather = reinterpret_cast<device TopKGather*>(gatherPtr);
   metalRT::sortTiles(gather->rows, reinterpret_cast<device uint8_t*>(rows), static_cast<int32_t>(gather->count),
                      static_cast<int32_t>(gather->typeSize), cmpFn, tile, tgIdx, numTgs, tid, tgSize);
}

int32_t _mlir_ciface_HeapCount(device int8_t* gatherPtr) {
   return static_cast<int32_t>(reinterpret_cast<device TopKGather*>(gatherPtr)->count);
}
