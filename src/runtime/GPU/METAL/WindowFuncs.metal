#include <metal_stdlib>

#include "lingodb/runtime/GPU/METAL/DeviceAccess.h"
#include "lingodb/runtime/GPU/METAL/DeviceRuntimeTypes.h"
#include "lingodb/runtime/GPU/METAL/GrowingBuffer.h"

using namespace metal;

// Window functions of the per-partition window plan: one GrowingBuffer per group, nested inside the
// aggregation hashtable as the entry's value member, flattened, sorted and aggregated by the
// group's owning thread in the read-out kernel. Ports of the cudaRT functions in
// CUDA/WindowFuncs.cu. A util.buffer is a runtime::Buffer whose numElements is its length
// in bytes. heapPtr: the device heap, appended by MetalCEmitter (there is no device-side malloc).

// A per-group buffer in the device heap (query lifetime, never freed).
device int8_t* _mlir_ciface_GrowingBufferCreate(int32_t initialCapacity, int32_t typeSize, device int8_t* heapPtr) {
   device metalRT::DeviceHeap* heap = reinterpret_cast<device metalRT::DeviceHeap*>(heapPtr);
   device metalRT::GrowingBuffer* buf = reinterpret_cast<device metalRT::GrowingBuffer*>(metalRT::heapAlloc(heap, sizeof(metalRT::GrowingBuffer)));
   buf->construct(heap, typeSize, initialCapacity);
   return reinterpret_cast<device int8_t*>(buf);
}

// Single-row append for divergent per-group buffers (the lanes of a simdgroup target different
// buffers). Threadgroup-scoped lock-free reserve: each per-group buffer belongs to one
// threadgroup's fragment until the (entry-locked) merge.
//
// Unlike cudaRT, the lanes must not call insertConcurrent independently: its chunk-growth lock
// would then be contended between lanes of one simdgroup, which have no independent forward
// progress (lane A holds the lock, lane B spins, A never runs again -> hang; tiny initial
// capacities make growth the common case here). So peel the active lanes by buffer, as
// PreAggregationHashtableFragment::insertWarp does by partition: each round the lanes on the
// first active lane's buffer reserve one slot each through a single leader call. The simd
// collectives are over the currently active lanes, so this is safe under divergence.
device int8_t* _mlir_ciface_GrowingBufferInsertSingle(device int8_t* bufPtr) {
   device metalRT::FlexibleBuffer* fb = reinterpret_cast<device metalRT::GrowingBuffer*>(bufPtr)->getValuesPtr();
   device uint8_t* mySlot = nullptr;
   bool done = false;
   while (!done) {
      const bool matches = fb == metalRT::simdBroadcastFirst(fb);
      const uint32_t matchFlag = matches ? 1u : 0u;
      const uint32_t numWriters = simd_sum(matchFlag);
      const uint32_t laneOffset = simd_prefix_exclusive_sum(matchFlag);
      if (matches) {
         device uint8_t* base = nullptr;
         if (simd_is_first()) base = fb->insertConcurrent(static_cast<int32_t>(numWriters));
         // only this round's lanes are active here, and the leader is among them
         device uint8_t* group = metalRT::simdBroadcastFirst(base);
         mySlot = group + static_cast<size_t>(laneOffset) * static_cast<size_t>(fb->getTypeSize());
         done = true;
      }
   }
   return reinterpret_cast<device int8_t*>(mySlot);
}

// Merges `right`'s chunk list into `left`: the per-entry combine when equal-key groups of different
// fragments meet in the merge. The caller holds the entry lock.
void _mlir_ciface_GrowingBufferMergeBuffers(device int8_t* left, device int8_t* right) {
   reinterpret_cast<device metalRT::GrowingBuffer*>(left)->merge(reinterpret_cast<device metalRT::GrowingBuffer*>(right));
}

// Flattens a per-group buffer into one contiguous row array. Called by the group's owning thread
// (no concurrency on the buffer at that point). A single chunk is returned in place, several are
// copied into a fresh device-heap allocation.
runtime::Buffer _mlir_ciface_GrowingBufferAsFlat(device int8_t* bufPtr, device int8_t* heapPtr) {
   device metalRT::FlexibleBuffer* fb = reinterpret_cast<device metalRT::GrowingBuffer*>(bufPtr)->getValuesPtr();
   device metalRT::Vec& chunks = fb->getChunks();
   const int32_t typeSize = fb->getTypeSize();
   const int64_t totalBytes = static_cast<int64_t>(fb->getLen()) * typeSize;
   device uint8_t* flat;
   if (chunks.numElems == 1) {
      flat = chunks.payLoad[0].ptr;
   } else {
      device metalRT::DeviceHeap* heap = reinterpret_cast<device metalRT::DeviceHeap*>(heapPtr);
      flat = reinterpret_cast<device uint8_t*>(metalRT::heapAlloc(heap, totalBytes > 0 ? totalBytes : 1));
      int64_t off = 0;
      for (int32_t c = 0; c < chunks.numElems; c++) {
         const int64_t chunkBytes = static_cast<int64_t>(chunks.payLoad[c].numElements) * typeSize;
         device uint8_t* src = chunks.payLoad[c].ptr;
         for (int64_t i = 0; i < chunkBytes; i++) flat[off + i] = src[i];
         off += chunkBytes;
      }
   }
   runtime::Buffer result;
   result.numElements = static_cast<uint64_t>(totalBytes);
   result.ptr = flat;
   return result;
}

typedef bool (*WindowSortCmpFn)(device int8_t*, device int8_t*);
// In-place single-thread shell sort of a flat row array by the compiled ORDER BY comparator (Ciura
// gaps and row swaps, as in cudaRT; not stable, which SQL window semantics do not require).
// heapPtr is unused: MetalCEmitter appends it to every window function.
void _mlir_ciface_SortFlatSingle(runtime::Buffer flatBuf, int32_t typeSize, WindowSortCmpFn isLess, device int8_t* /*heapPtr*/) {
   device uint8_t* base = flatBuf.ptr;
   const int64_t n = static_cast<int64_t>(flatBuf.numElements) / typeSize;
   if (n <= 1) return;
   // Extended Ciura sequence (x2.25 growth above 701), descending.
   const int64_t gaps[] = {510774, 227011, 100894, 44842, 19930, 8858, 3937, 1750, 701, 301, 132, 57, 23, 10, 4, 1};
   for (int32_t g = 0; g < 16; g++) {
      const int64_t gap = gaps[g];
      if (gap >= n) continue;
      for (int64_t i = gap; i < n; i++) {
         for (int64_t j = i; j >= gap; j -= gap) {
            device uint8_t* row = &base[j * typeSize];
            device uint8_t* before = &base[(j - gap) * typeSize];
            if (!isLess(reinterpret_cast<device int8_t*>(row), reinterpret_cast<device int8_t*>(before))) break;
            for (int32_t b = 0; b < typeSize; b++) {
               const uint8_t t = row[b];
               row[b] = before[b];
               before[b] = t;
            }
         }
      }
   }
}

typedef void (*WindowInitFn)(device int8_t*, device int8_t*);
typedef void (*WindowCombineFn)(device int8_t*, device int8_t*, device int8_t*);
// Aggregates rows [from, to] (inclusive) of a flat view with the compiled init/combine functions of a
// window aggregate. A frame that grew by one row since the previous call of this call site
// (cumulative frames, evaluated in view order) extends the cached state, so cumulative windows stay
// O(n) per partition. tmp: per-thread scratch state; cacheState / cacheMeta (valid, from, to, base):
// the call site's cache. All four are kernel-entry allocas of the caller.
void _mlir_ciface_SegmentTreeNaiveLookup(runtime::Buffer flatBuf, int64_t from, int64_t to,
                                         int32_t rowSize, int32_t stateSize,
                                         WindowInitFn initFn, WindowCombineFn combineFn,
                                         device int8_t* result, device int8_t* tmp,
                                         device int8_t* cacheState, device int8_t* cacheMetaPtr) {
   device int8_t* base = reinterpret_cast<device int8_t*>(flatBuf.ptr);
   device int64_t* cacheMeta = reinterpret_cast<device int64_t*>(cacheMetaPtr);
   const int64_t baseAddr = static_cast<int64_t>(reinterpret_cast<uint64_t>(base));
   const bool sameView = cacheMeta[0] != 0 && cacheMeta[3] == baseAddr;
   if (sameView && from == cacheMeta[1] && to == cacheMeta[2] + 1) {
      initFn(tmp, base + to * static_cast<int64_t>(rowSize));
      combineFn(cacheState, cacheState, tmp);
   } else if (!(sameView && from == cacheMeta[1] && to == cacheMeta[2])) {
      initFn(cacheState, base + from * static_cast<int64_t>(rowSize));
      for (int64_t i = from + 1; i <= to; i++) {
         initFn(tmp, base + i * static_cast<int64_t>(rowSize));
         combineFn(cacheState, cacheState, tmp);
      }
   }
   cacheMeta[0] = 1;
   cacheMeta[1] = from;
   cacheMeta[2] = to;
   cacheMeta[3] = baseAddr;
   for (int32_t b = 0; b < stateSize; b++) result[b] = cacheState[b];
}
