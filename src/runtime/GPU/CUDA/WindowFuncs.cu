// The window functions' device runtime: per-partition GrowingBuffers nested in the aggregation
// table (one per group, as the entry's value member, in the device bump arena), their flattened
// and sorted views, and the frame aggregation over a view.
#include "lingodb/runtime/GPU/CUDA/DeviceHeap.cuh"
#include "lingodb/runtime/GPU/CUDA/GrowingBuffer.cuh"
#include "lingodb/runtime/GPU/CUDA/Sort.cuh"
#include <new>

namespace {
// Swaps two rows in the widest words that divide their size (the rows of a flat view are aligned
// to them).
template <typename Word>
__device__ void swapWords(uint8_t* a, uint8_t* b, int32_t typeSize) {
   Word* x = reinterpret_cast<Word*>(a);
   Word* y = reinterpret_cast<Word*>(b);
   for (int32_t w = 0; w < typeSize / static_cast<int32_t>(sizeof(Word)); w++) {
      const Word t = x[w];
      x[w] = y[w];
      y[w] = t;
   }
}
__device__ void swapRows(uint8_t* a, uint8_t* b, int32_t typeSize) {
   if (typeSize % 16 == 0) return swapWords<uint4>(a, b, typeSize);
   if (typeSize % 8 == 0) return swapWords<uint64_t>(a, b, typeSize);
   if (typeSize % 4 == 0) return swapWords<uint32_t>(a, b, typeSize);
   swapWords<uint8_t>(a, b, typeSize);
}
} // namespace

extern "C" {

__device__ uint8_t* _mlir_ciface_GrowingBufferCreate(int32_t initialCapacity, int32_t typeSize) {
   auto* buf = reinterpret_cast<cudaRT::GrowingBuffer*>(cudaRT::heapAlloc(sizeof(cudaRT::GrowingBuffer)));
   new (buf) cudaRT::GrowingBuffer(typeSize, initialCapacity);
   return reinterpret_cast<uint8_t*>(buf);
}
// Single-row append for divergent per-group buffers (lanes of one warp target DIFFERENT buffers,
// so the warp-cooperative insert must not be used). Block-scoped lock-free reserve: valid because
// each per-group buffer belongs to one thread_block-local HT fragment until the (bucket-locked)
// mergeFragmentsToHT.
__device__ uint8_t* _mlir_ciface_GrowingBufferInsertSingle(uint8_t* bufPtr) {
   return reinterpret_cast<cudaRT::GrowingBuffer*>(bufPtr)->getValuesPtr()->insertConcurrent(1);
}
// Flatten a per-group GrowingBuffer into one contiguous row array, returned in util.buffer's
// i128 encoding: (ptr << 64) | byteLen. Called by the group's owning thread in the window
// read-out kernel (no concurrency on `buf` at that point). Single-chunk buffers are returned
// in place; multi-chunk ones are copied into a fresh bump-arena allocation.
__device__ __int128 _mlir_ciface_GrowingBufferAsFlat(uint8_t* bufPtr) {
   auto* fb = reinterpret_cast<cudaRT::GrowingBuffer*>(bufPtr)->getValuesPtr();
   auto& chunks = fb->getChunks();
   const int32_t typeSize = fb->getTypeSize();
   const int64_t totalBytes = static_cast<int64_t>(fb->getLen()) * typeSize;
   uint8_t* flat;
   if (chunks.size() == 1) {
      flat = chunks[0].ptr;
   } else {
      flat = reinterpret_cast<uint8_t*>(cudaRT::heapAlloc(totalBytes > 0 ? totalBytes : 1));
      int64_t off = 0;
      for (int32_t c = 0; c < chunks.size(); c++) {
         const int64_t chunkBytes = static_cast<int64_t>(chunks[c].numElements) * typeSize;
         cudaRT::copyBytes(&flat[off], chunks[c].ptr, chunkBytes);
         off += chunkBytes;
      }
   }
   return (static_cast<unsigned __int128>(reinterpret_cast<uintptr_t>(flat)) << 64) | static_cast<uint64_t>(totalBytes);
}
// In-place single-thread shell sort of a flat row array (util.buffer i128 encoding), by the
// partition's owning thread with the compiled ORDER BY comparator. Shell sort (Ciura gaps) keeps an
// occasional large partition tolerable without cross-thread coordination. Not stable; SQL leaves
// the order of peers unspecified.
__device__ void _mlir_ciface_SortFlatSingle(__int128 flatBuf, int32_t typeSize, bool (*isLess)(uint8_t*, uint8_t*)) {
   uint8_t* base = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(static_cast<unsigned __int128>(flatBuf) >> 64));
   const int64_t n = static_cast<int64_t>(static_cast<uint64_t>(flatBuf)) / typeSize;
   if (n <= 1) return;
   // Extended Ciura sequence (x2.25 growth above 701), descending.
   const int64_t gaps[] = {510774, 227011, 100894, 44842, 19930, 8858, 3937, 1750, 701, 301, 132, 57, 23, 10, 4, 1};
   for (int64_t gap : gaps) {
      if (gap >= n) continue;
      for (int64_t i = gap; i < n; i++) {
         for (int64_t j = i; j >= gap && isLess(&base[j * typeSize], &base[(j - gap) * typeSize]); j -= gap) {
            swapRows(&base[j * typeSize], &base[(j - gap) * typeSize], typeSize);
         }
      }
   }
}
// Merge `right`'s chunk list into `left` (both GrowingBuffer*): used as the per-entry combine
// when equal-key groups from different block fragments meet in mergeFragmentsToHT. The caller
// holds the bucket lock, so the pointer-stealing merge is safe.
__device__ void _mlir_ciface_GrowingBufferMergeBuffers(uint8_t* left, uint8_t* right) {
   reinterpret_cast<cudaRT::GrowingBuffer*>(left)->merge(reinterpret_cast<cudaRT::GrowingBuffer*>(right));
}
// Device replacement for SegmentTreeView::lookup: aggregate rows [from, to] (INCLUSIVE, like
// the CPU tree) of a flat view (util.buffer i128 encoding) with the compiled init/combine
// window-aggregate functions. Window frames are either small (moving frames) or grow by one
// row per call (cumulative "unbounded preceding" frames, evaluated in view order by the
// group's owning thread) -- the per-call-site cache extends the previous frame's state
// incrementally, so cumulative windows stay O(n) per partition instead of O(n^2).
// `tmp` is a per-thread scratch state; `cacheState`/`cacheMeta` (valid, from, to, base) form
// the per-call-site cache, both provided by the caller (kernel-entry allocas).
__device__ void _mlir_ciface_SegmentTreeNaiveLookup(__int128 flatBuf, int64_t from, int64_t to,
                                                    int32_t rowSize, int32_t stateSize,
                                                    void (*initFn)(uint8_t*, uint8_t*),
                                                    void (*combineFn)(uint8_t*, uint8_t*, uint8_t*),
                                                    uint8_t* result, uint8_t* tmp,
                                                    uint8_t* cacheState, int64_t* cacheMeta) {
   uint8_t* base = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(static_cast<unsigned __int128>(flatBuf) >> 64));
   const bool sameView = cacheMeta[0] != 0 && cacheMeta[3] == static_cast<int64_t>(reinterpret_cast<uintptr_t>(base));
   if (sameView && from == cacheMeta[1] && to == cacheMeta[2] + 1) {
      // frame grew by one row (cumulative window): extend the cached state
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
   cacheMeta[3] = static_cast<int64_t>(reinterpret_cast<uintptr_t>(base));
   for (int32_t b = 0; b < stateSize; b++) result[b] = cacheState[b];
}
}
