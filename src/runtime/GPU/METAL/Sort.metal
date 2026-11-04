// The row sort of ORDER BY (sortFlattenSegments, sortTiles, sortMergeRows) and of the TopK read-out
// (HeapSortTiles, GpuHeap.metal): each threadgroup sorts tiles of rows in threadgroup memory, then
// the sorted runs are merged level by level, moving the rows. cudaRT runs the phases in one
// cooperative launch with grid.sync() between them (Sort.cu); Metal has no grid-wide barrier, so each
// phase is a dispatch and the host, which knows n, drives the merge levels (GpuRowSort in the SubOp
// lowering).
#include <metal_stdlib>

#include "lingodb/runtime/GPU/METAL/FlexibleBuffer.h"
#include "lingodb/runtime/GPU/METAL/Sort.h"

using namespace metal;
using metalRT::RowCmpFn;
using metalRT::TileRowCmpFn;

namespace {

device int8_t* row(device uint8_t* rows, int64_t i, int32_t typeSize) {
   return reinterpret_cast<device int8_t*>(&rows[i * typeSize]);
}
threadgroup int8_t* row(threadgroup uint8_t* rows, int64_t i, int32_t typeSize) {
   return reinterpret_cast<threadgroup int8_t*>(&rows[i * typeSize]);
}

// A pointer to W in the address space of the byte pointer P.
template <typename P, typename W>
struct Words;
template <typename W>
struct Words<device uint8_t*, W> { using type = device W*; };
template <typename W>
struct Words<device const uint8_t*, W> { using type = device const W*; };
template <typename W>
struct Words<threadgroup uint8_t*, W> { using type = threadgroup W*; };
template <typename W>
struct Words<threadgroup const uint8_t*, W> { using type = threadgroup const W*; };

// `bytes` bytes, split over `workers` threads, in the widest words both ends are aligned to.
template <typename To, typename From>
void copyBytes(To to, From from, int64_t bytes, int32_t worker = 0, int32_t workers = 1) {
   const uintptr_t alignment = reinterpret_cast<uintptr_t>(to) | reinterpret_cast<uintptr_t>(from);
   int64_t copied = 0;
   if ((alignment & 15) == 0) {
      const int64_t words = bytes >> 4;
      for (int64_t w = worker; w < words; w += workers) reinterpret_cast<typename Words<To, uint4>::type>(to)[w] = reinterpret_cast<typename Words<From, uint4>::type>(from)[w];
      copied = words << 4;
   } else if ((alignment & 7) == 0) {
      const int64_t words = bytes >> 3;
      for (int64_t w = worker; w < words; w += workers) reinterpret_cast<typename Words<To, ulong>::type>(to)[w] = reinterpret_cast<typename Words<From, ulong>::type>(from)[w];
      copied = words << 3;
   } else if ((alignment & 3) == 0) {
      const int64_t words = bytes >> 2;
      for (int64_t w = worker; w < words; w += workers) reinterpret_cast<typename Words<To, uint>::type>(to)[w] = reinterpret_cast<typename Words<From, uint>::type>(from)[w];
      copied = words << 2;
   }
   for (int64_t b = copied + worker; b < bytes; b += workers) to[b] = from[b];
}

// Runs whose elements are indices into `rows`: a pass reads `src` and writes `dst`.
template <typename Indices, typename Rows, typename Cmp>
struct IndexRuns {
   Indices src;
   Indices dst;
   Rows rows;
   int32_t typeSize;
   Cmp cmpFn;
   bool before(int32_t a, int32_t b) const { return cmpFn(row(rows, src[a], typeSize), row(rows, src[b], typeSize)); }
   void take(int32_t out, int32_t in) const { dst[out] = src[in]; }
};
// One row, in the widest words that divide its size (the buffers are 16-byte aligned).
template <typename To, typename From>
void copyRow(To to, From from, int32_t typeSize) {
   if (typeSize % 16 == 0) {
      for (int32_t w = 0; w < typeSize / 16; w++) reinterpret_cast<typename Words<To, uint4>::type>(to)[w] = reinterpret_cast<typename Words<From, uint4>::type>(from)[w];
   } else if (typeSize % 8 == 0) {
      for (int32_t w = 0; w < typeSize / 8; w++) reinterpret_cast<typename Words<To, ulong>::type>(to)[w] = reinterpret_cast<typename Words<From, ulong>::type>(from)[w];
   } else if (typeSize % 4 == 0) {
      for (int32_t w = 0; w < typeSize / 4; w++) reinterpret_cast<typename Words<To, uint>::type>(to)[w] = reinterpret_cast<typename Words<From, uint>::type>(from)[w];
   } else {
      for (int32_t b = 0; b < typeSize; b++) to[b] = from[b];
   }
}

// Runs of the rows themselves: a merge streams the sorted runs of `in` into `out` instead of
// gathering through a permutation.
struct RowRuns {
   device uint8_t* in;
   device uint8_t* out;
   int32_t typeSize;
   RowCmpFn cmpFn;
   bool before(int32_t a, int32_t b) const { return cmpFn(row(in, a, typeSize), row(in, b, typeSize)); }
   void take(int32_t out, int32_t in) const {
      copyRow(&this->out[static_cast<int64_t>(out) * typeSize], static_cast<device const uint8_t*>(&this->in[static_cast<int64_t>(in) * typeSize]), typeSize);
   }
};

// Co-rank ("merge path"): the number of left-run elements among the first k outputs of merging the
// runs [lo, mid) and [mid, hi), in O(log k). Ties take the left run first.
template <typename Runs>
int32_t corank(thread const Runs& runs, int32_t lo, int32_t mid, int32_t hi, int32_t k) {
   const int32_t leftLen = mid - lo;
   const int32_t rightLen = hi - mid;
   int32_t i = min(k, leftLen);
   int32_t j = k - i;
   int32_t iLow = max(k - rightLen, 0);
   int32_t jLow = max(k - leftLen, 0);
   while (true) {
      if (i > 0 && j < rightLen && runs.before(mid + j, lo + i - 1)) {
         const int32_t delta = (i - iLow + 1) >> 1;
         jLow = j;
         i -= delta;
         j += delta;
      } else if (j > 0 && i < leftLen && !runs.before(mid + j - 1, lo + i)) {
         const int32_t delta = (j - jLow + 1) >> 1;
         iLow = i;
         i += delta;
         j -= delta;
      } else {
         return i;
      }
   }
}

// Outputs [outLo, outHi) of merging the runs [lo, mid) and [mid, hi), output position lo + k for
// the k-th merged element.
template <typename Runs>
void mergeSlice(thread const Runs& runs, int32_t lo, int32_t mid, int32_t hi, int32_t outLo, int32_t outHi) {
   const int32_t i = corank(runs, lo, mid, hi, outLo - lo);
   int32_t left = lo + i, right = mid + (outLo - lo - i);
   for (int32_t out = outLo; out < outHi; out++) {
      const bool takeRight = left >= mid || (right < hi && runs.before(right, left));
      runs.take(out, takeRight ? right++ : left++);
   }
}

// The runs of width w that the pair of runs containing position pos is made of, in 32 bits without
// overflow (2w may exceed INT32_MAX).
struct RunPair {
   int32_t lo, mid, hi;
   RunPair(int32_t pos, int32_t w, int32_t n) : lo((pos / w & ~1) * w), mid(lo + min(w, n - lo)), hi(mid + min(w, n - mid)) {}
};

// One bottom-up merge pass: merges adjacent runs of width w of the n elements into runs of 2w, each
// worker producing one contiguous slice of the output. The caller synchronizes passes.
template <typename Runs>
void mergePathPass(thread const Runs& runs, int32_t n, int32_t w, int32_t worker, int32_t workers) {
   const int32_t per = n / workers + (n % workers != 0);
   const int32_t outLo = static_cast<int32_t>(min(static_cast<int64_t>(worker) * per, static_cast<int64_t>(n)));
   const int32_t outHi = outLo + min(per, n - outLo);
   for (int32_t pos = outLo; pos < outHi;) {
      const RunPair pair(pos, w, n);
      const int32_t end = min(outHi, pair.hi);
      mergeSlice(runs, pair.lo, pair.mid, pair.hi, pos, end);
      pos = end;
   }
}

// The rows of the chunks, contiguously into `rows`: chunk s is copied by threadgroup s % numTgs,
// which sums the sizes of only the chunks since its previous one.
void flattenChunks(device metalRT::Vec& chunks, device uint8_t* rows, int32_t typeSize, int32_t tgIdx, int32_t numTgs, int32_t tid, int32_t tgSize) {
   const int32_t numChunks = chunks.size();
   int64_t first = 0; // rows in the chunks before chunk s
   int32_t s = 0;
   for (int32_t mine = tgIdx; mine < numChunks; mine += numTgs) {
      for (; s < mine; s++) first += chunks[s].numElements;
      copyBytes(&rows[first * typeSize], static_cast<device const uint8_t*>(chunks[mine].ptr), static_cast<int64_t>(chunks[mine].numElements) * typeSize, tid, tgSize);
   }
}

// Sorts idx[0, len) by the tile's rows; the result ends up in idx.
void sortTileIndices(threadgroup int32_t* idx, threadgroup int32_t* tmp, int32_t len, threadgroup uint8_t* tile, int32_t typeSize, TileRowCmpFn cmpFn, int32_t tid, int32_t tgSize) {
   IndexRuns<threadgroup int32_t*, threadgroup uint8_t*, TileRowCmpFn> runs{idx, tmp, tile, typeSize, cmpFn};
   for (int32_t w = 1; w < len; w *= 2) {
      mergePathPass(runs, len, w, tid, tgSize);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      threadgroup int32_t* written = runs.dst;
      runs.dst = runs.src;
      runs.src = written;
   }
   if (runs.src != idx) {
      for (int32_t k = tid; k < len; k += tgSize) idx[k] = runs.src[k];
      threadgroup_barrier(mem_flags::mem_threadgroup);
   }
}

} // namespace

// Runs of sortTileRows(typeSize) sorted rows of `in` into `out` (which may be `in`), the tiles
// grid-strided over the threadgroups. `tile`: the kernel's kSortTileBytes of threadgroup memory.
void metalRT::sortTiles(device uint8_t* in, device uint8_t* out, int32_t n, int32_t typeSize, TileRowCmpFn cmpFn,
                        threadgroup uint8_t* tile, int32_t tgIdx, int32_t numTgs, int32_t tid, int32_t tgSize) {
   const int32_t tileRows = sortTileRows(typeSize);
   if (tileRows < 2) { // a row does not fit a tile with its indices; runs of one row are sorted
      if (in != out) {
         copyBytes(out, static_cast<device const uint8_t*>(in), static_cast<int64_t>(n) * typeSize, tgIdx * tgSize + tid, numTgs * tgSize);
      }
      return;
   }
   const size_t rowBytes = (static_cast<size_t>(tileRows) * typeSize + 3) & ~static_cast<size_t>(3);
   threadgroup int32_t* idx = reinterpret_cast<threadgroup int32_t*>(tile + rowBytes);
   threadgroup int32_t* tmp = idx + tileRows;
   for (int64_t base = static_cast<int64_t>(tgIdx) * tileRows; base < n; base += static_cast<int64_t>(numTgs) * tileRows) {
      const int32_t len = static_cast<int32_t>(min(static_cast<int64_t>(tileRows), n - base));
      copyBytes(tile, static_cast<device const uint8_t*>(&in[base * typeSize]), static_cast<int64_t>(len) * typeSize, tid, tgSize);
      for (int32_t k = tid; k < len; k += tgSize) idx[k] = k;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      sortTileIndices(idx, tmp, len, tile, typeSize, cmpFn, tid, tgSize);
      for (int32_t k = tid; k < len; k += tgSize) {
         copyRow(&out[(base + k) * typeSize], static_cast<threadgroup const uint8_t*>(&tile[static_cast<int64_t>(idx[k]) * typeSize]), typeSize);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup); // before the next tile reuses `tile`
   }
}

void _mlir_ciface_sortFlattenSegments(device int8_t* growingBuf, device int8_t* rows, int tgIdx, int numTgs, int tid, int tgSize) {
   device metalRT::FlexibleBuffer* buffer = reinterpret_cast<device metalRT::FlexibleBuffer*>(growingBuf);
   flattenChunks(buffer->getChunks(), reinterpret_cast<device uint8_t*>(rows), buffer->getTypeSize(), tgIdx, numTgs, tid, tgSize);
}

void _mlir_ciface_sortTiles(device int8_t* rows, int32_t n, int32_t typeSize, TileRowCmpFn cmpFn,
                            threadgroup uint8_t* tile, int tgIdx, int numTgs, int tid, int tgSize) {
   device uint8_t* inPlace = reinterpret_cast<device uint8_t*>(rows);
   metalRT::sortTiles(inPlace, inPlace, n, typeSize, cmpFn, tile, tgIdx, numTgs, tid, tgSize);
}

// One merge level of width w from `in` into `out`. cudaRT stages large levels through shared
// memory (mergeLevelStaged); on unified memory that only adds comparisons (TPC-H SF10: an ORDER BY
// of 15M strings 13% slower, numeric keys no faster), so every level merges in device memory.
void _mlir_ciface_sortMergeRows(device int8_t* in, device int8_t* out, int32_t n, int32_t typeSize, int32_t w, RowCmpFn cmpFn,
                                int tgIdx, int numTgs, int tid, int tgSize) {
   const RowRuns runs{reinterpret_cast<device uint8_t*>(in), reinterpret_cast<device uint8_t*>(out), typeSize, cmpFn};
   mergePathPass(runs, n, w, tgIdx * tgSize + tid, numTgs * tgSize);
}
