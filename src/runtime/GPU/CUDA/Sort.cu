// The cooperative row sort of ORDER BY (sortGrowingBufferCoop) and of the TopK read-out
// (sortFlatRowsCoop): each block sorts tiles of rows in shared memory, then the sorted runs are
// merged level by level, moving the rows. One cooperative launch, grid.sync() between the phases;
// metalRT runs the same phases as dispatches (Sort.metal).
#include "lingodb/runtime/GPU/CUDA/BumpAllocator.h"
#include "lingodb/runtime/GPU/CUDA/FlexibleBuffer.cuh"
#include "lingodb/runtime/GPU/CUDA/Sort.cuh"
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
#include <hip/hip_cooperative_groups.h>
#else
#include <cooperative_groups.h>
#endif

namespace cg = cooperative_groups;
using cudaRT::copyBytes;
using cudaRT::RowCmpFn;

namespace {

// The block's shared tile: sortTileRows(typeSize) rows and two int32 index arrays over them.
constexpr int32_t kSortTileBytes = 32768;
__device__ int32_t sortTileRows(int32_t typeSize) {
   return max((kSortTileBytes - 8) / (typeSize + static_cast<int32_t>(2 * sizeof(int32_t))), 1);
}
__device__ uint8_t* sortTile() {
   __shared__ __align__(16) uint8_t tile[kSortTileBytes];
   return tile;
}

// Runs whose elements are indices into `rows`: a pass reads `src` and writes `dst`.
struct IndexRuns {
   int32_t* src;
   int32_t* dst;
   uint8_t* rows;
   int32_t typeSize;
   RowCmpFn cmpFn;
   __device__ bool before(int32_t a, int32_t b) const {
      return cmpFn(&rows[static_cast<int64_t>(src[a]) * typeSize], &rows[static_cast<int64_t>(src[b]) * typeSize]);
   }
   __device__ void take(int32_t out, int32_t in) const { dst[out] = src[in]; }
};
// One row, in the widest words that divide its size (the buffers are 16-byte aligned).
__device__ void copyRow(uint8_t* to, const uint8_t* from, int32_t typeSize) {
   if (typeSize % 16 == 0) {
      for (int32_t w = 0; w < typeSize / 16; w++) reinterpret_cast<uint4*>(to)[w] = reinterpret_cast<const uint4*>(from)[w];
   } else if (typeSize % 8 == 0) {
      for (int32_t w = 0; w < typeSize / 8; w++) reinterpret_cast<uint64_t*>(to)[w] = reinterpret_cast<const uint64_t*>(from)[w];
   } else if (typeSize % 4 == 0) {
      for (int32_t w = 0; w < typeSize / 4; w++) reinterpret_cast<uint32_t*>(to)[w] = reinterpret_cast<const uint32_t*>(from)[w];
   } else {
      for (int32_t b = 0; b < typeSize; b++) to[b] = from[b];
   }
}

// Runs of the rows themselves: a merge streams the sorted runs of `in` into `out` instead of
// gathering through a permutation.
struct RowRuns {
   uint8_t* in;
   uint8_t* out;
   int32_t typeSize;
   RowCmpFn cmpFn;
   __device__ bool before(int32_t a, int32_t b) const {
      return cmpFn(&in[static_cast<int64_t>(a) * typeSize], &in[static_cast<int64_t>(b) * typeSize]);
   }
   __device__ void take(int32_t out, int32_t in) const {
      copyRow(&this->out[static_cast<int64_t>(out) * typeSize], &this->in[static_cast<int64_t>(in) * typeSize], typeSize);
   }
};

// Co-rank ("merge path"): the number of left-run elements among the first k outputs of merging the
// runs [lo, mid) and [mid, hi), in O(log k). Ties take the left run first.
template <typename Runs>
__device__ int32_t corank(const Runs& runs, int32_t lo, int32_t mid, int32_t hi, int32_t k) {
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
__device__ void mergeSlice(const Runs& runs, int32_t lo, int32_t mid, int32_t hi, int32_t outLo, int32_t outHi) {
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
   __device__ RunPair(int32_t pos, int32_t w, int32_t n) : lo((pos / w & ~1) * w), mid(lo + min(w, n - lo)), hi(mid + min(w, n - mid)) {}
};

// One bottom-up merge pass: merges adjacent runs of width w of the n elements into runs of 2w, each
// worker producing one contiguous slice of the output. The caller synchronizes passes.
template <typename Runs>
__device__ void mergePathPass(const Runs& runs, int32_t n, int32_t w, int32_t worker, int32_t workers) {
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

// The rows of the chunks, contiguously into `rows`: chunk s is copied by block s % gridDim.x,
// which sums the sizes of only the chunks since its previous one.
__device__ void flattenChunks(cudaRT::Vec& chunks, uint8_t* rows, int32_t typeSize) {
   const int32_t numChunks = chunks.size();
   int64_t first = 0; // rows in the chunks before chunk s
   int32_t s = 0;
   for (int32_t mine = blockIdx.x; mine < numChunks; mine += gridDim.x) {
      for (; s < mine; s++) first += chunks[s].numElements;
      copyBytes(&rows[first * typeSize], chunks[mine].ptr, static_cast<int64_t>(chunks[mine].numElements) * typeSize, threadIdx.x, blockDim.x);
   }
}

// Sorts idx[0, len) by the tile's rows; the result ends up in idx.
__device__ void sortTileIndices(int32_t* idx, int32_t* tmp, int32_t len, uint8_t* tile, int32_t typeSize, RowCmpFn cmpFn) {
   IndexRuns runs{idx, tmp, tile, typeSize, cmpFn};
   for (int32_t w = 1; w < len; w *= 2) {
      mergePathPass(runs, len, w, threadIdx.x, blockDim.x);
      __syncthreads();
      int32_t* written = runs.dst;
      runs.dst = runs.src;
      runs.src = written;
   }
   if (runs.src != idx) {
      for (int32_t k = threadIdx.x; k < len; k += blockDim.x) idx[k] = runs.src[k];
      __syncthreads();
   }
}

// Runs of sortTileRows(typeSize) sorted rows of `in` into `out` (which may be `in`), the tiles
// grid-strided over the blocks.
__device__ void sortTiles(uint8_t* in, uint8_t* out, int32_t n, int32_t typeSize, RowCmpFn cmpFn) {
   const int32_t tileRows = sortTileRows(typeSize);
   if (tileRows < 2) { // a row does not fit a tile with its indices; runs of one row are sorted
      if (in != out) {
         copyBytes(out, in, static_cast<int64_t>(n) * typeSize, blockIdx.x * blockDim.x + threadIdx.x, gridDim.x * blockDim.x);
      }
      return;
   }
   uint8_t* tile = sortTile();
   const size_t rowBytes = (static_cast<size_t>(tileRows) * typeSize + 3) & ~static_cast<size_t>(3);
   int32_t* idx = reinterpret_cast<int32_t*>(tile + rowBytes);
   int32_t* tmp = idx + tileRows;
   for (int64_t base = static_cast<int64_t>(blockIdx.x) * tileRows; base < n; base += static_cast<int64_t>(gridDim.x) * tileRows) {
      const int32_t len = static_cast<int32_t>(min(static_cast<int64_t>(tileRows), n - base));
      copyBytes(tile, &in[base * typeSize], static_cast<int64_t>(len) * typeSize, threadIdx.x, blockDim.x);
      for (int32_t k = threadIdx.x; k < len; k += blockDim.x) idx[k] = k;
      __syncthreads();
      sortTileIndices(idx, tmp, len, tile, typeSize, cmpFn);
      for (int32_t k = threadIdx.x; k < len; k += blockDim.x) {
         copyRow(&out[(base + k) * typeSize], &tile[static_cast<int64_t>(idx[k]) * typeSize], typeSize);
      }
      __syncthreads(); // before the next tile reuses `tile`
   }
}

// One merge level of width w from `in` into `out`, staged through the shared tile: a block takes
// tileRows outputs at a time (w is a multiple of tileRows, so they lie in one pair of runs), loads
// the two input pieces they come from with coalesced copies and merges them from there. Where its
// next (up to kTileBatch) such tiles start in the left runs, one thread each finds out beforehand.
constexpr int32_t kTileBatch = 256;
__device__ void mergeLevelStaged(uint8_t* in, uint8_t* out, int32_t n, int32_t w, int32_t tileRows, int32_t typeSize, RowCmpFn cmpFn) {
   uint8_t* tile = sortTile();
   __shared__ int32_t leftBefore[kTileBatch], leftAfter[kTileBatch]; // left-run elements before a tile's first and after its last output
   const RowRuns global{in, out, typeSize, cmpFn};
   const int64_t tileStride = static_cast<int64_t>(gridDim.x) * tileRows;
   const int32_t batchTiles = min(kTileBatch, static_cast<int32_t>(blockDim.x));
   for (int64_t batch = static_cast<int64_t>(blockIdx.x) * tileRows; batch < n; batch += tileStride * batchTiles) {
      const int64_t mine = batch + threadIdx.x * tileStride;
      if (static_cast<int32_t>(threadIdx.x) < batchTiles && mine < n) {
         const int32_t outLo = static_cast<int32_t>(mine);
         const RunPair pair(outLo, w, n);
         leftBefore[threadIdx.x] = corank(global, pair.lo, pair.mid, pair.hi, outLo - pair.lo);
         leftAfter[threadIdx.x] = corank(global, pair.lo, pair.mid, pair.hi, outLo + min(tileRows, n - outLo) - pair.lo);
      }
      __syncthreads();
      for (int32_t t = 0; t < batchTiles && batch + t * tileStride < n; t++) {
         const int32_t outLo = static_cast<int32_t>(batch + t * tileStride);
         const int32_t len = min(tileRows, n - outLo);
         const RunPair pair(outLo, w, n);
         const int32_t leftLen = leftAfter[t] - leftBefore[t];
         const int32_t rightLo = pair.mid + (outLo - pair.lo - leftBefore[t]);
         copyBytes(tile, &in[static_cast<int64_t>(pair.lo + leftBefore[t]) * typeSize], static_cast<int64_t>(leftLen) * typeSize, threadIdx.x, blockDim.x);
         copyBytes(&tile[static_cast<int64_t>(leftLen) * typeSize], &in[static_cast<int64_t>(rightLo) * typeSize], static_cast<int64_t>(len - leftLen) * typeSize, threadIdx.x, blockDim.x);
         __syncthreads();
         const RowRuns staged{tile, &out[static_cast<int64_t>(outLo) * typeSize], typeSize, cmpFn};
         const int32_t per = len / static_cast<int32_t>(blockDim.x) + (len % blockDim.x != 0);
         const int32_t sliceLo = min(static_cast<int32_t>(threadIdx.x) * per, len);
         mergeSlice(staged, 0, leftLen, len, sliceLo, sliceLo + min(per, len - sliceLo));
         __syncthreads(); // before the next tile reuses `tile`
      }
   }
}

__device__ int32_t numMergeLevels(int32_t n, int32_t typeSize) {
   int32_t levels = 0;
   for (int64_t w = sortTileRows(typeSize); w < n; w *= 2) levels++;
   return levels;
}

// Merges the sorted tiles of `rows` level by level, alternating with `spare`; returns the buffer
// the last level wrote. Rows too large for the tile are merged without staging.
__device__ uint8_t* mergeLevels(cg::grid_group& grid, uint8_t* rows, uint8_t* spare, int32_t n, int32_t typeSize, RowCmpFn cmpFn) {
   const int32_t tileRows = sortTileRows(typeSize);
   for (int64_t w = tileRows; w < n; w *= 2) {
      if (tileRows > 1 && n / tileRows >= 4 * static_cast<int32_t>(gridDim.x)) {
         mergeLevelStaged(rows, spare, n, static_cast<int32_t>(w), tileRows, typeSize, cmpFn);
      } else {
         mergePathPass(RowRuns{rows, spare, typeSize, cmpFn}, n, static_cast<int32_t>(w), blockIdx.x * blockDim.x + threadIdx.x, gridDim.x * blockDim.x);
      }
      grid.sync();
      uint8_t* written = spare;
      spare = rows;
      rows = written;
   }
   return rows;
}
} // namespace

// The rows of the GrowingBuffer sorted into `out`; `spare` holds as many. The levels alternate
// between the two buffers, so the sort starts in the one that makes the last level write `out`.
extern "C" __device__ LINGODB_DEVICE_RT_KEEP LINGODB_DEVICE_RT_NOINLINE void _mlir_ciface_sortGrowingBufferCoop(uint8_t* growingBuf, RowCmpFn cmpFn, uint8_t* out, uint8_t* spare) {
   auto* buffer = reinterpret_cast<cudaRT::FlexibleBuffer*>(growingBuf);
   const int32_t n = buffer->getLen();
   const int32_t typeSize = buffer->getTypeSize();
   if (n == 0) return;
   cg::grid_group grid = cg::this_grid();
   uint8_t* rows = numMergeLevels(n, typeSize) % 2 == 0 ? out : spare;
   flattenChunks(buffer->getChunks(), rows, typeSize);
   grid.sync();
   sortTiles(rows, rows, n, typeSize, cmpFn);
   grid.sync();
   mergeLevels(grid, rows, rows == out ? spare : out, n, typeSize, cmpFn);
}

// Block 0 allocates the two buffers and publishes them here for the other blocks. A cooperative
// launch occupies the whole device, so one TopK read-out runs at a time.
__device__ static uint8_t* g_flatSortBuffers[2];

extern "C" __device__ uint8_t* sortFlatRowsCoop(uint8_t* rows, int32_t n, int32_t typeSize, RowCmpFn cmpFn) {
   if (n <= 0) return rows;
   cg::grid_group grid = cg::this_grid();
   if (blockIdx.x == 0 && threadIdx.x == 0) {
      for (uint8_t*& buffer : g_flatSortBuffers) buffer = static_cast<uint8_t*>(BumpAllocator::get().malloc(static_cast<size_t>(n) * typeSize));
   }
   grid.sync();
   uint8_t* sorted = g_flatSortBuffers[0];
   uint8_t* spare = g_flatSortBuffers[1];
   sortTiles(rows, sorted, n, typeSize, cmpFn);
   grid.sync();
   return mergeLevels(grid, sorted, spare, n, typeSize, cmpFn);
}
