#include "lingodb/runtime/GPU/CUDA/ResultTable.cuh"
#include "lingodb/runtime/GPU/CUDA/DeviceHeap.cuh"
#include "lingodb/runtime/GPU/gpu_rt_compat.h"

using cudaRT::GpuResultCursor;
using cudaRT::GpuResultTable;

namespace {
constexpr unsigned long long kPageBusy = 1;

// The page's pointer, allocating the page first if no one has. Called by one lane per group of
// lanes; a lane that finds another warp allocating waits for it.
template <class Rows>
__device__ uint8_t* ensurePage(Rows* rows, uint32_t rowWidth, uint32_t pageIndex) {
   auto* slot = reinterpret_cast<unsigned long long*>(&rows->pages[pageIndex]);
   unsigned long long p = *reinterpret_cast<volatile unsigned long long*>(slot);
   if (p != 0 && p != kPageBusy) return reinterpret_cast<uint8_t*>(p);
   if (p == 0 && atomicCAS(slot, 0ull, kPageBusy) == 0ull) {
      auto* page = reinterpret_cast<uint8_t*>(cudaRT::heapAlloc(Rows::pageRows(pageIndex) * rowWidth));
      __threadfence();
      atomicExch(slot, reinterpret_cast<unsigned long long>(page));
      return page;
   }
   while ((p = *reinterpret_cast<volatile unsigned long long*>(slot)) == kPageBusy) {
   }
   return reinterpret_cast<uint8_t*>(p);
}

// Points every column's cursor at `row`, whose page the caller has ensured.
template <class Rows>
__device__ void pointCursorsAt(GpuResultTable* table, Rows* rows, uint64_t row, GpuResultCursor* cursors, int32_t numColumns) {
   const uint32_t page = Rows::pageOf(row);
   uint8_t* pagePtr = *reinterpret_cast<uint8_t* volatile*>(&rows->pages[page]);
   const uint32_t inPage = static_cast<uint32_t>(row - Rows::pageStart(page));
   const uint32_t pageRows = static_cast<uint32_t>(Rows::pageRows(page));
   for (int32_t c = 0; c < numColumns; c++) {
      cursors[c] = GpuResultCursor{table, pagePtr, inPage, pageRows, static_cast<uint32_t>(c), 0};
   }
}

// The lanes that arrive together share one atomicAdd; any grouping of the lanes is fine, since
// each group's rows are its own.
template <class Rows>
__device__ void reserveRow(GpuResultTable* table, Rows* rows, GpuResultCursor* cursors, int32_t numColumns) {
   const unsigned long long mask = __activemask();
   const int lane = static_cast<int>(threadIdx.x % warpSize);
   const int leader = __ffsll(mask) - 1;
   const int numRows = __popcll(mask);
   const int rank = __popcll(mask & ((1ull << lane) - 1));
   unsigned long long first = 0;
   if (lane == leader) {
      first = atomicAdd(reinterpret_cast<unsigned long long*>(&rows->numRows), static_cast<unsigned long long>(numRows));
      const uint32_t firstPage = Rows::pageOf(first);
      const uint32_t lastPage = Rows::pageOf(first + numRows - 1);
      for (uint32_t p = firstPage; p <= lastPage; p++) ensurePage(rows, table->rowWidth, p);
   }
   first = __shfl_sync(mask, first, leader);
   pointCursorsAt(table, rows, first + rank, cursors, numColumns);
}
} // namespace

// The next free row, for the rows of an unsorted result: in the warp's builder if the table has
// builders (warps beyond their number share one, which the atomic allows), else in the table.
extern "C" __device__ void _mlir_ciface_reserveGpuResultRow(uint8_t* tablePtr, uint8_t* cursors, int32_t numColumns) {
   auto* table = reinterpret_cast<GpuResultTable*>(tablePtr);
   auto* to = reinterpret_cast<GpuResultCursor*>(cursors);
   if (table->builders) {
      const uint64_t warp = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / warpSize;
      reserveRow(table, &table->builders[warp % table->numBuilders], to, numColumns);
   } else {
      reserveRow(table, &table->rows, to, numColumns);
   }
}

// Row `row` of a sorted result, written at its sorted position.
extern "C" __device__ void _mlir_ciface_gpuResultRowAt(uint8_t* tablePtr, uint64_t row, uint8_t* cursors, int32_t numColumns) {
   auto* table = reinterpret_cast<GpuResultTable*>(tablePtr);
   auto* rows = &table->rows;
   using Rows = cudaRT::GpuResultRows;
   const unsigned long long mask = __activemask();
   const int lane = static_cast<int>(threadIdx.x % warpSize);
   const int leader = __ffsll(mask) - 1;
   unsigned long long lowest = row;
   unsigned long long highest = row;
   for (int src = 0; src < warpSize; src++) {
      if (mask & (1ull << src)) {
         const unsigned long long other = __shfl_sync(mask, static_cast<unsigned long long>(row), src);
         lowest = other < lowest ? other : lowest;
         highest = other > highest ? other : highest;
      }
   }
   if (lane == leader) {
      atomicMax(reinterpret_cast<unsigned long long*>(&rows->numRows), highest + 1);
      for (uint32_t p = Rows::pageOf(lowest); p <= Rows::pageOf(highest); p++) ensurePage(rows, table->rowWidth, p);
   }
   __syncwarp(mask);
   pointCursorsAt(table, rows, row, reinterpret_cast<GpuResultCursor*>(cursors), numColumns);
}

namespace {
__device__ inline uint8_t* valueSlot(const GpuResultCursor* cursor, uint32_t width) {
   const auto& column = cursor->table->columns()[cursor->column];
   return cursor->page + static_cast<uint64_t>(column.offset) * cursor->pageRows + static_cast<uint64_t>(cursor->inPage) * width;
}
__device__ inline uint8_t* validitySlot(const GpuResultCursor* cursor) {
   const auto& column = cursor->table->columns()[cursor->column];
   return cursor->page + static_cast<uint64_t>(column.offset + column.slotWidth) * cursor->pageRows + cursor->inPage;
}
} // namespace

namespace cudaRT {
// A null row is stored as zeros.
__device__ void resultSetFixed(const GpuResultCursor* cursor, bool valid, const uint8_t* value) {
   const uint32_t width = cursor->table->columns()[cursor->column].slotWidth;
   uint8_t* slot = valueSlot(cursor, width);
   switch (width) {
      case 1: *slot = valid ? *value : 0; break;
      case 2: *reinterpret_cast<uint16_t*>(slot) = valid ? *reinterpret_cast<const uint16_t*>(value) : 0; break;
      case 4: *reinterpret_cast<uint32_t*>(slot) = valid ? *reinterpret_cast<const uint32_t*>(value) : 0; break;
      case 8: *reinterpret_cast<uint64_t*>(slot) = valid ? *reinterpret_cast<const uint64_t*>(value) : 0; break;
      case 16: {
         auto* to = reinterpret_cast<uint64_t*>(slot);
         const auto* from = reinterpret_cast<const uint64_t*>(value);
         to[0] = valid ? from[0] : 0;
         to[1] = valid ? from[1] : 0;
         break;
      }
      default:
         for (uint32_t i = 0; i < width; i++) slot[i] = valid ? value[i] : 0;
   }
   *validitySlot(cursor) = valid ? 1 : 0;
}
__device__ void resultSetString(const GpuResultCursor* cursor, bool valid, __int128 value) {
   auto* to = reinterpret_cast<uint64_t*>(valueSlot(cursor, 16));
   const auto* from = reinterpret_cast<const uint64_t*>(&value);
   to[0] = valid ? from[0] : 0;
   to[1] = valid ? from[1] : 0;
   *validitySlot(cursor) = valid ? 1 : 0;
}
__device__ void resultSetBool(const GpuResultCursor* cursor, bool valid, bool value) {
   *valueSlot(cursor, 1) = valid && value ? 1 : 0;
   *validitySlot(cursor) = valid ? 1 : 0;
}
} // namespace cudaRT
