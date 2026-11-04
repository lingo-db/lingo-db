#include "lingodb/runtime/GPU/CUDA/CudaUtils.cuh"
#include "lingodb/runtime/GPU/CUDA/QueryAlloc.h"
#include "lingodb/runtime/GPU/CUDA/ResultTable.cuh"
#include "lingodb/runtime/GPU/gpu_rt_compat.h"

#include <vector>

// The finish of a GpuResultTable: one pass per column packs the rows into Arrow buffers in one
// device buffer, which is copied to the host in one copy. The result's rows are the table's own,
// then those of each per-warp builder in turn. String columns first need their byte counts: phase
// 1 scans their lengths into start offsets, the host then lays out the output, and phase 2 writes
// it.

namespace {
using cudaRT::GpuResultBuilder;
using cudaRT::GpuResultColumnOut;
using cudaRT::GpuResultRows;
using cudaRT::GpuResultTable;

constexpr int kFinishBlock = 256;
constexpr int kScanBlock = 1024;

// Where row `row` of the result is: its page, the page's rows and the row within the page.
struct RowSlot {
   const uint8_t* page;
   uint64_t pageRows;
   uint64_t inPage;
   __device__ const uint8_t* value(uint32_t offset, uint32_t width) const { return page + offset * pageRows + inPage * width; }
   __device__ bool valid(uint32_t offset, uint32_t width) const { return page[(offset + width) * pageRows + inPage]; }
};

struct Rows {
   uint8_t* tablePages[GpuResultRows::kMaxPages];
   uint64_t tableRows;
   const GpuResultBuilder* builders;
   const unsigned long long* builderStarts; // exclusive scan of the builders' rows, numBuilders + 1
   uint32_t numBuilders;

   __device__ RowSlot at(uint64_t row) const {
      if (row < tableRows) {
         const uint32_t page = GpuResultRows::pageOf(row);
         return {tablePages[page], GpuResultRows::pageRows(page), row - GpuResultRows::pageStart(page)};
      }
      row -= tableRows;
      uint32_t lo = 0, hi = numBuilders; // the last builder whose start is <= row
      while (hi - lo > 1) {
         const uint32_t mid = (lo + hi) / 2;
         if (builderStarts[mid] <= row) lo = mid;
         else hi = mid;
      }
      row -= builderStarts[lo];
      const uint32_t page = GpuResultBuilder::pageOf(row);
      return {builders[lo].pages[page], GpuResultBuilder::pageRows(page), row - GpuResultBuilder::pageStart(page)};
   }
};

// Every thread of the block takes part: rows are thread ids, so each 32 lanes write one word of
// the bitmap of `bits`, and the rows in range but invalid are counted.
__device__ inline void writeBitmaps(uint32_t* bitmap, bool bit, uint32_t* validity, bool inRange, bool valid, unsigned long long* nullCount, uint64_t row) {
   const unsigned long long bits = LINGODB_FULL_BALLOT(bit);
   const unsigned long long valids = LINGODB_FULL_BALLOT(valid);
   const unsigned long long nulls = LINGODB_FULL_BALLOT(inRange && !valid);
   const int lane = static_cast<int>(threadIdx.x % warpSize);
   if ((lane & 31) == 0 && inRange) {
      if (bitmap) bitmap[row / 32] = static_cast<uint32_t>(bits >> lane);
      validity[row / 32] = static_cast<uint32_t>(valids >> lane);
   }
   if (lane == 0 && nulls) atomicAdd(nullCount, static_cast<unsigned long long>(__popcll(nulls)));
}

__global__ void fixedColumnKernel(Rows rows, uint32_t offset, uint32_t width, uint64_t numRows, uint8_t* values, uint32_t* validity, unsigned long long* nullCount) {
   const uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
   const bool inRange = row < numRows;
   bool valid = false;
   if (inRange) {
      const RowSlot slot = rows.at(row);
      const uint8_t* from = slot.value(offset, width);
      uint8_t* to = values + row * width;
      switch (width) {
         case 1: *to = *from; break;
         case 2: *reinterpret_cast<uint16_t*>(to) = *reinterpret_cast<const uint16_t*>(from); break;
         case 4: *reinterpret_cast<uint32_t*>(to) = *reinterpret_cast<const uint32_t*>(from); break;
         case 8: *reinterpret_cast<uint64_t*>(to) = *reinterpret_cast<const uint64_t*>(from); break;
         case 16:
            reinterpret_cast<uint64_t*>(to)[0] = reinterpret_cast<const uint64_t*>(from)[0];
            reinterpret_cast<uint64_t*>(to)[1] = reinterpret_cast<const uint64_t*>(from)[1];
            break;
         default:
            for (uint32_t i = 0; i < width; i++) to[i] = from[i];
      }
      valid = slot.valid(offset, width);
   }
   writeBitmaps(nullptr, false, validity, inRange, valid, nullCount, row);
}

__global__ void boolColumnKernel(Rows rows, uint32_t offset, uint64_t numRows, uint32_t* values, uint32_t* validity, unsigned long long* nullCount) {
   const uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
   const bool inRange = row < numRows;
   const RowSlot slot = inRange ? rows.at(row) : RowSlot{};
   const bool value = inRange && *slot.value(offset, 1);
   const bool valid = inRange && slot.valid(offset, 1);
   writeBitmaps(values, value, validity, inRange, valid, nullCount, row);
}

// lengths has numRows + 1 entries, the last one 0, so that its exclusive scan ends in the total.
__global__ void stringLengthsKernel(Rows rows, uint32_t offset, uint64_t numRows, unsigned long long* lengths) {
   const uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
   if (row >= numRows) return;
   const RowSlot slot = rows.at(row);
   lengths[row] = slot.valid(offset, 16) ? *reinterpret_cast<const uint32_t*>(slot.value(offset, 16)) : 0;
}

// VarLen32: [len u32][12 bytes inline] for len <= 12, else [len u32][first4 u32][(ptr << 2) | tag u64].
__global__ void stringColumnKernel(Rows rows, uint32_t offset, uint64_t numRows, const unsigned long long* starts, int32_t* offsets, uint8_t* data, uint32_t* validity, unsigned long long* nullCount) {
   const uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
   const bool inRange = row < numRows;
   bool valid = false;
   if (inRange) {
      const RowSlot rowSlot = rows.at(row);
      valid = rowSlot.valid(offset, 16);
      offsets[row] = static_cast<int32_t>(starts[row]);
      if (row == numRows - 1) offsets[numRows] = static_cast<int32_t>(starts[numRows]);
      if (valid) {
         const uint8_t* slot = rowSlot.value(offset, 16);
         const uint32_t len = *reinterpret_cast<const uint32_t*>(slot);
         const uint8_t* from = len <= 12 ? slot + 4 : reinterpret_cast<const uint8_t*>(*reinterpret_cast<const uint64_t*>(slot + 8) >> 2);
         uint8_t* to = data + starts[row];
         for (uint32_t i = 0; i < len; i++) to[i] = from[i];
      }
   }
   writeBitmaps(nullptr, false, validity, inRange, valid, nullCount, row);
}

__global__ void scanBlocksKernel(unsigned long long* values, uint64_t n, unsigned long long* blockSums) {
   __shared__ unsigned long long partial[kScanBlock];
   const uint64_t i = static_cast<uint64_t>(blockIdx.x) * kScanBlock + threadIdx.x;
   const unsigned long long own = i < n ? values[i] : 0;
   partial[threadIdx.x] = own;
   __syncthreads();
   for (int step = 1; step < kScanBlock; step <<= 1) {
      const unsigned long long before = threadIdx.x >= step ? partial[threadIdx.x - step] : 0;
      __syncthreads();
      partial[threadIdx.x] += before;
      __syncthreads();
   }
   if (i < n) values[i] = partial[threadIdx.x] - own;
   if (threadIdx.x == kScanBlock - 1) blockSums[blockIdx.x] = partial[threadIdx.x];
}

__global__ void addBlockStartsKernel(unsigned long long* values, uint64_t n, const unsigned long long* blockStarts) {
   const uint64_t i = static_cast<uint64_t>(blockIdx.x) * kScanBlock + threadIdx.x;
   if (i < n) values[i] += blockStarts[blockIdx.x];
}

uint32_t blocksFor(uint64_t n, int block) { return static_cast<uint32_t>((n + block - 1) / block); }

void exclusiveScan(unsigned long long* values, uint64_t n, cudaStream_t stream) {
   const uint32_t numBlocks = blocksFor(n, kScanBlock);
   unsigned long long* blockSums = nullptr;
   CHECK_CUDA_ERROR(cudaMallocAsync(&blockSums, numBlocks * sizeof(unsigned long long), stream));
   scanBlocksKernel<<<numBlocks, kScanBlock, 0, stream>>>(values, n, blockSums);
   if (numBlocks > 1) {
      exclusiveScan(blockSums, numBlocks, stream);
      addBlockStartsKernel<<<numBlocks, kScanBlock, 0, stream>>>(values, n, blockSums);
   }
   CHECK_CUDA_ERROR(cudaFreeAsync(blockSums, stream));
}

// counts has numBuilders + 1 entries, the last one 0, so that its exclusive scan ends in the total.
__global__ void builderRowsKernel(const GpuResultBuilder* builders, uint32_t numBuilders, unsigned long long* counts) {
   const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
   if (b <= numBuilders) counts[b] = b < numBuilders ? builders[b].numRows : 0;
}

struct FinishContext {
   Rows rows;
   uint64_t numRows;
   std::vector<cudaRT::GpuResultColumn> columns;
   std::vector<unsigned long long*> stringStarts; // per column, null for non-strings
   unsigned long long* builderStarts;
};
} // namespace

extern "C" GpuResultBuilder* mgpu_result_builders_create(uint32_t* numBuilders, void* streamPtr) {
   auto stream = reinterpret_cast<cudaStream_t>(streamPtr);
   int device = 0, sms = 0, threadsPerSM = 0, warp = 0;
   CHECK_CUDA_ERROR(cudaGetDevice(&device));
   CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
   CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&threadsPerSM, cudaDevAttrMaxThreadsPerMultiProcessor, device));
   CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&warp, cudaDevAttrWarpSize, device));
   *numBuilders = static_cast<uint32_t>(sms * (threadsPerSM / warp));
   const size_t bytes = *numBuilders * sizeof(GpuResultBuilder);
   GpuResultBuilder* builders = nullptr;
   CHECK_CUDA_ERROR(cudaMallocAsync(&builders, bytes, stream));
   CHECK_CUDA_ERROR(cudaMemsetAsync(builders, 0, bytes, stream));
   mgpu_track_query_alloc(builders);
   return builders;
}

extern "C" void* mgpu_result_finish_begin(const GpuResultTable* table, uint64_t* numRows, uint64_t* stringBytes, void* streamPtr) {
   auto stream = reinterpret_cast<cudaStream_t>(streamPtr);
   auto* context = new FinishContext{};
   Rows& rows = context->rows;
   for (uint32_t p = 0; p < GpuResultRows::kMaxPages; p++) rows.tablePages[p] = table->rows.pages[p];
   rows.tableRows = table->rows.numRows;
   rows.builders = table->builders;
   rows.numBuilders = table->numBuilders;
   unsigned long long builderRows = 0;
   if (table->builders) {
      const uint32_t n = table->numBuilders;
      CHECK_CUDA_ERROR(cudaMallocAsync(&context->builderStarts, (n + 1) * sizeof(unsigned long long), stream));
      builderRowsKernel<<<blocksFor(n + 1, kFinishBlock), kFinishBlock, 0, stream>>>(table->builders, n, context->builderStarts);
      exclusiveScan(context->builderStarts, n + 1, stream);
      CHECK_CUDA_ERROR(cudaMemcpyAsync(&builderRows, context->builderStarts + n, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
      rows.builderStarts = context->builderStarts;
   }
   context->numRows = rows.tableRows + builderRows;
   context->columns.assign(table->columns(), table->columns() + table->numColumns);
   context->stringStarts.assign(table->numColumns, nullptr);
   const uint64_t n = context->numRows;
   std::vector<unsigned long long> totals(table->numColumns, 0);
   for (uint32_t c = 0; c < table->numColumns; c++) {
      if (context->columns[c].byteWidth != 0 || n == 0) continue;
      unsigned long long* starts = nullptr;
      CHECK_CUDA_ERROR(cudaMallocAsync(&starts, (n + 1) * sizeof(unsigned long long), stream));
      CHECK_CUDA_ERROR(cudaMemsetAsync(starts + n, 0, sizeof(unsigned long long), stream));
      {
         KernelLaunchTimer timer("LIB_resultStringLengths", stream);
         stringLengthsKernel<<<blocksFor(n, kFinishBlock), kFinishBlock, 0, stream>>>(rows, context->columns[c].offset, n, starts);
         exclusiveScan(starts, n + 1, stream);
      }
      CHECK_CUDA_ERROR(cudaMemcpyAsync(&totals[c], starts + n, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
      context->stringStarts[c] = starts;
   }
   CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
   *numRows = n;
   for (uint32_t c = 0; c < table->numColumns; c++) stringBytes[c] = totals[c];
   return context;
}

extern "C" void mgpu_result_finish_end(void* contextPtr, const GpuResultColumnOut* layout, uint64_t totalBytes, uint8_t* hostOut, void* streamPtr) {
   auto stream = reinterpret_cast<cudaStream_t>(streamPtr);
   auto* context = reinterpret_cast<FinishContext*>(contextPtr);
   const uint64_t n = context->numRows;
   uint8_t* out = nullptr;
   CHECK_CUDA_ERROR(cudaMallocAsync(&out, totalBytes, stream));
   CHECK_CUDA_ERROR(cudaMemsetAsync(out, 0, totalBytes, stream));
   if (n > 0) {
      KernelLaunchTimer timer("LIB_resultFinish", stream);
      const uint32_t numBlocks = blocksFor(n, kFinishBlock);
      for (size_t c = 0; c < context->columns.size(); c++) {
         const auto& column = context->columns[c];
         const auto& to = layout[c];
         auto* validity = reinterpret_cast<uint32_t*>(out + to.validity);
         auto* nullCount = reinterpret_cast<unsigned long long*>(out + to.nullCount);
         if (column.byteWidth > 0) {
            fixedColumnKernel<<<numBlocks, kFinishBlock, 0, stream>>>(context->rows, column.offset, column.slotWidth, n, out + to.values, validity, nullCount);
         } else if (column.byteWidth < 0) {
            boolColumnKernel<<<numBlocks, kFinishBlock, 0, stream>>>(context->rows, column.offset, n, reinterpret_cast<uint32_t*>(out + to.values), validity, nullCount);
         } else {
            stringColumnKernel<<<numBlocks, kFinishBlock, 0, stream>>>(context->rows, column.offset, n, context->stringStarts[c], reinterpret_cast<int32_t*>(out + to.values), out + to.data, validity, nullCount);
         }
      }
   }
   CHECK_CUDA_ERROR(cudaGetLastError());
   CHECK_CUDA_ERROR(cudaMemcpyAsync(hostOut, out, totalBytes, cudaMemcpyDeviceToHost, stream));
   CHECK_CUDA_ERROR(cudaFreeAsync(out, stream));
   for (auto* starts : context->stringStarts) {
      if (starts) CHECK_CUDA_ERROR(cudaFreeAsync(starts, stream));
   }
   if (context->builderStarts) CHECK_CUDA_ERROR(cudaFreeAsync(context->builderStarts, stream));
   CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
   delete context;
}
