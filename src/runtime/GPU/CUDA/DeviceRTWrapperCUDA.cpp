// The DeviceMemoryFuncs of the CUDA/HIP backend (the cudaRT device runtime). Built only for
// that backend.
#include "lingodb/runtime/ArrowColumn.h"
#include "lingodb/runtime/ArrowTypeDescription.h"
#include "lingodb/runtime/GPU/CUDA/CudaMemPool.cuh"
#include "lingodb/runtime/GPU/CUDA/GpuHeap.cuh"
#include "lingodb/runtime/GPU/CUDA/GrowingBuffer.cuh"
#include "lingodb/runtime/GPU/CUDA/LazyJoinHashtable.cuh"
#include "lingodb/runtime/GPU/CUDA/OpenAddressingMultiMap.cuh"
#include "lingodb/runtime/GPU/CUDA/PreAggregationHashTable.cuh"
#include "lingodb/runtime/GPU/CUDA/ResultTable.cuh"
#include "lingodb/runtime/GPU/DeviceRTWrapper.h"
#include "lingodb/runtime/GPU/PooledDeviceMemoryManager.h"
#include "lingodb/utility/Setting.h"
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
#include <arrow/array.h>
#include <arrow/array/concatenate.h>
#include <arrow/buffer.h>
#include <arrow/type.h>
namespace runtime = lingodb::runtime;

void runtime::DeviceMemoryFuncs::initializeGrowingBufferOnCPU(uint8_t* growingBuffer, int32_t initCapacity, int32_t typeSize) {
   new (growingBuffer) cudaRT::GrowingBuffer(typeSize, initCapacity);
}

void runtime::DeviceMemoryFuncs::initializePreAggrFragmentOnCPU(uint8_t* fragment, int32_t typeSize) {
   new (fragment) cudaRT::PreAggregationHashtableFragment(typeSize);
}

uint8_t* runtime::DeviceMemoryFuncs::createHashIndexedView(uint8_t* growingBuffer) {
   auto* executionContext = runtime::getCurrentExecutionContext();
   assert(executionContext);
   uint8_t* stream = executionContext->getGPUMemManager().getThreadStream();
   return reinterpret_cast<uint8_t*>(cudaRT::buildHashIndexedView(reinterpret_cast<cudaRT::GrowingBuffer*>(growingBuffer), stream));
}
uint8_t* runtime::DeviceMemoryFuncs::createOpenAddressingMultiMap(uint8_t* growingBuffer, int32_t forceBloom) {
   auto* executionContext = runtime::getCurrentExecutionContext();
   assert(executionContext);
   uint8_t* stream = executionContext->getGPUMemManager().getThreadStream();
   return reinterpret_cast<uint8_t*>(cudaRT::buildOpenAddressingMultiMap(reinterpret_cast<cudaRT::GrowingBuffer*>(growingBuffer), stream, forceBloom));
}

uint8_t* runtime::DeviceMemoryFuncs::initHtFromFragMetadata(uint8_t* fragment) {
   auto* executionContext = runtime::getCurrentExecutionContext();
   assert(executionContext);
   uint8_t* stream = executionContext->getGPUMemManager().getThreadStream();
   return reinterpret_cast<uint8_t*>(cudaRT::initHtFromFrag(reinterpret_cast<cudaRT::PreAggregationHashtableFragment*>(fragment), stream));
}

uint8_t* runtime::DeviceMemoryFuncs::createHTiteratorOnCPU(uint8_t* hashtable, int32_t typeSize) {
   return getCPUIteratorHt(reinterpret_cast<cudaRT::PreAggregationHashtable*>(hashtable), typeSize);
}
uint8_t* runtime::DeviceMemoryFuncs::gpuHeapCreateGlobal(uint32_t maxElements, uint32_t typeSize, uint32_t capacity) {
   return ::gpuHeapCreateGlobal(maxElements, typeSize, capacity);
}
// cudaRT result tables are GpuResultTables (kGpuRowIndexedResultTable); these are metalRT's.
void runtime::DeviceMemoryFuncs::initGpuColumnBuilderOnCPU(uint8_t* builderPtr, int32_t typeSize, runtime::VarLen32 typeDescr) {
   assert(false && "cudaRT has no GpuColumnBuilder");
}
void runtime::DeviceMemoryFuncs::createGpuResultBuilders(uint8_t* table, int32_t numColumns) {
   assert(false && "cudaRT has no GpuColumnBuilder");
}
uint8_t* runtime::DeviceMemoryFuncs::finishGpuResultBuilders(uint8_t* table, int32_t column) {
   assert(false && "cudaRT has no GpuColumnBuilder");
   return nullptr;
}

namespace {
// Unsorted rows go to per-warp builders (as the CPU's thread-local column builders) instead of the table.
lingodb::utility::GlobalSetting<bool> resultBuildersSetting("system.gpu.result_builders", false);
} // namespace

void runtime::DeviceMemoryFuncs::initGpuResultTableOnCPU(uint8_t* tablePtr, int32_t numColumns) {
   std::memset(tablePtr, 0, cudaRT::GpuResultTable::sizeFor(numColumns));
   auto* table = reinterpret_cast<cudaRT::GpuResultTable*>(tablePtr);
   table->numColumns = numColumns;
   if (resultBuildersSetting.getValue()) {
      void* stream = runtime::getCurrentExecutionContext()->getGPUMemManager().getThreadStream();
      table->builders = mgpu_result_builders_create(&table->numBuilders, stream);
   }
}

void runtime::DeviceMemoryFuncs::initGpuResultColumnOnCPU(uint8_t* tablePtr, int32_t column, int32_t byteWidth, runtime::VarLen32 typeDescr) {
   auto* table = reinterpret_cast<cudaRT::GpuResultTable*>(tablePtr);
   auto& c = table->columns()[column];
   c.byteWidth = byteWidth;
   c.slotWidth = byteWidth > 0 ? byteWidth : (byteWidth == 0 ? 16 : 1);
   c.offset = table->rowWidth;
   table->rowWidth += c.slotWidth + 1;
   static_assert(sizeof(runtime::VarLen32) == sizeof(c.typeDescr));
   std::memcpy(c.typeDescr, &typeDescr, sizeof(c.typeDescr));
}

namespace {
struct FinishedGpuResultTable {
   std::vector<lingodb::runtime::ArrowColumn*> columns;
};
} // namespace

// One device pass packs every column into its Arrow buffers, which arrive in one host buffer; the
// arrays are views of it.
uint8_t* runtime::DeviceMemoryFuncs::finishGpuResultTable(uint8_t* tablePtr) {
   auto* table = reinterpret_cast<cudaRT::GpuResultTable*>(tablePtr);
   auto* executionContext = runtime::getCurrentExecutionContext();
   assert(executionContext);
   void* stream = executionContext->getGPUMemManager().getThreadStream();
   const uint32_t numColumns = table->numColumns;
   std::vector<uint64_t> stringBytes(numColumns, 0);
   uint64_t rows = 0;
   void* context = mgpu_result_finish_begin(table, &rows, stringBytes.data(), stream);
   const int64_t numRows = static_cast<int64_t>(rows);

   auto align = [](uint64_t x) { return (x + 63) & ~uint64_t(63); };
   const uint64_t bitmapBytes = (static_cast<uint64_t>(numRows) + 31) / 32 * 4;
   std::vector<cudaRT::GpuResultColumnOut> layout(numColumns);
   uint64_t total = align(numColumns * sizeof(uint64_t));
   for (uint32_t c = 0; c < numColumns; c++) {
      const auto& column = table->columns()[c];
      auto& out = layout[c];
      out.nullCount = c * sizeof(uint64_t);
      out.validity = total;
      total = align(total + bitmapBytes);
      out.values = total;
      if (column.byteWidth > 0) {
         total = align(total + numRows * column.byteWidth);
      } else if (column.byteWidth < 0) {
         total = align(total + bitmapBytes);
      } else {
         if (stringBytes[c] > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) throw std::runtime_error("GPU result string column exceeds 2 GiB");
         total = align(total + (numRows + 1) * sizeof(int32_t));
         out.data = total;
         total = align(total + stringBytes[c]);
      }
   }
   std::shared_ptr<arrow::Buffer> host = arrow::AllocateBuffer(total).ValueOrDie();
   mgpu_result_finish_end(context, layout.data(), total, host->mutable_data(), stream);

   auto* finished = new FinishedGpuResultTable;
   executionContext->registerState({finished, [](void* ptr) { delete reinterpret_cast<FinishedGpuResultTable*>(ptr); }});
   const int64_t bitmapLen = (numRows + 7) / 8;
   for (uint32_t c = 0; c < numColumns; c++) {
      const auto& column = table->columns()[c];
      const auto& out = layout[c];
      VarLen32 typeDescr;
      std::memcpy(&typeDescr, column.typeDescr, sizeof(typeDescr));
      auto type = parseArrowType(typeDescr.str());
      const int64_t nullCount = static_cast<int64_t>(*reinterpret_cast<const uint64_t*>(host->data() + out.nullCount));
      std::shared_ptr<arrow::Buffer> validity = nullCount ? arrow::SliceBuffer(host, out.validity, bitmapLen) : nullptr;
      std::shared_ptr<arrow::ArrayData> data;
      if (column.byteWidth > 0) {
         data = arrow::ArrayData::Make(type, numRows, {validity, arrow::SliceBuffer(host, out.values, numRows * column.byteWidth)}, nullCount);
      } else if (column.byteWidth < 0) {
         data = arrow::ArrayData::Make(type, numRows, {validity, arrow::SliceBuffer(host, out.values, bitmapLen)}, nullCount);
      } else {
         data = arrow::ArrayData::Make(type, numRows, {validity, arrow::SliceBuffer(host, out.values, (numRows + 1) * sizeof(int32_t)), arrow::SliceBuffer(host, out.data, stringBytes[c])}, nullCount);
      }
      auto chunked = std::make_shared<arrow::ChunkedArray>(std::vector<std::shared_ptr<arrow::Array>>{arrow::MakeArray(data)}, type);
      auto* col = new lingodb::runtime::ArrowColumn(chunked);
      executionContext->registerState({col, [](void* ptr) { delete reinterpret_cast<lingodb::runtime::ArrowColumn*>(ptr); }});
      finished->columns.push_back(col);
   }
   return reinterpret_cast<uint8_t*>(finished);
}

uint8_t* runtime::DeviceMemoryFuncs::gpuResultTableColumn(uint8_t* finishedTable, int32_t column) {
   return reinterpret_cast<uint8_t*>(reinterpret_cast<FinishedGpuResultTable*>(finishedTable)->columns[column]);
}

// Toggle cooperative kernel launch (defined in vendored/{Cuda,Hip}RuntimeWrappers.cpp) for the work-
// efficient device sort, which uses grid.sync() and so must be launched with cuLaunchCooperativeKernel.
extern "C" void mgpu_set_cooperative(int on);
void runtime::DeviceMemoryFuncs::setCooperativeLaunch(int on) { mgpu_set_cooperative(on); }
// StealBatch uses cudaRT's own counter (globalBatchId, RTDeviceFuncsIface.cu).
uint8_t* runtime::DeviceMemoryFuncs::getWorkStealingCounter() { return nullptr; }

// The CUDA/HIP device memory manager: the pooled manager over a CUDA memory pool.
std::unique_ptr<runtime::DeviceMemoryManager> runtime::createDeviceMemoryManager() {
   return std::make_unique<PooledDeviceMemoryManager>(std::make_unique<CUDAMemoryPool>(0, 1100 * mb));
}
