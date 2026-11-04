// The DeviceMemoryFuncs of the Metal backend that DeviceRTWrapper.cpp does not implement for every
// backend.
#include "lingodb/runtime/ArrowColumn.h"
#include "lingodb/runtime/ArrowTypeDescription.h"
#include "lingodb/runtime/GPU/DeviceRTWrapper.h"
#include "lingodb/runtime/GPU/METAL/GpuColumnBuilder.h"
#include "lingodb/runtime/GPU/METAL/GpuHeap.h"
#include "lingodb/runtime/GPU/METAL/GrowingBuffer.h"
#include "lingodb/runtime/GPU/METAL/MetalKernelLaunch.h"
#include "lingodb/runtime/GPU/METAL/MetalLaunchGeometry.h"
#include "lingodb/runtime/GPU/METAL/MetalMemoryManager.h"
#include "lingodb/runtime/GPU/METAL/OpenAddressingMultiMap.h"
#include "lingodb/runtime/GPU/METAL/PreAggregationHashTable.h"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <iostream>
#include <limits>
#include <arrow/array.h>
#include <arrow/buffer.h>
#include <arrow/type.h>
namespace runtime = lingodb::runtime;

// ── GpuColumnBuilder result materialization ──────────────────────────────────
// Like cudaRT's, except that the device-written pointers are GPU virtual addresses, which
// MetalUnifiedHeap::toHost rebases.
namespace {
// Copies the first `numElements` elements of `buffer` (elemSize bytes each) to `dst`.
void copyElements(runtime::MetalMemoryManager& mm, metalRT::FlexibleBuffer& buffer, uint8_t* dst, int64_t numElements, int64_t elemSize) {
   const int32_t numChunks = buffer.numChunks();
   if (numChunks <= 0) return;
   const auto* chunks = reinterpret_cast<metalRT::Buffer*>(mm.heap().toHost(buffer.getChunks().payLoad));
   int64_t copied = 0;
   for (int32_t i = 0; i < numChunks && copied < numElements; i++) {
      const int64_t n = std::min<int64_t>(chunks[i].numElements, numElements - copied);
      memcpy(dst + copied * elemSize, mm.heap().toHost(chunks[i].ptr), n * elemSize);
      copied += n;
   }
}

// A bitmap of one bit per byte of `bytes`, 1 where the byte is non-zero.
std::shared_ptr<arrow::Buffer> packBits(const std::vector<uint8_t>& bytes) {
   auto bits = arrow::AllocateBuffer((static_cast<int64_t>(bytes.size()) + 7) / 8).ValueOrDie();
   memset(bits->mutable_data(), 0, bits->size());
   for (size_t i = 0; i < bytes.size(); i++) {
      if (bytes[i]) bits->mutable_data()[i / 8] |= static_cast<uint8_t>(1u << (i % 8));
   }
   return bits;
}

// One Arrow array from `count` builders of one column, their rows in builder order. Most builders
// of a small result are empty, so each is read once to find the non-empty ones.
std::shared_ptr<arrow::Array> arrowArrayFrom(runtime::MetalMemoryManager& mm, metalRT::GpuColumnBuilder* builders, uint32_t count, const std::shared_ptr<arrow::DataType>& type) {
   const metalRT::GpuColumnBuilder& first = builders[0];
   std::vector<metalRT::GpuColumnBuilder*> used;
   int64_t numRows = 0, numBytes = 0;
   for (uint32_t b = 0; b < count; b++) {
      if (const int64_t rows = builders[b].valuesOrOffsets.getLen()) {
         used.push_back(&builders[b]);
         numRows += rows;
         numBytes += builders[b].varLenData.getLen();
      }
   }
   std::vector<uint8_t> valid(numRows, 0);
   int64_t row = 0;
   for (auto* builder : used) {
      copyElements(mm, builder->validityBytes, valid.data() + row, builder->valuesOrOffsets.getLen(), 1);
      row += builder->valuesOrOffsets.getLen();
   }
   const int64_t nullCount = std::count(valid.begin(), valid.end(), 0);
   std::shared_ptr<arrow::Buffer> bitmap = nullCount ? packBits(valid) : nullptr;
   if (first.isBool()) {
      std::vector<uint8_t> bytes(numRows, 0);
      row = 0;
      for (auto* builder : used) {
         copyElements(mm, builder->valuesOrOffsets, bytes.data() + row, builder->valuesOrOffsets.getLen(), 1);
         row += builder->valuesOrOffsets.getLen();
      }
      return arrow::MakeArray(arrow::ArrayData::Make(type, numRows, {bitmap, packBits(bytes)}, nullCount));
   }
   if (!first.isVariableLength()) {
      auto values = arrow::AllocateBuffer(numRows * first.byteWidth).ValueOrDie();
      row = 0;
      for (auto* builder : used) {
         copyElements(mm, builder->valuesOrOffsets, values->mutable_data() + row * first.byteWidth, builder->valuesOrOffsets.getLen(), first.byteWidth);
         row += builder->valuesOrOffsets.getLen();
      }
      return arrow::MakeArray(arrow::ArrayData::Make(type, numRows, {bitmap, std::move(values)}, nullCount));
   }
   // The device writes each row's start offset within its builder's bytes; Arrow wants offsets into
   // the concatenated bytes, and also the end of the last row.
   auto offsets = arrow::AllocateBuffer((numRows + 1) * sizeof(int32_t)).ValueOrDie();
   auto data = arrow::AllocateBuffer(numBytes).ValueOrDie();
   auto* offsetData = reinterpret_cast<int32_t*>(offsets->mutable_data());
   int64_t byte = 0;
   row = 0;
   for (auto* builder : used) {
      const int64_t rows = builder->valuesOrOffsets.getLen();
      const int64_t bytes = builder->varLenData.getLen();
      copyElements(mm, builder->valuesOrOffsets, offsets->mutable_data() + row * sizeof(int32_t), rows, sizeof(int32_t));
      for (int64_t i = row; i < row + rows; i++) offsetData[i] += static_cast<int32_t>(byte);
      copyElements(mm, builder->varLenData, data->mutable_data() + byte, bytes, 1);
      row += rows;
      byte += bytes;
   }
   offsetData[numRows] = static_cast<int32_t>(numBytes);
   return arrow::MakeArray(arrow::ArrayData::Make(type, numRows, {bitmap, std::move(offsets), std::move(data)}, nullCount));
}
} // namespace

void runtime::DeviceMemoryFuncs::initGpuColumnBuilderOnCPU(uint8_t* builder, int32_t typeSize, runtime::VarLen32 typeDescr) {
   static_assert(sizeof(runtime::VarLen32) == sizeof(metalRT::GpuColumnBuilder::typeDescrRaw));
   new (builder) metalRT::GpuColumnBuilder(MetalMemoryManager::current().heap().deviceHeapOnDevice(), typeSize, reinterpret_cast<const uint8_t*>(&typeDescr));
}

// As cudaRT's mgpu_result_builders_create: one builder per resident simdgroup, here per column,
// each a copy of the column's template.
void runtime::DeviceMemoryFuncs::createGpuResultBuilders(uint8_t* table, int32_t numColumns) {
   auto& mm = MetalMemoryManager::current();
   auto* header = reinterpret_cast<metalRT::GpuResultBuilders*>(table);
   auto* templates = reinterpret_cast<metalRT::GpuColumnBuilder*>(table + sizeof(metalRT::GpuResultBuilders));
   const uint32_t numBuilders = MetalLaunchGeometry::residentSimdgroups();
   constexpr size_t builderSize = sizeof(metalRT::GpuColumnBuilder);
   uint8_t* builders = mm.getPtrForArray(static_cast<size_t>(numBuilders) * numColumns * builderSize);
   for (int32_t c = 0; c < numColumns; c++) {
      mm.fillSlots(builders + c * numBuilders * builderSize, builderSize, numBuilders, reinterpret_cast<const uint8_t*>(&templates[c]), builderSize);
   }
   header->builders = reinterpret_cast<metalRT::GpuColumnBuilder*>(builders);
   header->numBuilders = numBuilders;
}

uint8_t* runtime::DeviceMemoryFuncs::finishGpuResultBuilders(uint8_t* table, int32_t column) {
   auto* executionContext = runtime::getCurrentExecutionContext();
   assert(executionContext);
   auto& mm = MetalMemoryManager::current();
   mm.commitAndWait(); // the kernels that append are only encoded so far
   const auto* header = reinterpret_cast<const metalRT::GpuResultBuilders*>(table);
   const auto* templates = reinterpret_cast<const metalRT::GpuColumnBuilder*>(table + sizeof(metalRT::GpuResultBuilders));
   auto* builders = reinterpret_cast<metalRT::GpuColumnBuilder*>(mm.heap().toHost(reinterpret_cast<uint8_t*>(header->builders))) + static_cast<size_t>(column) * header->numBuilders;
   runtime::VarLen32 typeDescr = *reinterpret_cast<const runtime::VarLen32*>(templates[column].typeDescrRaw);
   auto type = parseArrowType(typeDescr.str());
   auto array = arrowArrayFrom(mm, builders, header->numBuilders, type);
   auto* col = new lingodb::runtime::ArrowColumn(std::make_shared<arrow::ChunkedArray>(std::vector<std::shared_ptr<arrow::Array>>{array}, type));
   executionContext->registerState({col, [](void* ptr) { delete reinterpret_cast<lingodb::runtime::ArrowColumn*>(ptr); }});
   return reinterpret_cast<uint8_t*>(col);
}

// ── Join / group-by state setup ──────────────────────────────────────────────
// Pointer conventions per call site (see the emitted host module):
//  - initialize*OnCPU get plain malloc'd host temps that the generated code then byte-copies
//    into the shared heap via threadSendToGPUSync -> construct in place, no rebase. Embedded
//    pointers (Vec::heap) must be GPU virtual addresses since kernels dereference the copy.
//  - createOpenAddressingMultiMap / initHtFromFragMetadata get heap pointers (GPU VAs from
//    getPtrForArray/getZeroedPtrForArray) and their results feed kernel launches -> rebase
//    with MetalUnifiedHeap::toHost for host reads/writes, return GPU VAs.

void runtime::DeviceMemoryFuncs::initializeGrowingBufferOnCPU(uint8_t* buf, int32_t initCapacity, int32_t typeSize) {
   auto& mm = MetalMemoryManager::current();
   auto* heapDev = mm.heap().deviceHeapOnDevice();
   new (reinterpret_cast<metalRT::GrowingBuffer*>(buf)) metalRT::GrowingBuffer(heapDev, typeSize, initCapacity);
}

void runtime::DeviceMemoryFuncs::initializePreAggrFragmentOnCPU(uint8_t* buf, int32_t typeSize) {
   auto& mm = MetalMemoryManager::current();
   auto* heapDev = mm.heap().deviceHeapOnDevice();
   new (reinterpret_cast<metalRT::PreAggregationHashtableFragment*>(buf)) metalRT::PreAggregationHashtableFragment(typeSize, heapDev);
}

// `forceBloom` arrived with the CUDA/HIP per-map bloom toggle (subop.filter_empty_list),
// where it overrides the size heuristic gating the bloom filter on the table exceeding
// ~1.5x L2. Metal has no such heuristic to override: its gate is already "always on
// unless LINGODB_GPU_BLOOM=0" (measured to win or tie across all 10 SSB join queries even
// for cache-resident dimension tables, see below), so forcing it on is the default and
// the flag is a no-op. If Metal ever grows a size heuristic, honour it here.
uint8_t* runtime::DeviceMemoryFuncs::createOpenAddressingMultiMap(uint8_t* buf, int32_t /*forceBloom*/) {
   // Fully on-device: prepOpenAddressing sizes the table from the merged buffer's
   // length and allocates it from the device heap, zeroOpenAddressing clears it,
   // buildOpenAddressing fills it -- all ordered by command-buffer encode order.
   // No host readback, so no commitAndWait: this used to cost one synchronous
   // commit round trip per dimension table (the host read the buffer length to
   // size the table); now the entire pre-probe phase of a query batches into a
   // single command buffer.
   auto* viewDev = reinterpret_cast<metalRT::OpenAddressingMultiMap*>(getPtrForArray(sizeof(metalRT::OpenAddressingMultiMap)));
   // Bloom prefilter gate. CUDA gates on the table exceeding ~1.5x L2 (there the win
   // is avoiding DRAM-latency probe misses, and a cache-resident table makes the bloom
   // pure overhead). On Metal the measured win is different -- a bloom-negative skips
   // the bucket walk AND the single_match ScanList's warp-buffer staging entirely --
   // so it pays off even for cache-resident dimension tables (A/B across all 10 SSB
   // join queries: bloom-on wins or ties at SF10, wash at SF1). Default: always on
   // (threshold 0); LINGODB_GPU_BLOOM=0 force-disables.
   static const uint64_t bloomThresholdBytes = [] {
      const char* env = getenv("LINGODB_GPU_BLOOM");
      if (env && env[0] == '0') return std::numeric_limits<uint64_t>::max();
      return uint64_t{0};
   }();
   {
      void* ctx = MetalKernelLaunch::beginKernelLaunch("metalRT::prepOpenAddressing");
      MetalKernelLaunch::setBufferArg(ctx, buf, 0);
      MetalKernelLaunch::setBufferArg(ctx, viewDev, 1);
      MetalKernelLaunch::setHeapBufferArg(ctx, 2);
      MetalKernelLaunch::setScalarArg(ctx, &bloomThresholdBytes, sizeof(bloomThresholdBytes), 3);
      MetalKernelLaunch::dispatchKernel(ctx, 1, 1, 1, 1, 1, 1);
   }
   {
      void* ctx = MetalKernelLaunch::beginKernelLaunch("metalRT::zeroOpenAddressing");
      MetalKernelLaunch::setBufferArg(ctx, viewDev, 0);
      MetalKernelLaunch::dispatchKernel(ctx, -1, 1, 1, -1, 1, 1);
   }
   // Probe scheme: 0 = linear, 1 = triangular-quadratic (offset i(i+1)/2), 2 = double-hash
   // (offset i*step, step odd from basePos). Same variable, same default and same three values
   // as cudaRT's buildOpenAddressingMultiMap.
   //
   // This build kernel and the probe emitted by ScanListOALowering MUST walk the SAME sequence:
   // a probe stepping differently than the build did terminates at the wrong empty slot and
   // reports "not found" for keys that are present. That is precisely what a Metal-only
   // LINGODB_TRIANGULAR_PROBE (default 0) alongside the lowering's LINGODB_OA_PROBE (default 1)
   // used to do -- quietly, ~4% too few join rows, varying run to run -- so there is now ONE
   // variable read the same way on both sides, the same discipline as the scratch-agg gate.
   // (That mismatch, fixed in 3d998e22, is also the "intermittent wrong SF10 join results"
   // that kept triangular opt-in on Metal; with the sequences agreeing it is on by default.)
   static const uint32_t probeScheme = [] {
      const char* env = getenv("LINGODB_OA_PROBE");
      const uint32_t v = env ? static_cast<uint32_t>(atoi(env)) : 1u;
      return v <= 2u ? v : 1u;
   }();
   // Prefix-sum chunk layout for the build's element->chunk mapping (see
   // FlexibleBufferLayoutHandle). Built by a kernel rather than on the host like cudaRT's
   // hostBuildBufferLayout, so no commitAndWait is needed to read the chunk descriptors: the
   // host only allocates this small zeroed handle and never reads it back. ONE threadgroup of at
   // most kLayoutScanTile threads (the scan's tile width).
   uint8_t* layoutDev = getZeroedPtrForArray(sizeof(metalRT::FlexibleBufferLayoutHandle));
   // LINGODB_HT_BUILD_LINEAR forces the legacy linear traversal, same knob and same purpose as
   // cudaRT's. Skipping the prep dispatch is enough: the handle is zeroed, so useIndexed stays 0
   // and the build kernel takes the linear iterator.
   static const bool forceLinearBuild = getenv("LINGODB_HT_BUILD_LINEAR") != nullptr;
   if (!forceLinearBuild) {
      void* ctx = MetalKernelLaunch::beginKernelLaunch("metalRT::prepBufferLayout");
      MetalKernelLaunch::setBufferArg(ctx, buf, 0);
      MetalKernelLaunch::setBufferArg(ctx, layoutDev, 1);
      MetalKernelLaunch::setHeapBufferArg(ctx, 2);
      MetalKernelLaunch::dispatchKernel(ctx, 1, 1, 1, -1, 1, 1);
   }
   {
      void* ctx = MetalKernelLaunch::beginKernelLaunch("metalRT::buildOpenAddressing");
      MetalKernelLaunch::setBufferArg(ctx, buf, 0);
      MetalKernelLaunch::setBufferArg(ctx, viewDev, 1);
      MetalKernelLaunch::setScalarArg(ctx, &probeScheme, sizeof(probeScheme), 2);
      MetalKernelLaunch::setBufferArg(ctx, layoutDev, 3);
      MetalKernelLaunch::dispatchKernel(ctx, -1, 1, 1, -1, 1, 1);
   }
   return reinterpret_cast<uint8_t*>(viewDev);
}

uint8_t* runtime::DeviceMemoryFuncs::initHtFromFragMetadata(uint8_t* frag) {
   // `frag` is the persistent kernel-local slot array [liveCount(8) | (marker|fragment)...].
   // Mirrors cudaRT initHtFromFrag: allocate + zero just the HT struct, then let the on-device
   // prep kernels size and allocate the partition directories from the device heap and presize
   // the flat result buffer. Ordered before the merge kernel by command-buffer encode order.
   uint8_t* htDev = getZeroedPtrForArray(sizeof(metalRT::PreAggregationHashtable));
   // Default on; LINGODB_NO_SCRATCH_AGG (set to anything) disables. Same gate as the
   // lowering's constructScratch selection and LookupPreAggrHtFragment's contentionMode --
   // all three must agree, and they run in one process. (This used to read a Metal-only
   // LINGODB_SCRATCH_AGG and claim cudaRT had no off switch; both stopped being true.)
   static const bool useScratchAgg = !getenv("LINGODB_NO_SCRATCH_AGG");
   if (useScratchAgg) {
      // Simdgroup-scratch pre-pass (mirrors CUDA's scatterFragmentScratchKernel): flush every
      // fragment's claimed scratch slots into its partition buffers BEFORE prepHtFromFrag
      // sizes the directories from the partition lengths.
      void* ctx = MetalKernelLaunch::beginKernelLaunch("metalRT::scatterFragmentScratch");
      MetalKernelLaunch::setBufferArg(ctx, frag, 0);
      MetalKernelLaunch::dispatchKernel(ctx, -1, 1, 1, -1, 1, 1);
   }
   {
      void* ctx = MetalKernelLaunch::beginKernelLaunch("metalRT::prepHtFromFrag");
      MetalKernelLaunch::setBufferArg(ctx, frag, 0);
      MetalKernelLaunch::setBufferArg(ctx, htDev, 1);
      MetalKernelLaunch::setHeapBufferArg(ctx, 2);
      // One threadgroup per LOGICAL partition (numOutputPartitions = numPartitions *
      // numSubPartitions), matching the merge kernel's grid: each builds the HT for its own
      // sub-partition slice of a physical buffer.
      MetalKernelLaunch::dispatchKernel(ctx, metalRT::PreAggregationHashtableFragment::numOutputPartitions, 1, 1, -1, 1, 1);
   }
   {
      void* ctx = MetalKernelLaunch::beginKernelLaunch("metalRT::presizeHtBuffer");
      MetalKernelLaunch::setBufferArg(ctx, htDev, 0);
      MetalKernelLaunch::dispatchKernel(ctx, 1, 1, 1, 1, 1, 1);
   }
   // Diagnostic (LINGODB_MERGE_STATS=1): how many raw fragment entries the merge kernel
   // (mergeFragmentsToHT) has to fold — i.e. the duplicate-entry redundancy the scan-side
   // dedup cache failed to absorb. Forces an extra sync, so only runs when requested.
   if (getenv("LINGODB_MERGE_STATS")) {
      auto& mm = MetalMemoryManager::current();
      mm.commitAndWait();
      auto* htHost = reinterpret_cast<metalRT::PreAggregationHashtable*>(mm.heap().toHost(htDev));
      std::cerr << "[merge-stats] preMergeEntries=" << htHost->preMergeEntries << std::endl;
   }
   return htDev;
}

// The TopK merge target (metalRT::TopKGather, see GpuHeap.h): an empty array for `capacity` rows.
uint8_t* runtime::DeviceMemoryFuncs::gpuHeapCreateGlobal(uint32_t maxElements, uint32_t typeSize, uint32_t capacity) {
   auto* executionContext = runtime::getCurrentExecutionContext();
   assert(executionContext);
   auto& gpuManager = executionContext->getGPUMemManager();
   uint8_t* rowsDevice = gpuManager.getPtrForArray(static_cast<uint64_t>(capacity) * typeSize);
   uint8_t* gatherDevice = gpuManager.getPtrForArray(sizeof(metalRT::TopKGather));
   metalRT::TopKGather init{typeSize, maxElements, 0, capacity, rowsDevice};
   gpuManager.moveToDevice(reinterpret_cast<uint8_t*>(&init), gatherDevice, sizeof(init), false);
   return gatherDevice;
}

// Not implemented by metalRT yet: its result tables are GpuColumnBuilders (kGpuRowIndexedResultTable).
void runtime::DeviceMemoryFuncs::initGpuResultTableOnCPU(uint8_t* table, int32_t numColumns) {
   assert(false && "metalRT has no GpuResultTable");
}
void runtime::DeviceMemoryFuncs::initGpuResultColumnOnCPU(uint8_t* table, int32_t column, int32_t byteWidth, runtime::VarLen32 typeDescr) {
   assert(false && "metalRT has no GpuResultTable");
}
uint8_t* runtime::DeviceMemoryFuncs::finishGpuResultTable(uint8_t* table) {
   assert(false && "metalRT has no GpuResultTable");
   return nullptr;
}
uint8_t* runtime::DeviceMemoryFuncs::gpuResultTableColumn(uint8_t* finishedTable, int32_t column) {
   assert(false && "metalRT has no GpuResultTable");
   return nullptr;
}

// Not implemented by metalRT: GPU plans build open-addressing join tables
// (createOpenAddressingMultiMap) and scan the merged pre-aggregation table on the device.
uint8_t* runtime::DeviceMemoryFuncs::createHashIndexedView(uint8_t* buf) {
   assert(false && "metalRT has no hash-indexed view");
   return nullptr;
}
uint8_t* runtime::DeviceMemoryFuncs::createHTiteratorOnCPU(uint8_t* buf, int32_t typeSize) {
   assert(false && "metalRT has no host iterator over the merged pre-aggregation table");
   return nullptr;
}

// A zeroed per-launch counter for the kernel's StealBatch calls; resetPerQuery reclaims it.
uint8_t* runtime::DeviceMemoryFuncs::getWorkStealingCounter() {
   return runtime::getCurrentExecutionContext()->getGPUMemManager().getZeroedPtrForArray(sizeof(int32_t));
}
