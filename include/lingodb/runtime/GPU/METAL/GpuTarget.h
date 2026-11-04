// The Metal device runtime (metalRT) as a target of the SubOp lowering: included by
// SubOpToControlFlow/GpuTarget.h (LINGODB_GPU_TARGET_HEADER, set in cmake/GpuBackendMETAL.cmake),
// which lists the names defined here.
#ifndef LINGODB_RUNTIME_GPU_METAL_GPUTARGET_H
#define LINGODB_RUNTIME_GPU_METAL_GPUTARGET_H

#include "lingodb/runtime/GPU/METAL/FlexibleBuffer.h"
#include "lingodb/runtime/GPU/METAL/GpuColumnBuilder.h"
#include "lingodb/runtime/GPU/METAL/GpuHeap.h"
#include "lingodb/runtime/GPU/METAL/GrowingBuffer.h"
#include "lingodb/runtime/GPU/METAL/PreAggregationHashTable.h"
#include "lingodb/runtime/GPU/METAL/Sort.h"

#include <cstddef>

namespace lingodb::compiler::subop_to_cf {
namespace gpuRT = metalRT;

// The metalRT structs differ from cudaRT's (metalRT::Vec carries a DeviceHeap*, the fragment holds
// its cache as 32-bit device offsets with a device-resident lock array instead of cache pointers).
constexpr size_t gpuColumnBuilderSize = sizeof(metalRT::GpuColumnBuilder);
constexpr size_t gpuResultBuildersHeaderSize = sizeof(metalRT::GpuResultBuilders);
constexpr size_t gpuGrowingBufferSize = sizeof(metalRT::GrowingBuffer);
constexpr size_t gpuPreAggrFragmentSize = sizeof(metalRT::PreAggregationHashtableFragment);
constexpr size_t gpuPreAggrHtSize = sizeof(metalRT::PreAggregationHashtable);
// The simdgroup-local TopK heap (metalRT::DeviceHeap is the device-heap bump allocator).
constexpr size_t gpuTopKHeapSize = sizeof(metalRT::TopKHeap);
constexpr size_t gpuTopKGatherCountOffset = offsetof(metalRT::TopKGather, count);

inline int gpuPreAggrCacheSlots() {
   return preaggCacheSlots(metalRT::PreAggregationHashtableFragment::kCacheSlotsDefault, metalRT::PreAggregationHashtableFragment::kMaxCacheSlots);
}
// Apple simdgroups are 32 lanes; the simd_* lane masks are 32 bits.
static constexpr int kGpuWarpSize = 32;
static constexpr int kGpuLaneMaskBits = 32;
// Ordered materialize writes one builder per simdgroup, concatenated by finishGpuResultBuilders; a
// simdgroup's range of sorted rows is at least a builder's first chunk (FlexibleBuffer's capacity).
static constexpr int64_t kGpuMinRowsPerResultBuilder = 128;
static constexpr bool kGpuParallelMaterialize = true;
// Result tables are per-simdgroup GpuColumnBuilders (GpuResultBuilders).
static constexpr bool kGpuRowIndexedResultTable = false;
constexpr size_t gpuResultTableSize(size_t) { return 0; }
constexpr size_t gpuResultCursorSize = 0;
// mergeFragmentsToHT stores plain chain heads: its head-lock mode (merge mode 0) uses the head's
// low word as the bucket lock. The default stripe-lock mode would allow tagged heads as on cudaRT.
static constexpr bool kGpuPreAggrHtTaggedHeads = false;
// Plain `device` accesses are only coherent within a threadgroup; the lock's device-scope fences
// order the guarded combine but do not make another threadgroup's update visible (TPC-H q13 with
// GroupJoins lost ~4% of its count increments).
static constexpr bool kGpuDeviceCoherentLockedCombine = true;
// The generic atomic RMW loop is a CAS loop, which deadlocks a lock-step simdgroup.
static constexpr bool kGpuAtomicReduceRecognizesDbAdd = true;
// simd_* operations reduce over the lanes active at the call, so the warp collectives are safe in a
// divergent nested-map body, where the pre-aggregation's warp dedup pays: without it every lane of a
// simdgroup that misses with the same key creates its own entry (TPC-DS SF10 q11 aggregates inside
// the join probe and needed 10.7GB of device heap instead of 3.8GB).
static constexpr bool kGpuWarpCollectivesDivergenceSafe = true;
// No grid-wide barrier inside a kernel: the row sort's phases are dispatches.
static constexpr bool kGpuGridSync = false;
static constexpr int32_t kGpuSortTileBytes = metalRT::kSortTileBytes;
// Threads per block of the fragment merge (one block per output partition); -1: auto-sized.
static constexpr int64_t kGpuFragMergeBlockSize = -1;
// Threads per block (one block per SM) of a buffer scan that reduces into thread-local states;
// -1: auto-sized grid and block, as for every other buffer scan.
static constexpr int32_t kGpuReduceScanBlockSize = -1;
} // namespace lingodb::compiler::subop_to_cf

#endif // LINGODB_RUNTIME_GPU_METAL_GPUTARGET_H
