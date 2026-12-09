// Properties of the GPU target the lowering generates code for: the device runtime it generates code
// against, the sizes of that runtime's state structs, warp geometry and the pre-aggregation dedup
// directory size.
//
// The cudaRT runtime (CUDA/HIP, and the CPU-only build, which never emits GPU code) is described
// here. A GPU backend plugged in through cmake/GpuBackend<TARGET>.cmake brings its own description:
// its LINGODB_GPU_DEFS name the header (LINGODB_GPU_TARGET_HEADER, included below) that defines,
// in this namespace, the same names as the cudaRT block:
//   gpuRT                       - namespace alias of its device runtime
//   gpuColumnBuilderSize, gpuResultBuildersHeaderSize (0 without builders), gpuGrowingBufferSize,
//   gpuPreAggrFragmentSize, gpuPreAggrHtSize,
//   gpuTopKHeapSize             - sizes of its state structs
//   gpuTopKGatherCountOffset    - byte offset of the TopK gather's row count
//   gpuPreAggrCacheSlots()      - its dedup-directory slot count
//   kGpuWarpSize, kGpuLaneMaskBits - lanes per warp, width of a lane mask
//   kGpuParallelMaterialize     - the runtime concatenates per-warp column builders
//                                 (finishGpuResultBuilders), see parallelMaterialize()
//   kGpuRowIndexedResultTable   - result tables are written by row index (GpuResultTable, sized by
//                                 gpuResultTableSize, one gpuResultCursorSize cursor per column)
//                                 instead of through column builders
//   kGpuPreAggrHtTaggedHeads    - the merged pre-aggregation table's chain heads carry tag bits
//   kGpuDeviceCoherentLockedCombine - the lock-guarded combine of subop.lock reaches its entry
//                                 through a util.generic_memref_cast marked `device_coherent`
//   kGpuAtomicReduceRecognizesDbAdd - implementAtomicReduce also maps a db.add combine of an i32
//                                 or f32 member to an atomic add instead of the CAS loop
//   kGpuWarpCollectivesDivergenceSafe - the warp collectives (warpAggGroupMask, warpIsLeaderMask,
//                                 the broadcasts) may run with the warp diverged
//   kGpuGridSync                - kernels can synchronize the whole grid (cooperative launch);
//                                 without, the row sort runs one dispatch per phase (GpuRowSort.h)
//   kGpuSortTileBytes           - the row sort's tile of rows and index arrays in block-shared memory
#pragma once
#include "Common.h"

namespace lingodb::compiler::subop_to_cf {
// Block-local pre-agg dedup directory slot count. Read ONCE from LINGODB_PREAGG_CACHE_SLOTS (default
// the runtime's kCacheSlotsDefault), rounded DOWN to a power of two (the directory index is
// hash & (N-1)) and clamped to [64, kMaxCacheSlots] (the shared lock bitmap statically covers
// kMaxCacheSlots bits). The directory + inline-hash array live in GLOBAL memory, so this is not
// bounded by the shared-mem budget. Used both for the lowering's htMask AND passed as the ctor's
// nSlots argument -- same process + same env, so host (lowering) and device (ctor) always agree.
inline int preaggCacheSlots(int defaultSlots, int maxSlots) {
   static int n = [=] {
      int v = defaultSlots;
      if (const char* e = getenv("LINGODB_PREAGG_CACHE_SLOTS")) {
         int p = atoi(e);
         if (p > 0) v = p;
      }
      int pw = 1;
      while (pw * 2 <= v) pw *= 2; // round down to power of two
      v = pw;
      if (v < 64) v = 64;
      if (v > maxSlots) v = maxSlots;
      return v;
   }();
   return n;
}
} // namespace lingodb::compiler::subop_to_cf

#if GPU_ENABLED == 1 && CUDA_GPU_ENABLED != 1
#include LINGODB_GPU_TARGET_HEADER
#else
// The cudaRT runtime's structs are declared by the headers of the patterns that use them.
namespace cudaRT {
}
namespace lingodb::compiler::subop_to_cf {
// The device runtime the generated code calls into and whose structs it allocates. Anything that
// must follow that runtime (struct sizes, layout constants) goes through gpuRT::, not cudaRT::.
namespace gpuRT = cudaRT;

// Sizes of the runtime's state structs, baked into generated allocation, copy and stride code.
// No column builders: result tables are GpuResultTables (kGpuRowIndexedResultTable).
constexpr size_t gpuColumnBuilderSize = 0;
constexpr size_t gpuResultBuildersHeaderSize = 0;
constexpr size_t gpuGrowingBufferSize = sizeof(gpuRT::GrowingBuffer);
constexpr size_t gpuPreAggrFragmentSize = sizeof(gpuRT::PreAggregationHashtableFragment);
constexpr size_t gpuPreAggrHtSize = sizeof(gpuRT::PreAggregationHashtable);
constexpr size_t gpuTopKHeapSize = sizeof(gpuRT::TopKHeap);
constexpr size_t gpuTopKGatherCountOffset = offsetof(gpuRT::TopKGather, count);

// Slot count of the GPU dedup directory: the lowering masks directory positions with it, and the
// fragment ctor sizes the directory with it.
inline int gpuPreAggrCacheSlots() {
   return preaggCacheSlots(cudaRT::PreAggregationHashtableFragment::kCacheSlotsDefault, cudaRT::PreAggregationHashtableFragment::kMaxCacheSlots);
}
// gfx90a / CDNA2 wavefronts are 64 lanes wide; the device runtime treats one
// hardware wavefront as a "warp", so the compiler-side warp partitioning must
// agree (worker id = globalId/64, warps-per-block = blockDim/64). NVIDIA warps
// are 32 lanes, so this MUST follow the target the device runtime was built for
// -- a mismatch silently mispartitions every warp-collective kernel.
#ifdef LINGODB_GPU_CUDA
static constexpr int kGpuWarpSize = 32;
#else
static constexpr int kGpuWarpSize = 64;
#endif
// Width of the lane masks the warp primitives take and return (cudaRT: 64 bits on both vendors).
static constexpr int kGpuLaneMaskBits = 64;
// Result tables are GpuResultTables, written by row index, so there are no per-warp builders.
static constexpr bool kGpuParallelMaterialize = false;
static constexpr int64_t kGpuMinRowsPerResultBuilder = 0;
static constexpr bool kGpuRowIndexedResultTable = true;
constexpr size_t gpuResultTableSize(size_t numColumns) { return gpuRT::GpuResultTable::sizeFor(numColumns); }
constexpr size_t gpuResultCursorSize = sizeof(gpuRT::GpuResultCursor);
// mergeFragmentsToHT tags the chain heads of the merged table with hash bits (PtrTagMatches).
static constexpr bool kGpuPreAggrHtTaggedHeads = true;
// Plain global accesses of a lock-guarded combine are coherent across blocks.
static constexpr bool kGpuDeviceCoherentLockedCombine = false;
// A db.add combine that reaches implementAtomicReduce takes the generic atomic RMW loop.
static constexpr bool kGpuAtomicReduceRecognizesDbAdd = false;
// The *_sync warp intrinsics name a lane mask that a diverged warp does not meet and hang (TPC-DS
// q51), so warp collectives stay out of divergent contexts such as a nested-map body.
static constexpr bool kGpuWarpCollectivesDivergenceSafe = false;
// The cooperative sorts run in one kernel with grid.sync() between their phases.
static constexpr bool kGpuGridSync = true;
// The sort's kSortTileBytes (CUDA/Sort.cu).
static constexpr int32_t kGpuSortTileBytes = 32768;
// Threads per block of the fragment merge (one block per output partition). Not auto-sized: the
// largest block that fits is slower on large merges (TPC-H q18: 2.0 ms with 1024 threads, 0.9 ms
// with 256), and above 256 a register-heavy merge (TPC-H q7, q16: the kernel inlines the query's
// eq/combine) exceeds the 64K per-block register file.
static constexpr int64_t kGpuFragMergeBlockSize = 256;
// Threads per block (one block per SM) of a buffer scan that reduces into thread-local states (an
// ungrouped aggregate). The merge that follows folds one slot per launched thread, and the scan
// itself is no faster auto-sized: TPC-DS q9 has 15 such scans, 0.065 ms more merge each.
static constexpr int32_t kGpuReduceScanBlockSize = 256;
} // namespace lingodb::compiler::subop_to_cf
#endif

namespace lingodb::compiler::subop_to_cf {
// The largest thread block a launch can get (mgpuLaunchKernel caps auto-sized launches to it).
static constexpr int kGpuMaxBlockSize = 1024;
// Wavefronts in a maximum block.
static constexpr int kGpuWarpsPerBlock = kGpuMaxBlockSize / kGpuWarpSize; // 32, or 16 on CDNA
// Parallel order-preserving sorted-view materialize into per-warp builders (default on;
// LINGODB_PARALLEL_MATERIALIZE=0 falls back to one warp).
inline bool parallelMaterialize() {
   if constexpr (!kGpuParallelMaterialize) return false;
   const char* e = getenv("LINGODB_PARALLEL_MATERIALIZE");
   return !e || e[0] != '0';
}

} // namespace lingodb::compiler::subop_to_cf
