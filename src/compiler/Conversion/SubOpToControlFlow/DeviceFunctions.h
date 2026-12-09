// The device runtime functions that generated GPU code calls (_mlir_ciface_<name> in
// src/runtime/GPU/CUDA/*.cu), with their signatures. One accessor per function, named like the
// function itself; it declares the function in the query's gpu.module on first use. Function-
// pointer parameters (comparators, merge and combine functions) are passed by the caller.
#pragma once
#include "GpuTarget.h"
#include "SubOpRewriter.h"

namespace lingodb::compiler::subop_to_cf {

class DeviceFunctions {
   public:
   explicit DeviceFunctions(SubOpRewriter& rewriter) : rewriter(rewriter) {}

   // --- warp and block primitives ---
   mlir::func::FuncOp threadfenceBlock() { return get("threadfenceBlock", {}, {}); }
   mlir::func::FuncOp syncWarp() { return get("syncWarp", {}, {}); }
   mlir::func::FuncOp anySyncAll() { return get("anySyncAll", {i1()}, {i1()}); }
   mlir::func::FuncOp StealBatch() { return get("StealBatch", {ptr()}, {i32()}); }
   mlir::func::FuncOp getRoundedBatchLength() { return get("getRoundedBatchLength", {i32()}, {i32()}); }
   mlir::func::FuncOp warpIsLeaderMask() { return get("warpIsLeaderMask", {laneMask()}, {i32()}); }
   mlir::func::FuncOp warpAggGroupMask() { return get("warpAggGroupMask", {i64()}, {laneMask()}); }
   mlir::func::FuncOp warpAggGroupMaskPtr() { return get("warpAggGroupMaskPtr", {ptr()}, {laneMask()}); }
   mlir::func::FuncOp warpBroadcastMask() { return get("warpBroadcastMask", {laneMask(), i32()}, {i32()}); }
   mlir::func::FuncOp warpBroadcastPtrMask() { return get("warpBroadcastPtrMask", {laneMask(), ptr()}, {ptr()}); }
   mlir::func::FuncOp warpGroupActive() { return get("warpGroupActive", {laneMask(), i32()}, {i32()}); }
   mlir::func::FuncOp warpAnyPending() { return get("warpAnyPending", {i32()}, {i32()}); }

   // --- warp buffers (subop.buffering) and shared memory of the scan kernel ---
   mlir::func::FuncOp getSmemPtr() { return get("getSmemPtr", {}, {ptr()}); }
   // The calling warp's fill level of buffering `bufferNum` (backends keep it in block-shared memory).
   mlir::func::FuncOp warpBufferOffsetLoad() { return get("warpBufferOffsetLoad", {i32()}, {i32()}); }
   mlir::func::FuncOp warpBufferOffsetStore() { return get("warpBufferOffsetStore", {i32(), i32()}, {}); }
   mlir::func::FuncOp getWarpBufferPtr() { return get("getWarpBufferPtr", {ptr(), i32()}, {ptr()}); }
   mlir::func::FuncOp getWarpBufferSize() { return get("getWarpBufferSize", {i32()}, {i32()}); }
   mlir::func::FuncOp shuffleDownWarpBuffer() { return get("shuffleDownWarpBuffer", {ptr(), i32(), i32()}, {i32()}); }
   mlir::func::FuncOp reserveWarpBufferSlot() { return get("reserveWarpBufferSlot", {}, {i64()}); }
   mlir::func::FuncOp shouldProcessWarpBuffer() { return get("shouldProcessWarpBuffer", {i32(), i32(), i32()}, {i1()}); }
   mlir::func::FuncOp warpMaterializedCount() { return get("warpMaterializedCount", {i1()}, {i32()}); }
   mlir::func::FuncOp warpBufferReserveSlot() { return get("warpBufferReserveSlot", {i32()}, {i32()}); }
   mlir::func::FuncOp warpBufferBoundsCheck() { return get("warpBufferBoundsCheck", {i32()}, {}); }

   // --- locks and atomics ---
   mlir::func::FuncOp initEntryLock() { return get("initEntryLock", {ptr()}, {}); }
   mlir::func::FuncOp tryAcquireEntryLock() { return get("tryAcquireEntryLock", {ptr()}, {i32()}); }
   mlir::func::FuncOp releaseEntryLock() { return get("releaseEntryLock", {ptr()}, {}); }
   mlir::func::FuncOp atomicMaxU64() { return get("atomicMaxU64", {ptr(), i64()}, {}); }
   // Pre-aggregation entry locks, addressed by an opaque i64 token: a dedup-directory position
   // (shared path) or what PreAggregationHTFragScratchLock returned (scratch tier). The runtime
   // resolves the token against its own lock arrays.
   mlir::func::FuncOp tryLockPreAggrHTEntry() { return get("tryLockPreAggrHTEntry", {i64()}, {i32()}); }
   mlir::func::FuncOp unlockPreAggrHTEntry() { return get("unlockPreAggrHTEntry", {i64()}, {}); }

   // --- pre-aggregation fragment and hashtable ---
   mlir::func::FuncOp PreAggregationHTFragConstruct() { return get("PreAggregationHTFragConstruct", {ptr(), i32(), i32()}, {}); }
   mlir::func::FuncOp PreAggregationHTFragConstructScratch() { return get("PreAggregationHTFragConstructScratch", {ptr(), i32(), i32()}, {}); }
   mlir::func::FuncOp PreAggregationHTFragRebindCache() { return get("PreAggregationHTFragRebindCache", {ptr()}, {}); }
   mlir::func::FuncOp PreAggregationHTFragInsertSingle() { return get("PreAggregationHTFragInsertSingle", {ptr(), i64()}, {ptr()}); }
   mlir::func::FuncOp PreAggregationHTFragInsertWarp() { return get("PreAggregationHTFragInsertWarp", {ptr(), i64()}, {ptr()}); }
   // Dedup directory: load a slot's entry / publish a new entry (release) at a position.
   mlir::func::FuncOp PreAggregationHTFragCacheLoad() { return get("PreAggregationHTFragCacheLoad", {ptr(), i64()}, {ptr()}); }
   mlir::func::FuncOp PreAggregationHTFragCachePublish() { return get("PreAggregationHTFragCachePublish", {ptr(), i64(), ptr()}, {}); }
   // Acquire points of the two tiers, placed where the runtime's memory model needs them: before
   // reading a directory hit's key, and before reading a scratch slot another lane published.
   mlir::func::FuncOp PreAggregationHTFragCacheAcquire() { return get("PreAggregationHTFragCacheAcquire", {}, {}); }
   mlir::func::FuncOp PreAggregationHTFragScratchAcquire() { return get("PreAggregationHTFragScratchAcquire", {}, {}); }
   mlir::func::FuncOp PreAggregationHTFragCacheHashLoad() { return get("PreAggregationHTFragCacheHashLoad", {ptr(), i64()}, {i64()}); }
   mlir::func::FuncOp PreAggregationHTFragCacheHashStore() { return get("PreAggregationHTFragCacheHashStore", {ptr(), i64(), i64()}, {}); }
   mlir::func::FuncOp PreAggregationHTFragScratchSlot() { return get("PreAggregationHTFragScratchSlot", {ptr(), i64()}, {ptr()}); }
   mlir::func::FuncOp PreAggregationHTFragScratchLock() { return get("PreAggregationHTFragScratchLock", {ptr(), i64()}, {i64()}); }
   mlir::func::FuncOp tryClaimScratchSlot() { return get("tryClaimScratchSlot", {ptr()}, {i32()}); }
   // 1 iff a scratch slot's `next` marks it fully published (not empty, not mid-claim).
   mlir::func::FuncOp scratchSlotPublished() { return get("scratchSlotPublished", {ptr()}, {i32()}); }
   mlir::func::FuncOp PreAggregationHTFragMergeIntoLeft() { return get("PreAggregationHTFragMergeIntoLeft", {ptr(), ptr()}, {}); }
   mlir::func::FuncOp getMergedHTBufferLen() { return get("getMergedHTBufferLen", {ptr()}, {i32()}); }
   mlir::func::FuncOp getMergedHTBufferEntry() { return get("getMergedHTBufferEntry", {ptr(), i32()}, {ptr()}); }
   mlir::func::FuncOp mergeFragmentsToHT(mlir::Type eqFnType, mlir::Type combineFnType) { return get("mergeFragmentsToHT", {llvmPtr(), llvmPtr(), eqFnType, combineFnType}, {}); }

   // --- growing buffers ---
   mlir::func::FuncOp GrowingBufferCreate() { return get("GrowingBufferCreate", {i32(), i32()}, {ptr()}); }
   mlir::func::FuncOp GrowingBufferConstruct() { return get("GrowingBufferConstruct", {ptr(), i32(), i32()}, {}); }
   mlir::func::FuncOp GrowingBufferInsertWarp() { return get("GrowingBufferInsertWarp", {ptr()}, {ptr()}); }
   mlir::func::FuncOp GrowingBufferInsertSingle() { return get("GrowingBufferInsertSingle", {ptr()}, {ptr()}); }
   mlir::func::FuncOp GrowingBufferAsFlat() { return get("GrowingBufferAsFlat", {ptr()}, {flatBuffer()}); }
   mlir::func::FuncOp GrowingBufferMergeIntoLeft() { return get("GrowingBufferMergeIntoLeft", {ptr(), ptr()}, {}); }
   mlir::func::FuncOp GrowingBufferMergeBuffers() { return get("GrowingBufferMergeBuffers", {ptr(), ptr()}, {}); }
   mlir::func::FuncOp growingBufferNumChunks() { return get("growingBufferNumChunks", {ptr()}, {i32()}); }
   mlir::func::FuncOp growingBufferChunkPtr() { return get("growingBufferChunkPtr", {ptr(), i32()}, {ptr()}); }
   mlir::func::FuncOp growingBufferChunkLen() { return get("growingBufferChunkLen", {ptr(), i32()}, {i32()}); }
   mlir::func::FuncOp reserveGlobalBufferOnce() { return get("reserveGlobalBufferOnce", {ptr(), i32()}, {}); }
   mlir::func::FuncOp bufferAppendLockFree() { return get("bufferAppendLockFree", {ptr(), ptr()}, {}); }

   // --- heaps (TopK) ---
   mlir::func::FuncOp HeapConstruct() { return get("HeapConstruct", {ptr(), i32(), i32()}, {}); }
   mlir::func::FuncOp HeapInsert(mlir::Type cmpFnType) { return get("HeapInsert", {ptr(), ptr(), cmpFnType, ptr(), i32Ptr()}, {}); }
   mlir::func::FuncOp HeapCount() { return get("HeapCount", {ptr()}, {i32()}); }
   mlir::func::FuncOp HeapMergeIntoLeft(mlir::Type cmpFnType) { return get("HeapMergeIntoLeft", {ptr(), ptr(), cmpFnType}, {}); }
   mlir::func::FuncOp HeapAppendToGlobal() { return get("HeapAppendToGlobal", {ptr(), ptr()}, {}); }
   mlir::func::FuncOp HeapSortToBufferCoop(mlir::Type cmpFnType) { return get("HeapSortToBufferCoop", {ptr(), cmpFnType}, {ptr()}); }

   // --- merging kernel-local state into the global state ---
   mlir::func::FuncOp mergeThreadToGlobal(mlir::Type mergeFnType) { return get("mergeThreadToGlobal", {ptr(), ptr(), ptr(), mergeFnType, i32()}, {}); }
   mlir::func::FuncOp mergeWarpToGlobal(mlir::Type mergeFnType) { return get("mergeWarpToGlobal", {ptr(), ptr(), ptr(), mergeFnType, i32()}, {}); }
   mlir::func::FuncOp mergeThreadBlockToGlobal(mlir::Type mergeFnType) { return get("mergeThreadBlockToGlobal", {ptr(), ptr(), ptr(), mergeFnType}, {}); }

   // --- sorting and window frames ---
   mlir::func::FuncOp sortGrowingBufferCoop(mlir::Type cmpFnType) { return get("sortGrowingBufferCoop", {ptr(), cmpFnType, ptr(), ptr()}, {}); }
   // The cooperative row sort's phases, for a target without kGpuGridSync (GpuRowSort.h).
   mlir::func::FuncOp sortFlattenSegments() { return get("sortFlattenSegments", {ptr(), ptr()}, {}); }
   mlir::func::FuncOp sortTiles(mlir::Type cmpFnType) { return get("sortTiles", {ptr(), i32(), i32(), cmpFnType}, {}); }
   mlir::func::FuncOp HeapSortTiles(mlir::Type cmpFnType) { return get("HeapSortTiles", {ptr(), ptr(), cmpFnType}, {}); }
   mlir::func::FuncOp sortMergeRows(mlir::Type cmpFnType) { return get("sortMergeRows", {ptr(), ptr(), i32(), i32(), i32(), cmpFnType}, {}); }
   mlir::func::FuncOp SortFlatSingle(mlir::Type cmpFnType) { return get("SortFlatSingle", {flatBuffer(), i32(), cmpFnType}, {}); }
   mlir::func::FuncOp SegmentTreeNaiveLookup(mlir::Type initialFnType, mlir::Type combineFnType) { return get("SegmentTreeNaiveLookup", {flatBuffer(), i64(), i64(), i32(), i32(), initialFnType, combineFnType, ptr(), ptr(), ptr(), ptr()}, {}); }

   // --- result tables ---
   mlir::func::FuncOp lockGpuResultRow() { return get("lockGpuResultRow", {ptr()}, {}); }
   mlir::func::FuncOp unlockGpuResultRow() { return get("unlockGpuResultRow", {ptr()}, {}); }
   // (table, cursors, numColumns): points one cursor per column at a new row, or at row `index`.
   mlir::func::FuncOp reserveGpuResultRow() { return get("reserveGpuResultRow", {ptr(), ptr(), i32()}, {}); }
   mlir::func::FuncOp gpuResultRowAt() { return get("gpuResultRowAt", {ptr(), i64(), ptr(), i32()}, {}); }

   private:
   SubOpRewriter& rewriter;
   mlir::func::FuncOp get(llvm::StringRef name, llvm::ArrayRef<mlir::Type> args, llvm::ArrayRef<mlir::Type> results) {
      return rewriter.getOrCreatePrivateDeviceFunc(rewriter.getGPUModule(), name, mlir::FunctionType::get(ctx(), args, results));
   }
   mlir::MLIRContext* ctx() { return rewriter.getContext(); }
   mlir::Type i1() { return rewriter.getI1Type(); }
   mlir::Type i32() { return rewriter.getI32Type(); }
   mlir::Type i64() { return rewriter.getI64Type(); }
   // A lane mask of the warp primitives (kGpuLaneMaskBits wide).
   mlir::Type laneMask() { return mlir::IntegerType::get(rewriter.getContext(), kGpuLaneMaskBits); }
   mlir::Type ptr() { return rewriter.getI8PtrType(); }
   mlir::Type i32Ptr() { return util::RefType::get(rewriter.getI32Type()); }
   mlir::Type llvmPtr() { return rewriter.getLLVMPtrType(); }
   mlir::Type flatBuffer() { return util::BufferType::get(ctx(), rewriter.getI8Type()); }
};

inline DeviceFunctions deviceFns(SubOpRewriter& rewriter) { return DeviceFunctions(rewriter); }

// The work-stealing loop of a kernel whose blocks share `numChunks` (i32) chunks of work:
//    while ((chunk = StealBatch(counter)) < numChunks) body(chunk)
// StealBatch hands a whole block the same chunk, so the threads of a block run the same iterations
// and block barriers and warp collectives in `body` stay well-formed. `counter` is the launch's
// work-stealing counter as an i8 ref (rt::DeviceMemoryFuncs::getWorkStealingCounter on the host;
// null if the runtime keeps its own).
template <class Fn>
void buildStealBatchLoop(SubOpRewriter& rewriter, mlir::Location loc, mlir::Value counter, mlir::Value numChunks, const Fn& body) {
   auto i32 = rewriter.getI32Type();
   auto stealFn = deviceFns(rewriter).StealBatch();
   mlir::Value zero = rewriter.create<mlir::arith::ConstantIntOp>(loc, 0, 32);
   auto whileOp = rewriter.create<mlir::scf::WhileOp>(loc, i32, zero);
   mlir::Block* before = new mlir::Block;
   mlir::Block* after = new mlir::Block;
   whileOp.getBefore().push_back(before);
   whileOp.getAfter().push_back(after);
   before->addArgument(i32, loc);
   mlir::Value chunk = after->addArgument(i32, loc);
   rewriter.atStartOf(before, [&](SubOpRewriter& rewriter) {
      mlir::Value stolen = rewriter.create<mlir::func::CallOp>(loc, stealFn, mlir::ValueRange{counter}).getResult(0);
      mlir::Value more = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::slt, stolen, numChunks);
      rewriter.create<mlir::scf::ConditionOp>(loc, more, stolen);
   });
   rewriter.atStartOf(after, [&](SubOpRewriter& rewriter) {
      body(rewriter, chunk);
      rewriter.create<mlir::scf::YieldOp>(loc, mlir::ValueRange{chunk});
   });
}

} // namespace lingodb::compiler::subop_to_cf
