// subop.buffering: the GPU warp-buffered materialization of a tuple stream.
#include "../DeviceFunctions.h"
#include "../Patterns.h"
#include "lingodb/utility/Setting.h"

using namespace mlir;

namespace lingodb::compiler::subop_to_cf {
namespace {
// The register fill level for warp-uniform buffering sinks (see BufferingLowering::rewrite).
lingodb::utility::GlobalSetting<bool> warpUniformFillSetting("system.gpu.warp_uniform_fill", false);
} // namespace

class BufferingLowering : public SubOpTupleStreamConsumerConversionPattern<subop::BufferingOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::BufferingOp>::SubOpTupleStreamConsumerConversionPattern;

   LogicalResult match(subop::BufferingOp bufferingOp) const override {
      return success();
   }

   void rewrite(subop::BufferingOp bufferingOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      // Declared together, also where this kernel uses only some of them.
      auto fns = deviceFns(rewriter);
      fns.shuffleDownWarpBuffer(); // not called by the lowering, but declared like the others
      mlir::func::FuncOp reserveWarpBufferSlotFunc = fns.reserveWarpBufferSlot();
      mlir::func::FuncOp shouldProcessWarpBufferFunc = fns.shouldProcessWarpBuffer();
      mlir::func::FuncOp syncWarpFuncOp = fns.syncWarp();
      mlir::func::FuncOp anySyncAllFuncOp = fns.anySyncAll();
      mlir::func::FuncOp warpMaterializedCountFuncOp = fns.warpMaterializedCount();
      mlir::func::FuncOp warpBufferReserveSlotFunc = fns.warpBufferReserveSlot();
      mlir::func::FuncOp warpBufferBoundsCheckFunc = fns.warpBufferBoundsCheck();
      auto loc = bufferingOp.getLoc();
      auto i32 = rewriter.getI32Type();
      BufferingInfo info;
      for (auto i : rewriter.scanKernel.bufferingInfos) {
         if (i.buffering == bufferingOp) {
            info = i;
         }
      }
      if (!info.buffering) {
         // This buffering op lives in an execution step whose scan did not set up
         // a per-warp buffer for it (no device-buffer table scan in this step).
         // Fall back to inline: forward the stream unbuffered. Correct -- just no
         // load-balancing for this one op -- instead of asserting (was class E:
         // q15/q18/q21).
         rewriter.replaceTupleStream(bufferingOp, mapping);
         return;
      }
      // A buffering whose sink one convergent wave of lanes reaches per iteration (tagged
      // subop_warp_uniform_fill by InsertGPUWarpBuffersPass) could keep the warp's fill level in a
      // register, advanced once per iteration by a ballot; a divergent sink (a join scan_list in a
      // nested_map, reached in several waves) cannot. Off by default (warpUniformFillSetting): on
      // TPC-H q10/q21 the register diverges across the lanes at the filter_empty sink and rows are
      // lost.
      const bool warpUniformFill = warpUniformFillSetting.getValue() && bufferingOp->hasAttr("subop_warp_uniform_fill");
      // Divergent sink (join scan_list in a nested_map): several lane-waves of a warp can reach it
      // concurrently, so each reserves its slots with one atomic on the warp's fill level, taking the
      // lanes' indices and count from the same active mask. The warp-uniform path keeps its register
      // fill level (a single convergent wave).
      mlir::Value insertIdxI32;
      if (warpUniformFill) {
         auto bufferSlot = rewriter.create<mlir::func::CallOp>(loc, reserveWarpBufferSlotFunc, mlir::ValueRange{}).getResult(0);
         auto bufferIndex = rewriter.create<arith::TruncIOp>(loc, i32, rewriter.create<arith::ShRSIOp>(loc, bufferSlot, rewriter.create<arith::ConstantIntOp>(loc, 32, 64)));
         insertIdxI32 = rewriter.create<arith::AddIOp>(loc, rewriter.create<util::LoadOp>(loc, info.offsetRegPtr), bufferIndex);
      } else {
         insertIdxI32 = rewriter.create<mlir::func::CallOp>(loc, warpBufferReserveSlotFunc, mlir::ValueRange{info.bufferNum}).getResult(0);
      }
      // Defensive: trap if the per-warp buffer would overflow. PullGatherUp only
      // buffers single_match scan_lists (<=1 match/probe), so this never fires
      // unless a uniqueness stamp was wrong -- fail loud instead of corrupting
      // the neighbouring warp's slots.
      rewriter.create<mlir::func::CallOp>(loc, warpBufferBoundsCheckFunc, mlir::ValueRange{insertIdxI32});
      mlir::Value insertIdx = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), insertIdxI32);
      auto bufferedValues = mapping.resolve(bufferingOp, bufferingOp.getColumns());
      mlir::Value arrayTuple;
      llvm::SmallVector<mlir::Value> toMaterialize;
      for (auto [attr, val] : llvm::zip(bufferingOp.getColumns(), bufferedValues)) {
         if (mlir::isa<subop::TableEntryRefType>(mlir::cast<tuples::ColumnRefAttr>(attr).getColumn().type)) {
            llvm::SmallVector<mlir::Value> unpackedTableRef;
            rewriter.createOrFold<util::UnPackOp>(unpackedTableRef, loc, val);
            auto row = rewriter.create<arith::IndexCastOp>(loc, i32, unpackedTableRef[0]);
            toMaterialize.push_back(row);
            arrayTuple = unpackedTableRef[1];
         } else {
            toMaterialize.push_back(val);
         }
      }
      auto packed = rewriter.create<util::PackOp>(loc, toMaterialize);
      rewriter.create<util::StoreOp>(loc, packed.getResult(), info.bufferPtr, insertIdx);
      mlir::Value c1I1 = rewriter.create<arith::ConstantIntOp>(loc, 1, 1);
      rewriter.create<util::StoreOp>(loc, c1I1, info.hasMaterializedPtr, mlir::Value{});
      // (Divergent sink: the per-warp offset cell was already advanced atomically by
      //  warpBufferReserveSlot above, so no separate store here -- the old non-atomic
      //  read-modify-write raced across concurrent lane-waves and dropped rows.)
      // (warpUniformFill: no offset write at the sink -- the fill level is advanced once per
      //  iteration at the terminator below via the warp ballot, so it stays warp-uniform.)

      {
         mlir::OpBuilder::InsertionGuard guard(rewriter);
         rewriter.operator mlir::OpBuilder&().setInsertionPoint(rewriter.scanKernel.baseBlock->getTerminator());
         //rewriter.create<mlir::func::CallOp>(loc, syncWarpFuncOp, mlir::ValueRange{}); // GPU dialect does not have an op for warp sync
         mlir::Value hasMaterialized = rewriter.create<util::LoadOp>(loc, info.hasMaterializedPtr);
         mlir::Value currBufferOffset;
         if (warpUniformFill) {
            // Advance the per-warp fill level in registers: every lane adds the SAME
            // ballot-derived count of lanes that materialized this iteration, so the offset
            // register stays warp-uniform across iterations (including lanes masked off at
            // the sink). The popc>0 case subsumes the old anySyncAll "anyone materialized?".
            mlir::Value materializedCount = rewriter.create<mlir::func::CallOp>(loc, warpMaterializedCountFuncOp, mlir::ValueRange{hasMaterialized}).getResult(0);
            mlir::Value prevBufferOffset = rewriter.create<util::LoadOp>(loc, info.offsetRegPtr);
            currBufferOffset = rewriter.create<arith::AddIOp>(loc, prevBufferOffset, materializedCount);
         } else {
            // Divergent sink: the shared cell is authoritative (advanced at the sink).
            // Refresh the register cache from it when anything materialized this iteration.
            mlir::Value anyMaterialized = rewriter.create<mlir::func::CallOp>(loc, anySyncAllFuncOp, mlir::ValueRange{hasMaterialized}).getResult(0);
            rewriter.create<mlir::scf::IfOp>(loc, anyMaterialized, [&](mlir::OpBuilder& b, mlir::Location loc) {
               mlir::Value sharedOffset = rewriter.create<mlir::func::CallOp>(loc, deviceFns(rewriter).warpBufferOffsetLoad(), mlir::ValueRange{info.bufferNum}).getResult(0);
               rewriter.create<util::StoreOp>(loc, sharedOffset, info.offsetRegPtr, mlir::Value{});
               rewriter.create<mlir::scf::YieldOp>(loc);
            });
            currBufferOffset = rewriter.create<util::LoadOp>(loc, info.offsetRegPtr);
         }
         auto shouldProcessBuffer = rewriter.create<mlir::func::CallOp>(loc, shouldProcessWarpBufferFunc, mlir::ValueRange{currBufferOffset, info.limit, rewriter.scanKernel.rowIdx}).getResult(0);
         rewriter.create<mlir::scf::IfOp>(loc, shouldProcessBuffer, [&](mlir::OpBuilder& builder1, mlir::Location loc) {
            auto laneIdx = rewriter.create<mlir::gpu::LaneIdOp>(loc, rewriter.getIntegerAttr(rewriter.getIndexType(), kGpuWarpSize));
            auto loadedTuple = rewriter.create<util::LoadOp>(loc, info.bufferPtr, laneIdx);
            auto unpacked = rewriter.create<util::UnPackOp>(loc, loadedTuple);
            for (auto [attr, loadedVal] : llvm::zip(bufferingOp.getColumns(), unpacked.getResults())) {
               mlir::Value val = loadedVal;
               if (mlir::isa<subop::TableEntryRefType>(mlir::cast<tuples::ColumnRefAttr>(attr).getColumn().type)) {
                  val = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), val);
                  val = rewriter.create<util::PackOp>(loc, mlir::ValueRange{val, arrayTuple});
               }
               mapping.define(mlir::cast<tuples::ColumnRefAttr>(attr), val);
            }
            rewriter.replaceTupleStream(bufferingOp, mapping);
            auto lane = rewriter.create<mlir::gpu::LaneIdOp>(loc, rewriter.getIntegerAttr(rewriter.getIndexType(), kGpuWarpSize));
            auto laneAsI32 = rewriter.create<arith::IndexCastOp>(loc, i32, lane);
            auto c32 = rewriter.create<arith::ConstantIntOp>(loc, kGpuWarpSize, 32);
            auto upperIdx = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(), rewriter.create<arith::AddIOp>(loc, laneAsI32, c32));
            rewriter.create<util::StoreOp>(loc, rewriter.create<util::LoadOp>(loc, info.bufferPtr, upperIdx), info.bufferPtr, lane);
            if (!warpUniformFill) {
               // Divergent path: post-drain offset written to the shared cell (uniform
               // location) + register cache, exactly as the original code did.
               mlir::Value offsetAfterShuffle = rewriter.create<arith::SubIOp>(loc, rewriter.create<arith::MaxSIOp>(loc, currBufferOffset, c32), c32);
               rewriter.create<mlir::func::CallOp>(loc, deviceFns(rewriter).warpBufferOffsetStore(), mlir::ValueRange{info.bufferNum, offsetAfterShuffle});
               rewriter.create<util::StoreOp>(loc, offsetAfterShuffle, info.offsetRegPtr, mlir::Value{});
            }
            rewriter.create<mlir::scf::YieldOp>(loc);
         });
         if (warpUniformFill) {
            // Warp-uniform offset update for ALL lanes (replaces the shared cell). A drain
            // happens this iteration iff the buffer is full (offset>=32, uniform) or this is a
            // leftover/extra step (rowIdx>=limit, uniform); in either case the post-drain offset
            // is max(offset,32)-32, else the offset is unchanged. Both operands are warp-uniform,
            // so every lane stores the same value -- the register stays uniform across iterations.
            // It must NOT be written inside the per-lane `shouldProcessBuffer` if (whose leftover
            // predicate is `laneIndex < offset`): only some lanes would update it, leaving it
            // non-uniform -> a later extra iteration would drain never-filled slots.
            mlir::Value c32u = rewriter.create<arith::ConstantIntOp>(loc, kGpuWarpSize, 32);
            mlir::Value bufferFull = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, currBufferOffset, c32u);
            mlir::Value isLeftoverStep = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, rewriter.scanKernel.rowIdx, info.limit);
            mlir::Value drainThisIter = rewriter.create<arith::OrIOp>(loc, bufferFull, isLeftoverStep);
            mlir::Value drainedOffset = rewriter.create<arith::SubIOp>(loc, rewriter.create<arith::MaxSIOp>(loc, currBufferOffset, c32u), c32u);
            mlir::Value newBufferOffset = rewriter.create<arith::SelectOp>(loc, drainThisIter, drainedOffset, currBufferOffset);
            rewriter.create<util::StoreOp>(loc, newBufferOffset, info.offsetRegPtr, mlir::Value{});
         }
         rewriter.create<mlir::func::CallOp>(loc, syncWarpFuncOp, mlir::ValueRange{}); // GPU dialect does not have an op for warp sync
      }
   }
};

void populateBufferingPatternsCPU(PatternRegistrar& patterns) {
}
void populateBufferingPatternsGPU(PatternRegistrar& patterns) {
   patterns.add<BufferingLowering>();
}

} // namespace lingodb::compiler::subop_to_cf
