// subop.reduce, and subop.lock around it: combining a tuple into a state entry, for CPU and GPU
// plans. ReduceOpLowering is the catch-all for every reduce that no state-specific pattern claimed.
// Both it and LockLowering consume the pre-aggregation entry lock tokens that
// LookupPreAggrHtFragment (PreAggregationLookup.cpp) publishes.
#include "../DeviceFunctions.h"
#include "../Patterns.h"

using namespace mlir;

namespace lingodb::compiler::subop_to_cf {
namespace {
// The retry loops of the GPU critical sections below. Lanes of one warp run in lock-step (on AMD
// CDNA strictly), so a lane must never spin on a lock: the lane that holds it is parked at the
// reconvergence point and never releases. Instead each lane keeps a private i8 flag (0 = pending)
// and the warp loops while any lane is pending, a pending lane making one non-blocking attempt per
// turn.

// A per-lane i8 flag in private memory, allocated once at the kernel entry (no loop-carried SSA).
mlir::Value allocaLaneFlag(SubOpRewriter& rewriter, mlir::Location loc) {
   mlir::Value flagRef;
   rewriter.atStartOf(rewriter.getGPUKernelBody(), [&](SubOpRewriter& rewriter) {
      flagRef = rewriter.create<util::AllocaOp>(loc, util::RefType::get(rewriter.getContext(), rewriter.getI8Type()), mlir::Value());
   });
   return flagRef;
}

// while (any lane of the warp has *flagRef == 0) body()
// The gate is WAVE-UNIFORM (warpAnyPending): every lane iterates the same number of times and they
// leave together -- a divergent exit would deadlock the lock-step reconvergence. Lanes whose flag is
// already set only keep the loop uniform; `body` must skip its work for them.
template <class Fn>
void buildWhileAnyLanePending(SubOpRewriter& rewriter, mlir::Location loc, mlir::Value flagRef, mlir::Value zero8, mlir::Value zero32, const Fn& body) {
   auto anyPendingFn = deviceFns(rewriter).warpAnyPending();
   auto whileOp = rewriter.create<mlir::scf::WhileOp>(loc, mlir::TypeRange{}, mlir::ValueRange{});
   Block* condBlock = new Block;
   Block* bodyBlock = new Block;
   whileOp.getBefore().push_back(condBlock);
   whileOp.getAfter().push_back(bodyBlock);
   rewriter.atStartOf(condBlock, [&](SubOpRewriter& rewriter) {
      Value flag = rewriter.create<util::LoadOp>(loc, flagRef);
      Value pending = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, flag, zero8);
      Value pendingI32 = rewriter.create<arith::ExtUIOp>(loc, rewriter.getI32Type(), pending);
      Value anyI32 = rewriter.create<mlir::func::CallOp>(loc, anyPendingFn, mlir::ValueRange{pendingI32}).getResult(0);
      Value cond = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, anyI32, zero32);
      rewriter.create<scf::ConditionOp>(loc, cond, mlir::ValueRange{});
   });
   rewriter.atStartOf(bodyBlock, [&](SubOpRewriter& rewriter) {
      body(rewriter);
      rewriter.create<mlir::scf::YieldOp>(loc);
   });
}

// One lane's critical section under the lock `tryLockFn(lock)` takes:
//    done = 0; while (any lane pending) { if (!done && tryLock(lock)) { critical(); done = 1 } }
// A winner runs `critical`, which must RELEASE the lock, within the same turn, so no lane holds a
// lock while another retries. The retry is unbounded, so contention across warps never drops an
// update; lanes with distinct locks all finish on turn 0, only same-lock lanes take turns.
template <class Fn>
void buildTryLockRetryLoop(SubOpRewriter& rewriter, mlir::Location loc, mlir::func::FuncOp tryLockFn, mlir::Value lock, const Fn& critical) {
   Value zero32 = rewriter.create<arith::ConstantIntOp>(loc, 0, 32);
   Value doneRef = allocaLaneFlag(rewriter, loc);
   Value zero8 = rewriter.create<arith::ConstantIntOp>(loc, 0, 8);
   Value one8 = rewriter.create<arith::ConstantIntOp>(loc, 1, 8);
   rewriter.create<util::StoreOp>(loc, zero8, doneRef, mlir::Value());
   buildWhileAnyLanePending(rewriter, loc, doneRef, zero8, zero32, [&](SubOpRewriter& rewriter) {
      Value done = rewriter.create<util::LoadOp>(loc, doneRef);
      Value pending = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, done, zero8);
      auto pendingIf = rewriter.create<mlir::scf::IfOp>(loc, pending, /*withElseRegion=*/false);
      rewriter.atStartOf(pendingIf.thenBlock(), [&](SubOpRewriter& rewriter) {
         Value gotI32 = rewriter.create<mlir::func::CallOp>(loc, tryLockFn, mlir::ValueRange{lock}).getResult(0);
         Value got = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, gotI32, zero32);
         auto gotIf = rewriter.create<mlir::scf::IfOp>(loc, got, /*withElseRegion=*/false);
         rewriter.atStartOf(gotIf.thenBlock(), [&](SubOpRewriter& rewriter) {
            critical(rewriter);
            rewriter.create<util::StoreOp>(loc, one8, doneRef, mlir::Value());
         });
      });
   });
}
} // namespace

class ReduceOpLowering : public SubOpTupleStreamConsumerConversionPattern<subop::ReduceOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::ReduceOp>::SubOpTupleStreamConsumerConversionPattern;

   LogicalResult match(subop::ReduceOp reduceOp) const override {
      return success();
   }

   void rewrite(subop::ReduceOp reduceOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto referenceType = mlir::cast<subop::StateEntryReference>(reduceOp.getRef().getColumn().type);
      auto members = referenceType.getMembers();
      auto ref = mapping.resolve(reduceOp, reduceOp.getRef());
      EntryStorageHelper storageHelper(reduceOp, members, referenceType.hasLock(), typeConverter);
      if (reduceOp->hasAttr("atomic")) {
         auto valueRef = storageHelper.getPointer(ref, mlir::cast<subop::MemberAttr>(reduceOp.getMembers()[0]).getMember(), rewriter, reduceOp->getLoc());
         implementAtomicReduce(reduceOp, rewriter, valueRef, mapping);
      } else {
         auto loc = reduceOp->getLoc();

         // lockToken is the lock for the slot being combined into: an opaque i64 that the runtime
         // resolves -- a warp-local scratch-slot lock or the block-shared directory lock of the
         // shared path (see LookupPreAggrHtFragment). The tier is data-dependent (a lane may take
         // either), and tryLockPreAggrHTEntry / unlockPreAggrHTEntry tell them apart at runtime.
         // The token is looked up by THIS reduce's ref column: only the fragment lookup
         // that produced this ref registered one. Reduces over other states (simple
         // states, continuous refs) find no token and take the unlocked path.
         auto tokenIt = rewriter.preAggrLock.entryLockPositions.find(&reduceOp.getRef().getColumn());
         mlir::Value lockToken;
         if (rewriter.inGPUStep() && tokenIt != rewriter.preAggrLock.entryLockPositions.end()) lockToken = tokenIt->second;
         // GPU contended path (a registered lock token): the combine runs as the critical section of
         // a non-blocking try-lock retry loop (buildTryLockRetryLoop). A blocking spin deadlocks when
         // several lanes of one lock-step warp target the same entry (a hot group key, e.g. TPC-H
         // Q1's 4 groups over millions of rows), and serializing the whole warp throttles
         // low-cardinality group-bys even when the lanes do not conflict. The CPU and an unlocked GPU
         // reduce emit the plain straight-line combine.
         const bool gpuLocked = static_cast<bool>(lockToken);
         mlir::func::FuncOp unlockFn, tryLockFn;
         if (gpuLocked) {
            tryLockFn = deviceFns(rewriter).tryLockPreAggrHTEntry();
            unlockFn = deviceFns(rewriter).unlockPreAggrHTEntry();
         }

         // The combine itself: load the slot, run the user combine region, store it back; then (on
         // the GPU contended path) release the lock that the caller already holds. Built exactly
         // once (the while-loop below executes it at most once per lane, guarded by `done`).
         auto emitCombineBody = [&](SubOpRewriter& rewriter) {
            auto values = storageHelper.getValueMap(ref, rewriter, reduceOp->getLoc());
            llvm::SmallVector<mlir::Value> arguments;
            for (auto attr : reduceOp.getColumns()) {
               mlir::Value arg = mapping.resolve(reduceOp, mlir::cast<tuples::ColumnRefAttr>(attr));
               if (arg.getType() != mlir::cast<tuples::ColumnRefAttr>(attr).getColumn().type) {
                  arg = rewriter.create<mlir::UnrealizedConversionCastOp>(reduceOp->getLoc(), mlir::cast<tuples::ColumnRefAttr>(attr).getColumn().type, arg).getResult(0);
               }
               arguments.push_back(arg);
            }
            for (auto member : reduceOp.getMembers()) {
               mlir::Value arg = values.get(mlir::cast<subop::MemberAttr>(member).getMember());
               if (arg.getType() != reduceOp.getRegion().getArgument(arguments.size()).getType()) {
                  arg = rewriter.create<mlir::UnrealizedConversionCastOp>(reduceOp->getLoc(), reduceOp.getRegion().getArgument(arguments.size()).getType(), arg).getResult(0);
               }
               arguments.push_back(arg);
            }

            rewriter.inlineBlock<tuples::ReturnOpAdaptor>(&reduceOp.getRegion().front(), arguments, [&](tuples::ReturnOpAdaptor adaptor) {
               for (size_t i = 0; i < reduceOp.getMembers().size(); i++) {
                  auto member = mlir::cast<subop::MemberAttr>(reduceOp.getMembers()[i]).getMember();
                  auto& memberVal = values.get(member);
                  auto updatedVal = adaptor.getResults()[i];
                  if (updatedVal.getType() != memberVal.getType()) {
                     updatedVal = rewriter.create<mlir::UnrealizedConversionCastOp>(reduceOp->getLoc(), memberVal.getType(), updatedVal).getResult(0);
                  }
                  memberVal = updatedVal;
               }
               values.store();
               rewriter.eraseOp(reduceOp);
            });
            if (gpuLocked) {
               rewriter.create<mlir::func::CallOp>(loc, unlockFn, mlir::ValueRange{lockToken});
            }
         };

         if (gpuLocked) {
            buildTryLockRetryLoop(rewriter, loc, tryLockFn, lockToken, emitCombineBody);
         } else {
            emitCombineBody(rewriter);
         }
      }
   }
};

class LockLowering : public SubOpTupleStreamConsumerConversionPattern<subop::LockOp> {
   public:
   using SubOpTupleStreamConsumerConversionPattern<subop::LockOp>::SubOpTupleStreamConsumerConversionPattern;

   LogicalResult match(subop::LockOp lockOp) const override {
      auto refType = lockOp.getRef().getColumn().type;
      auto entryRefType = mlir::dyn_cast_or_null<subop::LookupEntryRefType>(refType);
      if (!entryRefType) return failure();
      auto hashMapType = mlir::dyn_cast_or_null<subop::PreAggrHtType>(entryRefType.getState());
      if (!hashMapType || !hashMapType.getWithLock()) return failure();
      return success();
   }

   void rewrite(subop::LockOp lockOp, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const override {
      auto refType = lockOp.getRef().getColumn().type;
      auto entryRefType = mlir::cast<subop::LookupEntryRefType>(refType);
      auto hashMapType = mlir::cast<subop::PreAggrHtType>(entryRefType.getState());
      assert(hashMapType.hasLock());
      auto storageHelper = EntryStorageHelper(lockOp, hashMapType.getValueMembers(), hashMapType.hasLock(), typeConverter);
      auto ref = mapping.resolve(lockOp, lockOp.getRef());
      auto lockPtr = storageHelper.getLockPointer(ref, rewriter, lockOp->getLoc());
      rt::EntryLock::lock(rewriter, lockOp->getLoc())({lockPtr});
      auto inflight = rewriter.createInFlight(mapping);
      rewriter.inlineBlock<tuples::ReturnOpAdaptor>(&lockOp.getNested().front(), inflight.getRes(), [&](tuples::ReturnOpAdaptor adaptor) {
         if (!adaptor.getResults().empty()) {
            lockOp.getRes().replaceAllUsesWith(adaptor.getResults()[0]);
            rewriter.eraseOp(lockOp);
         } else {
            rewriter.eraseOp(lockOp);
         }
      });
      rt::EntryLock::unlock(rewriter, lockOp->getLoc())({lockPtr});
   }
};

void populateReducePatternsCPU(PatternRegistrar& patterns) {
   patterns.add<LockLowering>();
   patterns.add<ReduceOpLowering>();
}
void populateReducePatternsGPU(PatternRegistrar& patterns) {
   patterns.add<ReduceOpLowering>();
}

} // namespace lingodb::compiler::subop_to_cf
