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
         // A reduce whose members are all nested STATES (the window operator's per-group
         // GrowingBuffer) appends through an already thread-safe buffer insert and never
         // changes the stored pointer -- it needs NO entry lock. Taking one here also
         // DEADLOCKS full-outer-join windows: the join's second physical channel (a whole
         // second lookup+reduce with its own lock) is emitted inside the first reduce's
         // region, so two bits of the per-block lock bitmap are held NESTED -- a same-bit
         // collision spins on itself forever (TPC-DS q51).
         bool allStateMembers = !reduceOp.getMembers().empty();
         for (auto member : reduceOp.getMembers()) {
            allStateMembers &= mlir::isa<subop::State>(mlir::cast<subop::MemberAttr>(member).getMember().internal->type);
         }
         if (allStateMembers) lockToken = mlir::Value();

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
      auto loc = lockOp->getLoc();
      auto lockPtr = storageHelper.getLockPointer(ref, rewriter, loc);
      // On GPU the lock word lives in global memory and the nested reduce/scatter run
      // concurrently across thread blocks, so we must use the global-scope device spin
      // lock (atomicCAS + global __threadfence) instead of the host EntryLock runtime call,
      // which is not callable from a kernel.
      // Drive the nested pipeline (the guarded reduce/scatter) by inlining each sub-op and
      // lowering it immediately (insertAndRewrite), mirroring NestedMapLowering. inlineBlock
      // only *registers* the ops, which leaves a terminal sink reduce undriven -> dropped, so
      // the aggregate never gets written (the bug that made the guarded reduce produce defaults).
      auto& nestedBlock = lockOp.getNested().front();
      auto returnOp = mlir::cast<tuples::ReturnOp>(nestedBlock.getTerminator());
      ColumnMapping nestedMapping = mapping;
      if (kGpuDeviceCoherentLockedCombine && rewriter.inGPUStep()) {
         // The guarded combine reads and writes an entry that other thread blocks update under the
         // same lock. On a runtime whose plain global accesses are only coherent within a block,
         // its emitter turns accesses through a `device_coherent` cast into device-coherent ones.
         auto coherentRef = rewriter.create<util::GenericMemrefCastOp>(loc, ref.getType(), ref);
         coherentRef->setAttr("device_coherent", mlir::UnitAttr::get(rewriter.getContext()));
         nestedMapping.define(lockOp.getRef(), coherentRef);
      }
      llvm::SmallVector<mlir::Operation*> nestedOps;
      for (auto& op : nestedBlock) {
         if (&op == returnOp.getOperation()) break;
         nestedOps.push_back(&op);
      }
      mlir::func::FuncOp gpuTryAcquire, gpuRelease;
      if (rewriter.inGPUStep()) {
         gpuTryAcquire = deviceFns(rewriter).tryAcquireEntryLock();
         gpuRelease = deviceFns(rewriter).releaseEntryLock();
      }
      // Inline + immediately lower the guarded nested pipeline (the reduce/scatter) at the current
      // insertion point. The in-flight that the nested ops consume MUST be created here too: a
      // stream-consumer (subop.reduce) emits its combine at the location of the in-flight op it
      // consumes (implementStreamConsumer sets the insertion point to that op), NOT where the
      // consumer physically sits. Creating the in-flight outside the GPU try-retry loop would
      // therefore emit the load/add/store OUTSIDE the lock critical section -- the combine then
      // runs unlocked and lock-step wavefronts lose all-but-one same-entry update (deterministic
      // wrong sums; the long-standing GroupJoin miscompile). Anchoring it here keeps the whole
      // acquire/combine/release inside one lane's turn. insertAndRewrite MOVES each op, so this
      // runs at most ONCE per lowering (both branches below call it exactly once).
      auto emitNested = [&](SubOpRewriter& rewriter) {
         auto inflight = rewriter.createInFlight(nestedMapping);
         nestedBlock.getArgument(0).replaceAllUsesWith(inflight.getRes());
         for (auto* op : nestedOps) {
            op->remove();
            rewriter.insertAndRewrite(op);
         }
      };
      // Warp-aggregated group lock is the default; LINGODB_NO_WARPAGG_LOCK selects the plain
      // per-lane try-retry path below as a fallback.
      static const bool disableWarpAggLock = getenv("LINGODB_NO_WARPAGG_LOCK") != nullptr;
      if (rewriter.inGPUStep() && !disableWarpAggLock) {
         mlir::Value zero32r = rewriter.create<mlir::arith::ConstantIntOp>(loc, 0, 32);
         // === warp-aggregated group lock ===
         // The plain per-lane try-retry loop (fallback below) pays TWO device-scope __threadfence's
         // per matching row (acquire+release). For table scans clustered by key (e.g. lineitem by
         // orderkey feeding a group-by/GroupJoin), a wavefront's lanes largely hit the SAME entry,
         // so most of those fences are redundant. Here we detect the same-entry lane group with
         // __match_any (warpAggGroupMaskPtr on the entry/lock pointer), the group LEADER takes the
         // global lock ONCE (one device acquire fence), the members serially combine under that
         // single held lock using only cheap block-scope fences (same-warp lanes share the CU's
         // L1), then the leader releases ONCE (one device release fence). Device fences per group:
         // 2K -> 2, and the intra-warp same-entry lock contention is removed. Cross-CU mutual
         // exclusion is unchanged (the leader still holds the real global lock). Measured on TPC-H
         // Q3: kernel_4 (the lineitem->orders join+aggregate) 116ms -> 56ms at SF50, 21->10ms at
         // SF10; all 22 TPC-H queries bit-identical to the per-lane path.
         auto* ctxt = rewriter.getContext();
         auto i8p = rewriter.getI8PtrType();
         auto i32t = rewriter.getI32Type();
         auto groupMaskPtrFn = deviceFns(rewriter).warpAggGroupMaskPtr();
         auto isLeaderFn = deviceFns(rewriter).warpIsLeaderMask();
         auto broadcastFn = deviceFns(rewriter).warpBroadcastMask();
         auto groupActiveFn = deviceFns(rewriter).warpGroupActive();
         auto blockFenceFn = deviceFns(rewriter).threadfenceBlock();
         mlir::Value lockPtrI8 = rewriter.create<util::GenericMemrefCastOp>(loc, i8p, lockPtr);
         // group key = the entry/lock POINTER (grouping by ADDRESS, not hash -> no hash-collision
         // false grouping); the pointer->int is done inside warpAggGroupMaskPtr.
         mlir::Value mask = rewriter.create<mlir::func::CallOp>(loc, groupMaskPtrFn, mlir::ValueRange{lockPtrI8}).getResult(0);
         mlir::Value isLeaderI = rewriter.create<mlir::func::CallOp>(loc, isLeaderFn, mlir::ValueRange{mask}).getResult(0);
         mlir::Value zero32w = rewriter.create<mlir::arith::ConstantIntOp>(loc, 0, 32);
         mlir::Value isLeader = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, isLeaderI, zero32w);
         mlir::Value zero8 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 0, 8);
         mlir::Value one8 = rewriter.create<mlir::arith::ConstantIntOp>(loc, 1, 8);
         mlir::Value doneRef, innerRef;
         rewriter.atStartOf(rewriter.getGPUKernelBody(), [&](SubOpRewriter& rewriter) {
            doneRef = rewriter.create<util::AllocaOp>(loc, util::RefType::get(ctxt, rewriter.getI8Type()), mlir::Value());
            innerRef = rewriter.create<util::AllocaOp>(loc, util::RefType::get(ctxt, rewriter.getI8Type()), mlir::Value());
         });
         rewriter.create<util::StoreOp>(loc, zero8, doneRef, mlir::Value());
         // NON-BLOCKING outer retry loop. Each turn: the leader of a not-yet-done group makes ONE
         // try-acquire; if it wins, the whole group serially combines under that single held lock
         // (inner loop, one member per turn, block-scope fences) and the leader RELEASES within the
         // SAME turn. A lane therefore never holds a lock while waiting to acquire another -> no
         // cross-warp lock-ordering deadlock (the invariant the per-lane loop below also preserves;
         // the earlier two-phase "acquire-all-then-combine" version violated it and hung on Q13).
         // Wave-uniform gate (warpAnyPending) so all lanes iterate together on CDNA.
         buildWhileAnyLanePending(rewriter, loc, doneRef, zero8, zero32r, [&](SubOpRewriter& rewriter) {
            mlir::Value d = rewriter.create<util::LoadOp>(loc, doneRef);
            mlir::Value notDone = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, d, zero8);
            mlir::Value tryNow = rewriter.create<mlir::arith::AndIOp>(loc, isLeader, notDone);
            // got = tryNow ? tryAcquire(lock) : 0   (only the leader of a pending group attempts)
            auto gotIf = rewriter.create<mlir::scf::IfOp>(
               loc, tryNow,
               [&](mlir::OpBuilder& b, mlir::Location l) {
                  mlir::Value g = b.create<mlir::func::CallOp>(l, gpuTryAcquire, mlir::ValueRange{lockPtrI8}).getResult(0);
                  b.create<mlir::scf::YieldOp>(l, g);
               },
               [&](mlir::OpBuilder& b, mlir::Location l) {
                  mlir::Value z = b.create<mlir::arith::ConstantIntOp>(l, 0, 32);
                  b.create<mlir::scf::YieldOp>(l, z);
               });
            mlir::Value got = gotIf.getResult(0);
            // Broadcast the leader's acquire result to every group member so the whole group knows
            // it may combine this turn.
            mlir::Value gotBroad = rewriter.create<mlir::func::CallOp>(loc, broadcastFn, mlir::ValueRange{mask, got}).getResult(0);
            mlir::Value wonB = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, gotBroad, zero32w);
            mlir::Value wonGroup = rewriter.create<mlir::arith::AndIOp>(loc, wonB, notDone);
            // Inner loop: serialize the winning group's members (one per turn); lanes not combining
            // this turn start "done" for the inner loop and just idle.
            mlir::Value startInner = rewriter.create<mlir::arith::SelectOp>(loc, wonGroup, zero8, one8);
            rewriter.create<util::StoreOp>(loc, startInner, innerRef, mlir::Value());
            buildWhileAnyLanePending(rewriter, loc, innerRef, zero8, zero32r, [&](SubOpRewriter& rewriter) {
               mlir::Value id = rewriter.create<util::LoadOp>(loc, innerRef);
               mlir::Value ip = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::eq, id, zero8);
               mlir::Value ipI32 = rewriter.create<mlir::arith::ExtUIOp>(loc, i32t, ip);
               mlir::Value activeI = rewriter.create<mlir::func::CallOp>(loc, groupActiveFn, mlir::ValueRange{mask, ipI32}).getResult(0);
               mlir::Value active = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, activeI, zero32r);
               auto activeIf = rewriter.create<mlir::scf::IfOp>(loc, active, /*withElse=*/false);
               rewriter.atStartOf(activeIf.thenBlock(), [&](SubOpRewriter& rewriter) {
                  emitNested(rewriter);
                  rewriter.create<mlir::func::CallOp>(loc, blockFenceFn, mlir::ValueRange{});
                  rewriter.create<util::StoreOp>(loc, one8, innerRef, mlir::Value());
               });
            });
            // The leader that actually acquired releases (one device release fence per won group).
            mlir::Value gotSelf = rewriter.create<mlir::arith::CmpIOp>(loc, mlir::arith::CmpIPredicate::ne, got, zero32w);
            mlir::Value relCond = rewriter.create<mlir::arith::AndIOp>(loc, tryNow, gotSelf);
            auto relIf = rewriter.create<mlir::scf::IfOp>(loc, relCond, /*withElse=*/false);
            rewriter.atStartOf(relIf.thenBlock(), [&](SubOpRewriter& rewriter) {
               rewriter.create<mlir::func::CallOp>(loc, gpuRelease, mlir::ValueRange{lockPtrI8});
            });
            // Every member of a won group is now combined -> mark done so it exits the outer loop.
            auto doneIf = rewriter.create<mlir::scf::IfOp>(loc, wonGroup, /*withElse=*/false);
            rewriter.atStartOf(doneIf.thenBlock(), [&](SubOpRewriter& rewriter) {
               rewriter.create<util::StoreOp>(loc, one8, doneRef, mlir::Value());
            });
         });
      } else if (rewriter.inGPUStep()) {
         // Per-lane fallback: the same non-blocking try-retry loop as the ReduceOp combine, on the
         // entry's own lock. A winner runs the guarded combine and releases within its turn;
         // distinct-entry lanes all win on turn 0, only same-entry lanes serialize.
         mlir::Value lockPtrI8 = rewriter.create<util::GenericMemrefCastOp>(loc, rewriter.getI8PtrType(), lockPtr);
         buildTryLockRetryLoop(rewriter, loc, gpuTryAcquire, lockPtrI8, [&](SubOpRewriter& rewriter) {
            emitNested(rewriter);
            rewriter.create<mlir::func::CallOp>(loc, gpuRelease, mlir::ValueRange{lockPtrI8});
         });
      } else {
         rt::EntryLock::lock(rewriter, loc)({lockPtr});
         emitNested(rewriter);
         rt::EntryLock::unlock(rewriter, loc)({lockPtr});
      }
      // The guarded ops are sinks (no result stream); continue lock.res as a passthrough of the
      // input columns so any downstream consumer keeps streaming after the lock is released.
      assert(returnOp.getResults().empty() && "subop.lock with a result stream not supported on GPU");
      rewriter.replaceTupleStream(lockOp, mapping);
   }
};

void populateReducePatternsCPU(PatternRegistrar& patterns) {
   patterns.add<LockLowering>();
   patterns.add<ReduceOpLowering>();
}
void populateReducePatternsGPU(PatternRegistrar& patterns) {
   patterns.add<LockLowering>(); // GroupJoin probe per-entry lock
   patterns.add<ReduceOpLowering>();
}

} // namespace lingodb::compiler::subop_to_cf
