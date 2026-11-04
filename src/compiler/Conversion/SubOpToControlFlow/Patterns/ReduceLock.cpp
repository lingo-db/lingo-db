// subop.reduce, and subop.lock around it: combining a tuple into a state entry.
// ReduceOpLowering is the catch-all for every reduce that no state-specific pattern claimed.
#include "../Patterns.h"

using namespace mlir;

namespace lingodb::compiler::subop_to_cf {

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
   patterns.add<LockLowering>(); // GroupJoin probe per-entry lock
   patterns.add<ReduceOpLowering>();
}

} // namespace lingodb::compiler::subop_to_cf
