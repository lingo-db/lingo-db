// Lowering patterns for reduce (the catch-all lowering) and lock.
#include "../Patterns.h"

using namespace mlir;

namespace lingodb::compiler::subop_to_cf {

void implementAtomicReduce(subop::ReduceOp reduceOp, SubOpRewriter& rewriter, mlir::Value valueRef, ColumnMapping& mapping) {
   auto loc = reduceOp->getLoc();
   auto elementType = mlir::cast<util::RefType>(valueRef.getType()).getElementType();
   auto origElementType = mlir::cast<util::RefType>(valueRef.getType()).getElementType();
   if (elementType.isInteger(1)) {
      elementType = rewriter.getI8Type();
      valueRef = rewriter.create<util::GenericMemrefCastOp>(loc, util::RefType::get(rewriter.getContext(), elementType), valueRef);
   }
   auto memRefType = mlir::MemRefType::get({}, elementType);
   auto memRef = rewriter.create<util::ToMemrefOp>(reduceOp->getLoc(), memRefType, valueRef);
   auto returnOp = mlir::cast<tuples::ReturnOp>(reduceOp.getRegion().front().getTerminator());
   ::mlir::arith::AtomicRMWKind atomicKind = mlir::arith::AtomicRMWKind::maximumf; //maxf is invalid value;
   mlir::Value memberValue = reduceOp.getRegion().front().getArguments().back();
   mlir::Value atomicOperand;

   if (auto* defOp = returnOp.getResults()[0].getDefiningOp()) {
      if (auto addFOp = mlir::dyn_cast_or_null<mlir::arith::AddFOp>(defOp)) {
         if (addFOp.getLhs() == memberValue) {
            atomicKind = mlir::arith::AtomicRMWKind::addf;
            atomicOperand = addFOp.getRhs();
         } else if (addFOp.getRhs() == memberValue) {
            atomicKind = mlir::arith::AtomicRMWKind::addf;
            atomicOperand = addFOp.getLhs();
         }
      }

      if (auto addIOp = mlir::dyn_cast_or_null<mlir::arith::AddIOp>(defOp)) {
         if (addIOp.getLhs() == memberValue) {
            atomicKind = mlir::arith::AtomicRMWKind::addi;
            atomicOperand = addIOp.getRhs();
         } else if (addIOp.getRhs() == memberValue) {
            atomicKind = mlir::arith::AtomicRMWKind::addi;
            atomicOperand = addIOp.getLhs();
         }
      }
      if (auto orIOp = mlir::dyn_cast_or_null<mlir::arith::OrIOp>(defOp)) {
         if (orIOp.getLhs() == memberValue) {
            atomicKind = mlir::arith::AtomicRMWKind::ori;
            atomicOperand = orIOp.getRhs();
         } else if (orIOp.getRhs() == memberValue) {
            atomicKind = mlir::arith::AtomicRMWKind::ori;
            atomicOperand = orIOp.getLhs();
         }
      }
      //todo: continue
   }

   if (atomicOperand) {
      llvm::SmallVector<mlir::Value> arguments;
      for (auto attr : reduceOp.getColumns()) {
         mlir::Value arg = mapping.resolve(reduceOp, mlir::cast<tuples::ColumnRefAttr>(attr));
         if (arg.getType() != mlir::cast<tuples::ColumnRefAttr>(attr).getColumn().type) {
            arg = rewriter.create<mlir::UnrealizedConversionCastOp>(reduceOp->getLoc(), mlir::cast<tuples::ColumnRefAttr>(attr).getColumn().type, arg).getResult(0);
         }
         arguments.push_back(arg);
      }

      arguments.push_back(rewriter.create<util::UndefOp>(loc, origElementType));
      mlir::IRMapping mapper;
      mlir::Block* b = &reduceOp.getRegion().front();
      assert(b->getNumArguments() == arguments.size());
      for (auto i = 0ull; i < b->getNumArguments(); i++) {
         mapper.map(b->getArgument(i), arguments[i]);
      }
      for (auto& x : b->getOperations()) {
         if (&x != returnOp.getOperation()) {
            rewriter.insert(rewriter.clone(&x, mapper));
         }
      }
      atomicOperand = mapper.lookup(atomicOperand);
      if (atomicOperand.getType().isInteger(1)) {
         atomicOperand = rewriter.create<arith::ExtUIOp>(loc, rewriter.getI8Type(), atomicOperand);
      }
      rewriter.create<memref::AtomicRMWOp>(loc, atomicOperand.getType(), atomicKind, atomicOperand, memRef, ValueRange{});
      rewriter.eraseOp(reduceOp);
   } else {
      auto genericOp = rewriter.create<memref::GenericAtomicRMWOp>(loc, memRef, mlir::ValueRange{});
      llvm::SmallVector<mlir::Value> arguments;
      for (auto attr : reduceOp.getColumns()) {
         mlir::Value arg = mapping.resolve(reduceOp, mlir::cast<tuples::ColumnRefAttr>(attr));
         if (arg.getType() != mlir::cast<tuples::ColumnRefAttr>(attr).getColumn().type) {
            arg = rewriter.create<mlir::UnrealizedConversionCastOp>(reduceOp->getLoc(), mlir::cast<tuples::ColumnRefAttr>(attr).getColumn().type, arg).getResult(0);
         }
         arguments.push_back(arg);
      }

      arguments.push_back(genericOp.getCurrentValue());

      rewriter.atStartOf(genericOp.getBody(), [&](SubOpRewriter& rewriter) {
         rewriter.inlineBlock<tuples::ReturnOpAdaptor>(&reduceOp.getRegion().front(), arguments, [&](tuples::ReturnOpAdaptor adaptor) {
            mlir::Value atomicResult = adaptor.getResults()[0];
            if (atomicResult.getType().isInteger(1)) {
               atomicResult = rewriter.create<arith::ExtUIOp>(loc, rewriter.getI8Type(), atomicResult);
            }
            rewriter.create<memref::AtomicYieldOp>(loc, atomicResult);
            rewriter.eraseOp(reduceOp);
         });
      });
   }
}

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

void populateReducePatterns(PatternRegistrar& patterns) {
   patterns.add<LockLowering>();
   patterns.add<ReduceOpLowering>();
}
} // namespace lingodb::compiler::subop_to_cf
