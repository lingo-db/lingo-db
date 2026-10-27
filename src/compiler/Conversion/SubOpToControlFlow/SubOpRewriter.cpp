#include "SubOpRewriter.h"

using namespace mlir;

namespace lingodb::compiler::subop_to_cf {

mlir::Value SubOpRewriter::storeStepRequirements(mlir::Value exclude) {
   auto outerMapping = executionStepContexts.top().outerMapping;
   auto executionStep = executionStepContexts.top().executionStep;
   llvm::SmallVector<mlir::Type> types;
   for (auto [param, arg, isThreadLocal] : llvm::zip(executionStep.getInputs(), executionStep.getSubOps().front().getArguments(), executionStep.getIsThreadLocal())) {
      if (exclude && arg == exclude && arg.hasOneUse()) continue;
      mlir::Value input = outerMapping.lookup(param);
      types.push_back(input.getType());
   }
   auto tupleType = mlir::TupleType::get(getContext(), types);
   mlir::Value contextPtr = create<util::AllocaOp>(builder.getUnknownLoc(), util::RefType::get(getContext(), tupleType), mlir::Value());
   size_t offset = 0;
   for (auto [param, arg, isThreadLocal] : llvm::zip(executionStep.getInputs(), executionStep.getSubOps().front().getArguments(), executionStep.getIsThreadLocal())) {
      if (exclude && arg == exclude && arg.hasOneUse()) continue;
      mlir::Value input = outerMapping.lookup(param);
      create<util::StoreElementOp>(builder.getUnknownLoc(), input, contextPtr, offset++);
   }
   contextPtr = create<util::GenericMemrefCastOp>(builder.getUnknownLoc(), barePtrType, contextPtr);
   return contextPtr;
}

void SubOpRewriter::cleanup() {
   for (auto* op : toErase) {
      op->dropAllReferences();
      op->dropAllUses();
      op->dropAllDefinedValueUses();
      op->remove();
      op->erase();
   }
}

SubOpRewriter::Guard SubOpRewriter::loadStepRequirements(mlir::Value contextPtr, mlir::TypeConverter* typeConverter, mlir::Value exclude) {
   auto outerMapping = executionStepContexts.top().outerMapping;
   auto executionStep = executionStepContexts.top().executionStep;
   llvm::SmallVector<mlir::Type> types;
   for (auto [param, arg, isThreadLocal] : llvm::zip(executionStep.getInputs(), executionStep.getSubOps().front().getArguments(), executionStep.getIsThreadLocal())) {
      if (exclude && arg == exclude && arg.hasOneUse()) continue;
      mlir::Value input = outerMapping.lookup(param);
      types.push_back(input.getType());
   }
   auto tupleType = mlir::TupleType::get(getContext(), types);
   contextPtr = create<util::GenericMemrefCastOp>(builder.getUnknownLoc(), util::RefType::get(getContext(), tupleType), contextPtr);
   Guard guard(*this);
   size_t offset = 0;
   for (auto [param, arg, isThreadLocal] : llvm::zip(executionStep.getInputs(), executionStep.getSubOps().front().getArguments(), executionStep.getIsThreadLocal())) {
      if (exclude && arg == exclude && arg.hasOneUse()) continue;
      mlir::Value input = outerMapping.lookup(param);
      mlir::Value value = create<util::LoadElementOp>(builder.getUnknownLoc(), input.getType(), contextPtr, offset++);
      if (mlir::cast<mlir::BoolAttr>(isThreadLocal).getValue()) {
         value = rt::ThreadLocal::getLocal(builder, builder.getUnknownLoc())({value})[0];
         value = create<util::GenericMemrefCastOp>(builder.getUnknownLoc(), typeConverter->convertType(arg.getType()), value);
      }
      map(arg, value);
   }
   return guard;
}

mlir::Value SubOpRewriter::getMapped(mlir::Value v) {
   for (auto it = valueMapping.rbegin(); it != valueMapping.rend(); it++) {
      if (it->contains(v)) {
         return getMapped(it->lookup(v));
      }
   }
   return v;
}

void SubOpRewriter::registerOpInserted(mlir::Operation* op) {
   if (op->getDialect()->getNamespace() == "subop") {
      toRewrite.push_back(op);
   } else {
      op->walk([&](mlir::Operation* nestedOp) {
         if (nestedOp->getDialect()->getNamespace() != "subop") {
            for (auto& operand : nestedOp->getOpOperands()) {
               operand.set(getMapped(operand.get()));
            }
         }
      });
   }
}

void SubOpRewriter::eraseOp(Operation* op) {
   assert(!isErased.contains(op));
   toErase.push_back(op);
   isErased.insert(op);
}

void SubOpRewriter::replaceOp(Operation* op, ValueRange newValues) {
   assert(op->getNumResults() == newValues.size());
   for (auto z : llvm::zip(op->getResults(), newValues)) {
      valueMapping[0].map(std::get<0>(z), std::get<1>(z));
   }
   eraseOp(op);
}

mlir::Block* SubOpRewriter::cloneBlock(mlir::Block* block, IRMapping& mapping) {
   mlir::Block* clonedBlock = new mlir::Block;
   for (auto arg : block->getArguments()) {
      auto clonedArg = clonedBlock->addArgument(arg.getType(), arg.getLoc());
      mapping.map(arg, clonedArg);
   }
   atStartOf(clonedBlock, [&](SubOpRewriter& rewriter) {
      for (auto& op : block->getOperations()) {
         rewriter.builder.insert(clone(&op, mapping));
      }
   });

   return clonedBlock;
}

mlir::Operation* SubOpRewriter::clone(mlir::Operation* op, IRMapping& mapping) {
   auto* cloned = op->cloneWithoutRegions(mapping);
   for (auto r : llvm::zip(op->getRegions(), cloned->getRegions())) {
      for (auto& b : std::get<0>(r).getBlocks()) {
         std::get<1>(r).push_back(cloneBlock(&b, mapping));
      }
   }

   return cloned;
}

subop::InFlightOp SubOpRewriter::createInFlight(ColumnMapping mapping) {
   auto newInFlight = mapping.createInFlight(builder);
   inFlightTupleStreams[newInFlight] = InFlightTupleStream{mlir::cast<subop::InFlightOp>(newInFlight.getDefiningOp()), mapping};
   return mlir::cast<subop::InFlightOp>(newInFlight.getDefiningOp());
}

void SubOpRewriter::replaceTupleStream(mlir::Value tupleStream, ColumnMapping& mapping) {
   mlir::Value newInFlight = builder.create<subop::InFlightOp>(builder.getUnknownLoc(), mlir::ValueRange{}, mlir::ArrayAttr::get(getContext(), {}));
   eraseOp(newInFlight.getDefiningOp());
   inFlightTupleStreams[tupleStream] = InFlightTupleStream{mlir::cast<subop::InFlightOp>(newInFlight.getDefiningOp()), std::move(mapping)};
   if (auto* definingOp = tupleStream.getDefiningOp()) {
      eraseOp(definingOp);
   }
}

void SubOpRewriter::rewrite(mlir::Operation* op, mlir::Operation* before) {
   if (isErased.contains(op)) return;
   if (before) {
      builder.setInsertionPoint(before);
   } else {
      builder.setInsertionPoint(op);
   }
   for (auto& p : patternList.patterns[op->getName()]) { //todo: ordering
      if (p->matchAndRewrite(op, *this).succeeded()) {
         llvm::SmallVector<mlir::Operation*> localRewrite = std::move(toRewrite);
         for (auto* r : localRewrite) {
            if (shouldRewrite(r)) {
               rewrite(r);
            }
         }
         return;
      }
   }
   op->dump();
   llvm::dbgs() << "Could not rewrite" << op->getName() << "\n";
   assert(false);
}

bool SubOpRewriter::shouldRewrite(mlir::Operation* op) {
   if (op->getDialect()->getNamespace() == "subop") {
      return true;
   }
   if (auto unrealizedCast = mlir::dyn_cast_or_null<mlir::UnrealizedConversionCastOp>(op)) {
      return llvm::any_of(unrealizedCast.getOutputs().getTypes(), [&](mlir::Type t) {
                return t.getDialect().getNamespace() == "subop";
             }) ||
         llvm::any_of(unrealizedCast.getInputs().getTypes(), [&](mlir::Type t) {
                return t.getDialect().getNamespace() == "subop";
             });
   }
   return false;
}

void SubOpRewriter::rewrite(mlir::Block* block) {
   block->walk<WalkOrder::PreOrder>([this](mlir::Operation* op) {
      if (shouldRewrite(op)) {
         rewrite(op);
         return WalkResult::skip();
      }
      return WalkResult::advance();
   });
   for (auto* op : toErase) {
      op->dropAllReferences();
      op->dropAllUses();
      op->remove();
      op->erase();
   }
}

void SubOpRewriter::insertAndRewrite(mlir::Operation* op) {
   builder.insert(op);
   if (op->getDialect()->getNamespace() == "subop") {
      rewrite(op);
   }
}

} // namespace lingodb::compiler::subop_to_cf
