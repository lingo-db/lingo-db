// The SubOp rewriter: a custom, single-walk pattern driver for the lowering.
#pragma once
#include "PatternBase.h"

namespace lingodb::compiler::subop_to_cf {
struct InFlightTupleStream {
   subop::InFlightOp inFlightOp;
   ColumnMapping columnMapping;
};

class SubOpRewriter {
   PatternList& patternList;
   mlir::OpBuilder builder;
   llvm::SmallVector<mlir::IRMapping> valueMapping;
   llvm::DenseMap<mlir::Value, InFlightTupleStream> inFlightTupleStreams;
   llvm::SmallVector<mlir::Operation*> toErase;
   llvm::DenseSet<mlir::Operation*> isErased;
   llvm::SmallVector<mlir::Operation*> toRewrite;
   mlir::Operation* currentStreamLoc = nullptr;
   struct ExecutionStepContext {
      subop::ExecutionStepOp executionStep;
      mlir::IRMapping& outerMapping;
   };
   std::stack<ExecutionStepContext> executionStepContexts;

   util::RefType barePtrType;

   public:
   SubOpRewriter(PatternList& patternList, subop::ExecutionStepOp executionStep, mlir::IRMapping& outerMapping) : patternList(patternList), builder(executionStep), executionStepContexts{} {
      valueMapping.push_back(mlir::IRMapping());
      executionStepContexts.push({executionStep, outerMapping});
      barePtrType = util::RefType::get(getContext(), builder.getI8Type());
   }
   auto getIndexType() { return builder.getIndexType(); }
   auto setInsertionPointAfter(mlir::Operation* op) { return builder.setInsertionPointAfter(op); }
   auto getIntegerAttr(mlir::Type t, int64_t v) { return builder.getIntegerAttr(t, v); }
   auto getNamedAttr(llvm::StringRef s, mlir::Attribute v) { return builder.getNamedAttr(s, v); }
   auto getArrayAttr(llvm::ArrayRef<mlir::Attribute> v) { return builder.getArrayAttr(v); }
   auto getDictionaryAttr(llvm::ArrayRef<mlir::NamedAttribute> v) { return builder.getDictionaryAttr(v); }
   auto getI8Type() { return builder.getI8Type(); }
   auto getI1Type() { return builder.getI1Type(); }
   auto getI64Type() { return builder.getI64Type(); }
   auto getStringAttr(const Twine& bytes) { return builder.getStringAttr(bytes); }
   auto getPtrType() { return barePtrType; }
   mlir::Value storeStepRequirements(mlir::Value exclude = {}) {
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
   void cleanup() {
      for (auto* op : toErase) {
         op->dropAllReferences();
         op->dropAllUses();
         op->dropAllDefinedValueUses();
         op->remove();
         op->erase();
      }
   }
   class Guard {
      SubOpRewriter& rewriter;

      public:
      Guard(SubOpRewriter& rewriter) : rewriter(rewriter) {
         rewriter.valueMapping.push_back(mlir::IRMapping());
      }
      ~Guard() {
         rewriter.valueMapping.pop_back();
      }
   };
   Guard loadStepRequirements(mlir::Value contextPtr, mlir::TypeConverter* typeConverter, mlir::Value exclude = {}) {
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
   class NestingGuard {
      SubOpRewriter& rewriter;

      public:
      NestingGuard(SubOpRewriter& rewriter, mlir::IRMapping& outerMapping, subop::ExecutionStepOp executionStepOp) : rewriter(rewriter) {
         rewriter.executionStepContexts.push({executionStepOp, outerMapping});
      }
      ~NestingGuard() {
         rewriter.executionStepContexts.pop();
      }
   };
   NestingGuard nest(mlir::IRMapping& outerMapping, subop::ExecutionStepOp executionStepOp) {
      return NestingGuard(*this, outerMapping, executionStepOp);
   }
   mlir::Value getMapped(mlir::Value v) {
      for (auto it = valueMapping.rbegin(); it != valueMapping.rend(); it++) {
         if (it->contains(v)) {
            return getMapped(it->lookup(v));
         }
      }
      return v;
   }
   template <class Fn>
   void atStartOf(mlir::Block* block, const Fn& fn) {
      mlir::OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToStart(block);
      return fn(*this);
   }

   template <typename OpTy, typename... Args>
   OpTy create(Location location, Args&&... args) {
      OpTy res = builder.create<OpTy>(location, std::forward<Args>(args)...);
      if (res->getDialect()->getNamespace() == "subop" || mlir::isa<mlir::UnrealizedConversionCastOp>(res.getOperation())) {
         toRewrite.push_back(res.getOperation());
         //   rewrite(res.getOperation());
      }
      return res;
   }
   template <typename OpTy, typename... Args>
   void createOrFold(llvm::SmallVector<Value>& results, Location location, Args&&... args) {
      OpTy res = builder.create<OpTy>(location, std::forward<Args>(args)...);
      if (succeeded(builder.tryFold(res, results))) {
         // If folding was successful, we don't need to rewrite the operation.
         res->erase();
         return;
      }
      ResultRange opResults = res->getResults();
      results.assign(opResults.begin(), opResults.end());
      if (res->getDialect()->getNamespace() == "subop" || mlir::isa<mlir::UnrealizedConversionCastOp>(res.getOperation())) {
         toRewrite.push_back(res.getOperation());
         //   rewrite(res.getOperation());
      }
   }
   void registerOpInserted(mlir::Operation* op) {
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
   template <typename OpTy, typename... Args>
   OpTy replaceOpWithNewOp(mlir::Operation* op, Args&&... args) {
      auto res = create<OpTy>(op->getLoc(), std::forward<Args>(args)...);
      replaceOp(op, res->getResults());
      return res;
   }
   void eraseOp(Operation* op) {
      assert(!isErased.contains(op));
      toErase.push_back(op);
      isErased.insert(op);
   }
   void replaceOp(Operation* op, ValueRange newValues) {
      assert(op->getNumResults() == newValues.size());
      for (auto z : llvm::zip(op->getResults(), newValues)) {
         valueMapping[0].map(std::get<0>(z), std::get<1>(z));
      }
      eraseOp(op);
   }
   mlir::Block* cloneBlock(mlir::Block* block, IRMapping& mapping) {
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
   void map(mlir::Value v, mlir::Value mapped) {
      valueMapping[0].map(v, mapped);
   }
   mlir::Operation* clone(mlir::Operation* op, IRMapping& mapping) {
      auto* cloned = op->cloneWithoutRegions(mapping);
      for (auto r : llvm::zip(op->getRegions(), cloned->getRegions())) {
         for (auto& b : std::get<0>(r).getBlocks()) {
            std::get<1>(r).push_back(cloneBlock(&b, mapping));
         }
      }

      return cloned;
   }
   InFlightTupleStream getTupleStream(mlir::Value v) {
      return inFlightTupleStreams[v];
   }
   subop::InFlightOp createInFlight(ColumnMapping mapping) {
      auto newInFlight = mapping.createInFlight(builder);
      inFlightTupleStreams[newInFlight] = InFlightTupleStream{mlir::cast<subop::InFlightOp>(newInFlight.getDefiningOp()), mapping};
      return mlir::cast<subop::InFlightOp>(newInFlight.getDefiningOp());
   }
   void replaceTupleStream(mlir::Value tupleStream, ColumnMapping& mapping) {
      mlir::Value newInFlight = builder.create<subop::InFlightOp>(builder.getUnknownLoc(), mlir::ValueRange{}, mlir::ArrayAttr::get(getContext(), {}));
      eraseOp(newInFlight.getDefiningOp());
      inFlightTupleStreams[tupleStream] = InFlightTupleStream{mlir::cast<subop::InFlightOp>(newInFlight.getDefiningOp()), std::move(mapping)};
      if (auto* definingOp = tupleStream.getDefiningOp()) {
         eraseOp(definingOp);
      }
   }

   template <class AdaptorType>
   void inlineBlock(mlir::Block* block, mlir::ValueRange values, const std::function<void(AdaptorType)> processTerminator) {
      for (auto z : llvm::zip(block->getArguments(), values)) {
         std::get<0>(z).replaceAllUsesWith(std::get<1>(z));
      }
      llvm::SmallVector<mlir::Operation*> toInsert;
      mlir::Operation* terminator;
      for (auto& op : block->getOperations()) {
         if (&op != block->getTerminator()) {
            toInsert.push_back(&op);
         } else {
            terminator = &op;
            break;
         }
      }
      for (auto* op : toInsert) {
         op->remove();
         llvm::SmallVector<mlir::Value> res;
         if (builder.tryFold(op, res).succeeded()) {
            op->replaceAllUsesWith(res);
            eraseOp(op);
         } else {
            builder.insert(op);
            registerOpInserted(op);
         }
      }
      llvm::SmallVector<mlir::Value> adaptorVals;
      for (auto operand : terminator->getOperands()) {
         adaptorVals.push_back(getMapped(operand));
      }
      AdaptorType adaptor(adaptorVals);
      processTerminator(adaptor);
      terminator->remove();
      eraseOp(terminator);
   }

   mlir::MLIRContext* getContext() {
      return builder.getContext();
   }
   operator mlir::OpBuilder&() { return builder; }

   void rewrite(mlir::Operation* op, mlir::Operation* before = nullptr) {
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

   bool shouldRewrite(mlir::Operation* op) {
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
   void rewrite(mlir::Block* block) {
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
   void insert(mlir::Operation* op) {
      builder.insert(op);
      registerOpInserted(op);
   }
   void insertAndRewrite(mlir::Operation* op) {
      builder.insert(op);
      if (op->getDialect()->getNamespace() == "subop") {
         rewrite(op);
      }
   }

   mlir::Operation* getCurrentStreamLoc() {
      return currentStreamLoc;
   }
   template <class Fn>
   mlir::LogicalResult implementStreamConsumer(mlir::Value stream, const Fn& impl) {
      auto& streamInfo = inFlightTupleStreams[stream];
      ColumnMapping mapping;
      if (stream.hasOneUse()) {
         mapping = std::move(streamInfo.columnMapping);
      } else {
         mapping = streamInfo.columnMapping;
      }

      mlir::OpBuilder::InsertionGuard guard(builder);
      currentStreamLoc = streamInfo.inFlightOp.getOperation();
      builder.setInsertionPoint(streamInfo.inFlightOp);
      mlir::LogicalResult res = impl(*this, mapping);
      currentStreamLoc = nullptr;
      return res;
   }
};
} // namespace lingodb::compiler::subop_to_cf
