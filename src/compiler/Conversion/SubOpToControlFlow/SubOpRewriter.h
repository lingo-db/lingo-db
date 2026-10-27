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
   auto getI8PtrType() { return util::RefType::get(getI8Type()); }
   auto getStringAttr(const Twine& bytes) { return builder.getStringAttr(bytes); }
   auto getPtrType() { return barePtrType; }
   mlir::Value storeStepRequirements(mlir::Value exclude = {});
   void cleanup();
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
   Guard loadStepRequirements(mlir::Value contextPtr, mlir::TypeConverter* typeConverter, mlir::Value exclude = {});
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
   mlir::Value getMapped(mlir::Value v);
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
   void registerOpInserted(mlir::Operation* op);
   template <typename OpTy, typename... Args>
   OpTy replaceOpWithNewOp(mlir::Operation* op, Args&&... args) {
      auto res = create<OpTy>(op->getLoc(), std::forward<Args>(args)...);
      replaceOp(op, res->getResults());
      return res;
   }
   void eraseOp(Operation* op);
   void replaceOp(Operation* op, ValueRange newValues);
   mlir::Block* cloneBlock(mlir::Block* block, IRMapping& mapping);
   void map(mlir::Value v, mlir::Value mapped) {
      valueMapping[0].map(v, mapped);
   }
   mlir::Operation* clone(mlir::Operation* op, IRMapping& mapping);
   InFlightTupleStream getTupleStream(mlir::Value v) {
      return inFlightTupleStreams[v];
   }
   subop::InFlightOp createInFlight(ColumnMapping mapping);
   void replaceTupleStream(mlir::Value tupleStream, ColumnMapping& mapping);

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

   void rewrite(mlir::Operation* op, mlir::Operation* before = nullptr);

   bool shouldRewrite(mlir::Operation* op);
   void rewrite(mlir::Block* block);
   void insert(mlir::Operation* op) {
      builder.insert(op);
      registerOpInserted(op);
   }
   void insertAndRewrite(mlir::Operation* op);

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
