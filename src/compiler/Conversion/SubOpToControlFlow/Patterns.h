// The typed pattern base classes, the registration entry points of the pattern files in
// Patterns/, and the lowering helpers that are shared between them.
#pragma once
#include "EntryStorageHelper.h"
#include "SubOpRewriter.h"

namespace lingodb::compiler::subop_to_cf {
template <class OpT>
class SubOpConversionPattern : public AbstractSubOpConversionPattern {
   public:
   using OpAdaptor = typename OpT::Adaptor;
   SubOpConversionPattern(TypeConverter& typeConverter, MLIRContext* context,
                          PatternBenefit benefit = 1)
      : AbstractSubOpConversionPattern(&typeConverter, OperationName(OpT::getOperationName(), context), benefit,
                                       context) {}
   LogicalResult matchAndRewrite(mlir::Operation* op, SubOpRewriter& rewriter) override {
      llvm::SmallVector<mlir::Value> newOperands;
      for (auto operand : op->getOperands()) {
         newOperands.push_back(rewriter.getMapped(operand));
      }
      OpAdaptor adaptor(newOperands);
      return matchAndRewrite(mlir::cast<OpT>(op), adaptor, rewriter);
   }
   virtual LogicalResult matchAndRewrite(OpT op, OpAdaptor adaptor, SubOpRewriter& rewriter) const = 0;
   virtual ~SubOpConversionPattern() {};
};

template <class OpT, size_t B = 1>
class SubOpTupleStreamConsumerConversionPattern : public AbstractSubOpConversionPattern {
   public:
   using OpAdaptor = typename OpT::Adaptor;
   SubOpTupleStreamConsumerConversionPattern(TypeConverter& typeConverter, MLIRContext* context,
                                             PatternBenefit benefit = B)
      : AbstractSubOpConversionPattern(&typeConverter, OperationName(OpT::getOperationName(), context), benefit,
                                       context) {}
   LogicalResult matchAndRewrite(mlir::Operation* op, SubOpRewriter& rewriter) override {
      auto castedOp = mlir::cast<OpT>(op);

      // First check if the pattern matches before doing expensive work
      if (failed(match(castedOp))) {
         return failure();
      }

      auto stream = castedOp.getStream();
      return rewriter.implementStreamConsumer(stream, [&](SubOpRewriter& rewriter, ColumnMapping& mapping) {
         llvm::SmallVector<mlir::Value> newOperands;
         for (auto operand : op->getOperands()) {
            newOperands.push_back(rewriter.getMapped(operand));
         }
         OpAdaptor adaptor(newOperands);
         rewrite(castedOp, adaptor, rewriter, mapping);
         return success();
      });
   }
   virtual LogicalResult match(OpT op) const = 0;
   virtual void rewrite(OpT op, OpAdaptor adaptor, SubOpRewriter& rewriter, ColumnMapping& mapping) const = 0;
   virtual ~SubOpTupleStreamConsumerConversionPattern() {};
};

// Registers patterns into one PatternList.
class PatternRegistrar {
   PatternList& patterns;
   mlir::TypeConverter& typeConverter;
   mlir::MLIRContext* ctxt;

   public:
   PatternRegistrar(PatternList& patterns, mlir::TypeConverter& typeConverter, mlir::MLIRContext* ctxt)
      : patterns(patterns), typeConverter(typeConverter), ctxt(ctxt) {}
   template <class PatternT>
   void add() { patterns.insertPattern<PatternT>(typeConverter, ctxt); }
};

// One registration function per file in Patterns/.
//
// REGISTRATION ORDER MATTERS: SubOpRewriter::rewrite takes the FIRST registered pattern whose match
// succeeds. The patterns of one op are mutually exclusive by the state or reference type they lower,
// except for the catch-alls DefaultGatherOpLowering and ScatterOpLowering (TupleStream) and
// ReduceOpLowering (Reduce), which must be registered after every other pattern of their op.
// getCPUPatternList (SubOpToControlFlow.cpp) calls these in an order that guarantees this.
void populateResultTablePatterns(PatternRegistrar& patterns);
void populateSimpleStatePatterns(PatternRegistrar& patterns);
void populateThreadLocalPatterns(PatternRegistrar& patterns);
void populateTablePatterns(PatternRegistrar& patterns);
void populateBufferPatterns(PatternRegistrar& patterns);
void populateHashMapPatterns(PatternRegistrar& patterns);
void populateHashMultiMapPatterns(PatternRegistrar& patterns);
void populateExternalHashIndexPatterns(PatternRegistrar& patterns);
void populateSortedViewPatterns(PatternRegistrar& patterns);
void populateViewsPatterns(PatternRegistrar& patterns);
void populateContinuousViewPatterns(PatternRegistrar& patterns);
void populateHeapPatterns(PatternRegistrar& patterns);
void populatePreAggregationPatterns(PatternRegistrar& patterns);
void populateReducePatterns(PatternRegistrar& patterns);
void populateTupleStreamPatterns(PatternRegistrar& patterns);

// Shared helpers (defined in the pattern file named next to them).
void implementBufferIteration(bool parallel, mlir::Value bufferIterator, mlir::Type entryType, mlir::Location loc, SubOpRewriter& rewriter, mlir::TypeConverter& typeConverter, mlir::Operation* op, std::function<void(SubOpRewriter& rewriter, mlir::Value)> fn); // Patterns/Buffer.cpp
void implementAtomicReduce(subop::ReduceOp reduceOp, SubOpRewriter& rewriter, mlir::Value valueRef, ColumnMapping& mapping); // Patterns/Reduce.cpp

// Fills the (still empty) body of a row comparator `fn`: (i8* left, i8* right) -> i1. It loads the
// `sortBy` members of both rows and inlines `compare`, the region of a sort or heap op that takes
// the left and then the right sort-by values and returns whether left orders before right.
inline void buildRowCompareBody(SubOpRewriter& rewriter, mlir::Location loc, mlir::func::FuncOp fn, EntryStorageHelper& storageHelper, mlir::ArrayAttr sortBy, mlir::Block* compare) {
   auto* body = new mlir::Block;
   mlir::Value left = body->addArgument(rewriter.getI8PtrType(), loc);
   mlir::Value right = body->addArgument(rewriter.getI8PtrType(), loc);
   fn.getBody().push_back(body);
   rewriter.atStartOf(body, [&](SubOpRewriter& rewriter) {
      auto leftVals = storageHelper.getValueMap(left, rewriter, loc, sortBy);
      auto rightVals = storageHelper.getValueMap(right, rewriter, loc, sortBy);
      llvm::SmallVector<mlir::Value> args;
      args.insert(args.end(), leftVals.begin(), leftVals.end());
      args.insert(args.end(), rightVals.begin(), rightVals.end());
      rewriter.inlineBlock<tuples::ReturnOpAdaptor>(compare, args, [&](tuples::ReturnOpAdaptor adaptor) {
         rewriter.create<mlir::func::ReturnOp>(loc, adaptor.getResults());
      });
   });
}
} // namespace lingodb::compiler::subop_to_cf
