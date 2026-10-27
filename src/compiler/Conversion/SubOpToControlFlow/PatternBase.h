// The type-erased base of every SubOp lowering pattern and the pattern set a SubOpRewriter
// dispatches over. The typed templates patterns derive from are in Patterns.h.
#pragma once
#include "Common.h"

namespace lingodb::compiler::subop_to_cf {
class SubOpRewriter;
class AbstractSubOpConversionPattern {
   protected:
   mlir::TypeConverter* typeConverter;
   mlir::OperationName operationName;
   PatternBenefit benefit;
   mlir::MLIRContext* context;

   public:
   AbstractSubOpConversionPattern(TypeConverter* typeConverter, const mlir::OperationName& operationName, const PatternBenefit& benefit, MLIRContext* context) : typeConverter(typeConverter), operationName(operationName), benefit(benefit), context(context) {}
   virtual LogicalResult matchAndRewrite(mlir::Operation*, SubOpRewriter& rewriter) = 0;
   mlir::MLIRContext* getContext() const {
      return context;
   }
   const mlir::OperationName& getOperationName() const {
      return operationName;
   }
   const PatternBenefit& getBenefit() const {
      return benefit;
   }
   virtual ~AbstractSubOpConversionPattern() {};
};
struct PatternList {
   llvm::DenseMap<OperationName, llvm::SmallVector<std::unique_ptr<AbstractSubOpConversionPattern>>> patterns;
   template <class PatternT, typename... Args>
   void insertPattern(Args&&... args) {
      auto uniquePtr = std::make_unique<PatternT>(std::forward<Args>(args)...);
      patterns[uniquePtr->getOperationName()].push_back(std::move(uniquePtr));
   }
};
} // namespace lingodb::compiler::subop_to_cf
