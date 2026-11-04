// Shared basics of the SubOp -> control-flow lowering: includes, namespace aliases,
// small IR helpers and the column -> value mapping of an in-flight tuple stream.
#pragma once

#include "lingodb/compiler/Conversion/UtilToLLVM/Passes.h"
#include "lingodb/compiler/Dialect/Arrow/IR/ArrowDialect.h"
#include "lingodb/compiler/Dialect/Arrow/IR/ArrowOps.h"
#include "lingodb/compiler/Dialect/DB/IR/DBDialect.h"
#include "lingodb/compiler/Dialect/DB/IR/DBOps.h"
#include "lingodb/compiler/Dialect/SubOperator/SubOperatorDialect.h"
#include "lingodb/compiler/Dialect/SubOperator/SubOperatorOps.h"
#include "lingodb/compiler/Dialect/SubOperator/Transforms/Passes.h"
#include "lingodb/compiler/Dialect/TupleStream/TupleStreamOps.h"
#include "lingodb/compiler/Dialect/util/FunctionHelper.h"
#include "lingodb/compiler/Dialect/util/UtilDialect.h"
#include "lingodb/compiler/Dialect/util/UtilOps.h"
#include "lingodb/compiler/runtime/ArrowColumn.h"
#include "lingodb/compiler/runtime/ArrowTable.h"
#include "lingodb/compiler/runtime/Buffer.h"
#include "lingodb/compiler/runtime/DataSourceIteration.h"
#include "lingodb/compiler/runtime/DumpRuntime.h"
#include "lingodb/compiler/runtime/EntryLock.h"
#include "lingodb/compiler/runtime/ExecutionContext.h"
#include "lingodb/compiler/runtime/GPU/DeviceRTWrapper.h"
#include "lingodb/compiler/runtime/GrowingBuffer.h"
#include "lingodb/compiler/runtime/HashMultiMap.h"
#include "lingodb/compiler/runtime/Hashtable.h"
#include "lingodb/compiler/runtime/Heap.h"
#include "lingodb/compiler/runtime/LazyJoinHashtable.h"
#include "lingodb/compiler/runtime/LingoDBHashIndex.h"
#include "lingodb/compiler/runtime/OpenAddressingMultiMap.h"
#include "lingodb/compiler/runtime/PreAggregationHashtable.h"
#include "lingodb/compiler/runtime/RelationHelper.h"
#include "lingodb/compiler/runtime/SegmentTreeView.h"
#include "lingodb/compiler/runtime/SimpleState.h"
#include "lingodb/compiler/runtime/ThreadLocal.h"
#include "lingodb/compiler/runtime/Tracing.h"
#include "lingodb/runtime/GPU/CUDA/GpuHeap.cuh"
#include "lingodb/runtime/GPU/CUDA/GrowingBuffer.cuh"
#include "lingodb/runtime/GPU/CUDA/PreAggregationHashTable.cuh"
#include "lingodb/runtime/GPU/CUDA/ResultTable.cuh"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/Passes.h"

#include <stack>
using namespace mlir;

#ifdef NDEBUG
#define ASSERT_WITH_OP(cond, op, msg)
#else
#define ASSERT_WITH_OP(cond, op, msg) \
   if (!(cond)) {                     \
      op->emitOpError(msg);           \
   }                                  \
   assert(cond)
#endif

namespace lingodb::compiler::subop_to_cf {
using namespace lingodb::compiler::dialect;
namespace rt = lingodb::compiler::runtime;
using Member = subop::Member;

inline llvm::SmallVector<mlir::Value> inlineBlock(mlir::Block* b, mlir::OpBuilder& rewriter, mlir::ValueRange arguments) {
   auto* terminator = b->getTerminator();
   auto returnOp = mlir::cast<tuples::ReturnOp>(terminator);
   mlir::IRMapping mapper;
   assert(b->getNumArguments() == arguments.size());
   for (auto i = 0ull; i < b->getNumArguments(); i++) {
      mapper.map(b->getArgument(i), arguments[i]);
   }
   for (auto& x : b->getOperations()) {
      if (&x != terminator) {
         rewriter.clone(x, mapper);
      }
   }
   llvm::SmallVector<mlir::Value> res;
   for (auto val : returnOp.getResults()) {
      res.push_back(mapper.lookup(val));
   }
   return res;
}
inline llvm::SmallVector<Type> unpackTypes(subop::StateMembersAttr membersAttr) {
   auto& memberManager = membersAttr.getContext()->getLoadedDialect<subop::SubOperatorDialect>()->getMemberManager();
   llvm::SmallVector<Type> res;
   for (auto x : membersAttr.getMembers()) {
      res.push_back(memberManager.getType(x));
   }
   return res;
};
class ColumnMapping {
   llvm::SmallDenseMap<const tuples::Column*, mlir::Value> mapping;

   public:
   ColumnMapping() : mapping() {}

   // Move constructor
   ColumnMapping(ColumnMapping&& other) noexcept
      : mapping(std::move(other.mapping)) {}

   // Move assignment operator
   ColumnMapping& operator=(ColumnMapping&& other) noexcept {
      if (this != &other) {
         mapping = std::move(other.mapping);
      }
      return *this;
   }

   // Copy constructor and assignment can be defaulted or deleted as needed
   ColumnMapping(const ColumnMapping&) = default;
   ColumnMapping& operator=(const ColumnMapping&) = default;

   ColumnMapping(subop::InFlightOp inFlightOp) {
      assert(!!inFlightOp);
      assert(inFlightOp.getColumns().size() == inFlightOp.getValues().size());
      for (auto i = 0ul; i < inFlightOp.getColumns().size(); i++) {
         const auto* col = &mlir::cast<tuples::ColumnDefAttr>(inFlightOp.getColumns()[i]).getColumn();
         auto val = inFlightOp.getValues()[i];
         mapping.insert(std::make_pair(col, val));
      }
   }
   void merge(subop::InFlightOp inFlightOp) {
      assert(inFlightOp.getColumns().size() == inFlightOp.getValues().size());
      for (auto i = 0ul; i < inFlightOp.getColumns().size(); i++) {
         const auto* col = &mlir::cast<tuples::ColumnDefAttr>(inFlightOp.getColumns()[i]).getColumn();
         auto val = inFlightOp.getValues()[i];
         mapping.insert(std::make_pair(col, val));
      }
   }
   mlir::Value resolve(mlir::Operation* op, tuples::ColumnRefAttr ref) {
      if (!mapping.contains(&ref.getColumn())) {
         std::string wrongReference;
         llvm::raw_string_ostream wrongReferenceStream(wrongReference);
         ((mlir::Attribute) ref).print(wrongReferenceStream);

         op->emitOpError("Could not resolve column reference," + wrongReference);
         assert(false);
      }
      mlir::Value r = mapping.at(&ref.getColumn());
      assert(r);
      return r;
   }
   llvm::SmallVector<mlir::Value> resolve(mlir::Operation* op, mlir::ArrayAttr arr) {
      llvm::SmallVector<mlir::Value> res;
      for (auto attr : arr) {
         res.push_back(resolve(op, mlir::cast<tuples::ColumnRefAttr>(attr)));
      }
      return res;
   }
   mlir::Value createInFlight(mlir::OpBuilder& builder) {
      llvm::SmallVector<mlir::Value> values;
      llvm::SmallVector<mlir::Attribute> columns;

      for (auto m : mapping) {
         columns.push_back(builder.getContext()->getLoadedDialect<tuples::TupleStreamDialect>()->getColumnManager().createDef(m.first));
         values.push_back(m.second);
      }
      return builder.create<subop::InFlightOp>(builder.getUnknownLoc(), values, builder.getArrayAttr(columns));
   }
   void define(tuples::ColumnDefAttr columnDefAttr, mlir::Value v) {
      mapping.insert(std::make_pair(&columnDefAttr.getColumn(), v));
   }
   void define(tuples::ColumnRefAttr columnDefAttr, mlir::Value v) {
      mapping[&columnDefAttr.getColumn()] = v;
   }
   void define(mlir::ArrayAttr columns, mlir::ValueRange values) {
      for (auto i = 0ul; i < columns.size(); i++) {
         define(mlir::cast<tuples::ColumnDefAttr>(columns[i]), values[i]);
      }
   }
   const auto& getMapping() {
      return mapping;
   }
};

inline TupleType convertTuple(TupleType tupleType, TypeConverter& typeConverter) {
   llvm::SmallVector<Type> types;
   for (auto t : tupleType.getTypes()) {
      Type converted = typeConverter.convertType(t);
      converted = converted ? converted : t;
      types.push_back(converted);
   }
   return TupleType::get(tupleType.getContext(), TypeRange(types));
}
inline mlir::Value hashKeys(llvm::SmallVector<mlir::Value> keys, OpBuilder& rewriter, Location loc) {
   return rewriter.create<db::Hash>(loc, keys);
}

} // namespace lingodb::compiler::subop_to_cf
