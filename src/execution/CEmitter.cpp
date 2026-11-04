//emits C code for a MLIR module containing operations of the func, arith, scf, and util dialects

// Derived from https://github.com/llvm/llvm-project/blob/56470b72f1fc1727d5ee87e2fed96e7dad286230/mlir/lib/Target/Cpp/TranslateToCpp.cpp
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#include "lingodb/compiler/Dialect/util/FunctionHelper.h"
#include "lingodb/compiler/Dialect/util/UtilOps.h"
#include "lingodb/execution/CBackend.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/IndentedOstream.h"

#include "llvm/ADT/ScopedHashTable.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/FormatVariadic.h"

#include <iomanip>
#include <mlir/Dialect/LLVMIR/LLVMTypes.h.inc>
#include <regex>
#include <unordered_set>
#include <utility>

using namespace mlir;
using llvm::formatv;
namespace {

using namespace lingodb::compiler::dialect;
/// Convenience functions to produce interleaved output with functions returning
/// a LogicalResult. This is different than those in STLExtras as functions used
/// on each element doesn't return a string.
template <typename ForwardIterator, typename UnaryFunctor,
          typename NullaryFunctor>
inline LogicalResult
interleaveWithError(ForwardIterator begin, ForwardIterator end,
                    UnaryFunctor eachFn, NullaryFunctor betweenFn) {
   if (begin == end)
      return success();
   if (failed(eachFn(*begin)))
      return failure();
   ++begin;
   for (; begin != end; ++begin) {
      betweenFn();
      if (failed(eachFn(*begin)))
         return failure();
   }
   return success();
}

template <typename Container, typename UnaryFunctor, typename NullaryFunctor>
inline LogicalResult interleaveWithError(const Container& c,
                                         UnaryFunctor eachFn,
                                         NullaryFunctor betweenFn) {
   return interleaveWithError(c.begin(), c.end(), eachFn, betweenFn);
}

template <typename Container, typename UnaryFunctor>
inline LogicalResult interleaveCommaWithError(const Container& c,
                                              raw_ostream& os,
                                              UnaryFunctor eachFn) {
   return interleaveWithError(c.begin(), c.end(), eachFn, [&]() { os << ", "; });
}
template <typename Container, typename UnaryFunctor>
inline LogicalResult interleaveSemicolonWithError(const Container& c,
                                                  raw_ostream& os,
                                                  UnaryFunctor eachFn) {
   return interleaveWithError(c.begin(), c.end(), eachFn, [&]() { os << "; "; });
}
} // end anonymous namespace

namespace {
/// Emitter that uses dialect specific emitters to emit C++ code.
struct CppEmitter {
   std::unordered_map<std::string, void*> symbolMap;
   void* resolveFunction(std::string name) {
      return symbolMap.at(name);
   }
   explicit CppEmitter(raw_ostream& os, bool declareVariablesAtTop, bool leaveFunctionsUnresolved);

   /// Emits attribute or returns failure.
   LogicalResult emitAttribute(Location loc, Attribute attr);

   /// Emits operation 'op' with/without training semicolon or returns failure.
   LogicalResult emitOperation(Operation& op, bool trailingSemicolon);
   LogicalResult typeToString(Location loc, Type type, std::string& string);

   /// Emits type 'type' or returns failure.
   LogicalResult emitType(Location loc, Type type, llvm::raw_ostream& os);
   LogicalResult emitType(Location loc, Type type) {
      return emitType(loc, type, os);
   }

   /// Emits array of types as a std::tuple of the emitted types.
   /// - emits void for an empty array;
   /// - emits the type of the only element for arrays of size one;
   /// - emits a std::tuple otherwise;
   LogicalResult emitTypes(Location loc, ArrayRef<Type> types,
                           llvm::raw_ostream& os);
   LogicalResult emitTypes(Location loc, ArrayRef<Type> types) {
      return emitTypes(loc, types, os);
   }

   /// Emits array of types as a std::tuple of the emitted types independently of
   /// the array size.
   LogicalResult emitTupleType(Location loc, ArrayRef<Type> types,
                               llvm::raw_ostream& os);
   LogicalResult emitTupleType(Location loc, ArrayRef<Type> types) {
      return emitTupleType(loc, types, os);
   }

   /// Emits an assignment for a variable which has been declared previously.
   LogicalResult emitVariableAssignment(OpResult result);

   /// Emits a variable declaration for a result of an operation.
   LogicalResult emitVariableDeclaration(OpResult result,
                                         bool trailingSemicolon);

   /// Emits the variable declaration and assignment prefix for 'op'.
   /// - emits separate variable followed by std::tie for multi-valued operation;
   /// - emits single type followed by variable for single result;
   /// - emits nothing if no value produced by op;
   /// Emits final '=' operator where a type is produced. Returns failure if
   /// any result type could not be converted.
   LogicalResult emitAssignPrefix(Operation& op);

   /// Emits a label for the block.
   LogicalResult emitLabel(Block& block);

   /// Emits the operands and atttributes of the operation. All operands are
   /// emitted first and then all attributes in alphabetical order.
   LogicalResult emitOperandsAndAttributes(Operation& op,
                                           ArrayRef<StringRef> exclude = {});

   /// Emits the operands of the operation. All operands are emitted in order.
   LogicalResult emitOperands(Operation& op);

   /// Return the existing or a new name for a Value.
   StringRef getOrCreateName(Value val);
   std::string getVariableName();

   /// Return the existing or a new label of a Block.
   StringRef getOrCreateName(Block& block);

   /// Whether to map an mlir integer to a unsigned integer in C++.
   bool shouldMapToUnsigned(IntegerType::SignednessSemantics val);

   /// RAII helper function to manage entering/exiting C++ scopes.
   struct Scope {
      Scope(CppEmitter& emitter)
         : valueMapperScope(emitter.valueMapper),
           blockMapperScope(emitter.blockMapper), emitter(emitter) {
         emitter.valueInScopeCount.push(emitter.valueInScopeCount.top());
         emitter.labelInScopeCount.push(emitter.labelInScopeCount.top());
      }
      ~Scope() {
         emitter.valueInScopeCount.pop();
         emitter.labelInScopeCount.pop();
      }

      private:
      llvm::ScopedHashTableScope<Value, std::string> valueMapperScope;
      llvm::ScopedHashTableScope<Block*, std::string> blockMapperScope;
      CppEmitter& emitter;
   };

   /// Returns wether the Value is assigned to a C++ variable in the scope.
   bool hasValueInScope(Value val);

   // Returns whether a label is assigned to the block.
   bool hasBlockLabel(Block& block);

   /// Returns the output stream.
   raw_indented_ostream& ostream() { return os; };

   /// Returns if all variables for op results and basic block arguments need to
   /// be declared at the beginning of a function.
   bool shouldDeclareVariablesAtTop() { return declareVariablesAtTop; };
   bool shouldLeaveFunctionsUnresolved() { return leaveFunctionsUnresolved; }
   std::string& getStructDefs() { return structDefs; }

   private:
   using ValueMapper = llvm::ScopedHashTable<Value, std::string>;
   using BlockMapper = llvm::ScopedHashTable<Block*, std::string>;

   /// Output stream to emit to.
   raw_indented_ostream os;

   /// Boolean to enforce that all variables for op results and block
   /// arguments are declared at the beginning of the function. This also
   /// includes results from ops located in nested regions.
   bool declareVariablesAtTop;
   bool leaveFunctionsUnresolved;

   /// Map from value to name of C++ variable that contain the name.
   ValueMapper valueMapper;

   /// Map from block to name of C++ label.
   BlockMapper blockMapper;

   /// The number of values in the current scope. This is used to declare the
   /// names of values in a scope.
   std::stack<int64_t> valueInScopeCount;
   std::stack<int64_t> labelInScopeCount;
   std::string structDefs;
   std::unordered_set<std::string> cachedStructs;
};

LogicalResult printConstantOp(CppEmitter& emitter, Operation* operation,
                              Attribute value) {
   OpResult result = operation->getResult(0);

   // Only emit an assignment as the variable was already declared when printing
   // the FuncOp.
   if (emitter.shouldDeclareVariablesAtTop()) {
      if (failed(emitter.emitVariableAssignment(result)))
         return failure();
      return emitter.emitAttribute(operation->getLoc(), value);
   }
   // Emit a variable declaration.
   if (failed(emitter.emitAssignPrefix(*operation)))
      return failure();
   return emitter.emitAttribute(operation->getLoc(), value);
}

LogicalResult printOperation(CppEmitter& emitter, util::GenericMemrefCastOp op) {
   raw_ostream& os = emitter.ostream();
   if (failed(emitter.emitAssignPrefix(*op.getOperation())))
      return failure();
   os << "(";
   if (failed(emitter.emitType(op.getLoc(), op.getType()))) {
      return failure();
   }
   os << ") " << emitter.getOrCreateName(op.getVal());
   return success();
}
LogicalResult printStandardOperation(CppEmitter& emitter, mlir::Operation* op, const std::function<void(raw_indented_ostream&)>& fn) {
   if (op->getNumResults() != 1) {
      return failure();
   }
   auto& os = emitter.ostream();
   if (failed(emitter.emitAssignPrefix(*op)))
      return failure();
   fn(os);
   return success();
}

enum ArithmeticCOperation {
   ADD,
   SUBTRACT,
   MULTIPLY,
   DIVIDE,
   MODULO,
   MODULO_U,
   FMOD,
   AND,
   OR,
   MAX,
   MAX_U,
   MIN,
   MIN_U,
   NEGATE,
   SHIFT_LEFT,
   SHIFT_RIGHT,
   SHIFT_RIGHT_U,
   XOR,
   TERNARY_OP,
   COMPARE_EQUALS,
   COMPARE_NOT_EQUALS,
   COMPARE_LESS,
   COMPARE_GREATER,
   COMPARE_LESS_EQ,
   COMPARE_GREATER_EQ,
   COMPARE_LESS_U,
   COMPARE_GREATER_U,
   COMPARE_LESS_EQ_U,
   COMPARE_GREATER_EQ_U,
   CEIL_DIV,
   FLOOR_DIV
};

std::unordered_map<ArithmeticCOperation, std::string> opToFormatString{
   {ArithmeticCOperation::ADD, "@0 + @1"},
   {ArithmeticCOperation::SUBTRACT, "@0 - @1"},
   {ArithmeticCOperation::MULTIPLY, "@0 * @1"},
   {ArithmeticCOperation::DIVIDE, "@0 / @1"},
   {ArithmeticCOperation::MODULO, "@0 % @1"},
   {ArithmeticCOperation::MODULO_U, "static_cast<std::make_unsigned<decltype(@0)>::type>(@0) % static_cast<std::make_unsigned<decltype(@1)>::type>(@1)"},
   {ArithmeticCOperation::FMOD, "fmod(@0, @1)"},
   {ArithmeticCOperation::AND, "@0 & @1"},
   {ArithmeticCOperation::OR, "@0 | @1"},
   {ArithmeticCOperation::MAX_U, "@0 > @1 ? @0 : @1"},
   {ArithmeticCOperation::MAX, "@0 > @1 ? @0 : @1"},
   {ArithmeticCOperation::MIN_U, "@0 < @1 ? @0 : @1"},
   {ArithmeticCOperation::MIN, "@0 < @1 ? @0 : @1"},
   {ArithmeticCOperation::MAX_U, "static_cast<std::make_unsigned<decltype(@0)>::type>(@0) > static_cast<std::make_unsigned<decltype(@1)>::type>(@1) ? @0 : @1"},
   {ArithmeticCOperation::MIN_U, "static_cast<std::make_unsigned<decltype(@0)>::type>(@0) < static_cast<std::make_unsigned<decltype(@1)>::type>(@1) ? @0 : @1"},
   {ArithmeticCOperation::NEGATE, "-@0"},
   {ArithmeticCOperation::SHIFT_LEFT, "@0 << @1"},
   {ArithmeticCOperation::SHIFT_RIGHT, "@0 >> @1"},
   {ArithmeticCOperation::SHIFT_RIGHT_U, "static_cast<std::make_unsigned<decltype(@0)>::type>(@0) >> @1"},
   {ArithmeticCOperation::XOR, "@0 ^ @1"},
   {ArithmeticCOperation::TERNARY_OP, "@0 ? @1 : @2"},
   {ArithmeticCOperation::COMPARE_EQUALS, "@0 == @1"},
   {ArithmeticCOperation::COMPARE_NOT_EQUALS, "@0 != @1"},
   {ArithmeticCOperation::COMPARE_LESS, "@0 < @1"},
   {ArithmeticCOperation::COMPARE_LESS_EQ, "@0 <= @1"},
   {ArithmeticCOperation::COMPARE_GREATER, "@0 > @1"},
   {ArithmeticCOperation::COMPARE_GREATER_EQ, "@0 >= @1"},
   {ArithmeticCOperation::COMPARE_LESS_U, "static_cast<std::make_unsigned<decltype(@0)>::type>(@0) < static_cast<std::make_unsigned<decltype(@1)>::type>(@1)"},
   {ArithmeticCOperation::COMPARE_LESS_EQ_U, "static_cast<std::make_unsigned<decltype(@0)>::type>(@0) <= static_cast<std::make_unsigned<decltype(@1)>::type>(@1)"},
   {ArithmeticCOperation::COMPARE_GREATER_U, "static_cast<std::make_unsigned<decltype(@0)>::type>(@0) > static_cast<std::make_unsigned<decltype(@1)>::type>(@1)"},
   {ArithmeticCOperation::COMPARE_GREATER_EQ_U, "static_cast<std::make_unsigned<decltype(@0)>::type>(@0) >= static_cast<std::make_unsigned<decltype(@1)>::type>(@1)"},
   {ArithmeticCOperation::CEIL_DIV, "@0 / @1 + ((@0 % @1)>0)"},
   {ArithmeticCOperation::FLOOR_DIV, "@0 / @1 - ((@0 % @1 < 0)"},
};
LogicalResult printArithmeticOperation(CppEmitter& emitter, mlir::Operation* arithmeticOp, ArithmeticCOperation type) {
   raw_ostream& os = emitter.ostream();
   Operation& op = *arithmeticOp;

   if (failed(emitter.emitAssignPrefix(op)))
      return failure();

   std::string formatString = opToFormatString.at(type);
   size_t numOperands = arithmeticOp->getNumOperands();

   for (size_t i = 0; i < numOperands; ++i) {
      std::regex toReplace("@" + std::to_string(i));
      std::string operand{emitter.getOrCreateName(op.getOperand(i))};
      formatString = std::regex_replace(formatString, toReplace, operand);
   }
   os << formatString;

   return success();
}
LogicalResult printSimpleCast(CppEmitter& emitter, mlir::Operation* op) {
   if (op->getNumResults() != 1 || op->getNumOperands() != 1) {
      return failure();
   }
   raw_ostream& os = emitter.ostream();
   if (failed(emitter.emitAssignPrefix(*op)))
      return failure();
   os << "(";
   if (failed(emitter.emitType(op->getLoc(), op->getResult(0).getType()))) {
      return failure();
   }
   os << ")" << emitter.getOrCreateName(op->getOperand(0));
   return success();
}
LogicalResult printOperation(CppEmitter& emitter, util::AllocaOp op) {
   std::string baseType;
   if (failed(emitter.typeToString(op->getLoc(), op.getType().getElementType(), baseType))) {
      return failure();
   }
   if (op.getSize()) {
      return printStandardOperation(emitter, op, [&](auto& os) { os << "(" << baseType << "*) alloca(sizeof(" << baseType << ")*" << emitter.getOrCreateName(op.getSize()) << ")"; });
   } else {
      return printStandardOperation(emitter, op, [&](auto& os) { os << "(" << baseType << "*) alloca(sizeof(" << baseType << "))"; });
   }
}
LogicalResult printOperation(CppEmitter& emitter, util::AllocOp op) {
   std::string baseType;
   if (failed(emitter.typeToString(op->getLoc(), op.getType().getElementType(), baseType))) {
      return failure();
   }
   if (op.getSize()) {
      return printStandardOperation(emitter, op, [&](auto& os) { os << "(" << baseType << "*) malloc(sizeof(" << baseType << ")*" << emitter.getOrCreateName(op.getSize()) << ")"; });
   } else {
      return printStandardOperation(emitter, op, [&](auto& os) { os << "(" << baseType << "*) malloc(sizeof(" << baseType << "))"; });
   }
}
LogicalResult printOperation(CppEmitter& emitter, util::DeAllocOp op) {
   emitter.ostream() << "free(" << emitter.getOrCreateName(op.getRef()) << ")";
   return mlir::success();
}
LogicalResult printOperation(CppEmitter& emitter, util::CreateConstVarLen op) {
   return printStandardOperation(emitter, op, [&](auto& os) { os.getOStream() << "runtime::VarLen32{reinterpret_cast<const uint8_t*>(R\"RAW(" << (op.getStr().str()) << ")RAW\"), " << op.getStr().size() << ", runtime::StorageClass::GLOBAL}"; });
}
LogicalResult printOperation(CppEmitter& emitter, util::PackOp op) {
   return printStandardOperation(emitter, op, [&](auto& os) {
      os << "{";
      for (size_t i = 0; i < op.getOperands().size(); i++) {
         os << emitter.getOrCreateName(op->getOperand(i)) << (i == op.getOperands().size() - 1 ? "}" : ", ");
      }
   });
}
LogicalResult printOperation(CppEmitter& emitter, util::UnPackOp op) {
   auto& os = emitter.ostream();
   if (emitter.emitAssignPrefix(*op).failed()) {
      return failure();
   }
   os << "{";
   for (size_t i = 0; i < op.getVals().size(); i++) {
      os << emitter.getOrCreateName(op.getTuple()) << ".t" << i << (i == op.getVals().size() - 1 ? "}" : ", ");
   }
   os << ";\n";
   return success();
}
LogicalResult printOperation(CppEmitter& emitter, util::TupleElementPtrOp op) {
   return printStandardOperation(emitter, op, [&](auto& os) { os << "&" << emitter.getOrCreateName(op.getRef()) << "->t" << op.getIdx(); });
}
LogicalResult printOperation(CppEmitter& emitter, util::GetTupleOp op) {
   return printStandardOperation(emitter, op, [&](auto& os) { os << emitter.getOrCreateName(op.getTuple()) << ".t" << op.getOffset(); });
}
LogicalResult printOperation(CppEmitter& emitter, util::CreateVarLen op) {
   return printStandardOperation(emitter, op, [&](auto& os) { os << "runtime::VarLen32{reinterpret_cast<uint8_t*>(" << emitter.getOrCreateName(op.getRef()) << "), (uint32_t) " << emitter.getOrCreateName(op.getLen()) << ", runtime::StorageClass::TRANSIENT}"; });
}
LogicalResult printOperation(CppEmitter& emitter, util::ToMemrefOp op) {
   return printStandardOperation(emitter, op, [&](auto& os) { os << emitter.getOrCreateName(op.getRef()); });
}
LogicalResult printOperation(CppEmitter& emitter, memref::AtomicRMWOp op) {
   assert(op.getKind() == mlir::arith::AtomicRMWKind::addf || op.getKind() == mlir::arith::AtomicRMWKind::addi || op.getKind() == mlir::arith::AtomicRMWKind::ori);
   return printStandardOperation(emitter, op, [&](auto& os) {
      os << "std::atomic_ref<";
      auto s = emitter.emitType(op.getLoc(), op.getValue().getType()).succeeded();
      assert(s);
      if (op.getKind() == mlir::arith::AtomicRMWKind::addf || op.getKind() == mlir::arith::AtomicRMWKind::addi) {
         os << ">(*" << emitter.getOrCreateName(op.getMemref()) << ").fetch_add(" << emitter.getOrCreateName(op.getValue()) << ")";
      } else {
         os << ">(*" << emitter.getOrCreateName(op.getMemref()) << ").fetch_or(" << emitter.getOrCreateName(op.getValue()) << ")";
      }
   });
}
LogicalResult printOperation(CppEmitter& emitter, util::VarLenCmp op) {
   if (failed(emitter.emitVariableDeclaration(op->getResult(0), false))) {
      return failure();
   }
   raw_ostream& os = emitter.ostream();
   auto left = emitter.getOrCreateName(op.getLeft());
   auto right = emitter.getOrCreateName(op.getRight());
   os << "= *reinterpret_cast<__int128*>(&" << left << ") ==*reinterpret_cast<__int128*>(&" << right << ");\n";

   if (failed(emitter.emitVariableDeclaration(op->getResult(1), false))) {
      return failure();
   }
   os << "= " << left << ".getLen()>12 && " << left << ".getLen()==" << right << ".getLen() &&" << left << ".first4==" << right << ".first4";
   return success();
}
LogicalResult printOperation(CppEmitter& emitter, util::VarLenInvalid op) {
   if (failed(emitter.emitVariableDeclaration(op->getResult(0), false))) {
      return failure();
   }
   raw_ostream& os = emitter.ostream();
   os << "= runtime::VarLen32();\n";
   return success();
}
LogicalResult printOperation(CppEmitter& emitter, util::VarLenIsInvalid op) {
   if (failed(emitter.emitVariableDeclaration(op->getResult(0), false))) {
      return failure();
   }
   raw_ostream& os = emitter.ostream();
   auto input = emitter.getOrCreateName(op.getVarlen());
   os << "= " << input << ".isInvalid();\n";
   return success();
}
LogicalResult printOperation(CppEmitter& emitter, util::VarLenCmpSimple op) {
   if (failed(emitter.emitVariableDeclaration(op->getResult(0), false))) {
      return failure();
   }
   raw_ostream& os = emitter.ostream();
   auto left = emitter.getOrCreateName(op.getLeft());
   auto right = emitter.getOrCreateName(op.getRight());
   os << "= *reinterpret_cast<__int128*>(&" << left << ") ==*reinterpret_cast<__int128*>(&" << right << ");\n";
   return success();
}
LogicalResult printOperation(CppEmitter& emitter, util::VarLenTryCheapHash op) {
   if (failed(emitter.emitVariableDeclaration(op->getResult(0), false))) {
      return failure();
   }
   raw_ostream& os = emitter.ostream();
   auto input = emitter.getOrCreateName(op.getVarlen());
   os << "= " << input << ".getLen()<13;\n";
   if (failed(emitter.emitVariableDeclaration(op->getResult(1), false))) {
      return failure();
   }
   os << "= hash_combine(hash_64(reinterpret_cast<size_t*>(&" << input << ")[0]), hash_64(reinterpret_cast<size_t*>(&" << input << ")[1]))";

   return success();
}
LogicalResult printOperation(CppEmitter& emitter, util::VarLenGetLen op) {
   return printStandardOperation(emitter, op, [&](auto& os) { os << emitter.getOrCreateName(op.getVarlen()) << ".getLen()"; });
}
LogicalResult printOperation(CppEmitter& emitter, util::UndefOp op) {
   return printStandardOperation(emitter, op, [&](auto& os) { os << "{}"; });
}
LogicalResult printOperation(CppEmitter& emitter, util::Hash64 op) {
   return printStandardOperation(emitter, op, [&](auto& os) { os << "hash_64(" << emitter.getOrCreateName(op.getVal()) << ")"; });
}
LogicalResult printOperation(CppEmitter& emitter, util::HashCombine op) {
   return printStandardOperation(emitter, op, [&](auto& os) { os << "hash_combine(" << emitter.getOrCreateName(op.getH1()) << "," << emitter.getOrCreateName(op.getH2()) << ")"; });
}
LogicalResult printOperation(CppEmitter& emitter, util::HashVarLen op) {
   return printStandardOperation(emitter, op, [&](auto& os) { os << "hashVarLenData(" << emitter.getOrCreateName(op.getVal()) << ")"; });
}
LogicalResult printOperation(CppEmitter& emitter, util::PtrTagMatches op) {
   return printStandardOperation(emitter, op, [&](auto& os) { os << "runtime::matchesTag(" << emitter.getOrCreateName(op.getRef()) << "," << emitter.getOrCreateName(op.getHash()) << ")"; });
}
LogicalResult printOperation(CppEmitter& emitter, util::UnTagPtr op) {
   return printStandardOperation(emitter, op, [&](auto& os) { os << "runtime::untag(" << emitter.getOrCreateName(op.getRef()) << ")"; });
}
LogicalResult printOperation(CppEmitter& emitter, util::BufferCastOp op) {
   return printStandardOperation(emitter, op, [&](auto& os) { os << emitter.getOrCreateName(op.getVal()); });
}
LogicalResult printOperation(CppEmitter& emitter, util::BufferCreateOp op) {
   std::string type;
   if (failed(emitter.typeToString(op->getLoc(), mlir::cast<util::RefType>(op.getType().getElementType()).getElementType(), type))) {
      return failure();
   }
   return printStandardOperation(emitter, op, [&](auto& os) { os << "runtime::Buffer{" << emitter.getOrCreateName(op.getLen()) << "*sizeof(" << type << "),(uint8_t*)" << emitter.getOrCreateName(op.getPtr()) << "}"; });
}
LogicalResult printOperation(CppEmitter& emitter, util::BufferGetLen op) {
   std::string type;
   if (failed(emitter.typeToString(op->getLoc(), mlir::cast<util::RefType>(op.getBuffer().getType().getElementType()).getElementType(), type))) {
      return failure();
   }
   return printStandardOperation(emitter, op, [&](auto& os) { os << emitter.getOrCreateName(op.getBuffer()) << ".numElements/std::max(1ul,sizeof(" << type << "))"; });
}
LogicalResult printOperation(CppEmitter& emitter, util::BufferGetRef op) {
   std::string type;
   if (failed(emitter.typeToString(op->getLoc(), op.getBuffer().getType().getElementType(), type))) {
      return failure();
   }
   return printStandardOperation(emitter, op, [&](auto& os) { os << "(" << type << ")" << emitter.getOrCreateName(op.getBuffer()) << ".ptr"; });
}
LogicalResult printOperation(CppEmitter& emitter, util::BufferGetElementRef op) {
   std::string type;
   if (failed(emitter.typeToString(op->getLoc(), op.getBuffer().getType().getElementType(), type))) {
      return failure();
   }
   return printStandardOperation(emitter, op, [&](auto& os) { os << "&(((" << type << ")" << emitter.getOrCreateName(op.getBuffer()) << ".ptr)[" << emitter.getOrCreateName(op.getIdx()) << "])"; });
}
LogicalResult printOperation(CppEmitter& emitter, util::InvalidRefOp op) {
   return printStandardOperation(emitter, op, [&](auto& os) { os << "nullptr"; });
}
LogicalResult printOperation(CppEmitter& emitter, util::IsRefValidOp op) {
   return printStandardOperation(emitter, op, [&](auto& os) { os << emitter.getOrCreateName(op.getRef()) << "!=nullptr"; });
}
LogicalResult printOperation(CppEmitter& emitter, util::SizeOfOp op) {
   std::string type;
   if (failed(emitter.typeToString(op->getLoc(), op.getType(), type))) {
      return failure();
   }
   return printStandardOperation(emitter, op, [&](auto& os) { os << "sizeof(" << type << ")"; });
}
LogicalResult printOperation(CppEmitter& emitter, util::ArrayElementPtrOp op) {
   return printStandardOperation(emitter, op, [&](auto& os) { os << "&" << emitter.getOrCreateName(op.getRef()) << "[" << emitter.getOrCreateName(op.getIdx()) << "]"; });
}
LogicalResult printOperation(CppEmitter& emitter, util::LoadOp op) {
   if (op.getIdx()) {
      return printStandardOperation(emitter, op, [&](auto& os) { os << emitter.getOrCreateName(op.getRef()) << "[" << emitter.getOrCreateName(op.getIdx()) << "]"; });
   } else {
      return printStandardOperation(emitter, op, [&](auto& os) { os << "*" << emitter.getOrCreateName(op.getRef()); });
   }
}
LogicalResult printOperation(CppEmitter& emitter, util::StoreOp op) {
   raw_ostream& os = emitter.ostream();
   if (op.getIdx()) {
      os << emitter.getOrCreateName(op.getRef()) << "[" << emitter.getOrCreateName(op.getIdx()) << "] = " << emitter.getOrCreateName(op.getVal());
   } else {
      os << "*" << emitter.getOrCreateName(op.getRef()) << " = " << emitter.getOrCreateName(op.getVal());
   }
   return success();
}

LogicalResult printOperation(CppEmitter& emitter, util::LoadElementOp op) {
   return printStandardOperation(emitter, op, [&](auto& os) { os << emitter.getOrCreateName(op.getRef()) << "->t" << op.getIdx(); });
}
LogicalResult printOperation(CppEmitter& emitter, util::StoreElementOp op) {
   raw_ostream& os = emitter.ostream();
   os << emitter.getOrCreateName(op.getRef()) << "->t" << op.getIdx() << " = " << emitter.getOrCreateName(op.getVal());
   return success();
}
LogicalResult printOperation(CppEmitter& emitter, util::IsBitSetConstOp op) {
   return printStandardOperation(emitter, op, [&](auto& os) {
      os << "(((" << emitter.getOrCreateName(op.getBitset()) << " >> " << op.getBitpos() << ") & 1) != 0)";
   });
}
LogicalResult printOperation(CppEmitter& emitter, util::SetBitConstOp op) {
   auto bitset = emitter.getOrCreateName(op.getBitset());
   auto val = emitter.getOrCreateName(op.getVal());
   return printStandardOperation(emitter, op, [&](auto& os) {
      os << "(" << bitset << " & ~(1ull << " << op.getBitpos() << ")) | ((((uint8_t)" << val << ") & 1) << " << op.getBitpos() << ")";
   });
}
LogicalResult printOperation(CppEmitter& emitter,
                             arith::ConstantOp constantOp) {
   Operation* operation = constantOp.getOperation();
   Attribute value = constantOp.getValue();

   return printConstantOp(emitter, operation, value);
}

LogicalResult printOperation(CppEmitter& emitter,
                             func::ConstantOp constantOp) {
   Operation* operation = constantOp.getOperation();
   Attribute value = constantOp.getValueAttr();

   return printConstantOp(emitter, operation, value);
}

LogicalResult printOperation(CppEmitter& emitter, func::CallOp callOp) {
   if (callOp->getNumResults() <= 1) {
      if (failed(emitter.emitAssignPrefix(*callOp.getOperation())))
         return failure();

      raw_ostream& os = emitter.ostream();
      os << callOp.getCallee() << "(";
      if (failed(emitter.emitOperands(*callOp.getOperation())))
         return failure();
      os << ")";
      return success();
   } else {
      raw_ostream& os = emitter.ostream();
      auto tmpVar = emitter.getVariableName();
      os << "auto " << tmpVar << " = " << callOp.getCallee() << "(";
      if (failed(emitter.emitOperands(*callOp.getOperation())))
         return failure();
      os << ");\n";
      size_t offset = 0;
      for (auto r : callOp->getResults()) {
         if (emitter.emitType(callOp->getLoc(), r.getType()).failed()) {
            return failure();
         }
         os << " " << emitter.getOrCreateName(r) << " = " << tmpVar << ".t" << offset++ << ";\n";
      }
      return success();
   }
}

LogicalResult printOperation(CppEmitter& emitter, scf::ForOp forOp) {
   raw_indented_ostream& os = emitter.ostream();

   OperandRange operands = forOp.getInitArgs();
   Block::BlockArgListType iterArgs = forOp.getRegionIterArgs();
   Operation::result_range results = forOp.getResults();

   if (!emitter.shouldDeclareVariablesAtTop()) {
      for (OpResult result : results) {
         if (failed(emitter.emitVariableDeclaration(result,
                                                    /*trailingSemicolon=*/true)))
            return failure();
      }
   }

   for (auto pair : llvm::zip(iterArgs, operands)) {
      if (failed(emitter.emitType(forOp.getLoc(), std::get<0>(pair).getType())))
         return failure();
      os << " " << emitter.getOrCreateName(std::get<0>(pair)) << " = ";
      os << emitter.getOrCreateName(std::get<1>(pair)) << ";";
      os << "\n";
   }

   os << "for (";
   if (failed(
          emitter.emitType(forOp.getLoc(), forOp.getInductionVar().getType())))
      return failure();
   os << " ";
   os << emitter.getOrCreateName(forOp.getInductionVar());
   os << " = ";
   os << emitter.getOrCreateName(forOp.getLowerBound());
   os << "; ";
   os << emitter.getOrCreateName(forOp.getInductionVar());
   os << " < ";
   os << emitter.getOrCreateName(forOp.getUpperBound());
   os << "; ";
   os << emitter.getOrCreateName(forOp.getInductionVar());
   os << " += ";
   os << emitter.getOrCreateName(forOp.getStep());
   os << ") {\n";
   os.indent();

   Region& forRegion = forOp.getRegion();
   auto regionOps = forRegion.getOps();

   // We skip the trailing yield op because this updates the result variables
   // of the for op in the generated code. Instead we update the iterArgs at
   // the end of a loop iteration and set the result variables after the for
   // loop.
   for (auto it = regionOps.begin(); std::next(it) != regionOps.end(); ++it) {
      if (failed(emitter.emitOperation(*it, /*trailingSemicolon=*/true)))
         return failure();
   }

   Operation* yieldOp = forRegion.getBlocks().front().getTerminator();
   // Copy yield operands into iterArgs at the end of a loop iteration.
   for (auto pair : llvm::zip(iterArgs, yieldOp->getOperands())) {
      BlockArgument iterArg = std::get<0>(pair);
      Value operand = std::get<1>(pair);
      os << emitter.getOrCreateName(iterArg) << " = "
         << emitter.getOrCreateName(operand) << ";\n";
   }

   os.unindent() << "}";

   // Copy iterArgs into results after the for loop.
   for (auto pair : llvm::zip(results, iterArgs)) {
      OpResult result = std::get<0>(pair);
      BlockArgument iterArg = std::get<1>(pair);
      os << "\n"
         << emitter.getOrCreateName(result) << " = "
         << emitter.getOrCreateName(iterArg) << ";";
   }

   return success();
}

LogicalResult printOperation(CppEmitter& emitter, scf::WhileOp whileOp) {
   raw_indented_ostream& os = emitter.ostream();

   OperandRange operands = whileOp->getOperands();
   Block::BlockArgListType beforeArgs = whileOp.getBeforeArguments();
   Block::BlockArgListType afterArgs = whileOp.getAfterArguments();
   Operation::result_range results = whileOp.getResults();

   if (!emitter.shouldDeclareVariablesAtTop()) {
      for (OpResult result : results) {
         if (failed(emitter.emitVariableDeclaration(result,
                                                    /*trailingSemicolon=*/true)))
            return failure();
      }
   }

   for (auto pair : llvm::zip(beforeArgs, operands)) {
      if (failed(emitter.emitType(whileOp.getLoc(), std::get<0>(pair).getType())))
         return failure();
      os << " " << emitter.getOrCreateName(std::get<0>(pair)) << " = ";
      os << emitter.getOrCreateName(std::get<1>(pair)) << ";";
      os << "\n";
   }

   os << "while(true){\n";
   os.indent();
   Region& beforeRegion = whileOp.getBefore();
   Region& afterRegion = whileOp.getAfter();
   auto beforeRegionOps = beforeRegion.getOps();
   auto afterRegionOps = afterRegion.getOps();

   // We skip the trailing yield op because this updates the result variables
   // of the for op in the generated code. Instead we update the iterArgs at
   // the end of a loop iteration and set the result variables after the for
   // loop.
   for (auto it = beforeRegionOps.begin();
        std::next(it) != beforeRegionOps.end();
        ++it) {
      if (failed(emitter.emitOperation(*it, /*trailingSemicolon=*/true)))
         return failure();
   }

   auto conditionOp = mlir::cast<mlir::scf::ConditionOp>(
      beforeRegion.getBlocks().front().getTerminator());
   // Copy yield operands into iterArgs at the end of a loop iteration.
   for (auto pair : llvm::zip(afterArgs, conditionOp.getArgs())) {
      BlockArgument iterArg = std::get<0>(pair);
      Value operand = std::get<1>(pair);
      if (failed(emitter.emitType(whileOp.getLoc(), iterArg.getType())))
         return failure();
      os << " " << emitter.getOrCreateName(iterArg) << " = "
         << emitter.getOrCreateName(operand) << ";\n";
   }
   for (auto pair : llvm::zip(results, conditionOp.getArgs())) {
      OpResult result = std::get<0>(pair);
      Value operand = std::get<1>(pair);
      os << "\n"
         << emitter.getOrCreateName(result) << " = "
         << emitter.getOrCreateName(operand) << ";";
   }
   os << " if(!" << emitter.getOrCreateName(conditionOp.getCondition())
      << "){ break; }\n";
   for (auto it = afterRegionOps.begin(); std::next(it) != afterRegionOps.end();
        ++it) {
      if (failed(emitter.emitOperation(*it, /*trailingSemicolon=*/true)))
         return failure();
   }
   auto yieldOp = mlir::cast<mlir::scf::YieldOp>(
      afterRegion.getBlocks().front().getTerminator());

   for (auto pair : llvm::zip(beforeArgs, yieldOp.getResults())) {
      BlockArgument iterArg = std::get<0>(pair);
      Value operand = std::get<1>(pair);
      os << emitter.getOrCreateName(iterArg) << " = "
         << emitter.getOrCreateName(operand) << ";\n";
   }

   os.unindent() << "}";

   return success();
}

LogicalResult printOperation(CppEmitter& emitter, scf::IfOp ifOp) {
   raw_indented_ostream& os = emitter.ostream();

   if (!emitter.shouldDeclareVariablesAtTop()) {
      for (OpResult result : ifOp.getResults()) {
         if (failed(emitter.emitVariableDeclaration(result,
                                                    /*trailingSemicolon=*/true)))
            return failure();
      }
   }

   os << "if (";
   if (failed(emitter.emitOperands(*ifOp.getOperation())))
      return failure();
   os << ") {\n";
   os.indent();

   Region& thenRegion = ifOp.getThenRegion();
   for (Operation& op : thenRegion.getOps()) {
      // Note: This prints a superfluous semicolon if the terminating yield op has
      // zero results.
      if (failed(emitter.emitOperation(op, /*trailingSemicolon=*/true)))
         return failure();
   }

   os.unindent() << "}";

   Region& elseRegion = ifOp.getElseRegion();
   if (!elseRegion.empty()) {
      os << " else {\n";
      os.indent();

      for (Operation& op : elseRegion.getOps()) {
         // Note: This prints a superfluous semicolon if the terminating yield op
         // has zero results.
         if (failed(emitter.emitOperation(op, /*trailingSemicolon=*/true)))
            return failure();
      }

      os.unindent() << "}";
   }

   return success();
}

LogicalResult printOperation(CppEmitter& emitter, scf::YieldOp yieldOp) {
   raw_ostream& os = emitter.ostream();
   Operation& parentOp = *yieldOp.getOperation()->getParentOp();

   if (yieldOp.getNumOperands() != parentOp.getNumResults()) {
      return yieldOp.emitError("number of operands does not to match the number "
                               "of the parent op's results");
   }

   if (failed(interleaveWithError(
          llvm::zip(parentOp.getResults(), yieldOp.getOperands()),
          [&](auto pair) -> LogicalResult {
             auto result = std::get<0>(pair);
             auto operand = std::get<1>(pair);
             os << emitter.getOrCreateName(result) << " = ";

             if (!emitter.hasValueInScope(operand))
                return yieldOp.emitError("operand value not in scope");
             os << emitter.getOrCreateName(operand);
             return success();
          },
          [&]() { os << ";\n"; })))
      return failure();

   return success();
}

LogicalResult printOperation(CppEmitter& emitter,
                             func::ReturnOp returnOp) {
   raw_ostream& os = emitter.ostream();
   os << "return";
   switch (returnOp.getNumOperands()) {
      case 0:
         return success();
      case 1:
         os << " " << emitter.getOrCreateName(returnOp.getOperand(0));
         return success(emitter.hasValueInScope(returnOp.getOperand(0)));
      default:
         os << " {";
         if (failed(emitter.emitOperandsAndAttributes(*returnOp.getOperation())))
            return failure();
         os << "}";
         return success();
   }
}

LogicalResult printOperation(CppEmitter& emitter, ModuleOp moduleOp) {
   CppEmitter::Scope scope(emitter);
   for (Operation& op : moduleOp) {
      //print declarations for implemented functions on top
      if (auto funcOp = dyn_cast<func::FuncOp>(op)) {
         if (!funcOp.getFunctionBody().empty() && funcOp.getName() != "main") {
            llvm::raw_ostream& os = emitter.ostream();
            if (failed(emitter.emitTypes(funcOp.getLoc(),
                                         funcOp.getFunctionType().getResults())))
               return failure();
            os << " " << funcOp.getName() << "(";
            if (failed(interleaveCommaWithError(
                   funcOp.getFunctionType().getInputs(), os,
                   [&](mlir::Type argType) -> LogicalResult {
                      if (failed(emitter.emitType(funcOp.getLoc(), argType)))
                         return failure();
                      return success();
                   })))
               return failure();
            os << ");";
            os << "\n";
         }
      }
   }
   // Emit gpu.modules (device kernels) before the rest so host code that references
   // GPU_MODULE::kernel via cudaLaunchKernel sees the kernel definitions first.
   for (Operation& op : moduleOp) {
      if (!mlir::isa<gpu::GPUModuleOp>(op)) continue;
      if (failed(emitter.emitOperation(op, /*trailingSemicolon=*/false)))
         return failure();
   }
   for (Operation& op : moduleOp) {
      if (mlir::isa<gpu::GPUModuleOp>(op)) continue;
      if (failed(emitter.emitOperation(op, /*trailingSemicolon=*/false)))
         return failure();
   }
   return success();
}

LogicalResult printOperation(CppEmitter& emitter,
                             func::FuncOp functionOp) {
   if (functionOp.getFunctionBody().empty()) {
      if (emitter.shouldLeaveFunctionsUnresolved()) {
         raw_indented_ostream& os = emitter.ostream();

         if (failed(emitter.emitTypes(functionOp.getLoc(),
                                      functionOp.getFunctionType().getResults())))
            return failure();
         os << " " << functionOp.getName() << "(";
         if (failed(interleaveCommaWithError(
                functionOp.getFunctionType().getInputs(), os,
                [&](mlir::Type argType) -> LogicalResult {
                   if (failed(emitter.emitType(functionOp.getLoc(), argType)))
                      return failure();
                   return success();
                })))
            return failure();
         os << ") asm(\""
            << functionOp.getName() << "\");";
         return success();
      } else {
         raw_indented_ostream& os = emitter.ostream();

         if (failed(emitter.emitTypes(functionOp.getLoc(),
                                      functionOp.getFunctionType().getResults())))
            return failure();
         os << "( *" << functionOp.getName();
         os << ")(";
         if (failed(interleaveCommaWithError(
                functionOp.getFunctionType().getInputs(), os,
                [&](mlir::Type argType) -> LogicalResult {
                   if (failed(emitter.emitType(functionOp.getLoc(), argType)))
                      return failure();
                   return success();
                })))
            return failure();
         os << ")=(";
         if (emitter.emitType(functionOp->getLoc(), functionOp.getFunctionType(), os).failed()) {
            return failure();
         }
         os << ")" << emitter.resolveFunction(functionOp.getName().str()) << ";";
         /*// if (functionOp.getName().starts_with("_Z")) {
         os << "asm(\"" << functionOp.getName() << "\")";
         //}
         os << ";";*/
         return success();
      }
   }
   // We need to declare variables at top if the function has multiple blocks.
   if (!emitter.shouldDeclareVariablesAtTop() &&
       functionOp.getBlocks().size() > 1) {
      return functionOp.emitOpError(
         "with multiple blocks needs variables declared at top");
   }

   CppEmitter::Scope scope(emitter);
   raw_indented_ostream& os = emitter.ostream();
   if (failed(emitter.emitTypes(functionOp.getLoc(),
                                functionOp.getFunctionType().getResults())))
      return failure();
   os << " " << functionOp.getName();

   os << "(";
   if (failed(interleaveCommaWithError(
          functionOp.getArguments(), os,
          [&](BlockArgument arg) -> LogicalResult {
             if (failed(emitter.emitType(functionOp.getLoc(), arg.getType())))
                return failure();
             os << " " << emitter.getOrCreateName(arg);
             return success();
          })))
      return failure();
   os << ") {\n";
   os.indent();
   if (emitter.shouldDeclareVariablesAtTop()) {
      // Declare all variables that hold op results including those from nested
      // regions.
      WalkResult result =
         functionOp.walk<WalkOrder::PreOrder>([&](Operation* op) -> WalkResult {
            for (OpResult result : op->getResults()) {
               if (failed(emitter.emitVariableDeclaration(
                      result, /*trailingSemicolon=*/true))) {
                  return WalkResult(
                     op->emitError("unable to declare result variable for op"));
               }
            }
            return WalkResult::advance();
         });
      if (result.wasInterrupted())
         return failure();
   }

   Region::BlockListType& blocks = functionOp.getBlocks();
   // Create label names for basic blocks.
   for (Block& block : blocks) {
      emitter.getOrCreateName(block);
   }

   // Declare variables for basic block arguments.
   for (Block& block : llvm::drop_begin(blocks)) {
      for (BlockArgument& arg : block.getArguments()) {
         if (emitter.hasValueInScope(arg))
            return functionOp.emitOpError(" block argument #")
               << arg.getArgNumber() << " is out of scope";
         if (failed(
                emitter.emitType(block.getParentOp()->getLoc(), arg.getType()))) {
            return failure();
         }
         os << " " << emitter.getOrCreateName(arg) << ";\n";
      }
   }

   for (Block& block : blocks) {
      // Only print a label if the block has predecessors.
      if (!block.hasNoPredecessors()) {
         if (failed(emitter.emitLabel(block)))
            return failure();
      }
      for (Operation& op : block.getOperations()) {
         // When generating code for an scf.if or cf.cond_br op no semicolon needs
         // to be printed after the closing brace.
         // When generating code for an scf.for op, printing a trailing semicolon
         // is handled within the printOperation function.
         bool trailingSemicolon =
            !isa<scf::IfOp, scf::ForOp, cf::CondBranchOp>(op);

         if (failed(emitter.emitOperation(
                op, /*trailingSemicolon=*/trailingSemicolon)))
            return failure();
      }
   }
   os.unindent() << "}\n";
   return success();
}

LogicalResult printOperation(CppEmitter& emitter,
                             gpu::GPUFuncOp functionOp) {
   if (functionOp.getFunctionBody().empty()) {
      if (emitter.shouldLeaveFunctionsUnresolved()) {
         raw_indented_ostream& os = emitter.ostream();

         if (failed(emitter.emitTypes(functionOp.getLoc(),
                                      functionOp.getFunctionType().getResults())))
            return failure();
         os << " " << functionOp.getName() << "(";
         if (failed(interleaveCommaWithError(
                functionOp.getFunctionType().getInputs(), os,
                [&](mlir::Type argType) -> LogicalResult {
                   if (failed(emitter.emitType(functionOp.getLoc(), argType)))
                      return failure();
                   return success();
                })))
            return failure();
         os << ") asm(\""
            << functionOp.getName() << "\");";
         return success();
      } else {
         raw_indented_ostream& os = emitter.ostream();

         if (failed(emitter.emitTypes(functionOp.getLoc(),
                                      functionOp.getFunctionType().getResults())))
            return failure();
         os << "( *" << functionOp.getName();
         os << ")(";
         if (failed(interleaveCommaWithError(
                functionOp.getFunctionType().getInputs(), os,
                [&](mlir::Type argType) -> LogicalResult {
                   if (failed(emitter.emitType(functionOp.getLoc(), argType)))
                      return failure();
                   return success();
                })))
            return failure();
         os << ")=(";
         if (emitter.emitType(functionOp->getLoc(), functionOp.getFunctionType(), os).failed()) {
            return failure();
         }
         os << ")" << emitter.resolveFunction(functionOp.getName().str()) << ";";
         /*// if (functionOp.getName().starts_with("_Z")) {
         os << "asm(\"" << functionOp.getName() << "\")";
         //}
         os << ";";*/
         return success();
      }
   }
   // We need to declare variables at top if the function has multiple blocks.
   if (!emitter.shouldDeclareVariablesAtTop() &&
       functionOp.getBlocks().size() > 1) {
      return functionOp.emitOpError(
         "with multiple blocks needs variables declared at top");
   }

   CppEmitter::Scope scope(emitter);
   raw_indented_ostream& os = emitter.ostream();
   if (functionOp.isKernel()) {
      os << "__global__ ";
   } else {
      os << "__device__ ";
   }
   if (failed(emitter.emitTypes(functionOp.getLoc(),
                                functionOp.getFunctionType().getResults())))
      return failure();
   os << " " << functionOp.getName();

   os << "(";
   if (failed(interleaveCommaWithError(
          functionOp.getArguments(), os,
          [&](BlockArgument arg) -> LogicalResult {
             if (failed(emitter.emitType(functionOp.getLoc(), arg.getType())))
                return failure();
             os << " " << emitter.getOrCreateName(arg);
             return success();
          })))
      return failure();
   os << ") {\n";
   os.indent();
   if (emitter.shouldDeclareVariablesAtTop()) {
      // Declare all variables that hold op results including those from nested
      // regions.
      WalkResult result =
         functionOp.walk<WalkOrder::PreOrder>([&](Operation* op) -> WalkResult {
            for (OpResult result : op->getResults()) {
               if (failed(emitter.emitVariableDeclaration(
                      result, /*trailingSemicolon=*/true))) {
                  return WalkResult(
                     op->emitError("unable to declare result variable for op"));
               }
            }
            return WalkResult::advance();
         });
      if (result.wasInterrupted())
         return failure();
   }

   Region::BlockListType& blocks = functionOp.getBlocks();
   // Create label names for basic blocks.
   for (Block& block : blocks) {
      emitter.getOrCreateName(block);
   }

   // Declare variables for basic block arguments.
   for (Block& block : llvm::drop_begin(blocks)) {
      for (BlockArgument& arg : block.getArguments()) {
         if (emitter.hasValueInScope(arg))
            return functionOp.emitOpError(" block argument #")
               << arg.getArgNumber() << " is out of scope";
         if (failed(
                emitter.emitType(block.getParentOp()->getLoc(), arg.getType()))) {
            return failure();
         }
         os << " " << emitter.getOrCreateName(arg) << ";\n";
      }
   }

   for (Block& block : blocks) {
      // Only print a label if the block has predecessors.
      if (!block.hasNoPredecessors()) {
         if (failed(emitter.emitLabel(block)))
            return failure();
      }
      for (Operation& op : block.getOperations()) {
         // When generating code for an scf.if or cf.cond_br op no semicolon needs
         // to be printed after the closing brace.
         // When generating code for an scf.for op, printing a trailing semicolon
         // is handled within the printOperation function.
         bool trailingSemicolon =
            !isa<scf::IfOp, scf::ForOp, cf::CondBranchOp>(op);

         if (failed(emitter.emitOperation(
                op, /*trailingSemicolon=*/trailingSemicolon)))
            return failure();
      }
   }
   os.unindent() << "}\n";
   return success();
}

LogicalResult printOperation(CppEmitter& emitter,
                             gpu::GPUModuleOp gpuModuleOp) {
   raw_indented_ostream& os = emitter.ostream();
   os.indent();
   os << "namespace " << gpuModuleOp.getName() << " {\n";
   os << R"(
 namespace runtime {
// The kernel body references runtime::VarLen32 / runtime::StorageClass, but this nested `runtime`
// namespace shadows the file-scope `namespace runtime = lingodb::runtime` alias. Re-import the
// (now host+device) VarLen32 so it resolves here.
using ::lingodb::runtime::VarLen32;
using ::lingodb::runtime::StorageClass;
__constant__ uint16_t bloomMasks[2048] = {
   // The 1820 distinct bit-patterns
      15, 23, 27, 29, 30, 39, 43, 45, 46, 51, 53, 54, 57, 58, 60, 71, 75, 77, 78, 83, 85, 86, 89, 90, 92, 99, 101, 102, 105, 106, 108, 113, 114, 116, 120, 135, 139, 141, 142, 147, 149, 150, 153, 154, 156, 163, 165, 166, 169, 170, 172, 177, 178, 180, 184, 195, 197, 198, 201, 202, 204, 209, 210, 212, 216, 225, 226, 228, 232, 240, 263, 267, 269, 270, 275, 277, 278, 281, 282, 284, 291, 293, 294, 297, 298, 300, 305, 306, 308, 312, 323, 325, 326, 329, 330, 332, 337, 338, 340, 344, 353, 354, 356, 360, 368, 387, 389, 390, 393, 394, 396, 401, 402, 404, 408, 417, 418, 420, 424, 432, 449, 450, 452, 456, 464, 480, 519, 523,
      525, 526, 531, 533, 534, 537, 538, 540, 547, 549, 550, 553, 554, 556, 561, 562, 564, 568, 579, 581, 582, 585, 586, 588, 593, 594, 596, 600, 609, 610, 612, 616, 624, 643, 645, 646, 649, 650, 652, 657, 658, 660, 664, 673, 674, 676, 680, 688, 705, 706, 708, 712, 720, 736, 771, 773, 774, 777, 778, 780, 785, 786, 788, 792, 801, 802, 804, 808, 816, 833, 834, 836, 840, 848, 864, 897, 898, 900, 904, 912, 928, 960, 1031, 1035, 1037, 1038, 1043, 1045, 1046, 1049, 1050, 1052, 1059, 1061, 1062, 1065, 1066, 1068, 1073, 1074, 1076, 1080, 1091, 1093, 1094, 1097, 1098, 1100, 1105, 1106, 1108, 1112, 1121, 1122, 1124, 1128, 1136, 1155, 1157, 1158, 1161, 1162, 1164, 1169, 1170, 1172, 1176, 1185,
      1186, 1188, 1192, 1200, 1217, 1218, 1220, 1224, 1232, 1248, 1283, 1285, 1286, 1289, 1290, 1292, 1297, 1298, 1300, 1304, 1313, 1314, 1316, 1320, 1328, 1345, 1346, 1348, 1352, 1360, 1376, 1409, 1410, 1412, 1416, 1424, 1440, 1472, 1539, 1541, 1542, 1545, 1546, 1548, 1553, 1554, 1556, 1560, 1569, 1570, 1572, 1576, 1584, 1601, 1602, 1604, 1608, 1616, 1632, 1665, 1666, 1668, 1672, 1680, 1696, 1728, 1793, 1794, 1796, 1800, 1808, 1824, 1856, 1920, 2055, 2059, 2061, 2062, 2067, 2069, 2070, 2073, 2074, 2076, 2083, 2085, 2086, 2089, 2090, 2092, 2097, 2098, 2100, 2104, 2115, 2117, 2118, 2121, 2122, 2124, 2129, 2130, 2132, 2136, 2145, 2146, 2148, 2152, 2160, 2179, 2181, 2182, 2185, 2186, 2188, 2193, 2194, 2196, 2200, 2209, 2210, 2212, 2216, 2224, 2241, 2242, 2244, 2248,
      2256, 2272, 2307, 2309, 2310, 2313, 2314, 2316, 2321, 2322, 2324, 2328, 2337, 2338, 2340, 2344, 2352, 2369, 2370, 2372, 2376, 2384, 2400, 2433, 2434, 2436, 2440, 2448, 2464, 2496, 2563, 2565, 2566, 2569, 2570, 2572, 2577, 2578, 2580, 2584, 2593, 2594, 2596, 2600, 2608, 2625, 2626, 2628, 2632, 2640, 2656, 2689, 2690, 2692, 2696, 2704, 2720, 2752, 2817, 2818, 2820, 2824, 2832, 2848, 2880, 2944, 3075, 3077, 3078, 3081, 3082, 3084, 3089, 3090, 3092, 3096, 3105, 3106, 3108, 3112, 3120, 3137, 3138, 3140, 3144, 3152, 3168, 3201, 3202, 3204, 3208, 3216, 3232, 3264, 3329, 3330, 3332, 3336, 3344, 3360, 3392, 3456, 3585, 3586, 3588, 3592, 3600, 3616, 3648, 3712, 3840, 4103, 4107, 4109, 4110, 4115, 4117, 4118, 4121, 4122, 4124, 4131, 4133, 4134, 4137, 4138, 4140, 4145,
      4146, 4148, 4152, 4163, 4165, 4166, 4169, 4170, 4172, 4177, 4178, 4180, 4184, 4193, 4194, 4196, 4200, 4208, 4227, 4229, 4230, 4233, 4234, 4236, 4241, 4242, 4244, 4248, 4257, 4258, 4260, 4264, 4272, 4289, 4290, 4292, 4296, 4304, 4320, 4355, 4357, 4358, 4361, 4362, 4364, 4369, 4370, 4372, 4376, 4385, 4386, 4388, 4392, 4400, 4417, 4418, 4420, 4424, 4432, 4448, 4481, 4482, 4484, 4488, 4496, 4512, 4544, 4611, 4613, 4614, 4617, 4618, 4620, 4625, 4626, 4628, 4632, 4641, 4642, 4644, 4648, 4656, 4673, 4674, 4676, 4680, 4688, 4704, 4737, 4738, 4740, 4744, 4752, 4768, 4800, 4865, 4866, 4868, 4872, 4880, 4896, 4928, 4992, 5123, 5125, 5126, 5129, 5130, 5132, 5137, 5138, 5140, 5144, 5153, 5154, 5156, 5160, 5168, 5185, 5186, 5188, 5192, 5200, 5216, 5249, 5250, 5252, 5256,
      5264, 5280, 5312, 5377, 5378, 5380, 5384, 5392, 5408, 5440, 5504, 5633, 5634, 5636, 5640, 5648, 5664, 5696, 5760, 5888, 6147, 6149, 6150, 6153, 6154, 6156, 6161, 6162, 6164, 6168, 6177, 6178, 6180, 6184, 6192, 6209, 6210, 6212, 6216, 6224, 6240, 6273, 6274, 6276, 6280, 6288, 6304, 6336, 6401, 6402, 6404, 6408, 6416, 6432, 6464, 6528, 6657, 6658, 6660, 6664, 6672, 6688, 6720, 6784, 6912, 7169, 7170, 7172, 7176, 7184, 7200, 7232, 7296, 7424, 7680, 8199, 8203, 8205, 8206, 8211, 8213, 8214, 8217, 8218, 8220, 8227, 8229, 8230, 8233, 8234, 8236, 8241, 8242, 8244, 8248, 8259, 8261, 8262, 8265, 8266, 8268, 8273, 8274, 8276, 8280, 8289, 8290, 8292, 8296, 8304, 8323, 8325, 8326, 8329, 8330, 8332, 8337, 8338, 8340, 8344, 8353, 8354, 8356, 8360, 8368, 8385, 8386, 8388,
      8392, 8400, 8416, 8451, 8453, 8454, 8457, 8458, 8460, 8465, 8466, 8468, 8472, 8481, 8482, 8484, 8488, 8496, 8513, 8514, 8516, 8520, 8528, 8544, 8577, 8578, 8580, 8584, 8592, 8608, 8640, 8707, 8709, 8710, 8713, 8714, 8716, 8721, 8722, 8724, 8728, 8737, 8738, 8740, 8744, 8752, 8769, 8770, 8772, 8776, 8784, 8800, 8833, 8834, 8836, 8840, 8848, 8864, 8896, 8961, 8962, 8964, 8968, 8976, 8992, 9024, 9088, 9219, 9221, 9222, 9225, 9226, 9228, 9233, 9234, 9236, 9240, 9249, 9250, 9252, 9256, 9264, 9281, 9282, 9284, 9288, 9296, 9312, 9345, 9346, 9348, 9352, 9360, 9376, 9408, 9473, 9474, 9476, 9480, 9488, 9504, 9536, 9600, 9729, 9730, 9732, 9736, 9744, 9760, 9792, 9856, 9984, 10243, 10245, 10246, 10249, 10250, 10252, 10257, 10258, 10260, 10264, 10273, 10274, 10276, 10280, 10288, 10305,
      10306, 10308, 10312, 10320, 10336, 10369, 10370, 10372, 10376, 10384, 10400, 10432, 10497, 10498, 10500, 10504, 10512, 10528, 10560, 10624, 10753, 10754, 10756, 10760, 10768, 10784, 10816, 10880, 11008, 11265, 11266, 11268, 11272, 11280, 11296, 11328, 11392, 11520, 11776, 12291, 12293, 12294, 12297, 12298, 12300, 12305, 12306, 12308, 12312, 12321, 12322, 12324, 12328, 12336, 12353, 12354, 12356, 12360, 12368, 12384, 12417, 12418, 12420, 12424, 12432, 12448, 12480, 12545, 12546, 12548, 12552, 12560, 12576, 12608, 12672, 12801, 12802, 12804, 12808, 12816, 12832, 12864, 12928, 13056, 13313, 13314, 13316, 13320, 13328, 13344, 13376, 13440, 13568, 13824, 14337, 14338, 14340, 14344, 14352, 14368, 14400, 14464, 14592, 14848, 15360, 16391, 16395, 16397, 16398, 16403, 16405, 16406, 16409, 16410, 16412, 16419, 16421, 16422, 16425, 16426, 16428, 16433, 16434, 16436, 16440, 16451, 16453, 16454,
      16457, 16458, 16460, 16465, 16466, 16468, 16472, 16481, 16482, 16484, 16488, 16496, 16515, 16517, 16518, 16521, 16522, 16524, 16529, 16530, 16532, 16536, 16545, 16546, 16548, 16552, 16560, 16577, 16578, 16580, 16584, 16592, 16608, 16643, 16645, 16646, 16649, 16650, 16652, 16657, 16658, 16660, 16664, 16673, 16674, 16676, 16680, 16688, 16705, 16706, 16708, 16712, 16720, 16736, 16769, 16770, 16772, 16776, 16784, 16800, 16832, 16899, 16901, 16902, 16905, 16906, 16908, 16913, 16914, 16916, 16920, 16929, 16930, 16932, 16936, 16944, 16961, 16962, 16964, 16968, 16976, 16992, 17025, 17026, 17028, 17032, 17040, 17056, 17088, 17153, 17154, 17156, 17160, 17168, 17184, 17216, 17280, 17411, 17413, 17414, 17417, 17418, 17420, 17425, 17426, 17428, 17432, 17441, 17442, 17444, 17448, 17456, 17473, 17474, 17476, 17480, 17488, 17504, 17537, 17538, 17540, 17544, 17552, 17568, 17600, 17665, 17666, 17668,
   17672, 17680, 17696, 17728, 17792, 17921, 17922, 17924, 17928, 17936, 17952, 17984, 18048, 18176, 18435, 18437, 18438, 18441, 18442, 18444, 18449, 18450, 18452, 18456, 18465, 18466, 18468, 18472, 18480, 18497, 18498, 18500, 18504, 18512, 18528, 18561, 18562, 18564, 18568, 18576, 18592, 18624, 18689, 18690, 18692, 18696, 18704, 18720, 18752, 18816, 18945, 18946, 18948, 18952, 18960, 18976, 19008, 19072, 19200, 19457, 19458, 19460, 19464, 19472, 19488, 19520, 19584, 19712, 19968, 20483, 20485, 20486, 20489, 20490, 20492, 20497, 20498, 20500, 20504, 20513, 20514, 20516, 20520, 20528, 20545, 20546, 20548, 20552, 20560, 20576, 20609, 20610, 20612, 20616, 20624, 20640, 20672, 20737, 20738, 20740, 20744, 20752, 20768, 20800, 20864, 20993, 20994, 20996, 21000, 21008, 21024, 21056, 21120, 21248, 21505, 21506, 21508, 21512, 21520, 21536, 21568, 21632, 21760, 22016, 22529, 22530, 22532, 22536,
      22544, 22560, 22592, 22656, 22784, 23040, 23552, 24579, 24581, 24582, 24585, 24586, 24588, 24593, 24594, 24596, 24600, 24609, 24610, 24612, 24616, 24624, 24641, 24642, 24644, 24648, 24656, 24672, 24705, 24706, 24708, 24712, 24720, 24736, 24768, 24833, 24834, 24836, 24840, 24848, 24864, 24896, 24960, 25089, 25090, 25092, 25096, 25104, 25120, 25152, 25216, 25344, 25601, 25602, 25604, 25608, 25616, 25632, 25664, 25728, 25856, 26112, 26625, 26626, 26628, 26632, 26640, 26656, 26688, 26752, 26880, 27136, 27648, 28673, 28674, 28676, 28680, 28688, 28704, 28736, 28800, 28928, 29184, 29696, 30720, 32775, 32779, 32781, 32782, 32787, 32789, 32790, 32793, 32794, 32796, 32803, 32805, 32806, 32809, 32810, 32812, 32817, 32818, 32820, 32824, 32835, 32837, 32838, 32841, 32842, 32844, 32849, 32850, 32852, 32856, 32865, 32866, 32868, 32872, 32880, 32899, 32901, 32902, 32905, 32906, 32908, 32913, 32914,
      32916, 32920, 32929, 32930, 32932, 32936, 32944, 32961, 32962, 32964, 32968, 32976, 32992, 33027, 33029, 33030, 33033, 33034, 33036, 33041, 33042, 33044, 33048, 33057, 33058, 33060, 33064, 33072, 33089, 33090, 33092, 33096, 33104, 33120, 33153, 33154, 33156, 33160, 33168, 33184, 33216, 33283, 33285, 33286, 33289, 33290, 33292, 33297, 33298, 33300, 33304, 33313, 33314, 33316, 33320, 33328, 33345, 33346, 33348, 33352, 33360, 33376, 33409, 33410, 33412, 33416, 33424, 33440, 33472, 33537, 33538, 33540, 33544, 33552, 33568, 33600, 33664, 33795, 33797, 33798, 33801, 33802, 33804, 33809, 33810, 33812, 33816, 33825, 33826, 33828, 33832, 33840, 33857, 33858, 33860, 33864, 33872, 33888, 33921, 33922, 33924, 33928, 33936, 33952, 33984, 34049, 34050, 34052, 34056, 34064, 34080, 34112, 34176, 34305, 34306, 34308, 34312, 34320, 34336, 34368, 34432, 34560, 34819, 34821, 34822, 34825, 34826, 34828,
      34833, 34834, 34836, 34840, 34849, 34850, 34852, 34856, 34864, 34881, 34882, 34884, 34888, 34896, 34912, 34945, 34946, 34948, 34952, 34960, 34976, 35008, 35073, 35074, 35076, 35080, 35088, 35104, 35136, 35200, 35329, 35330, 35332, 35336, 35344, 35360, 35392, 35456, 35584, 35841, 35842, 35844, 35848, 35856, 35872, 35904, 35968, 36096, 36352, 36867, 36869, 36870, 36873, 36874, 36876, 36881, 36882, 36884, 36888, 36897, 36898, 36900, 36904, 36912, 36929, 36930, 36932, 36936, 36944, 36960, 36993, 36994, 36996, 37000, 37008, 37024, 37056, 37121, 37122, 37124, 37128, 37136, 37152, 37184, 37248, 37377, 37378, 37380, 37384, 37392, 37408, 37440, 37504, 37632, 37889, 37890, 37892, 37896, 37904, 37920, 37952, 38016, 38144, 38400, 38913, 38914, 38916, 38920, 38928, 38944, 38976, 39040, 39168, 39424, 39936, 40963, 40965, 40966, 40969, 40970, 40972, 40977, 40978, 40980, 40984, 40993, 40994, 40996,
      41000, 41008, 41025, 41026, 41028, 41032, 41040, 41056, 41089, 41090, 41092, 41096, 41104, 41120, 41152, 41217, 41218, 41220, 41224, 41232, 41248, 41280, 41344, 41473, 41474, 41476, 41480, 41488, 41504, 41536, 41600, 41728, 41985, 41986, 41988, 41992, 42000, 42016, 42048, 42112, 42240, 42496, 43009, 43010, 43012, 43016, 43024, 43040, 43072, 43136, 43264, 43520, 44032, 45057, 45058, 45060, 45064, 45072, 45088, 45120, 45184, 45312, 45568, 46080, 47104, 49155, 49157, 49158, 49161, 49162, 49164, 49169, 49170, 49172, 49176, 49185, 49186, 49188, 49192, 49200, 49217, 49218, 49220, 49224, 49232, 49248, 49281, 49282, 49284, 49288, 49296, 49312, 49344, 49409, 49410, 49412, 49416, 49424, 49440, 49472, 49536, 49665, 49666, 49668, 49672, 49680, 49696, 49728, 49792, 49920, 50177, 50178, 50180, 50184, 50192, 50208, 50240, 50304, 50432, 50688, 51201, 51202, 51204, 51208, 51216, 51232, 51264, 51328,
      51456, 51712, 52224, 53249, 53250, 53252, 53256, 53264, 53280, 53312, 53376, 53504, 53760, 54272, 55296, 57345, 57346, 57348, 57352, 57360, 57376, 57408, 57472, 57600, 57856, 58368, 59392, 61440,
   // 228 repeated bit-patterns, randomly sampled from above
      75, 83, 90, 99, 116, 135, 139, 172, 284, 298, 464, 547, 556, 564, 582, 594, 657, 658, 705, 771, 780, 928, 960, 1045, 1098, 1158, 1176, 1185, 1186, 1283, 1346, 1424, 1576, 2059, 2067, 2083, 2085, 2089, 2115, 2181, 2186, 2188, 2194, 2310, 2369, 2372, 2632, 3105, 3106, 3152, 3392, 3840, 4121, 4138, 4140, 4152, 4208, 4234, 4241, 4362, 4364, 4418, 4488, 4613, 4617, 4674, 4744, 4752, 4992, 5123, 5126, 5132, 5138, 5140, 5256, 6210, 6276, 7176, 8214, 8218, 8233, 8248, 8329, 8337, 8340, 8344, 8360, 8386, 8392, 8416, 8457, 8472, 8488, 8592, 9352, 9476, 9600, 9736, 9744, 9792, 10336, 10376, 10500, 10512, 10754, 11266, 12291, 12300, 12306, 12308, 12322, 12324, 12420, 12432, 12560, 13314, 13316, 13440, 13824, 16397, 16453, 16529, 16580, 16688, 16906, 16929, 16962, 16968,
      17040, 17160, 17411, 17414, 17428, 17448, 17473, 17480, 17504, 17538, 17544, 17665, 17680, 17928, 17984, 18512, 18696, 18945, 19008, 19464, 19488, 20497, 20500, 20513, 20546, 20548, 20612, 20624, 22530, 24593, 24612, 24644, 24706, 25089, 25092, 25096, 25104, 32779, 32789, 32794, 32824, 32850, 32905, 32914, 32929, 32962, 32976, 33060, 33410, 33424, 33664, 33825, 33921, 33922, 33936, 34052, 34080, 34308, 34822, 34828, 34856, 34881, 34884, 34945, 36096, 36884, 36898, 36932, 37056, 37184, 37377, 38016, 38914, 38928, 41120, 41152, 41600, 42240, 43520, 45312, 49155, 49157, 49169, 49172, 49186, 49296, 49410, 49536, 50178, 50184, 50192, 52224, 53280, 54272, 55296, 57352, 57360, 57600, 57856, 59392
   };
     template<typename T>
     __device__ bool matchesTag(T *ptr, size_t hash) {
         uint16_t entry = reinterpret_cast<uintptr_t>(ptr);
         uint16_t tag = bloomMasks[hash >> (64 - 11)];
         return !(tag & ~entry);
         return false;
     }

     template<typename T>
     __device__ T *untag(T *ptr) {
         return reinterpret_cast<T *>(reinterpret_cast<uintptr_t>(ptr) >> 16);
     }
 }

 __device__ __host__ inline uint64_t bswap64(uint64_t x) {
     return ((x & 0x00000000000000FFULL) << 56) |
            ((x & 0x000000000000FF00ULL) << 40) |
            ((x & 0x0000000000FF0000ULL) << 24) |
            ((x & 0x00000000FF000000ULL) << 8) |
            ((x & 0x000000FF00000000ULL) >> 8) |
            ((x & 0x0000FF0000000000ULL) >> 24) |
            ((x & 0x00FF000000000000ULL) >> 40) |
            ((x & 0xFF00000000000000ULL) >> 56);
 }

 __device__ size_t hash_64(size_t val) {
     size_t p1 = 11400714819323198549ull;
     size_t m1 = val * p1;
     return m1 ^ bswap64(m1);
 }

 __device__ size_t hash_combine(size_t h1, size_t h2) {
     return (h2 * 1099511628211ull) ^ h1;
 }
 // util.hash_varlen lowers to a bare hashVarLenData() call (see CEmitter HashVarLen); declare the
 // device runtime symbol so the standalone/AOT nvcc build resolves it (defined in StringFuncs.cu).
 extern "C" __device__ int64_t hashVarLenData(runtime::VarLen32 x);
         )";

   for (auto& op : gpuModuleOp.getBody()->getOperations()) {
      if (auto gpuFuncOp = mlir::dyn_cast<gpu::GPUFuncOp>(op)) {
         //skip gpuFuncOps for now
      } else if (auto functionOp = mlir::dyn_cast<func::FuncOp>(op)) {
         if (functionOp.getBody().empty()) {
            os << "extern \"C\" __device__ ";
            if (failed(emitter.emitTypes(functionOp.getLoc(),
                                         functionOp.getFunctionType().getResults())))
               return failure();
            os << " _mlir_ciface_" << functionOp.getName() << "(";
            if (failed(interleaveCommaWithError(
                   functionOp.getFunctionType().getInputs(), os,
                   [&](mlir::Type argType) -> LogicalResult {
                      if (failed(emitter.emitType(functionOp.getLoc(), argType)))
                         return failure();
                      return success();
                   })))
               return failure();
            os << ");\n";
            os << "__device__ ";
            if (failed(emitter.emitTypes(functionOp.getLoc(),
                                         functionOp.getFunctionType().getResults())))
               return failure();
            os << " " << functionOp.getName() << "(";
            size_t functionArgCounter = 0;
            if (failed(interleaveCommaWithError(
                   functionOp.getFunctionType().getInputs(), os,
                   [&](mlir::Type argType) -> LogicalResult {
                      if (failed(emitter.emitType(functionOp.getLoc(), argType)))
                         return failure();
                      os << " v" << functionArgCounter++;
                      return success();
                   })))
               return failure();
            os << ") {\n";
            os << "return _mlir_ciface_" << functionOp.getName() << "(";
            size_t functionArgCallCounter = 0;
            if (failed(interleaveCommaWithError(
                   functionOp.getFunctionType().getInputs(), os,
                   [&](mlir::Type argType) -> LogicalResult {
                      os << " v" << functionArgCallCounter++;
                      return success();
                   })))
               return failure();
            os << ");\n";
            os << "}\n";

         } else {
            raw_indented_ostream& os = emitter.ostream();
            os << "__device__ ";
            if (failed(emitter.emitOperation(op, /*trailingSemicolon=*/true)))
               return failure();
         }
      } else {
         //currently not supported
         return op.emitOpError("Operation in gpu module not supported in CppEmitter: ")
            << op.getName();
      }
   }
   for (auto& op : gpuModuleOp.getBody()->getOperations()) {
      if (auto gpuFuncOp = mlir::dyn_cast<gpu::GPUFuncOp>(op)) {
         if (gpuFuncOp.isKernel()) {
            if (failed(emitter.emitOperation(op, /*trailingSemicolon=*/true)))
               return failure();
         } else {
            //currently not supported
            return gpuFuncOp.emitOpError("GPUFuncOp with isKernel=false not supported in CppEmitter");
         }
      }
   }
   os.unindent();
   os << "} // namespace " << gpuModuleOp.getName() << "\n";
   return success();
}
LogicalResult printOperation(CppEmitter& emitter,
                             UnrealizedConversionCastOp conversionCastOp) {
   if (conversionCastOp.getInputs().size() != 1 ||
       conversionCastOp.getResults().size() != 1) {
      return conversionCastOp.emitOpError(
         "expected exactly one input and one output");
   }
   auto input = conversionCastOp.getInputs().front();
   auto output = conversionCastOp.getOutputs().front();
   if (emitter.emitAssignPrefix(*conversionCastOp.getOperation()).failed())
      return failure();
   if (input.getType() == output.getType()) {
      emitter.ostream() << emitter.getOrCreateName(input);
      return success();
   } else if (mlir::isa<mlir::LLVM::LLVMPointerType, util::RefType, gpu::AsyncTokenType>(input.getType()) && mlir::isa<mlir::LLVM::LLVMPointerType, util::RefType, gpu::AsyncTokenType>(output.getType())) {
      emitter.ostream() << "(";
      if (failed(emitter.emitType(conversionCastOp.getLoc(), output.getType())))
         return failure();
      emitter.ostream() << ")" << emitter.getOrCreateName(input);
      return success();
   } else {
      return conversionCastOp.emitOpError("unrealized conversion cast from ")
         << input.getType() << " to " << output.getType();
   }
}
std::string getDimensionStr(const gpu::Dimension& dim) {
   switch (dim) {
      case gpu::Dimension::x:
         return "x";
      case gpu::Dimension::y:
         return "y";
      case gpu::Dimension::z:
         return "z";
      default:
         llvm_unreachable("Unexpected gpu::Dimension value");
   }
}
LogicalResult printOperation(CppEmitter& emitter, gpu::GlobalIdOp globalIdOp) {
   if (emitter.emitAssignPrefix(*globalIdOp.getOperation()).failed())
      return failure();
   raw_ostream& os = emitter.ostream();
   auto dimStr = getDimensionStr(globalIdOp.getDimension());
   os << "blockIdx." << dimStr << " * blockDim." << dimStr << " + threadIdx." << dimStr;
   return success();
}
LogicalResult printOperation(CppEmitter& emitter, gpu::BlockDimOp blockDimOp) {
   if (emitter.emitAssignPrefix(*blockDimOp.getOperation()).failed())
      return failure();
   raw_ostream& os = emitter.ostream();
   auto dimStr = getDimensionStr(blockDimOp.getDimension());
   os << "blockDim." << dimStr;
   return success();
}
LogicalResult printOperation(CppEmitter& emitter, gpu::ThreadIdOp threadIdOp) {
   if (emitter.emitAssignPrefix(*threadIdOp.getOperation()).failed())
      return failure();
   raw_ostream& os = emitter.ostream();
   auto dimStr = getDimensionStr(threadIdOp.getDimension());
   os << "threadIdx." << dimStr;
   return success();
}
LogicalResult printOperation(CppEmitter& emitter, gpu::GridDimOp gridDimOp) {
   if (emitter.emitAssignPrefix(*gridDimOp.getOperation()).failed())
      return failure();
   raw_ostream& os = emitter.ostream();
   auto dimStr = getDimensionStr(gridDimOp.getDimension());
   os << "gridDim." << dimStr;
   return success();
}
LogicalResult printOperation(CppEmitter& emitter, gpu::BlockIdOp blockIdOp) {
   if (emitter.emitAssignPrefix(*blockIdOp.getOperation()).failed())
      return failure();
   raw_ostream& os = emitter.ostream();
   auto dimStr = getDimensionStr(blockIdOp.getDimension());
   os << "blockIdx." << dimStr;
   return success();
}
[[maybe_unused]] LogicalResult printOperation(CppEmitter& emitter, gpu::DynamicSharedMemoryOp dynamicSharedMemoryOp) {
   return printStandardOperation(emitter, dynamicSharedMemoryOp, [](raw_ostream& os) {
      os << "_mlir_ciface_getSmemPtr()";
   });
}

LogicalResult printOperation(CppEmitter& emitter, gpu::LaunchFuncOp launchFuncOp) {
   static size_t kernelLaunchCounter = 0;

   raw_ostream& os = emitter.ostream();
   auto kernelLaunchArgId = kernelLaunchCounter++;
   os << "void* kernelLaunchArgs" << kernelLaunchArgId << "[] = {";
   if (interleaveCommaWithError(launchFuncOp.getKernelOperands(), os, [&](Value result) -> LogicalResult {
          emitter.ostream() << "&" << emitter.getOrCreateName(result);
          return success();
       }).failed()) {
      return failure();
   }
   os << "};\n";
   os << "cudaLaunchKernel(reinterpret_cast<const void*>(&" << launchFuncOp.getKernel().getRootReference().str() << "::" << launchFuncOp.getKernel().getLeafReference().str() << "), dim3{"
      << "(unsigned int)" << emitter.getOrCreateName(launchFuncOp.getGridSizeX()) << ","
      << "(unsigned int)" << emitter.getOrCreateName(launchFuncOp.getGridSizeY()) << ","
      << "(unsigned int)" << emitter.getOrCreateName(launchFuncOp.getGridSizeZ()) << "}, dim3{"
      << "(unsigned int)" << emitter.getOrCreateName(launchFuncOp.getBlockSizeX()) << ","
      << "(unsigned int)" << emitter.getOrCreateName(launchFuncOp.getBlockSizeY()) << ","
      << "(unsigned int)" << emitter.getOrCreateName(launchFuncOp.getBlockSizeZ()) << "}, "
      << "kernelLaunchArgs" << kernelLaunchArgId << ", "
      << "(size_t)" << emitter.getOrCreateName(launchFuncOp.getDynamicSharedMemorySize()) << ", "
      << emitter.getOrCreateName(launchFuncOp.getAsyncDependencies()[0]) << ");\n";
   os << "resetGlobalCudaVariables(" << emitter.getOrCreateName(launchFuncOp.getAsyncDependencies()[0]) << ");\n";

   if (emitter.emitAssignPrefix(*launchFuncOp.getOperation()).failed())
      return failure();
   os << emitter.getOrCreateName(launchFuncOp.getAsyncDependencies()[0]);
   return success();
}
LogicalResult printOperation(CppEmitter& emitter, gpu::ReturnOp returnOp) {
   raw_ostream& os = emitter.ostream();
   os << "return";
   switch (returnOp.getNumOperands()) {
      case 0:
         return success();
      case 1:
         os << " " << emitter.getOrCreateName(returnOp.getOperand(0));
         return success(emitter.hasValueInScope(returnOp.getOperand(0)));
      default:
         os << " {";
         if (failed(emitter.emitOperandsAndAttributes(*returnOp.getOperation())))
            return failure();
         os << "}";
         return success();
   }
}
LogicalResult printOperation(CppEmitter& emitter, gpu::BarrierOp barrierOp) {
   raw_ostream& os = emitter.ostream();
   os << "__syncthreads()";
   return success();
}
LogicalResult printOperation(CppEmitter& emitter, gpu::LaneIdOp barrierOp) {
   if (emitter.emitAssignPrefix(*barrierOp.getOperation()).failed())
      return failure();
   raw_ostream& os = emitter.ostream();
   os << "threadIdx.x% warpSize";
   return success();
}
} // namespace

CppEmitter::CppEmitter(raw_ostream& os, bool declareVariablesAtTop, bool leaveFunctionsUnresolved)
   : os(os), declareVariablesAtTop(declareVariablesAtTop), leaveFunctionsUnresolved(leaveFunctionsUnresolved) {
   valueInScopeCount.push(0);
   labelInScopeCount.push(0);
   util::FunctionHelper::visitAllFunctions([&](std::string s, void* ptr) {
      symbolMap.insert({s, ptr});
   });
   lingodb::execution::visitBareFunctions([&](std::string s, void* ptr) {
      symbolMap.insert({s, ptr});
   });
}

/// Return the existing or a new name for a Value.
StringRef CppEmitter::getOrCreateName(Value val) {
   if (!valueMapper.count(val))
      valueMapper.insert(val, formatv("v{0}", ++valueInScopeCount.top()));
   return *valueMapper.begin(val);
}
std::string CppEmitter::getVariableName() {
   return formatv("v{0}", ++valueInScopeCount.top());
}

/// Return the existing or a new label for a Block.
StringRef CppEmitter::getOrCreateName(Block& block) {
   if (!blockMapper.count(&block))
      blockMapper.insert(&block, formatv("label{0}", ++labelInScopeCount.top()));
   return *blockMapper.begin(&block);
}

bool CppEmitter::shouldMapToUnsigned(IntegerType::SignednessSemantics val) {
   switch (val) {
      case IntegerType::Signless:
         return false;
      case IntegerType::Signed:
         return false;
      case IntegerType::Unsigned:
         return true;
   }
   llvm_unreachable("Unexpected IntegerType::SignednessSemantics");
}

bool CppEmitter::hasValueInScope(Value val) { return valueMapper.count(val); }

bool CppEmitter::hasBlockLabel(Block& block) {
   return blockMapper.count(&block);
}

LogicalResult CppEmitter::emitAttribute(Location loc, Attribute attr) {
   auto printInt = [&](const APInt& val, bool isUnsigned) {
      if (val.getBitWidth() == 1) {
         if (val.getBoolValue())
            os << "true";
         else
            os << "false";
      } else if (val.getBitWidth() == 128) {
         auto low = val.getLoBits(64).getLimitedValue();
         auto high = val.getHiBits(64).getLimitedValue();
         os << "(static_cast<__int128>(" << high << ")<<64)|static_cast<__int128>("
            << low << "ull)";
      } else {
         SmallString<128> strValue;
         val.toString(strValue, 10, !isUnsigned, true);
         os << strValue;
      }
   };

   auto printFloat = [&](const APFloat& val) {
      if (val.isFinite()) {
         SmallString<128> strValue;
         // Use default values of toString except don't truncate zeros.
         val.toString(strValue, 0, 0, false);
         switch (llvm::APFloatBase::SemanticsToEnum(val.getSemantics())) {
            case llvm::APFloatBase::S_IEEEsingle:
               os << "(float)";
               break;
            case llvm::APFloatBase::S_IEEEdouble:
               os << "(double)";
               break;
            default:
               break;
         };
         os << strValue;
      } else if (val.isNaN()) {
         os << "NAN";
      } else if (val.isInfinity()) {
         if (val.isNegative())
            os << "-";
         os << "INFINITY";
      }
   };

   // Print floating point attributes.
   if (auto fAttr = mlir::dyn_cast<FloatAttr>(attr)) {
      printFloat(fAttr.getValue());
      return success();
   }
   if (auto dense = mlir::dyn_cast<DenseFPElementsAttr>(attr)) {
      os << '{';
      interleaveComma(dense, os, [&](const APFloat& val) { printFloat(val); });
      os << '}';
      return success();
   }

   // Print integer attributes.
   if (auto iAttr = mlir::dyn_cast<IntegerAttr>(attr)) {
      if (auto iType = mlir::dyn_cast<IntegerType>(iAttr.getType())) {
         printInt(iAttr.getValue(), shouldMapToUnsigned(iType.getSignedness()));
         return success();
      }
      if (auto iType = mlir::dyn_cast<IndexType>(iAttr.getType())) {
         printInt(iAttr.getValue(), false);
         return success();
      }
   }
   if (auto dense = mlir::dyn_cast<DenseIntElementsAttr>(attr)) {
      if (auto iType = mlir::dyn_cast<IntegerType>(mlir::cast<TensorType>(dense.getType()).getElementType())) {
         os << '{';
         interleaveComma(dense, os, [&](const APInt& val) {
            printInt(val, shouldMapToUnsigned(iType.getSignedness()));
         });
         os << '}';
         return success();
      }
      if (auto iType = mlir::dyn_cast<IndexType>(mlir::cast<TensorType>(dense.getType()).getElementType())) {
         os << '{';
         interleaveComma(dense, os,
                         [&](const APInt& val) { printInt(val, false); });
         os << '}';
         return success();
      }
   }

   // Print symbolic reference attributes.
   if (auto sAttr = mlir::dyn_cast<SymbolRefAttr>(attr)) {
      if (sAttr.getNestedReferences().size() > 1)
         return emitError(loc, "attribute has more than 1 nested reference");
      os << sAttr.getRootReference().getValue();
      return success();
   }

   // Print type attributes.
   if (auto type = mlir::dyn_cast<TypeAttr>(attr))
      return emitType(loc, type.getValue());

   return emitError(loc, "cannot emit attribute: ") << attr;
}

LogicalResult CppEmitter::emitOperands(Operation& op) {
   auto emitOperandName = [&](Value result) -> LogicalResult {
      if (!hasValueInScope(result))
         return op.emitOpError() << "operand value not in scope";
      os << getOrCreateName(result);
      return success();
   };
   return interleaveCommaWithError(op.getOperands(), os, emitOperandName);
}

LogicalResult
CppEmitter::emitOperandsAndAttributes(Operation& op,
                                      ArrayRef<StringRef>
                                         exclude) {
   if (failed(emitOperands(op)))
      return failure();
   // Insert comma in between operands and non-filtered attributes if needed.
   if (op.getNumOperands() > 0) {
      for (NamedAttribute attr : op.getAttrs()) {
         if (!llvm::is_contained(exclude, attr.getName().strref())) {
            os << ", ";
            break;
         }
      }
   }
   // Emit attributes.
   auto emitNamedAttribute = [&](NamedAttribute attr) -> LogicalResult {
      if (llvm::is_contained(exclude, attr.getName().strref()))
         return success();
      os << "/* " << attr.getName().getValue() << " */";
      if (failed(emitAttribute(op.getLoc(), attr.getValue())))
         return failure();
      return success();
   };
   return interleaveCommaWithError(op.getAttrs(), os, emitNamedAttribute);
}

LogicalResult CppEmitter::emitVariableAssignment(OpResult result) {
   if (!hasValueInScope(result)) {
      return result.getDefiningOp()->emitOpError(
         "result variable for the operation has not been declared");
   }
   os << getOrCreateName(result) << " = ";
   return success();
}

LogicalResult CppEmitter::emitVariableDeclaration(OpResult result,
                                                  bool trailingSemicolon) {
   if (hasValueInScope(result)) {
      return result.getDefiningOp()->emitError(
         "result variable for the operation already declared");
   }
   if (failed(emitType(result.getOwner()->getLoc(), result.getType())))
      return failure();
   os << " " << getOrCreateName(result);
   if (trailingSemicolon)
      os << ";\n";
   return success();
}

LogicalResult CppEmitter::emitAssignPrefix(Operation& op) {
   switch (op.getNumResults()) {
      case 0:
         break;
      case 1: {
         OpResult result = op.getResult(0);
         if (shouldDeclareVariablesAtTop()) {
            if (failed(emitVariableAssignment(result)))
               return failure();
         } else {
            if (failed(emitVariableDeclaration(result, /*trailingSemicolon=*/false)))
               return failure();
            os << " = ";
         }
         break;
      }
      default:
         if (!shouldDeclareVariablesAtTop()) {
            for (OpResult result : op.getResults()) {
               if (failed(emitVariableDeclaration(result, /*trailingSemicolon=*/true)))
                  return failure();
            }
         }
         os << "std::tie(";
         interleaveComma(op.getResults(), os,
                         [&](Value result) { os << getOrCreateName(result); });
         os << ") = ";
   }
   return success();
}

LogicalResult CppEmitter::emitLabel(Block& block) {
   if (!hasBlockLabel(block))
      return block.getParentOp()->emitError("label for block not found");
   // FIXME: Add feature in `raw_indented_ostream` to ignore indent for block
   // label instead of using `getOStream`.
   os.getOStream() << getOrCreateName(block) << ":\n";
   return success();
}
#define ArithmeticPrinter(Op, Type) .Case<arith::Op>([&](mlir::Operation* op) { return printArithmeticOperation(*this, op, ArithmeticCOperation::Type); })
LogicalResult CppEmitter::emitOperation(Operation& op, bool trailingSemicolon) {
   os << "/*";
   op.getName().print(os);
   os << "    ";
   op.getLoc().print(os);
   os << "*/\n";
   LogicalResult status =
      llvm::TypeSwitch<Operation*, LogicalResult>(&op)
         // Builtin ops.
         .Case<ModuleOp>([&](auto op) { return printOperation(*this, op); })
         // CF ops.
         //.Case<cf::BranchOp, cf::CondBranchOp>(
         //   [&](auto op) { return printOperation(*this, op); })
         // Func ops.
         .Case<func::CallOp, func::ConstantOp, func::FuncOp, func::ReturnOp>(
            [&](auto op) { return printOperation(*this, op); })
         // SCF ops.
         .Case<scf::ForOp, scf::WhileOp, scf::IfOp, scf::YieldOp>(
            [&](auto op) { return printOperation(*this, op); })
         // Arithmetic ops.
         .Case<arith::ConstantOp>(
            [&](auto op) { return printOperation(*this, op); })
      // clang-format off
            ArithmeticPrinter(AddFOp, ADD)
            ArithmeticPrinter(AddIOp, ADD)
            ArithmeticPrinter(AndIOp, AND)
            ArithmeticPrinter(CeilDivSIOp, CEIL_DIV)
            ArithmeticPrinter(CeilDivUIOp, CEIL_DIV)
            ArithmeticPrinter(DivFOp, DIVIDE)
            ArithmeticPrinter(DivSIOp, DIVIDE)
            ArithmeticPrinter(DivUIOp, DIVIDE)
            ArithmeticPrinter(FloorDivSIOp, FLOOR_DIV)
            ArithmeticPrinter(MaximumFOp, MAX)
            ArithmeticPrinter(MaxNumFOp, MAX)
            ArithmeticPrinter(MaxSIOp, MAX)
            ArithmeticPrinter(MaxUIOp, MAX_U)
            ArithmeticPrinter(MinimumFOp, MIN)
            ArithmeticPrinter(MinNumFOp, MIN)
            ArithmeticPrinter(MinSIOp, MIN)
            ArithmeticPrinter(MinUIOp, MIN_U)
            ArithmeticPrinter(MulFOp, MULTIPLY)
            ArithmeticPrinter(MulIOp, MULTIPLY)
            ArithmeticPrinter(NegFOp, NEGATE)
            ArithmeticPrinter(OrIOp, OR)
            ArithmeticPrinter(XOrIOp, XOR)
            ArithmeticPrinter(SelectOp, TERNARY_OP)
            ArithmeticPrinter(RemFOp, FMOD)
            ArithmeticPrinter(RemUIOp, MODULO_U)
            ArithmeticPrinter(RemSIOp, MODULO)
            ArithmeticPrinter(ShLIOp, SHIFT_LEFT)
            ArithmeticPrinter(ShRSIOp, SHIFT_RIGHT)
            ArithmeticPrinter(ShRUIOp, SHIFT_RIGHT_U)
            ArithmeticPrinter(SubIOp, SUBTRACT)
            ArithmeticPrinter(SubFOp, SUBTRACT)
         // clang-format on
         .Case<arith::BitcastOp>(
            [&](auto op) {
               std::string type;
               if (failed(typeToString(op.getLoc(), op.getType(), type)))
                  return failure();
               return printStandardOperation(*this, op, [&](auto& os) { os << "std::bit_cast<" << type << ">(" << this->getOrCreateName(op.getIn()) << ")"; });
            })

         .Case<arith::IndexCastOp, arith::IndexCastUIOp, arith::SIToFPOp, arith::UIToFPOp, arith::FPToSIOp, arith::TruncIOp, arith::TruncFOp, arith::ExtSIOp, arith::ExtUIOp, arith::ExtFOp>([&](mlir::Operation* op) { return printSimpleCast(*this, op); })
         .Case<arith::CmpIOp>([&](auto op) {
            switch (op.getPredicate()) {
               case arith::CmpIPredicate::eq:
                  return printArithmeticOperation(*this, op, ArithmeticCOperation::COMPARE_EQUALS);
               case arith::CmpIPredicate::ne:
                  return printArithmeticOperation(*this, op, ArithmeticCOperation::COMPARE_NOT_EQUALS);
               case arith::CmpIPredicate::slt:
                  return printArithmeticOperation(*this, op, ArithmeticCOperation::COMPARE_LESS);
               case arith::CmpIPredicate::ult:
                  return printArithmeticOperation(*this, op, ArithmeticCOperation::COMPARE_LESS_U);
               case arith::CmpIPredicate::sle:
                  return printArithmeticOperation(*this, op, ArithmeticCOperation::COMPARE_LESS_EQ);
               case arith::CmpIPredicate::ule:
                  return printArithmeticOperation(*this, op, ArithmeticCOperation::COMPARE_LESS_EQ_U);
               case arith::CmpIPredicate::sgt:
                  return printArithmeticOperation(*this, op, ArithmeticCOperation::COMPARE_GREATER);
               case arith::CmpIPredicate::ugt:
                  return printArithmeticOperation(*this, op, ArithmeticCOperation::COMPARE_GREATER_U);
               case arith::CmpIPredicate::sge:
                  return printArithmeticOperation(*this, op, ArithmeticCOperation::COMPARE_GREATER_EQ);
               case arith::CmpIPredicate::uge:
                  return printArithmeticOperation(*this, op, ArithmeticCOperation::COMPARE_GREATER_EQ_U);
            }
         })
         .Case<arith::CmpFOp>([&](auto op) {
            switch (op.getPredicate()) {
               case arith::CmpFPredicate::OEQ:
               case arith::CmpFPredicate::UEQ:
                  return printArithmeticOperation(*this, op, ArithmeticCOperation::COMPARE_EQUALS);
               case arith::CmpFPredicate::ONE:
               case arith::CmpFPredicate::UNE:
                  return printArithmeticOperation(*this, op, ArithmeticCOperation::COMPARE_NOT_EQUALS);
               case arith::CmpFPredicate::OLT:
               case arith::CmpFPredicate::ULT:
                  return printArithmeticOperation(*this, op, ArithmeticCOperation::COMPARE_LESS);
               case arith::CmpFPredicate::OLE:
               case arith::CmpFPredicate::ULE:
                  return printArithmeticOperation(*this, op, ArithmeticCOperation::COMPARE_LESS_EQ);
               case arith::CmpFPredicate::OGT:
               case arith::CmpFPredicate::UGT:
                  return printArithmeticOperation(*this, op, ArithmeticCOperation::COMPARE_GREATER);
               case arith::CmpFPredicate::OGE:
               case arith::CmpFPredicate::UGE:
                  return printArithmeticOperation(*this, op, ArithmeticCOperation::COMPARE_GREATER_EQ);
               default:
                  return failure();
            }
         })
         // SCF ops.
         .Case<util::GenericMemrefCastOp, util::TupleElementPtrOp, util::ArrayElementPtrOp, util::SetBitConstOp, util::IsBitSetConstOp, util::LoadOp, util::StoreOp, util::LoadElementOp, util::StoreElementOp, util::AllocOp, util::AllocaOp, util::CreateConstVarLen, util::UndefOp, util::BufferCastOp, util::BufferCreateOp, util::DeAllocOp, util::InvalidRefOp, util::IsRefValidOp, util::SizeOfOp, util::PackOp, util::UnPackOp, util::CreateVarLen, util::Hash64, util::HashCombine, util::HashVarLen, util::PtrTagMatches, util::UnTagPtr, util::BufferGetRef, util::BufferGetElementRef, util::BufferGetLen, util::VarLenCmp, util::VarLenCmpSimple, util::VarLenGetLen, util::GetTupleOp, util::VarLenTryCheapHash, util::VarLenInvalid, util::VarLenIsInvalid>(
            [&](auto op) { return printOperation(*this, op); })
         .Case<util::ToMemrefOp, memref::AtomicRMWOp>(
            [&](auto op) { return printOperation(*this, op); })
         .Case<gpu::GPUModuleOp, gpu::GPUFuncOp, gpu::GlobalIdOp, gpu::BlockDimOp, gpu::ThreadIdOp, gpu::GridDimOp, gpu::BlockIdOp, gpu::LaunchFuncOp, gpu::ReturnOp, gpu::BarrierOp, gpu::LaneIdOp>(
            [&](auto op) { return printOperation(*this, op); })
         .Case<UnrealizedConversionCastOp>(
            [&](auto op) { return printOperation(*this, op); })
         .Default([&](Operation*) {
            return op.emitOpError("unable to find printer for op");
         });

   if (failed(status))
      return failure();
   os << (trailingSemicolon ? ";\n" : "\n");
   return success();
}
LogicalResult CppEmitter::typeToString(Location loc, Type type, std::string& string) {
   llvm::raw_string_ostream sstream(string);
   if (emitType(loc, type, sstream).failed())
      return failure();
   return success();
}
LogicalResult CppEmitter::emitType(Location loc, Type type, llvm::raw_ostream& os) {
   if (auto iType = mlir::dyn_cast<IntegerType>(type)) {
      auto width = iType.getWidth();
      if (width == 24) {
         width = 32;
      }
      if (width == 40 || width == 48 || width == 56) {
         width = 64;
      }
      switch (width) {
         case 1:
            return (os << "bool"), success();
         case 8:
         case 16:
         case 32:
         case 64:
            if (shouldMapToUnsigned(iType.getSignedness()))
               return (os << "uint" << width << "_t"), success();
            else
               return (os << "int" << width << "_t"), success();
         case 128:
            return (os << "__int128"), success();
         default:
            return emitError(loc, "cannot emit integer type ") << type;
      }
   }
   if (auto fType = mlir::dyn_cast<FloatType>(type)) {
      switch (fType.getWidth()) {
         case 32:
            return (os << "float"), success();
         case 64:
            return (os << "double"), success();
         default:
            return emitError(loc, "cannot emit float type ") << type;
      }
   }
   if (auto iType = mlir::dyn_cast<IndexType>(type))
      return (os << "size_t"), success();
   if (auto tType = mlir::dyn_cast<TensorType>(type)) {
      if (!tType.hasRank())
         return emitError(loc, "cannot emit unranked tensor type");
      if (!tType.hasStaticShape())
         return emitError(loc, "cannot emit tensor type with non static shape");
      os << "Tensor<";
      if (failed(emitType(loc, tType.getElementType(), os)))
         return failure();
      auto shape = tType.getShape();
      for (auto dimSize : shape) {
         os << ", ";
         os << dimSize;
      }
      os << ">";
      return success();
   }
   if (auto tType = mlir::dyn_cast<TupleType>(type))
      return emitTupleType(loc, tType.getTypes(), os);
   if (auto funcType = mlir::dyn_cast<FunctionType>(type)) {
      os << "std::add_pointer<";
      if (failed(emitTypes(loc, funcType.getResults(), os)))
         return failure();

      os << "(";
      bool first = true;
      for (auto t : funcType.getInputs()) {
         if (first) {
            first = false;
         } else {
            os << ", ";
         }
         if (failed(emitType(loc, t, os)))
            return failure();
      }

      os << ")>::type";
      return success();
   }
   if (auto pType = mlir::dyn_cast<util::RefType>(type)) {
      if (failed(emitType(loc, pType.getElementType(), os)))
         return failure();
      os << "*";
      return success();
   }
   if (auto memrefType = mlir::dyn_cast<mlir::MemRefType>(type)) {
      if (failed(emitType(loc, memrefType.getElementType(), os)))
         return failure();
      os << "*";
      return success();
   }
   if (auto vLType = mlir::dyn_cast<util::VarLen32Type>(type)) {
      os << "runtime::VarLen32";
      return success();
   }
   if (auto bufType = mlir::dyn_cast<util::BufferType>(type)) {
      os << "runtime::Buffer";
      return success();
   }
   if (auto llvmPtype = mlir::dyn_cast<mlir::LLVM::LLVMPointerType>(type)) {
      os << "void*";
      return success();
   }
   if (auto cudaStreamType = mlir::dyn_cast<mlir::gpu::AsyncTokenType>(type)) {
      os << "cudaStream_t";
      return success();
   }
   return emitError(loc, "cannot emit type ") << type;
}

LogicalResult CppEmitter::emitTypes(Location loc, ArrayRef<Type> types, llvm::raw_ostream& os) {
   switch (types.size()) {
      case 0:
         os << "void";
         return success();
      case 1:
         return emitType(loc, types.front(), os);
      default:
         return emitTupleType(loc, types, os);
   }
}

LogicalResult CppEmitter::emitTupleType(Location loc, ArrayRef<Type> types,
                                        llvm::raw_ostream& os) {
   std::string structName = "tuple";
   for (size_t i = 0; i < types.size(); i++) {
      std::string typeStr;
      llvm::raw_string_ostream sstream(typeStr);
      if (emitType(loc, types[i], sstream).failed())
         return failure();
      structName += "__" + typeStr;
   }
   std::regex toReplace("\\*");
   std::regex toReplace2("::");

   structName = std::regex_replace(structName, toReplace, "ptr");
   structName = std::regex_replace(structName, toReplace2, "_");

   os << structName;
   if (cachedStructs.count(structName) == 0) {
      llvm::raw_string_ostream sstream(structDefs);

      sstream << "struct " << structName << " {";
      for (size_t i = 0; i < types.size(); i++) {
         if (emitType(loc, types[i], sstream).failed())
            return failure();
         sstream << " t" << i << ";";
      }
      sstream << "};\n";
      cachedStructs.insert(structName);
   }

   return success();
}

LogicalResult lingodb::execution::emitC(Operation* op, raw_ostream& os, bool declareVariablesAtTop, bool leaveFunctionsUnresolved) {
   std::string resultingCpp;
   llvm::raw_string_ostream sstream(resultingCpp);
   CppEmitter emitter(sstream, declareVariablesAtTop, leaveFunctionsUnresolved);
   if (emitter.emitOperation(*op, /*trailingSemicolon=*/false).failed()) {
      return failure();
   }
   resultingCpp = emitter.getStructDefs() + resultingCpp;
   os << resultingCpp;
   return success();
}