//emits C code for a MLIR module containing operations of the func, arith, scf, and util dialects

// Derived from https://github.com/llvm/llvm-project/blob/56470b72f1fc1727d5ee87e2fed96e7dad286230/mlir/lib/Target/Cpp/TranslateToCpp.cpp
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#include "lingodb/compiler/Dialect/util/FunctionHelper.h"
#include "lingodb/compiler/Dialect/util/UtilOps.h"
#include "lingodb/compiler/runtime/GPU/METAL/MetalKernelLaunch.h"
#include "lingodb/execution/MetalCBackend.h"
#include "lingodb/runtime/GPU/METAL/PreAggregationHashTable.h"
#include "lingodb/runtime/GPU/METAL/Sort.h"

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
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/FormatVariadic.h"

#include <iomanip>
#include <mlir/Dialect/LLVMIR/LLVMTypes.h.inc>
#include <regex>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace mlir;
using llvm::formatv;
namespace {

using namespace lingodb::compiler::dialect;
namespace rt = lingodb::compiler::runtime;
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
   explicit CppEmitter(raw_ostream& hostOs, raw_ostream& deviceOs, bool declareVariablesAtTop, bool leaveFunctionsUnresolved);

   /// Emits attribute or returns failure.
   LogicalResult emitAttribute(Location loc, Attribute attr);

   /// Emits operation 'op' with/without training semicolon or returns failure.
   LogicalResult emitOperation(Operation& op, bool trailingSemicolon);
   LogicalResult typeToString(Location loc, Type type, std::string& string);

   /// Emits type 'type' or returns failure.
   LogicalResult emitType(Location loc, Type type, llvm::raw_ostream& os);
   LogicalResult emitType(Location loc, Type type) {
      return emitType(loc, type, ostream());
   }

   /// Emits array of types as a std::tuple of the emitted types.
   /// - emits void for an empty array;
   /// - emits the type of the only element for arrays of size one;
   /// - emits a std::tuple otherwise;
   LogicalResult emitTypes(Location loc, ArrayRef<Type> types,
                           llvm::raw_ostream& os);
   LogicalResult emitTypes(Location loc, ArrayRef<Type> types) {
      return emitTypes(loc, types, ostream());
   }

   /// Emits array of types as a std::tuple of the emitted types independently of
   /// the array size.
   LogicalResult emitTupleType(Location loc, ArrayRef<Type> types,
                               llvm::raw_ostream& os);
   LogicalResult emitTupleType(Location loc, ArrayRef<Type> types) {
      return emitTupleType(loc, types, ostream());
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
   raw_indented_ostream& ostream() { return inDeviceContext ? deviceOs : hostOs; };

   /// Returns if all variables for op results and basic block arguments need to
   /// be declared at the beginning of a function.
   bool shouldDeclareVariablesAtTop() { return declareVariablesAtTop; };
   bool shouldLeaveFunctionsUnresolved() { return leaveFunctionsUnresolved; }
   std::string& getStructDefs() { return inDeviceContext ? deviceStructDefs : hostStructDefs; }
   std::string& getHostStructDefs() { return hostStructDefs; }
   std::string& getDeviceStructDefs() { return deviceStructDefs; }

   bool inDeviceContext = false;
   // The address space device code prints pointer types in. "threadgroup" while printing what is
   // marked kThreadgroupPointersAttr: a comparator for rows in threadgroup memory, a variable holding
   // one, and the runtime parameters taking one.
   const char* pointerAddressSpace = "device";

   // Tracks function names whose definitions have already been emitted,
   // to avoid duplicate definitions across multiple GPU modules.
   std::unordered_set<std::string> emittedFunctions;

   // util.alloca support on device (MSL has no alloca): the kernel emitter
   // pre-walks the body, assigns each static alloca a fixed byte offset into a
   // per-thread slice of device-heap scratch (__mtl_allocaSlice), and records
   // the offsets here (as sizeof-expression strings, 16B-rounded per slot).
   // Cleared per kernel; empty map when the kernel has no static allocas.
   llvm::DenseMap<mlir::Operation*, std::string> deviceAllocaOffsets;

   // Device string literals > 12 bytes, materialized as program-scope
   // `constant` byte arrays (MSL has no string literals): literal content ->
   // emitted symbol name. Filled by printOperation(gpu::GPUModuleOp) before the
   // module's functions are printed; read by the CreateConstVarLen emission.
   std::map<std::string, std::string> deviceStringLiterals;

   private:
   using ValueMapper = llvm::ScopedHashTable<Value, std::string>;
   using BlockMapper = llvm::ScopedHashTable<Block*, std::string>;

   /// Output stream to emit to.
   raw_indented_ostream hostOs;
   raw_indented_ostream deviceOs;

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
   std::string hostStructDefs;
   std::string deviceStructDefs;
   std::unordered_set<std::string> hostCachedStructs;
   std::unordered_set<std::string> deviceCachedStructs;
};

// Marks what device code prints with threadgroup pointers (see CppEmitter::pointerAddressSpace); set
// by the SubOp lowering (GpuRowSort.h) on comparators for rows in threadgroup memory and on the
// runtime parameters taking them.
constexpr llvm::StringLiteral kThreadgroupPointersAttr = "metal.threadgroup_pointers";
struct PointerAddressSpaceScope {
   CppEmitter& emitter;
   const char* saved;
   PointerAddressSpaceScope(CppEmitter& emitter, bool threadgroup) : emitter(emitter), saved(emitter.pointerAddressSpace) {
      if (threadgroup) emitter.pointerAddressSpace = "threadgroup";
   }
   ~PointerAddressSpaceScope() { emitter.pointerAddressSpace = saved; }
};
bool isThreadgroupPointerFunction(Operation* op, FlatSymbolRefAttr symbol) {
   auto fn = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(op, symbol);
   return fn && fn->hasAttr(kThreadgroupPointersAttr);
}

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
LogicalResult printStandardOperation(CppEmitter& emitter, mlir::Operation* op, const std::function<void(raw_ostream&)>& fn) {
   if (op->getNumResults() != 1) {
      return failure();
   }
   raw_ostream& os = emitter.ostream();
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
// A fixed-size alloca at a device function's entry whose only users load or store THROUGH it
// can be an ordinary `thread` variable, i.e. a register -- MSL's real counterpart of a CUDA stack
// slot. Anything else (passed to a call, cast, offset) keeps the device-scratch slot, since a
// thread-space pointer cannot flow where a device pointer is expected.
static bool isThreadPrivateAlloca(util::AllocaOp op) {
   if (op.getSize()) return false;
   auto* parentRegion = op->getParentRegion();
   if (!parentRegion || !parentRegion->getParentOp() || !mlir::isa<mlir::FunctionOpInterface>(parentRegion->getParentOp()) || op->getBlock() != &parentRegion->front()) return false;
   for (mlir::OpOperand& use : op->getUses()) {
      mlir::Operation* user = use.getOwner();
      if (auto load = mlir::dyn_cast<util::LoadOp>(user)) {
         if (load.getRef() == op.getResult()) continue;
      } else if (auto store = mlir::dyn_cast<util::StoreOp>(user)) {
         if (store.getRef() == op.getResult() && store.getVal() != op.getResult()) continue;
      } else if (auto load = mlir::dyn_cast<util::LoadElementOp>(user)) {
         if (load.getRef() == op.getResult()) continue;
      } else if (auto store = mlir::dyn_cast<util::StoreElementOp>(user)) {
         if (store.getRef() == op.getResult() && store.getVal() != op.getResult()) continue;
      }
      return false;
   }
   return true;
}
LogicalResult printOperation(CppEmitter& emitter, util::AllocaOp op) {
   std::string baseType;
   if (failed(emitter.typeToString(op->getLoc(), op.getType().getElementType(), baseType))) {
      return failure();
   }
   if (emitter.inDeviceContext && !emitter.shouldDeclareVariablesAtTop() && isThreadPrivateAlloca(op)) {
      auto name = emitter.getOrCreateName(op.getResult());
      emitter.ostream() << "thread " << baseType << " " << name << "_storage;\n";
      emitter.ostream() << "thread " << baseType << "* " << name << " = &" << name << "_storage";
      return success();
   }
   if (emitter.inDeviceContext) {
      // MSL has no alloca. Static allocas got a per-thread device-scratch offset
      // assigned by the kernel prologue (deviceAllocaOffsets); dynamic ones fall
      // back to a per-call device-heap bump (the heap resets per query, so a
      // dynamic alloca in a hot loop would leak scratch — none are emitted today).
      auto it = emitter.deviceAllocaOffsets.find(op.getOperation());
      if (it != emitter.deviceAllocaOffsets.end()) {
         return printStandardOperation(emitter, op, [&](auto& os) { os << "(device " << baseType << "*)(__mtl_allocaSlice + (" << it->second << "))"; });
      }
      if (op.getSize()) {
         return printStandardOperation(emitter, op, [&](auto& os) { os << "(device " << baseType << "*) _mlir_ciface_deviceHeapAlloc(reinterpret_cast<device int8_t*>(__mtl_heap), (int64_t)(sizeof(" << baseType << ")*" << emitter.getOrCreateName(op.getSize()) << "))"; });
      }
      return printStandardOperation(emitter, op, [&](auto& os) { os << "(device " << baseType << "*) _mlir_ciface_deviceHeapAlloc(reinterpret_cast<device int8_t*>(__mtl_heap), (int64_t)sizeof(" << baseType << "))"; });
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
static std::string escapeQuotes(std::string s) {
   std::stringstream sstream;
   sstream << std::quoted(s);
   auto quoteEscaped = sstream.str().substr(1, sstream.str().length() - 2);
   auto nlEscaped = std::regex_replace(quoteEscaped, std::regex("\n"), "\\n");
   return nlEscaped;
}
LogicalResult printOperation(CppEmitter& emitter, util::DeAllocOp op) {
   emitter.ostream() << "free(" << emitter.getOrCreateName(op.getRef()) << ")";
   return mlir::success();
}
LogicalResult printOperation(CppEmitter& emitter, util::CreateConstVarLen op) {
   if (emitter.inDeviceContext) {
      // MSL has no string literals. Short strings (<= 12 bytes) are fully inline in
      // VarLen32 — emit the normalized {len, first4, last8} fields as integers (same
      // normalization as the VarLen32 constructors: bytes = concat(first4, last8),
      // zero-padded). Longer literals reference the program-scope `constant` byte
      // array collected by printOperation(gpu::GPUModuleOp); the (constant uint8_t*,
      // len) constructor stores the address with storage tag 1 (= constant space).
      auto s = op.getStr().str();
      if (s.size() <= 12) {
         uint64_t first4 = 0, last8 = 0;
         for (size_t i = 0; i < s.size() && i < 4; i++)
            first4 |= static_cast<uint64_t>(static_cast<uint8_t>(s[i])) << (8 * i);
         for (size_t i = 4; i < s.size(); i++)
            last8 |= static_cast<uint64_t>(static_cast<uint8_t>(s[i])) << (8 * (i - 4));
         return printStandardOperation(emitter, op, [&](auto& os) {
            os << "runtime::VarLen32(" << s.size() << "u, " << first4 << "u, " << last8 << "ull)";
         });
      }
      auto it = emitter.deviceStringLiterals.find(s);
      assert(it != emitter.deviceStringLiterals.end() && "device string literal not collected");
      return printStandardOperation(emitter, op, [&](auto& os) {
         os << "runtime::VarLen32(" << it->second << ", " << s.size() << "u)";
      });
   }
   return printStandardOperation(emitter, op, [&](auto& os) { os << "runtime::VarLen32{reinterpret_cast<const uint8_t*>(\"" << escapeQuotes(op.getStr().str()) << "\"), " << op.getStr().size() << "}"; });
}
LogicalResult printOperation(CppEmitter& emitter, util::PackOp op) {
   return printStandardOperation(emitter, op, [&](auto& os) {
      os << "{";
      for (size_t i = 0; i < op.getOperands().size(); i++) {
         os << emitter.getOrCreateName(op->getOperand(i)) << (i == op.getOperands().size() - 1 ? "}" : ", ");
      }
   });
}
LogicalResult printOperation(CppEmitter& emitter, util::TupleElementPtrOp op) {
   return printStandardOperation(emitter, op, [&](auto& os) { os << "&" << emitter.getOrCreateName(op.getRef()) << "->t" << op.getIdx(); });
}
LogicalResult printOperation(CppEmitter& emitter, util::GetTupleOp op) {
   return printStandardOperation(emitter, op, [&](auto& os) { os << emitter.getOrCreateName(op.getTuple()) << ".t" << op.getOffset(); });
}
LogicalResult printOperation(CppEmitter& emitter, util::CreateVarLen op) {
   if (emitter.inDeviceContext) {
      // The ref is a device pointer (Arrow column data in the shared heap); the cast
      // must carry the address space in MSL.
      return printStandardOperation(emitter, op, [&](auto& os) { os << "runtime::VarLen32{reinterpret_cast<device const uint8_t*>(" << emitter.getOrCreateName(op.getRef()) << "), (uint32_t) " << emitter.getOrCreateName(op.getLen()) << "}"; });
   }
   return printStandardOperation(emitter, op, [&](auto& os) { os << "runtime::VarLen32{reinterpret_cast<uint8_t*>(" << emitter.getOrCreateName(op.getRef()) << "), (uint32_t) " << emitter.getOrCreateName(op.getLen()) << "}"; });
}
LogicalResult printOperation(CppEmitter& emitter, util::ToMemrefOp op) {
   return printStandardOperation(emitter, op, [&](auto& os) { os << emitter.getOrCreateName(op.getRef()); });
}
LogicalResult printOperation(CppEmitter& emitter, memref::AtomicRMWOp op) {
   assert(op.getKind() == mlir::arith::AtomicRMWKind::addf || op.getKind() == mlir::arith::AtomicRMWKind::addi || op.getKind() == mlir::arith::AtomicRMWKind::ori);
   if (emitter.inDeviceContext) {
      // Device (MSL) has no std::atomic_ref. The memref operand is already a raw
      // `device T*` (see ToMemrefOp / rank-0 MemRefType emission); reinterpret it as
      // the matching Metal atomic type and issue a relaxed fetch. Used by the
      // lock-free single-member pre-aggregation combine (see the METAL_GPU_ENABLED
      // branch in ReduceOpLowering) -- Metal simdgroups have no independent forward
      // progress, so a lock-based combine serializes; a lock-free atomic has no holder
      // and every lane makes progress. Float atomics require Metal 3 (Apple Silicon).
      auto elemType = op.getValue().getType();
      const char* atomicType = nullptr;
      if (elemType.isF32())
         atomicType = "atomic_float";
      else if (elemType.isInteger(32))
         atomicType = "atomic_int";
      assert(atomicType && "unsupported atomic element type for Metal device combine");
      const char* fetchFn = (op.getKind() == mlir::arith::AtomicRMWKind::ori) ? "atomic_fetch_or_explicit" : "atomic_fetch_add_explicit";
      return printStandardOperation(emitter, op, [&](auto& os) {
         os << fetchFn << "(reinterpret_cast<device " << atomicType << "*>("
            << emitter.getOrCreateName(op.getMemref()) << "), "
            << emitter.getOrCreateName(op.getValue()) << ", memory_order_relaxed)";
      });
   }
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
   if (emitter.inDeviceContext)
      // The operands are emitted locals (thread address space).
      os << "= *reinterpret_cast<thread Int128Metal*>(&" << left << ") ==*reinterpret_cast<thread Int128Metal*>(&" << right << ");\n";
   else
      os << "= *reinterpret_cast<__int128*>(&" << left << ") ==*reinterpret_cast<__int128*>(&" << right << ");\n";

   if (failed(emitter.emitVariableDeclaration(op->getResult(1), false))) {
      return failure();
   }
   os << "= " << left << ".getLen()>12 && " << left << ".getLen()==" << right << ".getLen() &&" << left << ".first4==" << right << ".first4";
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
   if (emitter.inDeviceContext)
      // MSL: casts need an explicit address space; the operand is an emitted local.
      os << "= hash_combine(hash_64(reinterpret_cast<thread size_t*>(&" << input << ")[0]), hash_64(reinterpret_cast<thread size_t*>(&" << input << ")[1]))";
   else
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
// A pointer derived (through element/array addressing and casts) from a cast the lowering marked
// `device_coherent` -- the entry pointer of a combine guarded by a device-scope lock (ReduceLock.cpp).
// Plain `device` accesses are only coherent within a threadgroup on Metal, so another threadgroup's
// update made under the same lock can be missed; loads and stores through such a pointer go through
// a coherent(device) view instead (the same rule the runtime applies to its shared buffers).
static bool isDeviceCoherentRef(mlir::Value ref) {
   while (auto* def = ref.getDefiningOp()) {
      if (def->hasAttr("device_coherent")) return true;
      if (auto tep = mlir::dyn_cast<util::TupleElementPtrOp>(def)) {
         ref = tep.getRef();
      } else if (auto aep = mlir::dyn_cast<util::ArrayElementPtrOp>(def)) {
         ref = aep.getRef();
      } else if (auto cast = mlir::dyn_cast<util::GenericMemrefCastOp>(def)) {
         ref = cast.getVal();
      } else {
         return false;
      }
   }
   return false;
}
// The name to load or store through: the ref itself, or its coherent(device) view.
static FailureOr<std::string> accessRef(CppEmitter& emitter, mlir::Value ref) {
   std::string name = emitter.getOrCreateName(ref).str();
   if (!emitter.inDeviceContext || !isDeviceCoherentRef(ref)) return name;
   std::string elemType;
   if (failed(emitter.typeToString(ref.getLoc(), mlir::cast<util::RefType>(ref.getType()).getElementType(), elemType))) return failure();
   // Qualifiers after the element type, so a pointer element ("device T*") stays well-formed.
   return "reinterpret_cast<" + elemType + " coherent(device) device*>(" + name + ")";
}
LogicalResult printOperation(CppEmitter& emitter, util::LoadOp op) {
   auto ref = accessRef(emitter, op.getRef());
   if (failed(ref)) return failure();
   if (op.getIdx()) {
      return printStandardOperation(emitter, op, [&](auto& os) { os << *ref << "[" << emitter.getOrCreateName(op.getIdx()) << "]"; });
   } else {
      return printStandardOperation(emitter, op, [&](auto& os) { os << "*" << *ref; });
   }
}
LogicalResult printOperation(CppEmitter& emitter, util::StoreOp op) {
   auto ref = accessRef(emitter, op.getRef());
   if (failed(ref)) return failure();
   raw_ostream& os = emitter.ostream();
   if (op.getIdx()) {
      os << *ref << "[" << emitter.getOrCreateName(op.getIdx()) << "] = " << emitter.getOrCreateName(op.getVal());
   } else {
      os << "*" << *ref << " = " << emitter.getOrCreateName(op.getVal());
   }
   return success();
}
LogicalResult printOperation(CppEmitter& emitter, util::LoadElementOp op) {
   auto ref = accessRef(emitter, op.getRef());
   if (failed(ref)) return failure();
   return printStandardOperation(emitter, op, [&](auto& os) { os << *ref << "->t" << op.getIdx(); });
}
LogicalResult printOperation(CppEmitter& emitter, util::StoreElementOp op) {
   auto ref = accessRef(emitter, op.getRef());
   if (failed(ref)) return failure();
   raw_ostream& os = emitter.ostream();
   os << *ref << "->t" << op.getIdx() << " = " << emitter.getOrCreateName(op.getVal());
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
      // Widen before shifting: the bit position reaches 63 for wide null bitmasks, and shifting the
      // int-promoted uint8_t by >= 32 is undefined (TPC-DS q66 on Metal: random null flags flipped).
      // (this emitter prints host C++ too, which has no `ulong`)
      const char* wideType = emitter.inDeviceContext ? "ulong" : "unsigned long long";
      os << "(" << bitset << " & ~(1ull << " << op.getBitpos() << ")) | (((" << wideType << ")(((uint8_t)" << val << ") & 1)) << " << op.getBitpos() << ")";
   });
}
LogicalResult printOperation(CppEmitter& emitter, util::UnPackOp op) {
   auto& os = emitter.ostream();
   // Not emitAssignPrefix's generic multi-result path (`std::tie(a, b) = {...}`): MSL's
   // C++ subset has no <tuple>/std::tie. Declare each result, then assign individually
   // from the source tuple's .tN members.
   for (size_t i = 0; i < op.getVals().size(); i++) {
      if (failed(emitter.emitVariableDeclaration(op->getResult(i), /*trailingSemicolon=*/true)))
         return failure();
   }
   for (size_t i = 0; i < op.getVals().size(); i++) {
      os << emitter.getOrCreateName(op->getResult(i)) << " = " << emitter.getOrCreateName(op.getTuple()) << ".t" << i << ";\n";
   }
   return success();
}
LogicalResult printOperation(CppEmitter& emitter, util::VarLenCmpSimple op) {
   if (failed(emitter.emitVariableDeclaration(op->getResult(0), false))) {
      return failure();
   }
   raw_ostream& os = emitter.ostream();
   auto left = emitter.getOrCreateName(op.getLeft());
   auto right = emitter.getOrCreateName(op.getRight());
   if (emitter.inDeviceContext)
      os << "= *reinterpret_cast<thread Int128Metal*>(&" << left << ") ==*reinterpret_cast<thread Int128Metal*>(&" << right << ");\n";
   else
      os << "= *reinterpret_cast<__int128*>(&" << left << ") ==*reinterpret_cast<__int128*>(&" << right << ");\n";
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

// Arguments only the KERNEL can supply, which MSL therefore cannot provide implicitly: the
// thread-position builtins (a CUDA/HIP __device__ function reads blockDim/warpSize/threadIdx from
// anywhere; MSL exposes them only as kernel-entry attributes) and the threadgroup arrays declared
// at kernel entry below. The SubOp lowering used to fork for these -- declaring a wider signature
// and materializing gpu.* ops on the Metal arm only -- which made an affected pattern a two-arm
// #if for no reason other than argument plumbing. Instead the lowering declares the SAME signature
// as CUDA/HIP and the extra arguments are appended HERE: at the call site, and on the
// extern/wrapper pair emitted for the callee. Add a callee to this table rather than
// reintroducing a lowering fork.
//
// The expressions name kernel-entry parameters and kernel-scope declarations, so an injected
// callee must be called from kernel scope -- true for everything here, which the lowering emits
// directly into the kernel body. This is the ONLY place the Metal ABI of a runtime function may
// differ from the lowering's declaration, and only by trailing arguments: the device runtime's
// definition must take exactly the declared parameters followed by these.
struct InjectedKernelArg {
   const char* type;
   const char* expr;
};
llvm::ArrayRef<InjectedKernelArg> injectedKernelArgs(llvm::StringRef callee) {
   using Args = std::vector<InjectedKernelArg>;
   // Building blocks: kernel-entry builtins (see the kernel signature emitted below) and the
   // per-threadgroup arrays declared at kernel entry.
   static const InjectedKernelArg tid{"int32_t", "(int)threadIdx.x"};
   static const InjectedKernelArg tgDim{"int32_t", "(int)threadgroupDim.x"};
   static const InjectedKernelArg tgIdx{"int32_t", "(int)threadgroupIdx.x"};
   static const InjectedKernelArg numTgs{"int32_t", "(int)gridDim.x"};
   static const InjectedKernelArg simdWidth{"int32_t", "(int)simdgroupSize"};
   static const InjectedKernelArg laneIdx{"int32_t", "(int)simdLaneIdx"};
   static const InjectedKernelArg simdgroupIdx{"int32_t", "(int)(threadIdx.x / simdgroupSize)"};
   static const InjectedKernelArg heap{"device int8_t*", "reinterpret_cast<device int8_t*>(__mtl_heap)"};
   static const InjectedKernelArg aggrLocks{"threadgroup atomic_uint*", "__mtl_aggrLocks"};
   static const InjectedKernelArg scratchLocks{"threadgroup atomic_uint*", "__mtl_scratchLocks"};
   static const InjectedKernelArg stealBatchSlot{"threadgroup int*", "&__mtl_stealBatchSlot"};
   static const InjectedKernelArg warpBufCounters{"threadgroup atomic_int*", "__mtl_warpBufCounters"};
   static const InjectedKernelArg sortTile{"threadgroup uint8_t*", "reinterpret_cast<threadgroup uint8_t*>(__mtl_sortTile)"};
   static const InjectedKernelArg mergeWbuf{"device void* threadgroup*", "__mtl_mergeWbuf"};
   static const InjectedKernelArg mergeStripeLocks{"threadgroup atomic_uint*", "__mtl_mergeStripeLocks"};
   static const InjectedKernelArg lockAttempts{"thread uint32_t*", "&__mtl_lockAttempts"};
   static const llvm::StringMap<Args> table = {
      // merging kernel-local states into the global state
      {"mergeThreadToGlobal", {tgDim, simdWidth, tid}},
      {"mergeWarpToGlobal", {tgDim, simdWidth, tid}},
      {"mergeThreadBlockToGlobal", {tid}},
      {"reserveGlobalBufferOnce", {tid}},
      {"bufferAppendLockFree", {laneIdx}},
      // table scans: work stealing
      {"StealBatch", {stealBatchSlot, tid}},
      {"getRoundedBatchLength", {tgDim}},
      // the per-simdgroup warp buffers, which live in a per-threadgroup slice of device scratch
      // (no dynamic threadgroup memory in MSL)
      {"getSmemPtr", {tgIdx, heap}},
      {"warpBufferOffsetLoad", {warpBufCounters, simdgroupIdx}},
      {"warpBufferOffsetStore", {warpBufCounters, simdgroupIdx}},
      {"warpBufferReserveSlot", {warpBufCounters, simdgroupIdx}},
      {"getWarpBufferPtr", {simdgroupIdx}},
      {"getWarpBufferSize", {tgDim}},
      {"shouldProcessWarpBuffer", {laneIdx}},
      // simdgroup primitives
      {"warpIsLeaderMask", {laneIdx}},
      {"warpGroupActive", {laneIdx}},
      // state constructors allocate from the device heap (no device-side malloc)
      {"GrowingBufferConstruct", {heap}},
      {"HeapConstruct", {heap}},
      {"PreAggregationHTFragConstruct", {heap}},
      {"PreAggregationHTFragConstructScratch", {heap}},
      // pre-aggregation: the dedup cache's and the scratch slots' lock words are threadgroup arrays
      {"PreAggregationHTFragRebindCache", {tid, tgDim, aggrLocks, scratchLocks}},
      {"tryLockPreAggrHTEntry", {lockAttempts, aggrLocks, scratchLocks}},
      {"unlockPreAggrHTEntry", {aggrLocks, scratchLocks}},
      {"PreAggregationHTFragScratchSlot", {simdgroupIdx}},
      {"PreAggregationHTFragScratchLock", {simdgroupIdx}},
      {"mergeFragmentsToHT", {tid, tgIdx, tgDim, numTgs, mergeWbuf, mergeStripeLocks}},
      // sorting and TopK
      // the row sort's phases, one dispatch each (Sort.metal)
      {"sortFlattenSegments", {tgIdx, numTgs, tid, tgDim}},
      {"sortTiles", {sortTile, tgIdx, numTgs, tid, tgDim}},
      {"HeapSortTiles", {sortTile, tgIdx, numTgs, tid, tgDim}},
      {"sortMergeRows", {tgIdx, numTgs, tid, tgDim}},
      // per-partition window plan: per-group buffers and flattened copies (WindowFuncs.metal)
      {"GrowingBufferCreate", {heap}},
      {"GrowingBufferAsFlat", {heap}},
      {"SortFlatSingle", {heap}},
      // string builders: a >12B result is allocated from the device heap (StringFuncs.metal)
      {"runtime_concat", {heap}},
      {"runtime_toUpper", {heap}},
      {"runtime_toLower", {heap}},
   };
   auto it = table.find(callee);
   return it == table.end() ? llvm::ArrayRef<InjectedKernelArg>() : llvm::ArrayRef<InjectedKernelArg>(it->second);
}

LogicalResult printOperation(CppEmitter& emitter, func::CallOp callOp) {
   if (callOp->getNumResults() <= 1) {
      if (failed(emitter.emitAssignPrefix(*callOp.getOperation())))
         return failure();

      raw_ostream& os = emitter.ostream();
      os << callOp.getCallee() << "(";
      if (failed(emitter.emitOperands(*callOp.getOperation())))
         return failure();
      // See injectedKernelArgs: the lowering declares the CUDA/HIP signature and the
      // kernel-only arguments are appended here.
      bool needComma = callOp.getNumOperands() > 0;
      for (const auto& injected : injectedKernelArgs(callOp.getCallee())) {
         os << (needComma ? ", " : "") << injected.expr;
         needComma = true;
      }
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
      if (failed(emitter.emitOperation(op, /*trailingSemicolon=*/false)))
         return failure();
   }
   return success();
}

LogicalResult printOperation(CppEmitter& emitter,
                             func::FuncOp functionOp) {
   // Skip re-emitting a function definition that was already emitted from a previous GPU module.
   if (!functionOp.getFunctionBody().empty()) {
      auto name = functionOp.getName().str();
      if (!emitter.emittedFunctions.insert(name).second)
         return success();
   }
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
         os << ") asm(\"_"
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
   PointerAddressSpaceScope addressSpace(emitter, functionOp->hasAttr(kThreadgroupPointersAttr));
   raw_indented_ostream& os = emitter.ostream();
   // The fragment-merge helpers are called through function pointers from
   // mergeFragmentsToHT; when the AGX backend devirtualizes and inlines them into
   // the merge kernel, a combineFn with two or more Int128Metal additions ICEs the
   // PSO-time compiler (Metal "Compiler encountered an internal error", TPC-H q1,
   // M3 Ultra / AGXMetalG15X_M2). noinline keeps them out-of-line — they compile
   // fine standalone, and the merge kernel already pays an indirect call anyway.
   if (emitter.inDeviceContext && functionOp.getName().starts_with("ht_frag_merge_"))
      os << "__attribute__((noinline)) ";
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
   // Skip re-emitting a function definition that was already emitted from a previous GPU module.
   if (!functionOp.getFunctionBody().empty()) {
      auto name = functionOp.getName().str();
      if (!emitter.emittedFunctions.insert(name).second)
         return success();
   }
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
         os << ") asm(\"_"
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
      os << "kernel void " << functionOp.getName() << "(\n";
      os.indent();
      // Buffer 0 is reserved for the device heap base ptr; MLIR-arg buffers
      // start at 1. The matching launchFuncOp emitter binds heap at slot 0 via
      // setHeapBufferArg and operands at slots 1.. via setBufferArg.
      // Mirrors the existing convention used at the call-site emitter.
      os << "device uint8_t* __mtl_heap [[buffer(0)]],\n";
      size_t bufferIdx = 1;
      for (BlockArgument arg : functionOp.getArguments()) {
         Type argType = arg.getType();
         if (mlir::isa<util::RefType, mlir::MemRefType, mlir::LLVM::LLVMPointerType>(argType)) {
            //os << "device ";
            if (failed(emitter.emitType(functionOp.getLoc(), argType))) return failure();
            os << " " << emitter.getOrCreateName(arg) << " [[buffer(" << bufferIdx++ << ")]]";
         } else {
            // Scalar: pass via setBytes, access as constant reference
            os << "constant ";
            if (failed(emitter.emitType(functionOp.getLoc(), argType))) return failure();
            os << "& " << emitter.getOrCreateName(arg) << " [[buffer(" << bufferIdx++ << ")]]";
         }
         os << ",\n";
      }
      // Thread coordinate params
      os << "uint3 tid [[thread_position_in_grid]],\n";
      os << "uint simdLaneIdx [[thread_index_in_simdgroup]],\n";
      os << "uint3 threadIdx [[thread_position_in_threadgroup]],\n";
      os << "uint simdgroupSize [[threads_per_simdgroup]],\n";
      os << "uint3 threadgroupIdx [[threadgroup_position_in_grid]],\n";
      os << "uint3 threadgroupDim [[threads_per_threadgroup]],\n";
      os << "uint3 gridDim [[threadgroups_per_grid]],\n";
      os << "uint3 threadGroupSize [[dispatch_threads_per_threadgroup]]";
      os.unindent();
      os << "\n) {\n";
      // Threadgroup arrays for the runtime functions that need per-threadgroup state: MSL gives a
      // non-kernel function no way to declare or reach threadgroup storage, so the kernel declares
      // it and each call site appends it (see the call-site chain and injectedKernelArgs above).
      //
      // Emit only the arrays THIS kernel actually reaches. They used to be injected into every
      // generated kernel unconditionally, which put a fixed ~23KB floor under the 32KB budget of
      // kernels that touch none of them -- and that floor, not the hardware, is what forced two
      // Metal-only sizings (a 32-bit folded hash tag where cudaRT keeps the full 64-bit hash, and
      // bit-packed stripe locks where cudaRT uses words). With the arrays scoped to their users
      // both match cudaRT again: a pre-aggregating kernel pays 18KB, the merge kernel 12KB, and
      // everything else pays nothing. Keep the name lists below in sync with the call sites --
      // naming too few is a compile error in the generated MSL, too many only wastes memory.
      llvm::DenseSet<llvm::StringRef> kernelCallees;
      functionOp.getFunctionBody().walk([&](mlir::func::CallOp callOp) { kernelCallees.insert(callOp.getCallee()); });
      auto kernelCalls = [&](std::initializer_list<llvm::StringRef> names) {
         for (llvm::StringRef n : names)
            if (kernelCallees.contains(n)) return true;
         return false;
      };

      // Per-threadgroup broadcast slot for StealBatch's work-stealing counter read.
      if (kernelCalls({"StealBatch"})) {
         os << "    threadgroup int __mtl_stealBatchSlot;\n";
      }
      // The per-simdgroup fill levels of the warp buffers (cudaRT: extern __shared__), 8 bufferings x
      // 32 simdgroups (kMaxSimdgroupsPerThreadgroup in RTDeviceFuncsIface.metal).
      if (kernelCalls({"warpBufferOffsetLoad", "warpBufferOffsetStore", "warpBufferReserveSlot"})) {
         os << "    threadgroup atomic_int __mtl_warpBufCounters[8 * 32];\n";
      }
      // The thread's lost rounds on pre-aggregation entry locks since its last acquire (see
      // PreAggregationHashtableFragment::tryLockEntry).
      if (kernelCalls({"tryLockPreAggrHTEntry"})) {
         os << "    uint32_t __mtl_lockAttempts = 0;\n";
      }
      // The pre-aggregation entry locks (PreAggregationHashtableFragment::EntryLocks): one bit per
      // cache position and one word per scratch slot. Zeroed every launch by resetCache; the same
      // callees carry both arrays.
      if (kernelCalls({"PreAggregationHTFragRebindCache", "tryLockPreAggrHTEntry", "unlockPreAggrHTEntry"})) {
         os << "    threadgroup atomic_uint __mtl_aggrLocks[" << metalRT::PreAggregationHashtableFragment::kMaxCacheSlots / 32 << "];\n";
         os << "    threadgroup atomic_uint __mtl_scratchLocks[" << metalRT::PreAggregationHashtableFragment::kMaxScratchSimdgroups * metalRT::PreAggregationHashtableFragment::kScratchK << "];\n";
      }
      // Merge kernel: the per-simdgroup compaction buffer (cudaRT's __shared__ s_wbuf, raw device
      // Entry*) and the bucket-stripe locks (cudaRT's smemLock). Both reached only through
      // mergeFragmentsToHT.
      // (`threadgroup device void* x[512]` is rejected by the MSL parser as "multiple address
      // spaces specified for type"; the element type has to come in through a typedef.)
      if (kernelCalls({"mergeFragmentsToHT"})) {
         os << "    typedef device void* __mtl_device_ptr_t;\n";
         os << "    threadgroup __mtl_device_ptr_t __mtl_mergeWbuf[" << metalRT::kMergeCompactSlots << "];\n";
         os << "    threadgroup atomic_uint __mtl_mergeStripeLocks[" << metalRT::kMergeStripeLocks << "];\n";
      }
      // The row sort's tile (cudaRT: __shared__ sMem): 16-byte aligned for the wide row copies.
      if (kernelCalls({"sortTiles", "HeapSortTiles"})) {
         os << "    threadgroup uint4 __mtl_sortTile[" << metalRT::kSortTileBytes / 16 << "];\n";
      }
      // util.alloca scratch: MSL has no alloca, and thread-space locals can't be
      // passed to runtime fns taking device pointers (HeapInsert etc.), so static
      // allocas become fixed offsets into a per-thread slice of device-heap
      // scratch. One heapAlloc per threadgroup, broadcast via threadgroup memory;
      // slot sizes are 16B-rounded (Int128Metal members) and heapAlloc's 64B
      // alignment keeps every thread's slice 16B-aligned as long as the stride is.
      emitter.deviceAllocaOffsets.clear();
      {
         std::string offsetExpr = "0ul";
         bool typeFailed = false;
         functionOp.getFunctionBody().walk([&](util::AllocaOp allocaOp) {
            if (allocaOp.getSize()) return; // dynamic size: not handled here
            if (!emitter.shouldDeclareVariablesAtTop() && isThreadPrivateAlloca(allocaOp)) return; // a `thread` variable
            std::string baseType;
            if (failed(emitter.typeToString(allocaOp->getLoc(), allocaOp.getType().getElementType(), baseType))) {
               typeFailed = true;
               return;
            }
            emitter.deviceAllocaOffsets[allocaOp.getOperation()] = offsetExpr;
            offsetExpr += " + ((sizeof(" + baseType + ") + 15ul) & ~15ul)";
         });
         if (typeFailed)
            return functionOp.emitOpError("failed to stringify util.alloca element type");
         if (!emitter.deviceAllocaOffsets.empty()) {
            os << "    threadgroup ulong __mtl_allocaBaseAddr;\n";
            os << "    if (threadIdx.x == 0) {\n";
            os << "        __mtl_allocaBaseAddr = (ulong)_mlir_ciface_deviceHeapAlloc(reinterpret_cast<device int8_t*>(__mtl_heap), (int64_t)((" << offsetExpr << ") * (ulong)threadgroupDim.x));\n";
            os << "    }\n";
            os << "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n";
            os << "    device int8_t* __mtl_allocaSlice = reinterpret_cast<device int8_t*>(__mtl_allocaBaseAddr) + (ulong)threadIdx.x * (" << offsetExpr << ");\n";
         }
      }
   } else {
      //os << "__device__ ";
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
   }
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
   emitter.inDeviceContext = true;
   raw_indented_ostream& os = emitter.ostream();
   os.indent();
   // os << "namespace " << gpuModuleOp.getName() << " {\n"; // linking ciface runtime functions doesn't work in namespace

   // MSL has no string literals: materialize every device string constant > 12 bytes
   // (the inline-VarLen32 limit) as a program-scope `constant` byte array up front;
   // the CreateConstVarLen emission references it via the (constant uint8_t*, len)
   // VarLen32 constructor. Deduplicated by content across all kernels/modules.
   gpuModuleOp.walk([&](util::CreateConstVarLen op) {
      auto s = op.getStr().str();
      if (s.size() <= 12 || emitter.deviceStringLiterals.count(s)) return;
      std::string sym = "__mtl_strlit_" + std::to_string(emitter.deviceStringLiterals.size());
      os << "constant uint8_t " << sym << "[" << s.size() << "] = {";
      for (size_t i = 0; i < s.size(); i++)
         os << (i ? "," : "") << static_cast<unsigned>(static_cast<uint8_t>(s[i]));
      os << "};\n";
      emitter.deviceStringLiterals.emplace(std::move(s), std::move(sym));
   });

   for (auto& op : gpuModuleOp.getBody()->getOperations()) {
      if (auto gpuFuncOp = mlir::dyn_cast<gpu::GPUFuncOp>(op)) {
         //skip gpuFuncOps for now
      } else if (auto functionOp = mlir::dyn_cast<func::FuncOp>(op)) {
         if (functionOp.getBody().empty()) {
            auto wrapperName = functionOp.getName().str();
            bool firstEmit = emitter.emittedFunctions.insert(wrapperName).second;
            os << "extern ";
            if (failed(emitter.emitTypes(functionOp.getLoc(),
                                         functionOp.getFunctionType().getResults())))
               return failure();
            os << " _mlir_ciface_" << functionOp.getName() << "(";
            size_t declArg = 0;
            if (failed(interleaveCommaWithError(
                   functionOp.getFunctionType().getInputs(), os,
                   [&](mlir::Type argType) -> LogicalResult {
                      PointerAddressSpaceScope addressSpace(emitter, functionOp.getArgAttr(declArg++, kThreadgroupPointersAttr) != nullptr);
                      if (failed(emitter.emitType(functionOp.getLoc(), argType)))
                         return failure();
                      return success();
                   })))
               return failure();
            const bool hasDeclaredArgs = functionOp.getFunctionType().getNumInputs() > 0;
            for (const auto& [i, injected] : llvm::enumerate(injectedKernelArgs(functionOp.getName())))
               os << (hasDeclaredArgs || i ? ", " : "") << injected.type;
            os << ");\n";
            if (!firstEmit) { /* wrapper already defined */
            } else {
               //os << "__device__ ";
               if (failed(emitter.emitTypes(functionOp.getLoc(),
                                            functionOp.getFunctionType().getResults())))
                  return failure();
               os << " " << functionOp.getName() << "(";
               size_t functionArgCounter = 0;
               if (failed(interleaveCommaWithError(
                      functionOp.getFunctionType().getInputs(), os,
                      [&](mlir::Type argType) -> LogicalResult {
                         PointerAddressSpaceScope addressSpace(emitter, functionOp.getArgAttr(functionArgCounter, kThreadgroupPointersAttr) != nullptr);
                         if (failed(emitter.emitType(functionOp.getLoc(), argType)))
                            return failure();
                         os << " v" << functionArgCounter++;
                         return success();
                      })))
                  return failure();
               // Wrapper parameters for the injected kernel arguments (see injectedKernelArgs):
               // the call site passes them, so the wrapper must take and forward them.
               for (const auto& injected : injectedKernelArgs(functionOp.getName())) {
                  os << (functionArgCounter ? ", " : "") << injected.type << " v" << functionArgCounter;
                  functionArgCounter++;
               }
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
               for (size_t i = 0; i < injectedKernelArgs(functionOp.getName()).size(); i++) {
                  os << (functionArgCallCounter ? ", v" : "v") << functionArgCallCounter;
                  functionArgCallCounter++;
               }
               os << ");\n";
               os << "}\n";
            } // end if (firstEmit)

         } else {
            raw_indented_ostream& os = emitter.ostream();
            //os << "__device__ ";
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
   //os << "} // namespace " << gpuModuleOp.getName() << "\n";
   emitter.inDeviceContext = false;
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
   os << "tid. " << dimStr;
   //os << "blockIdx." << dimStr << " * blockDim." << dimStr << " + threadIdx." << dimStr;
   return success();
}
LogicalResult printOperation(CppEmitter& emitter, gpu::BlockDimOp blockDimOp) {
   if (emitter.emitAssignPrefix(*blockDimOp.getOperation()).failed())
      return failure();
   raw_ostream& os = emitter.ostream();
   auto dimStr = getDimensionStr(blockDimOp.getDimension());
   os << "threadgroupDim." << dimStr;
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
   os << "threadgroupIdx." << dimStr;
   return success();
}
LogicalResult printOperation(CppEmitter& emitter, gpu::LaunchFuncOp launchFuncOp) {
   raw_indented_ostream& os = emitter.ostream();
   auto kernelName = launchFuncOp.getKernel().getLeafReference().str();

   os << "{\n";
   os.indent();
   if (emitter.shouldLeaveFunctionsUnresolved()) {
      // Standalone build: declare the kernel-launch helpers once at file scope
      // (prepended host buffer) with asm() symbol aliases, so the linker binds
      // them against the runtime library. File scope avoids the C-vs-C++
      // language-linkage clash that block-scope re-declarations would hit when
      // emitted into both the extern "C" mainFunc and the C++ gpu_step_* fns.
      if (emitter.emittedFunctions.insert("__metal_kernel_launch_helpers").second) {
         std::string& fileScope = emitter.getHostStructDefs();
         fileScope += "void* _beginKernelLaunch(void*) asm(\"_" + rt::MetalKernelLaunch::beginKernelLaunch.getMangledName() + "\");\n";
         fileScope += "void _setHeapBufferArg(void*, int) asm(\"_" + rt::MetalKernelLaunch::setHeapBufferArg.getMangledName() + "\");\n";
         fileScope += "void _setBufferArg(void*, void*, int) asm(\"_" + rt::MetalKernelLaunch::setBufferArg.getMangledName() + "\");\n";
         fileScope += "void _setScalarArg(void*, void*, size_t, int) asm(\"_" + rt::MetalKernelLaunch::setScalarArg.getMangledName() + "\");\n";
         fileScope += "void _dispatchKernel(void*, size_t, size_t, size_t, size_t, size_t, size_t) asm(\"_" + rt::MetalKernelLaunch::dispatchKernel.getMangledName() + "\");\n";
      }
   } else {
      // In-process JIT: the emitted .so links no runtime library, so bake the
      // already-resolved addresses (valid in this process) as local function
      // pointers, matching how every other runtime call is emitted here.
      os << "void* (*_beginKernelLaunch)(void*) = (void*(*)(void*)) "
         << emitter.resolveFunction(rt::MetalKernelLaunch::beginKernelLaunch.getMangledName()) << ";\n";
      os << "void (*_setHeapBufferArg)(void*, int) = (void(*)(void*, int)) "
         << emitter.resolveFunction(rt::MetalKernelLaunch::setHeapBufferArg.getMangledName()) << ";\n";
      os << "void (*_setBufferArg)(void*, void*, int) = (void(*)(void*, void*, int)) "
         << emitter.resolveFunction(rt::MetalKernelLaunch::setBufferArg.getMangledName()) << ";\n";
      os << "void (*_setScalarArg)(void*, void*, size_t, int) = (void(*)(void*, void*, size_t, int)) "
         << emitter.resolveFunction(rt::MetalKernelLaunch::setScalarArg.getMangledName()) << ";\n";
      os << "void (*_dispatchKernel)(void*, size_t, size_t, size_t, size_t, size_t, size_t) = "
         << "(void(*)(void*, size_t, size_t, size_t, size_t, size_t, size_t)) "
         << emitter.resolveFunction(rt::MetalKernelLaunch::dispatchKernel.getMangledName()) << ";\n";
   }
   os << "void* _kctx = _beginKernelLaunch((void*)\"" << kernelName << "\");\n";

   // Bind the device heap at slot 0; MLIR operands fill slots 1, 2, ...
   // (matches the kernel signature emitted at MetalCEmitter:1080.)
   os << "_setHeapBufferArg(_kctx, 0);\n";
   size_t bufIdx = 1;
   for (Value operand : launchFuncOp.getKernelOperands()) {
      if (mlir::isa<util::RefType, mlir::MemRefType, mlir::LLVM::LLVMPointerType>(operand.getType())) {
         os << "_setBufferArg(_kctx, " << emitter.getOrCreateName(operand) << ", " << bufIdx << ");\n";
      } else {
         os << "_setScalarArg(_kctx, &" << emitter.getOrCreateName(operand)
            << ", sizeof(" << emitter.getOrCreateName(operand) << "), " << bufIdx << ");\n";
      }
      ++bufIdx;
   }
   os << "_dispatchKernel(_kctx, "
      << "(size_t)" << emitter.getOrCreateName(launchFuncOp.getGridSizeX()) << ", "
      << "(size_t)" << emitter.getOrCreateName(launchFuncOp.getGridSizeY()) << ", "
      << "(size_t)" << emitter.getOrCreateName(launchFuncOp.getGridSizeZ()) << ", "
      << "(size_t)" << emitter.getOrCreateName(launchFuncOp.getBlockSizeX()) << ", "
      << "(size_t)" << emitter.getOrCreateName(launchFuncOp.getBlockSizeY()) << ", "
      << "(size_t)" << emitter.getOrCreateName(launchFuncOp.getBlockSizeZ()) << ");\n";
   os.unindent() << "}\n";

   if (launchFuncOp->getNumResults() > 0) {
      if (emitter.emitAssignPrefix(*launchFuncOp.getOperation()).failed()) return failure();
      emitter.ostream() << emitter.getOrCreateName(launchFuncOp.getAsyncDependencies()[0]);
   }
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
   os << "threadgroup_barrier(mem_flags::mem_device)";
   return success();
}
LogicalResult printOperation(CppEmitter& emitter, gpu::SubgroupSizeOp op) {
   if (emitter.emitAssignPrefix(*op.getOperation()).failed())
      return failure();
   emitter.ostream() << "simdgroupSize";
   return success();
}
LogicalResult printOperation(CppEmitter& emitter, gpu::LaneIdOp laneIdOp) {
   if (emitter.emitAssignPrefix(*laneIdOp.getOperation()).failed())
      return failure();
   raw_ostream& os = emitter.ostream();
   os << "threadIdx.x% simdgroupSize";
   return success();
}
} // namespace

CppEmitter::CppEmitter(raw_ostream& hostOs, raw_ostream& deviceOs, bool declareVariablesAtTop, bool leaveFunctionsUnresolved)
   : hostOs(hostOs), deviceOs(deviceOs), declareVariablesAtTop(declareVariablesAtTop), leaveFunctionsUnresolved(leaveFunctionsUnresolved) {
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
   auto& os = ostream();
   auto printInt = [&](const APInt& val, bool isUnsigned) {
      if (val.getBitWidth() == 1) {
         if (val.getBoolValue())
            os << "true";
         else
            os << "false";
      } else if (val.getBitWidth() == 128) {
         auto low = val.getLoBits(64).getLimitedValue();
         auto high = val.getHiBits(64).getLimitedValue();
         if (inDeviceContext)
            // Both halves: decimal scale constants (10^k for k > 18) exceed 64 bits,
            // and the old low-word-only form silently truncated them.
            os << "Int128Metal((long)" << low << "ull, (long)" << high << "ull)";
         else
            os << "(static_cast<__int128>(" << high << ")<<64)|static_cast<__int128>("
               << low << "ull)";
      } else {
         SmallString<128> strValue;
         val.toString(strValue, 10, !isUnsigned, true);
         os << strValue;
      }
   };

   auto printFloat = [&](const APFloat& val) {
      if (inDeviceContext && llvm::APFloatBase::SemanticsToEnum(val.getSemantics()) == llvm::APFloatBase::S_IEEEdouble) {
         // SoftF64 constant: the exact IEEE bit pattern (also covers NaN/inf/-0).
         os << "SoftF64::fromBits(0x" << llvm::utohexstr(val.bitcastToAPInt().getZExtValue()) << "ul)";
         return;
      }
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
   auto& os = ostream();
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
   auto& os = ostream();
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
   auto& os = ostream();
   if (!hasValueInScope(result)) {
      return result.getDefiningOp()->emitOpError(
         "result variable for the operation has not been declared");
   }
   os << getOrCreateName(result) << " = ";
   return success();
}

LogicalResult CppEmitter::emitVariableDeclaration(OpResult result,
                                                  bool trailingSemicolon) {
   auto& os = ostream();
   if (hasValueInScope(result)) {
      return result.getDefiningOp()->emitError(
         "result variable for the operation already declared");
   }
   auto constant = mlir::dyn_cast<func::ConstantOp>(result.getOwner());
   PointerAddressSpaceScope addressSpace(*this, constant && isThreadgroupPointerFunction(constant, constant.getValueAttr()));
   if (failed(emitType(result.getOwner()->getLoc(), result.getType())))
      return failure();
   os << " " << getOrCreateName(result);
   if (trailingSemicolon)
      os << ";\n";
   return success();
}

LogicalResult CppEmitter::emitAssignPrefix(Operation& op) {
   auto& os = ostream();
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
   auto& os = ostream();
   if (!hasBlockLabel(block))
      return block.getParentOp()->emitError("label for block not found");
   // FIXME: Add feature in `raw_indented_ostream` to ignore indent for block
   // label instead of using `getOStream`.
   os.getOStream() << getOrCreateName(block) << ":\n";
   return success();
}
#define ArithmeticPrinter(Op, Type) .Case<arith::Op>([&](mlir::Operation* op) { return printArithmeticOperation(*this, op, ArithmeticCOperation::Type); })
LogicalResult CppEmitter::emitOperation(Operation& op, bool trailingSemicolon) {
   auto& os = ostream();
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
               // SoftF64 (device f64) is a struct over its bits: bitcast to/from i64 is a field access.
               if (inDeviceContext && op.getType().isF64())
                  return printStandardOperation(*this, op, [&](auto& os) { os << "SoftF64::fromBits((ulong)" << this->getOrCreateName(op.getIn()) << ")"; });
               if (inDeviceContext && op.getIn().getType().isF64())
                  return printStandardOperation(*this, op, [&](auto& os) { os << "(" << type << ")(" << this->getOrCreateName(op.getIn()) << ".bits)"; });
               // MSL has no std::bit_cast; Metal's same-size reinterpret is as_type<>.
               if (inDeviceContext)
                  return printStandardOperation(*this, op, [&](auto& os) { os << "as_type<" << type << ">(" << this->getOrCreateName(op.getIn()) << ")"; });
               return printStandardOperation(*this, op, [&](auto& os) { os << "std::bit_cast<" << type << ">(" << this->getOrCreateName(op.getIn()) << ")"; });
            })

         .Case<arith::IndexCastOp, arith::IndexCastUIOp, arith::SIToFPOp, arith::TruncIOp, arith::TruncFOp, arith::ExtSIOp, arith::ExtUIOp, arith::ExtFOp>([&](mlir::Operation* op) { return printSimpleCast(*this, op); })
         .Case<arith::UIToFPOp>([&](auto op) {
            // The operand is a SIGNED C integer variable; convert it as unsigned (decimal->double
            // splits the i128 into a signed high and an unsigned low word -- a plain cast turned a
            // low word with its top bit set into a negative value).
            std::string type;
            if (failed(typeToString(op.getLoc(), op.getType(), type)))
               return failure();
            return printStandardOperation(*this, op, [&](auto& os) {
               auto in = this->getOrCreateName(op.getIn());
               os << "(" << type << ")static_cast<std::make_unsigned<decltype(" << in << ")>::type>(" << in << ")";
            });
         })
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
         .Case<util::GenericMemrefCastOp, util::TupleElementPtrOp, util::ArrayElementPtrOp, util::LoadOp, util::StoreOp, util::LoadElementOp, util::StoreElementOp, util::IsBitSetConstOp, util::SetBitConstOp, util::AllocOp, util::AllocaOp, util::CreateConstVarLen, util::UndefOp, util::BufferCastOp, util::BufferCreateOp, util::DeAllocOp, util::InvalidRefOp, util::IsRefValidOp, util::SizeOfOp, util::PackOp, util::UnPackOp, util::CreateVarLen, util::Hash64, util::HashCombine, util::HashVarLen, util::PtrTagMatches, util::UnTagPtr, util::BufferGetRef, util::BufferGetElementRef, util::BufferGetLen, util::VarLenCmp, util::VarLenCmpSimple, util::VarLenGetLen, util::VarLenInvalid, util::VarLenIsInvalid, util::GetTupleOp, util::VarLenTryCheapHash>(
            [&](auto op) { return printOperation(*this, op); })
         .Case<util::ToMemrefOp, memref::AtomicRMWOp>(
            [&](auto op) { return printOperation(*this, op); })
         .Case<gpu::GPUModuleOp, gpu::GPUFuncOp, gpu::GlobalIdOp, gpu::BlockDimOp, gpu::ThreadIdOp, gpu::GridDimOp, gpu::BlockIdOp, gpu::LaunchFuncOp, gpu::ReturnOp, gpu::BarrierOp, gpu::LaneIdOp, gpu::SubgroupSizeOp>(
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
            if (inDeviceContext)
               return (os << "Int128Metal"), success();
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
            // Metal has no double: device code uses the bit-exact software double (SoftF64.h).
            return (os << (inDeviceContext ? "SoftF64" : "double")), success();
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
      /*if (inDeviceContext) {
         // return type
         if (failed(emitTypes(loc, funcType.getResults(), os)))
            return failure();
         os << " (*)(";
         bool first = true;
         for (auto t : funcType.getInputs()) {
            if (!first) os << ", ";
            first = false;
            if (failed(emitType(loc, t, os)))
               return failure();
         }
         os << ")";
         return success();

      } else {*/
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
      //}
   }
   if (auto pType = mlir::dyn_cast<util::RefType>(type)) {
      if (inDeviceContext) {
         auto elem = pType.getElementType();
         if (mlir::isa<util::RefType, mlir::MemRefType, mlir::LLVM::LLVMPointerType>(elem)) {
            if (failed(emitType(loc, pType.getElementType(), os))) return failure();
            os << pointerAddressSpace << "*";

         } else {
            os << pointerAddressSpace << " ";
            if (failed(emitType(loc, pType.getElementType(), os))) return failure();
            os << "*";
         }
      } else {
         if (failed(emitType(loc, pType.getElementType(), os)))
            return failure();
         os << "*";
      }
      return success();
   }
   if (auto memrefType = mlir::dyn_cast<mlir::MemRefType>(type)) {
      if (inDeviceContext) {
         auto elem = memrefType.getElementType();
         if (mlir::isa<util::RefType, mlir::MemRefType, mlir::LLVM::LLVMPointerType>(elem)) {
            if (failed(emitType(loc, memrefType.getElementType(), os))) return failure();
            os << pointerAddressSpace << "*";

         } else {
            os << pointerAddressSpace << " ";
            if (failed(emitType(loc, memrefType.getElementType(), os))) return failure();
            os << "*";
         }
      } else {
         if (failed(emitType(loc, memrefType.getElementType(), os)))
            return failure();
         os << "*";
      }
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
      if (inDeviceContext) {
         os << pointerAddressSpace << " void*";
      } else {
         os << "void*";
      }
      return success();
   }
   if (auto cudaStreamType = mlir::dyn_cast<mlir::gpu::AsyncTokenType>(type)) {
      os << "void*";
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

LogicalResult CppEmitter::emitTupleType(Location loc, ArrayRef<Type> types, llvm::raw_ostream& os) {
   std::string structName = "tuple";
   //bool deviceContextTemp = inDeviceContext;
   //inDeviceContext = false;
   for (size_t i = 0; i < types.size(); i++) {
      std::string typeStr;
      llvm::raw_string_ostream sstream(typeStr);
      if (emitType(loc, types[i], sstream).failed()) return failure();
      structName += "__" + typeStr;
   }
   //inDeviceContext = deviceContextTemp;
   std::regex toReplace("\\*");
   std::regex toReplace2("::");
   std::regex toReplace3("device[ ]?");
   structName = std::regex_replace(structName, toReplace, "ptr");
   structName = std::regex_replace(structName, toReplace2, "_");
   structName = std::regex_replace(structName, toReplace3, "");
   os << structName;

   auto& cachedStructs = inDeviceContext ? deviceCachedStructs : hostCachedStructs;
   if (cachedStructs.count(structName) == 0) {
      auto& structDefs = inDeviceContext ? deviceStructDefs : hostStructDefs;
      llvm::raw_string_ostream sstream(structDefs);
      sstream << "struct " << structName << " {";
      for (size_t i = 0; i < types.size(); i++) {
         if (emitType(loc, types[i], sstream).failed()) return failure();
         sstream << " t" << i << ";";
      }
      sstream << "};\n";
      cachedStructs.insert(structName);
   }
   return success();
}

LogicalResult lingodb::execution::emitMetalC(Operation* op, raw_ostream& hostOs, raw_ostream& deviceOs, bool declareVariablesAtTop, bool leaveFunctionsUnresolved) {
   std::string resultingCpp;
   std::string resultingMetal;
   llvm::raw_string_ostream sstreamHost(resultingCpp);
   llvm::raw_string_ostream sstreamDevice(resultingMetal);
   CppEmitter emitter(sstreamHost, sstreamDevice, declareVariablesAtTop, leaveFunctionsUnresolved);
   if (emitter.emitOperation(*op, /*trailingSemicolon=*/false).failed()) {
      return failure();
   }
   resultingCpp = emitter.getHostStructDefs() + resultingCpp;
   hostOs << resultingCpp;
   resultingMetal = emitter.getDeviceStructDefs() + resultingMetal;
   deviceOs << resultingMetal;
   return success();
}