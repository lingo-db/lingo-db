#ifndef LINGODB_EXECUTION_METALCBACKEND_H
#define LINGODB_EXECUTION_METALCBACKEND_H
#include "Backend.h"
#include "mlir/IR/Operation.h"
#include <ostream>
namespace lingodb::execution {
mlir::LogicalResult emitMetalC(mlir::Operation* op, llvm::raw_ostream& hostOs, llvm::raw_ostream& deviceOs, bool declareVariablesAtTop, bool leaveFunctionsUnresolved);
// Writes the fixed Metal host-code preamble (includes + hash helpers) prepended
// to the emitted host C++.
void writeMetalHostPreamble(std::ostream& os);
// Writes the fixed Metal device-code preamble (helper types/shims the emitted
// MSL relies on: std::add_pointer, Int128Metal, bloom masks, hashing, …) to os.
void writeMetalDevicePreamble(std::ostream& os);
} // namespace lingodb::execution
#endif //LINGODB_EXECUTION_METALCBACKEND_H
