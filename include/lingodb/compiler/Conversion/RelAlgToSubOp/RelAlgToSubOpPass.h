#ifndef LINGODB_COMPILER_CONVERSION_RELALGTOSUBOP_RELALGTOSUBOPPASS_H
#define LINGODB_COMPILER_CONVERSION_RELALGTOSUBOP_RELALGTOSUBOPPASS_H
#include "lingodb/compiler/Dialect/RelAlg/PlannerOptions.h"
#include "mlir/Pass/Pass.h"
#include <memory>

namespace lingodb::compiler::dialect {
namespace relalg {
// options: the planner options of the query (see PlannerOptions); some lowerings read them.
std::unique_ptr<mlir::Pass> createLowerToSubOpPass(const PlannerOptions& options = {});
void registerRelAlgToSubOpConversionPasses();
void createLowerRelAlgToSubOpPipeline(mlir::OpPassManager& pm, const PlannerOptions& options = {});
} // end namespace relalg
} // end namespace lingodb::compiler::dialect
#endif //LINGODB_COMPILER_CONVERSION_RELALGTOSUBOP_RELALGTOSUBOPPASS_H
