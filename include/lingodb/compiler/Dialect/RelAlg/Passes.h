#ifndef LINGODB_COMPILER_DIALECT_RELALG_PASSES_H
#define LINGODB_COMPILER_DIALECT_RELALG_PASSES_H

#include "lingodb/compiler/Dialect/RelAlg/PlannerOptions.h"
#include "lingodb/runtime/Session.h"

#include "mlir/Pass/Pass.h"

#include <memory>

namespace lingodb::runtime {
class Catalog;
} // end namespace lingodb::runtime

namespace lingodb::compiler::dialect {
namespace relalg {
std::unique_ptr<mlir::Pass> createExtractNestedOperatorsPass();
std::unique_ptr<mlir::Pass> createDecomposeLambdasPass(bool deriveExtraConditions = false);
std::unique_ptr<mlir::Pass> createInferNotNullConditionsPass();
std::unique_ptr<mlir::Pass> createColumnFoldingPass();
std::unique_ptr<mlir::Pass> createImplicitToExplicitJoinsPass();
std::unique_ptr<mlir::Pass> createUnnestingPass();
std::unique_ptr<mlir::Pass> createPushdownPass(bool baseTableRestrictions = true);
std::unique_ptr<mlir::Pass> createOptimizeJoinOrderPass();
std::unique_ptr<mlir::Pass> createCombinePredicatesPass();
std::unique_ptr<mlir::Pass> createOptimizeImplementationsPass(const PlannerOptions& options = {});
std::unique_ptr<mlir::Pass> createCommonSubtreeEliminationPass();
std::unique_ptr<mlir::Pass> createIntroduceTmpPass();
std::unique_ptr<mlir::Pass> createReduceGroupByKeysPass();
std::unique_ptr<mlir::Pass> createExpandTransitiveEqualities();
std::unique_ptr<mlir::Pass> createEliminateNullableTypesPass();

std::unique_ptr<mlir::Pass> createEliminateTrivialJoinPass();

std::unique_ptr<mlir::Pass> createSimplifyAggregationsPass();
std::unique_ptr<mlir::Pass> createAttachMetaDataPass(catalog::Catalog& db);
std::unique_ptr<mlir::Pass> createDetachMetaDataPass();
// Stamps join ops `buildKeyUnique` when the build-side join keys are a
// duplicate-free key (=> probe yields <=1 match). Must run while meta is
// attached (FunctionalDependencies needs the PK) and after join-impl selection
// (needs leftHash/rightHash); the attr then persists to RelAlgToSubOp, which
// stamps the produced scan_list `single_match` for the GPU buffering gate.
std::unique_ptr<mlir::Pass> createStampSingleMatchPass();

std::unique_ptr<mlir::Pass> createTrackTuplesPass();

void registerQueryOptimizationPasses();
void setStaticCatalog(std::shared_ptr<catalog::Catalog> catalog);
// options: what to plan for the backend that runs the query (see PlannerOptions).
void createQueryOptPipeline(mlir::OpPassManager& pm, catalog::Catalog* catalog, const PlannerOptions& options = {});

} // namespace relalg
} // end namespace lingodb::compiler::dialect

#endif //LINGODB_COMPILER_DIALECT_RELALG_PASSES_H