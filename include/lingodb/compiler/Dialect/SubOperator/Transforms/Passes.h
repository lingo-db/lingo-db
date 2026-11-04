#ifndef LINGODB_COMPILER_DIALECT_SUBOPERATOR_TRANSFORMS_PASSES_H
#define LINGODB_COMPILER_DIALECT_SUBOPERATOR_TRANSFORMS_PASSES_H
#include "mlir/Pass/Pass.h"
#include <memory>
namespace lingodb::compiler::dialect {
namespace subop {
std::unique_ptr<mlir::Pass> createFoldColumnsPass();
std::unique_ptr<mlir::Pass> createNormalizeSubOpPass();
// withGPU: the query is lowered for the GPU (GPU execution mode), which prefers the GPU's join
// structure (the open-addressing multimap).
std::unique_ptr<mlir::Pass> createSpecializeSubOpPass(bool withOptimizations, bool withGPU = false);
std::unique_ptr<mlir::Pass> createPullGatherUpPass();
std::unique_ptr<mlir::Pass> createReuseLocalPass();
//std::unique_ptr<mlir::Pass> createGlobalOptPass();
std::unique_ptr<mlir::Pass> createParallelizePass();
std::unique_ptr<mlir::Pass> createSpecializeParallelPass();
std::unique_ptr<mlir::Pass> createSplitIntoNestedExecutionStepsPass();
std::unique_ptr<mlir::Pass> createOrganizeExecutionStepsPass();
std::unique_ptr<mlir::Pass> createInlineNestedMapPass();
std::unique_ptr<mlir::Pass> createPrepareLoweringPass();
std::unique_ptr<mlir::Pass> createMemoryMgmtPass();
std::unique_ptr<mlir::Pass> createCommonPiplineEliminationPass();

//GPU-related passes
std::unique_ptr<mlir::Pass> createParallelizeGPUPass();
std::unique_ptr<mlir::Pass> createSpecializeGPUPass();
std::unique_ptr<mlir::Pass> createSplitToDevicesPass();
std::unique_ptr<mlir::Pass> createInsertGPUWarpBuffersPass();
std::unique_ptr<mlir::Pass> createTagHeapOpsPass();

void registerSubOpTransformations();
} // end namespace subop
} // end namespace lingodb::compiler::dialect

#endif //LINGODB_COMPILER_DIALECT_SUBOPERATOR_TRANSFORMS_PASSES_H
