#ifndef LINGODB_COMPILER_CONVERSION_SUBOPTOCONTROLFLOW_SUBOPTOCONTROLFLOWPASS_H
#define LINGODB_COMPILER_CONVERSION_SUBOPTOCONTROLFLOW_SUBOPTOCONTROLFLOWPASS_H
#include "mlir/Pass/Pass.h"
#include <memory>

namespace lingodb::compiler::dialect {
namespace subop {
// Module attribute set by the lowering for GPU plans: an array with one [data source description,
// scanned members (JSON array)] string pair per table scan that runs on the GPU. Those tables are
// uploaded before the timed execution (runtime::DataSource::preloadForGPUScan), right after the
// lowering (execution::SubOpLoweringStep).
constexpr const char* gpuTableScansAttrName = "lingodb.gpu_table_scans";
void setCompressionEnabled(bool compressionEnabled);
// Lower the per-entry locks as the 32-bit words the GPU lock functions need (GPU mode).
void setGPUEntryLocks(bool gpuEntryLocks);
std::unique_ptr<mlir::Pass> createLowerSubOpPass();
void registerSubOpToControlFlowConversionPasses();
void createLowerSubOpPipeline(mlir::OpPassManager& pm);
} // end namespace subop
} // end namespace lingodb::compiler::dialect
#endif //LINGODB_COMPILER_CONVERSION_SUBOPTOCONTROLFLOW_SUBOPTOCONTROLFLOWPASS_H
