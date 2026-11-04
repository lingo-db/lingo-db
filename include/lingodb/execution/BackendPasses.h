#ifndef LINGODB_EXECUTION_BACKENDPASSES_H
#define LINGODB_EXECUTION_BACKENDPASSES_H
#include <memory>
#include <string>

#include <mlir/Pass/Pass.h>
namespace lingodb::execution {
std::unique_ptr<mlir::Pass> createDecomposeTuplePass();
std::unique_ptr<mlir::Pass> createGpuPrecompilePtxPass();
/// `compilationTarget` and `toolkitPath` mirror GpuModuleToBinaryPassOptions
/// ("isa" / "binary" / "fatbin", ...). The toolkit path is what points the ROCDL
/// serializer at the ROCm device libs and ld.lld.
std::unique_ptr<mlir::Pass> createGpuModuleToBinaryParallelPass(const std::string& compilationTarget,
                                                                const std::string& toolkitPath);
void registerBackendPasses();
} // namespace lingodb::execution
#endif //LINGODB_EXECUTION_BACKENDPASSES_H
