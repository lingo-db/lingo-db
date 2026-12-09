#include "lingodb/execution/BackendPasses.h"

#include "mlir/Dialect/GPU/IR/CompilationInterfaces.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/Parallel.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <optional>

using namespace mlir;

namespace {
// Parallel replacement for upstream createGpuModuleToBinaryPass. The upstream
// pass walks all gpu.modules and serializes each (LLVM IR -> PTX / fatbin) one
// at a time. Device serialization is CPU-bound and fully independent per module,
// so we serialize all modules concurrently over the LLVM thread pool and only
// build the resulting gpu.binary ops sequentially (cheap). Requires the
// MLIRContext to have multithreading enabled so the concurrent IR reads inside
// serializeToObject are safe -- lowerToLLVMWithGPU enables it for this phase.
struct GpuModuleToBinaryParallelPass
   : public PassWrapper<GpuModuleToBinaryParallelPass, OperationPass<ModuleOp>> {
   MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(GpuModuleToBinaryParallelPass)

   gpu::CompilationTarget target;
   // Passed straight to gpu::TargetOptions; the ROCDL serializer resolves the ROCm
   // device libs (ocml/ockl) and ld.lld relative to it, so it must not be dropped.
   std::string toolkitPath;
   GpuModuleToBinaryParallelPass(gpu::CompilationTarget target, std::string toolkitPath)
      : target(target), toolkitPath(std::move(toolkitPath)) {}

   StringRef getArgument() const final { return "gpu-module-to-binary-parallel"; }
   StringRef getDescription() const final {
      return "Serialize gpu.modules to gpu.binary objects, one module per thread.";
   }

   void runOnOperation() override {
      ModuleOp moduleOp = getOperation();
      llvm::SmallVector<gpu::GPUModuleOp> mods;
      moduleOp.walk([&](gpu::GPUModuleOp m) { mods.push_back(m); });
      if (mods.empty())
         return;

      // Serialize every module; results are index-aligned with mods.
      llvm::SmallVector<std::optional<llvm::SmallVector<char, 0>>> objects(mods.size());
      llvm::SmallVector<double> perMod(mods.size(), 0.0);
      std::atomic<bool> failed{false};
      auto serializeOne = [&](size_t i) {
         auto k0 = std::chrono::high_resolution_clock::now();
         auto targetAttr = dyn_cast<gpu::TargetAttrInterface>(mods[i].getTargetsAttr()[0]);
         if (!targetAttr) {
            failed.store(true);
            return;
         }
         gpu::TargetOptions opts(toolkitPath, {}, {}, {}, target);
         auto obj = targetAttr.serializeToObject(mods[i], opts);
         if (!obj) {
            failed.store(true);
            return;
         }
         objects[i] = std::move(obj);
         perMod[i] = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::high_resolution_clock::now() - k0)
                        .count() /
            1000.0;
      };
      bool seq = std::getenv("LINGODB_GPU_SEQ_SERIALIZE");
      bool timeIt = std::getenv("LINGODB_GPU_TIME_PASSES");
      auto t0 = std::chrono::high_resolution_clock::now();
      if (seq) {
         for (size_t i = 0; i < mods.size(); i++) serializeOne(i);
      } else {
         llvm::parallelFor(0, mods.size(), serializeOne);
      }
      if (timeIt) {
         auto t1 = std::chrono::high_resolution_clock::now();
         double sum = 0, mx = 0;
         for (double d : perMod) {
            sum += d;
            mx = std::max(mx, d);
         }
         llvm::errs() << "[timepass] serialize(" << (seq ? "SEQ" : "PAR") << ", n=" << mods.size()
                      << ") wall=" << std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / 1000.0
                      << "ms  sum=" << sum << "ms  max=" << mx << "ms  ideal(sum/24)=" << sum / 24.0 << "ms\n";
         if (std::getenv("LINGODB_GPU_TIME_KERNELS")) {
            llvm::SmallVector<std::pair<double, std::string>> sorted;
            for (size_t i = 0; i < mods.size(); i++)
               sorted.push_back({perMod[i], mods[i].getSymName().str()});
            std::sort(sorted.begin(), sorted.end(), [](auto& a, auto& b) { return a.first > b.first; });
            for (auto& [ms, name] : sorted)
               llvm::errs() << "    serialize " << llvm::format("%7.1f", ms) << "ms  " << name << "\n";
         }
      }
      if (failed.load()) {
         signalPassFailure();
         return;
      }

      // Build the gpu.binary ops sequentially (mutates IR -- not thread safe).
      auto* ctx = &getContext();
      OpBuilder builder(ctx);
      for (size_t i = 0; i < mods.size(); i++) {
         gpu::GPUModuleOp m = mods[i];
         Attribute targetAttr = m.getTargetsAttr()[0];
         auto objStr = StringAttr::get(ctx, StringRef(objects[i]->data(), objects[i]->size()));
         auto objAttr = gpu::ObjectAttr::get(targetAttr, target, objStr);
         auto objsArr = ArrayAttr::get(ctx, {objAttr});
         builder.setInsertionPoint(m);
         builder.create<gpu::BinaryOp>(m.getLoc(), m.getSymName(),
                                       gpu::SelectObjectAttr::get(ctx, nullptr), objsArr);
         m.erase();
      }
   }
};
} // namespace

std::unique_ptr<mlir::Pass> lingodb::execution::createGpuModuleToBinaryParallelPass(
   const std::string& compilationTarget, const std::string& toolkitPath) {
   // Same spellings gpu-module-to-binary accepts.
   auto target = llvm::StringSwitch<mlir::gpu::CompilationTarget>(compilationTarget)
                    .Case("offloading", mlir::gpu::CompilationTarget::Offload)
                    .Case("assembly", mlir::gpu::CompilationTarget::Assembly)
                    .Case("isa", mlir::gpu::CompilationTarget::Assembly)
                    .Case("binary", mlir::gpu::CompilationTarget::Binary)
                    .Case("bin", mlir::gpu::CompilationTarget::Binary)
                    .Case("fatbinary", mlir::gpu::CompilationTarget::Fatbin)
                    .Case("fatbin", mlir::gpu::CompilationTarget::Fatbin)
                    .Default(mlir::gpu::CompilationTarget::Fatbin);
   return std::make_unique<GpuModuleToBinaryParallelPass>(target, toolkitPath);
}
