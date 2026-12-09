#include "lingodb/execution/BackendPasses.h"

#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Parallel.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>

using namespace mlir;

// NVIDIA-only. The pass exists to move the driver's PTX->SASS JIT off the execution
// timeline; on AMD/ROCm the ROCDL serializer already emits a fully compiled HSACO, so
// hipModuleLoadData has nothing left to JIT and the whole pass is a no-op there. The
// wrappers below only exist in vendored/CudaRuntimeWrappers.cpp, not in the HIP one,
// so the references have to be compiled out too -- not just skipped at runtime.
#if GPU_ENABLED == 1 && defined(LINGODB_GPU_CUDA)
#define LINGODB_GPU_PRECOMPILE_PTX 1
// Compiles the given PTX to a CUmodule (driver JIT) and stores it in the in-memory
// kernel cache keyed by the PTX text. No-op if already cached.
extern "C" unsigned long long mgpuPrecompilePtx(const char* ptx, size_t len, int optLevel);
extern "C" int mgpuFormatPtxToken(unsigned long long key, char* out, int outSize);
#endif

namespace {
// Runs after createGpuModuleToBinaryPass (isa target): walks the emitted
// gpu.binary objects, and for every PTX object compiles it *now* (compile time)
// into the runtime kernel cache. The runtime's mgpuModuleLoadJIT then finds the
// module already cached and its load degenerates to a lookup -- moving the
// PTX->SASS JIT off the execution timeline and making it pay-once across repeated
// executions of the same query.
struct GpuPrecompilePtxPass
   : public PassWrapper<GpuPrecompilePtxPass, OperationPass<ModuleOp>> {
   MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(GpuPrecompilePtxPass)

   StringRef getArgument() const final { return "gpu-precompile-ptx"; }
   StringRef getDescription() const final {
      return "Compile emitted PTX into the in-memory kernel cache at compile "
             "time so the runtime module load becomes a cache lookup.";
   }

   void runOnOperation() override {
#ifdef LINGODB_GPU_PRECOMPILE_PTX
      // mgpuPrecompilePtx splits PTX->cubin compilation (off-context, via
      // ptxas-as-a-library) from the cheap context-bound module load, so the heavy
      // compile parallelizes across kernels. Do it in parallel by default;
      // LINGODB_GPU_SEQ_JIT / LINGODB_GPU_TIME_PASSES are measurement knobs.
      llvm::SmallVector<StringRef> ptxBlobs;
      llvm::SmallVector<std::string> names;
      // (binary op, index of the object within its `objects` array) for each PTX blob, so the
      // payload can be swapped for a cache token once it has been compiled.
      llvm::SmallVector<std::pair<gpu::BinaryOp, unsigned>> objectSites;
      getOperation().walk([&](gpu::BinaryOp binaryOp) {
         for (auto [idx, objAttr] : llvm::enumerate(binaryOp.getObjects())) {
            auto object = dyn_cast<gpu::ObjectAttr>(objAttr);
            if (!object || object.getFormat() != gpu::CompilationTarget::Assembly)
               continue;
            ptxBlobs.push_back(object.getObject().getValue());
            names.push_back(binaryOp.getSymName().str());
            objectSites.push_back({binaryOp, static_cast<unsigned>(idx)});
         }
      });
      bool par = !std::getenv("LINGODB_GPU_SEQ_JIT");
      bool timeIt = std::getenv("LINGODB_GPU_TIME_PASSES");
      // Device (PTX->SASS / ptxas) optimization level; default O3.
      int ptxasOpt = 3;
      if (const char* e = std::getenv("LINGODB_GPU_PTXAS_OPT")) ptxasOpt = std::atoi(e);
      llvm::SmallVector<double> perKernel(ptxBlobs.size(), 0.0);
      llvm::SmallVector<unsigned long long> keys(ptxBlobs.size(), 0);
      auto one = [&](size_t i) {
         auto k0 = std::chrono::high_resolution_clock::now();
         keys[i] = mgpuPrecompilePtx(ptxBlobs[i].data(), ptxBlobs[i].size(), ptxasOpt);
         perKernel[i] = std::chrono::duration_cast<std::chrono::microseconds>(
                           std::chrono::high_resolution_clock::now() - k0)
                           .count() /
            1000.0;
      };
      auto t0 = std::chrono::high_resolution_clock::now();
      if (par) {
         llvm::parallelFor(0, ptxBlobs.size(), one);
      } else {
         for (size_t i = 0; i < ptxBlobs.size(); i++) one(i);
      }
      // Swap each successfully precompiled PTX payload for its fixed-size cache token. Serial and
      // after the parallel region: this mutates the IR. Blobs that failed to compile (key == 0) keep
      // their PTX so the runtime can still fall back to compiling them itself.
      if (!std::getenv("LINGODB_GPU_NO_PTX_TOKEN")) {
         llvm::DenseMap<Operation*, llvm::SmallVector<Attribute>> rewritten;
         for (size_t i = 0; i < objectSites.size(); i++) {
            if (!keys[i]) continue;
            auto [binaryOp, idx] = objectSites[i];
            char tokenBuf[64];
            int n = mgpuFormatPtxToken(keys[i], tokenBuf, sizeof(tokenBuf));
            if (!n) continue;
            auto& objects = rewritten.try_emplace(binaryOp.getOperation(),
                                                  llvm::SmallVector<Attribute>(binaryOp.getObjects().begin(),
                                                                               binaryOp.getObjects().end()))
                               .first->second;
            auto object = cast<gpu::ObjectAttr>(objects[idx]);
            objects[idx] = gpu::ObjectAttr::get(
               object.getTarget(), object.getFormat(),
               StringAttr::get(&getContext(), StringRef(tokenBuf, n)),
               object.getProperties(), object.getKernels());
         }
         for (auto& [op, objects] : rewritten) {
            cast<gpu::BinaryOp>(op).setObjectsAttr(ArrayAttr::get(&getContext(), objects));
         }
      }
      if (timeIt) {
         auto t1 = std::chrono::high_resolution_clock::now();
         double sum = 0, mx = 0;
         for (double d : perKernel) {
            sum += d;
            mx = std::max(mx, d);
         }
         llvm::errs() << "[timepass] jit(" << (par ? "PAR" : "SEQ") << ", n=" << ptxBlobs.size()
                      << ") wall=" << std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / 1000.0
                      << "ms  sum=" << sum << "ms  max=" << mx << "ms  ideal(sum/24)=" << sum / 24.0 << "ms\n";
         if (std::getenv("LINGODB_GPU_TIME_KERNELS")) {
            llvm::SmallVector<std::pair<double, std::string>> sorted;
            for (size_t i = 0; i < ptxBlobs.size(); i++)
               sorted.push_back({perKernel[i], names[i]});
            std::sort(sorted.begin(), sorted.end(), [](auto& a, auto& b) { return a.first > b.first; });
            for (auto& [ms, name] : sorted)
               llvm::errs() << "    jit " << llvm::format("%7.1f", ms) << "ms  " << name << "\n";
         }
      }
#endif
   }
};
} // namespace

std::unique_ptr<mlir::Pass> lingodb::execution::createGpuPrecompilePtxPass() {
   return std::make_unique<GpuPrecompilePtxPass>();
}
