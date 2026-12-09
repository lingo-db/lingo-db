#include "lingodb/runtime/GPU/Properties.h"
#include "lingodb/runtime/GPU/CUDA/CudaUtils.cuh"
#include "lingodb/utility/Setting.h"

#include <algorithm>
#include <string>

namespace {
// Optional override (env LINGODB_GPU_ARCH), e.g. "gfx90a" / "sm_90". Empty -> autodetect.
lingodb::utility::GlobalSetting<std::string> gpuArchSetting("system.gpu.arch", "");
#ifdef LINGODB_GPU_CUDA
// Ceiling on the reported compute capability. The NVVM serializer has to emit PTX
// the linked ptxas/driver understands; a newer card than the toolkit supports would
// otherwise produce an unusable target.
lingodb::utility::GlobalSetting<int64_t> maxCudaArch("system.cuda.max_arch", 120);
#endif
} // namespace

// Returns the device target string for the MLIR attach-target `chip`: "sm_NN" for
// the NVVM path, "gfxNNN" for ROCDL. hipDeviceProp_t::gcnArchName looks like
// "gfx90a:sramecc+:xnack-"; strip the feature suffix so the result is a plain ISA
// name the serializer accepts.
std::string lingodb::runtime::gpu::getChipStr(uint32_t deviceId) {
   std::string override = gpuArchSetting.getValue();
   if (!override.empty()) {
      return override;
   }
#ifdef LINGODB_GPU_CUDA
   int major, minor;
   CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, deviceId));
   CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, deviceId));
   int64_t fullVersion = major * 10 + minor;
   fullVersion = std::min(fullVersion, maxCudaArch.getValue());
   return "sm_" + std::to_string(fullVersion);
#else
   hipDeviceProp_t props;
   CHECK_CUDA_ERROR(hipGetDeviceProperties(&props, deviceId));
   std::string arch(props.gcnArchName);
   auto colon = arch.find(':');
   if (colon != std::string::npos) {
      arch = arch.substr(0, colon);
   }
   return arch;
#endif
}
