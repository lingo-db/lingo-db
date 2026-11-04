#ifndef LINGODB_RUNTIME_GPU_METAL_METALLAUNCHGEOMETRY_H
#define LINGODB_RUNTIME_GPU_METAL_METALLAUNCHGEOMETRY_H

#include "lingodb/runtime/GPU/DeviceMemoryManager.h"
#include <Metal/Metal.hpp>

#include <cstddef>
#include <cstdint>

namespace lingodb::runtime {

// Launch sizing as the CUDA/HIP wrappers' mgpuLaunchKernel does it. Metal has no occupancy query
// beyond a pipeline's maxTotalThreadsPerThreadgroup, so a core is taken to hold the device's
// maxThreadsPerThreadgroup threads; the core count comes from the IORegistry.
struct MetalLaunchGeometry {
   // Queries the device once, outside the timed execution.
   static void init(MTL::Device* device);
   static uint32_t coreCount();
   // Apple GPUs run 32-lane simdgroups; the device runtime assumes it (kGpuWarpSize).
   static constexpr uint32_t kSimdWidth = 32;
   // The simdgroups the device holds at once (cudaRT: SMs x maxThreadsPerSM / warpSize).
   static uint32_t residentSimdgroups();
   // Caps the auto-sized grids; the kernel-local slot arrays are sized for it.
   static uint32_t maxResidentThreadgroups();
   static DeviceMemoryManager::LaunchGeometry scan(int32_t warpBufferBytes);
   // Resolves -1 (auto-size) dimensions in place: block -1 takes the block with the most resident
   // threads per core (the largest among ties), grid -1 fills every core at the resolved block.
   static void resolveDispatch(MTL::ComputePipelineState* pipeline, bool cooperative, size_t grid[3], size_t block[3]);
};

} // namespace lingodb::runtime

#endif // LINGODB_RUNTIME_GPU_METAL_METALLAUNCHGEOMETRY_H
