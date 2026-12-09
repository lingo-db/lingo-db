#ifndef LINGODB_RUNTIME_GPU_METAL_METALCOMMANDBATCH_H
#define LINGODB_RUNTIME_GPU_METAL_METALCOMMANDBATCH_H

#include "lingodb/runtime/GPU/METAL/MetalDiagnostics.h"
#include <Metal/Metal.hpp>

#include <vector>

namespace lingodb::runtime {
class MetalDevice;

// All GPU work between two host readbacks goes into one command buffer: one driver round trip
// (~0.2ms) instead of one per kernel. So syncStream is a no-op, and host reads of device-written
// data commit first. Dispatches share one serial compute encoder (in-order, writes visible to the
// next); fewer encoders mean less driver prep.
class MetalCommandBatch {
   public:
   MetalCommandBatch(MetalDevice& device, MetalDiagnostics& diagnostics);
   ~MetalCommandBatch();
   MetalCommandBatch(const MetalCommandBatch&) = delete;
   MetalCommandBatch& operator=(const MetalCommandBatch&) = delete;

   MTL::CommandBuffer* commandBuffer();
   MTL::ComputeCommandEncoder* beginKernel(const char* kernelName, MTL::ComputePipelineState* pipeline);
   void setLaunchGeometry(const size_t grid[3], const size_t block[3]);
   const MetalLaunchRecord& lastLaunch() const { return launches.back(); }
   // The caller ends it.
   MTL::BlitCommandEncoder* blitEncoder();

   void commitAndWait();

   private:
   MTL::ComputeCommandEncoder* sharedComputeEncoder();
   void endComputeEncoder();

   MetalDevice& device;
   MetalDiagnostics& diagnostics;
   MTL::CommandBuffer* openCommandBuffer{nullptr};
   MTL::CommandBufferDescriptor* openDescriptor{nullptr};
   // Autoreleased metal-cpp objects leak without an enclosing pool (metal-cpp README).
   NS::AutoreleasePool* autoreleasePool{nullptr};
   MTL::ComputeCommandEncoder* computeEncoder{nullptr};
   std::vector<MetalLaunchRecord> launches;
};

} // namespace lingodb::runtime

#endif // LINGODB_RUNTIME_GPU_METAL_METALCOMMANDBATCH_H
