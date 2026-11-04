#include "lingodb/runtime/GPU/METAL/MetalCommandBatch.h"
#include "lingodb/runtime/GPU/METAL/MetalDevice.h"

#include <cstdio>
#include <stdexcept>
#include <string>

namespace runtime = lingodb::runtime;

runtime::MetalCommandBatch::MetalCommandBatch(MetalDevice& device, MetalDiagnostics& diagnostics) : device(device), diagnostics(diagnostics) {}

runtime::MetalCommandBatch::~MetalCommandBatch() {
   if (openCommandBuffer) {
      endComputeEncoder();
      openDescriptor->release();
      autoreleasePool->release();
   }
}

MTL::CommandBuffer* runtime::MetalCommandBatch::commandBuffer() {
   if (!openCommandBuffer) {
      autoreleasePool = NS::AutoreleasePool::alloc()->init();
      openDescriptor = MTL::CommandBufferDescriptor::alloc()->init();
      openDescriptor->setErrorOptions(MTL::CommandBufferErrorOptionEncoderExecutionStatus);
      openDescriptor->setRetainedReferences(true);
      openCommandBuffer = device.queue()->commandBuffer(openDescriptor);
   }
   return openCommandBuffer;
}

MTL::ComputeCommandEncoder* runtime::MetalCommandBatch::sharedComputeEncoder() {
   if (!computeEncoder) computeEncoder = commandBuffer()->computeCommandEncoder();
   return computeEncoder;
}

void runtime::MetalCommandBatch::endComputeEncoder() {
   if (computeEncoder) {
      computeEncoder->endEncoding();
      computeEncoder = nullptr;
   }
}

MTL::ComputeCommandEncoder* runtime::MetalCommandBatch::beginKernel(const char* kernelName, MTL::ComputePipelineState* pipeline) {
   diagnostics.onLaunch(kernelName);
   launches.push_back({kernelName});
   MTL::ComputeCommandEncoder* encoder = nullptr;
   if (MetalDiagnostics::profileEnabled()) {
      commandBuffer(); // opens the autorelease pool the pass descriptor lives in
      auto* pass = MTL::ComputePassDescriptor::computePassDescriptor();
      if (diagnostics.attachKernelTimestamps(pass, launches.back())) {
         endComputeEncoder();
         computeEncoder = commandBuffer()->computeCommandEncoder(pass);
         encoder = computeEncoder;
      }
   }
   if (!encoder) encoder = sharedComputeEncoder();
   encoder->setComputePipelineState(pipeline);
   return encoder;
}

void runtime::MetalCommandBatch::setLaunchGeometry(const size_t grid[3], const size_t block[3]) {
   auto& launch = launches.back();
   for (int i = 0; i < 3; i++) {
      launch.grid[i] = grid[i];
      launch.block[i] = block[i];
   }
}

MTL::BlitCommandEncoder* runtime::MetalCommandBatch::blitEncoder() {
   commandBuffer();
   endComputeEncoder();
   return openCommandBuffer->blitCommandEncoder();
}

void runtime::MetalCommandBatch::commitAndWait() {
   if (!openCommandBuffer) return;
   endComputeEncoder();
   const double commitTime = MetalDiagnostics::commitStatsEnabled() ? MetalDiagnostics::now() : 0.0;
   openCommandBuffer->commit();
   openCommandBuffer->waitUntilCompleted();
   diagnostics.onCommit(openCommandBuffer, commitTime, launches);
   launches.clear();
   // A failed command buffer leaves its kernels' results undefined: fail the query instead of
   // returning them. Thrown after the cleanup below.
   std::string failure;
   if (openCommandBuffer->status() == MTL::CommandBufferStatusError) {
      NS::Error* err = openCommandBuffer->error();
      failure = err && err->localizedDescription() ? err->localizedDescription()->utf8String() : "(no description)";
   }
   openDescriptor->release();
   openDescriptor = nullptr;
   openCommandBuffer = nullptr;
   // Last: the command buffer lives in this pool.
   autoreleasePool->release();
   autoreleasePool = nullptr;
   if (!failure.empty()) throw std::runtime_error("Metal command buffer failed: " + failure);
}
