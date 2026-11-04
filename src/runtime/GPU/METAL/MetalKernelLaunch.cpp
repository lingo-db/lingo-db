#include "lingodb/runtime/GPU/METAL/MetalKernelLaunch.h"
#include "lingodb/runtime/GPU/DeviceRTWrapper.h"
#include "lingodb/runtime/GPU/METAL/MetalLaunchGeometry.h"
#include "lingodb/runtime/GPU/METAL/MetalMemoryManager.h"

#include <cstdlib>
#include <iostream>

namespace runtime = lingodb::runtime;

namespace {
bool g_launchCooperative = false;

struct KernelLaunch {
   runtime::MetalMemoryManager& manager;
   MTL::ComputeCommandEncoder* encoder;
   MTL::ComputePipelineState* pipeline;
};
} // namespace

void runtime::DeviceMemoryFuncs::setCooperativeLaunch(int on) { g_launchCooperative = on; }

void* runtime::MetalKernelLaunch::beginKernelLaunch(const char* kernelName) {
   auto& manager = MetalMemoryManager::current();
   MTL::ComputePipelineState* pipeline = manager.pipeline(kernelName);
   return new KernelLaunch{manager, manager.commands().beginKernel(kernelName, pipeline), pipeline};
}

void runtime::MetalKernelLaunch::setHeapBufferArg(void* ctx, int idx) {
   auto* launch = static_cast<KernelLaunch*>(ctx);
   auto& heap = launch->manager.heap();
   launch->encoder->setBuffer(heap.buffer(), heap.deviceRegionOffset(), idx);
}

void runtime::MetalKernelLaunch::setBufferArg(void* ctx, void* devicePtr, int idx) {
   auto* launch = static_cast<KernelLaunch*>(ctx);
   auto& heap = launch->manager.heap();
   launch->encoder->setBuffer(heap.buffer(), heap.offsetOf(devicePtr), idx);
}

void runtime::MetalKernelLaunch::setScalarArg(void* ctx, const void* val, size_t size, int idx) {
   static_cast<KernelLaunch*>(ctx)->encoder->setBytes(val, size, idx);
}

void runtime::MetalKernelLaunch::dispatchKernel(void* ctx, size_t gx, size_t gy, size_t gz, size_t bx, size_t by, size_t bz) {
   auto* launch = static_cast<KernelLaunch*>(ctx);
   size_t grid[3]{gx, gy, gz};
   size_t block[3]{bx, by, bz};
   MetalLaunchGeometry::resolveDispatch(launch->pipeline, g_launchCooperative, grid, block);
   auto& commands = launch->manager.commands();
   commands.setLaunchGeometry(grid, block);
   launch->encoder->dispatchThreadgroups(MTL::Size(grid[0], grid[1], grid[2]), MTL::Size(block[0], block[1], block[2]));
   auto& manager = launch->manager;
   delete launch;
   // A hang then stops right after the last kernel that completed.
   static const bool syncEach = std::getenv("LINGODB_GPU_SYNC_EACH") != nullptr;
   if (syncEach) {
      std::cerr << "[gpu-dispatch] " << commands.lastLaunch().name << std::endl; // names a kernel that never completes
      manager.commitAndWait();
   }
}
