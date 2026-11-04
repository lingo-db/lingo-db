#include "lingodb/runtime/GPU/METAL/MetalMemoryManager.h"
#include "lingodb/runtime/ExecutionContext.h"
#include "lingodb/runtime/GPU/METAL/MetalKernelLaunch.h"
#include "lingodb/runtime/GPU/METAL/MetalLaunchGeometry.h"

#include <cstring>

namespace runtime = lingodb::runtime;

runtime::MetalMemoryManager::MetalMemoryManager()
   : unifiedHeap(device.device(), device.queue()), diagnostics(device.device(), unifiedHeap), batch(device, diagnostics) {
   MetalLaunchGeometry::init(device.device());
}

runtime::MetalMemoryManager& runtime::MetalMemoryManager::current() {
   return static_cast<MetalMemoryManager&>(getCurrentExecutionContext()->getGPUMemManager());
}

void runtime::MetalMemoryManager::commitAndWait() {
   batch.commitAndWait();
   unifiedHeap.throwIfDeviceRegionExhausted();
}

uint8_t* runtime::MetalMemoryManager::getPtrForArray(size_t arraySize) {
   return unifiedHeap.hostAlloc(arraySize);
}

// No zeroing needed: the host region ahead of the bump head is always zero. The constructor zeroes
// the whole buffer, resetPerQuery re-zeroes what a query used, and nothing is freed in between.
// (Zeroing per array used to dominate GPU time.) Callers must not touch a zeroed array from the
// host before its consuming kernel ran.
uint8_t* runtime::MetalMemoryManager::getZeroedPtrForArray(size_t arraySize) {
   return getPtrForArray(arraySize);
}

uint8_t* runtime::MetalMemoryManager::fetchArray(uint8_t* hostPtr, size_t arraySize, bool /*sync*/) {
   uint8_t* devicePtr = unifiedHeap.hostAlloc(arraySize);
   std::memcpy(unifiedHeap.toHost(devicePtr), hostPtr, arraySize);
   return devicePtr;
}

void runtime::MetalMemoryManager::moveToDevice(uint8_t* hostPtr, uint8_t* devicePtr, int64_t numBytes, bool /*sync*/) {
   std::memcpy(unifiedHeap.toHost(devicePtr), hostPtr, numBytes);
}

void runtime::MetalMemoryManager::moveFromDevice(uint8_t* hostPtr, uint8_t* devicePtr, int64_t numBytes) {
   commitAndWait();
   std::memcpy(hostPtr, unifiedHeap.toHost(devicePtr), numBytes);
}

void runtime::MetalMemoryManager::fillSlots(uint8_t* firstSlotState, size_t slotStride, size_t numSlots, const uint8_t* hostState, size_t stateSize) {
   if (numSlots == 0 || stateSize == 0) return;
   std::memcpy(unifiedHeap.toHost(firstSlotState), hostState, stateSize);
   if (numSlots > 1) {
      const uint32_t wordAligned = (reinterpret_cast<uintptr_t>(firstSlotState) | slotStride | stateSize) % sizeof(uint64_t) == 0;
      const uint64_t words = wordAligned ? stateSize / sizeof(uint64_t) : stateSize;
      const uint64_t stride = slotStride, slots = numSlots, size = stateSize;
      void* ctx = MetalKernelLaunch::beginKernelLaunch("metalRT::fillSlots");
      MetalKernelLaunch::setBufferArg(ctx, firstSlotState, 0);
      MetalKernelLaunch::setScalarArg(ctx, &stride, sizeof(stride), 1);
      MetalKernelLaunch::setScalarArg(ctx, &slots, sizeof(slots), 2);
      MetalKernelLaunch::setScalarArg(ctx, &size, sizeof(size), 3);
      MetalKernelLaunch::setScalarArg(ctx, &wordAligned, sizeof(wordAligned), 4);
      MetalKernelLaunch::dispatchKernel(ctx, -1, 1, 1, -1, 1, 1);
   }
}

uint32_t runtime::MetalMemoryManager::getSMCount() {
   return MetalLaunchGeometry::coreCount();
}

uint32_t runtime::MetalMemoryManager::getMaxResidentBlocks() {
   return MetalLaunchGeometry::maxResidentThreadgroups();
}

runtime::DeviceMemoryManager::LaunchGeometry runtime::MetalMemoryManager::getScanLaunchGeometry(int64_t /*numBatches*/, bool /*probes*/, int32_t warpBufferBytes) {
   return MetalLaunchGeometry::scan(warpBufferBytes);
}

// Moves two one-time costs out of the timed execution: the GPU's first read of host-written memory
// (per cache line, so every line uploaded so far is read; one read per page is not enough) and the
// driver's setup of the first command buffer and compute dispatch (~1ms).
void runtime::MetalMemoryManager::warmUpDevice() {
   if (device.hasLibrary()) {
      const uint64_t words = unifiedHeap.hostRegionUsed() / 16;
      auto* encoder = batch.commandBuffer()->computeCommandEncoder();
      encoder->setComputePipelineState(device.pipeline("metalRT::deviceWarmup"));
      encoder->setBuffer(unifiedHeap.buffer(), 0, 0);
      encoder->setBytes(&words, sizeof(words), 1);
      encoder->dispatchThreadgroups(MTL::Size(words ? 1024 : 1, 1, 1), MTL::Size(256, 1, 1));
      encoder->endEncoding();
   }
   commitAndWait();
}

// The query's own commits reported its device faults; reporting them here again would also skip
// the rewind below.
void runtime::MetalMemoryManager::resetPerQuery() {
   batch.commitAndWait();
   if (const size_t used = unifiedHeap.hostRegionUsed()) {
      auto* blit = batch.blitEncoder();
      blit->fillBuffer(unifiedHeap.buffer(), NS::Range::Make(0, used), 0);
      blit->endEncoding();
      batch.commitAndWait();
   }
   unifiedHeap.rewindDeviceRegion();
   unifiedHeap.rewindHostRegion();
}

std::unique_ptr<runtime::DeviceMemoryManager> runtime::createDeviceMemoryManager() {
   return std::make_unique<MetalMemoryManager>();
}
