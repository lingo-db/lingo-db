#ifndef LINGODB_RUNTIME_GPU_METALMEMORYMANAGER_H
#define LINGODB_RUNTIME_GPU_METALMEMORYMANAGER_H

#include "lingodb/runtime/GPU/DeviceMemoryManager.h"
#include "lingodb/runtime/GPU/METAL/MetalCommandBatch.h"
#include "lingodb/runtime/GPU/METAL/MetalDevice.h"
#include "lingodb/runtime/GPU/METAL/MetalDiagnostics.h"
#include "lingodb/runtime/GPU/METAL/MetalUnifiedHeap.h"

namespace lingodb::runtime {

class MetalMemoryManager : public DeviceMemoryManager {
   public:
   MetalMemoryManager();
   static MetalMemoryManager& current();

   MetalUnifiedHeap& heap() { return unifiedHeap; }
   MetalCommandBatch& commands() { return batch; }
   MTL::ComputePipelineState* pipeline(const char* kernelName) { return device.pipeline(kernelName); }
   void loadLibrary(const char* path) { device.loadLibrary(path); }
   void startGpuCapture() { diagnostics.startCapture(); }
   void stopGpuCapture() { diagnostics.stopCapture(); }
   // Every host read of device-written data must call this first.
   void commitAndWait();

   uint8_t* getPtrForArray(size_t arraySize) override;
   uint8_t* getZeroedPtrForArray(size_t arraySize) override;
   void freeArray(uint8_t* devicePtr, bool possiblyRelease = false) override {}

   uint8_t* fetchArray(uint8_t* hostPtr, size_t arraySize, bool sync) override;
   void moveToDevice(uint8_t* hostPtr, uint8_t* devicePtr, int64_t numBytes, bool sync) override;
   void moveFromDevice(uint8_t* hostPtr, uint8_t* devicePtr, int64_t numBytes) override;
   void fillSlots(uint8_t* firstSlotState, size_t slotStride, size_t numSlots, const uint8_t* hostState, size_t stateSize) override;

   uint8_t* getThreadStream() override { return reinterpret_cast<uint8_t*>(device.device()); }
   void syncStream(uint8_t* streamPtr = nullptr) override {}

   uint32_t getSMCount() override;
   uint32_t getMaxResidentBlocks() override;
   LaunchGeometry getScanLaunchGeometry(int64_t numBatches, bool probes, int32_t warpBufferBytes) override;

   void beginQuery() override { queryEpoch++; }
   uint64_t currentQuery() const override { return queryEpoch; }
   bool keepsArraysAcrossQueries() const override { return false; }
   void warmUpDevice() override;
   void resetPerQuery() override;

   private:
   // Declaration order is construction order: diagnostics watches the heap, the batch reports
   // to diagnostics.
   MetalDevice device;
   MetalUnifiedHeap unifiedHeap;
   MetalDiagnostics diagnostics;
   MetalCommandBatch batch;
   uint64_t queryEpoch{1};
};

} // namespace lingodb::runtime

#endif // LINGODB_RUNTIME_GPU_METALMEMORYMANAGER_H
