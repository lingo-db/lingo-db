#ifndef LINGODB_RUNTIME_GPU_DEVICEMEMORYMANAGER_H
#define LINGODB_RUNTIME_GPU_DEVICEMEMORYMANAGER_H

#include <cstddef>
#include <cstdint>
#include <memory>

namespace lingodb::runtime {

// The host side of a GPU backend, one per Session. Generated code reaches it through
// DeviceMemoryFuncs.
class DeviceMemoryManager {
   public:
   virtual ~DeviceMemoryManager() = default;

   // A zero-size request returns nullptr.
   virtual uint8_t* getPtrForArray(size_t arraySize) = 0;
   virtual uint8_t* getZeroedPtrForArray(size_t arraySize) = 0;
   virtual void freeArray(uint8_t* devicePtr, bool possiblyRelease = false) = 0;

   // The device copy of a host array; backends may keep it cached across queries.
   virtual uint8_t* fetchArray(uint8_t* hostPtr, size_t arraySize, bool sync) = 0;
   virtual void moveToDevice(uint8_t* hostPtr, uint8_t* devicePtr, int64_t numBytes, bool sync) = 0;
   virtual void moveFromDevice(uint8_t* hostPtr, uint8_t* devicePtr, int64_t numBytes) = 0;
   // Copies hostState to numSlots device slots, slotStride bytes apart.
   virtual void fillSlots(uint8_t* firstSlotState, size_t slotStride, size_t numSlots, const uint8_t* hostState, size_t stateSize) = 0;

   virtual uint8_t* getThreadStream() = 0;
   virtual void syncStream(uint8_t* streamPtr = nullptr) = 0;

   virtual uint32_t getSMCount() = 0;
   // Persistent per-worker local-state arrays are sized for this (x {1|32|1024} by locality).
   virtual uint32_t getMaxResidentBlocks() = 0;
   struct LaunchGeometry {
      int64_t gridDimX;
      int64_t blockDimX;
   };
   // An auto-sized grid (-1) and a block that is auto-sized (-1) or limited so that every warp's
   // buffered tuples (`warpBufferBytes` per warp, 0 if none) fit the warp-buffer scratch.
   virtual LaunchGeometry getScanLaunchGeometry(int64_t numBatches, bool probes, int32_t warpBufferBytes) = 0;

   // Per query, in this order. Whoever caches fetched device pointers across queries must re-fetch
   // them when currentQuery() changes.
   virtual void beginQuery() = 0;
   virtual uint64_t currentQuery() const = 0;
   // False when resetPerQuery reclaims every array (Metal rewinds its host region): device metadata
   // cached across queries, not only fetched column data, is then stale in the next query.
   virtual bool keepsArraysAcrossQueries() const { return true; }
   virtual void releaseStaleArrays() {}
   virtual void warmUpDevice() {}
   virtual void resetPerQuery() {}
};

// Defined by the GPU backend of the build.
std::unique_ptr<DeviceMemoryManager> createDeviceMemoryManager();

} // namespace lingodb::runtime

#endif //LINGODB_RUNTIME_GPU_DEVICEMEMORYMANAGER_H
