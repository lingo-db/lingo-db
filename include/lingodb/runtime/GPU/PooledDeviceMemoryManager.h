#ifndef LINGODB_RUNTIME_GPU_POOLEDDEVICEMEMORYMANAGER_H
#define LINGODB_RUNTIME_GPU_POOLEDDEVICEMEMORYMANAGER_H

#include "lingodb/runtime/GPU/DeviceMemoryManager.h"
#include "lingodb/runtime/GPU/MemoryPool.h"

#include <list>
#include <mutex>
#include <unordered_map>

namespace lingodb::runtime {

// The CUDA/HIP manager: a DeviceMemoryPool plus a cache of fetched arrays keyed by host address.
// A cached array stays pinned for the query that fetched it; arrays of earlier queries are evicted
// when the device runs full.
class PooledDeviceMemoryManager : public DeviceMemoryManager {
   public:
   explicit PooledDeviceMemoryManager(std::unique_ptr<DeviceMemoryPool> pool) : memoryPool(std::move(pool)) {}
   ~PooledDeviceMemoryManager() override;

   uint8_t* getPtrForArray(size_t arraySize) override;
   uint8_t* getZeroedPtrForArray(size_t arraySize) override;
   void freeArray(uint8_t* devicePtr, bool possiblyRelease = false) override;

   uint8_t* fetchArray(uint8_t* hostPtr, size_t arraySize, bool sync) override;
   void moveToDevice(uint8_t* hostPtr, uint8_t* devicePtr, int64_t numBytes, bool sync) override;
   void moveFromDevice(uint8_t* hostPtr, uint8_t* devicePtr, int64_t numBytes) override;
   void fillSlots(uint8_t* firstSlotState, size_t slotStride, size_t numSlots, const uint8_t* hostState, size_t stateSize) override;

   uint8_t* getThreadStream() override;
   void syncStream(uint8_t* streamPtr = nullptr) override;

   uint32_t getSMCount() override;
   uint32_t getMaxResidentBlocks() override;
   LaunchGeometry getScanLaunchGeometry(int64_t numBatches, bool probes, int32_t warpBufferBytes) override;

   void beginQuery() override;
   uint64_t currentQuery() const override { return queryEpoch; }
   // Evicts arrays of earlier queries until a quarter of the device is free again: allocations
   // outside this manager (kernel launches, the runtime's hash tables) cannot evict on demand.
   void releaseStaleArrays() override;

   private:
   using StateTracker = std::unordered_map<uint8_t*, std::pair<DeviceStateStatus, std::list<uint8_t*>::iterator>>;

   DeviceArrayToken getPtrForStateArray(uint8_t* hostPtr, size_t arraySize);
   void freeStateArrayByIter(StateTracker::iterator it, bool possiblyRelease = false);
   // Caller holds cacheMtx.
   uint64_t evict(uint64_t evictForSize);
   void unpinStaleStates(); // caller holds cacheMtx

   std::unique_ptr<DeviceMemoryPool> memoryPool;
   // The iterator points into evictionQueue while the array is unpinned, else end().
   StateTracker statesOnDevice;
   std::list<uint8_t*> evictionQueue;
   std::mutex cacheMtx;
   uint64_t queryEpoch{1};
};

} // namespace lingodb::runtime

#endif //LINGODB_RUNTIME_GPU_POOLEDDEVICEMEMORYMANAGER_H
