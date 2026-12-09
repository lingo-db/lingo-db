#include "lingodb/runtime/GPU/PooledDeviceMemoryManager.h"
#include "lingodb/runtime/GPU/CUDA/WarpBufferSlice.h"

#include <algorithm>
#include <cassert>
#include <stdexcept>
#include <string>
#include <vector>

namespace runtime = lingodb::runtime;

runtime::PooledDeviceMemoryManager::~PooledDeviceMemoryManager() {
   for (const auto& [state, status] : statesOnDevice) {
      freeArray(status.first.devicePtr);
   }
}

uint8_t* runtime::PooledDeviceMemoryManager::fetchArray(uint8_t* hostPtr, const size_t arraySize, bool sync) {
   DeviceArrayToken deviceArrayStatus = getPtrForStateArray(hostPtr, arraySize);
   if (!deviceArrayStatus.cached) {
      memoryPool->moveToDevice(hostPtr, deviceArrayStatus.devicePtr, arraySize, sync);
   }
   return deviceArrayStatus.devicePtr;
}

void runtime::PooledDeviceMemoryManager::moveToDevice(uint8_t* hostPtr, uint8_t* devicePtr, int64_t numBytes, bool sync) {
   memoryPool->moveToDevice(hostPtr, devicePtr, numBytes, sync);
}

void runtime::PooledDeviceMemoryManager::moveFromDevice(uint8_t* hostPtr, uint8_t* devicePtr, int64_t numBytes) {
   memoryPool->moveFromDevice(hostPtr, devicePtr, numBytes);
}

uint8_t* runtime::PooledDeviceMemoryManager::getThreadStream() {
   return memoryPool->getThreadStream();
}

void runtime::PooledDeviceMemoryManager::syncStream(uint8_t* streamPtr) {
   memoryPool->syncThreadStream(streamPtr);
}

uint8_t* runtime::PooledDeviceMemoryManager::getZeroedPtrForArray(const size_t arraySize) {
   uint8_t* ptr = getPtrForArray(arraySize);
   if (arraySize == 0) {
      return ptr;
   }
   memoryPool->memsetZero(ptr, arraySize);
   // The query kernels run on another stream with no ordering against the pool's: without the
   // sync a kernel can read the array before the memset lands (a garbage kernel-local liveCount
   // made the merge's StealBatch loop spin forever).
   memoryPool->syncThreadStream();
   return ptr;
}

void runtime::PooledDeviceMemoryManager::fillSlots(uint8_t* firstSlotState, size_t slotStride, size_t numSlots, const uint8_t* hostState, size_t stateSize) {
   memoryPool->fillSlots(firstSlotState, slotStride, numSlots, hostState, stateSize);
   memoryPool->syncThreadStream(); // see getZeroedPtrForArray
}

uint8_t* runtime::PooledDeviceMemoryManager::getPtrForArray(const size_t arraySize) {
   // Empty results are legal, e.g. TPC-H Q11 at SF10 (its HAVING threshold scales with the total,
   // per-part values do not, so no group qualifies).
   if (arraySize == 0) {
      return nullptr;
   }
   uint8_t* result{nullptr};
   try {
      result = memoryPool->getPtrForArray(arraySize);
   } catch (const std::bad_alloc& e) {
      std::unique_lock<std::mutex> guardAllocate(cacheMtx);
      unpinStaleStates();
      // In batches: a column is thousands of small per-chunk buffers.
      constexpr uint64_t evictionBatch = 256ull * 1024 * 1024;
      while (!result) {
         if (evict(std::max<uint64_t>(arraySize, evictionBatch)) == 0) {
            throw std::runtime_error("GPU out of memory: " + std::to_string(arraySize / (1024 * 1024)) + " MB requested, and no cached array is left to evict");
         }
         try {
            result = memoryPool->getPtrForArray(arraySize);
         } catch (const std::bad_alloc& e) {
         }
      }
   }
   assert(result);
   return result;
}

uint32_t runtime::PooledDeviceMemoryManager::getSMCount() {
   return memoryPool->getSMCount(0);
}

// Auto-sized (-1, see mgpuLaunchKernel), the block at most as many warps as fit their buffered tuples
// in one warp-buffer slice.
runtime::DeviceMemoryManager::LaunchGeometry runtime::PooledDeviceMemoryManager::getScanLaunchGeometry(int64_t numBatches, bool probes, int32_t warpBufferBytes) {
   int64_t blockLimit = -1;
   if (warpBufferBytes > 0) {
      const int64_t warps = std::max<int64_t>(cudaRT::kWarpBufferSliceBytes / warpBufferBytes, 1);
      const int64_t threads = warps * memoryPool->getWarpSize(0);
      if (threads < kMaxThreadsPerBlock) blockLimit = threads;
   }
   return {-1, blockLimit};
}

uint32_t runtime::PooledDeviceMemoryManager::getMaxResidentBlocks() {
   return memoryPool->getSMCount(0) * kBlocksPerSMHeadroom * memoryPool->getBlocksPerSM(0);
}

DeviceArrayToken runtime::PooledDeviceMemoryManager::getPtrForStateArray(uint8_t* hostPtr, const size_t arraySize) {
   {
      std::unique_lock<std::mutex> guard(cacheMtx);
      auto it = statesOnDevice.find(hostPtr);
      if (it != statesOnDevice.end()) {
         it->second.first.pinned++;
         it->second.first.lastUsedQuery = queryEpoch;
         if (it->second.second != evictionQueue.end()) {
            evictionQueue.erase(it->second.second);
            it->second.second = evictionQueue.end();
         }
         return {it->second.first.devicePtr, true};
      }
   }
   uint8_t* allocation = getPtrForArray(arraySize); // may evict, which takes cacheMtx
   assert(allocation && "getPtrForArray either returns an array or throws");
   std::unique_lock<std::mutex> guard(cacheMtx);
   auto [it, inserted] = statesOnDevice.emplace(hostPtr, std::make_pair(DeviceStateStatus{allocation, arraySize, 1, queryEpoch}, evictionQueue.end()));
   if (!inserted) {
      // Another thread fetched the same array in between: keep its copy, release ours.
      freeArray(allocation);
      it->second.first.pinned++;
      it->second.first.lastUsedQuery = queryEpoch;
      if (it->second.second != evictionQueue.end()) {
         evictionQueue.erase(it->second.second);
         it->second.second = evictionQueue.end();
      }
      return {it->second.first.devicePtr, true};
   }
   return {allocation, false};
}

void runtime::PooledDeviceMemoryManager::freeArray(uint8_t* devicePtr, bool possiblyRelease) {
   memoryPool->freeArrayPtr(devicePtr, possiblyRelease);
}

void runtime::PooledDeviceMemoryManager::freeStateArrayByIter(StateTracker::iterator it, bool possiblyRelease) {
   freeArray(it->second.first.devicePtr, possiblyRelease);
   evictionQueue.erase(it->second.second);
   statesOnDevice.erase(it);
}

void runtime::PooledDeviceMemoryManager::beginQuery() {
   std::lock_guard<std::mutex> guard(cacheMtx);
   queryEpoch++;
}

// Appends in least-recently-used order: evict() takes from the front, and whatever the queue
// already holds was unpinned by an earlier call, so it is older than anything unpinned now.
void runtime::PooledDeviceMemoryManager::unpinStaleStates() {
   std::vector<StateTracker::iterator> stale;
   for (auto it = statesOnDevice.begin(); it != statesOnDevice.end(); ++it) {
      if (it->second.first.pinned && it->second.first.lastUsedQuery < queryEpoch) stale.push_back(it);
   }
   std::sort(stale.begin(), stale.end(), [](const auto& a, const auto& b) { return a->second.first.lastUsedQuery < b->second.first.lastUsedQuery; });
   for (auto it : stale) {
      it->second.first.pinned = 0;
      it->second.second = evictionQueue.insert(evictionQueue.end(), it->first);
   }
}

uint64_t runtime::PooledDeviceMemoryManager::evict(uint64_t evictSize) {
   uint64_t accumulatedSize{0};
   std::vector<StateTracker::iterator> statesToEvict;
   for (auto queueIt = evictionQueue.begin(); queueIt != evictionQueue.end() && accumulatedSize < evictSize; queueIt++) {
      auto it = statesOnDevice.find(*queueIt);
      assert(it != statesOnDevice.end() && !it->second.first.pinned);
      statesToEvict.push_back(it);
      accumulatedSize += it->second.first.size;
   }
   for (auto it : statesToEvict) {
      freeStateArrayByIter(it);
   }
   return accumulatedSize;
}

void runtime::PooledDeviceMemoryManager::releaseStaleArrays() {
   size_t freeBytes, totalBytes;
   // The common case must not trim: a trimmed pool pays for it inside the query (~0.5 ms).
   memoryPool->getDeviceMemory(freeBytes, totalBytes, false);
   const size_t reserve = totalBytes / 4;
   if (freeBytes >= reserve) return;
   memoryPool->getDeviceMemory(freeBytes, totalBytes, true);
   if (freeBytes >= reserve) return;
   std::unique_lock<std::mutex> guardAllocate(cacheMtx);
   unpinStaleStates();
   while (freeBytes < reserve && evict(reserve - freeBytes) > 0) {
      memoryPool->getDeviceMemory(freeBytes, totalBytes, true);
   }
}
