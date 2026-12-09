#ifndef LINGODB_RUNTIME_GPU_MEMORYPOOL_H
#define LINGODB_RUNTIME_GPU_MEMORYPOOL_H

#include <cstdint>
#include <future>
#include <random>

constexpr uint64_t kb{1024};
constexpr uint64_t mb{kb * 1024};
constexpr uint64_t poolThreshold{1024 * mb};

// Occupancy headroom factor used when sizing persistent per-worker local-state
// arrays and clamping launches: maxResidentBlocks = #SM * kBlocksPerSMHeadroom * blocksPerSM.
constexpr uint32_t kBlocksPerSMHeadroom{2};
// Resident blocks per SM counted for that, at most: the heavy kernels do not reach the hardware maximum.
constexpr uint32_t kMaxResidentBlocksPerSM{2};
// Threads per block cap; warp-local => 1024 / warp width slots per block (32 on NVIDIA, 16 on AMD),
// thread-local => 1024 slots per block.
constexpr uint32_t kMaxThreadsPerBlock{1024};

struct DeviceArrayToken {
   uint8_t* devicePtr;
   bool cached;
};

struct DeviceStateStatus {
   uint8_t* devicePtr;
   size_t size;
   uint32_t pinned;
   uint64_t lastUsedQuery; // DeviceMemoryManager::currentQuery() of the last fetch
};

class DeviceMemoryPool {
   public:
   DeviceMemoryPool(const int32_t deviceId) {}

   virtual ~DeviceMemoryPool() {};

   virtual uint8_t* getPtrForArray(const size_t arraySize) = 0;
   virtual void freeArrayPtr(uint8_t* devicePtr, bool possiblyReleaseToOS) = 0;
   virtual void memsetZero(uint8_t* devicePtr, size_t numBytes) = 0;
   // Writes the host state `hostState` (stateSize bytes) to numSlots device slots, the first at
   // firstSlotState, the next ones slotStride bytes apart (asynchronously, on the thread stream).
   virtual void fillSlots(uint8_t* firstSlotState, size_t slotStride, size_t numSlots, const uint8_t* hostState, size_t stateSize) = 0;
   virtual void moveToDevice(uint8_t* hostPtr, uint8_t* devicePtr, int64_t numBytes, bool sync) = 0;
   virtual void moveFromDevice(uint8_t* hostPtr, uint8_t* devicePtr, int64_t numBytes) = 0;
   virtual void syncThreadStream(uint8_t* streamPtr = nullptr) = 0;
   virtual uint8_t* getThreadStream() = 0;
   virtual void setThreadStream(uint8_t*) = 0;
   virtual uint8_t* getThreadStreamEvent() = 0;
   virtual void registerHostMemAsPinned(uint8_t* hostPtr, int64_t numBytes) = 0;
   virtual uint32_t getAvailableSMEMSize(const uint32_t deviceId) = 0;
   virtual uint32_t getSMCount(const uint32_t deviceId) = 0;
   // Hardware max resident thread blocks per SM (device attribute).
   virtual uint32_t getBlocksPerSM(const uint32_t deviceId) = 0;
   virtual uint32_t getWarpSize(const uint32_t deviceId) = 0;
   // Reports what the device has free; with `trim`, after returning the pool's unused memory to
   // it (the pool then has to get that memory back from the device on its next allocations).
   // totalBytes == 0: not known for this backend.
   virtual void getDeviceMemory(size_t& freeBytes, size_t& totalBytes, bool trim) { freeBytes = totalBytes = 0; }
};

#endif //LINGODB_RUNTIME_GPU_MEMORYPOOL_H
