#include "lingodb/runtime/GPU/CUDA/CudaMemPool.cuh"
#include "lingodb/runtime/GPU/CUDA/QueryAlloc.h"
#include "lingodb/runtime/GPU/CUDA/WarpBufferSlice.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <unordered_set>
#include <vector>
#include <lingodb/runtime/GPU/CUDA/BumpAllocator.h>

// Query-scoped device allocations (see QueryAlloc.h). Freed at the end of each query.
static std::unordered_set<void*>& queryAllocs() {
   static std::unordered_set<void*> v;
   return v;
}
static std::mutex& queryAllocsMtx() {
   static std::mutex m;
   return m;
}
extern "C" void mgpu_track_query_alloc(void* ptr) {
   if (!ptr) return;
   std::lock_guard<std::mutex> g(queryAllocsMtx());
   queryAllocs().insert(ptr);
}
// For a pointer freed before the end of the query (a kernel-local array after its kernel).
extern "C" void mgpu_untrack_query_alloc(void* ptr) {
   if (!ptr) return;
   std::lock_guard<std::mutex> g(queryAllocsMtx());
   queryAllocs().erase(ptr);
}
extern "C" void mgpu_free_query_allocs() {
   std::lock_guard<std::mutex> g(queryAllocsMtx());
   // The caller, mgpu_sync_device_between_queries, has synchronized the device.
   for (void* p : queryAllocs()) cudaFree(p);
   queryAllocs().clear();
}

extern "C" void mgpu_set_allocator(void* alloc);
extern "C" void mgpu_set_buffer_space(void* alloc);
extern "C" void mgpu_set_launch_caps(intptr_t maxGrid, intptr_t maxBlock);

// Launched cooperatively at pool creation, so ROCm's one-time cooperative-launch setup (~20 ms) is
// not paid by a query's first sort.
__global__ void lingodbWarmupCoopKernel() {}

CUDAMemoryPool::CUDAMemoryPool(int32_t device_id, size_t retainBytesThreshold) : DeviceMemoryPool(device_id), retainBytesThreshold(retainBytesThreshold) {
   CHECK_CUDA_ERROR(cudaStreamCreate(&threadStream));
   memset(&poolProps, 0, sizeof(poolProps));
   poolProps.allocType = cudaMemAllocationTypePinned;
   poolProps.handleTypes = cudaMemHandleTypePosixFileDescriptor;
   poolProps.location.type = cudaMemLocationTypeDevice;
   poolProps.location.id = device_id;
   // Unbounded; at least retainBytesThreshold stays with the pool when memory is released.
   CHECK_CUDA_ERROR(cudaMemPoolCreate(&poolHandle, &poolProps));
   CHECK_CUDA_ERROR(cudaMemPoolSetAttribute(poolHandle, cudaMemPoolAttrReleaseThreshold, &retainBytesThreshold));
   CHECK_CUDA_ERROR(cudaDeviceSetMemPool(device_id, poolHandle));
   auto bumpAllocator = BumpAllocator::create();
   BumpAllocator::setAllocator(bumpAllocator);
   mgpu_set_allocator(bumpAllocator);
   void* bufferSpace;
   // One warp-buffer slice per block (getSmemPtr): launches are clamped to at most 4 blocks per SM
   // (launch caps below), with twice that in slices.
   const size_t numBlockSlices = static_cast<size_t>(getSMCount(device_id)) * 8;
   CHECK_CUDA_ERROR(cudaMalloc(&bufferSpace, static_cast<size_t>(cudaRT::kWarpBufferSliceBytes) * numBlockSlices));
   mgpu_set_buffer_space(bufferSpace);

   // The launch caps that the per-worker local-state arrays are sized for.
   const intptr_t maxGrid = static_cast<intptr_t>(getSMCount(device_id)) * kBlocksPerSMHeadroom * static_cast<intptr_t>(getBlocksPerSM(device_id));
   mgpu_set_launch_caps(maxGrid, kMaxThreadsPerBlock);

   // Warms up the pool.
   freeArrayPtr(getPtrForArray(retainBytesThreshold));
   constexpr uint64_t HEAP_SIZE{1024 * 1024 * 1024};
   cudaDeviceSetLimit(cudaLimitMallocHeapSize, HEAP_SIZE);

   // One-time driver costs that would otherwise land in the first query; LINGODB_SKIP_WARMUP=1 leaves
   // them there.
   const bool doWarmup = getenv("LINGODB_SKIP_WARMUP") == nullptr;
   if (doWarmup) {
      // The first copy to pageable host memory allocates HIP's staging buffer (~25 ms on ROCm), which
      // would land on the first join build's layout copy (hostBuildBufferLayout).
      {
         static const bool dbg = getenv("LINGODB_LAYOUT_TIMING") != nullptr;
         const size_t warmBytes = 4u * 1024u * 1024u;
         void* devTmp{nullptr};
         CHECK_CUDA_ERROR(cudaMalloc(&devTmp, warmBytes));
         void* hostPageable = malloc(warmBytes);
         auto w0 = std::chrono::high_resolution_clock::now();
         cudaMemcpy(hostPageable, devTmp, warmBytes, cudaMemcpyDeviceToHost);
         auto w1 = std::chrono::high_resolution_clock::now();
         if (dbg) fprintf(stderr, "[warmup] first pageable D2H (%zu B) = %.2f ms\n", warmBytes,
                          std::chrono::duration_cast<std::chrono::microseconds>(w1 - w0).count() / 1000.0);
         free(hostPageable);
         CHECK_CUDA_ERROR(cudaFree(devTmp));
      }
      // The first cooperative launch (see lingodbWarmupCoopKernel); best effort.
      {
         dim3 g(1, 1, 1), b(1, 1, 1);
         cudaError_t we = cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(&lingodbWarmupCoopKernel),
                                                      g, b, /*kernelParams=*/nullptr, /*sharedMem=*/0, threadStream);
         if (we == cudaSuccess)
            cudaStreamSynchronize(threadStream);
         else
            cudaGetLastError(); // clear the sticky error so it can't leak into the query
      }
   }
}

CUDAMemoryPool::~CUDAMemoryPool() {
   CHECK_CUDA_ERROR(cudaMemPoolDestroy(poolHandle));
   CHECK_CUDA_ERROR(cudaStreamDestroy(threadStream));
}

void CUDAMemoryPool::moveToDevice(uint8_t* hostPtr, uint8_t* devicePtr, int64_t numBytes, bool sync) {
   CHECK_CUDA_ERROR(cudaMemcpyAsync(devicePtr, hostPtr, numBytes, cudaMemcpyHostToDevice, threadStream));
   if (sync) {
      syncThreadStream();
   }
}

void CUDAMemoryPool::memsetZero(uint8_t* devicePtr, size_t numBytes) {
   CHECK_CUDA_ERROR(cudaMemsetAsync(devicePtr, 0, numBytes, threadStream));
}

// Copies the state of slot 0 to slots 1..numSlots-1, one Word of one slot per thread, so that
// neighbouring threads write neighbouring words.
template <typename Word>
__global__ void fillSlotsKernel(uint8_t* firstSlotState, size_t slotStride, size_t numSlots, size_t stateSize) {
   const size_t words = stateSize / sizeof(Word);
   const Word* first = reinterpret_cast<const Word*>(firstSlotState);
   for (size_t i = words + blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < numSlots * words; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
      const size_t slot = i / words;
      const size_t word = i - slot * words;
      reinterpret_cast<Word*>(firstSlotState + slot * slotStride)[word] = first[word];
   }
}

void CUDAMemoryPool::fillSlots(uint8_t* firstSlotState, size_t slotStride, size_t numSlots, const uint8_t* hostState, size_t stateSize) {
   if (numSlots == 0 || stateSize == 0) return;
   CHECK_CUDA_ERROR(cudaMemcpyAsync(firstSlotState, hostState, stateSize, cudaMemcpyHostToDevice, threadStream));
   if (numSlots > 1) {
      const bool wordAligned = (reinterpret_cast<uintptr_t>(firstSlotState) | slotStride | stateSize) % sizeof(uint64_t) == 0;
      const size_t words = wordAligned ? stateSize / sizeof(uint64_t) : stateSize;
      const size_t blocks = std::min<size_t>((numSlots * words + 255) / 256, 4096);
      if (wordAligned) {
         fillSlotsKernel<uint64_t><<<blocks, 256, 0, threadStream>>>(firstSlotState, slotStride, numSlots, stateSize);
      } else {
         fillSlotsKernel<uint8_t><<<blocks, 256, 0, threadStream>>>(firstSlotState, slotStride, numSlots, stateSize);
      }
      CHECK_CUDA_ERROR(cudaGetLastError());
   }
}

void CUDAMemoryPool::registerHostMemAsPinned(uint8_t* hostPtr, int64_t numBytes) {
   CHECK_CUDA_ERROR(cudaHostRegister(hostPtr, numBytes, cudaHostRegisterDefault));
}

void CUDAMemoryPool::moveFromDevice(uint8_t* hostPtr, uint8_t* devicePtr, int64_t numBytes) {
   CHECK_CUDA_ERROR(cudaMemcpyAsync(hostPtr, devicePtr, numBytes, cudaMemcpyDeviceToHost, threadStream));
   syncThreadStream();
}

void CUDAMemoryPool::syncThreadStream(uint8_t* streamPtr) {
   if (streamPtr) {
      CHECK_CUDA_ERROR(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(streamPtr)));
   } else {
      CHECK_CUDA_ERROR(cudaStreamSynchronize(threadStream));
   }
}

uint8_t* CUDAMemoryPool::getThreadStream() {
   return reinterpret_cast<uint8_t*>(threadStream);
}

void CUDAMemoryPool::setThreadStream(uint8_t* stream) {
   threadStream = reinterpret_cast<cudaStream_t>(stream);
}

uint8_t* CUDAMemoryPool::getThreadStreamEvent() {
   cudaEvent_t event;
   CHECK_CUDA_ERROR(cudaEventCreateWithFlags(&event, cudaEventBlockingSync));
   return reinterpret_cast<uint8_t*>(event);
}

uint8_t* CUDAMemoryPool::getPtrForArray(const size_t arraySize) {
   uint8_t* devicePtr{nullptr};
   cudaGetLastError(); // clears a pending error
   CHECK_CUDA_ERROR_ALLOC(cudaMallocAsync(&devicePtr, arraySize, threadStream));
   return devicePtr;
}

void CUDAMemoryPool::freeArrayPtr(uint8_t* devicePtr, bool possiblyReleaseToOS) {
   CHECK_CUDA_ERROR(cudaFreeAsync(reinterpret_cast<void*>(devicePtr), threadStream));
   if (possiblyReleaseToOS) {
      // The free returned the memory to the pool; trimming returns it to the device once synced.
      CHECK_CUDA_ERROR(cudaMemPoolTrimTo(poolHandle, 0));
      CHECK_CUDA_ERROR(cudaStreamSynchronize(threadStream));
   }
}

void CUDAMemoryPool::getDeviceMemory(size_t& freeBytes, size_t& totalBytes, bool trim) {
   if (trim) {
      // Frees are stream-ordered: they only reach the pool, and from there the device, once the
      // stream has drained.
      CHECK_CUDA_ERROR(cudaStreamSynchronize(threadStream));
      CHECK_CUDA_ERROR(cudaMemPoolTrimTo(poolHandle, 0));
   }
   CHECK_CUDA_ERROR(cudaMemGetInfo(&freeBytes, &totalBytes));
}

// Device attributes are constants, but each query is a driver call, and the launch geometry asks
// for them on every scan: fetched once per (device, attribute).
static int deviceAttribute(decltype(cudaDevAttrWarpSize) attribute, uint32_t deviceId) { // the enum has another name on HIP
   static std::mutex mtx;
   static std::vector<std::pair<std::pair<uint32_t, int>, int>> cache;
   std::lock_guard<std::mutex> guard(mtx);
   for (const auto& [key, value] : cache) {
      if (key.first == deviceId && key.second == static_cast<int>(attribute)) return value;
   }
   int value = 0;
   CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&value, attribute, deviceId));
   cache.push_back({{deviceId, static_cast<int>(attribute)}, value});
   return value;
}

uint32_t CUDAMemoryPool::getAvailableSMEMSize(const uint32_t deviceId) {
   return static_cast<uint32_t>(deviceAttribute(cudaDevAttrMaxSharedMemoryPerBlock, deviceId));
}
uint32_t CUDAMemoryPool::getSMCount(const uint32_t deviceId) {
   return static_cast<uint32_t>(deviceAttribute(cudaDevAttrMultiProcessorCount, deviceId));
}
uint32_t CUDAMemoryPool::getBlocksPerSM(const uint32_t deviceId) {
   const int blocksPerSM = deviceAttribute(cudaDevAttrMaxBlocksPerMultiprocessor, deviceId);
   // The per-worker local-state arrays are sized and initialized for this many resident blocks.
   uint32_t v = blocksPerSM > 0 ? static_cast<uint32_t>(blocksPerSM) : 1u;
   return std::min<uint32_t>(v, kMaxResidentBlocksPerSM);
}
uint32_t CUDAMemoryPool::getWarpSize(const uint32_t deviceId) {
   return static_cast<uint32_t>(deviceAttribute(cudaDevAttrWarpSize, deviceId));
}
