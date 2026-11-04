#include "lingodb/runtime/GPU/METAL/MetalUnifiedHeap.h"

#include <cassert>
#include <cstdlib>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>

namespace runtime = lingodb::runtime;

namespace {
constexpr size_t kMB = 1024 * 1024;
constexpr size_t kHostRegionDefault = 12800 * kMB; // TPC-H SF10's tables fit
constexpr size_t kDeviceRegionDefault = 4090 * kMB;
// Below the defaults is allowed: small queries run hundreds of times want a small buffer. The host
// region must stay well above the warp scratch at its tail.
constexpr size_t kHostRegionMin = 256 * kMB;
constexpr size_t kDeviceRegionMin = 64 * kMB;
// The threadgroup dedup caches (PreAggregationHashTable.h cacheOffsetFor, PreAggregationHashTable.metal
// mergeCacheOffsetForEntry) encode entries as 32-bit offsets in 8-byte units: 32GiB.
constexpr size_t kDeviceRegionMax = 32000 * kMB;

size_t readSizeMB(const char* env, size_t dflt, size_t minBytes, size_t maxBytes) {
   const char* val = std::getenv(env);
   if (!val) return dflt;
   const size_t requested = static_cast<size_t>(std::strtoull(val, nullptr, 10)) * kMB;
   if (requested < minBytes) {
      std::cerr << "[lingodb] " << env << "=" << val << " is below the " << (minBytes / kMB) << "MB minimum; clamping\n";
      return minBytes;
   }
   if (requested > maxBytes) {
      std::cerr << "[lingodb] " << env << "=" << val << " exceeds the " << (maxBytes / kMB) << "MB limit; clamping\n";
      return maxBytes;
   }
   return requested;
}
} // namespace

runtime::MetalUnifiedHeap::MetalUnifiedHeap(MTL::Device* device, MTL::CommandQueue* queue)
   : hostRegionSize(readSizeMB("LINGODB_GPU_CPU_REGION_MB", kHostRegionDefault, kHostRegionMin, SIZE_MAX)),
     deviceRegionSize(readSizeMB("LINGODB_GPU_HEAP_MB", kDeviceRegionDefault, kDeviceRegionMin, kDeviceRegionMax)) {
   mtlBuffer = device->newBuffer(size(), MTL::ResourceStorageModeShared);
   if (!mtlBuffer) {
      throw std::runtime_error("Failed to allocate the " + std::to_string(size() / kMB) + "MB Metal heap buffer");
   }
   zeroBuffer(queue);
   new (deviceHeapOnHost()) metalRT::DeviceHeap(deviceRegionSize - sizeof(metalRT::DeviceHeap));
}

runtime::MetalUnifiedHeap::~MetalUnifiedHeap() {
   if (mtlBuffer) mtlBuffer->release();
}

// Also backs every page physically.
void runtime::MetalUnifiedHeap::zeroBuffer(MTL::CommandQueue* queue) {
   auto* pool = NS::AutoreleasePool::alloc()->init();
   auto* cb = queue->commandBuffer();
   auto* blit = cb->blitCommandEncoder();
   blit->fillBuffer(mtlBuffer, NS::Range::Make(0, size()), 0);
   blit->endEncoding();
   cb->commit();
   cb->waitUntilCompleted();
   pool->release();
}

uint8_t* runtime::MetalUnifiedHeap::toHost(const void* gpuAddress) const {
   const auto address = reinterpret_cast<uint64_t>(gpuAddress);
   if (address == 0) return nullptr;
   const uint64_t base = mtlBuffer->gpuAddress();
   if (address >= base && address < base + size()) {
      return static_cast<uint8_t*>(mtlBuffer->contents()) + (address - base);
   }
   return reinterpret_cast<uint8_t*>(address);
}

NS::UInteger runtime::MetalUnifiedHeap::offsetOf(const void* gpuAddress) const {
   return reinterpret_cast<uint64_t>(gpuAddress) - mtlBuffer->gpuAddress();
}

uint8_t* runtime::MetalUnifiedHeap::hostAlloc(size_t size, size_t alignment) {
   hostUsed = (hostUsed + alignment - 1) & ~(alignment - 1);
   // Not an assert: in Release, TPC-DS SF10 (19GB) silently overran into the warp scratch.
   if (hostUsed + size > hostRegionCapacity()) {
      throw std::runtime_error("Metal CPU heap region exhausted (" + std::to_string((hostUsed + size + kMB - 1) / kMB) + "MB needed, " +
                               std::to_string(hostRegionCapacity() / kMB) + "MB available): raise LINGODB_GPU_CPU_REGION_MB");
   }
   auto* ptr = reinterpret_cast<uint8_t*>(mtlBuffer->gpuAddress() + hostUsed);
   hostUsed += size;
   if (hostUsed > hostPeak) hostPeak = hostUsed;
   return ptr;
}

metalRT::DeviceHeap* runtime::MetalUnifiedHeap::deviceHeapOnDevice() const {
   return reinterpret_cast<metalRT::DeviceHeap*>(mtlBuffer->gpuAddress() + deviceRegionOffset());
}

metalRT::DeviceHeap* runtime::MetalUnifiedHeap::deviceHeapOnHost() const {
   return reinterpret_cast<metalRT::DeviceHeap*>(static_cast<uint8_t*>(mtlBuffer->contents()) + deviceRegionOffset());
}

uint64_t runtime::MetalUnifiedHeap::deviceRegionUsed() const {
   auto* heap = deviceHeapOnHost();
   return static_cast<uint64_t>(heap->head.load(std::memory_order_relaxed)) * metalRT::kHeapAlignment;
}

void runtime::MetalUnifiedHeap::rewindDeviceRegion() {
   deviceHeapOnHost()->head.store(0, std::memory_order_relaxed);
   deviceHeapOnHost()->faults.store(0, std::memory_order_relaxed);
}

void runtime::MetalUnifiedHeap::throwIfDeviceRegionExhausted() const {
   const uint64_t capacity = deviceHeapOnHost()->totalSize;
   const uint32_t faults = deviceHeapOnHost()->faults.load(std::memory_order_relaxed);
   // Exhaustion first: allocations that failed for it make the other faults follow.
   if ((faults & metalRT::kFaultHeapExhausted) || deviceRegionUsed() > capacity) {
      throw std::runtime_error("Metal GPU heap exhausted (" + std::to_string(capacity >> 20) + "MB): raise LINGODB_GPU_HEAP_MB");
   }
   if (faults & metalRT::kFaultRowsLost) {
      throw std::runtime_error("Metal GPU runtime: a chunk list overflowed its reservation, rows were lost");
   }
}
