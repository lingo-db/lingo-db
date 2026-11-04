#ifndef LINGODB_RUNTIME_GPU_METAL_METALUNIFIEDHEAP_H
#define LINGODB_RUNTIME_GPU_METAL_METALUNIFIEDHEAP_H

#include "lingodb/runtime/GPU/METAL/DeviceHeap.h"
#include <Metal/Metal.hpp>

#include <cstddef>
#include <cstdint>

namespace lingodb::runtime {

// The one shared-storage MTL::Buffer holding every allocation of the Metal backend:
//
//   | host region: bump-allocated by the host  | warp scratch | device region: DeviceHeap,   |
//   | (tables, runtime structs, kernel args)   |              | allocated by kernels         |
//   0                                          hostRegionCapacity()  deviceRegionOffset()
//
// Every pointer handed out is a GPU virtual address, so it can be stored in structs the GPU
// dereferences; the host sees the same memory at another address (toHost).
//
// LINGODB_GPU_CPU_REGION_MB sizes the host region, which holds the tables a query scans (uploaded
// again by every query) and the runtime structs: for a query scanning every table
// ~1.3GB per TPC-H scale factor (SF50: ~70000). LINGODB_GPU_HEAP_MB sizes the device
// region, which is query-dependent (SF10: q6 10KB, q21 3.7GB). The defaults are kept small because
// the whole buffer is zeroed (pre-faulted) at startup.
class MetalUnifiedHeap {
   public:
   // The warp buffers' tuples, one slice per threadgroup. Must match RTDeviceFuncsIface.metal.
   // Kernels address the scratch below `__mtl_heap`.
   static constexpr size_t kWarpBufferSliceBytes = 384ULL * 1024;
   static constexpr size_t kWarpScratchBytes = 256ULL * kWarpBufferSliceBytes;

   MetalUnifiedHeap(MTL::Device* device, MTL::CommandQueue* queue);
   ~MetalUnifiedHeap();
   MetalUnifiedHeap(const MetalUnifiedHeap&) = delete;
   MetalUnifiedHeap& operator=(const MetalUnifiedHeap&) = delete;

   MTL::Buffer* buffer() const { return mtlBuffer; }
   size_t size() const { return hostRegionSize + deviceRegionSize; }

   // Addresses outside the buffer pass through unchanged.
   uint8_t* toHost(const void* gpuAddress) const;
   NS::UInteger offsetOf(const void* gpuAddress) const;

   uint8_t* hostAlloc(size_t size, size_t alignment = 256);
   size_t hostRegionUsed() const { return hostUsed; }
   size_t hostRegionPeak() const { return hostPeak; }
   size_t hostRegionCapacity() const { return hostRegionSize - kWarpScratchBytes; }
   void rewindHostRegion() { hostUsed = 0; }

   size_t deviceRegionOffset() const { return hostRegionSize; }
   metalRT::DeviceHeap* deviceHeapOnDevice() const;
   metalRT::DeviceHeap* deviceHeapOnHost() const;
   uint64_t deviceRegionUsed() const;
   void rewindDeviceRegion();
   // Kernels do not check heapAlloc for nullptr, so after an exhaustion a query hangs, crashes or
   // returns empty results. Called after every commit to fail loudly instead; also reports the
   // other DeviceHeap faults.
   void throwIfDeviceRegionExhausted() const;

   private:
   void zeroBuffer(MTL::CommandQueue* queue);

   const size_t hostRegionSize;
   const size_t deviceRegionSize;
   MTL::Buffer* mtlBuffer;
   size_t hostUsed{0};
   size_t hostPeak{0};
};

} // namespace lingodb::runtime

#endif // LINGODB_RUNTIME_GPU_METAL_METALUNIFIEDHEAP_H
