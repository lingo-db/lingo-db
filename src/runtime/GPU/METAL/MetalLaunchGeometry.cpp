#include "lingodb/runtime/GPU/METAL/MetalLaunchGeometry.h"
#include "lingodb/runtime/GPU/METAL/MetalUnifiedHeap.h"
#include "lingodb/runtime/GPU/MemoryPool.h"

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace runtime = lingodb::runtime;

namespace {
constexpr size_t kAuto = static_cast<size_t>(-1);

uint32_t queryCoreCount() {
   uint32_t cores = 0;
   io_iterator_t services;
   if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"), &services) != KERN_SUCCESS) return 0;
   for (io_object_t service; cores == 0 && (service = IOIteratorNext(services));) {
      if (CFTypeRef value = IORegistryEntryCreateCFProperty(service, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0)) {
         if (CFGetTypeID(value) == CFNumberGetTypeID()) CFNumberGetValue(static_cast<CFNumberRef>(value), kCFNumberSInt32Type, &cores);
         CFRelease(value);
      }
      IOObjectRelease(service);
   }
   IOObjectRelease(services);
   return cores;
}

uint32_t g_coreCount = 0;
size_t g_threadsPerCore = 0;

size_t blocksPerCore(size_t block) {
   return std::max<size_t>(g_threadsPerCore / block, 1);
}

// The block with the most resident threads per core, the largest among ties (hipRT's
// maxPotentialBlockSize): fewer, wider threadgroups at equal occupancy also mean fewer contenders
// for a kernel that serializes on a global lock.
size_t occupancyBlock(MTL::ComputePipelineState* pipeline, size_t limit) {
   const size_t simdWidth = pipeline->threadExecutionWidth();
   const size_t upper = std::min({static_cast<size_t>(pipeline->maxTotalThreadsPerThreadgroup()), static_cast<size_t>(kMaxThreadsPerBlock), limit});
   size_t best = simdWidth;
   size_t bestThreads = 0;
   for (size_t block = simdWidth; block <= upper; block += simdWidth) {
      const size_t threads = blocksPerCore(block) * block;
      if (threads >= bestThreads) {
         bestThreads = threads;
         best = block;
      }
   }
   return best;
}
} // namespace

void runtime::MetalLaunchGeometry::init(MTL::Device* device) {
   g_coreCount = queryCoreCount();
   if (g_coreCount == 0) throw std::runtime_error("Metal: the IORegistry has no gpu-core-count");
   g_threadsPerCore = device->maxThreadsPerThreadgroup().width;
}

uint32_t runtime::MetalLaunchGeometry::coreCount() {
   return g_coreCount;
}

uint32_t runtime::MetalLaunchGeometry::residentSimdgroups() {
   return g_coreCount * static_cast<uint32_t>(g_threadsPerCore / kSimdWidth);
}

uint32_t runtime::MetalLaunchGeometry::maxResidentThreadgroups() {
   // Every resident threadgroup owns one slice of the warp scratch (getSmemPtr), which has a fixed
   // number of slices: beyond 64 cores the cap is the slice count, not the core count.
   constexpr uint32_t scratchSlices = MetalUnifiedHeap::kWarpScratchBytes / MetalUnifiedHeap::kWarpBufferSliceBytes;
   return std::min<uint32_t>(coreCount() * kBlocksPerSMHeadroom * kMaxResidentBlocksPerSM, scratchSlices);
}

// The block at most as many simdgroups as fit their buffered tuples in one warp-buffer slice.
runtime::DeviceMemoryManager::LaunchGeometry runtime::MetalLaunchGeometry::scan(int32_t warpBufferBytes) {
   int64_t blockLimit = -1;
   if (warpBufferBytes > 0) {
      const int64_t simdgroups = std::max<int64_t>(MetalUnifiedHeap::kWarpBufferSliceBytes / warpBufferBytes, 1);
      const int64_t threads = simdgroups * kSimdWidth;
      if (threads < kMaxThreadsPerBlock) blockLimit = threads;
   }
   return {-1, blockLimit};
}

// As mgpuLaunchKernel: grid -1 sizes the block by occupancy (a given block is its limit) and the
// grid to fill the device, clamped to the resident cap. Block -1 alone keeps the caller's grid and
// takes the widest block at which that grid is resident in one wave (256 partitions on 80 cores run
// at once at 256 threads, in 3.2 waves at 1024).
void runtime::MetalLaunchGeometry::resolveDispatch(MTL::ComputePipelineState* pipeline, bool cooperative, size_t grid[3], size_t block[3]) {
   // metalRT's simdgroup collectives (merge compaction, warp buffers, shuffles) are written for 32 lanes.
   if (pipeline->threadExecutionWidth() != kSimdWidth) throw std::runtime_error("Metal: this device runs simdgroups of " + std::to_string(pipeline->threadExecutionWidth()) + " lanes, the GPU runtime needs 32");
   if (grid[0] == kAuto) {
      block[0] = occupancyBlock(pipeline, block[0] == kAuto ? kMaxThreadsPerBlock : block[0]);
      grid[0] = std::min<size_t>(coreCount() * blocksPerCore(block[0]), maxResidentThreadgroups());
   } else if (block[0] == kAuto) {
      const size_t simdWidth = pipeline->threadExecutionWidth();
      size_t limit = kMaxThreadsPerBlock;
      while (limit > simdWidth && coreCount() * blocksPerCore(limit) < grid[0]) limit -= simdWidth;
      block[0] = occupancyBlock(pipeline, limit);
   }
   // No cooperative launch on Metal: those kernels synchronise with threadgroup barriers only.
   if (cooperative) grid[0] = 1;
}
