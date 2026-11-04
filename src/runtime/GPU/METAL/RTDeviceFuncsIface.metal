#include <metal_atomic>
#include <metal_integer>
#include <metal_simdgroup>
#include <metal_logging>

#include "lingodb/runtime/GPU/METAL/PreAggregationHashTable.h"
#include "lingodb/runtime/GPU/METAL/DeviceAccess.h"
#include "lingodb/runtime/GPU/METAL/GrowingBuffer.h"
#include "lingodb/runtime/GPU/METAL/locking.h"

// The device functions generated code calls by name (cudaRT: RTDeviceFuncsIface.cu). MSL functions
// cannot read the kernel's thread position or declare threadgroup memory, so MetalCEmitter appends
// what each needs after the declared parameters (injectedKernelArgs).

using namespace metal;
using Fragment = metalRT::PreAggregationHashtableFragment;

static device Fragment* asFragment(device int8_t* p) { return reinterpret_cast<device Fragment*>(p); }
static device metalRT::GrowingBuffer* asGrowingBuffer(device int8_t* p) { return reinterpret_cast<device metalRT::GrowingBuffer*>(p); }

constant int32_t kSimdWidth = 32;

// --- Other ---

// util.alloca's per-thread device scratch (MSL has no alloca, and thread-space locals cannot be
// passed where the runtime takes device pointers): the kernel prologue allocates it once per
// threadgroup and slices it per thread.
device int8_t* _mlir_ciface_deviceHeapAlloc(device int8_t* heapArg, int64_t numBytes) {
    return reinterpret_cast<device int8_t*>(metalRT::heapAlloc(reinterpret_cast<device metalRT::DeviceHeap*>(heapArg), static_cast<uint64_t>(numBytes)));
}

namespace metalRT {
// Dispatched once by MetalMemoryManager::warmUpDevice(): reads every 16-byte word of the host region
// uploaded so far.
kernel void deviceWarmup(device const volatile uint4* hostRegion [[buffer(0)]],
                         constant uint64_t& words [[buffer(1)]],
                         uint3 tid [[thread_position_in_grid]],
                         uint3 numThreads [[threads_per_grid]]) {
    for (uint64_t i = tid.x; i < words; i += numThreads.x) {
        (void) hostRegion[i];
    }
}
} // namespace metalRT
