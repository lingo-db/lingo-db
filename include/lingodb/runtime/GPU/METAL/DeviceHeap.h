#ifndef LINGODB_RUNTIME_GPU_METAL_DEVICEHEAP_H
#define LINGODB_RUNTIME_GPU_METAL_DEVICEHEAP_H

#include "DefinitionHelper.h"

namespace metalRT {
// Allocations are rounded up to this, and head counts in these units: head is a 32-bit atomic
// (no 64-bit atomics), and in units it can address 2^32 * 64 bytes.
METAL_CONSTANT constexpr uint32_t kHeapAlignment = 64;

// Device-side failures the host turns into an exception after the commit (Metal has no trap).
METAL_CONSTANT constexpr uint32_t kFaultHeapExhausted = 1;
METAL_CONSTANT constexpr uint32_t kFaultRowsLost = 2;

// Bump allocator over the bytes after this header; the host resets head and faults per query.
struct alignas(kHeapAlignment) DeviceHeap {
   atomic_uint head{0};
   atomic_uint faults{0}; // kFault* bits
   uint64_t totalSize{0}; // bytes

   DeviceHeap(uint64_t size) : totalSize(size) {}
   METAL_DEVICE uint8_t* data() METAL_DEVICE { return reinterpret_cast<METAL_DEVICE uint8_t*>(this + 1); }
};
static_assert(sizeof(DeviceHeap) == kHeapAlignment, "data() must stay aligned");

METAL_DEVICE void* heapAlloc(METAL_DEVICE DeviceHeap* heap, uint64_t numBytes);
} //namespace metalRT

#endif //LINGODB_RUNTIME_GPU_METAL_DEVICEHEAP_H
