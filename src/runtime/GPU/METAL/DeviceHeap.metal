#include "lingodb/runtime/GPU/METAL/DeviceHeap.h"

using namespace metal;
namespace metalRT {

static device void* heapExhausted(device DeviceHeap* heap) {
    atomic_fetch_or_explicit(&heap->faults, kFaultHeapExhausted, memory_order_relaxed);
    return nullptr;
}

// One fetch_add per allocation, bounds-checked after the add; a failed allocation sets
// kFaultHeapExhausted, and the host fails the query. Failed adds keep advancing the 32-bit head and
// may wrap it into live memory, but the fault stays set, so that query's results are never used.
// (A load to stop at the bound would cost every allocation: TPC-DS q51 ran 2.8x slower.)
device void* heapAlloc(device DeviceHeap* heap, uint64_t numBytes) {
    if (numBytes == 0) return nullptr;
    if (numBytes > heap->totalSize) return heapExhausted(heap);
    const uint32_t units = static_cast<uint32_t>((numBytes + kHeapAlignment - 1) / kHeapAlignment);
    const uint64_t offset = static_cast<uint64_t>(atomic_fetch_add_explicit(&heap->head, units, memory_order_relaxed)) * kHeapAlignment;
    if (offset + static_cast<uint64_t>(units) * kHeapAlignment > heap->totalSize) return heapExhausted(heap);
    return heap->data() + offset;
}

} //namespace metalRT
