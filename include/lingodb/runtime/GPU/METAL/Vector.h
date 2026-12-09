#ifndef LINGODB_RUNTIME_GPU_METAL_VECTOR_H
#define LINGODB_RUNTIME_GPU_METAL_VECTOR_H

#include "DefinitionHelper.h"
#include "DeviceHeap.h"

namespace metalRT {
struct Buffer {
   int32_t numElements{0};
   METAL_DEVICE uint8_t* ptr;
   int32_t capacity{0}; // in elements
};

struct Vec {
   METAL_DEVICE Buffer* payLoad{nullptr};
   int32_t numElems{0};
   int32_t capacity{64};
   METAL_DEVICE DeviceHeap* heap{nullptr};

   Vec() METAL_DEVICE {}
   Vec(METAL_DEVICE DeviceHeap* heap) : heap(heap) {}
   METAL_DEVICE Buffer& operator[](const int32_t index) METAL_DEVICE { return payLoad[index]; }
   METAL_DEVICE Buffer& back() METAL_DEVICE { return payLoad[numElems - 1]; }
   int32_t size() const METAL_DEVICE { return numElems; }

#ifdef __METAL_VERSION__
   // One writer at a time; coherent, so successive writers may run in different threadgroups.
   void push_back(Buffer chunk) coherent(device) METAL_DEVICE; // NOLINT(readability-identifier-naming)
   void merge(coherent(device) METAL_DEVICE Vec* other) coherent(device) METAL_DEVICE;

   // One writer at a time, while threads of the same threadgroup read the list lock-free: the
   // descriptor is written before the count is published.
   void pushBackPublished(Buffer chunk) METAL_DEVICE;

   // Lock-free concatenation: reserve() sizes the list once, then each source appends its
   // descriptors. A source that does not fit is dropped and false returned.
   void reserve(int32_t n) METAL_DEVICE;
   bool appendLockFree(const METAL_DEVICE Vec& src) METAL_DEVICE;

   private:
   void growIfFull() coherent(device) METAL_DEVICE;
#endif
};

} // namespace metalRT

#endif //LINGODB_RUNTIME_GPU_METAL_VECTOR_H