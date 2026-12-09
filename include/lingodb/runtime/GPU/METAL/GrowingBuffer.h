#ifndef LINGODB_RUNTIME_GPU_METAL_GROWINGBUFFER_H
#define LINGODB_RUNTIME_GPU_METAL_GROWINGBUFFER_H

#include "FlexibleBuffer.h"

namespace metalRT {
class GrowingBuffer {
   FlexibleBuffer values;

   public:
   GrowingBuffer(METAL_DEVICE DeviceHeap* heap, int32_t typeSize, int32_t initialCapacity = 128) : values(heap, typeSize, initialCapacity) {}
#ifdef __METAL_VERSION__
   void construct(METAL_DEVICE DeviceHeap* heap, int32_t typeSize, int32_t initialCapacity = 128) METAL_DEVICE { values.construct(heap, typeSize, initialCapacity); }

   METAL_DEVICE uint8_t* insert(const int32_t numElems) METAL_DEVICE { return values.insert(numElems); }
   METAL_DEVICE uint8_t* insertSimdgroupOpportunistic() METAL_DEVICE { return values.insertSimdgroupOpportunistic(); }

   int32_t getLen() const METAL_DEVICE { return values.getLen(); }
   int32_t getTypeSize() const METAL_DEVICE { return values.getTypeSize(); }
   void merge(METAL_DEVICE GrowingBuffer* other) METAL_DEVICE { values.merge(&other->values); }
   METAL_DEVICE FlexibleBuffer* getValuesPtr() METAL_DEVICE { return &values; }
#endif
};

} // namespace metalRT
#endif //LINGODB_RUNTIME_GPU_METAL_GROWINGBUFFER_H
