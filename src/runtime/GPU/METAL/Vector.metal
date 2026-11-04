
#include "lingodb/runtime/GPU/METAL/Vector.h"
#include "lingodb/runtime/GPU/METAL/DeviceAccess.h"

using namespace metal;

namespace metalRT {
static device Buffer* allocDescriptors(device DeviceHeap* heap, int32_t n) {
   return reinterpret_cast<device Buffer*>(heapAlloc(heap, static_cast<uint64_t>(n) * sizeof(Buffer)));
}

// One allocation site for the first array and its growth, as in pushBackPublished.
void Vec::growIfFull() coherent(device) device {
   // heap never changes, so a plain read suffices; heapAlloc on a coherently loaded heap crashes the AGX compiler.
   device DeviceHeap* plainHeap = reinterpret_cast<device Vec*>(this)->heap;
   if (payLoad && numElems < capacity) return;
   const int32_t newCapacity = payLoad ? 2 * capacity : capacity;
   device Buffer* grown = allocDescriptors(plainHeap, newCapacity);
   for (int32_t i = 0; i < numElems; i++) {
      grown[i] = *coherentPtr(&payLoad[i]);
   }
   payLoad = grown;
   capacity = newCapacity;
}

void Vec::push_back(Buffer chunk) coherent(device) device {
   growIfFull();
   *coherentPtr(&payLoad[numElems]) = chunk;
   numElems++;
}

void Vec::merge(coherent(device) device Vec* other) coherent(device) device {
   if (!other->payLoad || this == other) return;
   if (payLoad) {
      for (int32_t i = 0; i < other->numElems; i++) {
         push_back(*coherentPtr(&other->payLoad[i]));
      }
   } else {
      payLoad = other->payLoad;
      capacity = other->capacity;
      numElems = other->numElems;
      other->payLoad = nullptr;
   }
}

// Lock-free writers claim elements by CAS on a descriptor's numElements. When the descriptors move,
// each old count is sealed before it is copied, so a claim on the old copy fails and is retried
// on the new one instead of being lost. Chunk capacities stay far below kSealed.
constexpr constant int32_t kSealed = 1 << 30;

void Vec::pushBackPublished(Buffer chunk) device {
   const int32_t n = numElems;
   if (!payLoad || n == capacity) {
      const int32_t newCapacity = payLoad ? 2 * capacity : capacity;
      device Buffer* fresh = allocDescriptors(heap, newCapacity);
      for (int32_t i = 0; i < n; i++) {
         fresh[i] = payLoad[i];
         fresh[i].numElements = atomic_fetch_or_explicit(asAtomic(&payLoad[i].numElements), kSealed, memory_order_relaxed);
      }
      payLoad = fresh;
      capacity = newCapacity;
   }
   payLoad[n] = chunk;
   atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_threadgroup);
   atomic_store_explicit(asAtomic(&numElems), n + 1, memory_order_relaxed);
}

void Vec::reserve(int32_t n) device {
   payLoad = allocDescriptors(heap, n);
   capacity = n;
   numElems = 0;
}

// The reservation (payLoad, capacity) was written by another threadgroup and the appended
// descriptors are read by others: plain device accesses are only coherent within a threadgroup
// (see FlexibleBuffer.metal), so both go through coherent pointers.
bool Vec::appendLockFree(const device Vec& src) device {
   coherent(device) device Vec* self = coherentPtr(this);
   const int32_t n = src.numElems;
   const int32_t first = atomic_fetch_add_explicit(asAtomic(&numElems), n, memory_order_relaxed);
   if (first + n > self->capacity) {
      atomic_fetch_sub_explicit(asAtomic(&numElems), n, memory_order_relaxed);
      return false;
   }
   for (int32_t i = 0; i < n; i++) {
      *coherentPtr(&self->payLoad[first + i]) = src.payLoad[i];
   }
   return true;
}
}
