//
// Created by michael on 3/19/26.
//

#include "lingodb/runtime/OpenAddressingMultiMap.h"
#include "lingodb/runtime/GrowingBuffer.h"
#include "lingodb/runtime/helpers.h"
#include "lingodb/utility/Tracer.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <stdexcept>

namespace {
static lingodb::utility::Tracer::Event buildEvent("OpenAddressingMultiMap", "build");
} // namespace

namespace lingodb::runtime {

OpenAddressingMultiMap::OpenAddressingMultiMap(size_t htSize, size_t htMask) : ht(nullptr), htMask(htMask), maxOverflow(0), htSize(htSize), bytes(0) {}

namespace {
void atomicMax(std::atomic<size_t>& target, size_t v) {
   size_t current = target.load(std::memory_order_relaxed);
   while (current < v && !target.compare_exchange_weak(current, v, std::memory_order_release, std::memory_order_relaxed)) {}
}
} // namespace

OpenAddressingMultiMap* OpenAddressingMultiMap::build(GrowingBuffer* buffer) {
   utility::Tracer::Trace trace(buildEvent);
   auto* executionContext = runtime::getCurrentExecutionContext();
   auto& values = buffer->getValues();
   size_t numEntries = values.getLen();
   // base size: roughly 2x entries, power of two
   size_t baseSize = std::max(nextPow2(std::max<uint64_t>(1, (uint64_t) (numEntries * 2))), (uint64_t) 1);
   // allocate extra 42 overflow slots after the power-of-two area
   const size_t overflowSlots = 42;
   size_t capacity = baseSize + overflowSlots;
   size_t htMask = baseSize - 1;
   size_t typeSize = values.getTypeSize();
   size_t bytes = capacity * typeSize;

   // allocate zeroed ht buffer
   auto* htBuf = (uint8_t*) FixedSizedBuffer<uint8_t>::createZeroed(bytes);

   // create map object and register it for cleanup
   auto* map = new OpenAddressingMultiMap(capacity, htMask);
   map->ht = reinterpret_cast<Entry*>(htBuf);
   map->bytes = bytes;
   executionContext->registerState({map, [](void* ptr) { delete reinterpret_cast<OpenAddressingMultiMap*>(ptr); }});

   // parallel insert
   values.iterateParallel([&](uint8_t* ptr) {
      auto* entry = reinterpret_cast<Entry*>(ptr);
      uint64_t hash = entry->hash;
      uint64_t storedHash = hash | 1ull; // ensure lsb set
      size_t basePos = (size_t) (hash & htMask);
      bool inserted = false;
      for (size_t probe = 0; probe <= overflowSlots; ++probe) {
         size_t pos = basePos + probe; // can index into overflow region
         // compute pointer to slot's hash using typeSize
         uint8_t* slotPtr = ((uint8_t*) map->ht) + (pos * typeSize);
         uint64_t* slotHashPtr = reinterpret_cast<uint64_t*>(slotPtr);
         std::atomic_ref<uint64_t> slot(*slotHashPtr);
         uint64_t expected = 0;
         if (slot.compare_exchange_strong(expected, storedHash)) {
            // successfully claimed slot; copy remaining bytes (after hash)
            if (typeSize > sizeof(uint64_t)) {
               std::memcpy(slotPtr + sizeof(uint64_t), ptr + sizeof(uint64_t), typeSize - sizeof(uint64_t));
            }
            // update maxOverflow if needed (atomic max)
            atomicMax(map->maxOverflow, probe + 1);
            inserted = true;
            break;
         }
      }
      if (!inserted) {
         throw std::runtime_error("OpenAddressingMultiMap: could not insert entry, table too small");
      }
   });
   trace.stop();
   return map;
}

void OpenAddressingMultiMap::destroy(OpenAddressingMultiMap* m) {
   delete m;
}

OpenAddressingMultiMap::~OpenAddressingMultiMap() {
   // free underlying ht buffer
   if (ht) {
      FixedSizedBuffer<uint8_t>::deallocate(reinterpret_cast<uint8_t*>(ht), bytes);
   }
}

} // end namespace lingodb::runtime
