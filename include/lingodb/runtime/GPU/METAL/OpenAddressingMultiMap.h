#ifndef LINGODB_RUNTIME_GPU_METAL_OPENADDRESSINGMULTIMAP_H
#define LINGODB_RUNTIME_GPU_METAL_OPENADDRESSINGMULTIMAP_H

#include "GrowingBuffer.h"

namespace metalRT {
// Field order/types mirror cudaRT::OpenAddressingMultiMap exactly: the join-probe code the
// SubOp lowering generates reads {ht, htMask, ..., bloom, bloomMask} by struct layout.
class OpenAddressingMultiMap {
   public:
   struct Entry {
      uint64_t hash; // lowest bit always set, so 0 marks a free slot
      //kv follows
   };
   METAL_DEVICE Entry* ht;
   uint32_t htMask;
   uint32_t maxOverflow; // unused: build and lookup wrap around the masked table
   uint64_t htSize; // number of slots
   uint64_t bytes; // size of ht
   METAL_DEVICE uint64_t* bloom; // nullptr if disabled
   uint64_t bloomMask; // number of bloom bits - 1, 0 if disabled

   static METAL_CONSTANT constexpr uint64_t kBloomMix = 0x9E3779B97F4A7C15ull; // must match the lowering's probe

#ifndef __METAL_VERSION__
   // `ht` is a GPU virtual address: kernels dereference the struct in the shared heap.
   OpenAddressingMultiMap(uint8_t* ht, uint64_t htMask, uint64_t maxOverflow)
      : ht(reinterpret_cast<Entry*>(ht)), htMask(htMask), maxOverflow(maxOverflow), htSize(htMask + 1), bytes(0), bloom(nullptr), bloomMask(0) {}
#endif
};

} // namespace metalRT
#endif //LINGODB_RUNTIME_GPU_METAL_OPENADDRESSINGMULTIMAP_H
