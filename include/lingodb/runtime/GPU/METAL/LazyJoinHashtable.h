#ifndef LINGODB_RUNTIME_GPU_METAL_LAZYJOINHASHTABLE_H
#define LINGODB_RUNTIME_GPU_METAL_LAZYJOINHASHTABLE_H

#include "GrowingBuffer.h"

namespace metalRT {

class HashIndexedView {
   public:
   struct Entry {
      METAL_DEVICE Entry* next;
      uint64_t hashValue;
      //kv follows
   };
   struct EntryPtr {
      METAL_DEVICE Entry* entry{nullptr};
      atomic_int lock{0};
   };
   METAL_DEVICE Entry* METAL_DEVICE* ht{nullptr};
   uint64_t htMask{0}; //NOLINT(clang-diagnostic-unused-private-field)
   uint32_t htSize{0};
   METAL_DEVICE atomic_int* htLocks{nullptr};
};

#ifndef __METAL_VERSION__
uint8_t* buildHashIndexedView(uint8_t* bufferPtr, uint8_t* /*stream*/);
#endif

}

#endif //LINGODB_RUNTIME_GPU_METAL_LAZYJOINHASHTABLE_H