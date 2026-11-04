#ifndef LINGODB_RUNTIME_GPU_CUDA_OPENADDRESSINGMULTIMAP_CUH
#define LINGODB_RUNTIME_GPU_CUDA_OPENADDRESSINGMULTIMAP_CUH
#include "DefinitionHelper.cuh"
#include "GrowingBuffer.cuh"
namespace cudaRT {
// The join probe the SubOp lowering generates reads {ht, htMask, ..., bloom, bloomMask} by struct
// layout: keep the field order.
class OpenAddressingMultiMap {
   public:
   struct Entry {
      uint64_t hash; // lowest bit always set, so 0 marks a free slot
      //kv follows
   };
   Entry* ht;
   uint32_t htMask; //NOLINT(clang-diagnostic-unused-private-field)
   unsigned int maxOverflow; // unused: build and lookup wrap around the masked table
   uint64_t htSize; // number of slots
   uint64_t bytes; // size of ht
   // Two bits per key; a probe that finds either bit clear skips its read of ht.
   uint64_t* bloom; // nullptr if disabled
   uint64_t bloomMask; // number of bloom bits - 1, 0 if disabled
   static constexpr uint64_t kBloomMix = 0x9E3779B97F4A7C15ull; // must match the lowering's probe
   CUDA_HOST OpenAddressingMultiMap(uint8_t* ht, uint64_t htMask, uint64_t maxOverflow)
      : ht(reinterpret_cast<Entry*>(ht)), htMask(htMask), maxOverflow(maxOverflow), htSize(htMask + 1), bytes(0), bloom(nullptr), bloomMask(0) {}
   CUDA_HOST OpenAddressingMultiMap(uint64_t htSize) : htMask(htSize - 1) {}

   OpenAddressingMultiMap(uint64_t htSize, uint64_t htMask);
};
extern "C" OpenAddressingMultiMap* buildOpenAddressingMultiMap(GrowingBuffer* buffer, uint8_t* stream, int forceBloom);

} // namespace cudaRT
#endif //LINGODB_RUNTIME_GPU_CUDA_OPENADDRESSINGMULTIMAP_CUH
