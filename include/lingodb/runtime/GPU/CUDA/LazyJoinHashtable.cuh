#ifndef LINGODB_RUNTIME_GPU_CUDA_LAZYJOINHASHTABLE_CUH
#define LINGODB_RUNTIME_GPU_CUDA_LAZYJOINHASHTABLE_CUH

#include "DefinitionHelper.cuh"
#include "GrowingBuffer.cuh"
namespace cudaRT {

// A chained hash table over the entries of a GrowingBuffer, which stay where they are: a bucket
// holds the head of its list, tagged in the upper 16 bits with a bloom filter of the list's hashes
// (tag/untag in helpers.cuh). The join of a multimap that the open-addressing multimap does not take.
class HashIndexedView {
   public:
   struct Entry {
      Entry* next;
      uint64_t hashValue;
      //kv follows
   };
   Entry** ht{nullptr};
   uint64_t htMask{0}; //NOLINT(clang-diagnostic-unused-private-field)
   CUDA_HOST HashIndexedView(uint8_t* ht, uint64_t htMask) : ht(reinterpret_cast<Entry**>(ht)), htMask(htMask) {};
   CUDA_HOST HashIndexedView(uint64_t htSize) : htMask(htSize - 1) {};
   CUDA_DEVICE static void destroy(HashIndexedView*);
   CUDA_DEVICE void printMetaInfo();
};

extern "C" HashIndexedView* buildHashIndexedView(GrowingBuffer* buffer, uint8_t* stream);

}
#endif // LINGODB_RUNTIME_GPU_CUDA_LAZYJOINHASHTABLE_CUH
