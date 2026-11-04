#ifndef LINGODB_RUNTIME_OPENADDRESSINGMULTIMAP_H
#define LINGODB_RUNTIME_OPENADDRESSINGMULTIMAP_H
#include "lingodb/runtime/Buffer.h"
#include "lingodb/runtime/helpers.h"
#include <atomic>
namespace lingodb::runtime {
class GrowingBuffer;
class OpenAddressingMultiMap {
   struct Entry {
      uint64_t hash; //stores slightly modified hash value: least significant byte is always set to 1
      //kv follows
   };
   Entry* ht;
   size_t htMask; //NOLINT(clang-diagnostic-unused-private-field)
   std::atomic<size_t> maxOverflow; // max number of contigous buckets to look at
   // store metadata so destructor can free the allocated table
   size_t htSize; //NOLINT(clang-diagnostic-unused-private-field) number of buckets (including overflow area)
   size_t bytes; // number of bytes allocated for the ht buffer
   OpenAddressingMultiMap(size_t htSize, size_t htMask);
   static uint64_t nextPow2(uint64_t v) {
      v--;
      v |= v >> 1;
      v |= v >> 2;
      v |= v >> 4;
      v |= v >> 8;
      v |= v >> 16;
      v |= v >> 32;
      v++;
      return v;
   }

   public:
   /**
    * Builds an open addressing hashtable (multimap) from an growing buffer as input
    * Step 1: compute hashtable size (roughly 2x larger than entries, power of two) + add space for 42 overflow entries
    * Step 2: allocate main hashtable (zero initialized, based on the typesize of the growing buffer
    * Step 3: parallel insertion:
    * * iterate over the buffer elements
    * * read hash (first 64-bits of the buffer entry
    * * compute initial position (& htMask)
    * * try inserting (hash|1), with compare_exchange(0)
    * * if it returns 0 -> then try next buckets (position+1 etc) until reaching 42, if it could not be inserted: throw an exception
    * * once the hash was successfully inserted, memcpy the rest of the entry
    * * after successfully inserting: then atomically update the maxOverflow variable with max(), such that lookups know far they need to go in the worst case
    * @param buffer
    * @return built open addressing multi map
    */
   static OpenAddressingMultiMap* build(GrowingBuffer* buffer);
   static void destroy(OpenAddressingMultiMap*);
   ~OpenAddressingMultiMap();
};
} // end namespace lingodb::runtime
#endif //LINGODB_RUNTIME_OPENADDRESSINGMULTIMAP_H
