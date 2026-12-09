#ifndef LINGODB_RUNTIME_GPU_CUDA_PREAGGREGATIONHASHTABLE_CUH
#define LINGODB_RUNTIME_GPU_CUDA_PREAGGREGATIONHASHTABLE_CUH

#include "DefinitionHelper.cuh"
#include "FlexibleBuffer.cuh"

#include <cstring>
#include <new>
#include <stdio.h>
namespace cudaRT {

// The SubOp lowering bakes partitionShift/partitionMask/outputShift/numOutputPartitions and
// sizeof(fragment) into generated code (GpuTarget.h).
class PreAggregationHashtableFragment {
   public:
   // PHYSICAL partitions: the per-fragment buffers the insert path appends to. Few of them, so a
   // warp's lanes collide on few destinations and insertWarp's reservations cover several lanes.
   static constexpr uint32_t partitionShift{5}; // 32 physical partitions
   static constexpr uint32_t numPartitions{1 << partitionShift};
   static constexpr uint32_t partitionMask{numPartitions - 1};
   // LOGICAL (output) partitions = numPartitions * numSubPartitions. The merge builds one table per
   // logical partition with one block each, so its parallelism does not depend on the physical
   // count. Block q scans physical partition (q & partitionMask) and inserts only the entries whose
   // sub-partition bits equal (q >> partitionShift): every entry is inserted exactly once.
   static constexpr uint32_t subShift{3}; // 8 sub-partitions -> 256 logical
   static constexpr uint32_t numSubPartitions{1 << subShift};
   static constexpr uint32_t subMask{numSubPartitions - 1};
   // Hash bit layout: [ physical : partitionShift | sub : subShift | ht index ... ]
   // so outputPartition == hash & outputPartitionMask, and the merged-HT index uses bits above both.
   static constexpr uint32_t outputShift{partitionShift + subShift};
   static constexpr uint32_t numOutputPartitions{1u << outputShift};
   static constexpr uint32_t outputPartitionMask{numOutputPartitions - 1};
   static constexpr int32_t initCapacity{256};
   // The dedup cache's slot count: the lowering's (LINGODB_PREAGG_CACHE_SLOTS), passed to the
   // constructor. kMaxCacheSlots bounds the lock bitmap, a __shared__ array of compile-time extent.
   static constexpr int32_t kCacheSlotsDefault{2048};
   static constexpr int32_t kMaxCacheSlots{16384};
   // Warp-private aggregation scratch: kScratchK direct-mapped slots per warp, so lanes with the same
   // key combine under a warp-local lock instead of contending for the shared cache.
   static constexpr int32_t kScratchK{16};
   static constexpr int32_t kMaxScratchWarps{32}; // the warps of a 1024-thread block on NVIDIA (AMD: 16)

   struct Entry {
      Entry* next;
      uint64_t hashValue;
      uint8_t content[];
      //kv follows
   };

   private:
   // The dedup cache: per slot the cached entry and its full hash (the inline-hash hint), so a hash
   // mismatch is rejected without loading the entry. In global memory, allocated by the constructor,
   // emptied by every resetCache. Their locks are __shared__ (aggrLockBitmap).
   Entry** cache;
   uint64_t* cacheHashes{nullptr};
   FlexibleBuffer partitions[numPartitions];
   int32_t cacheMask{kCacheSlotsDefault - 1};
   int32_t typeSize{0};
   uint8_t* scratch{nullptr}; // kMaxScratchWarps*kScratchK entries, typeSize bytes each; Entry::next==0 => empty
   unsigned long long* scratchLocks{nullptr}; // unused, the locks are __shared__ (scratchLocksShared)
   int32_t scratchWarps{0}; // the warps whose slots are emptied: the widest block so far

   public:
   // --- Construction ---
   CUDA_HOST_DEVICE PreAggregationHashtableFragment() {}
   CUDA_HOST_DEVICE PreAggregationHashtableFragment(int32_t typeSize) : typeSize(typeSize) {
      for (uint32_t i = 0; i < numPartitions; ++i) {
         new (&partitions[i]) FlexibleBuffer(typeSize);
      }
   }
   // nSlots: a power of two up to kMaxCacheSlots. The cache's values are left for resetCache.
   CUDA_DEVICE PreAggregationHashtableFragment(int32_t typeSize, bool gpu, bool useScratch = false, int32_t nSlots = kCacheSlotsDefault);
   CUDA_HOST_DEVICE ~PreAggregationHashtableFragment() {}
   static CUDA_HOST uint32_t getSMEMRequirements();
   CUDA_HOST_DEVICE FlexibleBuffer* partition(int32_t partitionID) { return &partitions[partitionID]; }

   // --- Inserting into the partitions ---
   // Warp-collective: lanes with the same partition share one reservation.
   CUDA_DEVICE Entry* insertWarp(const uint64_t hash);
   // Non-collective, for divergent callers and scatterScratch.
   CUDA_DEVICE Entry* insertSingle(const uint64_t hash);

   // --- Dedup cache ---
   // Called by every thread of the block at the start of a kernel that inserts: empties the cache
   // and frees every lock.
   CUDA_DEVICE void resetCache();
   // CUDA_DEVICE Entry** getCachePtr() const {return cache;};
   // Slot `pos`'s entry: a plain load, the caller acquires (PreAggregationHTFragCacheAcquire) before
   // reading the entry.
   CUDA_DEVICE Entry* loadCacheEntry(int32_t pos) const { return cache[pos]; }
   // Publishes a fully initialized entry (and its hash, stored first) at `pos`.
   CUDA_DEVICE void publishCacheEntry(int32_t pos, Entry* entry);
   CUDA_DEVICE uint64_t cacheHash(int32_t pos) const { return cacheHashes[pos]; }
   CUDA_DEVICE void setCacheHash(int32_t pos, uint64_t h) { cacheHashes[pos] = h; }
   CUDA_DEVICE int32_t getCacheMask() const { return cacheMask; };

   // --- Scratch ---
   CUDA_HOST_DEVICE bool hasScratch() const { return scratch != nullptr; }
   // outputShift, NOT partitionShift: these bits must not move when the physical partition count
   // changes, or the scratch slots re-hash and pre-aggregation collapses (same argument as the
   // dedup cache's index, see PreAggregationLookup.cpp).
   static CUDA_DEVICE int32_t scratchIndex(uint64_t hash, int32_t warpId) {
      return warpId * kScratchK + static_cast<int32_t>((hash >> outputShift) & (kScratchK - 1));
   }
   CUDA_DEVICE Entry* scratchSlot(int32_t index) {
      return reinterpret_cast<Entry*>(scratch + (size_t) index * (size_t) typeSize);
   }
   // This warp's slot for `hash`; null without scratch.
   CUDA_DEVICE Entry* scratchSlotForHash(uint64_t hash);
   // The lock token of this warp's slot for `hash`; -1 without scratch.
   CUDA_DEVICE int64_t scratchLockForHash(uint64_t hash);

   // --- Entry locks ---
   // The generated code names an entry's lock by one i64 token: a cache position (< kScratchLockBase)
   // selects that bit of aggrLockBitmap, kScratchLockBase + i scratch slot i's word of
   // scratchLocksShared.
   static constexpr int64_t kScratchLockBase{kMaxCacheSlots};
   static CUDA_HOST_DEVICE int64_t scratchLockToken(int32_t scratchIndex) { return kScratchLockBase + scratchIndex; }
   static CUDA_HOST_DEVICE bool isScratchLockToken(int64_t token) { return token >= kScratchLockBase; }
   static CUDA_HOST_DEVICE int32_t scratchIndexOfToken(int64_t token) { return static_cast<int32_t>(token - kScratchLockBase); }
   // Non-blocking (the lowering retries in a wave-uniform loop): 1 if acquired.
   static CUDA_DEVICE int32_t tryLockEntry(int64_t token);
   static CUDA_DEVICE void unlockEntry(int64_t token);

   // --- Merging fragments ---
   // Moves the claimed scratch slots into the partition buffers, strided over the block; no-op
   // without scratch.
   CUDA_DEVICE void scatterScratch();
   CUDA_DEVICE void append(PreAggregationHashtableFragment* other);

   CUDA_DEVICE void printMetaInfo(void (*printEntry)(uint8_t*) = nullptr) {
      printf("--------------------PreAggregationHashtableFragmentSMEM [%p]--------------------\n", this);
      int32_t countValidPartitions{0};
      for (uint32_t i = 0; i < numPartitions; i++) {
         countValidPartitions += (partitions[i].getTypeSize() != 0);
      }
      auto entryPrinter = [](uint8_t* entry) {
         Entry* e = reinterpret_cast<Entry*>(entry);
         printf("{entryPtr=%p, next=%p, hashValue=%lu}", e, e->next, e->hashValue);
      };
      printf("typeSize=%d, %d non-empty partitions out of %d\n", typeSize, countValidPartitions, numPartitions);
      for (size_t i = 0; i < numPartitions; i++) {
         if (partitions[i].getLen()) {
            printf("[Partition %lu] ", i);
            partitions[i].printMetaInfo(entryPrinter);
            printf("[END Partition %lu] \n", i);
         }
      }
      printf("---------------[END] PreAggregationHashtableFragmentSMEM [%p]--------------------\n", this);
   }
};

// The kernel-local slot array: [ liveCount(8) | slot0 | slot1 | ... ], slot = [ marker(8) | fragment ].
// Must match the lowering's kKernelLocalHeaderBytes / kKernelLocalMarkerBytes.
struct KernelLocalFragments {
   uint8_t* arr;
   CUDA_DEVICE uint64_t count() const { return *reinterpret_cast<uint64_t*>(arr); }
   CUDA_DEVICE PreAggregationHashtableFragment* at(uint64_t f) const {
      constexpr uint64_t kHeader = 8, kMarker = 8;
      return reinterpret_cast<PreAggregationHashtableFragment*>(arr + (kHeader + kMarker) + f * (kMarker + sizeof(PreAggregationHashtableFragment)));
   }
};

class PreAggregationHashtable {
   public:
   using Entry = PreAggregationHashtableFragment::Entry;
   struct PartitionHt {
      Entry** ht;
      uint64_t hashMask;
   };
   PartitionHt ht[PreAggregationHashtableFragment::numOutputPartitions];
   FlexibleBuffer buffer; // flat array of Entry*, one per unique group (presized, lock-free append)
   int32_t size{0};
   int32_t numMerges{0}; // unused; kept because generated code bakes in sizeof(PreAggregationHashtable)
   int32_t preMergeEntries{0}; // sum of all fragment entry counts; upper bound on #unique groups -> presizes `buffer`
   CUDA_HOST_DEVICE PreAggregationHashtable() : ht(), buffer(sizeof(PreAggregationHashtableFragment::Entry*)) {}
   CUDA_HOST PreAggregationHashtable(PartitionHt* preAllocatedPartitions) : buffer(sizeof(PreAggregationHashtableFragment::Entry*)) {
      memcpy(ht, preAllocatedPartitions, sizeof(PartitionHt) * PreAggregationHashtableFragment::numOutputPartitions);
   }

   public:
   CUDA_DEVICE void printMetaInfo();
};

extern "C" cudaRT::PreAggregationHashtable* initHtFromFrag(PreAggregationHashtableFragment* frag, uint8_t* stream);
extern "C" uint8_t* getCPUIteratorHt(PreAggregationHashtable*, int32_t typeSize);

} // namespace cudaRT
#endif //LINGODB_RUNTIME_GPU_CUDA_PREAGGREGATIONHASHTABLE_CUH
