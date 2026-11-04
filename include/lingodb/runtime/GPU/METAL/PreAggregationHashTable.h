#ifndef LINGODB_RUNTIME_GPU_METAL_PREAGGREGATIONHASHTABLE_H
#define LINGODB_RUNTIME_GPU_METAL_PREAGGREGATIONHASHTABLE_H

#include "FlexibleBuffer.h"

namespace metalRT {
// Mirrors cudaRT::PreAggregationHashtableFragment: the SubOp lowering bakes partitionShift/
// partitionMask/numPartitions and sizeof(fragment) into generated code, so the constants and
// the overall shape must stay in sync with the CUDA design.
class PreAggregationHashtableFragment {
   public:
   // PHYSICAL partitions: the per-fragment buffers the insert path appends to. Few of them, so the
   // lanes of a simdgroup collide on few destinations: insertWarp serves one distinct partition per
   // round, and each round's reservation then covers more lanes.
   static constexpr METAL_CONSTANT uint32_t partitionShift{5}; // 32 physical partitions
   static constexpr METAL_CONSTANT uint32_t numPartitions{1 << partitionShift};
   static constexpr METAL_CONSTANT uint64_t partitionMask{numPartitions - 1};
   // LOGICAL (output) partitions = numPartitions * numSubPartitions. The merge builds one table per
   // logical partition with one threadgroup each, so its parallelism does not depend on the physical
   // count. Threadgroup q scans physical partition (q & partitionMask) and inserts only the entries
   // whose sub-partition bits equal (q >> partitionShift): every entry is inserted exactly once.
   static constexpr METAL_CONSTANT uint32_t subShift{3}; // 8 sub-partitions -> 256 logical
   static constexpr METAL_CONSTANT uint32_t numSubPartitions{1 << subShift};
   static constexpr METAL_CONSTANT uint32_t subMask{numSubPartitions - 1};
   // Hash bit layout: [ physical : partitionShift | sub : subShift | ht index ... ]
   // so outputPartition == hash & outputPartitionMask, and the merged-HT index uses bits above both.
   static constexpr METAL_CONSTANT uint32_t outputShift{partitionShift + subShift};
   static constexpr METAL_CONSTANT uint32_t numOutputPartitions{1u << outputShift};
   static constexpr METAL_CONSTANT uint64_t outputPartitionMask{numOutputPartitions - 1};
   static constexpr METAL_CONSTANT int32_t initCapacity{256};
   // The dedup cache's slot count: the lowering's (LINGODB_PREAGG_CACHE_SLOTS), passed to construct().
   // kMaxCacheSlots bounds the lock bitmap, a threadgroup array of compile-time extent.
   static constexpr METAL_CONSTANT int32_t kCacheSlotsDefault{2048};
   static constexpr METAL_CONSTANT int32_t kMaxCacheSlots{16384};

   struct Entry {
      METAL_DEVICE Entry* next;
      uint64_t hashValue;
      METAL_DEVICE uint8_t* content() METAL_DEVICE { return reinterpret_cast<METAL_DEVICE uint8_t*>(&hashValue + 1); };
      //kv follows
   };

   FlexibleBuffer partitions[numPartitions];
   uint32_t cacheMask{kCacheSlotsDefault - 1};
   // The dedup cache: per slot an entry offset (see cacheOffsetFor, 0 == empty) and the entry's
   // full hash (the inline-hash hint), in device memory like cudaRT's cache/cacheHashes. The fragment
   // is threadgroup-local, so only its own threadgroup reads and writes them. Allocated by construct(),
   // emptied by every resetCache. Null for a host-constructed fragment and on heap exhaustion:
   // every probe misses. Offsets rather than pointers so a slot fits a 32-bit atomic. Their locks are
   // threadgroup memory, see EntryLocks.
   METAL_DEVICE atomic_uint* cacheOffsets{nullptr};
   METAL_DEVICE uint64_t* cacheHashes{nullptr};
   int32_t typeSize{0};

   // Simdgroup-private aggregation scratch: kScratchK direct-mapped slots per simdgroup, so lanes with
   // the same key combine under a simdgroup-local lock instead of contending for the shared cache.
   // Null unless constructed via constructScratch(). Sized for kMaxScratchSimdgroups regardless of
   // the constructing kernel, because a later kernel with wider threadgroups may reuse the slot.
   static constexpr METAL_CONSTANT int32_t kScratchK{16};
   static constexpr METAL_CONSTANT int32_t kMaxScratchSimdgroups{32}; // 1024 threads / 32 lanes
   METAL_DEVICE uint8_t* scratch{nullptr}; // kMaxScratchSimdgroups*kScratchK entries, typeSize bytes each; Entry::next==0 => empty
   // The scratch lock words are threadgroup memory, see EntryLocks.

   METAL_DEVICE FlexibleBuffer* partition(int32_t partitionID) METAL_DEVICE { return &partitions[partitionID]; }

#ifndef __METAL_VERSION__
   PreAggregationHashtableFragment(int32_t typeSize, METAL_DEVICE DeviceHeap* heap) : typeSize(typeSize) {
      for (uint32_t i = 0; i < numPartitions; ++i) {
         new (&partitions[i]) FlexibleBuffer(heap, typeSize);
      }
   }
#else
   // The entry locks, one bit per cache position and one word per scratch slot: cudaRT's __shared__
   // aggrLockBitmap and scratchLocksShared. A device function cannot declare threadgroup memory, so
   // MetalCEmitter declares them in the kernel (__mtl_aggrLocks, __mtl_scratchLocks) and passes them.
   struct EntryLocks {
      threadgroup atomic_uint* cache; // kMaxCacheSlots / 32 words
      threadgroup atomic_uint* scratch; // kMaxScratchSimdgroups * kScratchK words
   };

   // --- Construction ---
   // nSlots: a power of two up to kMaxCacheSlots. The cache's values are left for resetCache.
   void construct(METAL_DEVICE DeviceHeap* heap, int32_t typeSize, int32_t nSlots) METAL_DEVICE {
      this->typeSize = typeSize;
      for (uint32_t i = 0; i < numPartitions; ++i) {
         partitions[i].construct(heap, typeSize);
      }
      scratch = nullptr;
      cacheMask = static_cast<uint32_t>(nSlots - 1);
      METAL_DEVICE uint8_t* mem = reinterpret_cast<METAL_DEVICE uint8_t*>(heapAlloc(heap, (size_t) nSlots * (sizeof(uint64_t) + sizeof(uint32_t))));
      cacheHashes = reinterpret_cast<METAL_DEVICE uint64_t*>(mem);
      cacheOffsets = mem ? reinterpret_cast<METAL_DEVICE atomic_uint*>(mem + (size_t) nSlots * sizeof(uint64_t)) : nullptr;
   }
   // construct() plus the per-simdgroup scratch, on the slot's constructing thread.
   void constructScratch(METAL_DEVICE DeviceHeap* heap, int32_t typeSize, int32_t nSlots) METAL_DEVICE {
      construct(heap, typeSize, nSlots);
      const size_t total = (size_t) kMaxScratchSimdgroups * (size_t) kScratchK;
      scratch = reinterpret_cast<METAL_DEVICE uint8_t*>(heapAlloc(heap, scratchSlotBytes()));
      // Heap exhausted: run without scratch, which every caller already handles.
      if (!scratch) return;
      for (size_t i = 0; i < total; ++i) {
         scratchSlot(static_cast<int32_t>(i))->next = nullptr;
      }
   }
   size_t scratchSlotBytes() METAL_DEVICE { return ((size_t) kMaxScratchSimdgroups * (size_t) kScratchK * (size_t) typeSize + 7) & ~static_cast<size_t>(7); }

   // --- Inserting into the partitions ---
   // Non-collective lock-free append into a partition buffer. Must not be called from a
   // simdgroup-divergent context (see the definition).
   METAL_DEVICE Entry* insertSingle(const uint64_t hash) METAL_DEVICE;
   // Lane-serialized insert (the Metal stand-in for CUDA's __match_any-coalesced insertWarp).
   METAL_DEVICE Entry* insertWarp(const uint64_t hash) METAL_DEVICE;

   // --- Dedup cache ---
   // Slot encoding: (heap-relative byte offset / kCacheOffsetUnit) + 1, with 0 == empty. Counting
   // 8-byte units lets 32 bits address 32GiB of heap. Entries sit at heapAlloc'd chunk bases (64-byte
   // aligned) plus i*typeSize, and typeSize is a multiple of 8 (the entry starts with a pointer), so
   // offsets are multiples of 8. cacheOffsetFor still checks this and returns 0 ("do not cache") when
   // it fails: a broken assumption costs cache hits, never correctness.
   static constexpr METAL_CONSTANT uint32_t kCacheOffsetUnit{8};
   METAL_DEVICE Entry* entryFromCacheOffset(uint32_t off) METAL_DEVICE {
      if (!off) return nullptr;
      METAL_DEVICE DeviceHeap* heap = partitions[0].heap();
      return reinterpret_cast<METAL_DEVICE Entry*>(heap->data() + static_cast<uint64_t>(off - 1u) * kCacheOffsetUnit);
   }
   uint32_t cacheOffsetFor(METAL_DEVICE Entry* e) METAL_DEVICE {
      METAL_DEVICE DeviceHeap* heap = partitions[0].heap();
      const uint64_t raw = static_cast<uint64_t>(
         reinterpret_cast<METAL_DEVICE int8_t*>(e) - reinterpret_cast<METAL_DEVICE int8_t*>(heap->data()));
      if (raw % kCacheOffsetUnit != 0) return 0u; // unencodable -> stays out of the cache
      return static_cast<uint32_t>(raw / kCacheOffsetUnit) + 1u;
   }
   // Slot `pos`'s entry: a plain load, the caller acquires (cacheAcquire) before reading the entry.
   // Without a cache (heap exhausted) every probe misses.
   __attribute__((always_inline)) METAL_DEVICE Entry* loadCacheEntry(int32_t pos) METAL_DEVICE {
      if (!cacheOffsets) return nullptr;
      return entryFromCacheOffset(atomic_load_explicit(&cacheOffsets[pos], metal::memory_order_relaxed));
   }
   static void cacheAcquire() { metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_threadgroup); }
   // Publishes a fully initialized entry (and its hash, stored first) at `pos`.
   __attribute__((always_inline)) void publishCacheEntry(int32_t pos, METAL_DEVICE Entry* entry) METAL_DEVICE {
      if (!cacheOffsets) return;
      const uint32_t off = cacheOffsetFor(entry);
      metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_threadgroup); // release
      atomic_exchange_explicit(&cacheOffsets[pos], off, metal::memory_order_relaxed);
   }
   // The inline-hash hint of slot `pos`. Plain accesses (no 64-bit atomics): a torn or stale hash only
   // turns a hit into a miss or costs a key compare. Read only behind a non-empty offset, so a stale
   // hash from an earlier launch is never consulted and the slots need no zeroing.
   uint64_t cacheHash(int32_t pos) METAL_DEVICE { return cacheHashes ? cacheHashes[pos] : 0; }
   void setCacheHash(int32_t pos, uint64_t hash) METAL_DEVICE {
      if (cacheHashes) cacheHashes[pos] = hash;
   }
   // Called by every thread of the threadgroup at the start of a kernel that inserts (cudaRT's
   // resetCache): empties the cache and frees every lock.
   void resetCache(EntryLocks locks, int32_t threadIdx, int32_t threadgroupSize) METAL_DEVICE;

   // --- Scratch ---
   // outputShift, NOT partitionShift: these bits must not move when the physical partition count
   // changes, or the scratch slots re-hash and pre-aggregation collapses (same argument as the
   // dedup cache's index -- see PreAggregationLookup.cpp).
   static int32_t scratchIndex(uint64_t hash, int32_t simdgroupId) {
      return simdgroupId * kScratchK + static_cast<int32_t>((hash >> outputShift) & (kScratchK - 1));
   }
   METAL_DEVICE Entry* scratchSlot(int32_t index) METAL_DEVICE {
      return reinterpret_cast<METAL_DEVICE Entry*>(scratch + (size_t) index * (size_t) typeSize);
   }
   // Null without scratch (constructed via plain construct()).
   METAL_DEVICE Entry* scratchSlotForHash(uint64_t hash, int32_t simdgroupId) METAL_DEVICE {
      if (!scratch) return nullptr;
      return scratchSlot(scratchIndex(hash, simdgroupId));
   }
   // -1 without scratch.
   int64_t scratchLockForHash(uint64_t hash, int32_t simdgroupId) METAL_DEVICE {
      if (!scratch) return -1;
      return scratchLockToken(scratchIndex(hash, simdgroupId));
   }

   // --- Entry locks ---
   // The generated code names an entry's lock by one i64 token: a cache position (< kMaxCacheSlots)
   // selects that bit of EntryLocks::cache, kMaxCacheSlots + i scratch slot i's word of
   // EntryLocks::scratch (cudaRT: kScratchLockBase).
   static int64_t scratchLockToken(int32_t scratchIndex) { return static_cast<int64_t>(kMaxCacheSlots) + scratchIndex; }
   static bool isScratchLockToken(int64_t token) { return token >= kMaxCacheSlots; }
   static int32_t scratchIndexOfToken(int64_t token) { return static_cast<int32_t>(token - kMaxCacheSlots); }
   struct LockBit {
      threadgroup atomic_uint* word;
      uint32_t bit;
   };
   static LockBit lockBit(int64_t token, EntryLocks locks) {
      if (isScratchLockToken(token)) return {&locks.scratch[scratchIndexOfToken(token)], 1u};
      return {&locks.cache[token >> 5], 1u << (token & 31)};
   }
   // Non-blocking (the lowering retries in a simdgroup-uniform loop): 1 if acquired. failedAttempts
   // counts the thread's lost rounds since its last acquire.
   //
   // After more lost rounds than one simdgroup's own turn-taking explains, a visibly held lock costs a
   // load instead of an atomic: with all simdgroups re-exchanging one hot word every round, the
   // holder's release starved (TPC-DS q2, 35 s -> 14 ms). Loading on every lost round cost q1 +7%.
   //
   // Fence scope: a cache position's word is threadgroup memory but guards an entry in device memory,
   // and a threadgroup-scope fence does not order the two on AGX (q9 SF10 lost single updates in ~6%
   // of runs; device scope 1000/1000 clean). A scratch slot is simdgroup-private, so its handoff never
   // leaves the simdgroup and threadgroup scope suffices (device scope cost q1 SF10 17%).
   __attribute__((always_inline)) static int32_t tryLockEntry(int64_t token, thread uint32_t& failedAttempts, EntryLocks locks) {
      const LockBit lock = lockBit(token, locks);
      if ((failedAttempts > 32 && (atomic_load_explicit(lock.word, metal::memory_order_relaxed) & lock.bit) != 0u) ||
          (atomic_fetch_or_explicit(lock.word, lock.bit, metal::memory_order_relaxed) & lock.bit) != 0u) {
         ++failedAttempts;
         return 0;
      }
      failedAttempts = 0;
      lockFence(token);
      return 1;
   }
   __attribute__((always_inline)) static void unlockEntry(int64_t token, EntryLocks locks) {
      lockFence(token);
      const LockBit lock = lockBit(token, locks);
      atomic_fetch_and_explicit(lock.word, ~lock.bit, metal::memory_order_relaxed);
   }
   static void lockFence(int64_t token) {
      constexpr metal::mem_flags flags = metal::mem_flags::mem_device | metal::mem_flags::mem_threadgroup;
      if (isScratchLockToken(token)) {
         metal::atomic_thread_fence(flags, metal::memory_order_seq_cst, metal::thread_scope_threadgroup);
      } else {
         metal::atomic_thread_fence(flags, metal::memory_order_seq_cst, metal::thread_scope_device);
      }
   }

   // --- Merging fragments ---
   // Moves the claimed scratch slots into the partition buffers, strided over the threadgroup;
   // no-op without scratch.
   void scatterScratch(int32_t threadIdx, int32_t threadgroupSize) METAL_DEVICE;
   void append(METAL_DEVICE PreAggregationHashtableFragment* other) METAL_DEVICE;
#endif
};

class PreAggregationHashtable {
   public:
   using Entry = PreAggregationHashtableFragment::Entry;
   // Mirrors cudaRT::PreAggregationHashtable::PartitionHt (no lock/offset members; the merge
   // locks a bucket by exchanging the head pointer's low word).
   struct PartitionHt {
      METAL_DEVICE Entry* METAL_DEVICE* ht;
      uint64_t hashMask;
   };
   PartitionHt ht[PreAggregationHashtableFragment::numOutputPartitions];
   FlexibleBuffer buffer; // flat array of Entry*, one per unique group (presized, lock-free append)
   int32_t size{0};
   int32_t numMerges{0}; // never read; kept because generated code bakes in sizeof(PreAggregationHashtable)
   int32_t preMergeEntries{0}; // sum of all fragment entry counts; upper bound on #unique groups -> presizes `buffer`
};

// mergeFragmentsToHT's threadgroup arrays: compaction slots for every simdgroup of the widest
// threadgroup, and cudaRT's 2048 bucket-stripe locks.
constexpr METAL_CONSTANT int32_t kMergeSimdWidth = 32;
constexpr METAL_CONSTANT int32_t kMergeCompactSimdgroups = PreAggregationHashtableFragment::kMaxScratchSimdgroups;
constexpr METAL_CONSTANT int32_t kMergeCompactSlots = kMergeCompactSimdgroups * 2 * kMergeSimdWidth;
constexpr METAL_CONSTANT int32_t kMergeStripeLocks = 2048;

} // namespace metalRT
#endif //LINGODB_RUNTIME_GPU_METAL_PREAGGREGATIONHASHTABLE_H
