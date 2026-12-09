#include "lingodb/runtime/GPU/CUDA/PreAggregationHashTable.cuh"
#include "lingodb/runtime/GPU/CUDA/Locking.cuh"
#include "lingodb/runtime/GPU/CUDA/helpers.cuh"
#include "lingodb/runtime/GPU/CUDA/QueryAlloc.h"
#include "lingodb/runtime/GPU/CUDA/CudaUtils.cuh"
#include "lingodb/runtime/GPU/CUDA/DeviceHeap.cuh"
namespace cudaRT {
// The entry locks, in shared memory so an acquire stays on the SM; the entries they guard are in
// global memory. One word per scratch slot, and one bit per cache position (kMaxCacheSlots bits
// cover any slot count). A single array per block: two scratch aggregations in one kernel share
// it, which only over-serializes. Zeroed by resetCache at the start of every inserting kernel.
__shared__ unsigned long long scratchLocksShared[PreAggregationHashtableFragment::kMaxScratchWarps * PreAggregationHashtableFragment::kScratchK];
__shared__ uint32_t aggrLockBitmap[PreAggregationHashtableFragment::kMaxCacheSlots / 32];

// --- The fragment ---

// Single-threaded (the block leader constructs); a block barrier and resetCache follow before
// any insert.
__device__ PreAggregationHashtableFragment::PreAggregationHashtableFragment(int32_t typeSize, bool gpu, bool useScratch, int32_t nSlots) : typeSize(typeSize) {
   cacheMask = nSlots - 1;
   cache = reinterpret_cast<Entry**>(heapAlloc((size_t) nSlots * sizeof(Entry*)));
   cacheHashes = reinterpret_cast<uint64_t*>(heapAlloc((size_t) nSlots * sizeof(uint64_t)));
   for (uint32_t i = 0; i < numPartitions; ++i) {
      new (&partitions[i]) FlexibleBuffer(typeSize);
   }
   scratch = nullptr;
   scratchLocks = nullptr;
   scratchWarps = 0;
   if (useScratch) {
      // Allocated for the widest block, since a later kernel with wider blocks reuses the slot
      // (TPC-DS q14a/q14b/q75 construct with 256 threads and insert with 512). Only the
      // constructing block's warps are emptied here; resetCache empties the rest when needed.
      scratchWarps = (blockDim.x + warpSize - 1) / warpSize;
      scratch = reinterpret_cast<uint8_t*>(heapAlloc((size_t) kMaxScratchWarps * kScratchK * (size_t) typeSize));
      const size_t total = (size_t) scratchWarps * (size_t) kScratchK;
      for (size_t i = 0; i < total; ++i) {
         scratchSlot(static_cast<int32_t>(i))->next = nullptr; // empty
         scratchLocksShared[i] = 0ull; // free
      }
   }
}

// `hash` must be the full 64-bit hash: the cache and the merge compare it against hashValue.
__device__ PreAggregationHashtableFragment::Entry* PreAggregationHashtableFragment::insertWarp(const uint64_t hash) {
   const uint32_t partitionID{static_cast<uint32_t>(hash) & partitionMask};
   const unsigned long long mask = __match_any_sync(__activemask(), partitionID);
   const int32_t numWriters{static_cast<int32_t>(__popcll(mask))};
   const int32_t leader{__ffsll(mask) - 1};
   const int32_t lane = threadIdx.x % warpSize;
   const int laneOffset = __popcll(mask & ((1ULL << lane) - 1));
   FlexibleBuffer* myPartition = &partitions[partitionID];
   Entry* newEntry{nullptr};
   if (laneOffset == 0) {
      // Groups of distinct partitions have distinct leaders, so no two leaders reserve in the same buffer.
      newEntry = reinterpret_cast<Entry*>(myPartition->insertConcurrent(numWriters));
   }
   uint8_t* bytes = reinterpret_cast<uint8_t*>(__shfl_sync(mask, (unsigned long long) newEntry, leader));
   newEntry = reinterpret_cast<Entry*>(&bytes[laneOffset * typeSize]);
   newEntry->hashValue = hash;
   newEntry->next = nullptr;
   return newEntry;
}

// Lock-free, like insertWarp, so the two may run concurrently.
__device__ PreAggregationHashtableFragment::Entry* PreAggregationHashtableFragment::insertSingle(const uint64_t hash) {
   const uint32_t partitionID = static_cast<uint32_t>(hash) & partitionMask;
   FlexibleBuffer* part = &partitions[partitionID];
   Entry* e = reinterpret_cast<Entry*>(part->insertConcurrent(1));
   e->hashValue = hash;
   e->next = nullptr;
   return e;
}

// The cache is in global memory and outlives the kernel, but every inserting kernel starts with an
// empty one. The locks are __shared__ and start uninitialized in every kernel, also in a block that
// did not construct the fragment: a stale non-zero word can never be acquired, and the try-retry
// loop would spin forever.
__device__ __attribute__((noinline)) void PreAggregationHashtableFragment::resetCache() {
   const int32_t n = cacheMask + 1;
   for (int i = threadIdx.x; i < n; i += blockDim.x) {
      cache[i] = nullptr; // a slot is occupied iff cache[i] != null; an empty slot's hash is don't-care
      cacheHashes[i] = 0ull;
   }
   for (int i = threadIdx.x; i < (n + 31) / 32; i += blockDim.x) aggrLockBitmap[i] = 0u;
   const int32_t warps = (blockDim.x + warpSize - 1) / warpSize;
   const int32_t emptiedWarps = scratchWarps;
   if (scratch) {
      // A block wider than any before: its extra warps' slots start empty.
      for (int i = emptiedWarps * kScratchK + threadIdx.x; i < warps * kScratchK; i += blockDim.x) {
         scratchSlot(i)->next = nullptr;
      }
      const int32_t nLocks = max(warps, emptiedWarps) * kScratchK;
      for (int i = threadIdx.x; i < nLocks; i += blockDim.x) {
         scratchLocksShared[i] = 0ull;
      }
   }
   __syncthreads();
   // After the barrier: every thread has read the old extent. scatterScratch reads the new one.
   if (scratch && threadIdx.x == 0 && warps > emptiedWarps) scratchWarps = warps;
}

__device__ void PreAggregationHashtableFragment::publishCacheEntry(int32_t pos, Entry* entry) {
   __threadfence_block(); // release: the entry before the pointer
   atomicExch_block(reinterpret_cast<unsigned long long*>(&cache[pos]), reinterpret_cast<unsigned long long>(entry));
}

__device__ PreAggregationHashtableFragment::Entry* PreAggregationHashtableFragment::scratchSlotForHash(uint64_t hash) {
   if (!scratch) return nullptr;
   return scratchSlot(scratchIndex(hash, threadIdx.x / warpSize));
}

__device__ int64_t PreAggregationHashtableFragment::scratchLockForHash(uint64_t hash) {
   if (!scratch) return -1;
   return scratchLockToken(scratchIndex(hash, threadIdx.x / warpSize));
}

// A scratch lock is a 0/1 word taken with atomicExch; a cache lock is one bit of the bitmap taken
// with atomicOr, acquired iff the bit was clear.
__device__ int32_t PreAggregationHashtableFragment::tryLockEntry(int64_t token) {
   if (isScratchLockToken(token)) {
      if (atomicExch(&scratchLocksShared[scratchIndexOfToken(token)], 1ull) != 0ull) return 0;
   } else {
      uint32_t* word = &aggrLockBitmap[token >> 5];
      const uint32_t m = 1u << (token & 31);
      if ((atomicOr(word, m) & m) != 0u) return 0;
   }
   __threadfence_block(); // acquire
   return 1;
}
__device__ void PreAggregationHashtableFragment::unlockEntry(int64_t token) {
   __threadfence_block(); // release
   if (isScratchLockToken(token)) {
      atomicExch(&scratchLocksShared[scratchIndexOfToken(token)], 0ull);
   } else {
      atomicAnd(&aggrLockBitmap[token >> 5], ~(1u << (token & 31)));
   }
}

// Moves every claimed scratch slot into the partition buffers, so the merge treats it like any
// other entry.
__device__ void PreAggregationHashtableFragment::scatterScratch() {
   if (!scratch) return;
   const int32_t total = scratchWarps * kScratchK;
   for (int32_t i = threadIdx.x; i < total; i += blockDim.x) {
      Entry* src = scratchSlot(i);
      if (src->next == nullptr) continue; // empty slot
      Entry* dst = insertSingle(src->hashValue);
      memcpy(dst->content, src->content, (size_t) typeSize - sizeof(Entry));
   }
}

__device__ void PreAggregationHashtableFragment::append(PreAggregationHashtableFragment* other) {
   auto threadInWarp = threadIdx.x % warpSize;
   auto warpIdx = threadIdx.x / warpSize;
   auto numWarps = (blockDim.x + warpSize - 1) / warpSize; // rounded up: a block below one warp must still advance

   if (threadInWarp == 0) {
      for (int i = warpIdx; i < numPartitions; i += numWarps) {
         FlexibleBuffer* flexBufPtr = other->partition(i);
         if (flexBufPtr->getLen()) {
            // Device-scope lock: blocks of the whole grid append into the same fragment.
            acquireLock(partitions[i].getLock());
            partitions[i].merge(flexBufPtr);
            relLock(partitions[i].getLock());
         }
      }
   }
}

// --- Building the merge target: scatterFragmentScratchKernel, prepHtFromFrag, presizeHtBuffer ---

// One block per fragment (grid-strided).
__global__ void scatterFragmentScratchKernel(uint8_t* arr) {
   const KernelLocalFragments frags{arr};
   const uint64_t liveCount = frags.count();
   for (uint64_t fragIdx = blockIdx.x; fragIdx < liveCount; fragIdx += gridDim.x) {
      frags.at(fragIdx)->scatterScratch();
   }
}

// Device replica of helpers.cuh::getHtSizeMask (host-only): round the entry count up to a power of
// two with the same 1.25 load-factor slack.
__device__ __forceinline__ uint64_t htSizeFor(uint64_t numElements) {
   uint64_t v = numElements + (numElements >> 2);
   v--;
   v |= v >> 1;
   v |= v >> 2;
   v |= v >> 4;
   v |= v >> 8;
   v |= v >> 16;
   v |= v >> 32;
   v++;
   return v < 1 ? 1 : v;
}

// One block per logical partition: sums its physical partition's length over the live fragments,
// allocates the bucket array from the device heap and zeroes it. Everything on the device, so the
// host neither copies the fragments back nor synchronizes.
__global__ void prepHtFromFrag(uint8_t* arr, cudaRT::PreAggregationHashtable* htOut) {
   using Frag = cudaRT::PreAggregationHashtableFragment;
   using Entry = cudaRT::PreAggregationHashtable::Entry;
   const KernelLocalFragments frags{arr};
   const uint64_t liveCount = frags.count();
   const uint32_t logicalPartition = blockIdx.x;
   if (logicalPartition >= Frag::numOutputPartitions) return;
   const uint32_t physicalPartition = logicalPartition & Frag::partitionMask;

   // Block 0 also initializes the fields the merge touches; distinct from ht[logicalPartition], so
   // no ordering hazard with the other blocks.
   if (logicalPartition == 0 && threadIdx.x == 0) {
      new (&htOut->buffer) cudaRT::FlexibleBuffer(sizeof(Entry*));
      htOut->size = 0;
      htOut->numMerges = 0;
   }

   // The block inserts only its sub-partition's slice of the physical partition. Counting the slice
   // would need a full scan, so it is estimated as an even split: a sizing hint only (the table
   // chains, so a wrong size costs probes, never correctness).
   uint64_t partial = 0;
   for (uint64_t fragIdx = threadIdx.x; fragIdx < liveCount; fragIdx += blockDim.x) {
      partial += static_cast<uint64_t>(frags.at(fragIdx)->partition(physicalPartition)->getLen());
   }
   __shared__ uint64_t total;
   __shared__ Entry** buckets;
   __shared__ uint64_t numSlots;
   if (threadIdx.x == 0) total = 0;
   __syncthreads();
   atomicAdd(reinterpret_cast<unsigned long long*>(&total), static_cast<unsigned long long>(partial));
   __syncthreads();

   if (threadIdx.x == 0) {
      const uint64_t sliceEstimate = (total + Frag::numSubPartitions - 1) / Frag::numSubPartitions;
      numSlots = htSizeFor(sliceEstimate);
      buckets = reinterpret_cast<Entry**>(cudaRT::heapAlloc(numSlots * sizeof(Entry*)));
      htOut->ht[logicalPartition].ht = buckets;
      htOut->ht[logicalPartition].hashMask = numSlots - 1;
      // The grand total presizes the flat buffer (presizeHtBuffer). The slice, not `total`: this
      // runs once per logical partition.
      atomicAdd(&htOut->preMergeEntries, static_cast<int>(sliceEstimate));
   }
   __syncthreads();
   for (uint64_t i = threadIdx.x; i < numSlots; i += blockDim.x) {
      buckets[i] = nullptr;
   }
}

// Presizes the flat buffer for every (upper-bounded) unique group, so the merge appends lock-free.
__global__ void presizeHtBuffer(cudaRT::PreAggregationHashtable* htOut) {
   if (blockIdx.x == 0 && threadIdx.x == 0) {
      htOut->buffer.presizeSingleChunk(htOut->preMergeEntries);
   }
}

// `arrDeviceAsFrag` is the kernel-local slot array (KernelLocalFragments). The host allocates only
// the table struct; the kernels size and allocate the rest. All on `stream`, the stream the
// lowering launches the merge on next, so there is no host round-trip.
extern "C" cudaRT::PreAggregationHashtable* initHtFromFrag(cudaRT::PreAggregationHashtableFragment* arrDeviceAsFrag, uint8_t* stream) {
   cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
   uint8_t* arrDevice = reinterpret_cast<uint8_t*>(arrDeviceAsFrag);
   cudaRT::PreAggregationHashtable* preAggrHTDevice = nullptr;
   CHECK_CUDA_ERROR(cudaMallocAsync(&preAggrHTDevice, sizeof(cudaRT::PreAggregationHashtable), s));
   mgpu_track_query_alloc(preAggrHTDevice);
   // prepHtFromFrag accumulates preMergeEntries, so it must start at 0.
   CHECK_CUDA_ERROR(cudaMemsetAsync(preAggrHTDevice, 0, sizeof(cudaRT::PreAggregationHashtable), s));
   {
      KernelLaunchTimer _kt("LIB_scatterFragmentScratch", s);
      scatterFragmentScratchKernel<<<1024, 256, 0, s>>>(arrDevice);
   }
   CHECK_CUDA_ERROR(cudaGetLastError());
   {
      KernelLaunchTimer _kt("LIB_prepHtFromFrag", s);
      prepHtFromFrag<<<cudaRT::PreAggregationHashtableFragment::numOutputPartitions, 256, 0, s>>>(arrDevice, preAggrHTDevice);
   }
   CHECK_CUDA_ERROR(cudaGetLastError());
   {
      KernelLaunchTimer _kt("LIB_presizeHtBuffer", s);
      presizeHtBuffer<<<1, 1, 0, s>>>(preAggrHTDevice);
   }
   CHECK_CUDA_ERROR(cudaGetLastError());
   return preAggrHTDevice;
}

// --- The merge: _mlir_ciface_mergeFragmentsToHT and its helpers ---

// Compile-time A/B switch for the merge's mutual exclusion:
//   1 (default) = shared-memory stripe locks (tryInsertOrCombineStriped)
//   0           = the bucket head is its own lock (tryInsertOrCombineHeadLock)
//   2           = like 0, behind a 1024-slot shared dedup cache (dumpEntryToLocalHT; the pre-b1ea39e8 code)
//   3           = like 0, with device-scope atomics and fences
#ifndef LINGODB_MERGE_LOCK_MODE
#define LINGODB_MERGE_LOCK_MODE 1
#endif
#define LINGODB_MERGE_STRIPE_LOCKS (LINGODB_MERGE_LOCK_MODE == 1)

// Stripe locks of one bit instead of one word: 32x the stripes in the same 8 KB. Pays off with
// wave64 and a wave-uniform retry, where every false-sharing collision costs the whole wave a
// round (MI300A, TPC-H q18 SF10: 2048 word locks 59.2 ms, per-entry locks 33.0 ms). Two lanes on
// different bits of one word both acquire. Release must clear only its own bit (atomicAnd).
// Off on CUDA, where the word locks win and this path is untested.
#ifndef LINGODB_MERGE_BIT_LOCKS
#if defined(LINGODB_GPU_CUDA)
#define LINGODB_MERGE_BIT_LOCKS 0
#else
#define LINGODB_MERGE_BIT_LOCKS 1
#endif
#endif

// 8 KB of shared memory either way. On NVIDIA 32 KB of word locks limited the merge to 3 blocks per
// SM, and the kernel is bound by global-memory latency, so it needs the occupancy more.
#if LINGODB_MERGE_BIT_LOCKS
#define LINGODB_MERGE_LOCKS 65536 // must be a multiple of 32
#define LINGODB_MERGE_LOCK_WORDS (LINGODB_MERGE_LOCKS / 32)
#else
#define LINGODB_MERGE_LOCKS 2048
#define LINGODB_MERGE_LOCK_WORDS LINGODB_MERGE_LOCKS
#endif

// One block owns each logical partition, so the bucket locks and the chain writes need only block
// scope. Mode 3 uses device scope, to measure what that buys.
#if LINGODB_MERGE_LOCK_MODE == 3
#define MERGE_LOCK_EXCH(addr, val) atomicExch((addr), (val))
#define MERGE_LOCK_FENCE() __threadfence()
#else
#define MERGE_LOCK_EXCH(addr, val) atomicExch_block((addr), (val))
#define MERGE_LOCK_FENCE() __threadfence_block()
#endif

using MergeEntry = PreAggregationHashtable::Entry;
using MergeEqFn = bool (*)(uint8_t*, uint8_t*);
using MergeCombineFn = void (*)(uint8_t*, uint8_t*);

#if LINGODB_MERGE_LOCK_MODE == 2
constexpr int kLocalCacheSlots = 1024;
#endif

// One logical partition's merge target, as the insert paths below see it.
struct MergeTarget {
   PreAggregationHashtable* preAggrHT;
   MergeEntry** ht;
   uint64_t htMask;
   unsigned int* stripeLocks; // mode 1 only
#if LINGODB_MERGE_LOCK_MODE == 2
   MergeEntry** localCache;
   int* cacheOccupancy;
#endif
   MergeEqFn eq;
   MergeCombineFn combine;

   __device__ uint64_t bucket(uint64_t hash) const { return (hash >> PreAggregationHashtableFragment::outputShift) & htMask; }
   __device__ bool keysEqual(MergeEntry* a, MergeEntry* b) const { return eq(a->content, b->content); }
   __device__ void combineInto(MergeEntry* dst, MergeEntry* src) const { combine(dst->content, src->content); }
   // The buffer is presized to an upper bound of the unique groups, so one atomicAdd reserves the slot.
   __device__ void recordNewGroup(MergeEntry* entry) const {
      warpAggAtomicAddCountI32(&preAggrHT->size);
      auto** slot = reinterpret_cast<MergeEntry**>(preAggrHT->buffer.insertLockFree());
      *slot = entry;
   }
};

// Under the bucket's lock: combines the candidate into the chain entry with its key, or prepends it
// as a new group. `head` points to the tagged head, which a prepend replaces.
__device__ __forceinline__ void combineOrPrepend(const MergeTarget& target, MergeEntry** head, MergeEntry* candidate, uint64_t candidateHash) {
   MergeEntry* oldHead = *head;
   for (MergeEntry* node = untag(oldHead); node; node = node->next) {
      if (node->hashValue == candidateHash && target.keysEqual(node, candidate)) {
         target.combineInto(node, candidate);
         return;
      }
   }
   MergeEntry* newHead = tag(candidate, oldHead, candidateHash);
   candidate->next = untag(oldHead);
   *head = newHead;
   target.recordNewGroup(candidate);
}

// Modes 0, 2 and 3: the bucket head is its own lock (the sentinel 1). Single attempt: returns false
// when the bucket is held, and the caller retries collectively.
__device__ __forceinline__ bool tryInsertOrCombineHeadLock(const MergeTarget& target, MergeEntry* candidate, uint64_t candidateHash) {
   const uint64_t pos = target.bucket(candidateHash);
   MergeEntry* head = reinterpret_cast<MergeEntry*>(MERGE_LOCK_EXCH((unsigned long long*) &target.ht[pos], 1ull));
   if ((unsigned long long) head == 1ull) return false;
   MERGE_LOCK_FENCE(); // acquire
   combineOrPrepend(target, &head, candidate, candidateHash);
   MERGE_LOCK_FENCE(); // release
   MERGE_LOCK_EXCH((unsigned long long*) &target.ht[pos], (unsigned long long) head);
   return true;
}

// Mode 1 (default): a shared lock guards a stripe of buckets (pos & (LINGODB_MERGE_LOCKS-1)), and
// ht[pos] becomes a plain pointer: two shared atomics per insert instead of two global ones.
// Single attempt, like mode 0.
__device__ __forceinline__ bool tryInsertOrCombineStriped(const MergeTarget& target, MergeEntry* candidate, uint64_t candidateHash) {
   const uint64_t pos = target.bucket(candidateHash);
   const unsigned int stripe = static_cast<unsigned int>(pos) & (LINGODB_MERGE_LOCKS - 1u);
#if LINGODB_MERGE_BIT_LOCKS
   // Scatter the stripe over (word, bit) with an odd multiplier, a bijection. A plain split puts 32
   // consecutive stripes in one word, so a few hot groups contend on one address (q12 +14%, q14 +26%);
   // taking the word from the low bits concentrates words under high cardinality (q18 gives back a third).
   const unsigned int lockMix = (stripe * 2654435761u) & (LINGODB_MERGE_LOCKS - 1u);
   const unsigned int lockWord = lockMix & (LINGODB_MERGE_LOCK_WORDS - 1u);
   const unsigned int lockBit = 1u << (lockMix / LINGODB_MERGE_LOCK_WORDS);
   if ((atomicOr_block(&target.stripeLocks[lockWord], lockBit) & lockBit) != 0u) return false;
#else
   if (atomicExch_block(&target.stripeLocks[stripe], 1u) != 0u) return false;
#endif
   __threadfence_block(); // acquire
   combineOrPrepend(target, &target.ht[pos], candidate, candidateHash); // a plain pointer under the stripe lock
   __threadfence_block(); // release
#if LINGODB_MERGE_BIT_LOCKS
   atomicAnd_block(&target.stripeLocks[lockWord], ~lockBit);
#else
   atomicExch_block(&target.stripeLocks[stripe], 0u);
#endif
   return true;
}

__device__ __forceinline__ bool tryInsertOrCombine(const MergeTarget& target, MergeEntry* candidate, uint64_t candidateHash) {
#if LINGODB_MERGE_STRIPE_LOCKS
   return tryInsertOrCombineStriped(target, candidate, candidateHash);
#else
   return tryInsertOrCombineHeadLock(target, candidate, candidateHash);
#endif
}

// Retries until this lane's entry is in. The loop gate is wave-uniform and a winner releases within
// its round, so no lane is parked holding a lock: a per-lane loop or a blocking spin deadlocks a
// lock-step CDNA wavefront. The ballot is over the active lanes, so divergent callers are safe.
__device__ __forceinline__ void insertOrCombine(const MergeTarget& target, MergeEntry* candidate, uint64_t candidateHash) {
   bool pending = true;
   while (LINGODB_ACTIVE_BALLOT(pending) != 0ull) {
      if (pending && tryInsertOrCombine(target, candidate, candidateHash)) pending = false;
   }
}

#if LINGODB_MERGE_LOCK_MODE == 2
// Combines a candidate in the block's shared dedup cache before it reaches the table: linear probe,
// combine on a key hit, claim an empty slot, and fall through to the table after a few misses.
// Bypassed once the cache is ~7/8 full, where an absent key only burns the probes.
__device__ __forceinline__ void dumpEntryToLocalHT(const MergeTarget& target, MergeEntry* candidate, uint64_t candidateHash) {
   MergeEntry** localCache = target.localCache;
   constexpr int numElems = kLocalCacheSlots;
   if (*target.cacheOccupancy * 8 >= numElems * 7) {
      insertOrCombine(target, candidate, candidateHash);
      return;
   }
   const uint64_t pos = candidateHash >> PreAggregationHashtableFragment::outputShift & (numElems - 1);
   const int probeThreshold = (numElems > 64) ? (numElems / 64) : 1;
   for (int i = 0; i < probeThreshold; ++i) {
      int index = (pos + i) % numElems;
      auto before = reinterpret_cast<MergeEntry*>(atomicCAS_block((unsigned long long*) &localCache[index], 0ull, (unsigned long long) candidate));
      if (before) { // occupied: lock it and try to combine
         do {
            before = reinterpret_cast<MergeEntry*>(atomicExch_block((unsigned long long*) &localCache[index], 1ull));
         } while ((unsigned long long) before == 1ull);
         __threadfence_block(); // acquire
         if (before->hashValue == candidateHash && target.keysEqual(before, candidate)) {
            target.combineInto(before, candidate);
            __threadfence_block();
            atomicExch_block((unsigned long long*) &localCache[index], (unsigned long long) before);
            return;
         }
         __threadfence_block();
         atomicExch_block((unsigned long long*) &localCache[index], (unsigned long long) before); // not ours: restore
      } else {
         atomicAdd_block(target.cacheOccupancy, 1); // claimed an empty slot
         return;
      }
   }
   insertOrCombine(target, candidate, candidateHash);
}
#endif

// Tier 2: the table.
__device__ __forceinline__ void mergeInsert(const MergeTarget& target, MergeEntry* candidate, uint64_t candidateHash) {
#if LINGODB_MERGE_LOCK_MODE == 2
   dumpEntryToLocalHT(target, candidate, candidateHash);
#else
   insertOrCombine(target, candidate, candidateHash);
#endif
}

// Tier 1: a thread's consecutive entries with the same key combine in a register, without memory
// traffic or locks; only a key change sends the running entry on to the table. Not optional: in a
// low-cardinality group-by (TPC-H q9) it absorbs nearly everything (q9's merge 1 -> 7.9 ms without).
struct MergeRun {
   MergeEntry* entry;
   uint64_t hash;

   __device__ __forceinline__ void add(MergeEntry* candidate, uint64_t candidateHash, const MergeTarget& target) {
      if (entry == nullptr) {
         entry = candidate;
         hash = candidateHash;
      } else if (hash == candidateHash && target.keysEqual(entry, candidate)) {
         target.combineInto(entry, candidate);
      } else {
         mergeInsert(target, entry, hash);
         entry = candidate;
         hash = candidateHash;
      }
   }
   __device__ __forceinline__ void flush(const MergeTarget& target) {
      if (entry) mergeInsert(target, entry, hash);
      entry = nullptr;
   }
};

// Tier 0: the entries that pass the sub-partition filter are ballot-compacted per warp and handed
// to tier 1 a full warp at a time, so the table probes issue warpSize loads at once. All lanes of
// the warp call every method together, so `count` stays warp-uniform. 2 * LINGODB_WAVE_LANES slots:
// at most warpSize - 1 are left after a drain, and one add brings at most warpSize more. Warps past
// kMaxCompactWarps (the merge launches 256 threads) skip tier 0.
constexpr int kMaxCompactWarps = 8;
using CompactSlots = MergeEntry* [kMaxCompactWarps][2 * LINGODB_WAVE_LANES]; // in shared memory, declared by the merge
struct WarpCompaction {
   CompactSlots& slots;
   uint32_t warp; // < kMaxCompactWarps
   uint32_t lane;
   int32_t count;

   __device__ __forceinline__ MergeEntry*& slot(int32_t i) { return slots[warp][i]; }

   __device__ __forceinline__ void add(bool keep, MergeEntry* entry) {
      // 64-bit masks: a CDNA wavefront has 64 lanes.
      const unsigned long long keepMask = __ballot_sync(LINGODB_FULL_LANE_MASK, keep);
      const int rank = __popcll(keepMask & ((1ull << lane) - 1ull));
      if (keep) slot(count + rank) = entry;
      count += __popcll(keepMask);
      __syncwarp(); // publish the slots before any lane drains them
   }
   // Lanes with the same hash combine before the table: when a logical partition holds only a few
   // keys, all lanes would otherwise hammer the same buckets. A tree over the rank within the group
   // (match_any finds every member wherever it sits) combines the group into its rank-0 lane with a
   // critical path of log2(group size). Returns true on that lane. Free when all hashes differ.
   __device__ __forceinline__ bool combineSameHashLanes(MergeEntry* mine, uint64_t hash, MergeRun& run, const MergeTarget& target) {
      const unsigned long long sameHashLanes = __match_any_sync(LINGODB_FULL_LANE_MASK, hash);
      const int rank = __popcll(sameHashLanes & ((1ull << lane) - 1ull));
      const int groupSize = __popcll(sameHashLanes);
      for (int step = 1; step < groupSize; step <<= 1) {
         if ((rank & ((step << 1) - 1)) == 0 && rank + step < groupSize) {
            // the lane holding rank (rank+step): clear that many low set bits
            unsigned long long m = sameHashLanes;
            for (int i = 0; i < rank + step; ++i) m &= m - 1;
            MergeEntry* partner = slot(__ffsll(m) - 1);
            // Same hash, different key: the partner's subtree goes to the run instead.
            if (target.keysEqual(mine, partner)) {
               target.combineInto(mine, partner);
            } else {
               run.add(partner, partner->hashValue, target);
            }
         }
         // The partner's subtree must be complete before the next step reads it: lanes are not
         // lock-step (independent thread scheduling).
         __syncwarp(sameHashLanes);
      }
      return rank == 0;
   }
   __device__ __forceinline__ void drainIfFull(MergeRun& run, const MergeTarget& target) {
      if (count < warpSize) return;
      MergeEntry* mine = slot(lane);
      const uint64_t hash = mine->hashValue;
      if (combineSameHashLanes(mine, hash, run, target)) run.add(mine, hash, target);
      __syncwarp();
      // Slide the leftovers down; written index < warpSize <= read index, so they are disjoint.
      if (lane < count - warpSize) slot(lane) = slot(warpSize + lane);
      count -= warpSize;
      __syncwarp();
   }
   __device__ __forceinline__ void drainTail(MergeRun& run, const MergeTarget& target) {
      if (count > 0 && lane < count) {
         MergeEntry* mine = slot(lane);
         run.add(mine, mine->hashValue, target);
      }
      count = 0;
   }
};

} // namespace cudaRT

extern "C" {
// Folds all live kernel-local fragments into the global partitioned table. One block per logical
// partition (grid-strided), so all synchronization is block scope; warps stride over the fragments
// and lanes over a fragment's partition, through tier 0 (WarpCompaction), tier 1 (MergeRun) and
// tier 2 (the table, mergeInsert). Launched with 256 threads (KernelLocal.cpp).
__device__ LINGODB_DEVICE_RT_KEEP LINGODB_DEVICE_RT_NOINLINE void _mlir_ciface_mergeFragmentsToHT(
   cudaRT::PreAggregationHashtable* preAggrHT, uint8_t* arr,
   bool (*eq)(uint8_t*, uint8_t*), void (*combine)(uint8_t*, uint8_t*)) {
   using namespace cudaRT;
   using Frag = PreAggregationHashtableFragment;
#if LINGODB_MERGE_STRIPE_LOCKS
   __shared__ unsigned int stripeLocks[LINGODB_MERGE_LOCK_WORDS];
#else
   unsigned int* stripeLocks = nullptr;
#endif
#if LINGODB_MERGE_LOCK_MODE == 2
   __shared__ MergeEntry* localCache[kLocalCacheSlots];
   __shared__ int cacheOccupancy;
#endif
   // Function-local: at file scope it cost registers (TPC-H q16 merge 128 -> 130, one block less per SM).
   __shared__ CompactSlots compactSlots;
   const KernelLocalFragments frags{arr};
   const uint64_t liveCount = frags.count();
   const uint32_t warp = threadIdx.x / warpSize;
   const uint32_t nWarps = blockDim.x / warpSize;
   const uint32_t lane = threadIdx.x % warpSize;
   const bool useCompaction = warp < kMaxCompactWarps;

#if LINGODB_MERGE_STRIPE_LOCKS
   // Once, not per partition: every acquire is released within the same call.
   for (int i = threadIdx.x; i < LINGODB_MERGE_LOCK_WORDS; i += blockDim.x) stripeLocks[i] = 0u;
   __syncthreads();
#endif

   for (uint32_t logicalPartition = blockIdx.x; logicalPartition < Frag::numOutputPartitions; logicalPartition += gridDim.x) {
#if LINGODB_MERGE_LOCK_MODE == 2
      for (int i = threadIdx.x; i < kLocalCacheSlots; i += blockDim.x) localCache[i] = nullptr;
      if (threadIdx.x == 0) cacheOccupancy = 0;
      __syncthreads();
      const MergeTarget target{preAggrHT, preAggrHT->ht[logicalPartition].ht, preAggrHT->ht[logicalPartition].hashMask, stripeLocks, localCache, &cacheOccupancy, eq, combine};
#else
      const MergeTarget target{preAggrHT, preAggrHT->ht[logicalPartition].ht, preAggrHT->ht[logicalPartition].hashMask, stripeLocks, eq, combine};
#endif
      // The physical buffer this logical partition reads, and the sub-partition it keeps.
      const uint32_t physicalPartition = logicalPartition & Frag::partitionMask;
      const uint32_t subPartition = logicalPartition >> Frag::partitionShift;
      MergeRun run{nullptr, 0};
      WarpCompaction compaction{compactSlots, warp, lane, 0}; // unused unless useCompaction
      for (uint64_t fragIdx = warp; fragIdx < liveCount; fragIdx += nWarps) {
         FlexibleBufferIterator entries(frags.at(fragIdx)->partition(physicalPartition), lane, warpSize);
         MergeEntry* entry = (MergeEntry*) entries.initialize();
         // Lanes run out of entries at different times, so the loop is driven by a warp-collective
         // predicate: every lane stays in it (and in the ballots) until all lanes are done.
         while (__any_sync(LINGODB_FULL_LANE_MASK, entry != nullptr)) {
            bool keep = false;
            if (entry) {
               const uint64_t hash = entry->hashValue;
               keep = ((uint32_t) ((hash >> Frag::partitionShift) & Frag::subMask) == subPartition);
            }
            if (useCompaction) {
               compaction.add(keep, entry);
               compaction.drainIfFull(run, target);
            } else if (keep) {
               run.add(entry, entry->hashValue, target);
            }
            if (entry) entry = (MergeEntry*) entries.step();
         }
      }
      if (useCompaction) compaction.drainTail(run, target);
      run.flush(target);
#if LINGODB_MERGE_LOCK_MODE == 2
      __syncthreads();
      for (int i = threadIdx.x; i < kLocalCacheSlots; i += blockDim.x) {
         if (localCache[i]) {
            insertOrCombine(target, localCache[i], localCache[i]->hashValue);
         }
      }
#endif
      __syncthreads(); // keep the block lockstep across partitions, so a stripe lock index is unambiguous within one
   }
}
} // extern "C"

namespace cudaRT {
// --- Reading the result back ---

__device__ void PreAggregationHashtable::printMetaInfo() {
   printf("---------------------PreAggregationHashtable [%p]-------------------------\n", ht);
   int resCnt{0};
   for (int p = 0; p < PreAggregationHashtableFragment::numOutputPartitions; p++) {
      for (int i = 0; i < ht[p].hashMask + 1; i++) {
         Entry* curr = reinterpret_cast<Entry*>(untag(ht[p].ht[i]));
         if (!curr) { continue; }
         while (curr) {
            curr = curr->next;
            resCnt++;
         }
      }
   }
   printf("Res count: %d, size=%d\n", resCnt, size);
   printf("------------------[END] PreAggregationHashtable [%p]----------------------\n", ht);
}

__global__ void linearizeOnDevice(PreAggregationHashtable* ht, uint8_t* continuousEntryAlloc, int32_t typeSize, int32_t* counter) {
   for (int p = blockIdx.x; p < (int) PreAggregationHashtableFragment::numOutputPartitions; p += gridDim.x) {
      for (int i = threadIdx.x; i < ht->ht[p].hashMask + 1; i += blockDim.x) {
         PreAggregationHashtable::Entry* curr = reinterpret_cast<PreAggregationHashtable::Entry*>(untag(ht->ht[p].ht[i]));
         while (curr) {
            int myIdx = atomicAdd(counter, 1);
            memcpy(&continuousEntryAlloc[static_cast<size_t>(myIdx) * typeSize], curr, typeSize);
            curr = curr->next;
         }
      }
   }
}

// Copies the result rows to the host after the merge. The device-side setup uses the async pool
// API on stream 0: plain cudaMalloc synchronizes the whole device on every call.
extern "C" uint8_t* getCPUIteratorHt(PreAggregationHashtable* ht, int32_t typeSize) {
   const size_t numEntries = ht->size;
   const size_t bytes = numEntries * static_cast<size_t>(typeSize);
   uint8_t* linearEntriesDevice;
   CHECK_CUDA_ERROR(cudaMallocAsync(&linearEntriesDevice, bytes, 0));
   PreAggregationHashtable* htOnDevice;
   CHECK_CUDA_ERROR(cudaMallocAsync(&htOnDevice, sizeof(PreAggregationHashtable), 0));
   CHECK_CUDA_ERROR(cudaMemcpyAsync(htOnDevice, ht, sizeof(PreAggregationHashtable), cudaMemcpyHostToDevice, 0));
   int32_t* d_cnt;
   CHECK_CUDA_ERROR(cudaMallocAsync(&d_cnt, sizeof(int32_t), 0));
   CHECK_CUDA_ERROR(cudaMemsetAsync(d_cnt, 0, sizeof(int32_t), 0));
   auto smCount(0);
   CHECK_CUDA_ERROR(cudaDeviceGetAttribute(reinterpret_cast<int*>(&smCount), cudaDevAttrMultiProcessorCount, 0));
   {
      KernelLaunchTimer _kt("LIB_linearizeOnDevice", 0);
      linearizeOnDevice<<<smCount, 1024, 0, 0>>>(htOnDevice, linearEntriesDevice, typeSize, d_cnt);
   }
   // Pageable host buffers: the CPU result loop only reads them, so pinning would cost page-locking
   // for no DMA benefit. The synchronous D2H is stream-0 ordered, so it also waits for
   // linearizeOnDevice.
   uint8_t* linearEntriesHost = reinterpret_cast<uint8_t*>(malloc(bytes));
   CHECK_CUDA_ERROR(cudaMemcpy(linearEntriesHost, linearEntriesDevice, bytes, cudaMemcpyDeviceToHost));
   CHECK_CUDA_ERROR(cudaFreeAsync(linearEntriesDevice, 0));
   CHECK_CUDA_ERROR(cudaFreeAsync(htOnDevice, 0));
   CHECK_CUDA_ERROR(cudaFreeAsync(d_cnt, 0));
   uint8_t* linearEntriesPtrHost = reinterpret_cast<uint8_t*>(malloc(sizeof(uint8_t*) * numEntries));
   for (size_t i = 0; i < numEntries; i++) {
      reinterpret_cast<uint8_t**>(linearEntriesPtrHost)[i] = &linearEntriesHost[i * typeSize];
   }
   return reinterpret_cast<uint8_t*>(new OneBufferIterator({static_cast<int32_t>(ht->size * sizeof(uint8_t*)), linearEntriesPtrHost}));
}

} // namespace cudaRT
