#include "lingodb/runtime/GPU/METAL/PreAggregationHashTable.h"
#include "lingodb/runtime/GPU/METAL/DeviceAccess.h"
#include "lingodb/runtime/GPU/METAL/DeviceHeap.h"
#include "lingodb/runtime/GPU/METAL/locking.h"
#include <metal_simdgroup>
#include <metal_integer>

using namespace metal;

namespace metalRT {

// Lock-free append into a partition buffer. Not for simdgroup-divergent callers:
// insertConcurrent's rare growth lock would be contended between lanes of one simdgroup, which
// have no independent forward progress. The divergent-context entry point uses insertWarp instead.
device PreAggregationHashtableFragment::Entry* PreAggregationHashtableFragment::insertSingle(const uint64_t hash) device {
    const int32_t partitionID{static_cast<int32_t>(static_cast<uint32_t>(hash) & partitionMask)};
    device FlexibleBuffer* part = &partitions[partitionID];
    device Entry* entry = reinterpret_cast<device Entry*>(part->insertConcurrent(1));
    entry->hashValue = hash;
    entry->next = nullptr;
    return entry;
}

// Metal's version of CUDA's __match_any-coalesced insertWarp. Each round, the lanes whose partition
// equals the first active lane's form a group; its leader reserves slots for the whole group with one
// insertConcurrent, and each lane takes its slot by its prefix-sum position. One reservation per
// distinct partition per simdgroup, not per row.
device PreAggregationHashtableFragment::Entry* PreAggregationHashtableFragment::insertWarp(const uint64_t hash) device {
    const uint32_t partitionID = static_cast<uint32_t>(hash) & partitionMask;
    device Entry* myEntry = nullptr;
    bool done = false;
    while (!done) {
        uint32_t roundPartition = simd_broadcast_first(partitionID);
        bool matches = (partitionID == roundPartition);
        uint32_t matchFlag = matches ? 1u : 0u;
        uint32_t numWriters = simd_sum(matchFlag); // count of this round's group, over currently-active lanes
        uint32_t laneOffset = simd_prefix_exclusive_sum(matchFlag); // this lane's position within that group
        if (matches) {
            device FlexibleBuffer* part = &partitions[roundPartition];
            device Entry* base = nullptr;
            if (simd_is_first()) { // the round's leader: sole reservation call for this whole group
                base = reinterpret_cast<device Entry*>(part->insertConcurrent(static_cast<int32_t>(numWriters)));
            }
            // Only "matches" lanes are active in this scope, and the leader (lowest active lane
            // overall this round) is always among them.
            device Entry* groupBase = simdBroadcastFirst(base);
            myEntry = reinterpret_cast<device Entry*>(reinterpret_cast<device uint8_t*>(groupBase) + laneOffset * typeSize);
            myEntry->hashValue = hash; // per-lane hash, NOT roundPartition -- lanes in one group share a partition, not a key
            myEntry->next = nullptr;
            done = true;
        }
    }
    return myEntry;
}

void PreAggregationHashtableFragment::resetCache(EntryLocks locks, int32_t threadIdx, int32_t threadgroupSize) device {
    const int32_t nSlots = static_cast<int32_t>(cacheMask) + 1;
    if (cacheOffsets) {
        for (int32_t i = threadIdx; i < nSlots; i += threadgroupSize) {
            atomic_store_explicit(&cacheOffsets[i], 0u, memory_order_relaxed);
        }
    }
    for (int32_t i = threadIdx; i < (nSlots + 31) / 32; i += threadgroupSize) {
        atomic_store_explicit(&locks.cache[i], 0u, memory_order_relaxed);
    }
    for (int32_t i = threadIdx; i < kMaxScratchSimdgroups * kScratchK; i += threadgroupSize) {
        atomic_store_explicit(&locks.scratch[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
}

// Moves every claimed scratch slot into the partition buffers, so the merge treats it like any
// other entry. insertWarp, not insertSingle: lanes of one simdgroup can hit the same partition.
void PreAggregationHashtableFragment::scatterScratch(int32_t threadIdx, int32_t threadgroupSize) device {
    if (!scratch) return;
    const int32_t numSlots = kMaxScratchSimdgroups * kScratchK;
    for (int32_t i = threadIdx; i < numSlots; i += threadgroupSize) {
        device Entry* src = scratchSlot(i);
        if (src->next == nullptr) continue; // empty slot (insertWarp below is active-lane-safe)
        device Entry* dst = insertWarp(src->hashValue);
        const size_t contentBytes = (size_t) typeSize - sizeof(Entry);
        copyBytesWide(dst->content(), src->content(), contentBytes);
    }
}

// Folds `other`'s partition buffers into this fragment's. Unlike cudaRT::append, without the
// partition lock -- taking it deadlocks (TPC-H q1). The callers run this on several lanes of one
// simdgroup, which cannot spin on each other. No two of them share a destination: the tree-merge
// gives each lane its own, and the one shared-destination phase is serialized by the caller's
// device-scope lock. Should that change, the fix is a try-lock with a simdgroup-collective retry
// (see insertOrCombine), not a blocking lock.
void PreAggregationHashtableFragment::append(device PreAggregationHashtableFragment* other) device {
    for (uint32_t i = 0; i < numPartitions; i++) {
        device FlexibleBuffer* src = other->partition(i);
        if (coherentPtr(src)->getLen()) {
            partitions[i].merge(src);
        }
    }
}

// The kernel-local slot array: [ liveCount(8) | slot0 | slot1 | ... ], slot = [ marker(8) | fragment ].
// Must match the lowering's kKernelLocalHeaderBytes / kKernelLocalMarkerBytes.
struct KernelLocalFragments {
    device uint8_t* arr;
    uint64_t count() const { return *reinterpret_cast<device uint64_t*>(arr); }
    device PreAggregationHashtableFragment* at(uint64_t f) const {
        constexpr uint64_t kHeader = 8, kMarker = 8;
        return reinterpret_cast<device PreAggregationHashtableFragment*>(arr + kHeader + f * (kMarker + sizeof(PreAggregationHashtableFragment)) + kMarker);
    }
};

// Device replica of DefinitionHelper.h::getHtSizeMask (host-only): round the entry count up
// to a power of two with the same 1.25 load-factor slack (integer math: MSL has no double).
static uint64_t htSizeFor(uint64_t numElements) {
    uint64_t v = numElements + (numElements >> 2);
    v--; v |= v >> 1; v |= v >> 2; v |= v >> 4; v |= v >> 8; v |= v >> 16; v |= v >> 32; v++;
    return v < 1 ? 1 : v;
}

// Merge-step pre-pass (port of CUDA scatterFragmentScratchKernel): scatter every live
// fragment's simdgroup-private scratch into its own partition buffers, so the unchanged
// prepHtFromFrag + merge pipeline sizes/dedups/combines them with the ordinary partition
// entries. One threadgroup per fragment (grid-strided); scatterScratch no-ops when the
// fragment has no scratch. Dispatched before prepHtFromFrag by
// DeviceMemoryFuncs::initHtFromFragMetadata, only under scratch-agg.
kernel void scatterFragmentScratch(
    device void* arrArg [[buffer(0)]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 threadgroupIdx [[threadgroup_position_in_grid]],
    uint3 threadgroupSize [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]) {
    const KernelLocalFragments frags{reinterpret_cast<device uint8_t*>(arrArg)};
    const uint64_t liveCount = frags.count();
    for (uint64_t fragIdx = threadgroupIdx.x; fragIdx < liveCount; fragIdx += gridDim.x) {
        frags.at(fragIdx)->scatterScratch(static_cast<int32_t>(threadIdx.x), static_cast<int32_t>(threadgroupSize.x));
    }
}

// Build the merge target entirely on-device (port of CUDA prepHtFromFrag): one threadgroup
// owns LOGICAL partition p == threadgroup id; threads reduce the PHYSICAL partition's entry
// count over all live fragments, thread 0 sizes + allocates its bucket array from the device heap,
// all threads zero it. Dispatched with grid == numOutputPartitions by
// DeviceMemoryFuncs::initHtFromFragMetadata.
kernel void prepHtFromFrag(
    device void* arrArg [[buffer(0)]],
    device void* htOutArg [[buffer(1)]],
    device void* heapArg [[buffer(2)]],
    uint3 threadIdx [[thread_position_in_threadgroup]],
    uint3 threadgroupIdx [[threadgroup_position_in_grid]],
    uint3 threadgroupSize [[threads_per_threadgroup]]) {
    using Frag = PreAggregationHashtableFragment;
    using Entry = PreAggregationHashtable::Entry;
    // void* args: MSL rejects pointer-containing structs as typed kernel buffer arguments.
    const KernelLocalFragments frags{reinterpret_cast<device uint8_t*>(arrArg)};
    device PreAggregationHashtable* htOut = reinterpret_cast<device PreAggregationHashtable*>(htOutArg);
    device DeviceHeap* heap = reinterpret_cast<device DeviceHeap*>(heapArg);
    const uint64_t liveCount = frags.count();
    const uint32_t logicalPartition = threadgroupIdx.x;
    if (logicalPartition >= Frag::numOutputPartitions) return;
    const uint32_t physicalPartition = logicalPartition & static_cast<uint32_t>(Frag::partitionMask);

    // Block 0 also initializes the scalar/buffer fields the merge kernel touches. Distinct
    // fields from ht[logicalPartition], so no ordering hazard with the other blocks. (The struct arrives
    // zeroed from getZeroedPtrForArray, so preMergeEntries starts at 0 for the atomics.)
    if (logicalPartition == 0 && threadIdx.x == 0) {
        htOut->buffer.construct(heap, sizeof(device Entry*));
        htOut->size = 0;
        htOut->numMerges = 0;
    }

    // Sum the PHYSICAL partition's entry count across all live fragments (threads stride over
    // fragments), then divide by numSubPartitions: this threadgroup only inserts its own
    // sub-partition's slice. Counting the slice exactly would need a full scan; the even-split
    // estimate is a sizing hint only (the HT chains on collision, so a wrong size costs probes,
    // never correctness).
    uint32_t partial = 0;
    for (uint64_t fragIdx = threadIdx.x; fragIdx < liveCount; fragIdx += threadgroupSize.x) {
        partial += static_cast<uint32_t>(frags.at(fragIdx)->partition(physicalPartition)->getLen());
    }
    threadgroup atomic_uint total;
    if (threadIdx.x == 0) atomic_store_explicit(&total, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_fetch_add_explicit(&total, partial, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (threadIdx.x == 0) {
        const uint64_t numEntries = atomic_load_explicit(&total, memory_order_relaxed);
        const uint64_t sliceEstimate = (numEntries + Frag::numSubPartitions - 1) / Frag::numSubPartitions;
        const uint64_t numSlots = htSizeFor(sliceEstimate);
        htOut->ht[logicalPartition].ht = reinterpret_cast<device Entry* device*>(heapAlloc(heap, numSlots * sizeof(device Entry*)));
        htOut->ht[logicalPartition].hashMask = numSlots - 1;
        // Grand total entry count across partitions; presizeHtBuffer (ordered after this
        // kernel) uses it to presize the flat buffer for lock-free appends. Add the SLICE, not
        // the physical total: this runs once per LOGICAL partition, so adding `total` would
        // over-count the grand total by numSubPartitions.
        atomic_fetch_add_explicit(reinterpret_cast<device atomic_int*>(&htOut->preMergeEntries), static_cast<int>(sliceEstimate), memory_order_relaxed);
    }
    // Publish the bucket array pointer through device memory; all threads re-read after the
    // barrier and zero it cooperatively.
    threadgroup_barrier(mem_flags::mem_device);
    device Entry* device* buckets = htOut->ht[logicalPartition].ht;
    const uint64_t numSlots = htOut->ht[logicalPartition].hashMask + 1;
    for (uint64_t i = threadIdx.x; i < numSlots; i += threadgroupSize.x) {
        buckets[i] = nullptr;
    }
}

// Presize the global HT's flat buffer to hold all (upper-bounded) unique groups, so the merge
// kernel appends them lock-free. Dispatched 1x1 after prepHtFromFrag.
kernel void presizeHtBuffer(device void* htOutArg [[buffer(0)]]) {
    device PreAggregationHashtable* htOut = reinterpret_cast<device PreAggregationHashtable*>(htOutArg);
    htOut->buffer.presizeSingleChunk(htOut->preMergeEntries);
}

// --- The merge: _mlir_ciface_mergeFragmentsToHT and its helpers ---

typedef bool (*PreAggrEqFn)(device int8_t*, device int8_t*);
typedef void (*PreAggrCombineFn)(device int8_t*, device int8_t*);

// Thread-local staging for the merge's appends to the flat result buffer. Its counters are
// same-address atomics shared by every merge threadgroup; per-entry updates serialized
// high-cardinality merges, so each thread reserves kBatch entries at once.
struct FlatAppendBatch {
    static constant constexpr int32_t kBatch = 16;
    device PreAggregationHashtable::Entry* items[kBatch];
    int32_t count{0};
    int32_t insertedTotal{0}; // running per-thread insert count; folded into totalLen/size ONCE at kernel end
    // Resolved once: the presized chunk never moves, and re-reading its descriptor would hit the
    // cache line the reservation atomic keeps invalidating.
    device atomic_uint* chunkCount{nullptr};
    device PreAggregationHashtable::Entry* device* slots{nullptr};
};
static void flushBatch(thread FlatAppendBatch& batch) {
    if (!batch.count) return;
    // The buffer is presized to an upper bound of the unique groups, so one atomic reserves the slice.
    const uint32_t first = atomic_fetch_add_explicit(batch.chunkCount, static_cast<uint32_t>(batch.count), memory_order_relaxed);
    for (int32_t i = 0; i < batch.count; i++) {
        batch.slots[first + i] = batch.items[i];
    }
    batch.insertedTotal += batch.count;
    batch.count = 0;
}

using MergeEntry = PreAggregationHashtable::Entry;

// One logical partition's merge target, as the insert paths below see it.
struct MergeTarget {
    threadgroup atomic_uint* stripeLocks;
    int32_t numStripeLocks;
    device MergeEntry* device* ht;
    uint64_t htMask;
    PreAggrEqFn eq;
    PreAggrCombineFn combine;
    thread FlatAppendBatch& batch;

    uint64_t bucket(uint64_t hash) const { return (hash >> PreAggregationHashtableFragment::outputShift) & htMask; }
    bool keysEqual(device MergeEntry* a, device MergeEntry* b) const {
        return eq(reinterpret_cast<device int8_t*>(a->content()), reinterpret_cast<device int8_t*>(b->content()));
    }
    void combineInto(device MergeEntry* dst, device MergeEntry* src) const {
        combine(reinterpret_cast<device int8_t*>(dst->content()), reinterpret_cast<device int8_t*>(src->content()));
    }
    void recordNewGroup(device MergeEntry* entry) const {
        batch.items[batch.count++] = entry;
        if (batch.count == FlatAppendBatch::kBatch) flushBatch(batch);
    }
};

// Under the bucket's lock: combines the candidate into the chain entry with its key, or prepends it
// as a new group. Returns the chain's head.
static device MergeEntry* combineOrPrepend(thread const MergeTarget& target, device MergeEntry* head, device MergeEntry* candidate, uint64_t candidateHash) {
    for (device MergeEntry* node = head; node; node = node->next) {
        if (node->hashValue == candidateHash && target.keysEqual(node, candidate)) {
            target.combineInto(node, candidate);
            return head;
        }
    }
    candidate->next = head;
    target.recordNewGroup(candidate);
    return candidate;
}

// Merge mode 0: the bucket head is its own lock. Without 64-bit atomics, the lock is the head's low
// word exchanged with 1 (entries are 8-byte aligned, so a real low word is never 1); only the holder
// writes the high word. One threadgroup per logical partition, so threadgroup-scope fences suffice.
// Single attempt: returns false when the bucket is held, and the caller retries collectively.
static bool tryInsertOrCombineHeadLock(thread const MergeTarget& target, device MergeEntry* candidate, uint64_t candidateHash) {
    const uint64_t pos = target.bucket(candidateHash);
    device atomic_uint* lowWord = reinterpret_cast<device atomic_uint*>(&target.ht[pos]);
    device uint32_t* highWord = reinterpret_cast<device uint32_t*>(&target.ht[pos]) + 1;
    const uint32_t headLow = atomic_exchange_explicit(lowWord, 1u, memory_order_relaxed);
    if (headLow == 1u) return false;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_threadgroup); // acquire
    const uint32_t headHigh = *highWord; // stable: only the lock holder writes it
    device MergeEntry* head = reinterpret_cast<device MergeEntry*>(static_cast<uintptr_t>((static_cast<uint64_t>(headHigh) << 32) | headLow));
    head = combineOrPrepend(target, head, candidate, candidateHash);
    // Publish the high word before releasing the low word: an acquirer that sees the unlocked low
    // word must see the matching high word, or it splices a bogus head and drops the chain.
    const uint64_t headBits = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(head));
    *highWord = static_cast<uint32_t>(headBits >> 32);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_threadgroup); // release
    atomic_store_explicit(lowWord, static_cast<uint32_t>(headBits & 0xFFFFFFFFu), memory_order_relaxed);
    return true;
}

// Merge mode 1 (default, as on cudaRT): one threadgroup lock word guards a stripe of buckets
// (pos & (numStripeLocks-1)). A threadgroup lock suffices because each logical partition belongs
// to one threadgroup, and ht[pos] becomes a plain pointer: two threadgroup atomics and one plain
// store per insert instead of two device atomics and the split-word publish of mode 0. Single
// attempt, like mode 0.
static bool tryInsertOrCombineStriped(thread const MergeTarget& target, device MergeEntry* candidate, uint64_t candidateHash) {
    const uint64_t pos = target.bucket(candidateHash);
    threadgroup atomic_uint* lock = &target.stripeLocks[static_cast<uint32_t>(pos) & static_cast<uint32_t>(target.numStripeLocks - 1)];
    if (atomic_exchange_explicit(lock, 1u, memory_order_relaxed) != 0u) return false;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_threadgroup); // acquire
    device MergeEntry* head = target.ht[pos];
    device MergeEntry* newHead = combineOrPrepend(target, head, candidate, candidateHash);
    if (newHead != head) target.ht[pos] = newHead;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_threadgroup); // release
    atomic_store_explicit(lock, 0u, memory_order_relaxed);
    return true;
}

// Compile-time A/B switch, like cudaRT's LINGODB_MERGE_LOCK_MODE. Mode 0 stores a sentinel into the
// bucket head, so all insert paths of one build must use the same mode.
#ifndef LINGODB_METAL_MERGE_STRIPE_LOCKS
#define LINGODB_METAL_MERGE_STRIPE_LOCKS 1
#endif
static bool tryInsertOrCombine(thread const MergeTarget& target, device MergeEntry* candidate, uint64_t candidateHash) {
#if LINGODB_METAL_MERGE_STRIPE_LOCKS
    return tryInsertOrCombineStriped(target, candidate, candidateHash);
#else
    return tryInsertOrCombineHeadLock(target, candidate, candidateHash);
#endif
}

// Retries until this lane's entry is in, as a simdgroup-collective loop: a per-lane blocking spin
// deadlocks (no independent forward progress within a simdgroup).
static void insertOrCombine(thread const MergeTarget& target, device MergeEntry* candidate, uint64_t candidateHash) {
    bool pending = true;
    while (simd_any(pending)) {
        if (pending && tryInsertOrCombine(target, candidate, candidateHash)) {
            pending = false;
        }
    }
}

// Tier 1: a thread's consecutive entries with the same key combine in a register, without memory
// traffic or locks; only a key change sends the running entry on to the table.
struct MergeRun {
    device MergeEntry* entry;
    uint64_t hash;

    void add(device MergeEntry* candidate, uint64_t candidateHash, thread const MergeTarget& target) {
        if (entry && hash == candidateHash && target.keysEqual(entry, candidate)) {
            target.combineInto(entry, candidate);
            return;
        }
        if (entry) insertOrCombine(target, entry, hash);
        entry = candidate;
        hash = candidateHash;
    }
    void flush(thread const MergeTarget& target) {
        if (entry) insertOrCombine(target, entry, hash);
        entry = nullptr;
    }
};

// Tier 0: the entries that pass the sub-partition filter are ballot-compacted per simdgroup and
// handed to tier 1 a full simdgroup at a time, so the table probes issue 32 loads at once. All
// lanes of the simdgroup call every method together, so `count` stays simdgroup-uniform.
// 2 * kMergeSimdWidth slots: at most kMergeSimdWidth - 1 are left after a drain, and one add
// brings at most kMergeSimdWidth more.
struct SimdCompaction {
    device MergeEntry* threadgroup* slots;
    int32_t lane;
    int32_t count;

    void add(bool keep, device MergeEntry* entry) {
        const uint32_t keepMask = static_cast<uint32_t>(static_cast<simd_vote::vote_t>(simd_ballot(keep)));
        const int32_t rank = static_cast<int32_t>(popcount(keepMask & ((1u << lane) - 1u)));
        if (keep) slots[count + rank] = entry;
        count += static_cast<int32_t>(popcount(keepMask));
        simdgroup_barrier(mem_flags::mem_threadgroup); // publish the slots before any lane drains them
    }
    __attribute__((always_inline)) void drainIfFull(thread MergeRun& run, thread const MergeTarget& target) {
        if (count < kMergeSimdWidth) return;
        device MergeEntry* buffered = slots[lane];
        run.add(buffered, buffered->hashValue, target);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // Slide the leftovers down; written index < kMergeSimdWidth <= read index, so they are disjoint.
        if (lane < count - kMergeSimdWidth) slots[lane] = slots[kMergeSimdWidth + lane];
        count -= kMergeSimdWidth;
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    void drainTail(thread MergeRun& run, thread const MergeTarget& target) {
        if (lane < count) {
            device MergeEntry* buffered = slots[lane];
            run.add(buffered, buffered->hashValue, target);
        }
        count = 0;
    }
};

} // namespace metalRT

// _mlir_ciface_* functions must live at GLOBAL scope: the generated MSL declares them as
// global externs, so a namespaced definition mangles differently and fails the metallib link
// (same reason RTDeviceFuncsIface.metal has no namespace).
//
// Folds all live kernel-local fragments into the global partitioned table (port of CUDA's
// mergeFragmentsToHT in its stripe-lock configuration). Launched with one threadgroup per logical
// partition; each thread walks a strided subset of every fragment's physical partition, through
// tier 0 (SimdCompaction), tier 1 (MergeRun) and tier 2 (the table, insertOrCombine).
void _mlir_ciface_mergeFragmentsToHT(
    device void* preAggrHTArg, device void* arrArg,
    metalRT::PreAggrEqFn eq, metalRT::PreAggrCombineFn combine,
    int32_t threadIdx /*thread_position_in_threadgroup*/,
    int32_t threadgroupIdx /*threadgroup_position_in_grid*/,
    int32_t threadgroupSize /*threads_per_threadgroup*/,
    int32_t gridDim /*threadgroups_per_grid*/,
    device void* threadgroup* wbufArg /*__mtl_mergeWbuf, injected by MetalCEmitter*/,
    threadgroup atomic_uint* stripeLocks /*__mtl_mergeStripeLocks, injected by MetalCEmitter*/) {
    using Frag = metalRT::PreAggregationHashtableFragment;
    using Entry = metalRT::MergeEntry;
    constexpr int32_t kStripeLocks = metalRT::kMergeStripeLocks;
    const int32_t simdLane = threadIdx & (metalRT::kMergeSimdWidth - 1);
    const int32_t simdgroupId = threadIdx / metalRT::kMergeSimdWidth;
    const bool useCompaction = simdgroupId < metalRT::kMergeCompactSimdgroups;
    device Entry* threadgroup* compactSlots = reinterpret_cast<device Entry* threadgroup*>(wbufArg) + simdgroupId * 2 * metalRT::kMergeSimdWidth;
    device metalRT::PreAggregationHashtable* preAggrHT = reinterpret_cast<device metalRT::PreAggregationHashtable*>(preAggrHTArg);
    const metalRT::KernelLocalFragments frags{reinterpret_cast<device uint8_t*>(arrArg)};
    const uint64_t liveCount = frags.count();
    metalRT::FlatAppendBatch batch;
    {
        const metalRT::FlexibleBuffer::PresizedChunk chunk = preAggrHT->buffer.presizedChunk();
        batch.chunkCount = chunk.count;
        batch.slots = reinterpret_cast<device Entry* device*>(chunk.data);
    }
    // Zero the stripe locks once, not per partition: every acquire is released inside the same
    // call, so the array is all-zero again by the time a partition finishes. Threadgroup memory
    // is not zero-initialized at launch, and a stale set bit would be a lock nobody can ever
    // acquire -- the simdgroup-collective retry loop would spin on it forever.
    for (int32_t i = threadIdx; i < kStripeLocks; i += threadgroupSize) {
        atomic_store_explicit(&stripeLocks[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint32_t logicalPartition = threadgroupIdx; logicalPartition < Frag::numOutputPartitions; logicalPartition += gridDim) {
        const metalRT::MergeTarget target{stripeLocks, kStripeLocks, preAggrHT->ht[logicalPartition].ht, preAggrHT->ht[logicalPartition].hashMask, eq, combine, batch};
        // The physical buffer this logical partition reads, and the sub-partition it keeps.
        const uint32_t physicalPartition = logicalPartition & static_cast<uint32_t>(Frag::partitionMask);
        const uint32_t subPartition = logicalPartition >> Frag::partitionShift;
        metalRT::MergeRun run{nullptr, 0};
        metalRT::SimdCompaction compaction{compactSlots, simdLane, 0};
        for (uint64_t fragIdx = 0; fragIdx < liveCount; fragIdx++) {
            metalRT::FlexibleBufferIterator entries(frags.at(fragIdx)->partition(physicalPartition), threadIdx, threadgroupSize);
            device Entry* entry = (device Entry*) entries.initialize();
            // Lanes run out of entries at different times, so the loop is driven by a
            // simdgroup-collective predicate: every lane stays in it (and therefore in the
            // ballots) until ALL lanes of the simdgroup are done. A per-lane `while (entry)`
            // would let finished lanes leave and silently shrink the ballot's active set.
            while (simd_any(entry != nullptr)) {
                uint64_t hash = 0;
                bool keep = false;
                if (entry) {
                    hash = entry->hashValue;
                    keep = (static_cast<uint32_t>((hash >> Frag::partitionShift) & Frag::subMask) == subPartition);
                }
                if (useCompaction) {
                    compaction.add(keep, entry);
                    compaction.drainIfFull(run, target);
                } else if (keep) {
                    run.add(entry, hash, target);
                }
                if (entry) entry = (device Entry*) entries.step();
            }
        }
        if (useCompaction) compaction.drainTail(run, target);
        run.flush(target);
        threadgroup_barrier(mem_flags::mem_threadgroup); // keep the threadgroup lockstep across partitions, so a stripe lock index is unambiguous within one
    }
    metalRT::flushBatch(batch);
    if (batch.insertedTotal) {
        // totalLen (== the chunk count for this single-chunk buffer) and preAggrHT->size, one atomic
        // each per thread instead of per entry.
        preAggrHT->buffer.addLen(batch.insertedTotal);
        atomic_fetch_add_explicit(reinterpret_cast<device atomic_int*>(&preAggrHT->size), batch.insertedTotal, memory_order_relaxed);
    }
}
