#include <metal_atomic>
#include <metal_integer>
#include <metal_simdgroup>
#include <metal_logging>

#include "lingodb/runtime/GPU/METAL/PreAggregationHashTable.h"
#include "lingodb/runtime/GPU/METAL/DeviceAccess.h"
#include "lingodb/runtime/GPU/METAL/GrowingBuffer.h"
#include "lingodb/runtime/GPU/METAL/locking.h"

// The device functions generated code calls by name (cudaRT: RTDeviceFuncsIface.cu). MSL functions
// cannot read the kernel's thread position or declare threadgroup memory, so MetalCEmitter appends
// what each needs after the declared parameters (injectedKernelArgs).

using namespace metal;
using Fragment = metalRT::PreAggregationHashtableFragment;

static device Fragment* asFragment(device int8_t* p) { return reinterpret_cast<device Fragment*>(p); }
static device metalRT::GrowingBuffer* asGrowingBuffer(device int8_t* p) { return reinterpret_cast<device metalRT::GrowingBuffer*>(p); }

constant int32_t kSimdWidth = 32;

// --- Locks ---

void _mlir_ciface_acquireLock(device atomic_int* lock) { metalRT::acquire_lock(lock); }
void _mlir_ciface_relLock(device atomic_int* lock) { metalRT::release_lock(lock); }

// The GroupJoin's per-entry lock (subop.lock): an i32 in the entry, zeroed when the build inserts it.
// Device scope: rows of every threadgroup aggregate into the one shared hashtable. The fences order
// the lock against the combine but do not make plain device accesses coherent across threadgroups,
// so MetalCEmitter emits the combine through coherent(device) (q13 with GroupJoins lost ~4% of its
// count increments without).
void _mlir_ciface_initEntryLock(device int8_t* lockPtr) {
    atomic_store_explicit(reinterpret_cast<device atomic_int*>(lockPtr), 0, memory_order_relaxed);
}
// Non-blocking, like cudaRT's: the lowering retries in a simdgroup-uniform loop, because a lane
// spinning on a lock its own simdgroup holds deadlocks.
int32_t _mlir_ciface_tryAcquireEntryLock(device int8_t* lockPtr) {
    int expected = 0;
    if (!metalRT::compareExchangeStrong(reinterpret_cast<device atomic_int*>(lockPtr), expected, 1)) return 0;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    return 1;
}
void _mlir_ciface_releaseEntryLock(device int8_t* lockPtr) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    atomic_store_explicit(reinterpret_cast<device atomic_int*>(lockPtr), 0, memory_order_relaxed);
}

// --- Simdgroup primitives ---
// cudaRT's warp intrinsics. MSL's simd_* reduce over the active lanes, which is what the callers'
// full masks and __activemask() mean there. Lane masks are 32 bits (kGpuLaneMaskBits).

static uint32_t leaderLane(int32_t mask) { return ctz(static_cast<uint32_t>(mask)); }

// __match_any_sync(__activemask(), key): the active lanes whose key equals this lane's. One round per
// distinct key; a lane leaves only after its own group's ballot, so every ballot sees its whole group.
static int32_t matchAny(uint64_t key) {
    uint32_t mask = 0;
    bool done = false;
    while (!done) {
        const bool inGroup = key == metalRT::simdBroadcastFirst(key);
        const uint32_t groupBits = static_cast<uint32_t>(static_cast<simd_vote::vote_t>(simd_ballot(inGroup)));
        if (inGroup) {
            mask = groupBits;
            done = true;
        }
    }
    return static_cast<int32_t>(mask);
}

void _mlir_ciface_syncWarp() { simdgroup_barrier(mem_flags::mem_device); }
bool _mlir_ciface_anySyncAll(bool predicate) { return simd_any(predicate); }
int32_t _mlir_ciface_warpMaterializedCount(bool predicate) {
    return static_cast<int32_t>(popcount(static_cast<uint64_t>(static_cast<simd_vote::vote_t>(simd_ballot(predicate)))));
}
int32_t _mlir_ciface_warpAnyPending(int32_t pending) { return simd_any(pending != 0) ? 1 : 0; }
// 1 iff this lane is the lowest still-pending lane of its group `mask`: one lane per group per turn.
int32_t _mlir_ciface_warpGroupActive(int32_t mask, int32_t pending, int32_t simdLaneIdx) {
    const uint32_t group = static_cast<uint32_t>(mask) & static_cast<uint32_t>(static_cast<simd_vote::vote_t>(simd_ballot(pending != 0)));
    return group != 0u && static_cast<uint32_t>(simdLaneIdx) == ctz(group) ? 1 : 0;
}
// The lowering computes a group's mask once and passes the same value to the leader test and the
// broadcast, as on cudaRT: the active set may differ between the two calls.
int32_t _mlir_ciface_warpAggGroupMask(int64_t hash) { return matchAny(static_cast<uint64_t>(hash)); }
int32_t _mlir_ciface_warpAggGroupMaskPtr(device int8_t* ptr) { return matchAny(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr))); }
int32_t _mlir_ciface_warpIsLeaderMask(int32_t mask, int32_t simdLaneIdx) {
    return static_cast<uint32_t>(simdLaneIdx) == leaderLane(mask) ? 1 : 0;
}
int32_t _mlir_ciface_warpBroadcastMask(int32_t mask, int32_t val) {
    return simd_shuffle(val, static_cast<ushort>(leaderLane(mask)));
}
device int8_t* _mlir_ciface_warpBroadcastPtrMask(int32_t mask, device int8_t* val) {
    return metalRT::simdShuffle(val, static_cast<ushort>(leaderLane(mask)));
}

// --- Merging kernel-local states into the global state ---
// Thread states sit one slot apart per lane, simdgroup states one slot apart per simdgroup.

typedef void (*MergeFn)(device int8_t*, device int8_t*);

static int largestPow2AtMost(const int value) {
    if (value <= 0) return 0;
    return 1 << (31 - clz(value));
}

// Folds the simdgroups' states, `multiplier` slots apart, into simdgroup 0's: the simdgroups above
// the largest power of two first, then a tree. One lane per simdgroup merges.
static void mergeWarpLocal(device int8_t* myWarpLocalState, MergeFn mergeFn, int multiplier, int32_t typeSize, int threadgroupSize, int simdgroupSize, int threadIdx) {
    const int numSimdgroups = threadgroupSize / simdgroupSize;
    const int simdlaneIdx = threadIdx % simdgroupSize;
    const int simdgroupIdx = threadIdx / simdgroupSize;
    const int pow2 = largestPow2AtMost(numSimdgroups);
    threadgroup_barrier(mem_flags::mem_device);
    for (int offset = numSimdgroups - 1; offset >= pow2; offset--) {
        if (simdlaneIdx == 0 && simdgroupIdx == 0) {
            mergeFn(myWarpLocalState, &myWarpLocalState[(ptrdiff_t) offset * multiplier * typeSize]);
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (int offset = pow2 / 2; offset > 0; offset /= 2) {
        if (simdlaneIdx == 0 && simdgroupIdx < offset) {
            mergeFn(myWarpLocalState, &myWarpLocalState[(ptrdiff_t) offset * multiplier * typeSize]);
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

void _mlir_ciface_mergeThreadToWarp(device int8_t* myThreadLocalState, MergeFn mergeFn, int32_t typeSize, int simdgroupSize, int threadIdx) {
    const int simdlaneIdx = threadIdx % simdgroupSize;
    simdgroup_barrier(mem_flags::mem_device);
    for (int offset = simdgroupSize / 2; offset > 0; offset /= 2) {
        if (simdlaneIdx < offset) {
            mergeFn(myThreadLocalState, myThreadLocalState + (ptrdiff_t) offset * typeSize);
        }
        simdgroup_barrier(mem_flags::mem_device);
    }
}
void _mlir_ciface_mergeWarpFromThreadLevelToThreadBlock(device int8_t* myWarpLocalState, MergeFn mergeFn, int32_t typeSize, int threadgroupSize, int simdgroupSize, int threadIdx) {
    mergeWarpLocal(myWarpLocalState, mergeFn, simdgroupSize, typeSize, threadgroupSize, simdgroupSize, threadIdx);
}
void _mlir_ciface_mergeWarpToThreadBlock(device int8_t* myWarpLocalState, MergeFn mergeFn, int32_t typeSize, int threadgroupSize, int simdgroupSize, int threadIdx) {
    mergeWarpLocal(myWarpLocalState, mergeFn, 1, typeSize, threadgroupSize, simdgroupSize, threadIdx);
}
void _mlir_ciface_mergeThreadBlockToGlobal(device int8_t* globalState, device int8_t* myThreadBlockLocalState, device int8_t* lock, MergeFn mergeFn, int threadIdx) {
    threadgroup_barrier(mem_flags::mem_device);
    if (threadIdx == 0) {
        metalRT::acquire_lock(reinterpret_cast<device atomic_int*>(lock));
        mergeFn(globalState, myThreadBlockLocalState);
        metalRT::release_lock(reinterpret_cast<device atomic_int*>(lock));
    }
}
void _mlir_ciface_mergeThreadToGlobal(device int8_t* globalState, device int8_t* myLocalState, device int8_t* lock, MergeFn mergeFn, int32_t typeSize, int threadgroupSize, int simdgroupSize, int threadIdx) {
    _mlir_ciface_mergeThreadToWarp(myLocalState, mergeFn, typeSize, simdgroupSize, threadIdx);
    _mlir_ciface_mergeWarpFromThreadLevelToThreadBlock(myLocalState, mergeFn, typeSize, threadgroupSize, simdgroupSize, threadIdx);
    _mlir_ciface_mergeThreadBlockToGlobal(globalState, myLocalState, lock, mergeFn, threadIdx);
}
void _mlir_ciface_mergeWarpToGlobal(device int8_t* globalState, device int8_t* myLocalState, device int8_t* lock, MergeFn mergeFn, int32_t typeSize, int threadgroupSize, int simdgroupSize, int threadIdx) {
    _mlir_ciface_mergeWarpToThreadBlock(myLocalState, mergeFn, typeSize, threadgroupSize, simdgroupSize, threadIdx);
    _mlir_ciface_mergeThreadBlockToGlobal(globalState, myLocalState, lock, mergeFn, threadIdx);
}

// Lock-free merge of buffer states (the merge kernel calls these for BufferType instead of the tree
// and the global lock). reserveGlobalBufferOnce: one threadgroup allocates the global chunk-descriptor
// array, guarded by the FlexibleBuffer's lock word (0 fresh, 1 allocating, 2 ready); the others wait
// for a winner that is already running. bufferAppendLockFree: one lane per source simdgroup appends
// its chunk descriptors.
void _mlir_ciface_reserveGlobalBufferOnce(device int8_t* globalArg, int32_t reserveCount, int32_t threadIdx) {
    device metalRT::FlexibleBuffer* values = asGrowingBuffer(globalArg)->getValuesPtr();
    device atomic_int* guard = values->getLock();
    if (threadIdx == 0) {
        int expected = 0;
        if (metalRT::compareExchangeStrong(guard, expected, 1)) {
            values->reserveChunks(reserveCount);
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            atomic_store_explicit(guard, 2, memory_order_relaxed);
        } else {
            while (atomic_load_explicit(guard, memory_order_relaxed) != 2) {}
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
}
void _mlir_ciface_bufferAppendLockFree(device int8_t* globalArg, device int8_t* localArg, int32_t laneId) {
    if (laneId == 0) {
        asGrowingBuffer(globalArg)->getValuesPtr()->appendChunksLockFree(asGrowingBuffer(localArg)->getValuesPtr());
    }
}

// The scan records how many kernel-local slots it populated so the merge kernel skips the dead tail.
// Like cudaRT's atomicMax (64-bit max is the one 64-bit atomic Metal has).
void _mlir_ciface_atomicMaxU64(device int8_t* ptr, int64_t val) {
    atomic_max_explicit(reinterpret_cast<device atomic_ulong*>(ptr), static_cast<ulong>(val), memory_order_relaxed);
}

// --- Table scans ---

// Threadgroup-collective work stealing. The counter is a per-launch device int from the step's
// context (cudaRT: a __device__ global); thread 0 takes the next batch and broadcasts it in `slot`.
// The leading barrier keeps thread 0's next write from overtaking a slow simdgroup's read of this
// one, which would scan the next batch instead of its own share (cudaRT has the same barrier);
// AGX schedules a threadgroup's simdgroups independently enough to hit it under load. Every thread
// calls this every iteration, so the barriers are uniform.
int32_t _mlir_ciface_StealBatch(device int8_t* counterPtr, threadgroup int* slot, int threadIdx) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (threadIdx == 0) {
        *slot = atomic_fetch_add_explicit(reinterpret_cast<device atomic_int*>(counterPtr), 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return *slot;
}

int32_t _mlir_ciface_getRoundedBatchLength(int32_t batchLength, int32_t threadgroupSize) {
    return (batchLength + threadgroupSize - 1) / threadgroupSize * threadgroupSize;
}

// --- Warp buffers (subop.buffering) ---
// Each simdgroup stages up to 2*32 tuples before processing them together. The tuples live in a
// per-threadgroup slice of device scratch below `__mtl_heap` (cudaRT: the global bufferSpace; MSL has
// no mutable program-scope device memory), the fill levels in the threadgroup array
// __mtl_warpBufCounters (cudaRT: extern __shared__).

constant int32_t kMaxSimdgroupsPerThreadgroup = 32;
// Must match MetalUnifiedHeap::kWarpBufferSliceBytes and kWarpScratchBytes.
constant int64_t kWarpBufferSliceBytes = 384LL * 1024;
constant int64_t kWarpScratchBytes = 256LL * kWarpBufferSliceBytes;

device int8_t* _mlir_ciface_getSmemPtr(int32_t threadgroupIdx, device int8_t* heapPtr) {
    return heapPtr - kWarpScratchBytes + (int64_t) threadgroupIdx * kWarpBufferSliceBytes;
}
device int8_t* _mlir_ciface_getWarpBufferPtr(device int8_t* baseOffset, int32_t bufferItemSize, int32_t simdgroupId) {
    return baseOffset + (int64_t) bufferItemSize * simdgroupId * 2 * kSimdWidth;
}
int32_t _mlir_ciface_getWarpBufferSize(int32_t itemSize, int32_t blockDim) {
    return itemSize * 2 * kSimdWidth * ((blockDim + kSimdWidth - 1) / kSimdWidth);
}

static threadgroup atomic_int* warpBufferOffset(int32_t bufferNum, threadgroup atomic_int* counters, int32_t simdgroupId) {
    return &counters[bufferNum * kMaxSimdgroupsPerThreadgroup + simdgroupId];
}
int32_t _mlir_ciface_warpBufferOffsetLoad(int32_t bufferNum, threadgroup atomic_int* counters, int32_t simdgroupId) {
    return atomic_load_explicit(warpBufferOffset(bufferNum, counters, simdgroupId), memory_order_relaxed);
}
void _mlir_ciface_warpBufferOffsetStore(int32_t bufferNum, int32_t value, threadgroup atomic_int* counters, int32_t simdgroupId) {
    atomic_store_explicit(warpBufferOffset(bufferNum, counters, simdgroupId), value, memory_order_relaxed);
}
// The calling lane's slot in its simdgroup's buffer `bufferNum`. The active lanes reserve their slots
// with one atomic on the fill level, because several lane-waves of one simdgroup reach a divergent
// buffering sink for one scan iteration (a plain read-modify-write dropped join output rows on
// cudaRT's q9).
int32_t _mlir_ciface_warpBufferReserveSlot(int32_t bufferNum, threadgroup atomic_int* counters, int32_t simdgroupId) {
    const int32_t count = static_cast<int32_t>(simd_sum(1u));
    uint32_t base = 0;
    if (simd_is_first()) {
        base = static_cast<uint32_t>(atomic_fetch_add_explicit(warpBufferOffset(bufferNum, counters, simdgroupId), count, memory_order_relaxed));
    }
    return static_cast<int32_t>(simd_broadcast_first(base) + simd_prefix_exclusive_sum(1u));
}
// (this lane's index among the active lanes << 32) | the active lane count.
int64_t _mlir_ciface_reserveWarpBufferSlot() {
    const uint32_t activeLaneIndex = simd_prefix_exclusive_sum(1u);
    const uint32_t activeLaneCount = simd_sum(1u);
    return (static_cast<int64_t>(activeLaneIndex) << 32) | static_cast<int64_t>(activeLaneCount);
}
bool _mlir_ciface_shouldProcessWarpBuffer(int32_t bufferOffset, int32_t batchLengthRounded, int32_t rowIndex, int32_t simdLaneIdx) {
    return bufferOffset >= kSimdWidth || (rowIndex >= batchLengthRounded && simdLaneIdx < bufferOffset);
}
// Only single-match probes are buffered, so a simdgroup never overflows its buffer unless that
// property was stamped wrongly: fail loud instead of overwriting the next simdgroup's tuples.
void _mlir_ciface_warpBufferBoundsCheck(int32_t insertIdx) {
    if (insertIdx >= 2 * kSimdWidth) {
        os_log_default.log_fault("warpBufferBoundsCheck: insertIdx=%d out of bounds", insertIdx);
    }
}

// --- Pre-aggregation fragments ---

void _mlir_ciface_PreAggregationHTFragConstruct(device int8_t* fragPtr, int32_t typeSize, int32_t nSlots, device int8_t* heapPtr) {
    asFragment(fragPtr)->construct(reinterpret_cast<device metalRT::DeviceHeap*>(heapPtr), typeSize, nSlots);
}
void _mlir_ciface_PreAggregationHTFragConstructScratch(device int8_t* fragPtr, int32_t typeSize, int32_t nSlots, device int8_t* heapPtr) {
    asFragment(fragPtr)->constructScratch(reinterpret_cast<device metalRT::DeviceHeap*>(heapPtr), typeSize, nSlots);
}
void _mlir_ciface_PreAggregationHTFragRebindCache(device int8_t* fragPtr, int32_t threadIdx, int32_t threadgroupSize, threadgroup atomic_uint* locks, threadgroup atomic_uint* scratchLocks) {
    asFragment(fragPtr)->resetCache({locks, scratchLocks}, threadIdx, threadgroupSize);
}

device int8_t* _mlir_ciface_PreAggregationHTFragInsertWarp(device int8_t* fragPtr, int64_t hash) {
    return reinterpret_cast<device int8_t*>(asFragment(fragPtr)->insertWarp(static_cast<uint64_t>(hash)));
}
// The divergent-context insert. cudaRT uses insertSingle because its insertWarp's warp collectives
// wait for lanes that never arrive. Metal's insertWarp works on whichever lanes are active, while
// insertSingle's growth lock would be contended by lanes of one simdgroup, which cannot spin on
// each other.
device int8_t* _mlir_ciface_PreAggregationHTFragInsertSingle(device int8_t* fragPtr, int64_t hash) {
    return reinterpret_cast<device int8_t*>(asFragment(fragPtr)->insertWarp(static_cast<uint64_t>(hash)));
}

device int8_t* _mlir_ciface_PreAggregationHTFragCacheLoad(device int8_t* fragPtr, int64_t pos) {
    return reinterpret_cast<device int8_t*>(asFragment(fragPtr)->loadCacheEntry(static_cast<int32_t>(pos)));
}
void _mlir_ciface_PreAggregationHTFragCachePublish(device int8_t* fragPtr, int64_t pos, device int8_t* entry) {
    asFragment(fragPtr)->publishCacheEntry(static_cast<int32_t>(pos), reinterpret_cast<device Fragment::Entry*>(entry));
}
void _mlir_ciface_PreAggregationHTFragCacheAcquire() { Fragment::cacheAcquire(); }
int64_t _mlir_ciface_PreAggregationHTFragCacheHashLoad(device int8_t* fragPtr, int64_t pos) {
    return static_cast<int64_t>(asFragment(fragPtr)->cacheHash(static_cast<int32_t>(pos)));
}
void _mlir_ciface_PreAggregationHTFragCacheHashStore(device int8_t* fragPtr, int64_t pos, int64_t hash) {
    asFragment(fragPtr)->setCacheHash(static_cast<int32_t>(pos), static_cast<uint64_t>(hash));
}

device int8_t* _mlir_ciface_PreAggregationHTFragScratchSlot(device int8_t* fragPtr, int64_t hash, int32_t simdgroupId) {
    return reinterpret_cast<device int8_t*>(asFragment(fragPtr)->scratchSlotForHash(static_cast<uint64_t>(hash), simdgroupId));
}
int64_t _mlir_ciface_PreAggregationHTFragScratchLock(device int8_t* fragPtr, int64_t hash, int32_t simdgroupId) {
    return asFragment(fragPtr)->scratchLockForHash(static_cast<uint64_t>(hash), simdgroupId);
}
// Claims an empty scratch slot by CASing its `next` from 0 to the "claiming" sentinel 1; the winner
// then initializes and publishes it. cudaRT CASes the whole pointer; without 64-bit atomics this
// CASes its low word, which is 1 for no real (8-byte aligned) entry, while the high word stays 0
// from constructScratch. A spurious failure is a lost claim: the lane takes the shared path.
int32_t _mlir_ciface_tryClaimScratchSlot(device int8_t* slot) {
    uint32_t expected = 0u;
    return atomic_compare_exchange_weak_explicit(reinterpret_cast<device atomic_uint*>(slot), &expected, 1u, memory_order_relaxed, memory_order_relaxed) ? 1 : 0;
}
// 1 iff `next` is a published slot pointer, neither empty (0) nor being claimed (1).
int32_t _mlir_ciface_scratchSlotPublished(device int8_t* next) {
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(next)) > 1ul ? 1 : 0;
}
// A scratch slot published by another lane of this simdgroup: cudaRT is ordered by the shuffle that
// broadcast the leader's decision, Metal needs a fence before the slot's key and hash are read.
void _mlir_ciface_PreAggregationHTFragScratchAcquire() {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_threadgroup);
}

int32_t _mlir_ciface_tryLockPreAggrHTEntry(int64_t token, thread uint32_t* failedAttempts, threadgroup atomic_uint* locks, threadgroup atomic_uint* scratchLocks) {
    return Fragment::tryLockEntry(token, *failedAttempts, {locks, scratchLocks});
}
void _mlir_ciface_unlockPreAggrHTEntry(int64_t token, threadgroup atomic_uint* locks, threadgroup atomic_uint* scratchLocks) {
    Fragment::unlockEntry(token, {locks, scratchLocks});
}

void _mlir_ciface_threadfenceBlock() {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_threadgroup);
}

void _mlir_ciface_PreAggregationHTFragMergeIntoLeft(device int8_t* lhsPtr, device int8_t* rhsPtr) {
    asFragment(lhsPtr)->append(asFragment(rhsPtr));
}

// The merged hashtable's flat buffer of entry pointers, one per group.
int32_t _mlir_ciface_getMergedHTBufferLen(device int8_t* htArg) {
    return reinterpret_cast<device metalRT::PreAggregationHashtable*>(htArg)->buffer.getLen();
}
device int8_t* _mlir_ciface_getMergedHTBufferEntry(device int8_t* htArg, int32_t idx) {
    device metalRT::Vec& chunks = reinterpret_cast<device metalRT::PreAggregationHashtable*>(htArg)->buffer.getChunks();
    int32_t remaining = idx;
    for (int32_t i = 0; i < chunks.size(); i++) {
        if (remaining < chunks[i].numElements) {
            return reinterpret_cast<device int8_t* device*>(chunks[i].ptr)[remaining];
        }
        remaining -= chunks[i].numElements;
    }
    return nullptr;
}

// --- Growing buffers ---

void _mlir_ciface_GrowingBufferConstruct(device int8_t* bufPtr, int32_t initCapacity, int32_t typeSize, device int8_t* heapPtr) {
    asGrowingBuffer(bufPtr)->construct(reinterpret_cast<device metalRT::DeviceHeap*>(heapPtr), typeSize, initCapacity);
}
device int8_t* _mlir_ciface_GrowingBufferInsertWarp(device int8_t* bufPtr) {
    return reinterpret_cast<device int8_t*>(asGrowingBuffer(bufPtr)->insertSimdgroupOpportunistic());
}
void _mlir_ciface_GrowingBufferMergeIntoLeft(device int8_t* lhsPtr, device int8_t* rhsPtr) {
    asGrowingBuffer(lhsPtr)->merge(asGrowingBuffer(rhsPtr));
}
// The parallel buffer scan steals a chunk per threadgroup, like a table batch.
int32_t _mlir_ciface_growingBufferNumChunks(device int8_t* bufPtr) {
    return asGrowingBuffer(bufPtr)->getValuesPtr()->getChunks().size();
}
device int8_t* _mlir_ciface_growingBufferChunkPtr(device int8_t* bufPtr, int32_t chunkIdx) {
    return reinterpret_cast<device int8_t*>(asGrowingBuffer(bufPtr)->getValuesPtr()->getChunks()[chunkIdx].ptr);
}
int32_t _mlir_ciface_growingBufferChunkLen(device int8_t* bufPtr, int32_t chunkIdx) {
    return asGrowingBuffer(bufPtr)->getValuesPtr()->getChunks()[chunkIdx].numElements;
}

// --- Other ---

// util.alloca's per-thread device scratch (MSL has no alloca, and thread-space locals cannot be
// passed where the runtime takes device pointers): the kernel prologue allocates it once per
// threadgroup and slices it per thread.
device int8_t* _mlir_ciface_deviceHeapAlloc(device int8_t* heapArg, int64_t numBytes) {
    return reinterpret_cast<device int8_t*>(metalRT::heapAlloc(reinterpret_cast<device metalRT::DeviceHeap*>(heapArg), static_cast<uint64_t>(numBytes)));
}

// IntegerRuntime::round*: rounding an integer to a non-negative number of decimal places is the
// identity (cudaRT: MathFuncs.cu).
int64_t _mlir_ciface_intRuntime_round64(int64_t value, int64_t) { return value; }
int32_t _mlir_ciface_intRuntime_round32(int32_t value, int64_t) { return value; }
int16_t _mlir_ciface_intRuntime_round16(int16_t value, int64_t) { return value; }
int8_t _mlir_ciface_intRuntime_round8(int8_t value, int64_t) { return value; }

namespace metalRT {
// Dispatched once by MetalMemoryManager::warmUpDevice(): reads every 16-byte word of the host region
// uploaded so far.
kernel void deviceWarmup(device const volatile uint4* hostRegion [[buffer(0)]],
                         constant uint64_t& words [[buffer(1)]],
                         uint3 tid [[thread_position_in_grid]],
                         uint3 numThreads [[threads_per_grid]]) {
    for (uint64_t i = tid.x; i < words; i += numThreads.x) {
        (void) hostRegion[i];
    }
}

// Copies the state of slot 0 to slots 1..numSlots-1, one Word of one slot per thread, so that
// neighbouring threads write neighbouring words.
template <typename Word>
static void fillSlotWords(device uint8_t* firstSlotState, uint64_t slotStride, uint64_t numSlots, uint64_t stateSize, uint64_t tid, uint64_t numThreads) {
    const uint64_t words = stateSize / sizeof(Word);
    device const Word* first = reinterpret_cast<device const Word*>(firstSlotState);
    for (uint64_t i = words + tid; i < numSlots * words; i += numThreads) {
        const uint64_t slot = i / words;
        const uint64_t word = i - slot * words;
        reinterpret_cast<device Word*>(firstSlotState + slot * slotStride)[word] = first[word];
    }
}
kernel void fillSlots(device uint8_t* firstSlotState [[buffer(0)]],
                      constant uint64_t& slotStride [[buffer(1)]],
                      constant uint64_t& numSlots [[buffer(2)]],
                      constant uint64_t& stateSize [[buffer(3)]],
                      constant uint32_t& wordAligned [[buffer(4)]],
                      uint3 tid [[thread_position_in_grid]],
                      uint3 numThreads [[threads_per_grid]]) {
    if (wordAligned) {
        fillSlotWords<uint64_t>(firstSlotState, slotStride, numSlots, stateSize, tid.x, numThreads.x);
    } else {
        fillSlotWords<uint8_t>(firstSlotState, slotStride, numSlots, stateSize, tid.x, numThreads.x);
    }
}
} // namespace metalRT
