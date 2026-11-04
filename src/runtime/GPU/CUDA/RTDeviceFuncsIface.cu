// The device runtime functions the SubOp lowering calls (DeviceFunctions.h) that are not methods of
// a runtime struct: locks, warp primitives, the merges of kernel-local states, table scans, warp
// buffers and the pre-aggregation fragments. The row sort is in Sort.cu, the window functions in
// WindowFuncs.cu.
#include "lingodb/runtime/GPU/CUDA/Locking.cuh"
#include "lingodb/runtime/GPU/CUDA/DeviceHeap.cuh"
#include "lingodb/runtime/GPU/CUDA/GrowingBuffer.cuh"
#include "lingodb/runtime/GPU/CUDA/BumpAllocator.h"
#include "lingodb/runtime/GPU/CUDA/CudaUtils.cuh"
#include "lingodb/runtime/GPU/CUDA/helpers.cuh"

namespace {
__device__ int largestPow2AtMost(int value) {
   return value <= 0 ? 0 : 1 << (31 - __clz(value));
}
} // namespace

extern "C" {

// --- Locks ---

__device__ LINGODB_DEVICE_RT_KEEP void _mlir_ciface_acquireLock(int* lock) {
   acquireLock(lock);
}
__device__ LINGODB_DEVICE_RT_KEEP void _mlir_ciface_relLock(int* lock) {
   relLock(lock);
}
__device__ LINGODB_DEVICE_RT_KEEP void _mlir_ciface_acquireLockBlock(int* lock) {
   acquireLockBlock(lock);
}
__device__ LINGODB_DEVICE_RT_KEEP void _mlir_ciface_relLockBlock(int* lock) {
   relLockBlock(lock);
}

// The lock of a hash table entry (subop.lock), an i32 in the entry's value storage. Global: the
// GroupJoin probe aggregates rows of many blocks into one shared entry.
__device__ LINGODB_DEVICE_RT_KEEP void _mlir_ciface_initEntryLock(uint8_t* lockPtr) {
   *reinterpret_cast<int*>(lockPtr) = 0;
}
__device__ LINGODB_DEVICE_RT_KEEP void _mlir_ciface_acquireEntryLock(uint8_t* lockPtr) {
   acquireLock(reinterpret_cast<int*>(lockPtr));
}
__device__ LINGODB_DEVICE_RT_KEEP void _mlir_ciface_releaseEntryLock(uint8_t* lockPtr) {
   relLock(reinterpret_cast<int*>(lockPtr));
}
// One attempt, no spinning: 1 if the lock was taken (and fenced), 0 if it is held. The lowering
// retries in a warp-uniform loop, so no lane waits at reconvergence while holding a lock, which
// deadlocks lock-step wavefronts (CDNA).
__device__ LINGODB_DEVICE_RT_KEEP int32_t _mlir_ciface_tryAcquireEntryLock(uint8_t* lockPtr) {
   if (atomicCAS(reinterpret_cast<int*>(lockPtr), 0, 1) != 0) return 0;
   __threadfence();
   return 1;
}

// --- Warp primitives ---

__device__ LINGODB_DEVICE_RT_KEEP LINGODB_DEVICE_RT_NOINLINE void _mlir_ciface_syncWarp() {
   __syncwarp();
}
__device__ LINGODB_DEVICE_RT_KEEP bool _mlir_ciface_anySyncAll(bool predicate) {
   return __any_sync(0xffffffffffffffffULL, predicate);
}
// The number of lanes of the warp with `predicate` set, the same in every lane. All lanes call it.
__device__ LINGODB_DEVICE_RT_KEEP int32_t _mlir_ciface_warpMaterializedCount(bool predicate) {
   return __popcll(__ballot_sync(0xffffffffffffffffULL, predicate));
}
__device__ LINGODB_DEVICE_RT_KEEP uint8_t* _mlir_ciface_shfl_down_sync(uint8_t* statePtr, int offset) {
   return reinterpret_cast<uint8_t*>(__shfl_down_sync(0xffffffffffffffffULL, reinterpret_cast<unsigned long long>(statePtr), offset));
}

// The lanes with the same `hash` (pointer), as a mask; its lowest lane leads them. A group's lanes
// must pass the same mask to warpIsLeaderMask and the broadcasts: __activemask() changes across the
// divergent code between them.
__device__ LINGODB_DEVICE_RT_KEEP int64_t _mlir_ciface_warpAggGroupMask(int64_t hash) {
   return static_cast<int64_t>(__match_any_sync(__activemask(), static_cast<unsigned long long>(hash)));
}
__device__ LINGODB_DEVICE_RT_KEEP int64_t _mlir_ciface_warpAggGroupMaskPtr(uint8_t* ptr) {
   return static_cast<int64_t>(__match_any_sync(__activemask(), reinterpret_cast<unsigned long long>(ptr)));
}
__device__ LINGODB_DEVICE_RT_KEEP int32_t _mlir_ciface_warpIsLeaderMask(int64_t mask) {
   return static_cast<int32_t>(threadIdx.x % warpSize) == __ffsll(static_cast<unsigned long long>(mask)) - 1;
}
// The group leader's `val` in every lane of the group.
__device__ LINGODB_DEVICE_RT_KEEP int32_t _mlir_ciface_warpBroadcastMask(int64_t mask, int32_t val) {
   const unsigned long long m = static_cast<unsigned long long>(mask);
   return __shfl_sync(m, val, __ffsll(m) - 1);
}
__device__ LINGODB_DEVICE_RT_KEEP uint8_t* _mlir_ciface_warpBroadcastPtrMask(int64_t mask, uint8_t* val) {
   const unsigned long long m = static_cast<unsigned long long>(mask);
   return reinterpret_cast<uint8_t*>(__shfl_sync(m, reinterpret_cast<unsigned long long>(val), __ffsll(m) - 1));
}
// Whether any active lane is still pending: the condition of the warp-uniform retry loops (a
// divergent loop whose lanes leave independently deadlocks lock-step wavefronts).
__device__ LINGODB_DEVICE_RT_KEEP int32_t _mlir_ciface_warpAnyPending(int32_t pending) {
   return LINGODB_ACTIVE_BALLOT(pending) != 0ull;
}
// Whether this lane is the lowest still-pending lane of its group (`mask`): one lane per group
// takes its turn per iteration of the retry loop, which every lane runs.
__device__ LINGODB_DEVICE_RT_KEEP int32_t _mlir_ciface_warpGroupActive(int64_t mask, int32_t pending) {
   const unsigned long long group = static_cast<unsigned long long>(mask) & LINGODB_ACTIVE_BALLOT(pending);
   return group != 0ull && static_cast<int32_t>(threadIdx.x % warpSize) == __ffsll(group) - 1;
}

// --- Bloom filters ---

// The table of helpers.cuh, for the tag checks of the generated lookups.
__device__ LINGODB_DEVICE_RT_KEEP uint16_t* _mlir_ciface_getBloomMasksPtr(uint8_t* /*ptr*/) {
   return bloomMasks;
}

// --- Merging kernel-local states into the global state ---
// Thread -> warp -> block -> global. `typeSize` is the stride of the kernel-local slots.

typedef void (*MergeFn)(void*, void*);
__device__ LINGODB_DEVICE_RT_KEEP LINGODB_DEVICE_RT_NOINLINE void _mlir_ciface_mergeThreadToWarp(uint8_t* myThreadLocalState, MergeFn mergeFn, const uint32_t /*typeSize*/) {
   const int warpLaneIdx = threadIdx.x % warpSize;
   __syncwarp();
   for (int offset = warpSize / 2; offset > 0; offset /= 2) {
      uint8_t* otherInstance = _mlir_ciface_shfl_down_sync(myThreadLocalState, offset);
      if (warpLaneIdx < offset && myThreadLocalState && otherInstance) {
         mergeFn(myThreadLocalState, otherInstance);
      }
   }
   __syncwarp();
}

// Merges the warps' states (`multiplier` slots apart) into warp 0's, by its lane 0. The warps
// beyond the largest power of two are folded in first, then a tree merge.
__device__ LINGODB_DEVICE_RT_NOINLINE void mergeWarpLocal(uint8_t* myWarpLocalState, MergeFn mergeFn, const int multiplier, const uint32_t typeSize) {
   const int numWarps = blockDim.x / warpSize;
   const int warpIdxLocal = threadIdx.x / warpSize;
   const int warpLaneIdx = threadIdx.x % warpSize;
   const int pow2 = largestPow2AtMost(numWarps);
   __syncthreads();
   for (int offset = numWarps - 1; offset >= pow2; offset--) {
      if (warpLaneIdx == 0 && warpIdxLocal == 0) {
         mergeFn(myWarpLocalState, &myWarpLocalState[offset * multiplier * typeSize]);
      }
   }
   __syncthreads();
   for (int offset = pow2 / 2; offset > 0; offset /= 2) {
      if (warpLaneIdx == 0 && warpIdxLocal < offset) {
         mergeFn(myWarpLocalState, &myWarpLocalState[offset * multiplier * typeSize]);
      }
      __syncthreads();
   }
}

__device__ LINGODB_DEVICE_RT_KEEP LINGODB_DEVICE_RT_NOINLINE void _mlir_ciface_mergeWarpFromThreadLevelToThreadBlock(uint8_t* myWarpLocalState, MergeFn mergeFn, const uint32_t typeSize) {
   mergeWarpLocal(myWarpLocalState, mergeFn, warpSize, typeSize);
}

__device__ LINGODB_DEVICE_RT_KEEP LINGODB_DEVICE_RT_NOINLINE void _mlir_ciface_mergeWarpToThreadBlock(uint8_t* myWarpLocalState, MergeFn mergeFn, const uint32_t typeSize) {
   mergeWarpLocal(myWarpLocalState, mergeFn, 1, typeSize);
}

// Thread 0 merges the block's state under `lock`. Without a lock (pre-aggregation fragments) the
// merge is block-collective (PreAggregationHashtableFragment::append) and every thread calls it.
__device__ LINGODB_DEVICE_RT_KEEP LINGODB_DEVICE_RT_NOINLINE void _mlir_ciface_mergeThreadBlockToGlobal(uint8_t* globalState, uint8_t* myThreadBlockLocalState, int* lock, MergeFn mergeFn) {
   __syncthreads();
   if (!lock) {
      mergeFn(globalState, myThreadBlockLocalState);
      return;
   }
   if (threadIdx.x == 0) {
      _mlir_ciface_acquireLock(lock);
      mergeFn(globalState, myThreadBlockLocalState);
      _mlir_ciface_relLock(lock);
   }
}

__device__ LINGODB_DEVICE_RT_KEEP void _mlir_ciface_mergeThreadToGlobal(uint8_t* globalState, uint8_t* myLocalState, int* lock, MergeFn mergeFn, const uint32_t typeSize) {
   _mlir_ciface_mergeThreadToWarp(myLocalState, mergeFn, typeSize);
   _mlir_ciface_mergeWarpFromThreadLevelToThreadBlock(myLocalState, mergeFn, typeSize);
   _mlir_ciface_mergeThreadBlockToGlobal(globalState, myLocalState, lock, mergeFn);
}

__device__ LINGODB_DEVICE_RT_KEEP void _mlir_ciface_mergeWarpToGlobal(uint8_t* globalState, uint8_t* myLocalState, int* lock, MergeFn mergeFn, const uint32_t typeSize) {
   _mlir_ciface_mergeWarpToThreadBlock(myLocalState, mergeFn, typeSize);
   _mlir_ciface_mergeThreadBlockToGlobal(globalState, myLocalState, lock, mergeFn);
}

// Buffers merge without the tree and the lock. reserveGlobalBufferOnce: one block allocates the
// global chunk-descriptor array for every source worker's chunks, the others wait until it is
// ready; the FlexibleBuffer's lock word is the guard (0 fresh, 1 allocating, 2 ready).
// bufferAppendLockFree: one lane per source warp appends its chunk descriptors.
__device__ LINGODB_DEVICE_RT_KEEP LINGODB_DEVICE_RT_NOINLINE void _mlir_ciface_reserveGlobalBufferOnce(cudaRT::GrowingBuffer* global, int32_t reserveCount) {
   int* guard = global->getValuesPtr()->getLock();
   if (threadIdx.x == 0) {
      if (atomicCAS(guard, 0, 1) == 0) {
         global->getValuesPtr()->reserveChunks(reserveCount);
         __threadfence();
         atomicExch(guard, 2);
      } else {
         while (atomicAdd(guard, 0) != 2) {
         }
         __threadfence();
      }
   }
   __syncthreads();
}

__device__ LINGODB_DEVICE_RT_KEEP void _mlir_ciface_bufferAppendLockFree(cudaRT::GrowingBuffer* global, cudaRT::GrowingBuffer* local) {
   if ((threadIdx.x % warpSize) == 0) {
      global->getValuesPtr()->appendChunksLockFree(local->getValuesPtr());
   }
}

// The number of kernel-local slots a scan populated (a prefix), so that the merge kernel skips the
// rest; the maximum over the kernels that write them.
__device__ LINGODB_DEVICE_RT_KEEP void _mlir_ciface_atomicMaxU64(unsigned long long* ptr, unsigned long long val) {
   atomicMax(ptr, val);
}

// --- Growing buffers ---

__device__ LINGODB_DEVICE_RT_KEEP void _mlir_ciface_GrowingBufferConstruct(cudaRT::GrowingBuffer* growingBuffer, int32_t initCapacity, int32_t typeSize) {
   new (growingBuffer) cudaRT::GrowingBuffer(typeSize, initCapacity);
}

__device__ LINGODB_DEVICE_RT_KEEP uint8_t* _mlir_ciface_GrowingBufferInsertWarp(cudaRT::GrowingBuffer* growingBuffer) {
   return growingBuffer->insertWarpOpportunistic();
}

__device__ LINGODB_DEVICE_RT_KEEP void _mlir_ciface_GrowingBufferMergeIntoLeft(cudaRT::GrowingBuffer* lhs, cudaRT::GrowingBuffer* rhs) {
   lhs->merge(rhs);
}

// A buffer scan: each block takes chunks by work stealing and strides over their rows.
__device__ LINGODB_DEVICE_RT_KEEP int32_t _mlir_ciface_growingBufferNumChunks(uint8_t* bufPtr) {
   return reinterpret_cast<cudaRT::GrowingBuffer*>(bufPtr)->getValuesPtr()->getChunks().size();
}
__device__ LINGODB_DEVICE_RT_KEEP uint8_t* _mlir_ciface_growingBufferChunkPtr(uint8_t* bufPtr, int32_t chunkIdx) {
   return reinterpret_cast<cudaRT::GrowingBuffer*>(bufPtr)->getValuesPtr()->getChunks()[chunkIdx].ptr;
}
__device__ LINGODB_DEVICE_RT_KEEP int32_t _mlir_ciface_growingBufferChunkLen(uint8_t* bufPtr, int32_t chunkIdx) {
   return reinterpret_cast<cudaRT::GrowingBuffer*>(bufPtr)->getValuesPtr()->getChunks()[chunkIdx].numElements;
}

// --- Table scans ---

// Block-collective work stealing: thread 0 takes the next index and the block reads it back. The
// counter is a device global that the launch paths reset (the C backend after each launch, the
// module loaders on every hand-out), so the counter argument
// (DeviceMemoryFuncs::getWorkStealingCounter) is null and ignored. The leading barrier keeps
// thread 0 from overwriting batchId while a warp has not yet read the previous one.
__device__ int32_t globalBatchId = 0;
__device__ LINGODB_DEVICE_RT_KEEP LINGODB_DEVICE_RT_NOINLINE int32_t _mlir_ciface_StealBatch(int8_t* /*counter*/) {
   __shared__ int32_t batchId;
   __syncthreads();
   if (threadIdx.x == 0) {
      batchId = atomicAdd(&globalBatchId, 1);
   }
   __syncthreads();
   return batchId;
}
void resetGlobalCudaVariables(cudaStream_t stream) {
   void* counter = nullptr;
   CHECK_CUDA_ERROR(cudaGetSymbolAddress(&counter, globalBatchId));
   const int32_t zero = 0;
   CHECK_CUDA_ERROR(cudaMemcpyAsync(counter, &zero, sizeof(zero), cudaMemcpyHostToDevice, stream));
}

// The batch length rounded up to a multiple of the block size.
__device__ LINGODB_DEVICE_RT_KEEP uint32_t _mlir_ciface_getRoundedBatchLength(uint32_t batchLength) {
   return (batchLength + blockDim.x - 1) / blockDim.x * blockDim.x;
}

__device__ LINGODB_DEVICE_RT_KEEP void _mlir_ciface_threadfenceBlock() {
   __threadfence_block();
}

}
