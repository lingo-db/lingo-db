// The device runtime functions the SubOp lowering calls (DeviceFunctions.h) that are not methods of
// a runtime struct: locks, warp primitives, the merges of kernel-local states, table scans, warp
// buffers and the pre-aggregation fragments. The row sort is in Sort.cu, the window functions in
// WindowFuncs.cu.
#include "lingodb/runtime/GPU/CUDA/Locking.cuh"
#include "lingodb/runtime/GPU/CUDA/DeviceHeap.cuh"
#include "lingodb/runtime/GPU/CUDA/BumpAllocator.h"
#include "lingodb/runtime/GPU/CUDA/CudaUtils.cuh"
__device__ int largestPow2AtMost(int value) {
   return value <= 0 ? 0 : 1 << (31 - __clz(value));
}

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
