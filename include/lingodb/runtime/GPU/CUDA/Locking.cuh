#ifndef CUDA_RUNTIME_LOCKING_H
#define CUDA_RUNTIME_LOCKING_H
#include "lingodb/runtime/GPU/gpu_rt_compat.h"

// The fences make the writes of a critical section visible (block or device wide) before the lock
// is released, and the holder's writes visible to the next one.

// AMD CDNA wavefronts run lock-step: a spinlock contended within one wavefront deadlocks (the
// winner waits at reconvergence for the losers, which wait for it). LINGODB_WAVE_SERIAL { ... }
// runs a critical region one lane at a time; the body may return. On NVIDIA, which schedules
// lanes independently, it is empty and does not serialize (LINGODB_WAVE_SERIAL_SERIALIZES == 0),
// so a region still needs its lock.
#if defined(__HIP_DEVICE_COMPILE__)
#define LINGODB_WAVE_SERIAL                                \
   for (int _ls_turn = 0; _ls_turn < warpSize; ++_ls_turn) \
      if ((int) (threadIdx.x % warpSize) == _ls_turn)
#define LINGODB_WAVE_SERIAL_SERIALIZES 1
#else
#define LINGODB_WAVE_SERIAL
#define LINGODB_WAVE_SERIAL_SERIALIZES 0
#endif

__device__ __forceinline__ void acquireLock(int* lock) {
   // Test-and-test-and-set: spins on plain reads while held, CASes only when it looks free.
   while (atomicCAS(lock, 0, 1) != 0) {
      while (*((volatile int*) lock) != 0) { /* spin on read */
      }
   }
   __threadfence();
}
__device__ __forceinline__ void relLock(int* lock) {
   __threadfence();
   atomicExch(lock, 0);
}
__device__ __forceinline__ void acquireLockBlock(int* lock) {
   // As acquireLock: the contenders read instead of issuing failing CASes.
   while (atomicCAS(lock, 0, 1) != 0) {
      while (*((volatile int*) lock) != 0) { /* spin on read */
      }
   }
   __threadfence_block();
}
__device__ __forceinline__ void relLockBlock(int* lock) {
   __threadfence_block();
   atomicExch(lock, 0);
}

// --- Warp-aggregated atomic adds ---
// The active lanes add 1 each with one atomicAdd by their lowest lane, instead of one each on the
// same address (TPC-H q18's hashtable merge spent most of its time on that contention). The mask
// is sampled once, so the call must not diverge until the shuffle.

// Counts only.
__device__ __forceinline__ void warpAggAtomicAddCountI32(int* ptr) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
   unsigned long long mask = __activemask();
   unsigned int lane = threadIdx.x % warpSize;
   if ((int) lane == __ffsll(mask) - 1) atomicAdd(ptr, (int) __popcll(mask));
#else
   *ptr += 1; // host: never actually executed on device data
#endif
}

// Returns each lane its own index: the old value plus the lane's rank among the active lanes.
__device__ __forceinline__ int warpAggAtomicAddI32(int* ptr) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
   unsigned long long mask = __activemask();
   unsigned int lane = threadIdx.x % warpSize;
   int leader = __ffsll(mask) - 1;
   int rank = (int) __popcll(mask & ((1ULL << lane) - 1));
   int base = 0;
   if ((int) lane == leader) base = atomicAdd(ptr, (int) __popcll(mask));
   base = __shfl_sync(mask, base, leader);
   return base + rank;
#else
   int old = *ptr;
   *ptr += 1;
   return old; // host: never actually executed on device data
#endif
}

#endif //CUDA_RUNTIME_LOCKING_H
