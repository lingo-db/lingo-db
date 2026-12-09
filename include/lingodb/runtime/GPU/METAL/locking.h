#ifndef LINGODB_RUNTIME_GPU_METAL_LOCKING_H
#define LINGODB_RUNTIME_GPU_METAL_LOCKING_H
#include <metal_atomic>

namespace metalRT {
// A compare-exchange that fails only when the value differs from `expected` (MSL has only the weak
// form, which may also fail spuriously).
inline bool compareExchangeStrong(device atomic_int* a, thread int& expected, int desired) {
   const int wanted = expected;
   while (!metal::atomic_compare_exchange_weak_explicit(a, &expected, desired, metal::memory_order_relaxed, metal::memory_order_relaxed)) {
      if (expected != wanted) return false;
   }
   return true;
}
inline void acquire_lock(device atomic_int* lock) {
   int expected = 0;
   while (!metal::atomic_compare_exchange_weak_explicit(lock, &expected, 1, metal::memory_order_relaxed, metal::memory_order_relaxed)) expected = 0;
   metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
}
inline void release_lock(device atomic_int* lock) {
   metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
   metal::atomic_store_explicit(lock, 0, metal::memory_order_relaxed);
}
inline void acquire_lock_threadgroup(device atomic_int* lock) {
   int expected = 0;
   while (!metal::atomic_compare_exchange_weak_explicit(lock, &expected, 1, metal::memory_order_relaxed, metal::memory_order_relaxed)) expected = 0;
   metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_threadgroup);
}
inline void release_lock_threadgroup(device atomic_int* lock) {
   metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_threadgroup);
   metal::atomic_store_explicit(lock, 0, metal::memory_order_relaxed);
}
} // namespace metalRT
#endif //LINGODB_RUNTIME_GPU_METAL_LOCKING_H
