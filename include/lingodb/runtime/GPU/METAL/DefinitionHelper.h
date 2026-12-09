#ifndef LINGODB_RUNTIME_GPU_METAL_DEFINITIONHELPER_H
#define LINGODB_RUNTIME_GPU_METAL_DEFINITIONHELPER_H

#ifdef __METAL_VERSION__
#include <metal_atomic>
#define METAL_DEVICE device
#define METAL_THREAD thread
#define METAL_CONSTANT constant
#define METAL_COHERENT_DEVICE coherent(device)
#define atomic_int metal::atomic<int>
#define atomic_uint metal::atomic<uint>
#define atomic_ulong metal::atomic<ulong>
#else
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <utility>
#define METAL_DEVICE
#define METAL_THREAD
#define METAL_CONSTANT
#define METAL_COHERENT_DEVICE
#define atomic_int std::atomic<int>
#define atomic_uint std::atomic<unsigned int>
#define atomic_ulong std::atomic<unsigned long>
#endif

#ifndef __METAL_VERSION__
inline uint64_t nextPow2(uint64_t v) {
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

inline std::pair<uint64_t, uint64_t> getHtSizeMask(uint64_t numElements, uint64_t elementSize) {
   uint64_t size = std::max(nextPow2(numElements * 1.25), static_cast<uint64_t>(1));
   return {size * elementSize, size - 1};
}
#endif

#endif //LINGODB_RUNTIME_GPU_METAL_DEFINITIONHELPER_H