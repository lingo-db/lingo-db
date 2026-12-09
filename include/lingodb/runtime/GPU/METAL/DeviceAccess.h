#ifndef LINGODB_RUNTIME_GPU_METAL_DEVICEACCESS_H
#define LINGODB_RUNTIME_GPU_METAL_DEVICEACCESS_H
#include "DefinitionHelper.h"
#include <metal_atomic>
#include <metal_simdgroup>

namespace metalRT {
// Plain device accesses are only coherent within a threadgroup; through this pointer they are
// coherent across the whole grid.
template <typename T>
inline coherent(device) device T* coherentPtr(device T* p) {
   return reinterpret_cast<coherent(device) device T*>(p);
}

inline device atomic_int* asAtomic(device int32_t* p) {
   return reinterpret_cast<device atomic_int*>(p);
}

// simd_broadcast_first and simd_shuffle have no 64-bit overloads: these move both halves.
inline uint64_t simdBroadcastFirst(uint64_t v) {
   const uint32_t lo = metal::simd_broadcast_first(static_cast<uint32_t>(v));
   const uint32_t hi = metal::simd_broadcast_first(static_cast<uint32_t>(v >> 32));
   return (static_cast<uint64_t>(hi) << 32) | lo;
}
inline uint64_t simdShuffle(uint64_t v, ushort lane) {
   const uint32_t lo = metal::simd_shuffle(static_cast<uint32_t>(v), lane);
   const uint32_t hi = metal::simd_shuffle(static_cast<uint32_t>(v >> 32), lane);
   return (static_cast<uint64_t>(hi) << 32) | lo;
}
template <typename T>
inline device T* simdBroadcastFirst(device T* p) {
   return reinterpret_cast<device T*>(static_cast<uintptr_t>(simdBroadcastFirst(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p)))));
}
template <typename T>
inline device T* simdShuffle(device T* p, ushort lane) {
   return reinterpret_cast<device T*>(static_cast<uintptr_t>(simdShuffle(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p)), lane)));
}

// Device-to-device copy in 16-, 8- or 1-byte words, whichever both addresses and the length allow.
inline void copyBytesWide(device uint8_t* to, device const uint8_t* from, uint64_t n) {
   const uint64_t orv = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(to)) | static_cast<uint64_t>(reinterpret_cast<uintptr_t>(from)) | n;
   if ((orv & 15ull) == 0) {
      device uint4* d = reinterpret_cast<device uint4*>(to);
      device const uint4* s = reinterpret_cast<device const uint4*>(from);
      for (uint64_t w = 0, e = n >> 4; w < e; ++w) d[w] = s[w];
   } else if ((orv & 7ull) == 0) {
      device ulong* d = reinterpret_cast<device ulong*>(to);
      device const ulong* s = reinterpret_cast<device const ulong*>(from);
      for (uint64_t w = 0, e = n >> 3; w < e; ++w) d[w] = s[w];
   } else {
      for (uint64_t b = 0; b < n; ++b) to[b] = from[b];
   }
}
} // namespace metalRT
#endif //LINGODB_RUNTIME_GPU_METAL_DEVICEACCESS_H
