#include "lingodb/runtime/GPU/CUDA/OpenAddressingMultiMap.cuh"
#include "lingodb/runtime/GPU/CUDA/QueryAlloc.h"

#include "lingodb/runtime/GPU/CUDA/helpers.cuh"
#include "lingodb/runtime/GPU/CUDA/CudaUtils.cuh"
#include <iostream>
namespace cudaRT {

// Entries and slots are 8-byte aligned: the payload after the hash is copied as 64-bit words.
__device__ __forceinline__ void copyPayload(uint8_t* slot, const OpenAddressingMultiMap::Entry* entry, int typeSize) {
   const int payload = typeSize - static_cast<int>(sizeof(uint64_t));
   if (payload <= 0) return;
   const uint64_t* src = reinterpret_cast<const uint64_t*>(entry) + 1;
   uint64_t* dst = reinterpret_cast<uint64_t*>(slot) + 1;
   const int words = payload >> 3;
   for (int w = 0; w < words; ++w) dst[w] = src[w];
   const uint8_t* srcTail = reinterpret_cast<const uint8_t*>(src + words);
   uint8_t* dstTail = reinterpret_cast<uint8_t*>(dst + words);
   for (int b = 0; b < (payload & 7); ++b) dstTail[b] = srcTail[b];
}

__device__ __forceinline__ void oaInsertOne(OpenAddressingMultiMap::Entry* entry,
                                            OpenAddressingMultiMap::Entry* ht, uint64_t mask,
                                            uint64_t tableSize, int typeSize, uint64_t* bloom,
                                            uint64_t bloomMask, int probeScheme) {
   const uint64_t hash = entry->hash;
   const uint64_t storedHash = hash | 1ull; // never 0, which marks a free slot

   if (bloom) {
      const uint64_t mix = hash * OpenAddressingMultiMap::kBloomMix;
      const uint64_t b1 = mix & bloomMask;
      const uint64_t b2 = (mix >> 32) & bloomMask;
      atomicOr(reinterpret_cast<unsigned long long*>(&bloom[b1 >> 6]), 1ull << (b1 & 63));
      atomicOr(reinterpret_cast<unsigned long long*>(&bloom[b2 >> 6]), 1ull << (b2 & 63));
   }

   // LINGODB_OA_PROBE: 0 = linear, 1 = triangular (offset i(i+1)/2, default), 2 = double hashing
   // (offset i*step, step odd). Must match the probe the lowering emits. Triangular breaks up the
   // clusters that duplicate keys form under linear probing. All three visit every slot of a
   // power-of-two table.
   const uint64_t basePos = hash & mask;
   const uint64_t doubleHashStep = (basePos * 2654435761ull) | 1ull;
   for (uint64_t probe = 0; probe < tableSize; ++probe) {
      const uint64_t offset = (probeScheme == 1) ? ((probe * (probe + 1)) >> 1)
                            : (probeScheme == 2) ? (probe * doubleHashStep)
                                                 : probe;
      const uint64_t pos = (basePos + offset) & mask;
      uint8_t* slot = reinterpret_cast<uint8_t*>(ht) + pos * typeSize;
      unsigned long long* slotHash = reinterpret_cast<unsigned long long*>(slot);
      // The plain load only skips occupied slots without an atomic; the CAS makes the claim.
      if (*slotHash != 0ull) continue;
      if (atomicCAS(slotHash, 0ull, storedHash) == 0ull) {
         copyPayload(slot, entry, typeSize);
         break;
      }
   }
}

template <class Iter>
__device__ __forceinline__ void oaBuild(Iter it, GrowingBuffer* buffer, OpenAddressingMultiMap* view, int probeScheme) {
   const uint64_t mask = view->htMask;
   OpenAddressingMultiMap::Entry* ht = view->ht;
   const int typeSize = buffer->getTypeSize();
   uint64_t* bloom = view->bloom;
   const uint64_t bloomMask = view->bloomMask;
   for (auto* entry = (OpenAddressingMultiMap::Entry*) it.initialize(); entry;
        entry = (OpenAddressingMultiMap::Entry*) it.step()) {
      oaInsertOne(entry, ht, mask, mask + 1, typeSize, bloom, bloomMask, probeScheme);
   }
}

// Walks the chunk list linearly: O(numChunks) per thread, cheap for a few chunks.
__global__ void buildOpenAddressing(GrowingBuffer* buffer, OpenAddressingMultiMap* view, int probeScheme) {
   const int globalTID = blockDim.x * blockIdx.x + threadIdx.x;
   const int numThreadsTotal = blockDim.x * gridDim.x;
   oaBuild(FlexibleBufferIterator(buffer->getValuesPtr(), globalTID, numThreadsTotal), buffer, view, probeScheme);
}

// Finds each element's chunk by binary search over the prefix-sum layout: O(log numChunks).
__global__ void buildOpenAddressingIndexed(GrowingBuffer* buffer, OpenAddressingMultiMap* view, FlexibleBufferLayout layout, int probeScheme) {
   const int globalTID = blockDim.x * blockIdx.x + threadIdx.x;
   const int numThreadsTotal = blockDim.x * gridDim.x;
   oaBuild(IndexedFlexibleBufferIterator(buffer->getValuesPtr(), layout, globalTID, numThreadsTotal), buffer, view, probeScheme);
}

// The build runs on stream 0 and is synchronized before returning, like all host-side runtime work;
// `stream` (the query's kernel stream) is idle meanwhile, the lowering waits after every launch.
extern "C" OpenAddressingMultiMap* buildOpenAddressingMultiMap(GrowingBuffer* buffer, uint8_t* stream, int forceBloom) {
   cudaGetLastError(); // an error pending from earlier calls is not this build's
   // Host copies of the buffer header (for its length) and of the view. On the stack: the
   // cudaStreamSynchronize at the end finishes the async copies that read them.
   alignas(GrowingBuffer) unsigned char bufStorage[sizeof(GrowingBuffer)];
   alignas(OpenAddressingMultiMap) unsigned char viewStorage[sizeof(OpenAddressingMultiMap)];
   GrowingBuffer* bufCPU = reinterpret_cast<GrowingBuffer*>(bufStorage);
   OpenAddressingMultiMap* viewCPU = reinterpret_cast<OpenAddressingMultiMap*>(viewStorage);
   CHECK_CUDA_ERROR(cudaMemcpy(bufCPU, buffer, sizeof(GrowingBuffer), cudaMemcpyDeviceToHost));

   auto [htAllocSize, htMask] = getHtSizeMaskOA(bufCPU->getValuesPtr()->getLen(), bufCPU->getTypeSize());
   auto toInsert = bufCPU->getValuesPtr()->getLen();
   // A power-of-two table without an overflow area: build and lookup wrap around it.
   uint8_t* htPtrGPU = reinterpret_cast<uint8_t*>(mgpu_query_alloc(htAllocSize));
   CHECK_CUDA_ERROR(cudaMemsetAsync(htPtrGPU, 0, htAllocSize, 0));
   new (viewCPU) OpenAddressingMultiMap(htPtrGPU, htMask, 0);

   // The bloom filter only pays off when probe misses leave L2, so it is built for tables above
   // 1.5x the L2 size (on a card where the table fit in L2 it cost ~25%).
   static const int l2Bytes = [] {
      int bytes = 0;
      CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&bytes, cudaDevAttrL2CacheSize, 0));
      return bytes;
   }();
   static const bool envForceBloom = getenv("LINGODB_OA_FORCE_BLOOM") != nullptr;
   bool enableBloom = static_cast<uint64_t>(htAllocSize) * 2ull > static_cast<uint64_t>(l2Bytes) * 3ull;
   if (forceBloom || envForceBloom) enableBloom = true; // filter_empty_list needs the bloom built
   if (enableBloom) {
      // ~8 bits per key, a power of two between 2^16 and 2^30.
      uint64_t bloomBits = 1ull << 16;
      while (bloomBits < (toInsert * 8ull) && bloomBits < (1ull << 30)) bloomBits <<= 1;
      uint64_t bloomWords = bloomBits >> 6;
      uint64_t* bloomGPU = reinterpret_cast<uint64_t*>(mgpu_query_alloc(bloomWords * sizeof(uint64_t)));
      CHECK_CUDA_ERROR(cudaMemsetAsync(bloomGPU, 0, bloomWords * sizeof(uint64_t), 0));
      viewCPU->bloom = bloomGPU;
      viewCPU->bloomMask = bloomBits - 1;
   } else {
      viewCPU->bloom = nullptr;
      viewCPU->bloomMask = 0;
   }

   OpenAddressingMultiMap* viewGPU{nullptr};
   CHECK_CUDA_ERROR(cudaMallocAsync(&viewGPU, sizeof(OpenAddressingMultiMap), 0));
   mgpu_track_query_alloc(viewGPU);
   CHECK_CUDA_ERROR(cudaMemcpyAsync(viewGPU, viewCPU, sizeof(OpenAddressingMultiMap), cudaMemcpyHostToDevice, 0));
   static const int smCount = [] {
      int n = 0;
      CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 0));
      return n;
   }();
   static const int probeScheme = getenv("LINGODB_OA_PROBE") ? atoi(getenv("LINGODB_OA_PROBE")) : 1;
   static const bool forceLinearBuild = getenv("LINGODB_HT_BUILD_LINEAR") != nullptr;
   // Warp-local join buffers can have thousands of chunks (TPC-H q8/q9), where the linear walk
   // dominates the query. LINGODB_HT_BUILD_LINEAR forces the linear walk.
   if (forceLinearBuild || !useIndexedBufferBuild(bufCPU->getValuesPtr())) {
      KernelLaunchTimer _kt("LIB_buildOpenAddressing", 0);
      buildOpenAddressing<<<smCount, 1024>>>(buffer, viewGPU, probeScheme);
   } else {
      FlexibleBufferLayout layout;
      {
         KernelLaunchTimer _ktp("LIB_buildOA_prefixPrep", 0);
         layout = hostBuildBufferLayout(bufCPU->getValuesPtr());
      }
      KernelLaunchTimer _kt("LIB_buildOpenAddressing", 0);
      buildOpenAddressingIndexed<<<smCount, 1024>>>(buffer, viewGPU, layout, probeScheme);
   }

   // Also reports a failed launch or a fault inside the build kernel.
   CHECK_CUDA_ERROR(cudaStreamSynchronize(0));
   CHECK_CUDA_ERROR(cudaGetLastError());
   return viewGPU;
}
}
