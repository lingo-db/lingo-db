#include "lingodb/runtime/GPU/CUDA/LazyJoinHashtable.cuh"
#include "lingodb/runtime/GPU/CUDA/helpers.cuh"
#include "lingodb/runtime/GPU/CUDA/QueryAlloc.h"
#include "lingodb/runtime/GPU/CUDA/CudaUtils.cuh"
#include <cstdio>
namespace cudaRT {

__device__ void HashIndexedView::printMetaInfo() {
   printf("--------------------HashIndexedView [%p]--------------------\n", this);
   int32_t totalEntries{0};
   int32_t chainedEntries{0};
   printf("htMask= %lu, ht**=%p\n", htMask, ht);
   for (int32_t i = 0; i < htMask + 1; i++) {
      if (ht[i]) {
         auto htEntry = untag(ht[i]);
         printf("[HT SLOT %d]: ht[i] = %p : {next = %p, hash = %lu}\n", i, htEntry, untag(htEntry->next), htEntry->hashValue);
         Entry* cur = untag(htEntry->next);
         totalEntries++;
         while (cur) {
            printf("[HT SLOT %d chain]: current %p : {next = %p, hash = %lu}\n", i, cur, untag(cur->next), cur->hashValue);
            cur = untag(cur->next);
            chainedEntries++;
            totalEntries++;
         }
      } else {
         printf("[HT SLOT %d]: %p \n", i, ht[i]);
      }
   }
   printf("Total valid entries: %d, out of them %d are not directly accessible via ht directory\n", totalEntries, chainedEntries);
   printf("-----------------------------------------------------------\n");
}

// Pushes the entry onto its bucket's list: retries until no other insert changed the head between
// reading it and swapping it.
__device__ __forceinline__ void hivInsertOne(HashIndexedView::Entry* entry, HashIndexedView::Entry** ht, uint64_t mask) {
   const uint64_t hash = entry->hashValue;
   HashIndexedView::Entry** bucket = &ht[hash & mask];
   HashIndexedView::Entry* head = *bucket;
   for (;;) {
      entry->next = untag(head);
      HashIndexedView::Entry* tagged = tag(entry, head, hash);
      auto* exchanged = reinterpret_cast<HashIndexedView::Entry*>(atomicCAS(reinterpret_cast<unsigned long long*>(bucket), reinterpret_cast<unsigned long long>(head), reinterpret_cast<unsigned long long>(tagged)));
      if (exchanged == head) break;
      head = exchanged; // the head another insert published
   }
}

template <class Iter>
__device__ __forceinline__ void hivBuild(Iter it, HashIndexedView* view) {
   const uint64_t mask{view->htMask};
   HashIndexedView::Entry** ht{view->ht};
   for (auto* entry = (HashIndexedView::Entry*) it.initialize(); entry; entry = (HashIndexedView::Entry*) it.step()) {
      hivInsertOne(entry, ht, mask);
   }
}

// Walks the chunk list linearly: O(numChunks) per thread, cheap for a few chunks.
__global__ void build(GrowingBuffer* buffer, HashIndexedView* view) {
   const int globalTID = blockDim.x * blockIdx.x + threadIdx.x;
   const int numThreadsTotal = blockDim.x * gridDim.x;
   hivBuild(FlexibleBufferIterator(buffer->getValuesPtr(), globalTID, numThreadsTotal), view);
}

// Finds each element's chunk by binary search over the prefix-sum layout: O(log numChunks).
__global__ void buildIndexed(GrowingBuffer* buffer, HashIndexedView* view, FlexibleBufferLayout layout) {
   const int globalTID = blockDim.x * blockIdx.x + threadIdx.x;
   const int numThreadsTotal = blockDim.x * gridDim.x;
   hivBuild(IndexedFlexibleBufferIterator(buffer->getValuesPtr(), layout, globalTID, numThreadsTotal), view);
}

// The build runs on stream 0 and is synchronized before returning, like all host-side runtime work;
// `stream` (the query's kernel stream) is idle meanwhile, the lowering waits after every launch.
extern "C" HashIndexedView* buildHashIndexedView(GrowingBuffer* buffer, uint8_t* stream) {
   cudaGetLastError(); // an error pending from earlier calls is not this build's
   // Host copies of the buffer header (for its length) and of the view. On the stack: the
   // cudaStreamSynchronize at the end finishes the async copy that reads the view.
   alignas(GrowingBuffer) unsigned char bufStorage[sizeof(GrowingBuffer)];
   alignas(HashIndexedView) unsigned char viewStorage[sizeof(HashIndexedView)];
   GrowingBuffer* bufCPU = reinterpret_cast<GrowingBuffer*>(bufStorage);
   HashIndexedView* viewCPU = reinterpret_cast<HashIndexedView*>(viewStorage);
   CHECK_CUDA_ERROR(cudaMemcpy(bufCPU, buffer, sizeof(GrowingBuffer), cudaMemcpyDeviceToHost));

   // Empty buckets are null.
   auto [htAllocSize, htMask] = getHtSizeMask(bufCPU->getValuesPtr()->getLen(), sizeof(uint8_t*));
   uint8_t* htPtrGPU = reinterpret_cast<uint8_t*>(mgpu_query_alloc(htAllocSize));
   CHECK_CUDA_ERROR(cudaMemsetAsync(htPtrGPU, 0, htAllocSize, 0));
   new (viewCPU) HashIndexedView(htPtrGPU, htMask);

   HashIndexedView* viewGPU{nullptr};
   CHECK_CUDA_ERROR(cudaMallocAsync(&viewGPU, sizeof(HashIndexedView), 0));
   mgpu_track_query_alloc(viewGPU);
   CHECK_CUDA_ERROR(cudaMemcpyAsync(viewGPU, viewCPU, sizeof(HashIndexedView), cudaMemcpyHostToDevice, 0));

   // As the open-addressing multimap build: LINGODB_HT_BUILD_LINEAR forces the linear walk.
   static const bool forceLinearBuild = getenv("LINGODB_HT_BUILD_LINEAR") != nullptr;
   if (forceLinearBuild || !useIndexedBufferBuild(bufCPU->getValuesPtr())) {
      KernelLaunchTimer _kt("LIB_hashIndexedViewBuild", 0);
      build<<<30, 256>>>(buffer, viewGPU);
   } else {
      FlexibleBufferLayout layout;
      {
         KernelLaunchTimer _ktp("LIB_hivBuild_prefixPrep", 0);
         layout = hostBuildBufferLayout(bufCPU->getValuesPtr());
      }
      KernelLaunchTimer _kt("LIB_hashIndexedViewBuild", 0);
      buildIndexed<<<30, 256>>>(buffer, viewGPU, layout);
   }

   // Also reports a failed launch or a fault inside the build kernel.
   CHECK_CUDA_ERROR(cudaStreamSynchronize(0));
   CHECK_CUDA_ERROR(cudaGetLastError());
   return viewGPU;
}
}
