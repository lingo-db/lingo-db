#include "lingodb/runtime/GPU/CUDA/GpuHeap.cuh"
#include "lingodb/runtime/GPU/CUDA/DeviceHeap.cuh" // heapAlloc (bump allocator)
#include "lingodb/runtime/GPU/CUDA/CudaUtils.cuh"
#include "lingodb/runtime/GPU/CUDA/QueryAlloc.h"
#include "lingodb/runtime/GPU/CUDA/Sort.cuh"
#include "lingodb/runtime/GPU/gpu_rt_compat.h"

using cudaRT::RowCmpFn;
using cudaRT::TopKGather;
using cudaRT::TopKHeap;

namespace cudaRT {
__device__ void TopKHeap::construct(uint32_t maxElements, uint32_t typeSize) {
   this->typeSize = typeSize;
   this->maxElements = maxElements;
   currElements = 0;
   lock = 0;
   data = reinterpret_cast<uint8_t*>(heapAlloc(static_cast<uint64_t>(maxElements + 1) * typeSize));
   capacity = maxElements;
}


__device__ void TopKGather::append(TopKHeap* heap) {
   const uint32_t n = heap->currElements;
   if (n == 0) return;
   const uint32_t first = atomicAdd(&count, n);
   uint8_t* to = &rows[static_cast<uint64_t>(first) * typeSize];
   const uint8_t* from = heap->row(1);
   const uint64_t bytes = static_cast<uint64_t>(n) * typeSize;
   cudaRT::copyBytes(to, from, bytes);
}
} // namespace cudaRT

// --- Step 1: the warp-local heaps ---

extern "C" __device__ void _mlir_ciface_HeapConstruct(uint8_t* heapPtr, uint32_t maxElements, uint32_t typeSize) {
   reinterpret_cast<TopKHeap*>(heapPtr)->construct(maxElements, typeSize);
}

extern "C" __device__ void _mlir_ciface_HeapInsert(uint8_t* heapPtr, uint8_t* row, RowCmpFn cmpFn, uint8_t* threshold, int32_t* haveThreshold) {
   reinterpret_cast<TopKHeap*>(heapPtr)->insertCached(cmpFn, row, threshold, haveThreshold);
}

// Not called: the merge gathers instead (HeapAppendToGlobal).
extern "C" __device__ void _mlir_ciface_HeapMergeIntoLeft(uint8_t* dst, uint8_t* src, RowCmpFn cmpFn) {
   reinterpret_cast<TopKHeap*>(dst)->mergeInto(cmpFn, reinterpret_cast<TopKHeap*>(src));
}

// Not called: heap-sorts the kept rows in place and returns their count.
extern "C" __device__ uint32_t _mlir_ciface_HeapSort(uint8_t* heapPtr, RowCmpFn cmpFn) {
   return reinterpret_cast<TopKHeap*>(heapPtr)->sortInto(cmpFn);
}

// Not called: the i-th (0-based) kept row.
extern "C" __device__ uint8_t* _mlir_ciface_HeapElementAt(uint8_t* heapPtr, uint32_t i) {
   return reinterpret_cast<TopKHeap*>(heapPtr)->row(i + 1);
}

// --- Step 2: the gather ---

extern "C" __device__ void _mlir_ciface_HeapAppendToGlobal(uint8_t* gatherPtr, uint8_t* heapPtr) {
   reinterpret_cast<TopKGather*>(gatherPtr)->append(reinterpret_cast<TopKHeap*>(heapPtr));
}

// --- Step 3: the read-out ---

// The gathered rows sorted into a new buffer by the cooperative row sort. Every thread of the
// cooperative launch calls it.
extern "C" __device__ uint8_t* _mlir_ciface_HeapSortToBufferCoop(uint8_t* gatherPtr, RowCmpFn cmpFn) {
   auto* gather = reinterpret_cast<TopKGather*>(gatherPtr);
   return sortFlatRowsCoop(gather->rows, gather->count, gather->typeSize, cmpFn);
}

extern "C" __device__ uint32_t _mlir_ciface_HeapCount(uint8_t* gatherPtr) {
   return reinterpret_cast<TopKGather*>(gatherPtr)->count;
}

// --- host side ---

extern "C" uint8_t* gpuHeapCreateGlobal(uint32_t maxElements, uint32_t typeSize, uint32_t capacity) {
   // The rows go to the BumpAllocator arena (a plain cudaMalloc would synchronize the device), the
   // small struct to the async pool.
   uint8_t* rowsDevice = reinterpret_cast<uint8_t*>(mgpu_query_alloc(static_cast<size_t>(capacity) * typeSize));
   uint8_t* gatherDevice = nullptr;
   CHECK_CUDA_ERROR(cudaMallocAsync(&gatherDevice, sizeof(TopKGather), 0));
   mgpu_track_query_alloc(gatherDevice);
   TopKGather init{typeSize, maxElements, 0, capacity, rowsDevice};
   CHECK_CUDA_ERROR(cudaMemcpy(gatherDevice, &init, sizeof(TopKGather), cudaMemcpyHostToDevice));
   return gatherDevice;
}
