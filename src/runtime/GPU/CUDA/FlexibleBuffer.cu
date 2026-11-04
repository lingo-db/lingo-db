#include "lingodb/runtime/GPU/CUDA/FlexibleBuffer.cuh"
#include "lingodb/runtime/GPU/CUDA/Locking.cuh"
#include "lingodb/runtime/GPU/CUDA/DeviceHeap.cuh"

namespace cudaRT {

// --- One writer at a time ---

__device__ uint8_t* FlexibleBuffer::insert(const int32_t numElems) {
   if (chunks.size() == 0 || chunks.back().numElements + numElems > chunks.back().capacity) {
      nextBuffer(numElems);
   }
   Buffer& back = chunks.back();
   const int32_t firstNew = back.numElements;
   back.numElements = firstNew + numElems;
   totalLen += numElems;
   return &back.ptr[static_cast<size_t>(typeSize) * firstNew];
}

// The warp leader appends for all active lanes; each lane gets its own element.
__device__ uint8_t* FlexibleBuffer::insertWarpOpportunistic() {
   const unsigned long long mask{__activemask()};
   const int numWriters{static_cast<int>(__popcll(mask))};
   const int leader{__ffsll(mask) - 1};
   uint8_t* elem{nullptr};
   const int lane{static_cast<int>(threadIdx.x % warpSize)};
   if (lane == leader) {
      // A warp can diverge, so sub-warps share the buffer.
      acquireLockBlock(getLock());
      elem = insert(numWriters);
      relLockBlock(getLock());
   }
   if (numWriters > 1) {
      elem = reinterpret_cast<uint8_t*>(__shfl_sync(mask, (unsigned long long) elem, leader));
      const int laneOffset = __popcll(mask & ((1ULL << lane) - 1));
      elem = &elem[laneOffset * typeSize];
   }
   return elem;
}

__device__ void FlexibleBuffer::merge(FlexibleBuffer* other) {
   chunks.merge(&other->chunks);
   currCapacity = max(currCapacity, other->currCapacity);
   totalLen += other->totalLen;
}

__device__ int32_t FlexibleBuffer::nextChunkCapacity(int32_t capacity, int32_t numElems) const {
   while (capacity < numElems) {
      capacity *= 2;
   }
   // Chunks stop doubling at 4MB, so fine-grained (per-thread/warp) buffers do not waste large blocks.
   if (static_cast<int64_t>(capacity) * typeSize < 4 * 1024 * 1024) {
      capacity *= 2;
   }
   return capacity;
}

__device__ void FlexibleBuffer::nextBuffer(int32_t numElems) {
   currCapacity = nextChunkCapacity(currCapacity, numElems);
   uint8_t* data = reinterpret_cast<uint8_t*>(heapAlloc(static_cast<uint64_t>(currCapacity) * typeSize));
   chunks.push_back(Buffer{0, data, currCapacity});
}

// --- Lock-free appends by the threads of one block ---
// Writers reserve slots in the back chunk by CAS on its element count; `lock` (block scope) is
// only taken to add a chunk. Every chunk carries its own capacity, so a writer never pairs a
// chunk with the capacity of another.

__device__ uint8_t* FlexibleBuffer::insertConcurrent(const int32_t numElems) {
   for (;;) {
      const int32_t numChunks = *reinterpret_cast<volatile int32_t*>(&chunks.numElems);
      if (numChunks == 0) {
         // AMD CDNA: lanes of one wavefront can reach this with the same `lock`, and a plain
         // spinlock deadlocks in lock-step (the winner is parked at reconvergence while the losers
         // spin). Acquire one lane at a time. No-op on NVIDIA.
         LINGODB_WAVE_SERIAL {
            acquireLockBlock(&lock);
            if (chunks.numElems == 0) nextBufferConcurrent(numElems);
            relLockBlock(&lock);
         }
         continue;
      }
      // The fence orders the payLoad load after the count load: pushBackPublished may have moved
      // the descriptors, and the count must not be paired with the old, shorter array.
      __threadfence_block();
      Buffer* back = &(*reinterpret_cast<Buffer* volatile*>(&chunks.payLoad))[numChunks - 1];
      const int32_t firstNew = *reinterpret_cast<volatile int32_t*>(&back->numElements);
      if (firstNew + numElems <= back->capacity) {
         if (atomicCAS_block(&back->numElements, firstNew, firstNew + numElems) == firstNew) {
            atomicAdd_block(&totalLen, numElems);
            return &back->ptr[static_cast<size_t>(typeSize) * static_cast<size_t>(firstNew)];
         }
         continue;
      }
      // The back chunk is full: add one, unless another writer already did.
      LINGODB_WAVE_SERIAL {
         acquireLockBlock(&lock);
         if (chunks.numElems == numChunks) nextBufferConcurrent(numElems);
         relLockBlock(&lock);
      }
   }
}

__device__ void FlexibleBuffer::nextBufferConcurrent(int32_t numElems) {
   currCapacity = nextChunkCapacity(currCapacity, numElems);
   uint8_t* data = reinterpret_cast<uint8_t*>(heapAlloc(static_cast<uint64_t>(currCapacity) * typeSize));
   chunks.pushBackPublished(Buffer{0, data, currCapacity});
}

// --- One presized chunk ---

__device__ void FlexibleBuffer::presizeSingleChunk(int32_t maxElems) {
   const int32_t capacity = max(maxElems, 1);
   chunks.reserve(1);
   uint8_t* data = reinterpret_cast<uint8_t*>(heapAlloc(static_cast<uint64_t>(capacity) * typeSize));
   chunks.push_back(Buffer{0, data, capacity});
   currCapacity = capacity;
   totalLen = 0;
}

__device__ uint8_t* FlexibleBuffer::insertLockFree() {
   // Warp-aggregated: one atomicAdd per active-lane group instead of one per lane. Both counters
   // are bumped once per insert by the same co-active lanes, so numElements (which hands out the
   // distinct slot) and totalLen aggregate over the same group. See warpAggAtomicAdd* in Locking.cuh.
   const int32_t idx = warpAggAtomicAddI32(&chunks.back().numElements);
   warpAggAtomicAddCountI32(&totalLen);
   return &chunks.back().ptr[static_cast<size_t>(typeSize) * idx];
}

// --- Concatenating chunk lists, lock-free ---

// A source whose chunks do not fit the reservation traps (Vec::appendLockFree).
__device__ void FlexibleBuffer::appendChunksLockFree(FlexibleBuffer* other) {
   if (!other->chunks.numElems || !chunks.appendLockFree(other->chunks)) return;
   atomicAdd(&totalLen, other->totalLen);
}

// --- Debugging and teardown ---

__device__ __attribute__((noinline)) void FlexibleBuffer::destroy() { // Support at most one thread block!
   for (int32_t i = threadIdx.x; i < chunks.size(); i += blockDim.x) {
      if (chunks[i].ptr) {
         freeHeapPtr(chunks[i].ptr);
      }
   }
   __syncthreads(); // "Global" sync
   if (threadIdx.x == 0) {
      chunks.destroy();
   }
}

__device__ void FlexibleBuffer::printMetaInfo(void (*printEntry)(uint8_t*)) {
   printf("--------------------FlexibleBuffer [%p]--------------------\n", this);
   printf("totalLen=%d, currCapacity=%d, typeSize=%d, numChunks=%d\n", totalLen, currCapacity, typeSize, chunks.size());
   for (int i = 0; i < chunks.size(); i++) {
      printf("-  Chunk %d has %d elements\n", i, chunks[i].numElements);
      if (printEntry) {
         for (int elIdx = 0; elIdx < chunks[i].numElements; elIdx++) {
            printEntry(&chunks[i].ptr[elIdx * typeSize]);
            printf("\n");
         }
      }
   }
   printf("-----------------------------------------------------------\n");
}

}
