#ifndef LINGODB_RUNTIME_GPU_CUDA_FLEXIBLEBUFFER_CUH
#define LINGODB_RUNTIME_GPU_CUDA_FLEXIBLEBUFFER_CUH
#include "DefinitionHelper.cuh"
#include "Vector.cuh"

#include <cstddef>
#include <stdio.h>

namespace cudaRT {
// A growable array of typeSize-byte elements, stored as a list of chunks allocated from the
// device heap. The host constructs it and reads the chunk list; appends run on the device.
class FlexibleBuffer {
   Vec chunks;
   int32_t totalLen{0}; // elements in all chunks
   int32_t currCapacity{128}; // elements in the next chunk
   int32_t typeSize{0};
   int32_t lock{0};

   public:
   CUDA_DEVICE FlexibleBuffer() {}
   // Inline, so the host placement-new in DeviceRTWrapper does not instantiate Vec's device-only
   // destructor.
   CUDA_HOST_DEVICE FlexibleBuffer(int32_t typeSize, int32_t initialCapacity = 128) : currCapacity(initialCapacity), typeSize(typeSize) {}
   CUDA_DEVICE ~FlexibleBuffer() {}

   CUDA_HOST_DEVICE int32_t getLen() const { return totalLen; }
   CUDA_HOST_DEVICE int32_t getTypeSize() const { return typeSize; }
   CUDA_HOST_DEVICE int32_t numChunks() const { return chunks.numElems; }
   CUDA_HOST_DEVICE Vec& getChunks() { return chunks; }
   CUDA_DEVICE int32_t* getLock() { return &lock; }
   // The sort lowering reads totalLen of a device-resident buffer.
   static constexpr size_t totalLenOffset() { return offsetof(FlexibleBuffer, totalLen); }

   // Appends by one thread at a time: the caller holds `lock`, or is the warp leader.
   CUDA_DEVICE uint8_t* insert(int32_t numElems);
   CUDA_DEVICE uint8_t* insertWarpOpportunistic();
   CUDA_DEVICE void merge(FlexibleBuffer* other);

   // Lock-free appends by the threads of one block (fragment partitions).
   // Do not mix with insert() on the same buffer.
   CUDA_DEVICE uint8_t* insertConcurrent(int32_t numElems);

   // One chunk sized up front for at most maxElems appends; insertLockFree reserves a slot with
   // one warp-aggregated atomic (hashtable merge).
   CUDA_DEVICE void presizeSingleChunk(int32_t maxElems);
   CUDA_DEVICE uint8_t* insertLockFree();

   // Lock-free concatenation of chunk lists, no element copies (kernel-local buffer merge):
   // reserveChunks sizes the chunk list once, then each source appends its chunks.
   CUDA_DEVICE void reserveChunks(int32_t maxChunks) { chunks.reserve(maxChunks); }
   CUDA_DEVICE void appendChunksLockFree(FlexibleBuffer* other);

   CUDA_DEVICE void destroy();
   CUDA_DEVICE void printMetaInfo(void (*printEntry)(uint8_t*) = nullptr);

   private:
   CUDA_DEVICE int32_t nextChunkCapacity(int32_t capacity, int32_t numElems) const;
   CUDA_DEVICE void nextBuffer(int32_t numElems);
   // Publishes the new chunk before bumping the chunk count, for lock-free readers. Called under `lock`.
   CUDA_DEVICE void nextBufferConcurrent(int32_t numElems);
};

class FlexibleBufferIterator {
   FlexibleBuffer* parent;
   int32_t start{0};
   int32_t stride{0};
   int32_t chunkIndex{0};
   int32_t localIndex{0};

   CUDA_DEVICE uint8_t* currentPointer() {
      if (chunkIndex < parent->getChunks().size()) {
         return &parent->getChunks()[chunkIndex].ptr[static_cast<size_t>(localIndex) * parent->getTypeSize()];
      } else {
         return nullptr;
      }
   }

   public:
   CUDA_DEVICE FlexibleBufferIterator(FlexibleBuffer* parent, int32_t start, int32_t stride) : parent(parent), start(start), stride(stride) {}
   CUDA_DEVICE uint8_t* initialize() { // Given start, find position across chunks
      int32_t numChunks = parent->getChunks().size();
      int32_t remaining = start;
      uint8_t* res{nullptr};
      for (chunkIndex = 0; chunkIndex < numChunks; ++chunkIndex) {
         if (remaining < parent->getChunks()[chunkIndex].numElements) {
            localIndex = remaining;
            res = currentPointer();
            break;
         }
         remaining -= parent->getChunks()[chunkIndex].numElements;
      }
      return res;
   }

   CUDA_DEVICE uint8_t* step() {
      int32_t numChunks = parent->getChunks().size();
      uint8_t* res{nullptr};
      if (chunkIndex < numChunks) {
         localIndex += stride;
         while (chunkIndex < numChunks && localIndex >= parent->getChunks()[chunkIndex].numElements) {
            localIndex -= parent->getChunks()[chunkIndex].numElements;
            chunkIndex++;
         }
         res = currentPointer();
      }
      return res;
   }
};

// A flattened view of a FlexibleBuffer's chunk layout: a prefix-sum of chunk lengths
// (offsets[i] = number of elements in chunks [0, i), offsets[numChunks] = total). Built ONCE per
// buffer and shared by all threads, it turns the element-index -> (chunk, local) mapping into an
// O(log numChunks) binary search instead of the FlexibleBufferIterator's O(numChunks) per-thread
// linear walk -- which dominates on heavily fragmented buffers (e.g. the warp-local join-build
// buffers that concatenate ~thousands of tiny chunks). Build with hostBuildBufferLayout (helpers.cuh).
struct FlexibleBufferLayout {
   const int32_t* offsets; // device array, length numChunks + 1
   int32_t numChunks;
   CUDA_DEVICE int32_t total() const { return offsets[numChunks]; }
   // largest c in [0, numChunks-1] with offsets[c] <= g (caller guarantees 0 <= g < total())
   CUDA_DEVICE int32_t chunkOf(int32_t g) const {
      int32_t lo = 0, hi = numChunks;
      while (lo < hi) {
         int32_t mid = (lo + hi + 1) >> 1;
         if (offsets[mid] <= g)
            lo = mid;
         else
            hi = mid - 1;
      }
      return lo;
   }
};

// Drop-in replacement for FlexibleBufferIterator (same initialize()/step() contract) that maps each
// strided element index through a FlexibleBufferLayout by binary search -- O(log numChunks) per
// element rather than O(numChunks) per thread. Use for grid-strided full-buffer scans over fragmented
// buffers; the linear FlexibleBufferIterator is fine for small block/warp-local partition buffers.
class IndexedFlexibleBufferIterator {
   FlexibleBuffer* parent;
   FlexibleBufferLayout layout;
   int32_t typeSize;
   int32_t cur;
   int32_t stride;
   int32_t total;
   CUDA_DEVICE uint8_t* at(int32_t g) {
      if (g >= total) return nullptr;
      int32_t c = layout.chunkOf(g);
      int32_t localIndex = g - layout.offsets[c];
      return &parent->getChunks()[c].ptr[static_cast<size_t>(localIndex) * typeSize];
   }

   public:
   CUDA_DEVICE IndexedFlexibleBufferIterator(FlexibleBuffer* parent, FlexibleBufferLayout layout, int32_t start, int32_t stride)
      : parent(parent), layout(layout), typeSize(parent->getTypeSize()), cur(start), stride(stride), total(layout.total()) {}
   CUDA_DEVICE uint8_t* initialize() { return at(cur); }
   CUDA_DEVICE uint8_t* step() {
      cur += stride;
      return at(cur);
   }
};

} // namespace cudaRT

#endif //LINGODB_RUNTIME_GPU_CUDA_FLEXIBLEBUFFER_CUH
