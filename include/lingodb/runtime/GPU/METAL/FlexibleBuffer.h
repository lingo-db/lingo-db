#ifndef LINGODB_RUNTIME_GPU_METAL_FLEXIBLEBUFFER_H
#define LINGODB_RUNTIME_GPU_METAL_FLEXIBLEBUFFER_H
#include "DefinitionHelper.h"
#include "Vector.h"

namespace metalRT {
// A growable array of typeSize-byte elements, stored as a list of chunks allocated from the
// device heap. The host constructs it and reads the chunk list; appends run on the device.
class FlexibleBuffer {
   Vec chunks;
   int32_t totalLen{0}; // elements in all chunks
   int32_t currCapacity{128}; // elements in the next chunk
   int32_t typeSize{0};
   atomic_int lock{0};

   public:
   FlexibleBuffer() METAL_DEVICE {}
   FlexibleBuffer(METAL_DEVICE DeviceHeap* heap, int32_t typeSize, int32_t initialCapacity = 128) : chunks(heap), currCapacity(initialCapacity), typeSize(typeSize) {}

   int32_t getLen() const METAL_DEVICE { return totalLen; }
   int32_t getTypeSize() const METAL_DEVICE { return typeSize; }
   int32_t numChunks() const METAL_DEVICE { return chunks.numElems; }
   METAL_DEVICE Vec& getChunks() METAL_DEVICE { return chunks; }
   METAL_DEVICE atomic_int* getLock() METAL_DEVICE { return &lock; }
   METAL_DEVICE DeviceHeap* heap() METAL_DEVICE { return chunks.heap; }

#ifndef __METAL_VERSION__
   // The sort lowering reads totalLen of a device-resident buffer.
   static constexpr size_t totalLenOffset() { return offsetof(FlexibleBuffer, totalLen); }
#else
   void construct(METAL_DEVICE DeviceHeap* heap, int32_t typeSize, int32_t initialCapacity = 128) METAL_DEVICE;
   int32_t getLen() const coherent(device) METAL_DEVICE { return totalLen; }

   // Appends by one thread at a time: the caller holds a lock, or is the simdgroup leader.
   // Coherent across threadgroups, so the lock may be device-scope.
   METAL_DEVICE uint8_t* insert(int32_t numElems) METAL_DEVICE;
   METAL_DEVICE uint8_t* insertSimdgroupOpportunistic() METAL_DEVICE;
   void merge(METAL_DEVICE FlexibleBuffer* other) METAL_DEVICE;

   // Lock-free appends by the threads of one threadgroup (fragment partitions).
   // Do not mix with insert() on the same buffer.
   METAL_DEVICE uint8_t* insertConcurrent(int32_t numElems) METAL_DEVICE;

   // One chunk sized up front for at most maxElems appends; writers reserve slots by atomically adding
   // to PresizedChunk::count and report their total through addLen (hashtable merge).
   struct PresizedChunk {
      METAL_DEVICE atomic_uint* count;
      METAL_DEVICE uint8_t* data;
   };
   void presizeSingleChunk(int32_t maxElems) METAL_DEVICE;
   PresizedChunk presizedChunk() METAL_DEVICE {
      METAL_DEVICE Buffer& chunk = chunks.back();
      return {reinterpret_cast<METAL_DEVICE atomic_uint*>(&chunk.numElements), chunk.ptr};
   }
   void addLen(int32_t n) METAL_DEVICE { atomic_fetch_add_explicit(reinterpret_cast<METAL_DEVICE atomic_int*>(&totalLen), n, metal::memory_order_relaxed); }

   // Lock-free concatenation of chunk lists, no element copies (kernel-local buffer merge):
   // reserveChunks sizes the chunk list once, then each source appends its chunks.
   void reserveChunks(int32_t maxChunks) METAL_DEVICE { chunks.reserve(maxChunks); }
   void appendChunksLockFree(METAL_DEVICE FlexibleBuffer* other) METAL_DEVICE;

   private:
   int32_t nextChunkCapacity(int32_t capacity, int32_t numElems) const METAL_DEVICE;
   void nextBuffer(int32_t numElems) METAL_DEVICE;
   // Publishes the new chunk before bumping the chunk count, for lock-free readers. Called under `lock`.
   void nextBufferConcurrent(int32_t numElems) METAL_DEVICE;
#endif
};

class FlexibleBufferIterator {
   METAL_DEVICE FlexibleBuffer* parent;
   int32_t start{0};
   int32_t stride{0};
   int32_t chunkIndex{0};
   int32_t localIndex{0};

   METAL_DEVICE uint8_t* currentPointer() {
      if (chunkIndex < parent->getChunks().size()) {
         return &parent->getChunks()[chunkIndex].ptr[static_cast<size_t>(localIndex) * parent->getTypeSize()];
      } else {
         return nullptr;
      }
   }

   public:
   FlexibleBufferIterator(METAL_DEVICE FlexibleBuffer* parent, int32_t start, int32_t stride) : parent(parent), start(start), stride(stride) {}
   METAL_DEVICE uint8_t* initialize() { // Given start, find position across chunks
      int32_t numChunks = parent->getChunks().size();
      int32_t remaining = start;
      METAL_DEVICE uint8_t* res{nullptr};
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

   METAL_DEVICE uint8_t* step() {
      int32_t numChunks = parent->getChunks().size();
      METAL_DEVICE uint8_t* res{nullptr};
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
// linear walk -- which dominates on heavily fragmented buffers (e.g. the simdgroup-local join-build
// buffers that concatenate ~thousands of tiny chunks). Built on the device by prepBufferLayout.
struct FlexibleBufferLayout {
   const METAL_DEVICE int32_t* offsets; // device array, length numChunks + 1
   int32_t numChunks;
   int32_t total() const { return offsets[numChunks]; }
   // largest c in [0, numChunks-1] with offsets[c] <= g (caller guarantees 0 <= g < total())
   int32_t chunkOf(int32_t g) const {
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

// Device-resident handle for the layout above. cudaRT builds its layout on the HOST
// (hostBuildBufferLayout: D2H the chunk descriptors, prefix-sum, H2D the offsets); on Metal that
// would reintroduce exactly the commitAndWait round trip prepOpenAddressing exists to avoid, so
// the prefix sum is computed by a kernel and only this small handle crosses the host boundary --
// the host allocates it zeroed and never reads it. `useIndexed` is decided device-side against
// kIndexedBuildMinChunks, and is 0 when the layout allocation failed, so the consumer falls back
// to the linear iterator.
struct FlexibleBufferLayoutHandle {
   METAL_DEVICE int32_t* offsets;
   int32_t numChunks;
   int32_t useIndexed;
};

// The layout costs one small kernel plus an offsets array; it only pays off once the linear
// iterator's O(numChunks) per-thread descriptor walk would exceed that. Same threshold as
// cudaRT's useIndexedBufferBuild -- below it the buffer is cheap to scan linearly.
METAL_CONSTANT constexpr int32_t kIndexedBuildMinChunks = 256;

// Drop-in replacement for FlexibleBufferIterator (same initialize()/step() contract) that maps each
// strided element index through a FlexibleBufferLayout by binary search -- O(log numChunks) per
// element rather than O(numChunks) per thread. Use for grid-strided full-buffer scans over fragmented
// buffers; the linear FlexibleBufferIterator is fine for small threadgroup/simdgroup-local partition buffers.
class IndexedFlexibleBufferIterator {
   METAL_DEVICE FlexibleBuffer* parent;
   FlexibleBufferLayout layout;
   int32_t typeSize;
   int32_t cur;
   int32_t stride;
   int32_t total;
   METAL_DEVICE uint8_t* at(int32_t g) {
      if (g >= total) return nullptr;
      int32_t c = layout.chunkOf(g);
      int32_t localIndex = g - layout.offsets[c];
      return &parent->getChunks()[c].ptr[static_cast<size_t>(localIndex) * typeSize];
   }

   public:
   IndexedFlexibleBufferIterator(METAL_DEVICE FlexibleBuffer* parent, FlexibleBufferLayout layout, int32_t start, int32_t stride)
      : parent(parent), layout(layout), typeSize(parent->getTypeSize()), cur(start), stride(stride), total(layout.total()) {}
   METAL_DEVICE uint8_t* initialize() { return at(cur); }
   METAL_DEVICE uint8_t* step() {
      cur += stride;
      return at(cur);
   }
};

} // namespace metalRT

#endif //LINGODB_RUNTIME_GPU_METAL_FLEXIBLEBUFFER_H
