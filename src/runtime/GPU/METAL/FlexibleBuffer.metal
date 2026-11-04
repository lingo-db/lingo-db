#include "lingodb/runtime/GPU/METAL/FlexibleBuffer.h"
#include "lingodb/runtime/GPU/METAL/locking.h"
#include "lingodb/runtime/GPU/METAL/DeviceAccess.h"
#include "lingodb/runtime/GPU/METAL/GrowingBuffer.h"
#include <metal_integer>
#include <metal_simdgroup>

using namespace metal;

namespace metalRT {

void FlexibleBuffer::construct(device DeviceHeap* heap, int32_t typeSize, int32_t initialCapacity) device {
   chunks = Vec(heap);
   totalLen = 0;
   this->typeSize = typeSize;
   currCapacity = initialCapacity;
   atomic_store_explicit(&lock, 0, memory_order_relaxed);
}

// --- One writer at a time ---
// The writer may hold a device-scope lock, so the next writer can come from another threadgroup.
// Plain device accesses are only coherent within a threadgroup -- the lock's fences order
// visibility but do not change which cache tier a plain load hits -- so the fields are accessed
// through coherent pointers. Without them, a writer read a stale chunk count / capacity /
// totalLen: rows were lost (TPC-DS q98: a result column with 506 of 2554 rows), string offsets
// overlapped, and a stale chunk index overwrote a live chunk.

device uint8_t* FlexibleBuffer::insert(const int32_t numElems) device {
   coherent(device) device Vec* chunkList = coherentPtr(&chunks);
   coherent(device) device Buffer* back = chunkList->numElems ? coherentPtr(&chunkList->payLoad[chunkList->numElems - 1]) : nullptr;
   if (!back || back->numElements + numElems > back->capacity) {
      nextBuffer(numElems);
      back = coherentPtr(&chunkList->payLoad[chunkList->numElems - 1]);
   }
   const int32_t firstNew = back->numElements;
   back->numElements = firstNew + numElems;
   *coherentPtr(&totalLen) += numElems;
   return &back->ptr[static_cast<size_t>(typeSize) * firstNew];
}

// The simdgroup leader appends for all active lanes; each lane gets its own element.
device uint8_t* FlexibleBuffer::insertSimdgroupOpportunistic() device {
   const int numWriters = simd_sum(1);
   device uint8_t* elem = nullptr;
   if (simd_is_first()) {
      // A simdgroup can diverge, so sub-simdgroups share the buffer.
      acquire_lock_threadgroup(&lock);
      elem = insert(numWriters);
      release_lock_threadgroup(&lock);
   }
   simdgroup_barrier(mem_flags::mem_none);
   if (numWriters > 1) {
      elem = simdBroadcastFirst(elem) + simd_prefix_exclusive_sum(1) * typeSize;
   }
   return elem;
}

void FlexibleBuffer::merge(device FlexibleBuffer* other) device {
   coherent(device) device FlexibleBuffer* self = coherentPtr(this);
   coherent(device) device FlexibleBuffer* src = coherentPtr(other);
   self->chunks.merge(&src->chunks);
   self->currCapacity = max(self->currCapacity, src->currCapacity);
   self->totalLen += src->totalLen;
}

int32_t FlexibleBuffer::nextChunkCapacity(int32_t capacity, int32_t numElems) const device {
   while (capacity < numElems) {
      capacity *= 2;
   }
   // Chunks stop doubling at 4MB, so fine-grained (per-thread/simdgroup) buffers do not waste large blocks.
   if (static_cast<int64_t>(capacity) * typeSize < 4 * 1024 * 1024) {
      capacity *= 2;
   }
   return capacity;
}

void FlexibleBuffer::nextBuffer(int32_t numElems) device {
   coherent(device) device int32_t* nextCapacity = coherentPtr(&currCapacity);
   const int32_t capacity = nextChunkCapacity(*nextCapacity, numElems);
   *nextCapacity = capacity;
   device uint8_t* data = reinterpret_cast<device uint8_t*>(heapAlloc(chunks.heap, static_cast<uint64_t>(capacity) * typeSize));
   coherentPtr(&chunks)->push_back(Buffer{0, data, capacity});
}

// --- Lock-free appends by the threads of one threadgroup ---
// Writers reserve slots in the back chunk by CAS on its element count; `lock` (threadgroup scope) is
// only taken to add a chunk. Every chunk carries its own capacity, so a writer never pairs a
// chunk with the capacity of another.

device uint8_t* FlexibleBuffer::insertConcurrent(const int32_t numElems) device {
   for (;;) {
      const int32_t numChunks = *reinterpret_cast<volatile device int32_t*>(&chunks.numElems);
      if (numChunks == 0) {
         acquire_lock_threadgroup(&lock);
         if (chunks.numElems == 0) nextBufferConcurrent(numElems);
         release_lock_threadgroup(&lock);
         continue;
      }
      // The fence orders the payLoad load after the count load: pushBackPublished may have moved
      // the descriptors, and the count must not be paired with the old, shorter array.
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_threadgroup);
      device Buffer* back = &chunks.payLoad[numChunks - 1];
      int32_t firstNew = *reinterpret_cast<volatile device int32_t*>(&back->numElements);
      if (firstNew + numElems <= back->capacity) {
         if (atomic_compare_exchange_weak_explicit(asAtomic(&back->numElements), &firstNew, firstNew + numElems, memory_order_relaxed, memory_order_relaxed)) {
            atomic_fetch_add_explicit(asAtomic(&totalLen), numElems, memory_order_relaxed);
            return &back->ptr[static_cast<size_t>(typeSize) * static_cast<size_t>(firstNew)];
         }
         continue;
      }
      // The back chunk is full: add one, unless another writer already did.
      acquire_lock_threadgroup(&lock);
      if (chunks.numElems == numChunks) nextBufferConcurrent(numElems);
      release_lock_threadgroup(&lock);
   }
}

void FlexibleBuffer::nextBufferConcurrent(int32_t numElems) device {
   currCapacity = nextChunkCapacity(currCapacity, numElems);
   device uint8_t* data = reinterpret_cast<device uint8_t*>(heapAlloc(chunks.heap, static_cast<uint64_t>(currCapacity) * typeSize));
   chunks.pushBackPublished(Buffer{0, data, currCapacity});
}

// --- One presized chunk ---

void FlexibleBuffer::presizeSingleChunk(int32_t maxElems) device {
   const int32_t capacity = max(maxElems, 1);
   chunks.reserve(1);
   device uint8_t* data = reinterpret_cast<device uint8_t*>(heapAlloc(chunks.heap, static_cast<uint64_t>(capacity) * typeSize));
   coherentPtr(&chunks)->push_back(Buffer{0, data, capacity});
   currCapacity = capacity;
   totalLen = 0;
}

// --- Concatenating chunk lists, lock-free ---

// A source whose chunks do not fit the reservation cannot be appended: Metal has no trap, so the
// host fails the query on kFaultRowsLost instead (cudaRT traps).
void FlexibleBuffer::appendChunksLockFree(device FlexibleBuffer* other) device {
   if (!other->chunks.numElems) return;
   if (!chunks.appendLockFree(other->chunks)) {
      atomic_fetch_or_explicit(&chunks.heap->faults, kFaultRowsLost, memory_order_relaxed);
      return;
   }
   atomic_fetch_add_explicit(asAtomic(&totalLen), other->totalLen, memory_order_relaxed);
}

// --- Prefix-sum layout for the indexed iterator ---

// Threadgroup tile size for prepBufferLayout's scan; must be >= the dispatched threadgroup size.
constant constexpr int32_t kLayoutScanTile = 1024;

// Build the prefix-sum layout the indexed build iterator needs (see
// FlexibleBufferLayout/FlexibleBufferLayoutHandle). ONE threadgroup, dispatched before
// buildOpenAddressing in the same command buffer; cudaRT does this work on the host
// (hostBuildBufferLayout), which on Metal would mean a commitAndWait per hashtable build.
//
// Writes handle->useIndexed = 0 for a buffer with few chunks (the linear iterator is cheaper
// than this kernel plus the offsets array) or if the heap allocation fails, and the build kernel
// then takes the linear path -- so this kernel is a pure optimization and never a correctness
// dependency.
kernel void prepBufferLayout(
   device void* bufferArg [[buffer(0)]],
   device void* layoutArg [[buffer(1)]],
   device void* heapArg [[buffer(2)]],
   uint3 threadIdxIn [[thread_position_in_threadgroup]],
   uint3 blockDimIn [[threads_per_threadgroup]]) {
   device GrowingBuffer* buffer = reinterpret_cast<device GrowingBuffer*>(bufferArg);
   device FlexibleBufferLayoutHandle* handle = reinterpret_cast<device FlexibleBufferLayoutHandle*>(layoutArg);
   device DeviceHeap* heap = reinterpret_cast<device DeviceHeap*>(heapArg);
   device FlexibleBuffer* fb = buffer->getValuesPtr();
   const int32_t tid = static_cast<int32_t>(threadIdxIn.x);
   const int32_t nThreads = static_cast<int32_t>(blockDimIn.x);
   const int32_t numChunks = fb->getChunks().size();

   threadgroup uint64_t s_offsets;
   if (tid == 0) {
      handle->numChunks = numChunks;
      handle->offsets = nullptr;
      handle->useIndexed = 0;
      s_offsets = 0ull;
      if (numChunks >= kIndexedBuildMinChunks) {
         device int32_t* offsets = reinterpret_cast<device int32_t*>(
            heapAlloc(heap, static_cast<size_t>(numChunks + 1) * sizeof(int32_t)));
         if (offsets) {
            offsets[0] = 0;
            handle->offsets = offsets;
            handle->useIndexed = 1;
            s_offsets = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(offsets));
         }
      }
   }
   threadgroup_barrier(mem_flags::mem_threadgroup);
   device int32_t* offsets = reinterpret_cast<device int32_t*>(static_cast<uintptr_t>(s_offsets));
   if (!offsets) return;

   // Tiled inclusive scan of the chunk lengths (Hillis-Steele within a tile, running base
   // carried across tiles). Threads past the end contribute 0, so the last tile needs no
   // special case and tile[nThreads-1] is always the tile's full sum.
   threadgroup int32_t tile[kLayoutScanTile];
   int32_t base = 0;
   for (int32_t tileStart = 0; tileStart < numChunks; tileStart += nThreads) {
      const int32_t i = tileStart + tid;
      tile[tid] = (i < numChunks) ? fb->getChunks()[i].numElements : 0;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int32_t d = 1; d < nThreads; d <<= 1) {
         const int32_t add = (tid >= d) ? tile[tid - d] : 0;
         threadgroup_barrier(mem_flags::mem_threadgroup);
         tile[tid] += add;
         threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (i < numChunks) offsets[i + 1] = base + tile[tid];
      base += tile[nThreads - 1];
      threadgroup_barrier(mem_flags::mem_threadgroup); // tile[] is reused by the next tile
   }
}

}
