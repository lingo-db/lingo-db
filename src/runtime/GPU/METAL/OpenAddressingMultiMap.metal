#include "lingodb/runtime/GPU/METAL/OpenAddressingMultiMap.h"
#include "lingodb/runtime/GPU/METAL/DeviceHeap.h"
#include "lingodb/runtime/GPU/METAL/FlexibleBuffer.h"

#include <metal_atomic>

using namespace metal;

namespace metalRT {

// Sizes and allocates the table on the device, so the host never waits to read the buffer's
// length. Load factor <= 0.5. Single thread; ordered before zeroOpenAddressing and
// buildOpenAddressing by encode order.
kernel void prepOpenAddressing(
    device void* bufferArg [[buffer(0)]],
    device void* viewArg [[buffer(1)]],
    device void* heapArg [[buffer(2)]],
    constant uint64_t& bloomThresholdBytes [[buffer(3)]]) {
    device GrowingBuffer* buffer = reinterpret_cast<device GrowingBuffer*>(bufferArg);
    device OpenAddressingMultiMap* view = reinterpret_cast<device OpenAddressingMultiMap*>(viewArg);
    device DeviceHeap* heap = reinterpret_cast<device DeviceHeap*>(heapArg);
    const int32_t typeSize = buffer->getValuesPtr()->getTypeSize();
    const uint64_t numElements = static_cast<uint64_t>(buffer->getValuesPtr()->getLen());
    uint64_t slots = 1;
    while (slots < numElements * 2) slots <<= 1;
    const uint64_t htBytes = slots * static_cast<uint64_t>(typeSize);
    view->ht = reinterpret_cast<device OpenAddressingMultiMap::Entry*>(heapAlloc(heap, htBytes));
    view->htMask = static_cast<uint32_t>(slots - 1);
    view->maxOverflow = 0;
    view->htSize = slots;
    view->bytes = htBytes;
    // The bloom filter only pays off when probe misses leave the cache, so it is built for tables
    // above bloomThresholdBytes (UINT64_MAX disables it, 0 forces it). ~8 bits per key, a power
    // of two between 2^16 and 2^30.
    if (htBytes > bloomThresholdBytes) {
        uint64_t bloomBits = 1ull << 16;
        while (bloomBits < (numElements * 8ull) && bloomBits < (1ull << 30)) bloomBits <<= 1;
        view->bloom = reinterpret_cast<device uint64_t*>(heapAlloc(heap, bloomBits >> 3));
        view->bloomMask = bloomBits - 1;
    } else {
        view->bloom = nullptr;
        view->bloomMask = 0;
    }
}

static void zeroBytes(device uint8_t* ptr, uint64_t numBytes, uint32_t tid, uint32_t stride) {
    device uint32_t* words = reinterpret_cast<device uint32_t*>(ptr);
    const uint64_t numWords = numBytes / 4;
    for (uint64_t i = tid; i < numWords; i += stride) words[i] = 0;
    if (tid == 0) {
        for (uint64_t b = numWords * 4; b < numBytes; ++b) ptr[b] = 0;
    }
}

// The device heap is not zeroed between queries.
kernel void zeroOpenAddressing(
    device void* viewArg [[buffer(0)]],
    uint3 globalTID [[thread_position_in_grid]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]) {
    device OpenAddressingMultiMap* view = reinterpret_cast<device OpenAddressingMultiMap*>(viewArg);
    const uint32_t stride = blockDim.x * gridDim.x;
    zeroBytes(reinterpret_cast<device uint8_t*>(view->ht), view->bytes, globalTID.x, stride);
    if (view->bloom) {
        zeroBytes(reinterpret_cast<device uint8_t*>(view->bloom), (view->bloomMask + 1) / 8, globalTID.x, stride);
    }
}

// Entries and slots are 8-byte aligned: the payload after the hash is copied as 64-bit words.
static void copyPayload(device uint8_t* slot, device const OpenAddressingMultiMap::Entry* entry, int32_t typeSize) {
    const int32_t payload = typeSize - static_cast<int32_t>(sizeof(uint64_t));
    if (payload <= 0) return;
    device const uint64_t* src = reinterpret_cast<device const uint64_t*>(entry) + 1;
    device uint64_t* dst = reinterpret_cast<device uint64_t*>(slot) + 1;
    const int32_t words = payload >> 3;
    for (int32_t w = 0; w < words; ++w) dst[w] = src[w];
    device const uint8_t* srcTail = reinterpret_cast<device const uint8_t*>(src + words);
    device uint8_t* dstTail = reinterpret_cast<device uint8_t*>(dst + words);
    for (int32_t b = 0; b < (payload & 7); ++b) dstTail[b] = srcTail[b];
}

static void oaInsertOne(device OpenAddressingMultiMap::Entry* entry,
                        device OpenAddressingMultiMap::Entry* ht, uint64_t mask,
                        uint64_t tableSize, int32_t typeSize, device uint64_t* bloom,
                        uint64_t bloomMask, uint32_t probeScheme) {
    const uint64_t hash = entry->hash;
    const uint64_t storedHash = hash | 1ull; // never 0, which marks a free slot

    // The probe reads 64-bit bloom words; without 64-bit atomics the build ORs the 32-bit half
    // that holds the bit, the same bit on little-endian.
    if (bloom) {
        device atomic_uint* bloom32 = reinterpret_cast<device atomic_uint*>(bloom);
        const uint64_t mix = hash * OpenAddressingMultiMap::kBloomMix;
        const uint64_t b1 = mix & bloomMask;
        const uint64_t b2 = (mix >> 32) & bloomMask;
        atomic_fetch_or_explicit(&bloom32[b1 >> 5], 1u << (b1 & 31), memory_order_relaxed);
        atomic_fetch_or_explicit(&bloom32[b2 >> 5], 1u << (b2 & 31), memory_order_relaxed);
    }

    // LINGODB_OA_PROBE: 0 = linear, 1 = triangular (offset i(i+1)/2, default), 2 = double hashing
    // (offset i*step, step odd). Must match the probe the lowering emits. Triangular breaks up the
    // clusters that duplicate keys form under linear probing. All three visit every slot of a
    // power-of-two table. Triangular is computed as a running sum instead of i(i+1)/2.
    const uint64_t basePos = hash & mask;
    const uint64_t doubleHashStep = (basePos * 2654435761ull) | 1ull;
    for (uint64_t probe = 0, triangular = 0; probe < tableSize; ++probe, triangular += probe) {
        const uint64_t offset = (probeScheme == 1) ? triangular
                              : (probeScheme == 2) ? (probe * doubleHashStep)
                                                   : probe;
        const uint64_t pos = (basePos + offset) & mask;
        device uint8_t* slot = reinterpret_cast<device uint8_t*>(ht) + pos * typeSize;
        device uint32_t* slotWords = reinterpret_cast<device uint32_t*>(slot);
        if (slotWords[0] != 0u) continue;
        // Without 64-bit CAS the slot is claimed by a CAS on the hash's low word, then the high
        // word and payload are stored plainly. That is safe because other builders only test the
        // low word, and the probe kernel runs after the build.
        uint32_t expected = 0;
        bool claimed = false;
        // A spurious weak-CAS failure (expected still 0) must retry: skipping a free slot would
        // let a lookup stop there and miss this entry.
        while (!claimed && expected == 0) {
            claimed = atomic_compare_exchange_weak_explicit(
                reinterpret_cast<device atomic_uint*>(slot), &expected,
                static_cast<uint32_t>(storedHash & 0xFFFFFFFFull),
                memory_order_relaxed, memory_order_relaxed);
        }
        if (!claimed) continue;
        slotWords[1] = static_cast<uint32_t>(storedHash >> 32);
        copyPayload(slot, entry, typeSize);
        break;
    }
}

template <class Iter>
static void oaBuild(Iter it, device OpenAddressingMultiMap* view, int32_t typeSize, uint32_t probeScheme) {
    const uint64_t mask = view->htMask;
    device OpenAddressingMultiMap::Entry* ht = view->ht;
    device uint64_t* bloom = view->bloom;
    const uint64_t bloomMask = view->bloomMask;
    for (device OpenAddressingMultiMap::Entry* entry = (device OpenAddressingMultiMap::Entry*) it.initialize();
         entry; entry = (device OpenAddressingMultiMap::Entry*) it.step()) {
        oaInsertOne(entry, ht, mask, mask + 1, typeSize, bloom, bloomMask, probeScheme);
    }
}

// Uses the indexed iterator when prepBufferLayout built a layout, the linear one otherwise.
kernel void buildOpenAddressing(
    device void* bufferArg [[buffer(0)]],
    device void* viewArg [[buffer(1)]],
    constant uint32_t& probeScheme [[buffer(2)]],
    device void* layoutArg [[buffer(3)]],
    uint3 globalTID [[thread_position_in_grid]],
    uint3 blockDim [[threads_per_threadgroup]],
    uint3 gridDim [[threadgroups_per_grid]]) {
    device FlexibleBuffer* fb = reinterpret_cast<device GrowingBuffer*>(bufferArg)->getValuesPtr();
    device OpenAddressingMultiMap* view = reinterpret_cast<device OpenAddressingMultiMap*>(viewArg);
    device FlexibleBufferLayoutHandle* handle = reinterpret_cast<device FlexibleBufferLayoutHandle*>(layoutArg);
    const int32_t numThreadsTotal = blockDim.x * gridDim.x;
    const int32_t typeSize = fb->getTypeSize();
    const int32_t tid = static_cast<int32_t>(globalTID.x);
    if (handle->useIndexed) {
        FlexibleBufferLayout layout{handle->offsets, handle->numChunks};
        oaBuild(IndexedFlexibleBufferIterator(fb, layout, tid, numThreadsTotal), view, typeSize, probeScheme);
    } else {
        oaBuild(FlexibleBufferIterator(fb, tid, numThreadsTotal), view, typeSize, probeScheme);
    }
}

} //namespace metalRT
