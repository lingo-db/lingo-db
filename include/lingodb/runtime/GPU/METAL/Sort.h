#ifndef LINGODB_RUNTIME_GPU_METAL_SORT_H
#define LINGODB_RUNTIME_GPU_METAL_SORT_H

#include "lingodb/runtime/GPU/METAL/DefinitionHelper.h"

namespace metalRT {
// cmpFn(a, b): row a sorts strictly before row b.
using RowCmpFn = bool (*)(METAL_DEVICE int8_t*, METAL_DEVICE int8_t*);
#ifdef __METAL_VERSION__
// The same comparator for rows in threadgroup memory (MetalCEmitter prints it from a
// comparator marked metal.threadgroup_pointers).
using TileRowCmpFn = bool (*)(threadgroup int8_t*, threadgroup int8_t*);
#endif

// The tile phase of the row sort stages a tile of rows plus two index arrays in threadgroup memory
// (cudaRT: 32 KB of __shared__). 32 KB is all a Metal threadgroup gets.
METAL_CONSTANT constexpr int32_t kSortTileBytes = 32768;
constexpr int32_t sortTileRows(int32_t typeSize) {
   const int32_t rows = (kSortTileBytes - 8) / (typeSize + static_cast<int32_t>(2 * sizeof(int32_t)));
   return rows < 1 ? 1 : rows;
}

#ifdef __METAL_VERSION__
// Each threadgroup sorts tiles of sortTileRows(typeSize) rows of `in` into `out` (Sort.metal).
void sortTiles(device uint8_t* in, device uint8_t* out, int32_t n, int32_t typeSize, TileRowCmpFn cmpFn,
               threadgroup uint8_t* tile, int32_t tgIdx, int32_t numTgs, int32_t tid, int32_t tgSize);
#endif
} // namespace metalRT

#endif // LINGODB_RUNTIME_GPU_METAL_SORT_H
