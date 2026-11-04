#ifndef LINGODB_RUNTIME_GPU_METAL_GPUCOLUMNBUILDER_H
#define LINGODB_RUNTIME_GPU_METAL_GPUCOLUMNBUILDER_H

#include "FlexibleBuffer.h"
#ifdef __METAL_VERSION__
#include "DeviceRuntimeTypes.h"
#endif

namespace metalRT {

// One Arrow result column. cudaRT has no counterpart: its results are the row-indexed
// GpuResultTable. The host constructs it, the device appends rows, and the host
// (finishGpuResultBuilders in DeviceRTWrapperMetal.cpp) copies the buffers into an Arrow array.
// Builders sit in an array, one per column; cache-line-aligned ones keep a row's appends to fewer
// lines (unaligned, q16's single-simdgroup emit measured 3% slower).
struct alignas(64) GpuColumnBuilder {
   FlexibleBuffer valuesOrOffsets; // fixed width: the values; variable length: int32 start offsets
   FlexibleBuffer varLenData; // variable length: the concatenated bytes
   FlexibleBuffer validityBytes; // one byte per row, 1 = valid
   int32_t byteWidth{0}; // 0: variable length; < 0: bool, one byte per row
   // The column's VarLen32 Arrow type descriptor, for the host; MSL has no __int128.
   alignas(16) uint8_t typeDescrRaw[16]{};

   bool isVariableLength() const METAL_DEVICE { return byteWidth == 0; }
   bool isBool() const METAL_DEVICE { return byteWidth < 0; }

#ifndef __METAL_VERSION__
   GpuColumnBuilder(DeviceHeap* heap, int32_t byteWidth, const uint8_t* typeDescr)
      : valuesOrOffsets(heap, byteWidth > 0 ? byteWidth : byteWidth < 0 ? 1 :
                                                                          static_cast<int32_t>(sizeof(int32_t))),
        varLenData(heap, 1),
        validityBytes(heap, 1),
        byteWidth(byteWidth) {
      for (int i = 0; i < 16; i++) typeDescrRaw[i] = typeDescr[i];
   }
#else
   // The lock around one simdgroup's appends of a row to ALL columns of a result, taken on its
   // first column: otherwise simdgroups could reserve in a different order per column, and a row's
   // values would land at different positions. The appenders themselves do not lock.
   void lockRow() METAL_DEVICE;
   void unlockRow() METAL_DEVICE;
   // Simdgroup-cooperative, in lane-rank order. Every lane that materializes a row calls them for
   // every column, a null one too: nullness is a value, never a branch, or the columns would see
   // different active lanes and end up with different lengths.
   void appendFixed(bool valid, METAL_DEVICE int8_t* value) METAL_DEVICE;
   void appendBool(bool valid, bool value) METAL_DEVICE;
   void appendVariable(bool valid, runtime::VarLen32 value) METAL_DEVICE;
#endif
};

// A result table written by per-simdgroup builders, as cudaRT's GpuResultTable with builders: one
// builder per resident simdgroup of the device and column, on the device. The table is this header
// followed by one template GpuColumnBuilder per column, from which the builders are initialized;
// column c's builders are builders[c * numBuilders, (c + 1) * numBuilders).
struct alignas(64) GpuResultBuilders {
   METAL_DEVICE GpuColumnBuilder* builders;
   uint32_t numBuilders;
};

} // namespace metalRT
#endif // LINGODB_RUNTIME_GPU_METAL_GPUCOLUMNBUILDER_H
