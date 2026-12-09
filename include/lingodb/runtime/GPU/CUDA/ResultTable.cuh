#ifndef LINGODB_RUNTIME_GPU_CUDA_RESULTTABLE_CUH
#define LINGODB_RUNTIME_GPU_CUDA_RESULTTABLE_CUH
#include <stddef.h>
#include <stdint.h>

#include "DefinitionHelper.cuh"

namespace cudaRT {

// A query result on the device. Every row gets one index, reserved once for all columns (or the
// row's sorted position), and each column writes its value at that index: the columns cannot get
// out of step, and no lock or agreement between lanes is needed.
//
// Rows live in pages that grow geometrically: page k holds (1 << FirstPageRowsLog) << k rows. A
// page holds every column, one after the other: column c's values at page + offset*pageRows, its
// validity bytes right behind them. A string is stored as its 16-byte VarLen32; the finish copies
// the bytes.
template <uint32_t FirstPageRowsLog, uint32_t MaxPages>
struct GpuPagedRows {
   static constexpr uint32_t kFirstPageRowsLog = FirstPageRowsLog;
   static constexpr uint32_t kMaxPages = MaxPages;

   uint64_t numRows;
   uint8_t* pages[MaxPages];

   CUDA_HOST_DEVICE static uint32_t pageOf(uint64_t row) { return 63 - __builtin_clzll((row >> kFirstPageRowsLog) + 1); }
   CUDA_HOST_DEVICE static uint64_t pageStart(uint32_t page) { return ((1ull << page) - 1) << kFirstPageRowsLog; }
   CUDA_HOST_DEVICE static uint64_t pageRows(uint32_t page) { return 1ull << (page + kFirstPageRowsLog); }
};

// The table's own rows: those of a sorted result, and all rows when there are no builders.
using GpuResultRows = GpuPagedRows<10, 22>; // 4.3G rows
// The rows of one warp's builder, as the CPU's thread-local column builders: an unsorted row is
// reserved in its warp's builder, so only the lanes of one warp share a counter.
using GpuResultBuilder = GpuPagedRows<5, 27>; // 4.3G rows, a first page of 32 rows (one NVIDIA warp)

struct GpuResultColumn {
   int32_t byteWidth; // > 0 fixed width, 0 string, -1 bool
   uint32_t slotWidth; // bytes per row: byteWidth, 16 for a string, 1 for a bool
   uint32_t offset; // sum of (slotWidth + 1) of the columns before
   uint32_t pad;
   uint8_t typeDescr[16]; // the column's VarLen32 Arrow type descriptor, for the host
};

struct GpuResultTable {
   GpuResultRows rows;
   uint32_t numColumns;
   uint32_t rowWidth; // sum of (slotWidth + 1)
   GpuResultBuilder* builders; // device array, null without per-warp builders
   uint32_t numBuilders;
   uint32_t pad;
   // followed by numColumns GpuResultColumn

   static constexpr size_t sizeFor(size_t numColumns) { return sizeof(GpuResultTable) + numColumns * sizeof(GpuResultColumn); }
   CUDA_HOST_DEVICE GpuResultColumn* columns() { return reinterpret_cast<GpuResultColumn*>(this + 1); }
   CUDA_HOST_DEVICE const GpuResultColumn* columns() const { return reinterpret_cast<const GpuResultColumn*>(this + 1); }
};

// Where one column of one row goes: the "builder" the generated appends pass to cuda_arrow_add*.
struct GpuResultCursor {
   GpuResultTable* table;
   uint8_t* page;
   uint32_t inPage;
   uint32_t pageRows;
   uint32_t column;
   uint32_t pad;
};

// Byte offsets of a column's Arrow buffers in the finish's output (only those its type has).
struct GpuResultColumnOut {
   uint64_t values; // fixed: values; bool: value bitmap; string: int32 offsets
   uint64_t validity;
   uint64_t data; // string bytes
   uint64_t nullCount; // the column's uint64 null counter
};

#if defined(__CUDACC__) || defined(__HIPCC__)
// The appends of one column of one row (ResultTable.cu).
__device__ void resultSetFixed(const GpuResultCursor* cursor, bool valid, const uint8_t* value);
__device__ void resultSetString(const GpuResultCursor* cursor, bool valid, __int128 value);
__device__ void resultSetBool(const GpuResultCursor* cursor, bool valid, bool value);
#endif

} // namespace cudaRT

// The zeroed per-warp builders of a table, one per warp the device can hold; freed with the query.
extern "C" cudaRT::GpuResultBuilder* mgpu_result_builders_create(uint32_t* numBuilders, void* stream); // NOLINT(readability-identifier-naming): runtime entry point, called by name

// Host side of the finish (ResultTableFinish.cu). `table` is the host copy of the device table.
// Phase 1 counts the rows (the table's, then each builder's) into numRows and sizes the string
// columns (stringBytes[c], 0 for the others); it returns a context. Phase 2 writes every column's
// Arrow buffers at `layout` into one device buffer of `totalBytes` and copies it to `hostOut`.
extern "C" void* mgpu_result_finish_begin(const cudaRT::GpuResultTable* table, uint64_t* numRows, uint64_t* stringBytes, void* stream); // NOLINT(readability-identifier-naming)
extern "C" void mgpu_result_finish_end(void* context, const cudaRT::GpuResultColumnOut* layout, uint64_t totalBytes, uint8_t* hostOut, void* stream); // NOLINT(readability-identifier-naming)

#endif // LINGODB_RUNTIME_GPU_CUDA_RESULTTABLE_CUH
