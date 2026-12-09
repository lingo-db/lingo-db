#ifndef LINGODB_RUNTIME_GPU_DEVICERTWRAPPER_H
#define LINGODB_RUNTIME_GPU_DEVICERTWRAPPER_H

#include "lingodb/runtime/ExecutionContext.h"
#include "lingodb/runtime/helpers.h"

#include "DeviceMemoryManager.h"

namespace lingodb::runtime {
struct DeviceMemoryFuncs {
   static uint8_t* getPtrForArray(const uint64_t arraySize);
   static uint8_t* getZeroedPtrForArray(const uint64_t arraySize);
   // Initializes the slots of a kernel-local simple state with its init values (hostState).
   static void fillKernelLocalSlots(uint8_t* firstSlotState, size_t slotStride, size_t numSlots, uint8_t* hostState, size_t stateSize);
   static void freePtrForArray(uint8_t* arrayPtr);
   // Device-fixed cap on resident blocks; persistent local-state slot arrays are
   // sized for this (x 1 per block, x warps per block, or x 1024 threads, by locality). See DeviceMemoryManager.
   static uint32_t getMaxResidentBlocks();
   // SM count = the fixed grid size used for parallel scan + merge kernels.
   static uint32_t getSMCount();
   static void syncStream(uint8_t* streamPtr);

   static uint8_t* getThreadStream();
   static void threadSendToGPUSync(uint8_t* hostPtr, uint8_t* devicePtr, size_t numBytes);
   static void threadCopyFromGPUSync(uint8_t* hostPtr, uint8_t* devicePtr, size_t numBytes);

   // The pointers below are device runtime objects, opaque here: each backend casts them to its
   // own types (cudaRT:: or metalRT::).
   static void initializeGrowingBufferOnCPU(uint8_t* growingBuffer, int32_t capacity, int32_t typeSize);
   static void initializePreAggrFragmentOnCPU(uint8_t* fragment, int32_t typeSize);
   static uint8_t* createHashIndexedView(uint8_t* growingBuffer);
   static uint8_t* createOpenAddressingMultiMap(uint8_t* growingBuffer, int32_t forceBloom);
   static uint8_t* initHtFromFragMetadata(uint8_t* fragment);
   static uint8_t* createHTiteratorOnCPU(uint8_t* hashtable, int32_t typeSize);

   // A result table of per-simdgroup builders (metalRT::GpuResultBuilders): its template builders are
   // initialized on the host, createGpuResultBuilders allocates and initializes the device builders,
   // and finishGpuResultBuilders turns column `column`'s builders, in order, into one Arrow column.
   static void initGpuColumnBuilderOnCPU(uint8_t* builder, int32_t typeSize, VarLen32 typeDescr);
   static void createGpuResultBuilders(uint8_t* table, int32_t numColumns);
   static uint8_t* finishGpuResultBuilders(uint8_t* table, int32_t column);

   // A result table built on the device by row index (cudaRT::GpuResultTable). Its columns are
   // added in order; byteWidth > 0 is a fixed-width column, 0 a string, -1 a bool.
   static void initGpuResultTableOnCPU(uint8_t* table, int32_t numColumns);
   static void initGpuResultColumnOnCPU(uint8_t* table, int32_t column, int32_t byteWidth, VarLen32 typeDescr);
   // Turns the host copy of a filled table into Arrow columns, which gpuResultTableColumn returns.
   static uint8_t* finishGpuResultTable(uint8_t* table);
   static uint8_t* gpuResultTableColumn(uint8_t* finishedTable, int32_t column);

   // TopK: allocate the empty merge target (a TopKGather) on the device, with room for
   // `capacity` rows; maxElements is the limit K.
   static uint8_t* gpuHeapCreateGlobal(uint32_t maxElements, uint32_t typeSize, uint32_t capacity);
   // Toggle cooperative kernel launch (cuLaunchCooperativeKernel) for the next launch(es); used by
   // the work-efficient device sort (grid.sync()). Set 1 before the launch, 0 after.
   static void setCooperativeLaunch(int on);
   // The counter of a work-stealing kernel launch (the kernel's StealBatch calls take it): a
   // zeroed device word for this launch, or null if the runtime keeps its own counter (cudaRT: a
   // device global reset by its launch paths, so no allocation here).
   static uint8_t* getWorkStealingCounter();
};
} // namespace lingodb::runtime

#endif //LINGODB_RUNTIME_GPU_DEVICERTWRAPPER_H
