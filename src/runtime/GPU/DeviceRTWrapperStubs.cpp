// Stubs that keep every build linkable. gen_rt_def registers every DeviceMemoryFuncs method
// regardless of backend, so each needs a symbol in every build; generated code only calls the ones
// its backend's lowering uses.
//
// A GPU backend implements all DeviceMemoryFuncs that DeviceRTWrapper.cpp does not (CUDA/HIP:
// CUDA/DeviceRTWrapperCUDA.cpp, Metal: METAL/DeviceRTWrapperMetal.cpp), asserting in those it has
// no equivalent for. So the stubs below are for the CPU-only build, plus the cudaRT memory-pool
// hooks that DeviceRTWrapper.cpp calls.
#include "lingodb/runtime/GPU/DeviceRTWrapper.h"
#include <cassert>
namespace runtime = lingodb::runtime;

#if CUDA_GPU_ENABLED != 1
// Per-query reclaim tracking of the cudaRT memory pool (MemoryPool.cu, only built with the cudaRT
// runtime). Nothing to track elsewhere.
extern "C" void mgpu_track_query_alloc(void*) {} // NOLINT(readability-identifier-naming): runtime entry point, called by name
extern "C" void mgpu_untrack_query_alloc(void*) {} // NOLINT(readability-identifier-naming)
#endif

#if GPU_ENABLED != 1
void runtime::DeviceMemoryFuncs::initializeGrowingBufferOnCPU(uint8_t* growingBuffer, int32_t initCapacity, int32_t typeSize) {
   assert(false);
}

void runtime::DeviceMemoryFuncs::initializePreAggrFragmentOnCPU(uint8_t* fragment, int32_t typeSize) {
   assert(false);
}

uint8_t* runtime::DeviceMemoryFuncs::createHashIndexedView(uint8_t* growingBuffer) {
   assert(false);
   return nullptr;
}

uint8_t* runtime::DeviceMemoryFuncs::createOpenAddressingMultiMap(uint8_t* growingBuffer, int32_t forceBloom) {
   assert(false);
   return nullptr;
}

uint8_t* runtime::DeviceMemoryFuncs::initHtFromFragMetadata(uint8_t* fragment) {
   assert(false);
   return nullptr;
}

uint8_t* runtime::DeviceMemoryFuncs::createHTiteratorOnCPU(uint8_t* hashtable, int32_t typeSize) {
   assert(false);
   return nullptr;
}

void runtime::DeviceMemoryFuncs::initGpuColumnBuilderOnCPU(uint8_t* builder, int32_t typeSize, runtime::VarLen32 typeDescr) {
   assert(false);
}

void runtime::DeviceMemoryFuncs::createGpuResultBuilders(uint8_t* table, int32_t numColumns) {
   assert(false);
}

uint8_t* runtime::DeviceMemoryFuncs::finishGpuResultBuilders(uint8_t* table, int32_t column) {
   assert(false);
   return nullptr;
}

void runtime::DeviceMemoryFuncs::initGpuResultTableOnCPU(uint8_t* table, int32_t numColumns) {
   assert(false);
}
void runtime::DeviceMemoryFuncs::initGpuResultColumnOnCPU(uint8_t* table, int32_t column, int32_t byteWidth, VarLen32 typeDescr) {
   assert(false);
}
uint8_t* runtime::DeviceMemoryFuncs::finishGpuResultTable(uint8_t* table) {
   assert(false);
   return nullptr;
}
uint8_t* runtime::DeviceMemoryFuncs::gpuResultTableColumn(uint8_t* finishedTable, int32_t column) {
   assert(false);
   return nullptr;
}

uint8_t* runtime::DeviceMemoryFuncs::gpuHeapCreateGlobal(uint32_t maxElements, uint32_t typeSize, uint32_t capacity) {
   assert(false);
   return nullptr;
}

void runtime::DeviceMemoryFuncs::setCooperativeLaunch(int on) {}

uint8_t* runtime::DeviceMemoryFuncs::getWorkStealingCounter() { return nullptr; }
#endif
