// The DeviceMemoryFuncs every GPU backend shares: device memory, streams, copies, all through the
// execution context's DeviceMemoryManager. Each GPU backend implements the others (CUDA/HIP:
// CUDA/DeviceRTWrapperCUDA.cpp, Metal: METAL/DeviceRTWrapperMetal.cpp); DeviceRTWrapperStubs.cpp
// stubs them for the CPU-only build.
#include "lingodb/runtime/GPU/DeviceRTWrapper.h"
#include <iostream>
namespace runtime = lingodb::runtime;

// Query-scoped scratch tracking (defined in MemoryPool.cu). These two entry points hand out raw
// per-query device scratch (per-step kernel-arg contexts, sort output, TopK gather buffer, kernel-
// local arrays); register each so the between-query reclaim frees any that aren't freed explicitly.
// The cached DB-table arrays use a SEPARATE path (DeviceMemoryManager::fetchArray) and must NOT be
// tracked here -- they are pinned and persist across queries.
extern "C" void mgpu_track_query_alloc(void* ptr); // NOLINT(readability-identifier-naming): runtime entry point, called by name
extern "C" void mgpu_untrack_query_alloc(void* ptr); // NOLINT(readability-identifier-naming)

uint8_t* runtime::DeviceMemoryFuncs::getPtrForArray(const uint64_t arraySize) {
   auto* executionContext = runtime::getCurrentExecutionContext();
   // std::cout << "[DeviceMemoryFuncs::getPtrForArray()]ExecCTX_ptr = " << (void*) executionContext << " " << arraySize << "\n";
   assert(executionContext);
   uint8_t* p = executionContext->getGPUMemManager().getPtrForArray(arraySize);
   mgpu_track_query_alloc(p);
   return p;
}

uint8_t* runtime::DeviceMemoryFuncs::getZeroedPtrForArray(const uint64_t arraySize) {
   auto* executionContext = runtime::getCurrentExecutionContext();
   assert(executionContext);
   uint8_t* p = executionContext->getGPUMemManager().getZeroedPtrForArray(arraySize);
   mgpu_track_query_alloc(p);
   return p;
}

void runtime::DeviceMemoryFuncs::fillKernelLocalSlots(uint8_t* firstSlotState, size_t slotStride, size_t numSlots, uint8_t* hostState, size_t stateSize) {
   auto* executionContext = runtime::getCurrentExecutionContext();
   assert(executionContext);
   executionContext->getGPUMemManager().fillSlots(firstSlotState, slotStride, numSlots, hostState, stateSize);
}

void runtime::DeviceMemoryFuncs::freePtrForArray(uint8_t* arrayPtr) {
   auto* executionContext = runtime::getCurrentExecutionContext();
   // std::cout << "[DeviceMemoryFuncs::getPtrForArray()]ExecCTX_ptr = " << (void*) executionContext << " " << arraySize << "\n";
   assert(executionContext);
   mgpu_untrack_query_alloc(arrayPtr); // freed explicitly now; drop from the reclaim list to avoid a double free
   return executionContext->getGPUMemManager().freeArray(arrayPtr);
}

uint32_t runtime::DeviceMemoryFuncs::getMaxResidentBlocks() {
   auto* executionContext = runtime::getCurrentExecutionContext();
   assert(executionContext);
   return executionContext->getGPUMemManager().getMaxResidentBlocks();
}

uint32_t runtime::DeviceMemoryFuncs::getSMCount() {
   auto* executionContext = runtime::getCurrentExecutionContext();
   assert(executionContext);
   return executionContext->getGPUMemManager().getSMCount();
}

uint8_t* runtime::DeviceMemoryFuncs::getThreadStream() {
   auto* executionContext = runtime::getCurrentExecutionContext();
   assert(executionContext);
   return executionContext->getGPUMemManager().getThreadStream();
}

void runtime::DeviceMemoryFuncs::syncStream(uint8_t* streamPtr) {
   auto* executionContext = runtime::getCurrentExecutionContext();
   executionContext->getGPUMemManager().syncStream(streamPtr);
}

void runtime::DeviceMemoryFuncs::threadSendToGPUSync(uint8_t* hostPtr, uint8_t* devicePtr, size_t numBytes) {
   auto* executionContext = runtime::getCurrentExecutionContext();
   assert(executionContext);
   executionContext->getGPUMemManager().moveToDevice(hostPtr, devicePtr, numBytes, true);
}

void runtime::DeviceMemoryFuncs::threadCopyFromGPUSync(uint8_t* hostPtr, uint8_t* devicePtr, size_t numBytes) {
   auto* executionContext = runtime::getCurrentExecutionContext();
   assert(executionContext);
   executionContext->getGPUMemManager().moveFromDevice(hostPtr, devicePtr, numBytes);
}
