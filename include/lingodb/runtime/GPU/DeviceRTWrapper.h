#ifndef LINGODB_RUNTIME_GPU_DEVICERTWRAPPER_H
#define LINGODB_RUNTIME_GPU_DEVICERTWRAPPER_H

#include "lingodb/runtime/ExecutionContext.h"
#include "lingodb/runtime/helpers.h"

#include "DeviceMemoryManager.h"

namespace lingodb::runtime {
struct DeviceMemoryFuncs {
   static uint8_t* getPtrForArray(const uint64_t arraySize);
   static void freePtrForArray(uint8_t* arrayPtr);
   // Device-fixed cap on resident blocks; persistent local-state slot arrays are
   // sized for this (x 1 per block, x warps per block, or x 1024 threads, by locality). See DeviceMemoryManager.
   // SM count = the fixed grid size used for parallel scan + merge kernels.
   static void syncStream(uint8_t* streamPtr);

   static void threadSendToGPUSync(uint8_t* hostPtr, uint8_t* devicePtr, size_t numBytes);
   // The counter of a work-stealing kernel launch (the kernel's StealBatch calls take it): a
   // zeroed device word for this launch, or null if the runtime keeps its own counter (cudaRT: a
   // device global reset by its launch paths, so no allocation here).
   static uint8_t* getWorkStealingCounter();
};
} // namespace lingodb::runtime

#endif //LINGODB_RUNTIME_GPU_DEVICERTWRAPPER_H
