// The DeviceMemoryFuncs of the CUDA/HIP backend (the cudaRT device runtime). Built only for
// that backend.
#include "lingodb/runtime/ArrowColumn.h"
#include "lingodb/runtime/ArrowTypeDescription.h"
#include "lingodb/runtime/GPU/CUDA/CudaMemPool.cuh"
#include "lingodb/runtime/GPU/DeviceRTWrapper.h"
#include "lingodb/runtime/GPU/PooledDeviceMemoryManager.h"
#include "lingodb/utility/Setting.h"
namespace runtime = lingodb::runtime;

// cudaRT result tables are GpuResultTables (kGpuRowIndexedResultTable); these are metalRT's.
// StealBatch uses cudaRT's own counter (globalBatchId, RTDeviceFuncsIface.cu).
uint8_t* runtime::DeviceMemoryFuncs::getWorkStealingCounter() { return nullptr; }

// The CUDA/HIP device memory manager: the pooled manager over a CUDA memory pool.
std::unique_ptr<runtime::DeviceMemoryManager> runtime::createDeviceMemoryManager() {
   return std::make_unique<PooledDeviceMemoryManager>(std::make_unique<CUDAMemoryPool>(0, 1100 * mb));
}
