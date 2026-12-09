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

uint8_t* runtime::DeviceMemoryFuncs::getWorkStealingCounter() { return nullptr; }
#endif
