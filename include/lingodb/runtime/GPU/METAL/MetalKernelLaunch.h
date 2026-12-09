// Kernel launches of the Metal backend: the host code MetalCEmitter generates for a gpu.launch_func
// encodes the kernel and its arguments through these and dispatches it (Metal has no launch API
// that takes a kernel's arguments in one call). Registered for generated code through
// LINGODB_GPU_BACKEND_RT_HEADERS (cmake/GpuBackendMETAL.cmake); MetalCEmitter refers to them by
// their mangled names.
#ifndef LINGODB_RUNTIME_GPU_METAL_METALKERNELLAUNCH_H
#define LINGODB_RUNTIME_GPU_METAL_METALKERNELLAUNCH_H

#include <cstddef>

namespace lingodb::runtime {
struct MetalKernelLaunch {
   // Starts encoding a launch of `kernelName`; returns the launch context the calls below take.
   static void* beginKernelLaunch(const char* kernelName);
   // Binds the device heap's GPU region at argument slot `idx`.
   static void setHeapBufferArg(void* ctx, int idx);
   // Binds a pointer into the device heap at argument slot `idx`.
   static void setBufferArg(void* ctx, void* devicePtr, int idx);
   // Binds `size` bytes at `val` by value at argument slot `idx`.
   static void setScalarArg(void* ctx, const void* val, size_t size, int idx);
   // Dispatches the launch (grid in threadgroups, block in threads) and frees its context. The
   // CUDA/HIP launch requests of the lowering are resolved here: a -1 block (occupancy auto-size)
   // against the pipeline's maximum, a -1 grid against the resident-threadgroup cap, and a
   // cooperative launch (setCooperativeLaunch) on one threadgroup.
   static void dispatchKernel(void* ctx, size_t gx, size_t gy, size_t gz, size_t bx, size_t by, size_t bz);
};
} // namespace lingodb::runtime

#endif // LINGODB_RUNTIME_GPU_METAL_METALKERNELLAUNCH_H
