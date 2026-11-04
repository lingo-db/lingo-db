#ifndef CUDA_UTIL_H
#define CUDA_UTIL_H
#include <iostream>
#include <chrono>
#include <cstdlib>
#include "lingodb/runtime/GPU/gpu_rt_compat.h"

// Per-launch wall-clock timer for the statically-compiled (runtime-library) GPU kernels
// that the JIT-side lowering's DumpRuntime::kernelTimer never wraps (the hashtable/multimap
// builds, the pre-agg fragment->HT prep kernels, the result gather, the bump alloc/reset).
// Emits the SAME "[KTIME] <name> <ms>" line to stderr as the JIT timer so the two breakdowns
// sum directly into one accounting. Gated on LINGODB_KERNEL_TIMES (zero cost otherwise besides
// a getenv). RAII: declare it in a scope immediately before the <<<>>> launch -- the ctor drains
// the stream and starts the clock, the dtor (at scope exit) syncs again and prints, mirroring the
// JIT timer's synced-wall-clock convention. The extra syncs only happen in measurement mode.
struct KernelLaunchTimer {
   const char* name;
   cudaStream_t stream;
   bool enabled;
   std::chrono::high_resolution_clock::time_point start;
   // getenv is a linear scan of environ; it used to run on every construction, i.e. several times
   // per query on the hot host path. Resolve it once per process.
   static bool timingEnabled() {
      static const bool v = getenv("LINGODB_KERNEL_TIMES") != nullptr;
      return v;
   }
   explicit KernelLaunchTimer(const char* n, cudaStream_t s = 0)
      : name(n), stream(s), enabled(timingEnabled()) {
      if (enabled) {
         cudaStreamSynchronize(stream);
         start = std::chrono::high_resolution_clock::now();
      }
   }
   ~KernelLaunchTimer() {
      if (enabled) {
         cudaStreamSynchronize(stream);
         auto end = std::chrono::high_resolution_clock::now();
         std::cerr << "[KTIME] " << name << " "
                   << std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0
                   << " ms" << std::endl;
      }
   }
};

// Both evaluate the call once: the argument is usually the CUDA call itself, and repeating a failed
// allocation to print its error would allocate a second time.
#define CHECK_CUDA_ERROR_ALLOC(call)                                                                                                                                          \
   do {                                                                                                                                                                       \
      const auto cudaErr_ = (call);                                                                                                                                           \
      if (cudaErr_ == cudaErrorMemoryAllocation) throw std::bad_alloc();                                                                                                      \
      if (cudaErr_ != cudaSuccess) {                                                                                                                                          \
         std::cout << "CUDA ALLOC Error " << (int64_t) cudaErr_ << ": " << cudaGetErrorString(cudaErr_) << "  occurred at line: " << __LINE__ << " in file: " << __FILE__ << "\n"; \
         exit(-1);                                                                                                                                                            \
      }                                                                                                                                                                       \
   } while (0)

#define CHECK_CUDA_ERROR(call)                                                                    \
   do {                                                                                           \
      const auto cudaErr_ = (call);                                                               \
      if (cudaErr_ != cudaSuccess) {                                                              \
         std::cout << "CUDA Error: " << cudaGetErrorString(cudaErr_) << "\n";                    \
         std::cout << "Error occurred at line: " << __LINE__ << " in file: " << __FILE__ << "\n"; \
         exit(-1);                                                                                \
      }                                                                                           \
   } while (0)

#endif // CUDA_UTIL_H