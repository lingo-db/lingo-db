#ifndef LINGODB_RUNTIME_GPU_METAL_METALDIAGNOSTICS_H
#define LINGODB_RUNTIME_GPU_METAL_METALDIAGNOSTICS_H

#include <Metal/Metal.hpp>

#include <atomic>
#include <cstddef>
#include <string>
#include <thread>
#include <vector>

namespace lingodb::runtime {
class MetalUnifiedHeap;

struct MetalLaunchRecord {
   std::string name;
   size_t grid[3]{0, 0, 0};
   size_t block[3]{0, 0, 0};
   int sampleIdx{-1}; // start timestamp; the end is the next sample
};

// Opt-in, to stderr:
//   LINGODB_GPU_COMMIT_STATS  [gpu-commit] timing breakdown, [gpu-launch], [gpu-pso]
//   LINGODB_KERNEL_TIMES      [gpu-kernel] per kernel; without LINGODB_GPU_PROFILE each line
//                             carries its whole command buffer's time
//   LINGODB_GPU_PROFILE       per-kernel GPU times
//   LINGODB_GPU_HEAP_WATCH    [heap-watch] live and peak fill of both regions
//   LINGODB_GPU_CAPTURE=<path>.gputrace  needs MTL_CAPTURE_ENABLED=1
class MetalDiagnostics {
   public:
   static bool commitStatsEnabled();
   static bool kernelTimesEnabled();
   static bool profileEnabled();
   // The clock of MTL::CommandBuffer's start/end times.
   static double now();

   MetalDiagnostics(MTL::Device* device, const MetalUnifiedHeap& heap);
   ~MetalDiagnostics();
   MetalDiagnostics(const MetalDiagnostics&) = delete;
   MetalDiagnostics& operator=(const MetalDiagnostics&) = delete;

   void onLaunch(const char* kernelName) const;
   // Apple GPUs sample timestamps only at encoder boundaries, so a profiled kernel needs an
   // encoder of its own; the per-encoder overhead lands between the kernels' windows.
   bool attachKernelTimestamps(MTL::ComputePassDescriptor* pass, MetalLaunchRecord& launch);
   void onCommit(MTL::CommandBuffer* commandBuffer, double commitTime, const std::vector<MetalLaunchRecord>& launches);

   void startCapture();
   void stopCapture();

   private:
   MTL::CounterSampleBuffer* sampleBuffer();
   void startHeapWatch();

   MTL::Device* device;
   const MetalUnifiedHeap& heap;

   // LINGODB_GPU_PROFILE
   MTL::CounterSampleBuffer* samples{nullptr};
   bool samplesUnavailable{false};
   uint32_t sampleCapacity{0};
   uint32_t nextSample{0};
   MTL::Timestamp cpuT0{0}, gpuT0{0};

   // LINGODB_GPU_COMMIT_STATS
   double lastCommitReturn{0.0};
   int commitIndex{0};

   // LINGODB_GPU_HEAP_WATCH
   std::thread heapWatchThread;
   std::atomic<bool> heapWatchStop{false};

   // LINGODB_GPU_CAPTURE
   bool captureActive{false};
};

} // namespace lingodb::runtime

#endif // LINGODB_RUNTIME_GPU_METAL_METALDIAGNOSTICS_H
