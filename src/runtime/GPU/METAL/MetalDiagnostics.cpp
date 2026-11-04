#include "lingodb/runtime/GPU/METAL/MetalDiagnostics.h"
#include "lingodb/runtime/GPU/METAL/MetalUnifiedHeap.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>

namespace runtime = lingodb::runtime;

namespace {
bool envSet(const char* name) { return std::getenv(name) != nullptr; }
} // namespace

bool runtime::MetalDiagnostics::commitStatsEnabled() {
   static const bool enabled = envSet("LINGODB_GPU_COMMIT_STATS");
   return enabled;
}
bool runtime::MetalDiagnostics::kernelTimesEnabled() {
   static const bool enabled = envSet("LINGODB_KERNEL_TIMES");
   return enabled;
}
bool runtime::MetalDiagnostics::profileEnabled() {
   static const bool enabled = envSet("LINGODB_GPU_PROFILE");
   return enabled;
}
double runtime::MetalDiagnostics::now() {
   struct timespec ts;
   clock_gettime(CLOCK_UPTIME_RAW, &ts);
   return ts.tv_sec + ts.tv_nsec * 1e-9;
}

runtime::MetalDiagnostics::MetalDiagnostics(MTL::Device* device, const MetalUnifiedHeap& heap) : device(device), heap(heap) {
   if (envSet("LINGODB_GPU_HEAP_WATCH")) startHeapWatch();
}

runtime::MetalDiagnostics::~MetalDiagnostics() {
   heapWatchStop.store(true, std::memory_order_relaxed);
   if (heapWatchThread.joinable()) {
      heapWatchThread.join();
      std::fprintf(stderr, "[heap-watch] PEAK cpuAllocOffset=%zu / limit=%zu (%g%%)\n", heap.hostRegionPeak(),
                   heap.hostRegionCapacity(), 100.0 * heap.hostRegionPeak() / heap.hostRegionCapacity());
   }
   if (samples) samples->release();
}

void runtime::MetalDiagnostics::onLaunch(const char* kernelName) const {
   if (!commitStatsEnabled()) return;
   const double sincePrevCommit = lastCommitReturn ? (now() - lastCommitReturn) * 1e3 : 0.0;
   std::fprintf(stderr, "[gpu-launch] %-40s sincePrevCommit=%8.3f ms\n", kernelName, sincePrevCommit);
}

MTL::CounterSampleBuffer* runtime::MetalDiagnostics::sampleBuffer() {
   if (samples || samplesUnavailable) return samples;
   samplesUnavailable = true;
   if (!device->supportsCounterSampling(MTL::CounterSamplingPointAtStageBoundary)) {
      std::fprintf(stderr, "[gpu-profile] stage-boundary counter sampling unsupported; per-kernel times unavailable\n");
      return nullptr;
   }
   MTL::CounterSet* timestampSet = nullptr;
   NS::Array* sets = device->counterSets();
   for (NS::UInteger i = 0; sets && i < sets->count(); ++i) {
      auto* set = static_cast<MTL::CounterSet*>(sets->object(i));
      if (set->name()->isEqualToString(MTL::CommonCounterSetTimestamp)) timestampSet = set;
   }
   if (!timestampSet) {
      std::fprintf(stderr, "[gpu-profile] no timestamp counter set on this device\n");
      return nullptr;
   }
   auto* desc = MTL::CounterSampleBufferDescriptor::alloc()->init();
   desc->setCounterSet(timestampSet);
   desc->setStorageMode(MTL::StorageModeShared);
   // Some devices cap the per-buffer sample count; halve until creation succeeds.
   for (uint32_t capacity = 4096; capacity >= 32 && !samples; capacity /= 2) {
      desc->setSampleCount(capacity);
      NS::Error* err = nullptr;
      samples = device->newCounterSampleBuffer(desc, &err);
      if (samples) sampleCapacity = capacity;
   }
   desc->release();
   if (!samples) {
      std::fprintf(stderr, "[gpu-profile] failed to create counter sample buffer\n");
      return nullptr;
   }
   samplesUnavailable = false;
   device->sampleTimestamps(&cpuT0, &gpuT0);
   return samples;
}

bool runtime::MetalDiagnostics::attachKernelTimestamps(MTL::ComputePassDescriptor* pass, MetalLaunchRecord& launch) {
   if (!profileEnabled()) return false;
   auto* buffer = sampleBuffer();
   if (!buffer) return false;
   if (nextSample + 2 > sampleCapacity) {
      std::fprintf(stderr, "[gpu-profile] sample buffer exhausted; remaining kernels unsampled\n");
      return false;
   }
   auto* attachment = pass->sampleBufferAttachments()->object(0);
   attachment->setSampleBuffer(buffer);
   attachment->setStartOfEncoderSampleIndex(nextSample);
   attachment->setEndOfEncoderSampleIndex(nextSample + 1);
   launch.sampleIdx = static_cast<int>(nextSample);
   nextSample += 2;
   return true;
}

void runtime::MetalDiagnostics::onCommit(MTL::CommandBuffer* commandBuffer, double commitTime, const std::vector<MetalLaunchRecord>& launches) {
   if (commitStatsEnabled()) {
      const double returned = now();
      const double kernelStart = commandBuffer->kernelStartTime();
      const double kernelEnd = commandBuffer->kernelEndTime();
      const double gpuStart = commandBuffer->GPUStartTime();
      const double gpuEnd = commandBuffer->GPUEndTime();
      std::fprintf(stderr,
                   "[gpu-commit] #%-3d %-32s gap=%8.3f commit2kstart=%8.3f kprep=%8.3f k2gpu=%8.3f gpu=%8.3f tail=%8.3f host=%8.3f ms\n",
                   commitIndex++,
                   launches.empty() ? "(no-kernel)" : launches.front().name.c_str(),
                   lastCommitReturn ? (commitTime - lastCommitReturn) * 1e3 : 0.0,
                   (kernelStart - commitTime) * 1e3,
                   (kernelEnd - kernelStart) * 1e3,
                   (gpuStart - kernelEnd) * 1e3,
                   (gpuEnd - gpuStart) * 1e3,
                   (returned - gpuEnd) * 1e3,
                   (returned - commitTime) * 1e3);
      lastCommitReturn = returned;
   }
   if (kernelTimesEnabled()) {
      const double batchMs = (commandBuffer->GPUEndTime() - commandBuffer->GPUStartTime()) * 1e3;
      // GPU ticks -> ns via the CPU/GPU rate between the buffer's creation and now.
      const MTL::Timestamp* timestamps = nullptr;
      double nsPerTick = 1.0;
      if (samples && nextSample > 0) {
         MTL::Timestamp cpu1 = 0, gpu1 = 0;
         device->sampleTimestamps(&cpu1, &gpu1);
         if (gpu1 > gpuT0 && cpu1 > cpuT0) nsPerTick = double(cpu1 - cpuT0) / double(gpu1 - gpuT0);
         NS::Data* resolved = samples->resolveCounterRange(NS::Range::Make(0, nextSample));
         if (resolved) timestamps = static_cast<const MTL::Timestamp*>(resolved->mutableBytes());
      }
      for (const auto& launch : launches) {
         double ms = batchMs;
         bool sampled = false;
         if (timestamps && launch.sampleIdx >= 0) {
            const MTL::Timestamp t0 = timestamps[launch.sampleIdx], t1 = timestamps[launch.sampleIdx + 1];
            if (t0 != MTL::CounterErrorValue && t1 != MTL::CounterErrorValue && t1 >= t0) {
               ms = double(t1 - t0) * nsPerTick / 1e6;
               sampled = true;
            }
         }
         const size_t threads = launch.grid[0] * launch.grid[1] * launch.grid[2] * launch.block[0] * launch.block[1] * launch.block[2];
         std::fprintf(stderr, "[gpu-kernel] %-40s grid=%-11zu block=%-11zu threads=%-14zu %10.4f ms%s\n",
                      launch.name.c_str(), launch.grid[0], launch.block[0], threads, ms,
                      profileEnabled() && !sampled ? " ~batch" : "");
      }
   }
   nextSample = 0;
}

// A thread, since the main thread blocks in waitUntilCompleted while the heap grows.
void runtime::MetalDiagnostics::startHeapWatch() {
   heapWatchThread = std::thread([this]() {
      const uint64_t capacity = heap.deviceHeapOnHost()->totalSize;
      auto report = [capacity](const char* what, uint64_t bytes) {
         std::fprintf(stderr, "[heap-watch] %s=%llu / totalSize=%llu (%g%%)\n", what, static_cast<unsigned long long>(bytes),
                      static_cast<unsigned long long>(capacity), 100.0 * bytes / capacity);
      };
      uint64_t last = 0, peak = 0;
      while (!heapWatchStop.load(std::memory_order_relaxed)) {
         const uint64_t used = heap.deviceRegionUsed();
         if (used != last) {
            last = used;
            if (used > peak) peak = used;
            report("head", used);
         }
         std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      // A whole query can finish between two polls.
      const uint64_t used = heap.deviceRegionUsed();
      if (used > peak) peak = used;
      report("PEAK head", peak);
   });
}

void runtime::MetalDiagnostics::startCapture() {
   const char* path = std::getenv("LINGODB_GPU_CAPTURE");
   if (!path) return;
   auto* manager = MTL::CaptureManager::sharedCaptureManager();
   if (!manager->supportsDestination(MTL::CaptureDestinationGPUTraceDocument)) {
      std::fprintf(stderr, "[gpu-capture] GPUTraceDocument destination unsupported — launch with MTL_CAPTURE_ENABLED=1\n");
      return;
   }
   std::filesystem::remove_all(path); // capture fails if the output already exists
   auto* desc = MTL::CaptureDescriptor::alloc()->init();
   desc->setCaptureObject(device);
   desc->setDestination(MTL::CaptureDestinationGPUTraceDocument);
   desc->setOutputURL(NS::URL::fileURLWithPath(NS::String::string(path, NS::UTF8StringEncoding)));
   NS::Error* err = nullptr;
   if (!manager->startCapture(desc, &err)) {
      std::fprintf(stderr, "[gpu-capture] startCapture failed: %s\n", err ? err->localizedDescription()->utf8String() : "(no error info)");
   } else {
      std::fprintf(stderr, "[gpu-capture] capturing to %s\n", path);
      captureActive = true;
   }
   desc->release();
}

void runtime::MetalDiagnostics::stopCapture() {
   if (!captureActive) return;
   MTL::CaptureManager::sharedCaptureManager()->stopCapture();
   captureActive = false;
   std::fprintf(stderr, "[gpu-capture] capture stopped\n");
}
