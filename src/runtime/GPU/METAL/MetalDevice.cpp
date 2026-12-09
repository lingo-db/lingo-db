#include "lingodb/runtime/GPU/METAL/MetalDevice.h"
#include "lingodb/runtime/GPU/METAL/MetalDiagnostics.h"

#include <cassert>
#include <cstdio>
#include <iostream>

namespace runtime = lingodb::runtime;

runtime::MetalDevice::MetalDevice() {
   mtlDevice = MTL::CreateSystemDefaultDevice();
   assert(mtlDevice && "No Metal device");
   commandQueue = mtlDevice->newCommandQueue();
   assert(commandQueue && "Failed to create command queue");
}

runtime::MetalDevice::~MetalDevice() {
   releasePipelines();
   if (library) library->release();
   if (commandQueue) commandQueue->release();
   if (mtlDevice) mtlDevice->release();
}

void runtime::MetalDevice::releasePipelines() {
   for (auto& [name, pso] : pipelines) pso->release();
   pipelines.clear();
}

void runtime::MetalDevice::loadLibrary(const char* path) {
   releasePipelines();
   if (library) {
      library->release();
      library = nullptr;
   }
   NS::Error* err = nullptr;
   library = mtlDevice->newLibrary(NS::String::string(path, NS::UTF8StringEncoding), &err);
   if (!library) {
      std::cerr << "Failed to load Metal library from " << path << ": "
                << err->localizedDescription()->utf8String() << "\n";
      assert(false);
   }
   // Eagerly, during query compilation: on an OS shader-cache miss a pipeline build runs the
   // backend compiler (~80ms for the big probe kernel), which would otherwise land inside the
   // timed execution and make executionTime bimodal.
   auto* names = library->functionNames();
   for (NS::UInteger i = 0; i < names->count(); i++) {
      pipeline(names->object<NS::String>(i)->utf8String());
   }
}

MTL::ComputePipelineState* runtime::MetalDevice::pipeline(const char* kernelName) {
   auto it = pipelines.find(kernelName);
   if (it != pipelines.end()) return it->second;
   if (!library) {
      // A standalone bundle has no backend to call loadLibrary.
      library = mtlDevice->newDefaultLibrary();
      assert(library && "Failed to load default Metal library");
   }
   const bool timed = MetalDiagnostics::commitStatsEnabled();
   const double start = timed ? MetalDiagnostics::now() : 0.0;
   auto* fn = library->newFunction(NS::String::string(kernelName, NS::UTF8StringEncoding));
   assert(fn && "Metal function not found");
   NS::Error* err = nullptr;
   auto* pso = mtlDevice->newComputePipelineState(fn, &err);
   if (timed) {
      std::fprintf(stderr, "[gpu-pso] %-40s create=%8.3f ms\n", kernelName, (MetalDiagnostics::now() - start) * 1e3);
   }
   if (!pso) {
      std::cerr << "Failed to create pipeline state for '" << kernelName << "': "
                << err->localizedDescription()->utf8String() << "\n";
      assert(false);
   }
   fn->release();
   pipelines[kernelName] = pso;
   return pso;
}
