#ifndef LINGODB_RUNTIME_GPU_METAL_METALDEVICE_H
#define LINGODB_RUNTIME_GPU_METAL_METALDEVICE_H

#include <Metal/Metal.hpp>

#include <string>
#include <unordered_map>

namespace lingodb::runtime {

class MetalDevice {
   public:
   MetalDevice();
   ~MetalDevice();
   MetalDevice(const MetalDevice&) = delete;
   MetalDevice& operator=(const MetalDevice&) = delete;

   MTL::Device* device() const { return mtlDevice; }
   MTL::CommandQueue* queue() const { return commandQueue; }

   void loadLibrary(const char* path);
   bool hasLibrary() const { return library != nullptr; }
   MTL::ComputePipelineState* pipeline(const char* kernelName);

   private:
   void releasePipelines();

   MTL::Device* mtlDevice;
   MTL::CommandQueue* commandQueue;
   MTL::Library* library{nullptr};
   std::unordered_map<std::string, MTL::ComputePipelineState*> pipelines;
};

} // namespace lingodb::runtime

#endif // LINGODB_RUNTIME_GPU_METAL_METALDEVICE_H
