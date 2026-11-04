#pragma once

#include "lingodb/runtime/GPU/CUDA/DefinitionHelper.cuh"
#include "lingodb/runtime/GPU/gpu_rt_compat.h"
#include <cstdint>

class BumpAllocator {
   private:
   char* bufferStart;
   size_t totalCapacity;
   unsigned long long currentOffset;

   public:
   CUDA_HOST_DEVICE BumpAllocator(void* ptr, size_t capacity)
      : bufferStart(static_cast<char*>(ptr)), totalCapacity(capacity), currentOffset(0) {}

   CUDA_DEVICE void* malloc(size_t size) {
      size_t alignedSize = (size + 15) & ~15;
      unsigned long long oldOffset = atomicAdd(&currentOffset, static_cast<unsigned long long>(alignedSize));
      if (oldOffset + alignedSize <= totalCapacity) {
         return static_cast<void*>(bufferStart + oldOffset);
      } else {
         // Fail fast on overflow: the allocator is sized so this should never happen for supported
         // workloads, and a silent nullptr return would cause out-of-bounds writes / data corruption
         // that is far harder to diagnose than an immediate trap.
         printf("[BumpAllocator] overflow: request=%llu B, used=%llu B, capacity=%llu B\n",
                (unsigned long long) alignedSize, oldOffset, (unsigned long long) totalCapacity);
         __trap();
         atomicAdd(&currentOffset, -static_cast<unsigned long long>(alignedSize));
         return nullptr;
      }
   }

   CUDA_DEVICE void reset() {
      currentOffset = 0;
   }

   CUDA_DEVICE size_t getUsedSize() const {
      return static_cast<size_t>(currentOffset);
   }
   CUDA_DEVICE size_t getCapacity() const {
      return totalCapacity;
   }
   CUDA_DEVICE static BumpAllocator& get();
   static BumpAllocator* create();
   static void setAllocator(BumpAllocator* allocator);
};
