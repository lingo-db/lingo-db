#include "lingodb/runtime/GPU/CUDA/DeviceHeap.cuh"

class VarLen32 {
   private:
   public:
   static constexpr uint32_t shortLen = 12;
   // A flat union, as the i128 that MLIR passes strings as by value: with a nested union, clang's
   // AMDGPU ABI passed a second VarLen32 argument by reference. Layout: [len:u32 @0][first4:u32 @4]
   // [last8:u64 @8]; up to 12 bytes are inline from @4, a longer string's tagged pointer is at @8.
   union {
      __int128 i128Val;
      struct __attribute__((__packed__)) {
         uint32_t len;
         uint32_t first4;
         uint64_t last8;
      };
   };

   private:
   __device__ void storePtr(const uint8_t* ptr) {
      // As the CPU's VarLen32 (runtime/helpers.h): (ptr << 2) | storage class, GLOBAL == 0.
      uintptr_t* ptrloc = reinterpret_cast<uintptr_t*>(&last8);
      *ptrloc = reinterpret_cast<uintptr_t>(ptr) << 2; // storage class GLOBAL (0)
   }
   __device__ static uint64_t unalignedLoad64(const uint8_t* p) {
      uint64_t result;
      __builtin_memcpy(&result, p, sizeof(result));
      return result;
   }
   __device__ static uint32_t unalignedLoad32(const uint8_t* p) {
      uint32_t result;
      __builtin_memcpy(&result, p, sizeof(result));
      return result;
   }
   __device__ static uint64_t read8PadZero(const uint8_t* p, uint32_t len) {
      if (len == 0) return 0;
      uint64_t x = 0;
      for (uint32_t i = 0; i < len && i < 8; i++)
         x |= static_cast<uint64_t>(p[i]) << (i * 8);
      return x;
   }

   public:
   __device__ VarLen32() : len(0), first4(0xffffffff), last8(0) {}

   __device__ VarLen32(const uint8_t* ptr, uint32_t len) : len(len) {
      if (len > shortLen) {
         this->first4 = unalignedLoad32(ptr);
         storePtr(ptr);
      } else if (len > 8) {
         this->first4 = unalignedLoad32(ptr);
         this->last8 = unalignedLoad64(ptr + len - 8);
         uint32_t duplicate = 12 - len;
         this->last8 >>= (duplicate * 8);
      } else {
         auto val = read8PadZero(ptr, len);
         this->first4 = static_cast<uint32_t>(val);
         this->last8 = val >> 32;
      }
   }

   __device__ bool isInvalid() {
      return first4 == 0xffffffff && len == 0;
   }
   __device__ uint8_t* getPtr() {
      if (len <= shortLen) {
         return reinterpret_cast<uint8_t*>(&first4);
      } else {
         return reinterpret_cast<uint8_t*>((*reinterpret_cast<uintptr_t*>(&last8)) >> 2);
      }
   }
   __device__ char* data() {
      return (char*) getPtr();
   }
   __device__ bool isShort() {
      return len <= shortLen;
   }
   __device__ uint32_t getLen() {
      return len;
   }
   __device__ __int128 asI128() {
      return i128Val;
   }
};

// --- Construction ---

extern "C" __device__ VarLen32 createVarLen32(void* ptr, size_t len) {
   return VarLen32(reinterpret_cast<const uint8_t*>(ptr), static_cast<uint32_t>(len));
}
