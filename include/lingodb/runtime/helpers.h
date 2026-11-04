#ifndef LINGODB_RUNTIME_HELPERS_H
#define LINGODB_RUNTIME_HELPERS_H
#include "ExecutionContext.h"

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <string.h> // for memcpy
#include <sys/mman.h>

#define EXPORT extern "C" __attribute__((visibility("default")))
#define INLINE __attribute__((always_inline)) inline
// host+device qualifier: under nvcc the VarLen32 core (layout, ctor, getPtr/getLen) must be callable
// from generated CUDA kernels (the standalone/AOT GPU backend); on the normal (non-CUDA) build this
// expands to nothing, so it is a no-op there.
#if defined(__CUDACC__)
#define LINGODB_HD __device__ __host__
#else
#define LINGODB_HD
#endif
namespace lingodb::runtime {
alignas(4096) extern uint16_t bloomMasks[2048];

struct MemoryHelper {
   static uint8_t* resize(uint8_t* old, size_t oldNumBytes, size_t newNumBytes) {
      uint8_t* newBytes = (uint8_t*) malloc(newNumBytes);
      memcpy(newBytes, old, oldNumBytes);
      free(old);
      return newBytes;
   }
   static void fill(uint8_t* ptr, uint8_t val, size_t size) {
      memset(ptr, val, size);
   }
   static void zero(uint8_t* ptr, size_t size) { fill(ptr, 0, size); }
};

static LINGODB_HD uint64_t unalignedLoad64(const uint8_t* p) {
   uint64_t result;
   __builtin_memcpy(&result, p, sizeof(result));
   return result;
}

static LINGODB_HD uint32_t unalignedLoad32(const uint8_t* p) {
   uint32_t result;
   __builtin_memcpy(&result, p, sizeof(result));
   return result;
}
#if !defined(ASAN_ACTIVE)
static LINGODB_HD bool cachelineRemains8(const uint8_t* p) {
   return (reinterpret_cast<uintptr_t>(p) & 63) <= 56;
}
#endif
static LINGODB_HD uint64_t read8PadZero(const uint8_t* p, uint32_t len) {
   if (len == 0) return 0; //do not dereference!
#if defined(__CUDA_ARCH__)
   // device: read exactly `len` bytes (never past the string -- a GPU buffer's tail may be
   // unmapped, and there is no cacheline-remains guarantee). Mirrors the device VarLen32 in
   // src/runtime/GPU/CUDA/StringFuncs.cu.
   uint64_t x = 0;
   for (uint32_t i = 0; i < len && i < 8; i++)
      x |= static_cast<uint64_t>(p[i]) << (i * 8);
   return x;
#elif defined(ASAN_ACTIVE)
   uint64_t x = 0;
   memcpy(&x, p, len);
   return x;
#else
   if (len >= 8) return unalignedLoad64(p); //best case
   /*uint64_t x;
   memcpy(&x,p,len);
   return x;
   */
   if (cachelineRemains8(p)) {
      auto bytes = unalignedLoad64(p);
      auto shift = len * 8;
      auto mask = ~((~0ull) << shift);
      auto ret = bytes & mask; //we can load bytes, but have to shift for invalid bytes
      return ret;
   }
   return unalignedLoad64(p + len - 8) >> (64 - len * 8);
#endif
}
enum class StorageClass : uint8_t {
   GLOBAL = 0, // valid over the entire query runtime (e.g., constants, registered values)
   TRANSIENT = 1, // externally managed, but only valid during the current "morsel"
   REFCOUNTED = 2, // reference counted memory, freed when no references remain
   RESERVED = 3, // reserved for future use
};

class VarLen32 {
   private:
   public:
   static constexpr uint32_t shortLen = 12;
   union {
      struct {
         uint32_t len;
         union {
            uint8_t bytes[shortLen];
            struct __attribute__((__packed__)) {
               uint32_t first4;
               uint64_t last8;
            };
         };
      };
      __int128 i128Val;
   };

   private:
   LINGODB_HD void storePtr(const uint8_t* ptr, StorageClass storageClass) {
      uintptr_t* ptrloc = reinterpret_cast<uintptr_t*>((&bytes[4]));
      uintptr_t ptrVal = reinterpret_cast<uintptr_t>(ptr);
      ptrVal <<= 2; // bottom 2 bits hold the storage class
      ptrVal |= static_cast<uint8_t>(storageClass);
      *ptrloc = ptrVal;
   }

   public:
   static INLINE VarLen32 fromDataAndLen(const char* data, size_t len, StorageClass storageClass = StorageClass::GLOBAL) {
      if (len <= shortLen) {
         return VarLen32(reinterpret_cast<const uint8_t*>(data), len, storageClass);
      }
#if ENABLE_REFCOUNT == 1
      if (storageClass == StorageClass::GLOBAL) {
#else
      if (storageClass == StorageClass::GLOBAL || storageClass == StorageClass::REFCOUNTED) {
#endif
         auto* ptr = getCurrentExecutionContext()->allocString(len);
         memcpy(ptr, data, len);
         return VarLen32(ptr, len, storageClass);
      }
      if (storageClass == StorageClass::TRANSIENT) {
         return VarLen32(reinterpret_cast<const uint8_t*>(data), len, storageClass);
      }
#if ENABLE_REFCOUNT == 1
      if (storageClass == StorageClass::REFCOUNTED) {
         uint8_t* allocated = static_cast<uint8_t*>(malloc(len + 4));
         reinterpret_cast<uint32_t*>(allocated)[0] = 1; // refcount starts at 1
         memcpy(allocated + 4, data, len);
         return VarLen32(allocated + 4, len, storageClass);
      }
#endif
      assert(false);
      return VarLen32();
   }
   static INLINE VarLen32 fromString(std::string_view str, StorageClass storageClass = StorageClass::GLOBAL) {
      return fromDataAndLen(str.data(), str.size(), storageClass);
   }
   static uint8_t* allocateForStorageClass(size_t size, StorageClass storageClass) {
#if ENABLE_REFCOUNT == 1
      if (storageClass == StorageClass::GLOBAL) {
#else
      if (storageClass == StorageClass::GLOBAL || storageClass == StorageClass::REFCOUNTED) {
#endif
         return getCurrentExecutionContext()->allocString(size);
      }
      if (storageClass == StorageClass::TRANSIENT) {
         return nullptr;
      }
#if ENABLE_REFCOUNT == 1
      if (storageClass == StorageClass::REFCOUNTED) {
         uint8_t* allocated = static_cast<uint8_t*>(malloc(size + 4));
         reinterpret_cast<uint32_t*>(allocated)[0] = 1;
         return allocated + 4;
      }
#endif
      assert(false);
      return nullptr;
   }
   static void decRefCount(runtime::VarLen32 varLen32) {
      if (varLen32.getLen() <= shortLen) return;
      if (varLen32.getStorageClass() != StorageClass::REFCOUNTED) return;
      uint8_t* ptr = varLen32.getPtr();
      auto* refCountPtr = reinterpret_cast<std::atomic<uint32_t>*>(ptr) - 1;
      uint32_t oldRefCount = refCountPtr->fetch_sub(1);
      if (oldRefCount == 1) {
         free(refCountPtr);
      }
   }
   static void incRefCount(runtime::VarLen32 varLen32) {
      if (varLen32.getLen() <= shortLen) return;
      if (varLen32.getStorageClass() != StorageClass::REFCOUNTED) return;
      uint8_t* ptr = varLen32.getPtr();
      auto* refCountPtr = reinterpret_cast<std::atomic<uint32_t>*>(ptr) - 1;
      refCountPtr->fetch_add(1);
   }
   static runtime::VarLen32 promoteToGlobal(runtime::VarLen32 varLen32) {
      if (varLen32.getLen() <= shortLen) return varLen32;
      if (varLen32.getStorageClass() == StorageClass::GLOBAL) return varLen32;
      if (varLen32.getStorageClass() == StorageClass::TRANSIENT) {
         // TODO: materialize into the arena when transient strings need to outlive the morsel.
         return varLen32;
      }
      if (varLen32.getStorageClass() == StorageClass::REFCOUNTED) {
         auto* newPtr = allocateForStorageClass(varLen32.getLen(), StorageClass::GLOBAL);
         memcpy(newPtr, varLen32.getPtr(), varLen32.getLen());
         decRefCount(varLen32);
         return VarLen32(newPtr, varLen32.getLen(), StorageClass::GLOBAL);
      }
      assert(false);
      return varLen32;
   }
   LINGODB_HD VarLen32() : len(0), first4(0xffffffff), last8(0) {}
   LINGODB_HD INLINE VarLen32(const uint8_t* ptr, uint32_t len, StorageClass storageClass = StorageClass::GLOBAL) : len(len) {
      if (len > shortLen) {
         this->first4 = unalignedLoad32(ptr);
         storePtr(ptr, storageClass);
      } else if (len > 8) {
         this->first4 = unalignedLoad32(ptr);
         this->last8 = unalignedLoad64(ptr + len - 8);
         uint32_t duplicate = 12 - len;
         this->last8 >>= (duplicate * 8);
      } else {
         auto bytes = read8PadZero(ptr, len);
         this->first4 = bytes;
         this->last8 = bytes >> 32;
      }
   }
   LINGODB_HD bool isInvalid() {
      return first4 == 0xffffffff && len == 0;
   }
   LINGODB_HD uint8_t* getPtr() {
      if (len <= shortLen) {
         return bytes;
      } else {
         return reinterpret_cast<uint8_t*>((*(uintptr_t*) (&bytes[4])) >> 2);
      }
   }
   LINGODB_HD StorageClass getStorageClass() {
      return static_cast<StorageClass>(last8 & 0x3);
   }
   LINGODB_HD char* data() {
      return (char*) getPtr();
   }
   LINGODB_HD bool isShort() {
      return len <= shortLen;
   }
   LINGODB_HD uint32_t getLen() {
      return len;
   }

   LINGODB_HD __int128 asI128() {
      return i128Val;
   }

   operator std::string() { return std::string((char*) getPtr(), getLen()); }
   std::string str() { return std::string((char*) getPtr(), getLen()); }
   std::string_view strView() { return std::string_view((char*) getPtr(), getLen()); }
};

// Allocate an object with a 4-byte refcount header stored immediately before
// the returned pointer. When ENABLE_REFCOUNT is off the object lives in the
// per-query arena and the refcount is unused.
template <typename T, typename... Args>
T* createRefCounted(Args&&... args) {
#if ENABLE_REFCOUNT == 1
   uint8_t* allocated = static_cast<uint8_t*>(malloc(sizeof(T) + 4));
   reinterpret_cast<uint32_t*>(allocated)[0] = 1;
   void* objPtr = allocated + 4;
   return new (objPtr) T(std::forward<Args>(args)...);
#else
   void* objPtr = getCurrentExecutionContext()->allocStateRaw(sizeof(T));
   return new (objPtr) T(std::forward<Args>(args)...);
#endif
}

template <typename T>
inline void incRefCount(T* obj) {
   if (!obj) return;
   auto* refPtr = reinterpret_cast<std::atomic<uint32_t>*>(reinterpret_cast<uint8_t*>(obj) - 4);
   refPtr->fetch_add(1);
}

template <typename T>
inline void decRefCount(T* obj, void (*cleanupFn)(T*)) {
   if (!obj) return;
   auto* refPtr = reinterpret_cast<std::atomic<uint32_t>*>(reinterpret_cast<uint8_t*>(obj) - 4);
   uint32_t old = refPtr->fetch_sub(1);
   if (old == 1) {
      cleanupFn(obj);
      obj->~T();
      free(reinterpret_cast<void*>(refPtr));
   }
}

template <class T>
struct LegacyFixedSizedBuffer {
   LegacyFixedSizedBuffer(size_t size) : ptr((T*) malloc(size * sizeof(T))) {
      runtime::MemoryHelper::zero((uint8_t*) ptr, size * sizeof(T));
   }
   T* ptr;
   void setNewSize(size_t newSize) {
      free(ptr);
      ptr = (T*) malloc(newSize * sizeof(T));
      runtime::MemoryHelper::zero((uint8_t*) ptr, newSize * sizeof(T));
   }
   T& at(size_t i) {
      return ptr[i];
   }
   T* getPtr(size_t i) {
      return &ptr[i];
   }
   ~LegacyFixedSizedBuffer() {
      free(ptr);
   }
};

template <class T>
struct FixedSizedBuffer {
   static bool shouldUseMMAP(size_t elements) {
      return false; //(sizeof(T) * elements) >= 65536;
   }
   static T* createZeroed(size_t elements) {
      if (shouldUseMMAP(elements)) {
#ifdef __linux__
         return (T*) mmap(NULL, elements * sizeof(T), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
#else
         return (T*) mmap(NULL, elements * sizeof(T), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
#endif
      } else {
         auto res = (T*) malloc(elements * sizeof(T));
         runtime::MemoryHelper::zero((uint8_t*) res, elements * sizeof(T));
         return res;
      }
   }
   static void deallocate(T* ptr, size_t elements) {
      if (shouldUseMMAP(elements)) {
         munmap(ptr, elements * sizeof(T));
      } else {
         free(ptr);
      }
   }
};
template <typename T>
T* tag(T* ptr, T* previousPtr, size_t hash) {
   auto asInt = reinterpret_cast<uintptr_t>(ptr);
   uint16_t previousTag = reinterpret_cast<uintptr_t>(previousPtr);
   uint16_t currentTag = bloomMasks[hash >> (64 - 11)];
   auto* res = reinterpret_cast<T*>(asInt << 16 | (currentTag | previousTag));
   return res;
}
template <typename T>
bool matchesTag(T* ptr, size_t hash) {
   uint16_t entry = reinterpret_cast<uintptr_t>(ptr);
   uint16_t tag = bloomMasks[hash >> (64 - 11)];
   return !(tag & ~entry);
}
template <typename T>
T* filterTagged(T* ptr, size_t hash) {
   return matchesTag(ptr, hash) ? untag(ptr) : nullptr;
}
template <typename T>
T* untag(T* ptr) {
   return reinterpret_cast<T*>(reinterpret_cast<uintptr_t>(ptr) >> 16);
}
} // end namespace lingodb::runtime
#endif // LINGODB_RUNTIME_HELPERS_H
