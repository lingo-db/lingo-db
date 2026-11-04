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

// --- Comparisons and hashing ---

static __device__ int varlen_cmp(VarLen32 x, VarLen32 y) {
   uint32_t minLen = x.getLen() < y.getLen() ? x.getLen() : y.getLen();
   const uint8_t* xd = reinterpret_cast<const uint8_t*>(x.data());
   const uint8_t* yd = reinterpret_cast<const uint8_t*>(y.data());
   for (uint32_t i = 0; i < minLen; i++) {
      if (xd[i] < yd[i]) return -1;
      if (xd[i] > yd[i]) return 1;
   }
   if (x.getLen() < y.getLen()) return -1;
   if (x.getLen() > y.getLen()) return 1;
   return 0;
}

extern "C" __device__ bool _mlir_ciface_runtime_compareEq(VarLen32 x, VarLen32 y) {
   if (x.getLen() != y.getLen()) return false;
   const char* xd = x.data();
   const char* yd = y.data();
   for (uint32_t i = 0; i < x.getLen(); i++)
      if (xd[i] != yd[i]) return false;
   return true;
}

extern "C" __device__ bool _mlir_ciface_runtime_compareNEq(VarLen32 x, VarLen32 y) {
   return !_mlir_ciface_runtime_compareEq(x, y);
}

extern "C" __device__ bool _mlir_ciface_runtime_compareGte(VarLen32 x, VarLen32 y) {
   return varlen_cmp(x, y) >= 0;
}

extern "C" __device__ bool _mlir_ciface_runtime_compareGt(VarLen32 x, VarLen32 y) {
   return varlen_cmp(x, y) > 0;
}

extern "C" __device__ bool _mlir_ciface_runtime_compareLt(VarLen32 x, VarLen32 y) {
   return varlen_cmp(x, y) < 0;
}

extern "C" __device__ bool _mlir_ciface_runtime_compareLte(VarLen32 x, VarLen32 y) {
   return varlen_cmp(x, y) <= 0;
}

// FNV-1a, not the CPU's hash: device string hashes are never mixed with host ones.
extern "C" __device__ int64_t hashVarLenData(VarLen32 x) {
   uint64_t hash = 14695981039346656037ULL;
   const uint8_t* data = reinterpret_cast<const uint8_t*>(x.data());
   uint32_t len = x.getLen();
   for (uint32_t i = 0; i < len; i++) {
      hash ^= static_cast<uint64_t>(data[i]);
      hash *= 1099511628211ULL;
   }
   return static_cast<int64_t>(hash);
}

// --- Construction ---

extern "C" __device__ VarLen32 createVarLen32(void* ptr, size_t len) {
   return VarLen32(reinterpret_cast<const uint8_t*>(ptr), static_cast<uint32_t>(len));
}

// The UTF-8 character in the low bytes of `val`, inline; its lead byte gives its 1-4 byte length.
extern "C" __device__ VarLen32 _mlir_ciface_runtime_fromChar(uint32_t val) {
   uint8_t data[4];
   memcpy(data, &val, 4);
   uint32_t len;
   if ((val & (1 << 7)) == 0) {
      len = 1;
   } else if ((val & (1 << 5)) == 0) {
      len = 2;
   } else if ((val & (1 << 4)) == 0) {
      len = 3;
   } else {
      len = 4;
   }
   return VarLen32(data, len);
}

// --- LIKE decomposition ---

// No match: as the CPU's StringRuntime.
constexpr size_t kInvalidPos = 0x8000000000000000ULL;
constexpr size_t kNotFound = static_cast<size_t>(-1);

// Byte-wise substring search: the first index >= from at which `needle` occurs in `hay`.
__device__ static size_t deviceStrFind(const char* hay, size_t hayLen, const char* needle, size_t needleLen, size_t from) {
   if (needleLen == 0) return from <= hayLen ? from : kNotFound;
   if (from > hayLen || needleLen > hayLen) return kNotFound;
   for (size_t i = from; i + needleLen <= hayLen; i++) {
      size_t j = 0;
      while (j < needleLen && hay[i + j] == needle[j]) j++;
      if (j == needleLen) return i;
   }
   return kNotFound;
}

extern "C" __device__ bool _mlir_ciface_runtime_startsWith(VarLen32 str, VarLen32 sub) {
   uint32_t sl = str.getLen(), bl = sub.getLen();
   if (sl < bl) return false;
   const char* sd = str.data();
   const char* bd = sub.data();
   for (uint32_t i = 0; i < bl; i++)
      if (sd[i] != bd[i]) return false;
   return true;
}
extern "C" __device__ bool _mlir_ciface_runtime_endsWith(VarLen32 str, VarLen32 sub) {
   uint32_t sl = str.getLen(), bl = sub.getLen();
   if (sl < bl) return false;
   const char* sd = str.data();
   const char* bd = sub.data();
   for (uint32_t i = 0; i < bl; i++)
      if (sd[sl - bl + i] != bd[i]) return false;
   return true;
}
extern "C" __device__ bool _mlir_ciface_runtime_contains(VarLen32 str, VarLen32 sub) {
   return deviceStrFind(str.data(), str.getLen(), sub.data(), sub.getLen(), 0) != kNotFound;
}
// The end of the first match of `needle` within [start, end).
extern "C" __device__ size_t _mlir_ciface_runtime_findMatch(VarLen32 str, VarLen32 needle, size_t start, size_t end) {
   if (start >= kInvalidPos) return kInvalidPos;
   if (start + needle.getLen() > end) return kInvalidPos;
   size_t found = deviceStrFind(str.data(), str.getLen(), needle.data(), needle.getLen(), start);
   if (found == kNotFound || found + needle.getLen() > end) return kInvalidPos;
   return found + needle.getLen();
}
// The start of the first match of `needle` from `start` on.
extern "C" __device__ size_t _mlir_ciface_runtime_findNext(VarLen32 str, VarLen32 needle, size_t start) {
   if (start >= kInvalidPos) return kInvalidPos;
   size_t found = deviceStrFind(str.data(), str.getLen(), needle.data(), needle.getLen(), start);
   if (found == kNotFound) return kInvalidPos;
   return found;
}

// --- Substrings ---

// The byte offset of the UTF-8 character `charIndex` (or the length past the end), counting from a
// known character's offset; continuation bytes (10xxxxxx) do not start a character.
__device__ static size_t deviceCharIndexToByteIndex(VarLen32 str, size_t charIndex, size_t knownByteIndex, size_t knownCharIndex) {
   const uint8_t* data = reinterpret_cast<const uint8_t*>(str.data());
   uint32_t byteLen = str.getLen();
   for (; knownByteIndex < byteLen; knownByteIndex++) {
      if (data[knownByteIndex] >> 6 != 2) {
         if (knownCharIndex == charIndex) return knownByteIndex;
         knownCharIndex++;
      }
   }
   return knownByteIndex;
}

// SQL substring(str FROM `from` FOR `len`), `from` 1-based; indices before the string count toward
// the length, as on the CPU. A slice of the source: inline up to 12 bytes, otherwise pointing into
// the source, which outlives the result.
extern "C" __device__ VarLen32 _mlir_ciface_runtime_substr(VarLen32 str, int64_t from, int64_t len) {
   int64_t legalizedLength = len > 0 ? len : 0;
   int64_t legalizedFrom = from > 1 ? from : 1;
   int64_t legalizedTo = (from + legalizedLength) > legalizedFrom ? (from + legalizedLength) : legalizedFrom;
   legalizedFrom--;
   legalizedTo--;
   size_t byteFrom = deviceCharIndexToByteIndex(str, static_cast<size_t>(legalizedFrom), 0, 0);
   size_t byteTo = deviceCharIndexToByteIndex(str, static_cast<size_t>(legalizedTo), byteFrom, static_cast<size_t>(legalizedFrom));
   const uint8_t* p = reinterpret_cast<const uint8_t*>(str.data()) + byteFrom;
   return VarLen32(p, static_cast<uint32_t>(byteTo - byteFrom));
}

// Strings are inline or point into buffers that live for the query; there is no refcounted heap
// to promote from or release to.
extern "C" __device__ VarLen32 _mlir_ciface_runtime_promoteToGlobal(VarLen32 str) {
   return str;
}
extern "C" __device__ void _mlir_ciface_runtime_cleanupUse(VarLen32 str) {
}

// --- Case mapping and concatenation ---
// A result up to 12 bytes is built inline, a longer one in the device heap (never freed).

// ASCII only, as the CPU's toupper/tolower: the bytes of multi-byte characters pass unchanged.
__device__ static VarLen32 deviceMapCase(VarLen32 str, bool upper) {
   const uint32_t len = str.getLen();
   const char* src = str.data();
   uint8_t inlineData[VarLen32::shortLen];
   uint8_t* data = len <= VarLen32::shortLen ? inlineData : reinterpret_cast<uint8_t*>(cudaRT::heapAlloc(len));
   for (uint32_t i = 0; i < len; i++) {
      const char c = src[i];
      if (upper) {
         data[i] = (c >= 'a' && c <= 'z') ? c - 'a' + 'A' : c;
      } else {
         data[i] = (c >= 'A' && c <= 'Z') ? c - 'A' + 'a' : c;
      }
   }
   return VarLen32(data, len);
}

extern "C" __device__ VarLen32 _mlir_ciface_runtime_toUpper(VarLen32 str) {
   return deviceMapCase(str, true);
}
extern "C" __device__ VarLen32 _mlir_ciface_runtime_toLower(VarLen32 str) {
   return deviceMapCase(str, false);
}

extern "C" __device__ VarLen32 _mlir_ciface_runtime_concat(VarLen32 a, VarLen32 b) {
   const uint32_t totalLength = a.getLen() + b.getLen();
   uint8_t inlineData[VarLen32::shortLen];
   uint8_t* data = totalLength <= VarLen32::shortLen ? inlineData : reinterpret_cast<uint8_t*>(cudaRT::heapAlloc(totalLength));
   for (uint32_t i = 0; i < a.getLen(); i++) data[i] = reinterpret_cast<const uint8_t*>(a.data())[i];
   for (uint32_t i = 0; i < b.getLen(); i++) data[a.getLen() + i] = reinterpret_cast<const uint8_t*>(b.data())[i];
   return VarLen32(data, totalLength);
}
